// Shared GPU Coarse 3D Eulerian Fluid Grid & 16k Volumetric Puff Simulation (Milestone 4)
// 64 x 64 x 48 grid (196,608 voxels covering [-44,+44] x [-44,+44] x [-4,+60] m)
// driving pyroclastic concrete dust surges, buoyant fireballs, and rolling black soot smoke
// with solid building obstacle wrapping, divergence-free projection, and directional sun self-shadowing.

import {
  DEFAULT_MAX_FLUID_PUFFS,
  FLUID_PUFF_STRIDE_BYTES,
  FLUID_PUFF_STRIDE_FLOATS,
  FluidPuffKind,
  type DebrisObstacleBox,
  type FluidEmitter,
  type FluidGridConfig,
  type FluidPuffSpawn,
  type FluidStats,
  type Vec3,
} from '../types.ts';
import { f32ToU32Bits, u32ToF32Bits } from './avbd-solver.ts';

import fluidWgsl from './fluid.wgsl?raw';

export const FLUID_WGSL_SOURCE = fluidWgsl;

export const MAX_FLUID_EMITTERS = 32;
export const MAX_FLUID_OBSTACLES = 128;
export const FLUID_JACOBI_ITERATIONS = 6;
export const FLUID_GRID_WORKGROUP = 4;
export const FLUID_PUFF_WORKGROUP_SIZE = 128;

export const DEFAULT_FLUID_CONFIG: FluidGridConfig = {
  nx: 64,
  ny: 64,
  nz: 48,
  minX: -44,
  maxX: 44,
  minY: -44,
  maxY: 44,
  minZ: -4,
  maxZ: 60,
  maxPuffs: DEFAULT_MAX_FLUID_PUFFS,
};

/** Default sun direction matching src/sandbox/render.ts (Z-up world coordinates). */
export const DEFAULT_FLUID_SUN_DIR: Vec3 = [-0.68, -0.42, 0.6];

// Float offsets within one 64-byte (16-float, 4 x vec4) FluidPuff record matching fluid.wgsl
export const FP_POS_X = 0;
export const FP_POS_Y = 1;
export const FP_POS_Z = 2;
export const FP_RADIUS = 3;

export const FP_VEL_X = 4;
export const FP_VEL_Y = 5;
export const FP_VEL_Z = 6;
export const FP_LIFE = 7;

export const FP_AGE = 8;
export const FP_DENSITY = 9;
export const FP_TEMP = 10;
export const FP_SUNLIGHT = 11;

export const FP_COL_R = 12;
export const FP_COL_G = 13;
export const FP_COL_B = 14;
export const FP_PACKED = 15; // bitcast u32: [0..3]=kind, [8..15]=seed(0..255), [16..23]=growRate*10

export const FLUID_KIND_MASK = 0x0f;
export const FLUID_SEED_SHIFT = 8;
export const FLUID_SEED_MASK = 0xff << FLUID_SEED_SHIFT;
export const FLUID_GROW_SHIFT = 16;
export const FLUID_GROW_MASK = 0xff << FLUID_GROW_SHIFT;

const FLUID_PARAMS_BYTES = 96; // 8 u32 + 4 vec4<f32> = 6 x vec4
const FLUID_EMITTER_STRIDE_FLOATS = 12; // 3 x vec4<f32> = 48 bytes
const FLUID_EMITTER_STRIDE_BYTES = FLUID_EMITTER_STRIDE_FLOATS * 4;
const FLUID_OBSTACLE_STRIDE_FLOATS = 8; // 2 x vec4<f32> = 32 bytes
const FLUID_OBSTACLE_STRIDE_BYTES = FLUID_OBSTACLE_STRIDE_FLOATS * 4;

export function packFluidPuffMeta(
  kind: FluidPuffKind,
  seed: number,
  growRate: number,
): number {
  const k = kind & FLUID_KIND_MASK;
  const s = (seed & 0xff) << FLUID_SEED_SHIFT;
  const g = Math.max(0, Math.min(255, Math.round(Math.max(0, growRate) * 10))) << FLUID_GROW_SHIFT;
  return (k | s | g) >>> 0;
}

export function unpackFluidPuffKind(packed: number): FluidPuffKind {
  return (packed & FLUID_KIND_MASK) as FluidPuffKind;
}

export function unpackFluidPuffSeed(packed: number): number {
  return (packed >>> FLUID_SEED_SHIFT) & 0xff;
}

export function unpackFluidPuffGrowRate(packed: number): number {
  return ((packed >>> FLUID_GROW_SHIFT) & 0xff) / 10;
}

function hashPuffSeed(spawn: FluidPuffSpawn, salt: number): number {
  let h =
    Math.imul(Math.round(spawn.pos[0] * 733), 374761393) ^
    Math.imul(Math.round(spawn.pos[1] * 739), 668265263) ^
    Math.imul(Math.round(spawn.pos[2] * 743), 1442695041) ^
    Math.imul(Math.round(spawn.vel[0] * 101 + spawn.vel[1] * 151 + spawn.vel[2] * 211), 2246822519) ^
    Math.imul((spawn.kind + 1) * 97 + salt, 3266489917);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h = h ^ (h >>> 16);
  return (h >>> 8) & 0xff;
}

/**
 * Packs a single FluidPuffSpawn into a 16-float (64-byte, 4 x vec4) slice matching fluid.wgsl.
 */
export function packFluidPuff(
  spawn: FluidPuffSpawn,
  out: Float32Array,
  offsetFloats: number,
): void {
  const radius = Math.max(0, spawn.radius);
  const life = Math.max(0, spawn.life);
  const density = Math.max(0, Math.min(1, spawn.density));
  const temp = Math.max(0, Math.min(1, spawn.temp));
  const seed = hashPuffSeed(spawn, offsetFloats);
  const packed = packFluidPuffMeta(spawn.kind, seed, spawn.growRate);

  // vec4[0]: pos_radius
  out[offsetFloats + FP_POS_X] = spawn.pos[0];
  out[offsetFloats + FP_POS_Y] = spawn.pos[1];
  out[offsetFloats + FP_POS_Z] = spawn.pos[2];
  out[offsetFloats + FP_RADIUS] = radius;

  // vec4[1]: vel_life
  out[offsetFloats + FP_VEL_X] = spawn.vel[0];
  out[offsetFloats + FP_VEL_Y] = spawn.vel[1];
  out[offsetFloats + FP_VEL_Z] = spawn.vel[2];
  out[offsetFloats + FP_LIFE] = life;

  // vec4[2]: age_density_temp_light
  out[offsetFloats + FP_AGE] = 0;
  out[offsetFloats + FP_DENSITY] = density;
  out[offsetFloats + FP_TEMP] = temp;
  out[offsetFloats + FP_SUNLIGHT] = 1.0;

  // vec4[3]: color_packed
  out[offsetFloats + FP_COL_R] = spawn.color[0];
  out[offsetFloats + FP_COL_G] = spawn.color[1];
  out[offsetFloats + FP_COL_B] = spawn.color[2];
  out[offsetFloats + FP_PACKED] = u32ToF32Bits(packed);
}

export function unpackFluidPuffMeta(buf: Float32Array, offsetFloats: number): number {
  return f32ToU32Bits(buf[offsetFloats + FP_PACKED]);
}

function normalizeVec3(v: Vec3): Vec3 {
  const len = Math.hypot(v[0], v[1], v[2]);
  if (len > 1e-6) {
    return [v[0] / len, v[1] / len, v[2] / len];
  }
  return [0, 0, 1];
}

export interface GpuFluidSimOptions {
  device: GPUDevice;
  /** Optional external zero-copy GPUBuffer (e.g. from Three.js StorageInstancedBufferAttribute). */
  puffBuffer?: GPUBuffer;
  config?: Partial<FluidGridConfig>;
  /** Unit vector pointing toward the sun (Z-up) for 4-step volumetric self-shadowing. */
  sunDir?: Vec3;
}

export class GpuFluidSim {
  readonly device: GPUDevice;
  readonly puffBuffer: GPUBuffer;
  readonly config: FluidGridConfig;
  readonly maxPuffs: number;

  private readonly ownsPuffBuffer: boolean;
  private readonly gridVoxels: number;
  private readonly sunDir: Vec3;

  // GPU Buffers
  private readonly paramsBuf: GPUBuffer;
  private readonly paramsData: ArrayBuffer;
  private readonly velABuf: GPUBuffer;
  private readonly velBBuf: GPUBuffer;
  private readonly scalABuf: GPUBuffer;
  private readonly scalBBuf: GPUBuffer;
  private readonly divBuf: GPUBuffer;
  private readonly emittersBuf: GPUBuffer;
  private readonly obstaclesBuf: GPUBuffer;

  // Pipelines
  private readonly stampObstaclesPipeline: GPUComputePipeline;
  private readonly injectForcesPipeline: GPUComputePipeline;
  private readonly advectGridPipeline: GPUComputePipeline;
  private readonly divergencePipeline: GPUComputePipeline;
  private readonly jacobiPipeline: GPUComputePipeline;
  private readonly projectVelPipeline: GPUComputePipeline;
  private readonly advectPuffsPipeline: GPUComputePipeline;

  // Bind Groups (all <= 5 storage bindings, zero read/write aliasing)
  private readonly stampBG_A: GPUBindGroup;
  private readonly stampBG_B: GPUBindGroup;
  private readonly injectBG: GPUBindGroup;
  private readonly advectBG: GPUBindGroup;
  private readonly divBG: GPUBindGroup;
  private readonly jacobiBG_AB: GPUBindGroup;
  private readonly jacobiBG_BA: GPUBindGroup;
  private readonly projectBG: GPUBindGroup;
  private readonly puffBG: GPUBindGroup;

  // CPU Staging & Ring-Buffer State
  private readonly emitterStaging = new Float32Array(MAX_FLUID_EMITTERS * FLUID_EMITTER_STRIDE_FLOATS);
  private pendingEmitterCount = 0;
  private readonly obstacleStaging = new Float32Array(MAX_FLUID_OBSTACLES * FLUID_OBSTACLE_STRIDE_FLOATS);
  private obstacleCount = 0;

  private emitStaging: Float32Array;
  private readonly slotExpireTime: Float32Array;
  private writeHead = 0;
  private emittedTotal = 0;
  private simTime = 0;
  private hasFluidActivity = false;

  // Optional GPU timestamp query resources
  private readonly hasTimestamps: boolean;
  private readonly querySet: GPUQuerySet | null = null;
  private readonly timestampResolveBuf: GPUBuffer | null = null;
  private readonly timestampReadBuf: GPUBuffer | null = null;
  private timestampReadPending = false;
  private lastGpuFluidMs = 0;
  private destroyed = false;

  constructor(opts: GpuFluidSimOptions) {
    this.device = opts.device;
    const merged: FluidGridConfig = {
      nx: Math.max(4, Math.floor(opts.config?.nx ?? DEFAULT_FLUID_CONFIG.nx)),
      ny: Math.max(4, Math.floor(opts.config?.ny ?? DEFAULT_FLUID_CONFIG.ny)),
      nz: Math.max(4, Math.floor(opts.config?.nz ?? DEFAULT_FLUID_CONFIG.nz)),
      minX: opts.config?.minX ?? DEFAULT_FLUID_CONFIG.minX,
      maxX: opts.config?.maxX ?? DEFAULT_FLUID_CONFIG.maxX,
      minY: opts.config?.minY ?? DEFAULT_FLUID_CONFIG.minY,
      maxY: opts.config?.maxY ?? DEFAULT_FLUID_CONFIG.maxY,
      minZ: opts.config?.minZ ?? DEFAULT_FLUID_CONFIG.minZ,
      maxZ: opts.config?.maxZ ?? DEFAULT_FLUID_CONFIG.maxZ,
      maxPuffs: Math.max(1, Math.floor(opts.config?.maxPuffs ?? DEFAULT_MAX_FLUID_PUFFS)),
    };
    this.config = merged;
    this.maxPuffs = merged.maxPuffs ?? DEFAULT_MAX_FLUID_PUFFS;
    this.gridVoxels = merged.nx * merged.ny * merged.nz;
    this.sunDir = normalizeVec3(opts.sunDir ?? DEFAULT_FLUID_SUN_DIR);

    this.slotExpireTime = new Float32Array(this.maxPuffs);
    this.emitStaging = new Float32Array(Math.min(this.maxPuffs, 1024) * FLUID_PUFF_STRIDE_FLOATS);

    if (opts.puffBuffer) {
      this.puffBuffer = opts.puffBuffer;
      this.ownsPuffBuffer = false;
    } else {
      this.puffBuffer = this.device.createBuffer({
        label: 'fluid-puffs',
        size: this.maxPuffs * FLUID_PUFF_STRIDE_BYTES,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      });
      this.ownsPuffBuffer = true;
    }

    this.paramsData = new ArrayBuffer(FLUID_PARAMS_BYTES);
    this.paramsBuf = this.device.createBuffer({
      label: 'fluid-params',
      size: FLUID_PARAMS_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    const vec4GridBytes = this.gridVoxels * 16;
    const scalarGridBytes = this.gridVoxels * 4;
    const gridUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;

    this.velABuf = this.device.createBuffer({ label: 'fluid-vel-a', size: vec4GridBytes, usage: gridUsage });
    this.velBBuf = this.device.createBuffer({ label: 'fluid-vel-b', size: vec4GridBytes, usage: gridUsage });
    this.scalABuf = this.device.createBuffer({ label: 'fluid-scal-a', size: vec4GridBytes, usage: gridUsage });
    this.scalBBuf = this.device.createBuffer({ label: 'fluid-scal-b', size: vec4GridBytes, usage: gridUsage });
    this.divBuf = this.device.createBuffer({ label: 'fluid-div', size: scalarGridBytes, usage: gridUsage });

    this.emittersBuf = this.device.createBuffer({
      label: 'fluid-emitters',
      size: MAX_FLUID_EMITTERS * FLUID_EMITTER_STRIDE_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.obstaclesBuf = this.device.createBuffer({
      label: 'fluid-obstacles',
      size: MAX_FLUID_OBSTACLES * FLUID_OBSTACLE_STRIDE_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    this.hasTimestamps = this.device.features.has('timestamp-query');
    if (this.hasTimestamps) {
      this.querySet = this.device.createQuerySet({
        label: 'fluid-timestamps',
        type: 'timestamp',
        count: 2,
      });
      this.timestampResolveBuf = this.device.createBuffer({
        label: 'fluid-ts-resolve',
        size: 16,
        usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
      });
      this.timestampReadBuf = this.device.createBuffer({
        label: 'fluid-ts-read',
        size: 16,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
    }

    const shaderMod = this.device.createShaderModule({
      label: 'fluid.wgsl',
      code: fluidWgsl,
    });

    const cs = GPUShaderStage.COMPUTE;

    // Bind Group Layouts (each uses <= 5 storage buffers)
    const stampBGL = this.device.createBindGroupLayout({
      label: 'fluid-stamp-bgl',
      entries: [
        { binding: 0, visibility: cs, buffer: { type: 'uniform' } },
        { binding: 2, visibility: cs, buffer: { type: 'storage' } },
        { binding: 7, visibility: cs, buffer: { type: 'read-only-storage' } },
      ],
    });

    const injectBGL = this.device.createBindGroupLayout({
      label: 'fluid-inject-bgl',
      entries: [
        { binding: 0, visibility: cs, buffer: { type: 'uniform' } },
        { binding: 1, visibility: cs, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: cs, buffer: { type: 'storage' } },
        { binding: 3, visibility: cs, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: cs, buffer: { type: 'storage' } },
        { binding: 6, visibility: cs, buffer: { type: 'read-only-storage' } },
      ],
    });

    const advectBGL = this.device.createBindGroupLayout({
      label: 'fluid-advect-bgl',
      entries: [
        { binding: 0, visibility: cs, buffer: { type: 'uniform' } },
        { binding: 1, visibility: cs, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: cs, buffer: { type: 'storage' } },
        { binding: 3, visibility: cs, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: cs, buffer: { type: 'storage' } },
      ],
    });

    const divBGL = this.device.createBindGroupLayout({
      label: 'fluid-div-bgl',
      entries: [
        { binding: 0, visibility: cs, buffer: { type: 'uniform' } },
        { binding: 1, visibility: cs, buffer: { type: 'read-only-storage' } },
        { binding: 5, visibility: cs, buffer: { type: 'storage' } },
      ],
    });

    const jacobiBGL = this.device.createBindGroupLayout({
      label: 'fluid-jacobi-bgl',
      entries: [
        { binding: 0, visibility: cs, buffer: { type: 'uniform' } },
        { binding: 1, visibility: cs, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: cs, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: cs, buffer: { type: 'storage' } },
        { binding: 5, visibility: cs, buffer: { type: 'storage' } },
      ],
    });

    const projectBGL = this.device.createBindGroupLayout({
      label: 'fluid-project-bgl',
      entries: [
        { binding: 0, visibility: cs, buffer: { type: 'uniform' } },
        { binding: 1, visibility: cs, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: cs, buffer: { type: 'storage' } },
        { binding: 3, visibility: cs, buffer: { type: 'read-only-storage' } },
      ],
    });

    const puffBGL = this.device.createBindGroupLayout({
      label: 'fluid-puff-bgl',
      entries: [
        { binding: 0, visibility: cs, buffer: { type: 'uniform' } },
        { binding: 1, visibility: cs, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: cs, buffer: { type: 'read-only-storage' } },
        { binding: 8, visibility: cs, buffer: { type: 'storage' } },
      ],
    });

    const makePipeline = (label: string, entryPoint: string, bgl: GPUBindGroupLayout) =>
      this.device.createComputePipeline({
        label,
        layout: this.device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
        compute: { module: shaderMod, entryPoint },
      });

    this.stampObstaclesPipeline = makePipeline('fluid-stamp-obstacles', 'stamp_obstacles', stampBGL);
    this.injectForcesPipeline = makePipeline('fluid-inject-forces', 'inject_and_forces', injectBGL);
    this.advectGridPipeline = makePipeline('fluid-advect-grid', 'advect_grid', advectBGL);
    this.divergencePipeline = makePipeline('fluid-divergence', 'divergence', divBGL);
    this.jacobiPipeline = makePipeline('fluid-jacobi-pressure', 'jacobi_pressure', jacobiBGL);
    this.projectVelPipeline = makePipeline('fluid-project-vel', 'project_vel', projectBGL);
    this.advectPuffsPipeline = makePipeline('fluid-advect-puffs', 'advect_puffs', puffBGL);

    this.stampBG_A = this.device.createBindGroup({
      label: 'fluid-stamp-bg-a',
      layout: stampBGL,
      entries: [
        { binding: 0, resource: { buffer: this.paramsBuf } },
        { binding: 2, resource: { buffer: this.velABuf } },
        { binding: 7, resource: { buffer: this.obstaclesBuf } },
      ],
    });
    this.stampBG_B = this.device.createBindGroup({
      label: 'fluid-stamp-bg-b',
      layout: stampBGL,
      entries: [
        { binding: 0, resource: { buffer: this.paramsBuf } },
        { binding: 2, resource: { buffer: this.velBBuf } },
        { binding: 7, resource: { buffer: this.obstaclesBuf } },
      ],
    });

    this.injectBG = this.device.createBindGroup({
      label: 'fluid-inject-bg',
      layout: injectBGL,
      entries: [
        { binding: 0, resource: { buffer: this.paramsBuf } },
        { binding: 1, resource: { buffer: this.velABuf } },
        { binding: 2, resource: { buffer: this.velBBuf } },
        { binding: 3, resource: { buffer: this.scalABuf } },
        { binding: 4, resource: { buffer: this.scalBBuf } },
        { binding: 6, resource: { buffer: this.emittersBuf } },
      ],
    });

    this.advectBG = this.device.createBindGroup({
      label: 'fluid-advect-bg',
      layout: advectBGL,
      entries: [
        { binding: 0, resource: { buffer: this.paramsBuf } },
        { binding: 1, resource: { buffer: this.velBBuf } },
        { binding: 2, resource: { buffer: this.velABuf } },
        { binding: 3, resource: { buffer: this.scalBBuf } },
        { binding: 4, resource: { buffer: this.scalABuf } },
      ],
    });

    this.divBG = this.device.createBindGroup({
      label: 'fluid-div-bg',
      layout: divBGL,
      entries: [
        { binding: 0, resource: { buffer: this.paramsBuf } },
        { binding: 1, resource: { buffer: this.velABuf } },
        { binding: 5, resource: { buffer: this.divBuf } },
      ],
    });

    this.jacobiBG_AB = this.device.createBindGroup({
      label: 'fluid-jacobi-bg-ab',
      layout: jacobiBGL,
      entries: [
        { binding: 0, resource: { buffer: this.paramsBuf } },
        { binding: 1, resource: { buffer: this.velABuf } },
        { binding: 3, resource: { buffer: this.scalABuf } },
        { binding: 4, resource: { buffer: this.scalBBuf } },
        { binding: 5, resource: { buffer: this.divBuf } },
      ],
    });

    this.jacobiBG_BA = this.device.createBindGroup({
      label: 'fluid-jacobi-bg-ba',
      layout: jacobiBGL,
      entries: [
        { binding: 0, resource: { buffer: this.paramsBuf } },
        { binding: 1, resource: { buffer: this.velABuf } },
        { binding: 3, resource: { buffer: this.scalBBuf } },
        { binding: 4, resource: { buffer: this.scalABuf } },
        { binding: 5, resource: { buffer: this.divBuf } },
      ],
    });

    this.projectBG = this.device.createBindGroup({
      label: 'fluid-project-bg',
      layout: projectBGL,
      entries: [
        { binding: 0, resource: { buffer: this.paramsBuf } },
        { binding: 1, resource: { buffer: this.velBBuf } },
        { binding: 2, resource: { buffer: this.velABuf } },
        { binding: 3, resource: { buffer: this.scalABuf } },
      ],
    });

    this.puffBG = this.device.createBindGroup({
      label: 'fluid-puff-bg',
      layout: puffBGL,
      entries: [
        { binding: 0, resource: { buffer: this.paramsBuf } },
        { binding: 1, resource: { buffer: this.velABuf } },
        { binding: 3, resource: { buffer: this.scalABuf } },
        { binding: 8, resource: { buffer: this.puffBuffer } },
      ],
    });

    // Stamp ground floor mask immediately so street-rolling works even before setObstacleBoxes()
    this.writeParams(1 / 60, 0);
    this.dispatchStampObstacles();
  }

  private ensureStagingCapacity(count: number): Float32Array {
    const needed = count * FLUID_PUFF_STRIDE_FLOATS;
    if (this.emitStaging.length < needed) {
      this.emitStaging = new Float32Array(needed);
    }
    return this.emitStaging;
  }

  private writeParams(dt: number, emitterCount: number): void {
    const { nx, ny, nz, minX, maxX, minY, maxY, minZ, maxZ } = this.config;
    const spanX = Math.max(1e-3, maxX - minX);
    const spanY = Math.max(1e-3, maxY - minY);
    const spanZ = Math.max(1e-3, maxZ - minZ);
    const avgCell = (spanX / nx + spanY / ny + spanZ / nz) / 3;
    const activeSpan = Math.min(this.emittedTotal, this.maxPuffs);

    const u32 = new Uint32Array(this.paramsData, 0, 8);
    const f32 = new Float32Array(this.paramsData, 32, 16);

    u32[0] = nx >>> 0;
    u32[1] = ny >>> 0;
    u32[2] = nz >>> 0;
    u32[3] = emitterCount >>> 0;
    u32[4] = this.maxPuffs >>> 0;
    u32[5] = this.obstacleCount >>> 0;
    u32[6] = activeSpan >>> 0;
    u32[7] = 0;

    // minBounds (xyz, dt)
    f32[0] = minX;
    f32[1] = minY;
    f32[2] = minZ;
    f32[3] = dt;

    // maxBounds (xyz, simTime)
    f32[4] = maxX;
    f32[5] = maxY;
    f32[6] = maxZ;
    f32[7] = this.simTime;

    // invSize (1/span, avgCell)
    f32[8] = 1 / spanX;
    f32[9] = 1 / spanY;
    f32[10] = 1 / spanZ;
    f32[11] = avgCell;

    // sunDir (unit xyz, groundZ = 0.0)
    f32[12] = this.sunDir[0];
    f32[13] = this.sunDir[1];
    f32[14] = this.sunDir[2];
    f32[15] = 0.0;

    this.device.queue.writeBuffer(this.paramsBuf, 0, this.paramsData);
  }

  private dispatchStampObstacles(): void {
    const gx = Math.ceil(this.config.nx / FLUID_GRID_WORKGROUP);
    const gy = Math.ceil(this.config.ny / FLUID_GRID_WORKGROUP);
    const gz = Math.ceil(this.config.nz / FLUID_GRID_WORKGROUP);

    const encoder = this.device.createCommandEncoder({ label: 'fluid-stamp-obstacles' });
    const pass = encoder.beginComputePass({ label: 'fluid-stamp-pass' });
    pass.setPipeline(this.stampObstaclesPipeline);
    pass.setBindGroup(0, this.stampBG_A);
    pass.dispatchWorkgroups(gx, gy, gz);
    pass.setBindGroup(0, this.stampBG_B);
    pass.dispatchWorkgroups(gx, gy, gz);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  /**
   * Stamps up to 128 solid standing building boxes into the 3D fluid grid obstacle mask
   * so pyroclastic dust and black soot smoke wrap around buildings and roll down street canyons.
   */
  setObstacleBoxes(boxes: DebrisObstacleBox[]): void {
    if (this.destroyed) return;
    const count = Math.min(boxes.length, MAX_FLUID_OBSTACLES);
    this.obstacleCount = count;

    if (count > 0) {
      for (let i = 0; i < count; i++) {
        const b = boxes[i];
        const off = i * FLUID_OBSTACLE_STRIDE_FLOATS;
        this.obstacleStaging[off + 0] = b.minX;
        this.obstacleStaging[off + 1] = b.minY;
        this.obstacleStaging[off + 2] = b.minZ;
        this.obstacleStaging[off + 3] = 0;
        this.obstacleStaging[off + 4] = b.maxX;
        this.obstacleStaging[off + 5] = b.maxY;
        this.obstacleStaging[off + 6] = b.maxZ;
        this.obstacleStaging[off + 7] = 0;
      }
      this.device.queue.writeBuffer(
        this.obstaclesBuf,
        0,
        this.obstacleStaging.subarray(0, count * FLUID_OBSTACLE_STRIDE_FLOATS) as BufferSource,
      );
    }

    this.writeParams(1 / 60, this.pendingEmitterCount);
    this.dispatchStampObstacles();
  }

  /**
   * Queues up to 32 FluidEmitters to be injected into the 3D velocity & scalar fields on the next step().
   */
  injectEmitters(emitters: FluidEmitter[]): void {
    if (this.destroyed || emitters.length === 0) return;
    this.hasFluidActivity = true;

    for (let i = 0; i < emitters.length && this.pendingEmitterCount < MAX_FLUID_EMITTERS; i++) {
      const em = emitters[i];
      const off = this.pendingEmitterCount * FLUID_EMITTER_STRIDE_FLOATS;
      this.emitterStaging[off + 0] = em.pos[0];
      this.emitterStaging[off + 1] = em.pos[1];
      this.emitterStaging[off + 2] = em.pos[2];
      this.emitterStaging[off + 3] = Math.max(0.25, em.radius);

      this.emitterStaging[off + 4] = em.vel[0];
      this.emitterStaging[off + 5] = em.vel[1];
      this.emitterStaging[off + 6] = em.vel[2];
      this.emitterStaging[off + 7] = em.radialSpeed;

      this.emitterStaging[off + 8] = Math.max(0, em.dust);
      this.emitterStaging[off + 9] = Math.max(0, em.fire);
      this.emitterStaging[off + 10] = Math.max(0, em.soot);
      this.emitterStaging[off + 11] = 0;

      this.pendingEmitterCount++;
    }
  }

  /**
   * Packs newly spawned dust/fireball/soot puffs into the ring buffer and uploads only the written slice(s)
   * to the shared zero-copy GPU puffBuffer.
   */
  emitPuffs(spawns: FluidPuffSpawn[]): void {
    if (this.destroyed || spawns.length === 0) return;
    this.hasFluidActivity = true;

    let srcStart = 0;
    let count = spawns.length;
    if (count > this.maxPuffs) {
      srcStart = count - this.maxPuffs;
      count = this.maxPuffs;
      this.writeHead = 0;
    }

    const firstCount = Math.min(count, this.maxPuffs - this.writeHead);
    const secondCount = count - firstCount;
    const staging = this.ensureStagingCapacity(Math.max(firstCount, secondCount));

    // Segment 1: [writeHead .. writeHead + firstCount - 1]
    for (let i = 0; i < firstCount; i++) {
      const sp = spawns[srcStart + i];
      const slot = this.writeHead + i;
      packFluidPuff(sp, staging, i * FLUID_PUFF_STRIDE_FLOATS);
      this.slotExpireTime[slot] = sp.radius > 0 && sp.life > 0 ? this.simTime + sp.life : 0;
    }
    this.device.queue.writeBuffer(
      this.puffBuffer,
      this.writeHead * FLUID_PUFF_STRIDE_BYTES,
      staging.subarray(0, firstCount * FLUID_PUFF_STRIDE_FLOATS) as BufferSource,
    );

    // Segment 2 (wrapped): [0 .. secondCount - 1]
    if (secondCount > 0) {
      for (let i = 0; i < secondCount; i++) {
        const sp = spawns[srcStart + firstCount + i];
        packFluidPuff(sp, staging, i * FLUID_PUFF_STRIDE_FLOATS);
        this.slotExpireTime[i] = sp.radius > 0 && sp.life > 0 ? this.simTime + sp.life : 0;
      }
      this.device.queue.writeBuffer(
        this.puffBuffer,
        0,
        staging.subarray(0, secondCount * FLUID_PUFF_STRIDE_FLOATS) as BufferSource,
      );
    }

    this.writeHead = (this.writeHead + count) % this.maxPuffs;
    this.emittedTotal += spawns.length;
  }

  /**
   * Runs one full GPU fluid step:
   *   inject_and_forces -> advect_grid -> divergence -> 6x jacobi_pressure -> project_vel -> advect_puffs.
   */
  step(dt: number): void {
    if (this.destroyed || !this.hasFluidActivity) return;

    const clampedDt = Math.max(1 / 240, Math.min(1 / 20, dt));
    this.simTime += clampedDt;

    const emitterCount = this.pendingEmitterCount;
    if (emitterCount > 0) {
      this.device.queue.writeBuffer(
        this.emittersBuf,
        0,
        this.emitterStaging.subarray(0, emitterCount * FLUID_EMITTER_STRIDE_FLOATS) as BufferSource,
      );
      this.pendingEmitterCount = 0;
    }

    this.writeParams(clampedDt, emitterCount);

    const gx = Math.ceil(this.config.nx / FLUID_GRID_WORKGROUP);
    const gy = Math.ceil(this.config.ny / FLUID_GRID_WORKGROUP);
    const gz = Math.ceil(this.config.nz / FLUID_GRID_WORKGROUP);
    const activeSpan = Math.min(this.emittedTotal, this.maxPuffs);
    const puffGroups = activeSpan > 0 ? Math.ceil(activeSpan / FLUID_PUFF_WORKGROUP_SIZE) : 0;

    const encoder = this.device.createCommandEncoder({ label: 'fluid-step' });
    const wantTimestamp =
      this.hasTimestamps &&
      !this.timestampReadPending &&
      this.querySet !== null &&
      this.timestampResolveBuf !== null &&
      this.timestampReadBuf !== null;

    const passDesc: GPUComputePassDescriptor = wantTimestamp
      ? {
          label: 'fluid-compute-pass',
          timestampWrites: {
            querySet: this.querySet!,
            beginningOfPassWriteIndex: 0,
            endOfPassWriteIndex: 1,
          },
        }
      : { label: 'fluid-compute-pass' };

    const pass = encoder.beginComputePass(passDesc);

    // Pass 1: inject emitters, thermal buoyancy, dust settling, fire -> soot cooling
    pass.setPipeline(this.injectForcesPipeline);
    pass.setBindGroup(0, this.injectBG);
    pass.dispatchWorkgroups(gx, gy, gz);

    // Pass 2: semi-Lagrangian trilinear advection + vorticity curl swirl
    pass.setPipeline(this.advectGridPipeline);
    pass.setBindGroup(0, this.advectBG);
    pass.dispatchWorkgroups(gx, gy, gz);

    // Pass 3a: divergence
    pass.setPipeline(this.divergencePipeline);
    pass.setBindGroup(0, this.divBG);
    pass.dispatchWorkgroups(gx, gy, gz);

    // Pass 3b: 6x Jacobi pressure solve (ping-pong scalA <-> scalB, ending in scalA)
    pass.setPipeline(this.jacobiPipeline);
    for (let it = 0; it < FLUID_JACOBI_ITERATIONS; it++) {
      pass.setBindGroup(0, (it & 1) === 0 ? this.jacobiBG_AB : this.jacobiBG_BA);
      pass.dispatchWorkgroups(gx, gy, gz);
    }

    // Pass 3c: divergence-free velocity projection & solid boundary enforcement
    pass.setPipeline(this.projectVelPipeline);
    pass.setBindGroup(0, this.projectBG);
    pass.dispatchWorkgroups(gx, gy, gz);

    // Pass 4: advect volumetric puffs + 4-step sun self-shadowing
    if (puffGroups > 0) {
      pass.setPipeline(this.advectPuffsPipeline);
      pass.setBindGroup(0, this.puffBG);
      pass.dispatchWorkgroups(puffGroups);
    }

    pass.end();

    if (wantTimestamp) {
      encoder.resolveQuerySet(this.querySet!, 0, 2, this.timestampResolveBuf!, 0);
      encoder.copyBufferToBuffer(this.timestampResolveBuf!, 0, this.timestampReadBuf!, 0, 16);
    }

    this.device.queue.submit([encoder.finish()]);

    if (wantTimestamp && this.timestampReadBuf) {
      this.timestampReadPending = true;
      const readBuf = this.timestampReadBuf;
      readBuf
        .mapAsync(GPUMapMode.READ)
        .then(() => {
          if (this.destroyed) {
            try {
              readBuf.unmap();
            } catch {
              // ignore unmap after destroy
            }
            return;
          }
          const times = new BigUint64Array(readBuf.getMappedRange());
          const deltaNs = times[1] >= times[0] ? times[1] - times[0] : 0n;
          this.lastGpuFluidMs = Number(deltaNs) * 1e-6;
          readBuf.unmap();
        })
        .catch(() => {
          // ignore readback failure on destroy / device lost
        })
        .finally(() => {
          this.timestampReadPending = false;
        });
    }
  }

  /**
   * Clears the 3D fluid grid, queued emitters, obstacle mask, and all puff slots cleanly.
   */
  reset(): void {
    if (this.destroyed) return;

    const prevSpan = Math.min(this.emittedTotal, this.maxPuffs);
    const encoder = this.device.createCommandEncoder({ label: 'fluid-reset' });
    const canClear = typeof encoder.clearBuffer === 'function';

    if (canClear) {
      encoder.clearBuffer(this.velABuf);
      encoder.clearBuffer(this.velBBuf);
      encoder.clearBuffer(this.scalABuf);
      encoder.clearBuffer(this.scalBBuf);
      encoder.clearBuffer(this.divBuf);
      if (prevSpan > 0) {
        encoder.clearBuffer(this.puffBuffer, 0, prevSpan * FLUID_PUFF_STRIDE_BYTES);
      }
      this.device.queue.submit([encoder.finish()]);
    } else {
      if (prevSpan > 0) {
        const zeros = new Float32Array(prevSpan * FLUID_PUFF_STRIDE_FLOATS);
        this.device.queue.writeBuffer(this.puffBuffer, 0, zeros as BufferSource);
      }
      const zeroGrid = new Float32Array(this.gridVoxels * 4);
      this.device.queue.writeBuffer(this.velABuf, 0, zeroGrid as BufferSource);
      this.device.queue.writeBuffer(this.velBBuf, 0, zeroGrid as BufferSource);
      this.device.queue.writeBuffer(this.scalABuf, 0, zeroGrid as BufferSource);
      this.device.queue.writeBuffer(this.scalBBuf, 0, zeroGrid as BufferSource);
      const zeroDiv = new Float32Array(this.gridVoxels);
      this.device.queue.writeBuffer(this.divBuf, 0, zeroDiv as BufferSource);
    }

    if (prevSpan > 0) {
      this.slotExpireTime.fill(0, 0, prevSpan);
    }

    this.writeHead = 0;
    this.emittedTotal = 0;
    this.pendingEmitterCount = 0;
    this.obstacleCount = 0;
    this.simTime = 0;
    this.hasFluidActivity = false;
    this.lastGpuFluidMs = 0;

    this.writeParams(1 / 60, 0);
    this.dispatchStampObstacles();
  }

  getStats(): FluidStats {
    const span = Math.min(this.emittedTotal, this.maxPuffs);
    let activePuffsEstimate = 0;
    const now = this.simTime;
    for (let i = 0; i < span; i++) {
      if (this.slotExpireTime[i] > now) {
        activePuffsEstimate++;
      }
    }
    return {
      gridVoxels: this.gridVoxels,
      maxPuffs: this.maxPuffs,
      activePuffsEstimate,
      emittedTotal: this.emittedTotal,
      gpuFluidMs: this.lastGpuFluidMs,
    };
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;

    if (this.ownsPuffBuffer) {
      this.puffBuffer.destroy();
    }
    this.paramsBuf.destroy();
    this.velABuf.destroy();
    this.velBBuf.destroy();
    this.scalABuf.destroy();
    this.scalBBuf.destroy();
    this.divBuf.destroy();
    this.emittersBuf.destroy();
    this.obstaclesBuf.destroy();

    if (this.querySet) this.querySet.destroy();
    if (this.timestampResolveBuf) this.timestampResolveBuf.destroy();
    if (this.timestampReadBuf) this.timestampReadBuf.destroy();
  }
}
