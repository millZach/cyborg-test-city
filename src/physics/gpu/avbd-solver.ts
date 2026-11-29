// Custom WebGPU Breakable-Bond AVBD Rigid-Body Physics Solver (Milestone 1)
// Zero-copy GPU body buffer, spatial hash broadphase, OBB + Voronoi convex hull +
// deformable heightfield narrowphase, substepped 6-DOF Block-Jacobi AVBD solver,
// and support-graph sleep with zero-floating auto-wake.

import {
  BODY_STRIDE_BYTES,
  BODY_STRIDE_FLOATS,
  B_ANG_X,
  B_ANG_Y,
  B_ANG_Z,
  B_FLAGS,
  B_FRICTION,
  B_HALF_X,
  B_HALF_Y,
  B_HALF_Z,
  B_INV_I_X,
  B_INV_I_Y,
  B_INV_I_Z,
  B_INV_MASS,
  B_POS_X,
  B_POS_Y,
  B_POS_Z,
  B_PREV_POS_X,
  B_PREV_POS_Y,
  B_PREV_POS_Z,
  B_PREV_QUAT_W,
  B_PREV_QUAT_X,
  B_PREV_QUAT_Y,
  B_PREV_QUAT_Z,
  B_QUAT_W,
  B_QUAT_X,
  B_QUAT_Y,
  B_QUAT_Z,
  B_RESTITUTION,
  B_SHAPE_ID,
  B_SLEEP_TIMER,
  B_VEL_X,
  B_VEL_Y,
  B_VEL_Z,
  BodyFlag,
  GRAVITY_Z,
  SHAPE_OBB,
  type BlastImpulse,
  type BodySpawn,
  type HeightfieldConfig,
  type PackedHullLibrary,
  type SolverConfig,
  type SolverStats,
  type Vec3,
  type WakeVolume,
} from '../types.ts';
import { computeBodyInvInertia } from '../shapes.ts';
import type { DeformableHeightfield } from '../heightfield.ts';

import broadphaseWgsl from './broadphase.wgsl?raw';
import narrowphaseWgsl from './narrowphase.wgsl?raw';
import solveAvbdWgsl from './solve_avbd.wgsl?raw';
import sleepWgsl from './sleep.wgsl?raw';

export const HASH_TABLE_SIZE = 65536;
export const MAX_CELL_BODIES = 24;
export const MAX_BODY_CONTACTS = 20;
export const CONTACT_STRIDE_BYTES = 80; // 5 x vec4
export const AUX_HEADER_SIZE = 16;
export const SIM_PARAMS_STRIDE_BYTES = 256; // WebGPU minUniformBufferOffsetAlignment

// Scratch 4-byte view for exact f32 <-> u32 bitcasting on CPU
const _bitBuf = new ArrayBuffer(4);
const _bitF32 = new Float32Array(_bitBuf);
const _bitU32 = new Uint32Array(_bitBuf);

export function u32ToF32Bits(u: number): number {
  _bitU32[0] = u >>> 0;
  return _bitF32[0];
}

export function f32ToU32Bits(f: number): number {
  _bitF32[0] = f;
  return _bitU32[0] >>> 0;
}

/**
 * Packs a single BodySpawn into a 32-float (128-byte) slice matching types.ts and WGSL `struct Body`.
 */
export function packBody(
  spawn: BodySpawn,
  out: Float32Array,
  offsetFloats: number,
  hulls?: PackedHullLibrary,
): void {
  const mass = spawn.mass;
  const isStatic = mass <= 0 || ((spawn.flags ?? 0) & (BodyFlag.Static | BodyFlag.Kinematic)) !== 0;
  const invMass = isStatic ? 0 : 1 / mass;

  let qx = spawn.quat ? spawn.quat[0] : 0;
  let qy = spawn.quat ? spawn.quat[1] : 0;
  let qz = spawn.quat ? spawn.quat[2] : 0;
  let qw = spawn.quat ? spawn.quat[3] : 1;
  const qLen = Math.hypot(qx, qy, qz, qw);
  if (qLen > 1e-8) {
    qx /= qLen;
    qy /= qLen;
    qz /= qLen;
    qw /= qLen;
  } else {
    qx = 0;
    qy = 0;
    qz = 0;
    qw = 1;
  }

  const vx = spawn.vel ? spawn.vel[0] : 0;
  const vy = spawn.vel ? spawn.vel[1] : 0;
  const vz = spawn.vel ? spawn.vel[2] : 0;

  const wx = spawn.angVel ? spawn.angVel[0] : 0;
  const wy = spawn.angVel ? spawn.angVel[1] : 0;
  const wz = spawn.angVel ? spawn.angVel[2] : 0;

  const shapeId = (spawn.shapeId ?? SHAPE_OBB) >>> 0;
  let flags = (spawn.flags ?? BodyFlag.None) >>> 0;
  if (mass <= 0) {
    flags = (flags | BodyFlag.Static) >>> 0;
  }

  let invI: Vec3;
  if (isStatic) {
    invI = [0, 0, 0];
  } else if (hulls) {
    invI = computeBodyInvInertia(spawn.halfExtents, mass, shapeId, hulls);
  } else {
    // Analytic solid box inverse inertia fallback when hulls library is omitted
    const hx = Math.max(spawn.halfExtents[0], 1e-4);
    const hy = Math.max(spawn.halfExtents[1], 1e-4);
    const hz = Math.max(spawn.halfExtents[2], 1e-4);
    const k = mass / 3; // I = (1/12)*m*( (2y)^2 + (2z)^2 ) = (1/3)*m*(y^2 + z^2)
    invI = [
      1 / (k * (hy * hy + hz * hz)),
      1 / (k * (hx * hx + hz * hz)),
      1 / (k * (hx * hx + hy * hy)),
    ];
  }

  const friction = spawn.friction ?? 0.65;
  const restitution = spawn.restitution ?? 0.08;

  out[offsetFloats + B_POS_X] = spawn.pos[0];
  out[offsetFloats + B_POS_Y] = spawn.pos[1];
  out[offsetFloats + B_POS_Z] = spawn.pos[2];
  out[offsetFloats + B_INV_MASS] = invMass;

  out[offsetFloats + B_QUAT_X] = qx;
  out[offsetFloats + B_QUAT_Y] = qy;
  out[offsetFloats + B_QUAT_Z] = qz;
  out[offsetFloats + B_QUAT_W] = qw;

  out[offsetFloats + B_VEL_X] = vx;
  out[offsetFloats + B_VEL_Y] = vy;
  out[offsetFloats + B_VEL_Z] = vz;
  out[offsetFloats + B_SLEEP_TIMER] = 0;

  out[offsetFloats + B_ANG_X] = wx;
  out[offsetFloats + B_ANG_Y] = wy;
  out[offsetFloats + B_ANG_Z] = wz;
  out[offsetFloats + B_FLAGS] = u32ToF32Bits(flags);

  out[offsetFloats + B_INV_I_X] = invI[0];
  out[offsetFloats + B_INV_I_Y] = invI[1];
  out[offsetFloats + B_INV_I_Z] = invI[2];
  out[offsetFloats + B_FRICTION] = friction;

  out[offsetFloats + B_HALF_X] = spawn.halfExtents[0];
  out[offsetFloats + B_HALF_Y] = spawn.halfExtents[1];
  out[offsetFloats + B_HALF_Z] = spawn.halfExtents[2];
  out[offsetFloats + B_SHAPE_ID] = u32ToF32Bits(shapeId);

  out[offsetFloats + B_PREV_POS_X] = spawn.pos[0];
  out[offsetFloats + B_PREV_POS_Y] = spawn.pos[1];
  out[offsetFloats + B_PREV_POS_Z] = spawn.pos[2];
  out[offsetFloats + B_RESTITUTION] = restitution;

  out[offsetFloats + B_PREV_QUAT_X] = qx;
  out[offsetFloats + B_PREV_QUAT_Y] = qy;
  out[offsetFloats + B_PREV_QUAT_Z] = qz;
  out[offsetFloats + B_PREV_QUAT_W] = qw;
}

export function unpackBodyFlags(buf: Float32Array, offsetFloats: number): number {
  return f32ToU32Bits(buf[offsetFloats + B_FLAGS]);
}

export function unpackBodyShapeId(buf: Float32Array, offsetFloats: number): number {
  return f32ToU32Bits(buf[offsetFloats + B_SHAPE_ID]);
}

export interface PackedHullBlob {
  data: Uint32Array;
  headersOff: number;
  vertsOff: number;
  planesOff: number;
  metaOff: number;
  indicesOff: number;
  hullCount: number;
}

/**
 * Concatenates all 5 PackedHullLibrary arrays into a single u32 GPU storage buffer
 * so narrowphase/sleep stay within WebGPU's 8-storage-buffer-per-stage default limit.
 */
export function packHullLibraryBlob(hulls: PackedHullLibrary): PackedHullBlob {
  const headersLen = Math.max(4, hulls.headers.length);
  const vertsLen = Math.max(4, hulls.verts.length);
  const planesLen = Math.max(4, hulls.facePlanes.length);
  const metaLen = Math.max(4, hulls.faceMeta.length);
  const indicesLen = Math.max(4, hulls.faceVertIndices.length);

  const headersOff = 0;
  const vertsOff = headersOff + headersLen;
  const planesOff = vertsOff + vertsLen;
  const metaOff = planesOff + planesLen;
  const indicesOff = metaOff + metaLen;
  const totalWords = indicesOff + indicesLen;

  const data = new Uint32Array(totalWords);
  data.set(hulls.headers, headersOff);

  const vertsAsU32 = new Uint32Array(hulls.verts.buffer, hulls.verts.byteOffset, hulls.verts.length);
  data.set(vertsAsU32, vertsOff);

  const planesAsU32 = new Uint32Array(
    hulls.facePlanes.buffer,
    hulls.facePlanes.byteOffset,
    hulls.facePlanes.length,
  );
  data.set(planesAsU32, planesOff);

  data.set(hulls.faceMeta, metaOff);
  data.set(hulls.faceVertIndices, indicesOff);

  return {
    data,
    headersOff,
    vertsOff,
    planesOff,
    metaOff,
    indicesOff,
    hullCount: hulls.templates.length,
  };
}

export const WGSL_SOURCES = {
  broadphase: broadphaseWgsl,
  narrowphase: narrowphaseWgsl,
  solveAvbd: solveAvbdWgsl,
  sleep: sleepWgsl,
} as const;

export interface GpuAvbdSolverOptions {
  device: GPUDevice;
  bodyBuffer?: GPUBuffer;
  hulls: PackedHullLibrary;
  heightfield: DeformableHeightfield;
  config: SolverConfig;
}

export class GpuAvbdSolver {
  readonly device: GPUDevice;
  readonly bodyBuffer: GPUBuffer;
  readonly maxBodies: number;
  bodyCount = 0;

  private readonly ownsBodyBuffer: boolean;
  private readonly hulls: PackedHullLibrary;
  private readonly hullBlob: PackedHullBlob;
  private readonly maxContacts: number;
  private readonly substeps: number;
  private readonly iterations: number;
  private readonly cellSize: number;
  private readonly sleepLinThresh: number;
  private readonly sleepAngThresh: number;
  private readonly sleepTime: number;
  private hfConfig: HeightfieldConfig;

  // GPU Buffers
  private readonly simParamsBuf: GPUBuffer;
  private readonly simParamsData: ArrayBuffer;
  private readonly actionParamsBuf: GPUBuffer;
  private readonly bodyAabbsBuf: GPUBuffer;
  private readonly hashGridBuf: GPUBuffer;
  private readonly hullDataBuf: GPUBuffer;
  private readonly heightfieldBuf: GPUBuffer;
  private readonly contactsBuf: GPUBuffer;
  private readonly bodyContactListBuf: GPUBuffer;
  private readonly contactAuxBuf: GPUBuffer;
  private readonly poseReadBuf: GPUBuffer;
  private readonly inertialTargetsBuf: GPUBuffer;
  private readonly indirectArgsBuf: GPUBuffer;
  private readonly statsBuf: GPUBuffer;
  private readonly statsReadBuf: GPUBuffer;

  // Optional GPU timestamp query resources
  private readonly hasTimestamps: boolean;
  private readonly querySet: GPUQuerySet | null = null;
  private readonly timestampResolveBuf: GPUBuffer | null = null;
  private readonly timestampReadBuf: GPUBuffer | null = null;
  private timestampReadPending = false;
  private lastGpuPhysicsMs = 0;
  private lastCpuStepMs = 0;
  private stepCount = 0;

  // Pipelines
  private readonly clearGridPipeline: GPUComputePipeline;
  private readonly insertBodiesPipeline: GPUComputePipeline;
  private readonly narrowphaseHfPipeline: GPUComputePipeline;
  private readonly narrowphasePairsPipeline: GPUComputePipeline;
  private readonly prepareIndirectPipeline: GPUComputePipeline;
  private readonly integratePredictPipeline: GPUComputePipeline;
  private readonly solvePrimalPipeline: GPUComputePipeline;
  private readonly syncPosesPipeline: GPUComputePipeline;
  private readonly updateDualPipeline: GPUComputePipeline;
  private readonly deriveVelPipeline: GPUComputePipeline;
  private readonly wakeBoxPipeline: GPUComputePipeline;
  private readonly applyBlastPipeline: GPUComputePipeline;
  private readonly updateSleepPipeline: GPUComputePipeline;
  private readonly clearStatsPipeline: GPUComputePipeline;
  private readonly computeStatsPipeline: GPUComputePipeline;

  // Bind Groups
  private readonly broadphaseBG: GPUBindGroup;
  private readonly narrowphaseBG: GPUBindGroup;
  private readonly solveBG: GPUBindGroup;
  private readonly indirectBG: GPUBindGroup;
  private readonly sleepBG: GPUBindGroup;

  // Async readback serialization
  private statsReadChain: Promise<SolverStats> = Promise.resolve({
    bodyCount: 0,
    activeCount: 0,
    sleepingCount: 0,
    staticCount: 0,
    contactCount: 0,
    nanCount: 0,
    gpuPhysicsMs: 0,
    cpuStepMs: 0,
    stepCount: 0,
  });
  private bodyReadChain: Promise<void> = Promise.resolve();
  private destroyed = false;

  constructor(opts: GpuAvbdSolverOptions) {
    this.device = opts.device;
    this.hulls = opts.hulls;
    this.maxBodies = Math.max(1, opts.config.maxBodies);
    this.substeps = Math.max(1, Math.min(8, opts.config.substeps ?? 4));
    this.iterations = Math.max(1, Math.min(16, opts.config.iterations ?? 4));
    this.cellSize = opts.config.cellSize ?? 1.15;
    this.sleepLinThresh = opts.config.sleepLinearThreshold ?? 0.32;
    this.sleepAngThresh = opts.config.sleepAngularThreshold ?? 0.65;
    this.sleepTime = opts.config.sleepTime ?? 0.55;
    this.hfConfig = { ...opts.heightfield.config };
    this.maxContacts = Math.min(262144, Math.max(32768, this.maxBodies * 16));

    // Zero-copy body buffer: use caller-provided GPUBuffer (e.g. Three.js StorageInstancedBufferAttribute) if given
    if (opts.bodyBuffer) {
      this.bodyBuffer = opts.bodyBuffer;
      this.ownsBodyBuffer = false;
    } else {
      this.bodyBuffer = this.device.createBuffer({
        label: 'avbd-bodies',
        size: this.maxBodies * BODY_STRIDE_BYTES,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      });
      this.ownsBodyBuffer = true;
    }

    // Uniform buffers (substeps slots of 256 bytes each for dynamic uniform offset)
    this.simParamsData = new ArrayBuffer(this.substeps * SIM_PARAMS_STRIDE_BYTES);
    this.simParamsBuf = this.device.createBuffer({
      label: 'avbd-sim-params',
      size: this.simParamsData.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.actionParamsBuf = this.device.createBuffer({
      label: 'avbd-action-params',
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // Broadphase & spatial hash buffers
    this.bodyAabbsBuf = this.device.createBuffer({
      label: 'avbd-body-aabbs',
      size: this.maxBodies * 32,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const hashGridWords = HASH_TABLE_SIZE * (1 + MAX_CELL_BODIES);
    this.hashGridBuf = this.device.createBuffer({
      label: 'avbd-hash-grid',
      size: hashGridWords * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    // Packed convex hull library buffer
    this.hullBlob = packHullLibraryBlob(opts.hulls);
    this.hullDataBuf = this.device.createBuffer({
      label: 'avbd-hull-data',
      size: Math.max(16, this.hullBlob.data.byteLength),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.hullDataBuf, 0, this.hullBlob.data as BufferSource);

    // Heightfield buffer
    const hfBytes = opts.heightfield.heights.byteLength;
    this.heightfieldBuf = this.device.createBuffer({
      label: 'avbd-heightfield',
      size: Math.max(16, hfBytes),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.uploadHeightfield(opts.heightfield);

    // Contacts & per-body contact incidence lists
    this.contactsBuf = this.device.createBuffer({
      label: 'avbd-contacts',
      size: this.maxContacts * CONTACT_STRIDE_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.bodyContactListBuf = this.device.createBuffer({
      label: 'avbd-body-contact-list',
      size: this.maxBodies * MAX_BODY_CONTACTS * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const auxWords = AUX_HEADER_SIZE + this.maxBodies * 2;
    this.contactAuxBuf = this.device.createBuffer({
      label: 'avbd-contact-aux',
      size: auxWords * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    // Solver pose snapshot, inertial targets, and indirect dispatch buffer
    this.poseReadBuf = this.device.createBuffer({
      label: 'avbd-pose-read',
      size: this.maxBodies * 32,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.inertialTargetsBuf = this.device.createBuffer({
      label: 'avbd-inertial-targets',
      size: this.maxBodies * 32,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.indirectArgsBuf = this.device.createBuffer({
      label: 'avbd-indirect-args',
      size: 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
    });

    // Tiny 64-byte stats reduction & readback buffers
    this.statsBuf = this.device.createBuffer({
      label: 'avbd-stats',
      size: 64,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    this.statsReadBuf = this.device.createBuffer({
      label: 'avbd-stats-read',
      size: 64,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    // Optional GPU timestamp queries
    this.hasTimestamps = this.device.features.has('timestamp-query');
    if (this.hasTimestamps) {
      this.querySet = this.device.createQuerySet({
        label: 'avbd-timestamps',
        type: 'timestamp',
        count: 2,
      });
      this.timestampResolveBuf = this.device.createBuffer({
        label: 'avbd-ts-resolve',
        size: 16,
        usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
      });
      this.timestampReadBuf = this.device.createBuffer({
        label: 'avbd-ts-read',
        size: 16,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
    }

    // Compile WGSL Shader Modules
    const broadphaseMod = this.device.createShaderModule({ label: 'broadphase.wgsl', code: broadphaseWgsl });
    const narrowphaseMod = this.device.createShaderModule({ label: 'narrowphase.wgsl', code: narrowphaseWgsl });
    const solveMod = this.device.createShaderModule({ label: 'solve_avbd.wgsl', code: solveAvbdWgsl });
    const sleepMod = this.device.createShaderModule({ label: 'sleep.wgsl', code: sleepWgsl });

    // Explicit Bind Group Layouts (allows sharing one bind group across all entry points per module)
    const broadphaseBGL = this.device.createBindGroupLayout({
      label: 'avbd-broadphase-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    const narrowphaseBGL = this.device.createBindGroupLayout({
      label: 'avbd-narrowphase-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    const solveBGL = this.device.createBindGroupLayout({
      label: 'avbd-solve-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      ],
    });
    const indirectBGL = this.device.createBindGroupLayout({
      label: 'avbd-indirect-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    const sleepBGL = this.device.createBindGroupLayout({
      label: 'avbd-sleep-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });

    const broadphasePL = this.device.createPipelineLayout({ bindGroupLayouts: [broadphaseBGL] });
    const narrowphasePL = this.device.createPipelineLayout({ bindGroupLayouts: [narrowphaseBGL] });
    const solvePL = this.device.createPipelineLayout({ bindGroupLayouts: [solveBGL] });
    const prepareIndirectPL = this.device.createPipelineLayout({ bindGroupLayouts: [solveBGL, indirectBGL] });
    const sleepPL = this.device.createPipelineLayout({ bindGroupLayouts: [sleepBGL] });

    // Create Compute Pipelines
    this.clearGridPipeline = this.device.createComputePipeline({
      label: 'clear_grid',
      layout: broadphasePL,
      compute: { module: broadphaseMod, entryPoint: 'clear_grid' },
    });
    this.insertBodiesPipeline = this.device.createComputePipeline({
      label: 'insert_bodies',
      layout: broadphasePL,
      compute: { module: broadphaseMod, entryPoint: 'insert_bodies' },
    });

    this.narrowphaseHfPipeline = this.device.createComputePipeline({
      label: 'narrowphase_hf',
      layout: narrowphasePL,
      compute: { module: narrowphaseMod, entryPoint: 'narrowphase_hf' },
    });
    this.narrowphasePairsPipeline = this.device.createComputePipeline({
      label: 'narrowphase_pairs',
      layout: narrowphasePL,
      compute: { module: narrowphaseMod, entryPoint: 'narrowphase_pairs' },
    });

    this.prepareIndirectPipeline = this.device.createComputePipeline({
      label: 'prepare_indirect',
      layout: prepareIndirectPL,
      compute: { module: solveMod, entryPoint: 'prepare_indirect' },
    });
    this.integratePredictPipeline = this.device.createComputePipeline({
      label: 'integrate_predict',
      layout: solvePL,
      compute: { module: solveMod, entryPoint: 'integrate_predict' },
    });
    this.solvePrimalPipeline = this.device.createComputePipeline({
      label: 'solve_primal',
      layout: solvePL,
      compute: { module: solveMod, entryPoint: 'solve_primal' },
    });
    this.syncPosesPipeline = this.device.createComputePipeline({
      label: 'sync_poses',
      layout: solvePL,
      compute: { module: solveMod, entryPoint: 'sync_poses' },
    });
    this.updateDualPipeline = this.device.createComputePipeline({
      label: 'update_dual',
      layout: solvePL,
      compute: { module: solveMod, entryPoint: 'update_dual' },
    });
    this.deriveVelPipeline = this.device.createComputePipeline({
      label: 'derive_velocities',
      layout: solvePL,
      compute: { module: solveMod, entryPoint: 'derive_velocities' },
    });

    this.wakeBoxPipeline = this.device.createComputePipeline({
      label: 'wake_box',
      layout: sleepPL,
      compute: { module: sleepMod, entryPoint: 'wake_box' },
    });
    this.applyBlastPipeline = this.device.createComputePipeline({
      label: 'apply_blast',
      layout: sleepPL,
      compute: { module: sleepMod, entryPoint: 'apply_blast' },
    });
    this.updateSleepPipeline = this.device.createComputePipeline({
      label: 'update_sleep',
      layout: sleepPL,
      compute: { module: sleepMod, entryPoint: 'update_sleep' },
    });
    this.clearStatsPipeline = this.device.createComputePipeline({
      label: 'clear_stats',
      layout: sleepPL,
      compute: { module: sleepMod, entryPoint: 'clear_stats' },
    });
    this.computeStatsPipeline = this.device.createComputePipeline({
      label: 'compute_stats',
      layout: sleepPL,
      compute: { module: sleepMod, entryPoint: 'compute_stats' },
    });

    // Create Bind Groups (binding 0 size = 128 bytes per dynamic slice)
    const simSlice = { buffer: this.simParamsBuf, offset: 0, size: 128 };
    this.broadphaseBG = this.device.createBindGroup({
      label: 'avbd-broadphase-bg',
      layout: broadphaseBGL,
      entries: [
        { binding: 0, resource: simSlice },
        { binding: 1, resource: { buffer: this.bodyBuffer } },
        { binding: 2, resource: { buffer: this.bodyAabbsBuf } },
        { binding: 3, resource: { buffer: this.hashGridBuf } },
        { binding: 4, resource: { buffer: this.contactAuxBuf } },
      ],
    });
    this.narrowphaseBG = this.device.createBindGroup({
      label: 'avbd-narrowphase-bg',
      layout: narrowphaseBGL,
      entries: [
        { binding: 0, resource: simSlice },
        { binding: 1, resource: { buffer: this.bodyBuffer } },
        { binding: 2, resource: { buffer: this.bodyAabbsBuf } },
        { binding: 3, resource: { buffer: this.hashGridBuf } },
        { binding: 4, resource: { buffer: this.hullDataBuf } },
        { binding: 5, resource: { buffer: this.heightfieldBuf } },
        { binding: 6, resource: { buffer: this.contactsBuf } },
        { binding: 7, resource: { buffer: this.bodyContactListBuf } },
        { binding: 8, resource: { buffer: this.contactAuxBuf } },
      ],
    });
    this.solveBG = this.device.createBindGroup({
      label: 'avbd-solve-bg',
      layout: solveBGL,
      entries: [
        { binding: 0, resource: simSlice },
        { binding: 1, resource: { buffer: this.bodyBuffer } },
        { binding: 2, resource: { buffer: this.poseReadBuf } },
        { binding: 3, resource: { buffer: this.inertialTargetsBuf } },
        { binding: 4, resource: { buffer: this.contactsBuf } },
        { binding: 5, resource: { buffer: this.bodyContactListBuf } },
        { binding: 6, resource: { buffer: this.contactAuxBuf } },
      ],
    });
    this.indirectBG = this.device.createBindGroup({
      label: 'avbd-indirect-bg',
      layout: indirectBGL,
      entries: [
        { binding: 0, resource: { buffer: this.indirectArgsBuf } },
      ],
    });
    this.sleepBG = this.device.createBindGroup({
      label: 'avbd-sleep-bg',
      layout: sleepBGL,
      entries: [
        { binding: 0, resource: simSlice },
        { binding: 1, resource: { buffer: this.actionParamsBuf } },
        { binding: 2, resource: { buffer: this.bodyBuffer } },
        { binding: 3, resource: { buffer: this.bodyAabbsBuf } },
        { binding: 4, resource: { buffer: this.hashGridBuf } },
        { binding: 5, resource: { buffer: this.hullDataBuf } },
        { binding: 6, resource: { buffer: this.heightfieldBuf } },
        { binding: 7, resource: { buffer: this.contactAuxBuf } },
        { binding: 8, resource: { buffer: this.statsBuf } },
      ],
    });

    // Write initial SimParams so wakeBox / applyBlast / readStats work before first step()
    this.writeSimParams(1 / 60);
  }

  private writeSimParams(dt: number): void {
    const subDt = dt / this.substeps;
    const invSubDt = 1 / subDt;
    const hfW = this.hfConfig.width;
    const hfH = this.hfConfig.height;
    const hfExtent = this.hfConfig.extent;
    const hfCellX = (2 * hfExtent) / Math.max(1, hfW - 1);
    const hfCellY = (2 * hfExtent) / Math.max(1, hfH - 1);

    for (let s = 0; s < this.substeps; s++) {
      const byteOff = s * SIM_PARAMS_STRIDE_BYTES;
      const u32 = new Uint32Array(this.simParamsData, byteOff, 32);
      const f32 = new Float32Array(this.simParamsData, byteOff, 32);

      u32[0] = this.bodyCount >>> 0;
      u32[1] = this.maxBodies >>> 0;
      u32[2] = this.maxContacts >>> 0;
      u32[3] = HASH_TABLE_SIZE >>> 0;

      f32[4] = dt;
      f32[5] = subDt;
      f32[6] = invSubDt;
      f32[7] = GRAVITY_Z;

      f32[8] = this.cellSize;
      f32[9] = 1 / this.cellSize;
      u32[10] = hfW >>> 0;
      u32[11] = hfH >>> 0;

      f32[12] = hfExtent;
      f32[13] = 1 / hfCellX;
      f32[14] = 1 / hfCellY;
      f32[15] = hfCellX;

      f32[16] = hfCellY;
      f32[17] = this.sleepLinThresh;
      f32[18] = this.sleepAngThresh;
      f32[19] = this.sleepTime;

      u32[20] = this.hullBlob.headersOff >>> 0;
      u32[21] = this.hullBlob.vertsOff >>> 0;
      u32[22] = this.hullBlob.planesOff >>> 0;
      u32[23] = this.hullBlob.metaOff >>> 0;

      u32[24] = this.hullBlob.indicesOff >>> 0;
      u32[25] = this.hullBlob.hullCount >>> 0;
      u32[26] = s >>> 0;
      u32[27] = 0;

      f32[28] = 0.005; // penSlop
      f32[29] = 2.5;   // betaInit
      f32[30] = 80.0;  // betaMax
      f32[31] = 0.990; // damping
    }

    this.device.queue.writeBuffer(this.simParamsBuf, 0, this.simParamsData);
  }

  /**
   * Appends bodies directly into the GPU bodyBuffer and returns the starting body index.
   */
  addBodies(spawns: BodySpawn[]): number {
    if (this.destroyed || spawns.length === 0) {
      return this.bodyCount;
    }
    const startIdx = this.bodyCount;
    const avail = this.maxBodies - startIdx;
    const count = Math.min(spawns.length, avail);
    if (count <= 0) {
      return startIdx;
    }

    const staging = new Float32Array(count * BODY_STRIDE_FLOATS);
    for (let i = 0; i < count; i++) {
      packBody(spawns[i], staging, i * BODY_STRIDE_FLOATS, this.hulls);
    }

    this.device.queue.writeBuffer(
      this.bodyBuffer,
      startIdx * BODY_STRIDE_BYTES,
      staging as BufferSource,
    );
    this.bodyCount = startIdx + count;
    this.writeSimParams(1 / 60);
    return startIdx;
  }

  /**
   * Clears existing bodies (zeroing old slots so zero-copy instanced renderers hide unused instances)
   * and optionally spawns a fresh batch.
   */
  reset(spawns?: BodySpawn[]): void {
    if (this.destroyed) return;
    const prevCount = this.bodyCount;
    this.bodyCount = 0;
    this.stepCount = 0;

    if (prevCount > 0) {
      const zeros = new Float32Array(prevCount * BODY_STRIDE_FLOATS);
      this.device.queue.writeBuffer(this.bodyBuffer, 0, zeros as BufferSource);
    }

    // Clear global contact counters
    const zeroAux = new Uint32Array(AUX_HEADER_SIZE);
    this.device.queue.writeBuffer(this.contactAuxBuf, 0, zeroAux as BufferSource);

    if (spawns && spawns.length > 0) {
      this.addBodies(spawns);
    } else {
      this.writeSimParams(1 / 60);
    }
  }

  /**
   * Uploads the deformable heightfield array to GPU storage memory.
   */
  uploadHeightfield(hf: DeformableHeightfield): void {
    if (this.destroyed) return;
    this.hfConfig = { ...hf.config };
    this.device.queue.writeBuffer(this.heightfieldBuf, 0, hf.heights as BufferSource);
  }

  /**
   * Immediately wakes all dynamic bodies intersecting the given world-space volume
   * (e.g. a full vertical column above a freshly carved crater).
   */
  wakeBox(vol: WakeVolume): void {
    if (this.destroyed || this.bodyCount === 0) return;
    this.writeSimParams(1 / 60);

    const actionData = new Float32Array([
      vol.minX,
      vol.minY,
      vol.minZ,
      -0.6, // wakeTimer grace period (seconds)
      vol.maxX,
      vol.maxY,
      vol.maxZ,
      0,
    ]);
    this.device.queue.writeBuffer(this.actionParamsBuf, 0, actionData as BufferSource);

    const encoder = this.device.createCommandEncoder({ label: 'avbd-wake-box' });
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.wakeBoxPipeline);
    pass.setBindGroup(0, this.sleepBG, [0]);
    pass.dispatchWorkgroups(Math.ceil(this.bodyCount / 64));
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  /**
   * Immediately wakes and applies a radial blast impulse + tumble spin to dynamic bodies in radius.
   */
  applyBlast(blast: BlastImpulse): void {
    if (this.destroyed || this.bodyCount === 0) return;
    this.writeSimParams(1 / 60);

    const actionData = new Float32Array([
      blast.center[0],
      blast.center[1],
      blast.center[2],
      blast.radius,
      blast.strength,
      blast.upwardBias ?? 0.45,
      0,
      0,
    ]);
    this.device.queue.writeBuffer(this.actionParamsBuf, 0, actionData as BufferSource);

    const encoder = this.device.createCommandEncoder({ label: 'avbd-blast' });
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.applyBlastPipeline);
    pass.setBindGroup(0, this.sleepBG, [0]);
    pass.dispatchWorkgroups(Math.ceil(this.bodyCount / 64));
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  /**
   * Advances the physics simulation by dt seconds (clamped for stability).
   */
  step(dt: number): void {
    if (this.destroyed || this.bodyCount === 0) return;
    const t0 = performance.now();

    const clampedDt = Math.max(1 / 240, Math.min(1 / 20, dt));
    this.writeSimParams(clampedDt);

    const bodyGroups = Math.ceil(this.bodyCount / 64);
    const clearGroups = Math.ceil(HASH_TABLE_SIZE / 256);

    const encoder = this.device.createCommandEncoder({ label: 'avbd-step' });
    const wantTimestamp =
      this.hasTimestamps &&
      !this.timestampReadPending &&
      this.querySet !== null &&
      this.timestampResolveBuf !== null &&
      this.timestampReadBuf !== null;

    // Pass A (once per frame): Broadphase + Narrowphase + prepare_indirect
    // Contacts use local body anchors (rA, rB) and speculative margins so all substeps reuse them cleanly.
    const passADesc: GPUComputePassDescriptor = wantTimestamp
      ? {
          label: 'avbd-detect-pass',
          timestampWrites: {
            querySet: this.querySet!,
            beginningOfPassWriteIndex: 0,
          },
        }
      : { label: 'avbd-detect-pass' };

    const passA = encoder.beginComputePass(passADesc);

    passA.setPipeline(this.clearGridPipeline);
    passA.setBindGroup(0, this.broadphaseBG, [0]);
    passA.dispatchWorkgroups(clearGroups);

    passA.setPipeline(this.insertBodiesPipeline);
    passA.setBindGroup(0, this.broadphaseBG, [0]);
    passA.dispatchWorkgroups(bodyGroups);

    passA.setPipeline(this.narrowphaseHfPipeline);
    passA.setBindGroup(0, this.narrowphaseBG, [0]);
    passA.dispatchWorkgroups(bodyGroups);

    passA.setPipeline(this.narrowphasePairsPipeline);
    passA.setBindGroup(0, this.narrowphaseBG, [0]);
    passA.dispatchWorkgroups(bodyGroups);

    passA.setPipeline(this.prepareIndirectPipeline);
    passA.setBindGroup(0, this.solveBG, [0]);
    passA.setBindGroup(1, this.indirectBG);
    passA.dispatchWorkgroups(1);

    passA.end();

    // Pass B (once per frame): All AVBD substeps + end-of-frame sleep/auto-wake
    // indirectArgsBuf is ONLY used as INDIRECT here (never bound as writable STORAGE).
    const passBDesc: GPUComputePassDescriptor = wantTimestamp
      ? {
          label: 'avbd-solve-pass',
          timestampWrites: {
            querySet: this.querySet!,
            endOfPassWriteIndex: 1,
          },
        }
      : { label: 'avbd-solve-pass' };

    const passB = encoder.beginComputePass(passBDesc);

    for (let s = 0; s < this.substeps; s++) {
      const dynOff = [s * SIM_PARAMS_STRIDE_BYTES];

      passB.setPipeline(this.integratePredictPipeline);
      passB.setBindGroup(0, this.solveBG, dynOff);
      passB.dispatchWorkgroups(bodyGroups);

      for (let it = 0; it < this.iterations; it++) {
        passB.setPipeline(this.solvePrimalPipeline);
        passB.setBindGroup(0, this.solveBG, dynOff);
        passB.dispatchWorkgroups(bodyGroups);

        passB.setPipeline(this.syncPosesPipeline);
        passB.setBindGroup(0, this.solveBG, dynOff);
        passB.dispatchWorkgroups(bodyGroups);

        passB.setPipeline(this.updateDualPipeline);
        passB.setBindGroup(0, this.solveBG, dynOff);
        passB.dispatchWorkgroupsIndirect(this.indirectArgsBuf, 0);
      }

      passB.setPipeline(this.deriveVelPipeline);
      passB.setBindGroup(0, this.solveBG, dynOff);
      passB.dispatchWorkgroups(bodyGroups);
    }

    passB.setPipeline(this.updateSleepPipeline);
    passB.setBindGroup(0, this.sleepBG, [0]);
    passB.dispatchWorkgroups(bodyGroups);

    passB.end();

    if (wantTimestamp) {
      encoder.resolveQuerySet(this.querySet!, 0, 2, this.timestampResolveBuf!, 0);
      encoder.copyBufferToBuffer(this.timestampResolveBuf!, 0, this.timestampReadBuf!, 0, 16);
    }

    this.device.queue.submit([encoder.finish()]);
    this.stepCount++;
    this.lastCpuStepMs = performance.now() - t0;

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
          this.lastGpuPhysicsMs = Number(deltaNs) * 1e-6;
          readBuf.unmap();
        })
        .catch(() => {
          // Ignore if device lost or buffer destroyed mid-readback
        })
        .finally(() => {
          this.timestampReadPending = false;
        });
    }
  }

  /**
   * Runs a tiny 64-byte GPU stats reduction and returns live body/contact/NaN/timing counters.
   */
  readStats(): Promise<SolverStats> {
    const run = async (): Promise<SolverStats> => {
      if (this.destroyed || this.bodyCount === 0) {
        return {
          bodyCount: this.bodyCount,
          activeCount: 0,
          sleepingCount: 0,
          staticCount: 0,
          contactCount: 0,
          nanCount: 0,
          gpuPhysicsMs: this.lastGpuPhysicsMs,
          cpuStepMs: this.lastCpuStepMs,
          stepCount: this.stepCount,
        };
      }

      const encoder = this.device.createCommandEncoder({ label: 'avbd-read-stats' });
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.clearStatsPipeline);
      pass.setBindGroup(0, this.sleepBG, [0]);
      pass.dispatchWorkgroups(1);

      pass.setPipeline(this.computeStatsPipeline);
      pass.setBindGroup(0, this.sleepBG, [0]);
      pass.dispatchWorkgroups(Math.ceil(this.bodyCount / 64));
      pass.end();

      encoder.copyBufferToBuffer(this.statsBuf, 0, this.statsReadBuf, 0, 64);
      this.device.queue.submit([encoder.finish()]);

      await this.statsReadBuf.mapAsync(GPUMapMode.READ);
      if (this.destroyed) {
        try {
          this.statsReadBuf.unmap();
        } catch {
          // ignore
        }
        return {
          bodyCount: this.bodyCount,
          activeCount: 0,
          sleepingCount: 0,
          staticCount: 0,
          contactCount: 0,
          nanCount: 0,
          gpuPhysicsMs: this.lastGpuPhysicsMs,
          cpuStepMs: this.lastCpuStepMs,
          stepCount: this.stepCount,
        };
      }

      const data = new Uint32Array(this.statsReadBuf.getMappedRange());
      const activeCount = data[0];
      const sleepingCount = data[1];
      const staticCount = data[2];
      const nanCount = data[3];
      const contactCount = data[4];
      this.statsReadBuf.unmap();

      return {
        bodyCount: this.bodyCount,
        activeCount,
        sleepingCount,
        staticCount,
        contactCount,
        nanCount,
        gpuPhysicsMs: this.lastGpuPhysicsMs,
        cpuStepMs: this.lastCpuStepMs,
        stepCount: this.stepCount,
      };
    };

    const next = this.statsReadChain.then(run, run);
    this.statsReadChain = next;
    return next;
  }

  /**
   * Reads back `count` (defaults to `this.bodyCount`) body records as a flat Float32Array
   * (32 floats per body matching types.ts layout) for verification and floating audits.
   */
  readBodies(count?: number): Promise<Float32Array> {
    let result = new Float32Array(0);
    const next = this.bodyReadChain.then(async () => {
      if (this.destroyed) {
        result = new Float32Array(0);
        return;
      }
      const n = Math.max(0, Math.min(count ?? this.bodyCount, this.maxBodies));
      if (n === 0) {
        result = new Float32Array(0);
        return;
      }

      const byteSize = n * BODY_STRIDE_BYTES;
      const staging = this.device.createBuffer({
        label: 'avbd-read-bodies-staging',
        size: byteSize,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });

      try {
        const encoder = this.device.createCommandEncoder({ label: 'avbd-read-bodies' });
        encoder.copyBufferToBuffer(this.bodyBuffer, 0, staging, 0, byteSize);
        this.device.queue.submit([encoder.finish()]);

        await staging.mapAsync(GPUMapMode.READ);
        const mapped = new Float32Array(staging.getMappedRange());
        result = new Float32Array(mapped.length);
        result.set(mapped);
        staging.unmap();
      } finally {
        staging.destroy();
      }
    });
    this.bodyReadChain = next.catch(() => {});
    return next.then(() => result);
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;

    if (this.ownsBodyBuffer) {
      this.bodyBuffer.destroy();
    }
    this.simParamsBuf.destroy();
    this.actionParamsBuf.destroy();
    this.bodyAabbsBuf.destroy();
    this.hashGridBuf.destroy();
    this.hullDataBuf.destroy();
    this.heightfieldBuf.destroy();
    this.contactsBuf.destroy();
    this.bodyContactListBuf.destroy();
    this.contactAuxBuf.destroy();
    this.poseReadBuf.destroy();
    this.inertialTargetsBuf.destroy();
    this.indirectArgsBuf.destroy();
    this.statsBuf.destroy();
    this.statsReadBuf.destroy();

    if (this.querySet) this.querySet.destroy();
    if (this.timestampResolveBuf) this.timestampResolveBuf.destroy();
    if (this.timestampReadBuf) this.timestampReadBuf.destroy();
  }
}
