// 65,536-Particle GPU Secondary Debris Simulation Pass (Milestone 3)
// Zero-copy shared GPUBuffer (65,536 x 64 B = 4 MB), ring-buffer CPU emitter,
// up to 64 standing building ledge obstacle boxes + shared deformable heightfield collision,
// zero-jitter ground settling with automatic crater/ledge wake, and optional GPU timestamping.

import {
  DEBRIS_STRIDE_BYTES,
  DEBRIS_STRIDE_FLOATS,
  DEFAULT_MAX_DEBRIS,
  DebrisKind,
  GRAVITY_Z,
  type DebrisObstacleBox,
  type DebrisStats,
  type HeightfieldConfig,
  type MicroDebrisSpawn,
} from '../types.ts';
import type { DeformableHeightfield } from '../heightfield.ts';
import { f32ToU32Bits, u32ToF32Bits } from './avbd-solver.ts';

import debrisWgsl from './debris.wgsl?raw';

export const DEBRIS_WGSL_SOURCE = debrisWgsl;
export const MAX_DEBRIS_OBSTACLES = 64;
export const DEBRIS_WORKGROUP_SIZE = 128;

// Float offsets within one 64-byte (16-float, 4 x vec4) DebrisParticle record matching debris.wgsl
export const D_POS_X = 0;
export const D_POS_Y = 1;
export const D_POS_Z = 2;
export const D_SIZE = 3;

export const D_VEL_X = 4;
export const D_VEL_Y = 5;
export const D_VEL_Z = 6;
export const D_LIFE = 7;

export const D_ROT_X = 8;
export const D_ROT_Y = 9;
export const D_ROT_Z = 10;
export const D_ANG_SPEED = 11;

export const D_COL_R = 12;
export const D_COL_G = 13;
export const D_COL_B = 14;
export const D_KIND_FLAGS = 15; // bitcast u32: [0..3]=kind, [4..7]=flags, [8..15]=heat8, [16..23]=seed8

// Bitfield constants for color_kindFlags.w (u32)
export const DEBRIS_KIND_MASK = 0x0f;
export const DEBRIS_FLAG_SHIFT = 4;
export const DEBRIS_FLAG_SETTLED = 1 << 4; // bit 4 (flags bit 0 in WGSL)
export const DEBRIS_FLAG_ON_OBSTACLE = 1 << 5; // bit 5 (flags bit 1 in WGSL)
export const DEBRIS_HEAT_SHIFT = 8;
export const DEBRIS_HEAT_MASK = 0xff << DEBRIS_HEAT_SHIFT;
export const DEBRIS_SEED_SHIFT = 16;
export const DEBRIS_SEED_MASK = 0xff << DEBRIS_SEED_SHIFT;

const DEBRIS_PARAMS_BYTES = 48; // 12 scalars (u32/f32) = 3 x vec4

export function packDebrisKindFlags(
  kind: DebrisKind,
  heat01 = 0,
  flags = 0,
  seed = 0,
): number {
  const k = kind & DEBRIS_KIND_MASK;
  const f = flags & 0xf0;
  const h = Math.max(0, Math.min(255, Math.round(heat01 * 255))) << DEBRIS_HEAT_SHIFT;
  const s = (seed & 0xff) << DEBRIS_SEED_SHIFT;
  return (k | f | h | s) >>> 0;
}

export function unpackDebrisKind(packed: number): DebrisKind {
  return (packed & DEBRIS_KIND_MASK) as DebrisKind;
}

export function unpackDebrisFlags(packed: number): number {
  return (packed & 0xf0) >>> 0;
}

export function unpackDebrisHeat(packed: number): number {
  return ((packed >>> DEBRIS_HEAT_SHIFT) & 0xff) / 255;
}

export function unpackDebrisSeed(packed: number): number {
  return (packed >>> DEBRIS_SEED_SHIFT) & 0xff;
}

function hashSpawnSeed(spawn: MicroDebrisSpawn, salt: number): number {
  let h =
    Math.imul(Math.round(spawn.pos[0] * 997), 374761393) ^
    Math.imul(Math.round(spawn.pos[1] * 991), 668265263) ^
    Math.imul(Math.round(spawn.pos[2] * 983), 1442695041) ^
    Math.imul(Math.round(spawn.vel[0] * 131 + spawn.vel[1] * 197 + spawn.vel[2] * 257), 2246822519) ^
    Math.imul((spawn.kind + 1) * 73 + salt, 3266489917);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h = h ^ (h >>> 16);
  return h >>> 0;
}

function defaultAngSpeed(kind: DebrisKind, hashU: number): number {
  const jitter = 0.7 + ((hashU & 0xff) / 255) * 0.8;
  switch (kind) {
    case DebrisKind.GlassShard:
      return 11.5 * jitter;
    case DebrisKind.MoltenSlag:
      return 5.5 * jitter;
    case DebrisKind.Spark:
      return 3.0 * jitter;
    case DebrisKind.AsphaltGravel:
      return 6.5 * jitter;
    case DebrisKind.ConcreteChip:
    default:
      return 8.0 * jitter;
  }
}

/**
 * Packs a single MicroDebrisSpawn into a 16-float (64-byte, 4 x vec4) slice matching debris.wgsl.
 */
export function packDebrisParticle(
  spawn: MicroDebrisSpawn,
  out: Float32Array,
  offsetFloats: number,
): void {
  const hashU = hashSpawnSeed(spawn, offsetFloats);
  const seed8 = (hashU >>> 8) & 0xff;
  const rx = ((hashU & 0x3ff) / 1023) * Math.PI * 2;
  const ry = (((hashU >>> 10) & 0x3ff) / 1023) * Math.PI * 2;
  const rz = (((hashU >>> 20) & 0x3ff) / 1023) * Math.PI * 2;

  const size = Math.max(0, spawn.size);
  const life = Math.max(0, spawn.life);
  const angSpeed = spawn.angSpeed ?? defaultAngSpeed(spawn.kind, hashU);
  const defaultHeat =
    spawn.kind === DebrisKind.MoltenSlag || spawn.kind === DebrisKind.Spark ? 1.0 : 0.0;
  const heat = spawn.heat !== undefined ? spawn.heat : defaultHeat;
  const packed = packDebrisKindFlags(spawn.kind, heat, 0, seed8);

  // vec4 0: pos_size
  out[offsetFloats + D_POS_X] = spawn.pos[0];
  out[offsetFloats + D_POS_Y] = spawn.pos[1];
  out[offsetFloats + D_POS_Z] = spawn.pos[2];
  out[offsetFloats + D_SIZE] = size;

  // vec4 1: vel_life
  out[offsetFloats + D_VEL_X] = spawn.vel[0];
  out[offsetFloats + D_VEL_Y] = spawn.vel[1];
  out[offsetFloats + D_VEL_Z] = spawn.vel[2];
  out[offsetFloats + D_LIFE] = life;

  // vec4 2: rot_angSpeed
  out[offsetFloats + D_ROT_X] = rx;
  out[offsetFloats + D_ROT_Y] = ry;
  out[offsetFloats + D_ROT_Z] = rz;
  out[offsetFloats + D_ANG_SPEED] = angSpeed;

  // vec4 3: color_kindFlags
  out[offsetFloats + D_COL_R] = spawn.color[0];
  out[offsetFloats + D_COL_G] = spawn.color[1];
  out[offsetFloats + D_COL_B] = spawn.color[2];
  out[offsetFloats + D_KIND_FLAGS] = u32ToF32Bits(packed);
}

export function unpackDebrisKindFlags(buf: Float32Array, offsetFloats: number): number {
  return f32ToU32Bits(buf[offsetFloats + D_KIND_FLAGS]);
}

export interface GpuDebrisSimOptions {
  device: GPUDevice;
  /** Optional external zero-copy GPUBuffer (e.g. from Three.js StorageInstancedBufferAttribute). */
  debrisBuffer?: GPUBuffer;
  /** Maximum ring-buffer particle capacity (defaults to DEFAULT_MAX_DEBRIS = 65536). */
  maxDebris?: number;
  /** Heightfield for ground collision (dimensions & initial data). */
  heightfield: DeformableHeightfield;
  /** Optional shared GPU heightfield buffer (e.g. from GpuAvbdSolver.heightfieldBuffer). */
  heightfieldBuffer?: GPUBuffer;
}

export class GpuDebrisSim {
  readonly device: GPUDevice;
  readonly debrisBuffer: GPUBuffer;
  readonly maxDebris: number;

  private readonly ownsDebrisBuffer: boolean;
  private readonly ownsHeightfieldBuffer: boolean;
  private readonly heightfieldBuf: GPUBuffer;
  private readonly paramsBuf: GPUBuffer;
  private readonly paramsData: ArrayBuffer;
  private readonly obstaclesBuf: GPUBuffer;
  private readonly obstacleStaging = new Float32Array(MAX_DEBRIS_OBSTACLES * 8);

  private readonly pipeline: GPUComputePipeline;
  private readonly bindGroup: GPUBindGroup;

  private hfConfig: HeightfieldConfig;
  private obstacleCount = 0;
  private writeHead = 0;
  private emittedTotal = 0;
  private simTime = 0;
  private readonly slotExpireTime: Float32Array;
  private emitStaging: Float32Array;

  // Optional GPU timestamp query resources
  private readonly hasTimestamps: boolean;
  private readonly querySet: GPUQuerySet | null = null;
  private readonly timestampResolveBuf: GPUBuffer | null = null;
  private readonly timestampReadBuf: GPUBuffer | null = null;
  private timestampReadPending = false;
  private lastGpuDebrisMs = 0;
  private destroyed = false;

  constructor(opts: GpuDebrisSimOptions) {
    this.device = opts.device;
    this.maxDebris = Math.max(1, opts.maxDebris ?? DEFAULT_MAX_DEBRIS);
    this.hfConfig = { ...opts.heightfield.config };
    this.slotExpireTime = new Float32Array(this.maxDebris);
    this.emitStaging = new Float32Array(Math.min(this.maxDebris, 2048) * DEBRIS_STRIDE_FLOATS);

    if (opts.debrisBuffer) {
      this.debrisBuffer = opts.debrisBuffer;
      this.ownsDebrisBuffer = false;
    } else {
      this.debrisBuffer = this.device.createBuffer({
        label: 'debris-particles',
        size: this.maxDebris * DEBRIS_STRIDE_BYTES,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      });
      this.ownsDebrisBuffer = true;
    }

    if (opts.heightfieldBuffer) {
      this.heightfieldBuf = opts.heightfieldBuffer;
      this.ownsHeightfieldBuffer = false;
    } else {
      this.heightfieldBuf = this.device.createBuffer({
        label: 'debris-heightfield',
        size: Math.max(16, opts.heightfield.heights.byteLength),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      this.ownsHeightfieldBuffer = true;
      this.uploadHeightfield(opts.heightfield);
    }

    this.paramsData = new ArrayBuffer(DEBRIS_PARAMS_BYTES);
    this.paramsBuf = this.device.createBuffer({
      label: 'debris-params',
      size: DEBRIS_PARAMS_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.obstaclesBuf = this.device.createBuffer({
      label: 'debris-obstacles',
      size: MAX_DEBRIS_OBSTACLES * 32, // 64 x (2 x vec4<f32>) = 2048 bytes
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    this.hasTimestamps = this.device.features.has('timestamp-query');
    if (this.hasTimestamps) {
      this.querySet = this.device.createQuerySet({
        label: 'debris-timestamps',
        type: 'timestamp',
        count: 2,
      });
      this.timestampResolveBuf = this.device.createBuffer({
        label: 'debris-ts-resolve',
        size: 16,
        usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
      });
      this.timestampReadBuf = this.device.createBuffer({
        label: 'debris-ts-read',
        size: 16,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
    }

    const shaderMod = this.device.createShaderModule({
      label: 'debris.wgsl',
      code: debrisWgsl,
    });

    const bgl = this.device.createBindGroupLayout({
      label: 'debris-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      ],
    });

    this.pipeline = this.device.createComputePipeline({
      label: 'step_debris',
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
      compute: { module: shaderMod, entryPoint: 'step_debris' },
    });

    this.bindGroup = this.device.createBindGroup({
      label: 'debris-bg',
      layout: bgl,
      entries: [
        { binding: 0, resource: { buffer: this.paramsBuf } },
        { binding: 1, resource: { buffer: this.debrisBuffer } },
        { binding: 2, resource: { buffer: this.heightfieldBuf } },
        { binding: 3, resource: { buffer: this.obstaclesBuf } },
      ],
    });

    this.writeParams(1 / 60);
  }

  private ensureStagingCapacity(count: number): Float32Array {
    const neededFloats = count * DEBRIS_STRIDE_FLOATS;
    if (this.emitStaging.length < neededFloats) {
      this.emitStaging = new Float32Array(neededFloats);
    }
    return this.emitStaging;
  }

  private writeParams(dt: number): void {
    const hfW = this.hfConfig.width;
    const hfH = this.hfConfig.height;
    const hfExtent = this.hfConfig.extent;
    const hfCellX = (2 * hfExtent) / Math.max(1, hfW - 1);
    const hfCellY = (2 * hfExtent) / Math.max(1, hfH - 1);

    const u32 = new Uint32Array(this.paramsData, 0, 12);
    const f32 = new Float32Array(this.paramsData, 0, 12);

    u32[0] = this.maxDebris >>> 0;
    u32[1] = this.obstacleCount >>> 0;
    u32[2] = hfW >>> 0;
    u32[3] = hfH >>> 0;

    f32[4] = dt;
    f32[5] = GRAVITY_Z;
    f32[6] = hfExtent;
    f32[7] = 1 / hfCellX;

    f32[8] = 1 / hfCellY;
    f32[9] = hfCellX;
    f32[10] = hfCellY;
    f32[11] = this.simTime;

    this.device.queue.writeBuffer(this.paramsBuf, 0, this.paramsData);
  }

  /**
   * Packs new micro-debris particles into the ring buffer and uploads only the newly written slice(s)
   * to GPU memory (wrapping cleanly at maxDebris).
   */
  emit(spawns: MicroDebrisSpawn[]): void {
    if (this.destroyed || spawns.length === 0) return;

    // If a single batch exceeds capacity, keep only the most recent maxDebris particles
    let srcStart = 0;
    let count = spawns.length;
    if (count > this.maxDebris) {
      srcStart = count - this.maxDebris;
      count = this.maxDebris;
      this.writeHead = 0;
    }

    const firstCount = Math.min(count, this.maxDebris - this.writeHead);
    const secondCount = count - firstCount;
    const staging = this.ensureStagingCapacity(Math.max(firstCount, secondCount));

    // Segment 1: [writeHead .. writeHead + firstCount - 1]
    for (let i = 0; i < firstCount; i++) {
      const sp = spawns[srcStart + i];
      const slot = this.writeHead + i;
      packDebrisParticle(sp, staging, i * DEBRIS_STRIDE_FLOATS);
      const isShortLived = sp.kind === DebrisKind.Spark || sp.kind === DebrisKind.MoltenSlag;
      const effectiveLife = sp.size > 0 && sp.life > 0 ? sp.life * (isShortLived ? 1.0 : 3.5) : 0;
      this.slotExpireTime[slot] = this.simTime + effectiveLife;
    }
    this.device.queue.writeBuffer(
      this.debrisBuffer,
      this.writeHead * DEBRIS_STRIDE_BYTES,
      staging.subarray(0, firstCount * DEBRIS_STRIDE_FLOATS) as BufferSource,
    );

    // Segment 2 (wrapped): [0 .. secondCount - 1]
    if (secondCount > 0) {
      for (let i = 0; i < secondCount; i++) {
        const sp = spawns[srcStart + firstCount + i];
        packDebrisParticle(sp, staging, i * DEBRIS_STRIDE_FLOATS);
        const isShortLived = sp.kind === DebrisKind.Spark || sp.kind === DebrisKind.MoltenSlag;
        const effectiveLife = sp.size > 0 && sp.life > 0 ? sp.life * (isShortLived ? 1.0 : 3.5) : 0;
        this.slotExpireTime[i] = this.simTime + effectiveLife;
      }
      this.device.queue.writeBuffer(
        this.debrisBuffer,
        0,
        staging.subarray(0, secondCount * DEBRIS_STRIDE_FLOATS) as BufferSource,
      );
    }

    this.writeHead = (this.writeHead + count) % this.maxDebris;
    this.emittedTotal += spawns.length;
  }

  /**
   * Uploads up to 64 standing building ledge/floor obstacle boxes for secondary debris bouncing.
   */
  setObstacles(boxes: DebrisObstacleBox[]): void {
    if (this.destroyed) return;
    const count = Math.min(boxes.length, MAX_DEBRIS_OBSTACLES);
    this.obstacleCount = count;

    if (count > 0) {
      for (let i = 0; i < count; i++) {
        const b = boxes[i];
        const off = i * 8;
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
        this.obstacleStaging.subarray(0, count * 8) as BufferSource,
      );
    }
  }

  /**
   * Updates heightfield metadata and uploads heights to GPU (if owned or explicitly synced).
   */
  uploadHeightfield(hf: DeformableHeightfield): void {
    if (this.destroyed) return;
    this.hfConfig = { ...hf.config };
    this.device.queue.writeBuffer(this.heightfieldBuf, 0, hf.heights as BufferSource);
  }

  /**
   * Steps all active GPU secondary debris particles by dt seconds.
   */
  step(dt: number): void {
    if (this.destroyed || this.emittedTotal === 0) return;

    const clampedDt = Math.max(1 / 240, Math.min(1 / 20, dt));
    this.simTime += clampedDt;
    this.writeParams(clampedDt);

    const activeSpan = Math.min(this.emittedTotal, this.maxDebris);
    const workgroups = Math.ceil(activeSpan / DEBRIS_WORKGROUP_SIZE);

    const encoder = this.device.createCommandEncoder({ label: 'debris-step' });
    const wantTimestamp =
      this.hasTimestamps &&
      !this.timestampReadPending &&
      this.querySet !== null &&
      this.timestampResolveBuf !== null &&
      this.timestampReadBuf !== null;

    const passDesc: GPUComputePassDescriptor = wantTimestamp
      ? {
          label: 'debris-compute-pass',
          timestampWrites: {
            querySet: this.querySet!,
            beginningOfPassWriteIndex: 0,
            endOfPassWriteIndex: 1,
          },
        }
      : { label: 'debris-compute-pass' };

    const pass = encoder.beginComputePass(passDesc);
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindGroup);
    pass.dispatchWorkgroups(workgroups);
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
          this.lastGpuDebrisMs = Number(deltaNs) * 1e-6;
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
   * Clears all debris slots (zeroing size/life so renderer hides them immediately) and resets counters.
   */
  reset(): void {
    if (this.destroyed) return;
    const prevSpan = Math.min(this.emittedTotal, this.maxDebris);
    if (prevSpan > 0) {
      const zeros = new Float32Array(prevSpan * DEBRIS_STRIDE_FLOATS);
      this.device.queue.writeBuffer(this.debrisBuffer, 0, zeros as BufferSource);
      this.slotExpireTime.fill(0, 0, prevSpan);
    }
    this.writeHead = 0;
    this.emittedTotal = 0;
    this.simTime = 0;
    this.obstacleCount = 0;
    this.lastGpuDebrisMs = 0;
  }

  getStats(): DebrisStats {
    const span = Math.min(this.emittedTotal, this.maxDebris);
    let activeEstimate = 0;
    const now = this.simTime;
    for (let i = 0; i < span; i++) {
      if (this.slotExpireTime[i] > now) {
        activeEstimate++;
      }
    }
    return {
      capacity: this.maxDebris,
      emittedTotal: this.emittedTotal,
      activeEstimate,
      gpuDebrisMs: this.lastGpuDebrisMs,
    };
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;

    if (this.ownsDebrisBuffer) {
      this.debrisBuffer.destroy();
    }
    if (this.ownsHeightfieldBuffer) {
      this.heightfieldBuf.destroy();
    }
    this.paramsBuf.destroy();
    this.obstaclesBuf.destroy();

    if (this.querySet) this.querySet.destroy();
    if (this.timestampResolveBuf) this.timestampResolveBuf.destroy();
    if (this.timestampReadBuf) this.timestampReadBuf.destroy();
  }
}
