import { describe, expect, it } from 'vitest';
import {
  BODY_STRIDE_FLOATS,
  B_HALF_X,
  B_HALF_Y,
  B_HALF_Z,
  B_POS_X,
  B_POS_Y,
  B_POS_Z,
  B_SHAPE_ID,
  B_VEL_X,
  B_VEL_Y,
  B_VEL_Z,
  BodyFlag,
  DEFAULT_MAX_FLUID_PUFFS,
  FLUID_PUFF_STRIDE_BYTES,
  FLUID_PUFF_STRIDE_FLOATS,
  FLUID_PUFF_VEC4_COUNT,
  FluidPuffKind,
  packBodyHeat,
  packBodyPaint,
  unpackBodyHeat,
  unpackBodyPaint,
  type FluidEmitter,
  type FluidPuffSpawn,
} from '../src/physics/types.ts';
import {
  DEFAULT_FLUID_CONFIG,
  FLUID_JACOBI_ITERATIONS,
  FLUID_WGSL_SOURCE,
  FP_AGE,
  FP_COL_B,
  FP_COL_G,
  FP_COL_R,
  FP_DENSITY,
  FP_LIFE,
  FP_POS_X,
  FP_POS_Y,
  FP_POS_Z,
  FP_RADIUS,
  FP_SUNLIGHT,
  FP_TEMP,
  FP_VEL_X,
  FP_VEL_Y,
  FP_VEL_Z,
  GpuFluidSim,
  MAX_FLUID_EMITTERS,
  MAX_FLUID_OBSTACLES,
  packFluidPuff,
  packFluidPuffMeta,
  unpackFluidPuffGrowRate,
  unpackFluidPuffKind,
  unpackFluidPuffMeta,
  unpackFluidPuffSeed,
} from '../src/physics/gpu/fluid-sim.ts';
import { GpuAvbdSolver, f32ToU32Bits } from '../src/physics/gpu/avbd-solver.ts';
import { buildHullLibrary } from '../src/physics/shapes.ts';
import { DeformableHeightfield } from '../src/physics/heightfield.ts';

function ensureWebGpuGlobals(): void {
  const g = globalThis as Record<string, unknown>;
  if (!g.GPUBufferUsage) {
    g.GPUBufferUsage = {
      MAP_READ: 1,
      MAP_WRITE: 2,
      COPY_SRC: 4,
      COPY_DST: 8,
      INDEX: 16,
      VERTEX: 32,
      UNIFORM: 64,
      STORAGE: 128,
      INDIRECT: 256,
      QUERY_RESOLVE: 512,
    };
  } else {
    const u = g.GPUBufferUsage as Record<string, number>;
    if (u.INDIRECT === undefined) u.INDIRECT = 256;
    if (u.QUERY_RESOLVE === undefined) u.QUERY_RESOLVE = 512;
  }
  if (!g.GPUShaderStage) {
    g.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
  }
}

describe('Shared GPU 3D Fluid Grid Config & 64-Byte Puff Layout', () => {
  it('matches DEFAULT_FLUID_CONFIG bounds (64x64x48 = 196,608 voxels) and puff buffer constants', () => {
    expect(FLUID_PUFF_STRIDE_FLOATS).toBe(16);
    expect(FLUID_PUFF_STRIDE_BYTES).toBe(64);
    expect(FLUID_PUFF_VEC4_COUNT).toBe(4);
    expect(DEFAULT_MAX_FLUID_PUFFS).toBe(16384);
    expect(MAX_FLUID_EMITTERS).toBe(32);
    expect(MAX_FLUID_OBSTACLES).toBe(128);
    expect(FLUID_JACOBI_ITERATIONS).toBe(6);

    expect(DEFAULT_FLUID_CONFIG.nx).toBe(64);
    expect(DEFAULT_FLUID_CONFIG.ny).toBe(64);
    expect(DEFAULT_FLUID_CONFIG.nz).toBe(48);
    expect(
      DEFAULT_FLUID_CONFIG.nx * DEFAULT_FLUID_CONFIG.ny * DEFAULT_FLUID_CONFIG.nz,
    ).toBe(196608);
    expect(DEFAULT_FLUID_CONFIG.minX).toBe(-44);
    expect(DEFAULT_FLUID_CONFIG.maxX).toBe(44);
    expect(DEFAULT_FLUID_CONFIG.minY).toBe(-44);
    expect(DEFAULT_FLUID_CONFIG.maxY).toBe(44);
    expect(DEFAULT_FLUID_CONFIG.minZ).toBe(-4);
    expect(DEFAULT_FLUID_CONFIG.maxZ).toBe(60);
    expect(DEFAULT_FLUID_CONFIG.maxPuffs).toBe(16384);
  });

  it('packs and unpacks FluidPuffKind, 8-bit seed, and quantized growRate (* 10) cleanly', () => {
    const kinds: FluidPuffKind[] = [FluidPuffKind.Dust, FluidPuffKind.Fire, FluidPuffKind.Soot];
    for (const kind of kinds) {
      for (const seed of [0, 1, 73, 128, 255]) {
        for (const growRate of [0, 0.4, 1.5, 4.2, 12.8, 25.5]) {
          const packed = packFluidPuffMeta(kind, seed, growRate);
          expect(unpackFluidPuffKind(packed)).toBe(kind);
          expect(unpackFluidPuffSeed(packed)).toBe(seed);
          expect(unpackFluidPuffGrowRate(packed)).toBeCloseTo(growRate, 1);
        }
      }
    }

    // Clamp negative and huge growRate cleanly
    expect(unpackFluidPuffGrowRate(packFluidPuffMeta(FluidPuffKind.Dust, 12, -3.5))).toBe(0);
    expect(unpackFluidPuffGrowRate(packFluidPuffMeta(FluidPuffKind.Fire, 45, 99.0))).toBeCloseTo(25.5, 1);
  });

  it('packs FluidPuffSpawn into exact 64-byte (4 x vec4) layout with clamping', () => {
    const buf = new Float32Array(FLUID_PUFF_STRIDE_FLOATS * 3);

    const fireball: FluidPuffSpawn = {
      pos: [6.5, -13.2, 1.4],
      vel: [2.5, -1.0, 9.0],
      radius: 1.35,
      growRate: 3.4,
      life: 4.5,
      density: 0.92,
      temp: 1.0,
      kind: FluidPuffKind.Fire,
      color: [0.11, 0.10, 0.10],
    };
    packFluidPuff(fireball, buf, FLUID_PUFF_STRIDE_FLOATS);
    const off = FLUID_PUFF_STRIDE_FLOATS;

    expect(buf[off + FP_POS_X]).toBeCloseTo(6.5);
    expect(buf[off + FP_POS_Y]).toBeCloseTo(-13.2);
    expect(buf[off + FP_POS_Z]).toBeCloseTo(1.4);
    expect(buf[off + FP_RADIUS]).toBeCloseTo(1.35);

    expect(buf[off + FP_VEL_X]).toBeCloseTo(2.5);
    expect(buf[off + FP_VEL_Y]).toBeCloseTo(-1.0);
    expect(buf[off + FP_VEL_Z]).toBeCloseTo(9.0);
    expect(buf[off + FP_LIFE]).toBeCloseTo(4.5);

    expect(buf[off + FP_AGE]).toBe(0);
    expect(buf[off + FP_DENSITY]).toBeCloseTo(0.92);
    expect(buf[off + FP_TEMP]).toBeCloseTo(1.0);
    expect(buf[off + FP_SUNLIGHT]).toBeCloseTo(1.0);

    expect(buf[off + FP_COL_R]).toBeCloseTo(0.11);
    expect(buf[off + FP_COL_G]).toBeCloseTo(0.10);
    expect(buf[off + FP_COL_B]).toBeCloseTo(0.10);

    const packedFire = unpackFluidPuffMeta(buf, off);
    expect(unpackFluidPuffKind(packedFire)).toBe(FluidPuffKind.Fire);
    expect(unpackFluidPuffGrowRate(packedFire)).toBeCloseTo(3.4, 1);
    const seedFire = unpackFluidPuffSeed(packedFire);
    expect(seedFire).toBeGreaterThanOrEqual(0);
    expect(seedFire).toBeLessThanOrEqual(255);

    // Dust puff with out-of-range density/temp clamps cleanly to [0, 1]
    const dust: FluidPuffSpawn = {
      pos: [0, 0, 2],
      vel: [8, 0, -1],
      radius: 2.2,
      growRate: 1.8,
      life: 8.0,
      density: 1.8,
      temp: -0.2,
      kind: FluidPuffKind.Dust,
      color: [0.68, 0.65, 0.60],
    };
    packFluidPuff(dust, buf, FLUID_PUFF_STRIDE_FLOATS * 2);
    const off2 = FLUID_PUFF_STRIDE_FLOATS * 2;
    expect(buf[off2 + FP_DENSITY]).toBe(1.0);
    expect(buf[off2 + FP_TEMP]).toBe(0.0);
    expect(unpackFluidPuffKind(unpackFluidPuffMeta(buf, off2))).toBe(FluidPuffKind.Dust);
    expect(unpackFluidPuffGrowRate(unpackFluidPuffMeta(buf, off2))).toBeCloseTo(1.8, 1);
  });
});

describe('fluid.wgsl Structural & WGSL Reserved-Keyword Safety Checks', () => {
  const wgslReserved = [
    /\bmeta\b/,
    /\byield\b/,
    /\bself\b/,
    /\bstatic\b/,
    /\btarget\b/,
    /\bfilter\b/,
    /\busing\b/,
    /\bref\b/,
    /\bbox\b/,
  ];

  it('has all 7 compute entry points, aligned structs, <= 8 storage bindings, no reserved keywords, and no struct select()', () => {
    const src = FLUID_WGSL_SOURCE;
    expect(src.length).toBeGreaterThan(2500);

    // Verify all 7 compute entry points
    expect(src).toMatch(/@compute\s+@workgroup_size\(\s*4\s*,\s*4\s*,\s*4\s*\)\s+fn\s+stamp_obstacles\b/);
    expect(src).toMatch(/@compute\s+@workgroup_size\(\s*4\s*,\s*4\s*,\s*4\s*\)\s+fn\s+inject_and_forces\b/);
    expect(src).toMatch(/@compute\s+@workgroup_size\(\s*4\s*,\s*4\s*,\s*4\s*\)\s+fn\s+advect_grid\b/);
    expect(src).toMatch(/@compute\s+@workgroup_size\(\s*4\s*,\s*4\s*,\s*4\s*\)\s+fn\s+divergence\b/);
    expect(src).toMatch(/@compute\s+@workgroup_size\(\s*4\s*,\s*4\s*,\s*4\s*\)\s+fn\s+jacobi_pressure\b/);
    expect(src).toMatch(/@compute\s+@workgroup_size\(\s*4\s*,\s*4\s*,\s*4\s*\)\s+fn\s+project_vel\b/);
    expect(src).toMatch(/@compute\s+@workgroup_size\(\s*128\s*\)\s+fn\s+advect_puffs\b/);

    // Verify struct layouts match TypeScript byte sizes
    const paramsMatch = src.match(/struct\s+FluidParams\s*\{([^}]+)\}/);
    expect(paramsMatch).not.toBeNull();
    expect((paramsMatch![1].match(/:\s*u32\s*,/g) ?? []).length).toBe(8);
    expect((paramsMatch![1].match(/:\s*vec4<f32>\s*,/g) ?? []).length).toBe(4);

    const emMatch = src.match(/struct\s+FluidEmitterGpu\s*\{([^}]+)\}/);
    expect(emMatch).not.toBeNull();
    expect((emMatch![1].match(/vec4<f32>/g) ?? []).length).toBe(3);

    const obsMatch = src.match(/struct\s+FluidObstacleBox\s*\{([^}]+)\}/);
    expect(obsMatch).not.toBeNull();
    expect((obsMatch![1].match(/vec4<f32>/g) ?? []).length).toBe(2);

    const puffMatch = src.match(/struct\s+FluidPuff\s*\{([^}]+)\}/);
    expect(puffMatch).not.toBeNull();
    expect((puffMatch![1].match(/vec4<f32>/g) ?? []).length).toBe(4);

    // <= 8 storage bindings total across shader
    const storageBindings = src.match(/var<storage\b/g) ?? [];
    expect(storageBindings.length).toBeLessThanOrEqual(8);

    // Strip line comments and verify zero WGSL reserved keywords
    const codeOnly = src.replace(/\/\/[^\n]*/g, '');
    for (const kw of wgslReserved) {
      expect(codeOnly).not.toMatch(kw);
    }

    // Ensure NO struct select() calls
    const selectCalls = codeOnly.match(/\bselect\s*\([^;]+/g) ?? [];
    for (const call of selectCalls) {
      expect(call).not.toMatch(/FluidParams|FluidEmitterGpu|FluidObstacleBox|FluidPuff/);
    }

    // Verify balanced braces & parens
    let braces = 0;
    let parens = 0;
    for (const ch of src) {
      if (ch === '{') braces++;
      else if (ch === '}') braces--;
      else if (ch === '(') parens++;
      else if (ch === ')') parens--;
      expect(braces).toBeGreaterThanOrEqual(0);
      expect(parens).toBeGreaterThanOrEqual(0);
    }
    expect(braces).toBe(0);
    expect(parens).toBe(0);
  });
});

describe('GpuFluidSim Lifecycle, Bind Groups & Ring-Buffer Uploads (Mock GPUDevice)', () => {
  function createMockFluidDevice() {
    const writes: Array<{ label: string; byteOffset: number; byteLength: number }> = [];
    const dispatches: Array<{ pipeline: string; x: number; y: number; z: number }> = [];
    const clearedBuffers: string[] = [];
    const destroyedBuffers: string[] = [];
    const bglStorageCounts: Array<{ label: string; storageCount: number }> = [];

    const device = {
      features: new Set<string>(),
      createBuffer: (desc: GPUBufferDescriptor) => ({
        label: desc.label ?? '',
        size: desc.size,
        destroy: () => {
          destroyedBuffers.push(desc.label ?? '');
        },
      }),
      createShaderModule: () => ({}),
      createBindGroupLayout: (desc: GPUBindGroupLayoutDescriptor) => {
        const entries = Array.from(desc.entries);
        const storageCount = entries.filter(
          (e) => e.buffer && (e.buffer.type === 'storage' || e.buffer.type === 'read-only-storage'),
        ).length;
        bglStorageCounts.push({ label: desc.label ?? '', storageCount });
        return { label: desc.label ?? '' };
      },
      createPipelineLayout: () => ({}),
      createComputePipeline: (desc: GPUComputePipelineDescriptor) => ({
        label: desc.label ?? '',
      }),
      createBindGroup: (desc: GPUBindGroupDescriptor) => ({ label: desc.label ?? '' }),
      createCommandEncoder: () => ({
        beginComputePass: () => {
          let currentPipeline = '';
          return {
            setPipeline: (p: { label?: string }) => {
              currentPipeline = p.label ?? '';
            },
            setBindGroup: () => {},
            dispatchWorkgroups: (x: number, y = 1, z = 1) => {
              dispatches.push({ pipeline: currentPipeline, x, y, z });
            },
            end: () => {},
          };
        },
        clearBuffer: (buf: { label?: string }) => {
          clearedBuffers.push(buf.label ?? '');
        },
        finish: () => ({}),
      }),
      queue: {
        writeBuffer: (buf: { label?: string }, byteOffset: number, data: ArrayBufferView | ArrayBuffer) => {
          writes.push({
            label: buf.label ?? '',
            byteOffset,
            byteLength: data.byteLength,
          });
        },
        submit: () => {},
      },
    } as unknown as GPUDevice;

    return { device, writes, dispatches, clearedBuffers, destroyedBuffers, bglStorageCounts };
  }

  it('enforces <= 8 storage bindings per bind group, wraps puff ring buffer, dispatches full 6-Jacobi fluid step, and preserves external puffBuffer', () => {
    ensureWebGpuGlobals();
    const { device, writes, dispatches, clearedBuffers, destroyedBuffers, bglStorageCounts } =
      createMockFluidDevice();

    // External zero-copy puff buffer (e.g. from Three.js StorageInstancedBufferAttribute)
    const externalPuffBuf = {
      label: 'external-puff-buf',
      size: 12 * FLUID_PUFF_STRIDE_BYTES,
      destroy: () => {
        destroyedBuffers.push('external-puff-buf');
      },
    } as unknown as GPUBuffer;

    const sim = new GpuFluidSim({
      device,
      puffBuffer: externalPuffBuf,
      config: { nx: 16, ny: 16, nz: 12, maxPuffs: 12 },
    });

    expect(sim.puffBuffer).toBe(externalPuffBuf);
    expect(sim.maxPuffs).toBe(12);
    expect(sim.getStats().gridVoxels).toBe(16 * 16 * 12);

    // Every bind group layout has <= 8 storage bindings (actually <= 5!)
    expect(bglStorageCounts.length).toBeGreaterThanOrEqual(7);
    for (const bgl of bglStorageCounts) {
      expect(bgl.storageCount).toBeLessThanOrEqual(8);
    }

    // Idle step before any emitters/puffs does zero compute dispatches
    dispatches.length = 0;
    sim.step(1 / 60);
    expect(dispatches.length).toBe(0);

    // Stamp obstacle boxes updates obstacles buffer and stamps both velA and velB
    writes.length = 0;
    dispatches.length = 0;
    sim.setObstacleBoxes([
      { minX: -9, minY: -9, minZ: 0, maxX: 9, maxY: 9, maxZ: 54 },
      { minX: -20, minY: 12, minZ: 0, maxX: -12, maxY: 20, maxZ: 24 },
    ]);
    expect(writes.filter((w) => w.label === 'fluid-obstacles')).toEqual([
      { label: 'fluid-obstacles', byteOffset: 0, byteLength: 2 * 32 },
    ]);
    expect(dispatches.filter((d) => d.pipeline === 'fluid-stamp-obstacles').length).toBe(2);

    // Ring-buffer puff emit + wraparound across maxPuffs = 12
    const makePuff = (i: number): FluidPuffSpawn => ({
      pos: [i, -12, 1.5],
      vel: [2, 0, 5],
      radius: 1.2,
      growRate: 2.0,
      life: 5.0,
      density: 0.85,
      temp: 0.9,
      kind: FluidPuffKind.Fire,
      color: [0.1, 0.1, 0.1],
    });

    writes.length = 0;
    sim.emitPuffs(Array.from({ length: 8 }, (_, i) => makePuff(i)));
    expect(writes.filter((w) => w.label === 'external-puff-buf')).toEqual([
      { label: 'external-puff-buf', byteOffset: 0, byteLength: 8 * 64 },
    ]);
    expect(sim.getStats().emittedTotal).toBe(8);
    expect(sim.getStats().activePuffsEstimate).toBe(8);

    writes.length = 0;
    // Emit 7 more -> 4 at slots 8..11, then wraps 3 to slots 0..2
    sim.emitPuffs(Array.from({ length: 7 }, (_, i) => makePuff(10 + i)));
    expect(writes.filter((w) => w.label === 'external-puff-buf')).toEqual([
      { label: 'external-puff-buf', byteOffset: 8 * 64, byteLength: 4 * 64 },
      { label: 'external-puff-buf', byteOffset: 0, byteLength: 3 * 64 },
    ]);
    expect(sim.getStats().emittedTotal).toBe(15);
    expect(sim.getStats().activePuffsEstimate).toBe(12);

    // Queue emitters across two calls before step()
    const em: FluidEmitter = {
      pos: [0, -13, 1.2],
      radius: 4.5,
      vel: [0, 0, 6],
      radialSpeed: 18,
      dust: 0.3,
      fire: 1.0,
      soot: 0.8,
    };
    sim.injectEmitters([em, em]);
    sim.injectEmitters([em]);

    writes.length = 0;
    dispatches.length = 0;
    sim.step(1 / 60);

    // Uploaded all 3 queued emitters (3 * 48 = 144 bytes)
    expect(writes.filter((w) => w.label === 'fluid-emitters')).toEqual([
      { label: 'fluid-emitters', byteOffset: 0, byteLength: 3 * 48 },
    ]);

    // Exact compute dispatch pipeline sequence: inject -> advect -> div -> 6x jacobi -> project -> advect_puffs
    const names = dispatches.map((d) => d.pipeline);
    expect(names).toEqual([
      'fluid-inject-forces',
      'fluid-advect-grid',
      'fluid-divergence',
      'fluid-jacobi-pressure',
      'fluid-jacobi-pressure',
      'fluid-jacobi-pressure',
      'fluid-jacobi-pressure',
      'fluid-jacobi-pressure',
      'fluid-jacobi-pressure',
      'fluid-project-vel',
      'fluid-advect-puffs',
    ]);

    // Reset clears grid & puffs cleanly
    clearedBuffers.length = 0;
    sim.reset();
    expect(clearedBuffers).toContain('fluid-vel-a');
    expect(clearedBuffers).toContain('fluid-scal-a');
    expect(clearedBuffers).toContain('external-puff-buf');
    expect(sim.getStats().emittedTotal).toBe(0);
    expect(sim.getStats().activePuffsEstimate).toBe(0);

    // Destroy cleans up internal buffers but NEVER destroys caller-owned external puffBuffer
    destroyedBuffers.length = 0;
    sim.destroy();
    expect(destroyedBuffers).not.toContain('external-puff-buf');
    expect(destroyedBuffers).toContain('fluid-vel-a');
    expect(destroyedBuffers).toContain('fluid-scal-a');
  });
});

describe('GpuAvbdSolver Milestone 4 Helpers (markBodiesFlags & scaleBodyHalfExtents)', () => {
  it('sets/clears BodyFlag.Burnt without touching pos/vel/heat/paint, and updates halfExtents without altering shapeId', () => {
    ensureWebGpuGlobals();

    const bodyMem = new Uint8Array(4 * 128);
    const device = {
      features: new Set<string>(),
      createBuffer: (desc: GPUBufferDescriptor) => ({
        label: desc.label ?? '',
        size: desc.size,
        destroy: () => {},
      }),
      createShaderModule: () => ({}),
      createBindGroupLayout: () => ({}),
      createPipelineLayout: () => ({}),
      createComputePipeline: () => ({}),
      createBindGroup: () => ({}),
      queue: {
        writeBuffer: (buf: { label?: string }, byteOffset: number, data: ArrayBufferView | ArrayBuffer) => {
          if (buf.label === 'avbd-bodies') {
            const bytes = ArrayBuffer.isView(data)
              ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
              : new Uint8Array(data);
            bodyMem.set(bytes, byteOffset);
          }
        },
        submit: () => {},
      },
    } as unknown as GPUDevice;

    const hulls = buildHullLibrary(4, 11);
    const hf = new DeformableHeightfield({ width: 8, height: 8, extent: 16 });
    const solver = new GpuAvbdSolver({
      device,
      hulls,
      heightfield: hf,
      config: { maxBodies: 4 },
    });

    const carFlags = packBodyHeat(packBodyPaint(BodyFlag.Car, 3), 0.72);
    solver.addBodies([
      {
        pos: [2.5, -13.2, 0.85],
        vel: [1.5, -0.5, 0.2],
        halfExtents: [1.05, 0.825, 0.29],
        mass: 0.32,
        shapeId: 2,
        flags: carFlags,
      },
    ]);

    const f32 = new Float32Array(bodyMem.buffer);

    // 1. markBodiesFlags: set BodyFlag.Burnt -> preserves pos, vel, heat, paintId, Car flag
    solver.markBodiesFlags([{ index: 0, setMask: BodyFlag.Burnt }]);

    expect(f32[B_POS_X]).toBeCloseTo(2.5);
    expect(f32[B_POS_Y]).toBeCloseTo(-13.2);
    expect(f32[B_POS_Z]).toBeCloseTo(0.85);
    expect(f32[B_VEL_X]).toBeCloseTo(1.5);
    expect(f32[B_VEL_Y]).toBeCloseTo(-0.5);
    expect(f32[B_VEL_Z]).toBeCloseTo(0.2);

    const flagsAfterBurn = f32ToU32Bits(f32[15]);
    expect(flagsAfterBurn & BodyFlag.Burnt).toBe(BodyFlag.Burnt);
    expect(flagsAfterBurn & BodyFlag.Car).toBe(BodyFlag.Car);
    expect(unpackBodyPaint(flagsAfterBurn)).toBe(3);
    expect(unpackBodyHeat(flagsAfterBurn)).toBeCloseTo(0.72, 2);

    // Clear BodyFlag.Burnt cleanly
    solver.markBodiesFlags([{ index: 0, clearMask: BodyFlag.Burnt }]);
    const flagsAfterClear = f32ToU32Bits(f32[15]);
    expect(flagsAfterClear & BodyFlag.Burnt).toBe(0);
    expect(flagsAfterClear & BodyFlag.Car).toBe(BodyFlag.Car);
    expect(unpackBodyPaint(flagsAfterClear)).toBe(3);
    expect(unpackBodyHeat(flagsAfterClear)).toBeCloseTo(0.72, 2);

    // 2. scaleBodyHalfExtents: flatten cabin roof Z half-extent while preserving shapeId = 2 and pose
    solver.scaleBodyHalfExtents([{ index: 0, halfExtents: [1.12, 0.86, 0.11] }]);

    expect(f32[B_HALF_X]).toBeCloseTo(1.12);
    expect(f32[B_HALF_Y]).toBeCloseTo(0.86);
    expect(f32[B_HALF_Z]).toBeCloseTo(0.11);
    expect(f32ToU32Bits(f32[B_SHAPE_ID])).toBe(2);
    expect(f32[B_POS_X]).toBeCloseTo(2.5);
    expect(f32[B_POS_Z]).toBeCloseTo(0.85);

    // Out-of-range indices are safely ignored
    solver.markBodiesFlags([{ index: 99, setMask: BodyFlag.Burnt }]);
    solver.scaleBodyHalfExtents([{ index: -1, halfExtents: [1, 1, 1] }]);

    expect(BODY_STRIDE_FLOATS).toBe(32);
    solver.destroy();
  });
});
