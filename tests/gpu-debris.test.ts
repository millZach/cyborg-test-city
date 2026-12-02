import { describe, expect, it } from 'vitest';
import { storage, vec3 } from 'three/tsl';
import * as THREE from 'three/webgpu';
import {
  BODY_HEAT_MASK,
  BODY_HEAT_SHIFT,
  BODY_STRIDE_FLOATS,
  BodyFlag,
  DEBRIS_STRIDE_BYTES,
  DEBRIS_STRIDE_FLOATS,
  DEBRIS_VEC4_COUNT,
  DEFAULT_MAX_DEBRIS,
  DebrisKind,
  packBodyHeat,
  unpackBodyHeat,
  type MicroDebrisSpawn,
} from '../src/physics/types.ts';
import {
  DEBRIS_FLAG_ON_OBSTACLE,
  DEBRIS_FLAG_SETTLED,
  DEBRIS_WGSL_SOURCE,
  D_ANG_SPEED,
  D_COL_B,
  D_COL_G,
  D_COL_R,
  D_LIFE,
  D_POS_X,
  D_POS_Y,
  D_POS_Z,
  D_ROT_X,
  D_ROT_Y,
  D_ROT_Z,
  D_SIZE,
  D_VEL_X,
  D_VEL_Y,
  D_VEL_Z,
  GpuDebrisSim,
  MAX_DEBRIS_OBSTACLES,
  packDebrisKindFlags,
  packDebrisParticle,
  unpackDebrisFlags,
  unpackDebrisHeat,
  unpackDebrisKind,
  unpackDebrisKindFlags,
  unpackDebrisSeed,
} from '../src/physics/gpu/debris-sim.ts';
import {
  GpuAvbdSolver,
  WGSL_SOURCES,
  computeDownwardImpactLoads,
  f32ToU32Bits,
  packBody,
} from '../src/physics/gpu/avbd-solver.ts';
import { buildHullLibrary } from '../src/physics/shapes.ts';
import { DeformableHeightfield } from '../src/physics/heightfield.ts';
import { createGlassDebrisMesh } from '../src/render/glass-debris.ts';

describe('65k GPU Secondary Debris Layout & Bit-Packing', () => {
  it('batches planar glass with transparent faces, glass edges and opaque surface depth testing', () => {
    const buffer = new THREE.StorageInstancedBufferAttribute(new Float32Array(DEBRIS_STRIDE_FLOATS), 4);
    const data = storage(buffer, 'vec4', DEBRIS_VEC4_COUNT).toReadOnly();
    const glass = createGlassDebrisMesh(data, vec3(0, 0, 1), () => vec3(0.5), (_rotation, point) => point);
    expect(glass.material.transparent).toBe(true);
    expect(glass.material.depthTest).toBe(true);
    expect(glass.material.depthWrite).toBe(false);
    expect(glass.material.forceSinglePass).toBe(true);
    expect(glass.geometry.instanceCount).toBe(0);
    const positions = glass.geometry.getAttribute('position');
    const edge = glass.geometry.getAttribute('aSliverEdge');
    expect(Array.from({ length: positions.count }, (_, i) => positions.getZ(i))).toEqual(Array(12).fill(0));
    expect(Array.from(edge.array)).toEqual([0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1]);
    glass.geometry.dispose();
    glass.material.dispose();
  });

  it('matches the 64-byte (16-float, 4x vec4) debris contract and 65536 default capacity', () => {
    expect(DEBRIS_STRIDE_FLOATS).toBe(16);
    expect(DEBRIS_STRIDE_BYTES).toBe(64);
    expect(DEBRIS_VEC4_COUNT).toBe(4);
    expect(DEFAULT_MAX_DEBRIS).toBe(65536);
    expect(MAX_DEBRIS_OBSTACLES).toBe(64);
  });

  it('packs and unpacks all DebrisKind values, flags, 8-bit heat, and spin seeds cleanly', () => {
    const kinds: DebrisKind[] = [
      DebrisKind.ConcreteChip,
      DebrisKind.AsphaltGravel,
      DebrisKind.GlassShard,
      DebrisKind.MoltenSlag,
      DebrisKind.Spark,
    ];
    const flagCases = [0, DEBRIS_FLAG_SETTLED, DEBRIS_FLAG_SETTLED | DEBRIS_FLAG_ON_OBSTACLE];

    for (const kind of kinds) {
      for (const flags of flagCases) {
        for (const heat of [0, 0.25, 0.5, 0.85, 1.0]) {
          const seed = (kind * 37 + flags + Math.round(heat * 100)) & 0xff;
          const packed = packDebrisKindFlags(kind, heat, flags, seed);
          expect(unpackDebrisKind(packed)).toBe(kind);
          expect(unpackDebrisFlags(packed)).toBe(flags);
          expect(unpackDebrisHeat(packed)).toBeCloseTo(heat, 2);
          expect(unpackDebrisSeed(packed)).toBe(seed);
        }
      }
    }

    // Clamp out-of-range heat cleanly to [0, 1]
    expect(unpackDebrisHeat(packDebrisKindFlags(DebrisKind.Spark, -0.5))).toBe(0);
    expect(unpackDebrisHeat(packDebrisKindFlags(DebrisKind.Spark, 2.5))).toBe(1);
  });

  it('packs a MicroDebrisSpawn into exact 64-byte layout with kind defaults and custom overrides', () => {
    const buf = new Float32Array(DEBRIS_STRIDE_FLOATS * 3);

    const concrete: MicroDebrisSpawn = {
      pos: [3.25, -4.5, 18.75],
      vel: [6.0, -2.5, 4.2],
      size: 0.11,
      kind: DebrisKind.ConcreteChip,
      color: [0.65, 0.62, 0.58],
      life: 16.0,
      angSpeed: 9.5,
    };
    packDebrisParticle(concrete, buf, DEBRIS_STRIDE_FLOATS);
    const off = DEBRIS_STRIDE_FLOATS;

    expect(buf[off + D_POS_X]).toBeCloseTo(3.25);
    expect(buf[off + D_POS_Y]).toBeCloseTo(-4.5);
    expect(buf[off + D_POS_Z]).toBeCloseTo(18.75);
    expect(buf[off + D_SIZE]).toBeCloseTo(0.11);

    expect(buf[off + D_VEL_X]).toBeCloseTo(6.0);
    expect(buf[off + D_VEL_Y]).toBeCloseTo(-2.5);
    expect(buf[off + D_VEL_Z]).toBeCloseTo(4.2);
    expect(buf[off + D_LIFE]).toBeCloseTo(16.0);

    expect(Number.isFinite(buf[off + D_ROT_X])).toBe(true);
    expect(Number.isFinite(buf[off + D_ROT_Y])).toBe(true);
    expect(Number.isFinite(buf[off + D_ROT_Z])).toBe(true);
    expect(buf[off + D_ANG_SPEED]).toBeCloseTo(9.5);

    expect(buf[off + D_COL_R]).toBeCloseTo(0.65);
    expect(buf[off + D_COL_G]).toBeCloseTo(0.62);
    expect(buf[off + D_COL_B]).toBeCloseTo(0.58);

    const packedConcrete = unpackDebrisKindFlags(buf, off);
    expect(unpackDebrisKind(packedConcrete)).toBe(DebrisKind.ConcreteChip);
    expect(unpackDebrisFlags(packedConcrete)).toBe(0);
    expect(unpackDebrisHeat(packedConcrete)).toBe(0);

    // MoltenSlag without explicit heat defaults to glowing heat = 1.0
    const slag: MicroDebrisSpawn = {
      pos: [0, 0, 20],
      vel: [1, 2, 3],
      size: 0.08,
      kind: DebrisKind.MoltenSlag,
      color: [1.0, 0.45, 0.08],
      life: 3.5,
    };
    packDebrisParticle(slag, buf, DEBRIS_STRIDE_FLOATS * 2);
    const packedSlag = unpackDebrisKindFlags(buf, DEBRIS_STRIDE_FLOATS * 2);
    expect(unpackDebrisKind(packedSlag)).toBe(DebrisKind.MoltenSlag);
    expect(unpackDebrisHeat(packedSlag)).toBeCloseTo(1.0, 3);
    expect(buf[DEBRIS_STRIDE_FLOATS * 2 + D_ANG_SPEED]).toBeGreaterThan(0);

    // GlassShard with explicit heat = 0.0 stays unheated
    const glass: MicroDebrisSpawn = {
      pos: [-9, 4, 15],
      vel: [-8, 1, 2],
      size: 0.14,
      kind: DebrisKind.GlassShard,
      color: [0.78, 0.90, 0.98],
      life: 20.0,
      heat: 0,
    };
    packDebrisParticle(glass, buf, 0);
    const packedGlass = unpackDebrisKindFlags(buf, 0);
    expect(unpackDebrisKind(packedGlass)).toBe(DebrisKind.GlassShard);
    expect(unpackDebrisHeat(packedGlass)).toBe(0);
  });
});

describe('debris.wgsl & Milestone 3 Solver WGSL Structural Contracts', () => {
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

  it('debris.wgsl has valid entry point, aligned structs, <= 8 storage bindings, no reserved keywords, and no struct select()', () => {
    const src = DEBRIS_WGSL_SOURCE;
    expect(src.length).toBeGreaterThan(1000);

    // Entry point with workgroup_size(128)
    expect(src).toMatch(/@compute\s+@workgroup_size\(\s*128\s*\)\s+fn\s+step_debris\b/);

    // struct DebrisParticle = 4 vec4<f32> (64 bytes)
    const particleMatch = src.match(/struct\s+DebrisParticle\s*\{([^}]+)\}/);
    expect(particleMatch).not.toBeNull();
    expect((particleMatch![1].match(/vec4<f32>/g) ?? []).length).toBe(4);

    // struct DebrisParams = 12 scalar u32/f32 fields (48 bytes = 3 x vec4)
    const paramsMatch = src.match(/struct\s+DebrisParams\s*\{([^}]+)\}/);
    expect(paramsMatch).not.toBeNull();
    expect((paramsMatch![1].match(/:\s*(u32|f32)\s*,/g) ?? []).length).toBe(12);

    // struct ObstacleBox = 2 vec4<f32> (32 bytes)
    const obsMatch = src.match(/struct\s+ObstacleBox\s*\{([^}]+)\}/);
    expect(obsMatch).not.toBeNull();
    expect((obsMatch![1].match(/vec4<f32>/g) ?? []).length).toBe(2);

    // <= 8 storage bindings
    const storageBindings = src.match(/var<storage\b/g) ?? [];
    expect(storageBindings.length).toBeLessThanOrEqual(8);

    // Strip line comments and check reserved words
    const codeOnly = src.replace(/\/\/[^\n]*/g, '');
    for (const kw of wgslReserved) {
      expect(codeOnly).not.toMatch(kw);
    }

    // Ensure NO struct select() calls (select() only used on scalars/vectors, never DebrisParticle/ObstacleBox)
    const selectCalls = codeOnly.match(/\bselect\s*\([^;]+/g) ?? [];
    for (const call of selectCalls) {
      expect(call).not.toMatch(/DebrisParticle|ObstacleBox|DebrisParams/);
    }

    // Balanced braces & parens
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

  it('broadphase.wgsl and sleep.wgsl skip BodyFlag.Parked (2048u) cleanly', () => {
    expect(BodyFlag.Parked).toBe(2048);
    expect(WGSL_SOURCES.broadphase).toMatch(/FLAG_PARKED\s*:\s*u32\s*=\s*2048u/);
    expect(WGSL_SOURCES.broadphase).toMatch(/FLAG_PARKED/);
    expect(WGSL_SOURCES.sleep).toMatch(/FLAG_PARKED\s*:\s*u32\s*=\s*2048u/);
    expect(WGSL_SOURCES.sleep).toMatch(/fn\s+isBodyParked\b/);
  });
});

describe('Real-Time Body Heat Packing (packBodyHeat / unpackBodyHeat)', () => {
  it('roundtrips 8-bit heat in bits 16..23 while preserving all lower BodyFlag bits 0..15', () => {
    expect(BODY_HEAT_SHIFT).toBe(16);
    expect(BODY_HEAT_MASK).toBe(0xff << 16);

    const baseFlagCases = [
      BodyFlag.None,
      BodyFlag.Steel,
      BodyFlag.Steel | BodyFlag.Static,
      BodyFlag.Concrete | BodyFlag.FracturedChunk,
      BodyFlag.Facade | BodyFlag.Sleeping,
      BodyFlag.Core | BodyFlag.Static | BodyFlag.Parked,
      0xffff,
    ];

    for (const base of baseFlagCases) {
      for (const heat of [0, 0.1, 0.5, 0.78, 1.0]) {
        const packed = packBodyHeat(base, heat);
        expect(packed & 0xffff).toBe(base & 0xffff);
        expect(unpackBodyHeat(packed)).toBeCloseTo(heat, 2);
      }
      // Clamping checks
      expect(unpackBodyHeat(packBodyHeat(base, -1.0))).toBe(0);
      expect(unpackBodyHeat(packBodyHeat(base, 3.0))).toBe(1);
      expect(packBodyHeat(base, 3.0) & 0xffff).toBe(base & 0xffff);
    }
  });
});

describe('Dynamic-to-Standing Impact Detection (computeDownwardImpactLoads)', () => {
  const STOREYS = 15;
  const STOREY_H = 3.6;
  const HALF_FOOT = 9.5;

  it('produces realistic kN slam loads when heavy fast-falling blocks hit the highest surviving lower storey', () => {
    // Storeys 0..4 are standing (top standing slab at z = 5 * 3.6 = 18.0 m); storeys 5..14 collapsed
    const standing = new Uint8Array(STOREYS);
    for (let s = 0; s <= 4; s++) standing[s] = 1;

    const bodies = new Float32Array(5 * BODY_STRIDE_FLOATS);

    // Body 0: heavy 24t falling slab at z = 18.6, halfZ = 0.25, vz = -12 m/s -> F = 24 * 12 / 0.12 = 2400 kN
    packBody(
      {
        pos: [2.0, 2.0, 18.6],
        vel: [0, 0, -12.0],
        halfExtents: [2.5, 2.5, 0.25],
        mass: 24,
        flags: BodyFlag.Concrete,
      },
      bodies,
      0 * BODY_STRIDE_FLOATS,
    );

    // Body 1: second 18t falling block in SAME grid zone (2.5, 2.5) at z = 19.0, vz = -10 m/s -> F = 18 * 10 / 0.12 = 1500 kN
    packBody(
      {
        pos: [3.0, 3.0, 19.0],
        vel: [0.5, -0.3, -10.0],
        halfExtents: [1.5, 1.5, 0.4],
        mass: 18,
        flags: BodyFlag.Core,
      },
      bodies,
      1 * BODY_STRIDE_FLOATS,
    );

    // Body 2: heavy 30t block in OPPOSITE corner (-6, -6) at z = 18.4, vz = -8.4 m/s -> F = 30 * 8.4 / 0.12 = 2100 kN
    packBody(
      {
        pos: [-6.0, -6.0, 18.4],
        vel: [0, 0, -8.4],
        halfExtents: [1.5, 1.5, 0.5],
        mass: 30,
        flags: BodyFlag.Concrete,
      },
      bodies,
      2 * BODY_STRIDE_FLOATS,
    );

    // Body 3: resting/slow debris at z = 18.5, vz = -1.5 m/s -> MUST be ignored (0 kN)
    packBody(
      {
        pos: [0, 0, 18.5],
        vel: [0, 0, -1.5],
        halfExtents: [1.0, 1.0, 0.4],
        mass: 50,
        flags: BodyFlag.Concrete,
      },
      bodies,
      3 * BODY_STRIDE_FLOATS,
    );

    // Body 4: fast-falling block way up at z = 38.0 (far above standing storey 4 slab at z=18) -> MUST be ignored
    packBody(
      {
        pos: [0, 0, 38.0],
        vel: [0, 0, -14.0],
        halfExtents: [1.5, 1.5, 0.4],
        mass: 40,
        flags: BodyFlag.Concrete,
      },
      bodies,
      4 * BODY_STRIDE_FLOATS,
    );

    const loads = computeDownwardImpactLoads(bodies, 5, STOREYS, STOREY_H, HALF_FOOT, standing);
    expect(loads.length).toBe(2);

    // Sorted descending: first zone sums Body 0 (2400 kN) + Body 1 (1500 kN) = 3900 kN on storey 4
    expect(loads[0].storey).toBe(4);
    expect(loads[0].forceKN).toBeCloseTo(3900, 1);
    expect(loads[0].x).toBeCloseTo((2.0 * 2400 + 3.0 * 1500) / 3900, 3);
    expect(loads[0].y).toBeCloseTo((2.0 * 2400 + 3.0 * 1500) / 3900, 3);

    // Second zone: Body 2 (2100 kN) on storey 4 at (-6, -6)
    expect(loads[1].storey).toBe(4);
    expect(loads[1].forceKN).toBeCloseTo(2100, 1);
    expect(loads[1].x).toBeCloseTo(-6.0, 3);
    expect(loads[1].y).toBeCloseTo(-6.0, 3);
  });

  it('returns zero impact loads for slow, sleeping, static, parked, or out-of-footprint bodies', () => {
    const standing = new Uint8Array(STOREYS).fill(1);
    const bodies = new Float32Array(5 * BODY_STRIDE_FLOATS);
    const topSlabZ = STOREYS * STOREY_H;

    // 0: Slow dynamic body (vz = -2.9 > -3.0)
    packBody(
      { pos: [0, 0, topSlabZ + 0.3], vel: [0, 0, -2.9], halfExtents: [1, 1, 0.3], mass: 20 },
      bodies,
      0 * BODY_STRIDE_FLOATS,
    );
    // 1: Sleeping dynamic body
    packBody(
      {
        pos: [0, 0, topSlabZ + 0.3],
        vel: [0, 0, -15],
        halfExtents: [1, 1, 0.3],
        mass: 20,
        flags: BodyFlag.Sleeping,
      },
      bodies,
      1 * BODY_STRIDE_FLOATS,
    );
    // 2: Static body
    packBody(
      {
        pos: [0, 0, topSlabZ + 0.3],
        vel: [0, 0, -15],
        halfExtents: [1, 1, 0.3],
        mass: 0,
        flags: BodyFlag.Static,
      },
      bodies,
      2 * BODY_STRIDE_FLOATS,
    );
    // 3: Parked body
    packBody(
      {
        pos: [0, 0, topSlabZ + 0.3],
        vel: [0, 0, -15],
        halfExtents: [1, 1, 0.3],
        mass: 20,
        flags: BodyFlag.Parked,
      },
      bodies,
      3 * BODY_STRIDE_FLOATS,
    );
    // 4: Out-of-footprint fast body
    packBody(
      { pos: [25, 0, topSlabZ + 0.3], vel: [0, 0, -15], halfExtents: [1, 1, 0.3], mass: 20 },
      bodies,
      4 * BODY_STRIDE_FLOATS,
    );

    const loads = computeDownwardImpactLoads(bodies, 5, STOREYS, STOREY_H, HALF_FOOT, standing);
    expect(loads).toEqual([]);
  });
});

describe('GpuDebrisSim Ring-Buffer Upload & Lifecycle (Mock GPUDevice)', () => {
  function createMockGpuDevice() {
    const writes: Array<{ label: string; byteOffset: number; byteLength: number }> = [];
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
      createCommandEncoder: () => ({
        beginComputePass: () => ({
          setPipeline: () => {},
          setBindGroup: () => {},
          dispatchWorkgroups: () => {},
          end: () => {},
        }),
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

    return { device, writes };
  }

  it('wraps ring-buffer writeBuffer slices cleanly at maxDebris and tracks stats/reset', () => {
    // Ensure GPUBufferUsage & GPUShaderStage globals exist in Node Vitest environment
    const g = globalThis as Record<string, unknown>;
    if (!g.GPUBufferUsage) {
      g.GPUBufferUsage = { STORAGE: 128, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 64, MAP_READ: 1, QUERY_RESOLVE: 512 };
    }
    if (!g.GPUShaderStage) {
      g.GPUShaderStage = { COMPUTE: 4 };
    }

    const { device, writes } = createMockGpuDevice();
    const hf = new DeformableHeightfield({ width: 16, height: 16, extent: 32 });
    const sim = new GpuDebrisSim({ device, maxDebris: 10, heightfield: hf });

    const makeSpawn = (i: number): MicroDebrisSpawn => ({
      pos: [i, 0, 5],
      vel: [1, 0, 2],
      size: 0.1,
      kind: DebrisKind.ConcreteChip,
      color: [0.6, 0.6, 0.6],
      life: 10,
    });

    writes.length = 0;

    // Emit 7 -> single contiguous write at byteOffset 0 (7 * 64 = 448 B)
    sim.emit(Array.from({ length: 7 }, (_, i) => makeSpawn(i)));
    const particleWrites1 = writes.filter((w) => w.label === 'debris-particles');
    expect(particleWrites1).toEqual([{ label: 'debris-particles', byteOffset: 0, byteLength: 7 * 64 }]);
    expect(sim.getStats().emittedTotal).toBe(7);
    expect(sim.getStats().activeEstimate).toBe(7);

    writes.length = 0;

    // Emit 6 -> wraps across capacity 10: 3 at slot 7 (byteOffset 448), then 3 at slot 0 (byteOffset 0)
    sim.emit(Array.from({ length: 6 }, (_, i) => makeSpawn(10 + i)));
    const particleWrites2 = writes.filter((w) => w.label === 'debris-particles');
    expect(particleWrites2).toEqual([
      { label: 'debris-particles', byteOffset: 7 * 64, byteLength: 3 * 64 },
      { label: 'debris-particles', byteOffset: 0, byteLength: 3 * 64 },
    ]);
    expect(sim.getStats().emittedTotal).toBe(13);
    expect(sim.getStats().activeEstimate).toBe(10);

    // Obstacle upload clamps at MAX_DEBRIS_OBSTACLES
    writes.length = 0;
    sim.setObstacles([
      { minX: -9, minY: -9, minZ: 3.3, maxX: 9, maxY: 9, maxZ: 3.6 },
      { minX: -9, minY: -9, minZ: 6.9, maxX: 9, maxY: 9, maxZ: 7.2 },
    ]);
    const obsWrites = writes.filter((w) => w.label === 'debris-obstacles');
    expect(obsWrites).toEqual([{ label: 'debris-obstacles', byteOffset: 0, byteLength: 2 * 32 }]);

    // Step and reset cleanly
    sim.step(1 / 60);
    sim.reset();
    expect(sim.getStats().emittedTotal).toBe(0);
    expect(sim.getStats().activeEstimate).toBe(0);
    sim.emit([{ ...makeSpawn(0), kind: DebrisKind.GlassShard, life: 0.01 }]);
    sim.step(1 / 60);
    expect(sim.getStats().activeEstimate).toBe(0);
    sim.destroy();
  });

  it('GpuAvbdSolver.parkBodies and setBodyHeat write exact GPU buffer slices while preserving flags', () => {
    const g = globalThis as Record<string, unknown>;
    if (!g.GPUBufferUsage) {
      g.GPUBufferUsage = {
        STORAGE: 128,
        COPY_SRC: 4,
        COPY_DST: 8,
        UNIFORM: 64,
        INDIRECT: 256,
        MAP_READ: 1,
        QUERY_RESOLVE: 512,
      };
    } else if ((g.GPUBufferUsage as Record<string, number>).INDIRECT === undefined) {
      (g.GPUBufferUsage as Record<string, number>).INDIRECT = 256;
    }
    if (!g.GPUShaderStage) {
      g.GPUShaderStage = { COMPUTE: 4 };
    }

    const bodyMem = new Uint8Array(8 * 128);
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

    const hulls = buildHullLibrary(4, 7);
    const hf = new DeformableHeightfield({ width: 8, height: 8, extent: 16 });
    const solver = new GpuAvbdSolver({
      device,
      hulls,
      heightfield: hf,
      config: { maxBodies: 8 },
    });

    solver.addBodies([
      {
        pos: [1, 2, 10],
        halfExtents: [1, 1, 0.2],
        mass: 5,
        flags: BodyFlag.Concrete | BodyFlag.Sleeping,
      },
      {
        pos: [3, 4, 15],
        halfExtents: [0.2, 0.2, 1.5],
        mass: 0,
        flags: BodyFlag.Steel | BodyFlag.Static,
      },
    ]);

    // Park body 0: must move to [-40000, -40000, -5000], invMass=0, vel=0, Static|Parked set, Sleeping cleared
    solver.parkBodies([0]);
    const f32 = new Float32Array(bodyMem.buffer);
    expect(f32[0]).toBe(-40000);
    expect(f32[1]).toBe(-40000);
    expect(f32[2]).toBe(-5000);
    expect(f32[3]).toBe(0); // invMass
    expect(f32[8]).toBe(0);
    expect(f32[9]).toBe(0);
    expect(f32[10]).toBe(0);
    const flags0 = f32ToU32Bits(f32[15]);
    expect(flags0 & BodyFlag.Parked).toBe(BodyFlag.Parked);
    expect(flags0 & BodyFlag.Static).toBe(BodyFlag.Static);
    expect(flags0 & BodyFlag.Concrete).toBe(BodyFlag.Concrete);
    expect(flags0 & BodyFlag.Sleeping).toBe(0);

    // Heat body 1 (steel column) to 0.8: bits 16..23 updated, lower Steel|Static flags preserved
    solver.setBodyHeat([{ index: 1, heat: 0.8 }]);
    const flags1 = f32ToU32Bits(f32[BODY_STRIDE_FLOATS + 15]);
    expect(flags1 & 0xffff).toBe(BodyFlag.Steel | BodyFlag.Static);
    expect(unpackBodyHeat(flags1)).toBeCloseTo(0.8, 2);

    // Releasing body 1 dynamically preserves its glowing heat bits!
    solver.setBodiesDynamic([
      { index: 1, mass: 1.2, halfExtents: [0.2, 0.2, 1.5], shapeId: 0, flags: BodyFlag.Steel },
    ]);
    const flags1Dyn = f32ToU32Bits(f32[BODY_STRIDE_FLOATS + 15]);
    expect(flags1Dyn & BodyFlag.Static).toBe(0);
    expect(flags1Dyn & BodyFlag.Steel).toBe(BodyFlag.Steel);
    expect(unpackBodyHeat(flags1Dyn)).toBeCloseTo(0.8, 2);

    solver.destroy();
  });
});
