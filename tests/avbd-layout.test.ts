import { describe, expect, it } from 'vitest';
import {
  BODY_STRIDE_BYTES,
  BODY_STRIDE_FLOATS,
  BODY_VEC4_COUNT,
  B_ANG_X,
  B_ANG_Y,
  B_ANG_Z,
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
  B_SLEEP_TIMER,
  B_VEL_X,
  B_VEL_Y,
  B_VEL_Z,
  BodyFlag,
  SHAPE_OBB,
  type BodySpawn,
} from '../src/physics/types.ts';
import { buildHullLibrary, computeBodyInvInertia } from '../src/physics/shapes.ts';
import {
  HASH_TABLE_SIZE,
  WGSL_SOURCES,
  f32ToU32Bits,
  packBody,
  packHullLibraryBlob,
  u32ToF32Bits,
  unpackBodyFlags,
  unpackBodyShapeId,
} from '../src/physics/gpu/avbd-solver.ts';

describe('AVBD Body Buffer Layout & Packing', () => {
  it('matches the 128-byte (32-float, 8x vec4) body contract', () => {
    expect(BODY_STRIDE_FLOATS).toBe(32);
    expect(BODY_STRIDE_BYTES).toBe(128);
    expect(BODY_VEC4_COUNT).toBe(8);
  });

  it('packs a dynamic OBB BodySpawn with normalized quaternion, prevPose, and exact inertia', () => {
    const hulls = buildHullLibrary(12, 42);
    const buf = new Float32Array(BODY_STRIDE_FLOATS * 2);
    const spawn: BodySpawn = {
      pos: [1.5, -2.25, 8.0],
      quat: [0, 0, 2, 2], // unnormalized 90-deg Z rotation
      vel: [3, -4, 5],
      angVel: [0.1, -0.2, 0.3],
      halfExtents: [0.5, 0.4, 0.3],
      mass: 2.5,
      shapeId: SHAPE_OBB,
      friction: 0.72,
      restitution: 0.12,
      flags: BodyFlag.Asphalt,
    };

    packBody(spawn, buf, BODY_STRIDE_FLOATS, hulls);
    const off = BODY_STRIDE_FLOATS;

    expect(buf[off + B_POS_X]).toBeCloseTo(1.5);
    expect(buf[off + B_POS_Y]).toBeCloseTo(-2.25);
    expect(buf[off + B_POS_Z]).toBeCloseTo(8.0);
    expect(buf[off + B_INV_MASS]).toBeCloseTo(1 / 2.5);

    const s = Math.SQRT1_2;
    expect(buf[off + B_QUAT_X]).toBeCloseTo(0);
    expect(buf[off + B_QUAT_Y]).toBeCloseTo(0);
    expect(buf[off + B_QUAT_Z]).toBeCloseTo(s);
    expect(buf[off + B_QUAT_W]).toBeCloseTo(s);

    expect(buf[off + B_VEL_X]).toBeCloseTo(3);
    expect(buf[off + B_VEL_Y]).toBeCloseTo(-4);
    expect(buf[off + B_VEL_Z]).toBeCloseTo(5);
    expect(buf[off + B_SLEEP_TIMER]).toBe(0);

    expect(buf[off + B_ANG_X]).toBeCloseTo(0.1);
    expect(buf[off + B_ANG_Y]).toBeCloseTo(-0.2);
    expect(buf[off + B_ANG_Z]).toBeCloseTo(0.3);
    expect(unpackBodyFlags(buf, off)).toBe(BodyFlag.Asphalt);

    const expectedInvI = computeBodyInvInertia(spawn.halfExtents, spawn.mass, SHAPE_OBB, hulls);
    expect(buf[off + B_INV_I_X]).toBeCloseTo(expectedInvI[0], 5);
    expect(buf[off + B_INV_I_Y]).toBeCloseTo(expectedInvI[1], 5);
    expect(buf[off + B_INV_I_Z]).toBeCloseTo(expectedInvI[2], 5);
    expect(buf[off + B_FRICTION]).toBeCloseTo(0.72);

    expect(buf[off + B_HALF_X]).toBeCloseTo(0.5);
    expect(buf[off + B_HALF_Y]).toBeCloseTo(0.4);
    expect(buf[off + B_HALF_Z]).toBeCloseTo(0.3);
    expect(unpackBodyShapeId(buf, off)).toBe(SHAPE_OBB);

    expect(buf[off + B_PREV_POS_X]).toBeCloseTo(1.5);
    expect(buf[off + B_PREV_POS_Y]).toBeCloseTo(-2.25);
    expect(buf[off + B_PREV_POS_Z]).toBeCloseTo(8.0);
    expect(buf[off + B_RESTITUTION]).toBeCloseTo(0.12);

    expect(buf[off + B_PREV_QUAT_X]).toBeCloseTo(0);
    expect(buf[off + B_PREV_QUAT_Y]).toBeCloseTo(0);
    expect(buf[off + B_PREV_QUAT_Z]).toBeCloseTo(s);
    expect(buf[off + B_PREV_QUAT_W]).toBeCloseTo(s);
  });

  it('packs static bodies with zero invMass, zero invInertia, and BodyFlag.Static set', () => {
    const buf = new Float32Array(BODY_STRIDE_FLOATS);
    packBody(
      {
        pos: [0, 0, -1],
        halfExtents: [10, 10, 0.5],
        mass: 0,
      },
      buf,
      0,
    );

    expect(buf[B_INV_MASS]).toBe(0);
    expect(buf[B_INV_I_X]).toBe(0);
    expect(buf[B_INV_I_Y]).toBe(0);
    expect(buf[B_INV_I_Z]).toBe(0);
    expect(unpackBodyFlags(buf, 0) & BodyFlag.Static).toBe(BodyFlag.Static);
    expect(buf[B_QUAT_W]).toBe(1);
  });

  it('roundtrips all flag combinations and Voronoi hull shapeIds through f32/u32 bitcast', () => {
    const hulls = buildHullLibrary(12, 42);
    const buf = new Float32Array(BODY_STRIDE_FLOATS);

    const flagCases = [
      BodyFlag.None,
      BodyFlag.Static,
      BodyFlag.Sleeping,
      BodyFlag.WakePending,
      BodyFlag.Asphalt,
      BodyFlag.Kinematic,
      BodyFlag.Sleeping | BodyFlag.Asphalt,
      BodyFlag.Static | BodyFlag.Asphalt | BodyFlag.Kinematic,
    ];

    for (let shapeId = 0; shapeId <= hulls.templates.length; shapeId++) {
      for (const flags of flagCases) {
        packBody(
          {
            pos: [0, 0, 2],
            halfExtents: [0.4, 0.4, 0.4],
            mass: (flags & BodyFlag.Static) !== 0 ? 0 : 1.0,
            shapeId,
            flags,
          },
          buf,
          0,
          hulls,
        );
        expect(unpackBodyShapeId(buf, 0)).toBe(shapeId);
        expect(unpackBodyFlags(buf, 0)).toBe(flags);
      }
    }

    // Direct bitcast edge cases
    for (const v of [0, 1, 12, 0x00ff_ffff, 0x1234_5678]) {
      expect(f32ToU32Bits(u32ToF32Bits(v))).toBe(v >>> 0);
    }
  });

  it('packs the entire PackedHullLibrary into one flat u32 GPU blob accurately', () => {
    const hulls = buildHullLibrary(12, 42);
    const blob = packHullLibraryBlob(hulls);

    expect(blob.hullCount).toBe(12);
    expect(blob.headersOff).toBe(0);
    expect(blob.vertsOff).toBeGreaterThanOrEqual(hulls.headers.length);
    expect(blob.planesOff).toBeGreaterThan(blob.vertsOff);
    expect(blob.metaOff).toBeGreaterThan(blob.planesOff);
    expect(blob.indicesOff).toBeGreaterThan(blob.metaOff);

    // Verify template 1 header, first vertex, and first plane bitcast exactly
    const hBase = blob.headersOff + 1 * 4;
    const vertOff = blob.data[hBase + 0];
    const vertCount = blob.data[hBase + 1];
    const faceOff = blob.data[hBase + 2];
    const faceCount = blob.data[hBase + 3];

    expect(vertCount).toBe(hulls.templates[0].verts.length);
    expect(faceCount).toBe(hulls.templates[0].faces.length);

    const vBase = blob.vertsOff + vertOff * 4;
    expect(u32ToF32Bits(blob.data[vBase + 0])).toBeCloseTo(hulls.templates[0].verts[0][0], 6);
    expect(u32ToF32Bits(blob.data[vBase + 1])).toBeCloseTo(hulls.templates[0].verts[0][1], 6);
    expect(u32ToF32Bits(blob.data[vBase + 2])).toBeCloseTo(hulls.templates[0].verts[0][2], 6);

    const pBase = blob.planesOff + faceOff * 4;
    expect(u32ToF32Bits(blob.data[pBase + 0])).toBeCloseTo(hulls.templates[0].faces[0].normal[0], 6);
    expect(u32ToF32Bits(blob.data[pBase + 3])).toBeCloseTo(hulls.templates[0].faces[0].dist, 6);
  });

  it('spatial hash maps all 8 cells of any 2x2x2 block to distinct buckets', () => {
    const mask = HASH_TABLE_SIZE - 1;
    const hashCell = (cx: number, cy: number, cz: number) =>
      ((Math.imul(cx, 73856093) + Math.imul(cy, 19349663) + Math.imul(cz, 83492791)) >>> 0) & mask;

    for (const [bx, by, bz] of [
      [0, 0, 0],
      [-5, 13, -2],
      [1023, -777, 42],
    ]) {
      const seen = new Set<number>();
      for (let dz = 0; dz <= 1; dz++) {
        for (let dy = 0; dy <= 1; dy++) {
          for (let dx = 0; dx <= 1; dx++) {
            seen.add(hashCell(bx + dx, by + dy, bz + dz));
          }
        }
      }
      expect(seen.size).toBe(8);
    }
  });
});

describe('WGSL Shader Sanity & Structural Contracts', () => {
  const expectedEntries: Record<keyof typeof WGSL_SOURCES, string[]> = {
    broadphase: ['clear_grid', 'insert_bodies'],
    narrowphase: ['narrowphase_hf', 'narrowphase_pairs'],
    solveAvbd: [
      'prepare_indirect',
      'integrate_predict',
      'solve_primal',
      'sync_poses',
      'update_dual',
      'derive_velocities',
    ],
    sleep: ['wake_box', 'apply_blast', 'update_sleep', 'clear_stats', 'compute_stats'],
  };

  for (const [name, entries] of Object.entries(expectedEntries) as [
    keyof typeof WGSL_SOURCES,
    string[],
  ][]) {
    it(`${name}.wgsl has valid entry points, aligned structs, <= 8 storage bindings, and balanced syntax`, () => {
      const src = WGSL_SOURCES[name];
      expect(src.length).toBeGreaterThan(500);

      // Every expected entry point exists with @compute
      for (const ep of entries) {
        expect(src).toMatch(new RegExp(`@compute\\s+@workgroup_size\\([^)]+\\)\\s+fn\\s+${ep}\\b`));
      }

      // struct Body must have exactly 8 vec4<f32> fields (128 bytes)
      const bodyMatch = src.match(/struct\s+Body\s*\{([^}]+)\}/);
      expect(bodyMatch).not.toBeNull();
      const bodyVec4s = bodyMatch![1].match(/vec4<f32>/g) ?? [];
      expect(bodyVec4s.length).toBe(8);

      // struct SimParams must have exactly 32 scalar u32/f32 fields (128 bytes)
      const paramsMatch = src.match(/struct\s+SimParams\s*\{([^}]+)\}/);
      expect(paramsMatch).not.toBeNull();
      const paramFields = paramsMatch![1].match(/:\s*(u32|f32)\s*,/g) ?? [];
      expect(paramFields.length).toBe(32);

      // Stay within WebGPU default limit of 8 storage buffers per compute stage
      const storageBindings = src.match(/var<storage\b/g) ?? [];
      expect(storageBindings.length).toBeLessThanOrEqual(8);

      // Balanced braces and parens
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
  }
});
