import { describe, expect, it } from 'vitest';
import { CHIP_PRECAST_TONES, fractureKitPiece } from '../src/destruction/fracture.ts';
import { FRAGMENT_LAYOUTS } from '../src/destruction/fragment-layout.ts';
import { findGroundBreaks } from '../src/destruction/ground-break.ts';
import { buildKitHullLibrary } from '../src/destruction/kit-fragments.ts';
import { PRECAST_TONES } from '../src/render/scanned-textures.ts';
import { B_FLAGS, B_INV_MASS, B_POS_Z, B_QUAT_W, B_VEL_Z, BODY_PAINT_SHIFT, BODY_STRIDE_FLOATS, BodyFlag, StructuralMaterialId, type HeroPieceMeta, type Vec3 } from '../src/physics/types.ts';

const lib = buildKitHullLibrary();

function panel(halfExtents: Vec3, pos: Vec3 = [10, 20, 5]): HeroPieceMeta {
  return {
    bodyId: 3, kind: 'facade', material: StructuralMaterialId.Concrete, storey: 1, structural: false,
    dynamicMass: 2.4, halfExtents, pos, shapeId: 0, flags: BodyFlag.Facade | BodyFlag.Static, nodeIds: [], elementId: -1, hasRebar: false,
  };
}

describe('fractureKitPiece', () => {
  const nominal = FRAGMENT_LAYOUTS.facade_sill.nominal;

  it('fills the piece it came from with its authored fragments, mass shared by volume', () => {
    const p = panel([2.7, 0.09, 0.47]);
    const res = fractureKitPiece(p, lib.sets.facade_sill[0], nominal, { impactCenter: [10, 19, 5], impactRadius: 0.8, strength: 12, seed: 1 });
    expect(res.chunks).toHaveLength(lib.sets.facade_sill[0].length);
    const mass = res.chunks.reduce((s, c) => s + (c.mass ?? 0), 0);
    expect(mass).toBeCloseTo(p.dynamicMass, 6);
    for (const c of res.chunks) {
      expect(c.shapeId).toBeGreaterThan(lib.hulls.genericCount);
      for (let a = 0; a < 3; a++) {
        // each cell lies within the piece (its hull's box may overhang the cell, not the piece's centre plane)
        expect(Math.abs(c.pos[a] - p.pos[a])).toBeLessThanOrEqual(p.halfExtents[a] + 1e-6);
      }
      expect(c.quat).toEqual([0, 0, 0, 1]);
    }
    // a narrow hit frees the near pieces and leaves the far ones clinging
    expect(res.clingingCount).toBeGreaterThan(0);
    expect(res.clingingCount).toBeLessThan(res.chunks.length);
  });

  it('follows a wall turned to face out along X', () => {
    const p = panel([0.09, 2.7, 0.47]);
    const res = fractureKitPiece(p, lib.sets.facade_sill[1], nominal, { impactCenter: [0, 0, 0], impactRadius: 100, strength: 12, seed: 2 });
    const ys = res.chunks.map((c) => c.pos[1] - p.pos[1]);
    const xs = res.chunks.map((c) => c.pos[0] - p.pos[0]);
    expect(Math.max(...ys) - Math.min(...ys)).toBeGreaterThan(3);
    expect(Math.max(...xs.map(Math.abs))).toBeLessThan(0.1);
  });

  it('breaks where a fallen piece lies: every fragment free, carried with it, no rebar cage exposed', () => {
    const p = { ...panel([2.7, 0.09, 0.47]), hasRebar: true };
    // lying flat: turned a quarter about X, so its height runs along -Y
    const s = Math.SQRT1_2;
    const pose = { pos: [40, 50, 0.2] as Vec3, quat: [s, 0, 0, s] as [number, number, number, number], vel: [1, 0, -0.5] as Vec3 };
    let exposed = 0;
    const rebar = { exposeForBody: () => ++exposed } as unknown as Parameters<typeof fractureKitPiece>[3]['rebar'];
    const res = fractureKitPiece(p, lib.sets.facade_sill[0], nominal, { impactCenter: pose.pos, impactRadius: 1, strength: 11, mode: 'ground', pose, rebar });
    expect(res.clingingCount).toBe(0);
    expect(exposed).toBe(0);
    for (const c of res.chunks) {
      expect((c.flags ?? 0) & BodyFlag.Static).toBe(0);
      expect((c.flags ?? 0) & BodyFlag.FracturedChunk).toBeTruthy();
      expect(c.quat).toEqual(pose.quat);
      // flat on the ground: the fragments spread in X and Y, not up
      expect(Math.abs(c.pos[2] - pose.pos[2])).toBeLessThan(0.2);
      expect(c.vel![0]).toBeGreaterThan(-2);
    }
  });
});

describe('findGroundBreaks', () => {
  function bodies(rows: { vz: number; z?: number; dynamic?: boolean; parked?: boolean }[]): Float32Array {
    const data = new Float32Array(rows.length * BODY_STRIDE_FLOATS);
    const u32 = new Uint32Array(data.buffer);
    rows.forEach((r, i) => {
      const o = i * BODY_STRIDE_FLOATS;
      data[o + B_INV_MASS] = r.dynamic === false ? 0 : 0.4;
      data[o + B_VEL_Z] = r.vz;
      data[o + B_POS_Z] = r.z ?? 1;
      data[o + B_QUAT_W] = 1;
      u32[o + B_FLAGS] = r.parked ? BodyFlag.Parked : 0;
    });
    return data;
  }
  const fresh = (n: number) => [new Float32Array(n), new Float32Array(n).fill(NaN)] as const;

  it('finds the pieces that were falling fast and have stopped, fastest first', () => {
    const [vz, z] = fresh(5);
    findGroundBreaks(bodies([{ vz: -12 }, { vz: -9 }, { vz: -3 }, { vz: -12 }, { vz: -12 }]), 5, vz, z, () => true);
    const now = bodies([{ vz: -0.5 }, { vz: 0.2 }, { vz: 0 }, { vz: -11 }, { vz: 0, parked: true }]);
    const hits = findGroundBreaks(now, 5, vz, z, () => true);
    expect(hits.map((h) => h.body)).toEqual([0, 1]);
    expect(hits[0].speed).toBeCloseTo(12, 5);
    // a body still falling keeps its speed for the next readback; a parked one is forgotten
    expect(vz[3]).toBeCloseTo(-11, 5);
    expect(vz[4]).toBe(0);
    expect(Number.isNaN(z[4])).toBe(true);
  });

  it('catches a landing between two readbacks from the drop since the last one', () => {
    const [vz, z] = fresh(3);
    // 0: standing (static) at 5 m, then released and landed on the floor below (3.3 m down) between readbacks
    // 1: falling slowly at 4 m/s, then 2.5 m lower and stopped: hit at about 8 m/s
    // 2: settling 0.1 m: no break
    findGroundBreaks(bodies([{ vz: 0, z: 5, dynamic: false }, { vz: -4, z: 6 }, { vz: -0.5, z: 2 }]), 3, vz, z, (i) => i !== 0);
    const hits = findGroundBreaks(bodies([{ vz: 0.1, z: 1.7 }, { vz: 0.2, z: 3.5 }, { vz: 0, z: 1.9 }]), 3, vz, z, () => true);
    expect(hits.map((h) => h.body).sort()).toEqual([0, 1]);
    expect(hits.find((h) => h.body === 0)!.speed).toBeCloseTo(Math.sqrt(2 * 9.81 * 3.3), 3);
    expect(hits.find((h) => h.body === 1)!.speed).toBeCloseTo(Math.sqrt(16 + 2 * 9.81 * 2.5), 3);
  });

  it('ignores bodies that are not candidates and caps the count', () => {
    const vz = new Float32Array(30).fill(-10);
    const z = new Float32Array(30).fill(1);
    const hits = findGroundBreaks(bodies(Array.from({ length: 30 }, () => ({ vz: 0 }))), 30, vz, z, (i) => i % 2 === 0, { minFallSpeed: 7, keep: 0.45, maxPerCheck: 4 });
    expect(hits).toHaveLength(4);
    expect(hits.every((h) => h.body % 2 === 0)).toBe(true);
  });

  it('carries a landing past the cap to the next readback while the piece stays stopped', () => {
    const rule = { minFallSpeed: 7, keep: 0.45, maxPerCheck: 4 };
    const vz = Float32Array.from([-14, -13, -12, -11, -10, -9]);
    const z = new Float32Array(6).fill(1);
    const first = findGroundBreaks(bodies(Array.from({ length: 6 }, () => ({ vz: 0 }))), 6, vz, z, () => true, rule);
    expect(first.map((h) => h.body)).toEqual([0, 1, 2, 3]);
    // 4 is still stopped at the next readback and breaks at its first impact speed; 5 was knocked moving again
    const second = findGroundBreaks(bodies([{ vz: 0 }, { vz: 0 }, { vz: 0 }, { vz: 0 }, { vz: 0.1 }, { vz: 6 }]), 6, vz, z, (i) => i >= 4, rule);
    expect(second.map((h) => h.body)).toEqual([4]);
    expect(second[0].speed).toBeCloseTo(10, 5);
  });
});

describe('chips from a concrete break', () => {
  it('are small chips of the parent precast, greys rather than tan, fewer than before', () => {
    const p = { ...panel([2.7, 0.09, 0.47]), flags: BodyFlag.Facade | (1 << BODY_PAINT_SHIFT) };
    const res = fractureKitPiece(p, lib.sets.facade_sill[0], FRAGMENT_LAYOUTS.facade_sill.nominal, { impactCenter: [10, 19, 5], impactRadius: 3, strength: 14, seed: 4 });
    expect(res.debris.length).toBeGreaterThanOrEqual(4);
    expect(res.debris.length).toBeLessThanOrEqual(23);
    for (const d of res.debris) {
      expect(d.size).toBeGreaterThanOrEqual(0.02);
      expect(d.size).toBeLessThanOrEqual(0.06);
      const [r, g, b] = d.color;
      // a warm grey: red at most 20% over blue (the old facade chip was 63% over)
      expect(r / b).toBeLessThan(1.2);
      expect(g).toBeGreaterThan(0.3);
    }
    expect(CHIP_PRECAST_TONES).toEqual(PRECAST_TONES);
  });
});
