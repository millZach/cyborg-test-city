// The Downtown collapse gaps (shapes-polish): the beat, the failure walking on from a torn edge, the
// dead load of removed pieces, the impact loads that only land where a floor still stands, and
// Building.core. Pure CPU: the seed-7 city's own buildings, no GPU.
import { describe, expect, it } from 'vitest';
import { generateDistrictV2 } from '../src/destruction/district-v2.ts';
import { BEAT_JITTER, BEAT_SECONDS, type HeroDamageResult } from '../src/destruction/hero-building.ts';
import { B_INV_MASS, B_POS_X, B_POS_Y, B_POS_Z, B_VEL_Z, BODY_STRIDE_FLOATS } from '../src/physics/types.ts';
import { computeBuildingDownwardImpactLoads } from '../src/world/world-v2.ts';

const releasedOf = (res: HeroDamageResult) => [...res.dynamicPatches, ...(res.held ?? []).flatMap((h) => h.patches)];

/** #35, the 4 x 4 L of 7 storeys, blasted at the base of the far end of its north wing (shapes-build's lwing still). */
const LWING = { id: 21, at: [-107, -110, 1.6] as [number, number, number], radius: 5 };

describe('the beat: a section that loses its support stands, then goes', () => {
  it('releases only what the blast hit at once; the wing it cut off is held for the beat, members first, nothing thrown up', () => {
    const d = generateDistrictV2(7);
    const e = d.buildings[LWING.id];
    expect(e.spec.number).toBe('35');
    const res = e.sim.applyBlast(LWING.at, LWING.radius, 22);

    expect(res.dynamicPatches.length).toBe(res.removedCount);
    const held = res.held ?? [];
    expect(held.length).toBe(2);
    const [members, section] = held;
    expect(section.patches.length).toBeGreaterThan(20);
    expect(section.delay).toBeGreaterThanOrEqual(BEAT_SECONDS);
    expect(section.delay).toBeLessThanOrEqual(BEAT_SECONDS + BEAT_JITTER);
    expect(members.delay).toBeLessThan(section.delay);
    for (const h of held) for (const p of h.patches) {
      expect(e.sim.standing[p.index]).toBe(0);
      expect(p.vel![2]).toBeLessThanOrEqual(0);
    }
    // the held section's bonds to what still stands are already broken; its own welds are live
    let crossing = 0;
    for (let b = 0; b < e.data.bonds.length; b++) {
      const bd = e.data.bonds[b];
      if (e.sim.bondBroken[b] === 0 && e.sim.standing[bd.bodyA] !== e.sim.standing[bd.bodyB]) crossing++;
    }
    expect(crossing).toBe(0);
  });

  it('walks on after the beat until no member near the damage is past twice its capacity, and the rest of the L stands', () => {
    const d = generateDistrictV2(7);
    const e = d.buildings[LWING.id];
    e.sim.applyBlast(LWING.at, LWING.radius, 22);
    expect(e.sim.cascading).toBe(true);
    let waves = 0;
    while (e.sim.continueCascade()) waves++;
    expect(waves).toBeGreaterThan(0);
    expect(e.sim.cascading).toBe(false);

    // no cantilever left at the torn edge: nothing standing is past the later waves' twice its capacity
    type Solve = { failedElements: number[]; stresses: Array<{ utilization: number } | undefined> };
    const solver = (e.sim as unknown as { solver: { solve(o: object): Solve } }).solver;
    const after = solver.solve({ tol: 1e-3, maxIterations: 130 });
    const worst = Math.max(0, ...after.failedElements.filter((id) => e.data.elements[id].alive).map((id) => after.stresses[id]?.utilization ?? 0));
    expect(worst).toBeLessThan(2);
    expect(e.sim.auditStandingSupport().floatingStandingPieces).toBe(0);
    // the wing end went, the L did not unzip
    expect(e.sim.standingCount).toBeGreaterThan(0.7 * e.data.pieces.length);
    expect(e.sim.standingCount).toBeLessThan(0.9 * e.data.pieces.length);
  });

  it('takes a removed piece’s weight off the nodes it hung on, and puts it back on reset', () => {
    const d = generateDistrictV2(7);
    const e = d.buildings[LWING.id];
    const built = e.data.nodes.map((n) => n.mass);
    const total = (m: number[]) => m.reduce((a, b) => a + b, 0);
    const res = e.sim.applyBlast(LWING.at, LWING.radius, 22);
    let gone = 0;
    for (const p of releasedOf(res)) if (e.data.pieces[p.index].nodeIds.length > 0) gone += e.data.pieces[p.index].dynamicMass;
    expect(total(e.data.nodes.map((n) => n.mass))).toBeCloseTo(total(built) - gone, 3);
    e.sim.reset();
    expect(e.data.nodes.map((n) => n.mass)).toEqual(built);
  });
});

describe('impact loads land only where a floor still stands', () => {
  const d = generateDistrictV2(7);
  const e = d.buildings[LWING.id];
  const H = e.data.storeyHeight;
  const bodies = (list: Array<[number, number, number]>, vz = -9, mass = 10) => {
    const data = new Float32Array((list.length + 1) * BODY_STRIDE_FLOATS);
    list.forEach(([x, y, z], k) => {
      const o = (k + 1) * BODY_STRIDE_FLOATS;
      data[o + B_POS_X] = x;
      data[o + B_POS_Y] = y;
      data[o + B_POS_Z] = z;
      data[o + B_INV_MASS] = 1 / mass;
      data[o + B_VEL_Z] = vz;
    });
    return { data, count: list.length + 1 };
  };
  const [cx, cy] = e.data.center;
  const half = e.data.footprint[0] / 2;

  it('loads a floor that is there, and nothing 1 m outside the footprint', () => {
    const storeyByStorey = e.sim.getStandingByStorey();
    // a bay of the L that stands (bx 0, by 0), at the roof slab of storey 3
    const inside = bodies([[cx - half + 3, cy - half + 3, 4 * H + 0.2]]);
    expect(computeBuildingDownwardImpactLoads(inside.data, inside.count, e, storeyByStorey).length).toBe(1);
    const outside = bodies([[cx - half - 1, cy - half + 3, 4 * H + 0.2]]);
    expect(computeBuildingDownwardImpactLoads(outside.data, outside.count, e, storeyByStorey)).toEqual([]);
    // the L's empty corner (bays 2..3 x 0..1) has no floor at all
    const notch = bodies([[cx + 6, cy - 6, 4 * H + 0.2]]);
    expect(computeBuildingDownwardImpactLoads(notch.data, notch.count, e, storeyByStorey)).toEqual([]);
  });

  it('loads nothing through a wing that has gone, and lands a falling stack together on its floor', () => {
    const d2 = generateDistrictV2(7);
    const e2 = d2.buildings[LWING.id];
    e2.sim.applyBlast(LWING.at, LWING.radius, 22);
    while (e2.sim.continueCascade());
    const wingEnd = bodies([[cx + 9, cy + 3, 4 * H + 0.2]]); // bay (3, 2), gone at every storey
    expect(computeBuildingDownwardImpactLoads(wingEnd.data, wingEnd.count, e2, e2.sim.getStandingByStorey())).toEqual([]);

  });

  it('lands a falling section on the floor it strikes all together, not only its lowest storey', () => {
    // #17, the wedding cake: a bay of its 7-storey tier, with the tower's storeys falling onto the tier roof
    const cake = d.buildings[3];
    expect(cake.spec.number).toBe('17');
    const bays = cake.data.bayHeights!;
    let tier: [number, number] | null = null;
    for (let x = 0; x < bays.nx && !tier; x++) for (let y = 0; y < bays.ny && !tier; y++) if (bays.h[x * bays.ny + y] === 7) tier = [x, y];
    const B = cake.data.footprint[0] / bays.nx;
    const tx = cake.data.center[0] + (tier![0] + 0.5 - bays.nx / 2) * B;
    const ty = cake.data.center[1] + (tier![1] + 0.5 - bays.ny / 2) * B;
    const sbs = cake.sim.getStandingByStorey();
    // one body at the tier roof, two storeys of the same section above it: all three land on the roof
    const stack = bodies([[tx, ty, 7 * H + 0.2], [tx + 1, ty, 8 * H + 0.2], [tx, ty + 1, 9 * H + 0.2]]);
    const loads = computeBuildingDownwardImpactLoads(stack.data, stack.count, cake, sbs);
    expect(loads.length).toBe(3);
    expect(new Set(loads.map((l) => l.storey))).toEqual(new Set([6]));
    // the same section still a storey clear of the roof loads nothing yet
    const above = bodies([[tx + 1, ty, 8 * H - 1.8], [tx, ty + 1, 9 * H - 1.8]]);
    expect(computeBuildingDownwardImpactLoads(above.data, above.count, cake, sbs)).toEqual([]);
  });
});

describe('Building.core is the lift shaft', () => {
  it('sits at the centre of each height-map building’s shaft, and is null where there is no shaft', () => {
    const d = generateDistrictV2(7);
    for (const b of d.district.buildings) {
      const entry = d.buildings[b.id];
      const walls = entry.data.pieces.filter((p) => p.kind === 'core-wall');
      if (!b.core) {
        expect(walls).toEqual([]);
        continue;
      }
      expect(walls.length).toBeGreaterThan(0);
      const mx = walls.reduce((a, p) => a + p.pos[0], 0) / walls.length;
      const my = walls.reduce((a, p) => a + p.pos[1], 0) / walls.length;
      expect(Math.hypot(mx - b.core[0], my - b.core[1])).toBeLessThan(1.0);
    }
    const n38 = d.district.buildings.find((b) => b.number === '38')!;
    expect(n38.core).toEqual([58, 55]);
    expect(d.district.buildings.find((b) => b.number === '26')!.core).toBeNull();
  });
});
