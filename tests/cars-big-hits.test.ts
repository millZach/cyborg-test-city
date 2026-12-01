// "Big hits only" (Zach's rule for cars): most hits crumple and throw a car; only a direct blast or
// a beam into the tank sets one off; a chain needs a tank right beside the burning one. On the
// district's own cars (seed 7): the parking lot is two rows of seven, 4.8 m apart.
import { describe, expect, it, vi } from 'vitest';
import { CAR_RULES, StreetPropsManager } from '../src/destruction/cars-props.ts';
import { generateDistrictV2 } from '../src/destruction/district-v2.ts';
import { BodyFlag, type Vec3 } from '../src/physics/types.ts';
import { WorldV2 } from '../src/world/world-v2.ts';

const district = generateDistrictV2(7);

function fresh(): StreetPropsManager {
  district.streetProps.reset();
  return district.streetProps;
}

/** The lot's cars, as [id, x, y], sorted along each row. */
function lotRow(mgr: StreetPropsManager): number[] {
  const [lx, ly] = district.parkingLots[0];
  return mgr.cars
    .filter((c) => Math.abs(c.center[0] - lx) < 16 && Math.abs(c.center[1] - (ly - 8)) < 1)
    .sort((a, b) => a.center[0] - b.center[0])
    .map((c) => c.id);
}

/** Run the cars' fuses on for `seconds`, counting what goes up and when. */
function run(mgr: StreetPropsManager, seconds: number): { id: number; t: number; chain: boolean }[] {
  const out: { id: number; t: number; chain: boolean }[] = [];
  for (let f = 1; f <= Math.round(seconds * 60); f++) {
    const s = mgr.step(1 / 60);
    for (const id of s.detonatedCarIds) out.push({ id, t: f / 60, chain: mgr.cars[id].chained });
    // the exploding car's own blast on the cars round it, as the world sends it (never ignites)
    for (const cb of s.carBlasts) mgr.applyBlastToCarsAndProps(cb.center, cb.radius * 1.35, cb.strength * 0.85, undefined, undefined, cb.carId);
  }
  return out;
}

describe('a blast', () => {
  it('on a car in the lot blows that car only; its neighbours are crumpled, glassless and thrown', () => {
    const mgr = fresh();
    const row = lotRow(mgr);
    expect(row.length).toBe(7);
    const target = mgr.cars[row[3]];
    // the player's blast lands on the car's roof (radius 8, power 1: strength 18)
    const at: Vec3 = [target.center[0], target.center[1], target.center[2] + 0.72];
    const res = mgr.applyBlastToCarsAndProps(at, 8, 18, undefined, undefined, undefined, { ignite: 'direct' });
    expect(res.carsIgnited).toEqual([target.id]);
    const blown = run(mgr, 8);
    expect(blown.map((b) => b.id)).toEqual([target.id]);
    for (const k of [2, 4]) {
      const d = mgr.carDamage(row[k]);
      expect(d.exploded).toBe(false);
      expect(d.glassOut).toBe(true);
      expect(d.panelsOff).toBeGreaterThan(0);
      expect(d.cabin).toBeLessThan(1);
    }
    expect(res.dynamicPatches.some((p) => mgr.cars[row[1]].bodyIds.includes(p.index))).toBe(true);
  });

  it('in the gap between two parked cars can set off both, and never a third', () => {
    const mgr = fresh();
    const row = lotRow(mgr);
    const a = mgr.cars[row[3]].center, b = mgr.cars[row[4]].center;
    const res = mgr.applyBlastToCarsAndProps([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, 0.4], 8, 18, undefined, undefined, undefined, { ignite: 'direct' });
    expect(res.carsIgnited.sort()).toEqual([row[3], row[4]].sort());
    expect(run(mgr, 8).length).toBe(2);
  });

  it('on the asphalt more than 1.5 m from a car only throws and damages it', () => {
    const mgr = fresh();
    const row = lotRow(mgr);
    const c = mgr.cars[row[0]];
    // 2.5 m behind the car's rear bumper, along its length (the lot cars face along y)
    const at: Vec3 = [c.center[0], c.center[1] - (2.15 + 2.5) * Math.sign(Math.sin(c.heading)), 0.4];
    expect(mgr.carBoxDistance(c.id, at)).toBeGreaterThan(CAR_RULES.directBlast);
    const res = mgr.applyBlastToCarsAndProps(at, 8, 18, undefined, undefined, undefined, { ignite: 'direct' });
    expect(res.carsIgnited).toEqual([]);
    expect(mgr.carDamage(c.id).glassOut).toBe(true);
    expect(res.dynamicPatches.some((p) => p.index === c.chassisBodyId)).toBe(true);
    expect(run(mgr, 6)).toEqual([]);
  });
});

describe('the hits that never set a car off', () => {
  it('a ground shock in the middle of the lot crumples and lifts the cars round it and sets none off', () => {
    const mgr = fresh();
    const [lx, ly] = district.parkingLots[0];
    // as the world sends a slam of radius 8: (radius 1.5x, strength 1.1x of 21)
    const res = mgr.applyBlastToCarsAndProps([lx, ly - 6, 0.6], 12, 23.1);
    expect(res.carsIgnited).toEqual([]);
    expect(res.dynamicPatches.length).toBeGreaterThan(40);
    expect(run(mgr, 6)).toEqual([]);
    expect(lotRow(mgr).filter((id) => mgr.carDamage(id).glassOut).length).toBeGreaterThan(3);
  });

  it('a ram crumples and throws the car it reaches, even at the far end of a long stretch, and sets it off never', () => {
    const mgr = fresh();
    const c = mgr.cars[lotRow(mgr)[6]];
    // 40 m of ram, in from the open side of the lot, ending in the car: its midpoint is 20 m short of it
    const to: Vec3 = [c.center[0], c.center[1], 1.0];
    const from: Vec3 = [to[0], to[1] - 40, 1.0];
    const res = mgr.ramCars(from, to, 1.3, 70);
    expect(res.carsCrushed).toEqual([c.id]);
    const chassis = res.dynamicPatches.find((p) => p.index === c.chassisBodyId)!;
    expect(chassis.vel![1]).toBeGreaterThan(10);
    expect(chassis.vel![2]).toBeGreaterThan(1);
    const d = mgr.carDamage(c.id);
    expect(d.glassOut).toBe(true);
    expect(d.panelsOff).toBeGreaterThan(0);
    expect(d.cabin).toBeLessThanOrEqual(0.72);
    expect(res.carsIgnited).toEqual([]);
    expect(run(mgr, 6)).toEqual([]);
  });
});

describe('a beam', () => {
  it('into the tank sets the car off in about 0.3 s', () => {
    const mgr = fresh();
    const id = lotRow(mgr)[2];
    const tank = mgr.tankPosition(id);
    // straight down onto the rear seat, over the tank
    const from: Vec3 = [tank[0], tank[1], 1.4];
    let t = 0;
    let gone = false;
    while (!gone && t < 1) {
      const cut = mgr.beamCar(id, from, [0, 0, -1], 2.2, 0.35, 0.08);
      expect(cut.intoTank).toBe(true);
      t += 0.08;
      gone = run(mgr, 0.08).some((b) => b.id === id);
    }
    expect(gone).toBe(true);
    expect(t).toBeGreaterThan(0.25);
    expect(t).toBeLessThan(0.5);
  });

  it('across the bonnet scorches the car and breaks its glass, and never sets it off', () => {
    const mgr = fresh();
    const id = lotRow(mgr)[2];
    const c = mgr.cars[id];
    // the front of the car: 1.5 m forward of its centre, down through the bonnet
    const fwd: Vec3 = [Math.cos(c.heading), Math.sin(c.heading), 0];
    const from: Vec3 = [c.center[0] + fwd[0] * 1.5, c.center[1] + fwd[1] * 1.5, 1.2];
    let flags = 0;
    for (let k = 0; k < 40; k++) {
      const cut = mgr.beamCar(id, from, [0, 0, -1], 2.2, 0.35, 0.08);
      expect(cut.intoTank).toBe(false);
      for (const f of cut.result.flagSets) flags |= f.setMask;
    }
    expect(run(mgr, 3)).toEqual([]);
    expect(c.heat).toBeCloseTo(CAR_RULES.scorchHeat, 5);
    expect(flags & BodyFlag.GlassOut).toBeTruthy();
    expect(mgr.carDamage(id).exploded).toBe(false);
  });
});

describe('the world', () => {
  it('a tube applies its car hit along the whole stretch (review finding 3): a car at its far end is struck', () => {
    const ramCars = vi.fn(() => ({ dynamicPatches: [], flagSets: [], brokenBondIds: [], crushPatches: [], debris: [], fluidEmitters: [], fluidPuffs: [], carsIgnited: [], carsCrushed: [7], propsBent: [] }));
    const applyStreetInteraction = vi.fn();
    const world: WorldV2 = Object.assign(Object.create(WorldV2.prototype), {
      districtV2: { buildings: [], streetProps: { ramCars, props: [], cars: [] } },
      rngSeq: 1,
      applyStreetInteraction,
      emitDebris: vi.fn(),
      emitFluid: vi.fn(),
    });
    const r = world.tube([0, 0, 1], [40, 0, 1], 1.3, 70);
    expect(ramCars).toHaveBeenCalledWith([0, 0, 1], [40, 0, 1], 1.3, 70);
    expect(applyStreetInteraction).toHaveBeenCalled();
    expect(r.pieces).toBe(1);
  });

  it('a ground shock lights no fuse (review finding 7: its ignitions were labelled chains; it has none now)', () => {
    const mgr = fresh();
    const igniteCar = vi.spyOn(mgr, 'igniteCar');
    const [lx, ly] = district.parkingLots[0];
    const world: WorldV2 = Object.assign(Object.create(WorldV2.prototype), {
      districtV2: { buildings: [], streetProps: mgr, sweepGrid: { removeBody: vi.fn() } },
      heightfield: { sampleHeight: () => 0, carveCrater: () => ({ minZ: 0, dirtyBounds: [0, 0, 0, 0], slabs: [] }) },
      hulls: { templates: [], genericCount: 0 },
      solver: { uploadHeightfield: vi.fn(), applyBlast: vi.fn(), addBodies: vi.fn(), maxBodies: 10, bodyCount: 10, breakBonds: vi.fn(), markBodiesFlags: vi.fn(), scaleBodyHalfExtents: vi.fn(), setBodiesDynamic: vi.fn() },
      v2Renderer: { syncHeightfield: vi.fn(), setBodyCount: vi.fn() },
      blastManager: { triggerWave: () => ({ fluidEmitters: [], fluidPuffs: [] }) },
      cachedOccluders: [],
      occludersDirty: false,
      craterMinZ: 0,
      rngSeq: 1,
      groundWatch: 0,
      streetPropsActive: false,
      emitDebris: vi.fn(),
      emitFluid: vi.fn(),
    });
    world.groundShock([lx, ly - 6, 0], 8, 1);
    expect(igniteCar).not.toHaveBeenCalled();
    expect(run(mgr, 6)).toEqual([]);
    igniteCar.mockRestore();
  });
});
