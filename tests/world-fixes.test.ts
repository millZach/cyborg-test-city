// The player and car fixes from the PR #6 reviews: rubble at rest blocks the sweep, shove reports
// what it knocked, stepOnce waits for its readbacks, ground-shock and pressure-wave glass breaks
// when its wave arrives. Built without the GPU: a WorldV2 with only the parts each call uses.
import { describe, expect, it, vi } from 'vitest';
import { SweepGridV2 } from '../src/destruction/district-v2.ts';
import { HeroGlassSystem } from '../src/destruction/glass.ts';
import { buildHeroBuilding } from '../src/destruction/hero-building.ts';
import {
  B_FLAGS, B_HALF_X, B_HALF_Y, B_HALF_Z, B_INV_MASS, B_POS_X, B_POS_Y, B_POS_Z, B_QUAT_W, B_VEL_X, BODY_STRIDE_FLOATS, BodyFlag,
} from '../src/physics/types.ts';
import type { Vec3 } from '../src/world/api.ts';
import { SHOVE } from '../src/world/shove.ts';
import { WorldV2 } from '../src/world/world-v2.ts';

const MAX = 28_672;

/** A body readback of `n` bodies; `set` fills one. */
function bodies(n: number) {
  const data = new Float32Array(n * BODY_STRIDE_FLOATS);
  const u32 = new Uint32Array(data.buffer);
  return {
    data,
    set(i: number, b: { pos: Vec3; vel?: Vec3; half: Vec3; mass: number; flags: number }) {
      const o = i * BODY_STRIDE_FLOATS;
      data.set(b.pos, o + B_POS_X);
      data[o + B_INV_MASS] = 1 / b.mass;
      data[o + B_QUAT_W] = 1;
      data.set(b.vel ?? [0, 0, 0], o + B_VEL_X);
      data.set(b.half, o + B_HALF_X);
      u32[o + B_FLAGS] = b.flags;
    },
  };
}

/** A world with a sweep grid over no district (bodies 0..9 are "district"), and a solver that records patches. */
function streetWorld() {
  const grid = new SweepGridV2(64, 10, 4);
  const setBodiesDynamic = vi.fn();
  const world: WorldV2 = Object.assign(Object.create(WorldV2.prototype), {
    districtV2: { sweepGrid: grid, bodies: new Array(10), totalGlassPanes: 0, buildings: [] },
    heightfield: undefined,
    solver: { updateKinematicProxy: vi.fn(), setBodiesDynamic },
    restingInGrid: new Uint8Array(MAX),
    bodyBuilding: new Int16Array(MAX).fill(-1),
    shovedAt: new Float64Array(MAX).fill(-Infinity),
    looseMirror: { count: 0 },
    simTime: 0,
    rngSeq: 1,
  });
  const sync = (data: Float32Array, n: number, t = 0) => Reflect.get(world, 'syncRestingAndLoose').call(world, data, n, t);
  return { world, grid, setBodiesDynamic, sync };
}

describe('rubble at rest and the sweep (review finding 1)', () => {
  it('a chunk that comes to rest blocks the sweep, keeps its building, and stops blocking once it moves again', () => {
    const { world, sync } = streetWorld();
    Reflect.get(world, 'bodyBuilding')[12] = 3;
    const b = bodies(13);
    // a 2 x 2 x 1 m chunk lying on the ground at x = 20, asleep
    b.set(12, { pos: [20, 0, 0.5], half: [1, 1, 0.5], mass: 2, flags: BodyFlag.Concrete | BodyFlag.Sleeping });
    const across = () => world.sweep([14, 0, 0.8], [26, 0, 0.8], 0.4);
    // before the readback it is not seen; at walking height she would pass through it
    expect(across()?.kind ?? null).not.toBe('piece');
    sync(b.data, 13);
    const hit = across()!;
    expect(hit.kind).toBe('piece');
    expect(hit.id).toBe(12);
    expect(hit.building).toBe(3);
    expect(hit.material).toBe('concrete');
    expect(hit.point[0]).toBeCloseTo(18.6, 1);
    // knocked loose again: out of the grid at the next readback
    b.set(12, { pos: [20, 0, 0.5], vel: [3, 0, 0], half: [1, 1, 0.5], mass: 2, flags: BodyFlag.Concrete });
    sync(b.data, 13);
    expect(across()?.kind ?? null).not.toBe('piece');
  });

  it('leaves out what does not rest: fixed pieces, parked chunks, the player proxy, and parked cars already in the grid', () => {
    const { world, grid, sync } = streetWorld();
    const b = bodies(14);
    b.set(0, { pos: [20, 0, 0.5], half: [1, 1, 0.5], mass: 1, flags: BodyFlag.Kinematic | BodyFlag.Sleeping });
    b.set(11, { pos: [20, 0, 0.5], half: [1, 1, 0.5], mass: 2, flags: BodyFlag.Sleeping | BodyFlag.Parked | BodyFlag.Static });
    b.set(13, { pos: [20, 0, 0.5], half: [1, 1, 0.5], mass: 2, flags: BodyFlag.Static });
    // a parked car part (district body 5) sits in the grid under its own id
    grid.insert(5, [40, -1, 0], [44, 1, 1.4], { kind: 'piece', building: -1, material: 'vehicle', id: 5 });
    b.set(5, { pos: [42, 0, 0.7], half: [2, 1, 0.7], mass: 1, flags: BodyFlag.Car | BodyFlag.Sleeping });
    sync(b.data, 14);
    expect(world.sweep([14, 0, 0.8], [26, 0, 0.8], 0.4)?.kind ?? null).not.toBe('piece');
    expect(Array.from(Reflect.get(world, 'restingInGrid').subarray(0, 14))).toEqual(new Array(14).fill(0));
  });
});

describe('shove (review finding 2)', () => {
  it('knocks airborne rubble in her way aside and returns the momentum it took', () => {
    const { world, setBodiesDynamic, sync } = streetWorld();
    const b = bodies(12);
    // a 0.5 t chunk in the air ahead of her, falling slowly, and one far off to the side
    b.set(10, { pos: [10, 0, 20], vel: [0, 0, -2], half: [0.4, 0.4, 0.4], mass: 0.5, flags: BodyFlag.Concrete });
    b.set(11, { pos: [10, 30, 20], vel: [0, 0, -2], half: [0.4, 0.4, 0.4], mass: 0.5, flags: BodyFlag.Concrete });
    sync(b.data, 12, 0);
    Reflect.set(world, 'simTime', 0.05);
    // she covers 9 m to 11 m at 40 m/s this step
    const met = world.shove([9, 0, 20], [11, 0, 20], 1.1, [40, 0, 0]);
    expect(met.pieces).toBe(1);
    expect(met.impulse[0]).toBeGreaterThan(5);
    const patch = setBodiesDynamic.mock.lastCall![0][0];
    expect(patch.index).toBe(10);
    expect(patch.vel[0]).toBeGreaterThan(15);
    // and what it took matches what the piece was given
    expect(met.impulse[0]).toBeCloseTo(0.5 * patch.vel[0], 3);
    // a fifth of a second: the same piece is left alone
    Reflect.set(world, 'simTime', 0.05 + SHOVE.rest / 2);
    expect(world.shove([9, 0, 20], [11, 0, 20], 1.1, [40, 0, 0]).pieces).toBe(0);
  });

  it('costs nothing with nothing loose', () => {
    const { world, setBodiesDynamic } = streetWorld();
    expect(world.shove([0, 0, 5], [1, 0, 5], 1, [60, 0, 0])).toEqual({ pieces: 0, impulse: [0, 0, 0] });
    expect(setBodiesDynamic).not.toHaveBeenCalled();
  });
});

describe('stepOnce (review finding 6)', () => {
  it('does not resolve until the impact readback scheduled in its step has been acted on', async () => {
    let land!: () => void;
    const order: string[] = [];
    const world: WorldV2 = Object.assign(Object.create(WorldV2.prototype), {
      resetGeneration: 0,
      peakLoose: 0,
      pendingReads: new Set<Promise<unknown>>(),
      solver: { readStats: async () => ({ activeCount: 3 }) },
      stepFixed(this: { pendingReads: Set<Promise<unknown>> }) {
        const read = new Promise<void>((r) => { land = r; }).then(() => { order.push('impact acted on'); });
        this.pendingReads.add(read);
      },
    });
    const done = world.stepOnce().then(() => order.push('stepOnce resolved'));
    await new Promise((r) => setTimeout(r, 5));
    expect(order).toEqual([]);
    land();
    await done;
    expect(order).toEqual(['impact acted on', 'stepOnce resolved']);
  });
});

describe('glass broken by its wave (review findings 4 and 5)', () => {
  function glassWorld() {
    const data = buildHeroBuilding({ storeys: 6 });
    const glass = new HeroGlassSystem(data, 12);
    const entry = { id: 0, glass, paneOffset: 0, lo: [-10, -10, 0], hi: [10, 10, 26] };
    const world: WorldV2 = Object.assign(Object.create(WorldV2.prototype), {
      districtV2: { buildings: [entry] },
      pressureQueue: [],
      simTime: 0,
      rngSeq: 1,
      emitFluid: vi.fn(),
    });
    return { world, glass, queue: () => Reflect.get(world, 'pressureQueue') as { t: number; stage: string; cause: string; localPaneIdx: number }[] };
  }

  it('a ground shock breaks no glass at once: the near panes go first, the far ones as its ring gets to them', () => {
    const { world, glass, queue } = glassWorld();
    const at: Vec3 = [0, -16, 0.6];
    const n = Reflect.get(world, 'queueShockGlass').call(world, { id: 0, glass, paneOffset: 0 }, at, 8);
    expect(n).toBeGreaterThan(0);
    expect(glass.panes.every((p) => p.stage === 'intact')).toBe(true);
    const q = queue();
    const dist = (i: number) => Math.hypot(...glass.panes[i].pos.map((v, k) => v - at[k]) as [number, number, number]);
    for (const item of q) {
      expect(item.cause).toBe('shock');
      expect(item.t).toBeCloseTo(dist(item.localPaneIdx) / 160, 6);
    }
    const broken = q.filter((i) => i.stage === 'broken').map((i) => i.t);
    const cracked = q.filter((i) => i.stage === 'cracked').map((i) => i.t);
    expect(broken.length).toBeGreaterThan(0);
    expect(Math.max(...broken)).toBeLessThan(Math.min(...cracked));
  });

  it('a pressure wave along a long stretch times its far panes by when the source gets level with them, past 0.32 s', () => {
    const { world, glass, queue } = glassWorld();
    // 60 m along the building's south face at 40 m/s: its far end is reached 1.5 s after the call
    world.pressureWave([-30, -14, 8], [30, -14, 8], 12, 40);
    const q = queue();
    expect(q.length).toBeGreaterThan(0);
    expect(Math.max(...q.map((i) => i.t))).toBeGreaterThan(1.0);
    for (const item of q) {
      const p = glass.panes[item.localPaneIdx].pos;
      const along = Math.min(60, Math.max(0, p[0] + 30));
      expect(item.t).toBeGreaterThanOrEqual(along / 40 - 1e-6);
    }
  });
});
