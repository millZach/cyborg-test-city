import { describe, expect, it, vi } from 'vitest';
import { FractureAttachments } from '../src/destruction/fracture-attachments.ts';
import { HeroGlassSystem } from '../src/destruction/glass.ts';
import { buildHeroBuilding, HeroBuildingSim } from '../src/destruction/hero-building.ts';
import { RebarCageStore } from '../src/destruction/rebar.ts';
import { ThermalBeamController } from '../src/destruction/thermal-beam.ts';
import { MELT, MeltCutter, type MeltCut } from '../src/destruction/melt-cut.ts';
import { buildDistrictBuildingV2 } from '../src/destruction/district-v2.ts';
import {
  FLIGHT,
  NO_INPUT,
  RAM,
  length,
  startOnGround,
  stepFlight,
  type FlightEvent,
  type FlightState,
  type WorldPort,
} from '../src/flight/controller.ts';
import type { DamageReport, ShoveReport, SweepHit, Vec3 } from '../src/world/api.ts';
import { BodyFlag, StructuralMaterialId, type BodySpawn, type DebrisObstacleBox, type HeroBuildingData, type RebarSegment } from '../src/physics/types.ts';
import { computeExitConeVelocity, computeMaterialRamResponse, WorldV2 } from '../src/world/world-v2.ts';

const DT = 1 / 60;

function buildDamageWorld(data: HeroBuildingData = buildHeroBuilding({ storeys: 6 })) {
  const sim = new HeroBuildingSim(data);
  const rebar = new RebarCageStore(data.pieces, 12);
  const glass = new HeroGlassSystem(data, 12);
  const loose: BodySpawn[] = [];
  const setDebrisObstacles = vi.fn<(boxes: DebrisObstacleBox[]) => void>();
  const setReflectionBounds = vi.fn<(index: number, box?: DebrisObstacleBox) => void>();
  const setBodiesDynamic = vi.fn();
  const syncRebar = vi.fn<(segments: readonly RebarSegment[], version: number) => void>();
  const solver = {
    maxBodies: 28_672,
    bodyCount: data.bodies.length + 1,
    addBodies: (spawns: BodySpawn[]) => {
      loose.push(...spawns);
      solver.bodyCount += spawns.length;
    },
    breakBonds: vi.fn(),
    parkBodies: vi.fn(),
    setBodiesDynamic,
    setBodyHeat: vi.fn(),
    wakeBox: vi.fn(),
    applyBlast: vi.fn(),
    setStaticPoses: vi.fn(),
    scaleBodyHalfExtents: vi.fn(),
  };
  const entry = {
    id: 0, data, sim, rebar, glass, bodyCount: data.bodies.length,
    bodyOffset: 1, bondOffset: 0, lo: [-10, -10, 0], hi: [10, 10, 26], down: false,
  };
  const world: WorldV2 = Object.assign(Object.create(WorldV2.prototype), {
    districtV2: {
      buildings: [entry],
      streetProps: { raycastCar: () => null, cars: [], applyBlastToCarsAndProps: () => ({}) },
    },
    thermalBeams: [new ThermalBeamController(data.bodies.length, 12)],
    fractureAttachments: new FractureAttachments(),
    melt: new MeltCutter(),
    simTime: 0,
    solver,
    hulls: { templates: new Array(12), genericCount: 12 },
    // (built without the constructor: no piece breaks into authored kit fragments, so these keep the grid fracture)
    kitAssign: { node: new Int8Array(0), quarter: new Uint8Array(0) },
    prevVz: new Float32Array(0),
    prevZ: new Float32Array(0),
    groundWatch: 0,
    bodyBuilding: new Int16Array(28_672).fill(-1),
    v2Renderer: {
      reflectionBuildings: { setBounds: setReflectionBounds },
      setBodyCount: vi.fn(),
      syncHeightfield: vi.fn(),
      syncGlass: vi.fn(),
      syncRebar,
      syncScars: vi.fn(),
      syncMelt: vi.fn(),
      addCutHalves: vi.fn(),
      updateCutHalves: vi.fn(),
      syncExplosionLights: vi.fn(),
      setChunkParents: vi.fn(),
    },
    groundScars: [],
    heatedThisStep: new Set<number>(),
    debrisSim: { setObstacles: setDebrisObstacles },
    fluidSim: { setObstacleBoxes: vi.fn() },
    blastManager: { triggerWave: () => ({}), getActiveLights: () => [] },
    rebarVersion: 0,
    rngSeq: 1,
    buildingDynamicActive: new Uint8Array(1),
    buildingIdleChecks: new Uint8Array(1),
    heldGroups: [],
    cascadeDue: new Float64Array(1).fill(Infinity),
    markBodyDestroyed: () => true,
    syncBuildingBrokenGlass: () => 0,
    checkBuildingDown: vi.fn(),
    applyStreetInteraction: vi.fn(),
    emitDebris: vi.fn(),
    emitFluid: vi.fn(),
  });
  return { world, data, sim, rebar, loose, solver, setDebrisObstacles, setReflectionBounds, setBodiesDynamic, syncRebar, firstChunkId: solver.bodyCount };
}

describe('WorldV2 suspended destruction geometry', () => {
  /** Hold the beam on `at` along `dir` for up to `seconds`, the clock running; stop once `until` holds. */
  function holdBeam(world: WorldV2, at: Vec3, dir: Vec3, seconds: number, until?: () => boolean): void {
    for (let t = 0; t < seconds; t += 0.08) {
      world.beam(at, dir, 2.2, 0.7);
      Reflect.set(world, 'simTime', (Reflect.get(world, 'simTime') as number) + 0.08);
      if (until?.()) return;
    }
  }

  /** Sweep the beam back and forth along x across `piece`'s face at y = its - face, 1.5 m/s, for up to `seconds`. */
  function sweepBeam(world: WorldV2, piece: { pos: Vec3; halfExtents: Vec3 }, seconds: number, until?: () => boolean): void {
    const span = piece.halfExtents[0] - 0.1;
    for (let t = 0; t < seconds; t += 0.08) {
      const phase = ((t * 1.5) / (2 * span)) % 2;
      const x = piece.pos[0] - span + 2 * span * (phase < 1 ? phase : 2 - phase);
      world.beam([x, piece.pos[1], piece.pos[2]], [0, 1, 0], 2.2, 0.7);
      Reflect.set(world, 'simTime', (Reflect.get(world, 'simTime') as number) + 0.08);
      if (until?.()) return;
    }
  }

  const cutOf = (world: WorldV2, local: number): MeltCut | undefined => (Reflect.get(world, 'melt') as MeltCutter).find(0, local);

  it('melts a trench into a core wall, splits it into two standing halves that sag, then parts them', () => {
    const { world, data, sim, loose, solver, setBodiesDynamic, firstChunkId } = buildDamageWorld();
    const wall = data.pieces.find((p) => p.kind === 'core-wall' && p.storey === 5 && p.pos[1] < -2.5)!;
    const global = 1 + wall.bodyId;
    world.beam(wall.pos, [0, 1, 0], 2.2, 0.7);
    const cut = cutOf(world, wall.bodyId)!;
    expect(cut.stage).toBe('trench');
    expect(cut.progress).toBeGreaterThan(0);
    expect(loose.length).toBe(0);
    expect(sim.standing[wall.bodyId]).toBe(1);

    // Held still on a wall it only melts a pit; swept across, it cuts the wall along the sweep.
    holdBeam(world, wall.pos, [0, 1, 0], 3);
    expect(cut.stage).toBe('trench');
    sweepBeam(world, wall, 30, () => cut.stage !== 'trench');
    expect(cut.stage).toBe('split');
    expect(loose.length).toBe(2);
    expect(loose.every((b) => ((b.flags ?? 0) & BodyFlag.Static) !== 0)).toBe(true);
    expect(solver.parkBodies).toHaveBeenCalledWith([global]);
    expect(sim.standing[wall.bodyId]).toBe(0);
    // The halves fill the wall's box between them, cut along one of its axes.
    const vol = (h: Vec3) => 8 * h[0] * h[1] * h[2];
    expect(vol(loose[0].halfExtents) + vol(loose[1].halfExtents)).toBeCloseTo(vol(wall.halfExtents), 5);

    expect(cut.axis).toBe(2);
    sweepBeam(world, wall, 30, () => cut.stage === 'parted');
    expect(cut.stage).toBe('parted');
    expect(solver.setStaticPoses).toHaveBeenCalled();
    expect(solver.scaleBodyHalfExtents).toHaveBeenCalled();
    // Whatever came away dropped: nothing the beam released was thrown.
    const halves = [firstChunkId, firstChunkId + 1];
    for (const [patches] of setBodiesDynamic.mock.calls) {
      for (const p of patches as { index: number; vel?: Vec3 }[]) {
        if (!halves.includes(p.index)) continue;
        expect(Math.hypot(...(p.vel ?? [0, 0, 0]))).toBeLessThan(1);
      }
    }
  });

  it('cuts a concrete column (the steel-column kind) at mid-height into two bodies that do not fly', () => {
    const data = buildDistrictBuildingV2({ id: 0, number: '1', archetype: 'rc-concrete', center: [0, 0], storeys: 6, bays: [3, 3], facadeTone: 0, seed: 7 });
    const { world, sim, loose, setBodiesDynamic, firstChunkId } = buildDamageWorld(data);
    const column = data.pieces.find((p) => p.kind === 'steel-column' && p.material === StructuralMaterialId.Concrete && p.storey === 2 &&
      Math.abs(p.pos[0]) > 3 && Math.abs(p.pos[1]) > 3)!;
    expect(column).toBeDefined();
    const out = Math.sign(column.pos[0]);
    const at: Vec3 = [column.pos[0] + out * column.halfExtents[0], column.pos[1], column.pos[2]];
    holdBeam(world, at, [-out, 0, 0], 12, () => cutOf(world, column.bodyId)?.stage === 'parted');
    const cut = cutOf(world, column.bodyId)!;
    expect(cut.stage).toBe('parted');
    expect(cut.axis).toBe(2);
    expect(Math.abs(column.pos[2] + cut.c - at[2])).toBeLessThan(0.05);
    expect(sim.standing[column.bodyId]).toBe(0);
    // Two bodies along the cut: one below it, one above.
    const [lo, hi] = [loose[0], loose[1]];
    expect(lo.pos[2]).toBeLessThan(at[2]);
    expect(hi.pos[2]).toBeGreaterThan(at[2]);
    for (const [patches] of setBodiesDynamic.mock.calls) {
      for (const p of patches as { index: number; vel?: Vec3 }[]) {
        if (p.index === firstChunkId || p.index === firstChunkId + 1) expect(Math.hypot(...(p.vel ?? [0, 0, 0]))).toBeLessThan(1);
      }
    }
  });

  it('releases the halves of a cut member once the building that held them is gone', () => {
    const { world, data, sim, setBodiesDynamic, firstChunkId } = buildDamageWorld();
    const wall = data.pieces.find((p) => p.kind === 'core-wall' && p.storey === 5 && p.pos[1] < -2.5)!;
    sweepBeam(world, wall, 40, () => cutOf(world, wall.bodyId)?.stage === 'parted');
    const dynamicIds = () => setBodiesDynamic.mock.calls.flatMap(([patches]) => patches.map((p: { index: number }) => p.index));
    world.blast([0, 0, 10], 32);
    expect(sim.standingCount).toBe(0);
    expect(dynamicIds()).toContain(firstChunkId);
    expect(dynamicIds()).toContain(firstChunkId + 1);
  });

  it('with no free bodies, melts the member through whole: it drops, unpushed', () => {
    const { world, data, solver, loose, setBodiesDynamic } = buildDamageWorld();
    const wall = data.pieces.find((p) => p.kind === 'core-wall' && p.storey === 5 && p.pos[1] < -2.5)!;
    solver.bodyCount = solver.maxBodies - 10;
    sweepBeam(world, wall, 40, () => cutOf(world, wall.bodyId)?.stage === 'parted');
    expect(cutOf(world, wall.bodyId)!.stage).toBe('parted');
    expect(loose.length).toBe(0);
    const self = setBodiesDynamic.mock.calls.flatMap(([patches]) => patches).find((p: { index: number }) => p.index === 1 + wall.bodyId);
    expect(self).toBeDefined();
    expect(self.vel).toEqual([0, 0, 0]);
    expect(MELT.split).toBeLessThan(1);
  });

  it('uses real slab ledges instead of catching chips on a whole-building roof box', () => {
    const { world, data, sim, setDebrisObstacles } = buildDamageWorld();
    Reflect.get(world, 'refreshObstaclesAndOccluders').call(world);
    const boxes = setDebrisObstacles.mock.lastCall![0];
    expect(boxes.length).toBeGreaterThan(0);
    for (const box of boxes) {
      expect(box.maxZ - box.minZ).toBeLessThan(0.4);
      expect(data.pieces.some((p) =>
        p.kind === 'slab' && p.pos[2] + p.halfExtents[2] === box.maxZ,
      )).toBe(true);
    }

    const removed = data.pieces.find((piece) => piece.kind === 'slab' && piece.storey === 5)!;
    const [x, y, z] = removed.pos;
    const coversRemovedSlab = (box: DebrisObstacleBox) =>
      x >= box.minX && x <= box.maxX && y >= box.minY && y <= box.maxY && z >= box.minZ && z <= box.maxZ;
    expect(boxes.some(coversRemovedSlab)).toBe(true);
    sim.standing[removed.bodyId] = 0;
    Reflect.get(world, 'refreshObstaclesAndOccluders').call(world);
    expect(setDebrisObstacles.mock.lastCall![0].some(coversRemovedSlab)).toBe(false);
  });

  it('reflects the surviving podium after a collapse and restores the tower on reset', () => {
    const { world, data, sim, setReflectionBounds } = buildDamageWorld();
    const refresh = () => Reflect.get(world, 'refreshObstaclesAndOccluders').call(world);
    refresh();
    const intact = setReflectionBounds.mock.lastCall![1]!;
    world.districtV2.buildings[0].down = true;
    for (const p of data.pieces) if (p.storey > 0) sim.standing[p.bodyId] = 0;
    refresh();
    expect(setReflectionBounds.mock.lastCall![1]!.maxZ).toBeLessThan(intact.maxZ);
    sim.standing.fill(0);
    refresh();
    expect(setReflectionBounds.mock.lastCall).toEqual([0]);
    sim.reset();
    refresh();
    expect(setReflectionBounds.mock.lastCall![1]).toEqual(intact);
  });

  it('keeps blast-exposed rebar at surviving slab joints and removes it when the remaining frame falls', () => {
    const { world, data, sim, rebar, syncRebar } = buildDamageWorld();
    const slab = data.pieces.find((piece) => piece.kind === 'slab' && piece.storey === 5)!;
    world.blast(slab.pos, 1.0);
    expect(sim.standing[slab.bodyId]).toBe(0);
    expect(sim.standingCount).toBeGreaterThan(0);
    const cumulative = rebar.exposedCount;
    expect(cumulative).toBeGreaterThan(0);
    Reflect.get(world, 'syncRendererState').call(world);
    const segments = syncRebar.mock.lastCall![0];
    expect(segments.length).toBeGreaterThan(0);
    for (const { a, b } of segments) {
      expect(Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2])).toBeLessThan(1.1);
      expect(data.pieces.some((piece) => piece.hasRebar && sim.standing[piece.bodyId] === 1 &&
        a.every((coord, axis) => Math.abs(coord - piece.pos[axis]) <= piece.halfExtents[axis]))).toBe(true);
    }

    // Collapse the supports without exposing new rods. The previous render set must be invalidated.
    world.solver.bodyCount = world.solver.maxBodies;
    world.blast([0, 0, 10], 32);
    expect(sim.standingCount).toBe(0);
    Reflect.get(world, 'syncRendererState').call(world);
    expect(syncRebar.mock.lastCall![0]).toEqual([]);
    expect(rebar.exposedCount).toBe(cumulative);
  });
});

it('invalidates rendered glass when an outer shock cracks panes without ejecting shards', () => {
  const { world } = buildDamageWorld();
  const glass = world.districtV2.buildings[0].glass;
  const pane = glass.panes.find((p) => p.normal[0] > 0.99)!;
  const [x, y, z] = pane.pos;
  Reflect.set(world, 'glassDirty', false);
  world.blast([x + 8.5, y, z], 3);
  expect(glass.getCounts().cracked).toBeGreaterThan(0);
  expect(glass.getCounts().broken).toBe(0);
  expect(Reflect.get(world, 'glassDirty')).toBe(true);
});

it('restores standing obstacles when dust is turned back on', () => {
  const { world } = buildDamageWorld();
  const fluid = { reset: vi.fn(), setObstacleBoxes: vi.fn() };
  Reflect.set(world, 'fluidSim', fluid);
  Reflect.set(Reflect.get(world, 'v2Renderer'), 'setDust', vi.fn());
  Reflect.set(world, 'dustOn', true);
  Reflect.get(world, 'refreshObstaclesAndOccluders').call(world);
  const boxes = fluid.setObstacleBoxes.mock.lastCall![0];
  expect(boxes.length).toBeGreaterThan(0);
  world.setDust(false);
  expect(fluid.reset).toHaveBeenCalledOnce();
  fluid.setObstacleBoxes.mockClear();
  world.setDust(true);
  expect(fluid.setObstacleBoxes).toHaveBeenCalledWith(boxes);
});

describe('computeMaterialRamResponse', () => {
  it('returns ultra-low drag and zero hitstop for glass-only and drywall partitions', () => {
    const glassOnly = computeMaterialRamResponse([]);
    expect(glassOnly.resistance).toBeCloseTo(0.02, 4);
    expect(glassOnly.hitstop).toBe(0);
    expect(glassOnly.exitConeSpread).toBeGreaterThan(0.15);
    expect(glassOnly.exitConeSpread).toBeLessThan(0.3);

    const drywall = computeMaterialRamResponse(['partition', 'partition']);
    expect(drywall.resistance).toBeGreaterThan(glassOnly.resistance);
    expect(drywall.resistance).toBeLessThanOrEqual(0.06);
    expect(drywall.hitstop).toBe(0);
  });

  it('returns medium resistance and light crunch for concrete/masonry facades and slabs', () => {
    const facade = computeMaterialRamResponse(['facade']);
    const concrete = computeMaterialRamResponse(['facade', 'slab']);
    expect(facade.resistance).toBeGreaterThanOrEqual(0.22);
    expect(facade.resistance).toBeLessThanOrEqual(0.34);
    expect(concrete.resistance).toBeGreaterThanOrEqual(0.26);
    expect(concrete.resistance).toBeLessThanOrEqual(0.36);
    expect(concrete.hitstop).toBeGreaterThan(0.01);
    expect(concrete.hitstop).toBeLessThan(0.03);
    expect(concrete.exitConeSpread).toBeGreaterThan(0.4);
  });

  it('returns heavy resistance, 35-50 ms hitstop, and wide exit cone for steel girders and RC core walls', () => {
    const girder = computeMaterialRamResponse(['steel-girder']);
    const column = computeMaterialRamResponse(['steel-column']);
    const core = computeMaterialRamResponse(['core-wall']);
    const mixed = computeMaterialRamResponse(['partition', 'facade', 'steel-column', 'core-wall']);

    for (const r of [girder, column, core, mixed]) {
      expect(r.resistance).toBeGreaterThanOrEqual(0.48);
      expect(r.resistance).toBeLessThanOrEqual(0.72);
      expect(r.hitstop).toBeGreaterThanOrEqual(0.035);
      expect(r.hitstop).toBeLessThanOrEqual(0.05);
      expect(r.exitConeSpread).toBeGreaterThanOrEqual(0.54);
    }

    // Strict ordering: glass < drywall < concrete < steel/core
    const glass = computeMaterialRamResponse([]);
    const drywall = computeMaterialRamResponse(['partition']);
    const concrete = computeMaterialRamResponse(['slab']);
    expect(glass.resistance).toBeLessThan(drywall.resistance);
    expect(drywall.resistance).toBeLessThan(concrete.resistance);
    expect(concrete.resistance).toBeLessThan(core.resistance);
    expect(concrete.hitstop).toBeLessThan(core.hitstop);
    expect(concrete.exitConeSpread).toBeLessThan(core.exitConeSpread);
  });
});

describe('computeExitConeVelocity', () => {
  it('blasts Voronoi chunks forward along ramDir with outward lateral flare', () => {
    const ramDir: Vec3 = [1, 0, 0];
    const center: Vec3 = [10, 0, 15];

    const vForward = computeExitConeVelocity([11.2, 0.8, 15.6], center, ramDir, 80, 0.55, 42);
    const vEntry = computeExitConeVelocity([9.4, -0.7, 14.5], center, ramDir, 80, 0.55, 43);

    for (const v of [vForward, vEntry]) {
      expect(Number.isFinite(v[0])).toBe(true);
      expect(Number.isFinite(v[1])).toBe(true);
      expect(Number.isFinite(v[2])).toBe(true);
      // Strong forward component along +X
      expect(v[0]).toBeGreaterThan(8);
      // Bounded speed (no solver blowups)
      expect(Math.hypot(v[0], v[1], v[2])).toBeLessThanOrEqual(34);
    }
    // Positive Y chunk flares outward toward +Y; negative Y chunk flares toward -Y
    expect(vForward[1]).toBeGreaterThan(0);
    expect(vEntry[1]).toBeLessThan(0);
  });

  it('produces wider lateral exit spread for larger exitConeSpread and stays deterministic', () => {
    const ramDir: Vec3 = [0, 1, 0];
    const center: Vec3 = [0, 0, 12];
    const pos: Vec3 = [0.9, 1.0, 12.4];

    const narrow = computeExitConeVelocity(pos, center, ramDir, 75, 0.22, 101);
    const wide = computeExitConeVelocity(pos, center, ramDir, 75, 0.68, 101);
    const wideRepeat = computeExitConeVelocity(pos, center, ramDir, 75, 0.68, 101);

    expect(wideRepeat).toEqual(wide);
    const narrowLat = Math.hypot(narrow[0], narrow[2]) / Math.max(1e-4, narrow[1]);
    const wideLat = Math.hypot(wide[0], wide[2]) / Math.max(1e-4, wide[1]);
    expect(wideLat).toBeGreaterThan(narrowLat);
  });
});

describe('flight controller v2 tactile ram and deformable crater coupling', () => {
  function makeWallPort(report: DamageReport): WorldPort {
    let wallAlive = true;
    return {
      sweep(from: Vec3, to: Vec3, radius: number): SweepHit | null {
        if (wallAlive && from[0] < 10 && to[0] + radius >= 10) {
          const dx = to[0] - from[0];
          const t = Math.max(0, Math.min(1, (10 - radius - from[0]) / dx));
          return {
            point: [from[0] + dx * t, from[1], from[2]],
            normal: [-1, 0, 0],
            distance: t * Math.abs(dx),
            building: 0,
            material: 'concrete',
            kind: 'piece',
            id: 1,
          };
        }
        return null;
      },
      tube(): DamageReport {
        wallAlive = false;
        return report;
      },
      groundShock: () => ({ pieces: 0, glass: 0, buildings: [] }),
      pressureWave: () => ({ pieces: 0, glass: 0, buildings: [] }),
      shove: (): ShoveReport => ({ pieces: 0, impulse: [0, 0, 0] }),
    };
  }

  it('applies material-dependent drag and emits hitstop/resistance on FlightEvent', () => {
    const startState = (): FlightState => ({
      ...startOnGround(8, 0),
      pos: [8.5, 0, 15],
      vel: [80, 0, 0],
      mode: 'flying',
    });

    const glassResp = computeMaterialRamResponse([]);
    const coreResp = computeMaterialRamResponse(['core-wall', 'steel-column']);

    const sGlass = startState();
    const evGlass = stepFlight(
      sGlass,
      { ...NO_INPUT, forward: 1 },
      DT,
      makeWallPort({ pieces: 0, glass: 2, buildings: [0], resistance: glassResp.resistance, hitstop: glassResp.hitstop }),
    );
    const ramGlass = evGlass.find((e) => e.type === 'ram') as Extract<FlightEvent, { type: 'ram' }>;
    expect(ramGlass).toBeDefined();
    expect(ramGlass.hitstop).toBe(0);
    expect(ramGlass.resistance).toBeCloseTo(0.02, 4);

    const sCore = startState();
    const evCore = stepFlight(
      sCore,
      { ...NO_INPUT, forward: 1 },
      DT,
      makeWallPort({ pieces: 4, glass: 0, buildings: [0], resistance: coreResp.resistance, hitstop: coreResp.hitstop }),
    );
    const ramCore = evCore.find((e) => e.type === 'ram') as Extract<FlightEvent, { type: 'ram' }>;
    expect(ramCore).toBeDefined();
    expect(ramCore.hitstop).toBeGreaterThanOrEqual(0.035);
    expect(ramCore.resistance).toBeGreaterThan(0.5);

    // Core ram slows her much more than glass ram, while staying >= RAM.floor
    expect(length(sCore.vel)).toBeLessThan(length(sGlass.vel) - 10);
    expect(length(sCore.vel)).toBeGreaterThanOrEqual(RAM.floor);
  });

  it('walks and lands accurately inside carved 3D craters and on compacted rubble mounds', () => {
    const terrainZ = (x: number) => (x < 5 ? -2.4 : 1.35);
    const craterWorld: WorldPort = {
      sweep(from: Vec3, to: Vec3, radius: number): SweepHit | null {
        const gz = terrainZ(from[0]);
        const surfZ = gz + radius;
        const dz = to[2] - from[2];
        if (from[2] <= surfZ && dz <= 0) {
          return { point: [from[0], from[1], surfZ], normal: [0, 0, 1], distance: 0, building: -1, material: 'ground', kind: 'ground', id: -1 };
        }
        if (dz < 0 && to[2] <= surfZ) {
          const t = (surfZ - from[2]) / dz;
          return {
            point: [from[0] + (to[0] - from[0]) * t, from[1] + (to[1] - from[1]) * t, surfZ],
            normal: [0, 0, 1],
            distance: t * Math.hypot(to[0] - from[0], to[1] - from[1], dz),
            building: -1,
            material: 'ground',
            kind: 'ground',
            id: -1,
          };
        }
        return null;
      },
      tube: () => ({ pieces: 0, glass: 0, buildings: [] }),
      groundShock: () => ({ pieces: 0, glass: 0, buildings: [] }),
      pressureWave: () => ({ pieces: 0, glass: 0, buildings: [] }),
      shove: () => ({ pieces: 0, impulse: [0, 0, 0] }),
    };

    // Standing inside a -2.4 m deep crater stays at -2.4 + radius + skin (never snaps up to +0.78!)
    const inCrater: FlightState = {
      ...startOnGround(0, 0),
      pos: [0, 0, -2.4 + FLIGHT.radius + FLIGHT.skin],
      mode: 'landed',
    };
    stepFlight(inCrater, NO_INPUT, DT, craterWorld);
    expect(inCrater.mode).toBe('landed');
    expect(inCrater.pos[2]).toBeCloseTo(-2.4 + FLIGHT.radius + FLIGHT.skin, 4);

    // Landing on a +1.35 m compacted rubble mound stays on the mound surface
    const onMound: FlightState = {
      ...startOnGround(10, 0),
      pos: [10, 0, 1.35 + FLIGHT.radius + FLIGHT.skin],
      mode: 'landed',
    };
    stepFlight(onMound, NO_INPUT, DT, craterWorld);
    expect(onMound.mode).toBe('landed');
    expect(onMound.pos[2]).toBeCloseTo(1.35 + FLIGHT.radius + FLIGHT.skin, 4);
  });
});
