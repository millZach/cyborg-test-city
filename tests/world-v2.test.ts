import { describe, expect, it } from 'vitest';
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
import { computeExitConeVelocity, computeMaterialRamResponse } from '../src/world/world-v2.ts';

const DT = 1 / 60;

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
