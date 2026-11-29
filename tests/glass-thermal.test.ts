import { describe, expect, it } from 'vitest';
import { buildHeroBuilding, HeroBuildingSim } from '../src/destruction/hero-building.ts';
import { HeroGlassSystem } from '../src/destruction/glass.ts';
import { RebarCageStore } from '../src/destruction/rebar.ts';
import { ThermalBeamController } from '../src/destruction/thermal-beam.ts';
import { DeformableHeightfield } from '../src/physics/heightfield.ts';
import {
  DebrisKind,
  GLASS_ALL_SECTORS,
  type Vec3,
} from '../src/physics/types.ts';

function popcount12(mask: number): number {
  let m = mask & GLASS_ALL_SECTORS;
  let c = 0;
  while (m !== 0) {
    m &= m - 1;
    c++;
  }
  return c;
}

describe('3-Stage Glass System (glass.ts)', () => {
  it('generates curtain-wall panes across all 15 storeys and resets cleanly', () => {
    const hero = buildHeroBuilding();
    const glass = new HeroGlassSystem(hero, 42);

    expect(glass.panes.length).toBeGreaterThanOrEqual(360);
    expect(glass.panes.length).toBeLessThanOrEqual(540);
    expect(glass.version).toBeGreaterThan(0);

    const storeysSeen = new Set<number>();
    for (const pane of glass.panes) {
      storeysSeen.add(pane.storey);
      expect(pane.stage).toBe('intact');
      expect(pane.stress).toBe(0);
      expect(pane.sectorMask).toBe(GLASS_ALL_SECTORS);
      expect(pane.hostBodyId).toBeGreaterThanOrEqual(0);
      expect(pane.hostBodyId).toBeLessThan(hero.pieces.length);
      // Verify orthonormal right-handed frame
      expect(Math.hypot(pane.normal[0], pane.normal[1], pane.normal[2])).toBeCloseTo(1, 5);
      expect(Math.hypot(pane.right[0], pane.right[1], pane.right[2])).toBeCloseTo(1, 5);
      expect(Math.hypot(pane.up[0], pane.up[1], pane.up[2])).toBeCloseTo(1, 5);
    }
    expect(storeysSeen.size).toBe(15);

    const counts = glass.getCounts();
    expect(counts.total).toBe(glass.panes.length);
    expect(counts.intact).toBe(glass.panes.length);
    expect(counts.cracked).toBe(0);
    expect(counts.partial).toBe(0);
    expect(counts.broken).toBe(0);
  });

  it('progresses through all 3 stages (cracked, partial with clinging teeth, broken) on blast shockwave', () => {
    const hero = buildHeroBuilding();
    const glass = new HeroGlassSystem(hero, 101);
    const v0 = glass.version;

    // Fire a mid-height front-face blast so all 3 concentric rings intersect panes
    const center: Vec3 = [0, -9.28, 25.0];
    const radius = 6.0;
    const debris = glass.applyBlastShock(center, radius, 22);

    expect(glass.version).toBeGreaterThan(v0);
    expect(debris.length).toBeGreaterThan(100);
    for (const d of debris) {
      expect(d.kind).toBe(DebrisKind.GlassShard);
      expect(d.size).toBeGreaterThan(0);
    }

    const counts = glass.getCounts();
    expect(counts.broken).toBeGreaterThan(10);
    expect(counts.partial).toBeGreaterThan(5);
    expect(counts.cracked).toBeGreaterThan(10);
    expect(counts.intact).toBeGreaterThan(10);
    expect(counts.intact + counts.cracked + counts.partial + counts.broken).toBe(counts.total);

    // Verify partial panes retain non-zero jagged clinging frame teeth (3..8 sectors)
    let partialVerified = 0;
    for (const pane of glass.panes) {
      if (pane.stage === 'partial') {
        const teeth = popcount12(pane.sectorMask);
        expect(teeth).toBeGreaterThanOrEqual(2);
        expect(teeth).toBeLessThanOrEqual(8);
        expect(pane.stress).toBeGreaterThanOrEqual(0.85);
        partialVerified++;
      } else if (pane.stage === 'broken') {
        expect(pane.sectorMask).toBe(0);
      } else if (pane.stage === 'cracked') {
        expect(pane.sectorMask).toBe(GLASS_ALL_SECTORS);
        expect(pane.stress).toBeGreaterThanOrEqual(0.35);
      }
    }
    expect(partialVerified).toBe(counts.partial);

    // Reset restores every pane back to intact
    glass.reset();
    expect(glass.getCounts().intact).toBe(counts.total);
  });

  it('gives distant pressure cracks distinct origins on adjacent panes', () => {
    const glass = new HeroGlassSystem(buildHeroBuilding(), 101);
    glass.applyBlastShock([-20, -10, 0], 12, 22);
    const adjacent = glass.panes.filter((pane) => pane.stage === 'cracked' && pane.storey === 8 && pane.normal[1] < -0.5);

    expect(adjacent.length).toBeGreaterThan(2);
    expect(new Set(adjacent.map((pane) => pane.impactV.toFixed(2))).size).toBeGreaterThan(2);
  });

  it('starts the shard spray inside the glass removed by a hit near a pane corner', () => {
    const glass = new HeroGlassSystem(buildHeroBuilding(), 77);
    const pane = glass.panes.find((candidate) => candidate.normal[1] < -0.5)!;
    const rayOrigin: Vec3 = [pane.pos[0] + pane.halfWidth * 0.85, pane.pos[1] - 12, pane.pos[2] + pane.halfHeight * 0.85];
    const hit = glass.hitByRay(rayOrigin, [0, 1, 0], 30);
    expect(hit.hit?.pane).toBe(pane);
    expect(pane.stage).toBe('partial');
    expect(hit.debris.length).toBeGreaterThan(5);
    for (const shard of hit.debris) {
      const u = (shard.pos[0] - pane.pos[0]) / pane.halfWidth - pane.impactU;
      const v = (shard.pos[2] - pane.pos[2]) / pane.halfHeight - pane.impactV;
      const sector = Math.floor((Math.atan2(v, u) + Math.PI) * (6 / Math.PI)) % 12;
      expect(pane.sectorMask & (1 << sector)).toBe(0);
    }
  });

  it('responds to host destruction, frame distortion, and thermal ray hits', () => {
    const hero = buildHeroBuilding();
    const glass = new HeroGlassSystem(hero, 77);

    // 1. Host destruction shatters linked panes
    const targetPane = glass.panes[0];
    const hostDebris = glass.applyHostDestroyed([targetPane.hostBodyId], [0, -1, 0]);
    expect(targetPane.stage).toBe('broken');
    expect(targetPane.sectorMask).toBe(0);
    expect(hostDebris.length).toBeGreaterThan(4);
    expect(hostDebris.every((d) => d.kind === DebrisKind.GlassShard)).toBe(true);

    // 2. Frame distortion spiderweb-cracks intact storeys
    const storey5 = new Set<number>([5]);
    glass.applyFrameDistortion(storey5, 0.7);
    const s5Panes = glass.panes.filter((p) => p.storey === 5);
    expect(s5Panes.every((p) => p.stage === 'cracked')).toBe(true);
    expect(s5Panes.every((p) => p.stress >= 0.25)).toBe(true);

    // 3. Direct ray hit punches a partial radial hole with teeth, then shatters on repeated hits
    const freshPane = glass.panes.find((p) => p.stage === 'intact' && p.normal[1] < -0.5)!;
    expect(freshPane).toBeDefined();
    const rayOrigin: Vec3 = [freshPane.pos[0], freshPane.pos[1] - 12, freshPane.pos[2]];
    const rayDir: Vec3 = [0, 1, 0];

    const r1 = glass.hitByRay(rayOrigin, rayDir, 30);
    expect(r1.hit).not.toBeNull();
    expect(r1.hit!.pane.id).toBe(freshPane.id);
    expect(freshPane.stage).toBe('partial');
    expect(popcount12(freshPane.sectorMask)).toBeGreaterThan(0);
    expect(popcount12(freshPane.sectorMask)).toBeLessThan(12);
    expect(r1.debris.length).toBeGreaterThan(4);

    // Repeated hits shatter remaining teeth completely
    for (let k = 0; k < 4 && freshPane.stage !== 'broken'; k++) {
      glass.hitByRay(rayOrigin, rayDir, 30);
    }
    expect(freshPane.stage).toBe('broken');
    expect(freshPane.sectorMask).toBe(0);
  });
});

describe('Material-Specific Thermal Eye Beam Controller (thermal-beam.ts)', () => {
  it('gouges RC concrete via Voronoi fracture, exposes rebar, and leaves cooling ThermalScars', () => {
    const hero = buildHeroBuilding();
    const sim = new HeroBuildingSim(hero);
    const glass = new HeroGlassSystem(hero, 12);
    const rebar = new RebarCageStore(hero.pieces, 12);
    const beam = new ThermalBeamController(hero.bodies.length, 12);

    // Aim straight through a south window bay at the South RC core wall (y = -3.0, hasRebar = true)
    const coreWall = hero.pieces.find(
      (p) => p.kind === 'core-wall' && p.storey === 5 && p.pos[1] < -2.5,
    )!;
    expect(coreWall).toBeDefined();

    // Shoot from corridor (y = -5.0, clear of y = -6.0 partition) straight into the RC core wall (y = -3.0)
    const origin: Vec3 = [coreWall.pos[0], -5.0, coreWall.pos[2]];
    const dir: Vec3 = [0, 1, 0];

    const res = beam.stepBeam({
      origin,
      dir,
      dt: 0.05,
      sim,
      glass,
      rebar,
      hullCount: 12,
    });

    expect(res.hitKind).toBe('concrete');
    expect(res.hitBodyId).toBe(coreWall.bodyId);
    expect(res.fractured.length).toBe(1);
    expect(res.fractured[0].originalBodyId).toBe(coreWall.bodyId);
    expect(res.fractured[0].chunks.length).toBeGreaterThanOrEqual(6);
    expect(res.fractured[0].exposedRebarCount).toBeGreaterThan(0);
    expect(rebar.exposedCount).toBeGreaterThan(0);
    expect(res.debris.some((d) => d.kind === DebrisKind.ConcreteChip)).toBe(true);
    expect(res.debris.some((d) => d.kind === DebrisKind.Spark)).toBe(true);

    // Thermal scar created hot and cools to 0 over ~4.5 s
    expect(beam.scars.length).toBeGreaterThanOrEqual(1);
    const initialHeat = beam.scars[0].heat;
    expect(initialHeat).toBeGreaterThan(0.95);

    beam.cool(2.25);
    expect(beam.scars.length).toBeGreaterThanOrEqual(1);
    expect(beam.scars[0].heat).toBeLessThan(0.6);

    beam.cool(3.0);
    expect(beam.scars.length).toBe(0);
  });

  it('heats steel girders gradually (0 -> 1.0) and severs them after ~0.4 s with slag & sparks', () => {
    const hero = buildHeroBuilding();
    const sim = new HeroBuildingSim(hero);
    const glass = new HeroGlassSystem(hero, 19);
    const rebar = new RebarCageStore(hero.pieces, 19);
    const beam = new ThermalBeamController(hero.bodies.length, 19);

    // Pick the center-bay standing South perimeter steel girder on storey 5 (x = 0, y = -9.0)
    const girder = hero.pieces.find(
      (p) =>
        p.kind === 'steel-girder' &&
        p.storey === 5 &&
        Math.abs(p.pos[0]) < 0.5 &&
        Math.abs(p.pos[1] - -9.0) < 0.2,
    )!;
    expect(girder).toBeDefined();

    // Aim from inside the building (y = -7.5, clear of y = -6.0 partition) outward (-Y) directly at the steel girder
    const origin: Vec3 = [girder.pos[0], -7.5, girder.pos[2]];
    const dir: Vec3 = [0, -1, 0];

    // Step 1..4 (0.20 s total): should heat up (~0.5) without severing yet
    let elapsed = 0;
    let sawSlag = false;
    let sawSparks = false;
    for (let step = 0; step < 4; step++) {
      const r = beam.stepBeam({ origin, dir, dt: 0.05, sim, glass, rebar, hullCount: 12 });
      elapsed += 0.05;
      expect(r.hitKind).toBe('steel');
      expect(r.hitBodyId).toBe(girder.bodyId);
      expect(r.steelSevered).toBe(false);
      expect(r.heatUpdates.some((u) => u.index === girder.bodyId && u.heat > 0)).toBe(true);
      if (r.debris.some((d) => d.kind === DebrisKind.MoltenSlag && (d.heat ?? 0) >= 0.9)) sawSlag = true;
      if (r.debris.some((d) => d.kind === DebrisKind.Spark)) sawSparks = true;
    }
    expect(beam.heat[girder.bodyId]).toBeGreaterThan(0.4);
    expect(beam.heat[girder.bodyId]).toBeLessThan(0.95);
    expect(sim.standing[girder.bodyId]).toBe(1);
    expect(sawSlag).toBe(true);
    expect(sawSparks).toBe(true);

    // Continue until ~0.40-0.45 s: steel girder reaches 1.0 and severs!
    let severedAt = -1;
    let severDamage = null;
    for (let step = 0; step < 6; step++) {
      const r = beam.stepBeam({ origin, dir, dt: 0.05, sim, glass, rebar, hullCount: 12 });
      elapsed += 0.05;
      if (r.steelSevered) {
        severedAt = elapsed;
        severDamage = r.damage;
        break;
      }
    }

    expect(severedAt).toBeGreaterThanOrEqual(0.35);
    expect(severedAt).toBeLessThanOrEqual(0.5);
    expect(sim.standing[girder.bodyId]).toBe(0);
    expect(severDamage).not.toBeNull();
    expect(severDamage!.brokenBondIds.length).toBeGreaterThan(0);
    expect(sim.auditStandingSupport().floatingStandingPieces).toBe(0);

    // Cooling reduces steel heat smoothly back toward 0
    const hotBefore = beam.heat[girder.bodyId];
    const coolUpdates = beam.cool(1.0);
    expect(coolUpdates.some((u) => u.index === girder.bodyId)).toBe(true);
    expect(beam.heat[girder.bodyId]).toBeLessThan(hotBefore);
  });

  it('shatters glass immediately and cuts through front-face sweep (concrete, rebar, steel, glass)', () => {
    const hero = buildHeroBuilding();
    const sim = new HeroBuildingSim(hero);
    const glass = new HeroGlassSystem(hero, 55);
    const rebar = new RebarCageStore(hero.pieces, 55);
    const hf = new DeformableHeightfield();
    const beam = new ThermalBeamController(hero.bodies.length, 55);

    // Simulate the exact Suite 2 front-face diagonal sweep across storeys 4-6 over 2.8 s
    const vantage: Vec3 = [0, -34, 21];
    const from: Vec3 = [-9.5, -9.2, 16.5];
    const to: Vec3 = [9.5, -9.2, 23.0];
    const totalSteps = 140;
    const dt = 2.8 / totalSteps;

    let fracturedCount = 0;
    let chunkCount = 0;
    let steelSeveredCount = 0;
    let debrisCount = 0;

    for (let i = 0; i < totalSteps; i++) {
      const t = i / (totalSteps - 1);
      const tx = from[0] + (to[0] - from[0]) * t;
      const ty = from[1] + (to[1] - from[1]) * t;
      const tz = from[2] + (to[2] - from[2]) * t;
      const dir: Vec3 = [tx - vantage[0], ty - vantage[1], tz - vantage[2]];

      const res = beam.stepBeam({
        origin: vantage,
        dir,
        dt,
        sim,
        glass,
        rebar,
        heightfield: hf,
        hullCount: 12,
      });

      fracturedCount += res.fractured.length;
      for (const f of res.fractured) chunkCount += f.chunks.length;
      if (res.steelSevered) steelSeveredCount++;
      debrisCount += res.debris.length;
    }

    const gCounts = glass.getCounts();
    const glassAffected = gCounts.cracked + gCounts.partial + gCounts.broken;

    expect(fracturedCount).toBeGreaterThanOrEqual(4);
    expect(chunkCount).toBeGreaterThanOrEqual(24);
    expect(rebar.exposedCount).toBeGreaterThan(0);
    expect(steelSeveredCount).toBeGreaterThanOrEqual(1);
    expect(glassAffected).toBeGreaterThanOrEqual(10);
    expect(debrisCount).toBeGreaterThanOrEqual(300);
    expect(sim.auditStandingSupport().floatingStandingPieces).toBe(0);

    // Ground hit test: firing straight down hits heightfield and leaves a scar
    const gRes = beam.stepBeam({
      origin: [20, 20, 10],
      dir: [0, 0, -1],
      dt: 0.05,
      sim,
      glass,
      rebar,
      heightfield: hf,
      hullCount: 12,
    });
    expect(gRes.hitKind).toBe('ground');
    expect(gRes.hitPoint![2]).toBeCloseTo(0, 2);
    expect(gRes.debris.some((d) => d.kind === DebrisKind.AsphaltGravel)).toBe(true);
  });
});

describe('Impact-to-Stress Progressive Lower-Storey Crush-Down (hero-building.ts)', () => {
  it('does NOT crush lower storeys on tiny/light debris loads (200 kN - 1000 kN)', () => {
    const hero = buildHeroBuilding();
    const sim = new HeroBuildingSim(hero);
    const standingBefore = sim.standingCount;

    const tiny = sim.applyImpactOverload([{ storey: 4, x: 0, y: 0, forceKN: 200 }]);
    expect(tiny.damage).toBeNull();
    expect(tiny.crushedStoreys).toEqual([]);
    expect(sim.standingCount).toBe(standingBefore);

    const light = sim.applyImpactOverload([
      { storey: 4, x: 6, y: 6, forceKN: 600 },
      { storey: 4, x: -6, y: -6, forceKN: 600 },
    ]);
    expect(light.damage).toBeNull();
    expect(light.crushedStoreys).toEqual([]);
    expect(sim.standingCount).toBe(standingBefore);
    expect(sim.auditStandingSupport().floatingStandingPieces).toBe(0);
  });

  it('progressively crushes lower storeys on heavy falling-tower slam loads (25,000 kN) with zero floating pieces', () => {
    const hero = buildHeroBuilding();
    const sim = new HeroBuildingSim(hero);

    // First run a mid-height blast leaving storeys 0..4 standing below the falling upper tower
    sim.applyBlast([0, 0, 25], 12, 26);
    const standingAfterBlast = sim.standingCount;
    expect(standingAfterBlast).toBeGreaterThan(200);
    expect(sim.auditStandingSupport().floatingStandingPieces).toBe(0);

    // Now simulate the falling 8-storey upper tower slamming onto lower storey 3/4 with 25,000 kN
    const standingByStorey = sim.getStandingByStorey();
    let topStandingStorey = 0;
    for (let s = hero.storeys - 1; s >= 0; s--) {
      if (standingByStorey[s] === 1) {
        topStandingStorey = s;
        break;
      }
    }

    const crush = sim.applyImpactOverload([
      { storey: topStandingStorey, x: 0, y: 0, forceKN: 25000 },
    ]);

    expect(crush.damage).not.toBeNull();
    expect(crush.crushedStoreys.length).toBeGreaterThanOrEqual(1);
    expect(crush.damage!.dynamicPatches.length).toBeGreaterThan(15);
    expect(sim.standingCount).toBeLessThan(standingAfterBlast);
    expect(sim.auditStandingSupport().floatingStandingPieces).toBe(0);

    // Top-down progressive crush: lower storeys (including reinforced podium F0-F1) stay standing
    // after a single slam on storey 4, and resist light rubble hits like 879 kN!
    expect(sim.standingCount).toBeGreaterThan(100);
    const lightPodium = sim.applyImpactOverload([{ storey: 1, x: 0, y: 0, forceKN: 879 }]);
    expect(lightPodium.damage).toBeNull();
    expect(lightPodium.crushedStoreys).toEqual([]);

    const medPodium = sim.applyImpactOverload([{ storey: 1, x: 0, y: 0, forceKN: 4500 }]);
    expect(medPodium.damage).toBeNull();
    expect(medPodium.crushedStoreys).toEqual([]);

    // Verify progressive multi-storey crush-down across storeys 4 -> 3 -> 2 preserves F0-F1 base + multi-stage glass
    const glass = new HeroGlassSystem(hero, 99);
    glass.applyBlastShock([0, 0, 25], 12, 26);
    const allCrushed = new Set<number>(crush.crushedStoreys);
    for (let step = 0; step < 5; step++) {
      const sbs = sim.getStandingByStorey();
      let topS = -1;
      for (let s = hero.storeys - 1; s >= 0; s--) {
        if (sbs[s] === 1) {
          topS = s;
          break;
        }
      }
      if (topS < 0) break;
      const res = sim.applyImpactOverload([{ storey: topS, x: 0, y: 0, forceKN: 25000 }]);
      if (res.damage) {
        for (const cs of res.crushedStoreys) allCrushed.add(cs);
        glass.applyHostDestroyed(res.damage.dynamicPatches.map((p) => p.index));
      }
    }
    expect(allCrushed.size).toBeGreaterThanOrEqual(2);
    expect(sim.standingCount).toBeGreaterThan(80); // Reinforced F0-F1 podium survives
    const gCounts = glass.getCounts();
    expect(gCounts.cracked + gCounts.partial).toBeGreaterThan(0);
    expect(sim.auditStandingSupport().floatingStandingPieces).toBe(0);

    // Verify boundary bond invariant: zero live bonds crossing detached <-> standing
    let crossingLive = 0;
    for (let b = 0; b < hero.bonds.length; b++) {
      if (sim.bondBroken[b] === 1) continue;
      const bd = hero.bonds[b];
      if (sim.standing[bd.bodyA] !== sim.standing[bd.bodyB]) {
        crossingLive++;
      }
    }
    expect(crossingLive).toBe(0);
  });

  it('supports markPieceFractured and severPiece cleanly with zero floating standing pieces', () => {
    const hero = buildHeroBuilding();
    const sim = new HeroBuildingSim(hero);

    const facade = hero.pieces.find((p) => p.kind === 'facade' && p.storey === 3)!;
    const brokenBonds = sim.markPieceFractured(facade.bodyId);
    expect(sim.standing[facade.bodyId]).toBe(0);
    expect(sim.fractured[facade.bodyId]).toBe(1);
    expect(brokenBonds.length).toBeGreaterThan(0);
    expect(sim.auditStandingSupport().floatingStandingPieces).toBe(0);

    const cornerCol = hero.pieces.find(
      (p) => p.kind === 'steel-column' && p.storey === 0 && p.pos[0] > 8 && p.pos[1] > 8,
    )!;
    const sev = sim.severPiece(cornerCol.bodyId, cornerCol.pos, [1, 1, 0]);
    expect(sev.removedCount).toBe(1);
    expect(sev.dynamicPatches.some((p) => p.index === cornerCol.bodyId)).toBe(true);
    expect(sim.standing[cornerCol.bodyId]).toBe(0);
    expect(sim.auditStandingSupport().floatingStandingPieces).toBe(0);
  });
});
