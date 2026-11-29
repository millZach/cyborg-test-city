import { describe, expect, it } from 'vitest';
import {
  DISTRICT_V2_EXTENT,
  DISTRICT_V2_HEIGHTFIELD_EXTENT,
  KINEMATIC_PROXY_BODY_ID,
  SweepGridV2,
  generateDistrictV2,
} from '../src/destruction/district-v2.ts';
import { HeroGlassSystem } from '../src/destruction/glass.ts';
import { DeformableHeightfield } from '../src/physics/heightfield.ts';
import {
  BodyFlag,
  MAX_BODY_BONDS,
  unpackBodyPaint,
  type Vec3,
} from '../src/physics/types.ts';
import { startOf } from '../src/flight/controller.ts';

describe('District v2 Generator & SweepGridV2 (Milestone 5)', () => {
  const dist = generateDistrictV2(7);

  it('exports expected constants and deterministic city generation for seed 7', () => {
    expect(DISTRICT_V2_HEIGHTFIELD_EXTENT).toBe(112);
    expect(KINEMATIC_PROXY_BODY_ID).toBe(0);
    expect(DISTRICT_V2_EXTENT).toBe(86);

    const dist2 = generateDistrictV2(7);
    expect(dist2.buildings.length).toBe(dist.buildings.length);
    expect(dist2.bodies.length).toBe(dist.bodies.length);
    expect(dist2.bonds.length).toBe(dist.bonds.length);
    expect(dist2.totalGlassPanes).toBe(dist.totalGlassPanes);
    expect(dist2.totalCars).toBe(dist.totalCars);
    expect(dist2.totalLampPosts).toBe(dist.totalLampPosts);
    expect(dist2.district.value).toBe(dist.district.value);
    expect(dist2.parkingLotCenter).toEqual(dist.parkingLotCenter);

    for (let i = 0; i < dist.buildings.length; i++) {
      expect(dist2.buildings[i].spec).toEqual(dist.buildings[i].spec);
      expect(dist2.buildings[i].bodyOffset).toBe(dist.buildings[i].bodyOffset);
      expect(dist2.buildings[i].bondOffset).toBe(dist.buildings[i].bondOffset);
    }
  });

  it('generates 10 mixed steel-frame and rc-concrete buildings (6-20 storeys) within GPU budgets', () => {
    expect(dist.buildings.length).toBe(10);
    expect(dist.district.buildings.length).toBe(10);

    const storeys = dist.buildings.map((b) => b.spec.storeys);
    expect(Math.max(...storeys)).toBe(20);
    expect(Math.min(...storeys)).toBe(6);
    for (const s of storeys) {
      expect(s).toBeGreaterThanOrEqual(6);
      expect(s).toBeLessThanOrEqual(20);
    }

    const steelCount = dist.buildings.filter((b) => b.spec.archetype === 'steel-frame').length;
    const rcCount = dist.buildings.filter((b) => b.spec.archetype === 'rc-concrete').length;
    expect(steelCount).toBeGreaterThanOrEqual(3);
    expect(rcCount).toBeGreaterThanOrEqual(3);
    expect(steelCount + rcCount).toBe(10);

    // Distinct facade tones packed cleanly into BodyFlag paint bits
    const tonesUsed = new Set(dist.buildings.map((b) => b.spec.facadeTone));
    expect(tonesUsed.size).toBeGreaterThanOrEqual(4);
    for (const b of dist.buildings) {
      expect(b.spec.facadeTone).toBeGreaterThanOrEqual(0);
      expect(b.spec.facadeTone).toBeLessThanOrEqual(5);
      const facadePiece = b.data.pieces.find((p) => p.kind === 'facade');
      expect(facadePiece).toBeDefined();
      expect(unpackBodyPaint(facadePiece!.flags)).toBe(b.spec.facadeTone);
    }

    // GPU buffer scale budgets
    expect(dist.bodies.length).toBeGreaterThanOrEqual(8000);
    expect(dist.bodies.length).toBeLessThan(15000);
    expect(dist.bonds.length).toBeGreaterThan(15000);
    expect(dist.bonds.length).toBeLessThan(36000);
    expect(dist.totalGlassPanes).toBeGreaterThanOrEqual(2000);
    expect(dist.totalGlassPanes).toBeLessThan(4500);

    // Cars & bending lamp posts counts
    expect(dist.totalCars).toBeGreaterThanOrEqual(25);
    expect(dist.totalLampPosts).toBeGreaterThanOrEqual(16);
    expect(dist.streetProps.cars.length).toBe(dist.totalCars);
    expect(dist.streetProps.props.length).toBe(dist.totalLampPosts);

    // Compatible District street grid & flight startOf()
    expect(dist.district.streets).toEqual({ xs: [-29, 29], ys: [-29, 29], width: 14 });
    expect(dist.district.extent).toBe(86);
    expect(dist.district.value).toBeGreaterThan(0);
    const start = startOf(dist.district);
    expect(start.x).toBe(-29);
    expect(start.y).toBe(120);
  });

  it('reserves body index 0 for kinematic proxy and has zero out-of-range body/bond indices', () => {
    const proxy = dist.bodies[KINEMATIC_PROXY_BODY_ID];
    expect(proxy.mass).toBe(0);
    expect((proxy.flags ?? 0) & BodyFlag.Kinematic).not.toBe(0);
    expect((proxy.flags ?? 0) & BodyFlag.Parked).not.toBe(0);

    // Buildings begin at bodyOffset = 1 and pack contiguously
    let expectedBodyOff = 1;
    let expectedBondOff = 0;
    let expectedPaneOff = 0;
    for (const b of dist.buildings) {
      expect(b.bodyOffset).toBe(expectedBodyOff);
      expect(b.bondOffset).toBe(expectedBondOff);
      expect(b.paneOffset).toBe(expectedPaneOff);
      expect(b.glass).toBeInstanceOf(HeroGlassSystem);
      expect(b.rebar.totalCount).toBeGreaterThan(0);
      expectedBodyOff += b.bodyCount;
      expectedBondOff += b.bondCount;
      expectedPaneOff += b.paneCount;
    }

    expect(dist.streetPropsBuild.startBodyId).toBe(expectedBodyOff);
    expect(dist.streetPropsBuild.startBondId).toBe(expectedBondOff);

    // Check every bond's body indices and per-body incident bond cap (MAX_BODY_BONDS = 12)
    const incidentCounts = new Uint16Array(dist.bodies.length);
    for (let i = 0; i < dist.bonds.length; i++) {
      const bd = dist.bonds[i];
      expect(bd.bodyA).toBeGreaterThanOrEqual(1);
      expect(bd.bodyA).toBeLessThan(dist.bodies.length);
      expect(bd.bodyB).toBeGreaterThanOrEqual(1);
      expect(bd.bodyB).toBeLessThan(dist.bodies.length);
      expect(bd.bodyA).not.toBe(bd.bodyB);
      incidentCounts[bd.bodyA]++;
      incidentCounts[bd.bodyB]++;
    }
    for (let i = 0; i < incidentCounts.length; i++) {
      expect(incidentCounts[i]).toBeLessThanOrEqual(MAX_BODY_BONDS);
    }

    // All street car & lamp bodies spawn Dynamic + Sleeping (mass > 0, Sleeping bit set, Static bit clear)
    for (let i = dist.streetPropsBuild.startBodyId; i < dist.bodies.length; i++) {
      const sb = dist.bodies[i];
      expect(sb.mass).toBeGreaterThan(0);
      expect((sb.flags ?? 0) & BodyFlag.Sleeping).not.toBe(0);
      expect((sb.flags ?? 0) & BodyFlag.Static).toBe(0);
    }
  });

  it('passes 6-DOF structural stability on every single one of the 10 buildings', () => {
    for (const b of dist.buildings) {
      expect(
        b.sim.standingStable,
        `Building #${b.id} (${b.spec.archetype}, ${b.spec.storeys}F, bays ${b.spec.bays.join('x')}) failed stability (maxUtil=${b.sim.maxInitialUtil.toFixed(3)})`,
      ).toBe(true);
      expect(
        b.sim.maxInitialUtil,
        `Building #${b.id} (${b.spec.archetype}, ${b.spec.storeys}F, bays ${b.spec.bays.join('x')}) initial util too high`,
      ).toBeLessThan(0.7);
      expect(b.sim.auditStandingSupport().floatingStandingPieces).toBe(0);
    }
  });

  it('supports isolated per-building 6-DOF blast damage with zero floating standing pieces', () => {
    const fresh = generateDistrictV2(7);
    const steelBldg = fresh.buildings.find((b) => b.spec.archetype === 'steel-frame')!;
    const rcBldg = fresh.buildings.find((b) => b.spec.archetype === 'rc-concrete')!;

    for (const target of [steelBldg, rcBldg]) {
      const blastPos: Vec3 = [target.hi[0] - 0.5, target.hi[1] - 0.5, 4.5];
      const res = target.sim.applyBlast(blastPos, 5.5, 22);
      expect(res.removedCount).toBeGreaterThan(0);
      expect(res.dynamicPatches.length).toBeGreaterThan(0);
      expect(target.sim.auditStandingSupport().floatingStandingPieces).toBe(0);

      // Reset cleanly restores full standing stability
      target.sim.reset();
      expect(target.sim.standingStable).toBe(true);
    }
  });

  it('SweepGridV2 hits standing walls, intact glass panes, parked cars, flat ground, 3D craters, and compacted mounds', () => {
    const grid = dist.sweepGrid;
    const radius = 0.75;

    // 1. Standing building facade/wall hit
    const b0 = dist.buildings[0];
    const wallY = b0.lo[1];
    const wallHit = grid.sweep(
      [b0.spec.center[0], wallY - 6, 3.6 - 0.3],
      [b0.spec.center[0], wallY + 4, 3.6 - 0.3],
      radius,
    );
    expect(wallHit).not.toBeNull();
    expect(wallHit!.building).toBe(b0.id);
    expect(wallHit!.kind).toBe('piece');
    expect(wallHit!.distance).toBeGreaterThan(0);

    // 2. Intact glass pane hit
    const pane = b0.glass.panes[0];
    const fromGlass: Vec3 = [
      pane.pos[0] + pane.normal[0] * 3.0,
      pane.pos[1] + pane.normal[1] * 3.0,
      pane.pos[2],
    ];
    const toGlass: Vec3 = [
      pane.pos[0] - pane.normal[0] * 1.5,
      pane.pos[1] - pane.normal[1] * 1.5,
      pane.pos[2],
    ];
    const paneHit = grid.sweep(fromGlass, toGlass, 0.2);
    expect(paneHit).not.toBeNull();
    expect(paneHit!.kind).toBe('pane');
    expect(paneHit!.material).toBe('glass');
    expect(paneHit!.building).toBe(b0.id);

    // 3. Parked car hit
    const car = dist.streetProps.cars[0];
    const carHit = grid.sweep(
      [car.center[0], car.center[1], 5.0],
      [car.center[0], car.center[1], 0.1],
      0.4,
    );
    expect(carHit).not.toBeNull();
    expect(carHit!.kind).toBe('piece');
    expect(carHit!.building).toBe(-1);
    expect(carHit!.material).toBe('vehicle');

    // 4. Flat street ground hit (on open intersection [-29, -29])
    const hf = new DeformableHeightfield({
      width: 256,
      height: 256,
      extent: DISTRICT_V2_HEIGHTFIELD_EXTENT,
    });
    const flatHit = grid.sweep([-29, -29, 5.0], [-29, -29, -2.0], radius, hf);
    expect(flatHit).not.toBeNull();
    expect(flatHit!.kind).toBe('ground');
    expect(flatHit!.material).toBe('ground');
    expect(flatHit!.building).toBe(-1);
    expect(flatHit!.point[2]).toBeCloseTo(radius, 2);
    expect(flatHit!.normal[2]).toBeCloseTo(1, 3);

    // 5. Carved 3D crater hit (z < 0!)
    hf.carveCrater(-29, -29, 6.0, 2.8, { slabCount: 0, seed: 42 });
    const craterDepth = hf.sampleHeight(-29, -29);
    expect(craterDepth).toBeLessThan(-2.0);
    const craterHit = grid.sweep([-29, -29, 4.0], [-29, -29, -6.0], radius, hf);
    expect(craterHit).not.toBeNull();
    expect(craterHit!.kind).toBe('ground');
    expect(craterHit!.point[2]).toBeCloseTo(craterDepth + radius, 2);
    expect(craterHit!.point[2]).toBeLessThan(0);

    // 6. Raised compacted rubble mound hit (z > 0, both vertical landing & horizontal climb!)
    hf.raiseMound(29, 29, 5.5, 2.2);
    const moundPeak = hf.sampleHeight(29, 29);
    expect(moundPeak).toBeGreaterThan(2.0);

    const moundVertHit = grid.sweep([29, 29, 6.0], [29, 29, 0.0], radius, hf);
    expect(moundVertHit).not.toBeNull();
    expect(moundVertHit!.kind).toBe('ground');
    expect(moundVertHit!.point[2]).toBeCloseTo(moundPeak + radius, 2);
    expect(moundVertHit!.point[2]).toBeGreaterThan(2.5);

    const moundHorizHit = grid.sweep([22, 29, 1.0], [29, 29, 1.0], radius, hf);
    expect(moundHorizHit).not.toBeNull();
    expect(moundHorizHit!.kind).toBe('ground');
    expect(moundHorizHit!.normal[0]).toBeLessThan(-0.05); // sloped outward toward -X
    expect(moundHorizHit!.normal[2]).toBeGreaterThan(0.5);

    // 7. Removal & addDynamicBox behavior on a standalone grid
    const smallGrid = new SweepGridV2(64, 32, 4.0);
    const boxId = smallGrid.addDynamicBox([10, 10, 0], [12, 12, 4], {
      kind: 'piece',
      building: 2,
      material: 'concrete',
      id: 77,
    });
    const hitBefore = smallGrid.sweep([6, 11, 2], [15, 11, 2], 0.5);
    expect(hitBefore).not.toBeNull();
    expect(hitBefore!.id).toBe(77);
    expect(hitBefore!.building).toBe(2);

    smallGrid.remove(boxId);
    const hitAfter = smallGrid.sweep([6, 11, 2], [15, 11, 2], 0.5);
    expect(hitAfter).toBeNull();
  });
});
