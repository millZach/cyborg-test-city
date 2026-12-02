import { describe, expect, it } from 'vitest';
import {
  DISTRICT_V2_CORE_EXTENT,
  DISTRICT_V2_EXTENT,
  DISTRICT_V2_HEIGHTFIELD_EXTENT,
  DISTRICT_V2_HEIGHTFIELD_RES,
  DISTRICT_V2_MAX_BODIES,
  DISTRICT_V2_MAX_BONDS,
  DISTRICT_V2_OPTIONS,
  KINEMATIC_PROXY_BODY_ID,
  SweepGridV2,
  generateDistrictV2,
} from '../src/destruction/district-v2.ts';
import { heightMapProblems } from '../src/destruction/massed-building.ts';
import { GROUND_BREAK } from '../src/destruction/ground-break.ts';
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
    expect(DISTRICT_V2_EXTENT).toBe(144);
    expect(DISTRICT_V2_CORE_EXTENT).toBe(86);
    expect(DISTRICT_V2_HEIGHTFIELD_EXTENT).toBe(170);
    expect(DISTRICT_V2_HEIGHTFIELD_RES).toBe(384);
    // heightfield cells no coarser than the 3x3 core's 224 m / 255 (0.878 m) by more than 2%
    expect((2 * DISTRICT_V2_HEIGHTFIELD_EXTENT) / (DISTRICT_V2_HEIGHTFIELD_RES - 1)).toBeLessThan((224 / 255) * 1.02);
    expect(DISTRICT_V2_HEIGHTFIELD_EXTENT).toBeGreaterThan(DISTRICT_V2_EXTENT + 20);
    expect(KINEMATIC_PROXY_BODY_ID).toBe(0);

    const dist2 = generateDistrictV2(7);
    expect(dist2.buildings.length).toBe(dist.buildings.length);
    expect(dist2.bodies.length).toBe(dist.bodies.length);
    expect(dist2.bonds.length).toBe(dist.bonds.length);
    expect(dist2.totalGlassPanes).toBe(dist.totalGlassPanes);
    expect(dist2.totalCars).toBe(dist.totalCars);
    expect(dist2.totalLampPosts).toBe(dist.totalLampPosts);
    expect(dist2.district.value).toBe(dist.district.value);
    expect(dist2.parkingLotCenter).toEqual(dist.parkingLotCenter);
    expect(dist2.parkingLots).toEqual(dist.parkingLots);

    for (let i = 0; i < dist.buildings.length; i++) {
      expect(dist2.buildings[i].spec).toEqual(dist.buildings[i].spec);
      expect(dist2.buildings[i].bodyOffset).toBe(dist.buildings[i].bodyOffset);
      expect(dist2.buildings[i].bondOffset).toBe(dist.buildings[i].bondOffset);
    }
    for (let c = 0; c < dist.streetPropsBuild.cars.length; c++) {
      expect(dist2.streetPropsBuild.cars[c].center).toEqual(dist.streetPropsBuild.cars[c].center);
    }
  });

  it('keeps the 3x3 core exactly as the original district had it for seed 7 (as boxes)', () => {
    // Measured from the 3x3 generator at e0e797f: number, centre, storeys, bays, bodies.
    // The lots are unchanged: built as boxes they are today's buildings, piece for piece.
    const dist = generateDistrictV2(7, { ...DISTRICT_V2_OPTIONS, massing: 'box' });
    const core: [string, number, number, number, [number, number], number][] = [
      ['16', -58, -58, 15, [3, 3], 1379],
      ['29', -10.5, -58, 8, [2, 3], 509],
      ['21', 10.5, -58, 11, [2, 3], 695],
      ['17', 58, -58, 17, [3, 3], 1561],
      ['39', -58, 0, 10, [2, 2], 482],
      ['33', 0, 0, 20, [3, 3], 1834],
      ['24', -58, 58, 13, [2, 3], 949],
      ['37', 0, 47.5, 6, [2, 2], 294],
      ['13', 0, 68.5, 9, [2, 2], 435],
      ['38', 58, 58, 12, [2, 3], 877],
    ];
    expect(dist.coreBuildingCount).toBe(10);
    core.forEach(([number, x, y, storeys, bays, bodies], k) => {
      const b = dist.buildings[k];
      expect(b.spec.number).toBe(number);
      expect(b.spec.center).toEqual([x, y]);
      expect(b.spec.storeys).toBe(storeys);
      expect(b.spec.bays).toEqual(bays);
      expect(b.bodyCount).toBe(bodies);
    });
    expect(dist.parkingLotCenter).toEqual([58, 0]);
    expect(dist.parkingLots[0]).toEqual(dist.parkingLotCenter);
    // the core's 34 cars and 20 lamps come first, where they were
    const cars = dist.streetPropsBuild.cars;
    expect(cars.slice(0, 34).filter((c) => Math.max(Math.abs(c.center[0]), Math.abs(c.center[1])) > 80).length).toBe(0);
    expect(cars[14].center[0]).toBeCloseTo(-29 - 5.5, 6);
    expect(cars[14].center[1]).toBe(52);
    expect(dist.streetPropsBuild.props[0].basePos).toEqual([-37, -37, 0]);
    expect(dist.streetPropsBuild.props[19].basePos).toEqual([21, -58, 0]);
    // the start is where it was: the north end of the core's west street, looking south
    const start = startOf(dist.district);
    expect(start.x).toBe(-29);
    expect(start.y).toBe(120);
    expect(start.yaw).toBeCloseTo(-Math.PI / 2, 9);
  });

  it('builds the Downtown shapes on the same lots, numbers and heights, inside the measured body budget', () => {
    const boxes = generateDistrictV2(7, { ...DISTRICT_V2_OPTIONS, massing: 'box' });
    // The budget is measured on the GPU (tools/worst-case.mjs heavy, shapes-polish.result.md): the
    // in-turn heavy session on this city grew it by up to 7,700 bodies at its peak (two runs) and held 60 fps.
    // What stands must leave that growth, and the ground breaks' headroom, under the cap.
    expect(dist.bodies.length + 7_700 + GROUND_BREAK.headroom).toBeLessThan(DISTRICT_V2_MAX_BODIES);
    let podium = 0, setback = 0, lu = 0, plant = 0;
    dist.buildings.forEach((b, k) => {
      const box = boxes.buildings[k];
      expect(b.spec.number).toBe(box.spec.number);
      const h = b.spec.heights!;
      expect(h).toBeDefined();
      expect(heightMapProblems(b.spec.bays[0], b.spec.bays[1], h)).toEqual([]);
      expect(b.spec.storeys).toBe(Math.max(...h));
      if (k < dist.coreBuildingCount) expect(b.spec.storeys).toBe(box.spec.storeys);
      else if (h.includes(0)) expect(b.spec.storeys).toBe(Math.min(box.spec.storeys, DISTRICT_V2_OPTIONS.trims.outerMaxStoreys));
      else expect(b.spec.storeys).toBe(box.spec.storeys); // an outer full block kept as today's box
      // every building stands as built: nothing overloaded, nothing loose, nothing floating
      expect(b.sim.standingStable).toBe(true);
      const levels = new Set(h.filter((v) => v > 0)).size;
      if (h.includes(0)) lu++;
      else if (levels >= 2 && k < dist.coreBuildingCount) podium++;
      if (levels >= 3) setback++;
      if (b.spec.plant?.length) plant++;
      // a storey only stands on a bay with storeys under it: a height map has no overhangs by construction
      // (nothing above 20 storeys, plant included: none on a 20-storey roof)
      if (b.spec.storeys >= 20) expect(b.spec.plant ?? []).toEqual([]);
    });
    expect(podium).toBe(10);
    expect(setback).toBe(4);
    expect(lu).toBeGreaterThanOrEqual(12);
    expect(plant).toBeGreaterThanOrEqual(15);
  });

  it('grows to a 5x5 city of breakable mid-rises (6-20 storeys) within GPU budgets', () => {
    expect(dist.district.streets).toEqual({ xs: [-87, -29, 29, 87], ys: [-87, -29, 29, 87], width: 14 });
    expect(dist.district.extent).toBe(144);
    expect(dist.district.value).toBeGreaterThan(0);
    expect(dist.buildings.length).toBe(29);
    expect(dist.district.buildings.length).toBe(29);
    expect(dist.parkingLots.length).toBe(3);

    const storeys = dist.buildings.map((b) => b.spec.storeys);
    expect(Math.max(...storeys)).toBe(20);
    expect(Math.min(...storeys)).toBe(6);
    for (const s of storeys) {
      expect(s).toBeGreaterThanOrEqual(6);
      expect(s).toBeLessThanOrEqual(20);
    }
    for (const b of dist.buildings.slice(dist.coreBuildingCount)) {
      expect(b.spec.storeys).toBeLessThanOrEqual(14);
      expect(Math.max(Math.abs(b.spec.center[0]), Math.abs(b.spec.center[1]))).toBeGreaterThan(100);
      // every outer building is as breakable as the core's: standing pieces that fail by the same rules
      expect(b.bondCount).toBeGreaterThan(b.bodyCount);
      expect(b.data.pieces.every((p) => p.dynamicMass > 0)).toBe(true);
      expect(b.paneCount).toBeGreaterThan(0);
    }
    const numbers = dist.buildings.map((b) => b.spec.number);
    expect(new Set(numbers).size).toBe(numbers.length);

    const steelCount = dist.buildings.filter((b) => b.spec.archetype === 'steel-frame').length;
    const rcCount = dist.buildings.filter((b) => b.spec.archetype === 'rc-concrete').length;
    expect(steelCount).toBeGreaterThanOrEqual(10);
    expect(rcCount).toBeGreaterThanOrEqual(10);
    expect(steelCount + rcCount).toBe(29);

    // Distinct facade tones packed cleanly into BodyFlag paint bits
    const tonesUsed = new Set(dist.buildings.map((b) => b.spec.facadeTone));
    expect(tonesUsed.size).toBeGreaterThanOrEqual(5);
    for (const b of dist.buildings) {
      expect(b.spec.facadeTone).toBeGreaterThanOrEqual(0);
      expect(b.spec.facadeTone).toBeLessThanOrEqual(5);
      const facadePiece = b.data.pieces.find((p) => p.kind === 'facade');
      expect(facadePiece).toBeDefined();
      expect(unpackBodyPaint(facadePiece!.flags)).toBe(b.spec.facadeTone);
    }

    // GPU buffer scale budgets: what stands, and the headroom left for destruction
    expect(dist.bodies.length).toBeGreaterThanOrEqual(20000);
    expect(dist.bodies.length).toBeLessThan(27000);
    expect(DISTRICT_V2_MAX_BODIES - dist.bodies.length).toBeGreaterThan(14000);
    // (bonds are only made at start-up and reset, so their headroom is not spent by a collapse)
    expect(dist.bonds.length).toBeGreaterThan(38000);
    expect(dist.bonds.length).toBeLessThan(60000);
    expect(DISTRICT_V2_MAX_BONDS - dist.bonds.length).toBeGreaterThan(6000);
    expect(dist.totalGlassPanes).toBeGreaterThanOrEqual(5500);
    expect(dist.totalGlassPanes).toBeLessThan(9000);

    // Cars & bending lamp posts counts
    expect(dist.totalCars).toBeGreaterThanOrEqual(100);
    expect(dist.totalLampPosts).toBe(68);
    expect(dist.streetProps.cars.length).toBe(dist.totalCars);
    expect(dist.streetProps.props.length).toBe(dist.totalLampPosts);
  });

  it('puts every building on its block, every car on asphalt clear of buildings and crossings, every lamp on a walk', () => {
    const { xs, ys, width } = dist.district.streets;
    const kerb = width / 2;
    const nearest = (v: number, lines: number[]) => Math.min(...lines.map((l) => Math.abs(v - l)));
    const boxes = dist.buildings.map((b) => ({ lo: b.lo, hi: b.hi }));
    for (const b of dist.buildings) {
      // the footprint stays off every street and its walk
      for (const l of xs) expect(b.hi[0] < l - kerb - 2 || b.lo[0] > l + kerb + 2).toBe(true);
      for (const l of ys) expect(b.hi[1] < l - kerb - 2 || b.lo[1] > l + kerb + 2).toBe(true);
      expect(Math.max(Math.abs(b.lo[0]), Math.abs(b.hi[0]), Math.abs(b.lo[1]), Math.abs(b.hi[1]))).toBeLessThan(dist.district.extent);
    }
    const inLot = (x: number, y: number) => dist.parkingLots.some(([lx, ly]) => Math.abs(x - lx) < 22 && Math.abs(y - ly) < 22);
    for (const car of dist.streetPropsBuild.cars) {
      const [x, y] = car.center;
      const dx = nearest(x, xs);
      const dy = nearest(y, ys);
      const onStreet = dx < kerb - 0.8 || dy < kerb - 0.8;
      expect(onStreet || inLot(x, y), 'car at ' + x.toFixed(1) + ',' + y.toFixed(1)).toBe(true);
      if (onStreet) expect(dx < kerb && dy < kerb, 'car in a crossing at ' + x.toFixed(1) + ',' + y.toFixed(1)).toBe(false);
      for (const bx of boxes) {
        expect(x > bx.lo[0] - 1 && x < bx.hi[0] + 1 && y > bx.lo[1] - 1 && y < bx.hi[1] + 1).toBe(false);
      }
      expect(Math.abs(x) < dist.district.extent && Math.abs(y) < dist.district.extent).toBe(true);
    }
    // no two cars overlap (4.4 m long, 1.85 m wide)
    const cars = dist.streetPropsBuild.cars;
    for (let a = 0; a < cars.length; a++) {
      for (let b = a + 1; b < cars.length; b++) {
        const d = Math.hypot(cars[a].center[0] - cars[b].center[0], cars[a].center[1] - cars[b].center[1]);
        expect(d, 'cars ' + a + ' and ' + b).toBeGreaterThan(2.2);
      }
    }
    for (const lamp of dist.streetPropsBuild.props) {
      const [x, y] = lamp.basePos;
      expect(Math.min(nearest(x, xs), nearest(y, ys))).toBeGreaterThan(kerb);
      expect(Math.min(nearest(x, xs), nearest(y, ys))).toBeLessThan(kerb + 4.5);
    }
    // the start is open street: no car within 6 m, no building within 3 m
    const s = startOf(dist.district);
    for (const car of cars) expect(Math.hypot(car.center[0] - s.x, car.center[1] - s.y)).toBeGreaterThan(6);
    for (const b of boxes) expect(s.x > b.lo[0] - 3 && s.x < b.hi[0] + 3 && s.y > b.lo[1] - 3 && s.y < b.hi[1] + 3).toBe(false);
  });

  it('gives each seed its own outer ring around its core', () => {
    const other = generateDistrictV2(42);
    expect(other.buildings.length).toBe(29);
    const ring = (d: typeof dist) => d.buildings.slice(d.coreBuildingCount).map((b) => b.spec.center.join(',') + ':' + b.spec.storeys).join('|');
    expect(ring(other)).not.toBe(ring(dist));
    expect(generateDistrictV2(42).buildings.map((b) => b.spec)).toEqual(other.buildings.map((b) => b.spec));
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

  it('passes 6-DOF structural stability on every one of the 29 buildings', () => {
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
