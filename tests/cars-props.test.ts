import { describe, expect, it } from 'vitest';
import {
  CAR_GLASS_PAINT_ID,
  CAR_PAINT_COUNT,
  CAR_WHEEL_PAINT_ID,
  StreetPropsManager,
  buildStreetCarsAndProps,
} from '../src/destruction/cars-props.ts';
import { generateDistrictV2 } from '../src/destruction/district-v2.ts';
import { packBody, packBond, u32ToF32Bits, WGSL_SOURCES } from '../src/physics/gpu/avbd-solver.ts';
import { hasTyreProfile, TYRE_CONTACT_VERTICES } from '../src/physics/tyre-profile.ts';
import { buildVehicleMeshes, VehicleSurface } from '../src/render/vehicle-meshes.ts';
import {
  BODY_STRIDE_FLOATS,
  BOND_STRIDE_FLOATS,
  BodyFlag,
  BondFlag,
  DebrisKind,
  FluidPuffKind,
  MAX_BODY_BONDS,
  unpackBodyHeat,
  unpackBodyPaint,
  type BodySpawn,
  type Quat,
  type Vec3,
} from '../src/physics/types.ts';

const BOND_OFF_FLAGS = 2;
const BOND_OFF_PLASTIC_ANGLE = 26;

function computeWorldAabb(body: BodySpawn): {
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  minZ: number;
  maxZ: number;
} {
  const [px, py, pz] = body.pos;
  const [hx, hy, hz] = body.halfExtents;
  const [qx, qy, qz, qw]: Quat = body.quat ?? [0, 0, 0, 1];

  const xx = qx * qx;
  const yy = qy * qy;
  const zz = qz * qz;
  const xy = qx * qy;
  const xz = qx * qz;
  const yz = qy * qz;
  const wx = qw * qx;
  const wy = qw * qy;
  const wz = qw * qz;

  const r00 = 1 - 2 * (yy + zz);
  const r01 = 2 * (xy - wz);
  const r02 = 2 * (xz + wy);
  const r10 = 2 * (xy + wz);
  const r11 = 1 - 2 * (xx + zz);
  const r12 = 2 * (yz - wx);
  const r20 = 2 * (xz - wy);
  const r21 = 2 * (yz + wx);
  const r22 = 1 - 2 * (xx + yy);

  const ex = Math.abs(r00) * hx + Math.abs(r01) * hy + Math.abs(r02) * hz;
  const ey = Math.abs(r10) * hx + Math.abs(r11) * hy + Math.abs(r12) * hz;
  const ez = Math.abs(r20) * hx + Math.abs(r21) * hy + Math.abs(r22) * hz;

  return {
    minX: px - ex,
    maxX: px + ex,
    minY: py - ey,
    maxY: py + ey,
    minZ: pz - ez,
    maxZ: pz + ez,
  };
}

describe('Milestone 4: Multi-Part GPU-Bonded Cars & Plastically Bending Lamp Posts', () => {
  it('builds 10 multi-part cars (100 bodies, 110 bonds) + 8 ductile lamp posts (32 bodies, 24 bonds) with valid support & zero bad bonds', () => {
    const startBodyId = 1500;
    const startBondId = 3200;
    const build = buildStreetCarsAndProps({
      startBodyId,
      startBondId,
      seed: 4040,
      buildingHalfExtent: 10.0,
    });

    expect(CAR_WHEEL_PAINT_ID).toBe(15);
    expect(CAR_GLASS_PAINT_ID).toBe(14);
    expect(CAR_PAINT_COUNT).toBe(6);

    expect(build.cars).toHaveLength(10);
    expect(build.props).toHaveLength(8);
    expect(build.bodies).toHaveLength(10 * 10 + 8 * 4);
    expect(build.bonds).toHaveLength(10 * 11 + 8 * 3);

    // Every body spawns dynamic + sleeping (never Static) so solver.staticCount stays clean for M2/M3
    for (let i = 0; i < build.bodies.length; i++) {
      const b = build.bodies[i];
      expect(b.mass).toBeGreaterThan(0);
      const flags = b.flags ?? 0;
      expect((flags & BodyFlag.Static) === 0).toBe(true);
      expect((flags & BodyFlag.Sleeping) !== 0).toBe(true);
      expect(Math.hypot(b.pos[0], b.pos[1])).toBeLessThan(26);
      expect(b.pos[2]).toBeGreaterThanOrEqual(0);
    }

    // Verify 10 parts per car, paint packing, and wheel paint IDs
    for (const car of build.cars) {
      expect(car.bodyIds).toHaveLength(10);
      expect(car.panelBodyIds).toHaveLength(4);
      expect(car.wheelBodyIds).toHaveLength(4);
      expect(car.bondIds).toHaveLength(11);
      expect(car.paintId).toBeGreaterThanOrEqual(0);
      expect(car.paintId).toBeLessThan(CAR_PAINT_COUNT);

      const chassisSpawn = build.bodies[car.chassisBodyId - startBodyId];
      expect((chassisSpawn.flags! & BodyFlag.Car) !== 0).toBe(true);
      expect(unpackBodyPaint(chassisSpawn.flags!)).toBe(car.paintId);

      for (const wId of car.wheelBodyIds) {
        const wSpawn = build.bodies[wId - startBodyId];
        expect(unpackBodyPaint(wSpawn.flags!)).toBe(CAR_WHEEL_PAINT_ID);
      }
    }

    // Verify 4 segments & 3 ductile steel bonds per lamp post
    for (const prop of build.props) {
      expect(prop.kind).toBe('lamp-post');
      expect(prop.bodyIds).toHaveLength(4);
      expect(prop.bondIds).toHaveLength(3);
      for (const bodyId of prop.bodyIds) {
        const spawn = build.bodies[bodyId - startBodyId];
        expect((spawn.flags! & BodyFlag.Prop) !== 0).toBe(true);
        expect((spawn.flags! & BodyFlag.Steel) !== 0).toBe(true);
      }
      for (const bondId of prop.bondIds) {
        const bond = build.bonds[bondId - startBondId];
        expect(bond.ductile).toBe(true);
        expect(bond.yieldRatio).toBeCloseTo(0.42, 3);
        expect(bond.maxPlasticAngle).toBeCloseTo(0.65, 3);
      }
    }

    // Verify 0 self-bonds, 0 duplicate bonds, all indices in bounds, and incident count <= MAX_BODY_BONDS
    const seenPairs = new Set<string>();
    const incidentCounts = new Map<number, number>();
    const maxBodyId = startBodyId + build.bodies.length;

    for (const bond of build.bonds) {
      expect(bond.bodyA).toBeGreaterThanOrEqual(startBodyId);
      expect(bond.bodyA).toBeLessThan(maxBodyId);
      expect(bond.bodyB).toBeGreaterThanOrEqual(startBodyId);
      expect(bond.bodyB).toBeLessThan(maxBodyId);
      expect(bond.bodyA).not.toBe(bond.bodyB);

      const lo = Math.min(bond.bodyA, bond.bodyB);
      const hi = Math.max(bond.bodyA, bond.bodyB);
      const key = `${lo}:${hi}`;
      expect(seenPairs.has(key)).toBe(false);
      seenPairs.add(key);

      incidentCounts.set(bond.bodyA, (incidentCounts.get(bond.bodyA) ?? 0) + 1);
      incidentCounts.set(bond.bodyB, (incidentCounts.get(bond.bodyB) ?? 0) + 1);
    }

    for (const count of incidentCounts.values()) {
      expect(count).toBeLessThanOrEqual(MAX_BODY_BONDS);
    }

    // Verify sleep.wgsl exact support invariant for EVERY car part & lamp-post segment
    // so none spuriously wake on frame 1 or trigger floatingSleeping.
    const aabbs = build.bodies.map((b) => computeWorldAabb(b));
    for (let i = 0; i < build.bodies.length; i++) {
      const bi = build.bodies[i];
      const ai = aabbs[i];
      const onGround = ai.minZ <= 0.08;
      if (onGround) continue;

      let hasBodySupport = false;
      for (let j = 0; j < build.bodies.length; j++) {
        if (i === j) continue;
        const bj = build.bodies[j];
        const aj = aabbs[j];
        const horizOverlap =
          aj.maxX >= ai.minX - 0.08 &&
          aj.minX <= ai.maxX + 0.08 &&
          aj.maxY >= ai.minY - 0.08 &&
          aj.minY <= ai.maxY + 0.08;
        const belowAndTouching =
          bj.pos[2] < bi.pos[2] - 0.01 &&
          aj.maxZ >= ai.minZ - 0.18 &&
          aj.minZ <= ai.maxZ;
        if (horizOverlap && belowAndTouching) {
          hasBodySupport = true;
          break;
        }
      }
      expect(hasBodySupport).toBe(true);
    }
  });

  it('heats a car via thermal eye beam and triggers explosion after ~0.3 s', () => {
    const build = buildStreetCarsAndProps({ startBodyId: 0, startBondId: 0, seed: 42 });
    const mgr = new StreetPropsManager(build, 42);

    // Heating for 0.15 s (~halfway) should NOT detonate yet
    let ignited = false;
    for (let k = 0; k < 9; k++) {
      ignited = mgr.heatCar(2, 1 / 60) || ignited;
      const stepRes = mgr.step(1 / 60);
      expect(stepRes.detonatedCarIds).toHaveLength(0);
    }
    expect(ignited).toBe(false);
    expect(mgr.cars[2].heat).toBeGreaterThan(0.4);
    expect(mgr.cars[2].heat).toBeLessThan(0.7);
    expect(mgr.cars[2].exploded).toBe(false);

    // Continue heating for another ~0.2 s (total ~0.35 s) -> ignites and detonates!
    let detonatedAtSec = -1;
    let totalTime = 9 / 60;
    for (let k = 0; k < 18; k++) {
      if (!mgr.cars[2].exploded) {
        ignited = mgr.heatCar(2, 1 / 60) || ignited;
      }
      const stepRes = mgr.step(1 / 60);
      totalTime += 1 / 60;
      if (stepRes.detonatedCarIds.includes(2)) {
        detonatedAtSec = totalTime;
        break;
      }
    }

    expect(ignited).toBe(true);
    expect(mgr.cars[2].exploded).toBe(true);
    expect(detonatedAtSec).toBeGreaterThanOrEqual(0.28);
    expect(detonatedAtSec).toBeLessThanOrEqual(0.42);
  });

  it('detonates car 0 with full explosion payload, burnt flags and detached panels/wheels, and sets off no neighbour parked 5 m away', () => {
    const build = buildStreetCarsAndProps({ startBodyId: 100, startBondId: 200, seed: 101 });
    const mgr = new StreetPropsManager(build, 101);

    mgr.igniteCar(0, 0.05);

    // Step 0.06 s -> Car 0 detonates!
    const det = mgr.step(0.06);
    expect(det.detonatedCarIds).toEqual([0]);
    expect(mgr.cars[0].exploded).toBe(true);
    expect(mgr.cars[0].burnRemaining).toBeCloseTo(7.0, 2);

    // Blows off panels & wheels (>= 6 bonds broken)
    expect(det.brokenBondIds.length).toBeGreaterThanOrEqual(6);
    expect(det.dynamicPatches.length).toBe(10);
    expect(det.burntBodyIds).toHaveLength(10);

    // All 10 parts marked BodyFlag.Burnt
    for (const p of det.dynamicPatches) {
      expect(((p.flags ?? 0) & BodyFlag.Burnt) !== 0).toBe(true);
      expect(((p.flags ?? 0) & BodyFlag.Car) !== 0).toBe(true);
    }

    // Emits fireball/soot FluidEmitter, Fire + Soot FluidPuffSpawn, Spark + GlassShard + MoltenSlag debris, ExplosionLightState & carBlast
    expect(det.fluidEmitters.length).toBeGreaterThanOrEqual(1);
    expect(det.fluidEmitters[0].fire).toBeGreaterThanOrEqual(0.9);
    expect(det.fluidEmitters[0].soot).toBeGreaterThanOrEqual(0.8);
    expect(det.fluidEmitters[0].radialSpeed).toBeGreaterThanOrEqual(15);

    const firePuffs = det.fluidPuffs.filter((p) => p.kind === FluidPuffKind.Fire);
    const sootPuffs = det.fluidPuffs.filter((p) => p.kind === FluidPuffKind.Soot);
    expect(firePuffs.length).toBeGreaterThanOrEqual(10);
    expect(sootPuffs.length).toBeGreaterThanOrEqual(10);

    const sparks = det.debris.filter((d) => d.kind === DebrisKind.Spark);
    const shards = det.debris.filter((d) => d.kind === DebrisKind.GlassShard);
    const slag = det.debris.filter((d) => d.kind === DebrisKind.MoltenSlag);
    expect(sparks.length).toBeGreaterThanOrEqual(10);
    expect(shards.length).toBeGreaterThanOrEqual(10);
    expect(slag.length).toBeGreaterThanOrEqual(5);

    expect(det.lights).toHaveLength(1);
    expect(det.lights[0].intensity).toBeGreaterThan(100);
    expect(det.carBlasts).toHaveLength(1);
    expect(det.carBlasts[0].radius).toBeCloseTo(5.5, 2);
    expect(det.carBlasts[0].strength).toBeCloseTo(16, 2);

    // Car 1, parked 5.0 m along the street, has its tank 5 m from car 0's: no fuse (CAR_RULES.chainReach)
    expect(mgr.cars[1].fuseTimer).toBeLessThan(0);

    // The wreck burns on; six seconds later it is still the only car that has gone up
    let wreckFirePuffs = 0;
    let wreckSootPuffs = 0;
    const later: number[] = [];
    for (let f = 0; f < 360; f++) {
      const s = mgr.step(1 / 60);
      later.push(...s.detonatedCarIds);
      wreckFirePuffs += s.fluidPuffs.filter((p) => p.kind === FluidPuffKind.Fire).length;
      wreckSootPuffs += s.fluidPuffs.filter((p) => p.kind === FluidPuffKind.Soot).length;
    }
    expect(later).toEqual([]);
    expect(wreckFirePuffs).toBeGreaterThan(0);
    expect(wreckSootPuffs).toBeGreaterThan(0);
    const stats = mgr.getStats();
    expect(stats.carsExploded).toBe(1);
    expect(stats.carsChainExploded).toBe(0);
  });

  it('sets off a neighbour whose tank is right beside the exploding one, seconds later, as a chain', () => {
    const mgr = new StreetPropsManager(buildStreetCarsAndProps({ seed: 101 }), 101);
    // car 1 thrown up against car 0, turned end to end so the two tanks are 1.8 m apart
    const t0 = mgr.tankPosition(0);
    mgr.cars[1].center = [t0[0] + 1.8 - 0.95, t0[1], mgr.cars[0].center[2]];
    Reflect.get(mgr, 'carQuat').set([0, 0, 1, 0], 4); // car 1 faces the other way
    const t1 = mgr.tankPosition(1);
    expect(Math.hypot(t1[0] - t0[0], t1[1] - t0[1], t1[2] - t0[2])).toBeCloseTo(1.8, 1);

    mgr.igniteCar(0, 0);
    mgr.step(1 / 60);
    expect(mgr.cars[1].chained).toBe(true);
    expect(mgr.cars[1].fuseTimer).toBeGreaterThanOrEqual(2.5);
    expect(mgr.cars[1].fuseTimer).toBeLessThanOrEqual(4.5);
    let at = -1;
    for (let f = 1; f <= 300 && at < 0; f++) if (mgr.step(1 / 60).detonatedCarIds.includes(1)) at = f / 60;
    expect(at).toBeGreaterThanOrEqual(2.5);
    expect(at).toBeLessThanOrEqual(4.6);
    expect(mgr.getStats().carsChainExploded).toBe(1);
  });

  it('keeps the welded frame moving together and cools the scorched metal after its fuel ignites', () => {
    const manager = new StreetPropsManager(buildStreetCarsAndProps({ seed: 101 }), 101);
    const car = manager.cars[0];
    manager.igniteCar(car.id, 0);
    const detonation = manager.step(1 / 60);
    const chassis = detonation.dynamicPatches.find((patch) => patch.index === car.chassisBodyId)!;
    const cabin = detonation.dynamicPatches.find((patch) => patch.index === car.cabinBodyId)!;

    expect(cabin.angVel).toEqual(chassis.angVel);
    expect(chassis.vel![2]).toBeLessThan(3.5);
    expect(unpackBodyHeat(chassis.flags!)).toBeLessThan(0.5);
    expect(manager.step(0.25).heatUpdates.find((update) => update.index === chassis.index)!.heat)
      .toBeLessThan(unpackBodyHeat(chassis.flags!));

    const secondary = manager.applyBlastToCarsAndProps(detonation.carBlasts[0].center, 7.5, 14, undefined, undefined, car.id);
    expect(secondary.dynamicPatches.every((patch) => !car.bodyIds.includes(patch.index))).toBe(true);
  });

  it('moves seed 7 car 26 as one welded assembly on the first blast frame', () => {
    const district = generateDistrictV2(7);
    const car = district.streetProps.cars[26];
    const blast = district.streetProps.applyBlastToCarsAndProps([23.5, -52, 1.12], 4.5, 18);
    const patches = new Map(blast.dynamicPatches.map((patch) => [patch.index, patch]));
    const chassis = patches.get(car.chassisBodyId)!;
    const d = district.bodies[car.chassisBodyId].pos;
    const [wx, wy, wz] = chassis.angVel!;

    for (const id of [car.cabinBodyId, ...car.wheelBodyIds]) {
      const patch = patches.get(id)!;
      const p = district.bodies[id].pos;
      const [x, y, z] = [p[0] - d[0], p[1] - d[1], p[2] - d[2]];
      const [rx, ry, rz] = [wy * z - wz * y, wz * x - wx * z, wx * y - wy * x];
      expect(patch.angVel).toEqual(chassis.angVel);
      expect(patch.vel![0] - chassis.vel![0]).toBeCloseTo(rx);
      expect(patch.vel![1] - chassis.vel![1]).toBeCloseTo(ry);
      expect(patch.vel![2] - chassis.vel![2]).toBeCloseTo(rz);
    }
    // (big hits only: the panels nearest the blast come off, held by the panel bonds 1..6 only)
    const broken = blast.brokenBondIds.filter((id) => car.bondIds.includes(id));
    expect(broken.length).toBeGreaterThan(0);
    for (const id of broken) expect(car.bondIds.slice(1, 7)).toContain(id);
  });

  it('gives the shell and axle joints matching landing capacity in Fly and Sandbox', () => {
    const district = generateDistrictV2(7);
    const city = district.streetProps.cars[26];
    const sandbox = buildStreetCarsAndProps();
    const hero = sandbox.cars[0];
    const cityShell = district.bonds[city.bondIds[0]];
    const heroShell = sandbox.bonds[hero.bondIds[0]];
    // Allow more than twice the estimated 174 kN trial load that broke the old weld.
    expect(cityShell.maxForce).toBeGreaterThan(2 * 174);
    expect(cityShell.maxMoment).toBeGreaterThan(2 * 45);
    expect(heroShell.maxForce).toBe(cityShell.maxForce);
    expect(heroShell.maxMoment).toBe(cityShell.maxMoment);
    for (const offset of [7, 8, 9, 10]) {
      const cityAxle = district.bonds[city.bondIds[offset]];
      const heroAxle = sandbox.bonds[hero.bondIds[offset]];
      // The tyre-contact probe broke an old mount at 1.010 utilization on landing.
      expect(cityAxle.maxForce).toBeGreaterThan(1.010 * 110);
      expect(cityAxle.maxMoment).toBeGreaterThan(1.010 * 35);
      expect(heroAxle.maxForce).toBe(cityAxle.maxForce);
      expect(heroAxle.maxMoment).toBe(cityAxle.maxMoment);
      expect(cityAxle.compliance).toBeGreaterThan(0);
      expect(heroAxle.compliance).toBe(cityAxle.compliance);
    }
    district.streetProps.igniteCar(city.id, 0);
    const broken = district.streetProps.step(1 / 60).brokenBondIds;
    expect(broken).not.toContain(city.bondIds[0]);
    expect(broken.filter((id) => city.bondIds.slice(7).includes(id))).toHaveLength(2);
  });

  it('draws distinct parts at their solver indices and preserves the crushed cabin belt line', () => {
    const build = buildStreetCarsAndProps({ startBodyId: 100 });
    const geometries = buildVehicleMeshes(build.carParts);
    // chassis, cabin, hood, trunk, left doors, right doors, wheels
    expect(geometries.map((geometry) => geometry.instanceCount)).toEqual([10, 10, 10, 10, 10, 10, 40]);
    const ids = geometries.flatMap((geometry) => Array.from(geometry.getAttribute('aVehicleBodyId').array));
    expect(ids.sort((a, b) => a - b)).toEqual(build.carParts.map((part) => part.bodyId));

    const cabin = geometries[1];
    expect(Array.from(cabin.getAttribute('aVehicleSurface').array)).toContain(VehicleSurface.Window);
    expect(cabin.getAttribute('aVehicleRestHalfZ').getX(0)).toBeCloseTo(0.29);
    const wheels = geometries[6];
    expect(Array.from(wheels.getAttribute('aVehicleSurface').array)).toContain(VehicleSurface.Hub);
    expect(wheels.getAttribute('position').count).toBeGreaterThan(100);
    for (const geometry of geometries) geometry.dispose();
  });

  it('mirrors the right doors from the left and keeps every drawn normal finite', () => {
    const build = buildStreetCarsAndProps();
    const geometries = buildVehicleMeshes(build.carParts);
    const sum = (geometry: (typeof geometries)[number], axis: 0 | 1 | 2) => {
      const p = geometry.getAttribute('position');
      let total = 0;
      for (let i = 0; i < p.count; i++) total += [p.getX(i), p.getY(i), p.getZ(i)][axis];
      return total;
    };
    const [left, right] = [geometries[4], geometries[5]];
    expect(right.getAttribute('position').count).toBe(left.getAttribute('position').count);
    expect(sum(right, 0)).toBeCloseTo(sum(left, 0), 3);
    expect(sum(right, 1)).toBeCloseTo(-sum(left, 1), 3);
    for (const geometry of geometries) {
      const n = geometry.getAttribute('normal');
      for (let i = 0; i < n.count; i++) {
        expect(Math.hypot(n.getX(i), n.getY(i), n.getZ(i))).toBeCloseTo(1, 3);
      }
      geometry.dispose();
    }
  });

  it('uses rendered tyre support for both ground contact and sleep clearance', () => {
    const terrain = WGSL_SOURCES.narrowphase.split('fn narrowphase_hf(')[1].split('fn getFaceCount(')[0];
    const sleep = WGSL_SOURCES.sleep.split('fn computeGroundClearance(')[1].split('fn isBadFloat(')[0];
    for (const shader of [terrain, sleep]) {
      expect(shader).toContain('hasTyreProfile(');
      expect(shader).toContain('tyreContactVertex(');
    }
  });

  it('matches tyre support height at the captured detached rear-wheel pose', () => {
    const build = buildStreetCarsAndProps();
    const spawn = build.bodies[build.cars[0].wheelBodyIds[2]];
    const restingBox: BodySpawn = {
      ...spawn,
      // Seed 7 car 26, rear-left wheel, after frame 535 of the RTX replay.
      pos: [25.3313656, -48.6805496, 0.4847288],
      quat: [0.7040013, 0.5116339, 0.4711673, -0.1435767],
    };
    expect(hasTyreProfile(spawn.flags! | BodyFlag.Burnt)).toBe(true);
    expect(computeWorldAabb(restingBox).minZ).toBeCloseTo(-0.005, 2);

    const [x, y, z, w] = restingBox.quat!;
    const [hx, hy, hz] = restingBox.halfExtents;
    const groundZ = ([px, py, pz]: Vec3) => restingBox.pos[2] +
      2 * (x * z - w * y) * px * hx + 2 * (y * z + w * x) * py * hy + (1 - 2 * (x * x + y * y)) * pz * hz;
    const contactBottom = Math.min(...TYRE_CONTACT_VERTICES.map(groundZ));
    expect(contactBottom).toBeCloseTo(0.13, 2);

    const geometries = buildVehicleMeshes(build.carParts);
    const vertices = geometries[6].getAttribute('position');
    let renderedBottom = Infinity;
    for (let i = 0; i < vertices.count; i++) {
      renderedBottom = Math.min(renderedBottom, groundZ([vertices.getX(i), vertices.getY(i), vertices.getZ(i)]));
    }
    expect(contactBottom).toBeCloseTo(renderedBottom, 5);
    for (const geometry of geometries) geometry.dispose();
  });

  it('keeps raised underbody parts inside the chassis box where they are visible on a rollover', () => {
    const build = buildStreetCarsAndProps();
    const [chassis] = buildVehicleMeshes(build.carParts.filter((part) => part.kind === 'chassis'));
    const positions = chassis.getAttribute('position');
    const normals = chassis.getAttribute('normal');
    const surfaces = chassis.getAttribute('aVehicleSurface');
    const underside: number[] = [];
    const mechanical: number[] = [];
    for (let i = 0; i < positions.count; i++) {
      expect(positions.getZ(i)).toBeGreaterThanOrEqual(-1);
      if (normals.getZ(i) > -0.5) continue;
      if (surfaces.getX(i) === VehicleSurface.Underbody) underside.push(positions.getZ(i));
      if (surfaces.getX(i) === VehicleSurface.Mechanical) mechanical.push(positions.getZ(i));
    }
    expect(underside.length).toBeGreaterThan(0);
    expect(mechanical.length).toBeGreaterThan(0);
    expect(Math.min(...mechanical)).toBeLessThan(Math.min(...underside));
    chassis.dispose();
  });

  it('detects heavy falling rubble crushing a parked car, flattens cabin roof and breaks its glass, and does not set it off', () => {
    const startBodyId = 20;
    const startBondId = 10;
    const build = buildStreetCarsAndProps({ startBodyId, startBondId, seed: 77 });
    const mgr = new StreetPropsManager(build, 77);

    const totalBodies = startBodyId + build.bodies.length;
    const bodiesData = new Float32Array(totalBodies * BODY_STRIDE_FLOATS);

    // Pack all car & prop bodies into GPU layout
    for (let i = 0; i < build.bodies.length; i++) {
      packBody(build.bodies[i], bodiesData, (startBodyId + i) * BODY_STRIDE_FLOATS);
    }

    // Place a heavy falling concrete slab directly onto Car 3's roof (body index 5)
    const targetCar = mgr.cars[3];
    const origCabinHalfZ = mgr.getCarPart(targetCar.cabinBodyId)!.halfExtents[2];
    const rubblePos: Vec3 = [targetCar.center[0], targetCar.center[1], 1.4];
    packBody(
      {
        pos: rubblePos,
        vel: [0.2, -0.3, -9.5],
        halfExtents: [1.2, 1.0, 0.35],
        mass: 3.8,
        flags: BodyFlag.Concrete,
      },
      bodiesData,
      5 * BODY_STRIDE_FLOATS,
    );

    const res = mgr.detectCrushAndImpacts(bodiesData, totalBodies);

    expect(targetCar.crushed).toBe(true);
    expect(res.carsCrushed).toEqual([3]);
    expect(res.carsIgnited).toEqual([]);
    expect(targetCar.fuseTimer).toBeLessThan(0);
    expect(res.flagSets.map((f) => f.index).sort((a, b) => a - b)).toEqual([...targetCar.bodyIds].sort((a, b) => a - b));
    expect(res.flagSets.every((f) => f.setMask === BodyFlag.GlassOut)).toBe(true);

    // Cabin roof half-extent flattened dramatically
    expect(res.crushPatches).toHaveLength(1);
    expect(res.crushPatches[0].bodyId).toBe(targetCar.cabinBodyId);
    expect(res.crushPatches[0].scale[2]).toBeLessThan(0.6);
    expect(res.crushPatches[0].newHalfExtents[2]).toBeLessThan(origCabinHalfZ * 0.6);

    // Shatters windshield GlassShard + metal Spark bursts
    expect(res.debris.some((d) => d.kind === DebrisKind.GlassShard)).toBe(true);
    expect(res.debris.some((d) => d.kind === DebrisKind.Spark)).toBe(true);
    expect(mgr.getStats().carsCrushed).toBe(1);
  });

  it('respects wall occlusion on blasts, bends lamp posts, tracks yielded GPU bonds, and resets cleanly', () => {
    const startBodyId = 0;
    const startBondId = 0;
    const build = buildStreetCarsAndProps({ startBodyId, startBondId, seed: 99 });
    const mgr = new StreetPropsManager(build, 99);

    // 1. Fully occluded blast behind concrete walls should NOT ignite cars or bend lamp posts
    const car0Pos = mgr.cars[0].center;
    const occludedRes = mgr.applyBlastToCarsAndProps(
      [car0Pos[0], car0Pos[1], 1.5],
      8.0,
      20,
      () => 0.0,
    );
    expect(occludedRes.carsIgnited).toHaveLength(0);
    expect(occludedRes.propsBent).toHaveLength(0);
    expect(occludedRes.dynamicPatches).toHaveLength(0);

    // 2. Unoccluded corner blast near (+9, +9, 4.5) wakes nearby car & bends corner lamp post 5 (sets nothing off: no car within 1.5 m)
    const cornerRes = mgr.applyBlastToCarsAndProps([9, 9, 4.5], 8.5, 22, () => 1.0, undefined, undefined, { ignite: 'direct' });
    expect(cornerRes.propsBent.length).toBeGreaterThanOrEqual(1);
    expect(cornerRes.dynamicPatches.some((p) => mgr.getCarPart(p.index))).toBe(true);
    expect(cornerRes.carsIgnited).toEqual([]);
    expect(mgr.getStats().lampPostsBent).toBeGreaterThanOrEqual(1);

    // 3. Bond readback with BondFlag.Yielded / BondFlag.Broken updates prop.bent & prop.snapped
    const bondData = new Float32Array(build.bonds.length * BOND_STRIDE_FLOATS);
    for (let i = 0; i < build.bonds.length; i++) {
      packBond(build.bonds[i], bondData, i * BOND_STRIDE_FLOATS);
    }
    const lamp0Bond0 = mgr.props[0].bondIds[0];
    bondData[lamp0Bond0 * BOND_STRIDE_FLOATS + BOND_OFF_FLAGS] = u32ToF32Bits(
      BondFlag.Active | BondFlag.Ductile | BondFlag.Yielded,
    );
    bondData[lamp0Bond0 * BOND_STRIDE_FLOATS + BOND_OFF_PLASTIC_ANGLE] = 0.28;

    const bodiesData = new Float32Array(build.bodies.length * BODY_STRIDE_FLOATS);
    for (let i = 0; i < build.bodies.length; i++) {
      packBody(build.bodies[i], bodiesData, i * BODY_STRIDE_FLOATS);
    }

    mgr.detectCrushAndImpacts(bodiesData, build.bodies.length, bondData);
    expect(mgr.props[0].bent).toBe(true);

    // 4. Raycast hits car cleanly
    const hit = mgr.raycastCar([car0Pos[0], car0Pos[1] - 12, 0.8], [0, 1, 0], 50);
    expect(hit).not.toBeNull();
    expect(hit!.carId).toBe(0);

    // 5. Reset restores pristine stats & state
    mgr.reset();
    const afterReset = mgr.getStats();
    expect(afterReset.carsTotal).toBe(10);
    expect(afterReset.lampPostsTotal).toBe(8);
    expect(afterReset.carsExploded).toBe(0);
    expect(afterReset.carsCrushed).toBe(0);
    expect(afterReset.carsChainExploded).toBe(0);
    expect(afterReset.carPartsDetached).toBe(0);
    expect(afterReset.lampPostsBent).toBe(0);
  });
});
