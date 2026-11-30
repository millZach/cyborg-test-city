import { describe, expect, it } from 'vitest';
import {
  buildHeroBuilding,
  HeroBuildingSim,
  type HeroDamageResult,
} from '../src/destruction/hero-building.ts';
import {
  BodyFlag,
  MAX_BODY_BONDS,
  type HeroElementKind,
  type Quat,
  type Vec3,
} from '../src/physics/types.ts';

/** Everything a hit released: at once, and held for the beat. */
const releasedOf = (res: HeroDamageResult) => [...res.dynamicPatches, ...(res.held ?? []).flatMap((h) => h.patches)];

function rotateByQuat(v: Vec3, q: Quat): Vec3 {
  const [qx, qy, qz, qw] = q;
  const [vx, vy, vz] = v;
  const tx = 2 * (qy * vz - qz * vy);
  const ty = 2 * (qz * vx - qx * vz);
  const tz = 2 * (qx * vy - qy * vx);
  return [
    vx + qw * tx + (qy * tz - qz * ty),
    vy + qw * ty + (qz * tx - qx * tz),
    vz + qw * tz + (qx * ty - qy * tx),
  ];
}

describe('15-Storey Hero Building & 6-DOF Structural Controller (hero-building.ts)', () => {
  it('drops slabs and facades that lose their last physical connection during lower-storey crush', () => {
    const data = buildHeroBuilding();
    const sim = new HeroBuildingSim(data);
    sim.applyBlast([0, 0, 25], 12, 26);
    const result = sim.applyImpactOverload([{ storey: 5, x: 0, y: 0, forceKN: 25_000 }]);
    expect(result.crushedStoreys.length).toBeGreaterThan(0);
    expect(result.damage!.dynamicPatches.length).toBeGreaterThan(15);
    for (const patch of result.damage!.dynamicPatches) expect(sim.standing[patch.index]).toBe(0);
    const grounded = new Set(data.pieces
      .filter((piece) => sim.standing[piece.bodyId] && piece.pos[2] - piece.halfExtents[2] <= 0.08)
      .map((piece) => piece.bodyId));
    for (const bodyId of grounded) {
      for (const bondId of data.bodyToBonds[bodyId]) {
        if (sim.bondBroken[bondId]) continue;
        const bond = data.bonds[bondId];
        const other = bond.bodyA === bodyId ? bond.bodyB : bond.bodyA;
        if (sim.standing[other]) grounded.add(other);
      }
    }
    expect(data.pieces.filter((piece) => sim.standing[piece.bodyId] && !grounded.has(piece.bodyId))).toEqual([]);
  });

  it('builds 15 storeys with all architectural kinds, valid masses, <= MAX_BODY_BONDS, and zero duplicate/self bonds', () => {
    const data = buildHeroBuilding();

    expect(data.storeys).toBe(15);
    expect(data.storeyHeight).toBeCloseTo(3.6, 5);
    expect(data.footprint).toEqual([18, 18]);
    expect(data.bodies.length).toBe(data.pieces.length);
    expect(data.bodies.length).toBeGreaterThanOrEqual(1500);
    expect(data.bodies.length).toBeLessThanOrEqual(2400);
    expect(data.bonds.length).toBeGreaterThan(2500);
    expect(data.totalMass).toBeGreaterThan(3000);

    // Every required architectural piece kind is present
    const expectedKinds: HeroElementKind[] = [
      'steel-column',
      'steel-girder',
      'core-wall',
      'core-stair',
      'slab',
      'facade',
      'partition',
      'roof-unit',
    ];
    const kindCounts = new Map<HeroElementKind, number>();
    for (const p of data.pieces) {
      kindCounts.set(p.kind, (kindCounts.get(p.kind) ?? 0) + 1);
      expect(p.dynamicMass).toBeGreaterThan(0);
      expect(Number.isFinite(p.dynamicMass)).toBe(true);
      expect(p.nodeIds.length).toBeGreaterThan(0);
      // Every standing piece starts Static with mass = 0 in BodySpawn
      const b = data.bodies[p.bodyId];
      expect(b.mass).toBe(0);
      expect((b.flags ?? 0) & BodyFlag.Static).toBe(BodyFlag.Static);
    }
    for (const k of expectedKinds) {
      expect(kindCounts.get(k) ?? 0).toBeGreaterThan(0);
    }

    // Check bond integrity: no self-bonds, no duplicate pairs, <= MAX_BODY_BONDS, zero initial anchor error
    const counts = new Uint32Array(data.bodies.length);
    const seenPairs = new Set<number>();
    const stride = data.bodies.length;
    let ductileCount = 0;

    for (const bd of data.bonds) {
      expect(bd.bodyA).not.toBe(bd.bodyB);
      expect(bd.bodyA).toBeGreaterThanOrEqual(0);
      expect(bd.bodyA).toBeLessThan(data.bodies.length);
      expect(bd.bodyB).toBeGreaterThanOrEqual(0);
      expect(bd.bodyB).toBeLessThan(data.bodies.length);
      expect(bd.maxForce).toBeGreaterThan(0);
      expect(bd.maxMoment).toBeGreaterThan(0);
      if (bd.ductile) ductileCount++;

      const lo = Math.min(bd.bodyA, bd.bodyB);
      const hi = Math.max(bd.bodyA, bd.bodyB);
      const key = lo * stride + hi;
      expect(seenPairs.has(key)).toBe(false);
      seenPairs.add(key);

      counts[bd.bodyA]++;
      counts[bd.bodyB]++;

      // Verify exact world-space anchor coincidence at rest
      const bA = data.bodies[bd.bodyA];
      const bB = data.bodies[bd.bodyB];
      const rA = rotateByQuat(bd.anchorA, bA.quat ?? [0, 0, 0, 1]);
      const rB = rotateByQuat(bd.anchorB, bB.quat ?? [0, 0, 0, 1]);
      const wAx = bA.pos[0] + rA[0];
      const wAy = bA.pos[1] + rA[1];
      const wAz = bA.pos[2] + rA[2];
      const wBx = bB.pos[0] + rB[0];
      const wBy = bB.pos[1] + rB[1];
      const wBz = bB.pos[2] + rB[2];
      expect(Math.hypot(wAx - wBx, wAy - wBy, wAz - wBz)).toBeLessThan(1e-5);
    }

    expect(ductileCount).toBeGreaterThan(500);
    for (let i = 0; i < counts.length; i++) {
      expect(counts[i]).toBeLessThanOrEqual(MAX_BODY_BONDS);
      expect(data.bodyToBonds[i].length).toBe(counts[i]);
    }
  });

  it('undamaged 15-storey Hero Building is 100% stable with realistic peak utilization (0.20 - 0.55)', () => {
    const data = buildHeroBuilding();
    const sim = new HeroBuildingSim(data);

    expect(sim.initialStress.converged).toBe(true);
    expect(sim.initialStress.failedElements.length).toBe(0);
    expect(sim.initialStress.detachedIslands.length).toBe(0);
    expect(sim.standingStable).toBe(true);

    const maxUtil = sim.maxInitialUtil;
    expect(maxUtil).toBeGreaterThanOrEqual(0.2);
    expect(maxUtil).toBeLessThanOrEqual(0.55);

    const audit = sim.auditStandingSupport();
    expect(audit.standingCount).toBe(data.bodies.length);
    expect(audit.floatingStandingPieces).toBe(0);
  });

  it('lower-corner blast triggers real 6-DOF cantilever bending failure, keeps internal island GPU bonds live, and leaves zero floating standing pieces', () => {
    const data = buildHeroBuilding();
    const sim = new HeroBuildingSim(data);

    const res = sim.applyBlast([9, 9, 4.5], 8.5, 22);

    expect(res.removedCount).toBeGreaterThan(15);
    expect(res.failedElementsCount).toBeGreaterThan(0);
    expect(res.detachedCount).toBeGreaterThan(30);
    expect(res.dynamicPatches.length).toBe(res.removedCount);
    expect(releasedOf(res).length).toBe(res.removedCount + res.detachedCount);
    expect(res.stressSolveMs).toBeLessThan(80);

    // Every released patch clears Static flag and has real dynamic mass
    const releasedSet = new Set<number>();
    for (const patch of releasedOf(res)) {
      expect(patch.mass).toBeGreaterThan(0);
      expect((patch.flags ?? 0) & BodyFlag.Static).toBe(0);
      expect(sim.standing[patch.index]).toBe(0);
      releasedSet.add(patch.index);
    }

    // Verify internal GPU bonds inside the detached cantilevered wing are KEPT LIVE
    // while boundary bonds crossing from detached -> standing are broken!
    let liveInternalDetachedBonds = 0;
    let boundaryCrossingLiveBonds = 0;
    for (let b = 0; b < data.bonds.length; b++) {
      const bd = data.bonds[b];
      const aStand = sim.standing[bd.bodyA] === 1;
      const bStand = sim.standing[bd.bodyB] === 1;
      const intact = sim.bondBroken[b] === 0;
      if (!aStand && !bStand && intact) {
        liveInternalDetachedBonds++;
      }
      if (aStand !== bStand && intact) {
        boundaryCrossingLiveBonds++;
      }
    }
    expect(boundaryCrossingLiveBonds).toBe(0);
    expect(liveInternalDetachedBonds).toBeGreaterThan(50);

    const audit = sim.auditStandingSupport();
    expect(audit.floatingStandingPieces).toBe(0);
    expect(audit.standingCount).toBe(data.bodies.length - releasedOf(res).length);
  });

  it('mid-height blast detaches the entire upper tower (> 400 pieces) with internal GPU bonds alive and zero floating standing pieces', () => {
    const data = buildHeroBuilding();
    const sim = new HeroBuildingSim(data);

    const res = sim.applyBlast([0, 0, 25], 12, 26);

    expect(res.removedCount).toBeGreaterThan(50);
    expect(res.detachedCount).toBeGreaterThan(400);
    expect(releasedOf(res).length).toBe(res.removedCount + res.detachedCount);

    // Upper tower (storeys 8..14 + roof) should be completely released
    let upperStanding = 0;
    for (let i = 0; i < data.pieces.length; i++) {
      if (data.pieces[i].storey >= 9 && sim.standing[i] === 1) {
        upperStanding++;
      }
    }
    expect(upperStanding).toBe(0);

    // Verify hundreds of live internal bonds remain intact in the falling upper tower!
    let liveUpperTowerBonds = 0;
    let boundaryCrossingLiveBonds = 0;
    for (let b = 0; b < data.bonds.length; b++) {
      const bd = data.bonds[b];
      const aStand = sim.standing[bd.bodyA] === 1;
      const bStand = sim.standing[bd.bodyB] === 1;
      const intact = sim.bondBroken[b] === 0;
      if (!aStand && !bStand && intact) {
        liveUpperTowerBonds++;
      }
      if (aStand !== bStand && intact) {
        boundaryCrossingLiveBonds++;
      }
    }
    expect(boundaryCrossingLiveBonds).toBe(0);
    expect(liveUpperTowerBonds).toBeGreaterThan(800);

    // Remaining lower tower (storeys 0..4) must have zero floating standing pieces
    const audit = sim.auditStandingSupport();
    expect(audit.floatingStandingPieces).toBe(0);
    expect(audit.standingCount).toBeGreaterThan(200);
  });

  it('supports clean reset() and preserves zero floating standing pieces across sequential blasts', () => {
    const data = buildHeroBuilding();
    const sim = new HeroBuildingSim(data);

    sim.applyBlast([9, 9, 4.5], 8.5, 22);
    expect(sim.auditStandingSupport().floatingStandingPieces).toBe(0);

    sim.applyBlast([-9, -9, 10], 7.5, 20);
    expect(sim.auditStandingSupport().floatingStandingPieces).toBe(0);

    sim.reset();
    expect(sim.standingStable).toBe(true);
    expect(sim.standingCount).toBe(data.bodies.length);
    expect(sim.dynamicCount).toBe(0);
    expect(sim.auditStandingSupport()).toEqual({
      standingCount: data.bodies.length,
      floatingStandingPieces: 0,
    });
  });
});
