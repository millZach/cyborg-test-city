import { describe, expect, it } from 'vitest';
import { buildHeroBuilding } from '../src/destruction/hero-building.ts';
import { RebarCageStore } from '../src/destruction/rebar.ts';
import {
  canFracturePiece,
  fracturePiece,
  generateImpactChips,
} from '../src/destruction/fracture.ts';
import {
  BodyFlag,
  DebrisKind,
  type HeroPieceMeta,
  type Vec3,
} from '../src/physics/types.ts';

function vecLen(v: Vec3): number {
  return Math.hypot(v[0], v[1], v[2]);
}

function vecDot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

describe('RebarCageStore (src/destruction/rebar.ts)', () => {
  const hero = buildHeroBuilding({ storeys: 15 });

  it('builds 4-8 rebar rods only for hasRebar pieces, strictly inside bounds, starting hidden', () => {
    const store = new RebarCageStore(hero.pieces, 1337);

    const rebarPieces = hero.pieces.filter((p) => p.hasRebar);
    const nonRebarPieces = hero.pieces.filter((p) => !p.hasRebar);
    expect(rebarPieces.length).toBeGreaterThan(500);
    expect(nonRebarPieces.length).toBeGreaterThan(500);

    // Zero render cost while intact
    expect(store.exposedCount).toBe(0);
    expect(store.version).toBe(0);
    expect(store.getExposedSegments()).toHaveLength(0);
    expect(store.totalCount).toBeGreaterThanOrEqual(rebarPieces.length * 4);
    expect(store.totalCount).toBeLessThanOrEqual(rebarPieces.length * 8);

    // Non-rebar pieces have zero rods
    for (const p of nonRebarPieces.slice(0, 60)) {
      expect(store.getSegmentsForBody(p.bodyId)).toHaveLength(0);
    }

    // Rebar pieces have 4-8 rods with radius 0.018..0.024 m inside piece bounds
    for (const p of rebarPieces.slice(0, 80)) {
      const segs = store.getSegmentsForBody(p.bodyId);
      expect(segs.length).toBeGreaterThanOrEqual(4);
      expect(segs.length).toBeLessThanOrEqual(8);

      for (const s of segs) {
        expect(s.hostBodyId).toBe(p.bodyId);
        expect(s.exposed).toBe(false);
        expect(s.bendOffset).toEqual([0, 0, 0]);
        expect(s.radius).toBeGreaterThanOrEqual(0.018);
        expect(s.radius).toBeLessThanOrEqual(0.024);

        for (let axis = 0; axis < 3; axis++) {
          expect(Math.abs(s.a[axis] - p.pos[axis])).toBeLessThanOrEqual(
            p.halfExtents[axis] + 1e-6,
          );
          expect(Math.abs(s.b[axis] - p.pos[axis])).toBeLessThanOrEqual(
            p.halfExtents[axis] + 1e-6,
          );
        }

        // Rod length must be significant along one of the two longest axes
        const rodLen = Math.hypot(
          s.b[0] - s.a[0],
          s.b[1] - s.a[1],
          s.b[2] - s.a[2],
        );
        expect(rodLen).toBeGreaterThan(0.5);
      }
    }
  });

  it('exposes rods, applies outward permanent bend, caches by version, and resets cleanly', () => {
    const store = new RebarCageStore(hero.pieces, 42);
    const slab = hero.pieces.find((p) => p.kind === 'slab' && p.hasRebar)!;
    const coreWall = hero.pieces.find((p) => p.kind === 'core-wall' && p.hasRebar)!;
    const steelCol = hero.pieces.find((p) => p.kind === 'steel-column')!;

    // Exposing a non-rebar piece is a no-op
    expect(store.exposeForBody(steelCol.bodyId, steelCol.pos)).toBe(0);
    expect(store.version).toBe(0);
    expect(store.exposedCount).toBe(0);

    // Expose slab with impact below it
    const impactCenter: Vec3 = [slab.pos[0] - 0.8, slab.pos[1] - 0.8, slab.pos[2] - 1.5];
    const n1 = store.exposeForBody(slab.bodyId, impactCenter, 1.0);
    expect(n1).toBeGreaterThanOrEqual(4);
    expect(n1).toBeLessThanOrEqual(8);
    expect(store.exposedCount).toBe(n1);
    expect(store.version).toBe(1);

    const exposed1 = store.getExposedSegments();
    expect(exposed1).toHaveLength(n1);
    // Cached reference when version has not changed
    expect(store.getExposedSegments()).toBe(exposed1);

    let outwardAligned = 0;
    for (const seg of exposed1) {
      expect(seg.exposed).toBe(true);
      const bendMag = vecLen(seg.bendOffset);
      expect(bendMag).toBeGreaterThanOrEqual(0.179);
      expect(bendMag).toBeLessThanOrEqual(0.351);

      const mid: Vec3 = [
        (seg.a[0] + seg.b[0]) * 0.5,
        (seg.a[1] + seg.b[1]) * 0.5,
        (seg.a[2] + seg.b[2]) * 0.5,
      ];
      const away: Vec3 = [
        mid[0] - impactCenter[0],
        mid[1] - impactCenter[1],
        mid[2] - impactCenter[2],
      ];
      if (vecDot(seg.bendOffset, away) > 0) outwardAligned++;
    }
    expect(outwardAligned).toBeGreaterThanOrEqual(Math.ceil(n1 * 0.75));

    // Second expose call on same body is idempotent
    expect(store.exposeForBody(slab.bodyId, impactCenter, 1.0)).toBe(0);
    expect(store.exposedCount).toBe(n1);
    expect(store.version).toBe(1);

    // Expose second piece (core-wall)
    const n2 = store.exposeForBody(coreWall.bodyId, [coreWall.pos[0], coreWall.pos[1] - 1.2, coreWall.pos[2]]);
    expect(n2).toBeGreaterThanOrEqual(4);
    expect(store.exposedCount).toBe(n1 + n2);
    expect(store.version).toBe(2);
    expect(store.getExposedSegments()).toHaveLength(n1 + n2);

    // Reset hides everything and zeroes bends
    const verBeforeReset = store.version;
    store.reset();
    expect(store.exposedCount).toBe(0);
    expect(store.version).toBeGreaterThan(verBeforeReset);
    expect(store.getExposedSegments()).toHaveLength(0);
    for (const seg of store.getSegmentsForBody(slab.bodyId)) {
      expect(seg.exposed).toBe(false);
      expect(seg.bendOffset).toEqual([0, 0, 0]);
    }
  });
});

describe('3-Level Voronoi Sub-Fracture (src/destruction/fracture.ts)', () => {
  const hero = buildHeroBuilding({ storeys: 15 });
  const HULL_COUNT = 24;

  it('canFracturePiece accepts slab, core-wall, facade, partition and rejects steel & roof units', () => {
    const allowed = new Set(['slab', 'core-wall', 'facade', 'partition']);
    for (const piece of hero.pieces) {
      if (allowed.has(piece.kind)) {
        expect(canFracturePiece(piece)).toBe(true);
      } else {
        expect(canFracturePiece(piece)).toBe(false);
      }
    }
  });

  it('conserves mass within 10%, stays inside original bounds, and assigns valid Voronoi shapeIds across all fracturable kinds', () => {
    const samples: HeroPieceMeta[] = [
      hero.pieces.find((p) => p.kind === 'slab')!,
      hero.pieces.find((p) => p.kind === 'core-wall' && p.halfExtents[2] > 1.0)!,
      hero.pieces.find((p) => p.kind === 'core-wall' && p.halfExtents[2] < 1.0)!, // lintel
      hero.pieces.find((p) => p.kind === 'facade' && p.halfExtents[0] > 2.0)!, // spandrel
      hero.pieces.find((p) => p.kind === 'facade' && p.halfExtents[2] > 1.5)!, // corner mullion
      hero.pieces.find((p) => p.kind === 'partition')!,
    ];

    for (const piece of samples) {
      const res = fracturePiece(piece, {
        impactCenter: [piece.pos[0], piece.pos[1], piece.pos[2]],
        impactRadius: 8.0,
        strength: 20,
        hullCount: HULL_COUNT,
        seed: 777 + piece.bodyId,
        mode: 'blast',
      });

      expect(res.originalBodyId).toBe(piece.bodyId);
      expect(res.chunks.length).toBeGreaterThanOrEqual(6);
      expect(res.chunks.length).toBeLessThanOrEqual(12);

      // Mass conservation within 10% (in fact exact)
      const massSum = res.chunks.reduce((acc, c) => acc + c.mass, 0);
      expect(Math.abs(massSum - piece.dynamicMass) / piece.dynamicMass).toBeLessThan(0.1);

      const expectedMaterialBits =
        piece.flags &
        (BodyFlag.Concrete | BodyFlag.Core | BodyFlag.Facade | BodyFlag.Partition | BodyFlag.Rebar);

      for (const chunk of res.chunks) {
        // Valid Voronoi hull template id in 1..hullCount
        expect(chunk.shapeId).toBeDefined();
        expect(chunk.shapeId!).toBeGreaterThanOrEqual(1);
        expect(chunk.shapeId!).toBeLessThanOrEqual(HULL_COUNT);

        // Flags include FracturedChunk + original material bits, no Parked/Sleeping
        const flags = chunk.flags ?? 0;
        expect(flags & BodyFlag.FracturedChunk).toBe(BodyFlag.FracturedChunk);
        expect(flags & expectedMaterialBits).toBe(expectedMaterialBits);
        expect(flags & BodyFlag.Parked).toBe(0);
        expect(flags & BodyFlag.Sleeping).toBe(0);

        // Both center AND sub-chunk halfExtents fit strictly within original piece bounds
        for (let axis = 0; axis < 3; axis++) {
          const minChunk = chunk.pos[axis] - chunk.halfExtents[axis];
          const maxChunk = chunk.pos[axis] + chunk.halfExtents[axis];
          const minPiece = piece.pos[axis] - piece.halfExtents[axis];
          const maxPiece = piece.pos[axis] + piece.halfExtents[axis];
          expect(minChunk).toBeGreaterThanOrEqual(minPiece - 1e-5);
          expect(maxChunk).toBeLessThanOrEqual(maxPiece + 1e-5);
        }
      }
    }
  });

  it('produces clinging jagged edge chunks on narrow beam/edge hits while detaching gouged chunks', () => {
    // Wide facade spandrel (5.5m wide) struck near one end by a narrow thermal beam
    const spandrel = hero.pieces.find(
      (p) => p.kind === 'facade' && p.halfExtents[0] > 2.0,
    )!;
    const beamHit: Vec3 = [
      spandrel.pos[0] - spandrel.halfExtents[0] * 0.72,
      spandrel.pos[1],
      spandrel.pos[2],
    ];

    const res = fracturePiece(spandrel, {
      impactCenter: beamHit,
      impactDir: [0, 1, 0],
      impactRadius: 1.35,
      strength: 14,
      hullCount: HULL_COUNT,
      seed: 9001,
      mode: 'beam',
    });

    expect(res.clingingLocalIndices.length).toBeGreaterThan(0);
    expect(res.clingingCount).toBe(res.clingingLocalIndices.length);
    expect(res.clingingCount).toBeLessThan(res.chunks.length);

    const clingingSet = new Set(res.clingingLocalIndices);
    for (let i = 0; i < res.chunks.length; i++) {
      const c = res.chunks[i];
      const isStatic = ((c.flags ?? 0) & BodyFlag.Static) !== 0;
      if (clingingSet.has(i)) {
        expect(isStatic).toBe(true);
        expect(c.vel).toEqual([0, 0, 0]);
        expect(c.angVel).toEqual([0, 0, 0]);
      } else {
        expect(isStatic).toBe(false);
        expect(c.mass).toBeGreaterThan(0);
        const speed = vecLen(c.vel ?? [0, 0, 0]);
        expect(speed).toBeGreaterThanOrEqual(5.9);
        expect(speed).toBeLessThanOrEqual(16.1);
        expect(vecLen(c.angVel ?? [0, 0, 0])).toBeGreaterThan(1.0);
      }
    }

    // Mass conservation still holds across all chunks (clinging + detached)
    const massSum = res.chunks.reduce((acc, c) => acc + c.mass, 0);
    expect(Math.abs(massSum - spandrel.dynamicMass) / spandrel.dynamicMass).toBeLessThan(0.05);
  });

  it('detaches all chunks dynamically on a full-core blast, emits 11-27 ConcreteChip debris, and exposes rebar for RC pieces', () => {
    const rebar = new RebarCageStore(hero.pieces, 2026);
    const slab = hero.pieces.find((p) => p.kind === 'slab' && p.hasRebar)!;
    const facade = hero.pieces.find((p) => p.kind === 'facade' && !p.hasRebar)!;

    const blastCenter: Vec3 = [slab.pos[0], slab.pos[1], slab.pos[2] - 0.5];
    const slabRes = fracturePiece(slab, {
      impactCenter: blastCenter,
      impactRadius: 12.0,
      strength: 26,
      hullCount: HULL_COUNT,
      seed: 1234,
      rebar,
      mode: 'blast',
    });

    // Full-core blast detaches every chunk
    expect(slabRes.clingingLocalIndices).toHaveLength(0);
    expect(slabRes.clingingCount).toBe(0);
    for (const c of slabRes.chunks) {
      expect(((c.flags ?? 0) & BodyFlag.Static) === 0).toBe(true);
      expect(c.mass).toBeGreaterThan(0);
      const speed = vecLen(c.vel ?? [0, 0, 0]);
      expect(speed).toBeGreaterThanOrEqual(6.0);
      expect(speed).toBeLessThanOrEqual(16.0);
    }

    // Level-2 micro-chips burst: 18-45 x 0.6 = 11-27 ConcreteChip particles with size 0.02-0.06 m
    expect(slabRes.debris.length).toBeGreaterThanOrEqual(11);
    expect(slabRes.debris.length).toBeLessThanOrEqual(27);
    for (const d of slabRes.debris) {
      expect(d.kind).toBe(DebrisKind.ConcreteChip);
      expect(d.size).toBeGreaterThanOrEqual(0.02);
      expect(d.size).toBeLessThanOrEqual(0.06);
      expect(d.life).toBeGreaterThan(10);
      expect(vecLen(d.vel)).toBeGreaterThan(1.0);
      for (const ch of d.color) {
        expect(ch).toBeGreaterThanOrEqual(0);
        expect(ch).toBeLessThanOrEqual(1);
      }
    }

    // RC slab exposes embedded rebar rods
    expect(slabRes.exposedRebarCount).toBeGreaterThanOrEqual(4);
    expect(rebar.exposedCount).toBe(slabRes.exposedRebarCount);

    // Non-rebar facade exposes 0 rebar rods
    const facadeRes = fracturePiece(facade, {
      impactCenter: facade.pos,
      impactRadius: 10.0,
      strength: 22,
      hullCount: HULL_COUNT,
      seed: 5678,
      rebar,
      mode: 'blast',
    });
    expect(facadeRes.exposedRebarCount).toBe(0);
    expect(rebar.exposedCount).toBe(slabRes.exposedRebarCount);
  });

  it('generateImpactChips produces deterministic ConcreteChip bursts along the impact direction', () => {
    const chipsA = generateImpactChips(
      [1, 2, 3],
      [0, -1, 0.2],
      24,
      [0.42, 0.36, 0.30],
      11,
      4242,
    );
    const chipsB = generateImpactChips(
      [1, 2, 3],
      [0, -1, 0.2],
      24,
      [0.42, 0.36, 0.30],
      11,
      4242,
    );

    expect(chipsA).toHaveLength(24);
    expect(chipsA).toEqual(chipsB);

    let forwardCount = 0;
    for (const chip of chipsA) {
      expect(chip.kind).toBe(DebrisKind.ConcreteChip);
      expect(chip.size).toBeGreaterThanOrEqual(0.02);
      expect(chip.size).toBeLessThanOrEqual(0.06);
      if (chip.vel[1] < 0) forwardCount++;
    }
    expect(forwardCount).toBeGreaterThan(15);
  });
});
