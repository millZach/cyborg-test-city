import { describe, expect, it } from 'vitest';
import {
  DEFAULT_HEIGHTFIELD,
  DeformableHeightfield,
} from '../src/physics/heightfield.ts';
import { BodyFlag } from '../src/physics/types.ts';

describe('DeformableHeightfield (heightfield.ts)', () => {
  it('initializes with default 256x256 extent 64 flat grid', () => {
    expect(DEFAULT_HEIGHTFIELD).toEqual({ width: 256, height: 256, extent: 64 });

    const hf = new DeformableHeightfield();
    expect(hf.heights.length).toBe(256 * 256);
    expect(hf.cellSizeX).toBeCloseTo(128 / 255, 8);
    expect(hf.cellSizeY).toBeCloseTo(128 / 255, 8);
    expect(hf.version).toBe(0);
    expect(hf.sampleHeight(0, 0)).toBe(0);
    expect(hf.sampleNormal(0, 0)).toEqual([0, 0, 1]);
  });

  it('performs exact bilinear height sampling and boundary clamping', () => {
    const hf = new DeformableHeightfield({ width: 5, height: 5, extent: 4 });
    // Cell size is (2*4)/(5-1) = 2.0; grid coords at -4, -2, 0, 2, 4.
    expect(hf.cellSizeX).toBe(2);
    expect(hf.cellSizeY).toBe(2);

    // Set cell [ix=2..3, iy=2..3] covering x in [0, 2], y in [0, 2]:
    // h(0,0) = 1, h(2,0) = 3, h(0,2) = 5, h(2,2) = 11
    hf.heights[2 * 5 + 2] = 1;
    hf.heights[2 * 5 + 3] = 3;
    hf.heights[3 * 5 + 2] = 5;
    hf.heights[3 * 5 + 3] = 11;

    expect(hf.sampleHeight(0, 0)).toBeCloseTo(1, 6);
    expect(hf.sampleHeight(2, 0)).toBeCloseTo(3, 6);
    expect(hf.sampleHeight(0, 2)).toBeCloseTo(5, 6);
    expect(hf.sampleHeight(2, 2)).toBeCloseTo(11, 6);

    // Cell center (1, 1): average of corners = (1 + 3 + 5 + 11) / 4 = 5
    expect(hf.sampleHeight(1, 1)).toBeCloseTo(5, 6);

    // Arbitrary fractional position (0.5, 1.5) -> fx = 0.25, fy = 0.75
    // h0 = 1 + (3 - 1)*0.25 = 1.5; h1 = 5 + (11 - 5)*0.25 = 6.5; h = 1.5 + (6.5 - 1.5)*0.75 = 5.25
    expect(hf.sampleHeight(0.5, 1.5)).toBeCloseTo(5.25, 6);

    // Clamping outside [-4, +4] returns edge values cleanly without NaN
    hf.heights[4 * 5 + 4] = 7;
    expect(hf.sampleHeight(100, 100)).toBeCloseTo(7, 6);
    expect(hf.sampleHeight(-100, -100)).toBeCloseTo(0, 6);
  });

  it('computes accurate +Z central-difference normals on inclined planes', () => {
    const hf = new DeformableHeightfield({ width: 33, height: 33, extent: 16 });
    const slopeX = 0.35;
    const slopeY = -0.2;

    for (let iy = 0; iy < hf.config.height; iy++) {
      const y = -hf.config.extent + iy * hf.cellSizeY;
      for (let ix = 0; ix < hf.config.width; ix++) {
        const x = -hf.config.extent + ix * hf.cellSizeX;
        hf.heights[iy * hf.config.width + ix] = slopeX * x + slopeY * y;
      }
    }

    const invLen = 1 / Math.hypot(slopeX, slopeY, 1);
    const expected: [number, number, number] = [
      -slopeX * invLen,
      -slopeY * invLen,
      invLen,
    ];

    for (const [px, py] of [
      [0, 0],
      [3.3, -4.7],
      [-16, 16],
      [16, -16],
    ]) {
      const n = hf.sampleNormal(px, py);
      expect(Math.hypot(n[0], n[1], n[2])).toBeCloseTo(1, 6);
      expect(n[2]).toBeGreaterThan(0);
      expect(n[0]).toBeCloseTo(expected[0], 5);
      expect(n[1]).toBeCloseTo(expected[1], 5);
      expect(n[2]).toBeCloseTo(expected[2], 5);
    }
  });

  it('carves a realistic crater bowl, raises a buckled rim, and ejects broken asphalt slabs', () => {
    const hf = new DeformableHeightfield();
    const radius = 10;
    const depth = 4.5;
    const res = hf.carveCrater(4, -6, radius, depth, { seed: 1337 });

    expect(hf.version).toBe(1);

    // Dirty bounds cover full 1.45 * radius rim
    expect(res.dirtyBounds[0]).toBeCloseTo(4 - 1.45 * radius, 5);
    expect(res.dirtyBounds[1]).toBeCloseTo(-6 - 1.45 * radius, 5);
    expect(res.dirtyBounds[2]).toBeCloseTo(4 + 1.45 * radius, 5);
    expect(res.dirtyBounds[3]).toBeCloseTo(-6 + 1.45 * radius, 5);

    // Deep bowl near center
    const centerZ = hf.sampleHeight(4, -6);
    expect(centerZ).toBeLessThan(-depth * 0.88);
    expect(res.minZ).toBeLessThan(-depth * 0.9);
    expect(res.minZ).toBeGreaterThan(-depth * 1.2);

    // Raised buckled rim around [0.85*R, 1.35*R] (peak ~1.08*R)
    const rimSamples: number[] = [];
    for (let k = 0; k < 24; k++) {
      const a = (k / 24) * Math.PI * 2;
      rimSamples.push(
        hf.sampleHeight(4 + Math.cos(a) * radius * 1.08, -6 + Math.sin(a) * radius * 1.08),
      );
    }
    const maxRim = Math.max(...rimSamples);
    const minRim = Math.min(...rimSamples);
    expect(maxRim).toBeGreaterThan(depth * 0.18);
    expect(minRim).toBeGreaterThan(0);
    // Deterministic roughness produces variation around the rim
    expect(maxRim - minRim).toBeGreaterThan(0.05);

    // Ground outside 1.45*R remains flat z = 0
    expect(hf.sampleHeight(4 + radius * 1.6, -6)).toBe(0);
    expect(hf.sampleHeight(-40, 40)).toBe(0);

    // Slopes on crater walls produce normals tilted inward toward center
    const wallNormal = hf.sampleNormal(4 + radius * 0.5, -6);
    expect(wallNormal[0]).toBeLessThan(-0.15);
    expect(wallNormal[2]).toBeGreaterThan(0);

    // Ejected broken asphalt slabs
    expect(res.slabs).toHaveLength(28);
    let hullSlabs = 0;
    let obbSlabs = 0;
    for (const slab of res.slabs) {
      expect(slab.flags).toBe(BodyFlag.Asphalt);
      expect(slab.mass).toBeGreaterThan(0);
      expect(slab.shapeId).toBeGreaterThanOrEqual(0);
      expect(slab.shapeId).toBeLessThanOrEqual(12);
      if (slab.shapeId === 0) obbSlabs++;
      else hullSlabs++;

      // Flat slab geometry
      expect(slab.halfExtents[2]).toBeLessThan(slab.halfExtents[0]);
      expect(slab.halfExtents[2]).toBeLessThan(slab.halfExtents[1]);

      // Unit quaternion
      const qLen = Math.hypot(slab.quat[0], slab.quat[1], slab.quat[2], slab.quat[3]);
      expect(qLen).toBeCloseTo(1, 5);

      // Spawns above local terrain surface
      const groundZ = hf.sampleHeight(slab.pos[0], slab.pos[1]);
      expect(slab.pos[2]).toBeGreaterThan(groundZ);

      // Upward + outward launch velocity and non-zero tumble spin
      expect(slab.vel[2]).toBeGreaterThan(1.0);
      const radialDot =
        (slab.pos[0] - 4) * slab.vel[0] + (slab.pos[1] - -6) * slab.vel[1];
      expect(radialDot).toBeGreaterThan(0);
      expect(Math.hypot(slab.angVel[0], slab.angVel[1], slab.angVel[2])).toBeGreaterThan(0);
    }
    expect(hullSlabs).toBeGreaterThan(0);
    expect(obbSlabs).toBeGreaterThan(0);
  });

  it('raises smooth rubble mounds and resets cleanly with version tracking', () => {
    const hf = new DeformableHeightfield();
    const bounds = hf.raiseMound(-10, 12, 8, 2.5);

    expect(hf.version).toBe(1);
    expect(bounds).toEqual([-18, 4, -2, 20]);
    expect(hf.sampleHeight(-10, 12)).toBeGreaterThan(2.45);
    expect(hf.sampleHeight(-10, 12)).toBeLessThanOrEqual(2.5);
    expect(hf.sampleHeight(-10 + 4, 12)).toBeGreaterThan(1.0);
    expect(hf.sampleHeight(-10 + 4, 12)).toBeLessThan(2.5);
    expect(hf.sampleHeight(-10 + 9, 12)).toBe(0);

    // Exact vertex center gives exact +height
    const vx = -64 + 100 * hf.cellSizeX;
    const vy = -64 + 100 * hf.cellSizeY;
    hf.raiseMound(vx, vy, 6, 1.8);
    expect(hf.sampleHeight(vx, vy)).toBeCloseTo(1.8, 5);

    // Reset clears heights and increments version
    hf.reset();
    expect(hf.version).toBe(3);
    expect(hf.sampleHeight(-10, 12)).toBe(0);
    for (let i = 0; i < hf.heights.length; i++) {
      expect(hf.heights[i]).toBe(0);
    }
  });
});
