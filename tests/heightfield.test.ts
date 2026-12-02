import { describe, expect, it } from 'vitest';
import { Quaternion, Vector3 } from 'three';
import {
  buildCraterGravel,
  DEFAULT_HEIGHTFIELD,
  DeformableHeightfield,
} from '../src/physics/heightfield.ts';
import { buildHullLibrary } from '../src/physics/shapes.ts';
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

  it.each([
    { extent: 64, x: 0, y: 0, radius: 10, depth: 4.5 },
    { extent: 112, x: 24, y: -36, radius: 8, depth: 3.6 },
  ])('cuts an uneven outline and leaves open sectors between raised rim sections ($extent m extent)', ({ extent, x, y, radius, depth }) => {
    const hf = new DeformableHeightfield({ width: 256, height: 256, extent });
    hf.carveCrater(x, y, radius, depth, { slabCount: 0 });

    const outline: number[] = [];
    const rims: number[] = [];
    for (let i = 0; i < 72; i++) {
      const angle = i / 72 * Math.PI * 2;
      let edge = 0;
      let rim = 0;
      for (let u = 0.5; u <= 1.46; u += 0.02) {
        const z = hf.sampleHeight(x + Math.cos(angle) * radius * u, y + Math.sin(angle) * radius * u);
        if (z < -depth * 0.04) edge = u;
        rim = Math.max(rim, z);
      }
      outline.push(edge);
      rims.push(rim);
    }

    expect(Math.max(...outline) - Math.min(...outline)).toBeGreaterThan(0.25);
    expect(rims.filter((z) => z < depth * 0.02).length).toBeGreaterThan(9);
    expect(rims.filter((z) => z > depth * 0.13).length).toBeGreaterThan(9);

    // At a cell center the rendered triangle averages the diagonal vertices, while collision
    // averages all four corner heights. Sharp features must stay resolvable on both grids.
    const { width, height } = hf.config;
    let maxHeightError = 0;
    for (let iy = 0; iy < height - 1; iy++) {
      for (let ix = 0; ix < width - 1; ix++) {
        const i = iy * width + ix;
        const h = hf.heights;
        const heightError = Math.abs(h[i] + h[i + width + 1] - h[i + 1] - h[i + width]) / 4;
        maxHeightError = Math.max(maxHeightError, heightError);
      }
    }
    expect(maxHeightError).toBeLessThan(depth * 0.034);
  });

  it('ejects rigid rubble in uneven groups with a clear gap around the crater', () => {
    const hf = new DeformableHeightfield();
    const { slabs } = hf.carveCrater(0, 0, 10, 4.5);
    const angles = slabs.map(({ pos }) => Math.atan2(pos[1], pos[0])).sort((a, b) => a - b);
    const gaps = angles.map((a, i) =>
      i === angles.length - 1 ? angles[0] + Math.PI * 2 - a : angles[i + 1] - a,
    );
    expect(Math.max(...gaps)).toBeGreaterThan(Math.PI / 3.5);

    const repeat = new DeformableHeightfield();
    expect(repeat.carveCrater(0, 0, 10, 4.5).slabs).toEqual(slabs);
    expect(repeat.heights).toEqual(hf.heights);
  });

  it('launches rotated slabs clear of the steep sandbox bowl wall and keeps flat launches at their original heights', () => {
    const hf = new DeformableHeightfield();
    const hullTemplates = buildHullLibrary(12, 42).templates;
    const { slabs } = hf.carveCrater(0, 0, 10, 4.5, { hullTemplates });
    const boxPoints = [-1, 1].flatMap(x => [-1, 1].flatMap(y => [-1, 1].map(z => [x, y, z])));
    boxPoints.push([-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]);
    let minimumClearance = Infinity;
    for (const { pos, quat, halfExtents, shapeId } of slabs) {
      const rotation = new Quaternion(...quat);
      const scale = new Vector3(...halfExtents);
      const center = new Vector3(...pos);
      const probes = shapeId === 0 ? boxPoints : hullTemplates[shapeId - 1].verts;
      for (const [x, y, z] of probes) {
        const p = new Vector3(x, y, z).multiply(scale).applyQuaternion(rotation).add(center);
        minimumClearance = Math.min(minimumClearance, p.z - hf.sampleHeight(p.x, p.y));
      }
    }
    expect(Number.isFinite(minimumClearance)).toBe(true);
    expect(minimumClearance).toBeGreaterThan(0.019);

    const { slabs: flatSlabs } = hf.carveCrater(88, 0, 10, 4.5, { hullTemplates });
    for (const { pos, quat: [qx, qy, qz, qw], halfExtents: [hx, hy, hz] } of flatSlabs) {
      const tiltSine = 2 * Math.hypot(qx, qy) * Math.hypot(qz, qw);
      const originalLift = Math.hypot(hx, hy) * tiltSine + hz;
      expect(pos[2] - originalLift).toBeGreaterThanOrEqual(0.2);
      expect(pos[2] - originalLift).toBeLessThanOrEqual(0.58);
    }
  });

  it('tracks the edited surface with gravel on repeat impacts and leaves exterior ground level', () => {
    const hf = new DeformableHeightfield({ width: 65, height: 65, extent: 32 });
    hf.raiseMound(27, 0, 10, 2.5);
    expect(hf.sampleHeight(32, 0)).toBe(0);

    hf.carveCrater(28, 0, 8, 3.8);
    const repeat = hf.carveCrater(28, 0, 8, 3.8);
    expect(repeat.dirtyBounds[2]).toBe(32);
    expect(repeat.minZ).toBeLessThan(-4);
    expect(hf.sampleHeight(31, 0)).toBeLessThan(-0.5);
    expect(hf.sampleHeight(32, 0)).toBe(0);
    expect(hf.sampleHeight(45, 0)).toBe(0);

    const gravel = buildCraterGravel(hf, repeat.slabs, 64, 7);
    expect(gravel).toHaveLength(64);
    expect(gravel.some(({ pos }) => pos[2] < -0.5)).toBe(true);
    for (const { pos: [x, y, z], size } of gravel) {
      const groundZ = hf.sampleHeight(x, y);
      expect(z - groundZ).toBeGreaterThan(size);
      expect(z - groundZ).toBeLessThan(size + 0.32);
      expect(repeat.slabs.some(({ pos }) => Math.hypot(x - pos[0], y - pos[1]) < 2.3)).toBe(true);
    }

    const before = hf.heights.slice();
    const outside = hf.carveCrater(52, 0, 8, 3.8);
    expect(outside.minZ).toBe(0);
    expect(outside.dirtyBounds[0]).toBe(32);
    expect(outside.dirtyBounds[2]).toBe(32);
    expect(outside.slabs.every(({ pos }) => pos[0] > 32)).toBe(true);
    expect(buildCraterGravel(hf, outside.slabs, 64, 7).every(({ pos }) => pos[0] > 32 && pos[2] > 0)).toBe(true);
    expect(hf.heights).toEqual(before);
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
