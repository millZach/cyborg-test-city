import { describe, expect, it } from 'vitest';
import { FRAGMENT_LAYOUTS, FRAGMENT_NODES, cutList, layoutLeaves } from '../src/destruction/fragment-layout.ts';
import { GENERIC_HULL_COUNT, buildKitHullLibrary, kitFragmentShape, turnedNominal } from '../src/destruction/kit-fragments.ts';
import { HULL_GPU_LIMITS, buildFragmentCell, buildHullLibrary } from '../src/physics/shapes.ts';
import { KIT_NODES, turnQuarter } from '../src/render/building-kit.ts';

describe('authored kit fragment layouts', () => {
  it('match the kit nodes they break', () => {
    for (const node of FRAGMENT_NODES) {
      expect(FRAGMENT_LAYOUTS[node].nominal).toEqual(KIT_NODES[node].nominal);
    }
  });

  it('tile each part exactly with a handful of real-sized pieces', () => {
    for (const node of FRAGMENT_NODES) {
      const layout = FRAGMENT_LAYOUTS[node];
      const leaves = layoutLeaves(layout);
      expect(leaves.length).toBeGreaterThanOrEqual(3);
      expect(leaves.length).toBeLessThanOrEqual(6);
      const box = 8 * layout.nominal[0] * layout.nominal[1] * layout.nominal[2];
      let sum = 0;
      for (const leaf of leaves) {
        const cell = buildFragmentCell(1, layout.nominal, leaf.planes);
        expect(cell.volume / box).toBeGreaterThan(0.015);
        sum += cell.volume;
      }
      expect(sum / box).toBeCloseTo(1, 6);
      // Every path names cuts that exist.
      const cuts = cutList(layout);
      for (const leaf of leaves) for (const p of leaf.path) expect(p.cut).toBeLessThan(cuts.length);
    }
  });
});

describe('kit fragment hull library', () => {
  const lib = buildKitHullLibrary();

  it('keeps the 12 random hulls first and unchanged', () => {
    const generic = buildHullLibrary(12, 42);
    expect(lib.hulls.genericCount).toBe(GENERIC_HULL_COUNT);
    for (let i = 0; i < GENERIC_HULL_COUNT; i++) {
      expect(lib.hulls.templates[i].verts).toEqual(generic.templates[i].verts);
    }
    expect(Array.from(lib.hulls.headers.slice(0, 13 * 4))).toEqual(Array.from(generic.headers));
  });

  it('fits every fragment within what the GPU narrowphase reads', () => {
    for (const shape of lib.shapes) {
      const t = lib.hulls.templates[shape.shapeId - 1];
      expect(t.id).toBe(shape.shapeId);
      expect(t.faces.length).toBeLessThanOrEqual(HULL_GPU_LIMITS.faces);
      expect(t.verts.length).toBeLessThanOrEqual(HULL_GPU_LIMITS.verts);
      for (const f of t.faces) {
        expect(f.verts.length).toBeLessThanOrEqual(HULL_GPU_LIMITS.faceVerts);
        // Convex: every vertex inside every face plane.
        for (const v of t.verts) expect(f.normal[0] * v[0] + f.normal[1] * v[1] + f.normal[2] * v[2]).toBeLessThanOrEqual(f.dist + 1e-6);
      }
      // Within the unit box the broadphase assumes (half extents x 1.05).
      for (const v of t.verts) for (const c of v) expect(Math.abs(c)).toBeLessThanOrEqual(1 + 1e-9);
      expect(t.unitVolume).toBeGreaterThan(0);
      expect(t.unitInertia.every((x) => x > 0)).toBe(true);
    }
  });

  it('turns each set with its wall: same pieces, centres turned', () => {
    for (const node of FRAGMENT_NODES) {
      const [q0, q1, q2, q3] = lib.sets[node];
      q0.forEach((s, i) => {
        for (const [q, set] of [[1, q1], [2, q2], [3, q3]] as const) {
          const t = set[i];
          expect(t.share).toBeCloseTo(s.share, 9);
          const [x, y] = turnQuarter(s.com[0], s.com[1], q);
          expect(t.com[0]).toBeCloseTo(x, 9);
          expect(t.com[1]).toBeCloseTo(y, 9);
          expect(t.com[2]).toBeCloseTo(s.com[2], 9);
        }
      });
      const n = FRAGMENT_LAYOUTS[node].nominal;
      expect(turnedNominal(n, 1)).toEqual([n[1], n[0], n[2]]);
    }
  });

  it('maps shape ids back to their fragment', () => {
    expect(kitFragmentShape(lib, 3)).toBeNull();
    const last = lib.shapes[lib.shapes.length - 1];
    expect(kitFragmentShape(lib, last.shapeId)).toBe(last);
  });
});
