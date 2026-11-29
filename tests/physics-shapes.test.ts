import { describe, expect, it } from 'vitest';
import { buildHullLibrary, computeBodyInvInertia } from '../src/physics/shapes.ts';
import { SHAPE_OBB, type Vec3 } from '../src/physics/types.ts';

function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function len(a: Vec3): number {
  return Math.hypot(a[0], a[1], a[2]);
}

describe('Voronoi convex hull library (shapes.ts)', () => {
  const lib = buildHullLibrary(12, 42);

  it('generates 12 deterministic, distinct templates with ids 1..12', () => {
    expect(lib.templates).toHaveLength(12);
    for (let i = 0; i < lib.templates.length; i++) {
      expect(lib.templates[i].id).toBe(i + 1);
    }

    // Determinism check with identical seed
    const lib2 = buildHullLibrary(12, 42);
    expect(Array.from(lib2.verts)).toEqual(Array.from(lib.verts));
    expect(Array.from(lib2.facePlanes)).toEqual(Array.from(lib.facePlanes));

    // Templates should be geometrically distinct from one another
    const volumes = new Set(lib.templates.map((t) => t.unitVolume.toFixed(4)));
    expect(volumes.size).toBeGreaterThanOrEqual(10);
  });

  it('enforces 8-12 planar convex faces with unit outward normals on every template', () => {
    for (const tpl of lib.templates) {
      expect(tpl.faces.length).toBeGreaterThanOrEqual(8);
      expect(tpl.faces.length).toBeLessThanOrEqual(12);

      for (const face of tpl.faces) {
        expect(face.verts.length).toBeGreaterThanOrEqual(3);
        expect(len(face.normal)).toBeCloseTo(1.0, 5);
        expect(face.dist).toBeGreaterThan(0);

        // Planarity: every vertex of the face lies on the face plane
        for (const vi of face.verts) {
          const d = dot(face.normal, tpl.verts[vi]);
          expect(Math.abs(d - face.dist)).toBeLessThanOrEqual(1e-4);
        }

        // Convexity: every vertex of the hull is on or behind the face plane
        for (const v of tpl.verts) {
          expect(dot(face.normal, v)).toBeLessThanOrEqual(face.dist + 1e-4);
        }
      }
    }
  });

  it('produces watertight 2-manifold topology (Euler V-E+F=2) and outward CCW triIndices', () => {
    for (const tpl of lib.templates) {
      const halfEdges = new Set<string>();
      let expectedTris = 0;

      for (const face of tpl.faces) {
        expectedTris += face.verts.length - 2;
        for (let i = 0; i < face.verts.length; i++) {
          const a = face.verts[i];
          const b = face.verts[(i + 1) % face.verts.length];
          expect(a).toBeGreaterThanOrEqual(0);
          expect(a).toBeLessThan(tpl.verts.length);
          const key = `${a}:${b}`;
          expect(halfEdges.has(key)).toBe(false);
          halfEdges.add(key);
        }
      }

      // Every directed half-edge has an opposite twin
      for (const key of halfEdges) {
        const [a, b] = key.split(':');
        expect(halfEdges.has(`${b}:${a}`)).toBe(true);
      }

      const V = tpl.verts.length;
      const E = halfEdges.size / 2;
      const F = tpl.faces.length;
      expect(V - E + F).toBe(2);

      // Triangulated indices match fan triangulation and point outward CCW
      expect(tpl.triIndices).toBeInstanceOf(Uint16Array);
      expect(tpl.triIndices.length).toBe(expectedTris * 3);

      for (let t = 0; t < tpl.triIndices.length; t += 3) {
        const v0 = tpl.verts[tpl.triIndices[t]];
        const v1 = tpl.verts[tpl.triIndices[t + 1]];
        const v2 = tpl.verts[tpl.triIndices[t + 2]];
        const triN = cross(sub(v1, v0), sub(v2, v0));
        expect(len(triN)).toBeGreaterThan(1e-5);
        // Outward: signed tetrahedron volume relative to origin (COM inside hull) is positive
        expect(dot(v0, triN)).toBeGreaterThan(0);
      }
    }
  });

  it('centers vertices at volumetric COM, normalizes boundingRadius <= 1.0, and computes accurate principal inertia', () => {
    for (const tpl of lib.templates) {
      let vol = 0;
      let cx = 0;
      let cy = 0;
      let cz = 0;
      let cxy = 0;
      let cxz = 0;
      let cyz = 0;

      for (let t = 0; t < tpl.triIndices.length; t += 3) {
        const a = tpl.verts[tpl.triIndices[t]];
        const b = tpl.verts[tpl.triIndices[t + 1]];
        const c = tpl.verts[tpl.triIndices[t + 2]];
        const tetVol = dot(a, cross(b, c)) / 6;
        vol += tetVol;
        cx += tetVol * (a[0] + b[0] + c[0]) * 0.25;
        cy += tetVol * (a[1] + b[1] + c[1]) * 0.25;
        cz += tetVol * (a[2] + b[2] + c[2]) * 0.25;

        const w = tetVol / 20;
        cxy +=
          w *
          (2 * (a[0] * a[1] + b[0] * b[1] + c[0] * c[1]) +
            a[0] * b[1] +
            b[0] * a[1] +
            a[0] * c[1] +
            c[0] * a[1] +
            b[0] * c[1] +
            c[0] * b[1]);
        cxz +=
          w *
          (2 * (a[0] * a[2] + b[0] * b[2] + c[0] * c[2]) +
            a[0] * b[2] +
            b[0] * a[2] +
            a[0] * c[2] +
            c[0] * a[2] +
            b[0] * c[2] +
            c[0] * b[2]);
        cyz +=
          w *
          (2 * (a[1] * a[2] + b[1] * b[2] + c[1] * c[2]) +
            a[1] * b[2] +
            b[1] * a[2] +
            a[1] * c[2] +
            c[1] * a[2] +
            b[1] * c[2] +
            c[1] * b[2]);
      }

      expect(vol).toBeGreaterThan(0.15);
      expect(tpl.unitVolume).toBeCloseTo(vol, 5);

      // COM at origin
      expect(Math.hypot(cx / vol, cy / vol, cz / vol)).toBeLessThan(1e-5);

      // Principal-inertia alignment (off-diagonal products near 0)
      expect(Math.abs(cxy / vol)).toBeLessThan(1e-5);
      expect(Math.abs(cxz / vol)).toBeLessThan(1e-5);
      expect(Math.abs(cyz / vol)).toBeLessThan(1e-5);

      // Bounding radius <= 1.0 and matches vertex max distance
      let maxR = 0;
      for (const v of tpl.verts) {
        maxR = Math.max(maxR, len(v));
      }
      expect(tpl.boundingRadius).toBeCloseTo(maxR, 6);
      expect(tpl.boundingRadius).toBeLessThanOrEqual(1.0);
      expect(tpl.boundingRadius).toBeGreaterThan(0.95);

      // Positive diagonal unit inertia obeying triangle inequality Ix + Iy > Iz etc.
      const [ix, iy, iz] = tpl.unitInertia;
      expect(ix).toBeGreaterThan(0);
      expect(iy).toBeGreaterThan(0);
      expect(iz).toBeGreaterThan(0);
      expect(ix + iy).toBeGreaterThan(iz);
      expect(ix + iz).toBeGreaterThan(iy);
      expect(iy + iz).toBeGreaterThan(ix);
    }
  });

  it('packs flat GPU buffers cleanly with slot 0 reserved for OBB and valid index bounds', () => {
    expect(lib.headers).toBeInstanceOf(Uint32Array);
    expect(lib.headers.length).toBe((lib.templates.length + 1) * 4);
    expect(Array.from(lib.headers.slice(0, 4))).toEqual([0, 0, 0, 0]);

    const totalVerts = lib.verts.length / 4;
    const totalFaces = lib.facePlanes.length / 4;
    expect(lib.faceMeta.length).toBe(totalFaces * 4);

    for (const tpl of lib.templates) {
      const hOff = tpl.id * 4;
      const vertOff = lib.headers[hOff + 0];
      const vertCount = lib.headers[hOff + 1];
      const faceOff = lib.headers[hOff + 2];
      const faceCount = lib.headers[hOff + 3];

      expect(vertCount).toBe(tpl.verts.length);
      expect(faceCount).toBe(tpl.faces.length);
      expect(vertOff + vertCount).toBeLessThanOrEqual(totalVerts);
      expect(faceOff + faceCount).toBeLessThanOrEqual(totalFaces);

      for (let vi = 0; vi < vertCount; vi++) {
        const base = (vertOff + vi) * 4;
        expect(lib.verts[base + 0]).toBeCloseTo(tpl.verts[vi][0], 5);
        expect(lib.verts[base + 1]).toBeCloseTo(tpl.verts[vi][1], 5);
        expect(lib.verts[base + 2]).toBeCloseTo(tpl.verts[vi][2], 5);
        expect(lib.verts[base + 3]).toBe(0);
      }

      for (let fi = 0; fi < faceCount; fi++) {
        const pBase = (faceOff + fi) * 4;
        const face = tpl.faces[fi];
        expect(lib.facePlanes[pBase + 0]).toBeCloseTo(face.normal[0], 5);
        expect(lib.facePlanes[pBase + 1]).toBeCloseTo(face.normal[1], 5);
        expect(lib.facePlanes[pBase + 2]).toBeCloseTo(face.normal[2], 5);
        expect(lib.facePlanes[pBase + 3]).toBeCloseTo(face.dist, 5);

        const idxOff = lib.faceMeta[pBase + 0];
        const idxCount = lib.faceMeta[pBase + 1];
        expect(idxCount).toBe(face.verts.length);
        expect(idxOff + idxCount).toBeLessThanOrEqual(lib.faceVertIndices.length);

        for (let k = 0; k < idxCount; k++) {
          const localIdx = lib.faceVertIndices[idxOff + k];
          expect(localIdx).toBe(face.verts[k]);
          expect(localIdx).toBeGreaterThanOrEqual(0);
          expect(localIdx).toBeLessThan(vertCount);
        }
      }
    }
  });

  it('computes exact inverse inertia for static bodies, OBBs, and scaled hulls', () => {
    // Static body (mass <= 0)
    expect(computeBodyInvInertia([1, 1, 1], 0, SHAPE_OBB, lib)).toEqual([0, 0, 0]);
    expect(computeBodyInvInertia([1, 1, 1], -5, 1, lib)).toEqual([0, 0, 0]);

    // OBB: mass = 6, halfExtents = [1, 2, 3] => Ix = (6/3)*(4+9) = 26, Iy = 2*(1+9) = 20, Iz = 2*(1+4) = 10
    const obbInvI = computeBodyInvInertia([1, 2, 3], 6, SHAPE_OBB, lib);
    expect(obbInvI[0]).toBeCloseTo(1 / 26, 6);
    expect(obbInvI[1]).toBeCloseTo(1 / 20, 6);
    expect(obbInvI[2]).toBeCloseTo(1 / 10, 6);

    // Uniformly scaled Voronoi hull: I = mass * s^2 * unitInertia
    const tpl = lib.templates[0];
    const mass = 3.5;
    const scale = 2.0;
    const hullInvI = computeBodyInvInertia([scale, scale, scale], mass, tpl.id, lib);
    expect(hullInvI[0]).toBeCloseTo(1 / (mass * scale * scale * tpl.unitInertia[0]), 5);
    expect(hullInvI[1]).toBeCloseTo(1 / (mass * scale * scale * tpl.unitInertia[1]), 5);
    expect(hullInvI[2]).toBeCloseTo(1 / (mass * scale * scale * tpl.unitInertia[2]), 5);

    // Non-uniform flat slab: spinning about Z has largest inertia (smallest invI_z)
    const slabInvI = computeBodyInvInertia([1.2, 1.1, 0.12], 2.0, tpl.id, lib);
    expect(slabInvI[0]).toBeGreaterThan(slabInvI[2]);
    expect(slabInvI[1]).toBeGreaterThan(slabInvI[2]);
  });
});
