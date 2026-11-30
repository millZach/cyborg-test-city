// Voronoi-style 3D convex hull library (8-12 planar faces per hull) with
// exact Sutherland-Hodgman half-space clipping, signed-tetrahedron mass properties,
// principal-axis alignment, and GPU-ready flat buffer packing.

import {
  SHAPE_OBB,
  type ConvexHullTemplate,
  type HullFace,
  type PackedHullLibrary,
  type Vec3,
} from './types.ts';

// ---------------------------------------------------------------------------
// Deterministic PRNG (Mulberry32)
// ---------------------------------------------------------------------------
function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------------------------------------------------------------------------
// Minimal 3D vector helpers
// ---------------------------------------------------------------------------
function v3Sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function v3Scale(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}

function v3Dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function v3Cross(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function v3Len(a: Vec3): number {
  return Math.hypot(a[0], a[1], a[2]);
}

function v3DistSq(a: Vec3, b: Vec3): number {
  const dx = a[0] - b[0];
  const dy = a[1] - b[1];
  const dz = a[2] - b[2];
  return dx * dx + dy * dy + dz * dz;
}

function v3Normalize(a: Vec3): Vec3 {
  const len = Math.hypot(a[0], a[1], a[2]);
  if (len < 1e-12) return [0, 0, 1];
  return [a[0] / len, a[1] / len, a[2] / len];
}

function v3Lerp(a: Vec3, b: Vec3, t: number): Vec3 {
  return [
    a[0] + (b[0] - a[0]) * t,
    a[1] + (b[1] - a[1]) * t,
    a[2] + (b[2] - a[2]) * t,
  ];
}

function randomRotationMatrix(rng: () => number): [Vec3, Vec3, Vec3] {
  // Shoemake uniform random unit quaternion -> 3x3 orthogonal matrix (det = +1)
  const u1 = rng();
  const u2 = rng() * Math.PI * 2;
  const u3 = rng() * Math.PI * 2;
  const r1 = Math.sqrt(1 - u1);
  const r2 = Math.sqrt(u1);
  const qx = r1 * Math.sin(u2);
  const qy = r1 * Math.cos(u2);
  const qz = r2 * Math.sin(u3);
  const qw = r2 * Math.cos(u3);

  const xx = qx * qx;
  const yy = qy * qy;
  const zz = qz * qz;
  const xy = qx * qy;
  const xz = qx * qz;
  const yz = qy * qz;
  const wx = qw * qx;
  const wy = qw * qy;
  const wz = qw * qz;

  return [
    [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)],
    [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)],
    [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)],
  ];
}

function mat3MulVec(m: [Vec3, Vec3, Vec3], v: Vec3): Vec3 {
  return [v3Dot(m[0], v), v3Dot(m[1], v), v3Dot(m[2], v)];
}

// ---------------------------------------------------------------------------
// 3D Half-Space Clipping (Sutherland-Hodgman Polyhedron Intersection)
// ---------------------------------------------------------------------------
interface ClipFace {
  normal: Vec3;
  dist: number;
  poly: Vec3[];
  fromBox: boolean;
}

function createInitialBox(halfExtent: number | Vec3): ClipFace[] {
  const [a, b, c] = typeof halfExtent === 'number' ? [halfExtent, halfExtent, halfExtent] : halfExtent;
  return [
    { normal: [1, 0, 0], dist: a, poly: [[a, -b, -c], [a, b, -c], [a, b, c], [a, -b, c]], fromBox: true },
    { normal: [-1, 0, 0], dist: a, poly: [[-a, -b, -c], [-a, -b, c], [-a, b, c], [-a, b, -c]], fromBox: true },
    { normal: [0, 1, 0], dist: b, poly: [[-a, b, -c], [-a, b, c], [a, b, c], [a, b, -c]], fromBox: true },
    { normal: [0, -1, 0], dist: b, poly: [[-a, -b, -c], [a, -b, -c], [a, -b, c], [-a, -b, c]], fromBox: true },
    { normal: [0, 0, 1], dist: c, poly: [[-a, -b, c], [a, -b, c], [a, b, c], [-a, b, c]], fromBox: true },
    { normal: [0, 0, -1], dist: c, poly: [[-a, -b, -c], [-a, b, -c], [a, b, -c], [a, -b, -c]], fromBox: true },
  ];
}

function polygonArea(poly: Vec3[]): number {
  if (poly.length < 3) return 0;
  const p0 = poly[0];
  let ax = 0;
  let ay = 0;
  let az = 0;
  for (let i = 1; i < poly.length - 1; i++) {
    const e1 = v3Sub(poly[i], p0);
    const e2 = v3Sub(poly[i + 1], p0);
    const c = v3Cross(e1, e2);
    ax += c[0];
    ay += c[1];
    az += c[2];
  }
  return 0.5 * Math.hypot(ax, ay, az);
}

function dedupePolygon(poly: Vec3[], tolSq: number): Vec3[] {
  const out: Vec3[] = [];
  for (let i = 0; i < poly.length; i++) {
    const p = poly[i];
    if (out.length === 0 || v3DistSq(out[out.length - 1], p) > tolSq) {
      out.push(p);
    }
  }
  while (out.length > 1 && v3DistSq(out[0], out[out.length - 1]) <= tolSq) {
    out.pop();
  }
  return out;
}

function buildOrthonormalBasis(n: Vec3): [Vec3, Vec3] {
  const helper: Vec3 = Math.abs(n[0]) < 0.8 ? [1, 0, 0] : [0, 1, 0];
  const u = v3Normalize(v3Cross(helper, n));
  const v = v3Cross(n, u); // cross(u, v) = n
  return [u, v];
}

function clipPolyhedronByPlane(
  faces: ClipFace[],
  planeNormal: Vec3,
  planeDist: number,
): ClipFace[] {
  const EPS = 1e-7;
  const DEDUPE_SQ = 1e-10;
  const nextFaces: ClipFace[] = [];
  const capPoints: Vec3[] = [];

  for (let fi = 0; fi < faces.length; fi++) {
    const face = faces[fi];
    const poly = face.poly;
    const n = poly.length;
    if (n < 3) continue;

    const dists = new Float64Array(n);
    let hasInside = false;
    let hasOutside = false;
    for (let i = 0; i < n; i++) {
      const d = v3Dot(planeNormal, poly[i]) - planeDist;
      dists[i] = d;
      if (d < -EPS) hasInside = true;
      else if (d > EPS) hasOutside = true;
    }

    if (!hasOutside) {
      // Entire face lies inside or on the clipping plane.
      nextFaces.push(face);
      for (let i = 0; i < n; i++) {
        if (Math.abs(dists[i]) <= EPS) {
          capPoints.push(poly[i]);
        }
      }
      continue;
    }

    if (!hasInside) {
      // Entire face lies outside (or coplanar with) the clipping plane.
      for (let i = 0; i < n; i++) {
        if (Math.abs(dists[i]) <= EPS) {
          capPoints.push(poly[i]);
        }
      }
      continue;
    }

    // Face straddles the clipping plane: Sutherland-Hodgman polygon clip.
    const clipped: Vec3[] = [];
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n;
      const a = poly[i];
      const b = poly[j];
      const da = dists[i];
      const db = dists[j];

      const aOut = da > EPS;
      const bOut = db > EPS;

      if (!aOut) {
        clipped.push(a);
        if (Math.abs(da) <= EPS) {
          capPoints.push(a);
        }
        if (bOut) {
          const t = da / (da - db);
          const p = v3Lerp(a, b, t);
          clipped.push(p);
          capPoints.push(p);
        }
      } else if (!bOut) {
        const t = da / (da - db);
        const p = v3Lerp(a, b, t);
        clipped.push(p);
        capPoints.push(p);
      }
    }

    const cleaned = dedupePolygon(clipped, DEDUPE_SQ);
    if (cleaned.length >= 3 && polygonArea(cleaned) > 1e-8) {
      nextFaces.push({
        normal: face.normal,
        dist: face.dist,
        poly: cleaned,
        fromBox: face.fromBox,
      });
    }
  }

  // Deduplicate cap vertices and order them CCW around planeNormal.
  const uniqueCap: Vec3[] = [];
  const CAP_MERGE_SQ = 1e-8;
  for (let i = 0; i < capPoints.length; i++) {
    const p = capPoints[i];
    let duplicate = false;
    for (let j = 0; j < uniqueCap.length; j++) {
      if (v3DistSq(p, uniqueCap[j]) <= CAP_MERGE_SQ) {
        duplicate = true;
        break;
      }
    }
    if (!duplicate) uniqueCap.push(p);
  }

  if (uniqueCap.length >= 3) {
    let cx = 0;
    let cy = 0;
    let cz = 0;
    for (let i = 0; i < uniqueCap.length; i++) {
      cx += uniqueCap[i][0];
      cy += uniqueCap[i][1];
      cz += uniqueCap[i][2];
    }
    const inv = 1 / uniqueCap.length;
    const centroid: Vec3 = [cx * inv, cy * inv, cz * inv];
    const [u, v] = buildOrthonormalBasis(planeNormal);

    const withAngles = uniqueCap.map((p) => {
      const rel = v3Sub(p, centroid);
      return { p, angle: Math.atan2(v3Dot(rel, v), v3Dot(rel, u)) };
    });
    withAngles.sort((a, b) => a.angle - b.angle);

    // Strip any near-collinear points on the cap boundary.
    const sorted = withAngles.map((item) => item.p);
    const filtered: Vec3[] = [];
    for (let i = 0; i < sorted.length; i++) {
      const prev = sorted[(i + sorted.length - 1) % sorted.length];
      const curr = sorted[i];
      const next = sorted[(i + 1) % sorted.length];
      const e1 = v3Sub(curr, prev);
      const e2 = v3Sub(next, curr);
      if (v3Len(v3Cross(e1, e2)) > 1e-9) {
        filtered.push(curr);
      }
    }

    if (filtered.length >= 3 && polygonArea(filtered) > 1e-8) {
      nextFaces.push({
        normal: planeNormal,
        dist: planeDist,
        poly: filtered,
        fromBox: false,
      });
    }
  }

  return nextFaces;
}

// ---------------------------------------------------------------------------
// Jacobi Eigendecomposition for 3x3 Real Symmetric Matrix
// ---------------------------------------------------------------------------
function jacobiEigen3x3(mat: [Vec3, Vec3, Vec3]): {
  eigenvalues: Vec3;
  eigenvectors: [Vec3, Vec3, Vec3]; // columns are unit eigenvectors (det = +1)
} {
  const a: [Vec3, Vec3, Vec3] = [
    [mat[0][0], mat[0][1], mat[0][2]],
    [mat[1][0], mat[1][1], mat[1][2]],
    [mat[2][0], mat[2][1], mat[2][2]],
  ];
  const v: [Vec3, Vec3, Vec3] = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];

  for (let sweep = 0; sweep < 25; sweep++) {
    // Pick largest off-diagonal element among (0,1), (0,2), (1,2).
    let p = 0;
    let q = 1;
    let maxOff = Math.abs(a[0][1]);
    if (Math.abs(a[0][2]) > maxOff) {
      maxOff = Math.abs(a[0][2]);
      p = 0;
      q = 2;
    }
    if (Math.abs(a[1][2]) > maxOff) {
      maxOff = Math.abs(a[1][2]);
      p = 1;
      q = 2;
    }
    if (maxOff < 1e-13) break;

    const app = a[p][p];
    const aqq = a[q][q];
    const apq = a[p][q];
    const tau = (aqq - app) / (2 * apq);
    const t =
      tau >= 0
        ? 1 / (tau + Math.sqrt(1 + tau * tau))
        : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;

    // Rotate A -> J^T A J
    for (let k = 0; k < 3; k++) {
      if (k !== p && k !== q) {
        const akp = a[k][p];
        const akq = a[k][q];
        a[k][p] = c * akp - s * akq;
        a[p][k] = a[k][p];
        a[k][q] = s * akp + c * akq;
        a[q][k] = a[k][q];
      }
    }
    a[p][p] = c * c * app - 2 * s * c * apq + s * s * aqq;
    a[q][q] = s * s * app + 2 * s * c * apq + c * c * aqq;
    a[p][q] = 0;
    a[q][p] = 0;

    // Accumulate eigenvectors V <- V J
    for (let k = 0; k < 3; k++) {
      const vkp = v[k][p];
      const vkq = v[k][q];
      v[k][p] = c * vkp - s * vkq;
      v[k][q] = s * vkp + c * vkq;
    }
  }

  // Extract column vectors and ensure right-handed basis (det = +1).
  const e0: Vec3 = v3Normalize([v[0][0], v[1][0], v[2][0]]);
  const e1: Vec3 = v3Normalize([v[0][1], v[1][1], v[2][1]]);
  let e2: Vec3 = v3Normalize([v[0][2], v[1][2], v[2][2]]);
  if (v3Dot(e0, v3Cross(e1, e2)) < 0) {
    e2 = [-e2[0], -e2[1], -e2[2]];
  }

  return {
    eigenvalues: [a[0][0], a[1][1], a[2][2]],
    eigenvectors: [e0, e1, e2],
  };
}

// ---------------------------------------------------------------------------
// Volumetric Mass Properties (Signed Tetrahedra)
// ---------------------------------------------------------------------------
function computeVolumeAndCom(
  verts: Vec3[],
  faces: HullFace[],
): { volume: number; com: Vec3 } {
  let vol = 0;
  let cx = 0;
  let cy = 0;
  let cz = 0;

  for (let fi = 0; fi < faces.length; fi++) {
    const f = faces[fi].verts;
    const v0 = verts[f[0]];
    for (let i = 1; i < f.length - 1; i++) {
      const v1 = verts[f[i]];
      const v2 = verts[f[i + 1]];
      const tetVol = v3Dot(v0, v3Cross(v1, v2)) / 6;
      vol += tetVol;
      cx += tetVol * (v0[0] + v1[0] + v2[0]) * 0.25;
      cy += tetVol * (v0[1] + v1[1] + v2[1]) * 0.25;
      cz += tetVol * (v0[2] + v1[2] + v2[2]) * 0.25;
    }
  }

  if (vol <= 1e-12) {
    return { volume: 0, com: [0, 0, 0] };
  }
  return { volume: vol, com: [cx / vol, cy / vol, cz / vol] };
}

function computeUnitMassInertiaTensor(
  verts: Vec3[],
  faces: HullFace[],
  totalVolume: number,
): [Vec3, Vec3, Vec3] {
  // Covariance C_ij = integral(x_i * x_j dm) for unit total mass (rho = 1 / V).
  let cxx = 0;
  let cyy = 0;
  let czz = 0;
  let cxy = 0;
  let cxz = 0;
  let cyz = 0;

  for (let fi = 0; fi < faces.length; fi++) {
    const f = faces[fi].verts;
    const a = verts[f[0]];
    for (let i = 1; i < f.length - 1; i++) {
      const b = verts[f[i]];
      const c = verts[f[i + 1]];
      const tetVol = v3Dot(a, v3Cross(b, c)) / 6;
      const w = tetVol / (20 * totalVolume);

      cxx += w * (2 * (a[0] * a[0] + b[0] * b[0] + c[0] * c[0]) + 2 * (a[0] * b[0] + a[0] * c[0] + b[0] * c[0]));
      cyy += w * (2 * (a[1] * a[1] + b[1] * b[1] + c[1] * c[1]) + 2 * (a[1] * b[1] + a[1] * c[1] + b[1] * c[1]));
      czz += w * (2 * (a[2] * a[2] + b[2] * b[2] + c[2] * c[2]) + 2 * (a[2] * b[2] + a[2] * c[2] + b[2] * c[2]));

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
  }

  return [
    [cyy + czz, -cxy, -cxz],
    [-cxy, cxx + czz, -cyz],
    [-cxz, -cyz, cxx + cyy],
  ];
}

// ---------------------------------------------------------------------------
// Welding, Validation, Normalization, and Template Assembly
// ---------------------------------------------------------------------------
function buildTemplateFromClippedFaces(
  id: number,
  clipped: ClipFace[],
): ConvexHullTemplate | null {
  if (clipped.length < 8 || clipped.length > 12) return null;
  for (let i = 0; i < clipped.length; i++) {
    if (clipped[i].fromBox) return null;
  }

  // Weld vertices across faces.
  const WELD_TOL_SQ = 1e-6; // 1e-3 spatial weld before normalization
  const weldedSums: Vec3[] = [];
  const weldedCounts: number[] = [];
  const rawFaces: { normal: Vec3; verts: number[] }[] = [];

  const findOrAddVert = (p: Vec3): number => {
    for (let i = 0; i < weldedSums.length; i++) {
      const cnt = weldedCounts[i];
      const cx = weldedSums[i][0] / cnt;
      const cy = weldedSums[i][1] / cnt;
      const cz = weldedSums[i][2] / cnt;
      const dx = p[0] - cx;
      const dy = p[1] - cy;
      const dz = p[2] - cz;
      if (dx * dx + dy * dy + dz * dz <= WELD_TOL_SQ) {
        weldedSums[i][0] += p[0];
        weldedSums[i][1] += p[1];
        weldedSums[i][2] += p[2];
        weldedCounts[i] += 1;
        return i;
      }
    }
    weldedSums.push([p[0], p[1], p[2]]);
    weldedCounts.push(1);
    return weldedSums.length - 1;
  };

  for (let fi = 0; fi < clipped.length; fi++) {
    const face = clipped[fi];
    const indices: number[] = [];
    for (let i = 0; i < face.poly.length; i++) {
      const idx = findOrAddVert(face.poly[i]);
      if (indices.length === 0 || indices[indices.length - 1] !== idx) {
        indices.push(idx);
      }
    }
    while (indices.length > 1 && indices[0] === indices[indices.length - 1]) {
      indices.pop();
    }
    if (indices.length < 3) return null;
    // Reject self-intersecting / repeated vertex in same face.
    if (new Set(indices).size !== indices.length) return null;
    rawFaces.push({ normal: face.normal, verts: indices });
  }

  if (rawFaces.length < 8 || rawFaces.length > 12) return null;

  let verts: Vec3[] = weldedSums.map((s, i) => [
    s[0] / weldedCounts[i],
    s[1] / weldedCounts[i],
    s[2] / weldedCounts[i],
  ]);

  // Verify watertight 2-manifold topology: every directed half-edge (u -> v)
  // must appear once and have an exact opposite twin (v -> u).
  const halfEdges = new Map<string, number>();
  for (let fi = 0; fi < rawFaces.length; fi++) {
    const fv = rawFaces[fi].verts;
    for (let i = 0; i < fv.length; i++) {
      const a = fv[i];
      const b = fv[(i + 1) % fv.length];
      const key = `${a}:${b}`;
      if (halfEdges.has(key)) return null;
      halfEdges.set(key, fi);
    }
  }
  for (const key of halfEdges.keys()) {
    const sep = key.indexOf(':');
    const a = key.slice(0, sep);
    const b = key.slice(sep + 1);
    if (!halfEdges.has(`${b}:${a}`)) return null;
  }

  // Euler characteristic check for closed convex polyhedron: V - E + F = 2.
  const V = verts.length;
  const E = halfEdges.size / 2;
  const F = rawFaces.length;
  if (V - E + F !== 2) return null;

  // Build provisional HullFaces with exact Newell normals oriented outward.
  const avgCenter: Vec3 = [0, 0, 0];
  for (let i = 0; i < verts.length; i++) {
    avgCenter[0] += verts[i][0];
    avgCenter[1] += verts[i][1];
    avgCenter[2] += verts[i][2];
  }
  avgCenter[0] /= verts.length;
  avgCenter[1] /= verts.length;
  avgCenter[2] /= verts.length;

  const computeFaces = (vs: Vec3[]): HullFace[] | null => {
    const out: HullFace[] = [];
    for (let fi = 0; fi < rawFaces.length; fi++) {
      const fv = rawFaces[fi].verts.slice();
      // Newell's method normal
      let nx = 0;
      let ny = 0;
      let nz = 0;
      for (let i = 0; i < fv.length; i++) {
        const cur = vs[fv[i]];
        const nxt = vs[fv[(i + 1) % fv.length]];
        nx += (cur[1] - nxt[1]) * (cur[2] + nxt[2]);
        ny += (cur[2] - nxt[2]) * (cur[0] + nxt[0]);
        nz += (cur[0] - nxt[0]) * (cur[1] + nxt[1]);
      }
      const nLen = Math.hypot(nx, ny, nz);
      if (nLen < 1e-5) return null;
      let normal: Vec3 = [nx / nLen, ny / nLen, nz / nLen];

      // Ensure outward orientation relative to interior centroid.
      let fcx = 0;
      let fcy = 0;
      let fcz = 0;
      for (let i = 0; i < fv.length; i++) {
        fcx += vs[fv[i]][0];
        fcy += vs[fv[i]][1];
        fcz += vs[fv[i]][2];
      }
      const inv = 1 / fv.length;
      const toFace: Vec3 = [
        fcx * inv - avgCenter[0],
        fcy * inv - avgCenter[1],
        fcz * inv - avgCenter[2],
      ];
      if (v3Dot(normal, toFace) < 0) {
        normal = [-normal[0], -normal[1], -normal[2]];
        fv.reverse();
      }

      // Compute plane distance from origin as max dot among face verts
      // (so dot(n, v) <= dist holds cleanly) and check planarity.
      let dMin = Infinity;
      let dMax = -Infinity;
      for (let i = 0; i < fv.length; i++) {
        const d = v3Dot(normal, vs[fv[i]]);
        if (d < dMin) dMin = d;
        if (d > dMax) dMax = d;
      }
      if (dMax - dMin > 1e-4) return null;

      out.push({ normal, dist: 0.5 * (dMin + dMax), verts: fv });
    }
    return out;
  };

  let faces = computeFaces(verts);
  if (!faces) return null;

  // Center at true volumetric center of mass.
  const { volume: rawVol, com } = computeVolumeAndCom(verts, faces);
  if (rawVol <= 1e-4) return null;

  verts = verts.map((v) => v3Sub(v, com));
  avgCenter[0] = 0;
  avgCenter[1] = 0;
  avgCenter[2] = 0;

  // Normalize so boundingRadius <= 1.0 (0.999 gives headroom for float32 GPU buffers).
  let maxR = 0;
  for (let i = 0; i < verts.length; i++) {
    const r = v3Len(verts[i]);
    if (r > maxR) maxR = r;
  }
  if (maxR < 1e-4) return null;
  const normScale = 0.999 / maxR;
  verts = verts.map((v) => v3Scale(v, normScale));

  faces = computeFaces(verts);
  if (!faces) return null;

  // Recompute exact volume and inertia tensor about COM at unit scale,
  // then rotate vertices into the principal-inertia frame.
  const { volume: unitVolume } = computeVolumeAndCom(verts, faces);
  if (unitVolume <= 0.15) return null; // Reject ultra-thin degenerate splinters.

  const inertiaMat = computeUnitMassInertiaTensor(verts, faces, unitVolume);
  const { eigenvalues, eigenvectors } = jacobiEigen3x3(inertiaMat);
  if (eigenvalues[0] <= 1e-4 || eigenvalues[1] <= 1e-4 || eigenvalues[2] <= 1e-4) {
    return null;
  }

  // Rotate verts into principal frame: v' = [dot(e0, v), dot(e1, v), dot(e2, v)].
  const [e0, e1, e2] = eigenvectors;
  verts = verts.map((v) => [v3Dot(e0, v), v3Dot(e1, v), v3Dot(e2, v)]);

  // Recompute faces cleanly in the principal frame.
  faces = computeFaces(verts);
  if (!faces) return null;

  // Validate minimum edge length, minimum face area, and strict convexity.
  for (let fi = 0; fi < faces.length; fi++) {
    const f = faces[fi];
    const poly = f.verts.map((idx) => verts[idx]);
    if (polygonArea(poly) < 0.025) return null;
    for (let i = 0; i < poly.length; i++) {
      const eLen = v3Len(v3Sub(poly[(i + 1) % poly.length], poly[i]));
      if (eLen < 0.04) return null;
    }
    if (f.dist <= 0.02) return null;
    for (let vi = 0; vi < verts.length; vi++) {
      if (v3Dot(f.normal, verts[vi]) > f.dist + 1e-4) {
        return null;
      }
    }
  }

  // Compute final bounding radius and principal diagonal inertia directly.
  let boundingRadius = 0;
  for (let i = 0; i < verts.length; i++) {
    const r = v3Len(verts[i]);
    if (r > boundingRadius) boundingRadius = r;
  }
  if (boundingRadius > 1.0) return null;

  const finalInertia = computeUnitMassInertiaTensor(verts, faces, unitVolume);
  const unitInertia: Vec3 = [
    finalInertia[0][0],
    finalInertia[1][1],
    finalInertia[2][2],
  ];

  // Build CCW outward fan triangulation for Three.js BufferGeometry.
  let triCount = 0;
  for (let fi = 0; fi < faces.length; fi++) {
    triCount += faces[fi].verts.length - 2;
  }
  const triIndices = new Uint16Array(triCount * 3);
  let writeIdx = 0;
  for (let fi = 0; fi < faces.length; fi++) {
    const fv = faces[fi].verts;
    const i0 = fv[0];
    for (let i = 1; i < fv.length - 1; i++) {
      triIndices[writeIdx++] = i0;
      triIndices[writeIdx++] = fv[i];
      triIndices[writeIdx++] = fv[i + 1];
    }
  }

  return {
    id,
    verts,
    faces,
    triIndices,
    unitVolume,
    unitInertia,
    boundingRadius,
  };
}

// ---------------------------------------------------------------------------
// Single Organic Voronoi Chunk Generator
// ---------------------------------------------------------------------------
function generateHullTemplate(
  id: number,
  targetFaces: number,
  rng: () => number,
): ConvexHullTemplate {
  const goldenAngle = Math.PI * (3 - Math.sqrt(5));

  for (let attempt = 0; attempt < 128; attempt++) {
    const rot = randomRotationMatrix(rng);
    // Subtle organic aspect ratio variation (chunky, slightly blocky, or wedge-like).
    const aspect: Vec3 = [
      0.84 + rng() * 0.34,
      0.82 + rng() * 0.34,
      0.72 + rng() * 0.34,
    ];
    const jitterAmp = 0.14 + rng() * 0.12;
    const distSpread = 0.24 + rng() * 0.16;

    let faces = createInitialBox(6.0);

    for (let i = 0; i < targetFaces; i++) {
      // Fibonacci sphere direction + deterministic angular jitter.
      const y = 1 - (2 * (i + 0.5)) / targetFaces;
      const r = Math.sqrt(Math.max(0, 1 - y * y));
      const theta = goldenAngle * i;
      const base: Vec3 = [Math.cos(theta) * r, y, Math.sin(theta) * r];
      const rotated = mat3MulVec(rot, base);
      const jittered: Vec3 = [
        rotated[0] + (rng() * 2 - 1) * jitterAmp,
        rotated[1] + (rng() * 2 - 1) * jitterAmp,
        rotated[2] + (rng() * 2 - 1) * jitterAmp,
      ];
      // Anisotropic stretch of normal produces organic fracture facets.
      const normal = v3Normalize([
        jittered[0] / aspect[0],
        jittered[1] / aspect[1],
        jittered[2] / aspect[2],
      ]);
      const dist = 0.84 + (rng() - 0.5) * distSpread;
      faces = clipPolyhedronByPlane(faces, normal, dist);
      if (faces.length === 0) break;
    }

    const template = buildTemplateFromClippedFaces(id, faces);
    if (template) return template;
  }

  // Deterministic fallback: clean dodecahedron-like 12-face hull if rare RNG streak fails.
  const phi = (1 + Math.sqrt(5)) * 0.5;
  const fallbackNormals: Vec3[] = [
    [0, 1, phi],
    [0, -1, phi],
    [0, 1, -phi],
    [0, -1, -phi],
    [1, phi, 0],
    [-1, phi, 0],
    [1, -phi, 0],
    [-1, -phi, 0],
    [phi, 0, 1],
    [-phi, 0, 1],
    [phi, 0, -1],
    [-phi, 0, -1],
  ].map((n) => v3Normalize(n as Vec3));

  let faces = createInitialBox(6.0);
  for (let i = 0; i < fallbackNormals.length; i++) {
    faces = clipPolyhedronByPlane(faces, fallbackNormals[i], 0.9 + 0.05 * ((i + id) % 3));
  }
  const fallback = buildTemplateFromClippedFaces(id, faces);
  if (!fallback) {
    throw new Error(`Failed to generate fallback convex hull template ${id}`);
  }
  return fallback;
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/**
 * Build a deterministic library of `count` organic 3D Voronoi convex hulls
 * (ids `1..count`, with slot `0` reserved for `SHAPE_OBB`) packed into flat
 * 16-byte-aligned GPU buffers.
 */
export function buildHullLibrary(count = 12, seed = 42): PackedHullLibrary {
  if (count < 1 || !Number.isInteger(count)) {
    throw new Error(`Hull library count must be a positive integer, got ${count}`);
  }

  const rng = createRng(seed);
  const templates: ConvexHullTemplate[] = [];
  // Spread face counts across [8, 9, 10, 11, 12] for rich geometric variety.
  const faceCountCycle = [8, 9, 10, 11, 12];

  for (let i = 0; i < count; i++) {
    const id = i + 1;
    const targetFaces = faceCountCycle[i % faceCountCycle.length];
    templates.push(generateHullTemplate(id, targetFaces, rng));
  }

  return packHullTemplates(templates);
}

/**
 * Pack templates (ids 1..n in order, slot 0 reserved for SHAPE_OBB) into the flat GPU buffers.
 * `genericCount` is how many of them, from id 1, are the random Voronoi hulls that loose rubble
 * picks from; the rest are authored fragments, each used only by its own kit part.
 */
export function packHullTemplates(templates: ConvexHullTemplate[], genericCount = templates.length): PackedHullLibrary {
  const count = templates.length;
  let totalVerts = 0;
  let totalFaces = 0;
  let totalFaceIndices = 0;
  for (let i = 0; i < count; i++) {
    const tpl = templates[i];
    if (tpl.id !== i + 1) throw new Error(`Hull template ${i} has id ${tpl.id}, expected ${i + 1}`);
    totalVerts += tpl.verts.length;
    totalFaces += tpl.faces.length;
    for (let f = 0; f < tpl.faces.length; f++) totalFaceIndices += tpl.faces[f].verts.length;
  }

  // Slot 0 is dummy OBB (all zeros); slots 1..count store hull headers.
  const headers = new Uint32Array((count + 1) * 4);
  const verts = new Float32Array(totalVerts * 4);
  const facePlanes = new Float32Array(totalFaces * 4);
  const faceMeta = new Uint32Array(totalFaces * 4);
  const faceVertIndices = new Uint32Array(totalFaceIndices);

  let vertOff = 0;
  let faceOff = 0;
  let idxOff = 0;

  for (let i = 0; i < templates.length; i++) {
    const tpl = templates[i];
    const slot = tpl.id * 4;
    headers[slot + 0] = vertOff;
    headers[slot + 1] = tpl.verts.length;
    headers[slot + 2] = faceOff;
    headers[slot + 3] = tpl.faces.length;

    for (let vi = 0; vi < tpl.verts.length; vi++) {
      const v = tpl.verts[vi];
      const base = (vertOff + vi) * 4;
      verts[base + 0] = v[0];
      verts[base + 1] = v[1];
      verts[base + 2] = v[2];
      verts[base + 3] = 0;
    }

    for (let fi = 0; fi < tpl.faces.length; fi++) {
      const face = tpl.faces[fi];
      const pBase = (faceOff + fi) * 4;
      facePlanes[pBase + 0] = face.normal[0];
      facePlanes[pBase + 1] = face.normal[1];
      facePlanes[pBase + 2] = face.normal[2];
      facePlanes[pBase + 3] = face.dist;

      faceMeta[pBase + 0] = idxOff;
      faceMeta[pBase + 1] = face.verts.length;
      faceMeta[pBase + 2] = 0;
      faceMeta[pBase + 3] = 0;

      for (let k = 0; k < face.verts.length; k++) {
        faceVertIndices[idxOff++] = face.verts[k];
      }
    }

    vertOff += tpl.verts.length;
    faceOff += tpl.faces.length;
  }

  return {
    templates,
    genericCount,
    headers,
    verts,
    facePlanes,
    faceMeta,
    faceVertIndices,
  };
}

// ---------------------------------------------------------------------------
// Authored fragment cells (destruction/fragment-layout.ts)
// ---------------------------------------------------------------------------

/** One authored fragment as a physics shape: its hull template and where it sits in its part. */
export interface FragmentCell {
  template: ConvexHullTemplate;
  /** Centre of mass in the part's nominal frame (m). */
  com: Vec3;
  /** Half extents of the hull about `com` (m): template vertices times these are the cell. */
  half: Vec3;
  /** Volume at nominal size (m^3). */
  volume: number;
}

/** The narrowphase reads at most 16 faces, 8 vertices a face and 64 vertices a hull (narrowphase.wgsl). */
export const HULL_GPU_LIMITS = { faces: 16, faceVerts: 8, verts: 64 } as const;

/**
 * The convex cell of a box (half extents `boxHalf`, centred at the origin) cut by `planes`
 * (inside n.x <= d), as hull template `id`. Unlike the random Voronoi hulls it is not turned to its
 * principal axes: it stays in the part's frame, centred on its centre of mass and divided by its
 * half extents per axis, so a body in the part's orientation with half extents `half` is the cell
 * exactly. (The inertia is the diagonal in that frame; the products of inertia of these plate and
 * prism cells are small and are left out, as computeBodyInvInertia does for every shape.)
 */
export function buildFragmentCell(id: number, boxHalf: Vec3, planes: readonly (readonly [number, number, number, number])[]): FragmentCell {
  let clipped = createInitialBox(boxHalf);
  for (const p of planes) {
    clipped = clipPolyhedronByPlane(clipped, [p[0], p[1], p[2]], p[3]);
    if (clipped.length === 0) throw new Error(`Fragment ${id}: a plane removes the whole cell`);
  }
  const WELD_SQ = 1e-10;
  const pts: Vec3[] = [];
  const weld = (p: Vec3): number => {
    for (let i = 0; i < pts.length; i++) if (v3DistSq(p, pts[i]) <= WELD_SQ) return i;
    pts.push([p[0], p[1], p[2]]);
    return pts.length - 1;
  };
  const rawFaces: { normal: Vec3; verts: number[] }[] = [];
  for (const f of clipped) {
    const idx: number[] = [];
    for (const p of f.poly) {
      const k = weld(p);
      if (idx[idx.length - 1] !== k) idx.push(k);
    }
    while (idx.length > 1 && idx[0] === idx[idx.length - 1]) idx.pop();
    if (idx.length >= 3) rawFaces.push({ normal: f.normal, verts: idx });
  }
  const asFaces = (vs: Vec3[]): HullFace[] => rawFaces.map((f) => {
    // Orient each polygon counter-clockwise about its outward normal.
    let nx = 0, ny = 0, nz = 0;
    for (let i = 0; i < f.verts.length; i++) {
      const a = vs[f.verts[i]];
      const b = vs[f.verts[(i + 1) % f.verts.length]];
      nx += (a[1] - b[1]) * (a[2] + b[2]);
      ny += (a[2] - b[2]) * (a[0] + b[0]);
      nz += (a[0] - b[0]) * (a[1] + b[1]);
    }
    const flip = nx * f.normal[0] + ny * f.normal[1] + nz * f.normal[2] < 0;
    const verts = flip ? f.verts.slice().reverse() : f.verts.slice();
    const normal = v3Normalize(flip ? [-nx, -ny, -nz] : [nx, ny, nz]);
    let dist = -Infinity;
    for (const k of verts) dist = Math.max(dist, v3Dot(normal, vs[k]));
    return { normal, dist, verts };
  });
  const nominalFaces = asFaces(pts);
  const { volume, com } = computeVolumeAndCom(pts, nominalFaces);
  if (!(volume > 1e-6)) throw new Error(`Fragment ${id}: degenerate cell (volume ${volume})`);
  const half: Vec3 = [0, 0, 0];
  for (const p of pts) for (let a = 0; a < 3; a++) half[a] = Math.max(half[a], Math.abs(p[a] - com[a]));
  const verts: Vec3[] = pts.map((p) => [(p[0] - com[0]) / half[0], (p[1] - com[1]) / half[1], (p[2] - com[2]) / half[2]]);
  const faces = asFaces(verts);
  const unitVolume = computeVolumeAndCom(verts, faces).volume;
  const I = computeUnitMassInertiaTensor(verts, faces, unitVolume);
  let boundingRadius = 0;
  for (const v of verts) boundingRadius = Math.max(boundingRadius, v3Len(v));
  let triCount = 0;
  for (const f of faces) triCount += f.verts.length - 2;
  const triIndices = new Uint16Array(triCount * 3);
  let w = 0;
  for (const f of faces) {
    for (let i = 1; i < f.verts.length - 1; i++) {
      triIndices[w++] = f.verts[0];
      triIndices[w++] = f.verts[i];
      triIndices[w++] = f.verts[i + 1];
    }
  }
  return {
    template: { id, verts, faces, triIndices, unitVolume, unitInertia: [I[0][0], I[1][1], I[2][2]], boundingRadius },
    com,
    half,
    volume,
  };
}

/**
 * Compute local principal-axis inverse inertia diagonal `[1/Ix, 1/Iy, 1/Iz]`
 * for a rigid body. Returns `[0, 0, 0]` for static/infinite-mass bodies (`mass <= 0`).
 *
 * - `shapeId === 0` (`SHAPE_OBB`): exact solid cuboid inertia for half-extents `[hx, hy, hz]`.
 * - `shapeId > 0`: exact non-uniformly scaled Voronoi convex hull inertia derived
 *   from the template's unit-mass principal second moments.
 */
export function computeBodyInvInertia(
  halfExtents: Vec3,
  mass: number,
  shapeId: number,
  lib: PackedHullLibrary,
): Vec3 {
  if (!(mass > 0) || !Number.isFinite(mass)) {
    return [0, 0, 0];
  }

  const hx = Math.max(Math.abs(halfExtents[0]), 1e-4);
  const hy = Math.max(Math.abs(halfExtents[1]), 1e-4);
  const hz = Math.max(Math.abs(halfExtents[2]), 1e-4);

  if (shapeId === SHAPE_OBB || shapeId < 1 || shapeId > lib.templates.length) {
    // Solid box with side lengths (2*hx, 2*hy, 2*hz): I_x = (1/3) * m * (hy^2 + hz^2)
    const ix = (mass / 3) * (hy * hy + hz * hz);
    const iy = (mass / 3) * (hx * hx + hz * hz);
    const iz = (mass / 3) * (hx * hx + hy * hy);
    return [1 / Math.max(ix, 1e-8), 1 / Math.max(iy, 1e-8), 1 / Math.max(iz, 1e-8)];
  }

  const tpl = lib.templates[shapeId - 1];
  const [ux, uy, uz] = tpl.unitInertia;
  // Recover unit-mass axial second moments M_x2 = int(x^2 dm), etc.
  const mx2 = Math.max(0.5 * (uy + uz - ux), 1e-6);
  const my2 = Math.max(0.5 * (ux + uz - uy), 1e-6);
  const mz2 = Math.max(0.5 * (ux + uy - uz), 1e-6);

  const sx2 = hx * hx;
  const sy2 = hy * hy;
  const sz2 = hz * hz;

  const ix = mass * (sy2 * my2 + sz2 * mz2);
  const iy = mass * (sx2 * mx2 + sz2 * mz2);
  const iz = mass * (sx2 * mx2 + sy2 * my2);

  return [1 / Math.max(ix, 1e-8), 1 / Math.max(iy, 1e-8), 1 / Math.max(iz, 1e-8)];
}
