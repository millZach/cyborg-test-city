// Stand-ins for the kit's meshes, made in code: bevelled boxes with a little of each part's shape.
// The game draws them for any node precast-kit.glb lacks (the two curtain-wall parts until forge's
// 17-node file lands), and always for the window pier, which is not modelled.

import {
  KIT_MATERIALS,
  BAY_HALF,
  KIT_NODES,
  punchedPierHeight,
  punchedPierSpans,
  triangleCount,
  type KitGeometryData,
  type KitMaterialName,
  type KitMeshName,
  type Vec3,
} from './building-kit.ts';

/** A triangle soup under construction, with flat normals, box-projected UVs in metres and vertex colours. */
class Soup {
  p: number[] = [];
  n: number[] = [];
  uv: number[] = [];
  c: number[] = [];
  m: number[] = [];

  /** A convex planar polygon (any winding); its normal is turned to point away from `inside`. */
  poly(pts: Vec3[], mat: KitMaterialName, inside: Vec3, color: (p: Vec3, n: Vec3) => Vec3 = () => [1, 0, 0]): void {
    const a = pts[0];
    let nx = 0, ny = 0, nz = 0;
    for (let i = 1; i + 1 < pts.length; i++) {
      const b = pts[i], c = pts[i + 1];
      const e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
      const e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
      nx += e1[1] * e2[2] - e1[2] * e2[1];
      ny += e1[2] * e2[0] - e1[0] * e2[2];
      nz += e1[0] * e2[1] - e1[1] * e2[0];
    }
    const len = Math.hypot(nx, ny, nz);
    if (len < 1e-12) return;
    nx /= len; ny /= len; nz /= len;
    let order = pts;
    let cx = 0, cy = 0, cz = 0;
    for (const p of pts) { cx += p[0]; cy += p[1]; cz += p[2]; }
    cx /= pts.length; cy /= pts.length; cz /= pts.length;
    if (nx * (cx - inside[0]) + ny * (cy - inside[1]) + nz * (cz - inside[2]) < 0) {
      order = [...pts].reverse();
      nx = -nx; ny = -ny; nz = -nz;
    }
    const n: Vec3 = [nx, ny, nz];
    const ax = Math.abs(nx), ay = Math.abs(ny), az = Math.abs(nz);
    const uvOf = (p: Vec3): [number, number] => (ax >= ay && ax >= az ? [p[1], p[2]] : ay >= az ? [p[0], p[2]] : [p[0], p[1]]);
    const id = KIT_MATERIALS.indexOf(mat);
    for (let i = 1; i + 1 < order.length; i++) {
      for (const p of [order[0], order[i], order[i + 1]]) {
        this.p.push(p[0], p[1], p[2]);
        this.n.push(nx, ny, nz);
        this.uv.push(...uvOf(p));
        this.c.push(...color(p, n));
        this.m.push(id);
      }
    }
  }

  /**
   * A box from `lo` to `hi` with every edge chamfered by `c` (0 for sharp): six faces, twelve edge
   * strips, eight corner triangles. `color` gives the vertex colours.
   */
  box(lo: Vec3, hi: Vec3, mat: KitMaterialName, c = 0, color?: (p: Vec3, n: Vec3) => Vec3): void {
    const mid: Vec3 = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
    const h: Vec3 = [(hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2, (hi[2] - lo[2]) / 2];
    const ch = Math.min(c, h[0] * 0.45, h[1] * 0.45, h[2] * 0.45);
    // Point on corner (sx, sy, sz) that lies on the face across `axis`.
    const P = (sx: number, sy: number, sz: number, axis: number): Vec3 => {
      const s = [sx, sy, sz];
      return [0, 1, 2].map((k) => mid[k] + s[k] * (k === axis ? h[k] : h[k] - ch)) as Vec3;
    };
    const S = [-1, 1];
    // Faces.
    for (let axis = 0; axis < 3; axis++) {
      for (const s of S) {
        const u = (axis + 1) % 3, v = (axis + 2) % 3;
        const corner = (su: number, sv: number): Vec3 => {
          const sg = [0, 0, 0];
          sg[axis] = s; sg[u] = su; sg[v] = sv;
          return P(sg[0], sg[1], sg[2], axis);
        };
        this.poly([corner(-1, -1), corner(1, -1), corner(1, 1), corner(-1, 1)], mat, mid, color);
      }
    }
    if (ch <= 0) return;
    // Edge strips: between the faces across axes a and b, running along the third.
    for (let a = 0; a < 3; a++) {
      for (let b = a + 1; b < 3; b++) {
        const run = 3 - a - b;
        for (const sa of S) {
          for (const sb of S) {
            const pt = (sr: number, axis: number): Vec3 => {
              const sg = [0, 0, 0];
              sg[a] = sa; sg[b] = sb; sg[run] = sr;
              return P(sg[0], sg[1], sg[2], axis);
            };
            this.poly([pt(-1, a), pt(1, a), pt(1, b), pt(-1, b)], mat, mid, color);
          }
        }
      }
    }
    // Corner triangles.
    for (const sx of S) for (const sy of S) for (const sz of S) {
      this.poly([P(sx, sy, sz, 0), P(sx, sy, sz, 1), P(sx, sy, sz, 2)], mat, mid, color);
    }
  }

  data(): KitGeometryData {
    return {
      positions: new Float32Array(this.p),
      normals: new Float32Array(this.n),
      uvs: new Float32Array(this.uv),
      colors: new Float32Array(this.c),
      materials: new Float32Array(this.m),
      index: null,
    };
  }
}

/**
 * Vertex colours for a panel of half extents `h` centred at the origin: edge wear on the arrises,
 * grime under the top edge streaking down, and occlusion toward the foot.
 */
function panelColor(h: Vec3, grimeTop = true): (p: Vec3, n: Vec3) => Vec3 {
  return (p, n) => {
    const edge = Math.max(
      Math.abs(p[0]) > h[0] - 0.02 ? 1 : 0,
      Math.abs(p[1]) > h[1] - 0.02 ? 1 : 0,
      Math.abs(p[2]) > h[2] - 0.02 ? 1 : 0,
    );
    const fromTop = (h[2] - p[2]) / Math.max(1e-3, 2 * h[2]);
    const grime = grimeTop && Math.abs(n[2]) < 0.5 ? Math.max(0, 0.35 - fromTop * 0.4) : 0;
    const ao = n[2] < -0.5 ? 0.7 : 1 - 0.18 * (1 - Math.min(1, (p[2] + h[2]) / 0.3));
    return [ao, edge, grime];
  };
}

/** A stand-in for every kit mesh, by name. */
export function buildStubKit(): Record<KitMeshName, KitGeometryData> {
  const nodes: Partial<Record<KitMeshName, KitGeometryData>> = {};
  const make = (name: KitMeshName, build: (s: Soup) => void) => {
    const s = new Soup();
    build(s);
    nodes[name] = s.data();
  };
  const panel = (s: Soup, h: Vec3, sill: boolean, ground: boolean) => {
    // The panel body; a 20 mm sealant joint at each end, only its outer 30 mm (the rest of the
    // end face is the panel's own concrete).
    s.box([-h[0] + 0.01, -h[1], -h[2]], [h[0] - 0.01, h[1], h[2]], 'precast', 0.015, panelColor(h));
    s.box([-h[0], -h[1] + 0.006, -h[2]], [-h[0] + 0.012, -h[1] + 0.03, h[2]], 'sealant');
    s.box([h[0] - 0.012, -h[1] + 0.006, -h[2]], [h[0], -h[1] + 0.03, h[2]], 'sealant');
    if (sill) {
      // A projecting sill nose along the top edge, on the outward (-Y) face.
      s.box([-h[0] + 0.02, -h[1] - 0.05, h[2] - 0.07], [h[0] - 0.02, -h[1] + 0.01, h[2]], 'precast', 0.01, () => [1, 1, 0]);
    } else {
      // A recessed window-head reveal: a darker strip at the foot of the outward face.
      s.box([-h[0] + 0.02, -h[1] - 0.004, -h[2]], [h[0] - 0.02, -h[1] + 0.01, -h[2] + 0.06], 'precast', 0, () => [0.55, 0, 0.3]);
    }
    if (ground) {
      // A heavier plinth: the lower third steps out.
      s.box([-h[0] + 0.02, -h[1] - 0.05, -h[2]], [h[0] - 0.02, -h[1] + 0.02, -h[2] + 0.3], 'concrete_cast', 0.012, () => [0.85, 0.5, 0.5]);
    }
  };
  make('facade_sill', (s) => panel(s, KIT_NODES.facade_sill.nominal, true, false));
  make('facade_sill_ground', (s) => panel(s, KIT_NODES.facade_sill_ground.nominal, true, true));
  make('facade_head', (s) => panel(s, KIT_NODES.facade_head.nominal, false, false));
  make('facade_pilaster', (s) => {
    const [hx, hy, hz] = KIT_NODES.facade_pilaster.nominal;
    // A core with a deep flute up the middle of each face, between four corner fins.
    s.box([-hx + 0.04, -hy + 0.04, -hz], [hx - 0.04, hy - 0.04, hz], 'precast', 0, panelColor([hx, hy, hz]));
    for (const sx of [-1, 1]) for (const sy of [-1, 1]) {
      const x0 = sx < 0 ? -hx : hx - 0.13, y0 = sy < 0 ? -hy : hy - 0.13;
      s.box([x0, y0, -hz], [x0 + 0.13, y0 + 0.13, hz], 'precast', 0.012, panelColor([hx, hy, hz]));
    }
  });
  make('parapet', (s) => {
    const [hx, hy, hz] = KIT_NODES.parapet.nominal;
    s.box([-hx, -hy, -hz], [hx, hy, hz - 0.05], 'precast', 0.015, panelColor([hx, hy, hz]));
    s.box([-hx, -hy - 0.02, hz - 0.05], [hx, hy + 0.02, hz], 'steel', 0.005, () => [1, 0.3, 0]);
  });
  make('column', (s) => {
    const n = KIT_NODES.column.nominal;
    s.box([-n[0], -n[1], -n[2]], [n[0], n[1], n[2]], 'concrete_cast', 0.03, panelColor(n, false));
  });
  make('girder', (s) => {
    const [hx, hy, hz] = KIT_NODES.girder.nominal;
    const f = 0.025, w = 0.02;
    s.box([-hx, -hy, hz - f], [hx, hy, hz], 'steel', 0.004, () => [1, 0.3, 0]);
    s.box([-hx, -hy, -hz], [hx, hy, -hz + f], 'steel', 0.004, () => [0.85, 0.3, 0]);
    s.box([-hx, -w, -hz + f], [hx, w, hz - f], 'steel', 0, () => [0.7, 0, 0.1]);
  });
  make('slab', (s) => {
    const [hx, hy, hz] = KIT_NODES.slab.nominal;
    s.box([-hx, -hy, -hz], [hx, hy, hz], 'concrete_cast', 0.02, (p, n) => [n[2] < -0.5 ? 0.8 : 1, Math.abs(p[2]) > hz - 0.02 && (Math.abs(p[0]) > hx - 0.03 || Math.abs(p[1]) > hy - 0.03) ? 1 : 0, 0]);
    // Saw-cut control joints on the top face.
    for (const t of [-0.5, 0.5]) {
      s.box([t * hx - 0.006, -hy + 0.02, hz - 0.004], [t * hx + 0.006, hy - 0.02, hz + 0.001], 'sealant');
      s.box([-hx + 0.02, t * hy - 0.006, hz - 0.004], [hx - 0.02, t * hy + 0.006, hz + 0.001], 'sealant');
    }
  });
  make('slab_ceiling', (s) => {
    const [hx, hy] = KIT_NODES.slab_ceiling.nominal;
    s.box([-hx + 0.02, -hy + 0.02, -0.7], [hx - 0.02, hy - 0.02, -0.68], 'ceiling', 0, (p, n) => [n[2] > 0.5 ? 0.4 : 1, 0, 0]);
    // Two recessed light troffers and a duct run above the tiles.
    for (const ty of [-0.6, 0.6]) s.box([-0.3, ty - 0.15, -0.705], [0.3, ty + 0.15, -0.69], 'plant_metal', 0, () => [1, 0, 0]);
    s.box([-hx + 0.05, -0.2, -0.5], [hx - 0.05, 0.2, -0.2], 'plant_metal', 0.01, () => [0.6, 0, 0.3]);
  });
  make('desk_cluster', (s) => {
    for (const sx of [-1, 1]) for (const sy of [-1, 1]) {
      const x = sx * 0.36, y = sy * 0.36;
      s.box([x - 0.34, y - 0.3, 0.72], [x + 0.34, y + 0.3, 0.75], 'wood', 0.005, () => [1, 0, 0]);
      s.box([x - 0.32, y - 0.28, 0], [x - 0.29, y + 0.28, 0.72], 'plant_metal', 0, () => [0.7, 0, 0]);
      s.box([x + 0.29, y - 0.28, 0], [x + 0.32, y + 0.28, 0.72], 'plant_metal', 0, () => [0.7, 0, 0]);
      // A screen facing the chair, and the chair.
      s.box([x - 0.22, y - sy * 0.22 - 0.01, 0.76], [x + 0.22, y - sy * 0.22 + 0.01, 1.04], 'louvre', 0, () => [1, 0, 0]);
      s.box([x - 0.2, y + sy * 0.5 - 0.2, 0.42], [x + 0.2, y + sy * 0.5 + 0.2, 0.48], 'louvre', 0.01, () => [0.9, 0, 0]);
      s.box([x - 0.2, y + sy * 0.68 - 0.03, 0.48], [x + 0.2, y + sy * 0.68 + 0.03, 0.95], 'louvre', 0.01, () => [0.9, 0, 0]);
    }
  });
  make('core_wall', (s) => {
    const n = KIT_NODES.core_wall.nominal;
    s.box([-n[0], -n[1], -n[2]], [n[0], n[1], n[2]], 'concrete_cast', 0.01, panelColor(n, false));
  });
  make('partition', (s) => {
    const [hx, hy, hz] = KIT_NODES.partition.nominal;
    s.box([-hx, -hy + 0.01, -hz + 0.1], [hx, hy - 0.01, hz - 0.04], 'drywall', 0.004, panelColor([hx, hy, hz], false));
    s.box([-hx, -hy, -hz], [hx, hy, -hz + 0.1], 'wood', 0.004, () => [0.8, 0.4, 0.2]);
    s.box([-hx, -hy, hz - 0.04], [hx, hy, hz], 'steel', 0, () => [1, 0, 0]);
  });
  make('plant_wall', (s) => {
    const [hx, hy, hz] = KIT_NODES.plant_wall.nominal;
    s.box([-hx, -hy, -hz], [hx, hy, -hz + 0.9], 'precast', 0.015, panelColor([hx, hy, 0.45]));
    s.box([-hx, -hy + 0.04, -hz + 0.9], [hx, hy - 0.04, hz], 'louvre', 0, () => [0.8, 0, 0]);
    for (let z = -hz + 0.98; z < hz - 0.04; z += 0.12) {
      for (const sy of [-1, 1]) s.box([-hx, sy * hy - 0.03, z], [hx, sy * hy + 0.01 * sy, z + 0.05], 'plant_metal', 0, () => [1, 0.4, 0]);
    }
  });
  make('hvac', (s) => {
    const [hx, hy, hz] = KIT_NODES.hvac.nominal;
    s.box([-hx, -hy, -hz], [hx, hy, hz - 0.06], 'plant_metal', 0.02, panelColor([hx, hy, hz]));
    for (const sx of [-0.5, 0.5]) s.box([sx * hx - 0.3, -0.3, hz - 0.06], [sx * hx + 0.3, 0.3, hz], 'louvre', 0.02, () => [0.6, 0, 0.3]);
    s.box([-0.4, -hy - 0.01, -hz + 0.1], [0.4, -hy + 0.005, hz - 0.2], 'plant_metal', 0, () => [0.9, 0.6, 0.2]);
  });
  make('mast', (s) => {
    const [hx, hy, hz] = KIT_NODES.mast.nominal;
    for (const sx of [-1, 1]) for (const sy of [-1, 1]) {
      s.box([sx * hx - (sx > 0 ? 0.03 : 0), sy * hy - (sy > 0 ? 0.03 : 0), -hz], [sx * hx + (sx < 0 ? 0.03 : 0), sy * hy + (sy < 0 ? 0.03 : 0), hz], 'steel', 0, () => [1, 0.2, 0]);
    }
    for (let z = -hz + 0.3; z < hz; z += 0.5) s.box([-hx, -hy, z], [hx, hy, z + 0.03], 'steel', 0, () => [1, 0, 0]);
  });
  make('cw_head', (s) => {
    const [hx, hy, hz] = KIT_NODES.cw_head.nominal;
    // An opaque spandrel-glass panel in an aluminium frame, transom caps projecting along the top
    // and bottom edges, a pressure plate at each end and a sealant line under the top cap.
    s.box([-hx + 0.04, -hy + 0.03, -hz + 0.05], [hx - 0.04, hy, hz - 0.05], 'spandrel_glass', 0, () => [1, 0, 0.1]);
    for (const z0 of [-hz, hz - 0.05]) s.box([-hx, -hy - 0.05, z0], [hx, hy, z0 + 0.05], 'aluminium', 0.006, () => [1, 0.4, 0.15]);
    for (const sx of [-1, 1]) {
      const lo = sx < 0 ? -hx : hx - 0.04;
      s.box([lo, -hy - 0.03, -hz + 0.05], [lo + 0.04, hy, hz - 0.05], 'aluminium', 0.004, () => [1, 0.4, 0]);
    }
    s.box([-hx + 0.04, -hy + 0.01, hz - 0.075], [hx - 0.04, -hy + 0.03, hz - 0.055], 'sealant');
  });
  make('cw_pilaster', (s) => {
    const [hx, hy, hz] = KIT_NODES.cw_pilaster.nominal;
    // A box-section mullion, a fin on the corner diagonal, and pressure plates on all four faces.
    s.box([-hx + 0.03, -hy + 0.03, -hz], [hx - 0.03, hy - 0.03, hz], 'aluminium', 0.01, () => [1, 0.3, 0]);
    s.box([-hx, -hy, -hz], [-hx + 0.06, -hy + 0.06, hz], 'aluminium', 0.008, () => [1, 0.5, 0]);
    s.box([-0.04, -hy, -hz], [0.04, -hy + 0.03, hz], 'aluminium', 0, () => [0.9, 0.3, 0]);
    s.box([-0.04, hy - 0.03, -hz], [0.04, hy, hz], 'aluminium', 0, () => [0.9, 0.3, 0]);
    s.box([-hx, -0.04, -hz], [-hx + 0.03, 0.04, hz], 'aluminium', 0, () => [0.9, 0.3, 0]);
    s.box([hx - 0.03, -0.04, -hz], [hx, 0.04, hz], 'aluminium', 0, () => [0.9, 0.3, 0]);
  });
  make('facade_pilaster_inner', (s) => {
    const [hx, hy, hz] = KIT_NODES.facade_pilaster_inner.nominal;
    const shade = panelColor([hx, hy, hz]);
    // The L behind the two walls' faces (y and x = -0.09), open to -X -Y: each leg's face 90 mm back,
    // and a 25 mm lip continuing each wall's face where its panel end meets the post.
    s.box([-hx, 0, -hz], [hx, hy, hz], 'precast', 0, shade);
    s.box([0, -hy, -hz], [hx, 0, hz], 'precast', 0, shade);
    s.box([-hx, -0.09, -hz], [-0.135, 0, hz], 'precast', 0.01, shade);
    s.box([-0.09, -hy, -hz], [0, -0.135, hz], 'precast', 0.01, shade);
  });
  make('roof_upstand', (s) => {
    const [hx, hy, hz] = KIT_NODES.roof_upstand.nominal;
    // A precast kerb on the lower roof, a lead-grey flashing over its top lapping up the wall.
    s.box([-hx + 0.01, -0.12, -hz], [hx - 0.01, hy, 0.114], 'precast', 0.012, panelColor([hx, hy, hz]));
    s.box([-hx, -0.126, 0.114], [hx, -0.057, 0.118], 'steel', 0, () => [1, 0.2, 0.3]);
    s.box([-hx, -0.061, 0.118], [hx, -0.057, hz], 'steel', 0, () => [0.9, 0, 0.3]);
    s.box([-hx, -0.126, 0.04], [hx, -0.122, 0.114], 'steel', 0, () => [1, 0.2, 0.3]);
  });
  make('window_pier', (s) => {
    // In the sill's frame (metres): precast piers standing on the sill's top (z 0.47) up to the head
    // band's foot, in the strips punchedPierSpans names, reaching the sill's end as drawn while it
    // stands (0.205 m longer each end, building-kit.ts classifyKitPiece).
    const sill = KIT_NODES.facade_sill.nominal;
    const head = KIT_NODES.facade_head.nominal;
    const z0 = sill[2];
    const z1 = z0 + punchedPierHeight(3.6, sill[2], head[2]);
    const hy = sill[1];
    const mid = (z0 + z1) / 2;
    const shade = panelColor([0.5, hy, (z1 - z0) / 2]);
    const pier = (lo: number, hi: number): void =>
      s.box([lo, -hy, z0], [hi, hy, z1], 'precast', 0.012, (p, n) => shade([0, p[1], p[2] - mid], n));
    for (const [lo, hi] of punchedPierSpans(sill[0], BAY_HALF - sill[0] - 0.045)) {
      if (lo === 0) pier(-hi, hi);
      else {
        pier(lo, hi);
        pier(-hi, -lo);
      }
    }
  });
  return nodes as Record<KitMeshName, KitGeometryData>;
}

/** Triangles per stand-in, for the budget checks. */
export function stubTriangles(): Partial<Record<KitMeshName, number>> {
  const out: Partial<Record<KitMeshName, number>> = {};
  for (const [name, d] of Object.entries(buildStubKit())) out[name as KitMeshName] = triangleCount(d);
  return out;
}
