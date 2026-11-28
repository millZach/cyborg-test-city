// Test Article 07: a 20-storey concrete-frame office block, described as pieces.
// Original design for this prototype. z is up, metres, tonnes (so forces are kN).
//
// Every piece is an axis-aligned box as built: column segments, floor-slab panels, core-wall
// panels, precast spandrel panels, plus a few cars and lamp posts beside it. Glass panes are
// not physics pieces: each hangs from the spandrel above it and shatters into shards.
//
// The generator also returns the welds (one per pair of touching faces, found from the boxes)
// and, per storey, what carries it (the "carriers": each column and each strip of core wall).

export const STOREYS = 20;
export const H = 3.3; // storey height
export const SLAB = 0.3; // slab thickness
export const CLEAR = H - SLAB; // column and wall height
export const GAP = 0.012; // half the joint between neighbouring pieces
export const GX = [-9, -3, 3, 9]; // column grid lines
export const GY = [-12, -6, 0, 6, 12];
export const EDGE = 0.35; // slab overhang past the outer grid line (half a column)
export const CORE = 3; // core half-width
export const COL = 0.7; // column side
export const FACADE = EDGE + 0.02 + 0.1; // facade centre-plane offset from the outer grid line
export const SILL = 2.25; // glass height; the spandrel fills the rest of the storey

export const Kind = { Slab: 0, Column: 1, Wall: 2, Spandrel: 3, Stencil: 4, CarBody: 5, CarCab: 6, Post: 7, Plant: 8 };
export const DENSITY = { [Kind.Slab]: 2.4, [Kind.Column]: 2.4, [Kind.Wall]: 2.4, [Kind.Spandrel]: 2.0, [Kind.Stencil]: 2.0, [Kind.CarBody]: 0.22, [Kind.CarCab]: 0.12, [Kind.Post]: 1.2, [Kind.Plant]: 2.4 };

/** The stencilled number's rectangle on the -x face: y from +6 to -6, z over two storeys. */
export const STENCIL = { s0: 17, y0: 6, y1: -6, z0: 17 * H, z1: 18 * H + SILL };

/** Piece sizes by detail level: column segments per storey, slab module, wall module (w, rows), facade module. */
const DETAIL = [
  { seg: 1, slab: 6, wallW: 3, wallRows: 1, facade: 6, pane: 3 },
  { seg: 2, slab: 3, wallW: 1.5, wallRows: 2, facade: 3, pane: 3 },
  { seg: 3, slab: 1.5, wallW: 1, wallRows: 3, facade: 1.5, pane: 1.5 },
];

function mulberry(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Cut [lo, hi] into modules of about `m`, on the lines `origin` + k·m (ends under half a module join their neighbour). */
function cuts(lo, hi, m, origin = 0) {
  const out = [lo];
  for (let v = Math.ceil((lo - origin + 1e-6) / m) * m + origin; v < hi - 1e-6; v += m) if (v - lo > 0.5 * m && hi - v > 0.5 * m) out.push(v);
  out.push(hi);
  return out;
}

export function buildTower(detail = 1) {
  const D = DETAIL[detail] ?? DETAIL[1];
  const rnd = mulberry(7);
  const pieces = [];
  const panes = [];
  /** carriers[s] = list of { area, pieces: [ids] } for storey s. */
  const carriers = Array.from({ length: STOREYS + 1 }, () => []);
  const add = (kind, storey, lo, hi, extra = {}) => {
    const size = [hi[0] - lo[0] - 2 * GAP, hi[1] - lo[1] - 2 * GAP, hi[2] - lo[2] - 2 * GAP];
    const pos = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
    const p = { id: pieces.length, kind, storey, size, pos, density: DENSITY[kind], shade: rnd(), tower: true, carrier: -1, stencil: 0, ...extra };
    p.mass = size[0] * size[1] * size[2] * p.density;
    pieces.push(p);
    return p;
  };

  const X0 = GX[0] - EDGE, X1 = GX[GX.length - 1] + EDGE;
  const Y0 = GY[0] - EDGE, Y1 = GY[GY.length - 1] + EDGE;
  const FX = GX[GX.length - 1] + FACADE; // facade centre plane, |x|
  const FY = GY[GY.length - 1] + FACADE;
  const FT = 0.2; // facade panel thickness

  for (let s = 0; s <= STOREYS; s++) {
    const z0 = s * H;
    const zc = z0 + CLEAR;
    const penthouse = s === STOREYS;

    // --- columns: each a stack of segments, one carrier
    if (!penthouse) {
      for (const x of GX) {
        for (const y of GY) {
          if (Math.abs(x) === CORE && y === 0) continue; // the core stands there
          const c = { area: COL * COL, pieces: [], x, y };
          for (let k = 0; k < D.seg; k++) {
            const a = z0 + (CLEAR * k) / D.seg;
            const b = z0 + (CLEAR * (k + 1)) / D.seg;
            c.pieces.push(add(Kind.Column, s, [x - COL / 2, y - COL / 2, a], [x + COL / 2, y + COL / 2, b], { carrier: carriers[s].length }).id);
          }
          carriers[s].push(c);
        }
      }
    }

    // --- core walls: four sides, each cut into strips (carriers) of stacked panels
    const WT = 0.3;
    const sides = [
      { axis: 1, at: -CORE, lo: -CORE - WT / 2, hi: CORE + WT / 2 }, // x = -3, runs along y
      { axis: 1, at: CORE, lo: -CORE - WT / 2, hi: CORE + WT / 2 },
      { axis: 0, at: -CORE, lo: -CORE + WT / 2, hi: CORE - WT / 2 }, // y = -3, runs along x between the others
      { axis: 0, at: CORE, lo: -CORE + WT / 2, hi: CORE - WT / 2 },
    ];
    for (const side of sides) {
      const n = Math.max(1, Math.round((side.hi - side.lo) / D.wallW));
      for (let i = 0; i < n; i++) {
        const a = side.lo + ((side.hi - side.lo) * i) / n;
        const b = side.lo + ((side.hi - side.lo) * (i + 1)) / n;
        const c = { area: (b - a) * WT, pieces: [], x: side.axis === 1 ? side.at : (a + b) / 2, y: side.axis === 1 ? (a + b) / 2 : side.at };
        for (let k = 0; k < D.wallRows; k++) {
          const za = z0 + (CLEAR * k) / D.wallRows;
          const zb = z0 + (CLEAR * (k + 1)) / D.wallRows;
          const lo = side.axis === 1 ? [side.at - WT / 2, a, za] : [a, side.at - WT / 2, za];
          const hi = side.axis === 1 ? [side.at + WT / 2, b, zb] : [b, side.at + WT / 2, zb];
          c.pieces.push(add(penthouse ? Kind.Plant : Kind.Wall, s, lo, hi, { carrier: carriers[s].length }).id);
        }
        carriers[s].push(c);
      }
    }

    // --- the slab over this storey, in panels (a cap over the core at the top)
    if (penthouse) {
      add(Kind.Plant, s, [-CORE - WT / 2, -CORE - WT / 2, zc], [CORE + WT / 2, CORE + WT / 2, zc + SLAB]);
      continue;
    }
    // (the joints wander from strip to strip and floor to floor, so no two panels are alike and
    // what lands is not a stack of equal tiles; the slab's edge is behind the facade, so none of it shows standing)
    const wander = (list, by) => list.map((v, k) => (k === 0 || k === list.length - 1 ? v : v + (rnd() - 0.5) * 2 * by));
    const ys = wander(cuts(Y0, Y1, D.slab), D.slab * 0.2);
    for (let j = 0; j + 1 < ys.length; j++) {
      const xs = wander(cuts(X0, X1, D.slab, D.slab === 6 ? 3 : 0), D.slab * 0.27);
      for (let i = 0; i + 1 < xs.length; i++) {
        const cx = (xs[i] + xs[i + 1]) / 2;
        const cy = (ys[j] + ys[j + 1]) / 2;
        // the lift and stair shaft: open inside the core (not at the coarsest detail, whose panels straddle it)
        if (detail > 0 && Math.abs(cx) < CORE - 0.2 && Math.abs(cy) < CORE - 0.2 && s < STOREYS - 1) continue;
        add(Kind.Slab, s, [xs[i], ys[j], zc], [xs[i + 1], ys[j + 1], zc + SLAB]);
      }
    }

    // --- facade: a spandrel band at each floor line with a ribbon of glass under it
    const top = s === STOREYS - 1 ? z0 + H + 0.6 : z0 + H; // the top band rises into a parapet
    const faces = [
      { axis: 1, at: -FX, lo: Y0 - FT - 0.02, hi: Y1 + FT + 0.02, out: [-1, 0] }, // -x face, wraps the corners
      { axis: 1, at: FX, lo: Y0 - FT - 0.02, hi: Y1 + FT + 0.02, out: [1, 0] },
      { axis: 0, at: -FY, lo: X0, hi: X1, out: [0, -1] },
      { axis: 0, at: FY, lo: X0, hi: X1, out: [0, 1] },
    ];
    for (const [f, face] of faces.entries()) {
      const box = (a, b, za, zb) => (face.axis === 1 ? [[face.at - FT / 2, a, za], [face.at + FT / 2, b, zb]] : [[a, face.at - FT / 2, za], [b, face.at + FT / 2, zb]]);
      const ms = cuts(face.lo, face.hi, D.facade, face.axis === 0 && D.facade === 6 ? 3 : 0);
      const bands = [];
      for (let i = 0; i + 1 < ms.length; i++) {
        const [lo, hi] = box(ms[i], ms[i + 1], z0 + SILL, top);
        const mid = (ms[i] + ms[i + 1]) / 2;
        const inStencil = f === 0 && s === STENCIL.s0 && mid < STENCIL.y0 && mid > STENCIL.y1;
        bands.push({ a: ms[i], b: ms[i + 1], id: add(Kind.Spandrel, s, lo, hi, { stencil: inStencil ? 1 : 0 }).id });
      }
      // panes (or, in the stencil's rectangle, solid panels that carry the number)
      const ps = cuts(face.lo, face.hi, D.pane);
      for (let i = 0; i + 1 < ps.length; i++) {
        const mid = (ps[i] + ps[i + 1]) / 2;
        const [lo, hi] = box(ps[i], ps[i + 1], z0, z0 + SILL);
        if (f === 0 && (s === STENCIL.s0 || s === STENCIL.s0 + 1) && mid < STENCIL.y0 && mid > STENCIL.y1) {
          add(Kind.Stencil, s, lo, hi, { stencil: 1 });
          continue;
        }
        const above = bands.find((b) => mid > b.a && mid < b.b).id;
        panes.push({ id: panes.length, storey: s, face: f, axis: face.axis, out: face.out, pos: [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2], size: [hi[0] - lo[0] - 0.04, hi[1] - lo[1] - 0.04, hi[2] - lo[2] - 0.03], above, below: -1, mid });
      }
    }
  }
  // each pane also watches the spandrel under it (the storey below's), to break when the two part
  const bandAt = new Map();
  for (const p of pieces) if (p.kind === Kind.Spandrel) bandAt.set(p.id, p);
  for (const pane of panes) {
    if (pane.storey === 0) continue;
    const up = pieces[pane.above];
    let best = -1, bestD = 1e9;
    for (const q of bandAt.values()) {
      if (q.storey !== pane.storey - 1) continue;
      const d = Math.abs(q.pos[0] - up.pos[0]) + Math.abs(q.pos[1] - up.pos[1]);
      if (d < bestD) [best, bestD] = [q.id, d];
    }
    pane.below = best;
  }

  // --- things of known size beside it: cars on and off the road, lamp posts along it
  const props = [];
  const car = (x, y, heading, tint) => {
    // 4.4 m long, 1.8 wide, 1.45 high: a body and a cabin
    const along = heading === 0 ? [4.4, 1.8] : [1.8, 4.4];
    const cab = heading === 0 ? [2.3, 1.62] : [1.62, 2.3];
    const body = add(Kind.CarBody, -1, [x - along[0] / 2, y - along[1] / 2, 0.02], [x + along[0] / 2, y + along[1] / 2, 0.95], { tower: false, tint });
    const cabin = add(Kind.CarCab, -1, [x - cab[0] / 2 - (heading === 0 ? 0.25 : 0), y - cab[1] / 2 - (heading === 0 ? 0 : 0.25), 0.95], [x + cab[0] / 2 - (heading === 0 ? 0.25 : 0), y + cab[1] / 2 - (heading === 0 ? 0 : 0.25), 1.48], { tower: false, tint });
    props.push({ type: 'car', body: body.id, cabin: cabin.id });
  };
  car(-22, -30.2, 0, 0); // on the road
  car(-4, -33.8, 0, 1);
  car(21, -30.2, 0, 2);
  car(-16.5, -19, 1, 3); // parked on the apron
  car(-19.5, -19.4, 1, 1);
  car(15, 21, 0, 2);
  for (let i = -2; i <= 2; i++) {
    const x = i * 28 + 6;
    const post = add(Kind.Post, -1, [x - 0.11, -26.6 - 0.11, 0], [x + 0.11, -26.6 + 0.11, 8], { tower: false });
    const arm = add(Kind.Post, -1, [x - 0.09, -28.6, 8], [x + 0.09, -26.49, 8.16], { tower: false });
    props.push({ type: 'post', post: post.id, arm: arm.id });
  }

  const welds = findWelds(pieces);
  const mass = pieces.reduce((a, p) => a + (p.tower ? p.mass : 0), 0);
  return { detail, pieces, panes, carriers, welds, props, mass, bounds: { X0, X1, Y0, Y1, top: STOREYS * H } };
}

/**
 * One weld per pair of pieces whose faces touch (a joint's width apart), at the middle of the
 * patch they share. `axis` is the direction across the joint (2: one stands on the other).
 */
function findWelds(pieces) {
  const TOUCH = 0.06;
  const PATCH = 0.08;
  const CELL = 3.5;
  const grid = new Map();
  const key = (i, j, k) => (i + 512) * 1048576 + (j + 512) * 1024 + (k + 512);
  const box = pieces.map((p) => ({ lo: p.pos.map((c, a) => c - p.size[a] / 2), hi: p.pos.map((c, a) => c + p.size[a] / 2) }));
  pieces.forEach((p, id) => {
    const b = box[id];
    for (let i = Math.floor((b.lo[0] - TOUCH) / CELL); i <= Math.floor((b.hi[0] + TOUCH) / CELL); i++)
      for (let j = Math.floor((b.lo[1] - TOUCH) / CELL); j <= Math.floor((b.hi[1] + TOUCH) / CELL); j++)
        for (let k = Math.floor((b.lo[2] - TOUCH) / CELL); k <= Math.floor((b.hi[2] + TOUCH) / CELL); k++) {
          const c = key(i, j, k);
          const list = grid.get(c);
          if (list) list.push(id);
          else grid.set(c, [id]);
        }
  });
  const seen = new Set();
  const welds = [];
  for (const list of grid.values()) {
    for (let m = 0; m < list.length; m++) {
      for (let n = m + 1; n < list.length; n++) {
        const [a, b] = list[m] < list[n] ? [list[m], list[n]] : [list[n], list[m]];
        const pairKey = a * 65536 + b;
        if (seen.has(pairKey)) continue;
        seen.add(pairKey);
        const A = box[a], B = box[b];
        // the gap along each axis (negative: they overlap that much)
        const gap = [0, 1, 2].map((x) => Math.max(A.lo[x] - B.hi[x], B.lo[x] - A.hi[x]));
        const across = gap.findIndex((g) => g > -1e-4 && g <= TOUCH);
        if (across < 0) continue;
        const others = [0, 1, 2].filter((x) => x !== across);
        if (others.some((x) => -gap[x] < PATCH)) continue;
        const at = [0, 1, 2].map((x) => (Math.max(A.lo[x], B.lo[x]) + Math.min(A.hi[x], B.hi[x])) / 2);
        const patch = others.reduce((area, x) => area * -gap[x], 1);
        welds.push({ a, b, at, axis: across, patch });
      }
    }
  }
  // footings: what stands on the ground is held to it (a: -1 is the ground)
  pieces.forEach((p, id) => {
    if (box[id].lo[2] > TOUCH) return;
    if (p.kind === Kind.CarBody || p.kind === Kind.CarCab) return;
    welds.push({ a: -1, b: id, at: [p.pos[0], p.pos[1], 0], axis: 2, patch: p.size[0] * p.size[1] });
  });
  return welds;
}
