// One test article: a concrete-frame block described as architectural pieces. Columns on a 6 m
// grid, a lift core of wall strips, floor slabs in panels whose joints wander, and one of three
// facades. Every piece is an axis-aligned box as built. Glass panes are not solver bodies: each
// hangs from a piece (its host) and shatters into shards.
//
// Ported from the tower prototype (prototypes/tower-collapse/src/tower.js) and widened: any
// footprint and height, three facade types, a number stencilled on two opposite faces.

import { mulberry } from './rng.ts';
import {
  BAY, type Building, type Carrier, CLEAR, COL, CORE, EDGE, Facade, GAP, H, Kind, Material, type Pane, type Piece, SILL, SLAB, type Vec3, WALL_T,
} from './types.ts';

export interface BuildingSpec {
  id: number;
  number: string;
  x: number;
  y: number;
  storeys: number;
  bays: [number, number];
  facade: Facade;
  tone: number;
  /** The core's offset along y, in bays (-1, 0 or 1). */
  coreShift: number;
  /** 0: the number goes on the two faces across x; 1: on the two across y. */
  stencilAxis: 0 | 1;
  roofUnits: number;
  seed: number;
}

/** Tones from this index up are brick (render/pieces.ts holds the colours). */
export const BRICK_TONE = 3;
export const TONE_COUNT = 6;

/** Tonnes per cubic metre, by kind (a facade panel is lighter than structure; a car is mostly air). */
export const DENSITY: Record<Kind, number> = {
  [Kind.Slab]: 2.4, [Kind.Column]: 2.4, [Kind.Wall]: 2.4, [Kind.Panel]: 2.0, [Kind.Roof]: 1.6, [Kind.Car]: 0.14, [Kind.Post]: 1.2, [Kind.Sign]: 1.2, [Kind.Mast]: 1.4,
};
/** Dollars per cubic metre in place, by kind (structure with its formwork and steel; precast or brick-faced panels). */
const COST: Record<Kind, number> = {
  [Kind.Slab]: 950, [Kind.Column]: 1300, [Kind.Wall]: 1100, [Kind.Panel]: 1500, [Kind.Roof]: 900, [Kind.Car]: 0, [Kind.Post]: 0, [Kind.Sign]: 0, [Kind.Mast]: 0,
};
/** Dollars per square metre of glazing. */
const GLASS_COST = 700;

/** Cut [lo, hi] into modules of about `m`, on the lines `origin` + k*m (ends under half a module join their neighbour). */
export function cuts(lo: number, hi: number, m: number, origin = 0): number[] {
  const out = [lo];
  for (let v = Math.ceil((lo - origin + 1e-6) / m) * m + origin; v < hi - 1e-6; v += m) if (v - lo > 0.5 * m && hi - v > 0.5 * m) out.push(v);
  out.push(hi);
  return out;
}

/** A piece from its corners (shrunk by the joint), appended to `pieces`. */
export function addPiece(pieces: Piece[], kind: Kind, material: Material, building: number, storey: number, lo: Vec3, hi: Vec3, shade: number, extra: Partial<Piece> = {}): Piece {
  const size: Vec3 = [hi[0] - lo[0] - 2 * GAP, hi[1] - lo[1] - 2 * GAP, hi[2] - lo[2] - 2 * GAP];
  const pos: Vec3 = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
  const volume = size[0] * size[1] * size[2];
  const p: Piece = {
    id: pieces.length, kind, material, building, storey, pos, size, mass: volume * DENSITY[kind], value: Math.round(volume * COST[kind]), carrier: -1,
    structural: kind === Kind.Slab || kind === Kind.Column || kind === Kind.Wall, shade, tint: 0, prop: -1, heading: 0, ...extra,
  };
  pieces.push(p);
  return p;
}

/** Build `spec` into `pieces` and `panes` (appended), and return the building's record. */
export function buildBuilding(spec: BuildingSpec, pieces: Piece[], panes: Pane[]): Building {
  const rnd = mulberry(spec.seed);
  const [nx, ny] = spec.bays;
  const { storeys, facade } = spec;
  const B = spec.id;
  const GX = Array.from({ length: nx + 1 }, (_, k) => (k - nx / 2) * BAY);
  const GY = Array.from({ length: ny + 1 }, (_, k) => (k - ny / 2) * BAY);
  const cy = spec.coreShift * BAY;
  const first = pieces.length;
  const paneFirst = panes.length;
  const brick = spec.tone >= BRICK_TONE;
  const panelMaterial = brick ? Material.Brick : Material.Concrete;
  const carriers: Carrier[][] = Array.from({ length: storeys }, () => []);
  const at = (v: Vec3): Vec3 => [v[0] + spec.x, v[1] + spec.y, v[2]];
  const add = (kind: Kind, storey: number, lo: Vec3, hi: Vec3, extra: Partial<Piece> = {}) =>
    addPiece(pieces, kind, kind === Kind.Panel ? panelMaterial : Material.Concrete, B, storey, at(lo), at(hi), rnd(), extra);

  const X0 = GX[0] - EDGE, X1 = GX[nx] + EDGE;
  const Y0 = GY[0] - EDGE, Y1 = GY[ny] + EDGE;
  /** Facade panel thickness, and its centre plane's distance from the building's middle. */
  const FT = facade === Facade.Punched ? 0.25 : facade === Facade.Curtain ? 0.16 : 0.2;
  const FX = GX[nx] + EDGE + 0.02 + FT / 2;
  const FY = GY[ny] + EDGE + 0.02 + FT / 2;
  /** How much of a storey a curtain wall's band covers (the slab edge and a little more). */
  const BAND = 0.55;

  // --- where the number goes: both faces across `axis`, two storeys near the top on a long face, one on a short one
  const axis = spec.stencilAxis;
  const faceLength = (axis === 0 ? ny : nx) * BAY;
  const big = faceLength >= 24 && storeys >= 8;
  const s0 = Math.max(1, storeys - (big ? 3 : 2));
  const solidStoreys = big ? [s0, s0 + 1] : [s0];
  const half = big ? 6 : 3;
  const solidTop = facade === Facade.Ribbon ? SILL : facade === Facade.Curtain ? H - BAND : H - 0.5;
  const stencilLocal = big ? { z0: s0 * H + 0.05, z1: (s0 + 1) * H + solidTop - 0.05 } : { z0: s0 * H - 0.45, z1: s0 * H + 2.55 };
  const centre = axis === 0 ? spec.y : spec.x;
  const stencil = { axis, a0: centre - half, a1: centre + half, z0: stencilLocal.z0, z1: stencilLocal.z1 };
  const inSolid = (faceAxis: number, s: number, mid: number) => faceAxis === axis && solidStoreys.includes(s) && Math.abs(mid) < half;
  /** Whether a facade box on a face across the stencil axis overlaps the number's rectangle (so it may carry ink). */
  const inked = (faceAxis: number, a: number, b: number, za: number, zb: number) => faceAxis === axis && b > -half && a < half && zb > stencil.z0 && za < stencil.z1;

  for (let s = 0; s < storeys; s++) {
    const z0 = s * H;
    const zc = z0 + CLEAR;

    // --- columns, one a storey, each a carrier
    for (const x of GX) {
      for (const y of GY) {
        if (Math.abs(x) <= CORE + 0.01 && Math.abs(y - cy) <= CORE + 0.01) continue; // the core stands there
        const p = add(Kind.Column, s, [x - COL / 2, y - COL / 2, z0], [x + COL / 2, y + COL / 2, zc], { carrier: carriers[s].length });
        carriers[s].push({ area: COL * COL, x: x + spec.x, y: y + spec.y, pieces: [p.id] });
      }
    }

    // --- core walls: four sides, each cut into strips 1.5 m wide, each strip a carrier
    const sides = [
      { along: 1, at: -CORE, lo: cy - CORE - WALL_T / 2, hi: cy + CORE + WALL_T / 2 }, // x = -3, runs along y
      { along: 1, at: CORE, lo: cy - CORE - WALL_T / 2, hi: cy + CORE + WALL_T / 2 },
      { along: 0, at: cy - CORE, lo: -CORE + WALL_T / 2, hi: CORE - WALL_T / 2 }, // runs along x between the other two
      { along: 0, at: cy + CORE, lo: -CORE + WALL_T / 2, hi: CORE - WALL_T / 2 },
    ];
    for (const side of sides) {
      const n = Math.max(1, Math.round((side.hi - side.lo) / 1.5));
      for (let i = 0; i < n; i++) {
        const a = side.lo + ((side.hi - side.lo) * i) / n;
        const b = side.lo + ((side.hi - side.lo) * (i + 1)) / n;
        const lo: Vec3 = side.along === 1 ? [side.at - WALL_T / 2, a, z0] : [a, side.at - WALL_T / 2, z0];
        const hi: Vec3 = side.along === 1 ? [side.at + WALL_T / 2, b, zc] : [b, side.at + WALL_T / 2, zc];
        const p = add(Kind.Wall, s, lo, hi, { carrier: carriers[s].length });
        carriers[s].push({ area: (b - a) * WALL_T, x: (side.along === 1 ? side.at : (a + b) / 2) + spec.x, y: (side.along === 1 ? (a + b) / 2 : side.at) + spec.y, pieces: [p.id] });
      }
    }

    // --- the slab over this storey, in panels. The joints wander from strip to strip and floor to
    // floor, so no two panels are alike and what lands is not a stack of equal tiles; the slab's
    // edge is behind the facade, so none of it shows standing.
    // (the joints along the core's walls stay put, so every wall strip has slab over it and under it)
    const wander = (list: number[], by: number, about: number) =>
      list.map((v, k) => (k === 0 || k === list.length - 1 || Math.abs(Math.abs(v - about) - CORE) < 0.01 ? v : v + (rnd() - 0.5) * 2 * by));
    const ys = wander(cuts(Y0, Y1, 3), 0.6, cy);
    for (let j = 0; j + 1 < ys.length; j++) {
      const xs = wander(cuts(X0, X1, 3), 0.8, 0);
      for (let i = 0; i + 1 < xs.length; i++) {
        const mx = (xs[i] + xs[i + 1]) / 2;
        const my = (ys[j] + ys[j + 1]) / 2;
        // the lift and stair shaft is open inside the core, except under the roof
        if (Math.abs(mx) < CORE - 0.2 && Math.abs(my - cy) < CORE - 0.2 && s < storeys - 1) continue;
        add(Kind.Slab, s, [xs[i], ys[j], zc], [xs[i + 1], ys[j + 1], zc + SLAB]);
      }
    }

    // --- facade
    const top = s === storeys - 1 ? z0 + H + 0.6 : z0 + H; // the top band rises into a parapet
    const faces = [
      { axis: 0, at: -FX, lo: Y0 - FT - 0.02, hi: Y1 + FT + 0.02, out: [-1, 0] as [number, number] }, // the -x face, wraps the corners
      { axis: 0, at: FX, lo: Y0 - FT - 0.02, hi: Y1 + FT + 0.02, out: [1, 0] as [number, number] },
      { axis: 1, at: -FY, lo: X0, hi: X1, out: [0, -1] as [number, number] },
      { axis: 1, at: FY, lo: X0, hi: X1, out: [0, 1] as [number, number] },
    ];
    faces.forEach((face, f) => {
      // a box on this face: `a`..`b` along it, `za`..`zb` up it, `t` thick, pushed `off` out from the facade plane
      const box = (a: number, b: number, za: number, zb: number, t = FT, off = 0): [Vec3, Vec3] => {
        const c = face.at + Math.sign(face.at) * off;
        return face.axis === 0 ? [[c - t / 2, a, za], [c + t / 2, b, zb]] : [[a, c - t / 2, za], [b, c + t / 2, zb]];
      };
      const pane = (a: number, b: number, za: number, zb: number, host: number, t: number, off: number) => {
        const [lo, hi] = box(a, b, za, zb, t, off);
        const size: Vec3 = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
        panes.push({
          id: panes.length, building: B, storey: s, face: f, out: face.out, pos: at([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2]), size, host,
          value: Math.round((b - a) * (zb - za) * GLASS_COST),
        });
      };
      const tintOf = (a: number, b: number, za: number, zb: number) => (inked(face.axis, a, b, za, zb) ? 1 : 0);
      const ms = cuts(face.lo, face.hi, 3);
      for (let i = 0; i + 1 < ms.length; i++) {
        const [a, b] = [ms[i], ms[i + 1]];
        const mid = (a + b) / 2;
        const solid = inSolid(face.axis, s, mid);
        if (facade === Facade.Punched) {
          // a wall panel a storey high with a window in it (none where the number is)
          const wide = Math.min(1.5, b - a - 0.9);
          const windowed = !solid && wide > 0.5;
          const p = add(Kind.Panel, s, ...box(a, b, z0, top), { tint: windowed ? 2 : tintOf(a, b, z0, top) });
          if (windowed) pane(mid - wide / 2, mid + wide / 2, z0 + 0.95, z0 + 2.55, p.id, 0.05, FT / 2 + 0.03);
          continue;
        }
        // a band at the floor line, glass under it (or a solid panel where the number is)
        const sill = facade === Facade.Ribbon ? SILL : H - BAND;
        const band = add(Kind.Panel, s, ...box(a, b, z0 + sill, top), { tint: tintOf(a, b, z0 + sill, top) });
        if (solid) {
          add(Kind.Panel, s, ...box(a, b, z0, z0 + sill), { tint: 1 });
          continue;
        }
        const module = facade === Facade.Curtain ? 1.5 : 3;
        const n = Math.max(1, Math.round((b - a) / module));
        for (let k = 0; k < n; k++) pane(a + ((b - a) * k) / n + 0.02, a + ((b - a) * (k + 1)) / n - 0.02, z0 + 0.015, z0 + sill - 0.015, band.id, 0.08, 0);
      }
    });
  }

  // --- on the roof: a plant room over the core, and a few units
  const zr = storeys * H;
  const top = storeys - 1;
  const roof = (lo: Vec3, hi: Vec3) => add(Kind.Roof, top, lo, hi);
  roof([-CORE - WALL_T / 2, cy - CORE - WALL_T / 2, zr], [-CORE + WALL_T / 2, cy + CORE + WALL_T / 2, zr + 2.6]);
  roof([CORE - WALL_T / 2, cy - CORE - WALL_T / 2, zr], [CORE + WALL_T / 2, cy + CORE + WALL_T / 2, zr + 2.6]);
  roof([-CORE + WALL_T / 2, cy - CORE - WALL_T / 2, zr], [CORE - WALL_T / 2, cy - CORE + WALL_T / 2, zr + 2.6]);
  roof([-CORE + WALL_T / 2, cy + CORE - WALL_T / 2, zr], [CORE - WALL_T / 2, cy + CORE + WALL_T / 2, zr + 2.6]);
  roof([-CORE - WALL_T / 2, cy - CORE - WALL_T / 2, zr + 2.6], [CORE + WALL_T / 2, cy + CORE + WALL_T / 2, zr + 2.9]);
  for (let k = 0; k < spec.roofUnits; k++) {
    // a unit on the open roof, clear of the plant room and the parapet
    const w = 1.6 + rnd() * 1.4, d = 1.2 + rnd() * 0.8, h = 0.9 + rnd() * 0.7;
    const side = rnd() < 0.5 ? -1 : 1;
    const ux = (rnd() - 0.5) * Math.max(0, X1 - X0 - w - 2.4);
    const free = side < 0 ? cy - CORE - 0.6 - (Y0 + 1.2) : Y1 - 1.2 - (cy + CORE + 0.6);
    if (free < d + 0.2) continue;
    const uy = side < 0 ? Y0 + 1.2 + d / 2 + rnd() * (free - d) : cy + CORE + 0.6 + d / 2 + rnd() * (free - d);
    roof([ux - w / 2, uy - d / 2, zr], [ux + w / 2, uy + d / 2, zr + h]);
  }

  const end = pieces.length;
  const storeyMass = new Array<number>(storeys).fill(0);
  let mass = 0;
  let value = 0;
  const lo: Vec3 = [Infinity, Infinity, 0];
  const hi: Vec3 = [-Infinity, -Infinity, 0];
  for (let i = first; i < end; i++) {
    const p = pieces[i];
    storeyMass[p.storey] += p.mass;
    mass += p.mass;
    value += p.value;
    for (let a = 0; a < 3; a++) {
      lo[a] = Math.min(lo[a], p.pos[a] - p.size[a] / 2);
      hi[a] = Math.max(hi[a], p.pos[a] + p.size[a] / 2);
    }
  }
  for (let i = paneFirst; i < panes.length; i++) value += panes[i].value;
  return {
    id: B, number: spec.number, x: spec.x, y: spec.y, storeys, bays: spec.bays, core: [spec.x, spec.y + cy], facade, tone: spec.tone, first, end, paneFirst, paneEnd: panes.length, lo, hi, carriers, mass,
    storeyMass, value, stencil,
  };
}
