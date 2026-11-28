// What holds a building up, as two rules on the CPU. No GPU, no solver: this is pure logic.
//
// 1. Connection. The pieces and the pairs that touch (welds.ts) are a graph. Whatever is no
//    longer joined to the ground through standing structure (slabs, columns, core walls) falls.
//    Facade and roof pieces carry nothing: they stay only while joined to standing structure,
//    directly or through facade of their own storey.
//
// 2. Overload. Each storey's carriers (columns and strips of core wall) are checked as supports
//    under a rigid load: each takes its share of the weight above by area, plus its share of the
//    overturning moment when the supports are no longer under the centre of the load. A carrier
//    asked for more than `margin` times its storey's design stress fails, the most loaded line
//    first, so failure walks across a storey a wave at a time (the caller spaces the waves).
//
// The idea of deciding what stands from a graph and a per-storey load check is Voxel City's
// (sbobyn/three-voxel-destruction, MIT, src/structure.ts). The rule here is a different one,
// first written for the tower prototype: supports under a rigid block, with the moment.

import { type Building, G, type Piece, type Vec3, type Welds } from './types.ts';

export const RULES = {
  /** A carrier fails at this many times its storey's design stress. */
  margin: 1.7,
  /** Upper storeys are sized as if they carried at least this share of the building: a column has a least size. */
  minLoad: 0.5,
  /** A disconnected part with fewer structural pieces than this falls as loose pieces; a bigger one falls as one body. */
  smallPart: 10,
};
export type Rules = typeof RULES;

export interface Support {
  area: number;
  x: number;
  y: number;
}

export interface SupportCheck {
  /**
   * 'stable'  nothing is overloaded;
   * 'failing' the supports in `crush` fail now and more may follow;
   * 'hinge'   what is left is one line under a load whose centre is outside it: the storey has
   *           failed, and that line holds for a moment as the hinge the part above turns on;
   * 'gone'    nothing is left under the load (or `crush` takes the last of it).
   */
  status: 'stable' | 'failing' | 'hinge' | 'gone';
  /** Indices into the supports given. */
  crush: number[];
  /** The most loaded support's stress, as a multiple of the failure stress (over 1: it fails). */
  worst: number;
}

/**
 * The stress (kPa) on each of `supports` under a rigid load of `weight` kN whose centre is at
 * `centre`: its share by area, plus its share of the moment of the load about the supports' own centre.
 */
export function supportStress(supports: Support[], weight: number, centre: [number, number]) {
  const S = supports;
  const A = S.reduce((a, c) => a + c.area, 0);
  const cx = S.reduce((a, c) => a + c.area * c.x, 0) / A;
  const cy = S.reduce((a, c) => a + c.area * c.y, 0) / A;
  const Iy = S.reduce((a, c) => a + c.area * (c.x - cx) ** 2, 0) + 1e-6;
  const Ix = S.reduce((a, c) => a + c.area * (c.y - cy) ** 2, 0) + 1e-6;
  const ex = centre[0] - cx;
  const ey = centre[1] - cy;
  const stress = S.map((c) => weight / A + (weight * ex * (c.x - cx)) / Iy + (weight * ey * (c.y - cy)) / Ix);
  return { stress, cx, cy, ex, ey };
}

/**
 * One wave of the overload rule: `supports` under a rigid load of `weight` kN whose centre is at
 * `centre`, each failing at `fail` kPa.
 */
export function checkSupports(supports: Support[], weight: number, centre: [number, number], fail: number): SupportCheck {
  const S = supports;
  if (!S.length) return { status: 'gone', crush: [], worst: Infinity };
  const { stress, cx, cy, ex, ey } = supportStress(S, weight, centre);
  const worst = Math.max(...stress);
  if (worst <= fail) return { status: 'stable', crush: [], worst: worst / fail };
  // is the load outside what holds it? (its centre past the supports' reach along the way it leans)
  const off = Math.hypot(ex, ey);
  const e = off || 1;
  const along = (c: Support) => ((c.x - cx) * ex + (c.y - cy) * ey) / e;
  const reach = Math.max(...S.map(along));
  const spread = reach - Math.min(...S.map(along));
  if (off > 0.3 && off > reach && spread < 1) return { status: 'hinge', crush: [], worst: worst / fail };
  // the most overloaded line goes: those within a metre (along the lean) of the worst one
  const k = stress.indexOf(worst);
  const crush: number[] = [];
  S.forEach((c, i) => {
    if (stress[i] > fail && (off < 0.3 ? stress[i] > 0.85 * worst : Math.abs(along(c) - along(S[k])) < 1)) crush.push(i);
  });
  return { status: crush.length < S.length ? 'failing' : 'gone', crush, worst: worst / fail };
}

/** A connected part of a building that no longer reaches the ground. */
export interface Part {
  /** Piece ids. */
  pieces: number[];
  /** How many of them are structure. */
  structural: number;
  mass: number;
  lo: Vec3;
  hi: Vec3;
  /** The lowest storey any of its structure belongs to (-1: it has none). */
  storey: number;
}

export interface StoreyCheck extends SupportCheck {
  storey: number;
  /** Carrier indices (into `building.carriers[storey]`) that fail in this wave. */
  carriers: number[];
  /** The carriers still standing in that storey before this wave. */
  standing: number[];
}

export class Structure {
  readonly first: number;
  readonly n: number;
  /** 1 while a piece (by id - first) is part of the standing building. */
  readonly standing: Uint8Array;
  /** Tonnes riding on each storey's carriers as built, their area, what they hold together (kN), and the stress a carrier fails at (kPa). */
  readonly designLoad: Float64Array;
  readonly designArea: Float64Array;
  readonly capacity: Float64Array;
  readonly failStress: Float64Array;
  private readonly adjStart: Int32Array;
  private readonly adj: Int32Array;
  private readonly ground: Uint8Array;
  private readonly building: Building;
  private readonly pieces: Piece[];
  readonly rules: Rules;

  constructor(building: Building, pieces: Piece[], welds: Welds, rules: Rules = RULES) {
    this.building = building;
    this.pieces = pieces;
    this.rules = rules;
    const first = (this.first = building.first);
    const n = (this.n = building.end - building.first);
    this.standing = new Uint8Array(n).fill(1);
    this.ground = new Uint8Array(n);
    const degree = new Int32Array(n + 1);
    const mine = (id: number) => id >= first && id < building.end;
    for (let w = 0; w < welds.a.length; w++) {
      if (!mine(welds.a[w]) || !mine(welds.b[w])) continue;
      degree[welds.a[w] - first]++;
      degree[welds.b[w] - first]++;
    }
    this.adjStart = new Int32Array(n + 1);
    for (let i = 0; i < n; i++) this.adjStart[i + 1] = this.adjStart[i] + degree[i];
    this.adj = new Int32Array(this.adjStart[n]);
    const fill = this.adjStart.slice(0, n);
    for (let w = 0; w < welds.a.length; w++) {
      if (!mine(welds.a[w]) || !mine(welds.b[w])) continue;
      const [a, b] = [welds.a[w] - first, welds.b[w] - first];
      this.adj[fill[a]++] = b;
      this.adj[fill[b]++] = a;
    }
    const S = building.storeys;
    this.designLoad = new Float64Array(S);
    this.designArea = new Float64Array(S);
    this.capacity = new Float64Array(S);
    this.failStress = new Float64Array(S);
    const mx = new Float64Array(S);
    const my = new Float64Array(S);
    for (let i = 0; i < n; i++) {
      const p = pieces[first + i];
      if (p.pos[2] - p.size[2] / 2 < 0.06) this.ground[i] = 1;
      for (let s = 0; s <= p.storey && s < S; s++) {
        if (!this.rides(p, s)) continue;
        this.designLoad[s] += p.mass;
        mx[s] += p.mass * p.pos[0];
        my[s] += p.mass * p.pos[1];
      }
    }
    for (let s = 0; s < S; s++) {
      const load = Math.max(this.designLoad[s], rules.minLoad * building.mass);
      this.designArea[s] = building.carriers[s].reduce((a, c) => a + c.area, 0);
      this.capacity[s] = rules.margin * G * load;
      // each storey is sized for its own worst carrier as built (the load is seldom right over the middle of what carries it)
      const asBuilt = supportStress(building.carriers[s], load * G, [mx[s] / this.designLoad[s], my[s] / this.designLoad[s]]);
      this.failStress[s] = rules.margin * Math.max(...asBuilt.stress);
    }
  }

  /** Whether piece `p` rides on storey `s`'s carriers: everything above them, and that storey's own slab and facade. */
  private rides(p: Piece, s: number): boolean {
    return p.storey > s || (p.storey === s && p.carrier < 0);
  }

  isStanding(id: number): boolean {
    return this.standing[id - this.first] === 1;
  }

  /** Pieces leave the standing building (broken out, crushed, or gone down with a falling part). */
  remove(ids: Iterable<number>): void {
    for (const id of ids) this.standing[id - this.first] = 0;
  }

  /** As built again. */
  restore(): void {
    this.standing.fill(1);
  }

  /** Carrier indices of storey `s` that still stand. */
  standingCarriers(s: number): number[] {
    const out: number[] = [];
    this.building.carriers[s].forEach((c, k) => {
      if (c.pieces.every((id) => this.isStanding(id))) out.push(k);
    });
    return out;
  }

  /** The standing mass riding on storey `s`'s carriers (tonnes), and where its centre is. */
  loadOn(s: number): { mass: number; x: number; y: number } {
    let m = 0, x = 0, y = 0;
    for (let i = 0; i < this.n; i++) {
      if (!this.standing[i]) continue;
      const p = this.pieces[this.first + i];
      if (!this.rides(p, s)) continue;
      m += p.mass;
      x += p.mass * p.pos[0];
      y += p.mass * p.pos[1];
    }
    return m > 0 ? { mass: m, x: x / m, y: y / m } : { mass: 0, x: this.building.x, y: this.building.y };
  }

  /** The standing pieces riding on storey `s`'s carriers. */
  partAbove(s: number): number[] {
    const out: number[] = [];
    for (let i = 0; i < this.n; i++) if (this.standing[i] && this.rides(this.pieces[this.first + i], s)) out.push(this.first + i);
    return out;
  }

  /** One wave of the overload rule on storey `s`. */
  check(s: number): StoreyCheck {
    const standing = this.standingCarriers(s);
    const load = this.loadOn(s);
    if (load.mass <= 0) return { storey: s, status: 'stable', crush: [], carriers: [], standing, worst: 0 };
    const cs = this.building.carriers[s];
    const r = checkSupports(standing.map((k) => cs[k]), load.mass * G, [load.x, load.y], this.failStress[s]);
    return { storey: s, ...r, carriers: r.crush.map((i) => standing[i]), standing };
  }

  /**
   * The overload rule over the whole building: the storey whose carriers are asked for most,
   * if any is asked for too much (and still has carriers: a storey with none left is the
   * connection rule's business).
   */
  overloaded(): StoreyCheck | null {
    let worst: StoreyCheck | null = null;
    for (let s = this.building.storeys - 1; s >= 0; s--) {
      const c = this.check(s);
      if (c.status === 'stable' || c.status === 'gone' && !c.standing.length) continue;
      if (!worst || c.worst > worst.worst) worst = c;
    }
    return worst;
  }

  /** The connection rule: the standing parts no longer joined to the ground. */
  unsupported(): Part[] {
    const { n, first, pieces, standing, adjStart, adj } = this;
    const reached = new Uint8Array(n);
    const queue = new Int32Array(n);
    let head = 0, tail = 0;
    // structure reaches the ground through structure
    for (let i = 0; i < n; i++) {
      if (standing[i] && this.ground[i] && pieces[first + i].structural) {
        reached[i] = 1;
        queue[tail++] = i;
      }
    }
    while (head < tail) {
      const i = queue[head++];
      for (let e = adjStart[i]; e < adjStart[i + 1]; e++) {
        const j = adj[e];
        if (standing[j] && !reached[j] && pieces[first + j].structural) {
          reached[j] = 1;
          queue[tail++] = j;
        }
      }
    }
    // facade and roof pieces hang on standing structure, on the ground, or on a supported neighbour of their own storey
    head = 0;
    for (let i = 0; i < n; i++) {
      if (standing[i] && this.ground[i] && !reached[i]) {
        reached[i] = 1;
        queue[tail++] = i;
      }
    }
    while (head < tail) {
      const i = queue[head++];
      const pi = pieces[first + i];
      for (let e = adjStart[i]; e < adjStart[i + 1]; e++) {
        const j = adj[e];
        if (!standing[j] || reached[j]) continue;
        const pj = pieces[first + j];
        if (pj.structural || (!pi.structural && pj.storey !== pi.storey)) continue;
        reached[j] = 1;
        queue[tail++] = j;
      }
    }
    // what is left, by connected part
    const parts: Part[] = [];
    const seen = new Uint8Array(n);
    for (let start = 0; start < n; start++) {
      if (!standing[start] || reached[start] || seen[start]) continue;
      const part: Part = { pieces: [], structural: 0, mass: 0, lo: [Infinity, Infinity, Infinity], hi: [-Infinity, -Infinity, -Infinity], storey: -1 };
      head = tail = 0;
      queue[tail++] = start;
      seen[start] = 1;
      while (head < tail) {
        const i = queue[head++];
        const p = pieces[first + i];
        part.pieces.push(first + i);
        part.mass += p.mass;
        if (p.structural) {
          part.structural++;
          part.storey = part.storey < 0 ? p.storey : Math.min(part.storey, p.storey);
        }
        for (let a = 0; a < 3; a++) {
          part.lo[a] = Math.min(part.lo[a], p.pos[a] - p.size[a] / 2);
          part.hi[a] = Math.max(part.hi[a], p.pos[a] + p.size[a] / 2);
        }
        for (let e = adjStart[i]; e < adjStart[i + 1]; e++) {
          const j = adj[e];
          if (standing[j] && !reached[j] && !seen[j]) {
            seen[j] = 1;
            queue[tail++] = j;
          }
        }
      }
      parts.push(part);
    }
    return parts;
  }

  /** The share of the building's mass still standing, 0 to 1. */
  standingShare(): number {
    let m = 0;
    for (let i = 0; i < this.n; i++) if (this.standing[i]) m += this.pieces[this.first + i].mass;
    return m / this.building.mass;
  }
}
