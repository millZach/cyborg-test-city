// The "Downtown" massing (mix B of the shapes prototype, tag prototype/building-shapes): which
// height map each lot of the city builds. The core blocks get podium-plus-tower buildings, the
// tall ones stepped back as wedding cakes; the outer ring gets mid-rise L- and U-plans round
// courtyards; most buildings get a roof plant room. The untrimmed recipes draw the same random
// numbers as the prototype's, so they give its height maps; `MassingTrims` are the trims that
// fit the city to the body cap at 60 fps (shapes-build.result.md has the measurements).

import { MASSED_BAY, MASSED_MAX_BAYS } from './massed-building.ts';

export interface MassingLot {
  id: number;
  /** A core (inner 3 x 3) block's building. */
  core: boolean;
  /** -1 a full block, 0 half a block split along x, 1 split along y. */
  split: -1 | 0 | 1;
  /** Where today's box stands (its grid centre). */
  center: [number, number];
  /** The lot's usable rectangle, pavement taken off: [minX, minY, maxX, maxY]. */
  rect: [number, number, number, number];
  storeys: number;
  bays: [number, number];
}


export interface LotMassing {
  nx: number;
  ny: number;
  /** World centre of the bay grid. */
  center: [number, number];
  /** Storeys on each bay, h[x * ny + y]. */
  heights: number[];
  plant: [number, number][];
}

/** The trims, massing first (shapes-build.md): each is off at its default. */
export interface MassingTrims {
  /** Widest podium, bays (the prototype's 5 or 6). */
  podiumMaxBays: number;
  /** Tallest podium, storeys (the prototype's 2 to 4). */
  podiumMaxStoreys: number;
  /** Most wedding-cake tiers above the podium (the prototype's 2, or 3 from 17 storeys). */
  cakeMaxTiers: number;
  /**
   * Narrowest top tier of a wedding cake, bays (the prototype's 2). Above 2, each tier steps in a
   * bay on one side at a time, alternating, sharing the room down to this width between the tiers.
   */
  cakeTopBays: number;
  /** Tallest outer-ring L or U, storeys (the prototype's 12). */
  outerMaxStoreys: number;
  /** Longest outer-ring L arm, bays (the prototype's 4 to 6). */
  lMaxBays: number;
  /** Largest outer-ring U, bays each way (the prototype's 6 by 5 or 6). */
  uMaxBays: number;
  /** Outer-ring full blocks that take an L or U; the rest keep today's box (the prototype's all). */
  outerLuMax: number;
  /** Share of buildings with a plant room (the prototype's 0.6). */
  plantShare: number;
}

export const MASSING_UNTRIMMED: MassingTrims = {
  podiumMaxBays: 6,
  podiumMaxStoreys: 4,
  cakeMaxTiers: 3,
  cakeTopBays: 2,
  outerMaxStoreys: 12,
  lMaxBays: 6,
  uMaxBays: 6,
  outerLuMax: Infinity,
  plantShare: 0.6,
};

/** The prototype's stream (a mulberry32), seeded per lot as it was. */
function lotRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

class Grid {
  readonly h: number[];
  readonly plant: [number, number][] = [];
  origin: [number, number];
  readonly nx: number;
  readonly ny: number;
  constructor(lot: MassingLot, nx: number, ny: number) {
    this.nx = nx;
    this.ny = ny;
    const [x0, y0, x1, y1] = lot.rect;
    const w = nx * MASSED_BAY;
    const d = ny * MASSED_BAY;
    // centred on today's building, nudged inside the lot
    this.origin = [Math.min(Math.max(lot.center[0] - w / 2, x0), x1 - w), Math.min(Math.max(lot.center[1] - d / 2, y0), y1 - d)];
    this.h = new Array(nx * ny).fill(0);
  }
  at(x: number, y: number): number {
    return x < 0 || y < 0 || x >= this.nx || y >= this.ny ? 0 : this.h[x * this.ny + y];
  }
  /** Raise [x0, x1) x [y0, y1) to at least `storeys`. */
  fill(x0: number, y0: number, x1: number, y1: number, storeys: number): void {
    for (let x = Math.max(0, x0); x < Math.min(this.nx, x1); x++) for (let y = Math.max(0, y0); y < Math.min(this.ny, y1); y++) this.h[x * this.ny + y] = Math.max(this.h[x * this.ny + y], storeys);
  }
  /** Lower [x0, x1) x [y0, y1) to at most `storeys`. */
  cap(x0: number, y0: number, x1: number, y1: number, storeys: number): void {
    for (let x = Math.max(0, x0); x < Math.min(this.nx, x1); x++) for (let y = Math.max(0, y0); y < Math.min(this.ny, y1); y++) this.h[x * this.ny + y] = Math.min(this.h[x * this.ny + y], storeys);
  }
  /**
   * Slide the grid so its tallest tier stands where today's building stood (its centre on today's
   * centre, as near as the lot allows): the tower keeps its place in the city, the podium moves.
   */
  anchorTop(lot: MassingLot): void {
    const top = this.top();
    let sx = 0, sy = 0, n = 0;
    for (let x = 0; x < this.nx; x++) for (let y = 0; y < this.ny; y++) if (this.at(x, y) === top) { sx += x + 0.5; sy += y + 0.5; n++; }
    const [x0, y0, x1, y1] = lot.rect;
    const w = this.nx * MASSED_BAY;
    const d = this.ny * MASSED_BAY;
    this.origin = [Math.min(Math.max(lot.center[0] - (sx / n) * MASSED_BAY, x0), x1 - w), Math.min(Math.max(lot.center[1] - (sy / n) * MASSED_BAY, y0), y1 - d)];
  }
  top(): number {
    return Math.max(...this.h);
  }
  /** One plant room on the highest roof, on a bay clear of its edge where there is one. Nothing goes on a 20-storey roof. */
  addPlant(rng: () => number): void {
    const top = this.top();
    if (top >= 20) return;
    const roof: [number, number][] = [];
    for (let x = 0; x < this.nx; x++) for (let y = 0; y < this.ny; y++) if (this.at(x, y) === top) roof.push([x, y]);
    const inner = roof.filter(([x, y]) => [[1, 0], [-1, 0], [0, 1], [0, -1]].every(([dx, dy]) => this.at(x + dx, y + dy) === top));
    const pool = inner.length ? inner : roof;
    this.plant.push(pool[Math.floor(rng() * pool.length)]);
  }
  done(): LotMassing {
    return {
      nx: this.nx,
      ny: this.ny,
      center: [this.origin[0] + this.nx * MASSED_BAY * 0.5, this.origin[1] + this.ny * MASSED_BAY * 0.5],
      heights: [...this.h],
      plant: this.plant.map(([x, y]) => [x, y] as [number, number]),
    };
  }
}

/** Most whole bays that fit the lot each way. */
function roomOf(lot: MassingLot): [number, number] {
  const [x0, y0, x1, y1] = lot.rect;
  return [Math.min(MASSED_MAX_BAYS, Math.floor((x1 - x0) / MASSED_BAY)), Math.min(MASSED_MAX_BAYS, Math.floor((y1 - y0) / MASSED_BAY))];
}

/** Today's box. */
function box(lot: MassingLot): Grid {
  const g = new Grid(lot, lot.bays[0], lot.bays[1]);
  g.fill(0, 0, g.nx, g.ny, lot.storeys);
  return g;
}

/** A wide podium with today's tower on it; a tall one stepped back tier by tier as a wedding cake. */
function podiumTower(lot: MassingLot, rng: () => number, cake: boolean, t: MassingTrims): Grid {
  const [rx, ry] = roomOf(lot);
  const px = Math.min(t.podiumMaxBays, lot.split === 0 ? rx : Math.min(rx, 5 + (rng() < 0.5 ? 1 : 0)));
  const py = Math.min(t.podiumMaxBays, lot.split === 1 ? ry : Math.min(ry, 5 + (rng() < 0.5 ? 1 : 0)));
  const g = new Grid(lot, px, py);
  const pod = Math.min(t.podiumMaxStoreys, 2 + Math.floor(rng() * 3));
  g.fill(0, 0, px, py, pod);
  const s = lot.storeys;
  const tiers = Math.min(t.cakeMaxTiers, s >= 17 ? 3 : 2);
  if (!cake || tiers < 1) {
    const tx = Math.min(lot.bays[0], px);
    const ty = Math.min(lot.bays[1], py);
    const sx = Math.floor((px - tx) / 2);
    const sy = Math.floor((py - ty) / 2);
    g.fill(sx, sy, sx + tx, sy + ty, s);
    g.anchorTop(lot);
    return g;
  }
  // each tier one bay in from the one below, on both sides where that leaves 2 bays, else one side, else it holds
  let [x0, y0, x1, y1] = [0, 0, px, py];
  const tierTop = (k: number) => Math.round(pod + ((s - pod) * (k + 1)) / tiers);
  for (let k = 0; k < tiers; k++) {
    if (t.cakeTopBays <= 2) {
      if (x1 - x0 >= 4) [x0, x1] = [x0 + 1, x1 - 1];
      else if (x1 - x0 >= 3) x1 -= 1;
      if (y1 - y0 >= 4) [y0, y1] = [y0 + 1, y1 - 1];
      else if (y1 - y0 >= 3) y0 += 1;
    } else {
      // share the room down to the top width between the tiers left, a bay at a time, alternating sides
      const step = (w: number): number => Math.min(2, Math.ceil(Math.max(0, w - t.cakeTopBays) / (tiers - k)));
      const sx = step(x1 - x0);
      const sy = step(y1 - y0);
      if (sx === 2) [x0, x1] = [x0 + 1, x1 - 1];
      else if (sx === 1) k % 2 === 0 ? x1-- : x0++;
      if (sy === 2) [y0, y1] = [y0 + 1, y1 - 1];
      else if (sy === 1) k % 2 === 0 ? y0++ : y1--;
    }
    g.fill(x0, y0, x1, y1, tierTop(k));
  }
  g.anchorTop(lot);
  return g;
}

/** An L-plan: two wings `arm` bays deep meeting at one corner, the shorter wing sometimes lower. */
function lPlan(lot: MassingLot, rng: () => number, nx: number, ny: number, storeys: number): Grid {
  const g = new Grid(lot, nx, ny);
  const arm = Math.min(2, nx - 1, ny - 1);
  const cornerX = rng() < 0.5 ? 0 : nx - arm;
  const cornerY = rng() < 0.5 ? 0 : ny - arm;
  g.fill(cornerX, 0, cornerX + arm, ny, storeys);
  g.fill(0, cornerY, nx, cornerY + arm, storeys);
  if (rng() < 0.4 && storeys >= 9) {
    const lower = storeys - 2 - Math.floor(rng() * 2);
    if (nx >= ny) g.cap(cornerX === 0 ? arm : 0, cornerY, cornerX === 0 ? nx : nx - arm, cornerY + arm, lower);
    else g.cap(cornerX, cornerY === 0 ? arm : 0, cornerX + arm, cornerY === 0 ? ny : ny - arm, lower);
  }
  return g;
}

/** A U-plan: three wings round a courtyard open to one street. */
function uPlan(lot: MassingLot, rng: () => number, nx: number, ny: number, storeys: number): Grid {
  const g = new Grid(lot, nx, ny);
  const open = Math.floor(rng() * 4);
  g.fill(0, 0, nx, ny, storeys);
  const wingX = nx >= 6 ? 2 : 1;
  const wingY = ny >= 6 ? 2 : 1;
  if (open === 0) g.cap(wingX, wingY, nx - wingX, ny, 0);
  if (open === 1) g.cap(wingX, 0, nx - wingX, ny - wingY, 0);
  if (open === 2) g.cap(wingX, wingY, nx, ny - wingY, 0);
  if (open === 3) g.cap(0, wingY, nx - wingX, ny - wingY, 0);
  return g;
}

/** Every lot's height map, in lot order. */
export function planDowntownMassing(lots: readonly MassingLot[], t: MassingTrims = MASSING_UNTRIMMED): LotMassing[] {
  let ring = 0;
  let outerLu = 0;
  return lots.map((lot) => {
    const rng = lotRng(lot.id * 131 + 2);
    let g: Grid;
    if (lot.core) {
      g = podiumTower(lot, rng, lot.storeys >= 13, t);
    } else {
      const [rx, ry] = roomOf(lot);
      const storeys = Math.min(lot.storeys, t.outerMaxStoreys);
      if (lot.split >= 0) {
        // half blocks: L-plans, 3 bays one way, 4 to 6 the other
        const longX = lot.split === 1;
        const nx = longX ? Math.min(t.lMaxBays, 4 + Math.floor(rng() * 3)) : rx;
        g = lPlan(lot, rng, nx, longX ? ry : Math.min(t.lMaxBays, 4 + Math.floor(rng() * 3)), storeys);
      } else if (outerLu >= t.outerLuMax) {
        ring++;
        g = box(lot);
      } else if (ring++ % 2 === 0) {
        outerLu++;
        g = uPlan(lot, rng, Math.min(rx, t.uMaxBays), Math.min(ry, t.uMaxBays, 5 + (rng() < 0.6 ? 1 : 0)), storeys);
      } else {
        outerLu++;
        g = lPlan(lot, rng, Math.min(rx, t.lMaxBays, 4 + Math.floor(rng() * 3)), Math.min(ry, t.lMaxBays, 4 + Math.floor(rng() * 3)), storeys);
      }
    }
    if (rng() < t.plantShare) g.addPlant(rng);
    return g.done();
  });
}
