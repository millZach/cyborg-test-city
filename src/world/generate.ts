// The district: a small street grid in the desert, eight to twelve numbered test articles of 6 to
// 20 storeys, and things of known size in the streets. The same seed gives the same district.
//
// Layout: two north-south streets and two east-west streets cut the ground into nine blocks.
// Most blocks hold one building; one or two hold a pair of small ones; one may be left as a
// parking lot. Neighbouring buildings never share a height, a facade or a tone.

import { addPiece, BRICK_TONE, buildBuilding, type BuildingSpec, TONE_COUNT } from './building.ts';
import { hash2, mulberry, pickInt, type Rng, shuffle } from './rng.ts';
import { BAY, type Building, type District, EDGE, Facade, Kind, Material, type Pane, type Piece, type Prop, type Vec3 } from './types.ts';
import { findWelds, joinWelds } from './welds.ts';

/** Street width, kerb to kerb, and the distance between block centres. */
export const STREET = 14;
const PITCH = 58;

interface Lot {
  /** Block coordinates, -1..1 each way. */
  i: number;
  j: number;
  x: number;
  y: number;
  /** Most bays that fit, each way. */
  room: [number, number];
  /** Lots that share a block or face each other across a street. */
  near: number[];
  storeys: number;
  bays: [number, number];
  facade: Facade;
  tone: number;
  /** Set for the two halves of a shared block: which way they sit side by side. */
  split: -1 | 0 | 1;
}

const FOOTPRINTS: Record<'tall' | 'mid' | 'low' | 'half', [number, number][]> = {
  tall: [[3, 4], [4, 3], [3, 5], [4, 4]],
  mid: [[3, 3], [3, 4], [4, 3], [2, 4], [4, 2]],
  low: [[2, 2], [2, 3], [3, 2], [3, 3], [2, 4]],
  half: [[2, 2], [2, 3], [3, 2]],
};

export function generateDistrict(seed: number): District {
  const rnd = mulberry(seed);
  const pieces: Piece[] = [];
  const panes: Pane[] = [];
  const props: Prop[] = [];
  const half = PITCH / 2;
  const streets = { xs: [-half, half], ys: [-half, half], width: STREET };
  const extent = PITCH * 1.5 - STREET / 2 + 6;

  // --- which blocks hold what
  const blocks: [number, number][] = [];
  for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) blocks.push([i, j]);
  const outer = shuffle(rnd, blocks.filter(([i, j]) => i !== 0 || j !== 0));
  const empty = rnd() < 0.6 ? outer[0] : null;
  const doubles = outer.slice(1, 1 + pickInt(rnd, 1, 2));
  const same = (a: [number, number] | null, b: [number, number]) => a !== null && a[0] === b[0] && a[1] === b[1];

  const lots: Lot[] = [];
  for (const [i, j] of blocks) {
    if (same(empty, [i, j])) continue;
    const [cx, cy] = [i * PITCH, j * PITCH];
    if (doubles.some((d) => same(d, [i, j]))) {
      // two small buildings side by side, along x or along y
      const alongX = rnd() < 0.5;
      for (const side of [-1, 1]) {
        lots.push({ i, j, x: cx + (alongX ? side * 11 : 0), y: cy + (alongX ? 0 : side * 11), room: alongX ? [2, 4] : [4, 2], near: [], storeys: 0, bays: [2, 2], facade: Facade.Ribbon, tone: 0, split: alongX ? 0 : 1 });
      }
    } else lots.push({ i, j, x: cx, y: cy, room: [5, 5], near: [], storeys: 0, bays: [3, 3], facade: Facade.Ribbon, tone: 0, split: -1 });
  }
  lots.forEach((a, m) => lots.forEach((b, n) => {
    if (m !== n && Math.abs(a.i - b.i) + Math.abs(a.j - b.j) <= 1) a.near.push(n);
  }));

  // --- heights: always a 20 and a 6, the rest spread between; then swapped about until no two neighbours are within 3 storeys
  const pool = shuffle(rnd, [7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]);
  const heights = shuffle(rnd, [20, 6, ...pool.slice(0, lots.length - 2)]);
  lots.forEach((l, k) => (l.storeys = heights[k]));
  const clash = (key: (l: Lot) => number, apart: number) => {
    let n = 0;
    for (const l of lots) for (const k of l.near) if (Math.abs(key(l) - key(lots[k])) < apart) n++;
    return n;
  };
  /** Swap values between lots until no two neighbours are within `apart` (never into a state `bad` refuses). */
  const settle = (key: (l: Lot) => number, set: (l: Lot, v: number) => void, apart: number, bad: () => boolean = () => false) => {
    for (let tries = 0; tries < 600 && clash(key, apart) > 0; tries++) {
      const a = lots[pickInt(rnd, 0, lots.length - 1)];
      const b = lots[pickInt(rnd, 0, lots.length - 1)];
      const before = clash(key, apart);
      const [va, vb] = [key(a), key(b)];
      set(a, vb);
      set(b, va);
      if (clash(key, apart) > before || bad()) {
        set(a, va);
        set(b, vb);
      }
    }
  };
  // (a shared block's two buildings are small: anything over 14 storeys goes on a lot of its own)
  const tallOnHalf = () => lots.some((l) => l.split >= 0 && l.storeys > 14);
  for (let tries = 0; tries < 400 && tallOnHalf(); tries++) {
    const a = lots.find((l) => l.split >= 0 && l.storeys > 14)!;
    const b = lots[pickInt(rnd, 0, lots.length - 1)];
    if (b.split < 0 && b.storeys <= 14) [a.storeys, b.storeys] = [b.storeys, a.storeys];
  }
  settle((l) => l.storeys, (l, v) => (l.storeys = v), 3, tallOnHalf);

  // --- facades and tones, neighbours differing
  lots.forEach((l, k) => (l.facade = (k % 3) as Facade));
  shuffle(rnd, lots.map((l) => l.facade)).forEach((f, k) => (lots[k].facade = f));
  settle((l) => l.facade, (l, v) => (l.facade = v as Facade), 1);
  for (const l of lots) {
    // punched walls are brick more often than not; a curtain wall's bands are concrete
    const brick = l.facade === Facade.Punched ? rnd() < 0.75 : l.facade === Facade.Ribbon ? rnd() < 0.3 : false;
    l.tone = brick ? BRICK_TONE + pickInt(rnd, 0, TONE_COUNT - BRICK_TONE - 1) : pickInt(rnd, 0, BRICK_TONE - 1);
  }
  for (let pass = 0; pass < 6; pass++) {
    for (const l of lots) {
      if (!l.near.some((k) => lots[k].tone === l.tone)) continue;
      const brick = l.tone >= BRICK_TONE;
      l.tone = brick ? BRICK_TONE + ((l.tone - BRICK_TONE + 1) % (TONE_COUNT - BRICK_TONE)) : (l.tone + 1) % BRICK_TONE;
    }
  }

  // --- footprints by height, turned to fit the lot
  for (const l of lots) {
    const set = l.split >= 0 ? FOOTPRINTS.half : l.storeys >= 16 ? FOOTPRINTS.tall : l.storeys >= 10 ? FOOTPRINTS.mid : FOOTPRINTS.low;
    const fits = set.filter(([a, b]) => a <= l.room[0] && b <= l.room[1]);
    l.bays = fits[pickInt(rnd, 0, fits.length - 1)];
  }
  // (two buildings of one footprint and nearly one height side by side would read as twins)
  for (const l of lots) {
    for (const k of l.near) {
      const o = lots[k];
      if (o.bays[0] === l.bays[0] && o.bays[1] === l.bays[1] && Math.abs(o.storeys - l.storeys) < 6 && l.split < 0 && l.bays[0] !== l.bays[1]) l.bays = [l.bays[1], l.bays[0]];
    }
  }

  // --- numbers, and the buildings themselves
  const numbers = shuffle(rnd, Array.from({ length: 38 }, (_, k) => k + 2).filter((n) => n !== 11)).map((n) => String(n).padStart(2, '0'));
  const buildings: Building[] = lots.map((l, id) => {
    const ny = l.bays[1];
    const spec: BuildingSpec = {
      id, number: numbers[id], x: l.x, y: l.y, storeys: l.storeys, bays: l.bays, facade: l.facade, tone: l.tone,
      coreShift: ny >= 4 ? pickInt(rnd, -1, 1) : 0,
      // on a shared block the number faces away from the neighbour; otherwise it goes on the longer faces
      stencilAxis: l.split === 0 ? 1 : l.split === 1 ? 0 : l.bays[1] > l.bays[0] ? 0 : l.bays[0] > l.bays[1] ? 1 : rnd() < 0.5 ? 0 : 1,
      roofUnits: pickInt(rnd, 1, 3),
      seed: hash2(seed, id + 1),
    };
    return buildBuilding(spec, pieces, panes);
  });
  const welds = joinWelds(buildings.map((b) => findWelds(pieces, b.first, b.end)));

  streetThings(rnd, pieces, props, streets, extent, empty ? [empty[0] * PITCH, empty[1] * PITCH] : null);

  let value = 0;
  for (const p of pieces) value += p.value;
  for (const p of panes) value += p.value;
  return { seed, pieces, panes, buildings, props, welds, streets, extent, value };
}

const CAR_VALUES = [24000, 31000, 19000, 42000, 27000, 36000];

/** Cars, lamp posts, signs and two camera masts: things whose size everybody knows. */
function streetThings(rnd: Rng, pieces: Piece[], props: Prop[], streets: District['streets'], extent: number, lot: [number, number] | null): void {
  const prop = (type: Prop['type'], x: number, y: number): Prop => {
    const p: Prop = { type, pieces: [], x, y };
    props.push(p);
    return p;
  };
  const thing = (p: Prop, kind: Kind, material: Material, lo: Vec3, hi: Vec3, value: number, extra: Partial<Piece> = {}) => {
    const piece = addPiece(pieces, kind, material, -1, -1, lo, hi, rnd(), { prop: props.indexOf(p), value, ...extra });
    p.pieces.push(piece.id);
  };
  const car = (x: number, y: number, heading: number) => {
    // 4.4 m long, 1.8 wide, 1.42 high, one body
    const [l, w] = heading === 0 ? [4.4, 1.8] : [1.8, 4.4];
    const tint = pickInt(rnd, 0, CAR_VALUES.length - 1);
    thing(prop('car', x, y), Kind.Car, Material.Vehicle, [x - l / 2, y - w / 2, 0.02], [x + l / 2, y + w / 2, 1.44], CAR_VALUES[tint], { tint, heading });
  };
  const w = streets.width;
  const kerb = w / 2;
  const crossing = (v: number, lines: number[]) => lines.some((c) => Math.abs(v - c) < kerb + 5);

  // --- cars parked at the kerbs, and a few stopped in the lanes
  for (const axis of [0, 1]) {
    const lines = axis === 0 ? streets.xs : streets.ys;
    const cross = axis === 0 ? streets.ys : streets.xs;
    for (const c of lines) {
      for (let v = -extent + 8; v < extent - 8; v += 6.4) {
        if (crossing(v, cross)) continue;
        for (const side of [-1, 1]) {
          const parked = rnd() < 0.24;
          // (none stopped in the lanes near a crossing: that is where the queues at the stop lines stand)
          const moving = !parked && rnd() < 0.05 && !cross.some((c2) => Math.abs(v - c2) < kerb + 26);
          if (!parked && !moving) continue;
          const off = side * (parked ? kerb - 1.25 : 1.8);
          const along = v + (rnd() - 0.5) * 1.2;
          if (axis === 0) car(c + off, along, 1);
          else car(along, c + off, 0);
        }
      }
    }
  }
  // --- cars waiting at the stop lines: one or two in the right-hand lane of each approach to each crossroads
  for (const cx of streets.xs) {
    for (const cy of streets.ys) {
      for (const way of [-1, 1]) {
        for (let k = 0; k < 2; k++) {
          const back = kerb + 7.2 + k * 5.6;
          // heading north (way 1) they wait south of the crossing in the east lane; heading east, west of it in the south lane
          if (rnd() < (k === 0 ? 0.6 : 0.35)) car(cx + way * 1.8, cy - way * back, 1);
          if (rnd() < (k === 0 ? 0.6 : 0.35)) car(cx - way * back, cy - way * 1.8, 0);
        }
      }
    }
  }
  // --- a parking lot where a block was left empty
  if (lot) {
    for (let r = -1; r <= 1; r++) {
      for (let k = -4; k <= 4; k++) {
        if (rnd() < 0.45) car(lot[0] + k * 3.1, lot[1] + r * 11 + (rnd() - 0.5) * 0.6, 1);
      }
    }
  }

  // --- lamp posts along every street, alternating sides, an arm out over the road
  for (const axis of [0, 1]) {
    const lines = axis === 0 ? streets.xs : streets.ys;
    const cross = axis === 0 ? streets.ys : streets.xs;
    for (const c of lines) {
      let side = 1;
      for (let v = -extent + 14; v < extent - 10; v += 24) {
        if (crossing(v, cross)) continue;
        side = -side;
        const k = c + side * (kerb + 0.7);
        const [x, y] = axis === 0 ? [k, v] : [v, k];
        const p = prop('lamp', x, y);
        thing(p, Kind.Post, Material.Steel, [x - 0.11, y - 0.11, 0], [x + 0.11, y + 0.11, 8], 3600);
        const reach = -side * 2.2;
        const a: Vec3 = axis === 0 ? [Math.min(x, x + reach), y - 0.09, 8] : [x - 0.09, Math.min(y, y + reach), 8];
        const b: Vec3 = axis === 0 ? [Math.max(x, x + reach), y + 0.09, 8.16] : [x + 0.09, Math.max(y, y + reach), 8.16];
        thing(p, Kind.Post, Material.Steel, a, b, 600);
      }
    }
  }

  // --- at every crossroads: a range sign on two corners; and a camera mast on a corner of two of them
  const corners: [number, number][] = [];
  for (const cx of streets.xs) for (const cy of streets.ys) corners.push([cx, cy]);
  const masts = shuffle(rnd, corners.map((_, k) => k)).slice(0, 2);
  corners.forEach(([cx, cy], k) => {
    for (const [sx, sy] of [[1, 1], [-1, -1]]) {
      const x = cx + sx * (kerb + 1.1);
      const y = cy + sy * (kerb + 1.1);
      const p = prop('sign', x, y);
      const heading = sx > 0 ? 0 : 1;
      thing(p, Kind.Post, Material.Steel, [x - 0.05, y - 0.05, 0], [x + 0.05, y + 0.05, 2.3], 250);
      const plate: [Vec3, Vec3] = heading === 0 ? [[x - 0.035, y - 0.45, 2.3], [x + 0.035, y + 0.45, 3.2]] : [[x - 0.45, y - 0.035, 2.3], [x + 0.45, y + 0.035, 3.2]];
      thing(p, Kind.Sign, Material.Steel, plate[0], plate[1], 650, { heading, tint: (k + (sx > 0 ? 0 : 2)) % 4 });
    }
    if (!masts.includes(k)) return;
    // a camera mast: four legs, a deck 9.6 m up, a housing on it
    const x = cx + (cx > 0 ? 1 : -1) * (kerb + 3.4);
    const y = cy - (cy > 0 ? 1 : -1) * (kerb + 3.4);
    const p = prop('mast', x, y);
    for (const [lx, ly] of [[-1.2, -1.2], [1.2, -1.2], [-1.2, 1.2], [1.2, 1.2]]) thing(p, Kind.Mast, Material.Steel, [x + lx - 0.12, y + ly - 0.12, 0], [x + lx + 0.12, y + ly + 0.12, 9.6], 6500);
    thing(p, Kind.Mast, Material.Steel, [x - 1.6, y - 1.6, 9.6], [x + 1.6, y + 1.6, 9.82], 9000);
    thing(p, Kind.Mast, Material.Steel, [x - 0.7, y - 0.45, 9.82], [x + 0.7, y + 0.45, 10.7], 28000, { tint: 1 });
  });
}

/** Half the width a building of `bays` bays takes, facade and all. */
export const halfWidth = (bays: number): number => (bays * BAY) / 2 + EDGE + 0.4;
