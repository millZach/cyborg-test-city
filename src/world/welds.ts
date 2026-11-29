// Which pieces touch: one pair per two pieces whose faces sit a joint's width apart over a real
// patch. Found from the boxes at generation, never by settling anything. The pairs are the edges
// of the support graph (structure.ts). Ported from the tower prototype's findWelds.

import type { Piece, Welds } from './types.ts';

const TOUCH = 0.06;
const PATCH = 0.08;
const CELL = 3.5;

/** Touching pairs among `pieces[first..end)`, as ids. */
export function findWelds(pieces: Piece[], first = 0, end = pieces.length): Welds {
  const grid = new Map<number, number[]>();
  const key = (i: number, j: number, k: number) => ((i + 2048) * 4096 + (j + 2048)) * 4096 + (k + 2048);
  const n = end - first;
  const lo = new Float64Array(3 * n);
  const hi = new Float64Array(3 * n);
  for (let m = 0; m < n; m++) {
    const p = pieces[first + m];
    for (let a = 0; a < 3; a++) {
      lo[3 * m + a] = p.pos[a] - p.size[a] / 2;
      hi[3 * m + a] = p.pos[a] + p.size[a] / 2;
    }
    const c = (v: number) => Math.floor(v / CELL);
    for (let i = c(lo[3 * m] - TOUCH); i <= c(hi[3 * m] + TOUCH); i++)
      for (let j = c(lo[3 * m + 1] - TOUCH); j <= c(hi[3 * m + 1] + TOUCH); j++)
        for (let k = c(lo[3 * m + 2] - TOUCH); k <= c(hi[3 * m + 2] + TOUCH); k++) {
          const cell = key(i, j, k);
          const list = grid.get(cell);
          if (list) list.push(m);
          else grid.set(cell, [m]);
        }
  }
  const seen = new Set<number>();
  const as: number[] = [];
  const bs: number[] = [];
  const gap = [0, 0, 0];
  for (const list of grid.values()) {
    for (let x = 0; x < list.length; x++) {
      for (let y = x + 1; y < list.length; y++) {
        const a = Math.min(list[x], list[y]);
        const b = Math.max(list[x], list[y]);
        const pair = a * n + b;
        if (seen.has(pair)) continue;
        seen.add(pair);
        // the gap along each axis (negative: they overlap that much)
        for (let k = 0; k < 3; k++) gap[k] = Math.max(lo[3 * a + k] - hi[3 * b + k], lo[3 * b + k] - hi[3 * a + k]);
        const across = gap.findIndex((g) => g > -1e-4 && g <= TOUCH);
        if (across < 0) continue;
        if ([0, 1, 2].some((k) => k !== across && -gap[k] < PATCH)) continue;
        as.push(first + a);
        bs.push(first + b);
      }
    }
  }
  return { a: Int32Array.from(as), b: Int32Array.from(bs) };
}

/** Several weld lists as one. */
export function joinWelds(lists: Welds[]): Welds {
  const total = lists.reduce((s, w) => s + w.a.length, 0);
  const a = new Int32Array(total);
  const b = new Int32Array(total);
  let o = 0;
  for (const w of lists) {
    a.set(w.a, o);
    b.set(w.b, o);
    o += w.a.length;
  }
  return { a, b };
}
