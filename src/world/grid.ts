// A coarse grid of boxes on the CPU, and a swept-capsule test against it. The solver has no
// continuous collision and answers a frame or two late, so anything fast (the player) finds
// what it hits here: the generator already knows every box.
//
// A capsule swept along a segment is tested as a ray against each box grown by the capsule's
// radius (so corners are square, not rounded: a hit can be reported up to 0.41 radii early at a
// corner, never late).

import type { Vec3 } from './types.ts';

export interface GridHit {
  /** The entry that was hit (the id it was inserted under). */
  id: number;
  /** How far along the segment, 0 to 1. */
  t: number;
  /** Where the capsule's centre is at the hit, and the surface normal there (unit, towards the capsule). */
  point: Vec3;
  normal: Vec3;
}

export class CollisionGrid {
  readonly cell: number;
  private readonly cells = new Map<number, number[]>();
  private lo: Float32Array;
  private hi: Float32Array;
  private present: Uint8Array;
  private stamp: Uint32Array;
  private tick = 0;

  constructor(capacity: number, cell = 4) {
    this.cell = cell;
    this.lo = new Float32Array(3 * capacity);
    this.hi = new Float32Array(3 * capacity);
    this.present = new Uint8Array(capacity);
    this.stamp = new Uint32Array(capacity);
  }

  private key(i: number, j: number, k: number): number {
    return ((i + 4096) * 8192 + (j + 4096)) * 512 + (k + 64);
  }

  /** Put box `id` in (or move it: its old cells keep a stale mention, which costs a test and nothing else). */
  insert(id: number, lo: ArrayLike<number>, hi: ArrayLike<number>): void {
    for (let a = 0; a < 3; a++) {
      this.lo[3 * id + a] = lo[a];
      this.hi[3 * id + a] = hi[a];
    }
    this.present[id] = 1;
    const c = this.cell;
    for (let i = Math.floor(lo[0] / c); i <= Math.floor(hi[0] / c); i++)
      for (let j = Math.floor(lo[1] / c); j <= Math.floor(hi[1] / c); j++)
        for (let k = Math.floor(lo[2] / c); k <= Math.floor(hi[2] / c); k++) {
          const key = this.key(i, j, k);
          const list = this.cells.get(key);
          if (!list) this.cells.set(key, [id]);
          else if (list[list.length - 1] !== id) list.push(id);
        }
  }

  /** Take box `id` out. */
  remove(id: number): void {
    this.present[id] = 0;
  }

  has(id: number): boolean {
    return this.present[id] === 1;
  }

  clear(): void {
    this.cells.clear();
    this.present.fill(0);
  }

  /**
   * The first box a capsule of `radius` touches as its centre goes from `from` to `to`, or null.
   * `skip`: entries to ignore.
   */
  sweep(from: ArrayLike<number>, to: ArrayLike<number>, radius: number, skip?: (id: number) => boolean): GridHit | null {
    const d = [to[0] - from[0], to[1] - from[1], to[2] - from[2]];
    const length = Math.hypot(d[0], d[1], d[2]);
    const c = this.cell;
    const steps = Math.max(1, Math.ceil(length / c));
    const stamp = ++this.tick;
    let best = Infinity;
    let bestId = -1;
    let bestAxis = 0;
    let bestSign = 0;
    for (let s = 0; s < steps; s++) {
      const t0 = s / steps;
      const t1 = (s + 1) / steps;
      if (best <= t0) break;
      const lo = [0, 0, 0];
      const hi = [0, 0, 0];
      for (let a = 0; a < 3; a++) {
        const p = from[a] + d[a] * t0;
        const q = from[a] + d[a] * t1;
        lo[a] = Math.floor((Math.min(p, q) - radius) / c);
        hi[a] = Math.floor((Math.max(p, q) + radius) / c);
      }
      for (let i = lo[0]; i <= hi[0]; i++)
        for (let j = lo[1]; j <= hi[1]; j++)
          for (let k = lo[2]; k <= hi[2]; k++) {
            const list = this.cells.get(this.key(i, j, k));
            if (!list) continue;
            for (const id of list) {
              if (this.stamp[id] === stamp || !this.present[id]) continue;
              this.stamp[id] = stamp;
              if (skip?.(id)) continue;
              // ray against the box grown by the radius (slabs)
              let enter = -Infinity;
              let exit = Infinity;
              let axis = 0;
              let sign = 0;
              for (let a = 0; a < 3; a++) {
                const l = this.lo[3 * id + a] - radius;
                const h = this.hi[3 * id + a] + radius;
                if (Math.abs(d[a]) < 1e-12) {
                  if (from[a] < l || from[a] > h) {
                    enter = Infinity;
                    break;
                  }
                  continue;
                }
                const ta = (l - from[a]) / d[a];
                const tb = (h - from[a]) / d[a];
                const near = Math.min(ta, tb);
                if (near > enter) {
                  enter = near;
                  axis = a;
                  sign = d[a] > 0 ? -1 : 1;
                }
                exit = Math.min(exit, Math.max(ta, tb));
              }
              if (enter > exit || exit < 0 || enter > 1) continue;
              const t = Math.max(0, enter);
              if (t < best) {
                best = t;
                bestId = id;
                bestAxis = axis;
                bestSign = sign;
                // already inside it at the start: the normal is back along the way it came
                if (enter < 0) bestSign = 0;
              }
            }
          }
    }
    if (bestId < 0) return null;
    const point: Vec3 = [from[0] + d[0] * best, from[1] + d[1] * best, from[2] + d[2] * best];
    const normal: Vec3 = [0, 0, 0];
    if (bestSign !== 0) normal[bestAxis] = bestSign;
    else if (length > 0) for (let a = 0; a < 3; a++) normal[a] = -d[a] / length;
    else normal[2] = 1;
    return { id: bestId, t: best, point, normal };
  }
}
