// What a body flying through rubble does to a piece it touches. A rule, not the solver's physics:
// the player is not a solver body (api.ts says why), so the district works out the knock here on
// the CPU and writes the piece's new motion to the solver, the way the tube and the blast do.

import { add, dot, length, normalize, qconj, qrot, scale, sub } from './math.ts';
import type { Vec3 } from './types.ts';

export const SHOVE = {
  /**
   * A piece is knocked away, along the line from the body to it, with this share of the speed
   * they were closing at; a piece of m tonnes with that over sqrt(1 + m / 2), as the tube pushes.
   */
  share: 0.6,
  /** Closing slower than this (m/s) is not a hit. */
  least: 1,
  /** A whole piece hit at this closing speed or faster breaks into a chunk. */
  breakAt: 30,
  /** Seconds before the same piece can be shoved again, and the most pieces one call shoves (each is a write to the GPU). */
  rest: 0.2,
  most: 24,
};

/**
 * A sphere of `radius` goes from `from` to `to`. Does it come within reach of the box at `centre`,
 * turned by `rot`, `size` across? If so, the unit direction it strikes the box in: along its way
 * when it meets the box square on, across it when it only clips it. Null if it misses.
 */
export function touch(from: ArrayLike<number>, to: ArrayLike<number>, radius: number, centre: ArrayLike<number>, rot: ArrayLike<number>, size: ArrayLike<number>): Vec3 | null {
  const inv = qconj(rot);
  const a = qrot(inv, sub(from, centre));
  const ab = qrot(inv, sub(to, from));
  const l2 = dot(ab, ab);
  // the point of its path nearest the box's middle, and the box's nearest point to that
  const p = add(a, scale(ab, l2 > 0 ? Math.max(0, Math.min(1, -dot(a, ab) / l2)) : 0));
  const off: Vec3 = [0, 0, 0];
  for (let k = 0; k < 3; k++) off[k] = Math.max(-size[k] / 2, Math.min(size[k] / 2, p[k])) - p[k];
  const d = length(off);
  if (d > radius) return null;
  const along = l2 > 0 ? scale(ab, 1 / Math.sqrt(l2)) : null;
  // (standing still, it is struck from where the box is; in the middle of the box, from above)
  if (!along) return qrot(rot, d > 1e-6 ? scale(off, 1 / d) : [0, 0, 1]);
  const across = d > 1e-6 ? scale(off, 1 / radius) : [0, 0, 0];
  return qrot(rot, normalize(add(across, scale(along, Math.sqrt(Math.max(0, 1 - (d / radius) ** 2))))));
}

export interface Knock {
  /** The piece's velocity after. */
  v: Vec3;
  /** The momentum it was given: tonne-metres a second. */
  impulse: Vec3;
  /** The speed they were closing at along the line between them. */
  closing: number;
}

/**
 * A body moving at `velocity` strikes, in the direction `dir` (from `touch`), a piece of `mass`
 * tonnes moving at `moving`. Null if they are not closing: the piece is already getting out of the way.
 */
export function knock(dir: ArrayLike<number>, velocity: ArrayLike<number>, moving: ArrayLike<number>, mass: number): Knock | null {
  const closing = dot(sub(velocity, moving), dir);
  if (closing < SHOVE.least) return null;
  const dv = scale(dir, (closing * SHOVE.share) / Math.sqrt(1 + mass / 2));
  return { v: add(moving, dv), impulse: scale(dv, mass), closing };
}