// The shape of a broken piece. A piece is built as a box; once it breaks it is an irregular
// chunk of that box: the box's 26 surface points (corners, edge middles, face middles) each
// pulled in towards the middle by its own amount. One table of pulls serves both sides: the CPU
// builds the collision hull from it and the vertex shader draws the same points, so what is
// drawn is what collides.

import { mulberry } from './rng.ts';

export const CHUNK_VARIANTS = 64;
/** Points of the 3x3x3 lattice, the middle one included (unused) so a point's index is ix*9 + iy*3 + iz. */
export const LATTICE = 27;

/** scale[variant * 27 + point]: how far out that point of the box stays, 1 (as built) down to about 0.45. */
export function makeChunkTable(): Float32Array {
  const rnd = mulberry(977);
  const table = new Float32Array(CHUNK_VARIANTS * LATTICE);
  for (let v = 0; v < CHUNK_VARIANTS; v++) {
    for (let i = 0; i < LATTICE; i++) {
      const order = Math.abs(Math.floor(i / 9) - 1) + Math.abs((Math.floor(i / 3) % 3) - 1) + Math.abs((i % 3) - 1);
      // corners lose most, edges less, faces least: the result is very nearly convex
      const pull = order === 3 ? 0.12 + 0.43 * rnd() : order === 2 ? 0.04 + 0.26 * rnd() : order === 1 ? 0.1 * rnd() : 0;
      table[v * LATTICE + i] = 1 - pull;
    }
  }
  return table;
}

/** The 26 surface points of a chunk of a box of `size`, variant `variant` (x, y, z each, in the box's frame). */
export function chunkPoints(size: ArrayLike<number>, variant: number, table: Float32Array): number[] {
  const out: number[] = [];
  for (let i = 0; i < LATTICE; i++) {
    if (i === 13) continue;
    const s = table[variant * LATTICE + i];
    out.push((Math.floor(i / 9) - 1) * 0.5 * s * size[0], ((Math.floor(i / 3) % 3) - 1) * 0.5 * s * size[1], ((i % 3) - 1) * 0.5 * s * size[2]);
  }
  return out;
}
