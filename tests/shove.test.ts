import { describe, expect, it } from 'vitest';
import { FallingBlock } from '../src/world/collapse.ts';
import { knock, SHOVE, touch } from '../src/world/shove.ts';
import type { Quat, Vec3 } from '../src/world/types.ts';

const NONE: Quat = [0, 0, 0, 1];
/** A quarter turn about z. */
const QUARTER: Quat = [0, 0, Math.SQRT1_2, Math.SQRT1_2];

describe('what a body flying through rubble touches', () => {
  it('strikes a box in its path along the way it is going', () => {
    const dir = touch([0, 0, 5], [2, 0, 5], 1, [1.5, 0, 5], NONE, [1, 1, 1])!;
    expect(dir[0]).toBeCloseTo(1, 9);
    expect(dir[1]).toBeCloseTo(0, 9);
    expect(dir[2]).toBeCloseTo(0, 9);
  });

  it('misses a box further off than its radius, and clips one within it across its way', () => {
    // a 1 m cube whose near face is 1.2 m to the side of the path: out of reach of a 1 m sphere
    expect(touch([0, 0, 5], [4, 0, 5], 1, [2, 1.7, 5], NONE, [1, 1, 1])).toBeNull();
    // 0.8 m to the side: clipped, mostly sideways and a little along
    const dir = touch([0, 0, 5], [4, 0, 5], 1, [2, 1.3, 5], NONE, [1, 1, 1])!;
    expect(dir[1]).toBeCloseTo(0.8, 6);
    expect(dir[0]).toBeCloseTo(0.6, 6);
    expect(Math.hypot(dir[0], dir[1], dir[2])).toBeCloseTo(1, 9);
  });

  it('takes the box as it is turned', () => {
    // a slab 6 m long in x and 0.4 m in y, 1.5 m to the side of the path: out of reach; turned a quarter turn it lies across the path
    expect(touch([0, 0, 5], [4, 0, 5], 1, [2, 1.5, 5], NONE, [6, 0.4, 1])).toBeNull();
    expect(touch([0, 0, 5], [4, 0, 5], 1, [2, 1.5, 5], QUARTER, [6, 0.4, 1])).not.toBeNull();
  });

  it('standing still, is struck from where the box is', () => {
    const dir = touch([0, 0, 5], [0, 0, 5], 1, [0, 0, 6.2], NONE, [2, 2, 1])!;
    expect(dir).toEqual([0, 0, 1]);
  });
});

describe('the knock', () => {
  it('sends a light piece off at most of the closing speed and a heavy one at much less, and says what momentum that took', () => {
    const light = knock([1, 0, 0], [90, 0, 0], [0, 0, 0], 0.5)!;
    const heavy = knock([1, 0, 0], [90, 0, 0], [0, 0, 0], 26)!;
    expect(light.closing).toBe(90);
    expect(light.v[0]).toBeCloseTo((90 * SHOVE.share) / Math.sqrt(1.25), 9);
    expect(heavy.v[0]).toBeCloseTo((90 * SHOVE.share) / Math.sqrt(14), 9);
    expect(light.v[0]).toBeGreaterThan(3 * heavy.v[0]);
    expect(heavy.impulse[0]).toBeCloseTo(26 * heavy.v[0], 9);
    expect(heavy.impulse[0]).toBeGreaterThan(light.impulse[0]);
  });

  it('adds to how the piece was already moving, and counts only the speed they close at', () => {
    // she hovers; a slab comes down on her at 20 m/s (she is struck from above: the direction from her to it is up)
    const k = knock([0, 0, 1], [0, 0, 0], [0, 0, -20], 26)!;
    expect(k.closing).toBe(20);
    expect(k.v[2]).toBeGreaterThan(-20);
    expect(k.v[2]).toBeLessThan(-15);
    // what it lost upwards she is to lose: the impulse points up, and she is driven down
    expect(k.impulse[2]).toBeGreaterThan(0);
  });

  it('is nothing when the piece is already getting out of the way', () => {
    expect(knock([1, 0, 0], [30, 0, 0], [40, 0, 0], 2)).toBeNull();
    expect(knock([1, 0, 0], [30, 0, 0], [30 - SHOVE.least / 2, 0, 0], 2)).toBeNull();
  });
});

describe('a falling block', () => {
  it('says where a point of the world was when the block was made, the other way round from where a built point is now', () => {
    const fb = new FallingBlock({ mass: 100, com: [3, 4, 30], lo: [0, 0, 25], hi: [6, 8, 35], floor: 0, lower: [], own: [{ plateau: 1, mass: 100, height: 10 }], hinge: [] });
    fb.pos = [5, 2, 21];
    fb.rot = [0.1, -0.2, 0.3, Math.sqrt(1 - 0.14)];
    const built: Vec3 = [1.5, 7, 33];
    const home = fb.home(fb.place(built));
    for (let a = 0; a < 3; a++) expect(home[a]).toBeCloseTo(built[a], 9);
  });
});
