import { describe, expect, it } from 'vitest';
import { CollisionGrid } from '../src/world/grid.ts';

describe('the swept capsule test', () => {
  const grid = () => {
    const g = new CollisionGrid(8);
    g.insert(0, [10, -2, 0], [12, 2, 6]); // a wall across the x axis at x = 10
    g.insert(1, [30, -2, 0], [32, 2, 6]); // another behind it
    g.insert(2, [-1, 20, 0], [1, 22, 3]); // a block off to one side
    return g;
  };

  it('returns the first box along the way, where the capsule touches it', () => {
    const hit = grid().sweep([0, 0, 3], [50, 0, 3], 0.5)!;
    expect(hit.id).toBe(0);
    expect(hit.point[0]).toBeCloseTo(9.5, 6);
    expect(hit.t).toBeCloseTo(9.5 / 50, 6);
    expect(hit.normal).toEqual([-1, 0, 0]);
  });

  it('misses what is not on the way', () => {
    expect(grid().sweep([0, 10, 3], [50, 10, 3], 0.5)).toBeNull();
    expect(grid().sweep([0, 0, 9], [50, 0, 9], 0.5)).toBeNull();
  });

  it('catches a box the capsule only brushes with its radius', () => {
    const g = grid();
    expect(g.sweep([0, 2.4, 3], [50, 2.4, 3], 0.3)).toBeNull();
    expect(g.sweep([0, 2.4, 3], [50, 2.4, 3], 0.5)!.id).toBe(0);
  });

  it('gives the face it came in through as the normal', () => {
    const g = grid();
    expect(g.sweep([11, 0, 20], [11, 0, 0], 0.5)!.normal).toEqual([0, 0, 1]);
    expect(g.sweep([11, -20, 3], [11, 20, 3], 0.5)!.normal).toEqual([0, -1, 0]);
    expect(g.sweep([40, 0, 3], [0, 0, 3], 0.5)!.id).toBe(1);
    expect(g.sweep([40, 0, 3], [0, 0, 3], 0.5)!.normal).toEqual([1, 0, 0]);
  });

  it('skips boxes that were taken out, and finds the next', () => {
    const g = grid();
    g.remove(0);
    const hit = g.sweep([0, 0, 3], [50, 0, 3], 0.5)!;
    expect(hit.id).toBe(1);
    expect(hit.point[0]).toBeCloseTo(29.5, 6);
  });

  it('reports a start inside a box as a hit at no distance, facing back along the way', () => {
    const hit = grid().sweep([11, 0, 3], [20, 0, 3], 0.5)!;
    expect(hit.id).toBe(0);
    expect(hit.t).toBe(0);
    expect(hit.normal[0]).toBeCloseTo(-1, 6);
  });

  it('finds a box a long way off, across many cells', () => {
    const g = new CollisionGrid(4);
    g.insert(3, [400, 300, 40], [404, 304, 44]);
    const hit = g.sweep([0, 0, 2], [402, 302, 42], 0.1)!;
    expect(hit.id).toBe(3);
    expect(hit.t).toBeGreaterThan(0.98);
  });

  it('does not stop short: a short sweep that ends before the box misses it', () => {
    expect(grid().sweep([0, 0, 3], [9, 0, 3], 0.4)).toBeNull();
    expect(grid().sweep([0, 0, 3], [9.7, 0, 3], 0.4)!.id).toBe(0);
  });

  it('honours the skip test', () => {
    expect(grid().sweep([0, 0, 3], [50, 0, 3], 0.5, (id) => id === 0)!.id).toBe(1);
  });

  it('sees a box again after it is put back somewhere else', () => {
    const g = grid();
    g.remove(0);
    g.insert(0, [20, -2, 0], [22, 2, 6]);
    expect(g.sweep([0, 0, 3], [50, 0, 3], 0.5)!.point[0]).toBeCloseTo(19.5, 6);
  });
});
