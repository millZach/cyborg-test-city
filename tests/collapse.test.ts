import { describe, expect, it } from 'vitest';
import { type BlockEvent, type BlockSpec, COLLAPSE, FallingBlock, type StoreyBand } from '../src/world/collapse.ts';
import { G, H } from '../src/world/types.ts';

const MARGIN = 1.7;
const MIN_LOAD = 0.5;

/**
 * A plain building of `storeys` equal storeys of `m` tonnes each, failing at storey `failed`:
 * the block is everything above, the lower storeys resist as the rules size them.
 */
function failure(storeys: number, failed: number, m = 500): BlockSpec {
  const total = storeys * m;
  const band = (k: number): StoreyBand => ({ plateau: COLLAPSE.plateau * MARGIN * G * Math.max((storeys - k) * m, MIN_LOAD * total), mass: m, height: H });
  const lower: StoreyBand[] = [];
  for (let k = failed - 1; k >= 0; k--) lower.push(band(k));
  const own: StoreyBand[] = [];
  for (let k = failed + 1; k < storeys; k++) own.push(band(k));
  const z0 = failed * H + 3;
  const z1 = storeys * H;
  return { mass: (storeys - failed) * m, com: [0, 0, (z0 + z1) / 2], lo: [-9, -12, z0], hi: [9, 12, z1], floor: failed * H + COLLAPSE.bed, lower, own, hinge: [] };
}

function run(spec: BlockSpec, seconds = 30) {
  const block = new FallingBlock(spec);
  const events: (BlockEvent & { t: number })[] = [];
  for (let t = 0; t < seconds && block.phase !== 'over'; t += 1 / 60) {
    for (const e of block.step(1 / 60)) events.push({ ...e, t });
    // the caller sheds what reaches the ground: here, in proportion to how far the block has sunk
    if (block.releaseZ > -Infinity) {
      const sunk = spec.com[2] - block.pos[2] - (spec.lo[2] - spec.floor) - spec.lower.length * H;
      const left = Math.max(0.05, 1 - sunk / (spec.hi[2] - spec.lo[2]));
      block.shed(block.mass - spec.mass * left);
    }
  }
  return { block, events, end: events[events.length - 1] };
}

describe('a falling block', () => {
  it('free-falls through the failed storey before it lands', () => {
    const { events } = run(failure(20, 10));
    const landed = events.find((e) => e.type === 'landed')!;
    // 3 m less the rubble bed, from rest
    const drop = 3 - COLLAPSE.bed;
    expect(landed.t).toBeGreaterThan(Math.sqrt((2 * drop) / G) - 0.05);
    expect(landed.t).toBeLessThan(Math.sqrt((2 * drop) / G) + 0.05);
    expect((landed as { speed: number }).speed).toBeCloseTo(Math.sqrt(2 * G * drop), 0);
  });

  it('runs to the ground when half a tall building comes down on the other half', () => {
    const { events, end } = run(failure(20, 10));
    const crushed = events.filter((e) => e.type === 'crush').map((e) => (e as { index: number }).index);
    expect(crushed).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
    expect(events.some((e) => e.type === 'ground')).toBe(true);
    expect(['done', 'arrested']).toContain(end.type);
    // crush-down of ten storeys takes seconds, not a free fall (2.6 s for 33 m) and not for ever
    const ground = events.find((e) => e.type === 'ground')!;
    expect(ground.t).toBeGreaterThan(2.8);
    expect(ground.t).toBeLessThan(6);
  });

  it('stops when a light top section comes down on a strong building', () => {
    const { events, end, block } = run(failure(20, 18));
    expect(end.type).toBe('arrested');
    expect(events.some((e) => e.type === 'ground')).toBe(false);
    // it pancaked a floor or two and stayed up there
    const crushed = events.filter((e) => e.type === 'crush').length;
    expect(crushed).toBeGreaterThanOrEqual(1);
    expect(crushed).toBeLessThanOrEqual(4);
    expect(block.pos[2]).toBeGreaterThan(12 * H);
  });

  it('takes a 20-storey building cut at the ground about five seconds to come down', () => {
    const { events, end } = run(failure(20, 0));
    expect(events.some((e) => e.type === 'ground')).toBe(true);
    expect(['done', 'arrested']).toContain(end.type);
    expect(end.t).toBeGreaterThan(3.9);
    expect(end.t).toBeLessThan(6.5);
  });

  it('turns on a hinge towards the side that lost its supports, and the hinge gives', () => {
    const spec = failure(12, 0);
    // the supports left are the line at x = -9
    spec.hinge = [[-9, -12, 3], [-9, 0, 3], [-9, 12, 3]];
    const block = new FallingBlock(spec);
    const events: BlockEvent[] = [];
    let tiltAtBreak = 0;
    for (let t = 0; t < 8 && !events.some((e) => e.type === 'hingeBroke'); t += 1 / 60) {
      events.push(...block.step(1 / 60));
      tiltAtBreak = block.tilt;
    }
    expect(events.some((e) => e.type === 'hingeBroke')).toBe(true);
    expect(tiltAtBreak).toBeGreaterThan(0.03);
    // it leaned towards +x: its top has gone that way, and the hinge side has not dropped
    expect(block.place([0, 0, 12 * H])[0]).toBeGreaterThan(0.5);
    expect(block.place([-9, 0, 3])[2]).toBeGreaterThan(2.8);
  });

  it('keeps a block level when it comes down level', () => {
    const { block } = run(failure(10, 4));
    expect(block.tilt).toBeLessThan(0.02);
  });
});
