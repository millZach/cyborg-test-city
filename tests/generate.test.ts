import { describe, expect, it } from 'vitest';
import { generateDistrict } from '../src/world/generate.ts';
import type { District } from '../src/world/types.ts';

/** Everything about a district that should repeat for a seed, as one string. */
function fingerprint(d: District): string {
  let h = 0;
  const mix = (v: number) => {
    h = (Math.imul(h, 31) + Math.round(v * 1000)) | 0;
  };
  for (const p of d.pieces) {
    for (const v of [...p.pos, ...p.size, p.kind, p.material, p.building, p.storey, p.value, p.carrier, p.tint]) mix(v);
    mix(p.shade);
  }
  for (const p of d.panes) for (const v of [...p.pos, ...p.size, p.host, p.value]) mix(v);
  for (let i = 0; i < d.welds.a.length; i++) mix(d.welds.a[i] * 7 + d.welds.b[i]);
  return `${d.pieces.length}/${d.panes.length}/${d.welds.a.length}/${d.buildings.map((b) => `${b.number}:${b.storeys}:${b.bays}:${b.facade}:${b.tone}`).join(',')}/${h}`;
}

describe('the district generator', () => {
  const a = generateDistrict(7);

  it('gives the same district for the same seed', () => {
    expect(fingerprint(generateDistrict(7))).toBe(fingerprint(a));
  });

  it('gives a different district for a different seed', () => {
    expect(fingerprint(generateDistrict(8))).not.toBe(fingerprint(a));
  });

  for (const seed of [1, 7, 8, 21, 99, 2026]) {
    describe(`seed ${seed}`, () => {
      const d = seed === 7 ? a : generateDistrict(seed);

      it('has eight to twelve buildings of 6 to 20 storeys, one of them 20', () => {
        expect(d.buildings.length).toBeGreaterThanOrEqual(8);
        expect(d.buildings.length).toBeLessThanOrEqual(12);
        for (const b of d.buildings) {
          expect(b.storeys).toBeGreaterThanOrEqual(6);
          expect(b.storeys).toBeLessThanOrEqual(20);
        }
        expect(Math.max(...d.buildings.map((b) => b.storeys))).toBe(20);
      });

      it('uses at least three facade types and gives every building its own number', () => {
        expect(new Set(d.buildings.map((b) => b.facade)).size).toBeGreaterThanOrEqual(3);
        expect(new Set(d.buildings.map((b) => b.number)).size).toBe(d.buildings.length);
      });

      it('never puts two alike side by side', () => {
        for (const p of d.buildings) {
          for (const o of d.buildings) {
            if (p.id >= o.id || Math.hypot(p.x - o.x, p.y - o.y) > 60) continue;
            const alike = p.storeys === o.storeys || (p.facade === o.facade && p.tone === o.tone && Math.abs(p.storeys - o.storeys) < 3);
            expect(alike, `${p.number} and ${o.number}`).toBe(false);
          }
        }
      });

      it('keeps buildings apart and inside the district', () => {
        for (const p of d.buildings) {
          expect(Math.max(Math.abs(p.lo[0]), Math.abs(p.hi[0]), Math.abs(p.lo[1]), Math.abs(p.hi[1]))).toBeLessThan(d.extent);
          for (const o of d.buildings) {
            if (p.id >= o.id) continue;
            const gap = Math.max(p.lo[0] - o.hi[0], o.lo[0] - p.hi[0], p.lo[1] - o.hi[1], o.lo[1] - p.hi[1]);
            expect(gap, `${p.number} and ${o.number}`).toBeGreaterThan(4);
          }
        }
      });

      it('gives every piece a size, a mass, a material and a value', () => {
        for (const p of d.pieces) {
          expect(Math.min(...p.size)).toBeGreaterThan(0);
          expect(p.mass).toBeGreaterThan(0);
          expect(p.value).toBeGreaterThan(0);
          expect(p.material).toBeGreaterThanOrEqual(0);
        }
        for (const p of d.panes) expect(p.value).toBeGreaterThan(0);
        expect(d.value).toBeGreaterThan(1e6);
      });

      it('hangs every pane on a piece of its own building', () => {
        for (const p of d.panes) {
          const host = d.pieces[p.host];
          expect(host.building).toBe(p.building);
        }
      });

      it('puts cars, lamp posts, signs and camera masts in the streets', () => {
        const types = new Set(d.props.map((p) => p.type));
        expect([...types].sort()).toEqual(['car', 'lamp', 'mast', 'sign']);
        expect(d.props.filter((p) => p.type === 'car').length).toBeGreaterThan(10);
      });

      it('stays within the piece budget', () => {
        expect(d.pieces.length).toBeLessThan(30000);
        expect(d.pieces.length).toBeGreaterThan(5000);
      });
    });
  }
});
