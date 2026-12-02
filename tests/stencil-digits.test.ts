import { describe, expect, it } from 'vitest';
import { generateDistrictV2 } from '../src/destruction/district-v2.ts';
import { BodyFlag } from '../src/physics/types.ts';
import { digitCoverage, stencilBodyInk, stencilFaces } from '../src/render/stencil-digits.ts';

describe('stencilled test-article numbers', () => {
  it('draws ten distinct, solid digits', () => {
    const grids = Array.from({ length: 10 }, (_, d) => Array.from({ length: 16 * 24 }, (_, i) =>
      digitCoverage(d, ((i % 16) + 0.5) / 16, (Math.floor(i / 16) + 0.5) / 24 * 1.6) > 0.5 ? 1 : 0));
    for (const grid of grids) {
      const ink = grid.reduce<number>((a, b) => a + b, 0) / grid.length;
      expect(ink).toBeGreaterThan(0.15);
      expect(ink).toBeLessThan(0.75);
    }
    for (let a = 0; a < 10; a++) {
      for (let b = a + 1; b < 10; b++) {
        const differ = grids[a].filter((v, i) => v !== grids[b][i]).length;
        expect(differ).toBeGreaterThan(20);
      }
    }
  });

  it('reads left to right from outside each painted face', () => {
    const [building] = generateDistrictV2(7).district.buildings;
    for (const face of stencilFaces(building)) {
      // The reader faces -normal with z up, so their right is up x normal.
      expect(face.right).toEqual([-face.normal[1] + 0, face.normal[0] + 0]);
      expect(face.plane).toBeGreaterThan(2);
      expect(face.digits).toBe(Number.parseInt(building.number, 10));
    }
  });

  it('paints every building on facade bodies of its own', () => {
    const d = generateDistrictV2(7);
    const inkA = new Float32Array(d.bodies.length * 4);
    const inkB = new Float32Array(d.bodies.length * 4);
    d.district.buildings.forEach((building, k) => {
      const entry = d.buildings[k];
      const painted = stencilBodyInk(stencilFaces(building), d.bodies, entry.bodyOffset,
        entry.bodyOffset + entry.bodyCount, (flags) => (flags & BodyFlag.Facade) !== 0, inkA, inkB);
      expect(painted).toBeGreaterThanOrEqual(2);
    });
    for (let id = 0; id < d.bodies.length; id++) {
      if (inkB[id * 4] === 0) continue;
      expect((d.bodies[id].flags ?? 0) & BodyFlag.Facade).not.toBe(0);
      expect(d.bodyToBuilding[id]).toBeGreaterThanOrEqual(0);
    }
  });
});
