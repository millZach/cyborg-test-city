// A stand-in for the world that needs no GPU, for the flight tests and for planning the filmed
// route (tools/fly.mjs plan): boxes in the world's own collision grid, the ground, a tube that
// takes out what the real one would, and a record of every damage call. Nothing falls down in it.

import type { WorldPort } from '../src/flight/controller.ts';
import type { DamageReport, ShoveReport, SweepHit, Vec3 } from '../src/world/api.ts';
import { generateDistrict } from '../src/world/generate.ts';
import { CollisionGrid } from '../src/world/grid.ts';
import { segmentDistance } from '../src/world/math.ts';
import { type District, MATERIAL_NAMES } from '../src/world/types.ts';

export interface Box {
  lo: Vec3;
  hi: Vec3;
  building?: number;
  pane?: boolean;
}

export class StandIn implements WorldPort {
  readonly boxes: Box[];
  readonly district: District | null;
  readonly calls = {
    tube: [] as { from: Vec3; to: Vec3; radius: number; speed: number; pieces: number; glass: number }[],
    groundShock: [] as { at: Vec3; radius: number; power: number }[],
    pressureWave: [] as { from: Vec3; to: Vec3; radius: number; speed: number; glass: number }[],
    shove: [] as { from: Vec3; to: Vec3; radius: number; velocity: Vec3 }[],
  };
  /** Nothing is ever loose here. A test that wants rubble in her way sets what the next shove meets. */
  rubble: ShoveReport | null = null;
  private readonly grid: CollisionGrid;
  private readonly alive: boolean[];

  constructor(boxes: Box[], district: District | null = null) {
    this.boxes = boxes;
    this.district = district;
    this.grid = new CollisionGrid(Math.max(1, boxes.length));
    this.alive = boxes.map(() => true);
    boxes.forEach((b, id) => this.grid.insert(id, b.lo, b.hi));
  }

  /** Every piece and pane of the generated district, standing. */
  static ofDistrict(seed = 7): StandIn {
    const d = generateDistrict(seed);
    const half = (p: { pos: Vec3; size: Vec3 }, sign: number): Vec3 => [p.pos[0] + (sign * p.size[0]) / 2, p.pos[1] + (sign * p.size[1]) / 2, p.pos[2] + (sign * p.size[2]) / 2];
    const boxes: Box[] = [...d.pieces.map((p) => ({ lo: half(p, -1), hi: half(p, 1), building: p.building })), ...d.panes.map((p) => ({ lo: half(p, -1), hi: half(p, 1), building: p.building, pane: true }))];
    return new StandIn(boxes, d);
  }

  /** The same answer the district gives (src/world/district.ts, `sweep`): the grid, and the ground at z = 0. */
  sweep(from: Vec3, to: Vec3, radius: number): SweepHit | null {
    const hit = this.grid.sweep(from, to, radius);
    const length = Math.hypot(to[0] - from[0], to[1] - from[1], to[2] - from[2]);
    const dz = to[2] - from[2];
    const tg = from[2] <= radius ? 0 : dz < 0 ? (radius - from[2]) / dz : Infinity;
    if (tg <= 1 && (!hit || tg < hit.t)) {
      return { point: [from[0] + (to[0] - from[0]) * tg, from[1] + (to[1] - from[1]) * tg, from[2] + dz * tg], normal: [0, 0, 1], distance: tg * length, building: -1, material: 'ground', kind: 'ground', id: -1 };
    }
    if (!hit) return null;
    const b = this.boxes[hit.id];
    return { point: hit.point, normal: hit.normal, distance: hit.t * length, building: b.building ?? -1, material: b.pane ? 'glass' : MATERIAL_NAMES[0], kind: b.pane ? 'pane' : 'piece', id: hit.id };
  }

  private remove(id: number): void {
    this.alive[id] = false;
    this.grid.remove(id);
  }

  /** As the district's tube: pieces whose box is within `radius` of the path go, and panes whose middle is within a little more or whose box is within `radius`. */
  tube(from: Vec3, to: Vec3, radius: number, speed: number): DamageReport {
    let pieces = 0, glass = 0;
    const buildings = new Set<number>();
    this.boxes.forEach((b, id) => {
      if (!this.alive[id]) return;
      const c: Vec3 = [(b.lo[0] + b.hi[0]) / 2, (b.lo[1] + b.hi[1]) / 2, (b.lo[2] + b.hi[2]) / 2];
      const s = segmentDistance(c, from, to);
      const on = [0, 1, 2].map((a) => from[a] + (to[a] - from[a]) * s.t);
      const reached = Math.hypot(...[0, 1, 2].map((a) => Math.max(0, Math.abs(on[a] - c[a]) - (b.hi[a] - b.lo[a]) / 2))) <= radius;
      if (b.pane) {
        if (s.d > radius * 1.6 + 0.8 && !reached) return;
        glass++;
      } else {
        if (!reached) return;
        pieces++;
        if (b.building !== undefined && b.building >= 0) buildings.add(b.building);
      }
      this.remove(id);
    });
    this.calls.tube.push({ from, to, radius, speed, pieces, glass });
    return { pieces, glass, buildings: [...buildings] };
  }

  groundShock(at: Vec3, radius: number, power = 1): DamageReport {
    this.calls.groundShock.push({ at, radius, power });
    return { pieces: 0, glass: 0, buildings: [] };
  }

  shove(from: Vec3, to: Vec3, radius: number, velocity: Vec3): ShoveReport {
    this.calls.shove.push({ from: [...from], to: [...to], radius, velocity: [...velocity] });
    const met = this.rubble ?? { pieces: 0, impulse: [0, 0, 0] };
    this.rubble = null;
    return met;
  }

  pressureWave(from: Vec3, to: Vec3, radius: number, speed: number): DamageReport {
    let glass = 0;
    this.boxes.forEach((b, id) => {
      if (!b.pane || !this.alive[id]) return;
      const c: Vec3 = [(b.lo[0] + b.hi[0]) / 2, (b.lo[1] + b.hi[1]) / 2, (b.lo[2] + b.hi[2]) / 2];
      if (segmentDistance(c, from, to).d > radius) return;
      glass++;
      this.remove(id);
    });
    this.calls.pressureWave.push({ from, to, radius, speed, glass });
    return { pieces: 0, glass, buildings: [] };
  }
}
