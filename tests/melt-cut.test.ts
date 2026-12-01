import { describe, expect, it } from 'vitest';
import { fracturePiece } from '../src/destruction/fracture.ts';
import {
  chooseFrame,
  clampPlane,
  cutProgress,
  MELT,
  meltHeat,
  MeltCutter,
  rotate,
  splitHalves,
  type MeltCut,
  type MeltTouchInput,
} from '../src/destruction/melt-cut.ts';
import { BodyFlag, StructuralMaterialId, type HeroPieceMeta, type Quat, type Vec3 } from '../src/physics/types.ts';

const ID: Quat = [0, 0, 0, 1];

/** A concrete column 0.5 m square, 3.3 m tall, standing at the origin's storey 2. */
const COLUMN = { pos: [10, 4, 9] as Vec3, half: [0.25, 0.25, 1.65] as Vec3 };
/** A steel girder along x. */
const GIRDER = { pos: [0, -9, 14] as Vec3, half: [2.76, 0.15, 0.22] as Vec3 };

function touch(m: MeltCutter, piece: { pos: Vec3; half: Vec3 }, hit: Vec3, normal: Vec3, now: number, material: StructuralMaterialId = StructuralMaterialId.Concrete, local = 7): ReturnType<MeltCutter['touch']> {
  const input: MeltTouchInput = {
    building: 0, local, body: 100 + local, pos: piece.pos, quat: ID, half: piece.half, material,
    hit, normal, dir: [-normal[0], -normal[1], -normal[2]], dt: 0.08, now,
  };
  return m.touch(input);
}

/** Hold the beam on the column's +x face at height `z` until `until` or `seconds`. Returns seconds held. */
function holdOnColumn(m: MeltCutter, z: number, seconds: number, until: (c: MeltCut) => boolean, t0 = 0): number {
  let t = t0;
  for (; t < t0 + seconds; t += 0.08) {
    const r = touch(m, COLUMN, [COLUMN.pos[0] + COLUMN.half[0], COLUMN.pos[1], z], [1, 0, 0], t);
    if (until(r.cut)) return t + 0.08 - t0;
  }
  return t - t0;
}

describe('melt-cut: the trench, the split, the sag and the parting (pure)', () => {
  it('cuts a column across, a panel the short way, and turns to follow a sweep', () => {
    expect(chooseFrame(COLUMN.half, [1, 0, 0])).toEqual({ axis: 2, run: 1, thru: 0 });
    expect(chooseFrame(GIRDER.half, [0, -1, 0])).toEqual({ axis: 0, run: 2, thru: 1 });
    // A facade run (long along x): struck still, it is cut the short way (a vertical cut) ...
    const panel: Vec3 = [2.75, 0.09, 0.47];
    expect(chooseFrame(panel, [0, -1, 0]).axis).toBe(0);
    // ... swept along it, the trench follows the sweep (a horizontal cut).
    expect(chooseFrame(panel, [0, -1, 0], [1.2, 0, 0.05]).axis).toBe(2);
    expect(clampPlane(1.6, 1.65)).toBeCloseTo(1.65 - MELT.minPart, 6);
    expect(clampPlane(0.3, 0.1)).toBe(0);
  });

  it('splits a box into two that fill it exactly and meet at the plane', () => {
    const [a, b] = splitHalves(COLUMN.half, 2, 0.4);
    expect(a.center[2] + a.half[2]).toBeCloseTo(0.4, 9);
    expect(b.center[2] - b.half[2]).toBeCloseTo(0.4, 9);
    expect(a.center[2] - a.half[2]).toBeCloseTo(-1.65, 9);
    expect(b.center[2] + b.half[2]).toBeCloseTo(1.65, 9);
    expect(a.half[0]).toBe(0.25);
    expect(cutProgress([0.5, 0.25], 0.5)).toBeCloseTo(0.75, 9);
  });

  it('cools white-hot to scorched over MELT.cool seconds', () => {
    expect(meltHeat(0)).toBe(1);
    expect(meltHeat(MELT.cool * 0.5)).toBeGreaterThan(0.2);
    expect(meltHeat(MELT.cool * 0.5)).toBeLessThan(0.5);
    expect(meltHeat(MELT.cool)).toBe(0);
  });

  it('melts a concrete column held at mid-height through in about three seconds, slower than steel', () => {
    const m = new MeltCutter();
    const z = COLUMN.pos[2] + 0.3;
    const toSplit = holdOnColumn(m, z, 10, (c) => c.progress >= MELT.split);
    const cut = m.find(0, 7)!;
    expect(cut.axis).toBe(2);
    expect(COLUMN.pos[2] + cut.c).toBeCloseTo(z, 6);
    expect(toSplit).toBeGreaterThan(1.5);
    const through = holdOnColumn(m, z, 10, (c) => c.progress >= 1, toSplit);
    expect(toSplit + through).toBeGreaterThan(2.5);
    expect(toSplit + through).toBeLessThan(4.5);
    // The trench is drawn on the struck face, on the member's own body, deepening.
    const marks = m.marks();
    expect(marks.length).toBeGreaterThan(0);
    expect(marks.every((k) => k.body === 107 && k.kind === 0)).toBe(true);

    const steel = new MeltCutter();
    let t = 0;
    for (; t < 10; t += 0.08) {
      const r = touch(steel, GIRDER, [GIRDER.pos[0], GIRDER.pos[1] - GIRDER.half[1], GIRDER.pos[2]], [0, -1, 0], t, StructuralMaterialId.Steel);
      if (r.cut.progress >= 1) break;
    }
    expect(t).toBeLessThan(toSplit + through);
    expect(t).toBeGreaterThan(0.8);
  });

  it('keeps a held column cut across though the strikes jitter a few centimetres', () => {
    const m = new MeltCutter();
    for (let k = 0; k < 40; k++) {
      const j = Math.sin(k * 1.7) * 0.06;
      touch(m, COLUMN, [COLUMN.pos[0] + 0.25, COLUMN.pos[1] + j, COLUMN.pos[2] + Math.cos(k * 2.3) * 0.3], [1, 0, 0], k * 0.08);
    }
    expect(m.find(0, 7)!.axis).toBe(2);
  });

  it('turns a facade panel cut to follow a sweep along it, even once the first strike has melted deep', () => {
    const m = new MeltCutter();
    const panel = { pos: [0, 0, 7] as Vec3, half: [2.75, 0.09, 0.47] as Vec3 };
    let cut: MeltCut | undefined;
    // Held at one end long enough to melt deep, then swept along the panel at 1.6 m/s.
    for (let k = 0; k < 4; k++) cut = touch(m, panel, [-2.6, -0.09, 7], [0, -1, 0], k * 0.08, StructuralMaterialId.Concrete, 3).cut;
    expect(cut!.axis).toBe(0);
    for (let k = 0; k < 40; k++) {
      const x = -2.6 + ((k * 0.128) % 5.2);
      cut = touch(m, panel, [x, -0.09, 7.02], [0, -1, 0], 0.5 + k * 0.08, StructuralMaterialId.Concrete, 3).cut;
    }
    expect(cut!.axis).toBe(2);
    expect(cut!.progress).toBeGreaterThan(0.1);
  });

  it('scorches but does not deepen when struck away from an established cut', () => {
    const m = new MeltCutter();
    holdOnColumn(m, COLUMN.pos[2], 1.5, () => false);
    const cut = m.find(0, 7)!;
    const before = cut.progress;
    const r = touch(m, COLUMN, [COLUMN.pos[0] + 0.25, COLUMN.pos[1], COLUMN.pos[2] + 1.2], [1, 0, 0], 2);
    expect(r.deepened).toBe(false);
    expect(cut.progress).toBe(before);
    expect(cut.c).toBe(0);
  });

  it('sags a column: the upper half leans into its trench and settles; the lower half stands still', () => {
    const m = new MeltCutter();
    holdOnColumn(m, COLUMN.pos[2], 10, (c) => c.progress >= MELT.split);
    const cut = m.find(0, 7)!;
    const spawns = m.halfSpawns(cut, BodyFlag.Concrete, 2.4);
    expect(spawns.every((s) => ((s.flags ?? 0) & BodyFlag.Static) !== 0)).toBe(true);
    expect(spawns[0].mass + spawns[1].mass).toBeCloseTo(2.4, 6);
    m.bindHalves(cut, [500, 501], spawns, { joined: true, halves: [{ released: false, vel: [0, 0, 0], angVel: [0, 0, 0] }, { released: false, vel: [0, 0, 0], angVel: [0, 0, 0] }] });
    const upperRest = [...spawns[1].pos] as Vec3;
    holdOnColumn(m, COLUMN.pos[2], 10, (c) => c.progress >= 1, 5);
    const poses = m.sagPoses(cut);
    expect(poses.map((p) => p.index)).toEqual([501]);
    const upper = poses[0];
    // It has settled, and leaned with its top toward the beam (+x, where the trench was cut from).
    expect(upper.pos[2]).toBeLessThan(upperRest[2]);
    const top = rotate(upper.quat, [0, 0, spawns[1].halfExtents[2]]);
    expect(top[0]).toBeGreaterThan(0.02);
    expect(top[0]).toBeLessThan(0.15);

    // Melted through: a kerf opens and each half is let go dropping, never thrown.
    const parted = m.part(cut, 6);
    expect(parted.length).toBe(2);
    const lowerTop = parted[0].pos[2] + parted[0].halfExtents[2];
    const upperBottomAxis = spawns[1].halfExtents[2];
    expect(upperBottomAxis).toBeCloseTo(cut.half[2] - (cut.c + cut.half[2]) / 2 - MELT.kerf / 4, 6);
    expect(lowerTop).toBeLessThan(COLUMN.pos[2] + cut.c);
    expect(cut.hold!.joined).toBe(false);
    for (const h of cut.hold!.halves) expect(Math.hypot(...h.vel)).toBeLessThan(1);
    // Each half carries its side of the groove and a cap over its cut face.
    const marks = m.marks();
    expect(marks.filter((k) => k.kind === 1).map((k) => k.body).sort()).toEqual([500, 501]);
    expect(new Set(marks.filter((k) => k.kind === 0).map((k) => `${k.body}:${k.side}`))).toEqual(new Set(['500:-1', '501:1']));
  });

  it('droops both halves of a girder at the cut', () => {
    const m = new MeltCutter();
    let cut: MeltCut | undefined;
    for (let t = 0; t < 10; t += 0.08) {
      cut = touch(m, GIRDER, [GIRDER.pos[0] + 0.4, GIRDER.pos[1] - GIRDER.half[1], GIRDER.pos[2]], [0, -1, 0], t, StructuralMaterialId.Steel).cut;
      if (cut.progress >= MELT.split) break;
    }
    const spawns = m.halfSpawns(cut!, BodyFlag.Steel, 1.2);
    m.bindHalves(cut!, [600, 601], spawns, null);
    cut!.progress = 1;
    const poses = m.sagPoses(cut!);
    expect(poses.length).toBe(2);
    for (const p of poses) {
      const k = p.index - 600;
      const cutEnd = rotate(p.quat, [-(k === 0 ? -1 : 1) * spawns[k].halfExtents[0], 0, 0]);
      // The end at the cut has gone down; the far end, on its column, has barely moved.
      expect(p.pos[2] + cutEnd[2]).toBeLessThan(GIRDER.pos[2] - 0.03);
    }
  });
});

describe('fracture: a beam melts fragments out, it does not throw them', () => {
  it('detaches beam-mode fragments at rest', () => {
    const piece = {
      bodyId: 3, kind: 'facade', material: StructuralMaterialId.Concrete, storey: 1, structural: false, dynamicMass: 3,
      halfExtents: [2.75, 0.09, 0.47], pos: [0, 0, 5], shapeId: 0, flags: BodyFlag.Concrete, nodeIds: [], elementId: -1, hasRebar: false,
    } as HeroPieceMeta;
    const res = fracturePiece(piece, { impactCenter: [0.5, -0.09, 5], impactDir: [0, 1, 0], impactRadius: 1.35, strength: 14, hullCount: 12, mode: 'beam', seed: 5 });
    const detached = res.chunks.filter((c) => ((c.flags ?? 0) & BodyFlag.Static) === 0);
    expect(detached.length).toBeGreaterThan(0);
    for (const c of detached) expect(Math.hypot(...(c.vel ?? [0, 0, 0]))).toBe(0);
  });
});
