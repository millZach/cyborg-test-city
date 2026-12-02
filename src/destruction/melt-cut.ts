// The eye beams melt through what they touch (Zach's "Melt through": a glowing trench, pieces sag and
// drip before they part, slower and heavier).
//
// One cut per member. Where the beam strikes a piece it melts a trench into the face it struck: a
// straight groove across the face, perpendicular to one of the piece's own axes (the cut plane), cut
// as a row of cells along the groove, each melted to its own depth through the piece. The plane is
// chosen at the first touch (across a long member, across the short way of a panel) and turned while
// the cut is young to follow the way the beam is swept. Each cell glows where it was last heated and
// cools white-hot, orange, dull red, then scorched dark (MELT.cool seconds).
//
// Once most of the section is melted (MELT.split) the member becomes two real bodies along the plane,
// still standing (Static), and the side that will lose its support sags as the rest melts: the upper
// half of a column leans into its trench and settles, the halves of a girder, slab or panel droop at
// the cut. Melted through (every cell through the thickness), it parts: a kerf opens between the
// halves, each cut face is a molten cap that cools like the trench, the member leaves the building's
// frame, and what has lost its support then goes by the building's own rules.
//
// Pure logic here (no GPU, no world): the world (world-v2.ts beam) asks for the bodies and poses and
// applies them, and the renderer draws `marks()` (render/melt-marks.ts).
// Coordinate system: Z-up, metres, seconds.

import {
  BODY_HEAT_MASK,
  BodyFlag,
  DebrisKind,
  StructuralMaterialId,
  packBodyHeat,
  type BodySpawn,
  type MicroDebrisSpawn,
  type Quat,
  type Vec3,
} from '../physics/types.ts';

export type Axis = 0 | 1 | 2;

export const MELT = {
  /** Half the width (m) of the strip one beam melts along the groove at once. */
  spot: 0.3,
  /** A hit this far (m) from the cut plane deepens it; farther, a young cut moves to it, an old one only scorches. */
  band: 0.45,
  /** How fast each material melts through (m of depth a second, one beam). */
  rate: { concrete: 0.17, brick: 0.2, steel: 0.15, drywall: 0.9 },
  /** Share of the section melted at which the member becomes two bodies and starts to sag. */
  split: 0.7,
  /** Share melted at which it parts: the last of the section tears under its own load (and a cell behind a neighbour need not be reached). */
  through: 0.92,
  /** How far (rad) the sagging side has turned by the time it parts, and how far (m) a column's upper half settles. */
  sagAngle: 0.045,
  sagDrop: 0.035,
  /** The gap (m) that opens between the halves as they part. */
  kerf: 0.09,
  /** Neither half is shorter than this (m) along the cut axis. */
  minPart: 0.22,
  /** Cell length (m) along the groove, and the most cells in one groove. */
  cellLen: 0.22,
  maxCells: 28,
  /** Seconds from white-hot to scorched dark. */
  cool: 7,
  /** A cut whose deepest cell is less than this share of the thickness can still turn or move. */
  young: 0.3,
  /** The beam has to sweep this far (m) across a panel (and twice as far as across it) before its sweep turns the plane. */
  sweepTurn: 0.6,
  /** How many cuts are remembered (the oldest finished ones are forgotten first). */
  maxCuts: 160,
  /** Half width (m) of the drawn groove, rims and scorch, at no depth and at full depth. */
  grooveHalf: 0.17,
  grooveHalfDeep: 0.26,
  /** How fast (heat a second) a cut steel half cools. */
  steelCool: 0.22,
} as const;

/** One touch of the beam on a piece. Positions are world, `dt` seconds of beam. */
export interface MeltTouchInput {
  building: number;
  /** The piece within its building, and its body in the solver. */
  local: number;
  body: number;
  /** The piece's box as it stands. */
  pos: Vec3;
  quat: Quat;
  half: Vec3;
  material: StructuralMaterialId;
  hit: Vec3;
  normal: Vec3;
  dir: Vec3;
  dt: number;
  now: number;
}

export type CutStage = 'trench' | 'split' | 'parted';

/** One half of a split member, a body of its own. Its pose is known here while it stands. */
export interface CutHalf {
  body: number;
  /** -1: the half on the negative side of the plane; +1 the positive. */
  side: -1 | 1;
  /** Its centre in the member's frame, and its half extents. */
  center: Vec3;
  half: Vec3;
  /** The spawn the world handed the solver (and the attachments): its pose and size are kept current. */
  spawn: BodySpawn;
  /** Set once the half has come away (the attachments let it go): its pose is then the solver's. */
  released: boolean;
  /** Its sag: turned by the cut's sag angle about `pivot` (member frame) on `omega` (world), settling along `drop` (world, m per radian of sag). */
  sag: { pivot: Vec3; omega: Vec3; drop: Vec3 } | null;
  /** Heat of a steel half (0 to 1), for the solver's glow. */
  heat: number;
}

export interface MeltCut {
  building: number;
  local: number;
  body: number;
  material: StructuralMaterialId;
  /** The member's box at the first touch. */
  pos: Vec3;
  quat: Quat;
  half: Vec3;
  /** The plane's normal axis, the groove's axis and the depth axis (the face struck), in the member's frame. */
  axis: Axis;
  run: Axis;
  thru: Axis;
  /** Where the plane lies along `axis` (m from the centre). */
  c: number;
  /** The groove's cells along `run`: melted depth (m), last heated (s), faces entered (bit 0: the - face, 1: the + face). */
  depth: Float32Array;
  heatAt: Float32Array;
  faces: Uint8Array;
  cellLen: number;
  stage: CutStage;
  /** Share of the section melted through, 0 to 1. */
  progress: number;
  /** The box (member frame) the beam's strikes on this cut have spanned since it began: its sweep, not its jitter. */
  last: Vec3 | null;
  first: Vec3;
  sweep: Vec3;
  halves: CutHalf[];
  /** What holds the halves up (fracture-attachments.ts CutHold): who lets them go, and whether they still hold each other. */
  hold: { joined: boolean; halves: { released: boolean; vel: Vec3; angVel: Vec3 }[] } | null;
  /** The sag angle (rad) the halves were last posed at. */
  sagged: number;
  touchedAt: number;
  partedAt: number;
}

export interface MeltTouch {
  cut: MeltCut;
  /** The touch melted the cut deeper (false: it struck the piece away from an established cut). */
  deepened: boolean;
  debris: MicroDebrisSpawn[];
}

/** A drawn trench segment or cap, fixed to a body: render/melt-marks.ts. Vectors in the body's frame. */
export interface MeltMark {
  body: number;
  /** 0: a groove (u along it, v across it); 1: a molten cap over a cut face. */
  kind: 0 | 1;
  /** A groove drawn on one half of a split member keeps only the side of it toward v * side (0: all of it). */
  side: -1 | 0 | 1;
  center: Vec3;
  u: Vec3;
  v: Vec3;
  /** A groove's depth (0 to 1 of the thickness); a cap's material (0 concrete, 1 steel). */
  depth: number;
  heatAt: number;
}

/** The pose writes for halves standing in the solver. */
export interface PoseUpdate {
  index: number;
  pos: Vec3;
  quat: Quat;
}

// ---------------------------------------------------------------------------
// Small vector and quaternion helpers
// ---------------------------------------------------------------------------

function unit(a: Axis, s = 1): Vec3 {
  const v: Vec3 = [0, 0, 0];
  v[a] = s;
  return v;
}

function add(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

function sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function scale(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}

function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function norm(a: Vec3, fallback: Vec3 = [0, 0, 1]): Vec3 {
  const l = Math.hypot(a[0], a[1], a[2]);
  return l > 1e-9 ? [a[0] / l, a[1] / l, a[2] / l] : [fallback[0], fallback[1], fallback[2]];
}

export function rotate(q: Quat, v: Vec3): Vec3 {
  const [qx, qy, qz, qw] = q;
  const tx = 2 * (qy * v[2] - qz * v[1]);
  const ty = 2 * (qz * v[0] - qx * v[2]);
  const tz = 2 * (qx * v[1] - qy * v[0]);
  return [v[0] + qw * tx + (qy * tz - qz * ty), v[1] + qw * ty + (qz * tx - qx * tz), v[2] + qw * tz + (qx * ty - qy * tx)];
}

function rotateInv(q: Quat, v: Vec3): Vec3 {
  return rotate([-q[0], -q[1], -q[2], q[3]], v);
}

function quatAxisAngle(axis: Vec3, angle: number): Quat {
  const s = Math.sin(angle / 2);
  return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(angle / 2)];
}

function quatMul(a: Quat, b: Quat): Quat {
  return [
    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
  ];
}

function smoothstep(e0: number, e1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
}

function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------------------------------------------------------------------------
// The pure rules
// ---------------------------------------------------------------------------

/** Metres of depth a second the beam melts into `material`. */
export function meltRate(material: StructuralMaterialId): number {
  switch (material) {
    case StructuralMaterialId.Steel: return MELT.rate.steel;
    case StructuralMaterialId.Brick: return MELT.rate.brick;
    case StructuralMaterialId.Drywall: return MELT.rate.drywall;
    default: return MELT.rate.concrete;
  }
}

/**
 * The cut's frame for a beam striking the face whose outward normal (member frame) is `localNormal`:
 * the depth runs into that face; of the two axes across it, the plane is normal to the one along
 * which the beam has swept least (the groove follows the sweep: `sweep` is the span of its strikes,
 * which must be MELT.sweepTurn and twice the other way), or with no sweep yet, to the longer
 * one (a column or girder is cut across, a panel the short way).
 */
export function chooseFrame(half: Vec3, localNormal: Vec3, sweep?: Vec3): { axis: Axis; run: Axis; thru: Axis } {
  const an = [Math.abs(localNormal[0]), Math.abs(localNormal[1]), Math.abs(localNormal[2])];
  const thru: Axis = an[0] >= an[1] && an[0] >= an[2] ? 0 : an[1] >= an[2] ? 1 : 2;
  const a = ((thru + 1) % 3) as Axis;
  const b = ((thru + 2) % 3) as Axis;
  let axis: Axis;
  const most = sweep ? Math.max(sweep[a], sweep[b]) : 0;
  const least = sweep ? Math.min(sweep[a], sweep[b]) : 0;
  // (a column or girder is always cut across; only a panel, slab or wall follows the sweep)
  if (sweep && isPlate(half, thru) && most >= MELT.sweepTurn && most >= 2 * least) axis = sweep[a] <= sweep[b] ? a : b;
  else axis = half[a] >= half[b] ? a : b;
  return { axis, run: axis === a ? b : a, thru };
}

/** A panel, slab or wall struck on its broad face: thinner along `thru` than half its narrower width across. */
export function isPlate(half: Vec3, thru: Axis): boolean {
  return half[thru] <= 0.5 * Math.min(half[(thru + 1) % 3], half[(thru + 2) % 3]);
}

/** Where the plane may lie along `axis` for a box of half extent `h` there: never leaving a sliver. */
export function clampPlane(c: number, h: number): number {
  const room = h - MELT.minPart;
  if (room <= 0) return 0;
  return Math.max(-room, Math.min(room, c));
}

/** The two halves of a box (member frame) cut by the plane `axis` = c: their centres and half extents. */
export function splitHalves(half: Vec3, axis: Axis, c: number): [{ center: Vec3; half: Vec3 }, { center: Vec3; half: Vec3 }] {
  const h = half[axis];
  const lo: Vec3 = [half[0], half[1], half[2]];
  const hi: Vec3 = [half[0], half[1], half[2]];
  lo[axis] = (c + h) / 2;
  hi[axis] = (h - c) / 2;
  return [
    { center: unit(axis, (c - h) / 2), half: lo },
    { center: unit(axis, (c + h) / 2), half: hi },
  ];
}

/** Share of the section melted through (cells deep enough, each counted to its thickness). */
export function cutProgress(depth: ArrayLike<number>, thickness: number): number {
  if (depth.length === 0 || thickness <= 0) return 0;
  let sum = 0;
  // (depths are float32: a cell within a tenth of a millimetre of through counts as through)
  for (let i = 0; i < depth.length; i++) sum += depth[i] >= thickness - 1e-4 ? 1 : depth[i] / thickness;
  return sum / depth.length;
}

/** How hot (0 to 1) a melted edge last heated `age` seconds ago still is: white-hot to scorched over MELT.cool. */
export function meltHeat(age: number): number {
  const t = Math.max(0, Math.min(1, 1 - age / MELT.cool));
  return Math.pow(t, 1.6);
}

// ---------------------------------------------------------------------------
// The cuts
// ---------------------------------------------------------------------------

export class MeltCutter {
  readonly cuts: MeltCut[] = [];
  /** Bumped whenever the drawn marks change. */
  version = 0;
  private rng: () => number;
  private markCache: MeltMark[] = [];
  private markVersion = -1;

  constructor(private readonly seed = 9157) {
    this.rng = createRng(seed);
  }

  find(building: number, local: number): MeltCut | undefined {
    for (const c of this.cuts) if (c.building === building && c.local === local) return c;
    return undefined;
  }

  /** The members of `building` split and still standing as two halves: the beam strikes their whole box. */
  splitTargets(building: number): MeltCut[] {
    return this.cuts.filter((c) => c.building === building && c.stage === 'split');
  }

  /** The beam strikes a piece: melt its trench deeper. */
  touch(t: MeltTouchInput): MeltTouch {
    let cut = this.find(t.building, t.local);
    const local = rotateInv(t.quat, sub(t.hit, t.pos));
    const localNormal = rotateInv(t.quat, t.normal);
    const localDir = rotateInv(t.quat, t.dir);
    if (!cut) {
      cut = this.start(t, local, localNormal);
    } else if (cut.stage === 'parted') {
      return { cut, deepened: false, debris: this.sparks(t, 5, 0) };
    }
    const T = 2 * cut.half[cut.thru];

    if (cut.stage === 'trench') {
      let deepest = 0;
      for (let i = 0; i < cut.depth.length; i++) deepest = Math.max(deepest, cut.depth[i]);
      const young = deepest < MELT.young * T;
      if (!cut.last) {
        cut.first = local;
        cut.last = local;
      }
      const lo = cut.first;
      const hi = cut.last;
      for (let a = 0; a < 3; a++) {
        lo[a] = Math.min(lo[a], local[a]);
        hi[a] = Math.max(hi[a], local[a]);
        cut.sweep[a] = hi[a] - lo[a];
      }
      const frame = chooseFrame(cut.half, localNormal, cut.sweep);
      // A panel turns to follow a clear sweep until it splits (it is thin: its trench is soon deep);
      // a member only while its trench is shallow.
      const turnable = young || (isPlate(cut.half, frame.thru) && cut.progress < MELT.split);
      if (turnable && (frame.axis !== cut.axis || frame.thru !== cut.thru)) {
        this.reframe(cut, frame, local[frame.axis]);
      } else if (young) {
        if (Math.abs(local[cut.axis] - cut.c) > MELT.band) {
          this.reframe(cut, frame, local[cut.axis]);
          cut.first = [local[0], local[1], local[2]];
          cut.last = [local[0], local[1], local[2]];
          cut.sweep = [0, 0, 0];
        }
      }
    }

    if (Math.abs(local[cut.axis] - cut.c) > MELT.band) {
      // Struck away from an established cut: it scorches (the hot spot), nothing deepens.
      return { cut, deepened: false, debris: this.sparks(t, 4, 0) };
    }

    // Melt the cells under the beam.
    const rate = meltRate(cut.material);
    const T2 = 2 * cut.half[cut.thru];
    const r = local[cut.run];
    const h = cut.half[cut.run];
    const faceBit = localDir[cut.thru] > 0 ? 1 : 2;
    for (let i = 0; i < cut.depth.length; i++) {
      const ci = -h + (i + 0.5) * cut.cellLen;
      const d = Math.abs(ci - r);
      const w = d <= MELT.spot ? 1 : d <= MELT.spot + cut.cellLen ? 0.5 : 0;
      if (w <= 0) continue;
      cut.depth[i] = Math.min(T2, cut.depth[i] + rate * t.dt * w);
      cut.heatAt[i] = t.now;
      cut.faces[i] |= faceBit;
    }
    cut.progress = cutProgress(cut.depth, T2);
    cut.touchedAt = t.now;
    this.version++;

    const steel = cut.material === StructuralMaterialId.Steel;
    return { cut, deepened: true, debris: this.sparks(t, steel ? 11 : 7, steel ? 4 : 3) };
  }

  /** The two halves the member becomes, as Static spawns at its pose (mass shared by length). */
  halfSpawns(cut: MeltCut, flags: number, mass: number, heat = 0): [BodySpawn, BodySpawn] {
    const parts = splitHalves(cut.half, cut.axis, cut.c);
    const full = 2 * cut.half[cut.axis];
    const clear = BodyFlag.Static | BodyFlag.Sleeping | BodyFlag.WakePending | BodyFlag.Parked | BodyFlag.FracturedChunk | BODY_HEAT_MASK;
    const base = packBodyHeat(((flags & ~clear) | BodyFlag.Static) >>> 0, heat);
    return parts.map((p) => ({
      pos: add(cut.pos, rotate(cut.quat, p.center)),
      quat: [cut.quat[0], cut.quat[1], cut.quat[2], cut.quat[3]] as Quat,
      vel: [0, 0, 0] as Vec3,
      angVel: [0, 0, 0] as Vec3,
      halfExtents: p.half,
      mass: Math.max(1e-3, mass * ((2 * p.half[cut.axis]) / full)),
      shapeId: 0,
      friction: 0.72,
      restitution: 0.05,
      flags: base,
    })) as [BodySpawn, BodySpawn];
  }

  /**
   * The halves are in the solver as `bodies` (from `halfSpawns`): the cut is split, and the side that
   * will lose its support sags from now on. A member standing upright leans its upper half into the
   * trench, about the uncut far side, and settles; one lying across droops at the cut, each half
   * about its own far end.
   */
  bindHalves(cut: MeltCut, bodies: [number, number], spawns: [BodySpawn, BodySpawn], hold: MeltCut['hold'], heat = 0): void {
    const parts = splitHalves(cut.half, cut.axis, cut.c);
    const Aw = rotate(cut.quat, unit(cut.axis));
    const upright = Math.abs(Aw[2]) > 0.7;
    const entry = this.entrySign(cut);
    cut.halves = parts.map((p, k) => {
      const side = (k === 0 ? -1 : 1) as -1 | 1;
      let sag: CutHalf['sag'] = null;
      if (upright) {
        // The upper half: about the uncut far side of the section.
        if (Math.sign(Aw[2]) === side) {
          const pivot = add(unit(cut.axis, cut.c), unit(cut.thru, -entry * cut.half[cut.thru]));
          let omega = rotate(cut.quat, unit(cut.run));
          // (the trench's own corner, on the plane at the struck face, moves toward the other half)
          const corner = add(unit(cut.axis, cut.c), unit(cut.thru, entry * cut.half[cut.thru]));
          const d = cross(omega, rotate(cut.quat, sub(corner, pivot)));
          if (dot(d, scale(Aw, side)) > 0) omega = scale(omega, -1);
          sag = { pivot, omega, drop: scale(Aw, -side * (MELT.sagDrop / MELT.sagAngle)) };
        }
      } else {
        const pivot = unit(cut.axis, side * cut.half[cut.axis]);
        let omega = norm(cross(Aw, [0, 0, 1]), [1, 0, 0]);
        const d = cross(omega, rotate(cut.quat, sub(unit(cut.axis, cut.c), pivot)));
        if (d[2] > 0) omega = scale(omega, -1);
        sag = { pivot, omega, drop: [0, 0, 0] };
      }
      return { body: bodies[k], side, center: p.center, half: p.half, spawn: spawns[k], released: false, sag, heat: cut.material === StructuralMaterialId.Steel ? heat : 0 };
    });
    cut.hold = hold;
    cut.stage = 'split';
    cut.sagged = 0;
    this.version++;
  }

  /** Whether each half has been let go yet (the attachments decide): true once both have. */
  syncReleased(cut: MeltCut): boolean {
    const hold = cut.hold;
    if (!hold) return false;
    cut.halves.forEach((h, k) => {
      if (hold.halves[k]?.released) h.released = true;
    });
    return cut.halves.every((h) => h.released);
  }

  /** Where the standing halves of a split cut are posed now its progress has moved on (empty: unchanged). */
  sagPoses(cut: MeltCut): PoseUpdate[] {
    if (cut.stage !== 'split') return [];
    this.syncReleased(cut);
    const angle = MELT.sagAngle * smoothstep(MELT.split, MELT.through, cut.progress);
    if (Math.abs(angle - cut.sagged) < 1e-4) return [];
    cut.sagged = angle;
    const out: PoseUpdate[] = [];
    for (const h of cut.halves) {
      if (h.released || !h.sag) continue;
      const pose = this.sagPose(cut, h, angle);
      h.spawn.pos = pose.pos;
      h.spawn.quat = pose.quat;
      out.push({ index: h.body, ...pose });
    }
    if (out.length > 0) this.version++;
    return out;
  }

  /**
   * Melted through: the halves part. Each standing half gives up `MELT.kerf / 2` at its cut face (a
   * gap opens), and from now on is held only by what it touches. Returns the new poses and sizes of
   * the standing halves; the world writes them before it lets anything go.
   */
  part(cut: MeltCut, now: number): (PoseUpdate & { halfExtents: Vec3 })[] {
    const out: (PoseUpdate & { halfExtents: Vec3 })[] = [];
    if (cut.stage !== 'split') return out;
    this.syncReleased(cut);
    const k = MELT.kerf / 4;
    for (const h of cut.halves) {
      if (h.released) continue;
      h.half = [h.half[0], h.half[1], h.half[2]];
      h.half[cut.axis] = Math.max(0.02, h.half[cut.axis] - k);
      h.center = add(h.center, unit(cut.axis, h.side * k));
      const q = h.spawn.quat ?? cut.quat;
      h.spawn.pos = add(h.spawn.pos, rotate(q, unit(cut.axis, h.side * k)));
      h.spawn.halfExtents = h.half;
      out.push({ index: h.body, pos: h.spawn.pos, quat: q, halfExtents: h.half });
    }
    cut.stage = 'parted';
    cut.partedAt = now;
    if (cut.hold) {
      // From now on each half is held only by what it touches, and drops turning on as it sagged.
      cut.hold.joined = false;
      cut.halves.forEach((h, k) => {
        const m = this.releaseMotion(cut, h);
        const hh = cut.hold!.halves[k];
        if (hh) {
          hh.vel = m.vel;
          hh.angVel = m.angVel;
        }
      });
    }
    this.version++;
    return out;
  }

  /** The velocity a half comes away with: it drops, turning on as it sagged (never thrown). */
  releaseMotion(cut: MeltCut, h: CutHalf): { vel: Vec3; angVel: Vec3 } {
    const w = h.sag ? scale(h.sag.omega, cut.sagged > 0 ? 0.7 : 0.25) : ([0, 0, 0] as Vec3);
    return { vel: [0, 0, -0.3], angVel: w };
  }

  /** A molten burst at the parting: slag and sparks from the cut faces, falling. */
  partingDebris(cut: MeltCut): MicroDebrisSpawn[] {
    const out: MicroDebrisSpawn[] = [];
    const steel = cut.material === StructuralMaterialId.Steel;
    const n = steel ? 26 : 16;
    for (let i = 0; i < n; i++) {
      const lr = (this.rng() * 2 - 1) * cut.half[cut.run];
      const lt = (this.rng() * 2 - 1) * cut.half[cut.thru];
      const p = add(cut.pos, rotate(cut.quat, add(add(unit(cut.axis, cut.c), unit(cut.run, lr)), unit(cut.thru, lt))));
      const slag = i % 2 === 0;
      out.push({
        pos: p,
        vel: [(this.rng() - 0.5) * (slag ? 1.6 : 6), (this.rng() - 0.5) * (slag ? 1.6 : 6), slag ? -0.4 - this.rng() * 0.8 : 1 + this.rng() * 4],
        size: slag ? 0.06 + this.rng() * 0.07 : 0.035 + this.rng() * 0.045,
        kind: slag ? DebrisKind.MoltenSlag : DebrisKind.Spark,
        color: slag ? [1.0, 0.4 + this.rng() * 0.2, 0.06] : [1.0, 0.75 + this.rng() * 0.2, 0.3],
        life: slag ? 2.6 + this.rng() * 2.2 : 0.5 + this.rng() * 0.6,
        heat: 1,
        angSpeed: 4 + this.rng() * 8,
      });
    }
    return out;
  }

  /** Cool the cut steel halves (`dt` s): heat writes for the solver's glow. */
  coolHalves(dt: number): { index: number; heat: number }[] {
    const out: { index: number; heat: number }[] = [];
    for (const c of this.cuts) {
      for (const h of c.halves) {
        if (h.heat <= 0) continue;
        h.heat = Math.max(0, h.heat - dt * MELT.steelCool);
        out.push({ index: h.body, heat: h.heat });
      }
    }
    return out;
  }

  /** Every trench groove and cut cap there is, fixed to its body. Rebuilt only when something changed. */
  marks(): MeltMark[] {
    if (this.markVersion === this.version) return this.markCache;
    const out: MeltMark[] = [];
    for (const cut of this.cuts) this.cutMarks(cut, out);
    this.markCache = out;
    this.markVersion = this.version;
    return out;
  }

  /** Forget every cut (the world was reset). */
  reset(): void {
    this.cuts.length = 0;
    this.rng = createRng(this.seed);
    this.version++;
  }

  // -------------------------------------------------------------------------

  private start(t: MeltTouchInput, local: Vec3, localNormal: Vec3): MeltCut {
    if (this.cuts.length >= MELT.maxCuts) {
      // Forget the oldest cut that has finished (its marks go with it), else the oldest.
      let k = this.cuts.findIndex((c) => c.stage === 'parted');
      if (k < 0) k = 0;
      this.cuts.splice(k, 1);
    }
    const frame = chooseFrame(t.half, localNormal);
    const cut: MeltCut = {
      building: t.building,
      local: t.local,
      body: t.body,
      material: t.material,
      pos: [t.pos[0], t.pos[1], t.pos[2]],
      quat: [t.quat[0], t.quat[1], t.quat[2], t.quat[3]],
      half: [t.half[0], t.half[1], t.half[2]],
      axis: frame.axis,
      run: frame.run,
      thru: frame.thru,
      c: 0,
      depth: new Float32Array(0),
      heatAt: new Float32Array(0),
      faces: new Uint8Array(0),
      cellLen: MELT.cellLen,
      stage: 'trench',
      progress: 0,
      last: [local[0], local[1], local[2]],
      first: [local[0], local[1], local[2]],
      sweep: [0, 0, 0],
      halves: [],
      hold: null,
      sagged: 0,
      touchedAt: t.now,
      partedAt: -1,
    };
    this.reframe(cut, frame, local[frame.axis]);
    this.cuts.push(cut);
    return cut;
  }

  private reframe(cut: MeltCut, frame: { axis: Axis; run: Axis; thru: Axis }, c: number): void {
    cut.axis = frame.axis;
    cut.run = frame.run;
    cut.thru = frame.thru;
    cut.c = clampPlane(c, cut.half[cut.axis]);
    const span = 2 * cut.half[cut.run];
    const n = Math.max(2, Math.min(MELT.maxCells, Math.ceil(span / MELT.cellLen)));
    cut.cellLen = span / n;
    cut.depth = new Float32Array(n);
    cut.heatAt = new Float32Array(n).fill(-1e9);
    cut.faces = new Uint8Array(n);
    cut.progress = 0;
    this.version++;
  }

  /** The face the cut was mostly entered from: +1 the + face along `thru`, -1 the - face. */
  private entrySign(cut: MeltCut): 1 | -1 {
    let plus = 0;
    let minus = 0;
    for (let i = 0; i < cut.faces.length; i++) {
      if (cut.faces[i] & 2) plus++;
      if (cut.faces[i] & 1) minus++;
    }
    return plus >= minus ? 1 : -1;
  }

  private sagPose(cut: MeltCut, h: CutHalf, angle: number): { pos: Vec3; quat: Quat } {
    const sag = h.sag!;
    const R = quatAxisAngle(sag.omega, angle);
    const center = add(cut.pos, rotate(cut.quat, h.center));
    const pivot = add(cut.pos, rotate(cut.quat, sag.pivot));
    const pos = add(add(pivot, rotate(R, sub(center, pivot))), scale(sag.drop, angle));
    return { pos, quat: quatMul(R, cut.quat) };
  }

  private sparks(t: MeltTouchInput, sparkCount: number, slagCount: number): MicroDebrisSpawn[] {
    const out: MicroDebrisSpawn[] = [];
    const n = t.normal;
    const at = add(t.hit, scale(n, 0.05));
    for (let i = 0; i < sparkCount; i++) {
      const speed = 4 + this.rng() * 9;
      const d = norm([n[0] * 0.7 + (this.rng() * 2 - 1) * 0.8, n[1] * 0.7 + (this.rng() * 2 - 1) * 0.8, n[2] * 0.6 + (this.rng() * 2 - 1) * 0.6 + 0.35]);
      out.push({
        pos: at,
        vel: scale(d, speed),
        size: 0.03 + this.rng() * 0.05,
        kind: DebrisKind.Spark,
        color: [1.0, 0.7 + this.rng() * 0.25, 0.25 + this.rng() * 0.3],
        life: 0.4 + this.rng() * 0.6,
        heat: 1,
        angSpeed: 10 + this.rng() * 14,
      });
    }
    // Slag drips out of the trench and runs down: a little way off the face, then falls.
    for (let i = 0; i < slagCount; i++) {
      const out1 = 0.3 + this.rng() * 0.9;
      out.push({
        pos: add(at, [(this.rng() - 0.5) * 0.12, (this.rng() - 0.5) * 0.12, -0.04]),
        vel: [n[0] * out1 + (this.rng() - 0.5) * 0.5, n[1] * out1 + (this.rng() - 0.5) * 0.5, Math.min(0.6, n[2] * out1) - this.rng() * 0.5],
        size: 0.05 + this.rng() * 0.07,
        kind: DebrisKind.MoltenSlag,
        color: [1.0, 0.38 + this.rng() * 0.18, 0.05 + this.rng() * 0.06],
        life: 2.4 + this.rng() * 2.0,
        heat: 1,
        angSpeed: 3 + this.rng() * 6,
      });
    }
    return out;
  }

  private cutMarks(cut: MeltCut, out: MeltMark[]): void {
    const T = 2 * cut.half[cut.thru];
    const hr = cut.half[cut.run];
    const ht = cut.half[cut.thru];
    const split = cut.stage !== 'trench' && cut.halves.length === 2;
    // Each mark is made in the member's frame and handed to the body (or bodies) that carry it now.
    const emit = (center: Vec3, u: Vec3, v: Vec3, outward: Vec3, depth: number, heatAt: number, kind: 0 | 1, onlySide?: -1 | 1) => {
      // (u x v is the drawn face's outward normal)
      if (dot(cross(u, v), outward) < 0) u = scale(u, -1);
      if (!split) {
        out.push({ body: cut.body, kind, side: 0, center, u, v, depth, heatAt });
        return;
      }
      for (const h of cut.halves) {
        if (onlySide !== undefined && h.side !== onlySide) continue;
        // (once parted, a half's side of the groove follows its cut face back across the kerf)
        const c = kind === 0 ? add(center, unit(cut.axis, -h.side * kerf)) : center;
        out.push({ body: h.body, kind, side: kind === 0 ? h.side : 0, center: sub(c, h.center), u, v, depth, heatAt });
      }
    };
    const kerf = cut.stage === 'parted' ? MELT.kerf / 2 : 0;
    for (let i = 0; i < cut.depth.length; i++) {
      const d = cut.depth[i];
      if (d <= 0) continue;
      const d01 = Math.min(1, d / T);
      const through = d >= T - 1e-4;
      const r = -hr + (i + 0.5) * cut.cellLen;
      const vHalf = MELT.grooveHalf + (MELT.grooveHalfDeep - MELT.grooveHalf) * d01;
      const u = unit(cut.run, cut.cellLen * 0.5 * 1.35);
      const v = unit(cut.axis, vHalf);
      for (const fs of [-1, 1] as const) {
        const bit = fs < 0 ? 1 : 2;
        if (!(cut.faces[i] & bit) && !through) continue;
        const center = add(add(unit(cut.axis, cut.c), unit(cut.run, r)), unit(cut.thru, fs * ht));
        emit(center, u, v, unit(cut.thru, fs), d01, cut.heatAt[i], 0);
      }
      // The groove seen from the end of the section: as deep as it has melted.
      if (i === 0 || i === cut.depth.length - 1) {
        const es = i === 0 ? -1 : 1;
        const fs = cut.faces[i] & 2 ? 1 : -1;
        const along = through ? 0 : fs * (ht - d / 2);
        const len = through ? ht : d / 2 + 0.03;
        const center = add(add(unit(cut.axis, cut.c), unit(cut.run, es * hr)), unit(cut.thru, along));
        emit(center, unit(cut.thru, len), v, unit(cut.run, es), d01, cut.heatAt[i], 0);
      }
    }
    if (split) {
      let heatAt = cut.partedAt;
      if (cut.stage === 'split') {
        heatAt = -1e9;
        for (let i = 0; i < cut.heatAt.length; i++) heatAt = Math.max(heatAt, cut.heatAt[i]);
      }
      const steel = cut.material === StructuralMaterialId.Steel ? 1 : 0;
      for (const h of cut.halves) {
        // The cap over each half's cut face, a few millimetres proud of it.
        const face = cut.c - h.side * kerf;
        const center = unit(cut.axis, face - h.side * 0.004);
        emit(center, unit(cut.run, hr + 0.06), unit(cut.thru, ht + 0.02), unit(cut.axis, -h.side), steel, heatAt, 1, h.side);
      }
    }
  }
}
