// The district's pieces in the GPU solver (three-avbd, MIT, Steven Bobyn).
//
// Standing costs nothing: every piece is a fixed body, the solver never pairs two fixed bodies,
// and it is not stepped at all while nothing is loose. A piece is in one of five states:
//
//   Fixed    where it was built, part of a standing building (or a thing in the street)
//   Loose    a moving body the solver steps
//   Frozen   rubble that came to rest: a fixed body where it lies
//   Carried  riding on a falling block (collapse.ts): drawn on the block, its own body parked out of play
//   Gone     turned to dust and drawn-only fragments: its body parked out of play
//
// Fixed until released, rubble frozen where it rests, and parked bodies are Voxel City's design
// (sbobyn/three-voxel-destruction, MIT, src/physics.ts), written here for boxes and hulls of any size.
//
// A piece that breaks stops being a box: it becomes an irregular chunk (chunks.ts) and, where
// the device allows, collides as that chunk's convex hull.

import { B_ANGVEL, B_POS, B_ROT, B_VEL, BODY_FLOATS, convexHull, type GpuCounters3D, GpuSolver3D, gpuParams3D, hull, type HullShape, REF_UP, Rigid, Solver } from 'three-avbd/advanced';
import { chunkPoints, makeChunkTable } from './chunks.ts';
import { qconj, qmul, qrot } from './math.ts';
import { G, Kind, type Piece } from './types.ts';

export const State = { Fixed: 0, Loose: 1, Frozen: 2, Carried: 3, Gone: 4 } as const;
export type State = (typeof State)[keyof typeof State];

const FRICTION = 0.75;
/** Chunk variants a piece may take (of chunks.ts's 64): fewer, so more chunks share a hull. */
const HULL_VARIANTS = 16;
const NEW_HULLS_PER_STEP = 32;
/** A parking spot for piece k, out of play: far below, a few metres apart so no broadphase cell crowds. */
const parked = (k: number): [number, number, number] => [-40000 + (k % 500) * 6, -40000 + Math.floor(k / 500) * 6, -5000];

export interface Motion {
  v: ArrayLike<number>;
  w: ArrayLike<number>;
}

export interface Readback {
  /** Loose pieces that lost a lot of speed since the last read: they hit something. */
  impacts: { piece: number; lost: number }[];
  /** Loose pieces lying still, with how long (s). */
  resting: { piece: number; seconds: number }[];
}

export class Bodies {
  readonly n: number;
  readonly solver: GpuSolver3D;
  /** Whether broken pieces collide as hulls (else as a smaller box). */
  readonly hulls: boolean;
  /** GPU body index of each piece, and of the ground. */
  readonly body: Int32Array;
  readonly ground: number;
  readonly state: Uint8Array;
  /** Where the CPU last knew each piece's body to be (as built, as released, or as last read back). */
  readonly pos: Float32Array;
  readonly rot: Float32Array;
  readonly vel: Float32Array;
  /** The piece's box now (it shrinks when it breaks), and whether it has broken. */
  readonly size: Float32Array;
  readonly broken: Uint8Array;
  /**
   * What the renderer needs per body (indexed by GPU body index, four floats each):
   * box: the drawn box's size, and w = 0 whole (a fraction: cracked that much), or 1 + chunk variant once broken;
   * frame: the turn from the box's frame to the body's (a hull's principal frame; identity for a box);
   * link: the box centre in the body's frame, and w = the falling block carrying it (-1: none).
   */
  readonly box: Float32Array;
  readonly frame: Float32Array;
  readonly link: Float32Array;
  readonly chunkTable = makeChunkTable();
  /** Called when box, frame or link changed (the renderer uploads them). */
  onDraw: () => void = () => {};
  readonly loose = new Set<number>();
  counts = { fixed: 0, loose: 0, frozen: 0, carried: 0, gone: 0 };
  peakLoose = 0;
  steps = 0;
  time = 0;
  /** Set when bodies read back at absurd places: the solver has blown up and stepping stops. */
  bad = 0;
  physicsMs: number[] = [];
  stepCpuMs = 0;
  lastCounters: GpuCounters3D | null = null;
  private readonly pieces: Piece[];
  private readonly scratch = new Solver();
  private readonly shapes = new Map<number, HullShape>();
  private readonly hullCache = new Map<string, HullShape | null>();
  /** New hulls that may still be built this step (building one takes the CPU a fraction of a millisecond). */
  private hullBudget = NEW_HULLS_PER_STEP;
  private readonly dirty = new Set<number>();
  private readonly speedWas: Float32Array;
  private readonly stillFor: Float32Array;
  /** The time each piece's `pos` and `vel` are of: when it was let loose, or when the read that last brought them back was asked for. */
  private readonly seen: Float32Array;
  /**
   * A count of writes to the solver, and the count at each piece's last write: a readback that
   * was asked for before a piece was rewritten still holds that piece's old body, and must not be believed.
   */
  private serial = 0;
  private readonly wrote: Uint32Array;
  private reading: Promise<unknown> | null = null;
  private readAt = 0;
  private epoch = 0;

  constructor(device: GPUDevice, bodyBuffer: GPUBuffer, pieces: Piece[], options: { looseCap: number; iterations: number; hulls: boolean }) {
    this.pieces = pieces;
    const n = (this.n = pieces.length);
    const ref = new Solver();
    new Rigid(ref, [4000, 4000, 20], 0, 0.85, [0, 0, -10]);
    for (const p of pieces) new Rigid(ref, p.size, 0, FRICTION, p.pos);
    const cap = options.looseCap;
    this.solver = new GpuSolver3D(device, ref, {
      bodyBuffer,
      bodyCapacity: n + 1,
      hulls: options.hulls ? undefined : false,
      // room for the worst case up front: growing contact storage mid-collapse is a hitch
      capacity: { contacts: Math.max(131072, cap * 64), pairs: Math.max(131072, cap * 40), manifolds: Math.max(65536, cap * 20), colors: 32, joints: 16 },
    });
    this.hulls = options.hulls && this.solver.hulls;
    Object.assign(this.solver.params, gpuParams3D(), { dt: 1 / 60, iterations: options.iterations, gravity: -G, up: REF_UP });
    this.ground = this.solver.gpuIndex(0);
    this.body = new Int32Array(n);
    for (let i = 0; i < n; i++) this.body[i] = this.solver.gpuIndex(i + 1);
    this.state = new Uint8Array(n);
    this.pos = new Float32Array(3 * n);
    this.rot = new Float32Array(4 * n);
    this.vel = new Float32Array(3 * n);
    this.size = new Float32Array(3 * n);
    this.broken = new Uint8Array(n);
    this.speedWas = new Float32Array(n);
    this.stillFor = new Float32Array(n);
    this.seen = new Float32Array(n);
    this.wrote = new Uint32Array(n);
    this.box = new Float32Array(4 * (n + 1));
    this.frame = new Float32Array(4 * (n + 1));
    this.link = new Float32Array(4 * (n + 1));
    for (let i = 0; i < n; i++) this.home(i);
    this.frame[4 * this.ground + 3] = 1;
    this.link[4 * this.ground + 3] = -1;
    this.recount();
  }

  /** Piece `i`'s CPU record and drawing back to as built. */
  private home(i: number): void {
    const p = this.pieces[i];
    const g = this.body[i];
    this.size.set(p.size, 3 * i);
    this.pos.set(p.pos, 3 * i);
    this.rot.set([0, 0, 0, 1], 4 * i);
    this.vel.fill(0, 3 * i, 3 * i + 3);
    this.broken[i] = 0;
    this.state[i] = State.Fixed;
    this.stillFor[i] = 0;
    this.speedWas[i] = 0;
    // (cars are drawn by their own mesh: their box is not)
    this.box.set(p.kind === Kind.Car ? [0, 0, 0, 0] : [p.size[0], p.size[1], p.size[2], 0], 4 * g);
    this.frame.set([0, 0, 0, 1], 4 * g);
    this.link.set([0, 0, 0, -1], 4 * g);
  }

  private order(ids: number[]): number[] {
    return ids.sort((a, b) => this.body[a] - this.body[b]);
  }

  /** A solver body for piece `i` where the CPU has it: a hull if it has one, else its box. `density` 0: fixed. */
  private rigid(i: number, density: number): Rigid {
    const pos = this.pos.subarray(3 * i, 3 * i + 3);
    const rot = this.rot.subarray(4 * i, 4 * i + 4);
    const shape = this.shapes.get(i);
    if (shape) return hull(this.scratch, shape, density, FRICTION, pos, rot);
    const r = new Rigid(this.scratch, this.size.subarray(3 * i, 3 * i + 3), density, FRICTION, pos);
    r.positionAng.set(rot);
    return r;
  }

  private write(ids: number[], bodies: Rigid[]): void {
    if (!ids.length) return;
    this.solver.rewriteBodies(ids.map((i) => this.body[i]), bodies);
    this.scratch.clear();
    this.serial++;
    for (const i of ids) this.wrote[i] = this.serial;
  }

  /** Put piece `i`'s body at this pose on the CPU (it reaches the solver when the piece is next rewritten). */
  place(i: number, pos: ArrayLike<number>, rot: ArrayLike<number>): void {
    this.pos.set(pos, 3 * i);
    this.rot.set(rot, 4 * i);
  }

  /** Pieces become moving bodies where the CPU has them, moving as `motion(i)` says. */
  loosen(ids: number[], motion: (i: number) => Motion): void {
    this.order(ids);
    const bodies = ids.map((i) => {
      const r = this.rigid(i, this.pieces[i].mass / (this.pieces[i].size[0] * this.pieces[i].size[1] * this.pieces[i].size[2]));
      const m = motion(i);
      r.velocityLin.set(m.v);
      r.prevVelocityLin.set(m.v);
      r.velocityAng.set(m.w);
      this.vel.set(m.v, 3 * i);
      this.speedWas[i] = Math.hypot(m.v[0], m.v[1], m.v[2]);
      this.stillFor[i] = 0;
      this.seen[i] = this.time;
      this.state[i] = State.Loose;
      this.loose.add(i);
      this.dirty.add(i);
      this.link[4 * this.body[i] + 3] = -1;
      return r;
    });
    this.write(ids, bodies);
    this.onDraw();
    this.recount();
  }

  /**
   * Piece `i` breaks: from now it is an irregular chunk of `keep` of its box (per axis), drawn so
   * and, with hulls on, colliding so. Only the description changes here: loosen or rewrite it after.
   */
  breakUp(i: number, keep: ArrayLike<number> = [1, 1, 1]): void {
    const g = this.body[i];
    const variant = (i * 7 + 3) % HULL_VARIANTS;
    // (its box as drawn: once broken, `size` is the collider's, in the hull's frame)
    const base = this.broken[i] ? this.box.subarray(4 * g, 4 * g + 3) : this.size.subarray(3 * i, 3 * i + 3);
    const size = [base[0] * keep[0], base[1] * keep[1], base[2] * keep[2]];
    const old = this.shapes.get(i);
    // (a piece broken before: its body sits in its old hull's frame; go back to the box's frame first)
    if (old) {
      const q = this.frame.subarray(4 * g, 4 * g + 4);
      const c = qrot(this.rot.subarray(4 * i, 4 * i + 4), qrot(q, [-this.link[4 * g], -this.link[4 * g + 1], -this.link[4 * g + 2]]));
      this.pos.set([this.pos[3 * i] + c[0], this.pos[3 * i + 1] + c[1], this.pos[3 * i + 2] + c[2]], 3 * i);
      this.rot.set(qmul(this.rot.subarray(4 * i, 4 * i + 4), q), 4 * i);
      this.shapes.delete(i);
    }
    this.broken[i] = 1;
    this.dirty.add(i);
    // (sizes go in steps, so chunks of like pieces share one hull: fewer hulls to build and to hold on the GPU)
    for (let a = 0; a < 3; a++) size[a] = size[a] >= 1 ? Math.round(size[a] / 0.25) * 0.25 : Math.max(0.05, Math.round(size[a] / 0.05) * 0.05);
    this.box.set([size[0], size[1], size[2], 1 + variant], 4 * g);
    this.frame.set([0, 0, 0, 1], 4 * g);
    this.link.set([0, 0, 0], 4 * g);
    const shape = this.hulls ? this.hullFor(size, variant) : null;
    if (shape) {
      // the body is the hull in its principal frame: put it where the chunk is, and remember the way back for drawing
      const rot = this.rot.subarray(4 * i, 4 * i + 4);
      const c = qrot(rot, shape.center);
      this.pos.set([this.pos[3 * i] + c[0], this.pos[3 * i + 1] + c[1], this.pos[3 * i + 2] + c[2]], 3 * i);
      this.rot.set(qmul(rot, shape.rotation), 4 * i);
      this.shapes.set(i, shape);
      this.frame.set(qconj(shape.rotation), 4 * g);
      this.link.set(shape.center, 4 * g);
      this.size.set(shape.size, 3 * i);
    } else {
      // no hulls: it collides as a box a little inside the chunk
      this.size.set([size[0] * 0.84, size[1] * 0.84, size[2] * 0.84], 3 * i);
    }
  }

  /**
   * Standing pieces at the edge of a hole are left damaged where they stand: each an irregular
   * chunk of itself from now on (still fixed, still part of its building), so the hole's edge is ragged.
   */
  scar(ids: number[]): void {
    const list = this.order(ids.filter((i) => this.state[i] === State.Fixed && !this.broken[i] && this.pieces[i].kind !== Kind.Car));
    for (const i of list) this.breakUp(i);
    this.write(list, list.map((i) => this.rigid(i, 0)));
    if (list.length) this.onDraw();
  }

  /**
   * The hull of a chunk of a box of `size`, variant `variant`: built once per size and variant.
   * Null when this step's budget of new hulls is spent (the chunk then collides as a box).
   */
  private hullFor(size: number[], variant: number): HullShape | null {
    const key = `${size[0].toFixed(2)},${size[1].toFixed(2)},${size[2].toFixed(2)},${variant}`;
    const cached = this.hullCache.get(key);
    if (cached !== undefined) return cached;
    if (this.hullBudget <= 0) return null;
    this.hullBudget--;
    const shape = convexHull(chunkPoints(size, variant, this.chunkTable));
    this.hullCache.set(key, shape);
    return shape;
  }

  /**
   * Hull bodies cost the GPU a shader build the first time one exists, and a bigger hull buffer
   * as they multiply. Pay both at load: make a few hundred hulls on parked bodies, let two of
   * them touch for a step, and put everything back.
   */
  async warm(): Promise<void> {
    if (!this.hulls) return;
    const count = Math.min(this.n, 320);
    const ids = this.order(Array.from({ length: count }, (_, i) => i));
    const rigids = ids.map((i, k) => {
      this.hullBudget = 1;
      const shape = this.hullFor([0.5 + (k % 8) * 0.5, 0.5 + (k % 5) * 0.75, 0.2 + (k % 4) * 0.35], k % HULL_VARIANTS);
      // (the first two overlap and one of them moves, so the hull narrowphase runs)
      const at = k < 2 ? [-40000, -40000, -5000 + k * 0.3] : parked(i);
      return shape ? hull(this.scratch, shape, k === 1 ? 2 : 0, FRICTION, at) : new Rigid(this.scratch, [0.1, 0.1, 0.1], 0, FRICTION, at);
    });
    this.write(ids, rigids);
    this.solver.step();
    this.solver.step();
    await this.solver.readCounters();
    this.write(ids, ids.map((i) => this.rigid(i, 0)));
    this.solver.step();
    await this.solver.readCounters();
  }

  /** How much a whole piece is drawn cracked, 0 to 0.99. */
  crack(i: number, amount: number): void {
    const g = this.body[i];
    if (this.broken[i] || this.pieces[i].kind === Kind.Car) return;
    this.box[4 * g + 3] = Math.max(this.box[4 * g + 3], Math.min(0.99, amount));
    this.dirty.add(i);
  }

  /** Loose pieces rewritten where the CPU has them, keeping their motion (after breakUp), or with a new one. */
  rewrite(ids: number[], motion?: (i: number) => Motion): void {
    this.loosen(ids, motion ?? ((i) => ({ v: this.vel.subarray(3 * i, 3 * i + 3), w: [0, 0, 0] })));
  }

  /** Rubble that has come to rest becomes a fixed body where it lies. */
  freeze(ids: number[]): void {
    this.order(ids);
    this.write(ids, ids.map((i) => {
      this.state[i] = State.Frozen;
      this.loose.delete(i);
      this.vel.fill(0, 3 * i, 3 * i + 3);
      return this.rigid(i, 0);
    }));
    this.recount();
  }

  /** Pieces leave play: their bodies parked far away. `to`: Carried (drawn on block `block`) or Gone (not drawn). */
  park(ids: number[], to: State, block = -1): void {
    if (!ids.length) return;
    this.order(ids);
    const at = new Float32Array(3 * ids.length);
    ids.forEach((i, k) => {
      at.set(parked(i), 3 * k);
      this.state[i] = to;
      this.loose.delete(i);
      this.dirty.add(i);
      const g = this.body[i];
      this.link[4 * g + 3] = to === State.Carried ? block : -1;
      if (to === State.Gone) this.box.fill(0, 4 * g, 4 * g + 3);
    });
    this.solver.rewriteFixed(ids.map((i) => this.body[i]), at, [0.1, 0.1, 0.1], FRICTION);
    this.serial++;
    for (const i of ids) this.wrote[i] = this.serial;
    this.onDraw();
    this.recount();
  }

  /** Everything stands again: every piece that changed is a fixed box where it was built. */
  reset(): void {
    const ids = this.order([...this.dirty]);
    this.shapes.clear();
    for (const i of ids) this.home(i);
    this.write(ids, ids.map((i) => this.rigid(i, 0)));
    this.dirty.clear();
    this.loose.clear();
    this.epoch++;
    this.bad = 0;
    this.physicsMs = [];
    this.peakLoose = 0;
    this.onDraw();
    this.recount();
  }

  /** One solver step, if anything is loose (nothing loose: nothing to do, and no cost). */
  step(profile = false): boolean {
    this.time += 1 / 60;
    this.hullBudget = NEW_HULLS_PER_STEP;
    if (this.loose.size === 0 || this.bad) return false;
    if (profile) {
      this.solver.profileNextStep((p) => {
        this.physicsMs.push(p.total);
        if (this.physicsMs.length > 6000) this.physicsMs.shift();
      });
    }
    const t = performance.now();
    this.solver.step();
    this.stepCpuMs = performance.now() - t;
    this.steps++;
    return true;
  }

  get busy(): boolean {
    return this.reading !== null;
  }

  /**
   * Read the loose bodies back: where they are, which hit something, which lie still. Null if a
   * read is already on its way, or the district was reset meanwhile.
   */
  async read(): Promise<Readback | null> {
    if (this.reading) return null;
    const epoch = this.epoch;
    const asked = this.serial;
    const since = this.time - this.readAt;
    const when = this.time;
    this.readAt = this.time;
    const pending = Promise.all([this.solver.readBodies(), this.solver.readCounters()]);
    this.reading = pending;
    let B: Float32Array;
    let counters: GpuCounters3D;
    try {
      [B, counters] = await pending;
    } finally {
      this.reading = null;
    }
    if (epoch !== this.epoch) return null;
    this.solver.adapt(counters);
    this.lastCounters = counters;
    const out: Readback = { impacts: [], resting: [] };
    let bad = 0;
    for (const i of this.loose) {
      // (rewritten since this read was asked for: what came back is its old body)
      if (this.wrote[i] > asked) continue;
      const o = this.body[i] * BODY_FLOATS;
      const x = B[o + B_POS], y = B[o + B_POS + 1], z = B[o + B_POS + 2];
      const vx = B[o + B_VEL], vy = B[o + B_VEL + 1], vz = B[o + B_VEL + 2];
      if (!(Math.abs(x) < 5000 && Math.abs(y) < 5000 && z > -100 && z < 3000 && Math.abs(vx) + Math.abs(vy) + Math.abs(vz) < 3000)) {
        bad++;
        continue;
      }
      this.pos[3 * i] = x; this.pos[3 * i + 1] = y; this.pos[3 * i + 2] = z;
      this.rot[4 * i] = B[o + B_ROT]; this.rot[4 * i + 1] = B[o + B_ROT + 1]; this.rot[4 * i + 2] = B[o + B_ROT + 2]; this.rot[4 * i + 3] = B[o + B_ROT + 3];
      this.vel[3 * i] = vx; this.vel[3 * i + 1] = vy; this.vel[3 * i + 2] = vz;
      this.seen[i] = when;
      const speed = Math.hypot(vx, vy, vz);
      const spin = Math.hypot(B[o + B_ANGVEL], B[o + B_ANGVEL + 1], B[o + B_ANGVEL + 2]);
      const lost = this.speedWas[i] - speed;
      if (lost > 3.5) out.impacts.push({ piece: i, lost });
      this.speedWas[i] = speed;
      this.stillFor[i] = speed < 0.35 && spin < 0.6 ? this.stillFor[i] + since : 0;
      if (this.stillFor[i] > 0.3) out.resting.push({ piece: i, seconds: this.stillFor[i] });
    }
    // (bodies gone to nowhere: the solver has blown up. Stop stepping rather than hang the GPU.)
    if (bad > 20) this.bad = bad;
    return out;
  }

  /**
   * Where loose piece `i` should be now: where the solver last had it, moved on as it was then
   * moving and falling. The solver's answer is a twentieth of a second old or so, and a piece in
   * flight covers a metre in that.
   */
  estimate(i: number): [number, number, number] {
    const t = Math.max(0, Math.min(0.25, this.time - this.seen[i]));
    return [this.pos[3 * i] + this.vel[3 * i] * t, this.pos[3 * i + 1] + this.vel[3 * i + 1] * t, Math.max(0.05, this.pos[3 * i + 2] + this.vel[3 * i + 2] * t - (G * t * t) / 2)];
  }

  /** The world-space box (lo, hi) that holds piece `i` where it lies. */
  bounds(i: number): { lo: [number, number, number]; hi: [number, number, number] } {
    const q = this.rot.subarray(4 * i, 4 * i + 4);
    const s = this.size.subarray(3 * i, 3 * i + 3);
    const ex = qrot(q, [s[0] / 2, 0, 0]), ey = qrot(q, [0, s[1] / 2, 0]), ez = qrot(q, [0, 0, s[2] / 2]);
    const h = [0, 1, 2].map((a) => Math.abs(ex[a]) + Math.abs(ey[a]) + Math.abs(ez[a]));
    const p = this.pos.subarray(3 * i, 3 * i + 3);
    return { lo: [p[0] - h[0], p[1] - h[1], p[2] - h[2]], hi: [p[0] + h[0], p[1] + h[1], p[2] + h[2]] };
  }

  recount(): void {
    const c = { fixed: 0, loose: 0, frozen: 0, carried: 0, gone: 0 };
    for (let i = 0; i < this.n; i++) {
      const s = this.state[i];
      if (s === State.Fixed) c.fixed++;
      else if (s === State.Loose) c.loose++;
      else if (s === State.Frozen) c.frozen++;
      else if (s === State.Carried) c.carried++;
      else c.gone++;
    }
    this.counts = c;
    this.peakLoose = Math.max(this.peakLoose, c.loose);
  }
}
