// A falling part of a building as one rigid body, moved on the CPU. No GPU, no solver.
//
// When a storey fails, or a big part is cut off, what is above goes down as one block. It is a
// single rigid body (position, turn, velocity, spin) under gravity, and what it comes down on
// pushes back like a column being crushed: up to a plateau force and no more, so the block is
// slowed but not stopped unless the plateau can carry it.
//
// - Crush-down. The storeys under the block, top one first, each resist with their plateau as
//   the block's underside goes through them. Entering a storey costs the block momentum (part of
//   that storey's mass joins it). If the plateau outweighs the block, the block stops: a light
//   top section pancakes a floor or two and stays there; a heavy one runs to the ground.
// - Crush-up. At the ground the block's own storeys are crushed from the bottom, each resisting
//   with its own plateau. The caller releases the pieces that reach the ground (`releaseZ`).
// - Hinge. If the storey failed on one side only, the carriers left hold the block as a hinge
//   (stiff springs) while it turns, until its low edge comes down on the floor below or it has
//   leaned too far; then they give.
//
// The resistance is felt at nine points of the block's underside, so a block that comes down
// tilted is pushed back level, and one whose low edge strikes first keeps turning.
//
// The crush-down then crush-up order and the momentum lost to each storey follow Bazant and
// Verdure's one-dimensional model of progressive collapse (2007); the numbers are tuned for the
// look (a 20-storey block down in five to six seconds), not taken from it.

import { cross, qconj, qnormalize, qrot } from './math.ts';
import { G, type Quat, type Vec3 } from './types.ts';

export const COLLAPSE = {
  /** A storey being crushed resists with this share of what its carriers held when sound. */
  plateau: 0.24,
  /**
   * The share of a crushed storey's mass that rides down with the block (the rest is thrown out
   * sideways). At a half, the top two storeys of a 20-storey tower, cut loose, took the whole
   * tower down; at a quarter they stop after three floors, and anything from a quarter of a
   * building up still runs to the ground.
   */
  retained: 0.25,
  /** Rubble left lying on the floor of the storey that failed (m): the first drop is that much short of a storey. */
  bed: 0.4,
  /** How much the heap on the ground grows per storey crushed onto it (m). */
  pile: 0.3,
  /** Pieces are released this far above the heap (m). */
  lead: 0.9,
  /** The hinge gives once the block has leaned this far (rad), or its low edge has been down this long (s). */
  hingeTilt: 0.1,
  hingeHold: 0.2,
  /** A block leaning more than this comes apart all at once (rad). */
  maxTilt: 0.8,
  /** How fast a block being crushed loses its spin (1/s): crushing takes the turning out of it. */
  spinLoss: 2.5,
  /** A block slower than this (m/s, rad/s) for `restTime` seconds while something holds it has stopped. */
  restSpeed: 0.12,
  restSpin: 0.04,
  restTime: 0.4,
  substeps: 4,
};
export type CollapseRules = typeof COLLAPSE;

/** A storey as the block meets it: what it resists with while being crushed (kN), its mass (t) and height (m). */
export interface StoreyBand {
  plateau: number;
  mass: number;
  height: number;
}

export interface BlockSpec {
  /** Tonnes. */
  mass: number;
  /** Centre of mass and bounds of its pieces, as built. */
  com: Vec3;
  lo: Vec3;
  hi: Vec3;
  /** The height of what it first comes down onto (the floor of the failed storey with its rubble, or the ground). */
  floor: number;
  /** The storeys under it that it has to crush to reach the ground, top one first. */
  lower: StoreyBand[];
  /** Its own storeys, bottom one first: they crush against the ground. */
  own: StoreyBand[];
  /** The tops of the carriers it turns on as a hinge until they give. Empty: it drops. */
  hinge: Vec3[];
}

export type BlockEvent =
  /** Its underside has reached lower storey `index` (0: the top one): that storey is crushed now. */
  | { type: 'crush'; index: number }
  /** First touch of what is under it, at `speed` m/s downward. */
  | { type: 'landed'; speed: number }
  /** The hinge carriers gave. */
  | { type: 'hingeBroke' }
  /** It has reached the ground: from now its own pieces are released as they pass `releaseZ`. */
  | { type: 'ground' }
  /** It came to rest on what is under it. */
  | { type: 'arrested' }
  /** It leaned too far: it comes apart all at once. */
  | { type: 'dissolve' }
  /** All of it has been crushed. */
  | { type: 'done' };

export class FallingBlock {
  readonly spec: BlockSpec;
  readonly rules: CollapseRules;
  /** Centre of mass, velocity, turn and spin, world. */
  pos: Vec3;
  vel: Vec3 = [0, 0, 0];
  rot: Quat = [0, 0, 0, 1];
  spin: Vec3 = [0, 0, 0];
  /** Tonnes still in the block, and tonnes of crushed storeys riding down under it. */
  mass: number;
  accreted = 0;
  time = 0;
  /** 'hinged': turning on its hinge. 'falling': nothing under it. 'crushing': going through what is under it. 'over': finished. */
  phase: 'hinged' | 'falling' | 'crushing' | 'over' = 'falling';
  /** Lower storeys entered so far. */
  entered = 0;
  private readonly samples: Vec3[];
  private readonly slip: Float64Array;
  private readonly hingeLocal: Vec3[];
  private readonly inertia: Vec3;
  private readonly lowerDepth: number;
  private readonly ownDepth: number;
  private landed = false;
  private grounded = false;
  private toeDownFor = 0;
  private restFor = 0;
  private touching = false;

  constructor(spec: BlockSpec, rules: CollapseRules = COLLAPSE) {
    this.spec = spec;
    this.rules = rules;
    this.pos = [...spec.com];
    this.mass = spec.mass;
    const { lo, hi, com } = spec;
    this.samples = [];
    for (const fx of [0.08, 0.5, 0.92]) for (const fy of [0.08, 0.5, 0.92]) this.samples.push([lo[0] + (hi[0] - lo[0]) * fx - com[0], lo[1] + (hi[1] - lo[1]) * fy - com[1], lo[2] - com[2]]);
    this.slip = new Float64Array(this.samples.length);
    this.hingeLocal = spec.hinge.map((p) => [p[0] - com[0], p[1] - com[1], p[2] - com[2]]);
    const d = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    this.inertia = [(d[1] ** 2 + d[2] ** 2) / 12, (d[0] ** 2 + d[2] ** 2) / 12, (d[0] ** 2 + d[1] ** 2) / 12];
    this.lowerDepth = spec.lower.reduce((a, s) => a + s.height, 0);
    this.ownDepth = spec.own.reduce((a, s) => a + s.height, 0);
    if (spec.hinge.length) this.phase = 'hinged';
  }

  /** How far it leans from upright (rad). */
  get tilt(): number {
    return Math.acos(Math.max(-1, Math.min(1, qrot(this.rot, [0, 0, 1])[2])));
  }

  /** Where a point that was at `home` when the block was made is now. */
  place(home: ArrayLike<number>): Vec3 {
    const c = this.spec.com;
    const r = qrot(this.rot, [home[0] - c[0], home[1] - c[1], home[2] - c[2]]);
    return [this.pos[0] + r[0], this.pos[1] + r[1], this.pos[2] + r[2]];
  }

  /** Where the point now at `at` was when the block was made: the other way round from `place`. */
  home(at: ArrayLike<number>): Vec3 {
    const c = this.spec.com;
    const r = qrot(qconj(this.rot), [at[0] - this.pos[0], at[1] - this.pos[1], at[2] - this.pos[2]]);
    return [c[0] + r[0], c[1] + r[1], c[2] + r[2]];
  }

  /** The velocity of the block's material at world point `at`. */
  velocityAt(at: ArrayLike<number>): Vec3 {
    const w = cross(this.spin, [at[0] - this.pos[0], at[1] - this.pos[1], at[2] - this.pos[2]]);
    return [this.vel[0] + w[0], this.vel[1] + w[1], this.vel[2] + w[2]];
  }

  /** Mean plastic slip of the underside: how far the crush front has gone (m). */
  private get depth(): number {
    let s = 0;
    for (const v of this.slip) s += v;
    return s / this.slip.length;
  }

  /** The plateau (kN) of whatever is being crushed at this depth. */
  private plateauAt(depth: number): number {
    const { lower, own } = this.spec;
    let d = depth;
    for (const s of lower) {
      if (d < s.height) return s.plateau;
      d -= s.height;
    }
    for (const s of own) {
      if (d < s.height) return s.plateau;
      d -= s.height;
    }
    return own.length ? own[own.length - 1].plateau : 0;
  }

  /** Height below which the block's pieces have reached the heap and are let go (-Infinity until it is at the ground). */
  get releaseZ(): number {
    if (!this.grounded) return -Infinity;
    const eaten = Math.max(0, this.depth - this.lowerDepth);
    const storeys = this.spec.own.length ? (eaten / this.ownDepth) * this.spec.own.length : 0;
    return this.spec.floor - this.lowerDepth + this.rules.pile * storeys + this.rules.lead;
  }

  /** Pieces weighing `tonnes` have left the block. */
  shed(tonnes: number): void {
    this.mass = Math.max(this.spec.mass * 0.02, this.mass - tonnes);
  }

  /** After it is over: carry on as it was going for `dt` seconds, under gravity alone (its last pieces are still leaving it). */
  coast(dt: number): void {
    if (Math.hypot(this.vel[0], this.vel[1], this.vel[2]) < 0.5) return;
    this.vel[2] -= G * dt;
    this.pos = [this.pos[0] + this.vel[0] * dt, this.pos[1] + this.vel[1] * dt, this.pos[2] + this.vel[2] * dt];
  }

  /** Advance `dt` seconds. Returns what happened. */
  step(dt: number): BlockEvent[] {
    const events: BlockEvent[] = [];
    if (this.phase === 'over') return events;
    const n = this.rules.substeps;
    for (let k = 0; k < n && (this.phase as string) !== 'over'; k++) this.substep(dt / n, events);
    this.time += dt;
    return events;
  }

  private substep(dt: number, events: BlockEvent[]): void {
    const { rules, spec, samples, slip } = this;
    const moving = this.mass + this.accreted;
    const weight = moving * G;
    const F: Vec3 = [0, 0, -weight];
    const T: Vec3 = [0, 0, 0];
    const push = (r: Vec3, f: Vec3) => {
      F[0] += f[0]; F[1] += f[1]; F[2] += f[2];
      const t = cross(r, f);
      T[0] += t[0]; T[1] += t[1]; T[2] += t[2];
    };

    // --- the hinge: stiff springs between the block and the tops of the carriers it turns on
    if (this.phase === 'hinged') {
      const k = (moving * 50 * 50) / this.hingeLocal.length;
      const c = (2 * 0.6 * moving * 50) / this.hingeLocal.length;
      this.hingeLocal.forEach((l, i) => {
        const r = qrot(this.rot, l);
        const v = this.velocityAt([this.pos[0] + r[0], this.pos[1] + r[1], this.pos[2] + r[2]]);
        const a = spec.hinge[i];
        push(r, [-k * (this.pos[0] + r[0] - a[0]) - c * v[0], -k * (this.pos[1] + r[1] - a[1]) - c * v[1], -k * (this.pos[2] + r[2] - a[2]) - c * v[2]]);
      });
    }

    // --- what is under it: each point of the underside is pushed back, up to its share of the plateau
    const depth = this.depth;
    const cap = this.plateauAt(depth) / samples.length;
    const k = (moving * 40 * 40) / samples.length;
    const c = (2 * 0.7 * moving * 40) / samples.length;
    let touching = 0;
    let held = 0;
    for (let j = 0; j < samples.length; j++) {
      const r = qrot(this.rot, samples[j]);
      const z = this.pos[2] + r[2];
      const pen = spec.floor - slip[j] - z;
      if (pen <= 0) continue;
      touching++;
      const v = this.velocityAt([this.pos[0] + r[0], this.pos[1] + r[1], z]);
      let f = k * pen - c * v[2];
      if (k * pen > cap) slip[j] += pen - cap / k; // it gives: the surface goes down with the block
      f = Math.max(0, Math.min(cap, f));
      held += f;
      // rubbing: sideways motion over what it is crushing is resisted
      const vh = Math.hypot(v[0], v[1]);
      const rub = vh > 1e-3 ? Math.min(0.5 * f, (c * vh) / 2) / vh : 0;
      push(r, [-v[0] * rub, -v[1] * rub, f]);
    }
    this.touching = touching > 0;
    if (touching && !this.landed) {
      this.landed = true;
      events.push({ type: 'landed', speed: -this.vel[2] });
    }

    // --- storeys entered (by the deepest point of the underside): each costs momentum, and is crushed by the caller now
    if (this.landed) {
      let top = 0;
      let deepest = 0;
      for (const v of slip) deepest = Math.max(deepest, v);
      for (let i = 0; i < spec.lower.length; i++) {
        if (i >= this.entered && deepest >= top - 1e-9) {
          const s = spec.lower[i];
          const add = rules.retained * s.mass;
          const keep = moving / (moving + add);
          this.vel = [this.vel[0] * keep, this.vel[1] * keep, this.vel[2] * keep];
          this.accreted += add;
          this.entered = i + 1;
          events.push({ type: 'crush', index: i });
        }
        top += spec.lower[i].height;
      }
      if (!this.grounded && depth >= this.lowerDepth - 1e-9) {
        // at the ground: what rode down under it is the heap now
        this.grounded = true;
        this.accreted = 0;
        events.push({ type: 'ground' });
      }
      if (depth >= this.lowerDepth + this.ownDepth - 0.05) {
        this.phase = 'over';
        events.push({ type: 'done' });
        return;
      }
    }

    // --- integrate
    const m = this.mass + this.accreted;
    this.vel = [this.vel[0] + (F[0] / m) * dt, this.vel[1] + (F[1] / m) * dt, this.vel[2] + (F[2] / m) * dt];
    const inv: Quat = [-this.rot[0], -this.rot[1], -this.rot[2], this.rot[3]];
    const tb = qrot(inv, T);
    const I = this.inertia;
    const ab = qrot(this.rot, [tb[0] / (I[0] * this.mass), tb[1] / (I[1] * this.mass), tb[2] / (I[2] * this.mass)]);
    const damp = Math.exp(-(this.touching && this.phase !== 'hinged' ? rules.spinLoss : 0.15) * dt);
    this.spin = [(this.spin[0] + ab[0] * dt) * damp, (this.spin[1] + ab[1] * dt) * damp, (this.spin[2] + ab[2] * dt) * damp];
    this.pos = [this.pos[0] + this.vel[0] * dt, this.pos[1] + this.vel[1] * dt, this.pos[2] + this.vel[2] * dt];
    const w = this.spin;
    const q = this.rot;
    this.rot = qnormalize([
      q[0] + 0.5 * dt * (w[0] * q[3] + w[1] * q[2] - w[2] * q[1]),
      q[1] + 0.5 * dt * (w[1] * q[3] + w[2] * q[0] - w[0] * q[2]),
      q[2] + 0.5 * dt * (w[2] * q[3] + w[0] * q[1] - w[1] * q[0]),
      q[3] - 0.5 * dt * (w[0] * q[0] + w[1] * q[1] + w[2] * q[2]),
    ]);

    // --- what state is it in now
    const tilt = this.tilt;
    if (this.phase === 'hinged') {
      this.toeDownFor = this.touching ? this.toeDownFor + dt : 0;
      if (tilt > rules.hingeTilt || this.toeDownFor > rules.hingeHold || this.time > 6) {
        this.phase = this.touching ? 'crushing' : 'falling';
        events.push({ type: 'hingeBroke' });
      }
      return;
    }
    this.phase = this.touching ? 'crushing' : 'falling';
    if (tilt > rules.maxTilt) {
      this.phase = 'over';
      events.push({ type: 'dissolve' });
      return;
    }
    const still = this.touching && Math.hypot(this.vel[0], this.vel[1], this.vel[2]) < rules.restSpeed && Math.hypot(w[0], w[1], w[2]) < rules.restSpin && held > 0.5 * weight;
    this.restFor = still ? this.restFor + dt : 0;
    if (this.restFor > rules.restTime) {
      this.phase = 'over';
      events.push({ type: 'arrested' });
    }
  }
}
