// The tower in the GPU solver (three-avbd, MIT, Steven Bobyn), and the rules that bring it down.
//
// A mix of the two references, chosen by what the solver can and cannot do at this height:
//
// 1. Standing costs nothing (Voxel City's way, sbobyn/three-voxel-destruction, MIT). Every piece
//    is a fixed body, the solver never pairs two fixed bodies, and it is not stepped at all
//    until something is cut.
//
// 2. What still stands is decided on the CPU by a support rule, not by live joints. A tower
//    held up by live welds was tried first and does not work at 20 storeys: woken from rest
//    with welds that cannot break, the top sagged 0.6 m in 0.4 s and 4.6 m in a second, then
//    rang, and the struts carried 2 to 5 times the weight above them (tools/loads.mjs, at 10
//    iterations; Small Magic settles its cottages for 90 steps at load to avoid this, and
//    notes a 70-course chimney bouncing on its welds). So the ground storey's
//    carriers (columns and strips of core wall) are checked as a rigid block on discrete
//    supports: each carries its share of the weight above, plus its share of the overturning
//    moment when the supports are no longer under the centre of the load. A carrier asked for
//    more than `margin` times the design stress is crushed, the most overloaded line first, a
//    wave every `wave` seconds, so failure walks across the storey.
//
// 3. While some supports remain, everything above rides as ONE rigid body (Voxel City's proxy):
//    a box of the tower's size and mass resting on the remaining columns. The solver tips one
//    box over an edge exactly; it cannot hold 2,800 welded bodies rigid while they do it. The
//    pieces are drawn on the box.
//
// 4. When the last support goes, or the leaning block's toe reaches the ground, the block is
//    dissolved into its pieces, each moving as the block moved, welded to its neighbours. From
//    here the welds decide (Small Magic's way, Patch's destruction block, MIT): each has a
//    strength and breaks when asked for more. The strengths come from the design (a stress
//    over the patch), not from settling the structure at load time.
//
// Two additions for a tower of struts and plates:
//  - Columns and core walls ("struts") collide with the ground only. What they carry, they
//    carry through their welds, so the force a storey can pass upward is capped at its weld
//    strength the moment it is reached, on the GPU, with no readback in the loop. A rigid box
//    standing between two slabs would otherwise prop a storey for ever.
//  - A strut whose weld broke is crushed at the next readback: it becomes a smaller chunk of
//    rubble that collides with everything, and the rest of it goes to dust.

import { B_ANGVEL, B_POS, B_ROT, B_VEL, BODY_FLOATS, GpuSolver3D, gpuParams3D, J_PEN_ANG, J_PEN_LIN, JOINT_FLOATS, REF_UP, Rigid, Solver } from 'three-avbd/advanced';
import { CLEAR, Kind, STOREYS, H } from './tower.js';

export const State = { Fixed: 0, Loose: 1, Frozen: 2, Carried: 3 };
const G = 9.81;
const FRICTION = 0.75;
/** Collision groups: the ground is in all of them. */
const GROUP_PLATE = 2;
const GROUP_STRUT = 4;
const GROUP_BLOCK = 8;
const MASK_PLATE = 1 | GROUP_PLATE | GROUP_BLOCK;
const MASK_STRUT = 1 | GROUP_BLOCK;
const MASK_BLOCK = 1 | GROUP_PLATE | GROUP_STRUT;

export const TUNING = {
  iterations: 10,
  /** A carrier or a strut weld fails at this many times the ground storey's design stress. */
  margin: 1.7,
  /** Seconds between waves of carriers failing. */
  wave: 0.3,
  /** Concrete in tension across a joint between slab or wall panels (kPa). */
  tie: 2500,
  /** Facade fixings (kPa of patch). */
  facade: 260,
  /** Seconds a piece lies still before it is frozen. */
  restSeconds: 2.2,
  restSpeed: 0.3,
};

const isStrut = (kind) => kind === Kind.Column || kind === Kind.Wall || kind === Kind.Plant;
const rand = (a, b) => a + Math.random() * (b - a);

function qmul(a, b) {
  return [
    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
  ];
}
export function qrot(q, v) {
  const [x, y, z, w] = q;
  const tx = 2 * (y * v[2] - z * v[1]);
  const ty = 2 * (z * v[0] - x * v[2]);
  const tz = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)];
}
/** A parking spot for body k, out of play: far below, a few metres apart so no broadphase cell crowds. */
const parked = (k) => [-40000 + (k % 500) * 12, -40000 + Math.floor(k / 500) * 12, -5000];

export class Sim {
  /** `onLinks(bodies, parent, offsets)`: the renderer draws those bodies on `parent` (or lets them go, -1). */
  constructor(device, bodyBuffer, tower, tuning = {}, onLinks = () => {}) {
    this.device = device;
    this.tower = tower;
    this.tuning = { ...TUNING, ...tuning };
    this.onLinks = onLinks;
    const { pieces, welds } = tower;
    const n = (this.n = pieces.length);
    const ref = new Solver();
    new Rigid(ref, [4000, 4000, 20], 0, 0.85, [0, 0, -10]);
    for (const p of pieces) new Rigid(ref, p.size, 0, FRICTION, p.pos);
    new Rigid(ref, [1, 1, 1], 0, FRICTION, parked(n + 7)); // the block's body, waiting
    this.solver = new GpuSolver3D(device, ref, {
      bodyBuffer,
      bodyCapacity: n + 2,
      // room for the whole collapse up front: growing contact storage mid-fall is a hitch
      capacity: { contacts: Math.max(65536, n * 48), pairs: Math.max(65536, n * 24), manifolds: Math.max(32768, n * 12), colors: 32, joints: welds.length + 1024 },
    });
    Object.assign(this.solver.params, gpuParams3D(), { dt: 1 / 60, iterations: this.tuning.iterations, gravity: -G, up: REF_UP });
    this.ground = this.solver.gpuIndex(0);
    this.blockBody = this.solver.gpuIndex(n + 1);
    this.body = new Int32Array(n);
    for (let i = 0; i < n; i++) this.body[i] = this.solver.gpuIndex(i + 1);
    this.scratch = new Solver();
    this.state = new Uint8Array(n);
    this.crushed = new Uint8Array(n);
    this.size = new Float32Array(3 * n);
    this.pos = new Float32Array(3 * n);
    this.rot = new Float32Array(4 * n);
    this.vel = new Float32Array(3 * n);
    this.speedWas = new Float32Array(n);
    this.stillFor = new Float32Array(n);
    this.weldsOf = pieces.map(() => []);
    welds.forEach((w, i) => {
      if (w.a >= 0) this.weldsOf[w.a].push(i);
      this.weldsOf[w.b].push(i);
    });
    this.weldSlot = new Int32Array(welds.length).fill(-1);
    this.slotWeld = new Int32Array(welds.length + 2048).fill(-1);
    this.designStrengths();
    // what rides as one block once the ground storey is cut: all of the tower but that storey's struts
    this.blockPieces = [];
    const lo = [Infinity, Infinity, CLEAR];
    const hi = [-Infinity, -Infinity, STOREYS * H];
    let m = 0;
    const com = [0, 0, 0];
    pieces.forEach((p, i) => {
      if (!p.tower || (p.storey === 0 && isStrut(p.kind))) return;
      this.blockPieces.push(i);
      m += p.mass;
      for (let a = 0; a < 3; a++) com[a] += p.mass * p.pos[a];
      if (p.kind !== Kind.Slab) return;
      for (let a = 0; a < 2; a++) {
        lo[a] = Math.min(lo[a], p.pos[a] - p.size[a] / 2);
        hi[a] = Math.max(hi[a], p.pos[a] + p.size[a] / 2);
      }
    });
    this.block = { active: false, mass: m, com: com.map((c) => c / m), centre: lo.map((l, a) => (l + hi[a]) / 2), size: lo.map((l, a) => hi[a] - l), pos: [0, 0, 0], rot: [0, 0, 0, 1], vel: [0, 0, 0], spin: [0, 0, 0] };
    this.resetState();
    this.applyFilters();
    this.home();
  }

  resetState() {
    this.time = 0;
    this.steps = 0;
    this.released = false;
    this.lastBreak = -1e9;
    this.reading = null;
    this.physicsMs = [];
    this.stepCpuMs = 0;
    this.counts = { loose: 0, frozen: 0, carried: 0, brokenWelds: 0, crushed: 0 };
    this.peakLoose = 0;
    this.bad = 0;
    this.epoch = (this.epoch ?? 0) + 1;
  }

  /** CPU-side poses back to as built. */
  home() {
    this.tower.pieces.forEach((p, i) => {
      this.size.set(p.size, 3 * i);
      this.pos.set(p.pos, 3 * i);
      this.rot.set([0, 0, 0, 1], 4 * i);
    });
    this.vel.fill(0);
    this.speedWas.fill(0);
    this.stillFor.fill(0);
  }

  /**
   * Each weld's strength from the design. A strut end holds `margin` times the ground storey's
   * design stress over the strut's own area (shared among the welds at that end by patch), the
   * same at every storey: upper storeys carry less, so they have more to spare, and a storey that
   * is being crushed breaks before the ones above it. Everything else is a tie: a tensile
   * strength over the patch.
   */
  designStrengths() {
    const { pieces, welds, carriers, mass } = this.tower;
    const t = this.tuning;
    const area0 = carriers[0].reduce((a, c) => a + c.area, 0);
    this.stress0 = (mass * G) / area0;
    const fc = t.margin * this.stress0;
    this.weldStrength = new Float32Array(welds.length);
    this.weldAxial = new Uint8Array(welds.length);
    const ends = new Map();
    const endKey = (id, top) => id * 2 + (top ? 1 : 0);
    welds.forEach((w) => {
      if (w.axis !== 2) return;
      for (const id of [w.a, w.b]) {
        if (id < 0 || !isStrut(pieces[id].kind)) continue;
        const k = endKey(id, w.at[2] > pieces[id].pos[2]);
        ends.set(k, (ends.get(k) ?? 0) + w.patch);
      }
    });
    welds.forEach((w, i) => {
      const A = w.a >= 0 ? pieces[w.a] : null;
      const B = pieces[w.b];
      const struts = [A, B].filter((p) => p && isStrut(p.kind));
      if (w.axis === 2 && struts.length) {
        let s = Infinity;
        for (const p of struts) {
          const total = ends.get(endKey(p.id, w.at[2] > p.pos[2]));
          s = Math.min(s, (fc * p.size[0] * p.size[1] * w.patch) / total);
        }
        this.weldStrength[i] = s;
        this.weldAxial[i] = 1;
        return;
      }
      const facade = [A, B].some((p) => p && (p.kind === Kind.Spandrel || p.kind === Kind.Stencil));
      const prop = [A, B].some((p) => p && !p.tower);
      this.weldStrength[i] = (prop ? 2500 : facade ? t.facade : t.tie) * w.patch;
    });
  }

  applyFilters() {
    const { pieces } = this.tower;
    const order = pieces.map((_, i) => i).sort((a, b) => this.body[a] - this.body[b]);
    this.solver.setFilters(
      order.map((i) => this.body[i]),
      order.map((i) => (isStrut(pieces[i].kind) ? GROUP_STRUT : GROUP_PLATE)),
      order.map((i) => (isStrut(pieces[i].kind) ? MASK_STRUT : MASK_PLATE)),
    );
    this.solver.setFilters([this.blockBody], [GROUP_BLOCK], [MASK_BLOCK]);
  }

  /** The tower stands again: every body fixed where it was built, every weld gone. */
  reset() {
    const { pieces } = this.tower;
    const slots = [];
    for (let i = 0; i < this.weldSlot.length; i++) if (this.weldSlot[i] >= 0) slots.push(this.weldSlot[i]);
    if (slots.length) this.solver.releaseJoints(slots);
    this.weldSlot.fill(-1);
    this.slotWeld.fill(-1);
    const order = pieces.map((_, i) => i).sort((a, b) => this.body[a] - this.body[b]);
    this.solver.rewriteBodies(
      order.map((i) => this.body[i]),
      order.map((i) => new Rigid(this.scratch, pieces[i].size, 0, FRICTION, pieces[i].pos)),
    );
    this.solver.rewriteBodies([this.blockBody], [new Rigid(this.scratch, [1, 1, 1], 0, FRICTION, parked(this.n + 7))]);
    this.scratch.clear();
    this.onLinks(order.map((i) => this.body[i]), -1);
    this.block.active = false;
    this.applyFilters();
    this.state.fill(State.Fixed);
    this.crushed.fill(0);
    this.home();
    this.resetState();
  }

  /**
   * Crush struts: each becomes a smaller chunk of rubble where it is, moving as it was plus
   * `kick(i)` (m/s), its welds gone. Returns what was crushed, for dust.
   */
  crush(ids, kick = () => [rand(-1.5, 1.5), rand(-1.5, 1.5), 0]) {
    const { pieces } = this.tower;
    const list = [...new Set(ids)].filter((i) => !this.crushed[i] && this.state[i] !== State.Frozen && this.state[i] !== State.Carried).sort((a, b) => this.body[a] - this.body[b]);
    if (!list.length) return [];
    const slots = [];
    const bodies = list.map((i) => {
      const p = pieces[i];
      const was = [this.size[3 * i], this.size[3 * i + 1], this.size[3 * i + 2]];
      // a chunk of what it was: the long way shortest (it buckled), never much thinner than it was
      const long = was.indexOf(Math.max(...was));
      const now = was.map((s, a) => Math.max(Math.min(s, 0.26), s * (a === long ? rand(0.3, 0.5) : rand(0.6, 0.9))));
      this.size.set(now, 3 * i);
      const at = [this.pos[3 * i], this.pos[3 * i + 1], this.pos[3 * i + 2]];
      const r = new Rigid(this.scratch, now, p.density, FRICTION, at);
      const tilt = [rand(-0.25, 0.25), rand(-0.25, 0.25), rand(-0.5, 0.5)];
      const l = Math.hypot(tilt[0], tilt[1], tilt[2], 1);
      r.positionAng.set(qmul([this.rot[4 * i], this.rot[4 * i + 1], this.rot[4 * i + 2], this.rot[4 * i + 3]], [tilt[0] / l, tilt[1] / l, tilt[2] / l, 1 / l]));
      const k = kick(i);
      r.velocityLin.set([this.vel[3 * i] + k[0], this.vel[3 * i + 1] + k[1], this.vel[3 * i + 2] + k[2]]);
      r.prevVelocityLin.set(r.velocityLin);
      r.velocityAng.set([rand(-2, 2), rand(-2, 2), rand(-1, 1)]);
      this.crushed[i] = 1;
      this.state[i] = State.Loose;
      this.stillFor[i] = 0;
      for (const w of this.weldsOf[i]) {
        if (this.weldSlot[w] >= 0) slots.push(this.weldSlot[w]);
        this.dropWeld(w);
      }
      return r;
    });
    const idx = list.map((i) => this.body[i]);
    this.solver.rewriteBodies(idx, bodies);
    this.scratch.clear();
    this.solver.setFilters(idx, idx.map(() => GROUP_PLATE), idx.map(() => MASK_PLATE));
    if (slots.length) this.solver.releaseJoints(slots);
    this.counts.crushed += list.length;
    this.recount();
    return list;
  }

  dropWeld(w) {
    const slot = this.weldSlot[w];
    if (slot >= 0) this.slotWeld[slot] = -1;
    this.weldSlot[w] = -1;
  }

  /** The ground storey's carriers still standing. */
  supports() {
    return this.tower.carriers[0].filter((c) => c.pieces.every((i) => this.state[i] === State.Fixed && !this.crushed[i]));
  }

  /**
   * One wave of the support rule: the stress on each standing ground-storey carrier, from the
   * block above as a rigid load on discrete supports (weight shared by area, plus the moment of
   * the load about the supports' own centre). Returns the carriers to crush now (the most
   * overloaded line of those past the margin) and how things stand:
   *  'stable'  nothing is overloaded;
   *  'failing' some were crushed and more may follow;
   *  'hinge'   what is left is one line under a block that is going over: it holds as the hinge;
   *  'gone'    nothing is left under the block.
   */
  supportWave() {
    const S = this.supports();
    if (!S.length) return { status: 'gone', crush: [] };
    const W = this.block.mass * G;
    const fc = this.tuning.margin * this.stress0;
    const A = S.reduce((a, c) => a + c.area, 0);
    const cx = S.reduce((a, c) => a + c.area * c.x, 0) / A;
    const cy = S.reduce((a, c) => a + c.area * c.y, 0) / A;
    const Iy = S.reduce((a, c) => a + c.area * (c.x - cx) ** 2, 0) + 1e-6;
    const Ix = S.reduce((a, c) => a + c.area * (c.y - cy) ** 2, 0) + 1e-6;
    const ex = this.block.com[0] - cx;
    const ey = this.block.com[1] - cy;
    const stress = S.map((c) => W / A + (W * ex * (c.x - cx)) / Iy + (W * ey * (c.y - cy)) / Ix);
    const worst = Math.max(...stress);
    if (worst <= fc) return { status: 'stable', crush: [], worst: worst / this.stress0 };
    // is the load outside what holds it? (its centre past the supports' reach along the way it leans)
    const e = Math.hypot(ex, ey) || 1;
    const along = (c) => ((c.x - cx) * ex + (c.y - cy) * ey) / e;
    const reach = Math.max(...S.map(along));
    const spread = reach - Math.min(...S.map(along));
    if (e > reach && spread < 1) return { status: 'hinge', crush: [], worst: worst / this.stress0 };
    // the most overloaded line goes: those within a metre (along the lean) of the worst one
    const k = stress.indexOf(worst);
    const line = S.filter((c, i) => stress[i] > fc && (e < 0.3 ? stress[i] > 0.85 * worst : Math.abs(along(c) - along(S[k])) < 1));
    const left = S.length - line.length;
    return { status: left ? 'failing' : 'gone', crush: line, worst: worst / this.stress0 };
  }

  /** Cars and lamp posts wake (so debris can knock them about). */
  releaseProps() {
    const { pieces } = this.tower;
    const list = [];
    for (let i = 0; i < this.n; i++) if (!pieces[i].tower && this.state[i] === State.Fixed) list.push(i);
    this.loosen(list, () => [0, 0, 0]);
    this.weldUp();
  }

  /** Fixed pieces become moving bodies where the CPU has them, moving at `velocity(i)`. */
  loosen(list, velocity, spin = [0, 0, 0]) {
    const { pieces } = this.tower;
    list.sort((a, b) => this.body[a] - this.body[b]);
    const bodies = list.map((i) => {
      const r = new Rigid(this.scratch, this.size.subarray(3 * i, 3 * i + 3), pieces[i].density, FRICTION, this.pos.subarray(3 * i, 3 * i + 3));
      r.positionAng.set(this.rot.subarray(4 * i, 4 * i + 4));
      const v = velocity(i);
      r.velocityLin.set(v);
      r.prevVelocityLin.set(v);
      r.velocityAng.set(spin);
      this.vel.set(v, 3 * i);
      this.state[i] = State.Loose;
      this.stillFor[i] = 0;
      this.speedWas[i] = Math.hypot(v[0], v[1], v[2]);
      return r;
    });
    this.solver.rewriteBodies(list.map((i) => this.body[i]), bodies);
    this.scratch.clear();
  }

  /**
   * Welds, at their strengths, between every pair of pieces that should have one and has none (one of
   * them loose, neither crushed). `unbreakable`: with no strength limit (tools/loads.mjs, to measure
   * what a live tower's welds carry).
   */
  weldUp(unbreakable = false) {
    const { pieces, welds } = this.tower;
    const specs = [];
    const which = [];
    const live = (i) => this.state[i] === State.Loose && !this.crushed[i];
    const sound = (i) => !this.crushed[i] && (this.state[i] === State.Loose || this.state[i] === State.Fixed);
    welds.forEach((w, i) => {
      if (this.weldSlot[i] >= 0) return;
      if (w.a >= 0 ? !(sound(w.a) && sound(w.b) && (live(w.a) || live(w.b))) : !live(w.b)) return;
      const pa = w.a >= 0 ? pieces[w.a].pos : [0, 0, -10];
      const pb = pieces[w.b].pos;
      specs.push({
        a: w.a >= 0 ? this.body[w.a] : this.ground,
        b: this.body[w.b],
        rA: [w.at[0] - pa[0], w.at[1] - pa[1], w.at[2] - pa[2]],
        rB: [w.at[0] - pb[0], w.at[1] - pb[1], w.at[2] - pb[2]],
        fracture: unbreakable ? Infinity : this.weldStrength[i],
        linear: !unbreakable,
      });
      which.push(i);
    });
    if (!specs.length) return 0;
    const slots = this.solver.appendJoints(specs);
    which.forEach((w, k) => {
      this.weldSlot[w] = slots[k];
      this.slotWeld[slots[k]] = w;
    });
    return specs.length;
  }

  /** Everything above the ground storey's struts becomes one rigid box, resting on what still stands. */
  makeBlock() {
    const { pieces } = this.tower;
    const b = this.block;
    const list = this.blockPieces.filter((i) => this.state[i] === State.Fixed).sort((x, y) => this.body[x] - this.body[y]);
    const volume = b.size[0] * b.size[1] * b.size[2];
    const box = new Rigid(this.scratch, b.size, b.mass / volume, 0.8, b.centre);
    box.velocityLin.set([0, 0, -0.12]);
    box.prevVelocityLin.set([0, 0, -0.12]);
    this.solver.rewriteBodies([this.blockBody], [box]);
    // its pieces' own bodies wait parked; they are drawn on the box
    this.solver.rewriteBodies(
      list.map((i) => this.body[i]),
      list.map((i) => new Rigid(this.scratch, pieces[i].size, 0, FRICTION, parked(i))),
    );
    this.scratch.clear();
    const offsets = new Float32Array(list.length * 3);
    list.forEach((i, k) => {
      this.state[i] = State.Carried;
      for (let a = 0; a < 3; a++) offsets[3 * k + a] = pieces[i].pos[a] - b.centre[a];
    });
    this.onLinks(list.map((i) => this.body[i]), this.blockBody, offsets);
    b.active = true;
    b.madeAt = this.time;
    b.pos = [...b.centre];
    b.rot = [0, 0, 0, 1];
    b.vel = [0, 0, -0.12];
    b.spin = [0, 0, 0];
    this.released = true;
    this.recount();
  }

  /** The lowest point of the block's underside (m above the ground), and how far it leans (rad). */
  blockToe() {
    const b = this.block;
    let low = Infinity;
    for (const sx of [-1, 1]) for (const sy of [-1, 1]) {
      const c = qrot(b.rot, [(sx * b.size[0]) / 2, (sy * b.size[1]) / 2, -b.size[2] / 2]);
      low = Math.min(low, b.pos[2] + c[2]);
    }
    const up = qrot(b.rot, [0, 0, 1]);
    return { low, lean: Math.acos(Math.min(1, up[2])) };
  }

  /** Where the block has its pieces now, on the CPU. */
  carry() {
    const { pieces } = this.tower;
    const b = this.block;
    for (const i of this.blockPieces) {
      if (this.state[i] !== State.Carried) continue;
      const p = pieces[i].pos;
      const r = qrot(b.rot, [p[0] - b.centre[0], p[1] - b.centre[1], p[2] - b.centre[2]]);
      this.pos[3 * i] = b.pos[0] + r[0]; this.pos[3 * i + 1] = b.pos[1] + r[1]; this.pos[3 * i + 2] = b.pos[2] + r[2];
      this.rot.set(b.rot, 4 * i);
      this.vel[3 * i] = b.vel[0] + b.spin[1] * r[2] - b.spin[2] * r[1];
      this.vel[3 * i + 1] = b.vel[1] + b.spin[2] * r[0] - b.spin[0] * r[2];
      this.vel[3 * i + 2] = b.vel[2] + b.spin[0] * r[1] - b.spin[1] * r[0];
    }
  }

  /**
   * The tower comes apart into its pieces: those the block carried go on as the block was
   * moving, the rest start where they stand; all welded to their neighbours at their strengths.
   */
  dissolve(unbreakable = false) {
    const b = this.block;
    const list = [];
    if (b.active) {
      this.carry();
      for (const i of this.blockPieces) if (this.state[i] === State.Carried) list.push(i);
      this.loosen(list, (i) => [this.vel[3 * i], this.vel[3 * i + 1], this.vel[3 * i + 2]], b.spin);
      this.onLinks(list.map((i) => this.body[i]), -1);
      this.solver.rewriteBodies([this.blockBody], [new Rigid(this.scratch, [1, 1, 1], 0, FRICTION, parked(this.n + 7))]);
      this.scratch.clear();
      b.active = false;
    } else {
      // (a body starting slower than 0.1 m/s is started from where it was: it can hang in the air)
      for (const i of this.blockPieces) if (this.state[i] === State.Fixed && !this.crushed[i]) list.push(i);
      this.loosen(list, () => [0, 0, -0.12]);
    }
    const welded = this.weldUp(unbreakable);
    this.released = true;
    this.dissolvedAt = this.time;
    this.recount();
    return { pieces: list.length, welds: welded };
  }

  /** One solver step, if anything is loose (nothing loose: nothing to do, and no cost). */
  step(profile = false) {
    this.time += 1 / 60;
    if (this.counts.loose === 0 && !this.block.active) return false;
    if (this.bad) return false;
    if (profile) this.solver.profileNextStep((p) => {
      this.physicsMs.push(p.total);
      if (this.physicsMs.length > 4000) this.physicsMs.shift();
    });
    const t = performance.now();
    this.solver.step();
    this.stepCpuMs = performance.now() - t;
    this.steps++;
    return true;
  }

  /**
   * Read the bodies and welds back and act on what they show: welds that broke, struts to crush,
   * pieces that came to rest. Returns the events for the effects (dust, glass), or null if a
   * read is still on its way.
   */
  async read() {
    if (this.reading) return null;
    const epoch = this.epoch;
    const since = this.time - (this.readAt ?? this.time);
    this.readAt = this.time;
    this.readStage = 'waiting';
    const mark = (name) => (x) => ((this.readStage += ' ' + name), x);
    this.reading = Promise.all([this.solver.readBodies().then(mark('bodies')), this.solver.readJoints().then(mark('joints')), this.solver.readCounters().then(mark('counters'))]);
    let B, J, counters;
    try {
      [B, J, counters] = await this.reading;
    } finally {
      this.reading = null;
    }
    this.readStage = 'acting';
    if (epoch !== this.epoch) return null; // reset meanwhile
    this.solver.adapt(counters);
    this.lastCounters = counters;
    const { pieces, welds } = this.tower;
    const t = this.tuning;
    const events = { breaks: [], crushed: [], impacts: [] };
    const b = this.block;
    if (b.active) {
      const o = this.blockBody * BODY_FLOATS;
      b.pos = [B[o + B_POS], B[o + B_POS + 1], B[o + B_POS + 2]];
      b.rot = [B[o + B_ROT], B[o + B_ROT + 1], B[o + B_ROT + 2], B[o + B_ROT + 3]];
      b.vel = [B[o + B_VEL], B[o + B_VEL + 1], B[o + B_VEL + 2]];
      b.spin = [B[o + B_ANGVEL], B[o + B_ANGVEL + 1], B[o + B_ANGVEL + 2]];
      this.carry();
    }
    let bad = 0;
    const resting = [];
    for (let i = 0; i < this.n; i++) {
      if (this.state[i] !== State.Loose) continue;
      const o = this.body[i] * BODY_FLOATS;
      const x = B[o + B_POS], y = B[o + B_POS + 1], z = B[o + B_POS + 2];
      const vx = B[o + B_VEL], vy = B[o + B_VEL + 1], vz = B[o + B_VEL + 2];
      if (!(Math.abs(x) < 5000 && Math.abs(y) < 5000 && z > -100 && z < 2000 && Math.abs(vx) + Math.abs(vy) + Math.abs(vz) < 2000)) { bad++; continue; }
      this.pos[3 * i] = x; this.pos[3 * i + 1] = y; this.pos[3 * i + 2] = z;
      this.rot[4 * i] = B[o + B_ROT]; this.rot[4 * i + 1] = B[o + B_ROT + 1]; this.rot[4 * i + 2] = B[o + B_ROT + 2]; this.rot[4 * i + 3] = B[o + B_ROT + 3];
      this.vel[3 * i] = vx; this.vel[3 * i + 1] = vy; this.vel[3 * i + 2] = vz;
      const speed = Math.hypot(vx, vy, vz);
      const spin = Math.hypot(B[o + B_ANGVEL], B[o + B_ANGVEL + 1], B[o + B_ANGVEL + 2]);
      // a sudden stop: it hit something
      const lost = this.speedWas[i] - speed;
      if (lost > 3.5 && z < 16) events.impacts.push({ piece: i, lost });
      this.speedWas[i] = speed;
      this.stillFor[i] = speed < t.restSpeed && spin < 0.5 ? this.stillFor[i] + since : 0;
      if (this.stillFor[i] > t.restSeconds) resting.push(i);
    }
    // (bodies gone to nowhere: the solver has blown up. Stop stepping rather than hang the GPU.)
    if (bad > 20) this.bad = bad;
    // welds that broke
    const toCrush = [];
    const freed = [];
    for (let w = 0; w < welds.length; w++) {
      const slot = this.weldSlot[w];
      if (slot < 0) continue;
      const o = slot * JOINT_FLOATS;
      if (o + JOINT_FLOATS > J.length) continue;
      if (J[o + J_PEN_LIN + 3] !== 0 || J[o + J_PEN_ANG + 3] !== 0) continue;
      freed.push(slot);
      const weld = welds[w];
      this.dropWeld(w);
      this.counts.brokenWelds++;
      const p = weld.b;
      // where it is now: carried by its second piece
      const home = pieces[p].pos;
      const d = qrot(this.rot.subarray(4 * p, 4 * p + 4), [weld.at[0] - home[0], weld.at[1] - home[1], weld.at[2] - home[2]]);
      events.breaks.push({ at: [this.pos[3 * p] + d[0], this.pos[3 * p + 1] + d[1], this.pos[3 * p + 2] + d[2]], vel: [this.vel[3 * p], this.vel[3 * p + 1], this.vel[3 * p + 2]], axial: this.weldAxial[w] === 1, storey: pieces[p].storey });
      if (this.weldAxial[w]) for (const id of [weld.a, weld.b]) if (id >= 0 && isStrut(pieces[id].kind) && !this.crushed[id]) toCrush.push(id);
    }
    if (freed.length) {
      this.solver.releaseJoints(freed);
      this.lastBreak = this.time;
    }
    if (toCrush.length) {
      // a strut fails as a whole: every segment of that column or wall strip in its storey
      const all = new Set();
      for (const id of toCrush) {
        const p = pieces[id];
        const c = this.tower.carriers[p.storey]?.[p.carrier];
        for (const q of c ? c.pieces : [id]) all.add(q);
      }
      const done = this.crush([...all], (i) => {
        // thrown outward from the middle of the building
        const x = this.pos[3 * i], y = this.pos[3 * i + 1];
        const l = Math.hypot(x, y) || 1;
        const out = rand(0.5, 3.5);
        return [(x / l) * out + rand(-1, 1), (y / l) * out + rand(-1, 1), rand(-0.5, 0.5)];
      });
      for (const i of done) events.crushed.push({ piece: i, at: [this.pos[3 * i], this.pos[3 * i + 1], this.pos[3 * i + 2]], vel: [this.vel[3 * i], this.vel[3 * i + 1], this.vel[3 * i + 2]] });
    }
    // rubble that has lain still is frozen where it lies. While the building is still breaking,
    // only loose rubble lying low freezes: whatever is still welded to something must stay live.
    const quiet = this.time - this.lastBreak > 3;
    const welded = (i) => this.weldsOf[i].some((w) => this.weldSlot[w] >= 0);
    const freeze = resting.filter((i) => this.state[i] === State.Loose && (quiet || (this.pos[3 * i + 2] < 10 && !welded(i))));
    if (freeze.length) {
      freeze.sort((x, y) => this.body[x] - this.body[y]);
      const bodies = freeze.map((i) => {
        const r = new Rigid(this.scratch, this.size.subarray(3 * i, 3 * i + 3), 0, FRICTION, this.pos.subarray(3 * i, 3 * i + 3));
        r.positionAng.set(this.rot.subarray(4 * i, 4 * i + 4));
        this.state[i] = State.Frozen;
        return r;
      });
      this.solver.rewriteBodies(freeze.map((i) => this.body[i]), bodies);
      this.scratch.clear();
      const slots = [];
      for (const i of freeze) {
        for (const w of this.weldsOf[i]) {
          if (this.weldSlot[w] < 0) continue;
          const other = welds[w].a === i ? welds[w].b : welds[w].a;
          if (other >= 0 && this.state[other] === State.Loose) continue;
          slots.push(this.weldSlot[w]);
          this.dropWeld(w);
        }
      }
      if (slots.length) this.solver.releaseJoints(slots);
    }
    this.recount();
    this.readStage = 'done';
    return events;
  }

  /** Loose, frozen and carried counts straight from the states. */
  recount() {
    let loose = 0, frozen = 0, carried = 0;
    for (let i = 0; i < this.n; i++) {
      const s = this.state[i];
      if (s === State.Loose) loose++;
      else if (s === State.Frozen) frozen++;
      else if (s === State.Carried) carried++;
    }
    Object.assign(this.counts, { loose, frozen, carried });
    this.peakLoose = Math.max(this.peakLoose, loose);
  }
}
