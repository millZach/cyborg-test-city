// The world at run time: the generated district in the solver, the four damage calls, and the
// rules that make a damaged building answer. Implements the interface in api.ts.
//
// What is a rule or a timer and what is physics is kept apart on purpose (README, "What is
// rules and what is physics"). In short: which pieces a call breaks out, what then no longer
// stands (structure.ts), when, and how a falling block moves (collapse.ts) are rules on the CPU;
// every piece once it is loose is the GPU solver's.

import type * as THREE from 'three/webgpu';
import { Effects, DUST } from '../render/effects.ts';
import { MAX_BLOCKS, PieceMeshes } from '../render/pieces.ts';
import { SUN, View } from '../render/view.ts';
import type { DamageReport, ShoveReport, SweepHit, World, WorldEvents, WorldGlow, WorldOptions, WorldStats } from './api.ts';
import { Bodies, type Motion, type Readback, State } from './bodies.ts';
import { BRICK_TONE } from './building.ts';
import { type BlockSpec, COLLAPSE, FallingBlock, type StoreyBand } from './collapse.ts';
import { generateDistrict } from './generate.ts';
import { CollisionGrid } from './grid.ts';
import { normalize, qjitter, qmul, qrot, segmentDistance } from './math.ts';
import { knock, SHOVE, touch } from './shove.ts';
import { type Part, Structure } from './structure.ts';
import { CLEAR, type District, G, H, Kind, Material, MATERIAL_NAMES, type Pane, type Piece, type Vec3 } from './types.ts';

export const TUNING = {
  /** Most bodies loose in the solver at once (measured: README, "Budgets"). */
  looseCap: 3000,
  iterations: 8,
  /** Seconds an overloaded storey stands before its first carriers go, and between waves of them. */
  beat: 0.8,
  wave: 0.3,
  /** Seconds a big part hangs, cut off from the ground, before it starts down. */
  hang: 0.55,
  /** Most pieces handed to the solver in one step (each is a write to the GPU: 240 a step cost 33 ms frames). */
  batch: 70,
  /** Read the solver back every this many steps. */
  readEvery: 3,
  /** Seconds a piece lies still before it is frozen: when there is room, and when the cap is near. */
  rest: 1.5,
  restBusy: 0.45,
  /** A blast or a ground shock breaks glass out to this many radii. */
  glassReach: 3,
  /** Speed of sound, m/s (the delay before distant glass breaks). */
  sound: 340,
  /** Most pieces broken into chunks per readback when they land. */
  breaksPerRead: 48,
};

/** Cars: what sets one off, and what it does when it goes up. */
export const CAR = {
  /** Its own blast: radius (m) and power. Small: it takes out a shopfront, not a building. */
  blast: 3.2,
  power: 0.6,
  /** Cars within this of one that goes up are set off (m), after between these many seconds. */
  chain: 5.5,
  chainAfter: [0.18, 0.5],
  /** It is thrown up at between these speeds (m/s). */
  toss: [5.5, 8.5],
  /** Seconds the wreck burns, and seconds between its licks of flame. */
  burns: [5, 8],
  lick: 0.12,
};

const DT = 1 / 60;
const rand = (a: number, b: number) => a + Math.random() * (b - a);
type Cause = WorldEvents['glassBroken']['cause'];
type Mode = 'loose' | 'chunk' | 'gone';

/** A piece waiting to be handed to the solver (or turned to fragments), a batch a step. */
interface Release {
  id: number;
  mode: Mode;
  /** Its motion, or (riding a block) the kick added to the block's own motion there. */
  v: Vec3;
  w: Vec3;
  run: BlockRun | null;
}

/** A falling block in play. */
interface BlockRun {
  slot: number;
  building: number;
  /** The storey that failed under it (-1: a part cut off some other way). */
  storey: number;
  fb: FallingBlock;
  /** Pieces still riding it, and the lower storeys it will crush (top one first). */
  carried: Set<number>;
  lower: number[];
  hinge: number[];
  panels: number[];
  panes: number[];
  /** Finished moving; its slot is kept until the last of its pieces (`pending` of them queued) has left it. */
  over: boolean;
  pending: number;
}

export class DistrictWorld implements World {
  readonly district: District;
  readonly scene: THREE.Scene;
  readonly renderer: THREE.WebGPURenderer;
  readonly sun = SUN.clone();
  readonly adapter: World['adapter'];
  /** One pass, no smoke pass: the glows are drawn in the scene, depth-tested as any mesh. */
  readonly glow: WorldGlow;
  readonly bodies: Bodies;
  readonly view: View;
  readonly effects: Effects;
  readonly structures: Structure[];
  readonly tuning = { ...TUNING };
  private readonly meshes: PieceMeshes;
  private readonly grid: CollisionGrid;
  private readonly pieces: Piece[];
  private readonly panes: Pane[];
  private readonly paneAlive: Uint8Array;
  private readonly hosted = new Map<number, number[]>();
  private readonly queued: Uint8Array;
  /** When each piece was last shoved (world time). */
  private readonly shoved: Float64Array;
  /** Cars, by prop: the props that are cars, when each is due to go up (Infinity: not set off), whether another car set it off, and whether it has gone. */
  private readonly cars: number[];
  private readonly fuse: Float64Array;
  private readonly chained: Uint8Array;
  private readonly burnt: Uint8Array;
  /** Wrecks burning now: the car's piece, when it stops, when it next gives off flame. */
  private burning: { id: number; until: number; next: number }[] = [];
  private releases: Release[] = [];
  private glassQueue: { t: number; pane: number; cause: Cause; push: Vec3 }[] = [];
  private readonly blocks: (BlockRun | null)[] = new Array(MAX_BLOCKS).fill(null);
  private readonly carrier = new Map<number, BlockRun>();
  private readonly waveAt: Float64Array;
  private readonly fallAt: Float64Array;
  private readonly down: Uint8Array;
  private readonly touched = new Set<number>();
  private readonly listeners: { [K in keyof WorldEvents]: Set<(e: WorldEvents[K]) => void> } = { pieceDestroyed: new Set(), storeyFailed: new Set(), buildingDown: new Set(), glassBroken: new Set(), carExploded: new Set() };
  private damage = 0;
  private glassBroken = 0;
  private stepIndex = 0;
  private acc = 0;
  private camera: THREE.Camera | null = null;
  private cause: Cause = 'collapse';

  static async create(options: WorldOptions): Promise<DistrictWorld> {
    const view = new View(options.canvas);
    const device = await view.init();
    const district = generateDistrict(options.seed ?? 7);
    const meshes = new PieceMeshes(view.renderer, district.pieces.length + 1);
    const bodies = new Bodies(device, meshes.buffer, district.pieces, {
      looseCap: options.looseCap ?? TUNING.looseCap, iterations: options.iterations ?? TUNING.iterations, hulls: options.hulls ?? false,
    });
    const world = new DistrictWorld(view, district, meshes, bodies, options);
    // One solver step now, with nothing loose: the GPU builds the solver's kernels on first use,
    // and that belongs at load, not in the frame of the first hit.
    bodies.solver.step();
    await bodies.solver.readCounters();
    await bodies.warm();
    await world.rehearse();
    return world;
  }

  private constructor(view: View, district: District, meshes: PieceMeshes, bodies: Bodies, options: WorldOptions) {
    this.view = view;
    this.district = district;
    this.meshes = meshes;
    this.bodies = bodies;
    this.scene = view.scene;
    this.glow = { scene: view.scene, occlude: () => {} };
    this.renderer = view.renderer;
    this.adapter = view.adapter;
    this.pieces = district.pieces;
    this.panes = district.panes;
    if (options.looseCap) this.tuning.looseCap = options.looseCap;
    view.addGround(district);
    meshes.attachPieces(view.scene, district, bodies);
    meshes.attachGlass(view.scene, district);
    meshes.attachCars(view.scene, district, bodies);
    this.effects = new Effects(view.scene, view.time, district.panes.length, bodies.chunkTable);
    this.effects.dustOn = options.dust ?? true;
    this.structures = district.buildings.map((b) => new Structure(b, district.pieces, district.welds));
    this.paneAlive = new Uint8Array(this.panes.length).fill(1);
    for (const p of this.panes) {
      const list = this.hosted.get(p.host);
      if (list) list.push(p.id);
      else this.hosted.set(p.host, [p.id]);
    }
    this.queued = new Uint8Array(this.pieces.length);
    this.shoved = new Float64Array(this.pieces.length).fill(-Infinity);
    this.cars = district.props.map((p, k) => (p.type === 'car' ? k : -1)).filter((k) => k >= 0);
    this.fuse = new Float64Array(district.props.length).fill(Infinity);
    this.chained = new Uint8Array(district.props.length);
    this.burnt = new Uint8Array(district.props.length);
    this.waveAt = new Float64Array(district.buildings.length).fill(Infinity);
    this.fallAt = new Float64Array(district.buildings.length).fill(Infinity);
    this.down = new Uint8Array(district.buildings.length);
    this.grid = new CollisionGrid(this.pieces.length + this.panes.length);
    this.fillGrid();
  }

  get time(): number {
    return this.bodies.time;
  }

  /**
   * A small blast and a few steps at load, then a reset, before anybody is watching or listening.
   * The first damage call otherwise runs every path cold (the script not yet compiled, the solver
   * never yet stepped with anything loose) and its frames came late: two to ten of them at 33 to
   * 50 ms, measured.
   */
  private async rehearse(): Promise<void> {
    const b = this.district.buildings[0];
    this.blast([b.lo[0], b.y, 5], 3.2, 0.3);
    for (let k = 0; k < 9; k++) await this.stepOnce();
    this.reset();
  }

  // ------------------------------------------------------------------------------------------
  // Small things the rest leans on
  // ------------------------------------------------------------------------------------------

  private fillGrid(): void {
    this.grid.clear();
    const lo = [0, 0, 0], hi = [0, 0, 0];
    const box = (id: number, pos: Vec3, size: Vec3) => {
      for (let a = 0; a < 3; a++) {
        lo[a] = pos[a] - size[a] / 2;
        hi[a] = pos[a] + size[a] / 2;
      }
      this.grid.insert(id, lo, hi);
    };
    for (const p of this.pieces) box(p.id, p.pos, p.size);
    for (const p of this.panes) box(this.pieces.length + p.id, p.pos, p.size);
  }

  private emit<K extends keyof WorldEvents>(type: K, event: WorldEvents[K]): void {
    for (const fn of this.listeners[type]) fn(event);
  }

  on<K extends keyof WorldEvents>(type: K, handler: (event: WorldEvents[K]) => void): () => void {
    this.listeners[type].add(handler);
    return () => this.listeners[type].delete(handler);
  }

  private toneOf(p: Piece): number[] {
    if (p.material === Material.Brick) return [0.4, 0.2, 0.14];
    if (p.material === Material.Steel) return [0.3, 0.31, 0.32];
    return [0.5, 0.48, 0.45];
  }

  private dustOf(p: Piece): readonly number[] {
    return p.material === Material.Brick || (p.building >= 0 && this.district.buildings[p.building].tone >= BRICK_TONE && p.kind === Kind.Panel) ? DUST.brick : DUST.concrete;
  }

  /** Where piece `id` is now, as far as the CPU knows. */
  private where(id: number): Vec3 {
    const run = this.carrier.get(id);
    if (run) return run.fb.place(this.pieces[id].pos);
    const p = this.bodies.pos;
    return [p[3 * id], p[3 * id + 1], p[3 * id + 2]];
  }

  /** Unit vector in the ground plane from building `b`'s middle out through `at` (a little random). */
  private outward(b: number, at: ArrayLike<number>): [number, number] {
    const c = b >= 0 ? this.district.buildings[b] : { x: at[0] + 1, y: at[1] };
    const d = [at[0] - c.x + rand(-0.5, 0.5), at[1] - c.y + rand(-0.5, 0.5)];
    const l = Math.hypot(d[0], d[1]) || 1;
    return [d[0] / l, d[1] / l];
  }

  /** A piece has left its place for good: count it, tell the listeners, break the glass that hung on it. */
  private destroyed(id: number): void {
    const p = this.pieces[id];
    const at = this.where(id);
    this.damage += p.value;
    this.emit('pieceDestroyed', { piece: id, value: p.value, material: MATERIAL_NAMES[p.material], building: p.building, at });
    const panes = this.hosted.get(id);
    if (panes) for (const k of panes) this.breakPane(k, this.cause, [this.panes[k].out[0] * 3, this.panes[k].out[1] * 3, 0]);
  }

  /** Queue piece `id` for release. Standing pieces and street things leave the structure and the grid here. */
  private release(id: number, mode: Mode, v: Vec3, w: Vec3 = [rand(-2, 2), rand(-2, 2), rand(-1, 1)], run: BlockRun | null = null): boolean {
    const state = this.bodies.state[id];
    if (this.queued[id] || state === State.Gone || state === State.Loose) return false;
    const p = this.pieces[id];
    if (state === State.Fixed) {
      if (p.building >= 0) {
        this.structures[p.building].remove([id]);
        this.touched.add(p.building);
      }
      this.grid.remove(id);
      this.destroyed(id);
    } else if (state === State.Frozen) this.grid.remove(id);
    else if (state === State.Carried) {
      if (!run) return false;
      run.pending++;
      this.destroyed(id);
    }
    this.queued[id] = 1;
    this.releases.push({ id, mode, v, w, run });
    return true;
  }

  /** A street thing goes as a whole: every piece of prop `k` is released (a lamp's arm with its post). */
  private releaseProp(k: number, motion: (p: Piece) => Vec3): number {
    let n = 0;
    for (const id of this.district.props[k].pieces) if (this.bodies.state[id] === State.Fixed && this.release(id, 'loose', motion(this.pieces[id]))) n++;
    return n;
  }

  /** Hand this step's batch of queued pieces to the solver; past the cap, they go to fragments instead. */
  private flush(): void {
    if (!this.releases.length) return;
    const batch = this.releases.splice(0, this.tuning.batch);
    const loose: number[] = [];
    const gone: number[] = [];
    const motion = new Map<number, Motion>();
    const cap = this.tuning.looseCap;
    const now = this.time;
    for (const r of batch) {
      const { id } = r;
      const p = this.pieces[id];
      this.queued[id] = 0;
      let v = r.v;
      if (r.run) {
        // it rides a block: it goes on from where the block has it, moving as the block moves there
        const at = r.run.fb.place(p.pos);
        const bv = r.run.fb.velocityAt(at);
        this.bodies.place(id, at, r.run.fb.rot);
        v = [bv[0] * 0.75 + r.v[0], bv[1] * 0.75 + r.v[1], bv[2] * 0.75 + r.v[2]];
        this.carrier.delete(id);
        r.run.pending--;
      }
      const at = this.bodies.pos.subarray(3 * id, 3 * id + 3);
      const full = this.bodies.loose.size + loose.length >= cap;
      // (cars and street things are few and are never turned to fragments: a car that vanishes is worse than one over the cap)
      if (r.mode === 'gone' || (full && p.prop < 0)) {
        gone.push(id);
        this.effects.fragments(at, v, p.size, this.toneOf(p), now, this.dustOf(p));
        continue;
      }
      if (r.mode === 'chunk' && !this.bodies.broken[id] && p.kind !== Kind.Car) {
        // crushed: a chunk of what it was, the long way shortest (it buckled), knocked askew
        const s = p.size;
        const long = s.indexOf(Math.max(...s));
        this.bodies.rot.set(qmul(this.bodies.rot.subarray(4 * id, 4 * id + 4), qjitter(0.5)), 4 * id);
        this.bodies.breakUp(id, [0, 1, 2].map((a) => (a === long ? rand(0.3, 0.5) : rand(0.65, 0.95))));
      }
      motion.set(id, { v, w: r.w });
      loose.push(id);
    }
    this.bodies.park(gone, State.Gone);
    if (loose.length) this.bodies.loosen(loose, (i) => motion.get(i)!);
  }

  // ------------------------------------------------------------------------------------------
  // Cars
  // ------------------------------------------------------------------------------------------

  /** Where a car is now: as built, or where the solver last had it and moved on from there. */
  private carAt(id: number): Vec3 {
    return this.bodies.state[id] === State.Loose ? this.bodies.estimate(id) : this.where(id);
  }

  /** Car prop `k` is set off: it goes up `after` seconds from now (sooner, if it was already due later). */
  private ignite(k: number, after: number, chain = false): void {
    if (this.burnt[k]) return;
    const due = this.time + after;
    if (due >= this.fuse[k]) return;
    this.fuse[k] = due;
    this.chained[k] = chain ? 1 : 0;
  }

  /** A piece a damage call has reached: if it is a car, it is set off. */
  private touchCar(p: Piece, after: number): void {
    if (p.kind === Kind.Car && p.prop >= 0) this.ignite(p.prop, after);
  }

  /** Car prop `k` goes up: thrown, burnt out, a small blast of its own, fire, and the cars beside it set off. */
  private explode(k: number): void {
    const id = this.district.props[k].pieces[0];
    const state = this.bodies.state[id];
    this.fuse[k] = Infinity;
    if (this.burnt[k] || state === State.Gone || state === State.Carried) return;
    this.burnt[k] = 1;
    const p = this.pieces[id];
    const at = this.carAt(id);
    const now = this.time;
    this.meshes.setCarBurnt(id, true);
    const v: Vec3 = [rand(-3, 3), rand(-3, 3), rand(CAR.toss[0], CAR.toss[1])];
    const w: Vec3 = [rand(-5, 5), rand(-5, 5), rand(-2, 2)];
    if (state === State.Loose) {
      this.bodies.place(id, at, this.bodies.rot.subarray(4 * id, 4 * id + 4));
      this.bodies.rewrite([id], () => ({ v, w }));
    } else this.release(id, 'loose', v, w);
    // what stands and lies beside it, and the glass round about
    this.blast([at[0], at[1], Math.max(0.8, at[2])], CAR.blast, CAR.power);
    this.effects.fireball(at, now);
    if (at[2] < 3) this.view.addCrater(at[0], at[1], 2.4);
    for (const j of this.cars) {
      if (this.burnt[j]) continue;
      const c = this.carAt(this.district.props[j].pieces[0]);
      if (Math.hypot(c[0] - at[0], c[1] - at[1], c[2] - at[2]) < CAR.chain) this.ignite(j, rand(CAR.chainAfter[0], CAR.chainAfter[1]), true);
    }
    this.burning.push({ id, until: now + rand(CAR.burns[0], CAR.burns[1]), next: now + CAR.lick });
    this.emit('carExploded', { piece: id, value: p.value, at, chain: this.chained[k] === 1 });
  }

  /** The cars' clock: those whose time has come go up, and the wrecks burn. */
  private stepCars(): void {
    const now = this.time;
    for (const k of this.cars) if (now >= this.fuse[k]) this.explode(k);
    if (!this.burning.length) return;
    this.burning = this.burning.filter((b) => now < b.until && this.bodies.state[b.id] !== State.Gone);
    for (const b of this.burning) {
      if (now < b.next) continue;
      b.next = now + CAR.lick;
      this.effects.flame(this.carAt(b.id), Math.min(1, (b.until - now) / 2));
    }
  }

  // ------------------------------------------------------------------------------------------
  // Glass
  // ------------------------------------------------------------------------------------------

  private breakPane(i: number, cause: Cause, push: Vec3): void {
    if (!this.paneAlive[i]) return;
    this.paneAlive[i] = 0;
    this.glassBroken++;
    const pane = this.panes[i];
    this.damage += pane.value;
    this.grid.remove(this.pieces.length + i);
    const run = this.carrier.get(pane.host);
    const at = run ? run.fb.place(pane.pos) : pane.pos;
    const vel = run ? run.fb.velocityAt(at) : [0, 0, 0];
    this.meshes.setPane(i, false);
    this.effects.shatter(pane, at, vel, push, this.time);
    this.emit('glassBroken', { pane: i, value: pane.value, building: pane.building, at: [at[0], at[1], at[2]], cause });
  }

  /** Queue every whole pane within `reach` of `at` to break when a wave from there, at `speed` m/s, gets to it. */
  private glassWave(at: Vec3, reach: number, speed: number, cause: Cause, push: number, flat = false): number {
    let n = 0;
    for (const p of this.panes) {
      if (!this.paneAlive[p.id]) continue;
      const d = [p.pos[0] - at[0], p.pos[1] - at[1], flat ? 0 : p.pos[2] - at[2]];
      const l = Math.hypot(d[0], d[1], d[2]);
      if (l > reach || (flat && p.pos[2] > reach * 0.45)) continue;
      // every pane in the nearer half goes; further out, fewer and fewer
      if (l > reach * 0.5 && Math.random() < ((l / reach - 0.5) / 0.5) * 0.9) continue;
      const k = (push * (1 - 0.6 * (l / reach))) / (l || 1);
      this.glassQueue.push({ t: this.time + l / speed, pane: p.id, cause, push: [d[0] * k, d[1] * k, d[2] * k] });
      n++;
    }
    return n;
  }

  // ------------------------------------------------------------------------------------------
  // The four damage calls
  // ------------------------------------------------------------------------------------------

  private report(pieces: number, glass: number): DamageReport {
    const buildings = [...this.touched];
    this.settle();
    return { pieces, glass, buildings };
  }

  /** How far `at` is from piece `id`'s box as built. */
  private boxDistance(id: number, at: ArrayLike<number>): number {
    const p = this.pieces[id];
    let s = 0;
    for (let a = 0; a < 3; a++) {
      const d = Math.max(0, Math.abs(at[a] - p.pos[a]) - p.size[a] / 2);
      s += d * d;
    }
    return Math.sqrt(s);
  }

  blast(at: Vec3, radius: number, power = 1): DamageReport {
    this.cause = 'blast';
    const { bodies, pieces } = this;
    let n = 0;
    const thrown: number[] = [];
    const throwMotion = new Map<number, Motion>();
    const scarred: number[] = [];
    for (let id = 0; id < pieces.length; id++) {
      const state = bodies.state[id];
      if (state === State.Gone) continue;
      const p = pieces[id];
      const c = state === State.Fixed ? p.pos : this.where(id);
      if (Math.abs(c[0] - at[0]) > radius + 16 || Math.abs(c[1] - at[1]) > radius + 16) continue;
      const d = state === State.Fixed ? this.boxDistance(id, at) : Math.hypot(c[0] - at[0], c[1] - at[1], c[2] - at[2]);
      // what stands just outside the radius is left damaged: the hole's edge is ragged, not cut
      if (d > radius && d < radius * 1.3 && state === State.Fixed && p.prop < 0 && scarred.length < 36) scarred.push(id);
      if (d > radius) continue;
      this.touchCar(p, 0.06 + 0.2 * (d / radius));
      const dir = normalize([c[0] - at[0], c[1] - at[1], c[2] - at[2] + 0.01]);
      const fall = 1 - 0.7 * (d / radius);
      const speed = (14 * power * fall) / Math.sqrt(1 + p.mass / 3);
      const v: Vec3 = [dir[0] * speed + rand(-1, 1), dir[1] * speed + rand(-1, 1), dir[2] * speed + 2 * power * fall];
      if (state === State.Loose) {
        const o = bodies.vel.subarray(3 * id, 3 * id + 3);
        throwMotion.set(id, { v: [o[0] + v[0], o[1] + v[1], o[2] + v[2]], w: [rand(-3, 3), rand(-3, 3), rand(-2, 2)] });
        thrown.push(id);
        continue;
      }
      if (state === State.Fixed && p.prop >= 0) {
        n += this.releaseProp(p.prop, () => v);
        continue;
      }
      if (state === State.Carried) {
        // blown off the falling block that carries it
        const run = this.carrier.get(id);
        if (run) this.shed(run, id, v);
        continue;
      }
      // the nearest and smallest go to dust and fragments; carriers come out as chunks; the rest fly whole
      const mode: Mode = state !== State.Fixed ? 'loose' : d < radius * 0.4 && p.mass < 2.5 ? 'gone' : p.carrier >= 0 || d < radius * 0.55 ? 'chunk' : 'loose';
      if (this.release(id, mode, v, [rand(-3, 3), rand(-3, 3), rand(-2, 2)])) n++;
    }
    if (thrown.length) bodies.rewrite(thrown, (i) => throwMotion.get(i)!);
    bodies.scar(scarred);
    const glass = this.glassWave(at, radius * this.tuning.glassReach, this.tuning.sound, 'blast', 9 * power);
    this.effects.blast(at, radius);
    this.effects.chips(at, [0, 0, 2], Math.round(10 + radius * 3), 9 + radius * 0.6, this.time, 0.5);
    this.cause = 'collapse';
    return this.report(n, glass);
  }

  tube(from: Vec3, to: Vec3, radius: number, speed: number): DamageReport {
    this.cause = 'tube';
    const { bodies, pieces } = this;
    const dir = normalize([to[0] - from[0], to[1] - from[1], to[2] - from[2]]);
    const lo = [0, 1, 2].map((a) => Math.min(from[a], to[a]) - radius - 16);
    const hi = [0, 1, 2].map((a) => Math.max(from[a], to[a]) + radius + 16);
    let n = 0;
    const thrown: number[] = [];
    const throwMotion = new Map<number, Motion>();
    const scarred: number[] = [];
    for (let id = 0; id < pieces.length; id++) {
      const state = bodies.state[id];
      if (state === State.Gone || state === State.Carried) continue;
      const p = pieces[id];
      const c = state === State.Fixed ? p.pos : this.where(id);
      if (c[0] < lo[0] || c[0] > hi[0] || c[1] < lo[1] || c[1] > hi[1]) continue;
      const s = segmentDistance(c, from, to);
      const on: Vec3 = [from[0] + (to[0] - from[0]) * s.t, from[1] + (to[1] - from[1]) * s.t, from[2] + (to[2] - from[2]) * s.t];
      const d = state === State.Fixed ? this.boxDistance(id, on) : s.d;
      // what stands just beside the path is left damaged: the hole's edge is ragged, not cut
      if (d > radius && d < radius + 1.1 && state === State.Fixed && p.prop < 0 && scarred.length < 24) scarred.push(id);
      if (d > radius) continue;
      this.touchCar(p, 0);
      // pushed along the path, and a little out of its way
      const out = normalize([c[0] - on[0] + rand(-0.3, 0.3), c[1] - on[1] + rand(-0.3, 0.3), c[2] - on[2] + rand(-0.3, 0.3)]);
      const push = (speed * rand(0.22, 0.4)) / Math.sqrt(1 + p.mass / 2);
      const v: Vec3 = [dir[0] * push + out[0] * rand(1, 4), dir[1] * push + out[1] * rand(1, 4), dir[2] * push + out[2] * rand(1, 4) + 1];
      if (state === State.Loose) {
        throwMotion.set(id, { v, w: [rand(-4, 4), rand(-4, 4), rand(-3, 3)] });
        thrown.push(id);
        continue;
      }
      if (state === State.Fixed && p.prop >= 0) {
        n += this.releaseProp(p.prop, () => v);
        continue;
      }
      const mode: Mode = state !== State.Fixed ? 'loose' : d < radius * 0.35 && p.mass < 2.5 && Math.random() < 0.6 ? 'gone' : 'chunk';
      if (this.release(id, mode, v, [rand(-4, 4), rand(-4, 4), rand(-3, 3)])) {
        n++;
        if (n % 3 === 0) this.effects.wisp(c, v, this.dustOf(p));
      }
    }
    if (thrown.length) bodies.rewrite(thrown, (i) => throwMotion.get(i)!);
    bodies.scar(scarred);
    let glass = 0;
    for (const p of this.panes) {
      if (!this.paneAlive[p.id]) continue;
      const s = segmentDistance(p.pos, from, to);
      // glass breaks a little wider than the hole, by its middle; and any pane the hole itself reaches goes,
      // however wide the pane (a wide one clipped at its edge is otherwise left standing in the way)
      if (s.d > radius * 1.6 + 0.8) {
        if (s.d > radius + Math.max(p.size[0], p.size[1], p.size[2]) / 2) continue;
        let far = 0;
        for (let a = 0; a < 3; a++) far += Math.max(0, Math.abs(from[a] + (to[a] - from[a]) * s.t - p.pos[a]) - p.size[a] / 2) ** 2;
        if (far > radius * radius) continue;
      }
      this.breakPane(p.id, 'tube', [dir[0] * speed * 0.2, dir[1] * speed * 0.2, dir[2] * speed * 0.2]);
      glass++;
    }
    this.cause = 'collapse';
    return this.report(n, glass);
  }

  groundShock(at: Vec3, radius: number, power = 1): DamageReport {
    this.cause = 'shock';
    const { bodies, pieces } = this;
    const g: Vec3 = [at[0], at[1], 0];
    this.view.addCrater(g[0], g[1], radius * 0.55);
    let n = 0;
    const thrown: number[] = [];
    const throwMotion = new Map<number, Motion>();
    for (let id = 0; id < pieces.length; id++) {
      const state = bodies.state[id];
      if (state === State.Gone || state === State.Carried) continue;
      const p = pieces[id];
      const c = state === State.Fixed ? p.pos : this.where(id);
      const flat = Math.hypot(c[0] - g[0], c[1] - g[1]);
      if (flat > radius * 1.6) continue;
      const out: [number, number] = flat > 0.01 ? [(c[0] - g[0]) / flat, (c[1] - g[1]) / flat] : [1, 0];
      const fall = Math.max(0, 1 - flat / (radius * 1.6));
      if (state !== State.Fixed) {
        // rubble and cars already loose or lying about: tossed
        if (c[2] > 3 || flat > radius) continue;
        const v: Vec3 = [out[0] * 3 * fall, out[1] * 3 * fall, (6 * power * fall) / Math.sqrt(1 + p.mass / 4)];
        if (state === State.Loose) {
          throwMotion.set(id, { v, w: [rand(-3, 3), rand(-3, 3), rand(-1, 1)] });
          thrown.push(id);
        } else if (this.release(id, 'loose', v)) n++;
        continue;
      }
      if (p.prop >= 0) {
        // cars are lifted, out to 1.6 radii, and the nearest are set off; posts, signs and masts go over inside the radius
        const car = p.kind === Kind.Car;
        if (car && flat < radius * 0.7) this.touchCar(p, 0.05 + flat / 40);
        if (!car && flat > radius) continue;
        const lift = car ? 7 * power * fall + 1 : 2.5 * power * fall;
        n += this.releaseProp(p.prop, () => [out[0] * (car ? 3 : 5) * fall + rand(-0.5, 0.5), out[1] * (car ? 3 : 5) * fall + rand(-0.5, 0.5), lift]);
        continue;
      }
      // the ground storey's supports inside the radius are crushed; its facade inside 0.6 radii is thrown out
      if (p.storey !== 0 || flat > radius) continue;
      if (p.carrier >= 0) {
        if (this.release(id, 'chunk', [out[0] * rand(1, 4), out[1] * rand(1, 4), rand(0.5, 2.5)])) {
          n++;
          this.effects.squib([c[0], c[1], 1.4], out, 0, this.dustOf(p));
          this.effects.chips([c[0], c[1], 1.2], [0, 0, 1], 6, 7, this.time, 0.4);
        }
      } else if (p.kind === Kind.Panel && flat < radius * 0.6) {
        if (this.release(id, 'chunk', [out[0] * rand(2, 6), out[1] * rand(2, 6), rand(1, 3)])) n++;
      }
    }
    if (thrown.length) bodies.rewrite(thrown, (i) => throwMotion.get(i)!);
    const glass = this.glassWave(g, radius * this.tuning.glassReach, 220, 'shock', 6 * power, true);
    this.effects.ring(g, radius);
    this.effects.chips([g[0], g[1], 0.3], [0, 0, 5], Math.round(16 + radius * 2), 10, this.time, 0.45, [0.42, 0.33, 0.24]);
    this.cause = 'collapse';
    return this.report(n, glass);
  }

  pressureWave(from: Vec3, to: Vec3, radius: number, speed: number): DamageReport {
    const length = Math.hypot(to[0] - from[0], to[1] - from[1], to[2] - from[2]);
    let glass = 0;
    for (const p of this.panes) {
      if (!this.paneAlive[p.id]) continue;
      const s = segmentDistance(p.pos, from, to);
      if (s.d > radius) continue;
      // the source comes level with the pane, then the wave crosses to it at the speed of sound
      const t = (s.t * length) / Math.max(1, speed) + s.d / this.tuning.sound;
      const on = [from[0] + (to[0] - from[0]) * s.t, from[1] + (to[1] - from[1]) * s.t, from[2] + (to[2] - from[2]) * s.t];
      const k = 5 / (s.d || 1);
      this.glassQueue.push({ t: this.time + t, pane: p.id, cause: 'pressure', push: [(p.pos[0] - on[0]) * k, (p.pos[1] - on[1]) * k, (p.pos[2] - on[2]) * k] });
      glass++;
    }
    return { pieces: 0, glass, buildings: [] };
  }

  beam(at: Vec3, dir: Vec3, depth: number, radius: number): DamageReport {
    this.cause = 'beam';
    const { bodies, pieces } = this;
    const to: Vec3 = [at[0] + dir[0] * depth, at[1] + dir[1] * depth, at[2] + dir[2] * depth];
    let n = 0;
    const scarred: number[] = [];
    for (let id = 0; id < pieces.length; id++) {
      const state = bodies.state[id];
      if (state === State.Gone || state === State.Carried) continue;
      const p = pieces[id];
      const c = state === State.Fixed ? p.pos : this.carAt(id);
      if (Math.abs(c[0] - at[0]) > depth + radius + 8 || Math.abs(c[1] - at[1]) > depth + radius + 8) continue;
      const s = segmentDistance(c, at, to);
      const on: Vec3 = [at[0] + (to[0] - at[0]) * s.t, at[1] + (to[1] - at[1]) * s.t, at[2] + (to[2] - at[2]) * s.t];
      const d = state === State.Fixed ? this.boxDistance(id, on) : s.d - Math.min(p.size[0], p.size[1], p.size[2]) / 2;
      if (d > radius && d < radius + 0.8 && state === State.Fixed && p.prop < 0 && scarred.length < 8) scarred.push(id);
      if (d > radius) continue;
      if (p.kind === Kind.Car) {
        this.touchCar(p, 0.12);
        continue;
      }
      if (state === State.Loose) continue;
      // cut out: it comes away from the cut and drops; the smallest are burnt off
      const out = normalize([c[0] - on[0] + rand(-0.3, 0.3), c[1] - on[1] + rand(-0.3, 0.3), 0]);
      const v: Vec3 = [out[0] * rand(0.3, 1.5) - dir[0], out[1] * rand(0.3, 1.5) - dir[1], rand(-1, 0)];
      if (state === State.Fixed && p.prop >= 0) n += this.releaseProp(p.prop, () => v);
      else if (this.release(id, state !== State.Fixed ? 'loose' : p.mass < 1.2 ? 'gone' : 'chunk', v, [rand(-1.5, 1.5), rand(-1.5, 1.5), rand(-1, 1)])) n++;
    }
    bodies.scar(scarred);
    let glass = 0;
    for (const p of this.panes) {
      if (!this.paneAlive[p.id] || segmentDistance(p.pos, at, to).d > radius * 1.2 + Math.max(p.size[0], p.size[1], p.size[2]) / 2) continue;
      this.breakPane(p.id, 'beam', [dir[0] * 2, dir[1] * 2, dir[2] * 2]);
      glass++;
    }
    this.effects.burn(at, dir, this.time);
    this.cause = 'collapse';
    return this.report(n, glass);
  }

  wash(at: Vec3, strength: number): void {
    this.effects.wash(at, Math.max(0, Math.min(1, strength)));
  }

  shove(from: Vec3, to: Vec3, radius: number, velocity: Vec3): ShoveReport {
    const { bodies, pieces } = this;
    const now = this.time;
    const impulse: Vec3 = [0, 0, 0];
    let n = 0;
    const took = (k: { impulse: Vec3 }) => {
      n++;
      for (let a = 0; a < 3; a++) impulse[a] += k.impulse[a];
    };
    const spin = (): Vec3 => [rand(-4, 4), rand(-4, 4), rand(-3, 3)];
    // loose pieces in flight, where the solver last had them and moved on from there
    if (bodies.loose.size) {
      const reach = radius + 4.5;
      const lo = [0, 1, 2].map((a) => Math.min(from[a], to[a]) - reach);
      const hi = [0, 1, 2].map((a) => Math.max(from[a], to[a]) + reach);
      const thrown: number[] = [];
      const motion = new Map<number, Motion>();
      for (const id of bodies.loose) {
        if (thrown.length >= SHOVE.most) break;
        if (now - this.shoved[id] < SHOVE.rest || this.queued[id]) continue;
        const c = bodies.estimate(id);
        if (c[0] < lo[0] || c[0] > hi[0] || c[1] < lo[1] || c[1] > hi[1] || c[2] < lo[2] || c[2] > hi[2]) continue;
        const rot = bodies.rot.subarray(4 * id, 4 * id + 4);
        const dir = touch(from, to, radius, c, rot, bodies.size.subarray(3 * id, 3 * id + 3));
        const k = dir && knock(dir, velocity, bodies.vel.subarray(3 * id, 3 * id + 3), pieces[id].mass);
        if (!k) continue;
        const p = pieces[id];
        bodies.place(id, c, rot);
        if (k.closing >= SHOVE.breakAt && !bodies.broken[id] && p.prop < 0 && Math.max(p.size[0], p.size[1], p.size[2]) >= 0.9) {
          // hit hard and whole: it breaks, as a piece that lands does
          const thin = p.size.indexOf(Math.min(...p.size));
          bodies.breakUp(id, [0, 1, 2].map((a) => (a === thin ? 1 : rand(0.6, 0.9))));
          this.effects.chips(c, k.v, 3, Math.min(10, k.closing * 0.15), now, 0.45, this.toneOf(p));
          this.effects.wisp(c, k.v, this.dustOf(p));
        }
        motion.set(id, { v: k.v, w: spin() });
        thrown.push(id);
        this.shoved[id] = now;
        took(k);
      }
      if (thrown.length) bodies.rewrite(thrown, (i) => motion.get(i)!);
    }
    // falling blocks: the pieces riding one are where they were built, in the block's own frame
    for (const run of this.blocks) {
      if (!run || !run.carried.size) continue;
      const { fb } = run;
      const a = fb.home(from), b = fb.home(to);
      const lo = [0, 1, 2].map((k) => Math.min(a[k], b[k]) - radius);
      const hi = [0, 1, 2].map((k) => Math.max(a[k], b[k]) + radius);
      if ([0, 1, 2].some((k) => hi[k] < fb.spec.lo[k] || lo[k] > fb.spec.hi[k])) continue;
      let shed = 0;
      for (const id of run.carried) {
        if (shed >= SHOVE.most) break;
        const p = pieces[id];
        if ([0, 1, 2].some((k) => hi[k] < p.pos[k] - p.size[k] / 2 || lo[k] > p.pos[k] + p.size[k] / 2)) continue;
        const dir = touch(a, b, radius, p.pos, [0, 0, 0, 1], p.size);
        if (!dir) continue;
        const moving = fb.velocityAt(fb.place(p.pos));
        const k = knock(qrot(fb.rot, dir), velocity, moving, p.mass);
        if (!k) continue;
        // (a piece that comes off a block goes on at three quarters of the block's speed there, plus this kick)
        this.shed(run, id, [k.v[0] - moving[0] * 0.75, k.v[1] - moving[1] * 0.75, k.v[2] - moving[2] * 0.75], k.closing >= SHOVE.breakAt && p.kind !== Kind.Car ? 'chunk' : 'loose');
        shed++;
        took(k);
      }
    }
    return { pieces: n, impulse };
  }

  // ------------------------------------------------------------------------------------------
  // The rules: what a damaged building does next
  // ------------------------------------------------------------------------------------------

  /** For every building touched since the last call: what no longer stands falls, and an overloaded storey is put on the clock. */
  private settle(): void {
    for (let guard = 0; guard < 6 && this.touched.size; guard++) {
      const list = [...this.touched];
      this.touched.clear();
      for (const b of list) {
        const s = this.structures[b];
        for (const part of s.unsupported()) {
          // a big part hangs for a moment before it goes; small ones drop at once
          if (part.structural < s.rules.smallPart) this.fall(b, part);
          else if (this.fallAt[b] === Infinity) this.fallAt[b] = this.time + this.tuning.hang;
        }
        if (this.waveAt[b] === Infinity && s.overloaded()) this.waveAt[b] = this.time + this.tuning.beat;
        // (down once what is coming down has come down, not when it starts)
        if (!this.down[b] && !this.blocks.some((r) => r && r.building === b && !r.over) && s.standingShare() < 0.25) {
          this.down[b] = 1;
          const building = this.district.buildings[b];
          this.emit('buildingDown', { building: b, number: building.number, value: building.value, at: [building.x, building.y, 0] });
        }
      }
    }
  }

  /** The connection rule's verdict on one part: a small one falls as pieces, a big one as one body. */
  private fall(b: number, part: Part): void {
    const s = this.structures[b];
    if (part.structural >= s.rules.smallPart) {
      // it comes down on whatever of its building is under it: the storey that failed is the one under its lowest slab
      let under = Infinity;
      for (const id of part.pieces) {
        const p = this.pieces[id];
        if (p.kind === Kind.Slab) under = Math.min(under, p.pos[2] - p.size[2] / 2);
      }
      const storey = under < Infinity ? Math.max(0, Math.round((under - CLEAR) / H)) : -1;
      if (this.startBlock(b, part.pieces, storey, [], part)) return;
    }
    s.remove(part.pieces);
    for (const id of part.pieces) {
      const o = this.outward(b, this.pieces[id].pos);
      this.release(id, 'loose', [o[0] * rand(0, 1.5), o[1] * rand(0, 1.5), -0.4], [rand(-1, 1), rand(-1, 1), rand(-0.5, 0.5)]);
    }
    this.touched.delete(b);
  }

  /** Everything in `ids` goes down as one block. `storey`: the storey that failed under it (-1: none). `hinge`: carriers it turns on. */
  private startBlock(b: number, ids: number[], storey: number, hinge: number[], part?: Part): boolean {
    const slot = this.blocks.indexOf(null);
    if (slot < 0 || !ids.length) return false;
    const building = this.district.buildings[b];
    const s = this.structures[b];
    let mass = 0;
    const com: Vec3 = [0, 0, 0];
    const lo: Vec3 = part ? [...part.lo] : [Infinity, Infinity, Infinity];
    const hi: Vec3 = part ? [...part.hi] : [-Infinity, -Infinity, -Infinity];
    for (const id of ids) {
      const p = this.pieces[id];
      mass += p.mass;
      for (let a = 0; a < 3; a++) {
        com[a] += p.mass * p.pos[a];
        if (!part) {
          lo[a] = Math.min(lo[a], p.pos[a] - p.size[a] / 2);
          hi[a] = Math.max(hi[a], p.pos[a] + p.size[a] / 2);
        }
      }
    }
    for (let a = 0; a < 3; a++) com[a] /= mass;
    const plateau = COLLAPSE.plateau;
    const lower: number[] = [];
    const spec: BlockSpec = { mass, com, lo, hi, floor: 0, lower: [], own: [], hinge: [] };
    if (storey >= 0) {
      // (the underside is the slab over the failed storey, whatever facade hangs below it)
      lo[2] = storey * H + CLEAR;
      spec.floor = storey * H + COLLAPSE.bed;
      for (let k = storey - 1; k >= 0; k--) {
        // what stands of each storey below resists; a storey already gutted resists less
        const share = s.standingCarriers(k).reduce((a, c) => a + building.carriers[k][c].area, 0) / s.designArea[k];
        spec.lower.push({ plateau: plateau * s.capacity[k] * share, mass: building.storeyMass[k], height: H });
        lower.push(k);
      }
      for (let k = storey + 1; k < building.storeys; k++) spec.own.push({ plateau: plateau * s.capacity[k], mass: building.storeyMass[k], height: H });
      spec.hinge = hinge.map((c) => [building.carriers[storey][c].x, building.carriers[storey][c].y, storey * H + CLEAR]);
    } else {
      // cut off some other way: it drops onto whatever of its building stands under it, or the ground
      spec.floor = this.floorUnder(b, lo, hi);
      const band: StoreyBand = { plateau: 0.3 * mass * G, mass, height: hi[2] - lo[2] };
      spec.own.push(band);
    }
    const run: BlockRun = { slot, building: b, storey, fb: new FallingBlock(spec), carried: new Set(ids), lower, hinge, panels: [], panes: [], over: false, pending: 0 };
    s.remove(ids);
    for (const id of ids) {
      this.grid.remove(id);
      this.carrier.set(id, run);
      const p = this.pieces[id];
      if (p.kind === Kind.Panel || p.kind === Kind.Roof) run.panels.push(id);
      for (const k of this.hosted.get(id) ?? []) {
        if (!this.paneAlive[k]) continue;
        run.panes.push(k);
        this.grid.remove(this.pieces.length + k);
        this.meshes.setPane(k, true, slot);
      }
    }
    this.bodies.park(ids, State.Carried, slot);
    this.meshes.setBlock(slot, com, run.fb.pos, run.fb.rot);
    this.blocks[slot] = run;
    if (storey >= 0) {
      this.emit('storeyFailed', { building: b, storey, cause: 'overload', at: [building.x, building.y, storey * H + CLEAR / 2] });
      // what hangs below its underside goes at once: the failed storey's facade bursts out, columns left hanging drop
      for (const id of ids) {
        const p = this.pieces[id];
        if (p.pos[2] > lo[2] - 0.1) continue;
        const o = this.outward(b, p.pos);
        if (p.carrier >= 0) this.shed(run, id, [o[0] * rand(0, 2), o[1] * rand(0, 2), -1], 'chunk');
        else this.shed(run, id, [o[0] * rand(2, 6), o[1] * rand(2, 6), rand(0, 2)]);
      }
    }
    return true;
  }

  /** The top of whatever of building `b` still stands under the box `lo`..`hi` (0: the ground). */
  private floorUnder(b: number, lo: Vec3, hi: Vec3): number {
    const building = this.district.buildings[b];
    let top = 0;
    for (let id = building.first; id < building.end; id++) {
      if (this.bodies.state[id] !== State.Fixed) continue;
      const p = this.pieces[id];
      if (!p.structural || p.pos[2] > lo[2]) continue;
      if (p.pos[0] + p.size[0] / 2 < lo[0] || p.pos[0] - p.size[0] / 2 > hi[0] || p.pos[1] + p.size[1] / 2 < lo[1] || p.pos[1] - p.size[1] / 2 > hi[1]) continue;
      top = Math.max(top, p.pos[2] + p.size[2] / 2);
    }
    return Math.min(top, lo[2]);
  }

  /** A piece comes off the block that carries it. */
  private shed(run: BlockRun, id: number, kick: Vec3, mode: Mode = 'loose'): void {
    if (!run.carried.has(id)) return;
    // (it goes on turning as the block turns, and a little more: floors come down flat, not tumbling)
    const w = run.fb.spin;
    const more = this.pieces[id].kind === Kind.Slab ? 0.25 : 1.2;
    if (!this.release(id, mode, kick, [w[0] + rand(-more, more), w[1] + rand(-more, more), w[2] + rand(-more, more) * 0.5], run)) return;
    run.carried.delete(id);
    run.fb.shed(this.pieces[id].mass);
  }

  /** A storey under a falling block is crushed: its carriers to chunks, its slab and facade knocked loose. */
  private crushStorey(b: number, storey: number, run: BlockRun, tell = true): void {
    const building = this.district.buildings[b];
    const s = this.structures[b];
    const vz = Math.min(-1, run.fb.vel[2] * 0.7);
    let any = false;
    for (let id = building.first; id < building.end; id++) {
      const p = this.pieces[id];
      if (p.storey !== storey || this.bodies.state[id] !== State.Fixed || !s.isStanding(id)) continue;
      const o = this.outward(b, p.pos);
      any = true;
      if (p.carrier >= 0) this.release(id, Math.random() < 0.3 ? 'gone' : 'chunk', [o[0] * rand(1, 4), o[1] * rand(1, 4), vz]);
      else if (p.kind === Kind.Slab) this.release(id, 'loose', [o[0] * rand(0, 2), o[1] * rand(0, 2), vz], [rand(-0.3, 0.3), rand(-0.3, 0.3), rand(-0.2, 0.2)]);
      else this.release(id, Math.random() < 0.25 ? 'gone' : 'loose', [o[0] * rand(3, 8), o[1] * rand(3, 8), vz * 0.5]);
    }
    if (!any || !tell) return;
    this.emit('storeyFailed', { building: b, storey, cause: 'crushed', at: [building.x, building.y, storey * H + CLEAR / 2] });
    // dust driven out all round at the crush line
    const z = storey * H + 1.6;
    const tint = building.tone >= BRICK_TONE ? DUST.brick : DUST.concrete;
    const [hx, hy] = [(building.hi[0] - building.lo[0]) / 2, (building.hi[1] - building.lo[1]) / 2];
    for (let k = 0; k < 10; k++) {
      const side = k % 4;
      const u = rand(-1, 1);
      const at = side === 0 ? [building.x - hx, building.y + u * hy] : side === 1 ? [building.x + hx, building.y + u * hy] : side === 2 ? [building.x + u * hx, building.y - hy] : [building.x + u * hx, building.y + hy];
      const out = side === 0 ? [-1, 0] : side === 1 ? [1, 0] : side === 2 ? [0, -1] : [0, 1];
      this.effects.squib([at[0], at[1], z], out, vz, k % 3 === 0 ? tint : DUST.concrete);
    }
  }

  /** One wave of the overload rule on building `b`. */
  private wave(b: number): void {
    this.waveAt[b] = Infinity;
    const s = this.structures[b];
    const c = s.overloaded();
    if (!c) return;
    const building = this.district.buildings[b];
    for (const k of c.carriers) this.crushCarrier(b, c.storey, k);
    if (c.status === 'hinge') this.startBlock(b, s.partAbove(c.storey), c.storey, c.standing);
    else if (c.status === 'failing') this.waveAt[b] = this.time + this.tuning.wave;
    // glass near the supports that went
    for (let k = building.paneFirst; k < building.paneEnd; k++) {
      const p = this.panes[k];
      if (!this.paneAlive[k] || Math.abs(p.storey - c.storey) > 0 || Math.random() < 0.5) continue;
      if (c.carriers.some((i) => Math.hypot(building.carriers[c.storey][i].x - p.pos[0], building.carriers[c.storey][i].y - p.pos[1]) < 9)) this.breakPane(k, 'collapse', [p.out[0] * 4, p.out[1] * 4, 0]);
    }
    this.touched.add(b);
  }

  /** A carrier gives way: crushed to a chunk where it stood, with dust. */
  private crushCarrier(b: number, storey: number, k: number): void {
    const c = this.district.buildings[b].carriers[storey][k];
    for (const id of c.pieces) {
      const o = this.outward(b, this.pieces[id].pos);
      if (!this.release(id, 'chunk', [o[0] * rand(1, 3), o[1] * rand(1, 3), rand(-0.5, 0.5)])) continue;
      const at = [c.x, c.y, storey * H + 1.5];
      this.effects.squib(at, o, -1, this.dustOf(this.pieces[id]));
      this.effects.chips(at, [0, 0, 0.5], 6, 6, this.time, 0.4);
    }
  }

  /** Move every falling block one step, and act on what it did. */
  private stepBlocks(): void {
    for (const run of this.blocks) {
      if (!run) continue;
      const { fb } = run;
      const b = run.building;
      if (run.over) {
        // finished: its slot is free once the last of its pieces has been handed over
        if (run.pending <= 0) this.blocks[run.slot] = null;
        else {
          fb.coast(DT);
          this.meshes.setBlock(run.slot, fb.spec.com, fb.pos, fb.rot);
        }
        continue;
      }
      const building = this.district.buildings[b];
      let over = false;
      for (const ev of fb.step(DT)) {
        if (ev.type === 'crush') {
          this.crushStorey(b, run.lower[ev.index], run);
          this.crackBlock(run, 0.35);
        } else if (ev.type === 'landed') {
          for (let k = 0; k < 8; k++) this.effects.surge([building.x + rand(-8, 8), building.y + rand(-8, 8), fb.spec.floor], 0.9, [building.x, building.y]);
          this.crackBlock(run, 0.5);
          // what was left standing of the failed storey (carriers with nothing on them) goes under it
          if (run.storey >= 0) this.crushStorey(b, run.storey, run, false);
        } else if (ev.type === 'hingeBroke') {
          for (const k of run.hinge) this.crushCarrier(b, run.storey, k);
        } else if (ev.type === 'ground') {
          for (let k = 0; k < 12; k++) this.effects.surge([building.x + rand(-9, 9), building.y + rand(-9, 9), 1], 1.2, [building.x, building.y]);
        } else over = true;
      }
      this.meshes.setBlock(run.slot, fb.spec.com, fb.pos, fb.rot);
      if (over) {
        // done, stopped, or leaning too far: whatever still rides it goes on as loose pieces
        for (const id of [...run.carried]) this.shed(run, id, [rand(-0.5, 0.5), rand(-0.5, 0.5), 0], this.pieces[id].carrier >= 0 ? 'chunk' : 'loose');
        run.over = true;
        this.touched.add(b);
        continue;
      }
      // pieces that have reached the heap are let go
      const rz = fb.releaseZ;
      if (rz > -Infinity) {
        let squibs = 0;
        for (const id of run.carried) {
          const p = this.pieces[id];
          const at = fb.place(p.pos);
          if (at[2] - p.size[2] / 2 > rz) continue;
          const o = this.outward(b, at);
          if (p.carrier >= 0) this.shed(run, id, [o[0] * rand(1, 4), o[1] * rand(1, 4), 0], Math.random() < 0.3 ? 'gone' : 'chunk');
          else if (p.kind === Kind.Slab) this.shed(run, id, [o[0] * rand(0, 2.5), o[1] * rand(0, 2.5), 0]);
          else this.shed(run, id, [o[0] * rand(2, 7), o[1] * rand(2, 7), rand(0, 2)], Math.random() < 0.2 ? 'gone' : 'loose');
          if (p.kind === Kind.Panel && squibs++ < 2) this.effects.squib(at, o, fb.vel[2] * 0.5, this.dustOf(p));
        }
      }
      // on the way: it sheds facade and loses its glass, faster the more it leans and once it is being crushed
      const hurry = (fb.phase === 'crushing' ? 3 : 1) * (1 + 8 * fb.tilt);
      if (fb.phase !== 'hinged' || fb.tilt > 0.02) {
        if (run.panels.length && Math.random() < run.panels.length * 0.012 * hurry * DT) {
          const id = run.panels[Math.floor(Math.random() * run.panels.length)];
          const o = this.outward(b, fb.place(this.pieces[id].pos));
          this.shed(run, id, [o[0] * rand(2, 5), o[1] * rand(2, 5), rand(0, 1.5)]);
        }
        const breaks = run.panes.length * 0.5 * hurry * DT;
        const count = Math.floor(breaks) + (Math.random() < breaks % 1 ? 1 : 0);
        for (let k = 0; k < count && run.panes.length; k++) {
          const pane = run.panes[Math.floor(Math.random() * run.panes.length)];
          this.breakPane(pane, 'collapse', [this.panes[pane].out[0] * 3, this.panes[pane].out[1] * 3, 0]);
        }
        if (this.stepIndex % 30 === 0) run.panes = run.panes.filter((k) => this.paneAlive[k]);
      }
    }
  }

  /** Cracks spread through the lowest storeys of a block when it lands on something. */
  private crackBlock(run: BlockRun, amount: number): void {
    let low = Infinity;
    for (const id of run.carried) low = Math.min(low, this.pieces[id].pos[2]);
    for (const id of run.carried) {
      const p = this.pieces[id];
      if (p.pos[2] < low + 3 * H && Math.random() < 0.3) this.bodies.crack(id, amount * rand(0.6, 1.6));
    }
    this.bodies.onDraw();
  }

  // ------------------------------------------------------------------------------------------
  // The clock
  // ------------------------------------------------------------------------------------------

  /** One fixed step of everything. Returns a promise if it started a readback. */
  private tick(): Promise<void> | null {
    const now = this.time;
    if (this.glassQueue.length) {
      const due = this.glassQueue.filter((g) => g.t <= now);
      if (due.length) {
        this.glassQueue = this.glassQueue.filter((g) => g.t > now);
        for (const g of due) this.breakPane(g.pane, g.cause, g.push);
      }
    }
    for (let b = 0; b < this.waveAt.length; b++) {
      if (now >= this.fallAt[b]) {
        // what has hung cut off for its moment goes now
        this.fallAt[b] = Infinity;
        for (const part of this.structures[b].unsupported()) this.fall(b, part);
        this.touched.add(b);
      }
      if (now >= this.waveAt[b]) this.wave(b);
    }
    this.stepBlocks();
    this.stepCars();
    this.settle();
    this.flush();
    const stepped = this.bodies.step(this.view.timestamps && this.stepIndex % 3 === 0);
    this.stepIndex++;
    this.view.time.value = this.time;
    if (stepped && this.stepIndex % this.tuning.readEvery === 0 && !this.bodies.busy) return this.bodies.read().then((r) => this.react(r));
    return null;
  }

  /** Act on a readback: dust where things hit, pieces that landed break again, rubble at rest is frozen. */
  private react(r: Readback | null): void {
    if (!r) return;
    const { bodies } = this;
    const now = this.time;
    const pick = <T,>(list: T[], most: number) => (list.length <= most ? list : list.filter(() => Math.random() < most / list.length));
    const breaking: number[] = [];
    for (const h of pick(r.impacts, 60)) {
      const id = h.piece;
      const p = this.pieces[id];
      const at = bodies.pos.subarray(3 * id, 3 * id + 3);
      // (dust where something heavy stops: a slab raises a cloud, a brick a puff)
      if (at[2] < 14 && Math.random() < 0.4) this.effects.surge(at, Math.min(1.4, (0.5 + h.lost / 14) * Math.min(1, 0.25 + p.mass / 5)));
      if (p.kind === Kind.Car || p.prop >= 0 || bodies.broken[id] || breaking.length >= this.tuning.breaksPerRead) continue;
      if (Math.max(p.size[0], p.size[1], p.size[2]) < 0.9) continue;
      // it lands and breaks again: what is left is an irregular chunk; what came off it flies as fragments
      const s = p.size;
      const thin = s.indexOf(Math.min(...s));
      bodies.breakUp(id, [0, 1, 2].map((a) => (a === thin ? 1 : rand(0.62, 0.92))));
      breaking.push(id);
      this.effects.chips(at, [0, 0, 1.2], 2, Math.min(8, h.lost * 0.5), now, 0.45, this.toneOf(p));
    }
    if (breaking.length) bodies.rewrite(breaking);
    // rubble lying still is frozen where it lies, sooner when the cap is near
    const busy = bodies.loose.size / this.tuning.looseCap;
    const need = busy > 0.8 ? this.tuning.restBusy : busy > 0.5 ? (this.tuning.rest + this.tuning.restBusy) / 2 : this.tuning.rest;
    const freeze = r.resting.filter((x) => x.seconds >= need && bodies.state[x.piece] === State.Loose).map((x) => x.piece);
    if (freeze.length) {
      // nothing lies in a heap as a clean box: what came to rest whole is broken where it lies
      for (const id of freeze) {
        const p = this.pieces[id];
        if (bodies.broken[id] || p.prop >= 0 || Math.max(p.size[0], p.size[1], p.size[2]) < 0.9) continue;
        const thin = p.size.indexOf(Math.min(...p.size));
        bodies.breakUp(id, [0, 1, 2].map((a) => (a === thin ? 1 : rand(0.7, 0.95))));
      }
      bodies.freeze(freeze);
      for (const id of freeze) {
        const box = bodies.bounds(id);
        this.grid.insert(id, box.lo, box.hi);
      }
    }
  }

  update(dt: number): void {
    this.acc += Math.min(0.1, dt);
    let steps = 0;
    while (this.acc >= DT - 1e-4 && steps < 2) {
      this.tick();
      this.acc -= DT;
      steps++;
    }
    if (this.acc > DT) this.acc = 0;
    this.effects.update(steps * DT, this.camera);
  }

  async stepOnce(): Promise<void> {
    const wait = this.tick();
    if (wait) await wait;
    this.effects.update(DT, this.camera);
  }

  render(camera: THREE.Camera): void {
    this.camera = camera;
    this.view.render(camera);
  }

  resize(width: number, height: number): void {
    this.view.resize(width, height);
  }

  setDust(on: boolean): void {
    this.effects.dustOn = on;
  }

  // ------------------------------------------------------------------------------------------
  // Queries
  // ------------------------------------------------------------------------------------------

  sweep(from: Vec3, to: Vec3, radius: number): SweepHit | null {
    const hit = this.grid.sweep(from, to, radius);
    const length = Math.hypot(to[0] - from[0], to[1] - from[1], to[2] - from[2]);
    // the ground: the capsule's lowest point reaches z = 0
    const dz = to[2] - from[2];
    const tg = from[2] <= radius ? 0 : dz < 0 ? (radius - from[2]) / dz : Infinity;
    if (tg <= 1 && (!hit || tg < hit.t)) {
      return { point: [from[0] + (to[0] - from[0]) * tg, from[1] + (to[1] - from[1]) * tg, from[2] + dz * tg], normal: [0, 0, 1], distance: tg * length, building: -1, material: 'ground', kind: 'ground', id: -1 };
    }
    if (!hit) return null;
    const n = this.pieces.length;
    if (hit.id >= n) {
      const pane = this.panes[hit.id - n];
      return { point: hit.point, normal: hit.normal, distance: hit.t * length, building: pane.building, material: 'glass', kind: 'pane', id: pane.id };
    }
    const p = this.pieces[hit.id];
    return { point: hit.point, normal: hit.normal, distance: hit.t * length, building: p.building, material: MATERIAL_NAMES[p.material], kind: 'piece', id: p.id };
  }

  stats(): WorldStats {
    const c = this.bodies.counts;
    return {
      pieces: this.pieces.length + this.panes.length, bodies: this.pieces.length, panes: this.panes.length, fixed: c.fixed, loose: c.loose, frozen: c.frozen, carried: c.carried, gone: c.gone,
      looseCap: this.tuning.looseCap, peakLoose: this.bodies.peakLoose, glassBroken: this.glassBroken, damage: this.damage, value: this.district.value,
      buildingsDown: this.down.reduce((a, d) => a + d, 0), blocks: this.blocks.filter(Boolean).length, time: this.time,
    };
  }

  reset(): void {
    this.bodies.reset();
    for (const s of this.structures) s.restore();
    this.fillGrid();
    this.paneAlive.fill(1);
    this.meshes.resetPanes();
    this.blocks.fill(null);
    this.carrier.clear();
    this.releases = [];
    this.glassQueue = [];
    this.queued.fill(0);
    this.shoved.fill(-Infinity);
    this.fuse.fill(Infinity);
    this.chained.fill(0);
    this.burnt.fill(0);
    this.burning = [];
    this.meshes.resetCars();
    this.waveAt.fill(Infinity);
    this.fallAt.fill(Infinity);
    this.down.fill(0);
    this.touched.clear();
    this.damage = 0;
    this.glassBroken = 0;
    this.effects.clear();
    this.view.clearCraters();
  }
}
