// THE WORLD'S INTERFACE. Player code imports this file and nothing else from src/world or src/render.
//
// The world is a small district of a test city: numbered buildings that stand for free, can be
// damaged at any point, and fail by two rules (connection and overload: see structure.ts). It
// owns the renderer, the scene, the GPU physics and the effects. Player code owns the camera,
// the player's own meshes (add them to `world.scene`) and the frame loop:
//
//   const world = await createWorld({ canvas });
//   function frame() {
//     world.update(dt);              // physics, rules, effects
//     ...move the player, using world.sweep() to find what it would hit...
//     world.render(camera);
//     requestAnimationFrame(frame);
//   }
//
// Units: metres, seconds, tonnes, dollars. z is up (give the camera `up.set(0, 0, 1)`). The
// ground is z = 0. Points are [x, y, z]. The district is centred on the origin and
// `world.district.extent` metres to each side; streets run along x and along y.
//
// Nothing here needs a player: every call works from code. src/debug/main.ts is a working
// example of everything below (a camera, the loop, each call, the events, the stats).
//
// The player is not a solver body. The solver has no continuous collision and its results come
// back a frame or two late, so move the player on the CPU and ask `sweep` what it would hit.
// To go through a building, call `tube` along the way the player went. To fly through rubble
// in the air, call `shove` every step with the stretch the player covered: it knocks loose
// pieces aside, breaks nothing that stands, and says what momentum that took.
//
// Cars take big hits only. Most hits crumple a car and throw it: a ram, a ground shock, falling
// rubble, or a blast that lands more than 1.5 m from it break its glass out, knock off the panels
// nearest the hit, dent or crush its roof by how hard the hit is, and shove, roll or flip it. Two
// things set its fuel off: a blast that lands on it or within 1.5 m of its body, or a beam that
// cuts into its tank (under the rear seat, ahead of the rear axle). A car that goes up (a small
// blast of its own, fire and smoke, the car thrown and left burnt out) crumples and throws the
// cars round it, and sets one off only if that car's tank is within 2.4 m of its own, and then
// 2.5 to 4.5 s later. Parked as the district parks them no two tanks are that close, so a chain
// needs cars thrown together first. Nothing else in the district burns. (cars-props.ts CAR_RULES.)

import type * as THREE from 'three/webgpu';
import type { V2WorldStats } from '../physics/types.ts';
import type { District, MaterialName, Vec3 } from './types.ts';

export type { Building, District, MaterialName, Pane, Piece, Vec3 } from './types.ts';
export type { V2WorldStats } from '../physics/types.ts';
export { H as STOREY_HEIGHT } from './types.ts';

export interface WorldOptions {
  canvas: HTMLCanvasElement;
  /** The same seed gives the same district. Default 7. */
  seed?: number;
  /** Physics engine backend: 'v2' (WebGPU AVBD + 6-DOF + Voronoi + fluid, default) or 'legacy'. */
  engine?: 'v2' | 'legacy';
  /** Most bodies loose in the solver at once. Default 3000 (measured: see README "Budgets"). */
  looseCap?: number;
  /** Dust on or off. Default on. */
  dust?: boolean;
  /**
   * Broken pieces collide as the convex hull of the chunk that is drawn, instead of as a box a
   * little inside it. Default off: hulls cost two to three times the solver step (measured:
   * README, "Budgets") for a difference that does not show from ten metres.
   */
  hulls?: boolean;
  /** Solver iterations per step. Default 8. */
  iterations?: number;
}

/** What a damage call did at once. What the building then does about it arrives as events. */
export interface DamageReport {
  /** Pieces broken out of standing structures or knocked loose in the street. */
  pieces: number;
  /** Panes broken now or queued to break (a pressure wave breaks them with a delay). */
  glass: number;
  /** Buildings whose structure was touched (indices into `district.buildings`). */
  buildings: number[];
  /** Optional material ram drag in [0, 1] (~0.02 glass/drywall, ~0.28 concrete/brick, ~0.55 steel/core). */
  resistance?: number;
  /** Optional tactile impact hitstop duration in seconds (e.g. 0.035..0.05 on heavy steel/core ram). */
  hitstop?: number;
}

/** What a `shove` met. */
export interface ShoveReport {
  /** Loose pieces knocked aside, and pieces knocked off a falling block. */
  pieces: number;
  /** The momentum they were given, tonne-metres a second: what hit them lost it. */
  impulse: Vec3;
}

export interface SweepHit {
  /** Where the capsule's centre is when it first touches. */
  point: Vec3;
  /** Unit surface normal at the touch, pointing back at the capsule. */
  normal: Vec3;
  /** Metres travelled from `from` to the touch (0: it started touching). */
  distance: number;
  /** Index into `district.buildings` of the building the thing hit belongs to (rubble keeps the building it came from), or -1 for the ground and street things. */
  building: number;
  /** What was hit. 'ground' is the desert floor and the road. */
  material: MaterialName | 'ground';
  /** 'piece': a built piece (`id` is its piece id). 'pane': glass (`id` is its pane id). 'ground': z = 0. */
  kind: 'piece' | 'pane' | 'ground';
  id: number;
}

export interface WorldStats {
  /** Everything that can break: solver bodies plus glass panes. */
  pieces: number;
  bodies: number;
  panes: number;
  /** Bodies by state. `loose` are being simulated now; `frozen` are rubble at rest; `carried` ride a falling block. */
  fixed: number;
  loose: number;
  frozen: number;
  carried: number;
  /** Bodies turned to dust and drawn-only fragments. */
  gone: number;
  /** The cap on `loose`, and the most that have been loose at once since the last reset. */
  looseCap: number;
  peakLoose: number;
  glassBroken: number;
  /** Running damage total since the last reset, dollars, and what the whole district is worth. */
  damage: number;
  value: number;
  buildingsDown: number;
  /** Falling blocks in motion now. */
  blocks: number;
  /** Seconds of world time since it was made. */
  time: number;
}

/** Events, by name, with what each carries. Listen with `world.on(name, handler)`. */
export interface WorldEvents {
  /** A built piece left its place for good: broken out, crushed, or come down with a falling part. */
  pieceDestroyed: { piece: number; value: number; material: MaterialName; building: number; at: Vec3 };
  /** A storey gave way: by the overload rule ('overload'), or crushed by what came down on it ('crushed'). */
  storeyFailed: { building: number; storey: number; cause: 'overload' | 'crushed'; at: Vec3 };
  /** Less than a quarter of the building still stands. Sent once per building per reset. */
  buildingDown: { building: number; number: string; value: number; at: Vec3 };
  /** A pane broke. `cause` is the call or rule that broke it. */
  glassBroken: { pane: number; value: number; building: number; at: Vec3; cause: 'blast' | 'tube' | 'shock' | 'pressure' | 'beam' | 'collapse' };
  /** A car went up. `piece` is the car's piece id; `chain` is true when another car set it off. */
  carExploded: { piece: number; value: number; at: Vec3; chain: boolean };
}

/** World.glow: glows drawn over the finished frame. */
export interface WorldGlow {
  readonly scene: THREE.Scene;
  occlude(material: THREE.Material): void;
}

export interface World {
  /** The generated district: buildings (position, storeys, bounds, number), streets, every piece and pane. Read-only. */
  readonly district: District;
  /** The three.js scene and renderer. Add the player's meshes to the scene; do not remove the world's. */
  readonly scene: THREE.Scene;
  readonly renderer: THREE.WebGPURenderer;
  /** The sun's direction (unit, from the scene towards the sun), for the player's own lighting or lens effects. */
  readonly sun: THREE.Vector3;
  /**
   * Light the player adds over the finished frame, after the world's haze and its smoke and fire, so
   * smoke never covers a glow in front of it: the eye beams. Add additive meshes and sprites with
   * node materials that write no depth to `scene`, and pass each material to `occlude`, so it hides
   * behind the scene's surfaces as a depth test would. Lights still go in the world's `scene`.
   */
  readonly glow: WorldGlow;
  /** The GPU in use, as far as the browser says. */
  readonly adapter: { vendor: string; architecture: string; description: string; fallback: boolean; webglRenderer: string };

  /**
   * Blast at `at`. Breaks out the pieces within `radius` and throws them outward (the smallest
   * and nearest go to dust and fragments); loose rubble and cars inside are thrown too (a car it lands on or within 1.5 m
   * of goes up); glass
   * breaks out to about 3 radii, nearest first. `power` scales how hard things are thrown
   * (1: about 14 m/s at the centre). The buildings touched then answer by the two rules.
   */
  blast(at: Vec3, radius: number, power?: number): DamageReport;

  /**
   * A body flying from `from` to `to`: the pieces within `radius` of that line are knocked loose
   * and pushed along it (at a share of `speed`, m/s), leaving a hole; glass breaks a little
   * wider; a car it reaches is crumpled and thrown along it. For the ram: call it with the segment the player covered this frame, or with the
   * whole chord through a building.
   */
  tube(from: Vec3, to: Vec3, radius: number, speed: number): DamageReport;

  /**
   * A shock into the ground at `at` (its z is ignored): a crater mark, the ground-floor columns
   * and core walls within `radius` crushed, street things inside knocked down, cars out to 1.6
   * radii lifted and crumpled (none set off), glass broken out to about 3 radii with a delay by distance. `power` scales the
   * lift (1: a car at the centre leaves the ground at about 7 m/s).
   */
  groundShock(at: Vec3, radius: number, power?: number): DamageReport;

  /**
   * A pressure wave along the line `from` to `to`, moving at `speed` m/s (a supersonic pass):
   * glass only. Each pane within `radius` of the line is struck when the wave reaches it: the time
   * the source takes to come level with it, plus the time sound takes to cross to it. Panes within
   * half the radius break out, those within about four fifths are punched through, and the
   * furthest crack.
   */
  pressureWave(from: Vec3, to: Vec3, radius: number, speed: number): DamageReport;

  /**
   * A melting beam that strikes at `at`, coming along `dir` (unit); it looks `depth` metres past
   * `at` for what it strikes, and `radius` is how near a car must be to be heated. The glass it
   * crosses breaks. A car it cuts into loses its glass and goes up only if the cut reaches its fuel
   * tank. The first solid piece it strikes melts where it is
   * struck: a straight trench across the face, across a column or girder, the short way across a
   * panel or slab, or along the way the beam is swept. The trench deepens while the beam stays on
   * it (concrete about 0.17 m a second, steel 0.15) and its edges glow white-hot, cool through
   * orange and dull red, and end scorched dark over 7 s; slag drips from it. Most of the way
   * through, the piece becomes two bodies along the trench, still standing, and the side that will
   * lose its support sags (a column's upper half leans and settles, the halves of a girder, slab or
   * panel droop). Melted through (all but the last twelfth of the section, which tears), they part: a gap opens along the cut, each cut face is a molten
   * cap that cools like the trench, the piece leaves the building's frame, and a half nothing holds
   * drops (it is never thrown); what loses its support then goes by the building's own rules. When
   * the district is short of bodies the piece is not split: melted through, it drops whole. On the
   * ground it only scars. Call it a dozen times a second while the beam is held (each call is 0.08 s
   * of beam), with where the beam ends now.
   */
  beam(at: Vec3, dir: Vec3, depth: number, radius: number): DamageReport;

  /**
   * A jet blowing down on the ground at `at` (its z is ignored), `strength` 0 to 1: dust is
   * lifted there and rolls outward. Drawn only: nothing is damaged. One puff a call.
   */
  wash(at: Vec3, strength: number): void;

  /**
   * A body that breaks nothing, flying from `from` to `to` at `velocity` (m/s) this step, a
   * sphere of `radius`: rubble in the air that it touches is knocked aside, and a falling block
   * it is inside loses the pieces it touches, which go on as loose rubble. A whole piece hit at
   * 30 m/s or more breaks. What stands, rubble at rest and glass are not touched: `sweep` sees
   * those. Loose pieces are taken to be where the solver last reported them (up to a fifth of a
   * second ago), moved on as they were then moving; one call shoves 24 pieces at most, and
   * a piece once shoved is left alone for a fifth of a second. Nothing loose and nothing falling:
   * it costs nothing.
   */
  shove(from: Vec3, to: Vec3, radius: number, velocity: Vec3): ShoveReport;

  /**
   * Swept capsule: the first thing a sphere of `radius` touches as its centre goes from `from`
   * to `to`, or null. Runs on the CPU against a coarse grid (the solver has no continuous
   * collision and answers late): standing pieces, glass, street things, rubble that has come to
   * rest, and the ground. It does not see pieces in flight or a falling block (`shove` does). Corners are
   * square: a hit may be reported up to 0.41 radii early at a corner.
   */
  sweep(from: Vec3, to: Vec3, radius: number): SweepHit | null;

  /** The whole district stands again, at once: every piece and pane back, dust gone, the damage total zero. */
  reset(): void;

  /** Counts and the running damage total. Cheap: call it every frame if you like. */
  stats(): WorldStats;

  /** Listen for an event. Returns a function that stops listening. Handlers run inside `update`, or inside the damage call that caused them. */
  on<K extends keyof WorldEvents>(type: K, handler: (event: WorldEvents[K]) => void): () => void;

  /**
   * Advance the world by `dt` seconds of real time (it takes fixed steps of 1/60 s, two at most
   * per call, and drops time it cannot keep up with). Call once a frame, then `render`.
   */
  update(dt: number): void;

  /**
   * Exactly one fixed step of 1/60 s, resolving once anything it read back from the GPU has been
   * acted on. For films and tests, where every run must do the same thing whatever the machine's
   * speed. Do not mix with `update` in one run.
   */
  stepOnce(): Promise<void>;

  /** Draw the world from `camera` (a z-up camera of the caller's). */
  render(camera: THREE.Camera): void;

  /** The canvas changed size (CSS pixels). */
  resize(width: number, height: number): void;

  /** Dust on or off (off also clears it). */
  setDust(on: boolean): void;

  /** Update the zero-lag kinematic GPU proxy for the player body (Physics v2). */
  setPlayerProxy?(pos: Vec3, vel: Vec3, radius: number, active?: boolean): void;

  /** Detailed Physics v2 telemetry (available when engine === 'v2'). */
  v2Stats?(): V2WorldStats;
}

/** Make the world: generates the district, starts the renderer and the solver. Throws if the browser has no WebGPU. */
export async function createWorld(options: WorldOptions): Promise<World> {
  if (options.engine === 'legacy') {
    const { DistrictWorld } = await import('./district.ts');
    return DistrictWorld.create(options);
  }
  const { WorldV2 } = await import('./world-v2.ts');
  return WorldV2.create(options);
}
