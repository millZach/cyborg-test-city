// The flight controller: how the pilot moves, as plain numbers. No three.js and no page: it is
// given what the keys ask for and a port onto the world (the swept test and three of the damage
// calls), and it moves a capsule. She is not a physics body: every step sweeps the capsule along
// the way she is going and decides what a touch means.
//
//   hover   up to 15 m/s any way, for looking and aiming
//   cruise  W: thrust along the line of sight, up to 90 m/s; the heading swings to where she looks
//   boost   Shift: a short wind-up, then a dash of about 400 m in a second and a half, which
//           sends the glass-only pressure wave along the way it went
//   ram     into a building faster than RAM.speed: a tube is punched along her path and she is slowed
//   slam    into the ground from above faster than SLAM.speed: the ground shock, and she lands hard
//   fall    X cuts the thrust and she drops; a thrust key relights it
//   rubble  loose pieces in the air and falling blocks: she knocks them aside and they knock her
//   beams   from her eyes along the line of sight, while held: they cut what they strike (the page
//           fires them, as it fires the blast, because where they strike depends on the camera)
//
// Units and axes are the world's: metres, seconds, z up. Angles: yaw turns about z from +x
// towards +y, pitch lifts the line of sight.

import type { DamageReport, ShoveReport, SweepHit, Vec3 } from '../world/api.ts';

/** What the controller needs of the world (the World in api.ts fits as it is). */
export interface WorldPort {
  sweep(from: Vec3, to: Vec3, radius: number): SweepHit | null;
  tube(from: Vec3, to: Vec3, radius: number, speed: number): DamageReport;
  groundShock(at: Vec3, radius: number, power?: number): DamageReport;
  pressureWave(from: Vec3, to: Vec3, radius: number, speed: number): DamageReport;
  shove(from: Vec3, to: Vec3, radius: number, velocity: Vec3): ShoveReport;
}

export const FLIGHT = {
  /** The capsule: a sphere this big swept along her path, and how far off a surface she is kept. */
  radius: 0.75,
  skin: 0.03,
  hoverSpeed: 15,
  cruiseSpeed: 90,
  /** m/s2: any way at hover speeds, forwards above them, and stopping. */
  hoverAccel: 60,
  cruiseAccel: 42,
  brake: 75,
  /**
   * Turning, with W held. `grip` is the m/s2 she can push across the way she is going: at cruise
   * it swings her heading at 2.8 rad/s, and an easy turn costs her no speed. A hard turn does:
   * with the line of sight more than `corner[0]` radians off her heading she asks for less speed,
   * down to `cornerLow` of it at `corner[1]` and beyond, and sheds what she has at up to `flare`
   * m/s2. Slower, the same grip swings her faster, so she comes round in a few metres and then has
   * to win her speed back at `cruiseAccel`. A wide turn is fast and a tight one is slow.
   */
  grip: 252,
  flare: 400,
  corner: [0.26, 1.22],
  cornerLow: 0.15,
  /** rad/s the dash's heading swings towards the line of sight. */
  boostTurnRate: 0.6,
  /** She leaves the ground at this speed, and will not take off for this long after landing (a slam, a set-down). */
  takeoff: 9,
  lockHard: 0.7,
  lockSoft: 0.3,
  /** Under this speed along the ground, with the descend key down, a touch on a floor is a landing. */
  landSpeed: 8,
  /** With the thrust cut: m/s2 down (twice real, so a drop is quick), and the fastest she falls. */
  gravity: 20,
  terminal: 90,
};

export const BOOST = {
  distance: 400,
  seconds: 1.5,
  /** Seconds between the key and the dash, and to charge again after one. */
  windup: 0.2,
  recharge: 3.5,
  /** Seconds to reach the top speed, and to come back down to cruise at the end. */
  rise: 0.1,
  fall: 0.3,
  /** The pressure wave: its reach to each side of the path, and the length of each stretch of path it is sent along. */
  waveRadius: 32,
  waveEvery: 15,
  /**
   * Metres ahead of her the wave is sent. She is just under the speed of sound, so the pressure
   * she pushes runs on in front: glass breaks as she comes up to it, in the player's view, not
   * behind her back. (Sent from where she is, it broke 12 to 17 m behind her.)
   */
  waveLead: 28,
};

export const RAM = {
  /** Speed into the surface (m/s) at which she goes through instead of sliding along. */
  speed: 30,
  /** Once through the face she keeps punching for `commit` seconds at anything over `commitSpeed`, so a ram ends outside. */
  commit: 0.5,
  commitSpeed: 6,
  /** The tube: its radius, and how far ahead of her it is cut each time. */
  radius: 1.3,
  lead: 3,
  /** What a punch costs her, m/s: for the hit, and for each piece and each pane knocked out (she gains none back while the ram lasts). */
  loss: 4,
  lossPerPiece: 2,
  lossPerPane: 0.5,
  /** The speed a ram never takes her below. */
  floor: 22,
};

export const RUBBLE = {
  /** How far past her capsule she reaches loose rubble in the air (m): her arms and legs. */
  reach: 0.35,
  /** Tonnes she counts as when rubble takes momentum off her: herself, and the thrust behind her. */
  mass: 12,
  /**
   * Rubble slows her, the way she was going, to this and no further: a little over the ram's
   * threshold. Slower than that it does not slow her at all. Otherwise a building full of loose
   * rubble that she flew into would hold her: she could no longer punch her way out through its
   * far wall.
   */
  floor: 36,
  /** A knock of less than this (m/s) is not told to the page. */
  felt: 1.5,
};

export const LASER = {
  /** How far the beams reach (m). */
  reach: 600,
  /** Seconds between the cuts they make while they are held, and how deep and how wide each cut is (m). */
  every: 0.08,
  depth: 2.2,
  radius: 0.7,
};

export const SLAM = {
  /** Speed down into the ground (m/s) that makes a landing a slam. */
  speed: 35,
  /** The ground shock: radius at the threshold, metres more per m/s over it, and the most. */
  radius: 8,
  radiusPerSpeed: 0.12,
  radiusMost: 16,
  /** Seconds before a slam that she turns feet first. */
  brace: 0.35,
};

export type Mode = 'landed' | 'flying' | 'falling';

export interface FlightState {
  /** The middle of the capsule. */
  pos: Vec3;
  vel: Vec3;
  mode: Mode;
  /** How she came to be on the ground: a slam ('hard'), a set-down or a fall ('soft'), or she started there ('none'). */
  landing: 'hard' | 'soft' | 'none';
  /** Seconds on the ground since she landed. */
  landedFor: number;
  boost: {
    /** 0 to 1: a dash needs 1. */
    charge: number;
    phase: 'ready' | 'windup' | 'dash';
    /** Seconds into the wind-up or the dash. */
    t: number;
    dir: Vec3;
    /** How far along her way the pressure wave has been sent. */
    mark: Vec3;
    /** What rams during the dash have left of its speed (1: all of it). */
    scale: number;
    /** The key was down last step (a dash starts on the press, not while it is held). */
    held: boolean;
  };
  /** Seconds of ram left: see RAM.commit. */
  ramFor: number;
  /** A slam is less than SLAM.brace seconds away: she turns feet first. */
  brace: boolean;
  time: number;
}

export interface FlightInput {
  /** W less S, D less A, Space less (Ctrl or C): each -1, 0 or 1. */
  forward: number;
  strafe: number;
  climb: number;
  /** Shift is down. */
  boost: boolean;
  /** X is down: the thrust is cut. */
  cut: boolean;
  /** The line of sight (the camera's). */
  yaw: number;
  pitch: number;
}

export type FlightEvent =
  | { type: 'takeoff' }
  | { type: 'boost'; phase: 'windup' | 'dash' | 'end' }
  | { type: 'wave'; glass: number }
  | { type: 'ram'; at: Vec3; speed: number; pieces: number; glass: number; building: number }
  | { type: 'bump'; speed: number }
  /** Rubble in the air: `pieces` of it knocked aside, and what that did to her speed (m/s). */
  | { type: 'rubble'; pieces: number; speed: number }
  | { type: 'slam'; at: Vec3; speed: number; radius: number }
  | { type: 'land'; speed: number };

export const NO_INPUT: FlightInput = { forward: 0, strafe: 0, climb: 0, boost: false, cut: false, yaw: 0, pitch: 0 };

/** Where a run starts: standing at the north end of the west street, looking down it. */
export function startOf(district: { streets: { xs: number[] }; extent: number }): { x: number; y: number; yaw: number; pitch: number } {
  return { x: district.streets.xs[0], y: district.extent + 34, yaw: -Math.PI / 2, pitch: 0 };
}

/** She stands on the ground at (x, y). */
export function startOnGround(x: number, y: number): FlightState {
  return {
    pos: [x, y, FLIGHT.radius + FLIGHT.skin], vel: [0, 0, 0], mode: 'landed', landing: 'none', landedFor: 0,
    boost: { charge: 1, phase: 'ready', t: 0, dir: [1, 0, 0], mark: [x, y, 0], scale: 1, held: false },
    ramFor: 0, brace: false, time: 0,
  };
}

// ---------------------------------------------------------------------------------------------
// Small vector helpers (the world's own are not part of its interface)
// ---------------------------------------------------------------------------------------------

export const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const scale = (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
export const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const length = (a: Vec3): number => Math.hypot(a[0], a[1], a[2]);
export const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export function normalize(a: Vec3): Vec3 {
  const l = length(a) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
}
export const smoothstep = (a: number, b: number, x: number): number => {
  const t = Math.max(0, Math.min(1, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

/** `v` moved towards `target` by at most `step`. */
export function moveTowards(v: Vec3, target: Vec3, step: number): Vec3 {
  const d = sub(target, v);
  const l = length(d);
  return l <= step ? [target[0], target[1], target[2]] : add(v, scale(d, step / l));
}

/** The unit vector `a` turned towards the unit vector `b` by at most `angle` radians. */
export function turnTowards(a: Vec3, b: Vec3, angle: number): Vec3 {
  const c = Math.max(-1, Math.min(1, dot(a, b)));
  const between = Math.acos(c);
  if (between <= angle) return [b[0], b[1], b[2]];
  const s = Math.sin(between);
  // (dead astern there is no one way round: she holds her heading)
  if (s < 1e-4) return [a[0], a[1], a[2]];
  const k = angle / between;
  return normalize(add(scale(a, Math.sin((1 - k) * between) / s), scale(b, Math.sin(k * between) / s)));
}

/** The line of sight for a yaw and a pitch, and the level direction to its right. */
export const lookDirection = (yaw: number, pitch: number): Vec3 => [Math.cos(pitch) * Math.cos(yaw), Math.cos(pitch) * Math.sin(yaw), Math.sin(pitch)];
export const rightOf = (yaw: number): Vec3 => [Math.sin(yaw), -Math.cos(yaw), 0];

// ---------------------------------------------------------------------------------------------
// The rules, each a small function of its own
// ---------------------------------------------------------------------------------------------

/** The dash's speed `t` seconds in: up to a top speed, held, and back down to cruise, covering BOOST.distance in BOOST.seconds. */
export function boostSpeed(t: number): number {
  const { distance, seconds, rise, fall } = BOOST;
  const cruise = FLIGHT.cruiseSpeed;
  // distance = cruise * (rise + fall) / 2 + top * (seconds - (rise + fall) / 2)
  const top = (distance - (cruise * (rise + fall)) / 2) / (seconds - (rise + fall) / 2);
  if (t <= 0 || t >= seconds) return cruise;
  if (t < rise) return cruise + (top - cruise) * (t / rise);
  if (t > seconds - fall) return cruise + (top - cruise) * ((seconds - t) / fall);
  return top;
}

/** The fastest she may go: hover speed without forward thrust, cruise speed with it, the dash's own speed during a dash. */
export function speedLimit(forward: number, dashSeconds = -1): number {
  if (dashSeconds >= 0) return boostSpeed(dashSeconds);
  return forward > 0 ? FLIGHT.cruiseSpeed : FLIGHT.hoverSpeed;
}

/** The velocity the keys ask for. */
export function targetVelocity(input: FlightInput): Vec3 {
  const h = FLIGHT.hoverSpeed;
  const r = rightOf(input.yaw);
  // W: along the line of sight, up to cruise. S: back along the ground at hover speed.
  const along = input.forward > 0 ? scale(lookDirection(input.yaw, input.pitch), FLIGHT.cruiseSpeed) : scale([Math.cos(input.yaw), Math.sin(input.yaw), 0], input.forward * h);
  const t: Vec3 = [along[0] + r[0] * input.strafe * h, along[1] + r[1] * input.strafe * h, along[2] + input.climb * h];
  const limit = speedLimit(input.forward);
  const l = length(t);
  return l > limit ? scale(t, limit / l) : t;
}

/** The share of the speed asked for that she goes for when it lies `off` radians from the way she is going: all of it in an easy turn, little of it in a turn back. */
export const cornerSpeed = (off: number): number => 1 - (1 - FLIGHT.cornerLow) * smoothstep(FLIGHT.corner[0], FLIGHT.corner[1], off);

/** One step of thrust: the velocity `v` on its way to `target`. */
export function steer(v: Vec3, target: Vec3, dt: number): Vec3 {
  const speed = length(v);
  const want = length(target);
  const slow = FLIGHT.hoverSpeed + 0.5;
  // hovering: straight to what is asked, any way
  if (speed <= slow && want <= slow) return moveTowards(v, target, FLIGHT.hoverAccel * dt);
  // no forward thrust asked (the keys let go, or S, or sideways only): brake in a straight line
  if (want <= slow) return moveTowards(v, target, (speed < 1 ? FLIGHT.hoverAccel : FLIGHT.brake) * dt);
  if (speed < 1e-3) return moveTowards(v, target, FLIGHT.hoverAccel * dt);
  // cruising: her velocity goes for what is asked (less of it the harder the turn), pushed across
  // her motion as hard as the thrusters grip and against it as hard as she can flare; speed itself
  // is won only at the thrust's own rate
  const goal = scale(target, cornerSpeed(Math.acos(Math.max(-1, Math.min(1, dot(v, target) / (speed * want))))));
  const d = sub(goal, v);
  const along = dot(d, v) / speed;
  const across = length(sub(d, scale(v, along / speed)));
  const need = Math.hypot(along / (along < 0 ? FLIGHT.flare : FLIGHT.grip), across / FLIGHT.grip);
  const next = add(v, scale(d, need > dt ? dt / need : 1));
  const most = speed + (speed < FLIGHT.hoverSpeed ? FLIGHT.hoverAccel : FLIGHT.cruiseAccel) * dt;
  const l = length(next);
  return l > most ? scale(next, most / l) : next;
}

/**
 * Does a touch on a building or a street thing go through it? `into` is her speed into the
 * surface; `committed` is true while a ram is under way.
 */
export function rams(kind: SweepHit['kind'], into: number, committed = false): boolean {
  if (kind === 'ground') return false;
  return into >= (committed ? RAM.commitSpeed : RAM.speed);
}

/** Her speed after a punch that knocked out `pieces` pieces and `panes` panes. */
export const speedAfterRam = (speed: number, pieces: number, panes = 0): number => Math.min(speed, Math.max(RAM.floor, speed - RAM.loss - RAM.lossPerPiece * pieces - RAM.lossPerPane * panes));

/**
 * Her velocity after rubble has taken `impulse` (tonne-metres a second) off her. The way she
 * was going it slows her to RUBBLE.floor and no further (already slower, she keeps what she has);
 * across that it knocks her whichever way the rubble was going, without limit: a slab coming
 * down on her takes her with it.
 */
export function knocked(v: Vec3, impulse: Vec3): Vec3 {
  const speed = length(v);
  const next = sub(v, scale(impulse, 1 / RUBBLE.mass));
  if (speed < 1e-6) return next;
  const dir = scale(v, 1 / speed);
  const along = dot(next, dir);
  const least = Math.min(speed, RUBBLE.floor);
  return along >= least ? next : add(next, scale(dir, least - along));
}

/** Is a touch on the ground at `into` m/s downwards a slam? */
export const slams = (kind: SweepHit['kind'], into: number): boolean => kind === 'ground' && into >= SLAM.speed;

/** The ground shock a slam at `into` m/s fires: its radius and its power. */
export const slamShock = (into: number): { radius: number; power: number } => ({
  radius: Math.min(SLAM.radiusMost, SLAM.radius + Math.max(0, into - SLAM.speed) * SLAM.radiusPerSpeed),
  power: Math.max(0.8, Math.min(1.6, into / 60)),
});

export type Clip = 'Floating' | 'Flying' | 'Hard Landing' | 'Falling To Landing';

export interface AnimationChoice {
  /** 'flight' is `Floating` and `Flying` mixed by `fly`; the other two are the clips of those names. */
  set: 'flight' | 'Hard Landing' | 'Falling To Landing';
  /** The share of `Flying` in the flight mix: 0 hovering, 1 at speed. */
  fly: number;
  /** A landing clip is held at its first frame (in the air), run through once, or held at its last (standing). */
  play: 'loop' | 'start' | 'run' | 'end';
}

/** Which animation she should be in. */
export function animationFor(s: Pick<FlightState, 'mode' | 'landing' | 'vel' | 'brace'>): AnimationChoice {
  if (s.mode === 'landed') {
    if (s.landing === 'hard') return { set: 'Hard Landing', fly: 0, play: 'run' };
    return { set: 'Falling To Landing', fly: 0, play: s.landing === 'soft' ? 'run' : 'end' };
  }
  if (s.mode === 'falling') return s.brace ? { set: 'Hard Landing', fly: 0, play: 'start' } : { set: 'Falling To Landing', fly: 0, play: 'start' };
  if (s.brace) return { set: 'Hard Landing', fly: 0, play: 'start' };
  return { set: 'flight', fly: smoothstep(FLIGHT.hoverSpeed * 0.8, FLIGHT.hoverSpeed * 2, length(s.vel)), play: 'loop' };
}

/** The first thing on the line of sight along `forward` from the camera at `eye`, past the pilot (nothing between the camera and her counts), within `reach`. */
export function sight(world: Pick<WorldPort, 'sweep'>, eye: Vec3, forward: Vec3, pilot: Vec3, reach: number): SweepHit | null {
  const from = add(eye, scale(forward, Math.max(0, dot(sub(pilot, eye), forward))));
  return world.sweep(from, add(from, scale(forward, reach)), 0.05);
}

/**
 * Where a blast fired along `forward` from the camera at `eye` lands: the first thing on the
 * line of sight past the pilot, 3 m into it (so it bursts inside a wall, not on its face), or
 * on the ground where it touches. Null when the line of sight meets nothing within `reach`.
 */
export function blastPoint(world: Pick<WorldPort, 'sweep'>, eye: Vec3, forward: Vec3, pilot: Vec3, reach = 900): { at: Vec3; hit: SweepHit } | null {
  const hit = sight(world, eye, forward, pilot, reach);
  if (!hit) return null;
  return { at: hit.kind === 'ground' ? hit.point : add(hit.point, scale(forward, 3)), hit };
}

/**
 * Where the beams from her eyes end, and what they cut there: the first thing on the line of
 * sight, cut LASER.depth deep (the ground is only scarred: a hand's depth), or nothing, the
 * beams running out to LASER.reach in open sky.
 */
export function beamEnd(world: Pick<WorldPort, 'sweep'>, eye: Vec3, forward: Vec3, pilot: Vec3): { end: Vec3; cut: { at: Vec3; depth: number } | null } {
  const hit = sight(world, eye, forward, pilot, LASER.reach);
  if (!hit) return { end: add(eye, scale(forward, LASER.reach)), cut: null };
  return { end: hit.point, cut: { at: hit.point, depth: hit.kind === 'ground' ? 0.1 : LASER.depth } };
}

// ---------------------------------------------------------------------------------------------
// The step
// ---------------------------------------------------------------------------------------------

function land(s: FlightState, how: 'hard' | 'soft'): void {
  s.mode = 'landed';
  s.landing = how;
  s.landedFor = 0;
  s.vel = [0, 0, 0];
  s.ramFor = 0;
  s.brace = false;
}

/** Move her `dt` seconds along her velocity, deciding what each touch means. */
function advance(s: FlightState, input: FlightInput, dt: number, world: WorldPort, events: FlightEvent[]): void {
  let left = dt;
  let punched = 0;
  for (let k = 0; k < 5 && left > 1e-6; k++) {
    const speed = length(s.vel);
    const reach = speed * left;
    if (reach < 1e-6) return;
    const dir = scale(s.vel, 1 / speed);
    const to = add(s.pos, scale(dir, reach));
    const hit = world.sweep(s.pos, to, FLIGHT.radius);
    if (!hit) {
      s.pos = to;
      return;
    }
    // she is inside something (rubble that came to rest around her, a reset district): let her out
    if (hit.kind !== 'ground' && hit.distance <= 1e-6 && dot(hit.normal, dir) < -0.999) {
      s.pos = to;
      return;
    }
    // to the touch, then a hair off the surface
    s.pos = add(hit.point, scale(hit.normal, FLIGHT.skin));
    if (hit.kind === 'ground') s.pos[2] = FLIGHT.radius + FLIGHT.skin;
    left *= 1 - Math.min(1, hit.distance / reach);
    const into = -dot(s.vel, hit.normal);
    const floor = hit.normal[2] > 0.7;

    if (slams(hit.kind, into)) {
      const shock = slamShock(into);
      const at: Vec3 = [s.pos[0], s.pos[1], 0];
      world.groundShock(at, shock.radius, shock.power);
      events.push({ type: 'slam', at, speed: into, radius: shock.radius });
      land(s, 'hard');
      return;
    }
    if (floor && into > 0 && (s.mode === 'falling' || (input.climb < 0 && Math.hypot(s.vel[0], s.vel[1]) < FLIGHT.landSpeed))) {
      events.push({ type: 'land', speed: into });
      land(s, 'soft');
      return;
    }
    if (rams(hit.kind, into, s.ramFor > 0)) {
      // (two punches a step at most. A third thing in her way waits for the next step, and she keeps
      // her speed for it: sliding here would take all of it, head on, and leave her stopped inside the building)
      if (punched >= 2) return;
      // through it: a tube from just behind her to as far as she goes this step and a little on
      const report = world.tube(sub(s.pos, dir), add(s.pos, scale(dir, speed * left + RAM.lead)), RAM.radius, speed);
      punched++;
      if (report.pieces + report.glass > 0) {
        const after = speedAfterRam(speed, report.pieces, report.glass);
        s.vel = scale(dir, after);
        if (s.boost.phase === 'dash') s.boost.scale *= after / speed;
        s.ramFor = RAM.commit;
        events.push({ type: 'ram', at: [s.pos[0], s.pos[1], s.pos[2]], speed, pieces: report.pieces, glass: report.glass, building: hit.building });
        continue;
      }
      // (nothing gave: whatever she touched is not coming out of her way, and she slides along it)
    }
    // too slow, or a glancing touch: she slides along it
    if (into > 0) {
      s.vel = add(s.vel, scale(hit.normal, into));
      if (into > 6) events.push({ type: 'bump', speed: into });
      if (s.boost.phase === 'dash' && length(s.vel) > 1) s.boost.dir = normalize(s.vel);
    }
  }
}

/** Advance the pilot by `dt` seconds. Returns what happened, for the camera and the readout. */
export function stepFlight(s: FlightState, input: FlightInput, dt: number, world: WorldPort): FlightEvent[] {
  const events: FlightEvent[] = [];
  const b = s.boost;
  s.time += dt;
  s.ramFor = Math.max(0, s.ramFor - dt);
  const pressed = input.boost && !b.held;
  b.held = input.boost;
  const thrust = input.forward !== 0 || input.strafe !== 0 || input.climb > 0 || pressed;
  if (b.phase === 'ready') b.charge = Math.min(1, b.charge + dt / BOOST.recharge);

  if (s.mode === 'landed') {
    s.landedFor += dt;
    const lock = s.landing === 'hard' ? FLIGHT.lockHard : s.landing === 'soft' ? FLIGHT.lockSoft : 0;
    if (thrust && !input.cut && s.landedFor >= lock) {
      s.mode = 'flying';
      s.landing = 'none';
      s.vel = [0, 0, FLIGHT.takeoff];
      events.push({ type: 'takeoff' });
    } else {
      // what she stands on may have gone from under her
      if (!world.sweep(s.pos, [s.pos[0], s.pos[1], s.pos[2] - 0.5], FLIGHT.radius)) s.mode = 'falling';
      return events;
    }
  }

  if (s.mode === 'flying' && input.cut && b.phase !== 'dash') {
    s.mode = 'falling';
    b.phase = 'ready';
  } else if (s.mode === 'falling' && thrust && !input.cut) s.mode = 'flying';

  const wasDash = b.phase === 'dash';
  let ended = false;
  if (s.mode === 'falling') {
    // no thrust: she drops, and the air slowly takes her sideways speed
    const drag = Math.exp(-0.4 * dt);
    s.vel = [s.vel[0] * drag, s.vel[1] * drag, Math.max(-FLIGHT.terminal, s.vel[2] - FLIGHT.gravity * dt)];
  } else {
    const look = lookDirection(input.yaw, input.pitch);
    if (b.phase === 'ready' && pressed && b.charge >= 1) {
      b.phase = 'windup';
      b.t = 0;
      events.push({ type: 'boost', phase: 'windup' });
    } else if (b.phase === 'windup') {
      b.t += dt;
      if (b.t >= BOOST.windup) {
        b.phase = 'dash';
        b.t = 0;
        b.charge = 0;
        b.scale = 1;
        b.dir = look;
        b.mark = [s.pos[0], s.pos[1], s.pos[2]];
        events.push({ type: 'boost', phase: 'dash' });
      }
    }
    if (b.phase === 'dash') {
      // the dash: its own speed, steered only a little
      b.dir = turnTowards(b.dir, look, FLIGHT.boostTurnRate * dt);
      s.vel = scale(b.dir, boostSpeed(b.t + dt / 2) * b.scale);
      b.t += dt;
      ended = b.t >= BOOST.seconds;
    } else {
      const before = length(s.vel);
      s.vel = steer(s.vel, targetVelocity(input), dt);
      // (in the middle of a ram the thrusters do not win back what the wall takes)
      const after = length(s.vel);
      if (s.ramFor > 0 && after > before) s.vel = scale(s.vel, before / after);
    }
  }

  const from: Vec3 = [s.pos[0], s.pos[1], s.pos[2]];
  advance(s, input, dt, world, events);

  // rubble in the air along the way she went: knocked aside, and it knocks her
  const met = world.shove(from, s.pos, FLIGHT.radius + RUBBLE.reach, s.vel);
  if (met.pieces > 0) {
    const before = length(s.vel);
    // (on the ground she is braced: it goes round her)
    if ((s.mode as Mode) !== 'landed') {
      s.vel = knocked(s.vel, met.impulse);
      if (b.phase === 'dash' && before > 1) b.scale *= Math.min(1, length(s.vel) / before);
    }
    const felt = length(met.impulse) / RUBBLE.mass;
    if (felt >= RUBBLE.felt) events.push({ type: 'rubble', pieces: met.pieces, speed: felt });
  }

  if (wasDash || b.phase === 'dash') {
    const over = ended || s.mode !== 'flying';
    // the pressure wave: sent a stretch at a time along the way she is going, each stretch as its
    // start comes within BOOST.waveLead of her (the world times each pane from the call, as if the
    // source were at the stretch's start now)
    for (let k = 0; k < 4 && !over && dot(sub(b.mark, s.pos), b.dir) <= BOOST.waveLead; k++) {
      const next = add(b.mark, scale(b.dir, BOOST.waveEvery));
      const report = world.pressureWave(b.mark, next, BOOST.waveRadius, Math.max(FLIGHT.cruiseSpeed, length(s.vel)));
      events.push({ type: 'wave', glass: report.glass });
      b.mark = next;
    }
    if (over) {
      b.phase = 'ready';
      events.push({ type: 'boost', phase: 'end' });
    }
  } else if (s.mode !== 'flying') b.phase = 'ready';

  // a slam coming: the ground is less than SLAM.brace seconds off at this speed
  s.brace = false;
  if ((s.mode as Mode) !== 'landed' && -s.vel[2] >= SLAM.speed) {
    const ahead = world.sweep(s.pos, add(s.pos, scale(s.vel, SLAM.brace)), FLIGHT.radius);
    s.brace = ahead !== null && ahead.kind === 'ground';
  }
  return events;
}
