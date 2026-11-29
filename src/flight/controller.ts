// The pilot's controller: how she moves, in the air and on foot, as plain numbers. No three.js and no page: it is
// given what the keys ask for and a port onto the world (the swept test and three of the damage
// calls), and it moves a capsule. She is not a physics body: every step sweeps the capsule along
// the way she is going and decides what a touch means.
//
//   on foot W A S D runs her the way the camera faces, Alt walks, Shift sprints (fast enough to go
//           through a pane or a wall); she stands on the ground, on roofs and on floors, steps up
//           kerbs and rubble, and falls off edges
//   jump    Space on foot: a tap hops, holding it charges a leap of up to 80 m, let go on release
//   light   Space in the air lights the thrusters: from here on she flies
//   hover   up to 15 m/s any way, for looking and aiming
//   cruise  W: thrust along the line of sight, up to 90 m/s; the heading swings to where she looks
//   boost   Shift: a short wind-up, then a dash of about 400 m in a second and a half, which
//           sends the glass-only pressure wave along the way it went
//   ram     into a building faster than RAM.speed: a tube is punched along her path and she is slowed
//   slam    into the ground from above faster than SLAM.speed: the ground shock, and she lands hard
//   fall    X cuts the thrust and she drops; Space relights it. Coming down, she lands on her feet,
//           or, fast onto the ground, slams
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
  /** Seconds after a slam in which she does not move: the landing. */
  lockHard: 0.7,
  /** Under this speed along the ground, with the descend key down, a touch on a floor is a landing. */
  landSpeed: 8,
  /** Without thrust (a jump, a fall): m/s2 down (three times real, so a leap is quick and not a float), and the fastest she falls. */
  gravity: 30,
  terminal: 90,
};

export const FOOT = {
  /** m/s: walking (Alt held), running, and the sprint (Shift held), which is 101 km/h. */
  walkSpeed: 1.6,
  runSpeed: 6.5,
  sprintSpeed: 28,
  /** m/s2: up to a run and down from one; from a run up to the sprint (it takes a second); down from the sprint. */
  accel: 55,
  sprintAccel: 21.5,
  sprintBrake: 45,
  /** m/s2 she can push across the way she is running: faster than a run, her heading swings at this over her speed (2.4 rad/s at the full sprint). */
  grip: 67,
  /** rad/s she turns to face the way she is going. */
  faceRate: 14,
  /** Metres she steps up without a jump, and follows the floor down: a kerb, a lump of rubble, a roof's parapet. */
  step: 0.7,
  /** Speed into a wall or a pane (m/s) at which she goes through it, as a ram in flight does. Only the sprint reaches it. */
  ramSpeed: 24,
  /** In the air without thrust: m/s2 the keys can push her sideways. */
  airAccel: 14,
};

export const JUMP = {
  /** Seconds: Space let go within `tap` is a hop; held longer it charges, fully in `charge`. */
  tap: 0.15,
  charge: 1,
  /** Metres: a hop, and a leap at full charge (the tallest tower's roof is 66.6 m up). */
  hop: 1.5,
  height: 80,
  /** The height grows as this power of the charge, so half a charge is a third of the way up. */
  curve: 1.6,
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

/** 'landed': on her feet on something. 'flying': thrusters lit. 'falling': in the air without them (a jump, a drop). */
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
  /** The way she faces on foot (a yaw, as the line of sight's). In the air she faces where the camera looks. */
  facing: number;
  jump: {
    /** Seconds Space has been held on foot for a jump (-1: it is not being held for one). */
    charge: number;
    /** Space was down last step (a jump starts, and the thrusters light, on the press). */
    held: boolean;
  };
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
  /** Shift is down: the dash in flight, the sprint on foot. */
  boost: boolean;
  /** Alt is down: on foot she walks. */
  walk: boolean;
  /** X is down: the thrust is cut. */
  cut: boolean;
  /** The line of sight (the camera's). */
  yaw: number;
  pitch: number;
}

export type FlightEvent =
  /** The thrusters light, in the air. */
  | { type: 'takeoff' }
  /** She leaves her feet: `height` is how high the jump will take her (m), `charge` 0 to 1. */
  | { type: 'jump'; height: number; charge: number }
  /** She ran off an edge. */
  | { type: 'fall' }
  | { type: 'boost'; phase: 'windup' | 'dash' | 'end' }
  | { type: 'wave'; glass: number }
  | { type: 'ram'; at: Vec3; speed: number; pieces: number; glass: number; building: number; hitstop?: number; resistance?: number }
  | { type: 'bump'; speed: number }
  /** Rubble in the air: `pieces` of it knocked aside, and what that did to her speed (m/s). */
  | { type: 'rubble'; pieces: number; speed: number }
  | { type: 'slam'; at: Vec3; speed: number; radius: number }
  | { type: 'land'; speed: number };

export const NO_INPUT: FlightInput = { forward: 0, strafe: 0, climb: 0, boost: false, walk: false, cut: false, yaw: 0, pitch: 0 };

/** Where a run starts: standing at the north end of the west street, looking down it. */
export function startOf(district: { streets: { xs: number[] }; extent: number; start?: { x: number; y: number; yaw: number } }): { x: number; y: number; yaw: number; pitch: number } {
  if (district.start) return { x: district.start.x, y: district.start.y, yaw: district.start.yaw, pitch: 0 };
  return { x: district.streets.xs[0], y: district.extent + 34, yaw: -Math.PI / 2, pitch: 0 };
}

/** She stands on the ground at (x, y), facing `facing`. */
export function startOnGround(x: number, y: number, facing = 0): FlightState {
  return {
    pos: [x, y, FLIGHT.radius + FLIGHT.skin], vel: [0, 0, 0], mode: 'landed', landing: 'none', landedFor: 0, facing, jump: { charge: -1, held: false },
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

/** How high a jump takes her (m) when Space was held `held` seconds: a hop for a tap, up to JUMP.height at full charge. */
export function jumpHeight(held: number): number {
  if (held <= JUMP.tap) return JUMP.hop;
  const x = Math.min(1, (held - JUMP.tap) / (JUMP.charge - JUMP.tap));
  return JUMP.hop + (JUMP.height - JUMP.hop) * x ** JUMP.curve;
}

/** The speed she leaves the ground at for that jump, m/s. */
export const jumpSpeed = (held: number): number => Math.sqrt(2 * FLIGHT.gravity * jumpHeight(held));

/** How fast the keys ask her to go on foot, m/s: a walk with Alt, the sprint with Shift, else a run. */
export const gaitSpeed = (input: Pick<FlightInput, 'walk' | 'boost'>): number => (input.walk ? FOOT.walkSpeed : input.boost ? FOOT.sprintSpeed : FOOT.runSpeed);

/** The way the keys point on the ground, relative to where the camera faces: a level unit vector, or nothing. */
export function wishDirection(input: Pick<FlightInput, 'forward' | 'strafe' | 'yaw'>): Vec3 {
  const r = rightOf(input.yaw);
  const w: Vec3 = [Math.cos(input.yaw) * input.forward + r[0] * input.strafe, Math.sin(input.yaw) * input.forward + r[1] * input.strafe, 0];
  const l = length(w);
  return l > 1e-6 ? scale(w, 1 / l) : [0, 0, 0];
}

/** One step of her legs: the level velocity `v` on its way to `wish` (a unit vector, or nothing) at up to `top` m/s. */
export function stride(v: Vec3, wish: Vec3, top: number, dt: number): Vec3 {
  const speed = length(v);
  const target = scale(wish, top);
  const going = length(wish) > 0;
  // up to a run she goes where she is told almost at once
  if (speed <= FOOT.runSpeed + 1e-6) {
    const next = moveTowards(v, going ? scale(wish, Math.min(top, FOOT.runSpeed)) : target, FOOT.accel * dt);
    // (and from a run on into the sprint)
    return top > FOOT.runSpeed && going && length(next) >= FOOT.runSpeed - 1e-6 && dot(next, wish) > 0.99 * FOOT.runSpeed ? scale(wish, Math.min(top, FOOT.runSpeed + FOOT.sprintAccel * dt)) : next;
  }
  // faster than a run she has weight: nothing asked, or asked to go back, she brakes in a straight line
  if (!going || dot(v, wish) < 0) return moveTowards(v, [0, 0, 0], FOOT.sprintBrake * dt);
  // her heading swings round, and her speed climbs to the sprint or falls back to what is asked
  const dir = turnTowards(scale(v, 1 / speed), wish, (FOOT.grip / speed) * dt);
  return scale(dir, top > speed ? Math.min(top, speed + FOOT.sprintAccel * dt) : Math.max(top, speed - FOOT.sprintBrake * dt));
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

export type Clip = 'Floating' | 'Flying' | 'Hard Landing' | 'Falling To Landing' | 'Idle' | 'Walking' | 'Running' | 'Sprint' | 'Jump' | 'Falling';

export interface AnimationChoice {
  /**
   * 'flight' is `Floating` and `Flying` mixed by `fly`. 'foot' is `Idle`, `Walking`, `Running` and
   * `Sprint` mixed by `speed`, with the crouch of `Jump` mixed in by `crouch`. 'air' is `Falling`.
   * 'Hard Landing' is the clip of that name.
   */
  set: 'flight' | 'foot' | 'air' | 'Hard Landing';
  /** The share of `Flying` in the flight mix: 0 hovering, 1 at speed. */
  fly: number;
  /** On foot: how fast she is going (m/s), and how far down she is crouched for a jump (0 to 1). */
  speed: number;
  crouch: number;
  /** The landing clip is held at its first frame (in the air) or run through once; the rest loop. */
  play: 'loop' | 'start' | 'run';
}

/** Which animation she should be in. */
export function animationFor(s: Pick<FlightState, 'mode' | 'landing' | 'landedFor' | 'vel' | 'brace' | 'jump'>): AnimationChoice {
  const none = { fly: 0, speed: 0, crouch: 0 };
  if (s.mode === 'landed') {
    const speed = Math.hypot(s.vel[0], s.vel[1]);
    // after a slam she is in the landing, and stays in it to its end unless she moves off or crouches
    if (s.landing === 'hard' && (s.landedFor < FLIGHT.lockHard || (speed < 0.2 && s.jump.charge < 0))) return { ...none, set: 'Hard Landing', play: 'run' };
    return { ...none, set: 'foot', speed, crouch: s.jump.charge < 0 ? 0 : Math.min(1, s.jump.charge / JUMP.charge) ** 0.5, play: 'loop' };
  }
  if (s.brace) return { ...none, set: 'Hard Landing', play: 'start' };
  if (s.mode === 'falling') return { ...none, set: 'air', play: 'loop' };
  return { ...none, set: 'flight', fly: smoothstep(FLIGHT.hoverSpeed * 0.8, FLIGHT.hoverSpeed * 2, length(s.vel)), play: 'loop' };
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

export interface EyeRay {
  end: Vec3;
  direction: Vec3;
  hit: SweepHit | null;
}

/** Close-set cuts on walls. Looking down from flight opens the two rays across the street. */
export function traceEyeRays(world: Pick<WorldPort, 'sweep'>, camera: Vec3, yaw: number, pitch: number,
  pilot: Vec3, eyes: [Vec3, Vec3], flying: boolean): [EyeRay, EyeRay] {
  const forward = lookDirection(yaw, pitch), right = rightOf(yaw);
  const centre = sight(world, camera, forward, pilot, LASER.reach);
  const target = centre?.point ?? add(camera, scale(forward, LASER.reach));
  const distance = length(sub(target, eyes[0]));
  const street = flying && centre?.kind === 'ground' ? Math.max(0, -forward[2]) : 0;
  const spread = Math.min(0.28, distance * 0.007) + Math.min(4.6, distance * 0.19) * street;
  const side = dot(sub(eyes[0], eyes[1]), right) < 0 ? -1 : 1;
  const ray = (origin: Vec3, offset: number): EyeRay => {
    const direction = normalize(sub(add(target, scale(right, offset)), origin));
    const far = add(origin, scale(direction, LASER.reach));
    const hit = world.sweep(origin, far, 0.035);
    return { direction, hit, end: hit?.point ?? far };
  };
  return [ray(eyes[0], spread * side), ray(eyes[1], -spread * side)];
}

// ---------------------------------------------------------------------------------------------
// The step
// ---------------------------------------------------------------------------------------------

/** She is on her feet. After a slam she is stopped; set down or dropped, she keeps what speed she had along the floor, up to the sprint's. */
function land(s: FlightState, how: 'hard' | 'soft'): void {
  const along = Math.hypot(s.vel[0], s.vel[1]);
  const keep = how === 'soft' && along > 1e-6 ? Math.min(1, FOOT.sprintSpeed / along) : 0;
  s.mode = 'landed';
  s.landing = how;
  s.landedFor = 0;
  s.vel = [s.vel[0] * keep, s.vel[1] * keep, 0];
  s.ramFor = 0;
  s.brace = false;
  s.jump.charge = -1;
}

/** A ram: a tube punched along `dir` from where she is. False if nothing gave (whatever she touched is not coming out of her way). */
function punch(s: FlightState, world: WorldPort, events: FlightEvent[], hit: SweepHit, dir: Vec3, speed: number, left: number): boolean {
  // a tube from just behind her to as far as she goes this step and a little on
  const report = world.tube(sub(s.pos, dir), add(s.pos, scale(dir, speed * left + RAM.lead)), RAM.radius, speed);
  if (report.pieces + report.glass === 0) return false;
  let after = speedAfterRam(speed, report.pieces, report.glass);
  if (report.resistance !== undefined) {
    // Material-dependent ram drag (glass/drywall ~0.02 glides cleanly; concrete/brick ~0.28 bites;
    // steel girders & RC shear core ~0.55 feel heavy while staying above RAM.floor).
    const drag = Math.max(0, Math.min(0.85, report.resistance));
    const matLoss = RAM.loss * (0.25 + drag * 1.4) + speed * drag * 0.42;
    const matAfter = Math.min(speed, Math.max(RAM.floor, speed - matLoss));
    after = Math.min(speed, Math.max(RAM.floor, after * 0.35 + matAfter * 0.65));
  }
  s.vel = scale(dir, after);
  if (s.boost.phase === 'dash') s.boost.scale *= after / speed;
  s.ramFor = RAM.commit;
  const ev: Extract<FlightEvent, { type: 'ram' }> = {
    type: 'ram',
    at: [s.pos[0], s.pos[1], s.pos[2]],
    speed,
    pieces: report.pieces,
    glass: report.glass,
    building: hit.building,
  };
  if (report.hitstop !== undefined) ev.hitstop = report.hitstop;
  if (report.resistance !== undefined) ev.resistance = report.resistance;
  events.push(ev);
  return true;
}

/** She has met something upright on foot: is it low enough to step up onto? If so she is on it. */
function stepUp(s: FlightState, world: WorldPort, dir: Vec3, reach: number): boolean {
  const up = world.sweep(s.pos, [s.pos[0], s.pos[1], s.pos[2] + FOOT.step], FLIGHT.radius);
  const lift = up ? up.distance - FLIGHT.skin : FOOT.step;
  if (lift < 0.05) return false;
  const raised: Vec3 = [s.pos[0], s.pos[1], s.pos[2] + lift];
  const ahead = add(raised, scale(dir, Math.max(reach, 0.05)));
  const block = world.sweep(raised, ahead, FLIGHT.radius);
  // (still in her way that much higher: a wall, not a step)
  if (block && block.distance < 0.04) return false;
  const over = block ? add(block.point, scale(block.normal, FLIGHT.skin)) : ahead;
  const down = world.sweep(over, [over[0], over[1], over[2] - lift - 0.01], FLIGHT.radius);
  s.pos = down ? [down.point[0], down.point[1], down.point[2] + FLIGHT.skin] : over;
  return true;
}

/** On foot: move her `dt` seconds along the floor, deciding what each touch means, and keep her on the floor or let her fall. */
function walk(s: FlightState, dt: number, world: WorldPort, events: FlightEvent[]): void {
  let left = dt;
  let punched = 0;
  for (let k = 0; k < 4 && left > 1e-6; k++) {
    const speed = Math.hypot(s.vel[0], s.vel[1]);
    const reach = speed * left;
    if (reach < 1e-6) break;
    const dir: Vec3 = [s.vel[0] / speed, s.vel[1] / speed, 0];
    const to = add(s.pos, scale(dir, reach));
    // (looked for a hair further than she goes: she is kept that hair off a wall, and must not step into it and be put back, over and over)
    const hit = world.sweep(s.pos, add(to, scale(dir, FLIGHT.skin)), FLIGHT.radius);
    const short = hit ? FLIGHT.skin / Math.max(0.05, -dot(dir, hit.normal)) : 0;
    // nothing in the way; or she is inside something (rubble that came to rest around her): let her out
    if (!hit || hit.distance - short > reach || (hit.kind !== 'ground' && hit.distance <= 1e-6 && dot(hit.normal, dir) < -0.999)) {
      s.pos = to;
      break;
    }
    if (hit.kind === 'ground') {
      // Follow deformable heightfield terrain (craters, mounds) or lift out of slight flat-ground sink
      if (hit.distance <= 1e-6 && hit.normal[2] > 0.99 && Math.abs(hit.point[2] - FLIGHT.radius) < 0.25 && hit.point[2] < FLIGHT.radius) {
        s.pos[2] = FLIGHT.radius + FLIGHT.skin;
      } else {
        s.pos = add(hit.point, scale(hit.normal, FLIGHT.skin));
      }
      continue;
    }
    s.pos = add(hit.point, scale(hit.normal, FLIGHT.skin));
    left *= 1 - Math.min(1, Math.max(0, hit.distance - short) / reach);
    const into = -dot(s.vel, hit.normal);
    // at the sprint she goes through it, as a ram in flight does
    if (into >= (s.ramFor > 0 ? RAM.commitSpeed : FOOT.ramSpeed)) {
      if (punched >= 2) break;
      punched++;
      if (punch(s, world, events, hit, dir, speed, left)) continue;
    }
    // a kerb, a lump of rubble, a parapet: up onto it
    if (stepUp(s, world, dir, speed * left)) break;
    // a wall: she slides along it
    if (into > 0) {
      s.vel = add(s.vel, scale(hit.normal, into));
      s.vel[2] = 0;
      if (into > 6) events.push({ type: 'bump', speed: into });
    }
  }
  // the floor under her: followed down a step, or gone (an edge, or what she stood on has left)
  const under = world.sweep(s.pos, [s.pos[0], s.pos[1], s.pos[2] - FOOT.step - 0.05], FLIGHT.radius);
  if (under && under.normal[2] > 0.7) {
    const restZ =
      under.kind === 'ground' && under.distance <= 1e-6 && under.normal[2] > 0.99 && Math.abs(under.point[2] - FLIGHT.radius) < 0.25 && under.point[2] < FLIGHT.radius
        ? FLIGHT.radius + FLIGHT.skin
        : under.point[2] + FLIGHT.skin;
    s.pos = [under.point[0], under.point[1], restZ];
  } else {
    s.mode = 'falling';
    s.landing = 'none';
    s.jump.charge = -1;
    events.push({ type: 'fall' });
  }
}

/** One step on foot: the jump (Space), her legs (W A S D, Alt, Shift), and the floor. */
function stepFoot(s: FlightState, input: FlightInput, dt: number, world: WorldPort, events: FlightEvent[], pressed: boolean): void {
  s.landedFor += dt;
  const j = s.jump;
  // (in the moment after a slam she does nothing: she is landing)
  const locked = s.landing === 'hard' && s.landedFor < FLIGHT.lockHard;
  if (locked) j.charge = -1;
  else if (pressed) j.charge = 0;
  if (j.charge >= 0) {
    if (input.climb > 0) j.charge = Math.min(JUMP.charge, j.charge + dt);
    else {
      // Space let go: she leaves the ground, with what speed she had along it
      const height = jumpHeight(j.charge);
      events.push({ type: 'jump', height, charge: j.charge <= JUMP.tap ? 0 : Math.min(1, (j.charge - JUMP.tap) / (JUMP.charge - JUMP.tap)) });
      s.vel = [s.vel[0], s.vel[1], jumpSpeed(j.charge)];
      s.mode = 'falling';
      s.landing = 'none';
      j.charge = -1;
      return;
    }
  }
  const wish = locked ? ([0, 0, 0] as Vec3) : wishDirection(input);
  // (crouched for a jump she does not sprint)
  const top = j.charge >= 0 ? Math.min(FOOT.runSpeed, gaitSpeed(input)) : gaitSpeed(input);
  const before = Math.hypot(s.vel[0], s.vel[1]);
  s.vel = stride([s.vel[0], s.vel[1], 0], wish, top, dt);
  // (in the middle of a ram her legs do not win back what the wall takes)
  const after = Math.hypot(s.vel[0], s.vel[1]);
  if (s.ramFor > 0 && after > before && before > 1e-6) s.vel = scale(s.vel, before / after);
  if (after > 0.3) {
    const to = Math.atan2(s.vel[1], s.vel[0]);
    const turn = Math.atan2(Math.sin(to - s.facing), Math.cos(to - s.facing));
    s.facing += Math.max(-FOOT.faceRate * dt, Math.min(FOOT.faceRate * dt, turn));
  }
  const from: Vec3 = [s.pos[0], s.pos[1], s.pos[2]];
  walk(s, dt, world, events);
  // loose rubble in her way is knocked aside; on her feet she is braced, and it goes round her
  world.shove(from, s.pos, FLIGHT.radius + RUBBLE.reach, s.vel);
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
    if (hit.kind === 'ground' && hit.distance <= 1e-6 && hit.normal[2] > 0.99 && Math.abs(hit.point[2] - FLIGHT.radius) < 0.25 && hit.point[2] < FLIGHT.radius) {
      s.pos[2] = FLIGHT.radius + FLIGHT.skin;
    }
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
      punched++;
      if (punch(s, world, events, hit, dir, speed, left)) continue;
      // (nothing gave: she slides along it)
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
  // (a frame can be handed a time that has not passed, or has gone backwards: nothing happens in it)
  if (!(dt > 0)) return events;
  s.time += dt;
  s.ramFor = Math.max(0, s.ramFor - dt);
  const pressed = input.boost && !b.held;
  b.held = input.boost;
  const space = input.climb > 0 && !s.jump.held;
  s.jump.held = input.climb > 0;
  if (b.phase === 'ready') b.charge = Math.min(1, b.charge + dt / BOOST.recharge);

  if (s.mode === 'landed') {
    stepFoot(s, input, dt, world, events, space);
    s.brace = false;
    return events;
  }
  s.facing = input.yaw;

  if (s.mode === 'flying' && input.cut && b.phase !== 'dash') {
    s.mode = 'falling';
    b.phase = 'ready';
  } else if (s.mode === 'falling' && space && !input.cut) {
    // Space, pressed in the air: the thrusters light
    s.mode = 'flying';
    events.push({ type: 'takeoff' });
  }

  const wasDash = b.phase === 'dash';
  let ended = false;
  if (s.mode === 'falling') {
    // no thrust: she drops. The keys push her a little sideways; left alone, the air slowly takes her sideways speed
    const wish = wishDirection(input);
    const level: Vec3 = [s.vel[0], s.vel[1], 0];
    const next = length(wish) > 0 ? moveTowards(level, scale(wish, Math.max(length(level), FOOT.runSpeed)), FOOT.airAccel * dt) : scale(level, Math.exp(-0.4 * dt));
    s.vel = [next[0], next[1], Math.max(-FLIGHT.terminal, s.vel[2] - FLIGHT.gravity * dt)];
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
