// The chase camera, as plain numbers: an arm behind and a little above the pilot along the line
// of sight, sprung so that it falls behind when she accelerates and catches up after, longer and
// wider the faster she goes, shaken by impacts, and pulled in along the arm whenever something
// is in the way (so it is never inside a building). The page turns the result into a three.js camera.

import type { SweepHit, Vec3 } from '../world/api.ts';
import { add, dot, length, lookDirection, rightOf, scale, smoothstep, sub } from './controller.ts';
import { FLIGHT, FOOT } from './controller.ts';

export const CHASE = {
  /**
   * Metres behind her: hovering, at cruise speed, and in a dash. The dash keeps her near enough
   * to read and opens the view wide instead: the glass breaks ahead of her (BOOST.waveLead), on
   * both sides of the street, so it is in frame without the camera dropping back.
   */
  arm: [5.2, 5.8, 6.5],
  /** Metres the camera sits above the line through her, so she is below the crosshair: in the same three states. */
  lift: [1.4, 1.8, 2.6],
  /** Vertical field of view, degrees: hovering, at cruise speed, in a dash. */
  fov: [56, 68, 92],
  /** On foot, nearer: metres behind her, metres above the line through her, and the field of view, each at a run and at the full sprint. */
  foot: { arm: [4, 5.4], lift: [1.2, 1.5], fov: [58, 78] },
  /**
   * After a slam the camera backs off, far enough to have her, the crater and the shock spreading
   * from her in frame: the arm, lift and field of view it goes out to, the rate it gets there
   * (1/s), and the seconds it stays before it comes back in. She dived looking down, and from
   * straight overhead she is a head and two shoulders: for the first `levelFor` seconds the line
   * of sight is brought up, at `level` rad/s, to no steeper than `pitch`.
   */
  slam: { arm: 8, lift: 1.4, fov: 60, rate: 9, hold: 1.5, pitch: -0.62, level: 5, levelFor: 0.3 },
  /** The spring: how much of a change in her velocity the camera feels, its rate (rad/s), the most it may trail (m), and the most in a dash. */
  lagGain: 0.28,
  lagRate: 6,
  lagMost: 5,
  lagMostDash: 2.5,
  /** The sphere swept from her to the camera to keep it out of things, and the least distance from her. */
  probe: 0.5,
  nearest: 0.35,
  /** m/s the camera moves back out once the way is clear. */
  recover: 14,
  /** The steepest the line of sight may be, radians. */
  pitchLimit: 1.45,
  /** Shake: radians at full strength, and how much of it is lost a second. */
  shake: 0.022,
  shakeDecay: 1.7,
};

export interface ChaseState {
  lag: Vec3;
  lagVel: Vec3;
  lastVel: Vec3;
  arm: number;
  lift: number;
  /** The arm and the lift are multiplied by this (a closer look at her: fly.html?zoom=0.4). */
  zoom: number;
  /** How far from her the camera is now (less than the arm when something was in the way). */
  reach: number;
  fov: number;
  /** 0 to 1: what an impact adds to and time takes away. */
  trauma: number;
  /** Seconds the slam's wide view has left. */
  slam: number;
  t: number;
}

export interface ChaseView {
  eye: Vec3;
  /** The line of sight with the shake in it, as a yaw and a pitch, and a roll about it. */
  yaw: number;
  pitch: number;
  roll: number;
  fov: number;
  /** Metres from the pilot to the camera. */
  distance: number;
}

export const newChase = (zoom = 1): ChaseState => ({ lag: [0, 0, 0], lagVel: [0, 0, 0], lastVel: [0, 0, 0], arm: CHASE.arm[0], lift: CHASE.lift[0], zoom, reach: CHASE.arm[0] * zoom, fov: CHASE.fov[0], trauma: 0, slam: 0, t: 0 });

const blend = (v: number[], speed: number, dash: boolean) => (dash ? v[2] : v[0] + (v[1] - v[0]) * smoothstep(FLIGHT.hoverSpeed, FLIGHT.cruiseSpeed, speed));

/** The field of view (degrees), the arm's length and the lift (metres) at a speed, or in a dash (from its wind-up on). */
export const fovFor = (speed: number, dash = false): number => blend(CHASE.fov, speed, dash);
export const armFor = (speed: number, dash = false): number => blend(CHASE.arm, speed, dash);
export const liftFor = (speed: number, dash = false): number => blend(CHASE.lift, speed, dash);

/** An impact: `amount` 0 to 1. */
export function shake(c: ChaseState, amount: number): void {
  c.trauma = Math.min(1, c.trauma + amount);
}

/** She has slammed into the ground: the camera backs off to show it. */
export function slamView(c: ChaseState): void {
  c.slam = CHASE.slam.hold;
}

/** The line of sight in the moment after a slam: brought up out of the dive (see CHASE.slam). The mouse still turns it. */
export function slamLook(c: ChaseState, look: { pitch: number }, dt: number): void {
  if (c.slam > CHASE.slam.hold - CHASE.slam.levelFor && look.pitch < CHASE.slam.pitch) look.pitch = Math.min(CHASE.slam.pitch, look.pitch + CHASE.slam.level * dt);
}

const wobble = (t: number, a: number, b: number, c: number) => (Math.sin(t * a) + Math.sin(t * b + 1.3) + Math.sin(t * c + 4.1)) / 3;

/** On foot at a speed: the arm's length, the lift (metres) and the field of view (degrees). */
export function footView(speed: number): { arm: number; lift: number; fov: number } {
  const k = smoothstep(FOOT.runSpeed, FOOT.sprintSpeed, speed);
  const at = (v: number[]) => v[0] + (v[1] - v[0]) * k;
  return { arm: at(CHASE.foot.arm), lift: at(CHASE.foot.lift), fov: at(CHASE.foot.fov) };
}

/**
 * Advance the camera by `dt` and say where it is. `sweep` is the world's swept test; `dash` is
 * true from a dash's wind-up to its end; `foot` is true while she is on her feet.
 */
export function stepChase(
  c: ChaseState, pilot: { pos: Vec3; vel: Vec3 }, look: { yaw: number; pitch: number }, dt: number,
  sweep: (from: Vec3, to: Vec3, radius: number) => SweepHit | null, dash = false, foot = false,
): ChaseView {
  c.t += dt;
  const speed = length(pilot.vel);
  // the spring: a change in her velocity knocks the camera back by a share of it, and it comes home
  c.lagVel = sub(c.lagVel, scale(sub(pilot.vel, c.lastVel), CHASE.lagGain));
  c.lastVel = [pilot.vel[0], pilot.vel[1], pilot.vel[2]];
  const w = CHASE.lagRate;
  c.lagVel = add(c.lagVel, scale(add(scale(c.lag, -w * w), scale(c.lagVel, -2 * w)), dt));
  c.lag = add(c.lag, scale(c.lagVel, dt));
  const l = length(c.lag);
  const most = dash ? CHASE.lagMostDash : CHASE.lagMost;
  if (l > most) c.lag = scale(c.lag, most / l);

  const ease = (rate: number) => 1 - Math.exp(-rate * dt);
  const wide = c.slam > 0 && !dash;
  c.slam = Math.max(0, c.slam - dt);
  const want = wide ? CHASE.slam : foot ? footView(speed) : { arm: armFor(speed, dash), lift: liftFor(speed, dash), fov: fovFor(speed, dash) };
  c.arm += (want.arm - c.arm) * ease(wide ? CHASE.slam.rate : 4);
  c.lift += (want.lift - c.lift) * ease(wide ? CHASE.slam.rate : 4);
  c.fov += (want.fov - c.fov) * ease(wide ? CHASE.slam.rate : 6);
  c.trauma = Math.max(0, c.trauma - CHASE.shakeDecay * dt);

  const f = lookDirection(look.yaw, look.pitch);
  const right = rightOf(look.yaw);
  const up: Vec3 = [-Math.sin(look.pitch) * Math.cos(look.yaw), -Math.sin(look.pitch) * Math.sin(look.yaw), Math.cos(look.pitch)];
  const wanted = add(add(add(pilot.pos, c.lag), scale(up, c.lift * c.zoom)), scale(f, -c.arm * c.zoom));

  // never inside anything: a sphere swept from her towards where the camera wants to be stops it short
  const away = sub(wanted, pilot.pos);
  const far = length(away) || 1;
  const hit = sweep(pilot.pos, wanted, CHASE.probe);
  const clear = hit ? Math.max(CHASE.nearest, hit.distance - 0.05) : far;
  c.reach = clear < c.reach ? clear : Math.min(clear, c.reach + CHASE.recover * dt);
  const distance = Math.min(c.reach, far);
  const eye = add(pilot.pos, scale(away, distance / far));

  const s = c.trauma * c.trauma * CHASE.shake;
  return {
    eye, fov: c.fov, distance,
    yaw: look.yaw + s * wobble(c.t, 61, 47, 83),
    pitch: look.pitch + s * wobble(c.t, 53, 71, 39),
    // a little roll with the sideways trail (into a turn), and with the shake
    roll: Math.max(-0.06, Math.min(0.06, dot(c.lag, right) * 0.02)) + s * 1.5 * wobble(c.t, 43, 67, 29),
  };
}
