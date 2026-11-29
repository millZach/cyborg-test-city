import { describe, expect, it } from 'vitest';
import { CHASE, footView, newChase, stepChase } from '../src/flight/chase.ts';
import {
  FLIGHT, type FlightEvent, type FlightInput, type FlightState, FOOT, gaitSpeed, JUMP, jumpHeight, jumpSpeed, length, NO_INPUT, RAM, SLAM, startOnGround, stepFlight, stride, wishDirection,
} from '../src/flight/controller.ts';
import type { Vec3 } from '../src/world/api.ts';
import { type Box, StandIn } from './standin.ts';

const DT = 1 / 60;
const REST = FLIGHT.radius + FLIGHT.skin;

/** Step for `seconds` with the same keys held; returns every event, the fastest she went along the floor and the highest she got. */
function play(s: FlightState, input: Partial<FlightInput>, seconds: number, world: StandIn): { events: FlightEvent[]; fastest: number; highest: number } {
  const events: FlightEvent[] = [];
  let fastest = 0, highest = -Infinity;
  for (let k = 0; k < Math.round(seconds / DT); k++) {
    events.push(...stepFlight(s, { ...NO_INPUT, ...input }, DT, world));
    fastest = Math.max(fastest, Math.hypot(s.vel[0], s.vel[1]));
    highest = Math.max(highest, s.pos[2]);
  }
  return { events, fastest, highest };
}
const open = () => new StandIn([]);
const types = (events: FlightEvent[]) => events.map((e) => e.type);

describe('on foot', () => {
  it('W runs her the way the camera faces; she stays on the ground and never takes off', () => {
    const world = open();
    const s = startOnGround(0, 0);
    const { events, fastest } = play(s, { forward: 1, yaw: 0.6 }, 2, world);
    expect(events).toEqual([]);
    expect(s.mode).toBe('landed');
    expect(fastest).toBeCloseTo(FOOT.runSpeed, 6);
    expect(s.pos[2]).toBeCloseTo(REST, 9);
    expect(Math.atan2(s.vel[1], s.vel[0])).toBeCloseTo(0.6, 6);
    // she faces the way she goes
    expect(s.facing).toBeCloseTo(0.6, 3);
    // and stops when the keys are let go
    play(s, { yaw: 0.6 }, 0.3, world);
    expect(length(s.vel)).toBe(0);
  });

  it('the keys are the camera\'s: S comes back, A and D go to the sides, a diagonal is no faster', () => {
    expect(wishDirection({ forward: 1, strafe: 0, yaw: 0 })).toEqual([1, 0, 0]);
    expect(wishDirection({ forward: -1, strafe: 0, yaw: 0 })[0]).toBe(-1);
    // (D is to the right of where the camera faces: along -y when it faces +x)
    expect(wishDirection({ forward: 0, strafe: 1, yaw: 0 })[1]).toBeCloseTo(-1, 9);
    expect(length(wishDirection({ forward: 1, strafe: 1, yaw: 1.3 }))).toBeCloseTo(1, 9);
    expect(wishDirection({ forward: 0, strafe: 0, yaw: 1.3 })).toEqual([0, 0, 0]);
    const s = startOnGround(0, 0);
    play(s, { strafe: 1, yaw: 0 }, 1, open());
    expect(s.pos[1]).toBeLessThan(-4);
    expect(s.facing).toBeCloseTo(-Math.PI / 2, 2);
  });

  it('a step of no time, or of time gone backwards, changes nothing', () => {
    // (the first frame of a page can be one: it once left her nowhere at all)
    const s = startOnGround(3, 4);
    for (const dt of [0, -0.004, NaN]) expect(stepFlight(s, { ...NO_INPUT, forward: 1, climb: 1 }, dt, open())).toEqual([]);
    expect(s).toEqual(startOnGround(3, 4));
  });

  it('Alt walks, Shift sprints, and Alt wins when both are held', () => {
    expect(gaitSpeed({ walk: false, boost: false })).toBe(FOOT.runSpeed);
    expect(gaitSpeed({ walk: true, boost: false })).toBe(FOOT.walkSpeed);
    expect(gaitSpeed({ walk: false, boost: true })).toBe(FOOT.sprintSpeed);
    expect(gaitSpeed({ walk: true, boost: true })).toBe(FOOT.walkSpeed);
    const s = startOnGround(0, 0);
    expect(play(s, { forward: 1, walk: true }, 1, open()).fastest).toBeCloseTo(FOOT.walkSpeed, 6);
  });

  it('the sprint is about 100 km/h, takes about a second to wind up, and starts no dash', () => {
    const world = open();
    const s = startOnGround(0, 0);
    const early = play(s, { forward: 1, boost: true }, 0.5, world);
    expect(early.fastest).toBeGreaterThan(FOOT.runSpeed + 5);
    expect(early.fastest).toBeLessThan(FOOT.sprintSpeed - 5);
    const { events, fastest } = play(s, { forward: 1, boost: true }, 0.8, world);
    expect(fastest).toBeCloseTo(FOOT.sprintSpeed, 6);
    expect(FOOT.sprintSpeed * 3.6).toBeGreaterThan(95);
    expect(FOOT.sprintSpeed * 3.6).toBeLessThan(105);
    expect(events).toEqual([]);
    expect(world.calls.pressureWave.length).toBe(0);
    expect(s.pos[2]).toBeCloseTo(REST, 9);
    // Shift let go: back down to a run; the keys let go: stopped in under a second
    play(s, { forward: 1 }, 0.6, world);
    expect(Math.hypot(s.vel[0], s.vel[1])).toBeCloseTo(FOOT.runSpeed, 6);
    play(s, {}, 0.2, world);
    expect(length(s.vel)).toBe(0);
  });

  it('at the sprint she has weight: a turn is a curve, and back is a stop first', () => {
    const v: Vec3 = [FOOT.sprintSpeed, 0, 0];
    const turned = stride(v, [0, 1, 0], FOOT.sprintSpeed, 0.1);
    expect(length(turned)).toBeCloseTo(FOOT.sprintSpeed, 6);
    expect(Math.atan2(turned[1], turned[0])).toBeCloseTo((FOOT.grip / FOOT.sprintSpeed) * 0.1, 6);
    const back = stride(v, [-1, 0, 0], FOOT.sprintSpeed, 0.1);
    expect(back[0]).toBeCloseTo(FOOT.sprintSpeed - FOOT.sprintBrake * 0.1, 6);
    // at a run she turns on the spot
    const run = stride([FOOT.runSpeed, 0, 0], [0, 1, 0], FOOT.runSpeed, 0.25);
    expect(run[1]).toBeGreaterThan(FOOT.runSpeed - 0.01);
    expect(Math.abs(run[0])).toBeLessThan(0.01);
  });
});

describe('what she stands on', () => {
  const roof: Box = { lo: [-10, -10, 19], hi: [10, 10, 20], building: 0 };

  it('runs across a roof and off its edge, and falls to the ground onto her feet', () => {
    const world = new StandIn([roof]);
    const s: FlightState = { ...startOnGround(0, 0), pos: [0, 0, 20 + REST] };
    const first = play(s, { forward: 1 }, 1, world);
    expect(first.events).toEqual([]);
    expect(s.pos[2]).toBeCloseTo(20 + REST, 9);
    const { events } = play(s, { forward: 1 }, 1, world);
    expect(types(events)).toEqual(['fall']);
    expect(s.mode).toBe('falling');
    // (she keeps the speed she ran off with)
    expect(s.vel[0]).toBeCloseTo(FOOT.runSpeed, 6);
    const down = play(s, {}, 2, world);
    expect(types(down.events)).toEqual(['land']);
    expect(s.mode).toBe('landed');
    expect(s.pos[2]).toBeCloseTo(REST, 9);
    expect(world.calls.groundShock.length).toBe(0);
  });

  it('steps up a kerb, a lump of rubble and a parapet, down again the other side, and is stopped by a wall', () => {
    // a kerb 0.2 m high, a lump 0.6 m high, then a wall
    const world = new StandIn([{ lo: [5, -5, 0], hi: [9, 5, 0.2] }, { lo: [14, -5, 0], hi: [16, 5, 0.6] }, { lo: [30, -5, 0], hi: [30.3, 5, 3], building: 0 }]);
    const s = startOnGround(0, 0);
    let top = 0;
    const heights: number[] = [];
    for (let k = 0; k < 6 * 60; k++) {
      stepFlight(s, { ...NO_INPUT, forward: 1 }, DT, world);
      top = Math.max(top, s.pos[2] - REST);
      if (k % 6 === 0) heights.push(+(s.pos[2] - REST).toFixed(2));
    }
    expect(heights).toContain(0.2);
    expect(heights).toContain(0.6);
    expect(top).toBeCloseTo(0.6, 6);
    expect(s.mode).toBe('landed');
    expect(s.pos[2]).toBeCloseTo(REST, 9);
    expect(s.pos[0]).toBeCloseTo(30 - FLIGHT.radius - FLIGHT.skin, 6);
    expect(world.calls.tube.length).toBe(0);
    expect(FOOT.step).toBeGreaterThan(0.6);
  });

  it('a step too high is a wall: she slides along it', () => {
    const world = new StandIn([{ lo: [5, -20, 0], hi: [9, 20, FOOT.step + 0.2] }]);
    const s = startOnGround(0, 0);
    play(s, { forward: 1, yaw: 0.5 }, 2, world);
    expect(s.pos[0]).toBeCloseTo(5 - FLIGHT.radius - FLIGHT.skin, 6);
    expect(s.pos[2]).toBeCloseTo(REST, 9);
    expect(s.pos[1]).toBeGreaterThan(3);
  });

  it('at a run a pane and a wall stop her; at the sprint she goes through, as a ram in flight does', () => {
    const pane: Box = { lo: [40, -3, 0], hi: [40.05, 3, 3], building: 0, pane: true };
    const wall: Box = { lo: [44, -5, 0], hi: [44.3, 5, 3], building: 0 };
    const slow = new StandIn([pane, wall]);
    const a = startOnGround(30, 0);
    const run = play(a, { forward: 1 }, 3, slow);
    expect(a.pos[0]).toBeCloseTo(40 - FLIGHT.radius - FLIGHT.skin, 6);
    expect(slow.calls.tube.length).toBe(0);
    expect(types(run.events)).not.toContain('ram');
    const fast = new StandIn([pane, wall]);
    const b = startOnGround(0, 0);
    const sprint = play(b, { forward: 1, boost: true }, 2.4, fast);
    expect(types(sprint.events).filter((t) => t === 'ram').length).toBeGreaterThanOrEqual(2);
    expect(b.pos[0]).toBeGreaterThan(46);
    expect(b.mode).toBe('landed');
    expect(FOOT.ramSpeed).toBeLessThan(FOOT.sprintSpeed);
    expect(FOOT.ramSpeed).toBeGreaterThan(2 * FOOT.runSpeed);
    expect(RAM.floor).toBeLessThan(FOOT.ramSpeed);
  });
});

describe('the jump', () => {
  /** Space held on foot for `held` seconds and let go; then nothing until she is down. */
  const jump = (held: number, extra: Partial<FlightInput> = {}, world = open(), s = startOnGround(0, 0)) => {
    const events = play(s, { ...extra, climb: 1 }, held, world).events;
    const air = play(s, extra, 12, world);
    return { s, world, events: [...events, ...air.events], highest: air.highest - REST };
  };

  it('a tap is a hop of a metre and a half', () => {
    const { s, events, highest } = jump(2 * DT);
    expect(types(events)).toEqual(['jump', 'land']);
    expect(events[0]).toMatchObject({ height: JUMP.hop, charge: 0 });
    expect(highest).toBeGreaterThan(JUMP.hop - 0.3);
    expect(highest).toBeLessThan(JUMP.hop + 0.05);
    expect(s.mode).toBe('landed');
    expect(s.landing).toBe('soft');
  });

  it('held, it charges: higher the longer, 80 m at a second and no more after', () => {
    expect(jumpHeight(0)).toBe(JUMP.hop);
    expect(jumpHeight(JUMP.tap)).toBe(JUMP.hop);
    expect(jumpHeight(JUMP.charge)).toBeCloseTo(JUMP.height, 9);
    expect(jumpHeight(5)).toBeCloseTo(JUMP.height, 9);
    expect(jumpHeight(0.5)).toBeGreaterThan(10);
    expect(jumpHeight(0.5)).toBeLessThan(jumpHeight(0.75));
    expect(jumpSpeed(JUMP.charge)).toBeCloseTo(Math.sqrt(2 * FLIGHT.gravity * JUMP.height), 9);
    const full = jump(1.5);
    expect(full.events[0]).toMatchObject({ type: 'jump', charge: 1 });
    expect(full.highest).toBeGreaterThan(JUMP.height - 1.5);
    expect(full.highest).toBeLessThan(JUMP.height + 0.05);
    // the tallest tower is 20 storeys: she clears it
    expect(JUMP.height).toBeGreaterThan(20 * 3.3 + 0.6 + 5);
    // it is quick: up in under two and a half seconds
    expect(jumpSpeed(JUMP.charge) / FLIGHT.gravity).toBeLessThan(2.5);
  });

  it('she does not leave the ground until Space is let go, and crouched she runs but does not sprint', () => {
    const s = startOnGround(0, 0);
    const { events, fastest } = play(s, { climb: 1, forward: 1, boost: true }, 3, open());
    expect(events).toEqual([]);
    expect(s.mode).toBe('landed');
    expect(s.jump.charge).toBe(JUMP.charge);
    expect(fastest).toBeCloseTo(FOOT.runSpeed, 6);
  });

  it('coming down fast onto the ground is a slam; onto a roof, or from a hop, she lands on her feet', () => {
    const high = jump(1.2);
    expect(types(high.events)).toEqual(['jump', 'slam']);
    expect(high.world.calls.groundShock.length).toBe(1);
    expect(high.s.landing).toBe('hard');
    // (she comes down at what she went up at, well over the slam's threshold)
    expect(jumpSpeed(JUMP.charge)).toBeGreaterThan(SLAM.speed);
    // a roof at 60 m: she lands on it, on her feet
    const roof = new StandIn([{ lo: [-10, -10, 59], hi: [10, 10, 60], building: 0 }, { lo: [-10, -10, 0], hi: [-9, -9, 59], building: 0 }]);
    const onto = jump(1.2, {}, roof, startOnGround(30, 0));
    expect(types(onto.events)).toEqual(['jump', 'slam']);
    const s = startOnGround(11.5, 0);
    play(s, { climb: 1 }, 1.2, roof);
    // (up past the roof's edge, then steered in over it)
    play(s, {}, 1.6, roof);
    const over: FlightEvent[] = [];
    for (let k = 0; k < 360; k++) over.push(...stepFlight(s, { ...NO_INPUT, forward: s.mode === 'falling' && s.pos[0] > 6 ? -1 : 0 }, DT, roof));
    expect(types(over)).toEqual(['land']);
    expect(s.pos[2]).toBeCloseTo(60 + REST, 6);
    expect(roof.calls.groundShock.length).toBe(1);
  });

  it('keeps the speed she ran or sprinted off with, and the keys steer her a little in the air', () => {
    const world = open();
    const s = startOnGround(0, 0);
    play(s, { forward: 1, boost: true }, 1.5, world);
    play(s, { forward: 1, boost: true, climb: 1 }, 2 * DT, world);
    stepFlight(s, { ...NO_INPUT, forward: 1, boost: true }, DT, world);
    expect(s.mode).toBe('falling');
    // (a crouch of two steps costs her nothing to speak of)
    expect(s.vel[0]).toBeGreaterThan(FOOT.sprintSpeed - 3);
    expect(s.vel[2]).toBeGreaterThan(9);
    // from a standing jump, D pushes her to the side up to a run's speed
    const t = startOnGround(0, 0);
    play(t, { climb: 1 }, 0.6, world);
    play(t, { strafe: 1, yaw: 0 }, 1, world);
    expect(t.mode).toBe('falling');
    expect(t.vel[1]).toBeCloseTo(-FOOT.runSpeed, 6);
  });
});

describe('Space in the air', () => {
  it('lights the thrusters: jump, then Space, and she flies', () => {
    const world = open();
    const s = startOnGround(0, 0);
    // a quick double tap
    const events = [
      ...play(s, { climb: 1 }, 3 * DT, world).events, ...play(s, {}, 3 * DT, world).events, ...play(s, { climb: 1 }, 0.5, world).events,
    ];
    expect(types(events)).toEqual(['jump', 'takeoff']);
    expect(s.mode).toBe('flying');
    expect(s.pos[2]).toBeGreaterThan(5);
    // from here it is flight: W cruises
    expect(play(s, { forward: 1, pitch: 0.2 }, 3, world).fastest).toBeGreaterThan(FLIGHT.cruiseSpeed - 2);
  });

  it('is a press: Space still held from the jump lights nothing, and neither do W or Shift', () => {
    const world = open();
    const s: FlightState = { ...startOnGround(0, 0), pos: [0, 0, 300], mode: 'falling', jump: { charge: -1, held: true } };
    expect(play(s, { climb: 1 }, 0.3, world).events).toEqual([]);
    expect(play(s, { forward: 1, boost: true }, 0.3, world).events).toEqual([]);
    expect(s.mode).toBe('falling');
    stepFlight(s, { ...NO_INPUT }, DT, world);
    expect(stepFlight(s, { ...NO_INPUT, climb: 1 }, DT, world)).toEqual([{ type: 'takeoff' }]);
  });

  it('after running off an edge, and at the top of a leap', () => {
    const world = new StandIn([{ lo: [-10, -10, 39], hi: [10, 10, 40], building: 0 }]);
    const s: FlightState = { ...startOnGround(0, 0), pos: [8, 0, 40 + REST] };
    play(s, { forward: 1 }, 1, world);
    expect(s.mode).toBe('falling');
    expect(types(play(s, { climb: 1 }, 0.2, world).events)).toEqual(['takeoff']);
    expect(s.mode).toBe('flying');
    const t = startOnGround(50, 50);
    play(t, { climb: 1 }, 1.2, world);
    play(t, {}, 2.2, world);
    expect(t.pos[2]).toBeGreaterThan(70);
    play(t, { climb: 1 }, 1, world);
    expect(t.mode).toBe('flying');
    expect(length(t.vel)).toBeCloseTo(FLIGHT.hoverSpeed, 6);
  });

  it('coming down gently in flight puts her back on her feet, and she can run on from there', () => {
    const world = new StandIn([{ lo: [-10, -10, 19], hi: [10, 10, 20], building: 0 }]);
    const s: FlightState = { ...startOnGround(0, 0), pos: [0, 0, 24], mode: 'flying' };
    expect(types(play(s, { climb: -1 }, 1, world).events)).toEqual(['land']);
    expect(s.mode).toBe('landed');
    expect(s.pos[2]).toBeCloseTo(20 + REST, 6);
    play(s, { forward: 1 }, 0.5, world);
    expect(s.pos[0]).toBeGreaterThan(2);
    expect(s.mode).toBe('landed');
  });
});

describe('the camera on foot', () => {
  it('is nearer than in flight, and widens for the sprint', () => {
    const run = footView(FOOT.runSpeed), sprint = footView(FOOT.sprintSpeed);
    expect(run.arm).toBe(CHASE.foot.arm[0]);
    expect(run.arm).toBeLessThan(CHASE.arm[0]);
    expect(run.arm).toBeGreaterThan(3.5);
    expect(sprint.arm).toBeGreaterThan(run.arm);
    expect(sprint.fov).toBeGreaterThan(run.fov + 10);
    expect(footView(0)).toEqual(run);
    const world = open();
    const c = newChase();
    let view = stepChase(c, { pos: [0, 0, REST], vel: [0, 0, 0] }, { yaw: 0, pitch: -0.1 }, DT, (a, b, r) => world.sweep(a, b, r), false, true);
    for (let k = 0; k < 240; k++) view = stepChase(c, { pos: [0, 0, REST], vel: [0, 0, 0] }, { yaw: 0, pitch: -0.1 }, DT, (a, b, r) => world.sweep(a, b, r), false, true);
    expect(view.distance).toBeCloseTo(Math.hypot(CHASE.foot.arm[0], CHASE.foot.lift[0]), 2);
    expect(view.eye[2]).toBeGreaterThan(1.5);
    expect(view.fov).toBeCloseTo(CHASE.foot.fov[0], 2);
  });

  it('is never inside a wall behind her', () => {
    const world = new StandIn([{ lo: [-2.3, -20, 0], hi: [-2, 20, 30], building: 0 }]);
    const c = newChase();
    let view = stepChase(c, { pos: [0, 0, REST], vel: [0, 0, 0] }, { yaw: 0, pitch: 0 }, DT, (a, b, r) => world.sweep(a, b, r), false, true);
    for (let k = 0; k < 120; k++) view = stepChase(c, { pos: [0, 0, REST], vel: [0, 0, 0] }, { yaw: 0, pitch: 0 }, DT, (a, b, r) => world.sweep(a, b, r), false, true);
    expect(view.eye[0]).toBeGreaterThanOrEqual(-2 + CHASE.probe - 1e-6);
  });
});
