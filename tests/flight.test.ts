import { describe, expect, it } from 'vitest';
import { armFor, CHASE, fovFor, liftFor, newChase, slamLook, slamView, stepChase } from '../src/flight/chase.ts';
import {
  animationFor, beamEnd, blastPoint, BOOST, boostSpeed, cornerSpeed, FLIGHT, type FlightEvent, type FlightInput, type FlightState, knocked, LASER, length, lookDirection, NO_INPUT, RAM, rams,
  RUBBLE, SLAM, slams, slamShock, speedAfterRam, speedLimit, startOnGround, stepFlight, targetVelocity, traceEyeRays,
} from '../src/flight/controller.ts';
import { GAME_KEYS, inputFrom, KEYS, turnLook } from '../src/flight/input.ts';
import type { Vec3 } from '../src/world/api.ts';
import { type Box, StandIn } from './standin.ts';

const DT = 1 / 60;
const REST = FLIGHT.radius + FLIGHT.skin;

/** She is in the air at `pos`, moving at `vel`. */
function airborne(pos: Vec3, vel: Vec3 = [0, 0, 0]): FlightState {
  return { ...startOnGround(pos[0], pos[1]), pos: [...pos], vel: [...vel], mode: 'flying' };
}

/** Step for `seconds` with the same keys held; returns every event and the fastest she went. */
function fly(s: FlightState, input: Partial<FlightInput>, seconds: number, world: StandIn): { events: FlightEvent[]; fastest: number } {
  const events: FlightEvent[] = [];
  let fastest = 0;
  for (let k = 0; k < Math.round(seconds / DT); k++) {
    events.push(...stepFlight(s, { ...NO_INPUT, ...input }, DT, world));
    fastest = Math.max(fastest, length(s.vel));
  }
  return { events, fastest };
}

const open = () => new StandIn([]);
/** A wall 0.3 m thick across the x axis at x = 50, 40 m wide and 30 m high. */
const wall = (): Box => ({ lo: [50, -20, 0], hi: [50.3, 20, 30], building: 0 });

describe('speed limits', () => {
  it('hovers at no more than hover speed, whichever way the keys push', () => {
    for (const input of [{ strafe: 1 }, { forward: -1 }, { climb: 1 }, { strafe: -1, forward: -1, climb: 1 }] as Partial<FlightInput>[]) {
      const s = airborne([0, 0, 50]);
      const { fastest } = fly(s, input, 3, open());
      expect(fastest).toBeGreaterThan(FLIGHT.hoverSpeed - 0.01);
      expect(fastest).toBeLessThanOrEqual(FLIGHT.hoverSpeed + 1e-6);
    }
    expect(speedLimit(0)).toBe(FLIGHT.hoverSpeed);
    expect(speedLimit(-1)).toBe(FLIGHT.hoverSpeed);
  });

  it('cruises at no more than cruise speed with W held, and gets there', () => {
    const s = airborne([0, 0, 50]);
    const { fastest } = fly(s, { forward: 1, strafe: 1, climb: 1 }, 5, open());
    expect(fastest).toBeCloseTo(FLIGHT.cruiseSpeed, 6);
    expect(speedLimit(1)).toBe(FLIGHT.cruiseSpeed);
    expect(length(targetVelocity({ ...NO_INPUT, forward: 1, strafe: 1, climb: 1 }))).toBeCloseTo(FLIGHT.cruiseSpeed, 9);
  });

  it('flies where she looks: W held, the velocity ends along the line of sight', () => {
    const s = airborne([0, 0, 50]);
    fly(s, { forward: 1, yaw: 0 }, 3, open());
    // looking somewhere else: she comes round to it, and is back at cruise speed along it
    const yaw = 2, pitch = 0.4;
    fly(s, { forward: 1, yaw, pitch }, 3, open());
    const look = lookDirection(yaw, pitch);
    for (let a = 0; a < 3; a++) expect(s.vel[a] / FLIGHT.cruiseSpeed).toBeCloseTo(look[a], 5);
  });

  it('stops when the keys are let go', () => {
    const s = airborne([0, 0, 50], [FLIGHT.cruiseSpeed, 0, 0]);
    fly(s, {}, 1.5, open());
    expect(length(s.vel)).toBe(0);
  });

  it('the dash covers its distance in its time, and ends at cruise speed', () => {
    let distance = 0;
    const n = 6000;
    for (let k = 0; k < n; k++) distance += boostSpeed(((k + 0.5) * BOOST.seconds) / n) * (BOOST.seconds / n);
    expect(distance).toBeCloseTo(BOOST.distance, 3);
    expect(boostSpeed(0)).toBe(FLIGHT.cruiseSpeed);
    expect(boostSpeed(BOOST.seconds)).toBe(FLIGHT.cruiseSpeed);
    expect(speedLimit(1, BOOST.seconds / 2)).toBe(boostSpeed(BOOST.seconds / 2));
  });

  it('a press of Shift dashes about 400 m, sends the pressure wave along the way, and needs charging again', () => {
    const world = open();
    const s = airborne([0, 0, 50], [FLIGHT.cruiseSpeed, 0, 0]);
    const events: FlightEvent[] = [];
    let from: Vec3 | null = null, to: Vec3 | null = null;
    for (let k = 0; k < 150; k++) {
      // (Shift held throughout: one dash, not one a step)
      const step = stepFlight(s, { ...NO_INPUT, forward: 1, boost: true }, DT, world);
      for (const e of step) {
        if (e.type === 'boost' && e.phase === 'dash') from = [...s.pos];
        if (e.type === 'boost' && e.phase === 'end') to = [...s.pos];
      }
      events.push(...step);
    }
    expect(events.filter((e) => e.type === 'boost').map((e) => (e as { phase: string }).phase)).toEqual(['windup', 'dash', 'end']);
    // (the dash event comes at the end of its first step, so one step's travel is missing from this measure)
    expect(to![0] - from![0]).toBeGreaterThan(BOOST.distance - 10);
    expect(to![0] - from![0]).toBeLessThan(BOOST.distance + 1);
    expect(length(s.vel)).toBeCloseTo(FLIGHT.cruiseSpeed, 6);
    // the wave: end to end along what she covered, glass only
    const waves = world.calls.pressureWave;
    expect(waves.length).toBeGreaterThan(10);
    expect(waves[0].from[0]).toBeLessThan(from![0] + 0.01);
    // (each stretch is sent as she comes within the lead of it, so the last runs that far past where the dash ends)
    expect(waves[waves.length - 1].to[0]).toBeGreaterThan(to![0] - 0.01);
    expect(waves[waves.length - 1].to[0]).toBeLessThan(to![0] + BOOST.waveLead + BOOST.waveEvery + 5);
    for (let k = 1; k < waves.length; k++) expect(waves[k].from).toEqual(waves[k - 1].to);
    expect(world.calls.tube.length + world.calls.groundShock.length).toBe(0);
    // no second dash until it has charged
    expect(s.boost.charge).toBeLessThan(1);
    const again = stepFlight(s, { ...NO_INPUT, forward: 1, boost: false }, DT, world).concat(stepFlight(s, { ...NO_INPUT, forward: 1, boost: true }, DT, world));
    expect(again.some((e) => e.type === 'boost')).toBe(false);
    fly(s, { forward: 1 }, BOOST.recharge, world);
    expect(stepFlight(s, { ...NO_INPUT, forward: 1, boost: true }, DT, world)).toContainEqual({ type: 'boost', phase: 'windup' });
  });
});

describe('the pressure wave runs ahead of her', () => {
  it('each stretch is sent while she is still short of it, by no more than the lead', () => {
    const world = open();
    const s = airborne([0, 0, 50], [FLIGHT.cruiseSpeed, 0, 0]);
    let sent = 0;
    const ahead: number[] = [];
    for (let k = 0; k < 150; k++) {
      stepFlight(s, { ...NO_INPUT, forward: 1, boost: true }, DT, world);
      for (const w of world.calls.pressureWave.slice(sent)) ahead.push(w.from[0] - s.pos[0]);
      sent = world.calls.pressureWave.length;
    }
    // (the first starts where the dash did, a step behind her by the time it is sent, and the next
    // few go out with it; after that one at a time, each at the lead)
    expect(ahead[0]).toBeGreaterThan(-boostSpeed(DT) * DT - 1e-6);
    expect(Math.max(...ahead)).toBeLessThanOrEqual(BOOST.waveLead + 1e-6);
    expect(Math.min(...ahead.slice(4))).toBeGreaterThan(BOOST.waveLead - BOOST.waveEvery - 6);
    expect(ahead.slice(1).filter((a) => a < 0)).toEqual([]);
  });
});

describe('turning', () => {
  /** At cruise along +x with W held, the line of sight turned `degrees` to the left over `seconds`: where she went, and how slow she got, until she was on the new heading. */
  const turn = (degrees: number, seconds: number) => {
    const s = airborne([0, 0, 50], [FLIGHT.cruiseSpeed, 0, 0]);
    const world = open();
    const total = (degrees * Math.PI) / 180;
    let on = 0, across = 0, slowest = Infinity, took = -1;
    for (let k = 0; k < 600 && took < 0; k++) {
      const yaw = total * Math.min(1, seconds > 0 ? ((k + 1) * DT) / seconds : 1);
      stepFlight(s, { ...NO_INPUT, forward: 1, yaw }, DT, world);
      on = Math.max(on, s.pos[0]);
      across = Math.max(across, Math.abs(s.pos[1]));
      slowest = Math.min(slowest, length(s.vel));
      if ((s.vel[0] * Math.cos(total) + s.vel[1] * Math.sin(total)) / length(s.vel) > 0.985) took = (k + 1) * DT;
    }
    return { on, across, slowest, took };
  };

  it('asks for all her speed in an easy turn and little of it in a turn back', () => {
    expect(cornerSpeed(0)).toBe(1);
    expect(cornerSpeed(FLIGHT.corner[0])).toBe(1);
    expect(cornerSpeed(FLIGHT.corner[1])).toBeCloseTo(FLIGHT.cornerLow, 9);
    expect(cornerSpeed(Math.PI)).toBeCloseTo(FLIGHT.cornerLow, 9);
    expect(cornerSpeed(0.7)).toBeGreaterThan(FLIGHT.cornerLow);
    expect(cornerSpeed(0.7)).toBeLessThan(1);
  });

  it('an easy turn costs no speed: her heading swings at what the grip gives', () => {
    const s = airborne([0, 0, 50], [FLIGHT.cruiseSpeed, 0, 0]);
    // the line of sight kept 10 degrees ahead of her heading
    let turned = 0;
    for (let k = 0; k < 30; k++) {
      const heading = Math.atan2(s.vel[1], s.vel[0]);
      stepFlight(s, { ...NO_INPUT, forward: 1, yaw: heading + 0.175 }, DT, open());
      turned = Math.atan2(s.vel[1], s.vel[0]);
    }
    expect(turned / 0.5).toBeCloseTo(FLIGHT.grip / FLIGHT.cruiseSpeed, 1);
    expect(length(s.vel)).toBeGreaterThan(FLIGHT.cruiseSpeed - 1.5);
  });

  it('a hard turn sheds her speed, brings her round in a few metres, and she wins the speed back', () => {
    const quick = turn(180, 0.45);
    expect(quick.across).toBeLessThan(11);
    expect(quick.on).toBeLessThan(22);
    expect(quick.slowest).toBeLessThan(25);
    expect(quick.took).toBeLessThan(0.7);
    // a quarter turn, as quick
    const quarter = turn(90, 0.25);
    expect(quarter.on).toBeLessThan(24);
    expect(quarter.slowest).toBeLessThan(60);
    // back at cruise speed two and a half seconds after a turn back
    const s = airborne([0, 0, 50], [FLIGHT.cruiseSpeed, 0, 0]);
    fly(s, { forward: 1, yaw: 3.1 }, 2.5, open());
    expect(length(s.vel)).toBeCloseTo(FLIGHT.cruiseSpeed, 3);
    expect(s.vel[0]).toBeLessThan(-FLIGHT.cruiseSpeed + 1);
  });

  it('a slow sweep of the mouse is still a wide, fast turn', () => {
    const slow = turn(180, 0.9);
    expect(slow.across).toBeGreaterThan(40);
    expect(slow.slowest).toBeGreaterThan(70);
  });

  it('turns round inside one crossroads of the district at cruise, either way, touching nothing', () => {
    const d = StandIn.ofDistrict().district!;
    const x = d.streets.xs[0], y = d.streets.ys[1];
    for (const side of [1, -1]) {
      const world = StandIn.ofDistrict();
      // south down the west street at the sixth storey, and a half turn of the mouse in 0.45 s begun as she comes into the crossroads
      const s = airborne([x, y + 80, 18], [0, -FLIGHT.cruiseSpeed, 0]);
      const touched: string[] = [];
      let began = -1, furthest = Infinity, widest = 0;
      for (let k = 0; k < 240; k++) {
        if (began < 0 && s.pos[1] <= y + d.streets.width / 2) began = s.time;
        const yaw = -Math.PI / 2 + (began < 0 ? 0 : side * Math.PI * Math.min(1, (s.time - began + DT) / 0.45));
        for (const e of stepFlight(s, { ...NO_INPUT, forward: 1, yaw }, DT, world)) if (e.type === 'bump' || e.type === 'ram') touched.push(e.type);
        furthest = Math.min(furthest, s.pos[1]);
        widest = Math.max(widest, Math.abs(s.pos[0] - x));
        if (began >= 0 && s.time - began > 1.2) break;
      }
      expect(touched).toEqual([]);
      // she went no further than the far side of the crossroads' buildings, and came back up her own street
      expect(y - furthest).toBeLessThan(16);
      expect(widest).toBeLessThan(10.5);
      expect(s.vel[1]).toBeGreaterThan(20);
    }
  });
});

describe('rubble in the air', () => {
  it('asks the world every step about the stretch she covered, a little wider than she is', () => {
    const world = open();
    const s = airborne([0, 0, 50], [FLIGHT.cruiseSpeed, 0, 0]);
    stepFlight(s, { ...NO_INPUT, forward: 1 }, DT, world);
    expect(world.calls.shove).toHaveLength(1);
    const call = world.calls.shove[0];
    expect(call.from).toEqual([0, 0, 50]);
    expect(call.to[0]).toBeCloseTo(FLIGHT.cruiseSpeed * DT, 6);
    expect(call.radius).toBeCloseTo(FLIGHT.radius + RUBBLE.reach, 9);
    expect(call.velocity[0]).toBeCloseTo(FLIGHT.cruiseSpeed, 6);
  });

  it('slows her the way she was going, never to less than she needs to ram her way out, and knocks her the way it was going', () => {
    // a little rubble dead ahead: slowed by what it took, over her mass
    expect(knocked([90, 0, 0], [40, 0, 0])).toEqual([90 - 40 / RUBBLE.mass, 0, 0]);
    // a great deal of it: still fast enough to go through a wall
    expect(knocked([90, 0, 0], [5000, 0, 0])).toEqual([RUBBLE.floor, 0, 0]);
    expect(RUBBLE.floor).toBeGreaterThan(RAM.speed);
    // already slower than that: it does not slow her the way she is going, but it still knocks her aside
    expect(knocked([20, 0, 0], [60, 0, 0])).toEqual([20, 0, 0]);
    expect(knocked([20, 0, 0], [60, 24, 0])).toEqual([20, -24 / RUBBLE.mass, 0]);
    // a slab coming down on her as she hovers (it lost momentum upwards, so she is driven down), without limit
    expect(knocked([0, 0, 0], [0, 0, 160])[2]).toBeCloseTo(-160 / RUBBLE.mass, 9);
    // the same slab as she passes under it at speed: driven down, and her speed forward kept
    const v = knocked([90, 0, 0], [0, 0, 160]);
    expect(v[0]).toBe(90);
    expect(v[2]).toBeCloseTo(-160 / RUBBLE.mass, 9);
  });

  it('tells the page when it is felt, takes it off a dash, and leaves her alone on the ground', () => {
    const world = open();
    const s = airborne([0, 0, 50], [FLIGHT.cruiseSpeed, 0, 0]);
    world.rubble = { pieces: 3, impulse: [10 * RUBBLE.mass, 0, 0] };
    const events = stepFlight(s, { ...NO_INPUT, forward: 1 }, DT, world);
    expect(events).toContainEqual({ type: 'rubble', pieces: 3, speed: 10 });
    expect(length(s.vel)).toBeCloseTo(FLIGHT.cruiseSpeed - 10, 6);
    // a touch too light to feel: knocked aside all the same, and nothing said
    world.rubble = { pieces: 1, impulse: [RUBBLE.mass * RUBBLE.felt * 0.5, 0, 0] };
    expect(stepFlight(s, { ...NO_INPUT, forward: 1 }, DT, world).some((e) => e.type === 'rubble')).toBe(false);
    // in a dash, what it takes stays taken
    const d = airborne([0, 0, 50], [FLIGHT.cruiseSpeed, 0, 0]);
    for (let k = 0; k < 30; k++) stepFlight(d, { ...NO_INPUT, forward: 1, boost: true }, DT, world);
    expect(d.boost.phase).toBe('dash');
    const fast = length(d.vel);
    world.rubble = { pieces: 4, impulse: [fast * RUBBLE.mass * 0.25, 0, 0] };
    stepFlight(d, { ...NO_INPUT, forward: 1, boost: true }, DT, world);
    stepFlight(d, { ...NO_INPUT, forward: 1, boost: true }, DT, world);
    expect(length(d.vel)).toBeCloseTo(fast * 0.75, 0);
    // standing on the ground she is braced
    const g = startOnGround(0, 0);
    world.rubble = { pieces: 2, impulse: [0, 0, 300] };
    stepFlight(g, NO_INPUT, DT, world);
    expect(g.mode).toBe('landed');
    expect(g.vel).toEqual([0, 0, 0]);
  });
});

describe('the ram', () => {
  it('goes through at the threshold and not under it; never through the ground; easier once a ram is under way', () => {
    expect(rams('piece', RAM.speed - 0.01)).toBe(false);
    expect(rams('piece', RAM.speed)).toBe(true);
    expect(rams('pane', RAM.speed - 0.01)).toBe(false);
    expect(rams('pane', RAM.speed)).toBe(true);
    expect(rams('ground', 300)).toBe(false);
    expect(rams('piece', RAM.commitSpeed, true)).toBe(true);
    expect(rams('piece', RAM.commitSpeed - 0.01, true)).toBe(false);
  });

  it('costs speed by the hit, the piece and the pane, never below the floor, and never adds any', () => {
    expect(speedAfterRam(90, 0)).toBeCloseTo(90 - RAM.loss, 9);
    expect(speedAfterRam(90, 10, 4)).toBeCloseTo(90 - RAM.loss - 10 * RAM.lossPerPiece - 4 * RAM.lossPerPane, 9);
    expect(speedAfterRam(90, 1000)).toBe(RAM.floor);
    expect(speedAfterRam(10, 5)).toBe(10);
  });

  it('under the threshold she stops at the wall and slides along it', () => {
    const world = new StandIn([wall()]);
    const s = airborne([40, -15, 10]);
    // facing away from the wall, S and D: backwards into it at hover speed, and along it
    const { events } = fly(s, { forward: -1, strafe: 1, yaw: Math.PI }, 2, world);
    expect(events.some((e) => e.type === 'ram')).toBe(false);
    expect(world.calls.tube.length).toBe(0);
    expect(s.pos[0]).toBeCloseTo(50 - FLIGHT.radius - FLIGHT.skin, 6);
    // (still moving: along the wall, not into it)
    expect(Math.abs(s.vel[1])).toBeGreaterThan(5);
    expect(s.vel[0]).toBeCloseTo(0, 6);
  });

  it('over the threshold she punches a tube along her path, comes out the far side, and is slowed', () => {
    const world = new StandIn([wall()]);
    const s = airborne([0, 0, 10], [FLIGHT.cruiseSpeed, 0, 0]);
    const { events } = fly(s, { forward: 1, yaw: 0 }, 0.8, world);
    const ram = events.find((e) => e.type === 'ram') as Extract<FlightEvent, { type: 'ram' }>;
    expect(ram.speed).toBeCloseTo(FLIGHT.cruiseSpeed, 6);
    expect(ram.pieces).toBe(1);
    expect(ram.building).toBe(0);
    const tube = world.calls.tube[0];
    expect(tube.radius).toBe(RAM.radius);
    // along her path: from behind where she touched to beyond the wall
    expect(tube.from[0]).toBeLessThan(50 - FLIGHT.radius);
    expect(tube.to[0]).toBeGreaterThan(50.3 + FLIGHT.radius);
    expect([tube.from[1], tube.from[2], tube.to[1], tube.to[2]]).toEqual([0, 10, 0, 10]);
    expect(s.pos[0]).toBeGreaterThan(51);
    expect(world.sweep([0, 0, 10], [100, 0, 10], FLIGHT.radius)).toBeNull();
  });

  it('is slowed by what she knocks out, and goes on through a second wall inside the commit time though slower than the threshold', () => {
    // twenty slats make the first wall: twenty pieces
    const slats: Box[] = Array.from({ length: 20 }, (_, k) => ({ lo: [50, -20, k * 0.1 + 9], hi: [50.3, 20, k * 0.1 + 9.1], building: 0 }));
    const world = new StandIn([...slats, { lo: [55, -20, 0], hi: [55.3, 20, 30], building: 0 }]);
    const s = airborne([48.5, 0, 10], [40, 0, 0]);
    const { events } = fly(s, { forward: 1, yaw: 0 }, 0.5, world);
    const rams = events.filter((e) => e.type === 'ram') as Extract<FlightEvent, { type: 'ram' }>[];
    expect(rams[0].speed).toBeGreaterThan(RAM.speed);
    expect(rams[0].pieces).toBe(20);
    // 40 m/s less 20 pieces is under the floor: she leaves the first wall at the floor, and meets the second under the threshold
    expect(rams[1].speed).toBeLessThan(RAM.speed);
    expect(rams[1].speed).toBeGreaterThanOrEqual(RAM.floor);
    expect(s.pos[0]).toBeGreaterThan(55.3 + FLIGHT.radius);
  });

  it('goes through a wide pane she strikes near its edge, and slides along a thing that will not give', () => {
    // a pane 12 m wide, struck 5 m from its middle: its middle is out of the tube's reach, but she reaches the pane
    const pane: Box = { lo: [50, -6, 0], hi: [50.05, 6, 30], building: 0, pane: true };
    const world = new StandIn([pane]);
    const s = airborne([40, 5, 10], [90, 0, 0]);
    const { events } = fly(s, { forward: 1, yaw: 0 }, 0.4, world);
    expect(events.filter((e) => e.type === 'ram')).toHaveLength(1);
    expect(s.pos[0]).toBeGreaterThan(60);
    // a world whose tube takes nothing out: she is not held against it ramming for ever, she slides
    const stubborn = new StandIn([wall()]);
    stubborn.tube = () => ({ pieces: 0, glass: 0, buildings: [] });
    const t = airborne([40, 0, 10], [90 * Math.cos(1), 90 * Math.sin(1), 0]);
    // (a quarter of a second: she reaches it, and has not yet slid off its end)
    const hit = fly(t, { forward: 1, yaw: 1 }, 0.25, stubborn).events;
    expect(hit.some((e) => e.type === 'ram')).toBe(false);
    expect(hit.some((e) => e.type === 'bump')).toBe(true);
    expect(t.pos[0]).toBeLessThan(50);
    expect(Math.abs(t.vel[1])).toBeGreaterThan(5);
  });

  it('a glancing touch at speed slides: it is the speed into the wall that counts', () => {
    const world = new StandIn([wall()]);
    const yaw = Math.PI / 2 - 0.17; // nearly along the wall
    const dir = lookDirection(yaw, 0);
    const s = airborne([45, -15, 10], [dir[0] * 90, dir[1] * 90, 0]);
    const { events } = fly(s, { forward: 1, yaw }, 0.3, world);
    expect(world.calls.tube.length).toBe(0);
    expect(events.some((e) => e.type === 'bump')).toBe(true);
    expect(s.pos[0]).toBeLessThan(50 - FLIGHT.radius);
  });
});

describe('the dive slam', () => {
  it('is a touch on the ground at the threshold speed downwards or more', () => {
    expect(slams('ground', SLAM.speed - 0.01)).toBe(false);
    expect(slams('ground', SLAM.speed)).toBe(true);
    expect(slams('piece', 200)).toBe(false);
    expect(slamShock(SLAM.speed).radius).toBe(SLAM.radius);
    expect(slamShock(90).radius).toBeGreaterThan(SLAM.radius);
    expect(slamShock(1000).radius).toBe(SLAM.radiusMost);
  });

  it('a steep dive at cruise speed fires the ground shock where she lands, and she lands hard', () => {
    const world = open();
    const pitch = -1.1;
    const dir = lookDirection(0, pitch);
    const s = airborne([0, 0, 60], [dir[0] * 90, dir[1] * 90, dir[2] * 90]);
    // (to just after she lands: held any longer, W would lift her off again)
    const { events } = fly(s, { forward: 1, pitch }, 0.9, world);
    const slam = events.filter((e) => e.type === 'slam') as Extract<FlightEvent, { type: 'slam' }>[];
    expect(slam.length).toBe(1);
    expect(slam[0].speed).toBeCloseTo(90 * Math.sin(1.1), 3);
    expect(world.calls.groundShock.length).toBe(1);
    const shock = world.calls.groundShock[0];
    expect(shock.at).toEqual([s.pos[0], s.pos[1], 0]);
    expect(shock.radius).toBeCloseTo(slamShock(slam[0].speed).radius, 9);
    expect(s.mode).toBe('landed');
    expect(s.landing).toBe('hard');
    expect(s.pos[2]).toBeCloseTo(REST, 9);
    expect(length(s.vel)).toBe(0);
  });

  it('braces just before a slam, and not before a gentle descent', () => {
    const world = open();
    const s = airborne([0, 0, 200], [0, 0, -80]);
    stepFlight(s, { ...NO_INPUT, forward: 1, pitch: -1.45 }, DT, world);
    expect(s.brace).toBe(false);
    s.pos = [0, 0, 80 * SLAM.brace * 0.8];
    stepFlight(s, { ...NO_INPUT, forward: 1, pitch: -1.45 }, DT, world);
    expect(s.brace).toBe(true);
    const slow = airborne([0, 0, 2], [0, 0, -10]);
    stepFlight(slow, { ...NO_INPUT, climb: -1 }, DT, world);
    expect(slow.brace).toBe(false);
  });

  it('skims the ground in a shallow descent at speed: no slam, no landing', () => {
    const world = open();
    const pitch = -0.17;
    const dir = lookDirection(0, pitch);
    const s = airborne([0, 0, 6], [dir[0] * 90, dir[1] * 90, dir[2] * 90]);
    const { events } = fly(s, { forward: 1, pitch }, 1, world);
    expect(world.calls.groundShock.length).toBe(0);
    expect(events.some((e) => e.type === 'slam' || e.type === 'land')).toBe(false);
    expect(s.mode).toBe('flying');
    expect(s.pos[2]).toBeCloseTo(REST, 6);
    expect(s.pos[0]).toBeGreaterThan(60);
  });

  it('sets down softly with the descend key, and is on her feet: no key but a jump lifts her', () => {
    const world = open();
    const s = airborne([0, 0, 4]);
    const { events } = fly(s, { climb: -1 }, 1, world);
    expect(events.filter((e) => e.type === 'land').length).toBe(1);
    expect(world.calls.groundShock.length).toBe(0);
    expect(s.mode).toBe('landed');
    expect(s.landing).toBe('soft');
    // (the descend key does not lift her, and W runs her along the ground)
    expect(fly(s, { climb: -1 }, 1, world).events).toEqual([]);
    expect(fly(s, { forward: 1 }, 1, world).events).toEqual([]);
    expect(s.mode).toBe('landed');
    expect(s.pos[2]).toBeCloseTo(REST, 9);
    expect(s.pos[0]).toBeGreaterThan(5);
  });

  it('does nothing in the moment after a slam: no step, no jump', () => {
    const world = open();
    const s = airborne([0, 0, 1.5], [0, 0, -80]);
    stepFlight(s, { ...NO_INPUT }, DT, world);
    expect(s.landing).toBe('hard');
    expect(fly(s, { forward: 1, climb: 1 }, FLIGHT.lockHard - 0.1, world).events).toEqual([]);
    expect(s.pos[0]).toBe(0);
    expect(s.jump.charge).toBe(-1);
    // (Space, still held when the moment is over, is not a press: let go and pressed again, it is a jump)
    fly(s, { climb: 1 }, 0.2, world);
    expect(s.mode).toBe('landed');
    fly(s, {}, DT, world);
    fly(s, { climb: 1 }, 2 * DT, world);
    expect(fly(s, {}, DT, world).events.map((e) => e.type)).toEqual(['jump']);
  });
});

describe('falling', () => {
  it('X cuts the thrust and she drops; a low drop is a landing, a high one a slam', () => {
    for (const [height, how] of [[15, 'soft'], [90, 'hard']] as const) {
      const world = open();
      const s = airborne([0, 0, height]);
      const { events } = fly(s, { cut: true }, 0.2, world);
      expect(s.mode).toBe('falling');
      expect(s.vel[2]).toBeLessThan(-3);
      events.push(...fly(s, {}, 6, world).events);
      expect(s.mode).toBe('landed');
      expect(s.landing).toBe(how);
      expect(world.calls.groundShock.length).toBe(how === 'hard' ? 1 : 0);
    }
  });

  it('Space relights it, and W alone does not', () => {
    const world = open();
    const s = airborne([0, 0, 400]);
    fly(s, { cut: true }, 1, world);
    expect(s.vel[2]).toBeCloseTo(-FLIGHT.gravity, 1);
    fly(s, { forward: 1 }, 0.5, world);
    expect(s.mode).toBe('falling');
    expect(fly(s, { climb: 1 }, 1.5, world).events).toEqual([{ type: 'takeoff' }]);
    expect(s.mode).toBe('flying');
    expect(s.vel[2]).toBeCloseTo(FLIGHT.hoverSpeed, 6);
  });

  it('she falls when what she stands on goes', () => {
    const roof: Box = { lo: [-5, -5, 19], hi: [5, 5, 20], building: 0 };
    const world = new StandIn([roof]);
    const s: FlightState = { ...startOnGround(0, 0), pos: [0, 0, 20 + REST] };
    expect(fly(s, {}, 0.5, world).events).toEqual([]);
    expect(s.mode).toBe('landed');
    world.tube([-9, 0, 19.5], [9, 0, 19.5], 1, 50);
    expect(fly(s, {}, 0.1, world).events).toContainEqual({ type: 'fall' });
    expect(s.mode).toBe('falling');
    fly(s, {}, 3, world);
    expect(s.mode).toBe('landed');
    expect(s.pos[2]).toBeCloseTo(REST, 9);
  });
});

describe('the animation she is in', () => {
  const at = (speed: number, extra: Partial<FlightState> = {}) => animationFor({ mode: 'flying', landing: 'none', landedFor: 0, brace: false, vel: [speed, 0, 0], jump: { charge: -1, held: false }, ...extra });
  const none = { fly: 0, speed: 0, crouch: 0 };

  it('floats while hovering and flies at speed, mixed by speed in between', () => {
    expect(at(0)).toEqual({ ...none, set: 'flight', play: 'loop' });
    expect(at(FLIGHT.hoverSpeed * 0.8).fly).toBe(0);
    expect(at(FLIGHT.cruiseSpeed).fly).toBe(1);
    expect(at(boostSpeed(0.7)).fly).toBe(1);
    const mid = at(FLIGHT.hoverSpeed * 1.4).fly;
    expect(mid).toBeGreaterThan(0.2);
    expect(mid).toBeLessThan(0.8);
    expect(at(20).fly).toBeLessThan(at(25).fly);
  });

  it('lands hard after a slam, and is already in that clip as she braces for one', () => {
    expect(at(0, { mode: 'landed', landing: 'hard' })).toEqual({ ...none, set: 'Hard Landing', play: 'run' });
    expect(at(90, { brace: true })).toEqual({ ...none, set: 'Hard Landing', play: 'start' });
    expect(at(60, { mode: 'falling', brace: true })).toEqual({ ...none, set: 'Hard Landing', play: 'start' });
    // she stays in the landing while she stands there, and leaves it when she moves off or crouches for a jump
    expect(at(0, { mode: 'landed', landing: 'hard', landedFor: 5 }).set).toBe('Hard Landing');
    expect(at(3, { mode: 'landed', landing: 'hard', landedFor: 0.3 }).set).toBe('Hard Landing');
    expect(at(3, { mode: 'landed', landing: 'hard', landedFor: 1 }).set).toBe('foot');
    expect(at(0, { mode: 'landed', landing: 'hard', landedFor: 1, jump: { charge: 0.2, held: true } }).set).toBe('foot');
  });

  it('is in the air without thrust; on her feet stands, steps by her speed, and crouches as a jump charges', () => {
    expect(at(20, { mode: 'falling' })).toEqual({ ...none, set: 'air', play: 'loop' });
    expect(at(0, { mode: 'landed', landing: 'soft' })).toEqual({ ...none, set: 'foot', play: 'loop' });
    expect(at(0, { mode: 'landed', landing: 'none' })).toEqual({ ...none, set: 'foot', play: 'loop' });
    expect(at(6.5, { mode: 'landed' }).speed).toBe(6.5);
    // (her speed along the floor: not how fast she is falling onto it)
    expect(animationFor({ mode: 'landed', landing: 'soft', landedFor: 0, brace: false, vel: [3, 4, 0], jump: { charge: -1, held: false } }).speed).toBe(5);
    const half = at(0, { mode: 'landed', jump: { charge: 0.5, held: true } }).crouch;
    expect(half).toBeGreaterThan(0.5);
    expect(half).toBeLessThan(1);
    expect(at(0, { mode: 'landed', jump: { charge: 1, held: true } }).crouch).toBe(1);
  });
});

describe('the blast', () => {
  it('lands 3 m inside the first thing on the line of sight past her, on the ground where it touches, nowhere in open sky', () => {
    // a low block between the camera and her is behind her on the line of sight: it is not what is hit
    const world = new StandIn([wall(), { lo: [2, -1, 9], hi: [3, 1, 11], building: 1 }]);
    const eye: Vec3 = [0, 0, 10];
    const pilot: Vec3 = [8, 0, 9];
    const inWall = blastPoint(world, eye, [1, 0, 0], pilot)!;
    expect(inWall.hit.building).toBe(0);
    expect(inWall.at[0]).toBeCloseTo(50 - 0.05 + 3, 6);
    const down = lookDirection(0, -0.5);
    const onGround = blastPoint(world, eye, down, pilot)!;
    expect(onGround.hit.kind).toBe('ground');
    expect(onGround.at[2]).toBeCloseTo(0.05, 6);
    expect(blastPoint(world, eye, [0, 0, 1], pilot)).toBeNull();
  });
});

describe('the beams from her eyes', () => {
  it('opens two contact points over the street and keeps a narrow pair on a wall', () => {
    const eyes: [Vec3, Vec3] = [[5, 0.04, 12], [5, -0.04, 12]];
    const street = traceEyeRays(open(), [0, 0, 14], 0, -0.75, [5, 0, 12], eyes, true);
    expect(street.every(ray => ray.hit?.kind === 'ground')).toBe(true);
    expect(street[0].end[1] - street[1].end[1]).toBeGreaterThan(2);
    const wallRays = traceEyeRays(new StandIn([wall()]), [0, 0, 14], 0, 0, [5, 0, 12], eyes, true);
    expect(wallRays.every(ray => ray.hit?.building === 0)).toBe(true);
    expect(wallRays[0].end[1] - wallRays[1].end[1]).toBeLessThan(0.7);
  });

  it('checks obstructions from each eye and leaves open sky without a contact', () => {
    const world = new StandIn([{ lo: [6, 0.04, 11], hi: [7, 2, 13], building: 1 }]);
    const rays = traceEyeRays(world, [0, 0, 15], 0, 0, [5, 0, 12], [[5, 0.08, 12], [5, -0.08, 12]], true);
    expect(rays[0].hit?.building).toBe(1);
    expect(rays[1].hit).toBeNull();
  });

  it('end on the first thing on the line of sight past her and cut into it; the ground is only scarred', () => {
    const world = new StandIn([wall()]);
    // the camera behind her, both looking along +x at the wall
    const b = beamEnd(world, [0, 0, 10], [1, 0, 0], [5, 0, 10]);
    expect(b.end[0]).toBeCloseTo(50 - 0.05, 6);
    expect(b.cut).toEqual({ at: b.end, depth: LASER.depth });
    // looking down at the ground
    const g = beamEnd(new StandIn([]), [0, 0, 10], [0.6, 0, -0.8], [0.6, 0, 9.2]);
    expect(g.end[2]).toBeCloseTo(0.05, 6);
    expect(g.cut!.depth).toBeLessThan(0.2);
  });

  it('run out to their reach in open sky and cut nothing; what is between the camera and her does not stop them', () => {
    const sky = beamEnd(new StandIn([]), [0, 0, 10], [1, 0, 0], [5, 0, 10]);
    expect(sky.cut).toBeNull();
    expect(sky.end[0]).toBeCloseTo(LASER.reach, 6);
    // a wall between the camera and her, another beyond her: the beams start at her
    const world = new StandIn([{ lo: [2, -20, 0], hi: [2.3, 20, 30], building: 0 }, wall()]);
    expect(beamEnd(world, [0, 0, 10], [1, 0, 0], [5, 0, 10]).end[0]).toBeCloseTo(50 - 0.05, 6);
  });

  it('are on F, which the page keeps from the browser', () => {
    expect(KEYS.laser).toEqual(['KeyF']);
    expect(GAME_KEYS.has('KeyF')).toBe(true);
  });
});

describe('the chase camera', () => {
  const settle = (world: StandIn, pos: Vec3, vel: Vec3, yaw = 0, pitch = 0) => {
    const c = newChase();
    let view = stepChase(c, { pos, vel }, { yaw, pitch }, DT, (a, b, r) => world.sweep(a, b, r));
    for (let k = 0; k < 240; k++) view = stepChase(c, { pos, vel }, { yaw, pitch }, DT, (a, b, r) => world.sweep(a, b, r));
    return view;
  };

  it('sits behind and above her on the line of sight', () => {
    const view = settle(open(), [0, 0, 50], [0, 0, 0]);
    expect(view.eye[0]).toBeCloseTo(-CHASE.arm[0], 3);
    expect(view.eye[1]).toBeCloseTo(0, 6);
    expect(view.eye[2]).toBeCloseTo(50 + CHASE.lift[0], 3);
  });

  it('widens and lengthens with speed', () => {
    expect(fovFor(0)).toBe(CHASE.fov[0]);
    expect(fovFor(FLIGHT.cruiseSpeed)).toBeCloseTo(CHASE.fov[1], 9);
    expect(fovFor(boostSpeed(0.7), true)).toBe(CHASE.fov[2]);
    expect(armFor(0, true)).toBe(CHASE.arm[2]);
    expect(armFor(FLIGHT.cruiseSpeed)).toBeGreaterThan(armFor(0));
    expect(liftFor(FLIGHT.cruiseSpeed)).toBeGreaterThan(liftFor(0));
    expect(settle(open(), [0, 0, 50], [FLIGHT.cruiseSpeed, 0, 0]).fov).toBeCloseTo(CHASE.fov[1], 3);
  });

  it('is never inside a wall behind her, or under the ground', () => {
    // a wall 3 m behind her: the camera stays on her side of it
    const world = new StandIn([{ lo: [-3.3, -20, 0], hi: [-3, 20, 30], building: 0 }]);
    const view = settle(world, [0, 0, 10], [0, 0, 0]);
    expect(view.eye[0]).toBeGreaterThanOrEqual(-3 + CHASE.probe - 1e-6);
    expect(view.distance).toBeLessThan(CHASE.arm[0]);
    // looking straight up from near the ground: the camera would be below it
    const low = settle(open(), [0, 0, 1], [0, 0, 0], 0, 1.2);
    expect(low.eye[2]).toBeGreaterThanOrEqual(CHASE.probe - 1e-6);
  });

  it('stays near her through a dash: no further than the dash arm and its short trail', () => {
    const world = open();
    const c = newChase();
    const sweep = (a: Vec3, b: Vec3, r: number) => world.sweep(a, b, r);
    const s = airborne([0, 0, 50], [FLIGHT.cruiseSpeed, 0, 0]);
    for (let k = 0; k < 60; k++) stepChase(c, s, { yaw: 0, pitch: 0 }, DT, sweep);
    let furthest = 0;
    for (let k = 0; k < 110; k++) {
      stepFlight(s, { ...NO_INPUT, forward: 1, boost: true }, DT, world);
      const view = stepChase(c, s, { yaw: 0, pitch: 0 }, DT, sweep, s.boost.phase !== 'ready');
      if (s.boost.phase === 'dash') furthest = Math.max(furthest, view.distance);
    }
    expect(furthest).toBeGreaterThan(CHASE.arm[1]);
    expect(furthest).toBeLessThan(Math.hypot(CHASE.arm[2] + CHASE.lagMostDash, CHASE.lift[2]) + 0.01);
    expect(CHASE.arm[2]).toBeLessThan(8);
  });

  it('backs off after a slam and brings the line of sight up out of the dive, then comes back in', () => {
    const world = open();
    const c = newChase();
    const sweep = (a: Vec3, b: Vec3, r: number) => world.sweep(a, b, r);
    const pilot = { pos: [0, 0, 0.78] as Vec3, vel: [0, 0, 0] as Vec3 };
    // she dived looking almost straight down
    const look = { yaw: 0, pitch: -1.36 };
    for (let k = 0; k < 60; k++) stepChase(c, pilot, look, DT, sweep);
    slamView(c);
    let view = stepChase(c, pilot, look, DT, sweep);
    for (let k = 0; k < 30; k++) {
      slamLook(c, look, DT);
      view = stepChase(c, pilot, look, DT, sweep);
    }
    // half a second on: the camera is out at the slam's arm, behind and above her, looking down at her and not from overhead
    expect(look.pitch).toBeCloseTo(CHASE.slam.pitch, 6);
    expect(view.distance).toBeGreaterThan(CHASE.slam.arm - 0.5);
    expect(view.eye[2]).toBeGreaterThan(4);
    expect(view.eye[0]).toBeLessThan(-5);
    // the mouse still turns it: looking down again after that moment is the player's to do
    look.pitch = -1.2;
    for (let k = 0; k < 20; k++) slamLook(c, look, DT);
    expect(look.pitch).toBe(-1.2);
    // a look already level is left alone by a slam
    const level = { yaw: 0, pitch: -0.2 };
    slamView(c);
    slamLook(c, level, DT);
    expect(level.pitch).toBe(-0.2);
    // and when its time is up the camera comes back in
    for (let k = 0; k < 240; k++) view = stepChase(c, pilot, level, DT, sweep);
    expect(view.distance).toBeLessThan(CHASE.arm[0] + 1.5);
  });

  it('falls behind when she leaps forward, and comes back', () => {
    const world = open();
    const c = newChase();
    const sweep = (a: Vec3, b: Vec3, r: number) => world.sweep(a, b, r);
    for (let k = 0; k < 60; k++) stepChase(c, { pos: [0, 0, 50], vel: [0, 0, 0] }, { yaw: 0, pitch: 0 }, DT, sweep);
    let behind = 0;
    for (let k = 0; k < 30; k++) {
      stepChase(c, { pos: [0, 0, 50], vel: [200, 0, 0] }, { yaw: 0, pitch: 0 }, DT, sweep);
      behind = Math.max(behind, -c.lag[0]);
    }
    expect(behind).toBeGreaterThan(2);
    expect(behind).toBeLessThanOrEqual(CHASE.lagMost);
    for (let k = 0; k < 400; k++) stepChase(c, { pos: [0, 0, 50], vel: [200, 0, 0] }, { yaw: 0, pitch: 0 }, DT, sweep);
    expect(length(c.lag)).toBeLessThan(0.01);
  });
});

describe('keys and mouse', () => {
  it('reads the held keys as the brief lays them out', () => {
    const look = { yaw: 0.3, pitch: -0.1 };
    expect(inputFrom(new Set(), look)).toEqual({ ...NO_INPUT, ...look });
    expect(inputFrom(new Set(['KeyW', 'KeyD', 'Space', 'ShiftLeft']), look)).toMatchObject({ forward: 1, strafe: 1, climb: 1, boost: true, cut: false });
    expect(inputFrom(new Set(['KeyS', 'KeyA', 'ControlLeft']), look)).toMatchObject({ forward: -1, strafe: -1, climb: -1 });
    expect(inputFrom(new Set(['KeyC', 'KeyX']), look)).toMatchObject({ climb: -1, cut: true });
    expect(inputFrom(new Set(['AltLeft', 'KeyW']), look)).toMatchObject({ walk: true, forward: 1 });
    expect(inputFrom(new Set(['KeyW']), look).walk).toBe(false);
    expect(GAME_KEYS.has('AltLeft') && GAME_KEYS.has('AltRight')).toBe(true);
    expect(inputFrom(new Set(['KeyW', 'KeyS']), look).forward).toBe(0);
  });

  it('the mouse turns the line of sight, and cannot take it past straight up or down', () => {
    const look = { yaw: 0, pitch: 0 };
    turnLook(look, 100, -50);
    expect(look.yaw).toBeLessThan(0);
    expect(look.pitch).toBeGreaterThan(0);
    turnLook(look, 0, -100000);
    expect(look.pitch).toBe(CHASE.pitchLimit);
    turnLook(look, 0, 100000);
    expect(look.pitch).toBe(-CHASE.pitchLimit);
  });
});
