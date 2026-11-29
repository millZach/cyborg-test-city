// fly.html: the district with the pilot in it, on foot and in the air, followed by a chase camera
// and played with the keyboard and the mouse. This file is the page: input, the frame loop, the camera, the readout, and what the
// tools drive (tools/fly.mjs). How she moves is controller.ts, the camera's motion is chase.ts,
// how she is drawn is pilot.ts; the world is reached only through src/world/api.ts.
//
// URL: ?seed=7 &dust=0 &hud=0 &lock=0 (no pointer lock: the mouse always looks, every click fires)
//      &sens=0.0022 (radians of look per pixel of mouse) &zoom=0.4 (the camera that much nearer her)
//      &hand=marked (with lock=0: only mouse events carrying Alt and Meta count, which is how the tools
//      send theirs, so a real mouse passing over the window in the middle of a run changes nothing)
//      &film=1 (fixed steps, driven by tools/fly.mjs)
// Keys: on foot W A S D run, Alt walks, Shift sprints, Space jumps (held, it charges a leap). In the
//       air Space lights the thrusters; then W A S D move, Space up, C or Ctrl down, Shift boost, X cut thrust. R reset the district,
//       H hide the readout. Mouse looks; click fires a blast at what the crosshair is on; F or the
//       right button, held, fires the beams from her eyes at it.

import * as THREE from 'three/webgpu';
import { createWorld, type Vec3, type World } from '../world/api.ts';
import { Beams } from './beams.ts';
import { type ChaseView, newChase, shake, slamLook, slamView, stepChase } from './chase.ts';
import { blastPoint, BOOST, FLIGHT, type EyeRay, type FlightEvent, FOOT, JUMP, LASER, length, lookDirection, type Mode, startOf, startOnGround, stepFlight, traceEyeRays } from './controller.ts';
import { codeOf, GAME_KEYS, inputFrom, KEYS, SENSITIVITY, turnLook } from './input.ts';
import { Pilot } from './pilot.ts';
import { CitySound } from '../audio/city-sound.ts';

const q = new URLSearchParams(location.search);
const num = (k: string, d: number) => (q.has(k) && q.get(k) !== '' && Number.isFinite(Number(q.get(k))) ? Number(q.get(k)) : d);
const opt = {
  seed: num('seed', 7),
  engine: (q.get('engine') === 'legacy' ? 'legacy' : 'v2') as 'v2' | 'legacy',
  dust: q.get('dust') !== '0',
  hud: q.get('hud') !== '0',
  lock: q.get('lock') !== '0',
  film: q.get('film') === '1',
  sens: num('sens', SENSITIVITY),
  marked: q.get('hand') === 'marked',
  zoom: num('zoom', 1),
};

/** The blast a click fires: its radius and power, seconds between shots, and how long its flash is drawn. */
const BLAST = { radius: 8, power: 1, every: 0.3, flash: 0.14 };
/** The jets on the ground: under this height (m) they raise dust, a puff every so many seconds. */
const WASH = { under: 9, every: 0.06 };
const DT = 1 / 60;

const canvas = document.getElementById('view') as HTMLCanvasElement;
const el = (id: string) => document.getElementById(id) as HTMLElement;
const dollars = (v: number) => '$' + Math.round(v).toLocaleString('en-US');

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type Loose = any;

async function start(): Promise<void> {
  const world: World = await createWorld({ canvas, seed: opt.seed, dust: opt.dust, engine: opt.engine });
  const pilot = await Pilot.load(world.scene, import.meta.env.BASE_URL);
  const beams = new Beams(world.scene, pilot.glowMap);
  const sound = q.get('sound') === '0' ? null : new CitySound(import.meta.env.BASE_URL);
  const errors: string[] = [];
  ((world.renderer.backend as Loose).device as GPUDevice | undefined)?.addEventListener('uncapturederror', (e) => {
    if (errors.length < 20) errors.push(String((e as GPUUncapturedErrorEvent).error?.message ?? e).slice(0, 400));
  });
  const { district } = world;
  const camera = new THREE.PerspectiveCamera(56, 16 / 9, 0.25, 14000);
  camera.up.set(0, 0, 1);

  const from = startOf(district);
  const state = startOnGround(from.x, from.y, from.yaw);
  const look = { yaw: from.yaw, pitch: from.pitch };
  const chase = newChase(opt.zoom);
  let view: ChaseView = stepChase(chase, state, look, 0, (a, b, r) => world.sweep(a, b, r));

  const size = () => {
    const w = canvas.clientWidth || innerWidth, h = canvas.clientHeight || innerHeight;
    world.resize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  };
  size();
  addEventListener('resize', size);

  // --- the blast's flash: a thin bright line from her chest to where it lands, for a moment
  const flash = new THREE.Mesh(new THREE.CylinderGeometry(1, 1, 1, 6, 1, true), new THREE.MeshBasicMaterial({ color: new THREE.Color(3.2, 2.4, 1.3), transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, fog: false }));
  // (drawn from the first frame at no strength, so the GPU builds what draws it at load and not on the first shot)
  (flash.material as THREE.MeshBasicMaterial).opacity = 0;
  flash.scale.setScalar(0.001);
  flash.frustumCulled = false;
  world.scene.add(flash);
  let flashFor = 0;
  const showFlash = (from: Vec3, to: Vec3) => {
    const a = new THREE.Vector3(...from), b = new THREE.Vector3(...to);
    const d = b.clone().sub(a);
    flash.position.copy(a).addScaledVector(d, 0.5);
    flash.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.clone().normalize());
    flash.scale.set(0.07, d.length(), 0.07);
    flashFor = BLAST.flash;
  };

  // --- what has happened, for the readout and the tools
  const tally = { takeoffs: 0, jumps: 0, rams: 0, ramPieces: 0, slams: 0, landings: 0, boosts: 0, waveGlass: 0, blasts: 0, bumps: 0, rubble: 0, cars: 0, cut: 0, buildingsDown: [] as string[], log: [] as string[] };
  const note = (text: string) => {
    tally.log.push(`${state.time.toFixed(2)} ${text}`);
    if (tally.log.length > 80) tally.log.shift();
  };
  world.on('buildingDown', (e) => {
    sound?.impact('concrete-failure', e.at);
    tally.buildingsDown.push(e.number);
    note(`building ${e.number} down`);
  });
  world.on('carExploded', (e) => {
    sound?.impact('fuel-blast', e.at);
    tally.cars++;
    note(`a car goes up${e.chain ? ' (set off by the one beside it)' : ''}`);
    // (felt from close by, seen from far off)
    shake(chase, Math.max(0, 0.75 * (1 - Math.hypot(e.at[0] - state.pos[0], e.at[1] - state.pos[1], e.at[2] - state.pos[2]) / 70)));
  });
  world.on('glassBroken', e => sound?.impact('window-shatter', e.at));
  world.on('storeyFailed', e => sound?.impact('concrete-failure', e.at, 0.7));
  let lastRam = -9;
  let lastRubble = -9;
  let hitstopFor = 0;
  const happened = (events: FlightEvent[]) => {
    for (const e of events) {
      if (e.type === 'takeoff') {
        tally.takeoffs++;
        note('thrusters lit');
      } else if (e.type === 'jump') {
        tally.jumps++;
        note(e.charge > 0 ? `leap: ${e.height.toFixed(0)} m, charged ${(e.charge * 100).toFixed(0)}%` : 'hop');
        shake(chase, 0.25 * e.charge);
      } else if (e.type === 'fall') note('off the edge');
      else if (e.type === 'ram') {
        // (one pass through a building is several tubes: count it once)
        if (state.time - lastRam > 0.4) {
          if (e.pieces > 0) sound?.impact('concrete-failure', state.pos, 0.42);
          tally.rams++;
          note(`ram at ${e.speed.toFixed(0)} m/s into ${e.building >= 0 ? 'building ' + district.buildings[e.building].number : 'a street thing'}`);
        }
        lastRam = state.time;
        tally.ramPieces += e.pieces;
        const resist = e.resistance ?? 0;
        shake(chase, 0.3 + Math.min(0.32, e.pieces * 0.03) + resist * 0.38);
        if (e.hitstop && e.hitstop > 0) {
          hitstopFor = Math.max(hitstopFor, Math.min(0.06, e.hitstop));
        }
      } else if (e.type === 'slam') {
        sound?.impact('concrete-failure', e.at);
        tally.slams++;
        note(`slam at ${e.speed.toFixed(0)} m/s, shock radius ${e.radius.toFixed(1)} m`);
        shake(chase, 1);
        slamView(chase);
      } else if (e.type === 'land') {
        tally.landings++;
        note(`landed at ${e.speed.toFixed(1)} m/s`);
        shake(chase, Math.min(0.3, e.speed / 60));
      } else if (e.type === 'boost') {
        if (e.phase === 'dash') {
          tally.boosts++;
          shake(chase, 0.3);
        }
        note(`boost ${e.phase}`);
      } else if (e.type === 'wave') tally.waveGlass += e.glass;
      else if (e.type === 'bump') {
        if (e.speed >= 15) note(`bump: ${e.speed.toFixed(0)} m/s into something she did not go through`);
        tally.bumps++;
        shake(chase, Math.min(0.35, e.speed / 70));
      } else if (e.type === 'rubble') {
        // (a pass through a cloud of it is many knocks: one line in the log)
        if (state.time - lastRubble > 0.4) note(`rubble: ${e.pieces} pieces knocked aside, ${e.speed.toFixed(0)} m/s off her`);
        lastRubble = state.time;
        tally.rubble += e.pieces;
        shake(chase, Math.min(0.5, 0.1 + e.speed / 30));
      }
    }
  };

  // --- keys and the mouse
  const held = new Set<string>();
  const locked = () => document.pointerLockElement === canvas;
  const looking = () => !opt.lock || locked();
  let wantFire = false;
  let fireIn = 0;
  /** The beams: the right button is down, scripted override, seconds until their next cut, and where they end now (null: off). */
  let beamButton = false;
  let beamForced = false;
  let cutIn = 0;
  let eyeRays: [EyeRay, EyeRay] | null = null;
  let lastPose: Vec3 = [...state.pos];
  let washIn = 0;
  /** Why the browser would not lock the pointer, each time it would not (for the tools). */
  const lockRefused: string[] = [];
  const reset = () => {
    sound?.reset();
    eyeRays = null;
    cutIn = 0;
    world.reset();
    Object.assign(tally, { jumps: 0, rams: 0, ramPieces: 0, slams: 0, boosts: 0, waveGlass: 0, blasts: 0, bumps: 0, rubble: 0, cars: 0, cut: 0, buildingsDown: [] });
    note('district reset');
  };
  addEventListener('keydown', (e) => {
    const code = codeOf(e);
    // (the browser keeps Ctrl+W, Ctrl+T and Ctrl+N for itself; the rest of what the game uses is the game's)
    // (and Alt, held to walk, would otherwise open the browser's menu, alone or with a letter)
    if (GAME_KEYS.has(code) || e.altKey) e.preventDefault();
    if (e.repeat) return;
    if (GAME_KEYS.has(code) && e.isTrusted) sound?.unlock();
    held.add(code);
    if (KEYS.reset.includes(code)) reset();
    else if (KEYS.hide.includes(code)) document.body.classList.toggle('bare');
  });
  addEventListener('keyup', (e) => {
    const code = codeOf(e);
    if (GAME_KEYS.has(code)) e.preventDefault();
    held.delete(code);
  });
  addEventListener('blur', () => { held.clear(); beamButton = false; sound?.pause(); });
  document.addEventListener('visibilitychange', () => { if (document.hidden) sound?.pause(); });
  addEventListener('pagehide', () => sound?.pause());
  const mine = (e: MouseEvent) => !opt.marked || (e.altKey && e.metaKey);
  let lastMarked: { x: number; y: number } | null = null;
  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  addEventListener('mouseup', (e) => {
    if (e.button === 2) beamButton = false;
  });
  canvas.addEventListener('mousedown', (e) => {
    if (e.isTrusted && mine(e)) sound?.unlock();
    if (e.button === 2 && mine(e) && looking()) beamButton = true;
    if (e.button !== 0 || !mine(e)) return;
    if (opt.lock && !locked()) {
      // (raw mouse movement where the browser has it, plain pointer lock where it has not; a window
      // without the keyboard focus is refused both, and the next click asks again)
      const refused = (e: unknown) => {
        lockRefused.push(String((e as Error)?.name ?? e) + ': ' + String((e as Error)?.message ?? ''));
      };
      const plain = (e: unknown) => {
        refused(e);
        return Promise.resolve(canvas.requestPointerLock()).catch(refused);
      };
      try {
        Promise.resolve(canvas.requestPointerLock({ unadjustedMovement: true })).catch(plain);
      } catch (e) {
        plain(e);
      }
      return;
    }
    wantFire = true;
  });
  document.addEventListener('mousemove', (e) => {
    if (!looking() || !mine(e)) return;
    if (opt.marked) {
      // (the browser's own movement is from the last mouse event of any kind: measure from the last marked one)
      if (lastMarked) turnLook(look, e.clientX - lastMarked.x, e.clientY - lastMarked.y, opt.sens);
      lastMarked = { x: e.clientX, y: e.clientY };
      return;
    }
    turnLook(look, e.movementX, e.movementY, opt.sens);
  });
  document.addEventListener('pointerlockchange', () => {
    if (!locked()) {
      held.clear();
      beamButton = false;
    }
    el('hint').style.display = locked() ? 'none' : '';
  });
  // (Ctrl+W would close the tab mid-flight: ask first, while she is being flown)
  addEventListener('beforeunload', (e) => {
    if (locked()) e.preventDefault();
  });

  const fire = () => {
    const f = lookDirection(look.yaw, look.pitch);
    const target = blastPoint(world, view.eye, f, state.pos);
    const from = pilot.chest();
    if (target) {
      const r = world.blast(target.at, BLAST.radius, BLAST.power);
      sound?.impact('fuel-blast', target.hit.point, 0.9);
      showFlash(from, target.hit.point);
      note(`blast at ${target.at.map((v) => v.toFixed(0)).join(',')}: ${r.pieces} pieces, ${r.glass} panes`);
      shake(chase, 0.18 + 0.4 * Math.max(0, 1 - target.hit.distance / 60));
    } else {
      showFlash(from, [view.eye[0] + f[0] * 600, view.eye[1] + f[1] * 600, view.eye[2] + f[2] * 600]);
      sound?.impact('fuel-blast', from, 0.34);
    }
    tally.blasts++;
    fireIn = BLAST.every;
  };

  /** One step of the pilot and the camera. */
  const step = (dt: number) => {
    happened(stepFlight(state, inputFrom(held, look), dt, world));
    world.setPlayerProxy?.(state.pos, state.vel, FLIGHT.radius, true);
    fireIn -= dt;
    if (wantFire && fireIn <= 0) fire();
    wantFire = false;
    // the beams, while they are held: they end on what the crosshair is on, and cut it a dozen times a second
    cutIn -= dt;
    eyeRays = null;
    if (beamForced || beamButton || KEYS.laser.some((k) => held.has(k))) {
      const eyes = pilot.eyes();
      // Animation is sampled once per drawn frame. Advance its origin for intervening physics steps.
      for (const eye of eyes) for (let a = 0; a < 3; a++) eye[a] += state.pos[a] - lastPose[a];
      eyeRays = traceEyeRays(world, view.eye, look.yaw, look.pitch, state.pos, eyes, state.mode === 'flying');
      if (cutIn <= 0) {
        let first: Vec3 | null = null;
        for (const ray of eyeRays) {
          if (!ray.hit) continue;
          const at = ray.end;
          if (first && Math.hypot(at[0] - first[0], at[1] - first[1], at[2] - first[2]) < LASER.radius) continue;
          const r = world.beam(at, ray.direction, ray.hit.kind === 'ground' ? 0.1 : LASER.depth, LASER.radius);
          tally.cut += r.pieces;
          first = at;
        }
        cutIn = LASER.every;
      }
    }
    // the jets near the ground raise its dust, where they point
    washIn -= dt;
    const height = state.pos[2] - FLIGHT.radius;
    if (washIn <= 0 && state.mode === 'flying' && height < WASH.under) {
      const speed = length(state.vel);
      // (hovering they point down; at speed they point back along the way she came)
      const back = Math.min(1, speed / (2 * FLIGHT.hoverSpeed)) * height;
      world.wash(speed > 1 ? [state.pos[0] - (state.vel[0] / speed) * back, state.pos[1] - (state.vel[1] / speed) * back, 0] : [state.pos[0], state.pos[1], 0], 1 - height / WASH.under);
      washIn = WASH.every;
    }
    slamLook(chase, look, dt);
    view = stepChase(chase, state, look, dt, (a, b, r) => world.sweep(a, b, r), state.boost.phase !== 'ready', state.mode === 'landed');
  };

  /** Pose her and the camera for drawing, `dt` seconds after the last time. */
  const present = (dt: number) => {
    const b = state.boost;
    const speed = length(state.vel);
    // (on foot the jets are dark, but for the sprint, which they push along; in a jump they are dark until Space lights them)
    const afoot = Math.hypot(state.vel[0], state.vel[1]);
    const thrust = state.mode === 'falling' ? 0 : state.mode === 'landed' ? 0.6 * Math.max(0, Math.min(1, (afoot - 2 * FOOT.runSpeed) / (FOOT.sprintSpeed - 2 * FOOT.runSpeed))) : b.phase === 'dash' ? 2 : b.phase === 'windup' ? 1.4 : 0.3 + 0.7 * Math.min(1, speed / FLIGHT.cruiseSpeed);
    sound?.listen(view.eye, view.yaw);
    sound?.update(eyeRays !== null, thrust);
    pilot.update(dt, state, look.yaw, thrust, eyeRays ? look.pitch : undefined);
    lastPose[0] = state.pos[0]; lastPose[1] = state.pos[1]; lastPose[2] = state.pos[2];
    pilot.setVisible(view.distance > 1.1 * Math.min(1, opt.zoom));
    beams.update(dt, pilot.eyes(), eyeRays, view.eye);
    flashFor -= dt;
    (flash.material as THREE.MeshBasicMaterial).opacity = Math.max(0, flashFor / BLAST.flash);
    const f = lookDirection(view.yaw, view.pitch);
    camera.position.set(...view.eye);
    camera.lookAt(view.eye[0] + f[0], view.eye[1] + f[1], view.eye[2] + f[2]);
    camera.rotateZ(view.roll);
    if (Math.abs(camera.fov - view.fov) > 0.01) {
      camera.fov = view.fov;
      camera.updateProjectionMatrix();
    }
  };

  // --- the readout: the damage total rolls up to what the world says
  let shown = 0;
  const readout = (dt: number) => {
    const s = world.stats();
    shown = s.damage < shown ? s.damage : shown + (s.damage - shown) * Math.min(1, dt * 7);
    if (s.damage - shown < 1) shown = s.damage;
    const speed = length(state.vel);
    el('damage').textContent = dollars(shown);
    el('speed').textContent = `${speed.toFixed(0).padStart(3)} m/s   ${(speed * 3.6).toFixed(0).padStart(4)} km/h   alt ${Math.max(0, state.pos[2] - FLIGHT.radius).toFixed(0)} m`;
    // the bar: the dash's charge; while Space is held on foot, the jump's
    const jumping = state.mode === 'landed' && state.jump.charge >= 0;
    const charge = jumping ? (state.jump.charge - JUMP.tap) / (JUMP.charge - JUMP.tap) : state.boost.phase === 'dash' ? 1 - state.boost.t / BOOST.seconds : state.boost.charge;
    (el('boost').firstElementChild as HTMLElement).style.transform = `scaleX(${Math.max(0, Math.min(1, charge)).toFixed(3)})`;
    el('boost').classList.toggle('ready', !jumping && state.boost.phase === 'ready' && state.boost.charge >= 1);
    el('boost').classList.toggle('jump', jumping);
    const afoot = Math.hypot(state.vel[0], state.vel[1]);
    const doing =
      state.mode === 'landed' ? (jumping ? 'JUMP: let go' : afoot > FOOT.runSpeed + 1 ? 'SPRINT' : afoot > FOOT.walkSpeed + 0.5 ? 'run' : afoot > 0.2 ? 'walk' : 'on foot')
      : state.mode === 'falling' ? (state.vel[2] > 0 ? 'jump   Space: thrusters' : 'falling   Space: thrusters')
      : state.boost.phase === 'dash' ? 'BOOST' : speed > FLIGHT.hoverSpeed + 0.5 ? 'cruise' : 'hover';
    el('note').textContent = `${doing}${tally.buildingsDown.length ? `   down: ${tally.buildingsDown.join(' ')}` : ''}`;
  };
  if (!opt.hud) document.body.classList.add('bare');

  // --- the loop
  const frames: number[] = [];
  const timing = { active: false, t0: 0, frames: [] as number[], work: [] as number[] };
  const quant = (xs: number[], p: number) => {
    if (!xs.length) return 0;
    const s = [...xs].sort((a, b) => a - b);
    return s[Math.min(s.length - 1, Math.floor(s.length * p))];
  };
  let last = performance.now();
  let drawn = 0;
  function frame(now: number): void {
    requestAnimationFrame(frame);
    const dtMs = now - last;
    last = now;
    // (the GPU builds every pipeline during the first few frames: thirty frames in, they are flowing)
    if (++drawn === 30) api.load.flowingMs = Math.round(performance.now());
    const t0 = performance.now();
    const dt = Math.max(0, Math.min(0.05, dtMs / 1000));
    let simDt = dt;
    if (hitstopFor > 0) {
      hitstopFor = Math.max(0, hitstopFor - dt);
      simDt = dt * 0.16;
    }
    world.update(simDt);
    // (the pilot in steps of a sixtieth of a second or less, so a slow frame cannot carry her through a wall untested)
    const n = Math.max(1, Math.ceil(simDt / DT - 1e-6));
    for (let k = 0; k < n; k++) step(simDt / n);
    present(simDt);
    world.render(camera);
    if (opt.hud) readout(dt);
    frames.push(dtMs);
    if (frames.length > 240) frames.shift();
    if (timing.active) {
      timing.frames.push(dtMs);
      timing.work.push(performance.now() - t0);
    }
  }

  /** Film: `steps` fixed steps of a sixtieth of a second and one drawn frame per call, no clock. */
  async function filmStep(steps = 1): Promise<number> {
    for (let k = 0; k < steps; k++) {
      await world.stepOnce();
      step(DT);
    }
    await new Promise((r) => requestAnimationFrame(r));
    present(steps * DT);
    world.render(camera);
    readout(steps * DT);
    await new Promise((r) => requestAnimationFrame(r));
    return state.time;
  }

  const r2 = (x: number) => +x.toFixed(2);
  const teleport = (pos: Vec3, vel: Vec3 = [0, 0, 0], yaw?: number, pitch?: number, mode?: Mode) => {
    state.pos = [pos[0], pos[1], pos[2]];
    state.vel = [vel[0], vel[1], vel[2]];
    if (yaw !== undefined) {
      look.yaw = yaw;
      state.facing = yaw;
    }
    if (pitch !== undefined) look.pitch = pitch;
    if (mode !== undefined) {
      state.mode = mode;
      state.landing = 'none';
      state.landedFor = 0;
    }
    state.ramFor = 0;
    state.brace = false;
    state.jump.charge = -1;
    state.boost.phase = 'ready';
    state.boost.charge = 1;
    hitstopFor = 0;
    world.setPlayerProxy?.(state.pos, state.vel, FLIGHT.radius, true);
    view = stepChase(chase, state, look, 0, (a, b, r) => world.sweep(a, b, r), false, state.mode === 'landed');
    present(0);
  };
  const stepOnce = async (): Promise<void> => {
    await world.stepOnce();
    step(DT);
    present(DT);
    world.render(camera);
    if (opt.hud) readout(DT);
  };
  const api = {
    ready: true,
    error: null as string | null,
    /** Milliseconds from the page being asked for: when the district and the pilot were ready, and when the thirtieth frame began. */
    load: { readyMs: Math.round(performance.now()), flowingMs: 0 },
    adapter: world.adapter,
    opt,
    world,
    look,
    /** Physics v2 live telemetry (null if running legacy engine). */
    v2Stats: () => world.v2Stats?.() ?? null,
    /** Scripted helpers for deterministic verification. */
    stepOnce,
    fireBlast: () => {
      fire();
    },
    setBeam: (on: boolean) => {
      beamForced = Boolean(on);
    },
    teleport,
    /** Where she is and what she is doing, for the tools. */
    state: () => ({
      time: r2(state.time), pos: state.pos.map(r2), vel: state.vel.map(r2), speed: r2(length(state.vel)), mode: state.mode, landing: state.landing, brace: state.brace, facing: r2(state.facing), jumpCharge: r2(state.jump.charge),
      beams: eyeRays?.map(ray => ({ end: ray.end.map(r2), hit: ray.hit?.kind ?? null })) ?? [],
      boost: { phase: state.boost.phase, charge: r2(state.boost.charge) }, look: { yaw: +look.yaw.toFixed(4), pitch: +look.pitch.toFixed(4) },
      camera: { eye: view.eye.map(r2), distance: r2(view.distance), fov: r2(view.fov) }, locked: locked(), lockRefused: lockRefused.slice(-4), held: [...held],
      stats: world.stats(), tally: { ...tally, log: tally.log.slice(-30) }, errors, fps: frames.length > 1 ? r2(1000 / (frames.reduce((a, b) => a + b, 0) / frames.length)) : 0,
    }),
    filmStep,
    /** Time the frames from now until `stopTiming` (free-running only). */
    startTiming: () => {
      Object.assign(timing, { active: true, t0: performance.now(), frames: [], work: [] });
    },
    stopTiming: () => {
      timing.active = false;
      const f = timing.frames.slice(1);
      const s = world.stats();
      return {
        seconds: r2((performance.now() - timing.t0) / 1000), frames: f.length,
        medianMs: r2(quant(f, 0.5)), p95Ms: r2(quant(f, 0.95)), p99Ms: r2(quant(f, 0.99)), worstMs: r2(Math.max(...f)), over20msShare: +(f.filter((x) => x > 20).length / Math.max(1, f.length)).toFixed(4),
        cpuWorkMedianMs: r2(quant(timing.work, 0.5)), cpuWorkP95Ms: r2(quant(timing.work, 0.95)), cpuWorkWorstMs: r2(Math.max(...timing.work)),
        // every frame over 25 ms: [seconds after the start, ms]
        hitches: timing.frames.map((ms, k) => [k, ms]).filter(([k, ms]) => k > 0 && ms > 25).map(([k, ms]) => [r2(timing.frames.slice(0, k + 1).reduce((a, b) => a + b, 0) / 1000), +ms.toFixed(1)]),
        pieces: s.pieces, peakLoose: s.peakLoose, looseCap: s.looseCap, looseAtEnd: s.loose, frozenAtEnd: s.frozen, goneAtEnd: s.gone, damage: s.damage, glassBroken: s.glassBroken, buildingsDown: s.buildingsDown,
        tally: { ...tally, log: tally.log.slice(-40) }, adapter: world.adapter, gpuErrors: errors,
      };
    },
  };
  (window as Loose).__fly = api;

  if (opt.film) {
    document.body.classList.add('film');
    present(0);
    world.render(camera);
    readout(0);
  } else requestAnimationFrame(frame);
}

start().catch((e) => {
  el('speed').textContent = `Could not start: ${e?.message ?? e}`;
  (window as { __fly?: unknown }).__fly = { error: String(e?.message ?? e) };
  console.error(e);
});
