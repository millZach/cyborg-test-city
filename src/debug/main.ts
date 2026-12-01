// The district harness: the world on its own, a free camera, keys that fire each damage call at
// whatever the camera looks at, a readout, and URL parameters that run a scripted sequence with
// no input (for films and timings: tools/).
//
// URL: ?seed=7 &scene=midblast|tube|shock|wave|worst &cam=name &eye=x,y,z&look=x,y,z &dust=0|1
//      &hud=0 &film=1 (fixed steps, driven by tools/film.mjs) &timing=1&seconds=12 (time the scene)
//      &cap=3000 &hulls=1 (broken pieces collide as hulls) &iterations=8
// Keys: W A S D move, Q E down and up, Shift faster, drag or arrow keys to look.
//       1 blast, 2 tube, 3 ground shock, 4 pressure wave, B big blast, R reset, F dust, C next camera, H hide the readout.

import * as THREE from 'three/webgpu';
import { type Building, createWorld, STOREY_HEIGHT as H, type Vec3, type World } from '../world/api.ts';

const q = new URLSearchParams(location.search);
const num = (k: string, d: number) => (q.has(k) && q.get(k) !== '' && Number.isFinite(Number(q.get(k))) ? Number(q.get(k)) : d);
const triple = (k: string): Vec3 | null => (q.has(k) ? (q.get(k)!.split(',').map(Number) as Vec3) : null);
const opt = {
  seed: num('seed', 7),
  scene: q.get('scene') ?? '',
  cam: q.get('cam') ?? '',
  dust: q.get('dust') !== '0',
  hud: q.get('hud') !== '0',
  film: q.get('film') === '1',
  timing: q.get('timing') === '1',
  seconds: num('seconds', 12),
  cap: num('cap', 0),
  hulls: q.get('hulls') === '1',
  iterations: num('iterations', 0),
};

const canvas = document.getElementById('view') as HTMLCanvasElement;
const hud = document.getElementById('hud') as HTMLPreElement;

interface Step {
  t: number;
  label: string;
  run: () => void;
}
interface Scene {
  eye: Vec3;
  look: Vec3;
  fov: number;
  steps: Step[];
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type Loose = any;

async function start(): Promise<void> {
  const world: World = await createWorld({ canvas, seed: opt.seed, dust: opt.dust, hulls: opt.hulls, looseCap: opt.cap || undefined, iterations: opt.iterations || undefined });
  const inner = world as Loose; // the harness reads timings the interface does not carry
  const errors: string[] = [];
  (inner.view.device as GPUDevice).addEventListener('uncapturederror', (e) => {
    if (errors.length < 20) errors.push(String((e as GPUUncapturedErrorEvent).error?.message ?? e).slice(0, 400));
  });
  const { district } = world;
  const camera = new THREE.PerspectiveCamera(50, 16 / 9, 0.5, 14000);
  camera.up.set(0, 0, 1);

  // --- the free camera: a position, a heading and a pitch
  const pose = { pos: new THREE.Vector3(-150, -170, 70), yaw: 0.85, pitch: -0.22 };
  const forward = () => new THREE.Vector3(Math.cos(pose.pitch) * Math.cos(pose.yaw), Math.cos(pose.pitch) * Math.sin(pose.yaw), Math.sin(pose.pitch));
  const place = (eye: Vec3, look: Vec3, fov = 50) => {
    pose.pos.set(...eye);
    const d = new THREE.Vector3(look[0] - eye[0], look[1] - eye[1], look[2] - eye[2]).normalize();
    pose.yaw = Math.atan2(d.y, d.x);
    pose.pitch = Math.asin(d.z);
    camera.fov = fov;
    camera.updateProjectionMatrix();
  };
  const aimCamera = () => {
    camera.position.copy(pose.pos);
    camera.lookAt(pose.pos.clone().add(forward()));
  };

  // --- buildings by height, and views of them
  const byHeight = [...district.buildings].sort((a, b) => b.storeys - a.storeys);
  const tallest = byHeight[0];
  const E = district.extent;
  // the core's east street (x = +29) whether the district has two streets each way or the 5x5 city's four
  const half = Math.min(...district.streets.xs.filter((x) => x > 0));
  const top = (b: Building) => b.storeys * H;
  /** A camera `back` metres from building `b` on a side with a clear line to its middle, the lit (west and south) sides first. */
  const viewOf = (b: Building, back: number, height: number, lookAt = 0.5): { eye: Vec3; look: Vec3; dir: [number, number] } => {
    const look: Vec3 = [b.x, b.y, top(b) * lookAt];
    const ways: [number, number][] = [[-1, -0.35], [-0.6, -0.8], [-0.2, -1], [-1, 0.5], [0.5, -1], [0.3, 1], [1, -0.3], [1, 0.6]];
    let best = { eye: [b.x - back, b.y - back * 0.4, height] as Vec3, look, dir: [-1, 0] as [number, number] };
    for (const [wx, wy] of ways) {
      const l = Math.hypot(wx, wy);
      const eye: Vec3 = [b.x + (wx / l) * back, b.y + (wy / l) * back, height];
      const hit = world.sweep(eye, look, 0.3);
      best = { eye, look, dir: [wx / l, wy / l] };
      if (hit && hit.building === b.id) break;
    }
    return best;
  };
  /** A point inside building `b` at storey `s`, `depth` metres in from the middle of the face towards (dx, dy). */
  const inside = (b: Building, s: number, dx: number, dy: number, depth: number): Vec3 => {
    const alongX = Math.abs(dx) >= Math.abs(dy);
    const hx = (b.hi[0] - b.lo[0]) / 2, hy = (b.hi[1] - b.lo[1]) / 2;
    return alongX ? [b.x + Math.sign(dx) * (hx - depth), b.y, s * H + 1.6] : [b.x, b.y + Math.sign(dy) * (hy - depth), s * H + 1.6];
  };

  let lastCall = 'none';
  const calls = {
    blast: (at: Vec3, radius = 8, power = 1) => {
      const r = world.blast(at, radius, power);
      lastCall = `blast r ${radius} at ${at.map((v) => v.toFixed(0)).join(',')}: ${r.pieces} pieces, ${r.glass} panes`;
      return r;
    },
    tube: (a: Vec3, b: Vec3, radius = 1.6, speed = 120) => {
      const r = world.tube(a, b, radius, speed);
      lastCall = `tube r ${radius} at ${speed} m/s: ${r.pieces} pieces, ${r.glass} panes`;
      return r;
    },
    groundShock: (at: Vec3, radius = 10, power = 1) => {
      const r = world.groundShock(at, radius, power);
      lastCall = `ground shock r ${radius} at ${at[0].toFixed(0)},${at[1].toFixed(0)}: ${r.pieces} pieces, ${r.glass} panes`;
      return r;
    },
    pressureWave: (a: Vec3, b: Vec3, radius = 30, speed = 400) => {
      const r = world.pressureWave(a, b, radius, speed);
      lastCall = `pressure wave r ${radius} at ${speed} m/s: ${r.glass} panes`;
      return r;
    },
  };

  // --- scripted scenes (each a camera and timed calls), all worked out from the district
  const scenes: Record<string, () => Scene> = {
    /** A blast at mid-height, just inside the face the camera sees, brings the tallest tower down. */
    midblast: () => {
      const b = tallest;
      const v = viewOf(b, 118, top(b) * 0.42, 0.46);
      const s = Math.round(b.storeys * 0.45);
      return { eye: v.eye, look: v.look, fov: 44, steps: [{ t: 1, label: 'blast', run: () => calls.blast(inside(b, s, v.dir[0], v.dir[1], 6), 11, 1.2) }] };
    },
    /** A body through one bay of a mid-rise, seen from behind it: a hole with daylight in it, and the building stands. */
    tube: () => {
      const b = district.buildings.filter((c) => c.bays[1] >= 3 && c.storeys >= 8).sort((a, c) => Math.abs(a.storeys - 11) - Math.abs(c.storeys - 11))[0] ?? byHeight[1];
      // through the outer bay on the side away from the core, between the column lines, at mid-storey
      const side = (b.core?.[1] ?? b.y) - b.y > 0.1 ? -1 : 1;
      const y = b.y + side * (b.bays[1] * 3 - 2.3);
      const z = Math.min(b.storeys - 2, 5) * H + 1.5;
      const a: Vec3 = [b.lo[0] - 3, y, z];
      const c: Vec3 = [b.hi[0] + 3, y, z];
      return { eye: [b.lo[0] - 27, y - side * 2.2, z + 1.4], look: [b.hi[0], y, z - 0.4], fov: 48, steps: [{ t: 1, label: 'tube', run: () => calls.tube(a, c, 1.7, 140) }] };
    },
    /** A ground shock in the middle of a crossroads, seen from above the street that leads to it. */
    shock: () => ({ eye: [-half + 4, -half - 74, 27], look: [-half, -half, 5], fov: 46, steps: [{ t: 1, label: 'ground shock', run: () => calls.groundShock([-half, -half, 0], 15, 1.2) }] }),
    /** A pressure wave the length of a street, seen from its far end: the glass goes in order. */
    wave: () => ({
      eye: [half + 1.5, -E - 22, 11], look: [half, 0, 16], fov: 52,
      steps: [{ t: 1, label: 'pressure wave', run: () => calls.pressureWave([half, -E - 10, 14], [half, E + 10, 14], 34, 380) }],
    }),
    /** The worst case for the budget: one tower down, then the 20-storey one by a mid-height blast while the first heap still lies there. */
    worst: () => {
      const first = byHeight[1];
      const blast = (b: Building, frac: number) => () => calls.blast([b.core?.[0] ?? b.x, b.core?.[1] ?? b.y, Math.round(b.storeys * frac) * H + 1.6], 12, 1.2);
      return {
        eye: [-E - 96, -E - 118, 96], look: [(tallest.x + first.x) / 2, (tallest.y + first.y) / 2, 24], fov: 40,
        steps: [{ t: 1, label: 'first tower', run: blast(first, 0.3) }, { t: 9, label: '20-storey tower, mid-height', run: blast(tallest, 0.5) }],
      };
    },
  };
  /** More than the game should ever ask for at once: the four tallest towers cut low in the same instant (to find the loose cap). */
  scenes.stress = () => ({
    eye: [-E - 96, -E - 118, 96], look: [0, 0, 24], fov: 44,
    steps: [{ t: 1, label: 'four towers at once', run: () => byHeight.slice(0, 4).forEach((b) => calls.blast([b.core?.[0] ?? b.x, b.core?.[1] ?? b.y, Math.round(b.storeys * 0.25) * H + 1.6], 12, 1.2)) }],
  });
  const presets: Record<string, () => { eye: Vec3; look: Vec3; fov?: number }> = {
    range: () => ({ eye: [-E - 150, -E - 190, 78], look: [0, 0, 22], fov: 34 }),
    corner: () => ({ eye: [-E - 30, -E - 44, 46], look: [0, 0, 18] }),
    street: () => ({ eye: [-half + 2, -E - 30, 4], look: [-half, 0, 14] }),
    over: () => ({ eye: [0, -8, 250], look: [0, 0, 0] }),
    tall: () => viewOf(tallest, 105, top(tallest) * 0.45),
  };
  const presetNames = Object.keys(presets);
  let presetIndex = 0;
  const usePreset = (name: string) => {
    const p = presets[name]?.();
    if (!p) return;
    presetIndex = presetNames.indexOf(name);
    place(p.eye, p.look, p.fov ?? 50);
  };
  usePreset('corner');
  const scene = scenes[opt.scene]?.() ?? null;
  if (scene) place(scene.eye, scene.look, scene.fov);
  if (opt.cam) usePreset(opt.cam);
  const eye = triple('eye'), look = triple('look');
  if (eye && look) place(eye, look, num('fov', 50));

  const size = () => {
    const w = canvas.clientWidth || innerWidth, h = canvas.clientHeight || innerHeight;
    world.resize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  };
  size();
  addEventListener('resize', size);

  // --- what the camera looks at, and each call fired at it
  const aim = () => {
    const from: Vec3 = [pose.pos.x, pose.pos.y, pose.pos.z];
    const d = forward();
    const to: Vec3 = [from[0] + d.x * 900, from[1] + d.y * 900, from[2] + d.z * 900];
    const hit = world.sweep(from, to, 0.05);
    return { from, dir: [d.x, d.y, d.z] as Vec3, hit, point: (hit?.point ?? to) as Vec3 };
  };
  const fire = (key: string): boolean => {
    const a = aim();
    const along = (p: Vec3, k: number): Vec3 => [p[0] + a.dir[0] * k, p[1] + a.dir[1] * k, p[2] + a.dir[2] * k];
    if (key === '1') calls.blast(along(a.point, a.hit?.kind === 'ground' ? 0 : 3), 8, 1);
    else if (key === 'b') calls.blast(along(a.point, a.hit?.kind === 'ground' ? 0 : 5), 12, 1.3);
    else if (key === '2') calls.tube(along(a.point, -4), along(a.point, 60), 1.6, 130);
    else if (key === '3') calls.groundShock([a.point[0], a.point[1], 0], 12, 1);
    else if (key === '4') calls.pressureWave(a.from, along(a.from, 420), 36, 400);
    else return false;
    return true;
  };

  // --- events, tallied for the readout and the tools
  const tally = { piecesDestroyed: 0, storeysFailed: 0, storeysCrushed: 0, buildingsDown: [] as string[], glassBroken: 0, log: [] as string[] };
  const note = (s: string) => {
    tally.log.push(`${world.stats().time.toFixed(2)} ${s}`);
    if (tally.log.length > 60) tally.log.shift();
  };
  world.on('pieceDestroyed', () => tally.piecesDestroyed++);
  world.on('glassBroken', () => tally.glassBroken++);
  world.on('storeyFailed', (e) => {
    if (e.cause === 'overload') tally.storeysFailed++;
    else tally.storeysCrushed++;
    note(`storey ${e.storey} of ${district.buildings[e.building].number} ${e.cause}`);
  });
  world.on('buildingDown', (e) => {
    tally.buildingsDown.push(e.number);
    note(`building ${e.number} down`);
  });
  const reset = () => {
    world.reset();
    Object.assign(tally, { piecesDestroyed: 0, storeysFailed: 0, storeysCrushed: 0, buildingsDown: [], glassBroken: 0, log: [] });
    lastCall = 'none';
    timing.active = false;
  };

  // --- the readout
  const frames: { t: number; dt: number }[] = [];
  const timing = { active: false, t0: 0, frames: [] as number[], work: [] as number[] };
  const quant = (xs: number[], p: number) => {
    if (!xs.length) return 0;
    const s = [...xs].sort((a, b) => a - b);
    return s[Math.min(s.length - 1, Math.floor(s.length * p))];
  };
  const dollars = (v: number) => '$' + Math.round(v).toLocaleString('en-US');
  let dustOn = opt.dust;
  function readout(now: number): void {
    while (frames.length && now - frames[0].t > 2000) frames.shift();
    const dts = frames.map((f) => f.dt);
    const fps = frames.length > 1 ? (1000 * (frames.length - 1)) / (frames[frames.length - 1].t - frames[0].t) : 0;
    const s = world.stats();
    const phys: number[] = inner.bodies.physicsMs.slice(-30);
    const lines = [
      `TEST DISTRICT seed ${opt.seed}   ${district.buildings.length} buildings   ${s.pieces.toLocaleString()} pieces (${s.bodies.toLocaleString()} bodies + ${s.panes.toLocaleString()} panes)   worth ${dollars(s.value)}`,
      opt.film ? `FILM: fixed step 1/60 s, timings not shown   t ${s.time.toFixed(2)} s` : `${fps.toFixed(0)} fps   frame median ${quant(dts, 0.5).toFixed(1)} ms   p95 ${quant(dts, 0.95).toFixed(1)} ms   (last 2 s)`,
      opt.film ? '' : `physics step: ${phys.length ? `GPU ${quant(phys, 0.5).toFixed(2)} ms` : 'GPU n/a'}   CPU ${inner.bodies.stepCpuMs.toFixed(2)} ms   ${s.loose ? 'stepping' : 'idle (nothing loose)'}${inner.bodies.bad ? '   SOLVER BLEW UP, stopped' : ''}`,
      `loose ${s.loose.toLocaleString()} / cap ${s.looseCap.toLocaleString()} (peak ${s.peakLoose.toLocaleString()})   frozen ${s.frozen.toLocaleString()}   on falling blocks ${s.carried.toLocaleString()} (${s.blocks})   to fragments ${s.gone.toLocaleString()}   standing ${s.fixed.toLocaleString()}`,
      `damage ${dollars(s.damage)}   glass ${s.glassBroken}/${s.panes}   storeys failed ${tally.storeysFailed} + crushed ${tally.storeysCrushed}   down: ${tally.buildingsDown.join(' ') || 'none'}`,
      `dust ${dustOn ? 'ON' : 'OFF'}   hulls ${inner.bodies.hulls ? 'on' : 'off'}   camera ${pose.pos.x.toFixed(0)},${pose.pos.y.toFixed(0)},${pose.pos.z.toFixed(0)}   last call: ${lastCall}`,
    ];
    hud.textContent = lines.filter(Boolean).join('\n');
  }

  // --- the scripted sequence, by world time
  let pending = scene ? [...scene.steps] : [];
  const script = () => {
    const t = world.stats().time;
    while (pending.length && t >= pending[0].t) {
      const step = pending.shift()!;
      if (opt.timing && !timing.active && !api.result) Object.assign(timing, { active: true, t0: performance.now(), frames: [], work: [] });
      step.run();
      note(step.label);
    }
  };

  // --- keys and the mouse
  const held = new Set<string>();
  const act = (key: string) => {
    const k = key.toLowerCase();
    if (fire(k)) return;
    if (k === 'r') reset();
    else if (k === 'f') world.setDust((dustOn = !dustOn));
    else if (k === 'h') document.body.classList.toggle('bare');
    else if (k === 'c') usePreset(presetNames[(presetIndex + 1) % presetNames.length]);
  };
  addEventListener('keydown', (e) => {
    if (e.repeat) return;
    held.add(e.key.toLowerCase());
    act(e.key);
  });
  addEventListener('keyup', (e) => held.delete(e.key.toLowerCase()));
  addEventListener('blur', () => held.clear());
  let dragging = false;
  canvas.addEventListener('pointerdown', (e) => {
    dragging = true;
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener('pointerup', () => (dragging = false));
  canvas.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    pose.yaw -= e.movementX * 0.004;
    pose.pitch = Math.max(-1.5, Math.min(1.5, pose.pitch - e.movementY * 0.004));
  });
  for (const b of document.querySelectorAll<HTMLButtonElement>('button[data-do]')) {
    b.addEventListener('click', () => {
      act(b.dataset.do!);
      b.blur();
    });
  }
  const fly = (dt: number) => {
    const speed = (held.has('shift') ? 90 : 28) * dt;
    const f = forward();
    const right = new THREE.Vector3(Math.sin(pose.yaw), -Math.cos(pose.yaw), 0);
    if (held.has('w')) pose.pos.addScaledVector(f, speed);
    if (held.has('s')) pose.pos.addScaledVector(f, -speed);
    if (held.has('d')) pose.pos.addScaledVector(right, speed);
    if (held.has('a')) pose.pos.addScaledVector(right, -speed);
    if (held.has('e')) pose.pos.z += speed;
    if (held.has('q')) pose.pos.z = Math.max(0.6, pose.pos.z - speed);
    const turn = 1.2 * dt;
    if (held.has('arrowleft')) pose.yaw += turn;
    if (held.has('arrowright')) pose.yaw -= turn;
    if (held.has('arrowup')) pose.pitch = Math.min(1.5, pose.pitch + turn);
    if (held.has('arrowdown')) pose.pitch = Math.max(-1.5, pose.pitch - turn);
  };

  // --- the loop
  let last = performance.now();
  let drawn = 0;
  function frame(now: number): void {
    requestAnimationFrame(frame);
    const dtMs = now - last;
    last = now;
    // (the GPU builds every pipeline during the first few frames and no frame is shown meanwhile: thirty frames in, they are flowing)
    if (++drawn === 30) api.load.flowingMs = Math.round(performance.now());
    frames.push({ t: now, dt: dtMs });
    const t0 = performance.now();
    fly(Math.min(0.1, dtMs / 1000));
    script();
    world.update(dtMs / 1000);
    aimCamera();
    world.render(camera);
    if (opt.hud && frames.length % 6 === 0) readout(now);
    if (timing.active) {
      timing.frames.push(dtMs);
      timing.work.push(performance.now() - t0);
      if (now - timing.t0 >= opt.seconds * 1000) finishTiming();
    }
  }

  function finishTiming(): void {
    timing.active = false;
    const f = timing.frames.slice(1);
    const phys: number[] = inner.bodies.physicsMs;
    const s = world.stats();
    const r3 = (x: number) => +x.toFixed(2);
    api.result = {
      scene: opt.scene, seed: opt.seed, seconds: opt.seconds, pieces: s.pieces, bodies: s.bodies, panes: s.panes, frames: f.length,
      medianMs: r3(quant(f, 0.5)), p95Ms: r3(quant(f, 0.95)), p99Ms: r3(quant(f, 0.99)), worstMs: r3(Math.max(...f)), over20msShare: +(f.filter((x) => x > 20).length / f.length).toFixed(4),
      cpuWorkMedianMs: r3(quant(timing.work, 0.5)), cpuWorkP95Ms: r3(quant(timing.work, 0.95)), cpuWorkWorstMs: r3(Math.max(...timing.work)),
      physicsGpuMedianMs: phys.length ? r3(quant(phys, 0.5)) : null, physicsGpuP95Ms: phys.length ? r3(quant(phys, 0.95)) : null, physicsGpuWorstMs: phys.length ? r3(Math.max(...phys)) : null,
      physicsSamples: phys.length, looseCap: s.looseCap, peakLoose: s.peakLoose, looseAtEnd: s.loose, frozenAtEnd: s.frozen, goneAtEnd: s.gone, carriedAtEnd: s.carried, standingAtEnd: s.fixed,
      damage: s.damage, glassBroken: s.glassBroken, tally: { ...tally, log: tally.log.slice(-40) }, hulls: inner.bodies.hulls, dust: dustOn, dustPuffsAtEnd: inner.effects.dust.live,
      // (bodies read back at absurd places: the solver was stopped. A run with this set is not a timing of anything.)
      solverStopped: inner.bodies.bad, solverSteps: inner.bodies.steps,
      contacts: inner.bodies.lastCounters ?? null, adapter: world.adapter, timestampQuery: inner.view.timestamps,
      // every frame over 25 ms: [seconds after the first call, ms]
      hitches: timing.frames.map((ms, k) => [k, ms]).filter(([k, ms]) => k > 0 && ms > 25).map(([k, ms]) => [r3(timing.frames.slice(0, k + 1).reduce((a, b) => a + b, 0) / 1000), +ms.toFixed(1)]),
      gpuErrors: errors,
    };
  }

  /** Film: `steps` fixed steps and one drawn frame per call, no clock. */
  async function filmStep(steps = 1): Promise<number> {
    for (let k = 0; k < steps; k++) {
      script();
      await world.stepOnce();
    }
    await new Promise((r) => requestAnimationFrame(r));
    aimCamera();
    world.render(camera);
    readout(performance.now());
    await new Promise((r) => requestAnimationFrame(r));
    return world.stats().time;
  }

  const api = {
    ready: true,
    error: null as string | null,
    /** Milliseconds from the page being asked for: when the district was ready, and when its thirtieth frame began. */
    load: { readyMs: Math.round(performance.now()), flowingMs: 0 },
    adapter: world.adapter,
    opt,
    result: null as Record<string, unknown> | null,
    world,
    district,
    calls,
    scenes: Object.keys(scenes),
    stats: () => ({ ...world.stats(), tally: { ...tally, log: tally.log.slice(-12) }, lastCall, errors, bad: inner.bodies.bad, hulls: inner.bodies.hulls, steps: inner.bodies.steps, stepCpuMs: +inner.bodies.stepCpuMs.toFixed(2), physMs: inner.bodies.physicsMs.slice(-5).map((x: number) => +x.toFixed(2)), counters: inner.bodies.lastCounters ?? null, dust: inner.effects.dust.live, camera: [pose.pos.x, pose.pos.y, pose.pos.z, pose.yaw, pose.pitch] }),
    aim,
    fire,
    reset,
    place,
    usePreset,
    filmStep,
    /** Restart the scripted scene from its first step (after a reset). */
    replay: () => {
      pending = scene ? scene.steps.map((s) => ({ ...s, t: s.t + world.stats().time })) : [];
    },
  };
  (window as Loose).__city = api;

  if (opt.film) {
    document.body.classList.add('film');
    aimCamera();
    world.render(camera);
    readout(performance.now());
  } else requestAnimationFrame(frame);
}

start().catch((e) => {
  hud.textContent = `Could not start: ${e?.message ?? e}`;
  (window as Loose).__city = { error: String(e?.message ?? e) };
  console.error(e);
});
