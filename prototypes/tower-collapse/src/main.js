// PROTOTYPE - throwaway. Test Article 07: a 20-storey tower, two cuts and a reset.
// URL: ?trigger=1|2 &auto=1 &dust=0|1 &cam=range|orbit &detail=0|1|2 &film=1 &timing=1 &seconds=12

import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { Effects } from './effects.js';
import { View } from './scene.js';
import { qrot, Sim, State } from './sim.js';
import { buildTower, Kind } from './tower.js';

const q = new URLSearchParams(location.search);
const num = (k, d) => (q.has(k) && q.get(k) !== '' && Number.isFinite(Number(q.get(k))) ? Number(q.get(k)) : d);
const opt = {
  trigger: num('trigger', 0),
  auto: q.get('auto') === '1',
  dust: q.get('dust') !== '0',
  cam: q.get('cam') === 'orbit' ? 'orbit' : 'range',
  detail: Math.max(0, Math.min(2, num('detail', 1))),
  film: q.get('film') === '1',
  timing: q.get('timing') === '1',
  seconds: num('seconds', 12),
  hud: q.get('hud') !== '0',
};
const tuning = {};
for (const k of ['iterations', 'margin', 'tie', 'facade', 'wave']) if (q.has(k)) tuning[k] = num(k, undefined);

const DT = 1 / 60;
/** Seconds the tower stands after the cut before the support rule is first asked. */
const BEAT = num('beat', 0.8);
const READ_EVERY = 3;
/** A pane breaks when the band above it and the band below it have parted this far (m). */
const GLASS_GIVES = 0.16;
/** Seconds the leaning block holds on its toe before it comes apart. */
const HOLD = 0.4;
const TRIGGERS = { 0: 'none', 1: 'cut every ground-floor column', 2: 'cut the ground-floor columns along the east side' };

const canvas = document.getElementById('view');
const hud = document.getElementById('hud');
const fail = (e) => {
  hud.textContent = `Could not start: ${e?.message ?? e}`;
  window.__tower = { error: String(e?.message ?? e) };
  console.error(e);
};

async function start() {
  const view = new View(canvas);
  const device = await view.init();
  const errors = [];
  device.addEventListener('uncapturederror', (e) => {
    if (errors.length < 20) errors.push(String(e.error?.message ?? e).slice(0, 400));
  });
  const tower = buildTower(opt.detail);
  // the renderer makes the body buffer, the solver owns it, and the pieces are drawn straight from it
  const buffer = view.makeBodies(tower.pieces.length + 2); // the ground, the pieces, and the one body the leaning block rides as
  const sim = new Sim(device, buffer, tower, tuning, (bodies, parent, offsets) => view.setLinks(bodies, parent, offsets));
  view.attachPieces(tower, sim.body);
  view.attachGlass(tower, sim.body);
  // One solver step now, with nothing loose: the GPU builds the solver's kernels on first use, and
  // that belongs at load, not in the frame of the first cut (it cost 50 to 67 ms there).
  sim.solver.step();
  await sim.solver.readCounters();
  const effects = new Effects(view.scene, view.time, tower);
  effects.dustOn = opt.dust;

  const controls = new OrbitControls(view.free, canvas);
  controls.target.set(0, 0, 26);
  controls.enableDamping = true;
  controls.maxPolarAngle = Math.PI * 0.495;
  // ?eye=x,y,z&look=x,y,z puts the free camera somewhere (for stills)
  const triple = (k) => (q.has(k) ? q.get(k).split(',').map(Number) : null);
  if (triple('eye') && triple('look')) {
    view.free.position.set(...triple('eye'));
    controls.target.set(...triple('look'));
    opt.cam = 'orbit';
  }
  controls.update();
  view.camera = opt.cam === 'orbit' ? view.free : view.range;
  const size = () => view.resize(canvas.clientWidth || innerWidth, canvas.clientHeight || innerHeight);
  size();
  addEventListener('resize', size);

  const panes = tower.panes;
  const paneAlive = new Uint8Array(panes.length).fill(1);
  let lastTrigger = 0;
  let cutAt = -1;
  /** standing | beat | failing (supports going, a wave at a time) | tipping (on its hinge) | falling | held */
  let phase = 'standing';
  let nextWave = 0;
  let struckAt = -1;
  let glassBroken = 0;

  const paneCentre = (p) => {
    const A = p.above;
    const home = tower.pieces[A].pos;
    const d = qrot(sim.rot.subarray(4 * A, 4 * A + 4), [p.pos[0] - home[0], p.pos[1] - home[1], p.pos[2] - home[2]]);
    return [sim.pos[3 * A] + d[0], sim.pos[3 * A + 1] + d[1], sim.pos[3 * A + 2] + d[2]];
  };
  const shatter = (i, push) => {
    if (!paneAlive[i]) return;
    paneAlive[i] = 0;
    glassBroken++;
    const p = panes[i];
    const A = p.above;
    view.setPane(i, false);
    effects.shatter(p, paneCentre(p), null, [sim.vel[3 * A], sim.vel[3 * A + 1], sim.vel[3 * A + 2]], push, sim.time);
  };

  /** Panes break when the band they hang from and the band they stand on part (or the ground, for the lowest). */
  function checkGlass() {
    for (let i = 0; i < panes.length; i++) {
      if (!paneAlive[i]) continue;
      const p = panes[i];
      const A = p.above;
      if (sim.state[A] === State.Fixed) continue;
      const ha = tower.pieces[A].pos;
      let dx, dy, dz;
      if (p.below < 0) {
        dx = sim.pos[3 * A] - ha[0]; dy = sim.pos[3 * A + 1] - ha[1]; dz = sim.pos[3 * A + 2] - ha[2];
      } else {
        const B = p.below;
        const hb = tower.pieces[B].pos;
        const r = qrot(sim.rot.subarray(4 * B, 4 * B + 4), [ha[0] - hb[0], ha[1] - hb[1], ha[2] - hb[2]]);
        dx = sim.pos[3 * A] - sim.pos[3 * B] - r[0]; dy = sim.pos[3 * A + 1] - sim.pos[3 * B + 1] - r[1]; dz = sim.pos[3 * A + 2] - sim.pos[3 * B + 2] - r[2];
      }
      if (dx * dx + dy * dy + dz * dz > GLASS_GIVES * GLASS_GIVES) shatter(i, 3);
    }
  }

  function trigger(n) {
    if (cutAt >= 0 || (n !== 1 && n !== 2)) return false;
    lastTrigger = n;
    cutAt = sim.time;
    const ground = tower.carriers[0];
    // 1: every column. 2: the two eastern lines of columns, 9 of the 18. (The outer line alone
    // leaves every remaining support under the margin, 1.66 against 1.7, and the tower stands.)
    const cut = ground.filter((c) => tower.pieces[c.pieces[0]].kind === Kind.Column && (n === 1 || c.x > 2.9));
    const ids = cut.flatMap((c) => c.pieces);
    sim.crush(ids, (i) => {
      const p = tower.pieces[i];
      const l = Math.hypot(p.pos[0], p.pos[1]) || 1;
      const out = 3 + Math.random() * 6;
      return [(p.pos[0] / l) * out + (Math.random() - 0.5) * 4, (p.pos[1] / l) * out + (Math.random() - 0.5) * 4, Math.random() * 2];
    });
    for (const c of cut) {
      const at = [c.x, c.y, 1.4];
      effects.blast(at);
      effects.chipsFrom(at, [0, 0, 1], 14, 11, sim.time, 0.45);
    }
    // the blast takes the glass near it at once
    panes.forEach((p, i) => {
      if (p.storey > 1) return;
      const near = cut.some((c) => Math.hypot(c.x - p.pos[0], c.y - p.pos[1]) < (p.storey === 0 ? 8 : 4.2));
      if (near) shatter(i, 7);
    });
    sim.releaseProps();
    phase = 'beat';
    return true;
  }

  function reset() {
    sim.reset();
    effects.clear();
    showDamage(true);
    paneAlive.fill(1);
    for (let i = 0; i < panes.length; i++) view.paneState.array[4 * i + 3] = 1;
    view.paneState.needsUpdate = true;
    cutAt = -1;
    struckAt = -1;
    phase = 'standing';
    lastTrigger = 0;
    glassBroken = 0;
    timing.active = false;
  }

  /** How broken each piece is drawn: by the share of its welds it has lost (all of them, if it was crushed). */
  const weldCount = sim.weldsOf.map((w) => Math.max(1, w.length));
  function showDamage(clear = false) {
    const a = view.damage.array;
    if (clear) a.fill(0);
    else {
      for (let i = 0; i < tower.pieces.length; i++) {
        const st = sim.state[i];
        if (st !== State.Loose && st !== State.Frozen) continue;
        let held = 0;
        for (const w of sim.weldsOf[i]) if (sim.weldSlot[w] >= 0) held++;
        const d = sim.crushed[i] ? 1 : Math.min(1, Math.max(0, 1.25 * (1 - held / weldCount[i]) - 0.2));
        if (d > a[sim.body[i]]) a[sim.body[i]] = d;
      }
    }
    view.damage.needsUpdate = true;
  }

  /** Dust, chips and glass for what the last readback showed. */
  function react(ev) {
    if (!ev) return;
    // the leaning block comes apart when its low edge reaches the ground (or it has hung on its hinge too long)
    if (sim.block.active && (phase === 'tipping' || phase === 'failing')) {
      const toe = sim.blockToe();
      if (struckAt < 0 && (toe.low < 0.85 || toe.lean > 0.5 || sim.time - sim.block.madeAt > 10)) {
        // its low edge has come down on the rubble of the storey it lost: a jolt, dust along that edge
        struckAt = sim.time;
        const b = sim.block;
        for (let k = 0; k < 14; k++) {
          const c = qrot(b.rot, [b.size[0] / 2, (Math.random() - 0.5) * b.size[1], -b.size[2] / 2]);
          effects.surge([b.pos[0] + c[0], b.pos[1] + c[1], 1], 1.2);
        }
      }
      if (struckAt >= 0 && sim.time - struckAt >= HOLD) fall();
    }
    checkGlass();
    showDamage();
    const now = sim.time;
    const pick = (list, most) => (list.length <= most ? list : list.filter(() => Math.random() < most / list.length));
    const axial = ev.breaks.filter((b) => b.axial);
    for (const b of pick(axial, 30)) effects.squib(b.at, b.vel);
    for (const b of pick(ev.breaks.filter((b) => !b.axial), 6)) effects.wisp(b.at, b.vel);
    for (const c of pick(ev.crushed, 40)) effects.chipsFrom(c.at, c.vel, 5, 5, now);
    for (const h of pick(ev.impacts, 26)) {
      const at = [sim.pos[3 * h.piece], sim.pos[3 * h.piece + 1], sim.pos[3 * h.piece + 2]];
      effects.surge(at, Math.min(1.5, 0.6 + h.lost / 14));
      if (Math.random() < 0.5) effects.chipsFrom(at, [0, 0, 1.5], 3, Math.min(9, h.lost * 0.6), now, 0.3);
    }
  }

  /** The supports that give way this wave: crushed, with dust and chips where each stood. */
  function wave() {
    const r = sim.supportWave();
    const ids = r.crush.flatMap((c) => c.pieces);
    sim.crush(ids, (i) => {
      const p = tower.pieces[i];
      const l = Math.hypot(p.pos[0], p.pos[1]) || 1;
      const out = 1 + Math.random() * 3;
      return [(p.pos[0] / l) * out + (Math.random() - 0.5) * 2, (p.pos[1] / l) * out + (Math.random() - 0.5) * 2, 0];
    });
    for (const c of r.crush) {
      const at = [c.x, c.y, 1.6];
      for (let k = 0; k < 3; k++) effects.squib(at, [0, 0, -1]);
      effects.chipsFrom(at, [0, 0, 0.5], 8, 6, sim.time, 0.4);
    }
    if (r.status === 'stable') phase = 'held';
    else if (r.status === 'gone') fall();
    else {
      if (!sim.block.active) sim.makeBlock();
      if (r.status === 'hinge') phase = 'tipping';
      else nextWave = sim.time + sim.tuning.wave;
    }
  }
  function fall() {
    sim.dissolve();
    phase = 'falling';
  }

  let stepCount = 0;
  /** One fixed step of everything. In a film the readback is waited for, so a film does not depend on how fast the machine is. */
  function tick() {
    if (phase === 'beat' && sim.time - cutAt >= BEAT) {
      phase = 'failing';
      nextWave = sim.time;
    }
    if (phase === 'failing' && sim.time >= nextWave) wave();
    const stepped = sim.step(view.timestamps && stepCount % 3 === 0);
    stepCount++;
    view.time.value = sim.time;
    if (cutAt >= 0 && stepped && stepCount % READ_EVERY === 0) return sim.read().then(react);
    return null;
  }

  // --- the readout
  const frames = [];
  const timing = { active: false, t0: 0, frames: [], work: [], physics: [], done: false };
  const quant = (xs, p) => {
    if (!xs.length) return 0;
    const s = [...xs].sort((a, b) => a - b);
    return s[Math.min(s.length - 1, Math.floor(s.length * p))];
  };
  function readout(now) {
    while (frames.length && now - frames[0].t > 2000) frames.shift();
    const dts = frames.map((f) => f.dt);
    const fps = frames.length > 1 ? (1000 * (frames.length - 1)) / (frames[frames.length - 1].t - frames[0].t) : 0;
    const phys = sim.physicsMs.slice(-30);
    const total = tower.pieces.length + panes.length;
    const lines = [
      `TEST ARTICLE 07   ${total.toLocaleString()} pieces (${tower.pieces.length.toLocaleString()} bodies + ${panes.length} panes)   detail ${opt.detail}`,
      opt.film
        ? `FILM: fixed step 1/60 s, timings not shown   t ${sim.time.toFixed(2)} s`
        : `${fps.toFixed(0)} fps   frame median ${quant(dts, 0.5).toFixed(1)} ms   p95 ${quant(dts, 0.95).toFixed(1)} ms   (last 2 s)`,
      opt.film ? '' : `physics step: ${phys.length ? `GPU ${quant(phys, 0.5).toFixed(2)} ms` : 'GPU n/a'}   CPU ${sim.stepCpuMs.toFixed(2)} ms   ${sim.counts.loose || sim.block.active ? 'stepping' : 'idle (nothing loose)'}${sim.bad ? '   SOLVER BLEW UP, stopped' : ''}`,
      `loose ${sim.counts.loose.toLocaleString()}   frozen ${sim.counts.frozen.toLocaleString()}   riding as one block ${sim.counts.carried.toLocaleString()}   crushed ${sim.counts.crushed}   welds broken ${sim.counts.brokenWelds.toLocaleString()}   glass broken ${glassBroken}/${panes.length}`,
      `dust ${effects.dustOn ? 'ON' : 'OFF'} (${effects.dust.live} puffs)   camera ${view.camera === view.range ? 'range (long lens)' : 'orbit'}   last trigger: ${lastTrigger ? `${lastTrigger} (${TRIGGERS[lastTrigger]})` : 'none'}   ${phase}`,
    ];
    hud.textContent = lines.filter(Boolean).join('\n');
  }

  let last = performance.now();
  let acc = 0;
  let autoAt = opt.auto && opt.trigger ? (opt.timing ? 3 : 1.5) : -1;
  function frame(now) {
    requestAnimationFrame(frame);
    const dtMs = now - last;
    last = now;
    frames.push({ t: now, dt: dtMs });
    const t0 = performance.now();
    acc += Math.min(0.1, dtMs / 1000);
    let steps = 0;
    while (acc >= DT - 1e-4 && steps < 2) {
      if (autoAt >= 0 && sim.time >= autoAt) {
        autoAt = -1;
        trigger(opt.trigger);
        if (opt.timing) Object.assign(timing, { active: true, t0: now, frames: [], work: [], physics: [], done: false });
      }
      tick();
      acc -= DT;
      steps++;
    }
    if (acc > DT) acc = 0;
    effects.update(steps * DT, view.camera);
    if (view.camera === view.free) controls.update();
    view.render();
    if (opt.hud && frames.length % 6 === 0) readout(now);
    if (timing.active) {
      timing.frames.push(dtMs);
      timing.work.push(performance.now() - t0);
      if (now - timing.t0 >= opt.seconds * 1000) finishTiming();
    }
  }

  function finishTiming() {
    timing.active = false;
    timing.done = true;
    const f = timing.frames.slice(1);
    const over = f.filter((x) => x > 20).length;
    const phys = sim.physicsMs;
    api.result = {
      trigger: lastTrigger,
      dust: effects.dustOn,
      detail: opt.detail,
      pieces: tower.pieces.length + panes.length,
      bodies: tower.pieces.length,
      seconds: opt.seconds,
      frames: f.length,
      medianMs: +quant(f, 0.5).toFixed(2),
      p95Ms: +quant(f, 0.95).toFixed(2),
      worstMs: +Math.max(...f).toFixed(2),
      over20msShare: +(over / f.length).toFixed(4),
      cpuWorkMedianMs: +quant(timing.work, 0.5).toFixed(2),
      cpuWorkP95Ms: +quant(timing.work, 0.95).toFixed(2),
      cpuWorkWorstMs: +Math.max(...timing.work).toFixed(2),
      physicsGpuMedianMs: phys.length ? +quant(phys, 0.5).toFixed(2) : null,
      physicsGpuP95Ms: phys.length ? +quant(phys, 0.95).toFixed(2) : null,
      physicsGpuWorstMs: phys.length ? +Math.max(...phys).toFixed(2) : null,
      physicsSamples: phys.length,
      peakLoose: sim.peakLoose,
      looseAtEnd: sim.counts.loose,
      frozenAtEnd: sim.counts.frozen,
      weldsBroken: sim.counts.brokenWelds,
      crushed: sim.counts.crushed,
      glassBroken,
      dustPuffsAtEnd: effects.dust.live,
      contacts: sim.lastCounters ?? null,
      adapter: view.adapter,
      timestampQuery: view.timestamps,
      // every frame over 25 ms: [seconds after the trigger, ms]
      hitches: timing.frames.map((ms, k) => [k, ms]).filter(([k, ms]) => k > 0 && ms > 25).map(([k, ms]) => [+(timing.frames.slice(0, k + 1).reduce((a, b) => a + b, 0) / 1000).toFixed(2), +ms.toFixed(1)]),
      gpuErrors: errors,
    };
  }

  /** Film: one fixed step and one drawn frame per call, no clock. */
  async function filmStep(steps = 1) {
    for (let k = 0; k < steps; k++) {
      api.stage = `tick ${k}`;
      const wait = tick();
      api.stage = `read ${k}`;
      if (wait) await wait;
      effects.update(DT, view.camera);
    }
    api.stage = 'frame 1';
    await new Promise((r) => requestAnimationFrame(r));
    api.stage = 'render';
    view.render();
    readout(performance.now());
    api.stage = 'frame 2';
    await new Promise((r) => requestAnimationFrame(r));
    api.stage = 'idle';
    return sim.time;
  }

  const api = {
    ready: true,
    adapter: view.adapter,
    timestampQuery: view.timestamps,
    opt,
    counts: () => ({ ...sim.counts, peakLoose: sim.peakLoose, glassBroken, time: +sim.time.toFixed(2), phase, bad: sim.bad, dust: effects.dust.live, errors, pieces: tower.pieces.length + panes.length, bodies: tower.pieces.length, welds: tower.welds.length, steps: sim.steps, counters: sim.lastCounters ?? null, caps: { pairs: sim.solver.pairCapacity, contacts: sim.solver.contactCapacity, manifolds: sim.solver.manifoldCapacity, colors: sim.solver.colorCap }, stepCpuMs: +sim.stepCpuMs.toFixed(2), physMs: sim.physicsMs.slice(-5).map((x) => +x.toFixed(2)) }),
    trigger,
    reset,
    filmStep,
    setDust: (on) => (effects.dustOn = on),
    setCamera: (name) => (view.camera = name === 'orbit' ? view.free : view.range),
    result: null,
    sim,
    view,
    tower,
  };
  window.__tower = api;

  addEventListener('keydown', (e) => {
    if (e.key === '1') trigger(1);
    else if (e.key === '2') trigger(2);
    else if (e.key === 'r' || e.key === 'R') reset();
    else if (e.key === 'd' || e.key === 'D') effects.dustOn = !effects.dustOn;
    else if (e.key === 'c' || e.key === 'C') view.camera = view.camera === view.range ? view.free : view.range;
    else if (e.key === 'h' || e.key === 'H') document.body.classList.toggle('bare');
  });
  for (const b of document.querySelectorAll('button[data-do]')) {
    b.addEventListener('click', () => {
      const d = b.dataset.do;
      if (d === '1' || d === '2') trigger(Number(d));
      else if (d === 'reset') reset();
      else if (d === 'dust') effects.dustOn = !effects.dustOn;
      else if (d === 'cam') view.camera = view.camera === view.range ? view.free : view.range;
      b.blur();
    });
  }

  if (opt.film) {
    document.body.classList.add('film');
    view.render();
    readout(performance.now());
  } else {
    requestAnimationFrame(frame);
  }
}

start().catch(fail);
