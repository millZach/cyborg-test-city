// The test flight, played into fly.html by real key presses, mouse movement and clicks along
// the fixed route in tools/fly-route.mjs.
//
//   node tools/fly.mjs film     a real Edge window, the game stepped a fixed sixtieth of a second at a time and every
//                               other step grabbed: captures/fly.mp4 (1280x720, 30 frames a second) and two contact
//                               sheets, fly.sheet.jpg (a frame a second) and fly.ram.sheet.jpg (the ram, a frame every 1/15 s)
//   node tools/fly.mjs time     the same route free-running in a real window, nothing captured: frame times into
//                               captures/fly-timings.json. `--headless` for no window, `--set name` to keep a run under a name.
//   node tools/fly.mjs plan     no browser and no GPU: where the route takes her through a stand-in for the district
//                               (what she hits, where she slams, what the blasts land on). For changing the route.
//   node tools/fly.mjs look --at 3,8.5,12     stills of the route at those seconds into captures/stills/fly-*.jpg (headless)
//
// One GPU job at a time on the machine: before it starts a browser this waits, checking every 30 s, while any other
// Edge started with --remote-debugging-port is running. Every process it starts is in captures/pids.log.
import { spawn, spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { args, CAPTURES, flag, launch, logPid, needGpu, needMemory, serve } from './browser.mjs';
import { BEATS, FPS, frames, ROUTE, SECONDS, SENSITIVITY, STEPS } from './fly-route.mjs';

const mode = args[0];
/** The page as the tools open it: no pointer lock (a window without the keyboard focus is refused it), the mouse three times as quick. */
const PLAYED = `lock=0&sens=${SENSITIVITY}`;
/** `--route file.json`: another list of actions in place of the filmed route (for trying things). */
const route = flag('route', '') ? JSON.parse(readFileSync(flag('route'), 'utf8')) : ROUTE;

/** The frames of the route, having checked that the mouse stays inside a window `width` by `height` from its middle. */
function routeFrames(seconds, width, height) {
  const list = frames(route, seconds, SENSITIVITY);
  let x = width / 2, y = height / 2;
  for (const [k, f] of list.entries()) {
    x += f.mouse[0];
    y += f.mouse[1];
    if (x < 4 || x > width - 4 || y < 4 || y > height - 4) throw new Error(`the route takes the mouse out of the window at ${(k / FPS).toFixed(2)} s (to ${x}, ${y} of ${width} x ${height}): without pointer lock it cannot turn that far one way`);
  }
  return list;
}

/** Other browsers under test on this machine: Edge processes started with a debugging port (the main process of each). */
function otherBrowsers() {
  const r = spawnSync('powershell', ['-NoProfile', '-Command', "Get-CimInstance Win32_Process -Filter \"Name='msedge.exe'\" | Where-Object { $_.CommandLine -match '--remote-debugging-port' -and $_.CommandLine -notmatch '--type=' } | ForEach-Object { $_.ProcessId }"]);
  return (r.stdout?.toString() ?? '').split(/\s+/).filter(Boolean).map(Number);
}

/** Wait for the GPU to be free of other test browsers (up to `minutes`). */
async function gpuTurn(minutes = 20) {
  const end = Date.now() + minutes * 60000;
  for (;;) {
    const others = otherBrowsers();
    if (!others.length) return;
    if (Date.now() > end) throw new Error(`another test browser is still running after ${minutes} minutes (pid ${others.join(', ')}): not starting`);
    console.log(`${new Date().toISOString()} waiting: another Edge with a debugging port is running (pid ${others.join(', ')}); checking again in 30 s`);
    await sleep(30000);
  }
}

// --- real input, as the DevTools protocol sends it: the same events a keyboard and a mouse make
const KEYS = { KeyW: ['w', 87], KeyA: ['a', 65], KeyS: ['s', 83], KeyD: ['d', 68], KeyC: ['c', 67], KeyX: ['x', 88], KeyR: ['r', 82], KeyH: ['h', 72], Space: [' ', 32], ShiftLeft: ['Shift', 16], ControlLeft: ['Control', 17] };
function hands(page, width, height) {
  const mouse = { x: Math.round(width / 2), y: Math.round(height / 2), sent: [0, 0] };
  return {
    mouse,
    key: async (code, down) => {
      const [key, vk] = KEYS[code];
      await page.send('Input.dispatchKeyEvent', { type: down ? (key.length === 1 ? 'keyDown' : 'rawKeyDown') : 'keyUp', code, key, windowsVirtualKeyCode: vk, nativeVirtualKeyCode: vk, text: down && key.length === 1 ? key : undefined });
    },
    move: async (dx, dy) => {
      mouse.x += dx;
      mouse.y += dy;
      mouse.sent[0] += dx;
      mouse.sent[1] += dy;
      await page.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: mouse.x, y: mouse.y, button: 'none', buttons: 0 });
    },
    click: async () => {
      await page.send('Input.dispatchMouseEvent', { type: 'mousePressed', x: mouse.x, y: mouse.y, button: 'left', buttons: 1, clickCount: 1 });
      await page.send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: mouse.x, y: mouse.y, button: 'left', buttons: 0, clickCount: 1 });
    },
  };
}

/** What one frame of the route asks of the hands. */
async function play(hand, f) {
  for (const [code, down] of f.keys) await hand.key(code, down);
  if (f.mouse[0] || f.mouse[1]) await hand.move(f.mouse[0], f.mouse[1]);
  if (f.click) await hand.click();
}

/** Open fly.html and wait for the district and the pilot. */
async function open(page, url) {
  await page.goto(url);
  await page.until('window.__fly && (window.__fly.ready || window.__fly.error)', 150);
  const err = await page.evaluate('window.__fly.error ?? null');
  if (err) throw new Error(err);
  return page.evaluate('window.__fly.adapter');
}

/** Did the page turn by what the mouse was moved, and nothing else? (Somebody else's hand on the real mouse would show here.) */
async function lookCheck(page, hand, before) {
  const after = await page.evaluate('window.__fly.state().look');
  const yaw = before.yaw - hand.mouse.sent[0] * SENSITIVITY;
  const off = Math.abs(after.yaw - yaw);
  return { ok: off < 0.01, text: `look yaw ${after.yaw.toFixed(3)} against ${yaw.toFixed(3)} from the ${hand.mouse.sent[0]} px sent (${off < 0.01 ? 'as sent' : 'NOT what was sent: something else moved the mouse, or movement was lost'})` };
}

const summary = (s) => `at ${s.pos.map((v) => v.toFixed(0)).join(',')}  ${s.speed.toFixed(0)} m/s  ${s.mode}  damage $${Math.round(s.stats.damage).toLocaleString('en-US')}  glass ${s.stats.glassBroken}  loose ${s.stats.loose}  down ${s.stats.buildingsDown}  rams ${s.tally.rams} slams ${s.tally.slams} boosts ${s.tally.boosts} blasts ${s.tally.blasts}`;

/** A contact sheet of `clip`: `count` frames, `across` to a row, from frame `first`, every `every` frames. */
function sheetOf(clip, sheet, first, every, count, across = 4) {
  const last = first + every * (count - 1);
  const r = spawnSync('ffmpeg', ['-y', '-loglevel', 'error', '-i', clip, '-vf', `select='between(n\\,${first}\\,${last})*not(mod(n-${first}\\,${every}))',scale=640:360,tile=${across}x${Math.ceil(count / across)}`, '-frames:v', '1', '-q:v', '3', sheet]);
  if (r.status !== 0) console.log('contact sheet failed:', r.stderr?.toString().slice(0, 300));
}

// ---------------------------------------------------------------------------------------------

async function plan() {
  const { StandIn } = await import('../tests/standin.ts');
  const { blastPoint, length, lookDirection, startOf, startOnGround, stepFlight } = await import('../src/flight/controller.ts');
  const { newChase, stepChase } = await import('../src/flight/chase.ts');
  const { inputFrom, turnLook } = await import('../src/flight/input.ts');
  const world = StandIn.ofDistrict(Number(flag('seed', 7)));
  const d = world.district;
  const from = startOf(d);
  const s = startOnGround(from.x, from.y);
  const look = { yaw: from.yaw, pitch: from.pitch };
  const chase = newChase();
  const held = new Set();
  const every = Number(flag('every', 0.5));
  const number = (b) => (b >= 0 ? `building ${d.buildings[b].number}` : 'the street');
  const where = () => `t ${s.time.toFixed(2).padStart(5)}  at ${s.pos.map((v) => v.toFixed(1).padStart(6)).join(' ')}  ${length(s.vel).toFixed(0).padStart(3)} m/s  ${s.mode.padEnd(7)} yaw ${((look.yaw * 180) / Math.PI).toFixed(0).padStart(5)} pitch ${((look.pitch * 180) / Math.PI).toFixed(0).padStart(4)}`;
  let view = stepChase(chase, s, look, 0, (a, b, r) => world.sweep(a, b, r));
  let closest = Infinity;
  routeFrames(Number(flag('seconds', SECONDS)), 1256, 671).forEach((f, k) => {
    for (const [code, down] of f.keys) (down ? held.add(code) : held.delete(code));
    turnLook(look, f.mouse[0], f.mouse[1], SENSITIVITY);
    for (let i = 0; i < STEPS; i++) {
      for (const e of stepFlight(s, inputFrom(held, look), 1 / 60, world)) {
        if (e.type === 'ram') console.log(`${where()}   RAM ${number(e.building)} at ${e.speed.toFixed(0)} m/s: ${e.pieces} pieces, ${e.glass} panes`);
        else if (e.type === 'slam') console.log(`${where()}   SLAM at ${e.speed.toFixed(0)} m/s, shock radius ${e.radius.toFixed(1)}`);
        else if (e.type === 'wave') continue;
        else console.log(`${where()}   ${e.type}${e.phase ? ' ' + e.phase : ''}${e.speed ? ' ' + e.speed.toFixed(0) + ' m/s' : ''}`);
      }
      if (f.click && i === 0) {
        const target = blastPoint(world, view.eye, lookDirection(look.yaw, look.pitch), s.pos);
        console.log(`${where()}   BLAST ${target ? `at ${target.at.map((v) => v.toFixed(0)).join(',')} in ${target.hit.kind === 'ground' ? 'the ground' : number(target.hit.building)}, ${target.hit.distance.toFixed(0)} m off` : 'into the sky'}`);
      }
      view = stepChase(chase, s, look, 1 / 60, (a, b, r) => world.sweep(a, b, r), s.boost.phase !== 'ready');
      closest = Math.min(closest, view.distance);
    }
    if ((k + 1) % Math.round(every * FPS) === 0) console.log(`${where()}   camera ${view.distance.toFixed(1)} m back, fov ${view.fov.toFixed(0)}`);
  });
  const waves = world.calls.pressureWave;
  console.log(`\nthe pressure wave: ${waves.length} stretches, ${waves.reduce((a, w) => a + w.glass, 0)} panes; tubes: ${world.calls.tube.length}, ${world.calls.tube.reduce((a, t) => a + t.pieces, 0)} pieces; ground shocks: ${world.calls.groundShock.map((g) => `at ${g.at.map((v) => v.toFixed(0)).join(',')} r ${g.radius.toFixed(1)}`).join('; ') || 'none'}`);
  console.log(`the camera's nearest to her: ${closest.toFixed(2)} m. (A stand-in: nothing falls down, and the blasts break nothing.)`);
}

async function film() {
  const seconds = Number(flag('seconds', SECONDS));
  const name = flag('name', 'fly');
  const clip = resolve(CAPTURES, `${name}.mp4`);
  needMemory();
  await gpuTurn();
  const server = await serve(Number(flag('port', 5350)));
  const page = await launch({ headless: args.includes('--headless'), width: 1280, height: 720 });
  let failed = false;
  try {
    // an exact 1280x720 picture whatever the window's size and the display's scaling
    await page.send('Emulation.setDeviceMetricsOverride', { width: 1280, height: 720, deviceScaleFactor: 1, mobile: false });
    const adapter = await open(page, `${server.url}fly.html?film=1&${PLAYED}&${flag('query', '')}`);
    needGpu(adapter);
    const hand = hands(page, 1280, 720);
    await hand.move(0, 0);
    console.log(`adapter ${adapter.vendor} ${adapter.architecture} (${adapter.webglRenderer})`);
    const before = await page.evaluate('window.__fly.state().look');
    hand.mouse.sent = [0, 0];
    // (the first frame builds every pipeline: several seconds, once)
    await page.evaluate('window.__fly.filmStep(0)', 180);
    const ffmpeg = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-c:v', 'mjpeg', '-framerate', String(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '19', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', clip], { stdio: ['pipe', 'inherit', 'inherit'] });
    logPid('ffmpeg', ffmpeg.pid, `encoding ${name}.mp4`);
    const done = new Promise((r) => ffmpeg.on('close', r));
    const list = routeFrames(seconds, 1280, 720);
    const t0 = Date.now();
    for (let f = 0; f < list.length; f++) {
      await play(hand, list[f]);
      await page.evaluate(`window.__fly.filmStep(${STEPS})`, 90);
      const jpeg = await page.shot(null, 90);
      if (!ffmpeg.stdin.write(jpeg)) await new Promise((r) => ffmpeg.stdin.once('drain', r));
      if (f % FPS === FPS - 1) console.log(`${String((f + 1) / FPS).padStart(2)} s  ${summary(await page.evaluate('window.__fly.state()'))}`);
    }
    ffmpeg.stdin.end();
    const code = await done;
    logPid('ffmpeg', ffmpeg.pid, `finished (exit ${code})`);
    const end = await page.evaluate('window.__fly.state()');
    const check = await lookCheck(page, hand, before);
    failed = !check.ok;
    console.log(`${list.length} frames in ${((Date.now() - t0) / 1000).toFixed(0)} s. ${check.text}`);
    console.log('log:\n  ' + end.tally.log.join('\n  '));
    if (end.errors.length) console.log('GPU errors:\n  ' + end.errors.join('\n  '));
    writeFileSync(resolve(CAPTURES, `${name}.film.json`), JSON.stringify({ when: new Date().toISOString(), seconds, fps: FPS, adapter, query: PLAYED, lookAsSent: check.ok, end: { ...end, held: undefined }, beats: BEATS }, null, 2));
    // a frame a second from half a second in; and the ram, a frame every fifteenth of a second from just before it
    sheetOf(clip, resolve(CAPTURES, `${name}.sheet.jpg`), FPS / 2, FPS, Math.floor(seconds));
    const ram = end.tally.log.map((l) => /^([\d.]+) ram /.exec(l)).find(Boolean);
    if (ram) sheetOf(clip, resolve(CAPTURES, `${name}.ram.sheet.jpg`), Math.max(0, Math.round((Number(ram[1]) - 0.5) * FPS)), 2, 16);
    console.log(`${existsSync(clip) ? (statSync(clip).size / 1e6).toFixed(1) + ' MB clip' : 'NO CLIP'} at ${clip}`);
  } catch (e) {
    failed = true;
    console.log('FAILED:', e.message);
  }
  const problems = page.problems();
  if (problems.length) console.log('page problems:\n' + problems.slice(0, 8).join('\n'));
  await page.close();
  await server.close();
  process.exit(failed ? 1 : 0);
}

async function time() {
  const headless = args.includes('--headless');
  const set = flag('set', headless ? 'headless' : 'windowed');
  const [width, height] = flag('size', '1280x720').split('x').map(Number);
  const file = resolve(CAPTURES, 'fly-timings.json');
  needMemory();
  await gpuTurn();
  const server = await serve(Number(flag('port', 5351)));
  const page = await launch({ headless, width, height });
  let failed = false;
  let result = null;
  try {
    const adapter = await open(page, `${server.url}fly.html?${PLAYED}&${flag('query', '')}`);
    needGpu(adapter);
    await page.evaluate(`(window.__hidden = document.visibilityState !== 'visible', document.addEventListener('visibilitychange', () => (window.__hidden = true)), 1)`);
    const load = await page.until('window.__fly.load.flowingMs && window.__fly.load', 120, 50);
    const viewport = await page.evaluate('[innerWidth, innerHeight, devicePixelRatio]');
    const hand = hands(page, viewport[0], viewport[1]);
    await hand.move(0, 0);
    console.log(`adapter ${adapter.vendor} ${adapter.architecture} (${adapter.webglRenderer}); viewport ${viewport.join(' x ')}; ready at ${(load.readyMs / 1000).toFixed(1)} s, frames flowing at ${(load.flowingMs / 1000).toFixed(1)} s`);
    await sleep(1500);
    const before = await page.evaluate('window.__fly.state().look');
    hand.mouse.sent = [0, 0];
    const list = routeFrames(Number(flag('seconds', SECONDS)), viewport[0], viewport[1]);
    await page.evaluate('window.__fly.startTiming()');
    const t0 = performance.now();
    for (let f = 0; f < list.length; f++) {
      const wait = t0 + (f * 1000) / FPS - performance.now();
      if (wait > 0) await sleep(wait);
      await play(hand, list[f]);
      if (f % (FPS * 2) === FPS * 2 - 1) console.log(`${String((f + 1) / FPS).padStart(2)} s  ${summary(await page.evaluate('window.__fly.state()'))}`);
    }
    await sleep(Math.max(0, t0 + (list.length * 1000) / FPS - performance.now()));
    result = await page.evaluate('window.__fly.stopTiming()');
    const check = await lookCheck(page, hand, before);
    Object.assign(result, { pageWentHidden: await page.evaluate('window.__hidden'), viewport, query: PLAYED, lookAsSent: check.ok, load });
    failed = !check.ok || result.pageWentHidden || result.gpuErrors.length > 0;
    console.log(`${result.frames} frames in ${result.seconds} s: median ${result.medianMs} ms, p95 ${result.p95Ms} ms, p99 ${result.p99Ms} ms, worst ${result.worstMs} ms, over 20 ms ${(100 * result.over20msShare).toFixed(1)}%; script median ${result.cpuWorkMedianMs} ms, worst ${result.cpuWorkWorstMs} ms; peak loose ${result.peakLoose} of ${result.looseCap}; damage $${Math.round(result.damage).toLocaleString('en-US')}; adapter ${adapter.vendor} ${adapter.architecture} (${adapter.webglRenderer})${result.pageWentHidden ? '  (PAGE WENT HIDDEN: not valid)' : ''}${result.gpuErrors.length ? '  GPU ERRORS ' + result.gpuErrors[0] : ''}`);
    console.log(check.text);
    console.log('log:\n  ' + result.tally.log.join('\n  '));
    if (result.hitches.length) console.log(`frames over 25 ms [s, ms]: ${JSON.stringify(result.hitches.slice(0, 30))}`);
  } catch (e) {
    failed = true;
    console.log('FAILED:', e.message);
  }
  const problems = page.problems();
  if (problems.length) console.log('page problems:\n' + problems.slice(0, 8).join('\n'));
  await page.close();
  await server.close();
  if (result) {
    const note = 'The filmed route (tools/fly-route.mjs) played free-running by real key and mouse input, nothing captured. Frame times are requestAnimationFrame intervals, so a frame cannot read faster than the display refresh. cpuWork* is the page\'s own work in a frame (script only).';
    const all = existsSync(file) ? JSON.parse(readFileSync(file, 'utf8')) : { note, sets: {} };
    all.sets[set] = { when: new Date().toISOString(), mode: headless ? 'headless' : 'windowed', size: [width, height], ...result };
    writeFileSync(file, JSON.stringify(all, null, 2));
    console.log(`wrote set "${set}" to ${file}`);
  }
  process.exit(failed ? 1 : 0);
}

async function look() {
  const at = flag('at', '1').split(',').map(Number).sort((a, b) => a - b);
  const name = flag('name', 'fly');
  const dir = resolve(CAPTURES, 'stills');
  mkdirSync(dir, { recursive: true });
  needMemory();
  await gpuTurn();
  const server = await serve(Number(flag('port', 5352)));
  const page = await launch({ headless: !args.includes('--windowed'), width: 1280, height: 720 });
  try {
    await page.send('Emulation.setDeviceMetricsOverride', { width: 1280, height: 720, deviceScaleFactor: 1, mobile: false });
    const adapter = await open(page, `${server.url}fly.html?film=1&${PLAYED}&${flag('query', '')}`);
    console.log('adapter', JSON.stringify(adapter));
    const hand = hands(page, 1280, 720);
    await hand.move(0, 0);
    await page.evaluate('window.__fly.filmStep(0)', 180);
    const list = routeFrames(at[at.length - 1] + 0.1, 1280, 720);
    let next = 0;
    for (let f = 0; f < list.length && next < at.length; f++) {
      await play(hand, list[f]);
      await page.evaluate(`window.__fly.filmStep(${STEPS})`, 90);
      if ((f + 1) / FPS >= at[next] - 1e-6) {
        const file = resolve(dir, `${name}-${String(at[next]).replace('.', '_')}.jpg`);
        await page.shot(file, 92);
        console.log(`${at[next]} s  ${summary(await page.evaluate('window.__fly.state()'))}  -> ${file}`);
        next++;
      }
    }
  } catch (e) {
    console.log('FAILED:', e.message);
  }
  const problems = page.problems();
  if (problems.length) console.log('page problems:\n' + problems.slice(0, 8).join('\n'));
  await page.close();
  await server.close();
  process.exit(0);
}

if (mode === 'plan') await plan();
else if (mode === 'film') await film();
else if (mode === 'time') await time();
else if (mode === 'look') await look();
else {
  console.log('usage: node tools/fly.mjs film | time | plan | look --at 3,8.5   (see the top of the file)');
  process.exit(2);
}
