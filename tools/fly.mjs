// The test flight, played into fly.html by real key presses, mouse movement and clicks along
// the fixed route in tools/fly-route.mjs.
//
//   node tools/fly.mjs film     a real Edge window, the game stepped a fixed sixtieth of a second at a time and every
//                               other step grabbed: captures/fly.mp4 (1280x720, 30 frames a second) and its contact
//                               sheets: fly.sheet.jpg (a frame a second) and one each of the boost, the turn in the
//                               crossroads, the slam, the beams, the ram and the pass through the falling tower (a frame every
//                               1/15 or 1/10 s). `node tools/fly.mjs sheets` makes the sheets again from the last film.
//   node tools/fly.mjs time     the same route free-running in a real window, nothing captured: frame times into
//                               captures/fly-timings.json. `--headless` for no window, `--set name` to keep a run under a name.
//   node tools/fly.mjs plan     no browser and no GPU: where the route takes her through a stand-in for the district
//                               (what she hits, where she slams, what the blasts land on). For changing the route.
//   node tools/fly.mjs look --at 3,8.5,12     stills of the route at those seconds into captures/stills/fly-*.jpg (headless)
//   node tools/fly.mjs alt      the walk key as a player has it: takes the keyboard focus for about six seconds and presses the
//                               real Alt key with W, A, S and D, pointer unlocked and locked, to check that it only walks her
//                               (Alt with a letter is a browser shortcut, and Alt alone opens the browser's menu)
//   node tools/fly.mjs lock     the page as a player has it: takes the keyboard focus and the real mouse pointer for about
//                               three seconds to check that a click locks the pointer and the locked mouse turns her view
//
// film, time and look play with ?lock=0 and the mouse three times as quick: a window without the keyboard focus is
// refused pointer lock, they do not take the focus, and without the lock the mouse has only the window's width to move in.
// One GPU job at a time on the machine: before it starts a browser this waits, checking every 30 s, while any other
// Edge started with --remote-debugging-port is running. Every process it starts is in captures/pids.log.
import { spawn, spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, renameSync, statSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { args, CAPTURES, flag, launch, logPid, needGpu, needMemory, serve } from './browser.mjs';
import { BEATS as FLY_BEATS, FOOT_BEATS, FOOT_ROUTE, FOOT_SECONDS, FPS, frames, ROUTE, SECONDS as FLY_SECONDS, SENSITIVITY, STEPS } from './fly-route.mjs';

const mode = args[0];
/**
 * The page as the tools open it: no pointer lock (a window without the keyboard focus is refused it), the mouse three
 * times as quick, and only mouse events marked as the tools mark theirs counted (a real mouse passing over the window
 * during a run once sent her 900 m into the sky before the route began).
 */
const PLAYED = `lock=0&sens=${SENSITIVITY}&hand=marked`;
/** The mark: Alt and Meta held, as the DevTools protocol numbers them. */
const MARK = 1 | 4;
/** `--route foot`: the route on foot in place of the flight. `--route file.json`: another list of actions (for trying things). */
const FOOT = flag('route', '') === 'foot';
const route = FOOT ? FOOT_ROUTE : flag('route', '') ? JSON.parse(readFileSync(flag('route'), 'utf8')) : ROUTE;
const BEATS = FOOT ? FOOT_BEATS : FLY_BEATS;
const SECONDS = FOOT ? FOOT_SECONDS : FLY_SECONDS;
/** What a run's files are called, and the set its timings are kept under. */
const NAME = flag('name', FOOT ? 'foot' : 'fly');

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
const KEYS = { KeyW: ['w', 87], KeyA: ['a', 65], KeyS: ['s', 83], KeyD: ['d', 68], KeyC: ['c', 67], KeyX: ['x', 88], KeyF: ['f', 70], AltLeft: ['Alt', 18], KeyR: ['r', 82], KeyH: ['h', 72], Space: [' ', 32], ShiftLeft: ['Shift', 16], ControlLeft: ['Control', 17] };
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
      await page.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: mouse.x, y: mouse.y, button: 'none', buttons: 0, modifiers: MARK });
    },
    click: async () => {
      await page.send('Input.dispatchMouseEvent', { type: 'mousePressed', x: mouse.x, y: mouse.y, button: 'left', buttons: 1, clickCount: 1, modifiers: MARK });
      await page.send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: mouse.x, y: mouse.y, button: 'left', buttons: 0, clickCount: 1, modifiers: MARK });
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

/** The line of sight before a run begins, which must be the one every run starts with (anything else: something has already moved it). */
async function lookAtStart(page) {
  const look = await page.evaluate('window.__fly.state().look');
  if (Math.abs(look.yaw + Math.PI / 2) > 1e-3 || Math.abs(look.pitch) > 1e-3) throw new Error(`her view had already been turned before the route began (yaw ${look.yaw}, pitch ${look.pitch}): not a run`);
  return look;
}

/** Did the page turn by what the mouse was moved, and nothing else? (Somebody else's hand on the real mouse would show here.) */
async function lookCheck(page, hand, before) {
  const after = await page.evaluate('window.__fly.state().look');
  const yaw = before.yaw - hand.mouse.sent[0] * SENSITIVITY;
  const off = Math.abs(after.yaw - yaw);
  return { ok: off < 0.01, text: `look yaw ${after.yaw.toFixed(3)} against ${yaw.toFixed(3)} from the ${hand.mouse.sent[0]} px sent (${off < 0.01 ? 'as sent' : 'NOT what was sent: something else moved the mouse, or movement was lost'})` };
}

const summary = (s) => `at ${s.pos.map((v) => v.toFixed(0)).join(',')}  ${s.speed.toFixed(0)} m/s  ${s.mode}  damage $${Math.round(s.stats.damage).toLocaleString('en-US')}  glass ${s.stats.glassBroken}  loose ${s.stats.loose}  blocks ${s.stats.blocks}  down ${s.stats.buildingsDown}  rams ${s.tally.rams} slams ${s.tally.slams} jumps ${s.tally.jumps} boosts ${s.tally.boosts} blasts ${s.tally.blasts} rubble ${s.tally.rubble} cars ${s.tally.cars} cut ${s.tally.cut}`;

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
  const { newChase, slamLook, slamView, stepChase } = await import('../src/flight/chase.ts');
  const { inputFrom, turnLook } = await import('../src/flight/input.ts');
  const world = StandIn.ofDistrict(Number(flag('seed', 7)));
  const d = world.district;
  const from = startOf(d);
  const s = startOnGround(from.x, from.y, from.yaw);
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
        else if (e.type === 'slam') slamView(chase), console.log(`${where()}   SLAM at ${e.speed.toFixed(0)} m/s, shock radius ${e.radius.toFixed(1)}`);
        else if (e.type === 'wave') continue;
        else if (e.type === 'jump') console.log(`${where()}   JUMP ${e.height.toFixed(1)} m (charged ${(e.charge * 100).toFixed(0)}%)`);
        else console.log(`${where()}   ${e.type}${e.phase ? ' ' + e.phase : ''}${e.speed ? ' ' + e.speed.toFixed(0) + ' m/s' : ''}`);
      }
      if (f.click && i === 0) {
        const target = blastPoint(world, view.eye, lookDirection(look.yaw, look.pitch), s.pos);
        console.log(`${where()}   BLAST ${target ? `at ${target.at.map((v) => v.toFixed(0)).join(',')} in ${target.hit.kind === 'ground' ? 'the ground' : number(target.hit.building)}, ${target.hit.distance.toFixed(0)} m off` : 'into the sky'}`);
      }
      slamLook(chase, look, 1 / 60);
      view = stepChase(chase, s, look, 1 / 60, (a, b, r) => world.sweep(a, b, r), s.boost.phase !== 'ready', s.mode === 'landed');
      closest = Math.min(closest, view.distance);
    }
    if ((k + 1) % Math.round(every * FPS) === 0) console.log(`${where()}   camera ${view.distance.toFixed(1)} m back, fov ${view.fov.toFixed(0)}`);
  });
  const waves = world.calls.pressureWave;
  console.log(`\nthe pressure wave: ${waves.length} stretches, ${waves.reduce((a, w) => a + w.glass, 0)} panes; tubes: ${world.calls.tube.length}, ${world.calls.tube.reduce((a, t) => a + t.pieces, 0)} pieces; ground shocks: ${world.calls.groundShock.map((g) => `at ${g.at.map((v) => v.toFixed(0)).join(',')} r ${g.radius.toFixed(1)}`).join('; ') || 'none'}`);
  console.log(`the camera's nearest to her: ${closest.toFixed(2)} m. (A stand-in: nothing falls down, and the blasts break nothing.)`);
}

/**
 * The contact sheets of a filmed run: a frame a second from half a second in, and a close look at
 * each thing the route is there to show, timed from the run's own log (or, where the log has no
 * line for it, from the route's beats).
 */
function sheets(clip, name, seconds, log) {
  sheetOf(clip, resolve(CAPTURES, `${name}.sheet.jpg`), FPS / 2, FPS, Math.floor(seconds));
  const logged = (pattern) => {
    const hit = log.map((l) => new RegExp(`^([\\d.]+) ${pattern}`).exec(l)).find(Boolean);
    return hit ? Number(hit[1]) : null;
  };
  const beat = (pattern) => BEATS.find((b) => pattern.test(b[1]))?.[0] ?? null;
  // [sheet, the second it starts at, frames of the clip between its pictures]
  const close = FOOT
    ? [...BEATS.filter((b) => b[2]).map((b) => [b[2], b[0], 3]), ['slam', logged('slam '), 3]]
    : [['boost', logged('boost dash'), 2], ['turn', beat(/turn round in/), 2], ['slam', logged('slam '), 3], ['beam', beat(/beams across/), 3], ['ram', logged('ram '), 2], ['rubble', beat(/back through/), 3]];
  for (const [what, at, every] of close) {
    if (at === null || at >= seconds) continue;
    sheetOf(clip, resolve(CAPTURES, `${name}.${what}.sheet.jpg`), Math.max(0, Math.round((at - (what === 'ram' ? 0.5 : 0.2)) * FPS)), every, 16);
  }
}

async function film() {
  const seconds = Number(flag('seconds', SECONDS));
  const name = NAME;
  const clip = resolve(CAPTURES, `${name}.mp4`);
  // (filmed under another name, and given its own only when the run was good: a bad run leaves the last good clip and sheets alone)
  const part = resolve(CAPTURES, `${name}.part.mp4`);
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
    const before = await lookAtStart(page);
    hand.mouse.sent = [0, 0];
    // (the first frame builds every pipeline: several seconds, once)
    await page.evaluate('window.__fly.filmStep(0)', 180);
    const ffmpeg = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-c:v', 'mjpeg', '-framerate', String(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '19', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', part], { stdio: ['pipe', 'inherit', 'inherit'] });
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
    console.log(`${list.length} frames in ${((Date.now() - t0) / 1000).toFixed(0)} s. ${check.text}`);
    console.log('log:\n  ' + end.tally.log.join('\n  '));
    if (end.errors.length) console.log('GPU errors:\n  ' + end.errors.join('\n  '));
    if (!check.ok || code !== 0) throw new Error(`not a good run: the clip is left at ${part}, and the last good clip and sheets are untouched`);
    renameSync(part, clip);
    writeFileSync(resolve(CAPTURES, `${name}.film.json`), JSON.stringify({ when: new Date().toISOString(), seconds, fps: FPS, adapter, query: PLAYED, lookAsSent: check.ok, end: { ...end, held: undefined }, beats: BEATS }, null, 2));
    sheets(clip, name, seconds, end.tally.log);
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
  const set = flag('set', (FOOT ? 'foot-' : '') + (headless ? 'headless' : 'windowed'));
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
    const before = await lookAtStart(page);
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
  if (result && failed) console.log('not a good run: nothing written');
  if (result && !failed) {
    const note = 'The filmed routes (tools/fly-route.mjs: the flight, and in the sets named foot- the route on foot) played free-running by real key and mouse input, nothing captured. Frame times are requestAnimationFrame intervals, so a frame cannot read faster than the display refresh. cpuWork* is the page\'s own work in a frame (script only).';
    const all = existsSync(file) ? JSON.parse(readFileSync(file, 'utf8')) : { note, sets: {} };
    all.sets[set] = { when: new Date().toISOString(), mode: headless ? 'headless' : 'windowed', size: [width, height], ...result };
    writeFileSync(file, JSON.stringify(all, null, 2));
    console.log(`wrote set "${set}" to ${file}`);
  }
  process.exit(failed ? 1 : 0);
}

async function look() {
  const at = flag('at', '1').split(',').map(Number).sort((a, b) => a - b);
  const name = NAME;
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
    console.log('log:\n  ' + (await page.evaluate('window.__fly.state()')).tally.log.join('\n  '));
  } catch (e) {
    console.log('FAILED:', e.message);
  }
  const problems = page.problems();
  if (problems.length) console.log('page problems:\n' + problems.slice(0, 8).join('\n'));
  await page.close();
  await server.close();
  process.exit(0);
}

/**
 * The page as a player has it, pointer lock and all. Pointer lock needs the window to have the
 * keyboard focus, so this takes it (and the real mouse pointer) for about three seconds: the
 * one check here that reaches outside its own window.
 */
async function lock() {
  needMemory();
  await gpuTurn();
  const server = await serve(Number(flag('port', 5353)));
  const page = await launch({ headless: false, width: 1280, height: 720 });
  let ok = true;
  const say = (pass, text) => {
    ok = ok && pass;
    console.log(`${pass ? 'ok  ' : 'FAIL'} ${text}`);
  };
  try {
    await open(page, `${server.url}fly.html`);
    await page.until('window.__fly.load.flowingMs', 120, 50);
    const viewport = await page.evaluate('[innerWidth, innerHeight]');
    const hand = hands(page, viewport[0], viewport[1]);
    await hand.move(0, 0);
    await page.evaluate(`(window.__moves = [], document.addEventListener('mousemove', (e) => window.__moves.push(e.movementX)), 1)`);
    const t0 = Date.now();
    const front = spawnSync('powershell', ['-NoProfile', '-Command', `(New-Object -ComObject WScript.Shell).AppActivate(${page.pid})`]).stdout?.toString().trim();
    // (the window to the front, then the page itself: a new window's focus is in its address bar)
    await page.send('Page.bringToFront');
    await sleep(300);
    say(front === 'True', `the window was brought to the front (AppActivate said ${front})`);
    await hand.click();
    await sleep(400);
    let s = await page.evaluate('window.__fly.state()');
    say(s.locked, `a click on the page takes the pointer (pointer lock ${s.locked ? 'on' : 'refused: ' + s.lockRefused.join(' | ')})`);
    say(s.tally.blasts === 0, 'that first click fires nothing');
    // further than the window is wide, one way: only a locked pointer can turn this far
    const before = s.look.yaw;
    for (let k = 0; k < 40; k++) await hand.move(50, 0);
    await sleep(200);
    s = await page.evaluate('window.__fly.state()');
    const seen = await page.evaluate('window.__moves.reduce((a, b) => a + b, 0)');
    say(Math.abs(before - s.look.yaw - 2000 * 0.0022) < 0.02, `2000 px of mouse to the right turned her view ${(((before - s.look.yaw) * 180) / Math.PI).toFixed(0)} degrees right (the page saw ${seen} px; ${((2000 * 0.0022 * 180) / Math.PI).toFixed(0)} degrees is what 2000 px should give)`);
    await hand.key('Space', true);
    await sleep(500);
    await hand.key('Space', false);
    await hand.click();
    await sleep(300);
    s = await page.evaluate('window.__fly.state()');
    say(s.mode === 'flying' && s.pos[2] > 3, `Space lifts her off (${s.mode}, ${s.pos[2].toFixed(1)} m up)`);
    say(s.tally.blasts === 1, `a click with the pointer locked fires a blast (${s.tally.blasts})`);
    console.log(`the focus was held for ${((Date.now() - t0) / 1000).toFixed(1)} s`);
  } catch (e) {
    ok = false;
    console.log('FAILED:', e.message);
  }
  const problems = page.problems();
  if (problems.length) console.log('page problems:\n' + problems.slice(0, 8).join('\n'));
  await page.close();
  await server.close();
  process.exit(ok ? 0 : 1);
}

/**
 * Real key presses, as the keyboard makes them (not through the DevTools protocol, which goes round the browser's own
 * shortcuts): Alt held with W, then D, A and S, let go, and W alone. Only if the window in front is the test page's.
 */
const REAL_KEYS = `
Add-Type -Namespace W -Name U -MemberDefinition '[DllImport("user32.dll")] public static extern void keybd_event(byte vk, byte scan, uint flags, System.UIntPtr extra); [DllImport("user32.dll")] public static extern System.IntPtr GetForegroundWindow(); [DllImport("user32.dll")] public static extern int GetWindowText(System.IntPtr w, System.Text.StringBuilder text, int most);'
$title = New-Object System.Text.StringBuilder 300; [void][W.U]::GetWindowText([W.U]::GetForegroundWindow(), $title, 300)
if ("$title" -notlike 'Test city: test flight*') { "not in front: $title"; exit 3 }
function Key($vk, $down) { [W.U]::keybd_event($vk, 0, $(if ($down) { 0 } else { 2 }), [System.UIntPtr]::Zero) }
"alt"; Key 0x12 $true; Start-Sleep -Milliseconds 150
Key 0x57 $true; Start-Sleep -Milliseconds 700; Key 0x57 $false
foreach ($k in 0x44, 0x41, 0x53) { Key $k $true; Start-Sleep -Milliseconds 220; Key $k $false }
Key 0x12 $false; "released"; Start-Sleep -Milliseconds 350
Key 0x57 $true; "w"; Start-Sleep -Milliseconds 700; Key 0x57 $false; "done"
`;

async function alt() {
  needMemory();
  await gpuTurn();
  const server = await serve(Number(flag('port', 5353)));
  let ok = true;
  const say = (pass, text) => {
    ok = ok && pass;
    console.log(`${pass ? 'ok  ' : 'FAIL'} ${text}`);
  };
  for (const locked of [false, true]) {
    console.log(locked ? '--- with the pointer locked' : '--- without pointer lock');
    const page = await launch({ headless: false, width: 1280, height: 720 });
    try {
      await open(page, `${server.url}fly.html${locked ? '' : '?lock=0'}`);
      await page.until('window.__fly.load.flowingMs', 120, 50);
      const viewport = await page.evaluate('[innerWidth, innerHeight]');
      const hand = hands(page, viewport[0], viewport[1]);
      await page.evaluate(`(window.__alt = { blurs: 0, keys: [] }, addEventListener('blur', () => window.__alt.blurs++), addEventListener('keydown', (e) => { if (!e.repeat) window.__alt.keys.push(e.code + (e.altKey ? '+alt' : '')); }, true), 1)`);
      const t0 = Date.now();
      spawnSync('powershell', ['-NoProfile', '-Command', `(New-Object -ComObject WScript.Shell).AppActivate(${page.pid})`]);
      await page.send('Page.bringToFront');
      await sleep(300);
      // (a click gives the page the keyboard: with the lock, it takes the pointer; without, it fires a blast down the street)
      await hand.move(0, 0);
      await hand.click();
      await sleep(400);
      if (locked) say((await page.evaluate('window.__fly.state()')).locked, 'the click took the pointer');
      const keys = spawn('powershell', ['-NoProfile', '-Command', REAL_KEYS]);
      let phase = 'before', out = '';
      keys.stdout.on('data', (d) => {
        out += d;
        phase = out.trim().split(/\s+/).pop();
      });
      const done = new Promise((r) => keys.on('close', r));
      const seen = { alt: 0, w: 0, lost: 0, unlocked: 0 };
      const watch = (async () => {
        while (phase !== 'done' && !phase.startsWith('not') && keys.exitCode === null) {
          const s = await page.evaluate('({ s: window.__fly.state(), focus: document.hasFocus() })');
          const along = Math.hypot(s.s.vel[0], s.s.vel[1]);
          if (phase === 'alt') seen.alt = Math.max(seen.alt, along);
          if (phase === 'w') seen.w = Math.max(seen.w, along);
          if (!s.focus) seen.lost++;
          if (locked && !s.s.locked) seen.unlocked++;
          await sleep(30);
        }
      })();
      const code = await done;
      await watch;
      console.log(`the focus was held for ${((Date.now() - t0) / 1000).toFixed(1)} s`);
      if (code === 3) throw new Error(`the test page was not the window in front (${out.trim()}): no key was pressed`);
      const end = await page.evaluate('({ alt: window.__alt, focus: document.hasFocus(), s: window.__fly.state(), url: location.href })');
      say(['KeyW+alt', 'KeyD+alt', 'KeyA+alt', 'KeyS+alt'].every((k) => end.alt.keys.includes(k)), `the page saw W, D, A and S with Alt held (${end.alt.keys.join(' ')})`);
      say(seen.alt > 1 && seen.alt < 2, `Alt and W walked her: ${seen.alt.toFixed(2)} m/s at most`);
      say(seen.w > 6, `with Alt let go, W alone ran her: ${seen.w.toFixed(2)} m/s (the keys still reach the page: the browser's menu did not take them)`);
      say(end.alt.blurs === 0 && end.focus && seen.lost === 0, `the page kept the keyboard throughout (${end.alt.blurs} blurs, ${seen.lost} checks without it)`);
      if (locked) say(end.s.locked && seen.unlocked === 0, 'the pointer stayed locked');
      say(end.s.mode === 'landed' && end.s.held.length === 0, `she is on her feet with no key stuck down (${end.s.mode}, held: ${end.s.held.join(' ') || 'none'})`);
    } catch (e) {
      ok = false;
      console.log('FAILED:', e.message);
    }
    const problems = page.problems();
    if (problems.length) console.log('page problems:\n' + problems.slice(0, 8).join('\n'));
    await page.close();
  }
  await server.close();
  process.exit(ok ? 0 : 1);
}

if (mode === 'plan') await plan();
else if (mode === 'alt') await alt();
else if (mode === 'sheets') {
  const name = NAME;
  const run = JSON.parse(readFileSync(resolve(CAPTURES, `${name}.film.json`), 'utf8'));
  sheets(resolve(CAPTURES, `${name}.mp4`), name, run.seconds, run.end.tally.log);
}
else if (mode === 'film') await film();
else if (mode === 'time') await time();
else if (mode === 'look') await look();
else if (mode === 'lock') await lock();
else {
  console.log('usage: node tools/fly.mjs film | sheets | time | plan | look --at 3,8.5 | lock   (see the top of the file)');
  process.exit(2);
}
