// A person's first minute with the live page, in a real Edge window: press 2, R, D, 1 and C as
// Zach would, time the frames of one collapse with nothing captured, then grab stills of the next.
//   node tools/leadcheck.mjs [--url http://127.0.0.1:5330/] [--out <folder for stills>]
import { mkdirSync } from 'node:fs';
import { resolve } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { CAPTURES, launch, needMemory } from './browser.mjs';

const args = process.argv.slice(2);
const flag = (name, fallback) => { const i = args.indexOf(`--${name}`); return i >= 0 ? args[i + 1] : fallback; };
const url = flag('url', 'http://127.0.0.1:5330/');
const out = flag('out', resolve(CAPTURES, 'leadcheck'));
mkdirSync(out, { recursive: true });
needMemory();
const page = await launch({ headless: false });
const key = async (k) => {
  for (const type of ['keyDown', 'keyUp']) await page.send('Input.dispatchKeyEvent', { type, key: k, text: type === 'keyDown' ? k : undefined, windowsVirtualKeyCode: k.toUpperCase().charCodeAt(0) });
};
const counts = () => page.evaluate('window.__tower.counts()', 20);
const brief = (c) => `phase ${c.phase}, loose ${c.loose}, frozen ${c.frozen}, glass ${c.glassBroken}, errors ${c.errors.length}`;
const pace = (ms) => page.evaluate(`new Promise((res) => { const t = []; let last = performance.now(); const start = last; function f(now) { t.push(now - last); last = now; if (now - start < ${ms}) requestAnimationFrame(f); else { t.sort((a, b) => a - b); res(JSON.stringify({ frames: t.length, medianMs: +t[t.length >> 1].toFixed(2), p95Ms: +t[Math.floor(t.length * 0.95)].toFixed(2), worstMs: +t[t.length - 1].toFixed(2), over20msPct: +(100 * t.filter((x) => x > 20).length / t.length).toFixed(1) })); } } requestAnimationFrame(f); })`, ms / 1000 + 20);
try {
  const t0 = Date.now();
  await page.goto(url);
  await page.until('window.__tower && (window.__tower.ready || window.__tower.error)');
  const err = await page.evaluate('window.__tower.error ?? null');
  if (err) throw new Error(err);
  console.log(`ready ${((Date.now() - t0) / 1000).toFixed(1)} s after opening`);
  console.log('window', await page.evaluate('JSON.stringify({ w: innerWidth, h: innerHeight, dpr: devicePixelRatio })'));
  await sleep(6000);
  await page.shot(resolve(out, '1_standing.jpg'));
  console.log('standing:', brief(await counts()), '|', await pace(2000));

  // Topple, timed with nothing captured.
  await key('2');
  console.log('topple, timed:', await pace(11000));
  console.log('after topple:', brief(await counts()));
  await key('r');
  await sleep(800);
  console.log('after reset:', brief(await counts()));

  // Topple again for stills.
  await key('2');
  for (const s of [3, 5, 6.5, 8, 11]) {
    await sleep((s - (globalThis.last ?? 0)) * 1000);
    globalThis.last = s;
    await page.shot(resolve(out, `2_topple_${String(s).replace('.', '_')}s.jpg`));
  }
  await key('r');
  await sleep(800);

  // Dust off, straight-down collapse, stills, then the orbit camera on the heap.
  await key('d');
  await key('1');
  globalThis.last = 0;
  for (const s of [1.5, 3, 4.5, 8]) {
    await sleep((s - globalThis.last) * 1000);
    globalThis.last = s;
    await page.shot(resolve(out, `3_drop_nodust_${String(s).replace('.', '_')}s.jpg`));
  }
  await key('c');
  await sleep(1200);
  await page.shot(resolve(out, '4_other_camera.jpg'));
  console.log('after drop:', brief(await counts()));
  await key('r');
  await sleep(800);
  console.log('after last reset:', brief(await counts()));
} catch (e) {
  console.log('FAILED:', e.message);
}
console.log(page.logs.length ? 'page problems:\n' + [...new Set(page.logs)].slice(0, 10).join('\n') : 'page problems: none');
await page.close();
process.exit(0);
