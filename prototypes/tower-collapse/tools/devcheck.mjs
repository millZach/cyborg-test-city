// A hand check, run by the agent: against a page already served (npm run dev, port 5330), fire
// each trigger, see the tower come down, reset, and see it stand again. Free-running, as a
// person would have it; nothing is filmed.
//   node tools/devcheck.mjs [--url http://127.0.0.1:5330/]
import { setTimeout as sleep } from 'node:timers/promises';
import { launch, needMemory } from './browser.mjs';

const args = process.argv.slice(2);
const flag = (name, fallback) => { const i = args.indexOf(`--${name}`); return i >= 0 ? args[i + 1] : fallback; };
const url = flag('url', 'http://127.0.0.1:5330/');
needMemory();
const page = await launch({ headless: true });
let ok = true;
const say = (pass, text) => { ok = ok && pass; console.log(`${pass ? 'ok  ' : 'FAIL'} ${text}`); };
try {
  await page.goto(url);
  await page.until('window.__tower && (window.__tower.ready || window.__tower.error)');
  const err = await page.evaluate('window.__tower.error ?? null');
  if (err) throw new Error(err);
  const counts = () => page.evaluate('window.__tower.counts()', 20);
  const key = async (k) => {
    for (const type of ['keyDown', 'keyUp']) await page.send('Input.dispatchKeyEvent', { type, key: k, text: type === 'keyDown' ? k : undefined, windowsVirtualKeyCode: k.toUpperCase().charCodeAt(0) });
  };
  await sleep(9000); // the first frame builds the pipelines
  let c = await counts();
  say(c.phase === 'standing' && c.loose === 0 && c.steps <= 1, `standing: nothing loose, the solver not stepping (steps ${c.steps})`);
  for (const n of [1, 2]) {
    await key(String(n));
    await sleep(1500);
    c = await counts();
    say(c.phase !== 'standing', `trigger ${n} (key "${n}"): phase ${c.phase} after 1.5 s, ${c.loose} loose, ${c.carried} riding as one block`);
    await sleep(11500);
    c = await counts();
    say(c.frozen > 1500 && c.crushed > 500 && c.glassBroken > 500 && !c.bad, `trigger ${n}: down after 13 s (${c.frozen} frozen, ${c.loose} still loose, ${c.crushed} struts crushed, ${c.brokenWelds} welds broken, ${c.glassBroken}/552 panes, peak loose ${c.peakLoose})`);
    await key('r');
    await sleep(600);
    c = await counts();
    const home = await page.evaluate(`(() => { const s = window.__tower.sim, t = window.__tower.tower; let worst = 0; return s.solver.readBodies().then((B) => { t.pieces.forEach((p, i) => { const o = s.body[i] * 40; worst = Math.max(worst, Math.hypot(B[o] - p.pos[0], B[o + 1] - p.pos[1], B[o + 2] - p.pos[2])); }); return worst; }); })()`, 20);
    say(c.phase === 'standing' && c.loose === 0 && c.frozen === 0 && c.glassBroken === 0 && home < 1e-3, `reset (key "r"): standing, nothing loose or frozen, glass whole, every body within ${home.toExponential(1)} m of where it was built`);
  }
  say(c.errors.length === 0, `no GPU errors (${c.errors.length})`);
} catch (e) {
  ok = false;
  console.log('FAILED:', e.message);
}
if (page.logs.length) console.log('page problems:\n' + [...new Set(page.logs)].slice(0, 8).join('\n'));
await page.close();
process.exit(ok ? 0 : 1);
