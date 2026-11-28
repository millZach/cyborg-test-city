// Close stills for judging the look, into captures/stills/: the tower standing, falling and as
// rubble, from the free camera, at each piece size. Fixed timestep, like the film.
//   node tools/stills.mjs [--only name,name]
import { mkdirSync } from 'node:fs';
import { resolve } from 'node:path';
import { CAPTURES, launch, needMemory, serve } from './browser.mjs';

const args = process.argv.slice(2);
const flag = (name, fallback) => { const i = args.indexOf(`--${name}`); return i >= 0 ? args[i + 1] : fallback; };
const out = resolve(CAPTURES, 'stills');
mkdirSync(out, { recursive: true });

const cam = (eye, look) => `eye=${eye.join(',')}&look=${look.join(',')}`;
/** name, query, trigger (0: none), seconds after the cut */
const SHOTS = [
  ['standing-range', 'dust=0', 0, 0],
  ['standing-orbit', `dust=0&${cam([-40, -56, 17], [0, 0, 27])}`, 0, 0],
  ['standing-facade-close', `dust=0&${cam([-33, -22, 9], [-9, -2, 12])}`, 0, 0],
  ['standing-top-close', `dust=0&${cam([-36, -16, 70], [-9, 0, 59])}`, 0, 0],
  ['falling-3s-dust-off', `dust=0&${cam([-52, -72, 18], [0, 0, 16])}`, 1, 3.0],
  ['falling-3s-dust-on', `dust=1&${cam([-52, -72, 18], [0, 0, 16])}`, 1, 3.0],
  ['leaning-3.6s', `dust=1&${cam([-58, -80, 22], [4, 0, 27])}`, 2, 3.6],
  ['toppling-6s-dust-off', `dust=0&${cam([-58, -80, 22], [8, 0, 18])}`, 2, 6.0],
  ['rubble-detail0', `dust=0&detail=0&${cam([-36, -48, 17], [0, 0, 4])}`, 1, 12],
  ['rubble-detail1', `dust=0&detail=1&${cam([-36, -48, 17], [0, 0, 4])}`, 1, 12],
  ['rubble-detail2', `dust=0&detail=2&${cam([-36, -48, 17], [0, 0, 4])}`, 1, 12],
  ['rubble-detail1-close', `dust=0&detail=1&${cam([-21, -25, 7], [-3, -3, 2.5])}`, 1, 12],
  ['rubble-detail2-close', `dust=0&detail=2&${cam([-21, -25, 7], [-3, -3, 2.5])}`, 1, 12],
  ['rubble-detail1-dust-on', `dust=1&detail=1&${cam([-36, -48, 17], [0, 0, 4])}`, 1, 12],
];
const only = flag('only') ? flag('only').split(',') : null;

needMemory();
const server = await serve(5334);
const page = await launch({ headless: true });
let failed = false;
try {
  for (const [name, query, trigger, seconds] of SHOTS) {
    if (only && !only.includes(name)) continue;
    await page.goto(`${server.url}?film=1&${query}`);
    await page.until('window.__tower && (window.__tower.ready || window.__tower.error)');
    const err = await page.evaluate('window.__tower.error ?? null');
    if (err) throw new Error(err);
    await page.evaluate(`document.body.classList.add('bare')`);
    await page.evaluate('window.__tower.filmStep(2)', 120);
    if (trigger) {
      await page.evaluate(`window.__tower.trigger(${trigger})`);
      for (let done = 0; done < seconds * 60; done += 60) await page.evaluate(`window.__tower.filmStep(${Math.min(60, Math.round(seconds * 60 - done))})`, 90);
    }
    await page.evaluate('window.__tower.filmStep(1)', 60);
    await page.shot(resolve(out, `${name}.jpg`), 92);
    const c = await page.evaluate('window.__tower.counts()');
    console.log(`${name}: t ${c.time} ${c.phase} loose ${c.loose} frozen ${c.frozen} pieces ${c.pieces}${c.errors.length ? ' GPU ERRORS ' + c.errors[0] : ''}`);
  }
} catch (e) {
  failed = true;
  console.log('FAILED:', e.message);
}
if (page.logs.length) console.log('page problems:\n' + [...new Set(page.logs)].slice(0, 8).join('\n'));
await page.close();
await server.close();
process.exit(failed ? 1 : 0);
