// Development probe: load the page headless, report the adapter and any errors, optionally fire a
// trigger and step it at a fixed timestep, saving stills.
//   node tools/probe.mjs [--query "detail=1&dust=1"] [--trigger 1] [--steps 600] [--every 60] [--name probe] [--cam orbit]
import { mkdirSync } from 'node:fs';
import { resolve } from 'node:path';
import { CAPTURES, launch, needMemory, serve } from './browser.mjs';

const args = process.argv.slice(2);
const flag = (name, fallback) => { const i = args.indexOf(`--${name}`); return i >= 0 ? args[i + 1] : fallback; };
const out = resolve(CAPTURES, '_frames');
mkdirSync(out, { recursive: true });
needMemory();
const server = await serve(Number(flag('port', 5332)));
const page = await launch({ headless: !args.includes('--windowed') });
let failed = false;
try {
  const name = flag('name', 'probe');
  await page.goto(`${server.url}?film=1&${flag('query', '')}`);
  const t0 = Date.now();
  await page.until('window.__tower && (window.__tower.ready || window.__tower.error)');
  const err = await page.evaluate('window.__tower.error ?? null');
  if (err) throw new Error(err);
  console.log(`ready in ${Date.now() - t0} ms`, JSON.stringify(await page.evaluate('({ adapter: window.__tower.adapter, ts: window.__tower.timestampQuery, counts: window.__tower.counts() })')));
  if (flag('cam')) await page.evaluate(`window.__tower.setCamera(${JSON.stringify(flag('cam'))})`);
  await page.evaluate('window.__tower.filmStep(2)');
  await page.shot(resolve(out, `${name}_000.jpg`));
  const trigger = Number(flag('trigger', 0));
  const steps = Number(flag('steps', 0));
  const every = Number(flag('every', 60));
  if (trigger) {
    await page.evaluate(`window.__tower.trigger(${trigger})`);
    for (let k = every; k <= steps; k += every) {
      const t = Date.now();
      await page.evaluate(`window.__tower.filmStep(${every})`, Number(flag('patience', 40)));
      await page.shot(resolve(out, `${name}_${String(k).padStart(3, '0')}.jpg`));
      const c = await page.evaluate('window.__tower.counts()');
      console.log(`step ${k} (${Date.now() - t} ms/${every})`, args.includes('--brief') ? `t ${c.time} ${c.phase} loose ${c.loose} frozen ${c.frozen} carried ${c.carried} welds- ${c.brokenWelds} crushed ${c.crushed} glass ${c.glassBroken} bad ${c.bad} counters ${JSON.stringify(c.counters)} caps ${JSON.stringify(c.caps)} phys ${JSON.stringify(c.physMs)} cpu ${c.stepCpuMs}` : JSON.stringify(c));
    }
  }
  if (args.includes('--reset')) {
    await page.evaluate('window.__tower.reset()');
    await page.evaluate('window.__tower.filmStep(3)');
    await page.shot(resolve(out, `${name}_reset.jpg`));
    console.log('after reset', JSON.stringify(await page.evaluate('window.__tower.counts()')));
  }
} catch (e) {
  failed = true;
  console.log('FAILED:', e.message);
  // is the page's own thread still answering, and where was it?
  try {
    console.log('page thread alive, stage:', await page.evaluate('window.__tower.stage + " | readStage " + window.__tower.sim.readStage + " | visibility " + document.visibilityState', 8));
    console.log('counts:', JSON.stringify(await page.evaluate('window.__tower.counts()', 8)));
  } catch (e2) {
    console.log('page thread not answering:', e2.message);
  }
}
if (page.logs.length) console.log('page problems:\n' + [...new Set(page.logs)].slice(0, 14).join('\n'));
await page.close();
await server.close();
process.exit(failed ? 1 : 0);
