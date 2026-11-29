// Stills of the harness, for looking at one thing closely: opens the page with the query given,
// steps it at a fixed 1/60 s, and writes a frame at each time asked for.
//   node tools/stills.mjs --name standing --query "cam=corner"
//   node tools/stills.mjs --name blast --query "scene=midblast" --at 0.5,2,4,6,9
//   node tools/stills.mjs --name close --query "eye=-70,-80,30&look=-58,-58,25" --at 0.1
//   node tools/stills.mjs --name slam --query "cam=tall" --do "window.__city.calls.groundShock([-66,-68,0], 12, 1)" --at 1,3,6
// Frames go to captures/stills/<name>-<seconds>s.jpg. Fixed steps: worthless for timing.
import { mkdirSync } from 'node:fs';
import { resolve } from 'node:path';
import { CAPTURES, flag, launch, needMemory, serve } from './browser.mjs';

const name = flag('name', 'still');
const query = flag('query', '');
const times = flag('at', '0.1').split(',').map(Number).sort((a, b) => a - b);
const out = resolve(CAPTURES, 'stills');
mkdirSync(out, { recursive: true });

needMemory();
const server = await serve(Number(flag('port', 5343)));
const page = await launch({ headless: true });
let failed = false;
try {
  const adapter = await page.open(`${server.url}debug.html?film=1&${query}`);
  console.log('adapter', JSON.stringify(adapter));
  // (the first frame builds every pipeline: several seconds, once)
  await page.evaluate('window.__city.filmStep(1)', 180);
  // --do: something to run in the page before the first still, such as a damage call of your own
  if (flag('do', '')) console.log('do ->', JSON.stringify(await page.evaluate(flag('do', ''), 60)));
  let t = await page.evaluate('window.__city.world.stats().time');
  for (const at of times) {
    const steps = Math.max(0, Math.round((at - t) * 60));
    for (let done = 0; done < steps; done += 30) t = await page.evaluate(`window.__city.filmStep(${Math.min(30, steps - done)})`, 120);
    if (!steps) await page.evaluate('window.__city.filmStep(0)', 60);
    const file = resolve(out, `${name}-${at}s.jpg`);
    await page.shot(file, 92);
    const s = await page.evaluate('(({ loose, frozen, carried, gone, fixed, damage, glassBroken, bad, tally, errors, lastCall }) => ({ loose, frozen, carried, gone, fixed, damage, glassBroken, bad, log: tally.log, errors, lastCall }))(window.__city.stats())');
    console.log(`${file}\n  t ${t.toFixed(2)}`, JSON.stringify(s));
  }
} catch (e) {
  failed = true;
  console.log('FAILED:', e.message);
}
const problems = page.problems();
if (problems.length) console.log('page problems:\n' + problems.slice(0, 12).join('\n'));
await page.close();
await server.close();
process.exit(failed ? 1 : 0);
