// npm run play: the harness played by real key presses in a real window, as a person would have
// it (free-running, nothing filmed): the district stands with the solver idle, each of the four
// damage keys does what it says, R puts everything back.
//   node tools/play.mjs                 a real window on screen for about a minute
//   node tools/play.mjs --headless      the same without a window
//   node tools/play.mjs --url http://127.0.0.1:5340/debug.html     against a server already running (npm run dev)
import { setTimeout as sleep } from 'node:timers/promises';
import { args, flag, launch, needMemory, serve } from './browser.mjs';

const headless = args.includes('--headless');
const given = flag('url', '');
needMemory();
const server = given ? null : await serve(Number(flag('port', 5344)));
const url = given || `${server.url}debug.html`;
const page = await launch({ headless });
let ok = true;
const say = (pass, text) => {
  ok = ok && pass;
  console.log(`${pass ? 'ok  ' : 'FAIL'} ${text}`);
};
try {
  const adapter = await page.open(url);
  console.log('adapter', JSON.stringify(adapter));
  const stats = () => page.evaluate('window.__city.stats()', 20);
  /** Wait until the world's own clock has moved on `seconds` (it only moves when frames are drawn). */
  const advance = async (seconds) => {
    const from = (await stats()).time;
    const end = Date.now() + (seconds + 60) * 1000;
    while (Date.now() < end) {
      if ((await stats()).time >= from + seconds) return;
      await sleep(100);
    }
    throw new Error(`the world's clock did not advance ${seconds} s in ${seconds + 60} s of real time: frames are not being drawn (a hidden or covered window, or a busy GPU)`);
  };
  // (the first frame builds every pipeline, which takes several seconds: nothing is drawn, and no time passes, until it has)
  const load = await page.until('window.__city.load.flowingMs && window.__city.load', 120, 50);
  console.log(`load: the district was ready ${(load.readyMs / 1000).toFixed(1)} s after the page was asked for, and frames were flowing (the thirtieth began) at ${(load.flowingMs / 1000).toFixed(1)} s (unbundled, from the dev server; a fresh browser profile, so no shader cache)`);
  const atRest = (await stats()).steps;
  await advance(1);
  let s = await stats();
  say(s.loose === 0 && s.fixed === s.bodies && s.steps === atRest, `standing: ${s.bodies} bodies fixed, nothing loose, the solver not stepped in a second of standing (${s.steps - atRest} steps; ${atRest} at load, for its rehearsal)`);

  // 1: a blast at what the camera looks at
  await page.key('c'); // the next camera: down the street
  await page.key('c'); // from above
  await page.key('c'); // at the tallest building
  await advance(0.5);
  await page.key('1');
  await advance(1.5);
  s = await stats();
  say(/^blast/.test(s.lastCall) && s.loose > 20 && s.glassBroken > 10 && s.damage > 0, `key 1 (blast): ${s.lastCall}; 1.5 s on: ${s.loose} loose, ${s.glassBroken} panes broken, damage $${Math.round(s.damage).toLocaleString('en-US')}`);
  const afterBlast = s.tally.piecesDestroyed;

  // 2: a tube through what the camera looks at
  await page.key('2');
  await advance(1.2);
  s = await stats();
  say(/^tube/.test(s.lastCall), `key 2 (tube): ${s.lastCall}; pieces destroyed so far ${s.tally.piecesDestroyed} (${afterBlast} before it)`);

  // 3: a ground shock where the camera looks (from the corner view, which looks down into the district)
  await page.key('c'); // the long-lens range view
  await page.key('c'); // the corner view
  await advance(0.3);
  await page.key('3');
  await advance(1.5);
  s = await stats();
  const shook = /: (\d+) pieces, (\d+) panes/.exec(s.lastCall);
  say(/^ground shock/.test(s.lastCall) && shook !== null && Number(shook[1]) + Number(shook[2]) > 0, `key 3 (ground shock): ${s.lastCall}`);

  // 4: a pressure wave along the line of sight
  const before = s.glassBroken;
  await page.key('4');
  await advance(2.5);
  s = await stats();
  say(/^pressure wave/.test(s.lastCall) && s.glassBroken > before, `key 4 (pressure wave): ${s.lastCall}; glass broken ${before} -> ${s.glassBroken}`);

  // let whatever is coming down come down, then reset
  await advance(9);
  s = await stats();
  say(!s.bad && s.errors.length === 0, `after 15 s of damage: ${s.loose} loose (peak ${s.peakLoose}), ${s.frozen} frozen, ${s.gone} to fragments, ${s.carried} on falling blocks; events: ${s.tally.log.slice(-5).join(' | ') || 'none'}; solver sound, no GPU errors`);
  await page.key('r');
  await advance(0.8);
  s = await stats();
  const home = await page.evaluate(`(() => { const w = window.__city.world, b = w.bodies, d = w.district; return b.solver.readBodies().then((B) => { let worst = 0; d.pieces.forEach((p, i) => { const o = b.body[i] * 40; worst = Math.max(worst, Math.hypot(B[o] - p.pos[0], B[o + 1] - p.pos[1], B[o + 2] - p.pos[2])); }); return worst; }); })()`, 30);
  say(s.loose === 0 && s.frozen === 0 && s.gone === 0 && s.carried === 0 && s.fixed === s.bodies && s.glassBroken === 0 && s.damage === 0 && home < 1e-3, `key R (reset): ${s.fixed}/${s.bodies} fixed, nothing loose, frozen or gone, glass whole, damage $0, every body within ${home.toExponential(1)} m of where it was built`);

  // and it can be damaged again after a reset
  await page.key('1');
  await advance(1.2);
  s = await stats();
  say(s.loose > 20, `key 1 again after the reset: ${s.loose} loose`);
  say(s.errors.length === 0, `no GPU errors (${s.errors.length})`);
} catch (e) {
  ok = false;
  console.log('FAILED:', e.message);
}
const problems = page.problems();
if (problems.length) console.log('page problems:\n' + problems.slice(0, 8).join('\n'));
await page.close();
if (server) await server.close();
process.exit(ok ? 0 : 1);
