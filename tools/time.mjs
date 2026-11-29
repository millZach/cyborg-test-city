// npm run time: a scripted scene free-running, nothing captured, into captures/timings.json.
// For each run: frames, median, 95th-percentile and worst frame time, the share of frames over
// 20 ms, one solver step timed on the GPU, the most pieces loose at once, and the GPU adapter
// (which must be the NVIDIA one, not a software fallback: the tool fails if it is not).
//
//   node tools/time.mjs                          headless: the worst case (scene=worst, 24 s)
//   node tools/time.mjs --windowed               the same in a real window (it opens on screen for about a minute)
//   node tools/time.mjs --scenes midblast,shock --seconds 12
//   node tools/time.mjs --set cap4000 --query "cap=4000"     another setting, under its own name
//   node tools/time.mjs --uncapped               with the display's frame limit off, to see what a frame costs
// Results are merged into timings.json under the set's name. One GPU job at a time.
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { args, CAPTURES, flag, launch, needGpu, needMemory, serve } from './browser.mjs';

const windowed = args.includes('--windowed');
const uncapped = args.includes('--uncapped');
const scenes = flag('scenes', 'worst').split(',');
const seconds = Number(flag('seconds', scenes[0] === 'worst' ? 24 : 12));
const query = flag('query', '');
const set = flag('set', (windowed ? 'windowed' : 'headless') + (uncapped ? '-uncapped' : ''));
const [width, height] = flag('size', '1280x720').split('x').map(Number);
const file = resolve(CAPTURES, 'timings.json');

needMemory();
const server = await serve(Number(flag('port', 5342)));
const page = await launch({ headless: !windowed, uncapped, width, height });
const out = [];
let failed = false;
try {
  for (const scene of scenes) {
    const adapter = await page.open(`${server.url}debug.html?scene=${scene}&timing=1&seconds=${seconds}&${query}`);
    needGpu(adapter);
    await page.evaluate(`(window.__hidden = document.visibilityState !== 'visible', document.addEventListener('visibilitychange', () => (window.__hidden = true)), 1)`);
    const t0 = Date.now();
    let result = null;
    while (!result && Date.now() - t0 < (seconds + 90) * 1000) {
      await sleep(1000);
      result = await page.evaluate('window.__city.result', 20);
    }
    if (!result) throw new Error(`no result for ${scene}: ${JSON.stringify(await page.evaluate('window.__city.stats()', 20))}`);
    if (result.solverStopped) throw new Error(`the solver stopped itself in ${scene} (${result.solverStopped} bodies read back at absurd places): not a timing`);
    result.pageWentHidden = await page.evaluate('window.__hidden');
    result.viewport = await page.evaluate('[innerWidth, innerHeight, devicePixelRatio]');
    out.push(result);
    console.log(`${scene}: ${result.frames} frames, median ${result.medianMs} ms, p95 ${result.p95Ms} ms, p99 ${result.p99Ms} ms, worst ${result.worstMs} ms, over 20 ms ${(100 * result.over20msShare).toFixed(1)}%, physics GPU median ${result.physicsGpuMedianMs} ms p95 ${result.physicsGpuP95Ms} ms worst ${result.physicsGpuWorstMs} ms, script median ${result.cpuWorkMedianMs} ms worst ${result.cpuWorkWorstMs} ms, peak loose ${result.peakLoose} of cap ${result.looseCap}, frozen ${result.frozenAtEnd}, to fragments ${result.goneAtEnd}, adapter ${result.adapter.vendor} ${result.adapter.architecture}${result.pageWentHidden ? '  (PAGE WENT HIDDEN: not valid)' : ''}${result.gpuErrors.length ? '  GPU ERRORS ' + result.gpuErrors[0] : ''}`);
    console.log(`  events: ${result.tally.log.join(' | ')}`);
    if (result.hitches.length) console.log(`  frames over 25 ms [s, ms]: ${JSON.stringify(result.hitches.slice(0, 20))}`);
    const problems = page.problems();
    if (problems.length) console.log('page problems:\n' + problems.slice(0, 6).join('\n'));
  }
} catch (e) {
  failed = true;
  console.log('FAILED:', e.message);
  const problems = page.problems();
  if (problems.length) console.log('page problems:\n' + problems.slice(0, 6).join('\n'));
}
await page.close();
await server.close();

if (out.length) {
  const note = 'Frame times are requestAnimationFrame intervals, so a frame cannot read faster than the display refresh unless the set is marked uncapped. physicsGpu* is one solver step timed on the GPU by timestamp queries; cpuWork* is the page\'s own work in a frame (script only).';
  const all = existsSync(file) ? JSON.parse(readFileSync(file, 'utf8')) : { note, sets: {} };
  all.sets[set] = { when: new Date().toISOString(), mode: windowed ? 'windowed' : 'headless', uncapped, query, seconds, size: [width, height], adapter: out[0].adapter, runs: out };
  writeFileSync(file, JSON.stringify(all, null, 2));
  console.log(`wrote set "${set}" (${out.length} runs) to ${file}`);
}
process.exit(failed ? 1 : 0);
