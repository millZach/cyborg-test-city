// npm run time: each trigger free-running, nothing captured, into captures/timings.json.
// For each run: frames, median, 95th-percentile and worst frame time, the share of frames over
// 20 ms, the most pieces loose at once, and the GPU adapter (which must be the NVIDIA one, not a
// software fallback: the tool fails if it is not).
//
//   node tools/time.mjs                       headless: both triggers, dust on and off
//   node tools/time.mjs --windowed            the same in a real window (it opens on screen for about a minute)
//   node tools/time.mjs --set detail2 --detail 2 --runs "1:1"       another piece count
//   node tools/time.mjs --uncapped            with the display's frame limit off, to see what a frame costs
// Results are merged into timings.json under the set's name.
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { CAPTURES, launch, needMemory, serve } from './browser.mjs';

const args = process.argv.slice(2);
const flag = (name, fallback) => { const i = args.indexOf(`--${name}`); return i >= 0 ? args[i + 1] : fallback; };
const windowed = args.includes('--windowed');
const uncapped = args.includes('--uncapped');
const detail = Number(flag('detail', 1));
const seconds = Number(flag('seconds', 12));
const set = flag('set', (windowed ? 'windowed' : 'headless') + (uncapped ? '-uncapped' : ''));
const runs = flag('runs', '1:1,2:1,1:0,2:0').split(',').map((c) => c.split(':').map(Number));
const [width, height] = flag('size', '1280x720').split('x').map(Number);
const file = resolve(CAPTURES, 'timings.json');

needMemory();
const server = await serve(5331);
const page = await launch({ headless: !windowed, uncapped, width, height });
const out = [];
let failed = false;
try {
  for (const [trigger, dust] of runs) {
    await page.goto(`${server.url}?trigger=${trigger}&dust=${dust}&auto=1&timing=1&seconds=${seconds}&detail=${detail}&${flag('query', '')}`);
    await page.until('window.__tower && (window.__tower.ready || window.__tower.error)');
    const err = await page.evaluate('window.__tower.error ?? null');
    if (err) throw new Error(err);
    const adapter = await page.evaluate('window.__tower.adapter');
    if (adapter.fallback || !/nvidia/i.test(adapter.vendor)) throw new Error(`not the NVIDIA adapter: ${JSON.stringify(adapter)}`);
    await page.evaluate(`(window.__hidden = document.visibilityState !== 'visible', document.addEventListener('visibilitychange', () => (window.__hidden = true)), 1)`);
    const t0 = Date.now();
    let result = null;
    while (!result && Date.now() - t0 < (seconds + 60) * 1000) {
      await sleep(1000);
      result = await page.evaluate('window.__tower.result', 20);
    }
    if (!result) throw new Error(`no result for trigger ${trigger} dust ${dust}: ${JSON.stringify(await page.evaluate('window.__tower.counts()', 20))}`);
    result.pageWentHidden = await page.evaluate('window.__hidden');
    result.viewport = await page.evaluate('[innerWidth, innerHeight, devicePixelRatio]');
    out.push(result);
    console.log(`trigger ${trigger} dust ${dust ? 'on ' : 'off'}: ${result.frames} frames, median ${result.medianMs} ms, p95 ${result.p95Ms} ms, worst ${result.worstMs} ms, over 20 ms ${(100 * result.over20msShare).toFixed(1)}%, physics GPU median ${result.physicsGpuMedianMs} ms p95 ${result.physicsGpuP95Ms} ms worst ${result.physicsGpuWorstMs} ms, CPU work median ${result.cpuWorkMedianMs} ms worst ${result.cpuWorkWorstMs} ms, peak loose ${result.peakLoose}, adapter ${result.adapter.vendor} ${result.adapter.architecture}${result.pageWentHidden ? '  (PAGE WENT HIDDEN: not valid)' : ''}${result.gpuErrors.length ? '  GPU ERRORS ' + result.gpuErrors[0] : ''}`);
    if (page.logs.length) console.log('page problems:\n' + [...new Set(page.logs)].slice(0, 6).join('\n'));
    page.logs.length = 0;
  }
} catch (e) {
  failed = true;
  console.log('FAILED:', e.message);
  if (page.logs.length) console.log('page problems:\n' + [...new Set(page.logs)].slice(0, 6).join('\n'));
}
await page.close();
await server.close();

if (out.length) {
  const all = existsSync(file) ? JSON.parse(readFileSync(file, 'utf8')) : { note: 'Frame times are requestAnimationFrame intervals, so a frame cannot read faster than the display refresh unless the set is marked uncapped. physicsGpu* is one solver step timed on the GPU by timestamp queries; cpuWork* is the page\'s own work in a frame (script only).', sets: {} };
  all.sets[set] = { when: new Date().toISOString(), mode: windowed ? 'windowed' : 'headless', uncapped, solver: 'three-avbd 0.3.0 (npm)', detail, seconds, size: [width, height], adapter: out[0].adapter, runs: out };
  writeFileSync(file, JSON.stringify(all, null, 2));
  console.log(`wrote set "${set}" (${out.length} runs) to ${file}`);
}
process.exit(failed ? 1 : 0);
