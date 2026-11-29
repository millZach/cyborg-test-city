// Milestone 2 real-GPU verification and proof-runner for the 15-Storey Hero Building,
// 6-DOF structural stress solver, and live breakable/ductile GPU bonds.
// Launches headless Edge with the NVIDIA WebGPU adapter via ./browser.mjs, runs:
//   Suite 1 — Standing 15-Storey Hero Building Stability (?scene=hero)
//   Suite 2 — Corner Blast Cantilever Bending Snap & Live-Bonded Topple
//   Suite 3 — Mid-Height Tower Collapse & 60 FPS Proof
// Captures 5 PNG screenshots, checks every assertion, prints human + JSON summaries,
// and exits non-zero on any failure.
//
// Usage:
//   node tools/m2-verify.mjs
//   node tools/m2-verify.mjs --out-dir "C:/path/to/screenshots"
//   node tools/m2-verify.mjs --suite 1
//   node tools/m2-verify.mjs --suite 2
//   node tools/m2-verify.mjs --suite 3 --windowed
import { mkdirSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { args, CAPTURES, flag, launch, needGpu, needMemory, serve } from './browser.mjs';

const port = Number(flag('port', 5356));
const outDir = resolve(flag('out-dir', resolve(CAPTURES, 'm2')));
const suiteArg = (flag('suite', 'all') || 'all').toLowerCase();
const windowed = args.includes('--windowed');
const run1 = suiteArg === 'all' || suiteArg === '1';
const run2 = suiteArg === 'all' || suiteArg === '2';
const run3 = suiteArg === 'all' || suiteArg === '3';

mkdirSync(outDir, { recursive: true });

function percentile(sorted, p) {
  if (!sorted.length) return NaN;
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return sorted[idx];
}

function summarizeMs(samples) {
  const clean = samples.filter((v) => Number.isFinite(v) && v >= 0);
  if (!clean.length) return { count: 0, median: NaN, p95: NaN, p99: NaN, worst: NaN, mean: NaN };
  const sorted = [...clean].sort((a, b) => a - b);
  const mean = clean.reduce((a, b) => a + b, 0) / clean.length;
  const r = (x) => Number(x.toFixed(2));
  return {
    count: clean.length,
    median: r(percentile(sorted, 50)),
    p95: r(percentile(sorted, 95)),
    p99: r(percentile(sorted, 99)),
    worst: r(sorted[sorted.length - 1]),
    mean: r(mean),
  };
}

async function pngShot(page, fileName) {
  const filePath = resolve(outDir, fileName);
  const r = await page.send('Page.captureScreenshot', { format: 'png' });
  const data = Buffer.from(r.result.data, 'base64');
  writeFileSync(filePath, data);
  console.log(`  [shot] ${filePath} (${(data.length / 1024).toFixed(1)} KB)`);
  return filePath;
}

async function collectErrors(page) {
  const sandboxErrors =
    (await page.evaluate('Array.isArray(window.__sandbox?.errors) ? [...window.__sandbox.errors] : []', 20).catch(() => [])) ?? [];
  const rawProblems = page.problems();
  const consoleErrors = rawProblems.filter((m) => m.startsWith('error:') || m.startsWith('EXCEPTION'));
  const consoleWarnings = rawProblems.filter((m) => m.startsWith('warning:'));
  const allErrors = [...new Set([...sandboxErrors, ...consoleErrors])];
  return { sandboxErrors, consoleErrors, consoleWarnings, allErrors };
}

async function openHeroSandbox(page, baseUrl, timeoutSec = 120) {
  const url = `${baseUrl}sandbox.html?scene=hero`;
  await page.goto(url);
  await page.until('Boolean(window.__sandbox)', timeoutSec);
  await page.evaluate('Promise.resolve(window.__sandbox.ready)', timeoutSec);
  const adapter = await page.evaluate('window.__sandbox.adapter', 30);
  if (!adapter) throw new Error(`window.__sandbox.adapter is missing on ${url}`);
  needGpu(adapter);
  if (adapter.fallback !== false) {
    throw new Error(`Expected hardware GPU adapter (fallback === false), got: ${JSON.stringify(adapter)}`);
  }
  await page.evaluate(
    `(window.__hidden = document.visibilityState !== 'visible', document.addEventListener('visibilitychange', () => { if (document.visibilityState !== 'visible') window.__hidden = true; }), true)`
  );
  return adapter;
}

async function waitFrames(page, count, timeoutSec = 60) {
  await page.evaluate(
    `(async () => {
      if (typeof window.__sandbox?.stepFrames === 'function') {
        await window.__sandbox.stepFrames(${count});
        return;
      }
      await new Promise((resolve) => {
        let i = 0;
        const tick = () => {
          if (++i >= ${count}) resolve();
          else requestAnimationFrame(tick);
        };
        requestAnimationFrame(tick);
      });
    })()`,
    timeoutSec
  );
}

/**
 * Run free-running rAF for `durationMs` milliseconds, recording actual frame intervals
 * and periodically sampling `gpuPhysicsMs` without blocking every frame.
 */
async function measureFreeRun(page, durationMs, sampleIntervalMs = 1000, timeoutSec = 60) {
  return page.evaluate(
    `(async () => {
      const frameMs = [];
      const gpuSamples = [];
      let last = performance.now();
      const start = last;
      let nextSampleAt = start + ${sampleIntervalMs};
      let sampleInFlight = false;

      await new Promise((resolve) => {
        const tick = (now) => {
          const dt = now - last;
          last = now;
          if (frameMs.length > 0 || dt < 250) {
            frameMs.push(dt);
          }
          if (!sampleInFlight && now >= nextSampleAt) {
            sampleInFlight = true;
            nextSampleAt = now + ${sampleIntervalMs};
            Promise.resolve(window.__sandbox.getStats())
              .then((s) => {
                if (s && Number.isFinite(s.gpuPhysicsMs)) gpuSamples.push(s.gpuPhysicsMs);
              })
              .catch(() => {})
              .finally(() => { sampleInFlight = false; });
          }
          if (now - start >= ${durationMs}) {
            resolve();
          } else {
            requestAnimationFrame(tick);
          }
        };
        requestAnimationFrame((t) => {
          last = t;
          requestAnimationFrame(tick);
        });
      });

      const endStats = await window.__sandbox.getStats();
      if (endStats && Number.isFinite(endStats.gpuPhysicsMs)) gpuSamples.push(endStats.gpuPhysicsMs);
      return {
        elapsedMs: performance.now() - start,
        frameMs,
        gpuSamples,
        endStats,
      };
    })()`,
    timeoutSec
  );
}

function assertCheck(checks, name, pass, detail) {
  checks.push({ name, pass: Boolean(pass), detail });
  const tag = pass ? 'PASS' : 'FAIL';
  console.log(`  [${tag}] ${name}: ${detail}`);
}

async function runSuite1(page, adapter) {
  console.log('\n=== Suite 1: Standing 15-Storey Hero Building Stability ===');
  console.log(`  adapter: ${adapter.vendor} | ${adapter.architecture} | ${adapter.description} (fallback=${Boolean(adapter.fallback)})`);

  const loadRes = await page.evaluate('window.__sandbox.loadHeroBuilding()', 45);
  console.log(`  loadHeroBuilding() => ${JSON.stringify(loadRes)}`);

  // Let WebGPU settle 2 warm-up frames then measure 2.0 s (~120 frames) free-running.
  await waitFrames(page, 2, 30);
  const run = await measureFreeRun(page, 2_000, 1_000, 45);
  const frameStats = summarizeMs(run.frameMs);
  const gpuStats = summarizeMs(run.gpuSamples);

  const heroState = await page.evaluate('window.__sandbox.getHeroState()', 30);
  const audit = await page.evaluate('window.__sandbox.auditFloating()', 45);
  const endStats = run.endStats;

  // Capture screenshot AFTER the timing window so capture does not bias frame timings.
  const shot1 = await pngShot(page, 'm2-01-hero-standing.png');

  console.log(
    `  2s standing: ${frameStats.count} frames | frameMs median=${frameStats.median}ms p95=${frameStats.p95}ms worst=${frameStats.worst}ms | gpu=${gpuStats.median}ms | heroState=${JSON.stringify(heroState)}`
  );
  console.log(`  audit: ${JSON.stringify(audit)}`);

  const pageWentHidden = await page.evaluate('Boolean(window.__hidden)', 15);
  const errReport = await collectErrors(page);
  if (errReport.consoleWarnings.length) {
    console.log(`  warnings (${errReport.consoleWarnings.length}): ${errReport.consoleWarnings.slice(0, 3).join(' | ')}`);
  }

  const checks = [];
  assertCheck(checks, 'errors.length === 0', errReport.allErrors.length === 0, `${errReport.allErrors.length} error(s)${errReport.allErrors.length ? ': ' + errReport.allErrors[0] : ''}`);
  assertCheck(checks, 'page stayed visible', !pageWentHidden, `hidden=${pageWentHidden}`);
  assertCheck(checks, 'NVIDIA hardware adapter (fallback === false)', adapter.fallback === false && /nvidia/i.test(adapter.vendor), `${adapter.vendor} (${adapter.architecture}), fallback=${adapter.fallback}`);
  assertCheck(checks, 'nanBodies === 0', (audit?.nanBodies ?? -1) === 0 && (endStats?.nanCount ?? -1) === 0, `auditNan=${audit?.nanBodies}, solverNan=${endStats?.nanCount}`);
  assertCheck(checks, 'standingStable === true', loadRes?.standingStable === true, `standingStable=${loadRes?.standingStable}, storeys=${loadRes?.storeys}, bodies=${loadRes?.bodyCount}, bonds=${loadRes?.bondCount}`);
  assertCheck(checks, 'maxInitialUtil < 0.7', typeof loadRes?.maxInitialUtil === 'number' && Number.isFinite(loadRes.maxInitialUtil) && loadRes.maxInitialUtil < 0.7, `maxInitialUtil=${loadRes?.maxInitialUtil?.toFixed?.(4) ?? loadRes?.maxInitialUtil}`);
  assertCheck(checks, 'brokenBonds === 0', (heroState?.brokenBonds ?? -1) === 0 && (endStats?.brokenBondCount ?? 0) === 0, `heroBroken=${heroState?.brokenBonds}, solverBroken=${endStats?.brokenBondCount}, activeBonds=${heroState?.activeBonds}`);
  assertCheck(checks, 'floatingStandingPieces === 0', (heroState?.floatingStandingPieces ?? -1) === 0, `floatingStandingPieces=${heroState?.floatingStandingPieces}, standingCount=${heroState?.standingCount}`);
  assertCheck(checks, 'median frame time <= 18.5 ms (60 fps)', Number.isFinite(frameStats.median) && frameStats.median <= 18.5 && frameStats.count >= 60, `median=${frameStats.median}ms, p95=${frameStats.p95}ms, worst=${frameStats.worst}ms, frames=${frameStats.count}`);

  const passed = checks.every((c) => c.pass);
  return {
    name: 'Suite 1 — Standing 15-Storey Hero Building Stability',
    passed,
    adapter,
    loadRes,
    frameStats,
    gpuStats,
    heroState,
    endStats,
    audit,
    screenshots: [shot1],
    errors: errReport.allErrors,
    warnings: errReport.consoleWarnings,
    checks,
  };
}

async function runSuite2(page, ensureLoaded) {
  console.log('\n=== Suite 2: Corner Blast Cantilever Bending Snap & Live-Bonded Topple ===');
  if (ensureLoaded) {
    const loadRes = await page.evaluate('window.__sandbox.loadHeroBuilding()', 45);
    console.log(`  loadHeroBuilding() => bodies=${loadRes.bodyCount} bonds=${loadRes.bondCount}`);
    await waitFrames(page, 2, 30);
  }

  // Trigger lower-corner blast.
  const blastRes = await page.evaluate('window.__sandbox.blastHero(9, 9, 4.5, 8.5, 22)', 30);
  console.log(`  blastHero(9, 9, 4.5, 8.5, 22) => ${JSON.stringify(blastRes)}`);

  // Step 1 frame so GPU stats buffer reflects initial blast breaks cleanly.
  await waitFrames(page, 1, 30);
  const immediateState = await page.evaluate('window.__sandbox.getHeroState()', 30);
  const initialBrokenBonds = Math.max(immediateState?.brokenBonds ?? 0, blastRes?.brokenBondsCount ?? 0);
  console.log(`  immediate post-blast (+1 frame): heroState=${JSON.stringify(immediateState)}, baselineBroken=${initialBrokenBonds}`);

  // Run ~1.6 s mid-collapse and capture cantilever fall.
  const midRun = await measureFreeRun(page, 1_600, 800, 45);
  const midState = await page.evaluate('window.__sandbox.getHeroState()', 30);
  const shot2 = await pngShot(page, 'm2-02-corner-cantilever-fall.png');
  console.log(
    `  mid-collapse (~1.6s): heroState=${JSON.stringify(midState)}, brokenDelta=${(midState?.brokenBonds ?? 0) - initialBrokenBonds}, gpu=${summarizeMs(midRun.gpuSamples).median}ms`
  );

  // Let it settle (~5.0 s), audit floating, and capture settled state.
  const settleRun = await measureFreeRun(page, 5_000, 1_500, 60);
  const settledState = await page.evaluate('window.__sandbox.getHeroState()', 30);
  const settledAudit = await page.evaluate('window.__sandbox.auditFloating()', 45);
  const settledStats = settleRun.endStats;
  const shot3 = await pngShot(page, 'm2-03-corner-settled.png');

  console.log(`  settled (~6.6s): heroState=${JSON.stringify(settledState)}`);
  console.log(`  settledAudit: ${JSON.stringify(settledAudit)}`);

  const pageWentHidden = await page.evaluate('Boolean(window.__hidden)', 15);
  const errReport = await collectErrors(page);
  if (errReport.consoleWarnings.length) {
    console.log(`  warnings (${errReport.consoleWarnings.length}): ${errReport.consoleWarnings.slice(0, 3).join(' | ')}`);
  }

  const peakBroken = Math.max(midState?.brokenBonds ?? 0, settledState?.brokenBonds ?? 0);
  const liveBrokenDelta = peakBroken - initialBrokenBonds;

  const checks = [];
  assertCheck(checks, 'errors.length === 0', errReport.allErrors.length === 0, `${errReport.allErrors.length} error(s)${errReport.allErrors.length ? ': ' + errReport.allErrors[0] : ''}`);
  assertCheck(checks, 'page stayed visible', !pageWentHidden, `hidden=${pageWentHidden}`);
  assertCheck(checks, 'stressSolveMs < 30', typeof blastRes?.stressSolveMs === 'number' && blastRes.stressSolveMs < 30, `stressSolveMs=${blastRes?.stressSolveMs?.toFixed?.(2) ?? blastRes?.stressSolveMs}ms`);
  assertCheck(
    checks,
    'cantilever snapped (failedElementsCount > 0 || detachedCount > 30)',
    (blastRes?.failedElementsCount ?? 0) > 0 || (blastRes?.detachedCount ?? 0) > 30,
    `failedElementsCount=${blastRes?.failedElementsCount}, yieldingElementsCount=${blastRes?.yieldingElementsCount}, detachedCount=${blastRes?.detachedCount}, removedCount=${blastRes?.removedCount}`
  );
  assertCheck(
    checks,
    'floatingStandingPieces === 0 (post-blast & settled)',
    (immediateState?.floatingStandingPieces ?? -1) === 0 && (settledState?.floatingStandingPieces ?? -1) === 0,
    `immediate=${immediateState?.floatingStandingPieces}, settled=${settledState?.floatingStandingPieces}`
  );
  assertCheck(
    checks,
    'live GPU bonds tore during impact (brokenBonds increased)',
    liveBrokenDelta > 0,
    `initialBroken=${initialBrokenBonds} -> mid=${midState?.brokenBonds} -> settled=${settledState?.brokenBonds} (delta=+${liveBrokenDelta}, yielded=${settledState?.yieldedBonds})`
  );
  assertCheck(
    checks,
    'nanBodies === 0',
    (settledAudit?.nanBodies ?? -1) === 0 && (settledStats?.nanCount ?? -1) === 0,
    `auditNan=${settledAudit?.nanBodies}, solverNan=${settledStats?.nanCount}`
  );
  assertCheck(
    checks,
    'floatingSleeping === 0',
    (settledAudit?.floatingSleeping ?? -1) === 0,
    `floatingSleeping=${settledAudit?.floatingSleeping}, sleeping=${settledAudit?.sleeping}/${settledAudit?.totalDynamic}, worstFloatGap=${Number(settledAudit?.worstFloatGap ?? 0).toFixed(3)}m`
  );

  const passed = checks.every((c) => c.pass);
  return {
    name: 'Suite 2 — Corner Blast Cantilever Bending Snap & Live-Bonded Topple',
    passed,
    blastRes,
    immediateState,
    initialBrokenBonds,
    midState,
    settledState,
    settledStats,
    settledAudit,
    liveBrokenDelta,
    screenshots: [shot2, shot3],
    errors: errReport.allErrors,
    warnings: errReport.consoleWarnings,
    checks,
  };
}

async function runSuite3(page) {
  console.log('\n=== Suite 3: Mid-Height Tower Collapse & 60 FPS Proof ===');

  const loadRes = await page.evaluate('window.__sandbox.loadHeroBuilding()', 45);
  console.log(`  reloaded Hero Building => bodies=${loadRes.bodyCount}, bonds=${loadRes.bondCount}, standingStable=${loadRes.standingStable}`);
  await waitFrames(page, 2, 30);

  // Trigger mid-height core blast.
  const blastRes = await page.evaluate('window.__sandbox.blastHero(0, 0, 25, 12, 26)', 30);
  console.log(`  blastHero(0, 0, 25, 12, 26) => ${JSON.stringify(blastRes)}`);

  await waitFrames(page, 1, 30);
  const immediateState = await page.evaluate('window.__sandbox.getHeroState()', 30);
  const initialBrokenBonds = Math.max(immediateState?.brokenBonds ?? 0, blastRes?.brokenBondsCount ?? 0);
  console.log(`  immediate post-blast (+1 frame): heroState=${JSON.stringify(immediateState)}, baselineBroken=${initialBrokenBonds}`);

  // Phase 1: ~1.8 s free-running into mid-collapse.
  const phase1 = await measureFreeRun(page, 1_800, 900, 45);
  const midState = await page.evaluate('window.__sandbox.getHeroState()', 30);
  const shot4 = await pngShot(page, 'm2-04-mid-collapse.png');
  console.log(
    `  mid-collapse (~1.8s): frames=${phase1.frameMs.length}, median=${summarizeMs(phase1.frameMs).median}ms, heroState=${JSON.stringify(midState)}`
  );

  // Phase 2: remaining ~4.2 s free-running (total 6.0 s collapse & 60 FPS proof).
  const phase2 = await measureFreeRun(page, 4_200, 1_000, 60);
  const endState = await page.evaluate('window.__sandbox.getHeroState()', 30);
  const endAudit = await page.evaluate('window.__sandbox.auditFloating()', 45);
  const endStats = phase2.endStats;
  const shot5 = await pngShot(page, 'm2-05-mid-settled.png');

  // Combine frame times across both free-running segments (excluding the single resume tick after PNG capture).
  const combinedFrameMs = [...phase1.frameMs, ...phase2.frameMs.slice(1)];
  const combinedGpuSamples = [...phase1.gpuSamples, ...phase2.gpuSamples];
  const frameStats = summarizeMs(combinedFrameMs);
  const gpuStats = summarizeMs(combinedGpuSamples);

  console.log(
    `  6s free-run: ${frameStats.count} frames | frameMs median=${frameStats.median}ms p95=${frameStats.p95}ms worst=${frameStats.worst}ms (~${(1000 / frameStats.median).toFixed(1)} fps) | gpuPhysicsMs median=${gpuStats.median}ms worst=${gpuStats.worst}ms`
  );
  console.log(`  end heroState: ${JSON.stringify(endState)}`);
  console.log(`  end audit: ${JSON.stringify(endAudit)}`);

  const pageWentHidden = await page.evaluate('Boolean(window.__hidden)', 15);
  const errReport = await collectErrors(page);
  if (errReport.consoleWarnings.length) {
    console.log(`  warnings (${errReport.consoleWarnings.length}): ${errReport.consoleWarnings.slice(0, 3).join(' | ')}`);
  }

  const endBroken = endState?.brokenBonds ?? 0;
  const dynamicBrokenDelta = endBroken - initialBrokenBonds;
  const peakYielded = Math.max(midState?.yieldedBonds ?? 0, endState?.yieldedBonds ?? 0, endStats?.yieldedBondCount ?? 0);

  const checks = [];
  assertCheck(checks, 'errors.length === 0', errReport.allErrors.length === 0, `${errReport.allErrors.length} error(s)${errReport.allErrors.length ? ': ' + errReport.allErrors[0] : ''}`);
  assertCheck(checks, 'page stayed visible', !pageWentHidden, `hidden=${pageWentHidden}`);
  assertCheck(checks, 'nanBodies === 0', (endAudit?.nanBodies ?? -1) === 0 && (endStats?.nanCount ?? -1) === 0, `auditNan=${endAudit?.nanBodies}, solverNan=${endStats?.nanCount}`);
  assertCheck(
    checks,
    'massive dynamic GPU bond tearing after impact',
    dynamicBrokenDelta >= 50,
    `initialBroken=${initialBrokenBonds} -> mid=${midState?.brokenBonds} -> end=${endBroken} (dynamicDelta=+${dynamicBrokenDelta})`
  );
  assertCheck(
    checks,
    'yieldedBonds > 0 (ductile steel plastic yield)',
    peakYielded > 0,
    `midYielded=${midState?.yieldedBonds}, endYielded=${endState?.yieldedBonds}, solverYielded=${endStats?.yieldedBondCount}`
  );
  assertCheck(checks, 'floatingStandingPieces === 0', (endState?.floatingStandingPieces ?? -1) === 0, `floatingStandingPieces=${endState?.floatingStandingPieces}, standingCount=${endState?.standingCount}`);
  assertCheck(
    checks,
    'floatingSleeping === 0',
    (endAudit?.floatingSleeping ?? -1) === 0,
    `floatingSleeping=${endAudit?.floatingSleeping}, sleeping=${endAudit?.sleeping}/${endAudit?.totalDynamic}, worstFloatGap=${Number(endAudit?.worstFloatGap ?? 0).toFixed(3)}m`
  );
  assertCheck(
    checks,
    'median frame time <= 18.5 ms (60 fps)',
    Number.isFinite(frameStats.median) && frameStats.median <= 18.5 && frameStats.count >= 180,
    `median=${frameStats.median}ms, p95=${frameStats.p95}ms, worst=${frameStats.worst}ms, frames=${frameStats.count}, gpuMedian=${gpuStats.median}ms`
  );

  const passed = checks.every((c) => c.pass);
  return {
    name: 'Suite 3 — Mid-Height Tower Collapse & 60 FPS Proof',
    passed,
    loadRes,
    blastRes,
    immediateState,
    initialBrokenBonds,
    midState,
    endState,
    endStats,
    endAudit,
    dynamicBrokenDelta,
    peakYielded,
    frameStats,
    gpuStats,
    screenshots: [shot4, shot5],
    errors: errReport.allErrors,
    warnings: errReport.consoleWarnings,
    checks,
  };
}

needMemory(3);
const server = await serve(port);
const page = await launch({ headless: !windowed, width: 1280, height: 720 });
const report = {
  timestamp: new Date().toISOString(),
  outDir,
  suites: {},
  passed: false,
};

let fatalError = null;
try {
  const adapter = await openHeroSandbox(page, server.url);
  report.adapter = adapter;

  if (run1) {
    report.suites.suite1 = await runSuite1(page, adapter);
  }
  if (run2) {
    report.suites.suite2 = await runSuite2(page, !run1);
  }
  if (run3) {
    report.suites.suite3 = await runSuite3(page);
  }

  const suiteList = Object.values(report.suites);
  report.passed = suiteList.length > 0 && suiteList.every((s) => s.passed);
} catch (err) {
  fatalError = err instanceof Error ? err.stack || err.message : String(err);
  report.fatalError = fatalError;
  report.passed = false;
  console.error('\nFATAL ERROR:', fatalError);
  const leftover = page.problems();
  if (leftover.length) console.error('Page logs:\n' + leftover.slice(0, 12).join('\n'));
} finally {
  await page.close();
  await server.close();
}

const jsonPath = resolve(outDir, 'm2-verify.json');
writeFileSync(jsonPath, JSON.stringify(report, null, 2));

console.log('\n================ MILESTONE 2 VERIFICATION SUMMARY ================');
for (const suite of Object.values(report.suites)) {
  console.log(`${suite.passed ? 'PASS' : 'FAIL'}  ${suite.name}`);
  for (const c of suite.checks) {
    console.log(`      [${c.pass ? 'OK' : 'XX'}] ${c.name} — ${c.detail}`);
  }
}
if (fatalError) console.log(`FAIL  Fatal error: ${fatalError.split('\n')[0]}`);
console.log(`OVERALL: ${report.passed ? 'PASS' : 'FAIL'}`);
console.log(`JSON_SUMMARY_PATH: ${jsonPath}`);
console.log('JSON_SUMMARY_BEGIN');
console.log(JSON.stringify(report, null, 2));
console.log('JSON_SUMMARY_END');

process.exit(report.passed ? 0 : 1);
