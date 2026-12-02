// Milestone 3 real-GPU verification and proof-runner for:
//   - 3-Level Voronoi concrete/facade chipping & exposed rebar cages
//   - 3-Stage glass (intact -> spiderweb cracked -> partial radial splinters -> shattered shards)
//   - Material-specific thermal eye beams (concrete gouging, glowing steel severing, molten slag/sparks)
//   - 65k GPU secondary micro-debris & progressive lower-storey crush-down @ 60 FPS
//
// Launches headless Edge with the NVIDIA WebGPU adapter via ./browser.mjs, runs:
//   Suite 1 — Intact 15-Storey Hero Building with 3-Stage Glass (?scene=hero)
//   Suite 2 — Material-Specific Thermal Beam Sweep (Concrete Gouging, Rebar, Glowing Steel & Glass)
//   Suite 3 — Mid-Height Collapse + Voronoi Chipping + 3-Stage Glass + Crush-Down @ 60 FPS
// Captures 5 PNG screenshots, checks every assertion, prints human + JSON summaries,
// and exits non-zero on any failure.
//
// Usage:
//   node tools/m3-verify.mjs
//   node tools/m3-verify.mjs --out-dir "C:/path/to/screenshots"
//   node tools/m3-verify.mjs --suite 1
//   node tools/m3-verify.mjs --suite 2
//   node tools/m3-verify.mjs --suite 3 --windowed
import { mkdirSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { args, CAPTURES, flag, launch, needGpu, needMemory, serve } from './browser.mjs';

const port = Number(flag('port', 5357));
const outDir = resolve(flag('out-dir', resolve(CAPTURES, 'm3')));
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

async function getM3Stats(page) {
  return page.evaluate('window.__sandbox.getM3Stats()', 30);
}

function assertCheck(checks, name, pass, detail) {
  checks.push({ name, pass: Boolean(pass), detail });
  const tag = pass ? 'PASS' : 'FAIL';
  console.log(`  [${tag}] ${name}: ${detail}`);
}

async function runSuite1(page, adapter) {
  console.log('\n=== Suite 1: Intact 15-Storey Hero Building with 3-Stage Glass ===');
  console.log(`  adapter: ${adapter.vendor} | ${adapter.architecture} | ${adapter.description} (fallback=${Boolean(adapter.fallback)})`);

  const loadRes = await page.evaluate('window.__sandbox.loadHeroBuilding()', 45);
  console.log(`  loadHeroBuilding() => ${JSON.stringify(loadRes)}`);

  // Warm-up 2 frames then run 2.0 s (~120 frames) free-running.
  await waitFrames(page, 2, 30);
  const run = await measureFreeRun(page, 2_000, 1_000, 45);
  const frameStats = summarizeMs(run.frameMs);
  const gpuStats = summarizeMs(run.gpuSamples);

  const m3Stats = await getM3Stats(page);
  const heroState = await page.evaluate('window.__sandbox.getHeroState()', 30);
  const audit = await page.evaluate('window.__sandbox.auditFloating()', 45);
  const endStats = run.endStats;

  // Capture screenshot AFTER the timing window so capture does not bias frame timings.
  const shot1 = await pngShot(page, 'm3-01-hero-glass-standing.png');

  console.log(
    `  2s standing: ${frameStats.count} frames | frameMs median=${frameStats.median}ms p95=${frameStats.p95}ms worst=${frameStats.worst}ms | gpu=${gpuStats.median}ms`
  );
  console.log(`  m3Stats: ${JSON.stringify(m3Stats)}`);
  console.log(`  heroState: ${JSON.stringify(heroState)}`);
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
  assertCheck(checks, 'glassTotal >= 200', (m3Stats?.glassTotal ?? 0) >= 200, `glassTotal=${m3Stats?.glassTotal}`);
  assertCheck(checks, 'glassIntact === glassTotal', (m3Stats?.glassTotal ?? 0) > 0 && m3Stats?.glassIntact === m3Stats?.glassTotal, `glassIntact=${m3Stats?.glassIntact}/${m3Stats?.glassTotal}, cracked=${m3Stats?.glassCracked}, partial=${m3Stats?.glassPartial}, broken=${m3Stats?.glassBroken}`);
  assertCheck(checks, 'exposedRebarCount === 0', (m3Stats?.exposedRebarCount ?? -1) === 0, `exposedRebarCount=${m3Stats?.exposedRebarCount}`);
  assertCheck(checks, 'floatingStandingPieces === 0', (heroState?.floatingStandingPieces ?? -1) === 0, `floatingStandingPieces=${heroState?.floatingStandingPieces}, standingCount=${heroState?.standingCount}`);
  assertCheck(checks, 'median frame time <= 18.5 ms (60 fps)', Number.isFinite(frameStats.median) && frameStats.median <= 18.5 && frameStats.count >= 60, `median=${frameStats.median}ms, p95=${frameStats.p95}ms, worst=${frameStats.worst}ms, frames=${frameStats.count}`);

  const passed = checks.every((c) => c.pass);
  return {
    name: 'Suite 1 — Intact 15-Storey Hero Building with 3-Stage Glass',
    passed,
    adapter,
    loadRes,
    frameStats,
    gpuStats,
    m3Stats,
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
  console.log('\n=== Suite 2: Material-Specific Thermal Beam Sweep ===');
  if (ensureLoaded) {
    const loadRes = await page.evaluate('window.__sandbox.loadHeroBuilding()', 45);
    console.log(`  loadHeroBuilding() => bodies=${loadRes.bodyCount} bonds=${loadRes.bondCount}`);
    await waitFrames(page, 2, 30);
  }

  // Launch the 2.8 s thermal beam sweep across storeys 4-6 of the front face without blocking CDP
  // so we can capture the mid-sweep screenshot while beams, sparks, glowing steel & gouging are active.
  await page.evaluate(
    `(() => {
      window.__m3SweepDone = false;
      window.__m3SweepErr = null;
      window.__m3SweepRes = null;
      Promise.resolve(window.__sandbox.sweepHeroBeam([-9.5, -9.2, 16.5], [9.5, -9.2, 23.0], 2.8))
        .then((res) => {
          window.__m3SweepRes = res;
          window.__m3SweepDone = true;
        })
        .catch((err) => {
          window.__m3SweepErr = String(err?.stack || err);
          window.__m3SweepDone = true;
        });
      return true;
    })()`,
    15
  );

  // Capture mid-sweep ~1.4 s in while twin beams & molten sparks are firing.
  await sleep(1400);
  const midM3 = await getM3Stats(page);
  const shot2 = await pngShot(page, 'm3-02-beam-cutting.png');
  console.log(`  mid-sweep (~1.4s): m3Stats=${JSON.stringify(midM3)}`);

  // Wait for sweepHeroBeam() to complete.
  await page.until('window.__m3SweepDone === true', 30, 100);
  const sweepErr = await page.evaluate('window.__m3SweepErr', 15);
  if (sweepErr) throw new Error(`sweepHeroBeam() failed: ${sweepErr}`);
  const sweepRes = await page.evaluate('window.__m3SweepRes', 15);
  const postSweepM3 = await getM3Stats(page);
  console.log(`  sweepHeroBeam() => ${JSON.stringify(sweepRes)}`);
  console.log(`  post-sweep m3Stats: ${JSON.stringify(postSweepM3)}`);

  // Run ~2.5 s after sweep finishes so severed/gouged aftermath settles visibly.
  const aftermathRun = await measureFreeRun(page, 2_500, 1_000, 45);
  const endM3 = await getM3Stats(page);
  const endHero = await page.evaluate('window.__sandbox.getHeroState()', 30);
  const endAudit = await page.evaluate('window.__sandbox.auditFloating()', 45);
  const endStats = aftermathRun.endStats;
  const shot3 = await pngShot(page, 'm3-03-beam-aftermath.png');

  console.log(`  aftermath (+2.5s): m3Stats=${JSON.stringify(endM3)}`);
  console.log(`  aftermath heroState=${JSON.stringify(endHero)}`);
  console.log(`  aftermath audit=${JSON.stringify(endAudit)}`);

  const pageWentHidden = await page.evaluate('Boolean(window.__hidden)', 15);
  const errReport = await collectErrors(page);
  if (errReport.consoleWarnings.length) {
    console.log(`  warnings (${errReport.consoleWarnings.length}): ${errReport.consoleWarnings.slice(0, 3).join(' | ')}`);
  }

  const glassAffected = (endM3?.glassCracked ?? 0) + (endM3?.glassPartial ?? 0) + (endM3?.glassBroken ?? 0);
  const peakDebris = Math.max(midM3?.debrisActive ?? 0, postSweepM3?.debrisActive ?? 0, endM3?.debrisActive ?? 0);

  const checks = [];
  assertCheck(checks, 'errors.length === 0', errReport.allErrors.length === 0, `${errReport.allErrors.length} error(s)${errReport.allErrors.length ? ': ' + errReport.allErrors[0] : ''}`);
  assertCheck(checks, 'page stayed visible', !pageWentHidden, `hidden=${pageWentHidden}`);
  assertCheck(checks, 'nanBodies === 0', (endAudit?.nanBodies ?? -1) === 0 && (endStats?.nanCount ?? -1) === 0, `auditNan=${endAudit?.nanBodies}, solverNan=${endStats?.nanCount}`);
  assertCheck(checks, 'fracturedPieces >= 4', (endM3?.fracturedPieces ?? 0) >= 4, `fracturedPieces=${endM3?.fracturedPieces}`);
  assertCheck(checks, 'spawnedVoronoiChunks >= 24', (endM3?.spawnedVoronoiChunks ?? 0) >= 24, `spawnedVoronoiChunks=${endM3?.spawnedVoronoiChunks}`);
  assertCheck(checks, 'exposedRebarCount > 0', (endM3?.exposedRebarCount ?? 0) > 0, `exposedRebarCount=${endM3?.exposedRebarCount}`);
  assertCheck(checks, 'heatedSteelSevered >= 1', (endM3?.heatedSteelSevered ?? 0) >= 1, `heatedSteelSevered=${endM3?.heatedSteelSevered}`);
  assertCheck(checks, 'glassCracked + glassPartial + glassBroken >= 10', glassAffected >= 10, `affected=${glassAffected} (cracked=${endM3?.glassCracked}, partial=${endM3?.glassPartial}, broken=${endM3?.glassBroken})`);
  assertCheck(checks, 'debrisActive >= 300', (endM3?.debrisActive ?? 0) >= 300 || peakDebris >= 300, `end=${endM3?.debrisActive}, postSweep=${postSweepM3?.debrisActive}, mid=${midM3?.debrisActive}`);
  assertCheck(checks, 'floatingStandingPieces === 0', (endHero?.floatingStandingPieces ?? -1) === 0, `floatingStandingPieces=${endHero?.floatingStandingPieces}, standingCount=${endHero?.standingCount}`);

  const passed = checks.every((c) => c.pass);
  return {
    name: 'Suite 2 — Material-Specific Thermal Beam Sweep',
    passed,
    sweepRes,
    midM3,
    postSweepM3,
    endM3,
    endHero,
    endStats,
    endAudit,
    screenshots: [shot2, shot3],
    errors: errReport.allErrors,
    warnings: errReport.consoleWarnings,
    checks,
  };
}

async function runSuite3(page) {
  console.log('\n=== Suite 3: Mid-Height Collapse + Voronoi Chipping + 3-Stage Glass + Crush-Down @ 60 FPS ===');

  const loadRes = await page.evaluate('window.__sandbox.loadHeroBuilding()', 45);
  console.log(`  reloaded Hero Building => bodies=${loadRes.bodyCount}, bonds=${loadRes.bondCount}, standingStable=${loadRes.standingStable}`);
  await waitFrames(page, 2, 30);

  // Trigger mid-height core blast.
  const blastRes = await page.evaluate('window.__sandbox.blastHero(0, 0, 25, 12, 26)', 30);
  console.log(`  blastHero(0, 0, 25, 12, 26) => ${JSON.stringify(blastRes)}`);

  await waitFrames(page, 1, 30);
  const immediateHero = await page.evaluate('window.__sandbox.getHeroState()', 30);
  const immediateM3 = await getM3Stats(page);
  console.log(`  immediate post-blast (+1 frame): heroState=${JSON.stringify(immediateHero)}`);
  console.log(`  immediate m3Stats=${JSON.stringify(immediateM3)}`);

  // Phase 1: ~1.6 s free-running into mid-collapse.
  const phase1 = await measureFreeRun(page, 1_600, 800, 45);
  const midHero = await page.evaluate('window.__sandbox.getHeroState()', 30);
  const midM3 = await getM3Stats(page);
  const shot4 = await pngShot(page, 'm3-04-mid-shatter-collapse.png');
  console.log(
    `  mid-collapse (~1.6s): frames=${phase1.frameMs.length}, median=${summarizeMs(phase1.frameMs).median}ms, heroState=${JSON.stringify(midHero)}`
  );
  console.log(`  mid m3Stats: ${JSON.stringify(midM3)}`);

  // Phase 2: remaining ~4.4 s free-running (total 6.0 s collapse & 60 FPS proof).
  const phase2 = await measureFreeRun(page, 4_400, 1_000, 60);
  const endHero = await page.evaluate('window.__sandbox.getHeroState()', 30);
  const endM3 = await getM3Stats(page);
  const endAudit = await page.evaluate('window.__sandbox.auditFloating()', 45);
  const endStats = phase2.endStats;
  const shot5 = await pngShot(page, 'm3-05-crushdown-settled.png');

  // Combine frame times across both free-running segments (excluding the single resume tick after PNG capture).
  const combinedFrameMs = [...phase1.frameMs, ...phase2.frameMs.slice(1)];
  const combinedGpuSamples = [...phase1.gpuSamples, ...phase2.gpuSamples];
  const frameStats = summarizeMs(combinedFrameMs);
  const gpuStats = summarizeMs(combinedGpuSamples);

  console.log(
    `  6s free-run: ${frameStats.count} frames | frameMs median=${frameStats.median}ms p95=${frameStats.p95}ms worst=${frameStats.worst}ms (~${(1000 / frameStats.median).toFixed(1)} fps) | gpuPhysicsMs median=${gpuStats.median}ms worst=${gpuStats.worst}ms`
  );
  console.log(`  end m3Stats: ${JSON.stringify(endM3)}`);
  console.log(`  end heroState: ${JSON.stringify(endHero)}`);
  console.log(`  end audit: ${JSON.stringify(endAudit)}`);

  const pageWentHidden = await page.evaluate('Boolean(window.__hidden)', 15);
  const errReport = await collectErrors(page);
  if (errReport.consoleWarnings.length) {
    console.log(`  warnings (${errReport.consoleWarnings.length}): ${errReport.consoleWarnings.slice(0, 3).join(' | ')}`);
  }

  const endMultiStageGlass = (endM3?.glassCracked ?? 0) + (endM3?.glassPartial ?? 0);
  const midMultiStageGlass = (midM3?.glassCracked ?? 0) + (midM3?.glassPartial ?? 0);
  const peakDebris = Math.max(midM3?.debrisActive ?? 0, endM3?.debrisActive ?? 0);

  const checks = [];
  assertCheck(checks, 'errors.length === 0', errReport.allErrors.length === 0, `${errReport.allErrors.length} error(s)${errReport.allErrors.length ? ': ' + errReport.allErrors[0] : ''}`);
  assertCheck(checks, 'page stayed visible', !pageWentHidden, `hidden=${pageWentHidden}`);
  assertCheck(checks, 'nanBodies === 0', (endAudit?.nanBodies ?? -1) === 0 && (endStats?.nanCount ?? -1) === 0, `auditNan=${endAudit?.nanBodies}, solverNan=${endStats?.nanCount}`);
  assertCheck(checks, 'spawnedVoronoiChunks >= 40', (endM3?.spawnedVoronoiChunks ?? 0) >= 40, `spawnedVoronoiChunks=${endM3?.spawnedVoronoiChunks}, fracturedPieces=${endM3?.fracturedPieces}`);
  assertCheck(checks, 'exposedRebarCount > 0', (endM3?.exposedRebarCount ?? 0) > 0, `exposedRebarCount=${endM3?.exposedRebarCount}`);
  assertCheck(checks, 'glassBroken >= 50', (endM3?.glassBroken ?? 0) >= 50, `glassBroken=${endM3?.glassBroken}/${endM3?.glassTotal}`);
  assertCheck(checks, 'glassCracked + glassPartial > 0 (multi-stage glass)', endMultiStageGlass > 0, `end(cracked=${endM3?.glassCracked}, partial=${endM3?.glassPartial}) | mid(cracked=${midM3?.glassCracked}, partial=${midM3?.glassPartial}, totalMid=${midMultiStageGlass})`);
  assertCheck(checks, 'debrisActive >= 1000', (endM3?.debrisActive ?? 0) >= 1000 || peakDebris >= 1000, `end=${endM3?.debrisActive}, mid=${midM3?.debrisActive}`);
  assertCheck(checks, 'crushedLowerStoreys >= 1', (endM3?.crushedLowerStoreys ?? 0) >= 1, `crushedLowerStoreys=${endM3?.crushedLowerStoreys}`);
  assertCheck(checks, 'floatingStandingPieces === 0', (endHero?.floatingStandingPieces ?? -1) === 0, `floatingStandingPieces=${endHero?.floatingStandingPieces}, standingCount=${endHero?.standingCount}`);
  assertCheck(
    checks,
    'no orphaned static Voronoi chunks (staticCount <= standingCount)',
    (endStats?.staticCount ?? Infinity) <= (endHero?.standingCount ?? -1),
    `solverStatic=${endStats?.staticCount}, standingCount=${endHero?.standingCount}`
  );
  assertCheck(checks, 'floatingSleeping === 0', (endAudit?.floatingSleeping ?? -1) === 0, `floatingSleeping=${endAudit?.floatingSleeping}, sleeping=${endAudit?.sleeping}/${endAudit?.totalDynamic}, worstFloatGap=${Number(endAudit?.worstFloatGap ?? 0).toFixed(3)}m`);
  assertCheck(checks, 'median frame time <= 18.5 ms (60 fps)', Number.isFinite(frameStats.median) && frameStats.median <= 18.5 && frameStats.count >= 180, `median=${frameStats.median}ms, p95=${frameStats.p95}ms, worst=${frameStats.worst}ms, frames=${frameStats.count}, gpuMedian=${gpuStats.median}ms`);

  const passed = checks.every((c) => c.pass);
  return {
    name: 'Suite 3 — Mid-Height Collapse + Voronoi Chipping + 3-Stage Glass + Crush-Down @ 60 FPS',
    passed,
    loadRes,
    blastRes,
    immediateHero,
    immediateM3,
    midHero,
    midM3,
    endHero,
    endM3,
    endStats,
    endAudit,
    frameStats,
    gpuStats,
    screenshots: [shot4, shot5],
    errors: errReport.allErrors,
    warnings: errReport.consoleWarnings,
    checks,
  };
}

needMemory(3);
async function startServer(preferredPort) {
  let p = preferredPort;
  for (let attempt = 0; attempt < 8; attempt++, p++) {
    try {
      return await serve(p);
    } catch (err) {
      const code = err && typeof err === 'object' ? err.code : '';
      if ((code === 'EACCES' || code === 'EADDRINUSE') && attempt < 7) {
        console.log(`[port] 127.0.0.1:${p} unavailable (${code}), trying ${p + 1}...`);
        continue;
      }
      throw err;
    }
  }
  throw new Error(`Could not bind Vite dev server starting at port ${preferredPort}`);
}

const server = await startServer(port);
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

const jsonPath = resolve(outDir, 'm3-verify.json');
writeFileSync(jsonPath, JSON.stringify(report, null, 2));

console.log('\n================ MILESTONE 3 VERIFICATION SUMMARY ================');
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
