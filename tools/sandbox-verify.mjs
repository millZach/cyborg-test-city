// Milestone 1 GPU verification and proof-runner for the WebGPU AVBD sandbox.
// Launches headless Edge with the NVIDIA WebGPU adapter via ./browser.mjs, runs:
//   Suite A — Crater & Zero-Floating Proof (?scene=drop2k&sleepTint=1)
//   Suite B — 10,000 Mixed OBB + Voronoi Hull Stress & 60 FPS Proof (?scene=drop10k)
// Captures PNG screenshots, checks every assertion, prints human + JSON summaries,
// and exits non-zero on any failure.
//
// Usage:
//   node tools/sandbox-verify.mjs
//   node tools/sandbox-verify.mjs --out-dir "C:/path/to/screenshots"
//   node tools/sandbox-verify.mjs --suite a
//   node tools/sandbox-verify.mjs --suite b --windowed
import { mkdirSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { args, CAPTURES, flag, launch, needGpu, needMemory, serve } from './browser.mjs';

const port = Number(flag('port', 5355));
const outDir = resolve(flag('out-dir', resolve(CAPTURES, 'sandbox')));
const suiteArg = (flag('suite', 'all') || 'all').toLowerCase();
const windowed = args.includes('--windowed');
const runA = suiteArg === 'all' || suiteArg === 'a';
const runB = suiteArg === 'all' || suiteArg === 'b';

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
  const sandboxErrors = (await page.evaluate('Array.isArray(window.__sandbox?.errors) ? [...window.__sandbox.errors] : []', 20).catch(() => [])) ?? [];
  const rawProblems = page.problems();
  const consoleErrors = rawProblems.filter((m) => m.startsWith('error:') || m.startsWith('EXCEPTION'));
  const consoleWarnings = rawProblems.filter((m) => m.startsWith('warning:'));
  const allErrors = [...new Set([...sandboxErrors, ...consoleErrors])];
  return { sandboxErrors, consoleErrors, consoleWarnings, allErrors };
}

async function openSandbox(page, url, timeoutSec = 120) {
  await page.goto(url);
  await page.until('Boolean(window.__sandbox)', timeoutSec);
  await page.evaluate('Promise.resolve(window.__sandbox.ready)', timeoutSec);
  const adapter = await page.evaluate('window.__sandbox.adapter', 30);
  if (!adapter) throw new Error(`window.__sandbox.adapter is missing on ${url}`);
  needGpu(adapter);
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

function assertCheck(checks, name, pass, detail) {
  checks.push({ name, pass: Boolean(pass), detail });
  const tag = pass ? 'PASS' : 'FAIL';
  console.log(`  [${tag}] ${name}: ${detail}`);
}

async function runSuiteA(page, baseUrl) {
  console.log('\n=== Suite A: Crater & Zero-Floating Proof (drop2k, sleepTint=1) ===');
  const url = `${baseUrl}sandbox.html?scene=drop2k&sleepTint=1`;
  const adapter = await openSandbox(page, url);
  console.log(`  adapter: ${adapter.vendor} | ${adapter.architecture} | ${adapter.description} (fallback=${Boolean(adapter.fallback)})`);

  // 1. Wait for 2,000 bodies to fall and >85% dynamic bodies to sleep (safety timeout 30s).
  const settleTimeoutMs = 30_000;
  const minDropMs = 1_500;
  const tStart = Date.now();
  let preCraterStats = null;
  let preSleepRatio = 0;
  let lastLog = 0;

  while (Date.now() - tStart < settleTimeoutMs) {
    await sleep(350);
    preCraterStats = await page.evaluate('window.__sandbox.getStats()', 25);
    const dynamicCount = Math.max(0, (preCraterStats.bodyCount ?? 0) - (preCraterStats.staticCount ?? 0));
    preSleepRatio = dynamicCount > 0 ? (preCraterStats.sleepingCount ?? 0) / dynamicCount : 0;
    const elapsed = Date.now() - tStart;
    if (elapsed - lastLog >= 2000) {
      lastLog = elapsed;
      console.log(
        `  [settle ${(elapsed / 1000).toFixed(1)}s] bodies=${preCraterStats.bodyCount} active=${preCraterStats.activeCount} sleeping=${preCraterStats.sleepingCount} (${(preSleepRatio * 100).toFixed(1)}%) contacts=${preCraterStats.contactCount} gpu=${Number(preCraterStats.gpuPhysicsMs ?? 0).toFixed(2)}ms`
      );
    }
    if (elapsed >= minDropMs && dynamicCount >= 1800 && preSleepRatio > 0.85) {
      break;
    }
  }
  const initialSettleSec = Number(((Date.now() - tStart) / 1000).toFixed(2));
  const preAudit = await page.evaluate('window.__sandbox.auditFloating()', 30);
  console.log(
    `  pre-crater settled in ${initialSettleSec}s: sleeping=${preCraterStats.sleepingCount}/${preCraterStats.bodyCount - preCraterStats.staticCount} (${(preSleepRatio * 100).toFixed(1)}%), preAudit=${JSON.stringify(preAudit)}`
  );

  // 2. Capture screenshot 1: settled sleeping pile.
  const shot1 = await pngShot(page, 'm1-01-sleeping-pile.png');

  // 3. Carve 3D crater (radius = 10, depth = 4.5) directly underneath the sleeping pile.
  const crater = await page.evaluate('window.__sandbox.carveCrater(0, 0, 10, 4.5)', 30);
  console.log(`  carveCrater(0, 0, 10, 4.5) => ${JSON.stringify(crater)}`);

  // Step 2 frames and immediately inspect active count to verify instant wake!
  await waitFrames(page, 2, 30);
  const immediateWakeStats = await page.evaluate('window.__sandbox.getStats()', 25);
  const wokeDelta = (immediateWakeStats.activeCount ?? 0) - (preCraterStats.activeCount ?? 0);
  console.log(
    `  immediate post-carve (+2 frames): active=${immediateWakeStats.activeCount} (delta=${wokeDelta >= 0 ? '+' : ''}${wokeDelta}), sleeping=${immediateWakeStats.sleepingCount}, bodies=${immediateWakeStats.bodyCount}`
  );

  // 4. Wait ~0.35 s (18 more frames -> 20 frames total since carve) and capture screenshot 2.
  await waitFrames(page, 18, 45);
  const midCollapseStats = await page.evaluate('window.__sandbox.getStats()', 25);
  const shot2 = await pngShot(page, 'm1-02-crater-collapse.png');
  console.log(
    `  mid-collapse (+20 frames): active=${midCollapseStats.activeCount}, sleeping=${midCollapseStats.sleepingCount}, contacts=${midCollapseStats.contactCount}, gpu=${Number(midCollapseStats.gpuPhysicsMs ?? 0).toFixed(2)}ms`
  );

  // 5. Let the collapsed pile settle (~3.5s minimum, up to 16s for high sleep ratio), audit, and capture screenshot 3.
  const tCollapseStart = Date.now();
  await sleep(3_500);
  let postSettleStats = await page.evaluate('window.__sandbox.getStats()', 25);
  let postSleepRatio = 0;
  const maxCollapseSettleMs = 16_000;
  while (Date.now() - tCollapseStart < maxCollapseSettleMs) {
    const dyn = Math.max(0, (postSettleStats.bodyCount ?? 0) - (postSettleStats.staticCount ?? 0));
    postSleepRatio = dyn > 0 ? (postSettleStats.sleepingCount ?? 0) / dyn : 0;
    if (postSleepRatio > 0.80) break;
    await sleep(400);
    postSettleStats = await page.evaluate('window.__sandbox.getStats()', 25);
  }
  const collapseSettleSec = Number(((Date.now() - tCollapseStart) / 1000).toFixed(2));
  const postAudit = await page.evaluate('window.__sandbox.auditFloating()', 30);
  const shot3 = await pngShot(page, 'm1-03-crater-settled.png');
  console.log(
    `  post-crater settled in ${collapseSettleSec}s: active=${postSettleStats.activeCount}, sleeping=${postSettleStats.sleepingCount} (${(postSleepRatio * 100).toFixed(1)}%), postAudit=${JSON.stringify(postAudit)}`
  );

  const pageWentHidden = await page.evaluate('Boolean(window.__hidden)', 15);
  const errReport = await collectErrors(page);
  if (errReport.consoleWarnings.length) {
    console.log(`  warnings (${errReport.consoleWarnings.length}): ${errReport.consoleWarnings.slice(0, 3).join(' | ')}`);
  }

  // Determine lowest settled chunk Z (prefer body audit minBodyZ, fallback to audit minZ).
  const bodyMinZ =
    typeof postAudit?.minBodyZ === 'number'
      ? postAudit.minBodyZ
      : typeof postAudit?.minZ === 'number'
        ? postAudit.minZ
        : null;

  // 6. Suite A Assertions
  const checks = [];
  assertCheck(checks, 'errors.length === 0', errReport.allErrors.length === 0, `${errReport.allErrors.length} error(s)${errReport.allErrors.length ? ': ' + errReport.allErrors[0] : ''}`);
  assertCheck(checks, 'page stayed visible', !pageWentHidden, `hidden=${pageWentHidden}`);
  assertCheck(checks, 'initial pile settled >85% sleeping', preSleepRatio > 0.85, `${(preSleepRatio * 100).toFixed(1)}% sleeping in ${initialSettleSec}s`);
  assertCheck(checks, 'crater carved to depth < -3.0 m with slabs', (crater?.minZ ?? 0) < -3.0 && (crater?.slabCount ?? 0) > 0, `crater.minZ=${crater?.minZ?.toFixed?.(2) ?? crater?.minZ}, slabs=${crater?.slabCount}`);
  assertCheck(
    checks,
    'chunks woke immediately on crater carve',
    wokeDelta >= 50 && (immediateWakeStats.activeCount ?? 0) >= 50,
    `active ${preCraterStats.activeCount} -> ${immediateWakeStats.activeCount} (delta +${wokeDelta})`
  );
  assertCheck(
    checks,
    'nanBodies === 0',
    (preAudit?.nanBodies ?? -1) === 0 && (postAudit?.nanBodies ?? -1) === 0 && (postSettleStats?.nanCount ?? -1) === 0,
    `pre=${preAudit?.nanBodies}, post=${postAudit?.nanBodies}, solverNan=${postSettleStats?.nanCount}`
  );
  assertCheck(
    checks,
    'floatingSleeping === 0 (non-empty sleeping set)',
    (postAudit?.sleeping ?? 0) > 0 && (postAudit?.floatingSleeping ?? -1) === 0,
    `floatingSleeping=${postAudit?.floatingSleeping}, sleeping=${postAudit?.sleeping}/${postAudit?.totalDynamic}, worstFloatGap=${Number(postAudit?.worstFloatGap ?? 0).toFixed(3)}m`
  );
  assertCheck(
    checks,
    'chunks settled inside crater (minZ < -2.0)',
    bodyMinZ !== null ? bodyMinZ < -2.0 : (crater?.minZ ?? 0) < -2.0,
    bodyMinZ !== null
      ? `minBodyZ=${bodyMinZ.toFixed(2)}m, inCraterCount=${postAudit?.inCraterCount ?? 'n/a'}, crater.minZ=${crater?.minZ?.toFixed?.(2)}`
      : `WARNING: auditFloating() missing minBodyZ (crater.minZ=${crater?.minZ?.toFixed?.(2)})`
  );

  const passed = checks.every((c) => c.pass);
  return {
    name: 'Suite A — Crater & Zero-Floating Proof',
    passed,
    adapter,
    initialSettleSec,
    collapseSettleSec,
    preSleepRatio: Number(preSleepRatio.toFixed(4)),
    postSleepRatio: Number(postSleepRatio.toFixed(4)),
    preCraterStats,
    crater,
    immediateWakeStats,
    wokeDelta,
    midCollapseStats,
    postSettleStats,
    preAudit,
    postAudit,
    bodyMinZ,
    screenshots: [shot1, shot2, shot3],
    errors: errReport.allErrors,
    warnings: errReport.consoleWarnings,
    checks,
  };
}

async function runSuiteB(page, baseUrl) {
  console.log('\n=== Suite B: 10,000 Mixed OBB + Voronoi Hull Stress & 60 FPS Proof (drop10k) ===');
  const url = `${baseUrl}sandbox.html?scene=drop10k`;
  const adapter = await openSandbox(page, url);
  console.log(`  adapter: ${adapter.vendor} | ${adapter.architecture} | ${adapter.description} (fallback=${Boolean(adapter.fallback)})`);

  const initialStats = await page.evaluate('window.__sandbox.getStats()', 30);
  console.log(`  initial: bodies=${initialStats.bodyCount} active=${initialStats.activeCount} static=${initialStats.staticCount}`);

  // Run free-running for 6.0 seconds measuring actual rAF frame times without interfering GPU readbacks.
  const durationMs = 6_000;
  const timing = await page.evaluate(
    `(async () => {
      const frameMs = [];
      const gpuSamples = [];
      let last = performance.now();
      const start = last;
      let nextSampleAt = start + 1500;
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
            nextSampleAt = now + 1500;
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
        historyTail: Array.isArray(endStats?.frameMsHistory) ? endStats.frameMsHistory : [],
      };
    })()`,
    60
  );

  const frameStats = summarizeMs(timing.frameMs);
  const gpuStats = summarizeMs(timing.gpuSamples);
  const endStats = timing.endStats;

  console.log(
    `  6s free-run: ${frameStats.count} frames | frameMs median=${frameStats.median}ms p95=${frameStats.p95}ms worst=${frameStats.worst}ms (~${(1000 / frameStats.median).toFixed(1)} fps) | gpuPhysicsMs median=${gpuStats.median}ms worst=${gpuStats.worst}ms | end bodies=${endStats.bodyCount} active=${endStats.activeCount} sleeping=${endStats.sleepingCount} contacts=${endStats.contactCount}`
  );

  // Capture screenshot 4 AFTER the timing window so capture does not bias frame timings.
  const shot4 = await pngShot(page, 'm1-04-10k-pile.png');

  // Audit 10k bodies for NaNs, stability, and ground integrity.
  const audit10k = await page.evaluate('window.__sandbox.auditFloating()', 45);
  console.log(`  10k audit: ${JSON.stringify(audit10k)}`);

  const pageWentHidden = await page.evaluate('Boolean(window.__hidden)', 15);
  const errReport = await collectErrors(page);
  if (errReport.consoleWarnings.length) {
    console.log(`  warnings (${errReport.consoleWarnings.length}): ${errReport.consoleWarnings.slice(0, 3).join(' | ')}`);
  }

  const maxBodyZ = typeof audit10k?.maxBodyZ === 'number' ? audit10k.maxBodyZ : null;
  const maxBodyDist = typeof audit10k?.maxBodyDist === 'number' ? audit10k.maxBodyDist : null;
  const noExplosion =
    (audit10k?.nanBodies ?? -1) === 0 &&
    (maxBodyZ === null || maxBodyZ < 250) &&
    (maxBodyDist === null || maxBodyDist < 500) &&
    (audit10k?.belowGround ?? 0) < Math.max(50, (endStats.bodyCount ?? 10000) * 0.02);

  const checks = [];
  assertCheck(checks, 'errors.length === 0', errReport.allErrors.length === 0, `${errReport.allErrors.length} error(s)${errReport.allErrors.length ? ': ' + errReport.allErrors[0] : ''}`);
  assertCheck(checks, 'page stayed visible', !pageWentHidden, `hidden=${pageWentHidden}`);
  assertCheck(checks, 'bodyCount >= 10,000', (endStats.bodyCount ?? 0) >= 10_000, `bodyCount=${endStats.bodyCount}`);
  assertCheck(checks, 'nanBodies === 0', (audit10k?.nanBodies ?? -1) === 0 && (endStats.nanCount ?? -1) === 0, `auditNan=${audit10k?.nanBodies}, solverNan=${endStats.nanCount}`);
  assertCheck(checks, 'median frame time <= 18.5 ms (60 fps)', Number.isFinite(frameStats.median) && frameStats.median <= 18.5 && frameStats.count >= 180, `median=${frameStats.median}ms, p95=${frameStats.p95}ms, worst=${frameStats.worst}ms, frames=${frameStats.count}`);
  assertCheck(
    checks,
    '10k bodies colliding/stacking cleanly without exploding',
    noExplosion && ((endStats.contactCount ?? 0) > 0 || (endStats.sleepingCount ?? 0) > 0),
    `contacts=${endStats.contactCount}, sleeping=${endStats.sleepingCount}, belowGround=${audit10k?.belowGround}, maxBodyZ=${maxBodyZ ?? 'n/a'}, maxBodyDist=${maxBodyDist ?? 'n/a'}`
  );

  const passed = checks.every((c) => c.pass);
  return {
    name: 'Suite B — 10,000 Body Stress & 60 FPS Proof',
    passed,
    adapter,
    elapsedMs: Number(timing.elapsedMs.toFixed(1)),
    frameStats,
    gpuStats,
    initialStats,
    endStats,
    audit10k,
    screenshots: [shot4],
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
  if (runA) {
    report.suites.suiteA = await runSuiteA(page, server.url);
  }
  if (runB) {
    report.suites.suiteB = await runSuiteB(page, server.url);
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

const jsonPath = resolve(outDir, 'sandbox-verify.json');
writeFileSync(jsonPath, JSON.stringify(report, null, 2));

console.log('\n================ MILESTONE 1 VERIFICATION SUMMARY ================');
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
