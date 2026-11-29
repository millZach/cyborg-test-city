// Milestone 4 real-GPU verification and proof-runner for:
//   - Multi-part GPU-bonded parked cars (chain explosions, detached hood/doors/wheels, burnt wrecks)
//   - Plastically bending steel street lamp posts (ductile GPU bonds)
//   - Occluded expanding shockwaves & dynamic orange explosion point lights
//   - Shared GPU coarse 3D fluid grid (blazing fireballs -> black soot smoke & pyroclastic dust surges)
//   - Deep-pile rubble compaction into the deformable heightfield with 0 floating @ 60 FPS
//
// Launches headless Edge with the NVIDIA WebGPU adapter via ./browser.mjs, runs:
//   Suite 1 — Parked Car Chain Explosion, Occluded Shockwave & GPU Fluid Fireballs/Black Smoke
//   Suite 2 — Hero Building Collapse onto Cars, Bending Lamp Posts, Pyroclastic Dust Surge & Deep-Pile Compaction @ 60 FPS
// Captures 5 PNG screenshots, checks every assertion, prints human + JSON summaries,
// and exits non-zero on any failure.
//
// Usage:
//   node tools/m4-verify.mjs
//   node tools/m4-verify.mjs --out-dir "C:/path/to/screenshots"
//   node tools/m4-verify.mjs --suite 1
//   node tools/m4-verify.mjs --suite 2 --windowed
import { mkdirSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { args, CAPTURES, flag, launch, needGpu, needMemory, serve } from './browser.mjs';

const port = Number(flag('port', 5359));
const outDir = resolve(flag('out-dir', resolve(CAPTURES, 'm4')));
const suiteArg = (flag('suite', 'all') || 'all').toLowerCase();
const windowed = args.includes('--windowed');
const run1 = suiteArg === 'all' || suiteArg === '1';
const run2 = suiteArg === 'all' || suiteArg === '2';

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
 * and periodically sampling `gpuPhysicsMs`, `fluidGpuMs`, and `fluidActivePuffs`
 * without blocking every frame.
 */
async function measureFreeRun(page, durationMs, sampleIntervalMs = 500, timeoutSec = 60) {
  return page.evaluate(
    `(async () => {
      const frameMs = [];
      const gpuSamples = [];
      const fluidGpuSamples = [];
      const puffSamples = [];
      let last = performance.now();
      const start = last;
      let nextSampleAt = start + ${sampleIntervalMs};
      let sampleInFlight = false;

      const sampleNow = () => {
        const m4 = typeof window.__sandbox?.getM4Stats === 'function' ? window.__sandbox.getM4Stats() : null;
        if (m4) {
          if (Number.isFinite(m4.fluidGpuMs)) fluidGpuSamples.push(m4.fluidGpuMs);
          if (Number.isFinite(m4.fluidActivePuffs)) puffSamples.push(m4.fluidActivePuffs);
        }
        return Promise.resolve(window.__sandbox.getStats())
          .then((s) => {
            if (s && Number.isFinite(s.gpuPhysicsMs)) gpuSamples.push(s.gpuPhysicsMs);
          })
          .catch(() => {});
      };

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
            sampleNow().finally(() => { sampleInFlight = false; });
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
      const endM4 = typeof window.__sandbox?.getM4Stats === 'function' ? window.__sandbox.getM4Stats() : null;
      if (endM4) {
        if (Number.isFinite(endM4.fluidGpuMs)) fluidGpuSamples.push(endM4.fluidGpuMs);
        if (Number.isFinite(endM4.fluidActivePuffs)) puffSamples.push(endM4.fluidActivePuffs);
      }
      return {
        elapsedMs: performance.now() - start,
        frameMs,
        gpuSamples,
        fluidGpuSamples,
        puffSamples,
        endStats,
        endM4,
      };
    })()`,
    timeoutSec
  );
}

async function getM3Stats(page) {
  return page.evaluate('window.__sandbox.getM3Stats()', 30);
}

async function getM4Stats(page) {
  return page.evaluate('window.__sandbox.getM4Stats()', 30);
}

function assertCheck(checks, name, pass, detail) {
  checks.push({ name, pass: Boolean(pass), detail });
  const tag = pass ? 'PASS' : 'FAIL';
  console.log(`  [${tag}] ${name}: ${detail}`);
}

async function runSuite1(page, adapter) {
  console.log('\n=== Suite 1: Parked Car Chain Explosion, Occluded Shockwave & GPU Fluid Fireballs/Black Smoke ===');
  console.log(`  adapter: ${adapter.vendor} | ${adapter.architecture} | ${adapter.description} (fallback=${Boolean(adapter.fallback)})`);

  const loadRes = await page.evaluate('window.__sandbox.loadHeroBuilding()', 45);
  console.log(`  loadHeroBuilding() => ${JSON.stringify(loadRes)}`);
  await waitFrames(page, 2, 30);

  const initM4 = await getM4Stats(page);
  console.log(`  initial m4Stats: ${JSON.stringify(initM4)}`);

  // Frame the parked car row along the front -Y street & building base cleanly for the fireball shot.
  await page.evaluate('window.__sandbox.setCamera([24, -36, 13], [-1, -10, 5])', 15);
  await waitFrames(page, 2, 30);

  // Detonate car 0 to kick off the chain reaction.
  await page.evaluate('window.__sandbox.detonateCar(0)', 15);

  // ~0.35 s into detonation: blazing orange fluid fireball, sparks, blown-off hood/doors/wheels, dynamic orange light!
  const seg1 = await measureFreeRun(page, 350, 150, 30);
  const fireballM4 = await getM4Stats(page);
  const shot1 = await pngShot(page, 'm4-01-car-fireball.png');
  console.log(`  t=+0.35s m4Stats: ${JSON.stringify(fireballM4)}`);

  // Pull slightly wider so adjacent chain-exploding cars and rolling black smoke billowing around the tower are framed.
  await page.evaluate('window.__sandbox.setCamera([38, -46, 20], [1, -8, 10])', 15);

  // Run another ~1.45 s (total ~1.8 s): chain-detonating cars & thick black soot smoke billowing around the skyscraper.
  const seg2 = await measureFreeRun(page, 1_450, 400, 45);
  const chainM4 = await getM4Stats(page);
  const shot2 = await pngShot(page, 'm4-02-car-chain-smoke.png');
  console.log(`  t=+1.80s m4Stats: ${JSON.stringify(chainM4)}`);

  // Run remaining ~1.70 s (total ~3.5 s free-running).
  const seg3 = await measureFreeRun(page, 1_700, 450, 45);

  const endM4 = await getM4Stats(page);
  const endM3 = await getM3Stats(page);
  const endHero = await page.evaluate('window.__sandbox.getHeroState()', 30);
  const endAudit = await page.evaluate('window.__sandbox.auditFloating()', 45);
  const endStats = seg3.endStats;

  // Combine frame timings across free-running segments (skip single post-screenshot resume frame).
  const combinedFrameMs = [...seg1.frameMs, ...seg2.frameMs.slice(1), ...seg3.frameMs.slice(1)];
  const combinedGpuMs = [...seg1.gpuSamples, ...seg2.gpuSamples, ...seg3.gpuSamples];
  const combinedFluidGpuMs = [...seg1.fluidGpuSamples, ...seg2.fluidGpuSamples, ...seg3.fluidGpuSamples];
  const allPuffs = [
    ...seg1.puffSamples,
    ...seg2.puffSamples,
    ...seg3.puffSamples,
    fireballM4?.fluidActivePuffs ?? 0,
    chainM4?.fluidActivePuffs ?? 0,
    endM4?.fluidActivePuffs ?? 0,
  ].filter((v) => Number.isFinite(v));

  const frameStats = summarizeMs(combinedFrameMs);
  const gpuStats = summarizeMs(combinedGpuMs);
  const fluidGpuStats = summarizeMs(combinedFluidGpuMs);
  const peakFluidPuffs = allPuffs.length ? Math.max(...allPuffs) : 0;

  console.log(
    `  3.5s car chain: ${frameStats.count} frames | frameMs median=${frameStats.median}ms p95=${frameStats.p95}ms worst=${frameStats.worst}ms (~${(1000 / frameStats.median).toFixed(1)} fps) | physicsGpu=${gpuStats.median}ms | fluidGpu=${fluidGpuStats.median}ms`
  );
  console.log(`  end m4Stats: ${JSON.stringify(endM4)}`);
  console.log(`  end m3Stats: ${JSON.stringify(endM3)}`);
  console.log(`  end heroState: ${JSON.stringify(endHero)}`);
  console.log(`  end audit: ${JSON.stringify(endAudit)}`);

  const pageWentHidden = await page.evaluate('Boolean(window.__hidden)', 15);
  const errReport = await collectErrors(page);
  if (errReport.consoleWarnings.length) {
    console.log(`  warnings (${errReport.consoleWarnings.length}): ${errReport.consoleWarnings.slice(0, 3).join(' | ')}`);
  }

  const glassAffected = (endM3?.glassCracked ?? 0) + (endM3?.glassPartial ?? 0) + (endM3?.glassBroken ?? 0);
  const effectiveFluidGpuMs = Number.isFinite(fluidGpuStats.median) ? fluidGpuStats.median : (endM4?.fluidGpuMs ?? NaN);

  const checks = [];
  assertCheck(checks, 'errors.length === 0', errReport.allErrors.length === 0, `${errReport.allErrors.length} error(s)${errReport.allErrors.length ? ': ' + errReport.allErrors[0] : ''}`);
  assertCheck(checks, 'page stayed visible', !pageWentHidden, `hidden=${pageWentHidden}`);
  assertCheck(checks, 'NVIDIA hardware adapter (fallback === false)', adapter.fallback === false && /nvidia/i.test(adapter.vendor), `${adapter.vendor} (${adapter.architecture}), fallback=${adapter.fallback}`);
  assertCheck(checks, 'nanBodies === 0', (endAudit?.nanBodies ?? -1) === 0 && (endStats?.nanCount ?? -1) === 0, `auditNan=${endAudit?.nanBodies}, solverNan=${endStats?.nanCount}`);
  assertCheck(checks, 'carsTotal >= 8', (initM4?.carsTotal ?? 0) >= 8, `carsTotal=${initM4?.carsTotal}`);
  assertCheck(checks, 'lampPostsTotal >= 6', (initM4?.lampPostsTotal ?? 0) >= 6, `lampPostsTotal=${initM4?.lampPostsTotal}`);
  assertCheck(checks, 'carsExploded >= 3', (endM4?.carsExploded ?? 0) >= 3, `carsExploded=${endM4?.carsExploded}/${endM4?.carsTotal}`);
  assertCheck(checks, 'carsChainExploded >= 2', (endM4?.carsChainExploded ?? 0) >= 2, `carsChainExploded=${endM4?.carsChainExploded}`);
  assertCheck(checks, 'carPartsDetached >= 10', (endM4?.carPartsDetached ?? 0) >= 10, `carPartsDetached=${endM4?.carPartsDetached}`);
  assertCheck(checks, 'fluidActivePuffs >= 250', (endM4?.fluidActivePuffs ?? 0) >= 250 || peakFluidPuffs >= 250, `end=${endM4?.fluidActivePuffs}, peak=${peakFluidPuffs}, t0.35s=${fireballM4?.fluidActivePuffs}, t1.8s=${chainM4?.fluidActivePuffs}`);
  assertCheck(checks, 'fluidGpuMs < 4.0', Number.isFinite(effectiveFluidGpuMs) && effectiveFluidGpuMs < 4.0, `median=${fluidGpuStats.median}ms, worst=${fluidGpuStats.worst}ms, end=${endM4?.fluidGpuMs}ms`);
  assertCheck(checks, 'occludedBlastsCount >= 1', (endM4?.occludedBlastsCount ?? 0) >= 1, `occludedBlastsCount=${endM4?.occludedBlastsCount}`);
  assertCheck(checks, 'glassCracked + glassPartial + glassBroken >= 5', glassAffected >= 5, `affected=${glassAffected} (cracked=${endM3?.glassCracked}, partial=${endM3?.glassPartial}, broken=${endM3?.glassBroken})`);
  assertCheck(checks, 'floatingStandingPieces === 0', (endHero?.floatingStandingPieces ?? -1) === 0, `floatingStandingPieces=${endHero?.floatingStandingPieces}, standingCount=${endHero?.standingCount}`);
  assertCheck(checks, 'median frame time <= 18.5 ms (60 fps)', Number.isFinite(frameStats.median) && frameStats.median <= 18.5 && frameStats.count >= 100, `median=${frameStats.median}ms, p95=${frameStats.p95}ms, worst=${frameStats.worst}ms, frames=${frameStats.count}`);

  const passed = checks.every((c) => c.pass);
  return {
    name: 'Suite 1 — Parked Car Chain Explosion, Occluded Shockwave & GPU Fluid Fireballs/Black Smoke',
    passed,
    adapter,
    loadRes,
    initM4,
    fireballM4,
    chainM4,
    endM4,
    endM3,
    endHero,
    endStats,
    endAudit,
    frameStats,
    gpuStats,
    fluidGpuStats,
    peakFluidPuffs,
    screenshots: [shot1, shot2],
    errors: errReport.allErrors,
    warnings: errReport.consoleWarnings,
    checks,
  };
}

async function runSuite2(page) {
  console.log('\n=== Suite 2: Hero Building Collapse onto Cars, Bending Lamp Posts, Pyroclastic Dust Surge & Deep-Pile Compaction @ 60 FPS ===');

  const loadRes = await page.evaluate('window.__sandbox.loadHeroBuilding()', 45);
  console.log(`  reloaded Hero Building => bodies=${loadRes.bodyCount}, bonds=${loadRes.bondCount}, standingStable=${loadRes.standingStable}`);
  await waitFrames(page, 2, 30);

  // Frame the full Hero Building + foreground parked cars & street lamp posts cleanly.
  await page.evaluate('window.__sandbox.setCamera([56, -62, 32], [0, -2, 18])', 15);
  await waitFrames(page, 2, 30);

  // Blast front-right corner (right beside the front -Y and right +X parked car rows & corner lamp post),
  // followed 0.4 s later by a mid-height core blast to drop massive rubble onto cars and lamp posts.
  const blast1 = await page.evaluate('window.__sandbox.blastHero(9, -9, 4.5, 8.5, 22)', 30);
  console.log(`  blastHero(9, -9, 4.5, 8.5, 22) => ${JSON.stringify(blast1)}`);

  const segA = await measureFreeRun(page, 400, 200, 30);

  const blast2 = await page.evaluate('window.__sandbox.blastHero(0, 0, 25, 12, 26)', 30);
  console.log(`  blastHero(0, 0, 25, 12, 26) => ${JSON.stringify(blast2)}`);

  // ~1.6 s total (1.2 s after blast2): mid-collapse pyroclastic dust surge rolling down pad/streets!
  const segB = await measureFreeRun(page, 1_200, 400, 45);
  const mid16M4 = await getM4Stats(page);
  const mid16Hero = await page.evaluate('window.__sandbox.getHeroState()', 30);
  const shot3 = await pngShot(page, 'm4-03-pyroclastic-collapse.png');
  console.log(`  t=+1.6s mid-collapse: m4Stats=${JSON.stringify(mid16M4)}`);
  console.log(`  t=+1.6s heroState=${JSON.stringify(mid16Hero)}`);

  // Closer street/pad framing for crushed/exploding cars, bent lamp posts, black smoke + sunlit concrete dust!
  await page.evaluate('window.__sandbox.setCamera([40, -46, 19], [2, -6, 7])', 15);

  // ~3.2 s total (another 1.6 s free-running).
  const segC = await measureFreeRun(page, 1_600, 450, 45);
  const mid32M4 = await getM4Stats(page);
  const shot4 = await pngShot(page, 'm4-04-cars-crushed-smoke.png');
  console.log(`  t=+3.2s crushed/smoke: m4Stats=${JSON.stringify(mid32M4)}`);

  // Let rubble settle for ~3.0 s more (total ~6.2 s free-running = ~360+ frames measured for 60 fps!).
  const segD = await measureFreeRun(page, 3_000, 500, 60);
  const preCompactM4 = await getM4Stats(page);
  console.log(`  t=+6.2s pre-compact: m4Stats=${JSON.stringify(preCompactM4)}`);

  // Trigger deep-pile compaction and step 1.5 s so surface chunks settle cleanly onto the raised mound!
  const compactRes = await page.evaluate('window.__sandbox.triggerCompaction(0.3)', 45);
  console.log(`  triggerCompaction(0.3) => ${JSON.stringify(compactRes)}`);

  // Frame the compacted rubble mound & settled surface chunks clearly.
  await page.evaluate('window.__sandbox.setCamera([34, -38, 16], [1, -2, 4])', 15);
  const segE = await measureFreeRun(page, 1_500, 500, 45);

  const endM4 = await getM4Stats(page);
  const endM3 = await getM3Stats(page);
  const endHero = await page.evaluate('window.__sandbox.getHeroState()', 30);
  const endAudit = await page.evaluate('window.__sandbox.auditFloating()', 45);
  const endStats = segE.endStats;
  const shot5 = await pngShot(page, 'm4-05-compacted-mound.png');

  // Combine 60 fps timing across the ~6.2 s collapse window (skip single post-screenshot resume frames).
  const collapseFrameMs = [
    ...segA.frameMs,
    ...segB.frameMs,
    ...segC.frameMs.slice(1),
    ...segD.frameMs.slice(1),
  ];
  const combinedGpuMs = [
    ...segA.gpuSamples,
    ...segB.gpuSamples,
    ...segC.gpuSamples,
    ...segD.gpuSamples,
    ...segE.gpuSamples,
  ];
  const combinedFluidGpuMs = [
    ...segA.fluidGpuSamples,
    ...segB.fluidGpuSamples,
    ...segC.fluidGpuSamples,
    ...segD.fluidGpuSamples,
    ...segE.fluidGpuSamples,
  ];
  const allPuffs = [
    ...segA.puffSamples,
    ...segB.puffSamples,
    ...segC.puffSamples,
    ...segD.puffSamples,
    ...segE.puffSamples,
    mid16M4?.fluidActivePuffs ?? 0,
    mid32M4?.fluidActivePuffs ?? 0,
    preCompactM4?.fluidActivePuffs ?? 0,
    endM4?.fluidActivePuffs ?? 0,
  ].filter((v) => Number.isFinite(v));

  const frameStats = summarizeMs(collapseFrameMs);
  const gpuStats = summarizeMs(combinedGpuMs);
  const fluidGpuStats = summarizeMs(combinedFluidGpuMs);
  const peakFluidPuffs = allPuffs.length ? Math.max(...allPuffs) : 0;

  console.log(
    `  6.2s collapse free-run: ${frameStats.count} frames | frameMs median=${frameStats.median}ms p95=${frameStats.p95}ms worst=${frameStats.worst}ms (~${(1000 / frameStats.median).toFixed(1)} fps) | physicsGpu=${gpuStats.median}ms | fluidGpu=${fluidGpuStats.median}ms`
  );
  console.log(`  end m4Stats: ${JSON.stringify(endM4)}`);
  console.log(`  end m3Stats: ${JSON.stringify(endM3)}`);
  console.log(`  end heroState: ${JSON.stringify(endHero)}`);
  console.log(`  end audit: ${JSON.stringify(endAudit)}`);

  const pageWentHidden = await page.evaluate('Boolean(window.__hidden)', 15);
  const errReport = await collectErrors(page);
  if (errReport.consoleWarnings.length) {
    console.log(`  warnings (${errReport.consoleWarnings.length}): ${errReport.consoleWarnings.slice(0, 3).join(' | ')}`);
  }

  const effectiveFluidGpuMs = Number.isFinite(fluidGpuStats.median) ? fluidGpuStats.median : (endM4?.fluidGpuMs ?? NaN);
  const carsAffected = (endM4?.carsExploded ?? 0) >= 1 || (endM4?.carsCrushed ?? 0) >= 1;
  const compactedTotal = Math.max(endM4?.compactedChunks ?? 0, compactRes?.compactedCount ?? 0);
  const moundMaxZ = Math.max(endM4?.moundMaxZ ?? 0, compactRes?.maxMoundZ ?? 0);

  const checks = [];
  assertCheck(checks, 'errors.length === 0', errReport.allErrors.length === 0, `${errReport.allErrors.length} error(s)${errReport.allErrors.length ? ': ' + errReport.allErrors[0] : ''}`);
  assertCheck(checks, 'page stayed visible', !pageWentHidden, `hidden=${pageWentHidden}`);
  assertCheck(checks, 'nanBodies === 0', (endAudit?.nanBodies ?? -1) === 0 && (endStats?.nanCount ?? -1) === 0, `auditNan=${endAudit?.nanBodies}, solverNan=${endStats?.nanCount}`);
  assertCheck(checks, 'fluidActivePuffs >= 800', (endM4?.fluidActivePuffs ?? 0) >= 800 || peakFluidPuffs >= 800, `end=${endM4?.fluidActivePuffs}, peak=${peakFluidPuffs}, t1.6s=${mid16M4?.fluidActivePuffs}, t3.2s=${mid32M4?.fluidActivePuffs}`);
  assertCheck(checks, 'fluidGpuMs < 4.0', Number.isFinite(effectiveFluidGpuMs) && effectiveFluidGpuMs < 4.0, `median=${fluidGpuStats.median}ms, worst=${fluidGpuStats.worst}ms, end=${endM4?.fluidGpuMs}ms`);
  assertCheck(checks, 'carsExploded >= 1 || carsCrushed >= 1', carsAffected, `carsExploded=${endM4?.carsExploded}, carsCrushed=${endM4?.carsCrushed}, carPartsDetached=${endM4?.carPartsDetached}`);
  assertCheck(checks, 'lampPostsBent >= 1', (endM4?.lampPostsBent ?? 0) >= 1, `lampPostsBent=${endM4?.lampPostsBent}/${endM4?.lampPostsTotal}`);
  assertCheck(checks, 'compactedChunks >= 5', compactedTotal >= 5, `endM4.compactedChunks=${endM4?.compactedChunks}, triggerCompaction=${compactRes?.compactedCount}`);
  assertCheck(checks, 'moundMaxZ > 0.10', moundMaxZ > 0.10, `moundMaxZ=${moundMaxZ.toFixed(3)}m (vol=${Number(compactRes?.volumeAddedM3 ?? 0).toFixed(2)}m^3)`);
  assertCheck(checks, 'floatingStandingPieces === 0', (endHero?.floatingStandingPieces ?? -1) === 0, `floatingStandingPieces=${endHero?.floatingStandingPieces}, standingCount=${endHero?.standingCount}`);
  assertCheck(checks, 'floatingSleeping === 0', (endAudit?.floatingSleeping ?? -1) === 0, `floatingSleeping=${endAudit?.floatingSleeping}, sleeping=${endAudit?.sleeping}/${endAudit?.totalDynamic}, worstFloatGap=${Number(endAudit?.worstFloatGap ?? 0).toFixed(3)}m`);
  assertCheck(checks, 'median frame time <= 18.5 ms (60 fps)', Number.isFinite(frameStats.median) && frameStats.median <= 18.5 && frameStats.count >= 200, `median=${frameStats.median}ms, p95=${frameStats.p95}ms, worst=${frameStats.worst}ms, frames=${frameStats.count}, gpuMedian=${gpuStats.median}ms`);

  const passed = checks.every((c) => c.pass);
  return {
    name: 'Suite 2 — Hero Building Collapse onto Cars, Bending Lamp Posts, Pyroclastic Dust Surge & Deep-Pile Compaction @ 60 FPS',
    passed,
    loadRes,
    blast1,
    blast2,
    mid16M4,
    mid16Hero,
    mid32M4,
    preCompactM4,
    compactRes,
    endM4,
    endM3,
    endHero,
    endStats,
    endAudit,
    frameStats,
    gpuStats,
    fluidGpuStats,
    peakFluidPuffs,
    screenshots: [shot3, shot4, shot5],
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
    report.suites.suite2 = await runSuite2(page);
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

const jsonPath = resolve(outDir, 'm4-verify.json');
writeFileSync(jsonPath, JSON.stringify(report, null, 2));

console.log('\n================ MILESTONE 4 VERIFICATION SUMMARY ================');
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
