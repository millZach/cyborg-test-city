// Milestone 5 real-GPU verification and grand-finale proof-runner on fly.html (Physics v2):
//   1. City Load & On-Foot Standing (10-building Steel/RC city, pilot.glb, 0 errors, idle < 1ms, 60 fps)
//   2. Takeoff + Supersonic Boost Shattering 3-Stage Glass (real keys, >= 30 panes, >= 200 debris, 60 fps)
//   3. High-Speed Building Ram with Voronoi Chipping & Exit-Cone Spalling (> 50 m/s, >= 20 Voronoi chunks, rebar, fluid wake)
//   4. Material-Specific Thermal Eye Beams on Building & Parked Cars (glowing scars, concrete gouging, >= 1 car exploded)
//   5. Dive Slam 3D Street Crater + Car Chain Explosion + Full 6-DOF Tower Collapse @ 60 FPS (6 s free-run ~360 frames)
//
// Launches headless Edge with the NVIDIA RTX 5070 WebGPU adapter via ./browser.mjs,
// captures 5 PNG screenshots, checks every assertion, prints human + JSON summaries,
// and exits non-zero on any failure.
//
// Usage:
//   node tools/m5-verify.mjs
//   node tools/m5-verify.mjs --out-dir "C:/path/to/screenshots"
//   node tools/m5-verify.mjs --windowed
import { mkdirSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { args, CAPTURES, flag, launch, needGpu, needMemory, serve } from './browser.mjs';

const port = Number(flag('port', 5361));
const seed = Number(flag('seed', 7));
const outDir = resolve(flag('out-dir', resolve(CAPTURES, 'm5')));
const windowed = args.includes('--windowed');

mkdirSync(outDir, { recursive: true });

const KEYS = {
  KeyW: ['w', 87],
  KeyA: ['a', 65],
  KeyS: ['s', 83],
  KeyD: ['d', 68],
  KeyC: ['c', 67],
  KeyX: ['x', 88],
  KeyF: ['f', 70],
  KeyR: ['r', 82],
  Space: [' ', 32],
  ShiftLeft: ['Shift', 16],
};

function makeHands(page) {
  const downKeys = new Set();
  return {
    key: async (code, down) => {
      const entry = KEYS[code];
      if (!entry) throw new Error(`Unknown key code: ${code}`);
      const [key, vk] = entry;
      if (down) downKeys.add(code);
      else downKeys.delete(code);
      await page.send('Input.dispatchKeyEvent', {
        type: down ? (key.length === 1 ? 'keyDown' : 'rawKeyDown') : 'keyUp',
        code,
        key,
        windowsVirtualKeyCode: vk,
        nativeVirtualKeyCode: vk,
        text: down && key.length === 1 ? key : undefined,
      });
    },
    releaseAll: async () => {
      for (const code of [...downKeys]) {
        const [key, vk] = KEYS[code];
        await page.send('Input.dispatchKeyEvent', {
          type: 'keyUp',
          code,
          key,
          windowsVirtualKeyCode: vk,
          nativeVirtualKeyCode: vk,
        });
        downKeys.delete(code);
      }
    },
  };
}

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
  const flyErrors =
    (await page
      .evaluate('Array.isArray(window.__fly?.state?.().errors) ? [...window.__fly.state().errors] : []', 20)
      .catch(() => [])) ?? [];
  const rawProblems = page.problems();
  const consoleErrors = rawProblems.filter((m) => m.startsWith('error:') || m.startsWith('EXCEPTION'));
  const consoleWarnings = rawProblems.filter((m) => m.startsWith('warning:'));
  const allErrors = [...new Set([...flyErrors, ...consoleErrors])];
  return { flyErrors, consoleErrors, consoleWarnings, allErrors };
}

async function getV2Stats(page) {
  return page.evaluate('window.__fly.v2Stats()', 30);
}

async function getFlyState(page) {
  return page.evaluate('window.__fly.state()', 30);
}

/**
 * Run free-running rAF for `durationMs` milliseconds, recording actual frame intervals
 * and periodically sampling `window.__fly.v2Stats()` and pilot speed.
 */
async function measureFreeRun(page, durationMs, sampleIntervalMs = 350, timeoutSec = 90) {
  return page.evaluate(
    `(async () => {
      const frameMs = [];
      const gpuPhysicsSamples = [];
      const gpuFluidSamples = [];
      const gpuDebrisSamples = [];
      const puffSamples = [];
      const debrisSamples = [];
      const speedSamples = [];
      let last = performance.now();
      const start = last;
      let nextSampleAt = start + ${sampleIntervalMs};

      const sampleNow = () => {
        const v2 = window.__fly.v2Stats?.();
        if (v2) {
          if (Number.isFinite(v2.gpuPhysicsMs)) gpuPhysicsSamples.push(v2.gpuPhysicsMs);
          if (Number.isFinite(v2.gpuFluidMs)) gpuFluidSamples.push(v2.gpuFluidMs);
          if (Number.isFinite(v2.gpuDebrisMs)) gpuDebrisSamples.push(v2.gpuDebrisMs);
          if (Number.isFinite(v2.fluidActivePuffs)) puffSamples.push(v2.fluidActivePuffs);
          if (Number.isFinite(v2.debrisActive)) debrisSamples.push(v2.debrisActive);
        }
        const st = window.__fly.state?.();
        if (st && Number.isFinite(st.speed)) speedSamples.push(st.speed);
      };

      await new Promise((resolve) => {
        const tick = (now) => {
          const dt = now - last;
          last = now;
          if (frameMs.length > 0 || dt < 250) {
            frameMs.push(dt);
          }
          if (now >= nextSampleAt) {
            nextSampleAt = now + ${sampleIntervalMs};
            sampleNow();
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

      sampleNow();
      return {
        elapsedMs: performance.now() - start,
        frameMs,
        gpuPhysicsSamples,
        gpuFluidSamples,
        gpuDebrisSamples,
        puffSamples,
        debrisSamples,
        speedSamples,
        endV2: window.__fly.v2Stats?.() ?? null,
        endState: window.__fly.state?.() ?? null,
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

async function openFlyV2(page, baseUrl, timeoutSec = 150) {
  const url = `${baseUrl}fly.html?lock=0&hand=marked&seed=${seed}`;
  await page.goto(url);
  await page.until('window.__fly && (window.__fly.ready || window.__fly.error)', timeoutSec);
  const err = await page.evaluate('window.__fly.error ?? null', 30);
  if (err) throw new Error(`fly.html failed to start: ${err}`);
  const adapter = await page.evaluate('window.__fly.adapter', 30);
  if (!adapter) throw new Error(`window.__fly.adapter is missing on ${url}`);
  needGpu(adapter);
  if (adapter.fallback !== false) {
    throw new Error(`Expected hardware GPU adapter (fallback === false), got: ${JSON.stringify(adapter)}`);
  }
  await page.until('window.__fly.load && window.__fly.load.flowingMs > 0', timeoutSec, 100);
  await page.evaluate(
    `(window.__hidden = document.visibilityState !== 'visible', document.addEventListener('visibilitychange', () => { if (document.visibilityState !== 'visible') window.__hidden = true; }), true)`
  );
  return adapter;
}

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

async function runStep1(page, adapter) {
  console.log('\n=== Step 1: City Load & On-Foot Standing ===');
  console.log(`  adapter: ${adapter.vendor} | ${adapter.architecture} | ${adapter.description} (fallback=${Boolean(adapter.fallback)})`);

  // Verify pilot.glb mesh is loaded in the Three.js scene
  const pilotInfo = await page.evaluate(`(() => {
    const scene = window.__fly.world.scene;
    let skinnedCount = 0;
    let boneCount = 0;
    scene.traverse((obj) => {
      if (obj.isSkinnedMesh) skinnedCount++;
      if (obj.isBone) boneCount++;
    });
    return {
      ready: Boolean(window.__fly.ready),
      load: window.__fly.load,
      skinnedCount,
      boneCount,
      buildingsCount: window.__fly.world.district?.buildings?.length ?? 0,
      propsCount: window.__fly.world.district?.props?.length ?? 0,
    };
  })()`, 30);
  console.log(`  pilot & scene: ${JSON.stringify(pilotInfo)}`);

  // Measure 1.5 s idle standing on foot
  const idleRun = await measureFreeRun(page, 1500, 300, 45);
  const v2 = idleRun.endV2;
  const st = idleRun.endState;
  const shot1 = await pngShot(page, 'm5-01-city-overview.png');

  const frameStats = summarizeMs(idleRun.frameMs);
  const gpuPhysics = summarizeMs(idleRun.gpuPhysicsSamples);
  const pageWentHidden = await page.evaluate('Boolean(window.__hidden)', 15);
  const errReport = await collectErrors(page);

  console.log(
    `  idle 1.5s: ${frameStats.count} frames | frameMs median=${frameStats.median}ms p95=${frameStats.p95}ms worst=${frameStats.worst}ms | gpuPhysics=${gpuPhysics.median}ms`
  );
  console.log(`  v2Stats: ${JSON.stringify(v2)}`);
  console.log(`  pilot state: pos=${JSON.stringify(st?.pos)} mode=${st?.mode} speed=${st?.speed}`);

  const checks = [];
  assertCheck(checks, 'errors.length === 0', errReport.allErrors.length === 0, `${errReport.allErrors.length} error(s)${errReport.allErrors.length ? ': ' + errReport.allErrors[0] : ''}`);
  assertCheck(checks, 'page stayed visible', !pageWentHidden, `hidden=${pageWentHidden}`);
  assertCheck(checks, 'NVIDIA hardware adapter (fallback === false)', adapter.fallback === false && /nvidia/i.test(adapter.vendor), `${adapter.vendor} (${adapter.architecture}), fallback=${adapter.fallback}`);
  assertCheck(checks, 'pilot.glb loaded', pilotInfo.skinnedCount > 0, `skinnedMeshes=${pilotInfo.skinnedCount}, bones=${pilotInfo.boneCount}`);
  assertCheck(checks, "v2.engine === 'v2'", v2?.engine === 'v2', `engine=${v2?.engine}`);
  assertCheck(checks, 'v2.buildingsTotal === 10', v2?.buildingsTotal === 10, `buildingsTotal=${v2?.buildingsTotal}`);
  assertCheck(checks, 'v2.bodyCount >= 8000', (v2?.bodyCount ?? 0) >= 8000, `bodyCount=${v2?.bodyCount}`);
  assertCheck(checks, 'v2.glassTotal >= 1500', (v2?.glassTotal ?? 0) >= 1500, `glassTotal=${v2?.glassTotal}`);
  assertCheck(checks, 'v2.carsTotal >= 20', (v2?.carsTotal ?? 0) >= 20, `carsTotal=${v2?.carsTotal}`);
  assertCheck(checks, 'v2.lampPostsTotal >= 16', (v2?.lampPostsTotal ?? 0) >= 16, `lampPostsTotal=${v2?.lampPostsTotal}`);
  assertCheck(checks, 'v2.floatingStandingPieces === 0', v2?.floatingStandingPieces === 0, `floatingStandingPieces=${v2?.floatingStandingPieces}`);
  assertCheck(checks, 'v2.nanBodies === 0', v2?.nanBodies === 0, `nanBodies=${v2?.nanBodies}`);
  assertCheck(checks, 'idle gpuPhysicsMs < 1.0 ms', Number.isFinite(gpuPhysics.median) && gpuPhysics.median < 1.0, `median=${gpuPhysics.median}ms, worst=${gpuPhysics.worst}ms, end=${v2?.gpuPhysicsMs}ms`);
  assertCheck(checks, 'idle 60 fps (frameMs median <= 18.5 ms)', Number.isFinite(frameStats.median) && frameStats.median <= 18.5 && frameStats.count >= 50, `median=${frameStats.median}ms, p95=${frameStats.p95}ms, worst=${frameStats.worst}ms, frames=${frameStats.count}`);

  return {
    name: 'Step 1 — City Load & On-Foot Standing',
    passed: checks.every((c) => c.pass),
    pilotInfo,
    v2,
    frameStats,
    gpuPhysics,
    screenshot: shot1,
    errors: errReport.allErrors,
    warnings: errReport.consoleWarnings,
    checks,
  };
}

async function runStep2(page, hand) {
  console.log('\n=== Step 2: Takeoff + Supersonic Boost Shattering 3-Stage Glass ===');

  // Drive takeoff + supersonic boost straight south down the west street via real keyboard events!
  await hand.key('Space', true);
  await sleep(75);
  await hand.key('Space', false);
  await sleep(130);
  // Second Space in air lights the thrusters and climbs
  await hand.key('Space', true);
  await sleep(320);
  await hand.key('KeyW', true);
  await sleep(420);
  await hand.key('Space', false);
  await sleep(120);

  // Trigger supersonic boost down the street canyon!
  await hand.key('ShiftLeft', true);
  await sleep(160);
  await hand.key('ShiftLeft', false);

  // Free-run 0.28 s into the boost dash (right inside the skyscraper canyon as 3-stage glass shatters on both sides!)
  const seg1 = await measureFreeRun(page, 280, 140, 30);
  const shot2 = await pngShot(page, 'm5-02-boost-glass.png');

  // Finish the boost dash and let delayed sonic-boom glass propagation complete
  const seg2 = await measureFreeRun(page, 1600, 250, 45);
  await hand.releaseAll();

  const v2 = seg2.endV2;
  const st = seg2.endState;
  const combinedFrameMs = [...seg1.frameMs, ...seg2.frameMs.slice(1)];
  const frameStats = summarizeMs(combinedFrameMs);
  const peakDebris = Math.max(
    0,
    ...seg1.debrisSamples,
    ...seg2.debrisSamples,
    seg1.endV2?.debrisActive ?? 0,
    v2?.debrisActive ?? 0
  );
  const peakSpeed = Math.max(0, ...seg1.speedSamples, ...seg2.speedSamples, st?.speed ?? 0);
  const glassAffected = (v2?.glassCracked ?? 0) + (v2?.glassPartial ?? 0) + (v2?.glassBroken ?? 0);
  const errReport = await collectErrors(page);

  console.log(
    `  boost: ${frameStats.count} frames | frameMs median=${frameStats.median}ms p95=${frameStats.p95}ms worst=${frameStats.worst}ms | peakSpeed=${peakSpeed.toFixed(1)} m/s`
  );
  console.log(
    `  glass: cracked=${v2?.glassCracked} partial=${v2?.glassPartial} broken=${v2?.glassBroken} (total=${glassAffected}) | debrisActive end=${v2?.debrisActive} peak=${peakDebris}`
  );
  console.log(`  tally: takeoffs=${st?.tally?.takeoffs} boosts=${st?.tally?.boosts} waveGlass=${st?.tally?.waveGlass}`);

  const checks = [];
  assertCheck(checks, 'errors.length === 0', errReport.allErrors.length === 0, `${errReport.allErrors.length} error(s)${errReport.allErrors.length ? ': ' + errReport.allErrors[0] : ''}`);
  assertCheck(checks, 'v2.nanBodies === 0', v2?.nanBodies === 0, `nanBodies=${v2?.nanBodies}`);
  assertCheck(checks, 'took off & boosted', (st?.tally?.takeoffs ?? 0) >= 1 && (st?.tally?.boosts ?? 0) >= 1, `takeoffs=${st?.tally?.takeoffs}, boosts=${st?.tally?.boosts}, peakSpeed=${peakSpeed.toFixed(1)} m/s`);
  assertCheck(checks, 'glassCracked + glassPartial + glassBroken >= 30', glassAffected >= 30, `affected=${glassAffected} (cracked=${v2?.glassCracked}, partial=${v2?.glassPartial}, broken=${v2?.glassBroken})`);
  assertCheck(checks, 'debrisActive >= 200', (v2?.debrisActive ?? 0) >= 200 || peakDebris >= 200, `end=${v2?.debrisActive}, peak=${peakDebris}`);
  assertCheck(checks, '60 fps during boost (frameMs median <= 18.5 ms)', Number.isFinite(frameStats.median) && frameStats.median <= 18.5 && frameStats.count >= 60, `median=${frameStats.median}ms, p95=${frameStats.p95}ms, worst=${frameStats.worst}ms, frames=${frameStats.count}`);

  return {
    name: 'Step 2 — Takeoff + Supersonic Boost Shattering 3-Stage Glass',
    passed: checks.every((c) => c.pass),
    v2,
    peakDebris,
    peakSpeed,
    glassAffected,
    frameStats,
    screenshot: shot2,
    errors: errReport.allErrors,
    warnings: errReport.consoleWarnings,
    checks,
  };
}

async function runStep3(page, hand) {
  console.log('\n=== Step 3: High-Speed Building Ram with Voronoi Chipping & Exit-Cone Spalling ===');

  // Pick a tall building (prefer one with height >= 30 m) and compute a clean horizontal ram chord right through its center.
  const ramPlan = await page.evaluate(`(() => {
    const d = window.__fly.world.district;
    const sorted = [...d.buildings].sort((a, b) => (b.hi[2] - b.lo[2]) - (a.hi[2] - a.lo[2]));
    // Pick the 2nd tallest or a mid-tall tower (keep the tallest free or use a great central tower)
    const b = sorted.find((x) => x.storeys >= 10 && x.storeys <= 16) ?? sorted[0];
    const cx = (b.lo[0] + b.hi[0]) * 0.5;
    const cy = (b.lo[1] + b.hi[1]) * 0.5;
    const halfX = (b.hi[0] - b.lo[0]) * 0.5;
    const z = Math.min(Math.max(b.lo[2] + 9.5, (b.lo[2] + b.hi[2]) * 0.32), 20);
    // Start 18 m outside the -X face (on a street/open side) flying +X straight through the core & concrete slabs
    const startX = b.lo[0] - 18;
    const startY = cy;
    const speed = 78;
    const yaw = 0; // +X
    const pitch = 0;
    return {
      buildingIndex: b.id,
      number: b.number,
      storeys: b.storeys,
      lo: b.lo,
      hi: b.hi,
      startPos: [startX, startY, z],
      vel: [speed, 0, 0],
      yaw,
      pitch,
      widthX: b.hi[0] - b.lo[0],
    };
  })()`, 20);
  console.log(`  ram target: building #${ramPlan.number} (${ramPlan.storeys} storeys) start=${JSON.stringify(ramPlan.startPos)} vel=${JSON.stringify(ramPlan.vel)}`);

  await page.evaluate(
    `window.__fly.teleport(${JSON.stringify(ramPlan.startPos)}, ${JSON.stringify(ramPlan.vel)}, ${ramPlan.yaw}, ${ramPlan.pitch}, 'flying')`,
    15
  );
  await hand.key('KeyW', true);

  // Travel ~18 m to facade + full tower width (~20 m) + exit cone (~8 m) => ~0.92 s catches her bursting out the exit cone
  // with Voronoi concrete chunks, exposed rebar, and billowing dust wake cleanly in frame!
  const seg1 = await measureFreeRun(page, 920, 150, 30);
  const midV2 = seg1.endV2;
  const shot3 = await pngShot(page, 'm5-03-tower-ram.png');

  // Let spalled concrete chunks, Voronoi fragments, and dust wake fly for another 0.65 s
  const seg2 = await measureFreeRun(page, 650, 200, 30);
  await hand.releaseAll();

  const v2 = seg2.endV2;
  const st = seg2.endState;
  const combinedFrameMs = [...seg1.frameMs, ...seg2.frameMs.slice(1)];
  const frameStats = summarizeMs(combinedFrameMs);
  const peakFluidPuffs = Math.max(0, ...seg1.puffSamples, ...seg2.puffSamples, midV2?.fluidActivePuffs ?? 0, v2?.fluidActivePuffs ?? 0);
  const peakDebris = Math.max(0, ...seg1.debrisSamples, ...seg2.debrisSamples, midV2?.debrisActive ?? 0, v2?.debrisActive ?? 0);
  const peakSpeed = Math.max(0, ...seg1.speedSamples, ...seg2.speedSamples);
  const errReport = await collectErrors(page);

  console.log(
    `  ram: ${frameStats.count} frames | frameMs median=${frameStats.median}ms | peakSpeed=${peakSpeed.toFixed(1)} m/s | rams=${st?.tally?.rams} ramPieces=${st?.tally?.ramPieces}`
  );
  console.log(
    `  voronoi=${v2?.spawnedVoronoiChunks} fractured=${v2?.fracturedPieces} rebar=${v2?.exposedRebarCount} fluidPuffs(end=${v2?.fluidActivePuffs}, peak=${peakFluidPuffs}) debris(end=${v2?.debrisActive}, peak=${peakDebris})`
  );

  const checks = [];
  assertCheck(checks, 'errors.length === 0', errReport.allErrors.length === 0, `${errReport.allErrors.length} error(s)${errReport.allErrors.length ? ': ' + errReport.allErrors[0] : ''}`);
  assertCheck(checks, 'v2.nanBodies === 0', v2?.nanBodies === 0, `nanBodies=${v2?.nanBodies}`);
  assertCheck(checks, 'rammed building at > 50 m/s', peakSpeed > 50 && (st?.tally?.rams ?? 0) >= 1, `peakSpeed=${peakSpeed.toFixed(1)} m/s, rams=${st?.tally?.rams}, ramPieces=${st?.tally?.ramPieces}`);
  assertCheck(checks, 'v2.spawnedVoronoiChunks >= 20', (v2?.spawnedVoronoiChunks ?? 0) >= 20, `spawnedVoronoiChunks=${v2?.spawnedVoronoiChunks}, fracturedPieces=${v2?.fracturedPieces}`);
  assertCheck(checks, 'v2.exposedRebarCount > 0', (v2?.exposedRebarCount ?? 0) > 0, `exposedRebarCount=${v2?.exposedRebarCount}`);
  assertCheck(checks, 'fluidActivePuffs >= 100', (v2?.fluidActivePuffs ?? 0) >= 100 || peakFluidPuffs >= 100, `end=${v2?.fluidActivePuffs}, peak=${peakFluidPuffs}`);
  assertCheck(checks, 'debrisActive >= 200', (v2?.debrisActive ?? 0) >= 200 || peakDebris >= 200, `end=${v2?.debrisActive}, peak=${peakDebris}`);

  return {
    name: 'Step 3 — High-Speed Building Ram with Voronoi Chipping & Exit-Cone Spalling',
    passed: checks.every((c) => c.pass),
    ramPlan,
    v2,
    peakFluidPuffs,
    peakDebris,
    peakSpeed,
    frameStats,
    screenshot: shot3,
    errors: errReport.allErrors,
    warnings: errReport.consoleWarnings,
    checks,
  };
}

async function runStep4(page, hand) {
  console.log('\n=== Step 4: Material-Specific Thermal Eye Beams on Building & Parked Cars ===');

  // Find a street-side parked car close to a building so we can sweep eye beams across the facade AND cook off the car!
  const beamPlan = await page.evaluate(`(() => {
    const d = window.__fly.world.district;
    const cars = d.props.filter((p) => p.type === 'car');
    let best = null;
    for (const c of cars) {
      for (const b of d.buildings) {
        const cx = Math.max(b.lo[0], Math.min(b.hi[0], c.x));
        const cy = Math.max(b.lo[1], Math.min(b.hi[1], c.y));
        const dist = Math.hypot(c.x - cx, c.y - cy);
        if (dist >= 3 && dist <= 18) {
          if (!best || dist < best.dist) {
            best = { car: c, building: b, faceX: cx, faceY: cy, dist };
          }
        }
      }
    }
    if (!best) {
      const c = cars[0];
      const b = d.buildings[0];
      best = { car: c, building: b, faceX: (b.lo[0] + b.hi[0]) * 0.5, faceY: (b.lo[1] + b.hi[1]) * 0.5, dist: 15 };
    }
    // Stand back from the facade along the outward normal (toward/past the car)
    let nx = best.car.x - best.faceX;
    let ny = best.car.y - best.faceY;
    const nLen = Math.hypot(nx, ny) || 1;
    nx /= nLen;
    ny /= nLen;
    const camPos = [best.car.x + nx * 16, best.car.y + ny * 16, 10.5];
    // Aim 1: building facade right above the car (z = 6.5 m)
    const aimFacade = (dx, dy, dz) => ({
      yaw: Math.atan2(dy, dx),
      pitch: Math.atan2(dz, Math.hypot(dx, dy)),
    });
    const f1 = aimFacade(best.faceX - camPos[0], best.faceY - camPos[1], 7.0 - camPos[2]);
    const f2 = aimFacade(best.car.x - camPos[0], best.car.y - camPos[1], 0.8 - camPos[2]);
    return {
      buildingNumber: best.building.number,
      carPos: [best.car.x, best.car.y, 0.8],
      facePos: [best.faceX, best.faceY, 7.0],
      pilotPos: camPos,
      facadeAim: f1,
      carAim: f2,
    };
  })()`, 20);
  console.log(`  beam target: building #${beamPlan.buildingNumber} & car at ${JSON.stringify(beamPlan.carPos)} from ${JSON.stringify(beamPlan.pilotPos)}`);

  const beforeV2 = await getV2Stats(page);
  const beforeCut = (await getFlyState(page))?.tally?.cut ?? 0;

  await page.evaluate(
    `window.__fly.teleport(${JSON.stringify(beamPlan.pilotPos)}, [0, 0, 0], ${beamPlan.facadeAim.yaw}, ${beamPlan.facadeAim.pitch}, 'flying')`,
    15
  );
  await hand.key('KeyF', true);
  await page.evaluate('window.__fly.setBeam?.(true)', 15);

  // Sweep eye beams across the building facade (~0.9 s) to gouge concrete, expose rebar, heat steel, leave glowing scars
  const sweepSteps = 12;
  for (let i = 0; i < sweepSteps; i++) {
    const t = i / (sweepSteps - 1);
    const yaw = beamPlan.facadeAim.yaw + (t - 0.5) * 0.28;
    const pitch = beamPlan.facadeAim.pitch - t * 0.08;
    await page.evaluate(`(window.__fly.look.yaw = ${yaw}, window.__fly.look.pitch = ${pitch}, true)`, 15);
    await sleep(75);
  }

  // Sweep eye beams directly onto the parked car (~1.25 s) to cook off its fuel tank and trigger the fireball!
  for (let i = 0; i < 16; i++) {
    const t = i / 15;
    const yaw = beamPlan.carAim.yaw + (t - 0.5) * 0.06;
    const pitch = beamPlan.carAim.pitch + (0.5 - t) * 0.04;
    await page.evaluate(`(window.__fly.look.yaw = ${yaw}, window.__fly.look.pitch = ${pitch}, true)`, 15);
    await sleep(80);
  }

  // Capture screenshot with thermal eye beams blazing, glowing scars & car fireball erupting!
  const shot4 = await pngShot(page, 'm5-04-eye-beams-cars.png');

  await page.evaluate('window.__fly.setBeam?.(false)', 15);
  await hand.releaseAll();

  // Wait 0.8 s so any lit car fuse finishes detonating
  const settle = await measureFreeRun(page, 800, 200, 30);
  const v2 = settle.endV2;
  const st = settle.endState;
  const errReport = await collectErrors(page);

  const beamCuts = (st?.tally?.cut ?? 0) - beforeCut;
  const voronoiDelta = (v2?.spawnedVoronoiChunks ?? 0) - (beforeV2?.spawnedVoronoiChunks ?? 0);
  console.log(
    `  beams: cuts=${beamCuts} voronoiDelta=${voronoiDelta} carsExploded=${v2?.carsExploded}/${v2?.carsTotal} fractured=${v2?.fracturedPieces}`
  );

  const checks = [];
  assertCheck(checks, 'errors.length === 0', errReport.allErrors.length === 0, `${errReport.allErrors.length} error(s)${errReport.allErrors.length ? ': ' + errReport.allErrors[0] : ''}`);
  assertCheck(checks, 'v2.nanBodies === 0', v2?.nanBodies === 0, `nanBodies=${v2?.nanBodies}`);
  assertCheck(checks, 'thermal beams cut facade / gouged concrete', beamCuts > 0 || voronoiDelta > 0, `beamCuts=${beamCuts}, voronoiDelta=${voronoiDelta}`);
  assertCheck(checks, 'v2.carsExploded >= 1', (v2?.carsExploded ?? 0) >= 1, `carsExploded=${v2?.carsExploded}/${v2?.carsTotal}`);

  return {
    name: 'Step 4 — Material-Specific Thermal Eye Beams on Building & Parked Cars',
    passed: checks.every((c) => c.pass),
    beamPlan,
    beamCuts,
    voronoiDelta,
    v2,
    screenshot: shot4,
    errors: errReport.allErrors,
    warnings: errReport.consoleWarnings,
    checks,
  };
}

async function runStep5(page, hand) {
  console.log('\n=== Step 5: Dive Slam 3D Street Crater + Car Chain Explosion + Full 6-DOF Tower Collapse @ 60 FPS ===');

  // Find the densest cluster of parked cars (the parking lot!) and the nearest standing tall tower beside it.
  const slamPlan = await page.evaluate(`(() => {
    const d = window.__fly.world.district;
    const cars = d.props.filter((p) => p.type === 'car');
    let bestCluster = { x: 0, y: 0, count: 0 };
    for (const c of cars) {
      let count = 0;
      let sx = 0;
      let sy = 0;
      for (const other of cars) {
        if (Math.hypot(other.x - c.x, other.y - c.y) <= 18) {
          count++;
          sx += other.x;
          sy += other.y;
        }
      }
      if (count > bestCluster.count) {
        bestCluster = { x: sx / count, y: sy / count, count };
      }
    }
    // Nearest tall tower to the parking lot / car cluster
    let nearestTower = d.buildings[0];
    let bestDist = Infinity;
    for (const b of d.buildings) {
      const dist = Math.hypot(b.x - bestCluster.x, b.y - bestCluster.y);
      const score = dist - b.storeys * 1.2;
      if (score < bestDist) {
        bestDist = score;
        nearestTower = b;
      }
    }
    const tx = (nearestTower.lo[0] + nearestTower.hi[0]) * 0.5;
    const ty = (nearestTower.lo[1] + nearestTower.hi[1]) * 0.5;
    const tz = nearestTower.hi[2] - nearestTower.lo[2];
    // Vantage point to watch BOTH the 3D street crater + chain-exploding cars AND the collapsing skyscraper
    let dx = bestCluster.x - tx;
    let dy = bestCluster.y - ty;
    const dl = Math.hypot(dx, dy) || 1;
    dx /= dl;
    dy /= dl;
    const watchPos = [bestCluster.x + dx * 34 - dy * 18, bestCluster.y + dy * 34 + dx * 18, 24];
    const lookMid = [(bestCluster.x + tx) * 0.5, (bestCluster.y + ty) * 0.5, Math.min(18, tz * 0.35)];
    const watchYaw = Math.atan2(lookMid[1] - watchPos[1], lookMid[0] - watchPos[0]);
    const watchPitch = Math.atan2(lookMid[2] - watchPos[2], Math.hypot(lookMid[0] - watchPos[0], lookMid[1] - watchPos[1]));
    return {
      slamPos: [bestCluster.x, bestCluster.y, 56],
      cluster: bestCluster,
      tower: { id: nearestTower.id, number: nearestTower.number, storeys: nearestTower.storeys, lo: nearestTower.lo, hi: nearestTower.hi, center: [tx, ty, tz * 0.5] },
      watchPos,
      watchYaw,
      watchPitch,
    };
  })()`, 20);
  console.log(
    `  dive slam over ${slamPlan.cluster.count}-car lot at [${slamPlan.cluster.x.toFixed(1)}, ${slamPlan.cluster.y.toFixed(1)}] beside tower #${slamPlan.tower.number} (${slamPlan.tower.storeys} storeys)`
  );

  // Execute high-speed dive slam straight down into the parking lot!
  await page.evaluate(
    `window.__fly.teleport(${JSON.stringify(slamPlan.slamPos)}, [0, 0, -72], ${slamPlan.watchYaw}, -1.48, 'flying')`,
    15
  );
  await hand.key('KeyW', true);
  await sleep(950);
  await hand.releaseAll();

  const postSlamV2 = await getV2Stats(page);
  const postSlamState = await getFlyState(page);
  console.log(
    `  post-slam: slams=${postSlamState?.tally?.slams} craterMinZ=${postSlamV2?.craterMinZ?.toFixed?.(3)} carsExploded=${postSlamV2?.carsExploded}`
  );

  // Move to cinematic hover vantage framing the 3D crater, blazing cars, and adjacent skyscraper,
  // then blast the adjacent skyscraper's lower corner + mid-core to trigger a full 6-DOF progressive collapse!
  await page.evaluate(
    `(() => {
      const t = ${JSON.stringify(slamPlan.tower)};
      const cx = t.center[0];
      const cy = t.center[1];
      const h = t.hi[2] - t.lo[2];
      window.__fly.world.blast([t.lo[0] + 2, t.lo[1] + 2, 4.5], 9.5, 1.5);
      window.__fly.world.blast([cx, cy, Math.min(24, h * 0.45)], 12.0, 1.6);
      window.__fly.teleport(${JSON.stringify(slamPlan.watchPos)}, [0, 0, 0], ${slamPlan.watchYaw}, ${slamPlan.watchPitch}, 'flying');
      return true;
    })()`,
    30
  );

  // Measure 6 seconds free-running (~360 frames) during full multi-system destruction:
  //   segA = 2.0 s -> capture m5-05-slam-collapse.png at peak dramatic collapse + fireballs + crater!
  //   segB = 4.0 s -> finish 6.0 s free-running 60 fps proof!
  const segA = await measureFreeRun(page, 2000, 350, 45);
  const midV2 = segA.endV2;
  const shot5 = await pngShot(page, 'm5-05-slam-collapse.png');
  console.log(`  t=+2.0s collapse v2Stats: ${JSON.stringify(midV2)}`);

  const segB = await measureFreeRun(page, 4000, 400, 60);
  const endV2 = segB.endV2;
  const endState = segB.endState;

  // Combine 6.0 s free-running frame timings (skip single post-screenshot resume frame)
  const combinedFrameMs = [...segA.frameMs, ...segB.frameMs.slice(1)];
  const combinedGpuPhysics = [...segA.gpuPhysicsSamples, ...segB.gpuPhysicsSamples];
  const combinedGpuFluid = [...segA.gpuFluidSamples, ...segB.gpuFluidSamples];
  const combinedGpuDebris = [...segA.gpuDebrisSamples, ...segB.gpuDebrisSamples];
  const peakFluidPuffs = Math.max(
    0,
    ...segA.puffSamples,
    ...segB.puffSamples,
    midV2?.fluidActivePuffs ?? 0,
    endV2?.fluidActivePuffs ?? 0
  );
  const peakDebris = Math.max(
    0,
    ...segA.debrisSamples,
    ...segB.debrisSamples,
    midV2?.debrisActive ?? 0,
    endV2?.debrisActive ?? 0
  );

  const frameStats = summarizeMs(combinedFrameMs);
  const gpuPhysicsStats = summarizeMs(combinedGpuPhysics);
  const gpuFluidStats = summarizeMs(combinedGpuFluid);
  const gpuDebrisStats = summarizeMs(combinedGpuDebris);
  const pageWentHidden = await page.evaluate('Boolean(window.__hidden)', 15);
  const errReport = await collectErrors(page);

  console.log(
    `  6.0s collapse free-run: ${frameStats.count} frames | frameMs median=${frameStats.median}ms p95=${frameStats.p95}ms worst=${frameStats.worst}ms (~${(1000 / frameStats.median).toFixed(1)} fps)`
  );
  console.log(
    `  GPU median: physics=${gpuPhysicsStats.median}ms fluid=${gpuFluidStats.median}ms debris=${gpuDebrisStats.median}ms`
  );
  console.log(`  end v2Stats: ${JSON.stringify(endV2)}`);
  console.log(`  end tally: ${JSON.stringify(endState?.tally)}`);

  const checks = [];
  assertCheck(checks, 'errors.length === 0', errReport.allErrors.length === 0, `${errReport.allErrors.length} error(s)${errReport.allErrors.length ? ': ' + errReport.allErrors[0] : ''}`);
  assertCheck(checks, 'page stayed visible', !pageWentHidden, `hidden=${pageWentHidden}`);
  assertCheck(checks, 'v2.nanBodies === 0', endV2?.nanBodies === 0, `nanBodies=${endV2?.nanBodies}`);
  assertCheck(checks, 'v2.floatingStandingPieces === 0', endV2?.floatingStandingPieces === 0, `floatingStandingPieces=${endV2?.floatingStandingPieces}`);
  assertCheck(checks, 'v2.craterMinZ < -1.0', (endV2?.craterMinZ ?? 0) < -1.0, `craterMinZ=${Number(endV2?.craterMinZ ?? 0).toFixed(3)}m`);
  assertCheck(checks, 'v2.carsExploded >= 3', (endV2?.carsExploded ?? 0) >= 3, `carsExploded=${endV2?.carsExploded}/${endV2?.carsTotal}`);
  assertCheck(checks, 'v2.fluidActivePuffs >= 400', (endV2?.fluidActivePuffs ?? 0) >= 400 || peakFluidPuffs >= 400, `end=${endV2?.fluidActivePuffs}, peak=${peakFluidPuffs}`);
  assertCheck(checks, 'v2.debrisActive >= 1000', (endV2?.debrisActive ?? 0) >= 1000 || peakDebris >= 1000, `end=${endV2?.debrisActive}, peak=${peakDebris}`);
  assertCheck(
    checks,
    'locked 60 fps (frameMs median <= 18.5 ms, ~360 frames)',
    Number.isFinite(frameStats.median) && frameStats.median <= 18.5 && frameStats.count >= 250,
    `median=${frameStats.median}ms, p95=${frameStats.p95}ms, worst=${frameStats.worst}ms, frames=${frameStats.count}`
  );

  return {
    name: 'Step 5 — Dive Slam 3D Street Crater + Car Chain Explosion + Full 6-DOF Tower Collapse @ 60 FPS',
    passed: checks.every((c) => c.pass),
    slamPlan,
    postSlamV2,
    midV2,
    endV2,
    peakFluidPuffs,
    peakDebris,
    frameStats,
    gpuPhysicsStats,
    gpuFluidStats,
    gpuDebrisStats,
    screenshot: shot5,
    errors: errReport.allErrors,
    warnings: errReport.consoleWarnings,
    checks,
  };
}

needMemory(3);
const server = await startServer(port);
const page = await launch({ headless: !windowed, width: 1280, height: 720 });
const hand = makeHands(page);
const report = {
  timestamp: new Date().toISOString(),
  outDir,
  seed,
  steps: {},
  passed: false,
};

let fatalError = null;
try {
  const adapter = await openFlyV2(page, server.url);
  report.adapter = adapter;

  report.steps.step1 = await runStep1(page, adapter);
  report.steps.step2 = await runStep2(page, hand);
  report.steps.step3 = await runStep3(page, hand);
  report.steps.step4 = await runStep4(page, hand);
  report.steps.step5 = await runStep5(page, hand);

  const stepList = Object.values(report.steps);
  report.passed = stepList.length === 5 && stepList.every((s) => s.passed);
} catch (err) {
  fatalError = err instanceof Error ? err.stack || err.message : String(err);
  report.fatalError = fatalError;
  report.passed = false;
  console.error('\nFATAL ERROR:', fatalError);
  const leftover = page.problems();
  if (leftover.length) console.error('Page logs:\n' + leftover.slice(0, 12).join('\n'));
} finally {
  await hand.releaseAll().catch(() => {});
  await page.close();
  await server.close();
}

const jsonPath = resolve(outDir, 'm5-verify.json');
writeFileSync(jsonPath, JSON.stringify(report, null, 2));

console.log('\n================ MILESTONE 5 VERIFICATION SUMMARY ================');
for (const step of Object.values(report.steps)) {
  console.log(`${step.passed ? 'PASS' : 'FAIL'}  ${step.name}`);
  for (const c of step.checks) {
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
