// With npm run dev running: node tools/glass-reflections.mjs [--url http://127.0.0.1:5340/]
import assert from 'node:assert/strict';
import { mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { CAPTURES, flag, launch, needGpu } from './browser.mjs';

const output = join(CAPTURES, 'stills', 'glass-reflections');
mkdirSync(output, { recursive: true });
const page = await launch({ width: 1440, height: 900 });
try {
  const url = new URL('fly.html?film=1&seed=7&hud=0', flag('url', 'http://127.0.0.1:5340/'));
  await page.goto(url.href);
  await page.until('window.__fly?.ready || window.__fly?.error');
  assert.equal(await page.evaluate('__fly.error'), null);
  needGpu(await page.evaluate('__fly.adapter'));
  await page.evaluate('__fly.filmStep(1)');
  await page.evaluate(`(async () => {
    const entry = performance.getEntriesByType('resource').find(r => r.name.includes('/three_webgpu.js'));
    const { PerspectiveCamera } = await import(entry?.name || '/node_modules/three/build/three.webgpu.js');
    const camera = new PerspectiveCamera(44, innerWidth / innerHeight, 0.13, 14000);
    camera.up.set(0, 0, 1);
    window.drawGlass = async (eye, target) => {
      camera.position.fromArray(eye);
      camera.lookAt(...target);
      __fly.world.render(camera);
      await __fly.world.v2Renderer.device.queue.onSubmittedWorkDone();
      await new Promise(requestAnimationFrame);
    };
  })()`);
  const photo = async (name, eye, target) => {
    await page.evaluate('drawGlass(' + JSON.stringify(eye) + ',' + JSON.stringify(target) + ')');
    return page.shot(join(output, name + '.jpg'), 96);
  };
  await photo('after-corner', [-29, -69, 3.4], [-16, -59, 8.7]);
  // Building 39 faces tower 33. The tower itself is behind this camera.
  const tower = async (name) => {
    await photo(name, [-30, -3.5, 4], [-52, 0, 12]);
    // Compare lossless pixels on the upper glazing. Loose props elsewhere can settle differently.
    const { result } = await page.send('Page.captureScreenshot', {
      format: 'png', clip: { x: 535, y: 125, width: 160, height: 350, scale: 1 },
    });
    return result.data;
  };
  const standing = await tower('after-tower');
  await page.evaluate('__fly.world.blast([0,0,6],17,2.2); true');
  for (let i = 0; i < 10; i++) await page.evaluate('__fly.filmStep(18)');
  assert.equal(await page.evaluate('__fly.world.districtV2.buildings[5].down'), true);
  const fallen = await tower('collapse-tower');
  assert.notEqual(fallen, standing, 'the collapse must change the view in the glass');
  await page.evaluate('__fly.world.reset(); true');
  await page.evaluate('__fly.filmStep(1)');
  const restored = await tower('reset-tower');
  assert.ok(restored === standing, 'reset must restore the exact reflection');
  assert.deepEqual(await page.evaluate('__fly.state().errors'), []);
  assert.deepEqual(page.problems(), []);
  console.log('Captured street glazing, neighboring tower collapse, and exact reset.');
} finally {
  await page.close();
}
process.exit(0);
