// Close stills of what each kind of hit does to a parked car ("big hits only", cars-props.ts
// CAR_RULES), and a measured blast on one car of the parking lot.
//
//   node tools/car-stills.mjs            every scene: captures/stills/cars/<scene>-<t>.jpg at 0, 1, 3 and 6 s
//   node tools/car-stills.mjs --only ram,beam
//
// Scenes, each on a fresh district (fly.html, fixed steps, the real GPU):
//   ram     a ram (tube, radius 1.3, 70 m/s) 30 m long ending in the side of a car in the lot
//   shock   a ground shock (radius 8, power 1: a slam) on the asphalt 4 m from a car's side
//   blast   the player's blast (radius 8, power 1) landing on a car's roof
//   beam    the eye beam cutting down through the rear seat into the tank, a call every 0.08 s
//   lot     the blast on the middle car of a row, the whole lot in view, run 10 s: what goes up and when
// Writes captures/stills/cars/stills.json: per scene and time, each nearby car's state.
// One GPU job at a time: run it under the lane's GPU lock.
import { mkdirSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { CAPTURES, flag, launch, serve } from './browser.mjs';

const DIR = resolve(CAPTURES, 'stills', 'cars');
mkdirSync(DIR, { recursive: true });
const ONLY = flag('only', '') ? flag('only').split(',') : null;
const AT = [0, 1, 3, 6];

const server = await serve(Number(flag('port', 5354)));
const page = await launch({ headless: true, width: 1280, height: 720 });
const out = {};
try {
  await page.goto(`${server.url}fly.html?film=1&lock=0&hud=0&sound=0`);
  await page.until('window.__fly && (window.__fly.ready || window.__fly.error)', 150);
  const err = await page.evaluate('window.__fly.error ?? null');
  if (err) throw new Error(err);
  console.log('adapter', JSON.stringify(await page.evaluate('window.__fly.adapter')));

  // page-side helpers
  await page.evaluate(`(() => {
    const f = window.__fly, w = f.world, sp = w.districtV2.streetProps;
    const [lx, ly] = w.districtV2.parkingLots[0];
    const row = sp.cars.filter((c) => Math.abs(c.center[0] - lx) < 16 && Math.abs(c.center[1] - (ly - 8)) < 1).sort((a, b) => a.center[0] - b.center[0]).map((c) => c.id);
    // (a held beam: a call every 0.08 s, five steps, at the car's tank, until its fuse is lit)
    const steps = async (n) => {
      for (let i = 0; i < n; i++) {
        const b = window.__cs?.beam;
        if (b && b.k++ % 5 === 0 && sp.carDamage(b.id).fuse < 0 && !sp.carDamage(b.id).exploded) { w.beam(b.at, [0, 0, -1], 2.2, 0.35); b.calls++; }
        await f.stepOnce();
      }
    };
    const state = (ids) => ids.map((id) => ({ id, ...sp.carDamage(id), at: sp.cars[id].center.map((v) => +v.toFixed(2)) }));
    // her place: \`back\` m from the car on the lot's open side, \`up\` m up, looking a little to the
    // left of it, so the chase camera behind her has the car clear of her, right of centre
    const frame = (car, back, up) => {
      const c = sp.cars[car].center;
      const pos = [c[0] + 3, c[1] - back, c[2] + up];
      const yaw = Math.atan2(c[1] - pos[1], c[0] - pos[0]) + 0.32;
      const pitch = -Math.atan2(up, back);
      f.teleport(pos, [0, 0, 0], yaw, pitch, 'flying');
    };
    window.__cs = { f, w, sp, row, lx, ly, steps, state, frame };
  })()`);

  const scenes = {
    ram: `async () => { const { w, row, sp } = __cs; const c = sp.cars[row[2]].center; const to = [c[0], c[1], 1.0]; return w.tube([to[0], to[1] - 30, 1.0], to, 1.3, 70); }`,
    shock: `async () => { const { w, row, sp } = __cs; const c = sp.cars[row[2]].center; return w.groundShock([c[0] - 4, c[1], 0], 8, 1); }`,
    blast: `async () => { const { w, row, sp } = __cs; const c = sp.cars[row[2]].center; return w.blast([c[0], c[1], c[2] + 0.72], 8, 1); }`,
    beam: `async () => { const { row, sp } = __cs; const id = row[2]; const t = sp.tankPosition(id); __cs.beam = { id, at: [t[0], t[1], 1.1], k: 0, calls: 0 }; return { tank: t }; }`,
  };

  const run = async (name, setup, hit, ids, back, up, length = 6, at = AT) => {
    if (ONLY && !ONLY.includes(name)) return;
    await page.evaluate(`(async () => { __cs.beam = null; __cs.w.reset(); await __cs.steps(20); ${setup} await __cs.steps(4); })()`, 120);
    const report = await page.evaluate(`(${hit})()`, 120);
    out[name] = { hit: report, frames: [] };
    let t = 0;
    for (const want of at.filter((x) => x <= length)) {
      const n = Math.round((want - t) * 60);
      if (n > 0) await page.evaluate(`__cs.steps(${n})`, 200);
      else await page.evaluate('__cs.steps(1)', 60);
      t = want;
      const file = resolve(DIR, `${name}-${String(want).replace('.', '_')}s.jpg`);
      await page.shot(file, 90);
      const st = await page.evaluate(`({ beamCalls: __cs.beam?.calls ?? null, cars: __cs.state(${JSON.stringify(ids)}), exploded: __cs.sp.getStats().carsExploded, chained: __cs.sp.getStats().carsChainExploded, stats: __cs.w.stats().glassBroken })`);
      out[name].frames.push({ t: want, ...st });
      console.log(`${name} ${want} s  exploded ${st.exploded} (chained ${st.chained})  ${st.cars.map((c) => `#${c.id} glass ${c.glassOut ? 'out' : 'in'} cabin ${c.cabin.toFixed(2)} panels ${c.panelsOff}${c.exploded ? ' BLOWN' : ''}`).join(' | ')}  -> ${file}`);
    }
  };

  const ids = await page.evaluate('__cs.row');
  const near = [ids[1], ids[2], ids[3]];
  await run('ram', `__cs.frame(__cs.row[2], 9, 3.5);`, scenes.ram, near, 9, 3.5);
  await run('shock', `__cs.frame(__cs.row[2], 11, 4.5);`, scenes.shock, near, 11, 4.5);
  await run('blast', `__cs.frame(__cs.row[2], 11, 4.5);`, scenes.blast, near, 11, 4.5);
  await run('beam', `__cs.frame(__cs.row[2], 9, 3.5);`, scenes.beam, near, 9, 3.5);
  // the lot: the middle car of a row, from high over the lot's open side
  if (!ONLY || ONLY.includes('lot')) {
    await run('lot', `{ const { f, lx, ly } = __cs; f.teleport([lx, ly - 34, 22], [0, 0, 0], Math.PI / 2, -0.5, 'flying'); }`,
      `async () => { const { w, row, sp } = __cs; const c = sp.cars[row[3]].center; return w.blast([c[0], c[1], c[2] + 0.72], 8, 1); }`,
      await page.evaluate('__cs.sp.cars.filter((c) => Math.abs(c.center[0] - __cs.lx) < 16 && Math.abs(c.center[1] - __cs.ly) < 10).map((c) => c.id)'), 34, 22, 10, [0, 1, 2, 3, 4, 5, 6, 8, 10]);
  }
  writeFileSync(resolve(DIR, 'stills.json'), JSON.stringify(out, null, 1));
} catch (e) {
  console.log('FAILED:', e.message);
  process.exitCode = 1;
}
const problems = page.problems();
if (problems.length) console.log('page problems:\n' + problems.slice(0, 8).join('\n'));
await page.close();
await server.close();
process.exit(process.exitCode ?? 0);
