// Diagnostic: why the tower is not simply let loose on live welds. The whole tower (uncut) is
// made live, every piece a moving body welded to its neighbours with welds that cannot break,
// and what the welds carry is read back as it goes.
//   node tools/loads.mjs [--query "detail=1&iterations=10"] [--steps 120] [--every 20]
// Prints, per read: each weld class's load over its design strength (median, p95, max, share over 1),
// the force at each storey's strut feet over the weight above them, the largest sag (m) and speed (m/s).
import { launch, needMemory, serve } from './browser.mjs';

const args = process.argv.slice(2);
const flag = (name, fallback) => { const i = args.indexOf(`--${name}`); return i >= 0 ? args[i + 1] : fallback; };
needMemory();
const server = await serve(5333);
const page = await launch({});
try {
  await page.goto(`${server.url}?film=1&${flag('query', '')}`);
  await page.until('window.__tower && (window.__tower.ready || window.__tower.error)');
  await page.evaluate('window.__tower.filmStep(2)', 120);
  await page.evaluate('(window.__tower.sim.dissolve(true), 1)');
  const steps = Number(flag('steps', 120));
  const every = Number(flag('every', 20));
  for (let k = every; k <= steps; k += every) {
    await page.evaluate(`(async () => { const s = window.__tower.sim; for (let k = 0; k < ${every}; k++) s.step(); await s.solver.readCounters(); })()`, 60);
    const r = await page.evaluate(`(async () => {
      const T = window.__tower, sim = T.sim, tower = T.tower;
      const J = await sim.solver.readJoints();
      const B = await sim.solver.readBodies();
      const cls = { axial: [], tie: [], facade: [] };
      let foot = 0;
      const byStorey = {};
      tower.welds.forEach((w, i) => {
        const slot = sim.weldSlot[i];
        if (slot < 0) return;
        const o = slot * 40;
        const f = Math.hypot(J[o + 8], J[o + 9], J[o + 10]);
        const a = Math.hypot(J[o + 12], J[o + 13], J[o + 14]);
        const r = Math.max(f, a) / sim.weldStrength[i];
        const A = w.a >= 0 ? tower.pieces[w.a] : null, Bp = tower.pieces[w.b];
        const facade = [A, Bp].some((p) => p && (p.kind === 3 || p.kind === 4));
        (sim.weldAxial[i] ? cls.axial : facade ? cls.facade : cls.tie).push(r);
        if (w.a < 0 && Bp.tower) foot += f;
        if (sim.weldAxial[i] && Bp.tower) { const s = Bp.storey; const z = w.at[2] - s * 3.3; if (z < 0.2) { byStorey[s] = (byStorey[s] ?? 0) + f; } }
      });
      const q = (xs, p) => { const s = [...xs].sort((a, b) => a - b); return s.length ? +s[Math.min(s.length - 1, Math.floor(s.length * p))].toFixed(2) : 0; };
      const out = {};
      for (const k of Object.keys(cls)) out[k] = { n: cls[k].length, med: q(cls[k], 0.5), p95: q(cls[k], 0.95), max: q(cls[k], 1), over1: +(cls[k].filter((x) => x > 1).length / Math.max(1, cls[k].length)).toFixed(3) };
      let sag = 0, speed = 0;
      tower.pieces.forEach((p, i) => {
        if (!p.tower || sim.crushed[i]) return;
        const o = sim.body[i] * 40;
        sag = Math.max(sag, Math.hypot(B[o] - p.pos[0], B[o + 1] - p.pos[1], B[o + 2] - p.pos[2]));
        speed = Math.max(speed, Math.hypot(B[o + 32], B[o + 33], B[o + 34]));
      });
      const weight = tower.mass * 9.81;
      // weight above each storey's strut feet
      const above = [];
      for (let s = 0; s < 20; s += 4) { let m = 0; for (const p of tower.pieces) if (p.tower && p.storey >= s) m += p.mass; above.push(s + ':' + ((byStorey[s] ?? 0) / (m * 9.81)).toFixed(2)); }
      return { t: +sim.time.toFixed(2), ...out, footOverWeight: +(foot / weight).toFixed(3), storeyFeetOverWeightAbove: above.join(' '), sag: +sag.toFixed(3), speed: +speed.toFixed(2), counts: T.counts().brokenWelds };
    })()`);
    console.log(JSON.stringify(r));
  }
} catch (e) {
  console.log('FAILED:', e.message);
}
if (page.logs.length) console.log('page problems:\n' + [...new Set(page.logs)].slice(0, 10).join('\n'));
await page.close();
await server.close();
process.exit(0);
