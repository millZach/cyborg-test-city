// The worst case on the v2 world (AGENTS.md: "a 20-storey tower brought down at mid-height onto
// the rubble of an earlier collapse"), timed free-running or filmed as stills at fixed steps.
//
// The two buildings are neighbours, so the tower really lands on the first heap: the tower is the
// tallest building; the first is the tallest of its nearest neighbours (facades within 4 m of the
// nearest gap, across one street). Each is blasted on the face toward the other, 3 m inside it: the
// first at 30% of its height at 1 s, so its heap spills into the street between them, then the tower
// at mid-height at 9 s, so its top half tips across the street onto that heap.
//
// (`npm run time` cannot run since Physics v2: debug/main.ts reads the legacy world. This replaces
// `.zstack/building-kit/prebroken-worst-time.mjs`, which blasted #17 and #33, 82 m apart.)
//
//   node tools/worst-case.mjs time [name]        free-running for SECONDS (24), one JSON line
//   node tools/worst-case.mjs heavy [name]       a heavy session, free-running: the PRE (3) next-tallest
//                                                 buildings blasted at 30% height, one every SPACING (12) s
//                                                 from 1 s, then the worst case above, the tower 8 s after
//                                                 the first, then 16 s more. (PRE=5 SPACING=6: collapses
//                                                 overlapping, the stress session.)
//   node tools/worst-case.mjs stills [name]      fixed steps; stills at 0, 2, 8.9, 10, 12, 16 and 24 s
//                                                 into captures/stills/worst-case/: the harness view,
//                                                 down the street between the two, and from above
//   env BASE (default http://127.0.0.1:5340, a running `npm run dev`), SECONDS, QUERY (more of the page's
//   query, e.g. dust=0), UNCAPPED=1 (vsync and the frame-rate limit off: what a frame really costs)
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const mode = process.argv[2] ?? 'time';
const name = process.argv[3] ?? 'worst';
const base = process.env.BASE ?? 'http://127.0.0.1:5340';
const PRE = Number(process.env.PRE ?? 3);
const SPACING = Number(process.env.SPACING ?? 12);
const seconds = Number(process.env.SECONDS ?? (mode === 'heavy' ? 1 + PRE * SPACING + 8 + 16 : 24));
const { launch, needGpu } = await import(pathToFileURL(join(root, 'tools', 'browser.mjs')).href);
const uncapped = process.env.UNCAPPED === '1';
const page = await launch({ width: 1280, height: 720, uncapped });

// Runs in the page: picks the pair and returns the two blasts and the cameras.
const PLAN = `(()=>{
  const w=__fly.world, B=w.district.buildings, H=3.6;
  const tower=[...B].sort((a,b)=>b.storeys-a.storeys)[0];
  const gap=(a,b)=>Math.hypot(Math.max(0,a.lo[0]-b.hi[0],b.lo[0]-a.hi[0]),Math.max(0,a.lo[1]-b.hi[1],b.lo[1]-a.hi[1]));
  const others=B.filter(b=>b!==tower).map(b=>({b,g:gap(tower,b)})).sort((p,q)=>p.g-q.g);
  const first=others.filter(o=>o.g<=others[0].g+4).sort((p,q)=>q.b.storeys-p.b.storeys||p.g-q.g)[0].b;
  // the face of each toward the other, 3 m inside it, on the line between their centres
  const face=(b,o)=>{const dx=o.x-b.x, dy=o.y-b.y; return Math.abs(dx)>Math.abs(dy)
    ? [dx>0?b.hi[0]-3:b.lo[0]+3, Math.min(b.hi[1]-3,Math.max(b.lo[1]+3,(b.y+o.y)/2))]
    : [Math.min(b.hi[0]-3,Math.max(b.lo[0]+3,(b.x+o.x)/2)), dy>0?b.hi[1]-3:b.lo[1]+3];};
  const f1=face(first,tower), f2=face(tower,first);
  const heavy=${JSON.stringify(mode === 'heavy')};
  const pre=heavy?[...B].filter(b=>b!==tower&&b!==first).sort((a,b)=>b.storeys-a.storeys||a.id-b.id).slice(0,${PRE}):[];
  const t0=heavy?${PRE * SPACING}:0;
  const mid=[(tower.x+first.x)/2,(tower.y+first.y)/2];
  // side view: across the line between them, far enough to hold the tower
  const ax=tower.x-first.x, ay=tower.y-first.y, al=Math.hypot(ax,ay)||1, sx=-ay/al, sy=ax/al;
  return { tower:{id:tower.id,number:tower.number,storeys:tower.storeys}, first:{id:first.id,number:first.number,storeys:first.storeys}, gap:+gap(tower,first).toFixed(1),
    blasts:[...pre.map((b,k)=>({t:1+${SPACING}*k,number:b.number,at:[b.core?.[0]??b.x,b.core?.[1]??b.y,Math.round(b.storeys*0.3)*H+1.6]})),
      {t:t0+1,number:first.number,at:[f1[0],f1[1],Math.round(first.storeys*0.3)*H+1.6]},{t:t0+9,number:tower.number,at:[f2[0],f2[1],Math.round(tower.storeys*0.5)*H+1.6]}],
    views:{ harness:{eye:[-w.district.extent-96,-w.district.extent-118,96], target:[mid[0],mid[1],24], fov:40},
      street:{eye:[mid[0]+sx*95,mid[1]+sy*95,55], target:[mid[0],mid[1],8], fov:50},
      above:{eye:[mid[0]-sx*25,mid[1]-sy*25,140], target:[mid[0],mid[1],0], fov:50} } };
})()`;

const report = { mode, name, uncapped };
try {
  await page.goto(`${base}/fly.html?film=1&seed=7&hud=0${process.env.QUERY ? '&' + process.env.QUERY : ''}`);
  await page.until('window.__fly?.ready || window.__fly?.error', 180);
  if (await page.evaluate('__fly.error')) throw Error(await page.evaluate('__fly.error'));
  const adapter = await page.evaluate('__fly.adapter');
  needGpu(adapter);
  report.adapter = adapter?.description ?? adapter;
  await page.evaluate(`(async()=>{const entry=performance.getEntriesByType('resource').find(r=>r.name.includes('/three_webgpu.js')); const {PerspectiveCamera}=await import(entry?.name || '/node_modules/three/build/three.webgpu.js'); window.qaCam=new PerspectiveCamera(40,innerWidth/innerHeight,.5,14000); qaCam.up.set(0,0,1); return true})()`);
  await page.evaluate('__fly.filmStep(2)');
  const plan = await page.evaluate(PLAN);
  Object.assign(report, { tower: plan.tower, first: plan.first, gap: plan.gap, blasts: plan.blasts });

  if (mode === 'stills') {
    const out = join(root, 'captures', 'stills', 'worst-case');
    mkdirSync(out, { recursive: true });
    await page.until('!__fly.world.v2Renderer.lookPending || !__fly.world.v2Renderer.lookPending()', 90);
    const shot = async (label) => {
      for (const [view, v] of Object.entries(plan.views)) {
        await page.evaluate(`(async()=>{qaCam.fov=${v.fov};qaCam.updateProjectionMatrix();qaCam.position.fromArray(${JSON.stringify(v.eye)});qaCam.lookAt(...${JSON.stringify(v.target)});for(let k=0;k<4;k++){__fly.world.render(qaCam);await __fly.world.v2Renderer.device.queue.onSubmittedWorkDone();await new Promise(requestAnimationFrame);}return true})()`);
        await page.shot(join(out, `${name}-${view}-${label}.jpg`), 90);
      }
    };
    const track = [];
    const sample = async (t) => track.push({ t, ...(await page.evaluate(`(()=>{const w=__fly.world,s=w.stats(),st=(id)=>{let n=0;for(const v of w.districtV2.buildings[id].sim.standing)n+=v;return n};return {bodies:s.bodies,loose:s.loose,tower:st(${plan.tower.id}),first:st(${plan.first.id})}})()`)) });
    let t = 0;
    let fired = 0;
    for (const at of [0, 2, 8.9, 10, 12, 16, 24]) {
      while (t < at - 1e-6) {
        while (fired < plan.blasts.length && plan.blasts[fired].t <= t + 1e-6) {
          await page.evaluate(`__fly.world.blast(${JSON.stringify(plan.blasts[fired].at)},12,1.2);true`);
          fired++;
        }
        const next = Math.min(at, fired < plan.blasts.length ? plan.blasts[fired].t : Infinity, t + 0.5);
        await page.evaluate(`__fly.filmStep(${Math.round((next - t) * 60)})`, 120);
        t = next;
        await sample(+t.toFixed(2));
      }
      await shot(`${at}s`);
    }
    report.track = track;
    writeFileSync(join(out, `${name}.json`), JSON.stringify(report, null, 1));
  } else {
    const result = await page.evaluate(`new Promise((done)=>{
      const w=__fly.world, plan=${JSON.stringify(plan)}, v=plan.views.harness;
      qaCam.position.fromArray(v.eye); qaCam.lookAt(...v.target); qaCam.updateProjectionMatrix();
      const frames=[], work=[], upd=[], ren=[], perSec=[]; let t0=null, last=null, fired=0, peakBodies=0, peakLoose=0, hidden=false;
      document.addEventListener('visibilitychange',()=>{ if(document.hidden) hidden=true; });
      const frame=(now)=>{
        if(t0===null){ t0=now; last=now; requestAnimationFrame(frame); return; }
        const dt=now-last; last=now; const t=(now-t0)/1000;
        while(fired<plan.blasts.length && t>=plan.blasts[fired].t){ w.blast(plan.blasts[fired].at,12,1.2); fired++; }
        const a=performance.now();
        w.update(Math.min(0.1,dt/1000)); const b2=performance.now(); w.render(qaCam); upd.push(b2-a); ren.push(performance.now()-b2);
        work.push(performance.now()-a); frames.push(dt);
        if(frames.length%30===0){ const s=w.stats(); peakBodies=Math.max(peakBodies,s.bodies); peakLoose=Math.max(peakLoose,s.loose); }
        const sec=Math.floor(t); if(sec>=perSec.length){ const s=w.stats(); perSec.push({t:sec,ms:+(frames.slice(-60).reduce((a,b)=>a+b,0)/Math.min(60,frames.length)).toFixed(1),bodies:s.bodies,loose:s.loose}); }
        if(t<${seconds}) requestAnimationFrame(frame); else {
          const f=frames.slice(1).sort((x,y)=>x-y), k=work.slice(1).sort((x,y)=>x-y), q=(a,p)=>+a[Math.min(a.length-1,Math.floor(p*a.length))].toFixed(2);
          const us=[...upd].sort((x,y)=>x-y), rs=[...ren].sort((x,y)=>x-y), s=w.stats(), vs=w.v2Stats?.()??{};
          done({frames:f.length, medianMs:q(f,0.5), p95Ms:q(f,0.95), p99Ms:q(f,0.99), worstMs:+f[f.length-1].toFixed(2), over20:+(f.filter(x=>x>20).length/f.length).toFixed(4),
            scriptMedianMs:q(k,0.5), scriptP95Ms:q(k,0.95), scriptWorstMs:+k[k.length-1].toFixed(2), updateMedianMs:q(us,0.5), updateP95Ms:q(us,0.95), renderMedianMs:q(rs,0.5), renderP95Ms:q(rs,0.95),
            peakBodies, bodiesAtEnd:s.bodies, peakLoose:Math.max(peakLoose,s.peakLoose), down:s.buildingsDown, fractured:vs.fracturedPieces, chunks:vs.spawnedVoronoiChunks, groundBreaks:vs.groundBreaks??null, cap:s.looseCap, hidden, errors:__fly.state().errors, perSec});
        }
      };
      requestAnimationFrame(frame);
    })`);
    Object.assign(report, result);
  }
  report.problems = page.problems().slice(0, 12);
} catch (e) {
  report.error = String(e?.stack ?? e);
  process.exitCode = 1;
} finally {
  await page.close();
}
const { track, ...line } = report;
console.log(JSON.stringify(line));
process.exit(process.exitCode || 0);
