// node tools/destruction-audit.mjs [--url http://127.0.0.1:5340/] [--out captures/stills/destruction-audit]
import assert from 'node:assert/strict';
import { mkdirSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { CAPTURES, flag, launch, needGpu, needMemory } from './browser.mjs';

const out = resolve(flag('out', resolve(CAPTURES, 'stills', 'destruction-audit')));
mkdirSync(out, { recursive: true });
needMemory(3);
const page = await launch({ width: 1440, height: 900 });
const report = {};
try {
  const base = flag('url', 'http://127.0.0.1:5340/');
  await page.goto(new URL('fly.html?film=1&seed=7', base).href);
  await page.until('window.__fly?.ready || window.__fly?.error');
  const err = await page.evaluate('__fly.error');
  assert.equal(err, null);
  report.adapter = await page.evaluate('__fly.adapter');
  needGpu(report.adapter);

  // Start at the spawn point with actual input, before moving to the repeatable damage scenes.
  for (const type of ['mousePressed', 'mouseReleased']) {
    await page.send('Input.dispatchMouseEvent', { type, button: 'left', x: 700, y: 400, clickCount: 1 });
  }
  await page.send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'w', code: 'KeyW', windowsVirtualKeyCode: 87 });
  const start = await page.evaluate('__fly.state().pos');
  await page.evaluate('__fly.filmStep(12)');
  await page.send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'w', code: 'KeyW', windowsVirtualKeyCode: 87 });
  const end = await page.evaluate('__fly.state().pos');
  assert.ok(Math.hypot(end[0] - start[0], end[1] - start[1]) > 0.1, 'walk from spawn');
  await page.key('r');

  const step = n => page.evaluate('__fly.filmStep(' + n + ')', 120);
  report.freeFall = await page.evaluate(`(async () => {
    const solver = __fly.world.solver;
    const { BODY_STRIDE_FLOATS } = await import('/src/physics/types.ts');
    // Beyond the outer blocks, above flat ground, so a new building cannot catch these probes.
    const edge = -__fly.world.district.extent - 8;
    const positions = [[edge,edge,16],[edge+2,edge,16],[edge+5,edge,16],[edge+5,edge,16.5],[edge+10,edge,16]];
    const start = solver.addBodies(positions.map(pos => ({pos, halfExtents:[0.25,0.25,0.25], mass:1})));
    const joint = solver.bondCount;
    const steel = {material:1, maxForce:100000, maxMoment:100000};
    solver.addBonds([
      {...steel, bodyA:start, bodyB:start+1, anchorA:[1,0,0], anchorB:[-1,0,0]},
      {...steel, bodyA:start+2, bodyB:start+3, anchorA:[0,0,0.25], anchorB:[0,0,-0.25]},
    ]);
    solver.breakBonds([joint]);
    await __fly.filmStep(60);
    const bodies = await solver.readBodies();
    const drop = offset => 16 - bodies[(start+offset)*BODY_STRIDE_FLOATS+2];
    return {brokenJoint:drop(0), joinedPair:drop(2), loose:drop(4)};
  })()`);
  assert.ok(report.freeFall.loose > 4.4 && report.freeFall.loose < 5.1, 'one second of free fall');
  for (const drop of [report.freeFall.brokenJoint,report.freeFall.joinedPair]) {
    assert.ok(Math.abs(drop - report.freeFall.loose) < 0.08, 'detached and joined bodies fall at the same rate as loose rubble');
  }
  await page.key('r');
  // Inspect the game renderer with a fixed camera. Each capture uses the live GPU body transforms.
  const shot = async (name, eye, target) => {
    await page.evaluate(`(async () => {
      const moduleURL = performance.getEntriesByType('resource').find(r => r.name.includes('/three_webgpu.js'))?.name;
      const { PerspectiveCamera } = await import(moduleURL || '/node_modules/three/build/three.webgpu.js');
      const camera = new PerspectiveCamera(48, innerWidth / innerHeight, 0.1, 14000);
      camera.up.set(0, 0, 1);
      camera.position.fromArray(${JSON.stringify(eye)});
      camera.lookAt(...${JSON.stringify(target)});
      __fly.world.render(camera);
      await new Promise(requestAnimationFrame);
    })()`);
    await page.shot(resolve(out, name + '.jpg'), 93);
  };
  const glassView = await page.evaluate(`(() => {
    const w = __fly.world;
    const b = w.districtV2.buildings[0];
    const p = b.glass.panes.find(p => p.normal[0] < -0.99 && p.storey === 1);
    const [x,y,z] = p.pos;
    w.blast([x - 8.5, y, z], 3);
    return { eye: [x - 6.8, y - 2, z + 0.6], target: p.pos };
  })()`);
  await step(320);
  report.crack = await page.evaluate(`(() => {
    const w = __fly.world;
    const attr = w.v2Renderer.glassUpAttr.array;
    let cracks = 0, uploaded = 0, i = 0;
    for (const entry of w.districtV2.buildings) for (const p of entry.glass.panes) {
      if (p.stage === 'cracked') {
        cracks++;
        if (Math.abs(attr[i*4+3] - p.stress) < 1e-5) uploaded++;
      }
      i++;
    }
    return { cracks, uploaded };
  })()`);
  await shot('01-cracked-glass', glassView.eye, glassView.target);
  await page.key('r');
  const lowPane = await page.evaluate(`(() => {
    const w = __fly.world;
    const p = w.districtV2.buildings[0].glass.panes.find(p => p.normal[0] < -0.99 && p.storey === 0);
    const [x,y,z] = p.pos;
    w.pressureWave([x+0.65,y-8,z], [x+0.65,y+8,z], 8, 270);
    return [x,y,z];
  })()`);
  await step(14);
  const [gx,gy,gz] = lowPane;
  await shot('glass-break', [gx-8,gy-4,3.2], [gx-1,gy,gz]);
  await step(170);
  report.glassDebris = await page.evaluate(`(async () => {
    const w = __fly.world, sim = w.debrisSim, {device} = sim;
    const count = Math.min(sim.getStats().emittedTotal, sim.maxDebris);
    if (!count) throw Error('No glass emitted by street pass');
    const bytes = count * 64;
    const read = device.createBuffer({size:bytes, usage:GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(sim.debrisBuffer, 0, read, 0, bytes);
    device.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const range=read.getMappedRange(), f=new Float32Array(range), u=new Uint32Array(range);
    const bins = new Map(); let alive=0, onStreet=0, flat=0;
    for(let i=0;i<f.length;i+=16){
      if ((u[i+15]&15)!==2 || f[i+3]<=0) continue;
      alive++;
      if (!(u[i+15]&16) || f[i+2]>0.02) continue;
      onStreet++;
      if (Math.abs(f[i+8])+Math.abs(f[i+9])<0.03) flat++;
      if (f[i] > ${gx}-0.65) continue;
      const key = Math.floor(f[i]/2)+','+Math.floor(f[i+1]/2);
      const bin=bins.get(key) || {x:0,y:0,n:0};
      bin.x+=f[i]; bin.y+=f[i+1]; bin.n++; bins.set(key,bin);
    }
    read.unmap();read.destroy();
    const best=[...bins.values()].sort((a,b)=>b.n-a.n)[0];
    return {alive,onStreet,flat,cluster:best && [best.x/best.n,best.y/best.n],inCluster:best?.n};
  })()`);
  assert.ok(report.glassDebris.onStreet > 10 && report.glassDebris.flat === report.glassDebris.onStreet, 'glass lies flat on the street');
  const [shardX,shardY] = report.glassDebris.cluster;
  await shot('glass-at-rest', [shardX-2.1,shardY-1.1,1.2], [shardX,shardY,0]);

  await page.key('r');
  const car = await page.evaluate(`(() => {
    const w = __fly.world;
    const cars = w.districtV2.streetProps.cars;
    const ranked = cars.map(c => ({ c, spacing: Math.min(...cars.filter(o => o !== c).map(o => Math.hypot(o.center[0]-c.center[0], o.center[1]-c.center[1]))) }));
    const car = ranked.sort((a,b) => b.spacing-a.spacing)[0].c;
    return { center: car.center, chassis: car.chassisBodyId, id: car.id, heading: car.heading };
  })()`);
  const [cx, cy, cz] = car.center;
  const carEye = (pos) => [pos[0] + 7 * Math.cos(car.heading + 0.85), pos[1] + 7 * Math.sin(car.heading + 0.85), pos[2] + 3.7];
  await shot('02-parked-car', carEye(car.center), car.center);
  await page.evaluate(`__fly.world.blast(${JSON.stringify([cx,cy,cz+0.4])}, 4.5)`);
  const carPose = async () => page.evaluate(`(async () => {
    const w = __fly.world, car = w.districtV2.streetProps.cars[${car.id}];
    const layout = await import('/src/physics/types.ts');
    const data = await w.solver.readBodies();
    const bonds = await w.solver.readBonds();
    const bondFlags = new Uint32Array(bonds.buffer, bonds.byteOffset, bonds.length);
    const intact = id => Boolean(bondFlags[id*layout.BOND_STRIDE_FLOATS+2] & layout.BondFlag.Active);
    const u = new Uint32Array(data.buffer, data.byteOffset, data.length);
    const i = car.chassisBodyId * layout.BODY_STRIDE_FLOATS;
    const cabin = car.cabinBodyId * layout.BODY_STRIDE_FLOATS;
    const ground = w.heightfield.sampleHeight(data[i], data[i+1]);
    const wheels = car.wheelBodyIds;
    const wheelMesh = w.v2Renderer.vehicleMeshes.find(mesh =>
      mesh.geometry.getAttribute('aVehicleBodyId').array.includes(wheels[0]));
    const vertices = wheelMesh.geometry.getAttribute('position');
    const wheelClearance = wheels.map(id => {
      const o = id * layout.BODY_STRIDE_FLOATS;
      const [qx,qy,qz,qw] = data.subarray(o+layout.B_QUAT_X, o+layout.B_QUAT_W+1);
      const [hx,hy,hz] = data.subarray(o+layout.B_HALF_X, o+layout.B_HALF_Z+1);
      const zx = 2*(qx*qz-qw*qy)*hx, zy = 2*(qy*qz+qw*qx)*hy, zz = (1-2*(qx*qx+qy*qy))*hz;
      let bottom = Infinity;
      for (let j=0;j<vertices.count;j++) {
        bottom = Math.min(bottom, zx*vertices.getX(j) + zy*vertices.getY(j) + zz*vertices.getZ(j));
      }
      return data[o+2] + bottom - w.heightfield.sampleHeight(data[o],data[o+1]);
    });
    return { pos: Array.from(data.slice(i, i+3)), chassisHeight: data[i+2]-ground,
      cabinWeldIntact: intact(car.bondIds[0]), attachedWheels: car.bondIds.slice(-4).filter(intact).length,
      detachedWheelClearance: wheelClearance.filter((_,j) => !intact(car.bondIds[7+j])),
      cabinDistance: Math.hypot(data[cabin]-data[i], data[cabin+1]-data[i+1], data[cabin+2]-data[i+2]),
      burnt: !!(u[i+layout.B_FLAGS] & layout.BodyFlag.Burnt),
      heat: layout.unpackBodyHeat(u[i+layout.B_FLAGS]), exploded: car.exploded };
  })()`);
  await step(35);
  const fire = await carPose();
  await shot('03-car-detonation', carEye(fire.pos), fire.pos);
  // Let the fuel fire and its last soot puffs clear the parked shell.
  await step(1000);
  report.wreck = await carPose();
  await shot('04-settled-wreck', carEye(report.wreck.pos), report.wreck.pos);

  await page.key('r');
  const [sx,sy] = await page.evaluate(`(() => {
    const w = __fly.world, streets = w.district.streets;
    const x = streets.xs[0], y = streets.ys[0];
    w.groundShock([x,y,0],9,1.1);
    return [x,y];
  })()`);
  await step(70);
  await shot('05-crater-ejecta', [sx+8,sy-17,24], [sx,sy,0]);
  await step(700);
  await shot('06-settled-crater', [sx+8,sy-17,24], [sx,sy,-0.4]);

  await page.key('r');
  const target = await page.evaluate(`(() => {
    const w = __fly.world;
    const b = w.districtV2.buildings.find(b => b.data.storeys <= 8) || w.districtV2.buildings[0];
    const wall = b.data.pieces.find(p => p.kind === 'core-wall' && p.storey === b.data.storeys - 2);
    if (!wall) throw Error('No beam target');
    const roof = b.data.pieces.find(p => p.kind === 'slab' && p.storey === b.data.storeys - 1);
    w.blast(roof.pos, 1);
    w.beam(wall.pos, [0,1,0], 3, 0.5);
    return { id:b.id, center:b.data.center, height:b.hi[2] };
  })()`);
  await step(2);
  report.partialCollapseRebar = await page.evaluate(`(() => {
    const w = __fly.world, b = w.districtV2.buildings[${target.id}];
    return w.fractureAttachments.getVisibleRebar(b.sim, b.rebar).length;
  })()`);
  await page.evaluate(`(() => {
    const z = ${target.height}/2;
    __fly.world.blast([${target.center[0]},${target.center[1]},z],z + 18,1.4);
  })()`);
  const sleepProbeId = await page.evaluate(`(async () => {
    const m = await import('/src/physics/types.ts');
    return __fly.world.solver.addBodies([{ pos: [-100,-100,0.25], halfExtents: [0.25,0.25,0.25], mass: 1, flags: m.BodyFlag.Concrete }]);
  })()`);
  await step(840);
  const [x,y] = target.center;
  await shot('07-settled-collapse', [x+32,y-39,10], [x,y,8]);
  report.collapse = await page.evaluate(`(async () => {
    const w = __fly.world, b = w.districtV2.buildings[${target.id}];
    const m = await import('/src/physics/types.ts');
    const data = await w.solver.readBodies();
    const u = new Uint32Array(data.buffer, data.byteOffset, data.length);
    let fixedFragments = 0;
    for (let id=w.districtV2.bodies.length; id<w.solver.bodyCount; id++) {
      const o=id*m.BODY_STRIDE_FLOATS, flags=u[o+m.B_FLAGS];
      if ((flags & m.BodyFlag.Static) && (flags & m.BodyFlag.FracturedChunk) && !(flags & m.BodyFlag.Parked)
        && data[o+2]>3 && data[o]>=b.lo[0]-1 && data[o]<=b.hi[0]+1 && data[o+1]>=b.lo[1]-1 && data[o+1]<=b.hi[1]+1) fixedFragments++;
    }
    return {standing: b.sim.standingCount, fixedFragments, visibleRebar: w.fractureAttachments.getVisibleRebar(b.sim,b.rebar).length, nan: w.v2Stats().nanBodies,
      sleepAge: data[${sleepProbeId} * m.BODY_STRIDE_FLOATS + m.B_SLEEP_TIMER]};
  })()`);
  await page.key('r');
  await step(20);
  report.reset = await page.evaluate('__fly.v2Stats()');
  report.errors = [...await page.evaluate('__fly.state().errors'), ...page.problems().filter(s => /^(error:|EXCEPTION)/.test(s))];
  await page.evaluate('document.exitPointerLock()');
  await page.goto(new URL('sandbox.html?scene=hero', base).href);
  await page.until('Boolean(window.__sandbox)');
  await page.evaluate('__sandbox.ready');
  await page.evaluate('__sandbox.blastHero(0,0,25,12,26)');
  // Sample free-running frames separately from screenshot capture.
  report.sandboxFrames = await page.evaluate(`new Promise(resolve => {
    const frames = []; let last;
    function frame(t) {
      if (last !== undefined) frames.push(t-last);
      last=t;
      if (frames.length < 420) return requestAnimationFrame(frame);
      frames.sort((a,b)=>a-b);
      resolve({ medianMs:frames[210], p95Ms:frames[398], worstMs:frames[419] });
    }
    requestAnimationFrame(frame);
  })`);
  report.sandboxAtSevenSeconds = await page.evaluate('__sandbox.auditFloating()');
  await page.evaluate('__sandbox.stepFrames(420)');
  await page.shot(resolve(out, '08-sandbox-collapse.jpg'), 93);
  report.sandbox = await page.evaluate('__sandbox.auditFloating()');
  report.errors.push(...await page.evaluate('__sandbox.errors || []'), ...page.problems().filter(s => /^(error:|EXCEPTION)/.test(s)));
  console.log(JSON.stringify({adapter: report.adapter, crack: report.crack, wreck: report.wreck, collapse: report.collapse, errors: report.errors}));
  assert.ok(report.crack.cracks > 0 && report.crack.uploaded === report.crack.cracks, 'cracked panes uploaded');
  assert.ok(report.wreck.exploded && report.wreck.burnt && report.wreck.heat < 0.1, 'wreck cooled');
  assert.ok(report.wreck.chassisHeight >= -0.1 && report.wreck.chassisHeight < 2.6, 'settled wreck is on street');
  assert.ok(report.wreck.cabinWeldIntact && Math.abs(report.wreck.cabinDistance - 0.58) < 0.12, 'wreck cabin remains welded to chassis');
  assert.equal(report.wreck.attachedWheels, 2, 'one axle stays on the settled wreck');
  assert.ok(report.wreck.detachedWheelClearance.every(gap => Math.abs(gap)<0.035), 'loose tyres rest on their visible treads or sidewalls');
  assert.equal(report.collapse.standing, 0, 'target fully demolished');
  assert.ok(report.partialCollapseRebar > 0, 'partial damage exposes rods on surviving supports');
  assert.equal(report.collapse.visibleRebar, 0, 'no static rebar above a completely demolished target');
  assert.equal(report.collapse.fixedFragments, 0, 'no fixed fragments above demolished target');
  assert.equal(report.collapse.nan, 0);
  assert.equal(report.sandbox.floatingSleeping, 0, 'sandbox sleeping bodies have support');
  assert.equal(report.sandbox.floatingStandingPieces, 0, 'sandbox standing pieces have support');
  assert.equal(report.sandbox.nanBodies, 0);
  assert.ok(report.sandbox.maxBodyZ < 30, 'late rubble stays below the upper half of the original 59 m tower');
  assert.ok(report.collapse.sleepAge >= 4.5, 'grounded sleeping debris accumulates eligibility for compaction');
  assert.equal(report.reset.carsExploded + report.reset.glassBroken + report.reset.fracturedPieces, 0);
  assert.deepEqual(report.errors, []);
} finally {
  writeFileSync(resolve(out,'audit.json'), JSON.stringify(report,null,2));
  await page.close();
}
process.exit(0);
