// node tools/city-flight-check.mjs [--url http://127.0.0.1:5340/] [--out captures/stills/city-flight]
import assert from 'node:assert/strict';
import { mkdirSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { setTimeout as wait } from 'node:timers/promises';
import { flag, CAPTURES, launch, needGpu } from './browser.mjs';

const base = flag('url', 'http://127.0.0.1:5340/');
const out = resolve(flag('out', resolve(CAPTURES, 'stills', 'city-flight')));
mkdirSync(out, { recursive: true });
const page = await launch({ width: 1440, height: 900 });
const report = {};
function key(code, down) {
  const letter = code === 'Space' ? ' ' : code.slice(3);
  return page.send('Input.dispatchKeyEvent', {
    type: down ? 'keyDown' : 'keyUp',
    code,
    key: letter.toLowerCase(),
    windowsVirtualKeyCode: letter.charCodeAt(0),
  });
}

async function checkSandbox() {
  await page.goto(new URL('sandbox.html?scene=hero',base).href);
  await page.until('!!window.__sandbox');
  await page.evaluate('__sandbox.ready.then(()=>true)');
  await page.send('Page.bringToFront');
  await page.send('Emulation.setFocusEmulationEnabled', {enabled:true});
  await key('KeyF',true);
  await page.until('qaAudio.starts.some(s=>s.loop) && qaAudio.peak > 0.001');
  await key('KeyF',false);
  const blastCount = 'qaAudio.starts.filter(s=>!s.loop && s.duration>3 && s.duration<3.4).length';
  const before = await page.evaluate(blastCount);
  await page.key('0');
  await page.until(blastCount + ' > ' + before);
  report.sandboxAudio = await page.evaluate('qaAudio');
  assert.deepEqual(await page.evaluate('__sandbox.errors'), []);
}

try {
  // Observe the real sound graph downstream of the game's master compressor.
  await page.send('Page.addScriptToEvaluateOnNewDocument', { source: `(() => {
    const qa = window.qaAudio = { starts: [], peak: 0, decoded: [] };
    const connect = AudioNode.prototype.connect;
    AudioNode.prototype.connect = function(...args) {
      if (this instanceof GainNode && args[0] === this.context.destination) {
        const analyser = this.context.createAnalyser();
        connect.call(this, analyser);
        const samples = new Float32Array(512);
        setInterval(() => {
          analyser.getFloatTimeDomainData(samples);
          for (const x of samples) qa.peak = Math.max(qa.peak, Math.abs(x));
        }, 15);
      }
      return connect.apply(this, args);
    };
    const decode = BaseAudioContext.prototype.decodeAudioData;
    BaseAudioContext.prototype.decodeAudioData = function(bytes, ...args) {
      return decode.call(this, bytes, ...args).then(buf => {qa.decoded.push(buf.duration); return buf;});
    };
    const start = AudioBufferSourceNode.prototype.start;
    AudioBufferSourceNode.prototype.start = function(...args) {
      qa.starts.push({duration:this.buffer?.duration, loop:this.loop});
      return start.apply(this,args);
    };
  })()` });
  const film = flag('mode', 'film') === 'film';
  if (film) await checkSandbox();
  await page.goto(new URL('fly.html?seed=7' + (film ? '&film=1&hud=0' : ''), base).href);
  await page.until('window.__fly?.ready || window.__fly?.error');
  assert.equal(await page.evaluate('__fly.error'), null);
  if (!film) await page.until('__fly.load.flowingMs > 0');
  report.gpu = await page.evaluate('__fly.adapter');
  needGpu(report.gpu);
  const evalGame = expr => page.evaluate(expr);
  const step = n => film ? evalGame('__fly.filmStep(' + n + ')') :
    evalGame('new Promise(resolve=>{let left=' + n + ';function frame(){if(--left===0)resolve();else requestAnimationFrame(frame)}requestAnimationFrame(frame)})');
  const click = async () => {
    for (const type of ['mousePressed','mouseReleased']) await page.send('Input.dispatchMouseEvent',{type,button:'left',x:720,y:450,clickCount:1});
  };
  const shot = name => page.shot(resolve(out, name + '.jpg'), 94);
  const state = () => evalGame('__fly.state()');
  await click();
  const initial = await state();
  await key('KeyW',true); await step(16); await key('KeyW',false);
  const walked = await state();
  assert.ok(Math.hypot(walked.pos[0]-initial.pos[0],walked.pos[1]-initial.pos[1])>0.1, 'walked from spawn');
  await key('Space',true); await step(7); await key('Space',false); await step(3);
  await key('Space',true); await step(4); await key('Space',false);
  assert.equal((await state()).mode,'flying');
  await page.until('qaAudio.decoded.length === 5');
  report.city = await evalGame(`(() => {const w=__fly.world;return {extent:w.district.extent,streets:w.district.streets,buildings:w.district.buildings.length,stats:w.v2Stats()};})()`);
  const sceneShot = async (name, eye, target) => {
    await evalGame(`(async () => {
      const entry = performance.getEntriesByType('resource').find(r=>r.name.includes('/three_webgpu.js'));
      const {PerspectiveCamera}=await import(entry?.name || '/node_modules/three/build/three.webgpu.js');
      const cam=new PerspectiveCamera(43,innerWidth/innerHeight,0.13,14000);
      cam.up.set(0,0,1); cam.position.fromArray(${JSON.stringify(eye)}); cam.lookAt(...${JSON.stringify(target)});
      __fly.world.render(cam); await new Promise(requestAnimationFrame);
    })()`);
    await shot(name);
  };
  const move = (pos,yaw,pitch,mode='flying') => evalGame(`__fly.teleport(${JSON.stringify(pos)},[0,0,0],${yaw},${pitch},'${mode}')`);
  const peak = await evalGame('__fly.world.district.buildings.reduce((a,b)=>Math.hypot(a.x,a.y)>Math.hypot(b.x,b.y)?a:b)');
  const e = report.city.extent;
  if (film) {
    await sceneShot('01-district', [e*1.35,-e*1.58,e*1.02], [0,0,16]);
    const {center:car, heading} = await evalGame('__fly.world.districtV2.streetProps.cars[20]');
    const front = [Math.cos(heading),Math.sin(heading)];
    await sceneShot('02-parked-car', [car[0]+4.5*front[0]+5.3*front[1],car[1]+4.5*front[1]-5.3*front[0],1.8],[car[0],car[1],0.78]);
    await sceneShot('08-rear-quarter', [car[0]+5.6,car[1]-4.7,2.25],[car[0],car[1],0.85]);
    const blue = await evalGame('__fly.world.districtV2.streetProps.cars[18].center');
    await sceneShot('10-slate-sedan', [blue[0]-4.5,blue[1]+4.1,1.6], [blue[0],blue[1],0.8]);
    await sceneShot('03-architecture', [peak.lo[0]-20,peak.lo[1]-15,3], [peak.x,peak.y,13]);
    await sceneShot('09-lobby', [peak.lo[0]-9,peak.y-2,1.7], [peak.lo[0],peak.y,2.35]);
    const {axis,a0,a1,z0,z1} = peak.stencil;
    const sign = (axis === 0 ? peak.x : peak.y) >= 0 ? 1 : -1;
    const face = [peak.x,peak.y,(z0+z1)*0.5];
    face[axis] = (sign > 0 ? peak.hi : peak.lo)[axis];
    face[1-axis] = (a0+a1)*0.5;
    const observer = [...face];
    observer[axis] += 15*sign; observer[1-axis] += 4; observer[2] -= 2;
    await sceneShot('11-building-number', observer, face);
    await sceneShot('07-street', [-30,-73,2.1], [-28,-5,9]);
  }
  await move([-29,-39,12],Math.PI/2,-0.74);
  await key('KeyF',true); await step(12);
  report.streetBeams = (await state()).beams;
  assert.equal(report.streetBeams.length,2);
  assert.ok(report.streetBeams.every(b=>b.hit === 'ground'));
  assert.ok(Math.abs(report.streetBeams[0].end[0]-report.streetBeams[1].end[0])>1.8, 'split heat tracks');
  if (film) {
    await shot('04-eye-beams-chase');
    await sceneShot('05-eye-beams-street', [-30,-8,2.0],[-29,-33,6.3]);
  }
  await key('KeyF',false); await step(8);
  const wall = [peak.lo[0]-8,peak.y,8];
  await move(wall,0,0);
  await key('KeyF',true); await step(17);
  report.wallBeams = (await state()).beams;
  assert.ok(report.wallBeams.some(b=>b.hit && b.hit!=='ground'),'cut outer building');
  if (film) await shot('06-eye-beams-wall');
  await key('KeyF',false); await click(); await step(16);
  if (!film) {
    await evalGame('__fly.startTiming()');
    await key('KeyF',true); await wait(3200); await key('KeyF',false);
    report.timing=await evalGame('__fly.stopTiming()');
  }
  const parked = await evalGame('__fly.world.districtV2.streetProps.cars[20].center');
  await move([parked[0]-9,parked[1],2],0,-0.08);
  await evalGame(`__fly.world.blast(${JSON.stringify(parked)}, 5)`);
  await step(55);
  await move([peak.lo[0]-5,peak.y,6],0,0.1);
  if (!film) await evalGame('__fly.startTiming()');
  await evalGame(`__fly.world.blast([${peak.x},${peak.y},6],18,2.2)`);
  await step(180);
  if (!film) report.collapseTiming=await evalGame('__fly.stopTiming()');
  report.destruction=await evalGame('__fly.v2Stats()');
  assert.ok(report.destruction.carsExploded>0 && report.destruction.buildingsDown>0 && report.destruction.glassBroken>0);
  assert.equal(report.destruction.nanBodies,0);
  await move([0,0,110],0,0.85); await key('KeyF',true); await step(4);
  assert.ok((await state()).beams.every(b=>b.hit===null),'sky has no contact flare');
  await key('KeyF',false); await key('KeyR',true); await key('KeyR',false); await step(12);
  const reset=await evalGame('__fly.v2Stats()');
  assert.equal(reset.buildingsDown + reset.carsExploded + reset.glassBroken,0);
  report.audio = await evalGame('qaAudio');
  assert.ok(report.audio.peak>0.002 && report.audio.peak<=1.01,'non-silent mixed output without clipping');
  assert.ok(report.audio.starts.filter(s=>s.loop).length>=2,'jets and eyes made sound');
  for (const duration of report.audio.decoded) {
    assert.ok(report.audio.starts.some(s=>s.duration === duration), 'played the decoded ' + duration.toFixed(2) + ' second effect');
  }
  report.errors=[...(await state()).errors,...page.logs.filter(l=>/^(error:|EXCEPTION|warning:.*(?:TSL|WebGPU|sound))/i.test(l))];
  assert.deepEqual(report.errors,[]);
  console.log(JSON.stringify({buildings:report.city.buildings,beams:report.streetBeams,audio:report.audio.peak,timing:report.timing?.medianMs,errors:report.errors}));
} finally {
  writeFileSync(resolve(out,'report-' + flag('mode','film') + '.json'), JSON.stringify(report,null,2));
  await page.close();
}
process.exit(0);
