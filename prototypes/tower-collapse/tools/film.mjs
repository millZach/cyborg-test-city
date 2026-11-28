// npm run film: each trigger with dust on and with dust off, as four clips of 12 s at 1280x720
// and 60 frames a second in captures/, with a contact sheet (a frame a second) beside each.
//
// The page is stepped at a fixed 1/60 s and every frame is grabbed, so a film looks the same on
// a slow day as on a fast one. That makes it worthless for timing: see tools/time.mjs for that.
//   node tools/film.mjs [--only "1:1,2:0"] [--detail 1] [--seconds 12] [--suffix -detail2]
import { spawn, spawnSync } from 'node:child_process';
import { existsSync, statSync } from 'node:fs';
import { resolve } from 'node:path';
import { CAPTURES, launch, logPid, needMemory, serve } from './browser.mjs';

const args = process.argv.slice(2);
const flag = (name, fallback) => { const i = args.indexOf(`--${name}`); return i >= 0 ? args[i + 1] : fallback; };
const seconds = Number(flag('seconds', 12));
const detail = Number(flag('detail', 1));
const suffix = flag('suffix', '');
const combos = flag('only', '1:1,1:0,2:1,2:0').split(',').map((c) => c.split(':').map(Number));
const FPS = 60;
const LEAD = 30; // frames of the tower standing before the cut

needMemory();
const server = await serve(5331);
const page = await launch({ headless: true });
let failed = false;
try {
  for (const [trigger, dust] of combos) {
    const name = `trigger${trigger}-dust-${dust ? 'on' : 'off'}${suffix}`;
    const clip = resolve(CAPTURES, `${name}.mp4`);
    const sheet = resolve(CAPTURES, `${name}.sheet.jpg`);
    await page.goto(`${server.url}?film=1&dust=${dust}&detail=${detail}&${flag('query', '')}`);
    await page.until('window.__tower && (window.__tower.ready || window.__tower.error)');
    const err = await page.evaluate('window.__tower.error ?? null');
    if (err) throw new Error(err);
    // (the first frame builds every pipeline: several seconds, once)
    await page.evaluate('window.__tower.filmStep(2)', 120);
    await page.evaluate('window.__tower.reset()');
    const ffmpeg = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-c:v', 'mjpeg', '-framerate', String(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '19', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', clip], { stdio: ['pipe', 'inherit', 'inherit'] });
    logPid('ffmpeg', ffmpeg.pid, `encoding ${name}.mp4`);
    const done = new Promise((r) => ffmpeg.on('close', r));
    const total = Math.round(seconds * FPS);
    const t0 = Date.now();
    for (let f = 0; f < total; f++) {
      if (f === LEAD) await page.evaluate(`window.__tower.trigger(${trigger})`);
      await page.evaluate('window.__tower.filmStep(1)', 60);
      const jpeg = await page.shot(null, 93);
      if (!ffmpeg.stdin.write(jpeg)) await new Promise((r) => ffmpeg.stdin.once('drain', r));
      if (f % 120 === 119) console.log(`${name}: frame ${f + 1}/${total}`, JSON.stringify(await page.evaluate('(({ time, phase, loose, frozen, carried, bad }) => ({ time, phase, loose, frozen, carried, bad }))(window.__tower.counts())')));
    }
    ffmpeg.stdin.end();
    const code = await done;
    logPid('ffmpeg', ffmpeg.pid, `finished (exit ${code})`);
    const end = await page.evaluate('window.__tower.counts()');
    console.log(`${name}: ${total} frames in ${((Date.now() - t0) / 1000).toFixed(0)} s, ended`, JSON.stringify({ phase: end.phase, loose: end.loose, frozen: end.frozen, bad: end.bad, errors: end.errors }));
    // a frame a second, from half a second in: 12 frames, 4 across
    const r = spawnSync('ffmpeg', ['-y', '-loglevel', 'error', '-i', clip, '-vf', `select='not(mod(n-${LEAD}\\,${FPS}))',scale=640:360,tile=4x${Math.ceil(seconds / 4)}`, '-frames:v', '1', '-q:v', '3', sheet]);
    if (r.status !== 0) console.log('contact sheet failed:', r.stderr?.toString().slice(0, 300));
    console.log(`${name}: ${existsSync(clip) ? (statSync(clip).size / 1e6).toFixed(1) + ' MB clip' : 'NO CLIP'}, ${existsSync(sheet) ? 'sheet written' : 'NO SHEET'}`);
    if (page.logs.length) console.log('page problems:\n' + [...new Set(page.logs)].slice(0, 8).join('\n'));
    page.logs.length = 0;
  }
} catch (e) {
  failed = true;
  console.log('FAILED:', e.message);
  if (page.logs.length) console.log('page problems:\n' + [...new Set(page.logs)].slice(0, 8).join('\n'));
}
await page.close();
await server.close();
process.exit(failed ? 1 : 0);
