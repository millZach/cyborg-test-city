// npm run film: each scripted scene of the harness as a clip of 12 s at 1280x720 and 60 frames a
// second in captures/, with a contact sheet (a frame a second) beside it.
//
// The page is stepped at a fixed 1/60 s and every frame is grabbed, so a film looks the same on
// a slow day as on a fast one. That makes it worthless for timing: see tools/time.mjs for that.
//   node tools/film.mjs                                  the four clips: midblast, tube, shock, wave
//   node tools/film.mjs --only midblast --seconds 14     one of them, longer
//   node tools/film.mjs --only midblast --query "dust=0" --suffix -nodust
//   node tools/film.mjs --only close --query "eye=..&look=..&scene=midblast"   any view, any name
// A clip takes one to two minutes to film. One GPU job at a time: do not run two of these, or one beside time.mjs.
import { spawn, spawnSync } from 'node:child_process';
import { existsSync, statSync } from 'node:fs';
import { resolve } from 'node:path';
import { CAPTURES, flag, launch, logPid, needMemory, serve } from './browser.mjs';

const seconds = Number(flag('seconds', 12));
const suffix = flag('suffix', '');
const query = flag('query', '');
const names = flag('only', 'midblast,tube,shock,wave').split(',');
const FPS = 60;
const SCENES = ['midblast', 'tube', 'shock', 'wave', 'worst', 'stress'];

/** A contact sheet of `clip`: `count` frames, 4 across, from frame `first`, every `every` frames. */
function sheetOf(clip, sheet, first, every, count) {
  const last = first + every * (count - 1);
  const r = spawnSync('ffmpeg', ['-y', '-loglevel', 'error', '-i', clip, '-vf', `select='between(n\\,${first}\\,${last})*not(mod(n-${first}\\,${every}))',scale=640:360,tile=4x${Math.ceil(count / 4)}`, '-frames:v', '1', '-q:v', '3', sheet]);
  if (r.status !== 0) console.log('contact sheet failed:', r.stderr?.toString().slice(0, 300));
}

needMemory();
const server = await serve(Number(flag('port', 5341)));
const page = await launch({ headless: true });
let failed = false;
try {
  for (const name of names) {
    const file = `${name}${suffix}`;
    const clip = resolve(CAPTURES, `${file}.mp4`);
    const sheet = resolve(CAPTURES, `${file}.sheet.jpg`);
    const adapter = await page.open(`${server.url}debug.html?film=1${SCENES.includes(name) ? `&scene=${name}` : ''}&${query}`);
    // (the first frame builds every pipeline: several seconds, once)
    await page.evaluate('window.__city.filmStep(0)', 180);
    const ffmpeg = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-c:v', 'mjpeg', '-framerate', String(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '19', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', clip], { stdio: ['pipe', 'inherit', 'inherit'] });
    logPid('ffmpeg', ffmpeg.pid, `encoding ${file}.mp4`);
    const done = new Promise((r) => ffmpeg.on('close', r));
    const total = Math.round(seconds * FPS);
    const t0 = Date.now();
    for (let f = 0; f < total; f++) {
      await page.evaluate('window.__city.filmStep(1)', 90);
      const jpeg = await page.shot(null, 93);
      if (!ffmpeg.stdin.write(jpeg)) await new Promise((r) => ffmpeg.stdin.once('drain', r));
      if (f % 120 === 119) console.log(`${file}: frame ${f + 1}/${total}`, JSON.stringify(await page.evaluate('(({ time, loose, frozen, carried, gone, blocks, bad }) => ({ time: +time.toFixed(2), loose, frozen, carried, gone, blocks, bad }))(window.__city.stats())')));
    }
    ffmpeg.stdin.end();
    const code = await done;
    logPid('ffmpeg', ffmpeg.pid, `finished (exit ${code})`);
    const end = await page.evaluate('window.__city.stats()');
    console.log(`${file}: ${total} frames in ${((Date.now() - t0) / 1000).toFixed(0)} s on ${adapter.vendor} ${adapter.architecture}; ended`, JSON.stringify({ loose: end.loose, frozen: end.frozen, gone: end.gone, peakLoose: end.peakLoose, damage: end.damage, glass: end.glassBroken, bad: end.bad, errors: end.errors, log: end.tally.log }));
    // a frame a second, from half a second in: 12 frames, 4 across
    sheetOf(clip, sheet, 30, FPS, Math.ceil(seconds));
    // the pressure wave is over in half a second: a second sheet of it, a frame every twentieth of a second from the call
    // (the call comes at 1 s of world time, which is frame 51: the world has already taken nine steps rehearsing at load)
    if (name === 'wave') sheetOf(clip, resolve(CAPTURES, `${file}.detail.sheet.jpg`), 51, 3, 12);
    console.log(`${file}: ${existsSync(clip) ? (statSync(clip).size / 1e6).toFixed(1) + ' MB clip' : 'NO CLIP'}, ${existsSync(sheet) ? 'sheet written' : 'NO SHEET'}`);
    const problems = page.problems();
    if (problems.length) console.log('page problems:\n' + problems.slice(0, 8).join('\n'));
  }
} catch (e) {
  failed = true;
  console.log('FAILED:', e.message);
  const problems = page.problems();
  if (problems.length) console.log('page problems:\n' + problems.slice(0, 8).join('\n'));
}
await page.close();
await server.close();
process.exit(failed ? 1 : 0);
