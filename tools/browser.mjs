// Serving the pages and driving them in Edge over the DevTools protocol, with no test library.
// The Edge flags are the ones that give the real NVIDIA adapter on Zach's laptop (headless too).
// Every server and browser started here is logged with its process ID in captures/pids.log,
// and stopped by that ID. Ported from the tower prototype's tools/browser.mjs.
import { spawn, spawnSync } from 'node:child_process';
import { appendFileSync, existsSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';

export const ROOT = resolve(fileURLToPath(import.meta.url), '..', '..');
export const CAPTURES = resolve(ROOT, 'captures');
const EDGE = process.env.EDGE ?? ['C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', 'C:/Program Files/Microsoft/Edge/Application/msedge.exe'].find((p) => existsSync(p));
mkdirSync(CAPTURES, { recursive: true });

export const args = process.argv.slice(2);
/** `--name value` from the command line, or `fallback`. */
export const flag = (name, fallback) => {
  const i = args.indexOf(`--${name}`);
  return i >= 0 ? args[i + 1] : fallback;
};

export function logPid(role, pid, note = '') {
  appendFileSync(resolve(CAPTURES, 'pids.log'), `${new Date().toISOString()} ${role} pid ${pid} ${note}\n`);
  console.log(`[pid] ${role} ${pid} ${note}`);
}

/** The pages, served by Vite's dev server inside this process (ports 5341 to 5349 are the tools'; 5340 is `npm run dev`). */
export async function serve(port = 5341) {
  const { createServer } = await import('vite');
  const server = await createServer({ root: ROOT, logLevel: 'warn', server: { host: '127.0.0.1', port, strictPort: true, hmr: false } });
  await server.listen();
  logPid('vite-server (this node process)', process.pid, `port ${port} started`);
  return {
    url: `http://127.0.0.1:${port}/`,
    close: async () => {
      await server.close();
      logPid('vite-server (this node process)', process.pid, `port ${port} stopped`);
    },
  };
}

export async function launch({ headless = true, width = 1280, height = 720, uncapped = false } = {}) {
  if (!EDGE) throw new Error('Edge not found: set EDGE to msedge.exe');
  const port = 9400 + Math.floor(Math.random() * 300);
  const profile = resolve(ROOT, `.edge-profile-${port}`);
  mkdirSync(profile, { recursive: true });
  const flags = [
    `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, '--no-first-run', '--no-default-browser-check',
    `--window-size=${width},${height + (headless ? 0 : 90)}`, '--enable-unsafe-webgpu', '--ignore-gpu-blocklist', '--mute-audio',
    '--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows',
    '--force-high-performance-gpu', '--enable-features=WebGPUDeveloperFeatures', '--disable-features=msEdgeSidebarV2,msHubApps',
    // No extensions, sync or first-run pages: on Zach's laptop a machine-installed extension otherwise opens its own
    // sign-in tab about 9 s after launch, which hides the test page and stops its animation frames (it looks exactly
    // like a GPU hang), and is a request to an outside service these tools have no business making.
    '--disable-extensions', '--disable-component-extensions-with-background-pages', '--disable-sync', '--disable-default-apps', '--disable-component-update', '--no-pings',
  ];
  if (uncapped) flags.push('--disable-gpu-vsync', '--disable-frame-rate-limit');
  if (headless) flags.push('--headless=new');
  else flags.push('--window-position=40,40');
  flags.push('about:blank');
  const edge = spawn(EDGE, flags, { stdio: 'ignore' });
  logPid(`edge (${headless ? 'headless' : 'windowed'})`, edge.pid, 'started');

  let target;
  for (let i = 0; i < 60 && !target; i++) {
    await sleep(250);
    try {
      target = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find((t) => t.type === 'page');
    } catch {}
  }
  if (!target) {
    spawnSync('taskkill', ['/PID', String(edge.pid), '/T', '/F']);
    throw new Error('no devtools target');
  }
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  let id = 0;
  const pending = new Map();
  const logs = [];
  ws.onmessage = (m) => {
    const d = JSON.parse(m.data);
    if (d.id && pending.has(d.id)) {
      pending.get(d.id)(d);
      pending.delete(d.id);
    } else if (d.method === 'Runtime.consoleAPICalled') {
      const text = d.params.args.map((a) => a.value ?? a.description ?? '').join(' ').slice(0, 1500);
      if (d.params.type === 'error' || d.params.type === 'warning') logs.push(`${d.params.type}: ${text}`);
    } else if (d.method === 'Runtime.exceptionThrown') {
      logs.push('EXCEPTION ' + (d.params.exceptionDetails?.exception?.description ?? d.params.exceptionDetails?.text ?? '').slice(0, 1500));
    }
  };
  const send = (method, params = {}) => new Promise((r) => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
  /** Evaluate in the page; gives up after `seconds` (a hung GPU process never answers). */
  const evaluate = async (expression, seconds = 90) => {
    const r = await Promise.race([
      send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true }),
      sleep(seconds * 1000).then(() => ({ timedOut: true })),
    ]);
    if (r.timedOut) throw new Error(`the page did not answer in ${seconds} s: ${expression.slice(0, 80)}`);
    if (r.result?.exceptionDetails) throw new Error('page: ' + (r.result.exceptionDetails.exception?.description ?? r.result.exceptionDetails.text));
    return r.result?.result?.value;
  };
  await send('Page.enable');
  await send('Runtime.enable');
  // headless: an exact viewport, for stills and films. A real window keeps its own size and pixel ratio.
  if (headless) await send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: false });

  const page = {
    pid: edge.pid,
    port,
    logs,
    send,
    evaluate,
    goto: async (url) => { await send('Page.navigate', { url }); },
    /** Wait until `expression` is truthy in the page. */
    until: async (expression, seconds = 90, poll = 200) => {
      const end = Date.now() + seconds * 1000;
      while (Date.now() < end) {
        const v = await evaluate(expression).catch(() => null);
        if (v) return v;
        await sleep(poll);
      }
      throw new Error(`timed out waiting for ${expression}\n${logs.slice(0, 12).join('\n')}`);
    },
    /** Open the harness at `url` and wait for the district to be up. Throws what the page says if it could not start. */
    open: async (url, seconds = 120) => {
      await page.goto(url);
      await page.until('window.__city && (window.__city.ready || window.__city.error)', seconds);
      const err = await evaluate('window.__city.error ?? null');
      if (err) throw new Error(err);
      return evaluate('window.__city.adapter');
    },
    /** A real key press (down and up), as a person's would arrive. */
    key: async (k) => {
      const code = k.length === 1 ? k.toUpperCase().charCodeAt(0) : { ArrowLeft: 37, ArrowUp: 38, ArrowRight: 39, ArrowDown: 40, Shift: 16 }[k] ?? 0;
      for (const type of ['keyDown', 'keyUp']) await send('Input.dispatchKeyEvent', { type, key: k, text: type === 'keyDown' && k.length === 1 ? k : undefined, windowsVirtualKeyCode: code });
    },
    /** A screenshot as a Buffer (jpeg), or written to `file`. */
    shot: async (file, quality = 90) => {
      const r = await send('Page.captureScreenshot', { format: 'jpeg', quality });
      const data = Buffer.from(r.result.data, 'base64');
      if (file) writeFileSync(file, data);
      return data;
    },
    problems: () => {
      const seen = [...new Set(logs)];
      logs.length = 0;
      return seen;
    },
    close: async () => {
      try { ws.close(); } catch {}
      spawnSync('taskkill', ['/PID', String(edge.pid), '/T', '/F']);
      await sleep(600);
      const still = spawnSync('tasklist', ['/FI', `PID eq ${edge.pid}`, '/NH']).stdout?.toString() ?? '';
      logPid(`edge (${headless ? 'headless' : 'windowed'})`, edge.pid, still.includes(String(edge.pid)) ? 'STILL RUNNING after taskkill' : 'stopped');
      try { rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 300 }); } catch {}
    },
  };
  return page;
}

/** Free physical memory in GB (Windows). */
export function freeMemoryGb() {
  const r = spawnSync('powershell', ['-NoProfile', '-Command', '(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory']);
  const kb = Number(r.stdout?.toString().trim());
  return Number.isFinite(kb) ? kb / 1048576 : NaN;
}

/** Stop, rather than start a heavy step, with under `gb` of memory free. */
export function needMemory(gb = 3) {
  const free = freeMemoryGb();
  console.log(`free memory ${free.toFixed(1)} GB`);
  if (free < gb) throw new Error(`only ${free.toFixed(1)} GB of memory free (need ${gb}): stopping`);
}

/** Refuse anything but the real NVIDIA adapter: a timing on a software adapter is worthless. */
export function needGpu(adapter) {
  if (adapter.fallback || !/nvidia/i.test(adapter.vendor)) throw new Error(`not the NVIDIA adapter: ${JSON.stringify(adapter)}`);
}
