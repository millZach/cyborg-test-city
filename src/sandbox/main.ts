// Milestone 1 + Milestone 2 WebGPU AVBD Physics Sandbox — entry point, camera controls,
// scene spawners (M1 piles/crater + M2 15-Storey Hero Building), HUD readout, and
// automated verification hook (window.__sandbox).

import * as THREE from 'three/webgpu';
import {
  buildHeroBuilding,
  HeroBuildingSim,
  type HeroDamageResult,
} from '../destruction/hero-building.ts';
import { GpuAvbdSolver } from '../physics/gpu/avbd-solver.ts';
import { DEFAULT_HEIGHTFIELD, DeformableHeightfield } from '../physics/heightfield.ts';
import { buildHullLibrary } from '../physics/shapes.ts';
import {
  B_ANG_X,
  B_ANG_Y,
  B_ANG_Z,
  B_FLAGS,
  B_HALF_X,
  B_HALF_Y,
  B_HALF_Z,
  B_INV_MASS,
  B_POS_X,
  B_POS_Y,
  B_POS_Z,
  B_QUAT_W,
  B_QUAT_X,
  B_QUAT_Y,
  B_QUAT_Z,
  B_SHAPE_ID,
  B_VEL_X,
  B_VEL_Y,
  B_VEL_Z,
  BODY_STRIDE_FLOATS,
  BodyFlag,
  type BodySpawn,
  type PackedHullLibrary,
  type Quat,
  SHAPE_OBB,
  type SolverStats,
  type Vec3,
} from '../physics/types.ts';
import { type SandboxAdapterInfo, SandboxRenderer } from './render.ts';

const MAX_BODIES = 12_288;
const MAX_BONDS = 16_384;
const FIXED_DT = 1 / 60;
const FRAME_HISTORY_LIMIT = 600;
const CONCRETE_DENSITY = 2.4; // tonnes / m^3

export interface FloatingAuditResult {
  totalDynamic: number;
  sleeping: number;
  floatingSleeping: number;
  worstFloatGap: number;
  nanBodies: number;
  belowGround: number;
  minBodyZ: number;
  maxBodyZ: number;
  maxBodyDist: number;
  inCraterCount: number;
  floatingStandingPieces: number;
}

export interface HeroLoadResult {
  bodyCount: number;
  bondCount: number;
  storeys: number;
  totalMass: number;
  standingStable: boolean;
  maxInitialUtil: number;
}

export interface HeroBlastSummary {
  removedCount: number;
  stressSolveMs: number;
  failedElementsCount: number;
  yieldingElementsCount: number;
  detachedCount: number;
  brokenBondsCount: number;
}

export interface HeroStateResult {
  standingCount: number;
  dynamicCount: number;
  activeBonds: number;
  brokenBonds: number;
  yieldedBonds: number;
  floatingStandingPieces: number;
}

export interface SandboxApi {
  ready: Promise<void>;
  adapter: SandboxAdapterInfo;
  errors: string[];
  stepOnce(): void;
  stepFrames(n: number): Promise<void>;
  spawnPile(count: number): void;
  carveCrater(
    x?: number,
    y?: number,
    radius?: number,
    depth?: number,
  ): { minZ: number; slabCount: number; dirtyBounds: [number, number, number, number] };
  blast(x: number, y: number, z: number, radius: number, strength: number): void;
  loadHeroBuilding(): Promise<HeroLoadResult>;
  blastHero(x: number, y: number, z: number, radius: number, strength?: number): HeroBlastSummary;
  getHeroState(): Promise<HeroStateResult>;
  setCamera(eye: [number, number, number], target: [number, number, number]): void;
  setSleepTint(on: boolean): void;
  getStats(): Promise<SolverStats & { fps: number; frameMsHistory: number[] }>;
  auditFloating(): Promise<FloatingAuditResult>;
}

declare global {
  interface Window {
    __sandbox?: SandboxApi;
  }
}

/** Deterministic Mulberry32 PRNG. */
function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Uniform random unit quaternion (Shoemake). */
function randomQuat(rng: () => number): Quat {
  const u1 = rng();
  const u2 = rng() * Math.PI * 2;
  const u3 = rng() * Math.PI * 2;
  const r1 = Math.sqrt(1 - u1);
  const r2 = Math.sqrt(u1);
  return [
    r1 * Math.sin(u2),
    r1 * Math.cos(u2),
    r2 * Math.sin(u3),
    r2 * Math.cos(u3),
  ];
}

/** Build a non-overlapping mixed OBB + Voronoi convex hull drop over (0, 0). */
function generatePileSpawns(count: number, hulls: PackedHullLibrary, seed = 1337): BodySpawn[] {
  const rng = createRng(seed + count * 17);
  const hullCount = hulls.templates.length;
  const spawns: BodySpawn[] = [];
  const clampedCount = Math.min(count, MAX_BODIES - 256);

  const pitchXY = clampedCount > 3000 ? 1.06 : 1.10;
  const pitchZ = clampedCount > 3000 ? 1.02 : 1.06;

  // Define column footprints: single tight column over (0,0) for <=3k; 5-column cluster for 10k.
  const columns: { cx: number; cy: number; r: number }[] =
    clampedCount <= 3000
      ? [{ cx: 0, cy: 0, r: Math.max(3.6, Math.min(6.4, Math.sqrt(clampedCount / 48))) }]
      : [
          { cx: 0, cy: 0, r: 6.2 },
          { cx: 12.2, cy: 0, r: 5.2 },
          { cx: -12.2, cy: 0, r: 5.2 },
          { cx: 0, cy: 12.2, r: 5.2 },
          { cx: 0, cy: -12.2, r: 5.2 },
        ];

  // Collect all (x, y) grid slots per layer across all columns.
  const layerSlots: [number, number][] = [];
  for (const col of columns) {
    const steps = Math.ceil(col.r / pitchXY);
    for (let gy = -steps; gy <= steps; gy++) {
      for (let gx = -steps; gx <= steps; gx++) {
        const lx = gx * pitchXY;
        const ly = gy * pitchXY;
        if (lx * lx + ly * ly <= col.r * col.r) {
          layerSlots.push([col.cx + lx, col.cy + ly]);
        }
      }
    }
  }

  let layer = 0;
  while (spawns.length < clampedCount) {
    // Rotate slot order per layer deterministically for organic top surface.
    const offset = (layer * 29) % layerSlots.length;
    const baseZ = 0.62 + layer * pitchZ;

    for (let k = 0; k < layerSlots.length && spawns.length < clampedCount; k++) {
      const [sx, sy] = layerSlots[(k + offset) % layerSlots.length];
      const jitterX = (rng() - 0.5) * 0.14;
      const jitterY = (rng() - 0.5) * 0.14;
      const jitterZ = (rng() - 0.5) * 0.08;

      const isObb = rng() < 0.35 || hullCount === 0;
      let shapeId: number;
      let halfExtents: Vec3;
      let mass: number;

      if (isObb) {
        shapeId = SHAPE_OBB;
        const hx = 0.22 + rng() * 0.16;
        const hy = 0.18 + rng() * 0.16;
        const hz = 0.14 + rng() * 0.14;
        // Clamp bounding radius <= 0.46 m so neighboring cells never overlap on spawn.
        const bound = Math.hypot(hx, hy, hz);
        const s = bound > 0.45 ? 0.45 / bound : 1.0;
        halfExtents = [hx * s, hy * s, hz * s];
        const vol = 8 * halfExtents[0] * halfExtents[1] * halfExtents[2];
        mass = Math.max(0.08, vol * CONCRETE_DENSITY);
      } else {
        const tmpl = hulls.templates[Math.floor(rng() * hullCount)];
        shapeId = tmpl.id;
        const scale = 0.30 + rng() * 0.14; // uniform scale -> boundingRadius <= 0.45 m
        halfExtents = [scale, scale, scale];
        const vol = tmpl.unitVolume * scale * scale * scale;
        mass = Math.max(0.08, vol * CONCRETE_DENSITY);
      }

      spawns.push({
        pos: [sx + jitterX, sy + jitterY, baseZ + jitterZ],
        quat: randomQuat(rng),
        vel: [0, 0, -0.5 - rng() * 0.5],
        angVel: [(rng() - 0.5) * 1.2, (rng() - 0.5) * 1.2, (rng() - 0.5) * 1.2],
        halfExtents,
        mass,
        shapeId,
        friction: 0.65,
        restitution: 0.06,
        flags: BodyFlag.None,
      });
    }
    layer++;
  }

  return spawns;
}

/** Compute exact world-space AABB and lowest point for a body (OBB or Voronoi hull). */
function computeBodyWorldBounds(
  px: number,
  py: number,
  pz: number,
  qx: number,
  qy: number,
  qz: number,
  qw: number,
  hx: number,
  hy: number,
  hz: number,
  shapeId: number,
  hulls: PackedHullLibrary,
): { minX: number; maxX: number; minY: number; maxY: number; minZ: number; maxZ: number; lowX: number; lowY: number } {
  const xx = qx * qx;
  const yy = qy * qy;
  const zz = qz * qz;
  const xy = qx * qy;
  const xz = qx * qz;
  const yz = qy * qz;
  const wx = qw * qx;
  const wy = qw * qy;
  const wz = qw * qz;

  const r00 = 1 - 2 * (yy + zz);
  const r01 = 2 * (xy - wz);
  const r02 = 2 * (xz + wy);
  const r10 = 2 * (xy + wz);
  const r11 = 1 - 2 * (xx + zz);
  const r12 = 2 * (yz - wx);
  const r20 = 2 * (xz - wy);
  const r21 = 2 * (yz + wx);
  const r22 = 1 - 2 * (xx + yy);

  if (shapeId === SHAPE_OBB || shapeId < 1 || shapeId > hulls.templates.length) {
    const ex = Math.abs(r00) * hx + Math.abs(r01) * hy + Math.abs(r02) * hz;
    const ey = Math.abs(r10) * hx + Math.abs(r11) * hy + Math.abs(r12) * hz;
    const ez = Math.abs(r20) * hx + Math.abs(r21) * hy + Math.abs(r22) * hz;
    // Lowest OBB corner in world space
    const sx = r20 >= 0 ? -hx : hx;
    const sy = r21 >= 0 ? -hy : hy;
    const sz = r22 >= 0 ? -hz : hz;
    const lowX = px + r00 * sx + r01 * sy + r02 * sz;
    const lowY = py + r10 * sx + r11 * sy + r12 * sz;
    return {
      minX: px - ex,
      maxX: px + ex,
      minY: py - ey,
      maxY: py + ey,
      minZ: pz - ez,
      maxZ: pz + ez,
      lowX,
      lowY,
    };
  }

  const verts = hulls.templates[shapeId - 1].verts;
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  let minZ = Infinity;
  let maxZ = -Infinity;
  let lowX = px;
  let lowY = py;

  for (let i = 0; i < verts.length; i++) {
    const vx = verts[i][0] * hx;
    const vy = verts[i][1] * hy;
    const vz = verts[i][2] * hz;
    const wxp = px + r00 * vx + r01 * vy + r02 * vz;
    const wyp = py + r10 * vx + r11 * vy + r12 * vz;
    const wzp = pz + r20 * vx + r21 * vy + r22 * vz;
    if (wxp < minX) minX = wxp;
    if (wxp > maxX) maxX = wxp;
    if (wyp < minY) minY = wyp;
    if (wyp > maxY) maxY = wyp;
    if (wzp < minZ) {
      minZ = wzp;
      lowX = wxp;
      lowY = wyp;
    }
    if (wzp > maxZ) maxZ = wzp;
  }

  return { minX, maxX, minY, maxY, minZ, maxZ, lowX, lowY };
}

/** Slab ray-AABB intersection; returns hit distance t >= 0 or Infinity if missed. */
function intersectRayAabb(
  ox: number,
  oy: number,
  oz: number,
  invDx: number,
  invDy: number,
  invDz: number,
  minX: number,
  minY: number,
  minZ: number,
  maxX: number,
  maxY: number,
  maxZ: number,
): number {
  const tx1 = (minX - ox) * invDx;
  const tx2 = (maxX - ox) * invDx;
  let tmin = Math.min(tx1, tx2);
  let tmax = Math.max(tx1, tx2);

  const ty1 = (minY - oy) * invDy;
  const ty2 = (maxY - oy) * invDy;
  tmin = Math.max(tmin, Math.min(ty1, ty2));
  tmax = Math.min(tmax, Math.max(ty1, ty2));

  const tz1 = (minZ - oz) * invDz;
  const tz2 = (maxZ - oz) * invDz;
  tmin = Math.max(tmin, Math.min(tz1, tz2));
  tmax = Math.min(tmax, Math.max(tz1, tz2));

  if (tmax < Math.max(tmin, 0)) return Infinity;
  return tmin >= 0 ? tmin : tmax;
}

/** Z-up orbit + pan camera controller with click-vs-drag detection. */
class OrbitCameraController {
  readonly camera: THREE.PerspectiveCamera;
  readonly target = new THREE.Vector3(0, 0, 2);
  yaw = -Math.PI * 0.28;
  pitch = 0.44;
  distance = 34;
  onClick: ((clientX: number, clientY: number) => void) | null = null;

  private readonly keys = new Set<string>();
  private dragging = false;
  private downButton = -1;
  private movedDist = 0;
  private lastX = 0;
  private lastY = 0;

  constructor(canvas: HTMLCanvasElement) {
    this.camera = new THREE.PerspectiveCamera(48, Math.max(1, window.innerWidth) / Math.max(1, window.innerHeight), 0.25, 12000);
    this.camera.up.set(0, 0, 1);
    this.syncCamera();

    canvas.addEventListener('pointerdown', (e) => {
      if (e.button !== 0 && e.button !== 2) return;
      this.dragging = true;
      this.downButton = e.button;
      this.movedDist = 0;
      this.lastX = e.clientX;
      this.lastY = e.clientY;
      canvas.classList.add('dragging');
      canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener('pointermove', (e) => {
      if (!this.dragging) return;
      const dx = e.clientX - this.lastX;
      const dy = e.clientY - this.lastY;
      this.lastX = e.clientX;
      this.lastY = e.clientY;
      this.movedDist += Math.hypot(dx, dy);
      this.yaw -= dx * 0.0055;
      this.pitch = Math.max(0.06, Math.min(Math.PI * 0.48, this.pitch + dy * 0.0055));
      this.syncCamera();
    });
    const endDrag = (e: PointerEvent, allowClick: boolean) => {
      if (!this.dragging) return;
      const wasPrimaryClick = allowClick && this.downButton === 0 && this.movedDist < 5;
      this.dragging = false;
      this.downButton = -1;
      canvas.classList.remove('dragging');
      try {
        canvas.releasePointerCapture(e.pointerId);
      } catch {
        // Ignore if pointer already released
      }
      if (wasPrimaryClick && this.onClick) {
        this.onClick(e.clientX, e.clientY);
      }
    };
    canvas.addEventListener('pointerup', (e) => endDrag(e, true));
    canvas.addEventListener('pointercancel', (e) => endDrag(e, false));
    canvas.addEventListener(
      'wheel',
      (e) => {
        e.preventDefault();
        const factor = Math.exp(e.deltaY * 0.0012);
        this.distance = Math.max(5, Math.min(260, this.distance * factor));
        this.syncCamera();
      },
      { passive: false },
    );

    window.addEventListener('keydown', (e) => {
      const k = e.key.toLowerCase();
      if (k === 'w' || k === 'a' || k === 's' || k === 'd' || k === 'q' || k === 'e' || k === 'shift') {
        this.keys.add(k);
      }
    });
    window.addEventListener('keyup', (e) => {
      this.keys.delete(e.key.toLowerCase());
    });
  }

  setPose(eye: [number, number, number], target: [number, number, number]): void {
    this.target.set(target[0], target[1], target[2]);
    const dx = eye[0] - target[0];
    const dy = eye[1] - target[1];
    const dz = eye[2] - target[2];
    const horiz = Math.hypot(dx, dy);
    this.distance = Math.max(2, Math.hypot(horiz, dz));
    this.yaw = Math.atan2(dy, dx);
    this.pitch = Math.max(0.03, Math.min(Math.PI * 0.49, Math.atan2(dz, Math.max(1e-4, horiz))));
    this.syncCamera();
  }

  update(dt: number): void {
    if (this.keys.size === 0) return;
    const speed = (this.keys.has('shift') ? 2.4 : 1.0) * Math.max(6, this.distance * 0.65) * dt;
    // Forward direction in XY plane from camera toward target
    const fwdX = -Math.cos(this.yaw);
    const fwdY = -Math.sin(this.yaw);
    const rightX = -fwdY;
    const rightY = fwdX;

    let mx = 0;
    let my = 0;
    let mz = 0;
    if (this.keys.has('w')) {
      mx += fwdX;
      my += fwdY;
    }
    if (this.keys.has('s')) {
      mx -= fwdX;
      my -= fwdY;
    }
    if (this.keys.has('d')) {
      mx += rightX;
      my += rightY;
    }
    if (this.keys.has('a')) {
      mx -= rightX;
      my -= rightY;
    }
    if (this.keys.has('e')) mz += 1;
    if (this.keys.has('q')) mz -= 1;

    const len = Math.hypot(mx, my);
    if (len > 1e-5) {
      this.target.x += (mx / len) * speed;
      this.target.y += (my / len) * speed;
    }
    if (mz !== 0) {
      this.target.z = Math.max(-10, Math.min(120, this.target.z + mz * speed * 0.7));
    }
    this.syncCamera();
  }

  resize(w: number, h: number): void {
    this.camera.aspect = Math.max(1, w) / Math.max(1, h);
    this.camera.updateProjectionMatrix();
  }

  syncCamera(): void {
    const cosP = Math.cos(this.pitch);
    const ex = this.target.x + this.distance * cosP * Math.cos(this.yaw);
    const ey = this.target.y + this.distance * cosP * Math.sin(this.yaw);
    const ez = this.target.z + this.distance * Math.sin(this.pitch);
    this.camera.position.set(ex, ey, ez);
    this.camera.lookAt(this.target);
  }
}

// ---------------------------------------------------------------------------
// Main bootstrap
// ---------------------------------------------------------------------------
const params = new URLSearchParams(location.search);
const initialScene = (params.get('scene') ?? 'drop2k').toLowerCase();
const initialSleepTint = params.get('sleepTint') === '1';

const canvas = document.getElementById('view') as HTMLCanvasElement;
const hudFps = document.getElementById('h-fps') as HTMLElement;
const hudGpu = document.getElementById('h-gpu') as HTMLElement;
const hudBodies = document.getElementById('h-bodies') as HTMLElement;
const hudContacts = document.getElementById('h-contacts') as HTMLElement;
const hudBonds = document.getElementById('h-bonds') as HTMLElement;
const hudStress = document.getElementById('h-stress') as HTMLElement;
const hudNan = document.getElementById('h-nan') as HTMLElement;
const hudTint = document.getElementById('h-tint') as HTMLElement;
const hudStatus = document.getElementById('h-status') as HTMLElement;
const hudAdapter = document.getElementById('h-adapter') as HTMLElement;
const btnTint = document.getElementById('btn-tint') as HTMLButtonElement;
const btnState = document.getElementById('btn-state') as HTMLButtonElement | null;
const btnHero = document.getElementById('btn-hero') as HTMLButtonElement | null;

const errors: string[] = [];
function pushError(msg: string): void {
  const clean = String(msg).slice(0, 600);
  if (errors.length < 50) errors.push(clean);
}

window.addEventListener('error', (e) => pushError(`window.error: ${e.message}`));
window.addEventListener('unhandledrejection', (e) => pushError(`unhandledrejection: ${String(e.reason)}`));

let resolveReady!: () => void;
let rejectReady!: (err: unknown) => void;
const readyPromise = new Promise<void>((res, rej) => {
  resolveReady = res;
  rejectReady = rej;
});

async function boot(): Promise<void> {
  const hulls = buildHullLibrary(12, 42);
  const heightfield = new DeformableHeightfield(DEFAULT_HEIGHTFIELD);
  const sandboxRenderer = new SandboxRenderer(canvas, MAX_BODIES);
  const camCtrl = new OrbitCameraController(canvas);

  const handleResize = () => {
    const w = Math.max(1, window.innerWidth);
    const h = Math.max(1, window.innerHeight);
    sandboxRenderer.resize(w, h);
    camCtrl.resize(w, h);
  };
  window.addEventListener('resize', handleResize);

  // Expose early stub so automated test harnesses can await window.__sandbox.ready immediately.
  let solver!: GpuAvbdSolver;
  let heroSim: HeroBuildingSim | null = null;
  let currentMode: 'pile' | 'hero' = 'pile';
  let currentSceneCount = 2000;
  let statusText = 'Initializing...';
  let lastStressText = '--';
  let autoBlastTimer: number | null = null;
  let autoLoopRunning = true;
  let manualStepping = false;
  let lastFrameTime = performance.now();
  const frameMsHistory: number[] = [];
  let smoothedFps = 60;
  let cachedStats: SolverStats = {
    bodyCount: 0,
    activeCount: 0,
    sleepingCount: 0,
    staticCount: 0,
    contactCount: 0,
    nanCount: 0,
    gpuPhysicsMs: 0,
    cpuStepMs: 0,
    stepCount: 0,
    bondCount: 0,
    activeBondCount: 0,
    brokenBondCount: 0,
    yieldedBondCount: 0,
  };
  let statsInFlight = false;
  let lastHudStatsPoll = 0;

  const raycaster = new THREE.Raycaster();
  const clickNdc = new THREE.Vector2();

  const clearAutoBlastTimer = () => {
    if (autoBlastTimer !== null) {
      window.clearTimeout(autoBlastTimer);
      autoBlastTimer = null;
    }
  };

  const setStatus = (text: string) => {
    statusText = text;
    hudStatus.textContent = text;
  };

  const updateTintUi = (on: boolean) => {
    hudTint.textContent = on ? 'ON (awake=warm / sleep=blue)' : 'OFF';
    hudTint.className = on ? 'val warn' : 'val';
    btnTint.classList.toggle('active', on);
    btnState?.classList.toggle('active', on);
  };

  const updateHudDom = () => {
    const lastMs = frameMsHistory.length > 0 ? frameMsHistory[frameMsHistory.length - 1] : 16.67;
    hudFps.textContent = `${smoothedFps.toFixed(1)} fps (${lastMs.toFixed(1)} ms)`;
    hudFps.className = smoothedFps >= 55 ? 'val ok' : smoothedFps >= 35 ? 'val warn' : 'val bad';

    hudGpu.textContent = `${cachedStats.gpuPhysicsMs.toFixed(2)} ms (cpu ${cachedStats.cpuStepMs.toFixed(2)} ms)`;
    hudBodies.textContent = `${cachedStats.bodyCount} / ${cachedStats.activeCount} / ${cachedStats.sleepingCount} / ${cachedStats.staticCount}`;
    hudContacts.textContent = cachedStats.contactCount.toLocaleString();
    const actB = cachedStats.activeBondCount ?? 0;
    const brkB = cachedStats.brokenBondCount ?? 0;
    const yldB = cachedStats.yieldedBondCount ?? 0;
    hudBonds.textContent = `${actB.toLocaleString()} / ${brkB.toLocaleString()} / ${yldB.toLocaleString()}`;
    hudStress.textContent = lastStressText;
    hudNan.textContent = String(cachedStats.nanCount);
    hudNan.className = cachedStats.nanCount === 0 ? 'val ok' : 'val bad';
    hudStatus.textContent = statusText;
  };

  const spawnPile = (count: number) => {
    clearAutoBlastTimer();
    heroSim = null;
    currentMode = 'pile';
    currentSceneCount = count;
    lastStressText = '--';
    btnHero?.classList.remove('active');

    heightfield.reset();
    solver.uploadHeightfield(heightfield);
    sandboxRenderer.syncHeightfield(heightfield);

    const spawns = generatePileSpawns(count, hulls, 1337);
    solver.reset(spawns);
    sandboxRenderer.setBodyCount(solver.bodyCount);

    if (count > 3000) {
      camCtrl.setPose([30, -34, 22], [0, 0, 4]);
    } else {
      camCtrl.setPose([20, -24, 15], [0, 0, 1.5]);
    }
    setStatus(`Spawned ${solver.bodyCount.toLocaleString()} mixed OBB + Voronoi chunks`);
    updateHudDom();
  };

  const loadHeroBuilding = async (): Promise<HeroLoadResult> => {
    clearAutoBlastTimer();
    currentMode = 'hero';
    btnHero?.classList.add('active');

    heightfield.reset();
    solver.uploadHeightfield(heightfield);
    sandboxRenderer.syncHeightfield(heightfield);

    const data = buildHeroBuilding();
    heroSim = new HeroBuildingSim(data);

    solver.reset(data.bodies);
    solver.setBonds(data.bonds);
    sandboxRenderer.setBodyCount(solver.bodyCount);

    camCtrl.setPose([62, -68, 40], [0, 0, 27]);
    sandboxRenderer.render(camCtrl.camera);

    const initSolveMs = heroSim.initialStress.solveMs;
    const maxInitialUtil = Number(heroSim.maxInitialUtil.toFixed(4));
    const standingStable = heroSim.standingStable;
    lastStressText = `${initSolveMs.toFixed(1)} ms (util ${(maxInitialUtil * 100).toFixed(0)}%)`;

    cachedStats = await solver.readStats();
    setStatus(
      `Hero ${data.storeys}F loaded: ${data.bodies.length.toLocaleString()} pcs · ${data.bonds.length.toLocaleString()} bonds · ${data.totalMass.toFixed(0)}t`,
    );
    updateHudDom();

    return {
      bodyCount: data.bodies.length,
      bondCount: data.bonds.length,
      storeys: data.storeys,
      totalMass: Number(data.totalMass.toFixed(2)),
      standingStable,
      maxInitialUtil,
    };
  };

  const blastHero = (x: number, y: number, z: number, radius: number, strength = 22): HeroBlastSummary => {
    if (!heroSim) {
      return {
        removedCount: 0,
        stressSolveMs: 0,
        failedElementsCount: 0,
        yieldingElementsCount: 0,
        detachedCount: 0,
        brokenBondsCount: 0,
      };
    }

    // Apply radial blast impulse to any already-dynamic debris first (static pieces are ignored by GPU shader).
    solver.applyBlast({
      center: [x, y, z],
      radius,
      strength,
      upwardBias: 0.35,
    });

    const res: HeroDamageResult = heroSim.applyBlast([x, y, z], radius, strength);
    if (res.brokenBondIds.length > 0) {
      solver.breakBonds(res.brokenBondIds);
    }
    if (res.dynamicPatches.length > 0) {
      solver.setBodiesDynamic(res.dynamicPatches);
    }
    solver.wakeBox(res.wakeVolume);

    const stressSolveMs = Number(res.stressSolveMs.toFixed(2));
    lastStressText = `${stressSolveMs.toFixed(1)} ms (${res.failedElementsCount} fail / ${res.detachedCount} det)`;
    setStatus(
      `Hero blast (${x.toFixed(1)}, ${y.toFixed(1)}, ${z.toFixed(1)}) r=${radius}m · ${res.removedCount} blast, ${res.failedElementsCount} fail, ${res.detachedCount} detached, ${res.brokenBondIds.length} bonds (${stressSolveMs.toFixed(1)} ms)`,
    );
    updateHudDom();

    return {
      removedCount: res.removedCount,
      stressSolveMs,
      failedElementsCount: res.failedElementsCount,
      yieldingElementsCount: res.yieldingElementsCount,
      detachedCount: res.detachedCount,
      brokenBondsCount: res.brokenBondIds.length,
    };
  };

  const getHeroState = async (): Promise<HeroStateResult> => {
    const stats = await solver.readStats();
    cachedStats = stats;
    updateHudDom();
    if (heroSim) {
      const audit = heroSim.auditStandingSupport();
      return {
        standingCount: audit.standingCount,
        dynamicCount: Math.max(0, stats.bodyCount - stats.staticCount),
        activeBonds: stats.activeBondCount ?? 0,
        brokenBonds: stats.brokenBondCount ?? 0,
        yieldedBonds: stats.yieldedBondCount ?? 0,
        floatingStandingPieces: audit.floatingStandingPieces,
      };
    }
    return {
      standingCount: stats.staticCount,
      dynamicCount: Math.max(0, stats.bodyCount - stats.staticCount),
      activeBonds: stats.activeBondCount ?? 0,
      brokenBonds: stats.brokenBondCount ?? 0,
      yieldedBonds: stats.yieldedBondCount ?? 0,
      floatingStandingPieces: 0,
    };
  };

  const carveCrater = (x = 0, y = 0, radius = 10, depth = 4.5) => {
    const res = heightfield.carveCrater(x, y, radius, depth, {
      hullCount: hulls.templates.length,
    });
    solver.uploadHeightfield(heightfield);
    sandboxRenderer.syncHeightfield(heightfield);

    // Wake entire vertical column above and around the crater rim so 0 sleeping chunks float.
    solver.wakeBox({
      minX: res.dirtyBounds[0] - 2.0,
      minY: res.dirtyBounds[1] - 2.0,
      minZ: -20,
      maxX: res.dirtyBounds[2] + 2.0,
      maxY: res.dirtyBounds[3] + 2.0,
      maxZ: 120,
    });

    const room = Math.max(0, solver.maxBodies - solver.bodyCount);
    const slabList = res.slabs.slice(0, room);
    if (slabList.length > 0) {
      const slabSpawns: BodySpawn[] = slabList.map((s) => ({
        pos: s.pos,
        quat: s.quat,
        vel: s.vel,
        angVel: s.angVel,
        halfExtents: s.halfExtents,
        mass: s.mass,
        shapeId: s.shapeId,
        friction: 0.72,
        restitution: 0.08,
        flags: (s.flags | BodyFlag.Asphalt) >>> 0,
      }));
      solver.addBodies(slabSpawns);
      sandboxRenderer.setBodyCount(solver.bodyCount);
    }

    setStatus(
      `Crater carved at (${x.toFixed(1)}, ${y.toFixed(1)}) r=${radius}m d=${depth}m · minZ=${res.minZ.toFixed(2)}m · +${slabList.length} asphalt slabs`,
    );
    return {
      minZ: res.minZ,
      slabCount: slabList.length,
      dirtyBounds: res.dirtyBounds,
    };
  };

  const triggerCornerBlast = async () => {
    if (!heroSim) await loadHeroBuilding();
    blastHero(9, 9, 4.5, 8.5, 22);
    // Subtle ground crater beneath the blasted corner so the toppling wing drops into broken tarmac.
    carveCrater(9, 9, 5.2, 1.3);
  };

  const triggerMidBlast = async () => {
    if (!heroSim) await loadHeroBuilding();
    blastHero(0, 0, 25, 12, 26);
  };

  const blast = (x: number, y: number, z: number, radius: number, strength: number) => {
    solver.applyBlast({
      center: [x, y, z],
      radius,
      strength,
      upwardBias: 0.45,
    });
    setStatus(`Blast at (${x}, ${y}, ${z}) r=${radius}m strength=${strength}`);
  };

  // Click-to-blast raycast against standing Hero Building pieces (or ground pad when Hero is active).
  camCtrl.onClick = (clientX: number, clientY: number) => {
    if (!heroSim) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    clickNdc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
    clickNdc.y = -((clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(clickNdc, camCtrl.camera);

    const orig = raycaster.ray.origin;
    const dir = raycaster.ray.direction;
    const invDx = Math.abs(dir.x) > 1e-8 ? 1 / dir.x : 1e8;
    const invDy = Math.abs(dir.y) > 1e-8 ? 1 / dir.y : 1e8;
    const invDz = Math.abs(dir.z) > 1e-8 ? 1 / dir.z : 1e8;

    let bestT = Infinity;
    const { pieces } = heroSim.data;
    const { standing } = heroSim;

    for (let i = 0; i < pieces.length; i++) {
      if (standing[i] !== 1) continue;
      const p = pieces[i];
      const t = intersectRayAabb(
        orig.x,
        orig.y,
        orig.z,
        invDx,
        invDy,
        invDz,
        p.pos[0] - p.halfExtents[0],
        p.pos[1] - p.halfExtents[1],
        p.pos[2] - p.halfExtents[2],
        p.pos[0] + p.halfExtents[0],
        p.pos[1] + p.halfExtents[1],
        p.pos[2] + p.halfExtents[2],
      );
      if (t < bestT) bestT = t;
    }

    if (Number.isFinite(bestT)) {
      const hx = orig.x + dir.x * bestT;
      const hy = orig.y + dir.y * bestT;
      const hz = orig.z + dir.z * bestT;
      blastHero(hx, hy, hz, 8.5, 22);
      return;
    }

    // Fallback: click on asphalt test pad / ground around the building
    if (dir.z < -1e-4) {
      const tGround = -orig.z / dir.z;
      if (tGround > 0 && tGround < 400) {
        const gx = orig.x + dir.x * tGround;
        const gy = orig.y + dir.y * tGround;
        if (Math.abs(gx) <= 28 && Math.abs(gy) <= 28) {
          const gz = Math.max(0.5, heightfield.sampleHeight(gx, gy) + 0.5);
          blastHero(gx, gy, gz, 8.5, 22);
        }
      }
    }
  };

  const stepAndRender = (dt: number) => {
    camCtrl.update(dt);
    solver.step(FIXED_DT);
    sandboxRenderer.syncHeightfield(heightfield);
    sandboxRenderer.render(camCtrl.camera);
  };

  const recordFrameMs = (ms: number) => {
    if (ms > 0 && ms < 1000) {
      frameMsHistory.push(ms);
      if (frameMsHistory.length > FRAME_HISTORY_LIMIT) {
        frameMsHistory.shift();
      }
      const instFps = 1000 / ms;
      smoothedFps = smoothedFps * 0.9 + instFps * 0.1;
    }
  };

  const auditFloating = async (): Promise<FloatingAuditResult> => {
    const count = solver.bodyCount;
    const data = await solver.readBodies(count);
    const u32 = new Uint32Array(data.buffer, data.byteOffset, data.byteLength / 4);

    let totalDynamic = 0;
    let sleeping = 0;
    let nanBodies = 0;
    let belowGround = 0;
    let minBodyZ = Infinity;
    let maxBodyZ = -Infinity;
    let maxBodyDist = 0;
    let inCraterCount = 0;

    interface BodyBox {
      idx: number;
      isStatic: boolean;
      isSleeping: boolean;
      minX: number;
      maxX: number;
      minY: number;
      maxY: number;
      minZ: number;
      maxZ: number;
      gapToGround: number;
    }

    const boxes: BodyBox[] = [];
    const cellSize = 1.5;
    const grid = new Map<string, number[]>();

    for (let i = 0; i < count; i++) {
      const b = i * BODY_STRIDE_FLOATS;
      const px = data[b + B_POS_X];
      const py = data[b + B_POS_Y];
      const pz = data[b + B_POS_Z];
      const invMass = data[b + B_INV_MASS];
      const qx = data[b + B_QUAT_X];
      const qy = data[b + B_QUAT_Y];
      const qz = data[b + B_QUAT_Z];
      const qw = data[b + B_QUAT_W];
      const vx = data[b + B_VEL_X];
      const vy = data[b + B_VEL_Y];
      const vz = data[b + B_VEL_Z];
      const wx = data[b + B_ANG_X];
      const wy = data[b + B_ANG_Y];
      const wz = data[b + B_ANG_Z];
      const hx = data[b + B_HALF_X];
      const hy = data[b + B_HALF_Y];
      const hz = data[b + B_HALF_Z];
      const flags = u32[b + B_FLAGS];
      const shapeId = u32[b + B_SHAPE_ID];

      if (
        !Number.isFinite(px) ||
        !Number.isFinite(py) ||
        !Number.isFinite(pz) ||
        !Number.isFinite(qx) ||
        !Number.isFinite(qy) ||
        !Number.isFinite(qz) ||
        !Number.isFinite(qw) ||
        !Number.isFinite(vx) ||
        !Number.isFinite(vy) ||
        !Number.isFinite(vz) ||
        !Number.isFinite(wx) ||
        !Number.isFinite(wy) ||
        !Number.isFinite(wz)
      ) {
        nanBodies++;
        continue;
      }

      const isStatic = invMass <= 0 || (flags & BodyFlag.Static) !== 0;
      const isSleeping = !isStatic && (flags & BodyFlag.Sleeping) !== 0;

      const bounds = computeBodyWorldBounds(px, py, pz, qx, qy, qz, qw, hx, hy, hz, shapeId, hulls);
      const centerGroundZ = heightfield.sampleHeight(px, py);

      if (!isStatic) {
        totalDynamic++;
        if (isSleeping) sleeping++;
        if (pz < minBodyZ) minBodyZ = pz;
        if (pz > maxBodyZ) maxBodyZ = pz;
        const dist = Math.hypot(px, py);
        if (dist > maxBodyDist) maxBodyDist = dist;
        if (pz < -1.0) inCraterCount++;
        const maxH = Math.max(hx, hy, hz);
        if (pz < centerGroundZ - maxH - 0.45) {
          belowGround++;
        }
      }

      // Sample ground beneath center, lowest corner/vertex, and 4 mid-footprint points so sloped rims are exact.
      const halfSpanX = (bounds.maxX - bounds.minX) * 0.35;
      const halfSpanY = (bounds.maxY - bounds.minY) * 0.35;
      const maxFootprintGroundZ = Math.max(
        centerGroundZ,
        heightfield.sampleHeight(bounds.lowX, bounds.lowY),
        heightfield.sampleHeight(px + halfSpanX, py),
        heightfield.sampleHeight(px - halfSpanX, py),
        heightfield.sampleHeight(px, py + halfSpanY),
        heightfield.sampleHeight(px, py - halfSpanY),
      );
      const gapToGround = bounds.minZ - maxFootprintGroundZ;

      const boxIndex = boxes.length;
      boxes.push({
        idx: i,
        isStatic,
        isSleeping,
        minX: bounds.minX,
        maxX: bounds.maxX,
        minY: bounds.minY,
        maxY: bounds.maxY,
        minZ: bounds.minZ,
        maxZ: bounds.maxZ,
        gapToGround,
      });

      const gx0 = Math.floor((bounds.minX - 0.12) / cellSize);
      const gx1 = Math.floor((bounds.maxX + 0.12) / cellSize);
      const gy0 = Math.floor((bounds.minY - 0.12) / cellSize);
      const gy1 = Math.floor((bounds.maxY + 0.12) / cellSize);
      for (let gy = gy0; gy <= gy1; gy++) {
        for (let gx = gx0; gx <= gx1; gx++) {
          const key = `${gx},${gy}`;
          let bucket = grid.get(key);
          if (!bucket) {
            bucket = [];
            grid.set(key, bucket);
          }
          bucket.push(boxIndex);
        }
      }
    }

    // BFS ground-support reachability so even multi-body disconnected floating islands are caught.
    const nBoxes = boxes.length;
    const grounded = new Uint8Array(nBoxes);
    const queue: number[] = [];
    const GROUND_TOL = 0.22;
    const HORIZ_TOL = 0.10;
    const VERT_TOL = 0.22;

    for (let i = 0; i < nBoxes; i++) {
      if (boxes[i].isStatic || boxes[i].gapToGround <= GROUND_TOL) {
        grounded[i] = 1;
        queue.push(i);
      }
    }

    let head = 0;
    while (head < queue.length) {
      const j = queue[head++];
      const sup = boxes[j];
      const gx0 = Math.floor((sup.minX - HORIZ_TOL) / cellSize);
      const gx1 = Math.floor((sup.maxX + HORIZ_TOL) / cellSize);
      const gy0 = Math.floor((sup.minY - HORIZ_TOL) / cellSize);
      const gy1 = Math.floor((sup.maxY + HORIZ_TOL) / cellSize);

      for (let gy = gy0; gy <= gy1; gy++) {
        for (let gx = gx0; gx <= gx1; gx++) {
          const bucket = grid.get(`${gx},${gy}`);
          if (!bucket) continue;
          for (let k = 0; k < bucket.length; k++) {
            const i = bucket[k];
            if (grounded[i]) continue;
            const cand = boxes[i];
            if (
              cand.minX <= sup.maxX + HORIZ_TOL &&
              cand.maxX >= sup.minX - HORIZ_TOL &&
              cand.minY <= sup.maxY + HORIZ_TOL &&
              cand.maxY >= sup.minY - HORIZ_TOL &&
              cand.minZ <= sup.maxZ + VERT_TOL &&
              sup.minZ <= cand.maxZ + 0.08
            ) {
              grounded[i] = 1;
              queue.push(i);
            }
          }
        }
      }
    }

    let floatingSleeping = 0;
    let worstFloatGap = 0;

    for (let i = 0; i < nBoxes; i++) {
      const b = boxes[i];
      if (!b.isSleeping) continue;
      if (grounded[i]) continue;

      // Measure gap to nearest grounded body beneath it or heightfield directly beneath it.
      let bestGap = Math.max(0, b.gapToGround);
      const gx0 = Math.floor((b.minX - HORIZ_TOL) / cellSize);
      const gx1 = Math.floor((b.maxX + HORIZ_TOL) / cellSize);
      const gy0 = Math.floor((b.minY - HORIZ_TOL) / cellSize);
      const gy1 = Math.floor((b.maxY + HORIZ_TOL) / cellSize);
      for (let gy = gy0; gy <= gy1; gy++) {
        for (let gx = gx0; gx <= gx1; gx++) {
          const bucket = grid.get(`${gx},${gy}`);
          if (!bucket) continue;
          for (let k = 0; k < bucket.length; k++) {
            const j = bucket[k];
            if (!grounded[j]) continue;
            const sup = boxes[j];
            if (
              b.minX <= sup.maxX + HORIZ_TOL &&
              b.maxX >= sup.minX - HORIZ_TOL &&
              b.minY <= sup.maxY + HORIZ_TOL &&
              b.maxY >= sup.minY - HORIZ_TOL &&
              sup.maxZ <= b.maxZ + 0.05
            ) {
              const g = Math.max(0, b.minZ - sup.maxZ);
              if (g < bestGap) bestGap = g;
            }
          }
        }
      }

      floatingSleeping++;
      if (bestGap > worstFloatGap) worstFloatGap = bestGap;
    }

    const floatingStandingPieces = heroSim ? heroSim.auditStandingSupport().floatingStandingPieces : 0;

    return {
      totalDynamic,
      sleeping,
      floatingSleeping,
      worstFloatGap: Number(worstFloatGap.toFixed(4)),
      nanBodies,
      belowGround,
      minBodyZ: Number.isFinite(minBodyZ) ? Number(minBodyZ.toFixed(3)) : 0,
      maxBodyZ: Number.isFinite(maxBodyZ) ? Number(maxBodyZ.toFixed(3)) : 0,
      maxBodyDist: Number(maxBodyDist.toFixed(3)),
      inCraterCount,
      floatingStandingPieces,
    };
  };

  const api: SandboxApi = {
    ready: readyPromise,
    adapter: { vendor: '', architecture: '', description: '', fallback: false },
    errors,
    stepOnce: () => {
      const t0 = performance.now();
      stepAndRender(FIXED_DT);
      recordFrameMs(performance.now() - t0);
    },
    stepFrames: async (n: number) => {
      const prevAuto = autoLoopRunning;
      autoLoopRunning = false;
      manualStepping = true;
      try {
        for (let i = 0; i < n; i++) {
          await new Promise<void>((resolve) => {
            requestAnimationFrame((now) => {
              const dtMs = now - lastFrameTime;
              lastFrameTime = now;
              stepAndRender(FIXED_DT);
              recordFrameMs(dtMs);
              resolve();
            });
          });
        }
      } finally {
        manualStepping = false;
        autoLoopRunning = prevAuto;
        if (autoLoopRunning) {
          lastFrameTime = performance.now();
          requestAnimationFrame(frameLoop);
        }
      }
    },
    spawnPile,
    carveCrater,
    blast,
    loadHeroBuilding,
    blastHero,
    getHeroState,
    setCamera: (eye, target) => {
      camCtrl.setPose(eye, target);
      sandboxRenderer.render(camCtrl.camera);
    },
    setSleepTint: (on: boolean) => {
      sandboxRenderer.setSleepTint(on);
      updateTintUi(on);
    },
    getStats: async () => {
      const s = await solver.readStats();
      cachedStats = s;
      updateHudDom();
      return {
        ...s,
        fps: Number(smoothedFps.toFixed(1)),
        frameMsHistory: [...frameMsHistory],
      };
    },
    auditFloating,
  };

  window.__sandbox = api;

  const frameLoop = (now: number) => {
    if (!autoLoopRunning || manualStepping) return;
    const dtMs = now - lastFrameTime;
    lastFrameTime = now;
    const dtSec = Math.min(0.05, Math.max(0.001, dtMs / 1000));

    stepAndRender(dtSec);
    recordFrameMs(dtMs);

    // Poll GPU stats at most every 500 ms so readbacks never interfere with 60 FPS timing.
    if (!statsInFlight && now - lastHudStatsPoll >= 500) {
      statsInFlight = true;
      lastHudStatsPoll = now;
      solver
        .readStats()
        .then((s: SolverStats) => {
          cachedStats = s;
          updateHudDom();
        })
        .catch((err: unknown) => pushError(`readStats: ${String(err)}`))
        .finally(() => {
          statsInFlight = false;
        });
    } else {
      updateHudDom();
    }

    requestAnimationFrame(frameLoop);
  };

  try {
    const { device, bodyBuffer, adapter } = await sandboxRenderer.init(hulls, heightfield);
    api.adapter = adapter;
    hudAdapter.textContent = `${adapter.vendor || 'WebGPU'} · ${adapter.architecture || adapter.description || ''}`;

    device.addEventListener('uncapturederror', (e) => {
      const ev = e as GPUUncapturedErrorEvent;
      pushError(`WebGPU uncapturederror: ${ev.error?.message ?? String(e)}`);
    });

    solver = new GpuAvbdSolver({
      device,
      bodyBuffer,
      hulls,
      heightfield,
      config: {
        maxBodies: MAX_BODIES,
        maxBonds: MAX_BONDS,
        heightfield: DEFAULT_HEIGHTFIELD,
      },
    });

    handleResize();
    sandboxRenderer.setSleepTint(initialSleepTint);
    updateTintUi(initialSleepTint);

    // Wire keyboard shortcuts & bottom control bar.
    const triggerAction = (act: string) => {
      switch (act) {
        case '1':
          spawnPile(2000);
          break;
        case '2':
          spawnPile(10_000);
          break;
        case '3':
          carveCrater(0, 0, 10, 4.5);
          break;
        case '4':
          blast(0, 0, 2, 16, 22);
          break;
        case '5':
          void loadHeroBuilding();
          break;
        case '6':
          void triggerCornerBlast();
          break;
        case '7':
          void triggerMidBlast();
          break;
        case '8':
        case 't': {
          const next = !sandboxRenderer.getSleepTint();
          sandboxRenderer.setSleepTint(next);
          updateTintUi(next);
          setStatus(`State/Sleep overlay ${next ? 'ENABLED' : 'DISABLED'}`);
          break;
        }
        case 'r':
          if (currentMode === 'hero') {
            void loadHeroBuilding();
          } else {
            spawnPile(currentSceneCount);
          }
          break;
      }
    };

    window.addEventListener('keydown', (e) => {
      if (e.repeat) return;
      const k = e.key.toLowerCase();
      if (
        k === '1' ||
        k === '2' ||
        k === '3' ||
        k === '4' ||
        k === '5' ||
        k === '6' ||
        k === '7' ||
        k === '8' ||
        k === 't' ||
        k === 'r'
      ) {
        triggerAction(k);
      }
    });

    for (const btn of document.querySelectorAll<HTMLButtonElement>('#bar button[data-act]')) {
      btn.addEventListener('click', () => {
        const act = btn.dataset.act;
        if (act) triggerAction(act);
      });
    }

    // Launch initial scene from URL query (?scene=drop2k|drop10k|crater|hero|hero-corner|hero-mid).
    if (initialScene === 'drop10k') {
      spawnPile(10_000);
    } else if (initialScene === 'crater') {
      spawnPile(2000);
      carveCrater(0, 0, 10, 4.5);
    } else if (initialScene === 'hero') {
      await loadHeroBuilding();
    } else if (initialScene === 'hero-corner') {
      await loadHeroBuilding();
      autoBlastTimer = window.setTimeout(() => {
        autoBlastTimer = null;
        void triggerCornerBlast();
      }, 1000);
    } else if (initialScene === 'hero-mid') {
      await loadHeroBuilding();
      autoBlastTimer = window.setTimeout(() => {
        autoBlastTimer = null;
        void triggerMidBlast();
      }, 1000);
    } else {
      spawnPile(2000);
    }

    // Render one clean frame before resolving ready so WebGPU pipelines are compiled & warmed.
    stepAndRender(FIXED_DT);
    cachedStats = await solver.readStats();
    updateHudDom();
    resolveReady();

    lastFrameTime = performance.now();
    requestAnimationFrame(frameLoop);
  } catch (err) {
    pushError(err instanceof Error ? err.stack ?? err.message : String(err));
    setStatus(`Init failed: ${err instanceof Error ? err.message : String(err)}`);
    rejectReady(err);
  }
}

void boot();
