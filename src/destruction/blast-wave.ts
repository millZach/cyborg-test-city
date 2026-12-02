// Occluded Expanding Pressure Waves & Dynamic Explosion Lighting (Milestone 4).
// Advances physical shockwave fronts at ~160 m/s with analytical ray-AABB wall occlusion
// so standing concrete cores/walls shield glass, parked cars, and rubble behind them,
// while spawning incandescent fireballs, pyroclastic dust clouds, and flickering lights.

import {
  FluidPuffKind,
  type DebrisObstacleBox,
  type ExplosionLightState,
  type FluidEmitter,
  type FluidPuffSpawn,
  type Vec3,
} from '../physics/types.ts';

/** Default shockwave propagation speed in air (m/s). */
export const DEFAULT_BLAST_WAVE_SPEED = 160;

/** Shockwave reaches this multiple of the nominal blast radius before dissipating. */
export const BLAST_WAVE_MAX_RADIUS_MULT = 3.4;

/** Pressure transmission multiplier per distinct solid concrete barrier intersected. */
export const WALL_OCCLUSION_FACTOR = 0.38;

/** Minimum residual transmission floor (acoustic/diffraction leak around barriers). */
export const MIN_OCCLUSION_TRANSMISSION = 0.04;

/** Maximum concurrent dynamic explosion point lights tracked by the manager. */
export const MAX_EXPLOSION_LIGHTS = 6;

const SELF_CONTAIN_EPS = 1e-3;
const SLAB_EPS = 1e-9;
const SEGMENT_T_EPS = 1e-4;

export interface TriggerWaveOptions {
  center: Vec3;
  radius: number;
  strength: number;
  occluders: DebrisObstacleBox[];
  kind?: 'blast' | 'car';
}

export interface TriggerWaveResult {
  fluidEmitters: FluidEmitter[];
  fluidPuffs: FluidPuffSpawn[];
  light: ExplosionLightState;
  occludedCount: number;
}

export interface BlastStepCallbacks {
  onShockRing?: (
    center: Vec3,
    innerR: number,
    outerR: number,
    strength: number,
    occlusionFn: (target: Vec3) => number,
  ) => void;
}

export interface BlastStepResult {
  activeWaves: number;
  activeLights: ExplosionLightState[];
}

interface ActiveBlastWave {
  center: Vec3;
  radius: number;
  maxRadius: number;
  currentRadius: number;
  strength: number;
  waveSpeed: number;
  occluders: DebrisObstacleBox[];
  kind: 'blast' | 'car';
}

interface ActiveExplosionLight {
  pos: Vec3;
  baseIntensity: number;
  baseRadius: number;
  intensity: number;
  radius: number;
  color: Vec3;
  age: number;
  duration: number;
  phase: number;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function pointInsideBox(p: Vec3, box: DebrisObstacleBox, eps: number): boolean {
  return (
    p[0] >= box.minX - eps &&
    p[0] <= box.maxX + eps &&
    p[1] >= box.minY - eps &&
    p[1] <= box.maxY + eps &&
    p[2] >= box.minZ - eps &&
    p[2] <= box.maxZ + eps
  );
}

/**
 * Analytical ray-AABB slab intersection test for segment `origin + t * (target - origin)`,
 * `t in (0, 1)`. Returns true only when the segment penetrates the interior of `box`.
 */
function segmentIntersectsBox(origin: Vec3, dx: number, dy: number, dz: number, box: DebrisObstacleBox): boolean {
  let tMin = 0;
  let tMax = 1;

  // X slab
  if (Math.abs(dx) < SLAB_EPS) {
    if (origin[0] <= box.minX || origin[0] >= box.maxX) return false;
  } else {
    const invD = 1 / dx;
    let t1 = (box.minX - origin[0]) * invD;
    let t2 = (box.maxX - origin[0]) * invD;
    if (t1 > t2) {
      const tmp = t1;
      t1 = t2;
      t2 = tmp;
    }
    if (t1 > tMin) tMin = t1;
    if (t2 < tMax) tMax = t2;
    if (tMin >= tMax) return false;
  }

  // Y slab
  if (Math.abs(dy) < SLAB_EPS) {
    if (origin[1] <= box.minY || origin[1] >= box.maxY) return false;
  } else {
    const invD = 1 / dy;
    let t1 = (box.minY - origin[1]) * invD;
    let t2 = (box.maxY - origin[1]) * invD;
    if (t1 > t2) {
      const tmp = t1;
      t1 = t2;
      t2 = tmp;
    }
    if (t1 > tMin) tMin = t1;
    if (t2 < tMax) tMax = t2;
    if (tMin >= tMax) return false;
  }

  // Z slab
  if (Math.abs(dz) < SLAB_EPS) {
    if (origin[2] <= box.minZ || origin[2] >= box.maxZ) return false;
  } else {
    const invD = 1 / dz;
    let t1 = (box.minZ - origin[2]) * invD;
    let t2 = (box.maxZ - origin[2]) * invD;
    if (t1 > t2) {
      const tmp = t1;
      t1 = t2;
      t2 = tmp;
    }
    if (t1 > tMin) tMin = t1;
    if (t2 < tMax) tMax = t2;
    if (tMin >= tMax) return false;
  }

  return tMax > SEGMENT_T_EPS && tMin < 1 - SEGMENT_T_EPS && tMax - tMin > SEGMENT_T_EPS;
}

/**
 * Computes blast pressure transmission factor in `[MIN_OCCLUSION_TRANSMISSION, 1.0]`
 * along the segment `origin -> target` against solid standing concrete walls/core (`occluders`).
 *
 * Boxes containing either `origin` or `target` are skipped so the wall being blasted
 * (or a fixture mounted flush on it) does not self-occlude. Each distinct barrier
 * intersected attenuates transmission by `0.38` (0 walls = 1.0, 1 wall = 0.38, 2 walls ≈ 0.144).
 */
export function computeWallOcclusion(
  origin: Vec3,
  target: Vec3,
  occluders: readonly DebrisObstacleBox[],
): number {
  if (occluders.length === 0) return 1.0;

  const dx = target[0] - origin[0];
  const dy = target[1] - origin[1];
  const dz = target[2] - origin[2];
  if (dx * dx + dy * dy + dz * dz < 1e-10) return 1.0;

  let transmission = 1.0;

  for (let i = 0; i < occluders.length; i++) {
    const box = occluders[i];
    // Skip degenerate boxes or boxes containing the blast origin or target point.
    if (box.maxX <= box.minX || box.maxY <= box.minY || box.maxZ <= box.minZ) continue;
    if (pointInsideBox(origin, box, SELF_CONTAIN_EPS)) continue;
    if (pointInsideBox(target, box, SELF_CONTAIN_EPS)) continue;

    if (segmentIntersectsBox(origin, dx, dy, dz, box)) {
      transmission *= WALL_OCCLUSION_FACTOR;
      if (transmission <= MIN_OCCLUSION_TRANSMISSION) {
        return MIN_OCCLUSION_TRANSMISSION;
      }
    }
  }

  return transmission;
}

function boxDistanceSqToPoint(p: Vec3, box: DebrisObstacleBox): number {
  const cx = clamp(p[0], box.minX, box.maxX);
  const cy = clamp(p[1], box.minY, box.maxY);
  const cz = clamp(p[2], box.minZ, box.maxZ);
  const dx = p[0] - cx;
  const dy = p[1] - cy;
  const dz = p[2] - cz;
  return dx * dx + dy * dy + dz * dz;
}

function cloneLightState(light: ActiveExplosionLight): ExplosionLightState {
  return {
    pos: [light.pos[0], light.pos[1], light.pos[2]],
    intensity: light.intensity,
    radius: light.radius,
    color: [light.color[0], light.color[1], light.color[2]],
    age: light.age,
    duration: light.duration,
  };
}

/**
 * Manages active expanding blast shockwaves and decaying dynamic explosion lights.
 */
export class OccludedBlastManager {
  readonly waveSpeed: number;

  private readonly waves: ActiveBlastWave[] = [];
  private readonly lights: ActiveExplosionLight[] = [];
  private _totalBlasts = 0;
  private _occludedBlastsCount = 0;

  constructor(opts?: { waveSpeed?: number }) {
    this.waveSpeed =
      opts?.waveSpeed !== undefined && opts.waveSpeed > 0
        ? opts.waveSpeed
        : DEFAULT_BLAST_WAVE_SPEED;
  }

  get totalBlasts(): number {
    return this._totalBlasts;
  }

  get occludedBlastsCount(): number {
    return this._occludedBlastsCount;
  }

  /**
   * Registers an expanding shockwave front, creates a flickering warm-orange explosion
   * light, and generates fireball/soot/pyroclastic dust fluid emitters & initial puffs.
   */
  triggerWave(opts: TriggerWaveOptions): TriggerWaveResult {
    const center: Vec3 = [opts.center[0], opts.center[1], opts.center[2]];
    const radius = Math.max(0.5, opts.radius);
    const maxRadius = radius * BLAST_WAVE_MAX_RADIUS_MULT;
    const strength = Math.max(0, opts.strength);
    const kind: 'blast' | 'car' = opts.kind ?? 'blast';
    const isCar = kind === 'car';

    this._totalBlasts++;

    // Filter & snapshot relevant occluder boxes within the wave's reach (skipping self-containing boxes).
    const maxRSq = maxRadius * maxRadius;
    const activeOccluders: DebrisObstacleBox[] = [];
    for (let i = 0; i < opts.occluders.length; i++) {
      const box = opts.occluders[i];
      if (box.maxX <= box.minX || box.maxY <= box.minY || box.maxZ <= box.minZ) continue;
      if (pointInsideBox(center, box, SELF_CONTAIN_EPS)) continue;
      if (boxDistanceSqToPoint(center, box) <= maxRSq) {
        activeOccluders.push(box);
      }
    }

    const occludedCount = activeOccluders.length;
    if (occludedCount > 0) {
      this._occludedBlastsCount++;
    }

    this.waves.push({
      center,
      radius,
      maxRadius,
      currentRadius: 0,
      strength,
      waveSpeed: this.waveSpeed,
      occluders: activeOccluders,
      kind,
    });

    // Spawn a warm orange dynamic explosion light decaying smoothly over 0.8-1.4 s.
    const duration = isCar
      ? clamp(1.05 + radius * 0.035, 0.95, 1.4)
      : clamp(0.82 + radius * 0.045, 0.8, 1.4);
    const baseIntensity = isCar
      ? clamp(38 + strength * 0.75, 32, 90)
      : clamp(26 + strength * 0.85 + radius * 1.8, 24, 110);
    const baseRadius = clamp(radius * (isCar ? 4.8 : 4.4), 14, 62);
    const lightPos: Vec3 = [center[0], center[1], center[2] + (isCar ? 1.15 : 0.85)];
    const initialColor: Vec3 = isCar ? [1.0, 0.48, 0.14] : [1.0, 0.56, 0.18];

    const seed =
      (Math.imul(this._totalBlasts, 0x9e3779b1) ^
        Math.imul(Math.round(center[0] * 31), 0x85ebca6b) ^
        Math.imul(Math.round(center[1] * 37), 0xc2b2ae35) ^
        Math.imul(Math.round(center[2] * 41), 0x27d4eb2d)) >>>
      0;
    const rng = createRng(seed);

    const activeLight: ActiveExplosionLight = {
      pos: lightPos,
      baseIntensity,
      baseRadius,
      intensity: baseIntensity,
      radius: baseRadius,
      color: [initialColor[0], initialColor[1], initialColor[2]],
      age: 0,
      duration,
      phase: rng() * Math.PI * 2,
    };

    if (this.lights.length >= MAX_EXPLOSION_LIGHTS) {
      // Evict the dimmest / most expired light slot to stay within GPU light budget.
      let evictIdx = 0;
      let lowestScore = Infinity;
      for (let i = 0; i < this.lights.length; i++) {
        const l = this.lights[i];
        const remainingFrac = Math.max(0, 1 - l.age / l.duration);
        const score = l.intensity * remainingFrac;
        if (score < lowestScore) {
          lowestScore = score;
          evictIdx = i;
        }
      }
      this.lights.splice(evictIdx, 1);
    }
    this.lights.push(activeLight);

    // Build shared 3D fluid grid emitters (fireball core + ground-hugging dust/soot skirt).
    const coreRadial = clamp(strength * (isCar ? 0.52 : 0.6), 7, 30);
    const skirtRadial = clamp(strength * (isCar ? 0.68 : 0.8), 10, 36);

    const fluidEmitters: FluidEmitter[] = [
      {
        pos: [center[0], center[1], center[2] + (isCar ? 0.9 : 0.6)],
        radius: clamp(radius * 0.45, 1.4, 6.0),
        vel: [0, 0, isCar ? 8.5 : 6.8],
        radialSpeed: coreRadial,
        dust: isCar ? 0.25 : 0.5,
        fire: isCar ? 1.0 : 0.92,
        soot: isCar ? 0.92 : 0.62,
      },
      {
        pos: [center[0], center[1], Math.max(0.25, center[2] + 0.15)],
        radius: clamp(radius * 0.78, 2.2, 9.5),
        vel: [0, 0, 2.4],
        radialSpeed: skirtRadial,
        dust: isCar ? 0.55 : 0.92,
        fire: isCar ? 0.35 : 0.22,
        soot: isCar ? 0.65 : 0.35,
      },
    ];

    // Build initial volumetric puffs (incandescent fireball, rolling black soot, pyroclastic dust).
    const fluidPuffs: FluidPuffSpawn[] = [];
    const fireCount = isCar ? 8 : 6;
    const sootCount = isCar ? 10 : 6;
    const dustCount = isCar ? 6 : 10;

    for (let i = 0; i < fireCount; i++) {
      const angle = ((i + rng() * 0.7) / fireCount) * Math.PI * 2;
      const elev = 0.25 + rng() * 0.85;
      const dist = radius * (0.08 + rng() * 0.28);
      const speed = (3.5 + rng() * 5.5) * clamp(strength / 25, 0.5, 2.0);
      fluidPuffs.push({
        pos: [
          center[0] + Math.cos(angle) * dist,
          center[1] + Math.sin(angle) * dist,
          center[2] + 0.35 + rng() * radius * 0.25,
        ],
        vel: [
          Math.cos(angle) * speed * 0.65,
          Math.sin(angle) * speed * 0.65,
          speed * (0.65 + elev * 0.65),
        ],
        radius: clamp(radius * (0.18 + rng() * 0.16), 0.7, 3.2),
        growRate: 1.6 + rng() * 1.8,
        life: 1.2 + rng() * 1.1,
        density: 0.78 + rng() * 0.18,
        temp: 0.85 + rng() * 0.15,
        kind: FluidPuffKind.Fire,
        color: [1.0, 0.5 + rng() * 0.14, 0.14 + rng() * 0.08],
      });
    }

    for (let i = 0; i < sootCount; i++) {
      const angle = ((i + rng() * 0.8) / sootCount) * Math.PI * 2;
      const dist = radius * (0.15 + rng() * 0.38);
      const speed = (2.8 + rng() * 4.8) * clamp(strength / 25, 0.5, 1.9);
      fluidPuffs.push({
        pos: [
          center[0] + Math.cos(angle) * dist,
          center[1] + Math.sin(angle) * dist,
          center[2] + 0.5 + rng() * radius * 0.35,
        ],
        vel: [
          Math.cos(angle) * speed * 0.75,
          Math.sin(angle) * speed * 0.75,
          2.8 + rng() * 4.5,
        ],
        radius: clamp(radius * (0.22 + rng() * 0.18), 0.9, 3.8),
        growRate: 1.1 + rng() * 1.3,
        life: 3.4 + rng() * 2.8,
        density: 0.72 + rng() * 0.23,
        temp: 0.15 + rng() * 0.3,
        kind: FluidPuffKind.Soot,
        color: [0.08 + rng() * 0.04, 0.08 + rng() * 0.04, 0.09 + rng() * 0.04],
      });
    }

    for (let i = 0; i < dustCount; i++) {
      const angle = ((i + rng() * 0.75) / dustCount) * Math.PI * 2;
      const dist = radius * (0.25 + rng() * 0.55);
      const outSpeed = (5.0 + rng() * 7.5) * clamp(strength / 25, 0.5, 2.0);
      const tone = 0.5 + rng() * 0.12;
      fluidPuffs.push({
        pos: [
          center[0] + Math.cos(angle) * dist,
          center[1] + Math.sin(angle) * dist,
          Math.max(0.2, center[2] + rng() * 0.6),
        ],
        vel: [
          Math.cos(angle) * outSpeed,
          Math.sin(angle) * outSpeed,
          1.2 + rng() * 2.4,
        ],
        radius: clamp(radius * (0.24 + rng() * 0.2), 1.0, 4.2),
        growRate: 1.3 + rng() * 1.5,
        life: 3.0 + rng() * 2.5,
        density: 0.58 + rng() * 0.26,
        temp: 0.02 + rng() * 0.06,
        kind: FluidPuffKind.Dust,
        color: [tone * 1.04, tone, tone * 0.92],
      });
    }

    return {
      fluidEmitters,
      fluidPuffs,
      light: cloneLightState(activeLight),
      occludedCount,
    };
  }

  /**
   * Advances all active shockwave fronts from `prevR` to `nextR = prevR + waveSpeed * dt`
   * and updates flickering explosion lights.
   */
  step(dt: number, callbacks?: BlastStepCallbacks): BlastStepResult {
    if (!(dt > 0) || !Number.isFinite(dt)) {
      return {
        activeWaves: this.waves.length,
        activeLights: this.getActiveLights(),
      };
    }

    const onShockRing = callbacks?.onShockRing;

    // Advance expanding pressure waves and invoke callback for each swept ring.
    for (let i = this.waves.length - 1; i >= 0; i--) {
      const wave = this.waves[i];
      const prevR = wave.currentRadius;
      const nextR = Math.min(wave.maxRadius, prevR + wave.waveSpeed * dt);
      wave.currentRadius = nextR;

      if (onShockRing && nextR > prevR) {
        const midR = 0.5 * (prevR + nextR);
        const u = midR / wave.radius;
        const frac = midR / wave.maxRadius;
        // Smooth radial overpressure decay from 1.0 near origin to ~0.07 at 3.4 * radius.
        const radialFalloff = (1 / (1 + 0.45 * u * u)) * (1 - 0.55 * frac);
        const ringStrength = wave.strength * radialFalloff;
        const waveCenter = wave.center;
        const waveOccluders = wave.occluders;

        onShockRing(
          [waveCenter[0], waveCenter[1], waveCenter[2]],
          prevR,
          nextR,
          ringStrength,
          (target: Vec3) => computeWallOcclusion(waveCenter, target, waveOccluders),
        );
      }

      if (nextR >= wave.maxRadius - 1e-6) {
        this.waves.splice(i, 1);
      }
    }

    // Decay active dynamic explosion lights with subtle high-frequency fire flicker.
    for (let i = this.lights.length - 1; i >= 0; i--) {
      const light = this.lights[i];
      light.age += dt;
      if (light.age >= light.duration) {
        this.lights.splice(i, 1);
        continue;
      }

      const progress = clamp(light.age / light.duration, 0, 1);
      const envelope = Math.pow(1 - progress, 1.85);
      const flicker =
        0.86 +
        0.09 * Math.sin(light.age * 47.0 + light.phase) +
        0.05 * Math.sin(light.age * 113.0 + light.phase * 1.7);

      light.intensity = light.baseIntensity * envelope * flicker;
      light.radius = light.baseRadius * (0.45 + 0.55 * Math.sqrt(1 - progress));
      // Cool from incandescent bright orange-gold toward deeper ember orange-red.
      light.color[0] = 1.0 - 0.06 * progress;
      light.color[1] = 0.56 - 0.3 * progress;
      light.color[2] = 0.18 - 0.13 * progress;
    }

    return {
      activeWaves: this.waves.length,
      activeLights: this.getActiveLights(),
    };
  }

  /** Returns snapshots of all currently active dynamic explosion lights (up to 6). */
  getActiveLights(): ExplosionLightState[] {
    const out: ExplosionLightState[] = new Array(this.lights.length);
    for (let i = 0; i < this.lights.length; i++) {
      out[i] = cloneLightState(this.lights[i]);
    }
    return out;
  }

  /** Clears all active shockwaves, lights, and counters. */
  reset(): void {
    this.waves.length = 0;
    this.lights.length = 0;
    this._totalBlasts = 0;
    this._occludedBlastsCount = 0;
  }
}
