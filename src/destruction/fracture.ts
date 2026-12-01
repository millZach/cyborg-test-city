// 3-Level Concrete / Facade / Core / Partition Voronoi Sub-Fracture (Milestone 3).
// Splits Level-0 architectural pieces into 6-12 organic Voronoi convex-hull sub-chunks
// (conserving mass, preserving clinging jagged edges on beam/glancing hits, detaching all
// chunks in full-core blasts), emits Level-2 micro-chip bursts, and exposes embedded rebar.

import {
  BODY_HEAT_MASK,
  BODY_PAINT_SHIFT,
  BodyFlag,
  DebrisKind,
  StructuralMaterialId,
  type BodySpawn,
  type FracturePieceResult,
  type HeroPieceMeta,
  type MicroDebrisSpawn,
  type Quat,
  type Vec3,
} from '../physics/types.ts';
import type { KitFragmentShape } from './kit-fragments.ts';
import type { RebarCageStore } from './rebar.ts';

export type FractureMode = 'blast' | 'beam' | 'impact';

export interface FracturePieceOptions {
  impactCenter: Vec3;
  impactDir?: Vec3;
  impactRadius: number;
  strength: number;
  hullCount: number;
  seed?: number;
  rebar?: RebarCageStore;
  mode?: FractureMode;
}

// ---------------------------------------------------------------------------
// Deterministic Mulberry32 PRNG & Vector / Quaternion Helpers
// ---------------------------------------------------------------------------
function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hashSeed(a: number, b: number, c = 0): number {
  let h = (a ^ Math.imul(b, 0x9e3779b1) ^ Math.imul(c, 0x85ebca6b)) >>> 0;
  h = Math.imul(h ^ (h >>> 16), 0x85ebca6b) >>> 0;
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35) >>> 0;
  return (h ^ (h >>> 16)) >>> 0;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function normalize3(x: number, y: number, z: number, fallback: Vec3 = [0, 0, 1]): Vec3 {
  const len = Math.hypot(x, y, z);
  if (!(len > 1e-6)) return [fallback[0], fallback[1], fallback[2]];
  return [x / len, y / len, z / len];
}

function randomUnitVec(rng: () => number): Vec3 {
  const z = rng() * 2 - 1;
  const phi = rng() * Math.PI * 2;
  const r = Math.sqrt(Math.max(0, 1 - z * z));
  return [r * Math.cos(phi), r * Math.sin(phi), z];
}

function quatFromAxisAngle(axis: Vec3, angleRad: number): Quat {
  const half = angleRad * 0.5;
  const s = Math.sin(half);
  return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(half)];
}

/**
 * The pale precast greys of the kit look (linear RGB), by each building's paint id mod 3: the same
 * three as render/scanned-textures.ts PRECAST_TONES (a test keeps them equal).
 */
export const CHIP_PRECAST_TONES: readonly Vec3[] = [[0.6, 0.575, 0.53], [0.57, 0.55, 0.51], [0.62, 0.59, 0.545]];
/** The broken interior of precast: the cement paste and aggregate of the fracture faces, greyer and darker than the skin. */
export const CHIP_FRACTURE_TONE: Vec3 = [0.4, 0.39, 0.37];
/** Board-marked core concrete (kit-meshes.ts concrete_cast). */
const CHIP_CAST_TONE: Vec3 = [0.5, 0.48, 0.45];
const CHIP_DRYWALL_TONE: Vec3 = [0.72, 0.7, 0.66];

/**
 * A chip's colour, taking its parent piece's material: drywall for a partition; otherwise mostly
 * the darker broken interior, and a third of the time a flake of the finished skin (the building's
 * precast grey, or cast concrete for a core wall). Linear RGB, as the debris pass draws it.
 */
function chipColor(piece: HeroPieceMeta, rng: () => number): Vec3 {
  if (piece.kind === 'partition' || piece.material === StructuralMaterialId.Drywall) return varyColor(CHIP_DRYWALL_TONE, rng);
  const skin = piece.kind === 'core-wall' ? CHIP_CAST_TONE : CHIP_PRECAST_TONES[((piece.flags >>> BODY_PAINT_SHIFT) & 0x0f) % 3];
  return varyColor(rng() < 0.34 ? skin : CHIP_FRACTURE_TONE, rng);
}

/** Chip size (m): gravel to a thumb, 2 to 6 cm. */
function chipSize(rng: () => number): number {
  return 0.02 + rng() * 0.04;
}

function varyColor(base: Vec3, rng: () => number): Vec3 {
  const gain = 0.84 + rng() * 0.32;
  return [
    clamp(base[0] * gain, 0.02, 1.0),
    clamp(base[1] * gain, 0.02, 1.0),
    clamp(base[2] * gain, 0.02, 1.0),
  ];
}

// ---------------------------------------------------------------------------
// Public Fracture Eligibility Check
// ---------------------------------------------------------------------------

/**
 * Returns true for brittle concrete/facade/partition/core pieces that sub-fracture
 * into Level-1 Voronoi chunks; false for ductile steel columns/girders and roof units.
 */
export function canFracturePiece(piece: HeroPieceMeta): boolean {
  return (
    piece.kind === 'slab' ||
    piece.kind === 'core-wall' ||
    piece.kind === 'facade' ||
    piece.kind === 'partition'
  );
}

// ---------------------------------------------------------------------------
// Organic Jittered Voronoi Partition Generator
// ---------------------------------------------------------------------------
function makeJitteredSplits(halfSpan: number, count: number, rng: () => number): number[] {
  const splits = new Array<number>(count + 1);
  splits[0] = -halfSpan;
  splits[count] = halfSpan;
  if (count <= 1) return splits;

  const step = (2 * halfSpan) / count;
  const maxJitter = step * 0.22;
  for (let i = 1; i < count; i++) {
    const base = -halfSpan + i * step;
    const j = (rng() - 0.5) * 2 * maxJitter;
    splits[i] = base + j;
  }

  // Enforce strictly monotonic minimum cell widths
  const minWidth = step * 0.42;
  for (let i = 1; i < count; i++) {
    const lo = splits[i - 1] + minWidth;
    const hi = halfSpan - (count - i) * minWidth;
    splits[i] = clamp(splits[i], lo, Math.max(lo, hi));
  }
  return splits;
}

function chooseCellGrid(h0: number, h1: number, rng: () => number): [number, number] {
  const area = 4 * h0 * h1;
  const aspect = h0 / Math.max(h1, 1e-4);

  // Tall/slender pilasters/mullions (e.g. 0.16 x 0.16 x 1.78)
  if (aspect >= 4.0 && h1 < 0.25) {
    return [rng() < 0.5 ? 6 : 7, 1];
  }
  // Long narrow facade spandrels (e.g. 2.75 x 0.08 x 0.32)
  if (aspect >= 3.5) {
    return [rng() < 0.5 ? 4 : 5, 2]; // 8 or 10
  }
  // Medium-elongated spandrels / lintels (e.g. 2.75 x 0.08 x 0.51 or 1.08 x 0.19 x 0.47)
  if (aspect >= 2.0) {
    return [area > 4.0 ? 4 : 3, 2]; // 8 or 6
  }
  // Large walls / partitions (e.g. core-wall 3.17x3.33, partition 5.1x3.3)
  if (area >= 10.0) {
    return rng() < 0.55 ? [4, 3] : [3, 3]; // 12 or 9
  }
  // Standard floor slabs (2.97 x 2.97) and narrower core panels (2.08 x 3.33)
  if (area >= 6.0) {
    return rng() < 0.65 ? [3, 3] : [4, 2]; // 9 or 8
  }
  return [3, 2]; // 6
}

interface RawChunk {
  pos: Vec3;
  halfExtents: Vec3;
  volumeProxy: number;
  dist: number;
  effDist: number;
}

// ---------------------------------------------------------------------------
// Main 3-Level Voronoi Sub-Fracture Function
// ---------------------------------------------------------------------------

/**
 * Splits a Level-0 brittle architectural piece (`slab`, `core-wall`, `facade`, or `partition`)
 * into 6-12 organic Voronoi sub-chunks (`shapeId` in `1..hullCount`, conserving total mass),
 * keeping chunks outside `impactRadius` statically clinging on narrow/glancing hits while
 * detaching core chunks with directional exit-cone velocity + tumble spin, emitting
 * Level-2 micro-chips, and exposing embedded rebar rods when `piece.hasRebar` is true.
 */
export function fracturePiece(
  piece: HeroPieceMeta,
  opts: FracturePieceOptions,
): FracturePieceResult {
  const mode: FractureMode = opts.mode ?? 'blast';
  const safeHullCount = Math.max(1, Math.floor(opts.hullCount));
  const impactCenter = opts.impactCenter;
  const impactRadius = Math.max(0.05, opts.impactRadius);
  const strength = Math.max(0, opts.strength);

  const baseSeed =
    opts.seed !== undefined
      ? opts.seed >>> 0
      : hashSeed(
          piece.bodyId + 1,
          Math.round(impactCenter[0] * 100) ^ (Math.round(impactCenter[1] * 100) << 11),
          Math.round(impactCenter[2] * 100),
        );
  const rng = createRng(baseSeed);

  const hasImpactDir =
    opts.impactDir !== undefined &&
    Math.hypot(opts.impactDir[0], opts.impactDir[1], opts.impactDir[2]) > 1e-5;
  const normImpactDir: Vec3 | null = hasImpactDir
    ? normalize3(opts.impactDir![0], opts.impactDir![1], opts.impactDir![2])
    : null;

  // Sort piece axes descending by half-extent: ax0 >= ax1 >= ax2 (thickness)
  const axes: [0 | 1 | 2, 0 | 1 | 2, 0 | 1 | 2] = [0, 1, 2];
  axes.sort((a, b) => piece.halfExtents[b] - piece.halfExtents[a]);
  const ax0 = axes[0];
  const ax1 = axes[1];
  const ax2 = axes[2];

  const h0 = Math.max(piece.halfExtents[ax0], 0.02);
  const h1 = Math.max(piece.halfExtents[ax1], 0.02);
  const h2 = Math.max(piece.halfExtents[ax2], 0.02);

  const [n0, n1] = chooseCellGrid(h0, h1, rng);
  const uSplits = makeJitteredSplits(h0, n0, rng);

  const rawChunks: RawChunk[] = [];
  let totalVolume = 0;

  for (let iu = 0; iu < n0; iu++) {
    const uMin = uSplits[iu];
    const uMax = uSplits[iu + 1];
    // Independent split jitter per strip produces staggered Voronoi-like cells
    const vSplits = makeJitteredSplits(h1, n1, rng);

    for (let iv = 0; iv < n1; iv++) {
      const vMin = vSplits[iv];
      const vMax = vSplits[iv + 1];

      const uSpan = (uMax - uMin) * 0.5;
      const vSpan = (vMax - vMin) * 0.5;

      const uMid = (uMin + uMax) * 0.5 + (rng() - 0.5) * uSpan * 0.12;
      const vMid = (vMin + vMax) * 0.5 + (rng() - 0.5) * vSpan * 0.12;
      const wMid = (rng() - 0.5) * h2 * 0.08;

      // Trim cell half-extents slightly and clamp strictly inside piece bounds
      const maxHu = Math.max(0.015, Math.min(h0 - uMid, uMid + h0));
      const maxHv = Math.max(0.015, Math.min(h1 - vMid, vMid + h1));
      const maxHw = Math.max(0.015, h2 - Math.abs(wMid));

      const hu = clamp(uSpan * (0.86 + rng() * 0.11), 0.015, maxHu);
      const hv = clamp(vSpan * (0.86 + rng() * 0.11), 0.015, maxHv);
      const hw = clamp(h2 * (0.85 + rng() * 0.12), 0.015, maxHw);

      const pos: Vec3 = [piece.pos[0], piece.pos[1], piece.pos[2]];
      pos[ax0] += uMid;
      pos[ax1] += vMid;
      pos[ax2] += wMid;

      const halfExtents: Vec3 = [0, 0, 0];
      halfExtents[ax0] = hu;
      halfExtents[ax1] = hv;
      halfExtents[ax2] = hw;

      const dx = pos[0] - impactCenter[0];
      const dy = pos[1] - impactCenter[1];
      const dz = pos[2] - impactCenter[2];
      const dist = Math.hypot(dx, dy, dz);

      let effDist = dist;
      if (mode === 'beam' && normImpactDir) {
        const along = dx * normImpactDir[0] + dy * normImpactDir[1] + dz * normImpactDir[2];
        const px = dx - normImpactDir[0] * along;
        const py = dy - normImpactDir[1] * along;
        const pz = dz - normImpactDir[2] * along;
        const perpDist = Math.hypot(px, py, pz);
        if (Math.abs(along) <= impactRadius * 2.2) {
          effDist = Math.min(dist, perpDist);
        }
      }

      const vol = hu * hv * hw;
      totalVolume += vol;
      rawChunks.push({ pos, halfExtents, volumeProxy: vol, dist, effDist });
    }
  }

  // Classify detached vs clinging sub-chunks
  const allInsideCore = rawChunks.every((c) => c.effDist <= impactRadius);
  const detachedFlags = new Array<boolean>(rawChunks.length);
  let detachedCount = 0;

  for (let i = 0; i < rawChunks.length; i++) {
    if (allInsideCore) {
      detachedFlags[i] = true;
      detachedCount++;
    } else {
      // Subtle jagged-edge jitter around impactRadius for organic crater rims
      const jaggedRadius = impactRadius * (0.92 + rng() * 0.16);
      const det = rawChunks[i].effDist <= jaggedRadius;
      detachedFlags[i] = det;
      if (det) detachedCount++;
    }
  }

  // Guarantee at least the closest sub-chunk detaches when a piece fractures
  if (detachedCount === 0 && rawChunks.length > 0) {
    let bestIdx = 0;
    for (let i = 1; i < rawChunks.length; i++) {
      if (rawChunks[i].effDist < rawChunks[bestIdx].effDist) {
        bestIdx = i;
      }
    }
    detachedFlags[bestIdx] = true;
    detachedCount = 1;
  }

  // Preserve original material flags; clear Static/Sleeping/WakePending/Parked/Heat; set FracturedChunk
  const clearMask =
    BodyFlag.Static |
    BodyFlag.Sleeping |
    BodyFlag.WakePending |
    BodyFlag.Parked |
    BODY_HEAT_MASK;
  const baseMaterialFlags = ((piece.flags & ~clearMask) | BodyFlag.FracturedChunk) >>> 0;
  const totalMass = Math.max(piece.dynamicMass, 1e-3);
  const invTotalVol = totalVolume > 1e-12 ? 1 / totalVolume : 1 / Math.max(1, rawChunks.length);

  const thinAxisVec: Vec3 = [
    ax2 === 0 ? 1 : 0,
    ax2 === 1 ? 1 : 0,
    ax2 === 2 ? 1 : 0,
  ];

  const chunks: BodySpawn[] = new Array(rawChunks.length);
  const clingingLocalIndices: number[] = [];
  const detachedCenters: Vec3[] = [];

  for (let i = 0; i < rawChunks.length; i++) {
    const rc = rawChunks[i];
    const chunkMass = totalMass * (rc.volumeProxy * invTotalVol);
    const shapeId = 1 + Math.floor(rng() * safeHullCount);

    if (detachedFlags[i]) {
      detachedCenters.push(rc.pos);

      const radDir = normalize3(
        rc.pos[0] - impactCenter[0],
        rc.pos[1] - impactCenter[1],
        rc.pos[2] - impactCenter[2],
        randomUnitVec(rng),
      );

      let coneDir: Vec3;
      if (normImpactDir) {
        coneDir = normalize3(
          normImpactDir[0] * 0.65 + radDir[0] * 0.35 + (rng() - 0.5) * 0.42,
          normImpactDir[1] * 0.65 + radDir[1] * 0.35 + (rng() - 0.5) * 0.42,
          normImpactDir[2] * 0.65 + radDir[2] * 0.35 + (rng() - 0.5) * 0.32 + 0.16,
          radDir,
        );
      } else {
        coneDir = normalize3(
          radDir[0] + (rng() - 0.5) * 0.38,
          radDir[1] + (rng() - 0.5) * 0.38,
          radDir[2] + (rng() - 0.5) * 0.28 + 0.18,
          radDir,
        );
      }

      const proximity = clamp(1.15 - 0.45 * (rc.effDist / impactRadius), 0.58, 1.15);
      const strengthScale = 0.68 + 0.62 * clamp(strength / 22, 0, 1.2);
      // (a beam melts its fragments out: they drop, never thrown; api.ts beam)
      const speed =
        strength <= 0 || mode === 'beam'
          ? 0
          : clamp((6.8 + rng() * 6.2) * proximity * strengthScale, 6.0, 16.0);

      const vel: Vec3 = [
        coneDir[0] * speed,
        coneDir[1] * speed,
        coneDir[2] * speed,
      ];

      const spinAxis = randomUnitVec(rng);
      const spinRate = mode === 'beam' ? 0.3 + rng() * 0.6 : 2.5 + rng() * 6.0;
      const angVel: Vec3 = [
        spinAxis[0] * spinRate,
        spinAxis[1] * spinRate,
        spinAxis[2] * spinRate,
      ];

      const yawAngle = (rng() - 0.5) * 0.28;
      const quat = quatFromAxisAngle(thinAxisVec, yawAngle);

      chunks[i] = {
        pos: rc.pos,
        quat,
        vel,
        angVel,
        halfExtents: rc.halfExtents,
        mass: chunkMass,
        shapeId,
        friction: 0.68,
        restitution: 0.08,
        flags: baseMaterialFlags,
      };
    } else {
      clingingLocalIndices.push(i);
      const yawAngle = (rng() - 0.5) * 0.14;
      const quat = quatFromAxisAngle(thinAxisVec, yawAngle);

      chunks[i] = {
        pos: rc.pos,
        quat,
        vel: [0, 0, 0],
        angVel: [0, 0, 0],
        halfExtents: rc.halfExtents,
        // Retain true physical mass for mass conservation & later detachment;
        // BodyFlag.Static tells packBody() to set invMass = 0 while clinging.
        mass: chunkMass,
        shapeId,
        friction: 0.72,
        restitution: 0.05,
        flags: (baseMaterialFlags | BodyFlag.Static) >>> 0,
      };
    }
  }

  // Level-2 Micro-Chips / Gravel Burst (18-45 ConcreteChip particles)
  const debris = burstChips(piece, rng, detachedCenters, detachedCount / Math.max(1, rawChunks.length), strength, impactCenter, normImpactDir, 0.6);

  // Expose embedded rebar cage for reinforced concrete pieces
  let exposedRebarCount = 0;
  if (piece.hasRebar && opts.rebar) {
    const bendStrength = clamp(strength / 18, 0.45, 1.25);
    exposedRebarCount = opts.rebar.exposeForBody(
      piece.bodyId,
      impactCenter,
      bendStrength,
    );
  }

  return {
    originalBodyId: piece.bodyId,
    chunks,
    clingingLocalIndices,
    clingingCount: clingingLocalIndices.length,
    debris,
    exposedRebarCount,
  };
}

/** The Level-2 chip burst of a fracture: 18-45 ConcreteChip particles around the detached chunks, times `scale` (at least 4). */
function burstChips(
  piece: HeroPieceMeta,
  rng: () => number,
  detachedCenters: Vec3[],
  detachedFrac: number,
  strength: number,
  impactCenter: Vec3,
  normImpactDir: Vec3 | null,
  scale = 1,
  center: Vec3 = piece.pos,
): MicroDebrisSpawn[] {
  const chipCount = Math.max(4, Math.round(scale * clamp(
    Math.round(18 + clamp(detachedFrac * 0.65 + clamp(strength, 0, 30) / 85, 0, 1) * 27),
    18,
    45,
  )));
  const debris: MicroDebrisSpawn[] = new Array(chipCount);

  for (let i = 0; i < chipCount; i++) {
    const anchor =
      detachedCenters.length > 0
        ? detachedCenters[i % detachedCenters.length]
        : center;

    const px = clamp(
      anchor[0] + (rng() - 0.5) * Math.min(0.8, piece.halfExtents[0] * 0.9),
      center[0] - piece.halfExtents[0],
      center[0] + piece.halfExtents[0],
    );
    const py = clamp(
      anchor[1] + (rng() - 0.5) * Math.min(0.8, piece.halfExtents[1] * 0.9),
      center[1] - piece.halfExtents[1],
      center[1] + piece.halfExtents[1],
    );
    const pz = clamp(
      anchor[2] + (rng() - 0.5) * Math.min(0.8, piece.halfExtents[2] * 0.9),
      center[2] - piece.halfExtents[2],
      center[2] + piece.halfExtents[2],
    );

    const outRad = normalize3(
      px - impactCenter[0],
      py - impactCenter[1],
      pz - impactCenter[2],
      randomUnitVec(rng),
    );
    const sprayDir = normImpactDir
      ? normalize3(
          normImpactDir[0] * 0.5 + outRad[0] * 0.5 + (rng() - 0.5) * 0.75,
          normImpactDir[1] * 0.5 + outRad[1] * 0.5 + (rng() - 0.5) * 0.75,
          normImpactDir[2] * 0.5 + outRad[2] * 0.5 + 0.35 + rng() * 0.45,
          [0, 0, 1],
        )
      : normalize3(
          outRad[0] + (rng() - 0.5) * 0.75,
          outRad[1] + (rng() - 0.5) * 0.75,
          outRad[2] + 0.38 + rng() * 0.45,
          [0, 0, 1],
        );

    const chipSpeed = (5.0 + rng() * 11.0) * (0.7 + 0.5 * clamp(strength / 20, 0, 1.3));
    debris[i] = {
      pos: [px, py, pz],
      vel: [
        sprayDir[0] * chipSpeed,
        sprayDir[1] * chipSpeed,
        sprayDir[2] * chipSpeed + 1.2 + rng() * 2.4,
      ],
      size: chipSize(rng),
      kind: DebrisKind.ConcreteChip,
      color: chipColor(piece, rng),
      life: 26 + rng() * 16,
      heat: 0,
      angSpeed: 6 + rng() * 14,
    };
  }

  return debris;
}

// ---------------------------------------------------------------------------
// Reusable Level-2 Micro-Chip Helper (Secondary Impacts, Spalling, Dust Chips)
// ---------------------------------------------------------------------------

/**
 * Generates a spray of `DebrisKind.ConcreteChip` micro-debris around `at` along `dir`.
 * Used for secondary rubble impacts, thermal beam spalling, and concrete fracture dust.
 */
export function generateImpactChips(
  at: Vec3,
  dir: Vec3,
  count: number,
  color: Vec3,
  speed = 9.5,
  seed?: number,
): MicroDebrisSpawn[] {
  const n = Math.max(0, Math.floor(count));
  if (n === 0) return [];

  const resolvedSeed =
    seed !== undefined
      ? seed >>> 0
      : hashSeed(
          Math.round(at[0] * 1000) ^ (Math.round(at[1] * 1000) << 11),
          Math.round(at[2] * 1000) ^ (n << 7),
          Math.round(speed * 100),
        );
  const rng = createRng(resolvedSeed);
  const baseDir = normalize3(dir[0], dir[1], dir[2], [0, 0, 1]);
  const baseSpeed = Math.max(0, speed);

  const out: MicroDebrisSpawn[] = new Array(n);
  for (let i = 0; i < n; i++) {
    const jitter = randomUnitVec(rng);
    const sprayDir = normalize3(
      baseDir[0] + jitter[0] * 0.65,
      baseDir[1] + jitter[1] * 0.65,
      baseDir[2] + jitter[2] * 0.55 + 0.25,
      baseDir,
    );
    const spd = baseSpeed * (0.55 + rng() * 0.85);

    out[i] = {
      pos: [
        at[0] + (rng() - 0.5) * 0.24,
        at[1] + (rng() - 0.5) * 0.24,
        at[2] + (rng() - 0.5) * 0.24,
      ],
      vel: [
        sprayDir[0] * spd,
        sprayDir[1] * spd,
        sprayDir[2] * spd + 0.8 + rng() * 1.8,
      ],
      size: chipSize(rng),
      kind: DebrisKind.ConcreteChip,
      color: varyColor(color, rng),
      life: 22 + rng() * 16,
      heat: 0,
      angSpeed: 6 + rng() * 16,
    };
  }

  return out;
}

// ---------------------------------------------------------------------------
// Authored kit fragments (fragment-layout.ts, kit-fragments.ts)
// ---------------------------------------------------------------------------

/** A body's live pose, for a piece that breaks where it has fallen rather than where it stood. */
export interface PiecePose {
  pos: Vec3;
  quat: Quat;
  vel?: Vec3;
  angVel?: Vec3;
}

export type KitFractureMode = FractureMode | 'ground';

export interface KitFracturePieceOptions extends Omit<FracturePieceOptions, 'hullCount' | 'mode'> {
  mode?: KitFractureMode;
  /** The piece's live pose; its rest place and upright if absent. */
  pose?: PiecePose;
}

function rotateByQuat(q: Quat, v: Vec3): Vec3 {
  const [qx, qy, qz, qw] = q;
  const tx = 2 * (qy * v[2] - qz * v[1]);
  const ty = 2 * (qz * v[0] - qx * v[2]);
  const tz = 2 * (qx * v[1] - qy * v[0]);
  return [
    v[0] + qw * tx + (qy * tz - qz * ty),
    v[1] + qw * ty + (qz * tx - qx * tz),
    v[2] + qw * tz + (qx * ty - qy * tx),
  ];
}

/**
 * Break a kit-drawn piece into its authored fragments: the cells of its layout, stretched to the
 * piece as the kit mesh is and placed at its pose, so they fill exactly the box the piece filled
 * and the drawn fragments line up with the panel they came from. Mass is shared by volume.
 *
 * Modes as fracturePiece: a blast, beam or ram detaches the fragments near the hit with the same
 * exit cone and leaves the rest clinging (Static), and the chips and exposed rebar are the same.
 * `'ground'` is a piece that has hit the ground or rubble hard after falling: every fragment comes
 * free, carrying the piece's own velocity with a small spread away from its centre, and the
 * piece's rebar cage stays as it is (the fragments carry their own stubs).
 */
export function fractureKitPiece(
  piece: HeroPieceMeta,
  shapes: readonly KitFragmentShape[],
  nominal: Vec3,
  opts: KitFracturePieceOptions,
): FracturePieceResult {
  const mode: KitFractureMode = opts.mode ?? 'blast';
  const ground = mode === 'ground';
  const impactCenter = opts.impactCenter;
  const impactRadius = Math.max(0.05, opts.impactRadius);
  const strength = Math.max(0, opts.strength);
  const rng = createRng(opts.seed !== undefined ? opts.seed >>> 0 : hashSeed(piece.bodyId + 7, shapes.length, Math.round(impactCenter[2] * 100)));
  const quarter = shapes[0]?.quarter ?? 0;
  const tn: Vec3 = quarter & 1 ? [nominal[1], nominal[0], nominal[2]] : [nominal[0], nominal[1], nominal[2]];
  const k: Vec3 = [piece.halfExtents[0] / tn[0], piece.halfExtents[1] / tn[1], piece.halfExtents[2] / tn[2]];
  const pose: PiecePose = opts.pose ?? { pos: piece.pos, quat: [0, 0, 0, 1] };

  const hasDir = opts.impactDir !== undefined && Math.hypot(opts.impactDir[0], opts.impactDir[1], opts.impactDir[2]) > 1e-5;
  const dir: Vec3 | null = hasDir ? normalize3(opts.impactDir![0], opts.impactDir![1], opts.impactDir![2]) : null;

  const clearMask = BodyFlag.Static | BodyFlag.Sleeping | BodyFlag.WakePending | BodyFlag.Parked | BODY_HEAT_MASK;
  const baseFlags = ((piece.flags & ~clearMask) | BodyFlag.FracturedChunk) >>> 0;
  const totalMass = Math.max(piece.dynamicMass, 1e-3);

  const placed = shapes.map((s) => {
    const local: Vec3 = [s.com[0] * k[0], s.com[1] * k[1], s.com[2] * k[2]];
    const off = rotateByQuat(pose.quat, local);
    const pos: Vec3 = [pose.pos[0] + off[0], pose.pos[1] + off[1], pose.pos[2] + off[2]];
    const dx = pos[0] - impactCenter[0];
    const dy = pos[1] - impactCenter[1];
    const dz = pos[2] - impactCenter[2];
    const dist = Math.hypot(dx, dy, dz);
    let effDist = dist;
    if (mode === 'beam' && dir) {
      const along = dx * dir[0] + dy * dir[1] + dz * dir[2];
      const perp = Math.hypot(dx - dir[0] * along, dy - dir[1] * along, dz - dir[2] * along);
      if (Math.abs(along) <= impactRadius * 2.2) effDist = Math.min(dist, perp);
    }
    return { s, pos, off, effDist };
  });

  // Which fragments come free: all of them on the ground; near the hit otherwise (at least one).
  const detached = placed.map((p) => ground || p.effDist <= impactRadius * (0.92 + rng() * 0.16));
  if (!detached.some(Boolean) && placed.length > 0) {
    let best = 0;
    for (let i = 1; i < placed.length; i++) if (placed[i].effDist < placed[best].effDist) best = i;
    detached[best] = true;
  }

  const chunks: BodySpawn[] = [];
  const clingingLocalIndices: number[] = [];
  const detachedCenters: Vec3[] = [];
  const baseVel: Vec3 = pose.vel ?? [0, 0, 0];
  const baseAng: Vec3 = pose.angVel ?? [0, 0, 0];
  for (let i = 0; i < placed.length; i++) {
    const { s, pos, off } = placed[i];
    const halfExtents: Vec3 = [s.half[0] * k[0], s.half[1] * k[1], s.half[2] * k[2]];
    const mass = totalMass * s.share;
    if (!detached[i]) {
      clingingLocalIndices.push(i);
      chunks.push({ pos, quat: pose.quat, vel: [0, 0, 0], angVel: [0, 0, 0], halfExtents, mass, shapeId: s.shapeId, friction: 0.72, restitution: 0.05, flags: (baseFlags | BodyFlag.Static) >>> 0 });
      continue;
    }
    detachedCenters.push(pos);
    let vel: Vec3;
    let angVel: Vec3;
    if (ground) {
      // Thrown apart by the landing: the piece's velocity, the energy of the hit spread outwards.
      const out = normalize3(off[0], off[1], off[2] * 0.3, randomUnitVec(rng));
      const kick = clamp(0.35 + strength * 0.07, 0.4, 2.6) * (0.7 + rng() * 0.6);
      vel = [baseVel[0] + out[0] * kick, baseVel[1] + out[1] * kick, Math.max(baseVel[2], 0) + kick * (0.35 + rng() * 0.5)];
      const spin = randomUnitVec(rng);
      const rate = 0.8 + rng() * 2.2;
      angVel = [baseAng[0] * 0.5 + spin[0] * rate, baseAng[1] * 0.5 + spin[1] * rate, baseAng[2] * 0.5 + spin[2] * rate];
    } else {
      const rad = normalize3(pos[0] - impactCenter[0], pos[1] - impactCenter[1], pos[2] - impactCenter[2], randomUnitVec(rng));
      const cone = dir
        ? normalize3(dir[0] * 0.65 + rad[0] * 0.35 + (rng() - 0.5) * 0.42, dir[1] * 0.65 + rad[1] * 0.35 + (rng() - 0.5) * 0.42, dir[2] * 0.65 + rad[2] * 0.35 + (rng() - 0.5) * 0.32 + 0.16, rad)
        : normalize3(rad[0] + (rng() - 0.5) * 0.38, rad[1] + (rng() - 0.5) * 0.38, rad[2] + (rng() - 0.5) * 0.28 + 0.18, rad);
      const proximity = clamp(1.15 - 0.45 * (placed[i].effDist / impactRadius), 0.58, 1.15);
      const strengthScale = 0.68 + 0.62 * clamp(strength / 22, 0, 1.2);
      // (big authored pieces leave slower than the small grid cells did)
      // (a beam melts its fragments out: they drop, never thrown; api.ts beam)
      const speed = strength <= 0 || mode === 'beam' ? 0 : clamp((5.2 + rng() * 4.8) * proximity * strengthScale, 4.0, 13.0);
      vel = [cone[0] * speed, cone[1] * speed, cone[2] * speed];
      const spin = randomUnitVec(rng);
      const rate = mode === 'beam' ? 0.3 + rng() * 0.6 : 1.5 + rng() * 3.5;
      angVel = [spin[0] * rate, spin[1] * rate, spin[2] * rate];
    }
    chunks.push({ pos, quat: pose.quat, vel, angVel, halfExtents, mass, shapeId: s.shapeId, friction: 0.68, restitution: 0.06, flags: baseFlags });
  }

  const debris = burstChips(piece, rng, detachedCenters, detachedCenters.length / Math.max(1, placed.length), strength, impactCenter, dir,
    ground ? 0.15 : 0.5, pose.pos);

  let exposedRebarCount = 0;
  if (!ground && piece.hasRebar && opts.rebar) {
    exposedRebarCount = opts.rebar.exposeForBody(piece.bodyId, impactCenter, clamp(strength / 18, 0.45, 1.25));
  }
  return { originalBodyId: piece.bodyId, chunks, clingingLocalIndices, clingingCount: clingingLocalIndices.length, debris, exposedRebarCount };
}
