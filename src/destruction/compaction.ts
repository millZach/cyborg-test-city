// Deep-Pile Rubble Compaction into the Deformable Heightfield (Milestone 4).
// Merges deeply buried, long-sleeping concrete/masonry rubble chunks into smooth,
// climbable heightfield mounds so massive collapse heaps stabilize at high FPS
// while upper surface chunks stay dynamically simulated with zero floating.

import {
  BODY_STRIDE_FLOATS,
  B_FLAGS,
  B_HALF_X,
  B_HALF_Y,
  B_HALF_Z,
  B_INV_MASS,
  B_POS_X,
  B_POS_Y,
  B_POS_Z,
  B_SHAPE_ID,
  B_SLEEP_TIMER,
  BodyFlag,
  SHAPE_OBB,
  type CompactionResult,
  type WakeVolume,
} from '../physics/types.ts';
import type { DeformableHeightfield } from '../physics/heightfield.ts';

export const DEFAULT_MIN_SLEEP_SEC = 4.5;
export const DEFAULT_MIN_NEIGHBORS = 2;
export const DEFAULT_MAX_COMPACTED_PER_PASS = 180;

const NEIGHBOR_RADIUS_XY = 2.2;
const NEIGHBOR_RADIUS_XY_SQ = NEIGHBOR_RADIUS_XY * NEIGHBOR_RADIUS_XY;
const NEIGHBOR_Z_BELOW_TOL = 0.65;
const NEIGHBOR_Z_ABOVE_MAX = 3.5;
const MAX_HEIGHT_ABOVE_GROUND = 3.5;
const MIN_HEIGHT_ABOVE_GROUND = -2.0;
const VORONOI_HULL_FILL_FACTOR = 0.65;
const RUBBLE_VOID_RATIO_FACTOR = 1.25;

const EXCLUDED_BODY_FLAGS =
  BodyFlag.Static |
  BodyFlag.Parked |
  BodyFlag.Car |
  BodyFlag.Prop |
  BodyFlag.Kinematic;

export interface CompactionOptions {
  /** Minimum continuous sleep time in seconds before a chunk can compact (default 4.5). */
  minSleepSec?: number;
  /** Minimum nearby sleeping rubble neighbors within 2.2 m horizontally (default 2). */
  minNeighbors?: number;
  /** Maximum chunks compacted per pass to keep frame time smooth (default 180). */
  maxCompactedPerPass?: number;
  /** Optional body indices to exclude from compaction (e.g. hero/tracked chunks). */
  excludeBodyIds?: Set<number>;
}

interface SleepingRubbleRecord {
  id: number;
  x: number;
  y: number;
  z: number;
  hx: number;
  hy: number;
  hz: number;
  shapeId: number;
  sleepTimer: number;
  hfHeight: number;
  zAboveGround: number;
  eligible: boolean;
}

interface CompactionCandidate {
  rec: SleepingRubbleRecord;
  neighborCount: number;
  aboveCount: number;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function cellKey(cx: number, cy: number): number {
  // Pack signed cell coordinates into a lossless JS integer key (within 53-bit range).
  return (cx + 1048576) * 2097152 + (cy + 1048576);
}

/**
 * Scans packed GPU rigid-body state (`bodiesData`) for deeply buried, long-sleeping
 * dynamic rubble chunks and compacts up to `maxCompactedPerPass` of them into smooth
 * raised mounds on `heightfield`.
 *
 * The caller should subsequently call `solver.parkBodies(result.compactedBodyIds)`,
 * re-upload `heightfield`, and wake bodies above `result.dirtyBounds` so remaining
 * surface rubble settles onto the newly raised mound with zero floating.
 */
export function compactBuriedRubble(
  bodiesData: Float32Array,
  bodyCount: number,
  heightfield: DeformableHeightfield,
  opts?: CompactionOptions,
): CompactionResult {
  const safeCount = Math.min(
    Math.max(0, Math.floor(bodyCount)),
    Math.floor(bodiesData.length / BODY_STRIDE_FLOATS),
  );

  if (safeCount === 0) {
    return {
      compactedBodyIds: [],
      compactedCount: 0,
      dirtyBounds: null,
      maxMoundZ: 0,
      volumeAddedM3: 0,
    };
  }

  const minSleepSec = opts?.minSleepSec ?? DEFAULT_MIN_SLEEP_SEC;
  const minNeighbors = Math.max(0, Math.floor(opts?.minNeighbors ?? DEFAULT_MIN_NEIGHBORS));
  const maxCompactedPerPass = Math.max(
    0,
    Math.floor(opts?.maxCompactedPerPass ?? DEFAULT_MAX_COMPACTED_PER_PASS),
  );
  const excludeBodyIds = opts?.excludeBodyIds;

  if (maxCompactedPerPass === 0) {
    return {
      compactedBodyIds: [],
      compactedCount: 0,
      dirtyBounds: null,
      maxMoundZ: 0,
      volumeAddedM3: 0,
    };
  }

  // Zero-copy u32 view over the same ArrayBuffer for exact bitcast u32 reads (flags & shapeId).
  const u32View = new Uint32Array(bodiesData.buffer, bodiesData.byteOffset, bodiesData.length);

  const sleepingRubble: SleepingRubbleRecord[] = [];
  const grid = new Map<number, number[]>();
  const invCell = 1 / NEIGHBOR_RADIUS_XY;

  // Pass 1: Gather all sleeping dynamic rubble chunks into a 2D spatial hash for O(N) neighbor queries.
  for (let id = 0; id < safeCount; id++) {
    const off = id * BODY_STRIDE_FLOATS;
    const invMass = bodiesData[off + B_INV_MASS];
    if (!(invMass > 0)) continue;

    const flags = u32View[off + B_FLAGS];
    if ((flags & BodyFlag.Sleeping) === 0) continue;
    if ((flags & EXCLUDED_BODY_FLAGS) !== 0) continue;

    const px = bodiesData[off + B_POS_X];
    const py = bodiesData[off + B_POS_Y];
    const pz = bodiesData[off + B_POS_Z];
    const hx = bodiesData[off + B_HALF_X];
    const hy = bodiesData[off + B_HALF_Y];
    const hz = bodiesData[off + B_HALF_Z];
    if (
      !Number.isFinite(px) ||
      !Number.isFinite(py) ||
      !Number.isFinite(pz) ||
      !Number.isFinite(hx) ||
      !Number.isFinite(hy) ||
      !Number.isFinite(hz)
    ) {
      continue;
    }

    const sleepTimer = bodiesData[off + B_SLEEP_TIMER];
    const shapeId = u32View[off + B_SHAPE_ID];
    const hfHeight = heightfield.sampleHeight(px, py);
    const zAboveGround = pz - hfHeight;

    const eligible =
      sleepTimer >= minSleepSec &&
      !(excludeBodyIds !== undefined && excludeBodyIds.has(id)) &&
      zAboveGround <= MAX_HEIGHT_ABOVE_GROUND &&
      zAboveGround >= MIN_HEIGHT_ABOVE_GROUND;

    const recIndex = sleepingRubble.length;
    sleepingRubble.push({
      id,
      x: px,
      y: py,
      z: pz,
      hx: Math.max(0.05, Math.abs(hx)),
      hy: Math.max(0.05, Math.abs(hy)),
      hz: Math.max(0.05, Math.abs(hz)),
      shapeId,
      sleepTimer,
      hfHeight,
      zAboveGround,
      eligible,
    });

    const cx = Math.floor(px * invCell);
    const cy = Math.floor(py * invCell);
    const key = cellKey(cx, cy);
    let bucket = grid.get(key);
    if (!bucket) {
      bucket = [];
      grid.set(key, bucket);
    }
    bucket.push(recIndex);
  }

  if (sleepingRubble.length === 0) {
    return {
      compactedBodyIds: [],
      compactedCount: 0,
      dirtyBounds: null,
      maxMoundZ: 0,
      volumeAddedM3: 0,
    };
  }

  // Pass 2: Evaluate burial / surrounding neighbor counts for eligible candidates.
  const candidates: CompactionCandidate[] = [];

  for (let i = 0; i < sleepingRubble.length; i++) {
    const rec = sleepingRubble[i];
    if (!rec.eligible) continue;

    const cx = Math.floor(rec.x * invCell);
    const cy = Math.floor(rec.y * invCell);
    let neighborCount = 0;
    let aboveCount = 0;

    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const bucket = grid.get(cellKey(cx + dx, cy + dy));
        if (!bucket) continue;

        for (let k = 0; k < bucket.length; k++) {
          const otherIdx = bucket[k];
          if (otherIdx === i) continue;
          const other = sleepingRubble[otherIdx];

          const ddx = other.x - rec.x;
          const ddy = other.y - rec.y;
          if (ddx * ddx + ddy * ddy > NEIGHBOR_RADIUS_XY_SQ) continue;

          const dz = other.z - rec.z;
          if (dz < -NEIGHBOR_Z_BELOW_TOL || dz > NEIGHBOR_Z_ABOVE_MAX) continue;

          neighborCount++;
          // A higher chunk beside this one does not bury it. Count cover over the
          // centre conservatively, using a footprint inside any rotated box.
          const coverRadius = Math.min(other.hx, other.hy, other.hz);
          if (dz > 0.15 && ddx * ddx + ddy * ddy <= coverRadius * coverRadius) aboveCount++;
        }
      }
    }

    if (neighborCount >= minNeighbors && aboveCount > 0) {
      candidates.push({ rec, neighborCount, aboveCount });
    }
  }

  if (candidates.length === 0) {
    return {
      compactedBodyIds: [],
      compactedCount: 0,
      dirtyBounds: null,
      maxMoundZ: 0,
      volumeAddedM3: 0,
    };
  }

  // Pass 3: Prioritize lowest / deepest-buried chunks first so the pile compacts from the bottom up.
  candidates.sort((a, b) => {
    const dz = a.rec.zAboveGround - b.rec.zAboveGround;
    if (Math.abs(dz) > 0.05) return dz;
    if (b.aboveCount !== a.aboveCount) return b.aboveCount - a.aboveCount;
    if (b.neighborCount !== a.neighborCount) return b.neighborCount - a.neighborCount;
    if (b.rec.sleepTimer !== a.rec.sleepTimer) return b.rec.sleepTimer - a.rec.sleepTimer;
    return a.rec.id - b.rec.id;
  });

  const limit = Math.min(candidates.length, maxCompactedPerPass);
  const compactedBodyIds: number[] = new Array(limit);

  let dirtyMinX = Infinity;
  let dirtyMinY = Infinity;
  let dirtyMaxX = -Infinity;
  let dirtyMaxY = -Infinity;
  let volumeAddedM3 = 0;

  // Pass 4: Raise smooth climbable mounds on the heightfield for each compacted chunk.
  for (let i = 0; i < limit; i++) {
    const rec = candidates[i].rec;
    const shapeFill = rec.shapeId === SHAPE_OBB ? 1.0 : VORONOI_HULL_FILL_FACTOR;
    const chunkVolume = 8 * rec.hx * rec.hy * rec.hz * shapeFill;
    const bulkVolume = chunkVolume * RUBBLE_VOID_RATIO_FACTOR;

    const moundRadius = Math.max(1.3, Math.max(rec.hx, rec.hy) * 2.4);
    const deltaH = clamp(bulkVolume * 0.14, 0.04, 0.28);

    const bounds = heightfield.raiseMound(rec.x, rec.y, moundRadius, deltaH);
    if (bounds[0] < dirtyMinX) dirtyMinX = bounds[0];
    if (bounds[1] < dirtyMinY) dirtyMinY = bounds[1];
    if (bounds[2] > dirtyMaxX) dirtyMaxX = bounds[2];
    if (bounds[3] > dirtyMaxY) dirtyMaxY = bounds[3];

    volumeAddedM3 += bulkVolume;
    compactedBodyIds[i] = rec.id;
  }

  const dirtyBounds: [number, number, number, number] = [
    dirtyMinX,
    dirtyMinY,
    dirtyMaxX,
    dirtyMaxY,
  ];

  // Scan the exact dirty region on the heightfield to report true peak mound elevation.
  const { width, height: gridH, extent } = heightfield.config;
  const ixMin = Math.max(0, Math.floor((dirtyMinX + extent) / heightfield.cellSizeX));
  const ixMax = Math.min(width - 1, Math.ceil((dirtyMaxX + extent) / heightfield.cellSizeX));
  const iyMin = Math.max(0, Math.floor((dirtyMinY + extent) / heightfield.cellSizeY));
  const iyMax = Math.min(gridH - 1, Math.ceil((dirtyMaxY + extent) / heightfield.cellSizeY));

  let maxMoundZ = -Infinity;
  for (let iy = iyMin; iy <= iyMax; iy++) {
    const rowOff = iy * width;
    for (let ix = ixMin; ix <= ixMax; ix++) {
      const h = heightfield.heights[rowOff + ix];
      if (h > maxMoundZ) maxMoundZ = h;
    }
  }
  if (!Number.isFinite(maxMoundZ)) {
    maxMoundZ = 0;
  }

  return {
    compactedBodyIds,
    compactedCount: limit,
    dirtyBounds,
    maxMoundZ,
    volumeAddedM3,
  };
}

/**
 * Helper to convert a compaction `dirtyBounds` footprint into a 3D `WakeVolume`
 * suitable for `solver.wakeBox(...)` so surface rubble above the raised mound settles cleanly.
 */
export function compactionDirtyToWakeVolume(
  dirtyBounds: [number, number, number, number],
  maxMoundZ: number,
  padXY = 1.0,
  padTopZ = 6.0,
): WakeVolume {
  return {
    minX: dirtyBounds[0] - padXY,
    minY: dirtyBounds[1] - padXY,
    minZ: -4.0,
    maxX: dirtyBounds[2] + padXY,
    maxY: dirtyBounds[3] + padXY,
    maxZ: Math.max(0, maxMoundZ) + padTopZ,
  };
}
