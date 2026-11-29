// Milestone 1 + Milestone 2 + Milestone 3 + Milestone 4 WebGPU AVBD Physics Sandbox — entry point,
// camera controls, scene spawners (M1 piles/crater + M2/M3/M4 15-Storey Hero Building with
// Voronoi sub-fracture, exposed rebar, 3-stage glass, thermal cutting beams, 65k GPU debris,
// progressive lower-storey crush-down, multi-part GPU-bonded cars, plastically bending lamp posts,
// occluded blast shockwaves, 16k GPU 3D fluid dust/fireball/soot plumes, dynamic explosion lights,
// and deep-pile rubble compaction), HUD readout, and automated verification hook (window.__sandbox).

import * as THREE from 'three/webgpu';
import { computeWallOcclusion, OccludedBlastManager } from '../destruction/blast-wave.ts';
import {
  buildStreetCarsAndProps,
  StreetPropsManager,
  type StreetInteractionResult,
} from '../destruction/cars-props.ts';
import { compactBuriedRubble, compactionDirtyToWakeVolume } from '../destruction/compaction.ts';
import { canFracturePiece, fracturePiece } from '../destruction/fracture.ts';
import { HeroGlassSystem } from '../destruction/glass.ts';
import {
  buildHeroBuilding,
  HeroBuildingSim,
  type HeroDamageResult,
} from '../destruction/hero-building.ts';
import { RebarCageStore } from '../destruction/rebar.ts';
import { ThermalBeamController, type ThermalBeamResult } from '../destruction/thermal-beam.ts';
import { computeDownwardImpactLoads, GpuAvbdSolver } from '../physics/gpu/avbd-solver.ts';
import { GpuDebrisSim } from '../physics/gpu/debris-sim.ts';
import { GpuFluidSim } from '../physics/gpu/fluid-sim.ts';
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
  BOND_STRIDE_FLOATS,
  BodyFlag,
  BondFlag,
  DEFAULT_MAX_DEBRIS,
  DEFAULT_MAX_FLUID_PUFFS,
  DebrisKind,
  FluidPuffKind,
  GLASS_SECTOR_COUNT,
  SHAPE_OBB,
  type BodySpawn,
  type CompactionResult,
  type DebrisObstacleBox,
  type DynamicBodyPatch,
  type FluidEmitter,
  type FluidPuffSpawn,
  type HeroPieceMeta,
  type M3Stats,
  type M4Stats,
  type MicroDebrisSpawn,
  type PackedHullLibrary,
  type Quat,
  type RebarSegment,
  type SolverStats,
  type Vec3,
} from '../physics/types.ts';
import { type SandboxAdapterInfo, SandboxRenderer } from './render.ts';

const MAX_BODIES = 16_384;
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

export interface BeamSweepSummary {
  steps: number;
  fracturedPieces: number;
  exposedRebar: number;
  steelSevered: number;
  glassAffected: number;
  debrisEmitted: number;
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
  sweepHeroBeam(from: Vec3, to: Vec3, durationSec?: number): Promise<BeamSweepSummary>;
  getM3Stats(): M3Stats;
  detonateCar(index?: number): void;
  triggerCompaction(minSleepSec?: number): Promise<CompactionResult>;
  getM4Stats(): M4Stats;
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
        const bound = Math.hypot(hx, hy, hz);
        const s = bound > 0.45 ? 0.45 / bound : 1.0;
        halfExtents = [hx * s, hy * s, hz * s];
        const vol = 8 * halfExtents[0] * halfExtents[1] * halfExtents[2];
        mass = Math.max(0.08, vol * CONCRETE_DENSITY);
      } else {
        const tmpl = hulls.templates[Math.floor(rng() * hullCount)];
        shapeId = tmpl.id;
        const scale = 0.30 + rng() * 0.14;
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

/** Build up to 64 standing building ledge/floor obstacle boxes (4 quadrants per storey = max 60). */
function buildStandingObstacles(sim: HeroBuildingSim): DebrisObstacleBox[] {
  const { pieces, storeys, center } = sim.data;
  const [cx, cy] = center;
  const boxes: DebrisObstacleBox[] = [];

  for (let s = 0; s < storeys; s++) {
    // 4 floor quadrants per storey so blast holes let debris drop cleanly through while ledges catch chips.
    const qMinX = [Infinity, Infinity, Infinity, Infinity];
    const qMinY = [Infinity, Infinity, Infinity, Infinity];
    const qMinZ = [Infinity, Infinity, Infinity, Infinity];
    const qMaxX = [-Infinity, -Infinity, -Infinity, -Infinity];
    const qMaxY = [-Infinity, -Infinity, -Infinity, -Infinity];
    const qMaxZ = [-Infinity, -Infinity, -Infinity, -Infinity];

    for (let i = 0; i < pieces.length; i++) {
      if (sim.standing[i] !== 1) continue;
      const p = pieces[i];
      if (p.storey !== s || p.kind !== 'slab') continue;
      const qx = p.pos[0] >= cx ? 1 : 0;
      const qy = p.pos[1] >= cy ? 2 : 0;
      const q = qx | qy;
      qMinX[q] = Math.min(qMinX[q], p.pos[0] - p.halfExtents[0]);
      qMinY[q] = Math.min(qMinY[q], p.pos[1] - p.halfExtents[1]);
      qMinZ[q] = Math.min(qMinZ[q], p.pos[2] - p.halfExtents[2]);
      qMaxX[q] = Math.max(qMaxX[q], p.pos[0] + p.halfExtents[0]);
      qMaxY[q] = Math.max(qMaxY[q], p.pos[1] + p.halfExtents[1]);
      qMaxZ[q] = Math.max(qMaxZ[q], p.pos[2] + p.halfExtents[2]);
    }

    for (let q = 0; q < 4 && boxes.length < 64; q++) {
      if (Number.isFinite(qMinX[q])) {
        boxes.push({
          minX: qMinX[q],
          minY: qMinY[q],
          minZ: qMinZ[q],
          maxX: qMaxX[q],
          maxY: qMaxY[q],
          maxZ: qMaxZ[q],
        });
      }
    }
  }

  return boxes;
}

/**
 * Build up to 96 solid standing building wall & core AABB boxes (per storey: central core +
 * 4 perimeter facade walls) for 3D GPU fluid obstacle wrapping and analytical blast occlusion.
 */
function buildBuildingOccluderBoxes(sim: HeroBuildingSim): DebrisObstacleBox[] {
  const { pieces, storeys, center } = sim.data;
  const [cx, cy] = center;
  const boxes: DebrisObstacleBox[] = [];

  for (let s = 0; s < storeys && boxes.length < 96; s++) {
    // 0: core, 1: -Y front wall, 2: +Y back wall, 3: -X left wall, 4: +X right wall
    const minX = [Infinity, Infinity, Infinity, Infinity, Infinity];
    const minY = [Infinity, Infinity, Infinity, Infinity, Infinity];
    const minZ = [Infinity, Infinity, Infinity, Infinity, Infinity];
    const maxX = [-Infinity, -Infinity, -Infinity, -Infinity, -Infinity];
    const maxY = [-Infinity, -Infinity, -Infinity, -Infinity, -Infinity];
    const maxZ = [-Infinity, -Infinity, -Infinity, -Infinity, -Infinity];

    const expand = (slot: number, p: HeroPieceMeta) => {
      minX[slot] = Math.min(minX[slot], p.pos[0] - p.halfExtents[0]);
      minY[slot] = Math.min(minY[slot], p.pos[1] - p.halfExtents[1]);
      minZ[slot] = Math.min(minZ[slot], p.pos[2] - p.halfExtents[2]);
      maxX[slot] = Math.max(maxX[slot], p.pos[0] + p.halfExtents[0]);
      maxY[slot] = Math.max(maxY[slot], p.pos[1] + p.halfExtents[1]);
      maxZ[slot] = Math.max(maxZ[slot], p.pos[2] + p.halfExtents[2]);
    };

    for (let i = 0; i < pieces.length; i++) {
      if (sim.standing[i] !== 1) continue;
      const p = pieces[i];
      if (p.storey !== s) continue;
      if (p.kind === 'core-wall' || p.kind === 'core-stair') {
        expand(0, p);
      } else if (p.kind === 'facade') {
        const dx = p.pos[0] - cx;
        const dy = p.pos[1] - cy;
        if (Math.abs(dy) >= Math.abs(dx)) {
          expand(dy < 0 ? 1 : 2, p);
        } else {
          expand(dx < 0 ? 3 : 4, p);
        }
      }
    }

    for (let slot = 0; slot < 5 && boxes.length < 96; slot++) {
      if (Number.isFinite(minX[slot]) && maxX[slot] > minX[slot] && maxY[slot] > minY[slot] && maxZ[slot] > minZ[slot]) {
        boxes.push({
          minX: minX[slot],
          minY: minY[slot],
          minZ: minZ[slot],
          maxX: maxX[slot],
          maxY: maxY[slot],
          maxZ: maxZ[slot],
        });
      }
    }
  }

  return boxes;
}

/** Generate dramatic billowing pyroclastic concrete dust + blast fireball puffs for Hero Building blasts. */
function buildBlastPyroclasticPuffs(
  center: Vec3,
  radius: number,
  strength: number,
  seed: number,
  count: number,
): { emitters: FluidEmitter[]; puffs: FluidPuffSpawn[] } {
  const rng = createRng(seed);
  const emitters: FluidEmitter[] = [
    {
      pos: [center[0], center[1], Math.max(0.6, center[2])],
      radius: Math.max(2.5, radius * 0.72),
      vel: [0, 0, 5.5],
      radialSpeed: Math.min(28, strength * 0.9),
      dust: 1.0,
      fire: 0.9,
      soot: 0.65,
    },
    {
      pos: [center[0], center[1], Math.max(0.4, center[2] - 1.2)],
      radius: Math.max(3.5, radius * 0.95),
      vel: [0, 0, 1.4],
      radialSpeed: Math.min(32, strength * 1.05),
      dust: 1.0,
      fire: 0.2,
      soot: 0.35,
    },
  ];

  const puffs: FluidPuffSpawn[] = [];
  const fireCount = Math.max(12, Math.floor(count * 0.16));
  const sootCount = Math.max(14, Math.floor(count * 0.14));
  const dustCount = Math.max(24, count - fireCount - sootCount);

  for (let i = 0; i < fireCount; i++) {
    const ang = rng() * Math.PI * 2;
    const elev = (rng() - 0.15) * Math.PI * 0.55;
    const rr = radius * (0.06 + rng() * 0.32);
    const spd = 4.5 + rng() * 8.5;
    puffs.push({
      pos: [
        center[0] + Math.cos(ang) * rr,
        center[1] + Math.sin(ang) * rr,
        Math.max(0.5, center[2] + (rng() - 0.3) * radius * 0.35),
      ],
      vel: [
        Math.cos(ang) * Math.cos(elev) * spd,
        Math.sin(ang) * Math.cos(elev) * spd,
        3.5 + Math.sin(elev) * spd + rng() * 4.5,
      ],
      radius: 1.0 + rng() * 1.1,
      growRate: 1.3 + rng() * 1.1,
      life: 1.2 + rng() * 0.9,
      density: 0.85 + rng() * 0.15,
      temp: 0.85 + rng() * 0.15,
      kind: FluidPuffKind.Fire,
      color: [1.0, 0.46, 0.10],
    });
  }

  for (let i = 0; i < sootCount; i++) {
    const ang = rng() * Math.PI * 2;
    const rr = radius * (0.14 + rng() * 0.42);
    const spd = 3.5 + rng() * 6.5;
    puffs.push({
      pos: [
        center[0] + Math.cos(ang) * rr,
        center[1] + Math.sin(ang) * rr,
        Math.max(0.7, center[2] + (rng() - 0.2) * radius * 0.45),
      ],
      vel: [Math.cos(ang) * spd, Math.sin(ang) * spd, 3.2 + rng() * 5.0],
      radius: 1.2 + rng() * 1.2,
      growRate: 0.95 + rng() * 0.85,
      life: 2.8 + rng() * 1.8,
      density: 0.68 + rng() * 0.20,
      temp: 0.12 + rng() * 0.22,
      kind: FluidPuffKind.Soot,
      color: [0.06, 0.06, 0.07],
    });
  }

  for (let i = 0; i < dustCount; i++) {
    const ang = rng() * Math.PI * 2;
    const elev = (rng() - 0.35) * Math.PI * 0.42;
    const rr = radius * (0.15 + rng() * 0.68);
    const spd = 6.0 + rng() * 11.0;
    const tone = 0.54 + rng() * 0.16;
    puffs.push({
      pos: [
        center[0] + Math.cos(ang) * rr,
        center[1] + Math.sin(ang) * rr,
        Math.max(0.45, center[2] + (rng() - 0.45) * radius * 0.55),
      ],
      vel: [
        Math.cos(ang) * Math.cos(elev) * spd,
        Math.sin(ang) * Math.cos(elev) * spd,
        Math.sin(elev) * spd * 0.65 + rng() * 2.4,
      ],
      radius: 1.15 + rng() * 1.35,
      growRate: 0.9 + rng() * 0.9,
      life: 3.4 + rng() * 2.1,
      density: 0.54 + rng() * 0.24,
      temp: 0.0,
      kind: FluidPuffKind.Dust,
      color: [tone * 1.05, tone, tone * 0.91],
    });
  }

  return { emitters, puffs };
}

/** Generate outward street-rolling pyroclastic concrete dust surge when a lower storey crushes. */
function buildCrushSurgeFluid(
  storeyZ: number,
  buildingHalfExtent: number,
  seed: number,
  puffCount = 130,
): { emitters: FluidEmitter[]; puffs: FluidPuffSpawn[] } {
  const rng = createRng(seed);
  const zEmit = Math.max(0.75, storeyZ);
  const edge = buildingHalfExtent + 0.6;
  const emitters: FluidEmitter[] = [
    { pos: [0, -edge, zEmit], radius: 4.2, vel: [0, -14.5, 1.2], radialSpeed: 12.0, dust: 1.0, fire: 0.0, soot: 0.12 },
    { pos: [0, edge, zEmit], radius: 4.2, vel: [0, 14.5, 1.2], radialSpeed: 12.0, dust: 1.0, fire: 0.0, soot: 0.12 },
    { pos: [-edge, 0, zEmit], radius: 4.2, vel: [-14.5, 0, 1.2], radialSpeed: 12.0, dust: 1.0, fire: 0.0, soot: 0.12 },
    { pos: [edge, 0, zEmit], radius: 4.2, vel: [14.5, 0, 1.2], radialSpeed: 12.0, dust: 1.0, fire: 0.0, soot: 0.12 },
  ];

  const puffs: FluidPuffSpawn[] = [];
  for (let i = 0; i < puffCount; i++) {
    // Distribute around all 4 perimeter faces so pyroclastic clouds shoot out down every street
    const face = i & 3;
    const along = (rng() * 2 - 1) * buildingHalfExtent * 1.05;
    let px = 0;
    let py = 0;
    let vx = 0;
    let vy = 0;
    const outSpd = 7.5 + rng() * 11.5;
    const tanSpd = (rng() - 0.5) * 5.0;
    if (face === 0) {
      px = along;
      py = -edge - rng() * 1.5;
      vx = tanSpd;
      vy = -outSpd;
    } else if (face === 1) {
      px = along;
      py = edge + rng() * 1.5;
      vx = tanSpd;
      vy = outSpd;
    } else if (face === 2) {
      px = -edge - rng() * 1.5;
      py = along;
      vx = -outSpd;
      vy = tanSpd;
    } else {
      px = edge + rng() * 1.5;
      py = along;
      vx = outSpd;
      vy = tanSpd;
    }
    const tone = 0.55 + rng() * 0.17;
    puffs.push({
      pos: [px, py, Math.max(0.55, zEmit + (rng() - 0.4) * 2.8)],
      vel: [vx, vy, -0.4 + rng() * 3.2],
      radius: 1.2 + rng() * 1.3,
      growRate: 0.85 + rng() * 0.85,
      life: 3.4 + rng() * 2.0,
      density: 0.52 + rng() * 0.24,
      temp: 0.0,
      kind: FluidPuffKind.Dust,
      color: [tone * 1.05, tone, tone * 0.90],
    });
  }

  return { emitters, puffs };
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

interface ActiveBeamSweep {
  from: Vec3;
  to: Vec3;
  durationSec: number;
  elapsed: number;
  vantageCenter: Vec3;
  eyeOrigins: [Vec3, Vec3];
  steps: number;
  fracturedPieces: number;
  startExposedRebar: number;
  steelSevered: number;
  startGlassAffected: number;
  debrisEmitted: number;
  resolve: (summary: BeamSweepSummary) => void;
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
const hudM3 = document.getElementById('h-m3') as HTMLElement | null;
const hudM4 = document.getElementById('h-m4') as HTMLElement | null;
const hudNan = document.getElementById('h-nan') as HTMLElement;
const hudTint = document.getElementById('h-tint') as HTMLElement;
const hudStatus = document.getElementById('h-status') as HTMLElement;
const hudAdapter = document.getElementById('h-adapter') as HTMLElement;
const btnTint = document.getElementById('btn-tint') as HTMLButtonElement;
const btnState = document.getElementById('btn-state') as HTMLButtonElement | null;
const btnHero = document.getElementById('btn-hero') as HTMLButtonElement | null;
const btnBeam = document.getElementById('btn-beam') as HTMLButtonElement | null;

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
  const sandboxRenderer = new SandboxRenderer(canvas, MAX_BODIES, DEFAULT_MAX_DEBRIS, DEFAULT_MAX_FLUID_PUFFS);
  const camCtrl = new OrbitCameraController(canvas);

  const handleResize = () => {
    const w = Math.max(1, window.innerWidth);
    const h = Math.max(1, window.innerHeight);
    sandboxRenderer.resize(w, h);
    camCtrl.resize(w, h);
  };
  window.addEventListener('resize', handleResize);

  let solver!: GpuAvbdSolver;
  let debrisSim!: GpuDebrisSim;
  let fluidSim!: GpuFluidSim;
  let heroSim: HeroBuildingSim | null = null;
  let heroGlass: HeroGlassSystem | null = null;
  let rebarStore: RebarCageStore | null = null;
  let thermalBeam: ThermalBeamController | null = null;
  let streetProps: StreetPropsManager | null = null;
  const blastManager = new OccludedBlastManager();
  let cachedOccluders: DebrisObstacleBox[] = [];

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

  // Milestone 3 live state & counters
  let m3FracturedPieces = 0;
  let m3SpawnedVoronoiChunks = 0;
  let m3HeatedSteelSevered = 0;
  const crushedStoreySet = new Set<number>();
  let blastSeedSeq = 1;
  const clingingBeamChunks: Array<{
    bodyId: number;
    storey: number;
    mass: number;
    halfExtents: Vec3;
    shapeId: number;
    flags: number;
  }> = [];

  // Progressive lower-storey crush-down & M4 rubble-on-car async readback scheduler
  let heroDynamicActive = false;
  let streetPropsActive = false;
  let impactCheckCounter = 0;
  let impactCooldownFrames = 0;
  let impactReadInFlight = false;
  let impactIdleChecks = 0;

  // Milestone 4 telemetry & compaction state
  let m4CompactedChunks = 0;
  let m4MoundMaxZ = 0;
  let compactionInFlight = false;
  let autoCompactionCounter = 0;
  let fluidRngSeq = 1;
  // Track active car-blast wave origins so onShockRing only hits building glass for car blasts
  // (building blasts already call heroGlass.applyBlastShock directly and must not double-hit glass!).
  const activeCarWaves: { center: Vec3; ttl: number }[] = [];

  // Interactive thermal beam & scripted sweep state
  let beamKeyHeld = false;
  let mouseClientX = window.innerWidth * 0.5;
  let mouseClientY = window.innerHeight * 0.5;
  let activeSweep: ActiveBeamSweep | null = null;

  canvas.addEventListener('pointermove', (e) => {
    mouseClientX = e.clientX;
    mouseClientY = e.clientY;
  });
  window.addEventListener('blur', () => {
    beamKeyHeld = false;
  });

  const raycaster = new THREE.Raycaster();
  const pointerNdc = new THREE.Vector2();

  const clearAutoBlastTimer = () => {
    if (autoBlastTimer !== null) {
      window.clearTimeout(autoBlastTimer);
      autoBlastTimer = null;
    }
  };

  const cancelActiveSweep = () => {
    if (!activeSweep) return;
    const sw = activeSweep;
    activeSweep = null;
    btnBeam?.classList.remove('active');
    const gCounts = heroGlass ? heroGlass.getCounts() : { total: 0, intact: 0, cracked: 0, partial: 0, broken: 0 };
    sw.resolve({
      steps: sw.steps,
      fracturedPieces: sw.fracturedPieces,
      exposedRebar: Math.max(0, (rebarStore?.exposedCount ?? 0) - sw.startExposedRebar),
      steelSevered: sw.steelSevered,
      glassAffected: Math.max(0, gCounts.total - gCounts.intact - sw.startGlassAffected),
      debrisEmitted: sw.debrisEmitted,
    });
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

  const getM3Stats = (): M3Stats => {
    const gCounts = heroGlass
      ? heroGlass.getCounts()
      : { total: 0, intact: 0, cracked: 0, partial: 0, broken: 0 };
    const dStats = debrisSim
      ? debrisSim.getStats()
      : { capacity: DEFAULT_MAX_DEBRIS, emittedTotal: 0, activeEstimate: 0, gpuDebrisMs: 0 };
    return {
      fracturedPieces: m3FracturedPieces,
      spawnedVoronoiChunks: m3SpawnedVoronoiChunks,
      exposedRebarCount: rebarStore?.exposedCount ?? 0,
      glassTotal: gCounts.total,
      glassIntact: gCounts.intact,
      glassCracked: gCounts.cracked,
      glassPartial: gCounts.partial,
      glassBroken: gCounts.broken,
      debrisActive: dStats.activeEstimate,
      heatedSteelSevered: m3HeatedSteelSevered,
      crushedLowerStoreys: crushedStoreySet.size,
      thermalScarsActive: thermalBeam?.scars.length ?? 0,
    };
  };

  const getM4Stats = (): M4Stats => {
    const sp = streetProps
      ? streetProps.getStats()
      : {
          carsTotal: 0,
          carsExploded: 0,
          carsCrushed: 0,
          carsChainExploded: 0,
          carPartsDetached: 0,
          lampPostsTotal: 0,
          lampPostsBent: 0,
        };
    const fl = fluidSim
      ? fluidSim.getStats()
      : {
          gridVoxels: 0,
          maxPuffs: DEFAULT_MAX_FLUID_PUFFS,
          activePuffsEstimate: 0,
          emittedTotal: 0,
          gpuFluidMs: 0,
        };
    return {
      carsTotal: sp.carsTotal,
      carsExploded: sp.carsExploded,
      carsCrushed: sp.carsCrushed,
      carsChainExploded: sp.carsChainExploded,
      carPartsDetached: sp.carPartsDetached,
      lampPostsTotal: sp.lampPostsTotal,
      lampPostsBent: sp.lampPostsBent,
      fluidActivePuffs: fl.activePuffsEstimate,
      fluidGpuMs: Number(fl.gpuFluidMs.toFixed(3)),
      compactedChunks: m4CompactedChunks,
      moundMaxZ: Number(m4MoundMaxZ.toFixed(3)),
      activeExplosionLights: blastManager.getActiveLights().length,
      occludedBlastsCount: blastManager.occludedBlastsCount,
    };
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
    if (hudM3) {
      const m3 = getM3Stats();
      hudM3.textContent = `${m3.fracturedPieces} / ${m3.exposedRebarCount} / ${m3.glassIntact}:${m3.glassCracked}:${m3.glassPartial}:${m3.glassBroken} / ${m3.debrisActive.toLocaleString()}`;
    }
    if (hudM4) {
      const m4 = getM4Stats();
      hudM4.textContent = `${m4.carsExploded}/${m4.carsTotal} · ${m4.fluidActivePuffs.toLocaleString()} (${m4.fluidGpuMs.toFixed(1)}ms) · ${m4.compactedChunks}`;
    }
    hudNan.textContent = String(cachedStats.nanCount);
    hudNan.className = cachedStats.nanCount === 0 ? 'val ok' : 'val bad';
    hudStatus.textContent = statusText;
  };

  const emitDebris = (spawns: MicroDebrisSpawn[]) => {
    if (!debrisSim || spawns.length === 0) return;
    debrisSim.emit(spawns);
    const stats = debrisSim.getStats();
    sandboxRenderer.setDebrisCount(Math.min(stats.emittedTotal, debrisSim.maxDebris));
  };

  const emitFluid = (emitters: FluidEmitter[], puffs: FluidPuffSpawn[]) => {
    if (!fluidSim) return;
    if (emitters.length > 0) {
      fluidSim.injectEmitters(emitters);
    }
    if (puffs.length > 0) {
      fluidSim.emitPuffs(puffs);
      const stats = fluidSim.getStats();
      sandboxRenderer.setFluidPuffCount(Math.min(stats.emittedTotal, fluidSim.maxPuffs));
    }
  };

  const refreshOccluders = () => {
    if (!heroSim) {
      cachedOccluders = [];
      fluidSim?.setObstacleBoxes([]);
      return;
    }
    cachedOccluders = buildBuildingOccluderBoxes(heroSim);
    debrisSim.setObstacles(buildStandingObstacles(heroSim));
    fluidSim.setObstacleBoxes(cachedOccluders);
  };

  const applyStreetInteraction = (res: StreetInteractionResult) => {
    if (res.brokenBondIds.length > 0) {
      solver.breakBonds(res.brokenBondIds);
    }
    if (res.dynamicPatches.length > 0) {
      solver.setBodiesDynamic(res.dynamicPatches);
      streetPropsActive = true;
    }
    if (res.crushPatches.length > 0) {
      solver.scaleBodyHalfExtents(
        res.crushPatches.map((cp) => ({ index: cp.bodyId, halfExtents: cp.newHalfExtents })),
      );
      streetPropsActive = true;
    }
    if (res.carsIgnited.length > 0 || res.carsCrushed.length > 0 || res.propsBent.length > 0) {
      streetPropsActive = true;
    }
    if (res.debris.length > 0) {
      emitDebris(res.debris);
    }
    if (res.fluidEmitters.length > 0 || res.fluidPuffs.length > 0) {
      emitFluid(res.fluidEmitters, res.fluidPuffs);
    }
  };

  /** Apply an expanding occluded car-blast shockwave ring to 3-stage Hero Building glass panes. */
  const applyOccludedGlassRing = (
    center: Vec3,
    innerR: number,
    outerR: number,
    ringStrength: number,
    occlusionFn: (target: Vec3) => number,
  ) => {
    if (!heroGlass || ringStrength < 0.5 || innerR > 15.5) return;
    const cappedOuterR = Math.min(outerR, 15.5);
    const rng = createRng((++fluidRngSeq * 2654435761) >>> 0);
    const shards: MicroDebrisSpawn[] = [];
    let changed = false;

    for (let i = 0; i < heroGlass.panes.length; i++) {
      const pane = heroGlass.panes[i];
      if (pane.stage === 'broken') continue;

      const dx = pane.pos[0] - center[0];
      const dy = pane.pos[1] - center[1];
      const dz = pane.pos[2] - center[2];
      const dist = Math.hypot(dx, dy, dz);
      if (dist < innerR || dist > cappedOuterR) continue;

      const atten = occlusionFn(pane.pos);
      const eff = ringStrength * atten;
      if (eff < 0.75) continue;

      const invD = dist > 1e-4 ? 1 / dist : 0;
      const outX = invD > 0 ? dx * invD * 0.65 + pane.normal[0] * 0.35 : pane.normal[0];
      const outY = invD > 0 ? dy * invD * 0.65 + pane.normal[1] * 0.35 : pane.normal[1];
      const outZ = invD > 0 ? dz * invD * 0.65 + 0.15 : 0.2;

      if (eff >= 6.8) {
        // Full shatter (close unoccluded car blast)
        pane.stress = 1.0;
        pane.sectorMask = 0;
        pane.stage = 'broken';
        changed = true;
        const count = 8 + Math.floor(rng() * 6);
        for (let k = 0; k < count; k++) {
          const spd = 4.5 + rng() * 7.5;
          shards.push({
            pos: [
              pane.pos[0] + pane.right[0] * (rng() * 2 - 1) * pane.halfWidth * 0.8 + pane.normal[0] * 0.06,
              pane.pos[1] + pane.right[1] * (rng() * 2 - 1) * pane.halfWidth * 0.8 + pane.normal[1] * 0.06,
              pane.pos[2] + (rng() * 2 - 1) * pane.halfHeight * 0.8,
            ],
            vel: [
              (outX + (rng() - 0.5) * 0.5) * spd,
              (outY + (rng() - 0.5) * 0.5) * spd,
              (outZ + (rng() - 0.3) * 0.5) * spd,
            ],
            size: 0.055 + rng() * 0.09,
            kind: DebrisKind.GlassShard,
            color: [0.76, 0.90, 0.96],
            life: 14 + rng() * 8,
            heat: 0,
            angSpeed: 7 + rng() * 12,
          });
        }
      } else if (eff >= 2.2) {
        // Partial radial splintering (punch 4-6 sectors, leave jagged frame teeth)
        if (pane.stage !== 'partial') {
          pane.impactU = (rng() - 0.5) * 0.6;
          pane.impactV = (rng() - 0.5) * 0.6;
        }
        const startSec = Math.floor(rng() * GLASS_SECTOR_COUNT);
        const punch = 4 + Math.floor(rng() * 3);
        let nextMask = pane.sectorMask;
        let punched = 0;
        for (let k = 0; k < GLASS_SECTOR_COUNT && punched < punch; k++) {
          const bit = 1 << ((startSec + k) % GLASS_SECTOR_COUNT);
          if ((nextMask & bit) !== 0) {
            nextMask &= ~bit;
            punched++;
          }
        }
        let rem = 0;
        for (let m = nextMask; m !== 0; m &= m - 1) rem++;
        if (rem <= 1) {
          pane.sectorMask = 0;
          pane.stage = 'broken';
          pane.stress = 1.0;
        } else {
          pane.sectorMask = nextMask;
          pane.stage = 'partial';
          pane.stress = Math.max(pane.stress, 0.85);
        }
        changed = true;
        for (let k = 0; k < Math.max(3, punched); k++) {
          const spd = 3.0 + rng() * 5.0;
          shards.push({
            pos: [
              pane.pos[0] + pane.normal[0] * 0.06,
              pane.pos[1] + pane.normal[1] * 0.06,
              pane.pos[2] + (rng() - 0.5) * pane.halfHeight,
            ],
            vel: [
              (outX + (rng() - 0.5) * 0.5) * spd,
              (outY + (rng() - 0.5) * 0.5) * spd,
              (outZ + (rng() - 0.4) * 0.5) * spd,
            ],
            size: 0.05 + rng() * 0.08,
            kind: DebrisKind.GlassShard,
            color: [0.76, 0.90, 0.96],
            life: 12 + rng() * 8,
            heat: 0,
            angSpeed: 6 + rng() * 10,
          });
        }
      } else {
        // Spiderweb stress cracks
        if (pane.stage === 'intact') {
          pane.impactU = (rng() - 0.5) * 0.8;
          pane.impactV = (rng() - 0.5) * 0.8;
          pane.stage = 'cracked';
        }
        pane.stress = Math.min(1.0, pane.stress + 0.35 + Math.min(0.4, eff * 0.25));
        changed = true;
      }
    }

    if (changed) {
      heroGlass.version++;
    }
    if (shards.length > 0) {
      emitDebris(shards);
    }
  };

  const spawnVoronoiChunks = (chunks: BodySpawn[]): number => {
    if (chunks.length === 0) return 0;
    const room = Math.max(0, solver.maxBodies - solver.bodyCount);
    if (room === 0) return 0;
    const slice = chunks.length <= room ? chunks : chunks.slice(0, room);
    solver.addBodies(slice);
    sandboxRenderer.setBodyCount(solver.bodyCount);
    m3SpawnedVoronoiChunks += slice.length;
    return slice.length;
  };

  /** Ensure every Voronoi sub-chunk of a detached/blasted/crushed piece is dynamic (never floating static!). */
  const forceChunksDynamic = (
    chunks: BodySpawn[],
    piece: HeroPieceMeta,
    impactCenter: Vec3,
    mode: 'blast' | 'impact',
  ): BodySpawn[] => {
    const fallbackMass = Math.max(0.08, piece.dynamicMass / Math.max(1, chunks.length));
    return chunks.map((c) => {
      const wasStatic = c.mass <= 0 || ((c.flags ?? 0) & BodyFlag.Static) !== 0;
      const flags = ((c.flags ?? 0) & ~(BodyFlag.Static | BodyFlag.Sleeping)) >>> 0;
      if (!wasStatic) {
        return { ...c, flags };
      }
      const dx = c.pos[0] - impactCenter[0];
      const dy = c.pos[1] - impactCenter[1];
      const dz = c.pos[2] - impactCenter[2];
      const dLen = Math.hypot(dx, dy, dz) || 1;
      const vel: Vec3 =
        mode === 'blast'
          ? [(dx / dLen) * 5.2, (dy / dLen) * 5.2, (dz / dLen) * 3.0 + 1.2]
          : [(dx / dLen) * 2.2, (dy / dLen) * 2.2, -2.4];
      return {
        ...c,
        mass: fallbackMass,
        vel: c.vel && Math.hypot(c.vel[0], c.vel[1], c.vel[2]) > 0.1 ? c.vel : vel,
        flags,
      };
    });
  };

  /** Convert any clinging static beam sub-chunks whose host storey has collapsed to dynamic bodies. */
  const releaseCollapsedBeamChunks = (): void => {
    if (!heroSim || clingingBeamChunks.length === 0) return;
    const standingByStorey = heroSim.getStandingByStorey();
    const patches: DynamicBodyPatch[] = [];
    for (let i = clingingBeamChunks.length - 1; i >= 0; i--) {
      const ch = clingingBeamChunks[i];
      if (ch.storey < 0 || ch.storey >= standingByStorey.length || standingByStorey[ch.storey] === 0) {
        patches.push({
          index: ch.bodyId,
          mass: ch.mass,
          halfExtents: ch.halfExtents,
          shapeId: ch.shapeId,
          vel: [0, 0, -1.6],
          angVel: [0.4, -0.3, 0.2],
          flags: (ch.flags & ~(BodyFlag.Static | BodyFlag.Sleeping)) >>> 0,
        });
        clingingBeamChunks.splice(i, 1);
      }
    }
    if (patches.length > 0) {
      solver.setBodiesDynamic(patches);
    }
  };

  let lastRebarSyncKey = -1;

  /** Sync only rebar segments anchored to still-standing storeys (or sheared top rim directly above them). */
  const syncVisibleRebar = (): void => {
    if (!rebarStore || !heroSim) return;
    const standingByStorey = heroSim.getStandingByStorey();
    let standingMask = 0;
    for (let s = 0; s < standingByStorey.length && s < 24; s++) {
      if (standingByStorey[s] === 1) standingMask |= 1 << s;
    }
    const syncKey = rebarStore.version * 65536 + (standingMask & 0xffff);
    if (syncKey === lastRebarSyncKey) return;
    lastRebarSyncKey = syncKey;

    const allExposed = rebarStore.getExposedSegments();
    if (allExposed.length === 0 || standingMask === 0) {
      sandboxRenderer.syncRebar([], syncKey);
      return;
    }
    const { pieces } = heroSim.data;
    const visible: RebarSegment[] = [];
    for (let i = 0; i < allExposed.length; i++) {
      const seg = allExposed[i];
      const host = pieces[seg.hostBodyId];
      if (!host) continue;
      const st = host.storey;
      const onStanding = st >= 0 && st < standingByStorey.length && standingByStorey[st] === 1;
      const onShearedRim = st > 0 && st - 1 < standingByStorey.length && standingByStorey[st - 1] === 1;
      if (onStanding || onShearedRim) {
        visible.push(seg);
      }
    }
    sandboxRenderer.syncRebar(visible, syncKey);
  };

  const applyThermalBeamResult = (res: ThermalBeamResult): void => {
    if (!heroSim || !heroGlass || !rebarStore) return;

    if (res.heatUpdates.length > 0) {
      solver.setBodyHeat(res.heatUpdates);
    }

    if (res.fractured.length > 0) {
      const toPark: number[] = [];
      for (const f of res.fractured) {
        toPark.push(f.originalBodyId);
        m3FracturedPieces++;
        const hostPiece = heroSim.data.pieces[f.originalBodyId];
        const fallbackMass = Math.max(
          0.08,
          (hostPiece?.dynamicMass ?? 1.0) / Math.max(1, f.chunks.length),
        );
        const startId = solver.bodyCount;
        const added = spawnVoronoiChunks(f.chunks);
        for (let k = 0; k < added; k++) {
          const ch = f.chunks[k];
          if (ch.mass <= 0 || ((ch.flags ?? 0) & BodyFlag.Static) !== 0) {
            clingingBeamChunks.push({
              bodyId: startId + k,
              storey: hostPiece?.storey ?? 0,
              mass: fallbackMass,
              halfExtents: ch.halfExtents,
              shapeId: ch.shapeId ?? SHAPE_OBB,
              flags: ch.flags ?? BodyFlag.Concrete,
            });
          }
        }
      }
      if (toPark.length > 0) {
        solver.parkBodies(toPark);
      }
      heroDynamicActive = true;
      impactIdleChecks = 0;
    }

    if (res.damage) {
      if (res.damage.brokenBondIds.length > 0) {
        solver.breakBonds(res.damage.brokenBondIds);
      }
      if (res.damage.dynamicPatches.length > 0) {
        solver.setBodiesDynamic(res.damage.dynamicPatches);
        heroDynamicActive = true;
        impactIdleChecks = 0;
      }
      solver.wakeBox(res.damage.wakeVolume);
      releaseCollapsedBeamChunks();

      const stressed = heroSim.getStressedStoreys(0.52);
      if (stressed.size > 0) {
        const distDebris = heroGlass.applyFrameDistortion(stressed, 0.55);
        if (distDebris.length > 0) {
          for (const d of distDebris) res.debris.push(d);
        }
      }
      refreshOccluders();
      if (res.damage.stressSolveMs > 0) {
        lastStressText = `${res.damage.stressSolveMs.toFixed(1)} ms (${res.damage.failedElementsCount} fail / ${res.damage.detachedCount} det)`;
      }
    }

    if (res.steelSevered) {
      m3HeatedSteelSevered++;
      heroDynamicActive = true;
      impactIdleChecks = 0;
    }

    if (res.debris.length > 0) {
      emitDebris(res.debris);
    }
  };

  const spawnPile = (count: number) => {
    clearAutoBlastTimer();
    cancelActiveSweep();
    heroSim = null;
    heroGlass = null;
    rebarStore = null;
    thermalBeam = null;
    streetProps = null;
    cachedOccluders = [];
    activeCarWaves.length = 0;
    blastManager.reset();
    heroDynamicActive = false;
    streetPropsActive = false;
    impactIdleChecks = 0;
    m3FracturedPieces = 0;
    m3SpawnedVoronoiChunks = 0;
    m3HeatedSteelSevered = 0;
    m4CompactedChunks = 0;
    m4MoundMaxZ = 0;
    autoCompactionCounter = 0;
    crushedStoreySet.clear();
    clingingBeamChunks.length = 0;
    impactCooldownFrames = 0;

    currentMode = 'pile';
    currentSceneCount = count;
    lastStressText = '--';
    btnHero?.classList.remove('active');
    btnBeam?.classList.remove('active');

    heightfield.reset();
    solver.uploadHeightfield(heightfield);
    sandboxRenderer.syncHeightfield(heightfield);

    debrisSim.reset();
    sandboxRenderer.setDebrisCount(0);
    fluidSim.reset();
    sandboxRenderer.setFluidPuffCount(0);
    sandboxRenderer.syncExplosionLights([]);
    sandboxRenderer.clearGlass();
    sandboxRenderer.clearRebar();
    lastRebarSyncKey = -1;
    sandboxRenderer.syncThermalScars([]);
    sandboxRenderer.updateThermalBeam(false, null, null, 0);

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
    cancelActiveSweep();
    currentMode = 'hero';
    btnHero?.classList.add('active');
    btnBeam?.classList.remove('active');

    heightfield.reset();
    solver.uploadHeightfield(heightfield);
    sandboxRenderer.syncHeightfield(heightfield);

    const data = buildHeroBuilding();
    heroSim = new HeroBuildingSim(data);
    rebarStore = new RebarCageStore(data.pieces, 3031);
    heroGlass = new HeroGlassSystem(data, 2026);
    thermalBeam = new ThermalBeamController(data.bodies.length, 7771);

    // Milestone 4: 10 multi-part GPU-bonded cars + 8 plastically bending lamp posts around the perimeter pad.
    const streetBuild = buildStreetCarsAndProps({
      startBodyId: data.bodies.length,
      startBondId: data.bonds.length,
      buildingHalfExtent: Math.max(data.footprint[0], data.footprint[1]) * 0.5,
    });
    streetProps = new StreetPropsManager(streetBuild, 8804);
    activeCarWaves.length = 0;
    blastManager.reset();

    m3FracturedPieces = 0;
    m3SpawnedVoronoiChunks = 0;
    m3HeatedSteelSevered = 0;
    m4CompactedChunks = 0;
    m4MoundMaxZ = 0;
    autoCompactionCounter = 0;
    crushedStoreySet.clear();
    clingingBeamChunks.length = 0;
    impactCooldownFrames = 0;
    heroDynamicActive = false;
    streetPropsActive = false;
    impactCheckCounter = 0;
    impactIdleChecks = 0;

    const combinedBodies = [...data.bodies, ...streetBuild.bodies];
    const combinedBonds = [...data.bonds, ...streetBuild.bonds];
    solver.reset(combinedBodies);
    solver.setBonds(combinedBonds);
    sandboxRenderer.setBodyCount(solver.bodyCount);

    debrisSim.reset();
    fluidSim.reset();
    refreshOccluders();
    sandboxRenderer.setDebrisCount(0);
    sandboxRenderer.setFluidPuffCount(0);
    sandboxRenderer.syncExplosionLights([]);
    sandboxRenderer.syncGlass(heroGlass.panes, heroGlass.version);
    lastRebarSyncKey = -1;
    syncVisibleRebar();
    sandboxRenderer.syncThermalScars([]);
    sandboxRenderer.updateThermalBeam(false, null, null, 0);

    camCtrl.setPose([62, -68, 40], [0, 0, 27]);
    sandboxRenderer.render(camCtrl.camera);

    const initSolveMs = heroSim.initialStress.solveMs;
    const maxInitialUtil = Number(heroSim.maxInitialUtil.toFixed(4));
    const standingStable = heroSim.standingStable;
    lastStressText = `${initSolveMs.toFixed(1)} ms (util ${(maxInitialUtil * 100).toFixed(0)}%)`;

    cachedStats = await solver.readStats();
    setStatus(
      `Hero ${data.storeys}F + ${streetBuild.cars.length} cars + ${streetBuild.props.length} lamps: ${combinedBodies.length.toLocaleString()} pcs · ${combinedBonds.length.toLocaleString()} bonds`,
    );
    updateHudDom();

    return {
      bodyCount: combinedBodies.length,
      bondCount: combinedBonds.length,
      storeys: data.storeys,
      totalMass: Number(data.totalMass.toFixed(2)),
      standingStable,
      maxInitialUtil,
    };
  };

  const blastHero = (x: number, y: number, z: number, radius: number, strength = 22): HeroBlastSummary => {
    if (!heroSim || !heroGlass || !rebarStore) {
      return {
        removedCount: 0,
        stressSolveMs: 0,
        failedElementsCount: 0,
        yieldingElementsCount: 0,
        detachedCount: 0,
        brokenBondsCount: 0,
      };
    }

    // Apply radial blast impulse to any already-dynamic debris first.
    solver.applyBlast({
      center: [x, y, z],
      radius,
      strength,
      upwardBias: 0.35,
    });

    const res: HeroDamageResult = heroSim.applyBlast([x, y, z], radius, strength);
    const allBrokenBonds = [...res.brokenBondIds];
    const allDebris: MicroDebrisSpawn[] = [];

    // Milestone 3: Voronoi sub-fracture directly blasted concrete/facade/core/partition pieces!
    // Leave detached upper-tower island pieces intact so their live GPU bonds tear realistically on impact.
    const blastFracRadius = radius * 1.15;
    const fracCandidates: { pid: number; dist2: number }[] = [];
    for (const patch of res.dynamicPatches) {
      const pid = patch.index;
      if (heroSim.fractured[pid] === 1) continue;
      const piece = heroSim.data.pieces[pid];
      if (!canFracturePiece(piece)) continue;
      const dx = piece.pos[0] - x;
      const dy = piece.pos[1] - y;
      const dz = piece.pos[2] - z;
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 <= blastFracRadius * blastFracRadius) {
        fracCandidates.push({ pid, dist2: d2 });
      }
    }
    fracCandidates.sort((a, b) => a.dist2 - b.dist2);

    const MAX_BLAST_FRACTURE_PIECES = 28;
    const parkedSet = new Set<number>();
    const parkedList: number[] = [];
    const voronoiChunks: BodySpawn[] = [];

    blastSeedSeq++;
    const chosenCount = Math.min(fracCandidates.length, MAX_BLAST_FRACTURE_PIECES);
    for (let k = 0; k < chosenCount; k++) {
      const pid = fracCandidates[k].pid;
      const piece = heroSim.data.pieces[pid];
      const fracRes = fracturePiece(piece, {
        impactCenter: [x, y, z],
        impactRadius: radius * 1.25,
        strength,
        hullCount: hulls.templates.length,
        seed: (blastSeedSeq * 7919 + pid * 131) >>> 0,
        rebar: rebarStore,
        mode: 'blast',
      });

      const extraBroken = heroSim.markPieceFractured(pid, false);
      for (const bid of extraBroken) allBrokenBonds.push(bid);

      parkedSet.add(pid);
      parkedList.push(pid);
      m3FracturedPieces++;
      const dynChunks = forceChunksDynamic(fracRes.chunks, piece, [x, y, z], 'blast');
      for (const c of dynChunks) voronoiChunks.push(c);
      for (const d of fracRes.debris) allDebris.push(d);
    }

    if (allBrokenBonds.length > 0) {
      solver.breakBonds(allBrokenBonds);
    }
    if (parkedList.length > 0) {
      solver.parkBodies(parkedList);
    }

    const remainingPatches =
      parkedSet.size > 0
        ? res.dynamicPatches.filter((p) => !parkedSet.has(p.index))
        : res.dynamicPatches;
    if (remainingPatches.length > 0) {
      solver.setBodiesDynamic(remainingPatches);
    }
    if (voronoiChunks.length > 0) {
      spawnVoronoiChunks(voronoiChunks);
    }
    solver.wakeBox(res.wakeVolume);
    releaseCollapsedBeamChunks();

    // 3-Stage Glass shock + host destruction + frame distortion
    const shockDebris = heroGlass.applyBlastShock([x, y, z], radius, strength);
    for (const d of shockDebris) allDebris.push(d);

    const releasedIds = res.dynamicPatches.map((p) => p.index);
    if (releasedIds.length > 0) {
      const hostDebris = heroGlass.applyHostDestroyed(releasedIds);
      for (const d of hostDebris) allDebris.push(d);
    }

    const stressedStoreys = heroSim.getStressedStoreys(0.50);
    if (stressedStoreys.size > 0) {
      const distortDebris = heroGlass.applyFrameDistortion(stressedStoreys, 0.72);
      for (const d of distortDebris) allDebris.push(d);
    }

    emitDebris(allDebris);
    refreshOccluders();

    // Milestone 4: Occluded expanding shockwave + pyroclastic dust/fireball plumes + cars & bending lamp posts!
    const blastCenter: Vec3 = [x, y, z];
    const waveRes = blastManager.triggerWave({
      center: blastCenter,
      radius,
      strength,
      occluders: cachedOccluders,
      kind: 'blast',
    });
    emitFluid(waveRes.fluidEmitters, waveRes.fluidPuffs);

    const pyro = buildBlastPyroclasticPuffs(
      blastCenter,
      radius,
      strength,
      (++fluidRngSeq * 3571 + Math.round(z * 19)) >>> 0,
      Math.min(180, Math.max(110, Math.round(radius * 12 + 45))),
    );
    emitFluid(pyro.emitters, pyro.puffs);

    if (streetProps) {
      const occFn = (target: Vec3) => computeWallOcclusion(blastCenter, target, cachedOccluders);
      const streetRes = streetProps.applyBlastToCarsAndProps(blastCenter, radius, strength, occFn);
      applyStreetInteraction(streetRes);
    }

    sandboxRenderer.syncGlass(heroGlass.panes, heroGlass.version);
    syncVisibleRebar();

    if (res.dynamicPatches.length > 0 || parkedList.length > 0) {
      heroDynamicActive = true;
      impactIdleChecks = 0;
    }

    const stressSolveMs = Number(res.stressSolveMs.toFixed(2));
    lastStressText = `${stressSolveMs.toFixed(1)} ms (${res.failedElementsCount} fail / ${res.detachedCount} det)`;
    setStatus(
      `Hero blast (${x.toFixed(1)}, ${y.toFixed(1)}, ${z.toFixed(1)}) r=${radius}m · ${res.removedCount} blast, ${parkedList.length} frac, ${res.detachedCount} det, ${allDebris.length} debris (${stressSolveMs.toFixed(1)} ms)`,
    );
    updateHudDom();

    return {
      removedCount: res.removedCount,
      stressSolveMs,
      failedElementsCount: res.failedElementsCount,
      yieldingElementsCount: res.yieldingElementsCount,
      detachedCount: res.detachedCount,
      brokenBondsCount: allBrokenBonds.length,
    };
  };

  /** Async progressive lower-storey crush-down + M4 rubble-on-car/lamp detection (~every 8 frames). */
  const scheduleImpactOverloadCheck = (): void => {
    if (!heroSim || !heroGlass || !rebarStore || impactReadInFlight) return;
    if (!heroDynamicActive && !streetPropsActive) return;

    if (impactCooldownFrames > 0) {
      impactCooldownFrames--;
    }
    impactCheckCounter++;
    if (impactCheckCounter < 8) return;
    impactCheckCounter = 0;

    const simRef = heroSim;
    const glassRef = heroGlass;
    const rebarRef = rebarStore;
    const streetRef = streetProps;
    const readCount = solver.bodyCount;
    if (readCount <= 0) return;

    const wantBonds = streetRef !== null && solver.bondCount > 0;

    impactReadInFlight = true;
    Promise.all([
      solver.readBodies(readCount),
      wantBonds ? solver.readBonds(solver.bondCount) : Promise.resolve(undefined),
    ])
      .then(([bodiesData, bondData]) => {
        if (heroSim !== simRef || heroGlass !== glassRef || rebarStore !== rebarRef) return;
        const nBodies = Math.floor(bodiesData.length / BODY_STRIDE_FLOATS);

        // Milestone 4: Detect falling rubble crushing cars, broken car panel bonds, and bent lamp posts.
        if (streetRef && streetProps === streetRef) {
          const streetRes = streetRef.detectCrushAndImpacts(bodiesData, nBodies, bondData);
          applyStreetInteraction(streetRes);
        }

        // Milestone 4: Emit rolling ground-impact concrete dust when heavy falling slabs slam the pad.
        if (heroDynamicActive) {
          const impactPuffs: FluidPuffSpawn[] = [];
          const impactEmitters: FluidEmitter[] = [];
          const rng = createRng((++fluidRngSeq * 4999) >>> 0);
          for (let i = 0; i < nBodies && impactPuffs.length < 18; i++) {
            const off = i * BODY_STRIDE_FLOATS;
            const invMass = bodiesData[off + B_INV_MASS];
            if (invMass <= 0 || invMass > 2.5) continue; // heavy pieces (>= 0.4 t)
            const vz = bodiesData[off + B_VEL_Z];
            if (vz > -4.8) continue;
            const pz = bodiesData[off + B_POS_Z];
            if (pz > 4.2 || pz < -1.0) continue;
            const px = bodiesData[off + B_POS_X];
            const py = bodiesData[off + B_POS_Y];
            const rad = Math.hypot(px, py);
            if (rad > 32) continue;

            if (impactEmitters.length < 2) {
              impactEmitters.push({
                pos: [px, py, Math.max(0.5, pz)],
                radius: 3.0,
                vel: [0, 0, 1.2],
                radialSpeed: Math.min(16, Math.abs(vz) * 1.15),
                dust: 0.9,
                fire: 0.0,
                soot: 0.05,
              });
            }
            for (let k = 0; k < 3 && impactPuffs.length < 18; k++) {
              const ang = rng() * Math.PI * 2;
              const spd = 4.5 + rng() * 7.5;
              const tone = 0.56 + rng() * 0.14;
              impactPuffs.push({
                pos: [px + (rng() - 0.5) * 1.6, py + (rng() - 0.5) * 1.6, Math.max(0.45, pz * 0.6)],
                vel: [Math.cos(ang) * spd, Math.sin(ang) * spd, 0.8 + rng() * 2.2],
                radius: 1.0 + rng() * 1.0,
                growRate: 0.75 + rng() * 0.7,
                life: 2.6 + rng() * 1.6,
                density: 0.48 + rng() * 0.22,
                temp: 0.0,
                kind: FluidPuffKind.Dust,
                color: [tone * 1.05, tone, tone * 0.91],
              });
            }
          }
          if (impactEmitters.length > 0 || impactPuffs.length > 0) {
            emitFluid(impactEmitters, impactPuffs);
          }
        }

        if (!heroDynamicActive || impactCooldownFrames > 0) return;

        const currentStanding = simRef.getStandingByStorey();
        let anyStanding = false;
        for (let s = 0; s < currentStanding.length; s++) {
          if (currentStanding[s] === 1) {
            anyStanding = true;
            break;
          }
        }
        if (!anyStanding) {
          heroDynamicActive = false;
          return;
        }

        const halfFootprint = Math.max(simRef.data.footprint[0], simRef.data.footprint[1]) * 0.5;
        const loads = computeDownwardImpactLoads(
          bodiesData,
          nBodies,
          simRef.data.storeys,
          simRef.data.storeyHeight,
          halfFootprint,
          currentStanding,
        );

        if (loads.length === 0) {
          impactIdleChecks++;
          if (impactIdleChecks >= 24) {
            heroDynamicActive = false;
          }
          return;
        }

        impactIdleChecks = 0;
        const { damage, crushedStoreys } = simRef.applyImpactOverload(loads);
        if (!damage) return;

        for (const s of crushedStoreys) {
          crushedStoreySet.add(s);
          // Milestone 4: Inject massive outward street-rolling pyroclastic dust surge at crushed storey Z!
          const storeyZ = s * simRef.data.storeyHeight + 1.4;
          const surge = buildCrushSurgeFluid(
            storeyZ,
            halfFootprint,
            (++fluidRngSeq * 8191 + s * 97) >>> 0,
            130,
          );
          emitFluid(surge.emitters, surge.puffs);
        }

        // Peak impact center for slab Voronoi chipping
        let peakLoad = loads[0];
        for (let i = 1; i < loads.length; i++) {
          if (loads[i].forceKN > peakLoad.forceKN) peakLoad = loads[i];
        }
        const impactZ = (peakLoad.storey + 1) * simRef.data.storeyHeight;
        const impactCenter: Vec3 = [peakLoad.x, peakLoad.y, impactZ];

        const allBrokenBonds = [...damage.brokenBondIds];
        const parkedSet = new Set<number>();
        const parkedList: number[] = [];
        const voronoiChunks: BodySpawn[] = [];
        const crushDebris: MicroDebrisSpawn[] = [];

        // Voronoi-fracture up to 10 concrete slabs/core-walls/facades from the crushed storeys
        const crushedSet = new Set<number>(crushedStoreys);
        const fracTargets: number[] = [];
        for (const patch of damage.dynamicPatches) {
          const pid = patch.index;
          if (simRef.fractured[pid] === 1) continue;
          const p = simRef.data.pieces[pid];
          if (!canFracturePiece(p)) continue;
          if (crushedSet.size === 0 || crushedSet.has(p.storey)) {
            if (p.kind === 'slab' || p.kind === 'core-wall' || p.kind === 'facade') {
              fracTargets.push(pid);
              if (fracTargets.length >= 10) break;
            }
          }
        }

        blastSeedSeq++;
        for (const pid of fracTargets) {
          const p = simRef.data.pieces[pid];
          const fracRes = fracturePiece(p, {
            impactCenter,
            impactDir: [0, 0, -1],
            impactRadius: 8.0,
            strength: 16,
            hullCount: hulls.templates.length,
            seed: (blastSeedSeq * 6151 + pid * 197) >>> 0,
            rebar: rebarRef,
            mode: 'impact',
          });
          const extraBroken = simRef.markPieceFractured(pid, false);
          for (const bid of extraBroken) allBrokenBonds.push(bid);
          parkedSet.add(pid);
          parkedList.push(pid);
          m3FracturedPieces++;
          const dynChunks = forceChunksDynamic(fracRes.chunks, p, impactCenter, 'impact');
          for (const c of dynChunks) voronoiChunks.push(c);
          for (const d of fracRes.debris) crushDebris.push(d);
        }

        if (allBrokenBonds.length > 0) {
          solver.breakBonds(allBrokenBonds);
        }
        if (parkedList.length > 0) {
          solver.parkBodies(parkedList);
        }
        const remainingPatches =
          parkedSet.size > 0
            ? damage.dynamicPatches.filter((p) => !parkedSet.has(p.index))
            : damage.dynamicPatches;
        if (remainingPatches.length > 0) {
          solver.setBodiesDynamic(remainingPatches);
        }
        if (voronoiChunks.length > 0) {
          spawnVoronoiChunks(voronoiChunks);
        }
        solver.wakeBox(damage.wakeVolume);
        releaseCollapsedBeamChunks();

        // Shatter glass hosted on crushed storeys & spiderweb stressed storeys below
        const releasedIds = damage.dynamicPatches.map((p) => p.index);
        if (releasedIds.length > 0) {
          const gHost = glassRef.applyHostDestroyed(releasedIds, [0, 0, -1]);
          for (const d of gHost) crushDebris.push(d);
        }
        const stressed = simRef.getStressedStoreys(0.45);
        if (stressed.size > 0) {
          const gDist = glassRef.applyFrameDistortion(stressed, 0.78);
          for (const d of gDist) crushDebris.push(d);
        }

        emitDebris(crushDebris);
        refreshOccluders();
        sandboxRenderer.syncGlass(glassRef.panes, glassRef.version);
        syncVisibleRebar();
        impactCooldownFrames = 24; // ~0.40s realistic floor-to-floor crush cadence

        lastStressText = `CRUSH F${crushedStoreys.join(',')} (${damage.stressSolveMs.toFixed(1)} ms)`;
        setStatus(
          `Lower-storey crush-down: F${crushedStoreys.join(',')} overloaded (${peakLoad.forceKN.toFixed(0)} kN) · +${damage.detachedCount} released`,
        );
      })
      .catch((err: unknown) => pushError(`impactOverload: ${String(err)}`))
      .finally(() => {
        impactReadInFlight = false;
      });
  };

  /** Scripted world-space thermal beam sweep (used by hotkey 9 and window.__sandbox.sweepHeroBeam). */
  const sweepHeroBeam = async (
    from: Vec3,
    to: Vec3,
    durationSec = 2.8,
  ): Promise<BeamSweepSummary> => {
    if (!heroSim || !heroGlass || !rebarStore || !thermalBeam) {
      await loadHeroBuilding();
    }
    cancelActiveSweep();

    const safeDur = Math.max(0.1, durationSec);
    const midX = (from[0] + to[0]) * 0.5;
    const midY = (from[1] + to[1]) * 0.5;
    const midZ = (from[2] + to[2]) * 0.5;

    const cx = heroSim?.data.center[0] ?? 0;
    const cy = heroSim?.data.center[1] ?? 0;
    let outX = midX - cx;
    let outY = midY - cy;
    const outLen = Math.hypot(outX, outY);
    if (outLen > 0.5) {
      outX /= outLen;
      outY /= outLen;
    } else {
      outX = 0;
      outY = -1;
    }

    const vantageCenter: Vec3 = [midX + outX * 26, midY + outY * 26, midZ + 1.5];
    // Horizontal eye separation perpendicular to beam axis
    const rightX = -outY;
    const rightY = outX;
    const eyeHalfSep = 0.34;
    const eyeOrigins: [Vec3, Vec3] = [
      [vantageCenter[0] - rightX * eyeHalfSep, vantageCenter[1] - rightY * eyeHalfSep, vantageCenter[2]],
      [vantageCenter[0] + rightX * eyeHalfSep, vantageCenter[1] + rightY * eyeHalfSep, vantageCenter[2]],
    ];

    const gStart = heroGlass!.getCounts();
    btnBeam?.classList.add('active');
    setStatus(`Thermal beam sweep active (${safeDur.toFixed(1)}s)...`);

    return new Promise<BeamSweepSummary>((resolve) => {
      activeSweep = {
        from: [from[0], from[1], from[2]],
        to: [to[0], to[1], to[2]],
        durationSec: safeDur,
        elapsed: 0,
        vantageCenter,
        eyeOrigins,
        steps: 0,
        fracturedPieces: 0,
        startExposedRebar: rebarStore!.exposedCount,
        steelSevered: 0,
        startGlassAffected: gStart.total - gStart.intact,
        debrisEmitted: 0,
        resolve,
      };
    });
  };

  /** Step active scripted beam sweep OR live hold-F mouse beam, or cool scars/steel when idle. */
  const stepThermalBeamFrame = (dt: number): void => {
    if (!heroSim || !heroGlass || !rebarStore || !thermalBeam) {
      sandboxRenderer.updateThermalBeam(false, null, null, dt);
      return;
    }

    if (activeSweep) {
      const sw = activeSweep;
      sw.elapsed += dt;
      const u = Math.max(0, Math.min(1, sw.elapsed / sw.durationSec));
      const tx = sw.from[0] + (sw.to[0] - sw.from[0]) * u;
      const ty = sw.from[1] + (sw.to[1] - sw.from[1]) * u;
      const tz = sw.from[2] + (sw.to[2] - sw.from[2]) * u;

      const dx = tx - sw.vantageCenter[0];
      const dy = ty - sw.vantageCenter[1];
      const dz = tz - sw.vantageCenter[2];
      const dLen = Math.hypot(dx, dy, dz) || 1;
      const dir: Vec3 = [dx / dLen, dy / dLen, dz / dLen];

      const res = thermalBeam.stepBeam({
        origin: sw.vantageCenter,
        dir,
        dt,
        maxDist: 160,
        sim: heroSim,
        glass: heroGlass,
        rebar: rebarStore,
        heightfield,
        hullCount: hulls.templates.length,
      });

      applyThermalBeamResult(res);
      sw.steps++;
      sw.fracturedPieces += res.fractured.length;
      if (res.steelSevered) sw.steelSevered++;
      sw.debrisEmitted += res.debris.length;

      let beamHit: Vec3 = res.hitPoint ?? [tx, ty, tz];
      if (streetProps) {
        const carHit = streetProps.raycastCar(sw.vantageCenter, dir, 160);
        if (carHit) {
          const hitDist = res.hitPoint
            ? Math.hypot(
                res.hitPoint[0] - sw.vantageCenter[0],
                res.hitPoint[1] - sw.vantageCenter[1],
                res.hitPoint[2] - sw.vantageCenter[2],
              )
            : Infinity;
          if (carHit.t <= hitDist + 0.5) {
            streetProps.heatCar(carHit.carId, dt);
            streetPropsActive = true;
            beamHit = carHit.point;
          }
        }
      }
      sandboxRenderer.updateThermalBeam(true, sw.eyeOrigins, beamHit, dt);

      if (sw.elapsed >= sw.durationSec) {
        activeSweep = null;
        btnBeam?.classList.remove('active');
        const gEnd = heroGlass.getCounts();
        const summary: BeamSweepSummary = {
          steps: sw.steps,
          fracturedPieces: sw.fracturedPieces,
          exposedRebar: Math.max(0, rebarStore.exposedCount - sw.startExposedRebar),
          steelSevered: sw.steelSevered,
          glassAffected: Math.max(0, gEnd.total - gEnd.intact - sw.startGlassAffected),
          debrisEmitted: sw.debrisEmitted,
        };
        setStatus(
          `Beam sweep done: ${summary.fracturedPieces} frac · ${summary.exposedRebar} rebar · ${summary.steelSevered} steel cut · ${summary.glassAffected} glass · ${summary.debrisEmitted} debris`,
        );
        sw.resolve(summary);
      }
      return;
    }

    if (beamKeyHeld) {
      const rect = canvas.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        pointerNdc.x = ((mouseClientX - rect.left) / rect.width) * 2 - 1;
        pointerNdc.y = -((mouseClientY - rect.top) / rect.height) * 2 + 1;
        raycaster.setFromCamera(pointerNdc, camCtrl.camera);

        const orig = raycaster.ray.origin;
        const dirV = raycaster.ray.direction;
        const origin: Vec3 = [orig.x, orig.y, orig.z];
        const dir: Vec3 = [dirV.x, dirV.y, dirV.z];

        const res = thermalBeam.stepBeam({
          origin,
          dir,
          dt,
          maxDist: 220,
          sim: heroSim,
          glass: heroGlass,
          rebar: rebarStore,
          heightfield,
          hullCount: hulls.templates.length,
        });
        applyThermalBeamResult(res);

        let hitPt: Vec3 = res.hitPoint ?? [
          origin[0] + dir[0] * 120,
          origin[1] + dir[1] * 120,
          origin[2] + dir[2] * 120,
        ];
        if (streetProps) {
          const carHit = streetProps.raycastCar(origin, dir, 220);
          if (carHit) {
            const bDist = res.hitPoint
              ? Math.hypot(
                  res.hitPoint[0] - origin[0],
                  res.hitPoint[1] - origin[1],
                  res.hitPoint[2] - origin[2],
                )
              : Infinity;
            if (carHit.t <= bDist + 0.5) {
              streetProps.heatCar(carHit.carId, dt);
              streetPropsActive = true;
              hitPt = carHit.point;
              emitDebris([
                {
                  pos: carHit.point,
                  vel: [
                    carHit.normal[0] * 5 + (Math.random() - 0.5) * 4,
                    carHit.normal[1] * 5 + (Math.random() - 0.5) * 4,
                    4 + Math.random() * 5,
                  ],
                  size: 0.04,
                  kind: DebrisKind.Spark,
                  color: [1.0, 0.72, 0.22],
                  life: 0.7,
                  heat: 1.0,
                  angSpeed: 12,
                },
              ]);
            }
          }
        }

        // Compute twin eye origins offset slightly below & left/right of the camera for cinematic beams.
        const camRight = new THREE.Vector3(1, 0, 0).applyQuaternion(camCtrl.camera.quaternion);
        const camUp = new THREE.Vector3(0, 1, 0).applyQuaternion(camCtrl.camera.quaternion);
        const camFwd = new THREE.Vector3(0, 0, -1).applyQuaternion(camCtrl.camera.quaternion);
        const baseEye = camCtrl.camera.position
          .clone()
          .addScaledVector(camFwd, 1.2)
          .addScaledVector(camUp, -0.55);
        const eyeL = baseEye.clone().addScaledVector(camRight, -0.45);
        const eyeR = baseEye.clone().addScaledVector(camRight, 0.45);

        sandboxRenderer.updateThermalBeam(
          true,
          [
            [eyeL.x, eyeL.y, eyeL.z],
            [eyeR.x, eyeR.y, eyeR.z],
          ],
          hitPt,
          dt,
        );
        return;
      }
    }

    // Beam idle: cool active scars and glowing steel smoothly.
    const coolUpdates = thermalBeam.cool(dt);
    if (coolUpdates.length > 0) {
      solver.setBodyHeat(coolUpdates);
    }
    sandboxRenderer.updateThermalBeam(false, null, null, dt);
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

    // Emit dark asphalt gravel micro-chips from the crater lip
    const rng = createRng(9901 + Math.round(x * 31 + y * 57 + radius * 13));
    const gravel: MicroDebrisSpawn[] = [];
    for (let i = 0; i < 64; i++) {
      const ang = rng() * Math.PI * 2;
      const rr = rng() * radius * 0.85;
      const spd = 4 + rng() * 9;
      gravel.push({
        pos: [x + Math.cos(ang) * rr, y + Math.sin(ang) * rr, 0.15 + rng() * 0.4],
        vel: [Math.cos(ang) * spd * 0.6, Math.sin(ang) * spd * 0.6, 4 + rng() * 8],
        size: 0.05 + rng() * 0.08,
        kind: DebrisKind.AsphaltGravel,
        color: [0.16, 0.16, 0.17],
        life: 32,
      });
    }
    emitDebris(gravel);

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
    carveCrater(9, 9, 5.2, 1.3);
  };

  const triggerMidBlast = async () => {
    if (!heroSim) await loadHeroBuilding();
    blastHero(0, 0, 25, 12, 26);
  };

  const triggerBeamSweep = async () => {
    if (!heroSim) await loadHeroBuilding();
    await sweepHeroBeam([-9.5, -9.2, 16.5], [9.5, -9.2, 23.0], 2.8);
  };

  /** Detonate a parked car by index (default 0) to trigger a street-row chain explosion. */
  const detonateCar = (index = 0): void => {
    if (!streetProps || streetProps.cars.length === 0) return;
    const idx = Math.max(0, Math.min(streetProps.cars.length - 1, Math.floor(index)));
    streetProps.igniteCar(idx, 0.01, false);
    streetPropsActive = true;
    setStatus(`Detonating parked car #${idx} (chain reaction armed)...`);
    updateHudDom();
  };

  /** Compact buried sleeping rubble chunks into the deformable heightfield & wake surface rubble. */
  const triggerCompaction = async (minSleepSec = 4.5): Promise<CompactionResult> => {
    if (compactionInFlight || !solver || solver.bodyCount === 0) {
      return {
        compactedBodyIds: [],
        compactedCount: 0,
        dirtyBounds: null,
        maxMoundZ: m4MoundMaxZ,
        volumeAddedM3: 0,
      };
    }

    compactionInFlight = true;
    autoCompactionCounter = 0;
    try {
      const count = solver.bodyCount;
      const bondCount = solver.bondCount;
      const [bodiesData, bondData] = await Promise.all([
        solver.readBodies(count),
        bondCount > 0 ? solver.readBonds(bondCount) : Promise.resolve(undefined),
      ]);
      const res = compactBuriedRubble(bodiesData, count, heightfield, {
        minSleepSec,
      });

      if (res.compactedCount > 0) {
        // Break any live GPU bonds touching compacted bodies BEFORE parking them so no dangling
        // bonds remain and bonded neighbors above the mound are released cleanly to settle.
        if (bondData && bondData.length >= BOND_STRIDE_FLOATS) {
          const compactedSet = new Set<number>(res.compactedBodyIds);
          const bondU32 = new Uint32Array(bondData.buffer, bondData.byteOffset, bondData.byteLength / 4);
          const nBonds = Math.floor(bondData.length / BOND_STRIDE_FLOATS);
          const bondsToBreak: number[] = [];
          for (let b = 0; b < nBonds; b++) {
            const off = b * BOND_STRIDE_FLOATS;
            const bFlags = bondU32[off + 2];
            if ((bFlags & BondFlag.Active) === 0 || (bFlags & BondFlag.Broken) !== 0) continue;
            const bodyA = bondU32[off + 0];
            const bodyB = bondU32[off + 1];
            if (compactedSet.has(bodyA) || compactedSet.has(bodyB)) {
              bondsToBreak.push(b);
            }
          }
          if (bondsToBreak.length > 0) {
            solver.breakBonds(bondsToBreak);
          }
        }

        solver.parkBodies(res.compactedBodyIds);
        solver.uploadHeightfield(heightfield);
        sandboxRenderer.syncHeightfield(heightfield);
        if (res.dirtyBounds) {
          // Generous wake margin (padXY=6.5 m, padTopZ=32 m) ensures long overhanging slabs/girders
          // resting partially on compacted chunks wake immediately and settle onto the raised mound.
          solver.wakeBox(compactionDirtyToWakeVolume(res.dirtyBounds, res.maxMoundZ, 6.5, 32.0));
        }
        m4CompactedChunks += res.compactedCount;
        m4MoundMaxZ = Math.max(m4MoundMaxZ, res.maxMoundZ);
        setStatus(
          `Compacted ${res.compactedCount} buried chunks (total ${m4CompactedChunks}) · moundZ=${m4MoundMaxZ.toFixed(2)}m · +${res.volumeAddedM3.toFixed(1)} m^3`,
        );
        updateHudDom();
      } else {
        setStatus(`Compaction check: 0 buried chunks ready (minSleep=${minSleepSec.toFixed(1)}s)`);
      }
      return res;
    } finally {
      compactionInFlight = false;
    }
  };

  const triggerCarChainAction = async () => {
    if (!heroSim || !streetProps) await loadHeroBuilding();
    detonateCar(0);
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

    pointerNdc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
    pointerNdc.y = -((clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointerNdc, camCtrl.camera);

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
    stepThermalBeamFrame(FIXED_DT);

    // Milestone 4: Advance expanding occluded shockwaves (apply occluded glass shock only for car waves
    // so building blasts, which already call heroGlass.applyBlastShock, never double-hit glass!).
    for (let i = activeCarWaves.length - 1; i >= 0; i--) {
      activeCarWaves[i].ttl -= FIXED_DT;
      if (activeCarWaves[i].ttl <= 0) activeCarWaves.splice(i, 1);
    }
    blastManager.step(FIXED_DT, {
      onShockRing: (center, innerR, outerR, ringStrength, occlusionFn) => {
        let isCarWave = false;
        for (let i = 0; i < activeCarWaves.length; i++) {
          const c = activeCarWaves[i].center;
          if (
            Math.abs(c[0] - center[0]) < 0.05 &&
            Math.abs(c[1] - center[1]) < 0.05 &&
            Math.abs(c[2] - center[2]) < 0.05
          ) {
            isCarWave = true;
            break;
          }
        }
        if (isCarWave) {
          applyOccludedGlassRing(center, innerR, outerR, ringStrength, occlusionFn);
        }
      },
    });

    // Milestone 4: Advance multi-part car fuses, detonations, burnt wreckage & ongoing fire/black-smoke plumes.
    if (streetProps) {
      const spStep = streetProps.step(FIXED_DT);
      if (spStep.brokenBondIds.length > 0) {
        solver.breakBonds(spStep.brokenBondIds);
      }
      if (spStep.burntBodyIds.length > 0) {
        solver.markBodiesFlags(
          spStep.burntBodyIds.map((index) => ({ index, setMask: BodyFlag.Burnt })),
        );
      }
      if (spStep.dynamicPatches.length > 0) {
        solver.setBodiesDynamic(spStep.dynamicPatches);
        streetPropsActive = true;
      }
      if (spStep.heatUpdates.length > 0) {
        solver.setBodyHeat(spStep.heatUpdates);
      }
      if (spStep.debris.length > 0) {
        emitDebris(spStep.debris);
      }
      if (spStep.fluidEmitters.length > 0 || spStep.fluidPuffs.length > 0) {
        emitFluid(spStep.fluidEmitters, spStep.fluidPuffs);
      }
      for (const cb of spStep.carBlasts) {
        activeCarWaves.push({
          center: [cb.center[0], cb.center[1], cb.center[2]],
          ttl: 0.45,
        });
        const wRes = blastManager.triggerWave({
          center: cb.center,
          radius: cb.radius,
          strength: cb.strength,
          occluders: cachedOccluders,
          kind: 'car',
        });
        emitFluid(wRes.fluidEmitters, wRes.fluidPuffs);
        solver.applyBlast({
          center: cb.center,
          radius: cb.radius * 1.4,
          strength: cb.strength * 0.65,
          upwardBias: 0.45,
        });
        const occFn = (target: Vec3) => computeWallOcclusion(cb.center, target, cachedOccluders);
        const secondaryStreet = streetProps.applyBlastToCarsAndProps(
          cb.center,
          cb.radius * 1.35,
          cb.strength * 0.85,
          occFn,
        );
        applyStreetInteraction(secondaryStreet);
      }
    }

    solver.step(FIXED_DT);
    debrisSim.step(FIXED_DT);
    fluidSim.step(FIXED_DT);
    scheduleImpactOverloadCheck();

    // Periodic gentle background compaction for long-settled deep rubble piles (minSleep = 8.0 s).
    if (heroSim && !compactionInFlight && solver.bodyCount > heroSim.data.bodies.length + 200) {
      autoCompactionCounter++;
      if (autoCompactionCounter >= 420) {
        autoCompactionCounter = 0;
        void triggerCompaction(8.0);
      }
    }

    sandboxRenderer.syncExplosionLights(blastManager.getActiveLights());
    sandboxRenderer.syncHeightfield(heightfield);
    if (heroGlass) {
      sandboxRenderer.syncGlass(heroGlass.panes, heroGlass.version);
    }
    if (rebarStore) {
      syncVisibleRebar();
    }
    if (thermalBeam) {
      sandboxRenderer.syncThermalScars(thermalBeam.scars);
    }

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
    const bondCount = solver.bondCount;
    const [data, bondData] = await Promise.all([
      solver.readBodies(count),
      bondCount > 0 ? solver.readBonds(bondCount) : Promise.resolve(undefined),
    ]);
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
    const bodyToBox = new Int32Array(count).fill(-1);
    const cellSize = 1.5;
    const grid = new Map<string, number[]>();

    for (let i = 0; i < count; i++) {
      const b = i * BODY_STRIDE_FLOATS;
      const flags = u32[b + B_FLAGS];
      // Skip parked Level-0 bodies (replaced by Voronoi sub-chunks).
      if ((flags & BodyFlag.Parked) !== 0) continue;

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
      bodyToBox[i] = boxIndex;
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

    const nBoxes = boxes.length;
    const grounded = new Uint8Array(nBoxes);
    const queue: number[] = [];
    const GROUND_TOL = 0.22;
    const HORIZ_TOL = 0.10;
    const VERT_TOL = 0.22;

    // Build adjacency list of active unbroken GPU bonds (so plastically bent steel lamp posts
    // and welded car assemblies held by live bonds to a grounded base are counted as supported).
    const bondAdj: number[][] | null =
      bondData && bondData.length >= BOND_STRIDE_FLOATS ? Array.from({ length: nBoxes }, () => []) : null;
    if (bondAdj && bondData) {
      const bondU32 = new Uint32Array(bondData.buffer, bondData.byteOffset, bondData.byteLength / 4);
      const nBonds = Math.floor(bondData.length / BOND_STRIDE_FLOATS);
      for (let b = 0; b < nBonds; b++) {
        const off = b * BOND_STRIDE_FLOATS;
        const bFlags = bondU32[off + 2];
        if ((bFlags & BondFlag.Active) === 0 || (bFlags & BondFlag.Broken) !== 0) continue;
        const bodyA = bondU32[off + 0];
        const bodyB = bondU32[off + 1];
        if (bodyA >= count || bodyB >= count) continue;
        const boxA = bodyToBox[bodyA];
        const boxB = bodyToBox[bodyB];
        if (boxA >= 0 && boxB >= 0 && boxA !== boxB) {
          bondAdj[boxA].push(boxB);
          bondAdj[boxB].push(boxA);
        }
      }
    }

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

      // Propagate grounding across active unbroken structural/ductile GPU bonds.
      if (bondAdj) {
        const neighbors = bondAdj[j];
        for (let k = 0; k < neighbors.length; k++) {
          const nb = neighbors[k];
          if (!grounded[nb]) {
            grounded[nb] = 1;
            queue.push(nb);
          }
        }
      }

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
    sweepHeroBeam,
    getM3Stats,
    detonateCar,
    triggerCompaction,
    getM4Stats,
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
    const { device, bodyBuffer, debrisBuffer, fluidBuffer, adapter } = await sandboxRenderer.init(hulls, heightfield);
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

    debrisSim = new GpuDebrisSim({
      device,
      debrisBuffer,
      maxDebris: DEFAULT_MAX_DEBRIS,
      heightfield,
      heightfieldBuffer: solver.heightfieldBuffer,
    });

    fluidSim = new GpuFluidSim({
      device,
      puffBuffer: fluidBuffer,
      config: { maxPuffs: DEFAULT_MAX_FLUID_PUFFS },
    });

    handleResize();
    sandboxRenderer.setSleepTint(initialSleepTint);
    updateTintUi(initialSleepTint);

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
        case '9':
          void triggerBeamSweep();
          break;
        case '0':
          void triggerCarChainAction();
          break;
        case 'k':
          void triggerCompaction(1.0);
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
      const k = e.key.toLowerCase();
      if (k === 'f') {
        beamKeyHeld = true;
        return;
      }
      if (e.repeat) return;
      if (
        k === '0' ||
        k === '1' ||
        k === '2' ||
        k === '3' ||
        k === '4' ||
        k === '5' ||
        k === '6' ||
        k === '7' ||
        k === '8' ||
        k === '9' ||
        k === 'k' ||
        k === 't' ||
        k === 'r'
      ) {
        triggerAction(k);
      }
    });

    window.addEventListener('keyup', (e) => {
      if (e.key.toLowerCase() === 'f') {
        beamKeyHeld = false;
      }
    });

    for (const btn of document.querySelectorAll<HTMLButtonElement>('#bar button[data-act]')) {
      btn.addEventListener('click', () => {
        const act = btn.dataset.act;
        if (act) triggerAction(act);
      });
    }

    // Launch initial scene from URL query (?scene=drop2k|drop10k|crater|hero|hero-corner|hero-mid|hero-beam).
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
    } else if (initialScene === 'hero-beam') {
      await loadHeroBuilding();
      autoBlastTimer = window.setTimeout(() => {
        autoBlastTimer = null;
        void triggerBeamSweep();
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
