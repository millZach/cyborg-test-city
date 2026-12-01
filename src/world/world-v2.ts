// Physics v2 World Engine (Milestone 5):
// Destructible steel-frame and reinforced-concrete district on the WebGPU AVBD rigid-body solver,
// live breakable & ductile bonds, per-building 6-DOF stress collapse, 3-level Voronoi chipping
// with directional exit-cone spalling & exposed rebar, 3-stage procedural glass, material-specific
// thermal eye beams, 65k GPU secondary debris, 16k GPU 3D fluid dust/fireball/soot simulation,
// occluded shockwaves, multi-part chain-exploding cars & bending lamp posts, deformable 3D craters
// & compacted rubble mounds, and zero-lag kinematic GPU cyborg proxy.

import type * as THREE from 'three/webgpu';
import { computeWallOcclusion, OccludedBlastManager } from '../destruction/blast-wave.ts';
import type { StreetInteractionResult } from '../destruction/cars-props.ts';
import { compactBuriedRubble, compactionDirtyToWakeVolume } from '../destruction/compaction.ts';
import {
  DISTRICT_V2_HEIGHTFIELD_EXTENT,
  DISTRICT_V2_HEIGHTFIELD_RES,
  DISTRICT_V2_MAX_BODIES,
  DISTRICT_V2_MAX_BONDS,
  KINEMATIC_PROXY_BODY_ID,
  generateDistrictV2,
  type BuildingV2Entry,
  type DistrictV2Data,
} from '../destruction/district-v2.ts';
import { canFracturePiece, CHIP_FRACTURE_TONE, fractureKitPiece, fracturePiece, generateImpactChips, type FracturePieceOptions } from '../destruction/fracture.ts';
import { FRAGMENT_LAYOUTS, FRAGMENT_NODES } from '../destruction/fragment-layout.ts';
import { findGroundBreaks, GROUND_BREAK, type GroundBreak } from '../destruction/ground-break.ts';
import { assignKitFragments, buildKitHullLibrary, type KitFragmentAssignment, type KitFragmentShape, type KitHullLibrary } from '../destruction/kit-fragments.ts';
import { glassShardColor, glassShardSize } from '../destruction/glass.ts';
import { FractureAttachments } from '../destruction/fracture-attachments.ts';
import { buildStandingSlabLedges } from '../destruction/standing-slabs.ts';
import { CASCADE_WAVE_SECONDS, type HeldRelease, type HeroDamageResult } from '../destruction/hero-building.ts';
import { ThermalBeamController } from '../destruction/thermal-beam.ts';
import { MELT, MeltCutter, type MeltCut } from '../destruction/melt-cut.ts';
import { GpuAvbdSolver } from '../physics/gpu/avbd-solver.ts';
import { GpuDebrisSim } from '../physics/gpu/debris-sim.ts';
import { FLUID_GRID_WORKGROUP, GpuFluidSim } from '../physics/gpu/fluid-sim.ts';
import { buildCraterGravel, DeformableHeightfield } from '../physics/heightfield.ts';
import {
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
  GLASS_ALL_SECTORS,
  GLASS_SECTOR_COUNT,
  StructuralMaterialId,
  type BodySpawn,
  type FracturePieceResult,
  type DebrisObstacleBox,
  type DynamicBodyPatch,
  type FluidEmitter,
  type FluidPuffSpawn,
  type GlassPaneState,
  type HeroElementKind,
  type HeroPieceMeta,
  type MicroDebrisSpawn,
  type PackedHullLibrary,
  type RebarSegment,
  type SolverStats,
  type StoreyImpactLoad,
  type ThermalScar,
  type V2WorldStats,
} from '../physics/types.ts';
import { WorldV2Renderer } from '../render/world-v2-render.ts';
import type {
  DamageReport,
  ShoveReport,
  SweepHit,
  World,
  WorldEvents,
  WorldGlow,
  WorldOptions,
  WorldStats,
} from './api.ts';
import { segmentDistance } from './math.ts';
import { knock, SHOVE, touch } from './shove.ts';
import type { District, MaterialName, Vec3 } from './types.ts';

const MAX_BODIES = DISTRICT_V2_MAX_BODIES;
const MAX_BONDS = DISTRICT_V2_MAX_BONDS;
/** Dust and fire fluid: about 3 m cells over the city plus 16 m each side, up to 84 m. */
const FLUID_CELL = 3.0;
const FLUID_MARGIN = 16;
/** Standing buildings, nearest the last damage first, whose floor ledges secondary debris bounces on (64 boxes shared). */
const LEDGE_BUILDINGS = 10;

/** The fluid grid for a district `extent` metres to each side: whole workgroups of ~FLUID_CELL cells. */
export function fluidDomainOf(extent: number): { nx: number; ny: number; minX: number; maxX: number; minY: number; maxY: number } {
  const half = extent + FLUID_MARGIN;
  const n = Math.ceil((2 * half) / FLUID_CELL / FLUID_GRID_WORKGROUP) * FLUID_GRID_WORKGROUP;
  return { nx: n, ny: n, minX: -half, maxX: half, minY: -half, maxY: half };
}
const FIXED_DT = 1 / 60;
const BEAM_STEP_DT = 0.08; // Matches LASER.every in src/flight/controller.ts
/** Slots kept free when a beam cut asks for its two bodies (as applyBuildingDamage keeps for fracture). */
const MELT_HEADROOM = 256;
const SOUND_SPEED = 340;

type GlassCause = WorldEvents['glassBroken']['cause'];

/** A section that lost its support, standing for its beat (HeroDamageResult.held). */
interface HeldGroup {
  building: number;
  /** Sim seconds at which it goes, and at which its glass goes first. */
  due: number;
  glassDue: number;
  glassDone: boolean;
  release: HeldRelease;
  at: Vec3;
}

interface QueuedPressurePane {
  t: number;
  /** What sent it: a pressure wave, or a ground shock's ring. */
  cause: GlassCause;
  buildingId: number;
  localPaneIdx: number;
  globalPaneId: number;
  stage: 'broken' | 'partial' | 'cracked';
  pushDir: Vec3;
  impactU: number;
  impactV: number;
}

interface ActiveCarWave {
  center: Vec3;
  ttl: number;
}

/**
 * The loose bodies as the last readback had them, for `shove`: where each was, how it was moving,
 * and when (world time), so a call can move it on to now.
 */
interface LooseMirror {
  count: number;
  ids: Int32Array;
  pos: Float32Array;
  vel: Float32Array;
  quat: Float32Array;
  half: Float32Array;
  mass: Float32Array;
  shape: Uint32Array;
  t: Float64Array;
}

const NO_LOOSE: LooseMirror = {
  count: 0, ids: new Int32Array(0), pos: new Float32Array(0), vel: new Float32Array(0), quat: new Float32Array(0),
  half: new Float32Array(0), mass: new Float32Array(0), shape: new Uint32Array(0), t: new Float64Array(0),
};

const GRAVITY = 9.81;
/** Glass a ground shock reaches breaks as its drawn ring passes: the ring's speed (blast-wave.ts DEFAULT_BLAST_WAVE_SPEED). */
const SHOCK_GLASS_SPEED = 160;

/** Half extents of the world box round a box of `half` turned by quaternion (x, y, z, w). */
function turnedHalf(hx: number, hy: number, hz: number, qx: number, qy: number, qz: number, qw: number): Vec3 {
  const xx = qx * qx, yy = qy * qy, zz = qz * qz;
  const xy = qx * qy, xz = qx * qz, yz = qy * qz;
  const wx = qw * qx, wy = qw * qy, wz = qw * qz;
  return [
    Math.abs(1 - 2 * (yy + zz)) * hx + Math.abs(2 * (xy - wz)) * hy + Math.abs(2 * (xz + wy)) * hz,
    Math.abs(2 * (xy + wz)) * hx + Math.abs(1 - 2 * (xx + zz)) * hy + Math.abs(2 * (yz - wx)) * hz,
    Math.abs(2 * (xz - wy)) * hx + Math.abs(2 * (yz + wx)) * hy + Math.abs(1 - 2 * (xx + yy)) * hz,
  ];
}

// ---------------------------------------------------------------------------
// Deterministic PRNG & Small Math Helpers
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

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function normalize3(v: Vec3, fallback: Vec3 = [1, 0, 0]): Vec3 {
  const len = Math.hypot(v[0], v[1], v[2]);
  if (!(len > 1e-6)) return [fallback[0], fallback[1], fallback[2]];
  return [v[0] / len, v[1] / len, v[2] / len];
}

function popcount12(mask: number): number {
  let m = mask & GLASS_ALL_SECTORS;
  let count = 0;
  while (m !== 0) {
    m &= m - 1;
    count++;
  }
  return count;
}

function materialNameForPiece(p: HeroPieceMeta): MaterialName {
  if (p.material === StructuralMaterialId.Steel) return 'steel';
  if (p.material === StructuralMaterialId.Brick) return 'brick';
  return 'concrete';
}

function pointToAabbDistSq(p: Vec3, lo: Vec3, hi: Vec3): number {
  const cx = clamp(p[0], lo[0], hi[0]);
  const cy = clamp(p[1], lo[1], hi[1]);
  const cz = clamp(p[2], lo[2], hi[2]);
  const dx = p[0] - cx;
  const dy = p[1] - cy;
  const dz = p[2] - cz;
  return dx * dx + dy * dy + dz * dz;
}

function segmentToBoxDist(from: Vec3, to: Vec3, center: Vec3, half: Vec3): { dist: number; onChord: Vec3 } {
  const s = segmentDistance(center, from, to);
  const onX = from[0] + (to[0] - from[0]) * s.t;
  const onY = from[1] + (to[1] - from[1]) * s.t;
  const onZ = from[2] + (to[2] - from[2]) * s.t;
  const dx = Math.max(0, Math.abs(onX - center[0]) - half[0]);
  const dy = Math.max(0, Math.abs(onY - center[1]) - half[1]);
  const dz = Math.max(0, Math.abs(onZ - center[2]) - half[2]);
  return { dist: Math.hypot(dx, dy, dz), onChord: [onX, onY, onZ] };
}

function segmentIntersectsInflatedAabb(from: Vec3, to: Vec3, lo: Vec3, hi: Vec3, pad: number): boolean {
  const dx = to[0] - from[0];
  const dy = to[1] - from[1];
  const dz = to[2] - from[2];
  let tMin = 0;
  let tMax = 1;

  for (let a = 0; a < 3; a++) {
    const minB = lo[a] - pad;
    const maxB = hi[a] + pad;
    const d = a === 0 ? dx : a === 1 ? dy : dz;
    const o = from[a];
    if (Math.abs(d) < 1e-10) {
      if (o < minB || o > maxB) return false;
    } else {
      const inv = 1 / d;
      let t1 = (minB - o) * inv;
      let t2 = (maxB - o) * inv;
      if (t1 > t2) {
        const tmp = t1;
        t1 = t2;
        t2 = tmp;
      }
      if (t1 > tMin) tMin = t1;
      if (t2 < tMax) tMax = t2;
      if (tMin > tMax) return false;
    }
  }
  return tMax >= 0 && tMin <= 1;
}

// ---------------------------------------------------------------------------
// Pure Exported Tactile Ram & Directional Exit-Cone Spalling Helpers
// ---------------------------------------------------------------------------

export interface MaterialRamResponse {
  /** Material drag in [0, 1] (~0.02 glass/drywall, ~0.28 concrete/brick, ~0.55 steel/core). */
  resistance: number;
  /** Tactile impact crunch duration in seconds (0 for glass/drywall, ~0.035..0.05 for heavy steel/core). */
  hitstop: number;
  /** Lateral exit-cone spalling spread factor (0.22 narrow -> 0.68 wide debris cone). */
  exitConeSpread: number;
}

const KIND_RAM_PROFILE: Record<HeroElementKind, MaterialRamResponse> = {
  partition: { resistance: 0.04, hitstop: 0, exitConeSpread: 0.28 },
  facade: { resistance: 0.26, hitstop: 0.014, exitConeSpread: 0.44 },
  'roof-unit': { resistance: 0.28, hitstop: 0.018, exitConeSpread: 0.46 },
  slab: { resistance: 0.30, hitstop: 0.020, exitConeSpread: 0.48 },
  'core-stair': { resistance: 0.40, hitstop: 0.030, exitConeSpread: 0.54 },
  'steel-girder': { resistance: 0.52, hitstop: 0.038, exitConeSpread: 0.58 },
  'steel-column': { resistance: 0.56, hitstop: 0.042, exitConeSpread: 0.60 },
  'core-wall': { resistance: 0.58, hitstop: 0.046, exitConeSpread: 0.64 },
};

/**
 * Pure material-dependent ram response for cyborg impacts.
 * - Glass-only (`kinds.length === 0`) or drywall (`partition`): ultra-low drag (~0.02-0.04) and 0 hitstop.
 * - Concrete / masonry (`facade`, `slab`, `roof-unit`): medium drag (~0.26-0.34) and light crunch.
 * - Heavy structural steel & RC shear core (`steel-column`, `steel-girder`, `core-wall`): heavy drag
 *   (~0.52-0.65), visceral 35-50 ms hitstop, and wide exit-cone spalling spread!
 */
export function computeMaterialRamResponse(kinds: readonly HeroElementKind[]): MaterialRamResponse {
  if (kinds.length === 0) {
    return { resistance: 0.02, hitstop: 0, exitConeSpread: 0.22 };
  }

  let maxRes = 0;
  let sumRes = 0;
  let maxStop = 0;
  let sumStop = 0;
  let maxSpread = 0;
  let sumSpread = 0;

  for (let i = 0; i < kinds.length; i++) {
    const p = KIND_RAM_PROFILE[kinds[i]];
    if (!p) continue;
    if (p.resistance > maxRes) maxRes = p.resistance;
    if (p.hitstop > maxStop) maxStop = p.hitstop;
    if (p.exitConeSpread > maxSpread) maxSpread = p.exitConeSpread;
    sumRes += p.resistance;
    sumStop += p.hitstop;
    sumSpread += p.exitConeSpread;
  }

  const invN = 1 / kinds.length;
  const meanRes = sumRes * invN;
  const meanStop = sumStop * invN;
  const meanSpread = sumSpread * invN;

  // Bias 72% toward the heaviest structural element struck so punching a steel girder or RC core
  // alongside interior partitions still registers a heavy structural impact.
  const countBonus = Math.min(0.06, Math.max(0, kinds.length - 1) * 0.012);
  const resistance = clamp(maxRes * 0.72 + meanRes * 0.28 + (maxStop > 0 ? countBonus : 0), 0.02, 0.72);
  const hitstop = maxStop <= 0 ? 0 : clamp(maxStop * 0.78 + meanStop * 0.22 + countBonus * 0.06, 0, 0.05);
  const exitConeSpread = clamp(maxSpread * 0.75 + meanSpread * 0.25 + countBonus * 0.4, 0.22, 0.75);

  return { resistance, hitstop, exitConeSpread };
}

/**
 * Pure directional exit-cone spalling velocity for Voronoi sub-chunks and concrete spall
 * punched forward out the far wall of a building during a high-speed cyborg ram.
 */
export function computeExitConeVelocity(
  chunkPos: Vec3,
  impactCenter: Vec3,
  ramDir: Vec3,
  ramSpeed: number,
  exitConeSpread: number,
  seed = 1,
): Vec3 {
  const dir = normalize3(ramDir, [1, 0, 0]);
  const rng = createRng(seed >>> 0);

  // Decompose chunk offset relative to impact center into axial + perpendicular radial vector
  const rx = chunkPos[0] - impactCenter[0];
  const ry = chunkPos[1] - impactCenter[1];
  const rz = chunkPos[2] - impactCenter[2];
  const axial = rx * dir[0] + ry * dir[1] + rz * dir[2];
  let px = rx - dir[0] * axial;
  let py = ry - dir[1] * axial;
  let pz = rz - dir[2] * axial;
  const pLen = Math.hypot(px, py, pz);

  if (pLen > 1e-4) {
    px /= pLen;
    py /= pLen;
    pz /= pLen;
  } else {
    // Deterministic radial fallback orthogonal to ramDir
    const ref: Vec3 = Math.abs(dir[2]) < 0.85 ? [0, 0, 1] : [1, 0, 0];
    const ux = dir[1] * ref[2] - dir[2] * ref[1];
    const uy = dir[2] * ref[0] - dir[0] * ref[2];
    const uz = dir[0] * ref[1] - dir[1] * ref[0];
    const uLen = Math.hypot(ux, uy, uz) || 1;
    const vx = dir[1] * (uz / uLen) - dir[2] * (uy / uLen);
    const vy = dir[2] * (ux / uLen) - dir[0] * (uz / uLen);
    const vz = dir[0] * (uy / uLen) - dir[1] * (ux / uLen);
    const ang = rng() * Math.PI * 2;
    px = (ux / uLen) * Math.cos(ang) + vx * Math.sin(ang);
    py = (uy / uLen) * Math.cos(ang) + vy * Math.sin(ang);
    pz = (uz / uLen) * Math.cos(ang) + vz * Math.sin(ang);
  }

  const spread = clamp(exitConeSpread, 0.1, 0.9);
  const lateralWeight = spread * (0.48 + rng() * 0.55);
  const jitterScale = spread * 0.32;
  const coneDir = normalize3(
    [
      dir[0] + px * lateralWeight + (rng() - 0.5) * jitterScale,
      dir[1] + py * lateralWeight + (rng() - 0.5) * jitterScale,
      dir[2] + pz * lateralWeight + (rng() - 0.5) * jitterScale + 0.12,
    ],
    dir,
  );

  // Chunks further forward along the exit face receive stronger forward spall momentum
  const exitBoost = axial > 0 ? 1.15 : 0.88;
  const speed = clamp((10.0 + Math.abs(ramSpeed) * 0.24) * exitBoost * (0.78 + rng() * 0.42), 9.0, 32.0);
  return [coneDir[0] * speed, coneDir[1] * speed, clamp(coneDir[2] * speed, -12.0, 16.0)];
}

// ---------------------------------------------------------------------------
// Fluid Plume Builders (Blasts, Ram Wake, Ground Slams, Crush Surges)
// ---------------------------------------------------------------------------

function buildPyroclasticBurst(
  center: Vec3,
  radius: number,
  strength: number,
  seed: number,
  count: number,
  includeFire: boolean,
): { emitters: FluidEmitter[]; puffs: FluidPuffSpawn[] } {
  const rng = createRng(seed);
  const emitters: FluidEmitter[] = [
    {
      pos: [center[0], center[1], Math.max(0.6, center[2])],
      radius: Math.max(2.5, radius * 0.72),
      vel: [0, 0, includeFire ? 5.2 : 2.8],
      radialSpeed: Math.min(28, strength * 0.9),
      dust: 1.0,
      fire: includeFire ? 0.88 : 0.0,
      soot: includeFire ? 0.62 : 0.18,
    },
    {
      pos: [center[0], center[1], Math.max(0.4, center[2] - 1.0)],
      radius: Math.max(3.5, radius * 0.95),
      vel: [0, 0, 1.4],
      radialSpeed: Math.min(32, strength * 1.05),
      dust: 1.0,
      fire: includeFire ? 0.2 : 0.0,
      soot: includeFire ? 0.35 : 0.1,
    },
  ];

  const puffs: FluidPuffSpawn[] = [];
  const fireCount = includeFire ? Math.max(10, Math.floor(count * 0.16)) : 0;
  const sootCount = includeFire ? Math.max(12, Math.floor(count * 0.14)) : Math.floor(count * 0.08);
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
      color: [1.0, 0.46, 0.1],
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
        Math.max(0.6, center[2] + (rng() - 0.2) * radius * 0.45),
      ],
      vel: [Math.cos(ang) * spd, Math.sin(ang) * spd, 3.0 + rng() * 4.8],
      radius: 1.2 + rng() * 1.2,
      growRate: 0.95 + rng() * 0.85,
      life: 2.8 + rng() * 1.8,
      density: 0.68 + rng() * 0.2,
      temp: includeFire ? 0.12 + rng() * 0.2 : 0.0,
      kind: FluidPuffKind.Soot,
      color: [0.06, 0.06, 0.07],
    });
  }

  for (let i = 0; i < dustCount; i++) {
    const ang = rng() * Math.PI * 2;
    const elev = (rng() - 0.35) * Math.PI * 0.42;
    const rr = radius * (0.15 + rng() * 0.72);
    const spd = 6.0 + rng() * 11.5;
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
      radius: 1.15 + rng() * 1.4,
      growRate: 0.9 + rng() * 0.95,
      life: 3.4 + rng() * 2.2,
      density: 0.54 + rng() * 0.24,
      temp: 0.0,
      kind: FluidPuffKind.Dust,
      color: [tone * 1.05, tone, tone * 0.91],
    });
  }

  return { emitters, puffs };
}

function buildRamDustWake(
  from: Vec3,
  to: Vec3,
  dir: Vec3,
  speed: number,
  spread: number,
  seed: number,
  count: number,
): { emitters: FluidEmitter[]; puffs: FluidPuffSpawn[] } {
  const rng = createRng(seed);
  const mid: Vec3 = [(from[0] + to[0]) * 0.5, (from[1] + to[1]) * 0.5, (from[2] + to[2]) * 0.5];
  const wakeSpeed = clamp(speed * 0.35, 8, 28);
  const emitters: FluidEmitter[] = [
    {
      pos: [mid[0], mid[1], Math.max(0.6, mid[2])],
      radius: 3.6,
      vel: [dir[0] * wakeSpeed, dir[1] * wakeSpeed, dir[2] * wakeSpeed + 1.0],
      radialSpeed: 8.5 + spread * 12.0,
      dust: 1.0,
      fire: 0.0,
      soot: 0.12,
    },
    {
      pos: [to[0], to[1], Math.max(0.6, to[2])],
      radius: 4.2,
      vel: [dir[0] * wakeSpeed * 1.15, dir[1] * wakeSpeed * 1.15, dir[2] * wakeSpeed + 1.4],
      radialSpeed: 10.0 + spread * 14.0,
      dust: 1.0,
      fire: 0.0,
      soot: 0.15,
    },
  ];

  const puffs: FluidPuffSpawn[] = [];
  for (let i = 0; i < count; i++) {
    const t = rng();
    const px = from[0] + (to[0] - from[0]) * t + (rng() - 0.5) * 2.4;
    const py = from[1] + (to[1] - from[1]) * t + (rng() - 0.5) * 2.4;
    const pz = Math.max(0.45, from[2] + (to[2] - from[2]) * t + (rng() - 0.5) * 2.2);
    const outSpd = (5.0 + rng() * 11.0) * (0.7 + t * 0.6);
    const tone = 0.55 + rng() * 0.17;
    puffs.push({
      pos: [px, py, pz],
      vel: [
        dir[0] * outSpd + (rng() - 0.5) * outSpd * spread * 1.3,
        dir[1] * outSpd + (rng() - 0.5) * outSpd * spread * 1.3,
        dir[2] * outSpd + (rng() - 0.35) * outSpd * spread + 0.8,
      ],
      radius: 1.05 + rng() * 1.3,
      growRate: 0.9 + rng() * 0.95,
      life: 2.8 + rng() * 2.0,
      density: 0.52 + rng() * 0.24,
      temp: 0.0,
      kind: FluidPuffKind.Dust,
      color: [tone * 1.05, tone, tone * 0.91],
    });
  }

  return { emitters, puffs };
}

function buildCrushSurge(
  center: [number, number],
  storeyZ: number,
  halfX: number,
  halfY: number,
  seed: number,
  puffCount = 96,
): { emitters: FluidEmitter[]; puffs: FluidPuffSpawn[] } {
  const rng = createRng(seed);
  const [cx, cy] = center;
  const zEmit = Math.max(0.75, storeyZ);
  const ex = halfX + 0.6;
  const ey = halfY + 0.6;
  const emitters: FluidEmitter[] = [
    { pos: [cx, cy - ey, zEmit], radius: 4.0, vel: [0, -14.0, 1.2], radialSpeed: 11.0, dust: 1.0, fire: 0.0, soot: 0.1 },
    { pos: [cx, cy + ey, zEmit], radius: 4.0, vel: [0, 14.0, 1.2], radialSpeed: 11.0, dust: 1.0, fire: 0.0, soot: 0.1 },
    { pos: [cx - ex, cy, zEmit], radius: 4.0, vel: [-14.0, 0, 1.2], radialSpeed: 11.0, dust: 1.0, fire: 0.0, soot: 0.1 },
    { pos: [cx + ex, cy, zEmit], radius: 4.0, vel: [14.0, 0, 1.2], radialSpeed: 11.0, dust: 1.0, fire: 0.0, soot: 0.1 },
  ];

  const puffs: FluidPuffSpawn[] = [];
  for (let i = 0; i < puffCount; i++) {
    const face = i & 3;
    let px = cx;
    let py = cy;
    let vx = 0;
    let vy = 0;
    const outSpd = 7.0 + rng() * 11.0;
    const tanSpd = (rng() - 0.5) * 4.5;
    if (face === 0) {
      px = cx + (rng() * 2 - 1) * halfX;
      py = cy - ey - rng() * 1.4;
      vx = tanSpd;
      vy = -outSpd;
    } else if (face === 1) {
      px = cx + (rng() * 2 - 1) * halfX;
      py = cy + ey + rng() * 1.4;
      vx = tanSpd;
      vy = outSpd;
    } else if (face === 2) {
      px = cx - ex - rng() * 1.4;
      py = cy + (rng() * 2 - 1) * halfY;
      vx = -outSpd;
      vy = tanSpd;
    } else {
      px = cx + ex + rng() * 1.4;
      py = cy + (rng() * 2 - 1) * halfY;
      vx = outSpd;
      vy = tanSpd;
    }
    const tone = 0.55 + rng() * 0.17;
    puffs.push({
      pos: [px, py, Math.max(0.55, zEmit + (rng() - 0.4) * 2.6)],
      vel: [vx, vy, -0.3 + rng() * 3.0],
      radius: 1.2 + rng() * 1.3,
      growRate: 0.85 + rng() * 0.85,
      life: 3.2 + rng() * 2.0,
      density: 0.52 + rng() * 0.24,
      temp: 0.0,
      kind: FluidPuffKind.Dust,
      color: [tone * 1.05, tone, tone * 0.9],
    });
  }

  return { emitters, puffs };
}

/**
 * Per-building downward impact loads: what is falling fast onto a floor of this building, where a
 * floor still stands under it. "Under it" means a standing slab of that storey whose plan holds the
 * body's centre (to within `SLAB_REACH`), read from the building as it is now, so debris falling clear
 * of the building, or through a wing that has already gone, loads nothing.
 *
 * A floor is struck where a falling body has reached its slab top (within `CONTACT`). What lands on
 * it then is not only that body: a falling section is welded, and the storeys falling above the
 * contact (up to `STACK` above the slab, in the same or a neighbouring bay) land with it. Counting
 * only the bodies at the slab at the sampled instant let a 10-storey tower land on a 7-storey tier
 * at about 400 kN in all, against the 3,200 kN a storey needs to crush, and the tier stood.
 */
export function computeBuildingDownwardImpactLoads(
  bodiesData: Float32Array,
  bodyCount: number,
  entry: Pick<BuildingV2Entry, 'data' | 'sim'>,
  standingByStorey: Uint8Array,
): StoreyImpactLoad[] {
  const { storeys, storeyHeight, footprint, center, pieces } = entry.data;
  const standing = entry.sim.standing;
  const [cx, cy] = center;
  const halfX = footprint[0] * 0.5 + 1.2;
  const halfY = footprint[1] * 0.5 + 1.2;
  const SLAB_REACH = 0.3;
  const CONTACT = 1.35;
  const STACK = 4 * storeyHeight;
  const CELL = 6;
  let slabs: Array<number[] | undefined> | null = null; // per storey, x0 x1 y0 y1 of each standing slab
  const onFloor = (s: number, x: number, y: number): boolean => {
    const list = slabs![s];
    if (!list) return false;
    for (let k = 0; k < list.length; k += 4) {
      if (x >= list[k] && x <= list[k + 1] && y >= list[k + 2] && y <= list[k + 3]) return true;
    }
    return false;
  };
  const cellKey = (s: number, x: number, y: number): number => (s * 1024 + Math.floor((x - cx) / CELL) + 512) * 1024 + Math.floor((y - cy) / CELL) + 512;

  const falling: Array<{ s: number; x: number; y: number; forceKN: number; gap: number }> = [];
  const struck = new Set<number>();

  for (let i = 1; i < bodyCount; i++) {
    const off = i * BODY_STRIDE_FLOATS;
    const invMass = bodiesData[off + B_INV_MASS];
    if (!(invMass > 0)) continue;
    const vz = bodiesData[off + B_VEL_Z];
    if (vz > -4.2) continue;
    const px = bodiesData[off + B_POS_X];
    const py = bodiesData[off + B_POS_Y];
    if (Math.abs(px - cx) > halfX || Math.abs(py - cy) > halfY) continue;
    const pz = bodiesData[off + B_POS_Z];
    if (pz < 0.5 || pz > storeys * storeyHeight + STACK) continue;

    if (!slabs) {
      slabs = new Array(storeys);
      for (let k = 0; k < pieces.length; k++) {
        const p = pieces[k];
        if (p.kind !== 'slab' || standing[k] !== 1 || p.storey < 0 || p.storey >= storeys) continue;
        const list = (slabs[p.storey] ??= []);
        list.push(p.pos[0] - p.halfExtents[0] - SLAB_REACH, p.pos[0] + p.halfExtents[0] + SLAB_REACH, p.pos[1] - p.halfExtents[1] - SLAB_REACH, p.pos[1] + p.halfExtents[1] + SLAB_REACH);
      }
    }
    // the highest standing floor under the body at or below it
    let s = Math.min(storeys - 1, Math.floor((pz + CONTACT) / storeyHeight) - 1);
    const lowest = Math.max(0, Math.floor((pz - STACK) / storeyHeight) - 1);
    for (; s >= lowest; s--) {
      if (standingByStorey[s] === 1 && onFloor(s, px, py)) break;
    }
    if (s < lowest) continue;
    const gap = pz - (s + 1) * storeyHeight;
    if (gap < -CONTACT || gap > STACK) continue;
    const mass = Math.min(25, 1 / invMass);
    const forceKN = (mass * Math.abs(vz)) / 0.14;
    if (forceKN < 18) continue;
    falling.push({ s, x: px, y: py, forceKN, gap });
    if (gap <= CONTACT) struck.add(cellKey(s, px, py));
  }

  const loads: StoreyImpactLoad[] = [];
  for (const f of falling) {
    let landed = false;
    for (let dx = -CELL; dx <= CELL && !landed; dx += CELL) {
      for (let dy = -CELL; dy <= CELL && !landed; dy += CELL) {
        if (struck.has(cellKey(f.s, f.x + dx, f.y + dy))) landed = true;
      }
    }
    if (landed) loads.push({ storey: f.s, x: f.x, y: f.y, forceKN: f.forceKN });
  }
  return loads;
}

// ---------------------------------------------------------------------------
// WorldV2: Complete Physics v2 Engine behind src/world/api.ts
// ---------------------------------------------------------------------------

export class WorldV2 implements World {
  readonly district: District;
  readonly scene: THREE.Scene;
  readonly renderer: THREE.WebGPURenderer;
  readonly sun: THREE.Vector3;
  readonly adapter: World['adapter'];

  get glow(): WorldGlow {
    return this.v2Renderer.glow;
  }

  readonly districtV2: DistrictV2Data;
  readonly heightfield: DeformableHeightfield;
  readonly hulls: PackedHullLibrary;
  readonly v2Renderer: WorldV2Renderer;
  readonly solver: GpuAvbdSolver;
  readonly debrisSim: GpuDebrisSim;
  readonly fluidSim: GpuFluidSim;
  readonly blastManager: OccludedBlastManager;

  private readonly thermalBeams: ThermalBeamController[];
  private readonly fractureAttachments = new FractureAttachments();
  /** The beams' cuts: trenches, split members sagging, parted halves. */
  private readonly melt = new MeltCutter();
  private readonly groundScars: ThermalScar[] = [];
  private readonly allGlassPanes: GlassPaneState[] = [];
  private readonly destroyedBodies: Uint8Array;
  private readonly brokenPanes: Uint8Array;
  private readonly buildingDynamicActive: Uint8Array;
  private readonly buildingImpactCooldown: Int32Array;
  private readonly buildingIdleChecks: Int32Array;
  /** Sections standing for their beat, and when each building's cascade runs its next wave (Infinity: none). */
  private heldGroups: HeldGroup[] = [];
  private readonly cascadeDue: Float64Array;
  private readonly listeners: { [K in keyof WorldEvents]: Set<(e: WorldEvents[K]) => void> } = {
    pieceDestroyed: new Set(),
    storeyFailed: new Set(),
    buildingDown: new Set(),
    glassBroken: new Set(),
    carExploded: new Set(),
  };

  private cachedSolverStats: SolverStats;
  private initialSolverStats: SolverStats;
  private resetGeneration = 0;
  private cachedOccluders: DebrisObstacleBox[] = [];
  private exposedRebarCache: RebarSegment[] = [];
  private pressureQueue: QueuedPressurePane[] = [];
  /** The queue has had panes added since it was last put in order (latest first, so the due ones come off the end). */
  private pressureUnsorted = false;
  private activeCarWaves: ActiveCarWave[] = [];

  private dustOn: boolean;
  private simTime = 0;
  private acc = 0;
  private stepCount = 0;
  private damageDollars = 0;
  private glassBrokenCount = 0;
  private buildingsDownCount = 0;
  private peakLoose = 0;
  private fracturedPiecesCount = 0;
  private spawnedVoronoiChunksCount = 0;
  private compactedChunksCount = 0;
  private moundMaxZ = 0;
  private craterMinZ = 0;
  private cachedFloatingStanding = 0;

  private glassVersion = 1;
  private rebarVersion = 1;
  private occludersDirty = true;
  /** Where buildings were last damaged (x, y): the debris ledges go to the standing buildings nearest it. */
  private ledgeFocus?: [number, number];
  private glassDirty = true;
  private rebarDirty = false;
  private floatingDirty = false;
  /** Floating standing pieces by building, and the buildings damaged since: stats() re-audits only those (29 audits are ~5 ms). */
  private floatingByBuilding?: Int32Array;
  private floatingDirtyBuildings?: Set<number>;
  private streetPropsActive = false;
  private readonly heatedThisStep = new Set<number>();

  private statsReadCounter = 0;
  private statsReadInFlight = false;
  private impactReadCounter = 0;
  private impactReadInFlight = false;
  private autoCompactionCounter = 0;
  private compactionInFlight = false;
  private wakeEmitCounter = 0;
  private rngSeq = 1;
  /** The kit fragments as hull shapes, and which district body breaks into which set. */
  private readonly kitLib: KitHullLibrary = buildKitHullLibrary();
  private kitAssign!: KitFragmentAssignment;
  /** Per body: its vertical velocity at the last impact readback (ground-break.ts). */
  private readonly prevVz = new Float32Array(MAX_BODIES);
  /** Per body: its height at the last impact readback (NaN: not watched yet). */
  private readonly prevZ = new Float32Array(MAX_BODIES).fill(NaN);
  /** Impact readbacks keep running this many more checks after a building piece was released. */
  private groundWatch = 0;
  private groundBreaksCount = 0;
  /** Per body: 1 while it lies in the sweep grid as rubble at rest (entry `restingEntryBase + body`). */
  private readonly restingInGrid = new Uint8Array(MAX_BODIES);
  /** Per body: the building it came from, or -1 (a chunk keeps its parent's). */
  private readonly bodyBuilding = new Int16Array(MAX_BODIES).fill(-1);
  /** Loose bodies as the last readback had them (`shove`), and when each was last shoved (world time). */
  private looseMirror: LooseMirror = NO_LOOSE;
  private readonly shovedAt = new Float64Array(MAX_BODIES).fill(-Infinity);
  /** Readbacks keep running this many more steps after the solver last reported loose bodies (so the last to settle are seen). */
  private looseWatch = 0;
  /** GPU readbacks not yet acted on: `stepOnce` waits for them. */
  private readonly pendingReads = new Set<Promise<unknown>>();

  static async create(options: WorldOptions): Promise<WorldV2> {
    const seed = options.seed ?? 7;
    const districtV2 = generateDistrictV2(seed);
    const heightfield = new DeformableHeightfield({
      width: DISTRICT_V2_HEIGHTFIELD_RES,
      height: DISTRICT_V2_HEIGHTFIELD_RES,
      extent: DISTRICT_V2_HEIGHTFIELD_EXTENT,
    });
    // The 12 random hulls, then every authored kit fragment (destruction/kit-fragments.ts).
    const hulls = buildKitHullLibrary().hulls;
    const dust = options.dust ?? true;

    const v2Renderer = await WorldV2Renderer.create({
      canvas: options.canvas,
      hulls,
      heightfield,
      streets: districtV2.district.streets,
      extent: districtV2.district.extent,
      reflectionBuildings: districtV2.district.buildings,
      parkingLots: districtV2.parkingLots,
      maxBodies: MAX_BODIES,
      maxDebris: DEFAULT_MAX_DEBRIS,
      maxFluidPuffs: DEFAULT_MAX_FLUID_PUFFS,
      maxGlassPanes: Math.max(5120, districtV2.totalGlassPanes + 64),
      maxRebarSegments: 16_384,
      dust,
    });

    const solver = new GpuAvbdSolver({
      device: v2Renderer.device,
      bodyBuffer: v2Renderer.bodyBuffer,
      hulls,
      heightfield,
      config: {
        maxBodies: MAX_BODIES,
        maxBonds: MAX_BONDS,
        substeps: 2,
        iterations: options.iterations ?? 6,
        cellSize: 1.5,
        sleepLinearThreshold: 0.14,
        sleepAngularThreshold: 0.28,
        sleepTime: 0.5,
        heightfield: heightfield.config,
      },
    });

    const debrisSim = new GpuDebrisSim({
      device: v2Renderer.device,
      debrisBuffer: v2Renderer.debrisBuffer,
      maxDebris: DEFAULT_MAX_DEBRIS,
      heightfield,
      heightfieldBuffer: solver.heightfieldBuffer,
    });

    const fluidSim = new GpuFluidSim({
      device: v2Renderer.device,
      puffBuffer: v2Renderer.puffBuffer,
      config: {
        ...fluidDomainOf(districtV2.district.extent),
        nz: 48,
        minZ: -4,
        maxZ: 84,
        maxPuffs: DEFAULT_MAX_FLUID_PUFFS,
      },
      sunDir: [v2Renderer.sun.x, v2Renderer.sun.y, v2Renderer.sun.z],
    });

    const blastManager = new OccludedBlastManager();
    const world = new WorldV2(
      districtV2,
      heightfield,
      hulls,
      v2Renderer,
      solver,
      debrisSim,
      fluidSim,
      blastManager,
      dust,
    );

    // Load initial city bodies & bonds (0 legacy rehearsal blasts — starts at 0 idle GPU cost!)
    solver.reset(districtV2.bodies);
    solver.addBonds(districtV2.bonds);
    v2Renderer.setBodyCount(solver.bodyCount);
    v2Renderer.syncVehicles(districtV2.streetPropsBuild.carParts);
    v2Renderer.syncBuildingNumbers(districtV2);
    world.refreshObstaclesAndOccluders();
    world.syncRendererState();

    // One clean idle step to compile solver compute pipelines and populate initial SolverStats.
    solver.step(FIXED_DT);
    world.cachedSolverStats = await solver.readStats();
    world.initialSolverStats = world.cachedSolverStats;
    return world;
  }

  private constructor(
    districtV2: DistrictV2Data,
    heightfield: DeformableHeightfield,
    hulls: PackedHullLibrary,
    v2Renderer: WorldV2Renderer,
    solver: GpuAvbdSolver,
    debrisSim: GpuDebrisSim,
    fluidSim: GpuFluidSim,
    blastManager: OccludedBlastManager,
    dustOn: boolean,
  ) {
    this.districtV2 = districtV2;
    this.district = districtV2.district;
    this.heightfield = heightfield;
    this.hulls = hulls;
    this.v2Renderer = v2Renderer;
    this.scene = v2Renderer.scene;
    this.renderer = v2Renderer.renderer;
    this.sun = v2Renderer.sun.clone();
    this.adapter = v2Renderer.adapter;
    this.solver = solver;
    this.debrisSim = debrisSim;
    this.fluidSim = fluidSim;
    this.blastManager = blastManager;
    this.dustOn = dustOn;

    this.kitAssign = assignKitFragments(districtV2.buildings, districtV2.seed, districtV2.bodies.length);
    this.destroyedBodies = new Uint8Array(MAX_BODIES);
    this.bodyBuilding.set(districtV2.bodyToBuilding.subarray(0, Math.min(MAX_BODIES, districtV2.bodyToBuilding.length)));
    this.brokenPanes = new Uint8Array(districtV2.totalGlassPanes);
    this.buildingDynamicActive = new Uint8Array(districtV2.buildings.length);
    this.buildingImpactCooldown = new Int32Array(districtV2.buildings.length);
    this.buildingIdleChecks = new Int32Array(districtV2.buildings.length);
    this.cascadeDue = new Float64Array(districtV2.buildings.length).fill(Infinity);

    this.thermalBeams = districtV2.buildings.map(
      (b, idx) => new ThermalBeamController(b.bodyCount, (7771 + idx * 997) >>> 0),
    );

    // Build flat glass array referencing each building's live GlassPaneState objects (zero per-frame alloc)
    for (let b = 0; b < districtV2.buildings.length; b++) {
      const panes = districtV2.buildings[b].glass.panes;
      for (let i = 0; i < panes.length; i++) {
        this.allGlassPanes.push(panes[i]);
      }
    }

    this.cachedSolverStats = {
      bodyCount: districtV2.bodies.length,
      activeCount: 0,
      sleepingCount: districtV2.streetPropsBuild.bodies.length,
      staticCount: districtV2.totalBuildingBodies + 1,
      contactCount: 0,
      nanCount: 0,
      gpuPhysicsMs: 0,
      cpuStepMs: 0,
      stepCount: 0,
      bondCount: districtV2.bonds.length,
      activeBondCount: districtV2.bonds.length,
      brokenBondCount: 0,
      yieldedBondCount: 0,
    };

    this.initialSolverStats = this.cachedSolverStats;
    this.recomputeFloatingStanding();
  }

  // -------------------------------------------------------------------------
  // Event Subscription & Emission
  // -------------------------------------------------------------------------

  on<K extends keyof WorldEvents>(type: K, handler: (event: WorldEvents[K]) => void): () => void {
    const set = this.listeners[type];
    set.add(handler);
    return () => {
      set.delete(handler);
    };
  }

  private emit<K extends keyof WorldEvents>(type: K, event: WorldEvents[K]): void {
    const set = this.listeners[type];
    if (set.size === 0) return;
    for (const fn of set) fn(event);
  }

  // -------------------------------------------------------------------------
  // Internal Destruction, Fracture, Debris & Fluid Helpers
  // -------------------------------------------------------------------------

  private emitDebris(items: MicroDebrisSpawn[]): void {
    if (items.length > 0) {
      this.debrisSim.emit(items);
      this.v2Renderer.setDebrisCount(this.debrisSim.instanceCount);
    }
  }

  private emitFluid(emitters: FluidEmitter[], puffs: FluidPuffSpawn[]): void {
    if (!this.dustOn) return;
    if (emitters.length > 0) {
      this.fluidSim.injectEmitters(emitters);
    }
    if (puffs.length > 0) {
      this.fluidSim.emitPuffs(puffs);
    }
  }

  private markBodyDestroyed(globalBodyId: number, at?: Vec3): boolean {
    if (globalBodyId <= 0 || globalBodyId >= this.destroyedBodies.length) return false;
    if (this.destroyedBodies[globalBodyId] === 1) return false;
    this.destroyedBodies[globalBodyId] = 1;
    this.districtV2.sweepGrid.removeBody(globalBodyId);

    const bIdx = globalBodyId < this.districtV2.bodyToBuilding.length ? this.districtV2.bodyToBuilding[globalBodyId] : -1;
    const val = globalBodyId < this.districtV2.bodyToValue.length ? this.districtV2.bodyToValue[globalBodyId] : 0;
    this.damageDollars += val;

    let mat: MaterialName = 'concrete';
    let pos: Vec3 = at ? [at[0], at[1], at[2]] : [0, 0, 0];
    if (bIdx >= 0) {
      const localId = this.districtV2.bodyToLocal[globalBodyId];
      const p = this.districtV2.buildings[bIdx].data.pieces[localId];
      if (p) {
        mat = materialNameForPiece(p);
        if (!at) pos = [p.pos[0], p.pos[1], p.pos[2]];
      }
    } else if (this.districtV2.streetProps.getCarPart(globalBodyId)) {
      mat = 'vehicle';
    } else if (this.districtV2.streetProps.getPropPart(globalBodyId)) {
      mat = 'steel';
    }

    this.emit('pieceDestroyed', {
      piece: globalBodyId,
      value: val,
      material: mat,
      building: bIdx,
      at: pos,
    });
    return true;
  }

  private syncBuildingBrokenGlass(entry: BuildingV2Entry, cause: GlassCause): number {
    let newlyBroken = 0;
    const panes = entry.glass.panes;
    const dPanes = this.district.panes;
    for (let lp = 0; lp < panes.length; lp++) {
      const pane = panes[lp];
      if (pane.stage !== 'broken') continue;
      const gpId = entry.paneOffset + lp;
      if (this.brokenPanes[gpId] === 1) continue;
      this.brokenPanes[gpId] = 1;
      this.glassBrokenCount++;
      newlyBroken++;
      this.districtV2.sweepGrid.removePane(gpId);
      const val = dPanes[gpId]?.value ?? 1800;
      this.damageDollars += val;
      this.emit('glassBroken', {
        pane: gpId,
        value: val,
        building: entry.id,
        at: [pane.pos[0], pane.pos[1], pane.pos[2]],
        cause,
      });
    }
    if (newlyBroken > 0) {
      this.glassDirty = true;
    }
    return newlyBroken;
  }

  private checkBuildingDown(entry: BuildingV2Entry): void {
    if (entry.down) return;
    let standing = 0;
    const st = entry.sim.standing;
    for (let i = 0; i < st.length; i++) {
      if (st[i] === 1) standing++;
    }
    if (standing / Math.max(1, entry.bodyCount) < 0.25) {
      entry.down = true;
      this.buildingsDownCount++;
      this.emit('buildingDown', {
        building: entry.id,
        number: entry.spec.number,
        value: entry.value,
        at: [entry.spec.center[0], entry.spec.center[1], entry.hi[2] * 0.5],
      });
    }
  }

  /**
   * Add fracture chunks after every body there is. `parents[i]` is the body chunk i broke from: the
   * renderer draws an authored kit fragment with its parent's paint, wear and number.
   */
  private spawnVoronoiChunks(chunks: BodySpawn[], parents?: readonly number[]): number {
    if (chunks.length === 0) return 0;
    const room = Math.max(0, this.solver.maxBodies - this.solver.bodyCount);
    if (room <= 0) return 0;
    const toSpawn = chunks.length > room ? chunks.slice(0, room) : chunks;
    const first = this.solver.bodyCount;
    this.solver.addBodies(toSpawn);
    // (a chunk keeps its parent's building: a sweep that meets it at rest says where it came from)
    if (parents) for (let i = 0; i < toSpawn.length; i++) if (first + i < MAX_BODIES) this.bodyBuilding[first + i] = this.bodyBuilding[parents[i] ?? 0] ?? -1;
    if (parents) {
      const frags: { body: number; shapeId: number; parent: number; pos: [number, number, number] }[] = [];
      for (let i = 0; i < toSpawn.length; i++) {
        const shapeId = toSpawn[i].shapeId ?? 0;
        if (shapeId > this.hulls.genericCount) frags.push({ body: first + i, shapeId, parent: parents[i] ?? 0, pos: toSpawn[i].pos });
      }
      if (frags.length > 0) this.v2Renderer.addKitFragments(frags);
    }
    this.v2Renderer.setChunkParents(first, toSpawn.length, parents);
    this.v2Renderer.setBodyCount(this.solver.bodyCount);
    this.spawnedVoronoiChunksCount += toSpawn.length;
    return toSpawn.length;
  }

  /** The authored fragment set a district body breaks into, turned with it, or null. */
  private kitShapesFor(body: number): { shapes: readonly KitFragmentShape[]; nominal: [number, number, number] } | null {
    if (body < 0 || body >= this.kitAssign.node.length) return null;
    const n = this.kitAssign.node[body];
    if (n < 0) return null;
    const node = FRAGMENT_NODES[n];
    return { shapes: this.kitLib.sets[node][this.kitAssign.quarter[body]], nominal: FRAGMENT_LAYOUTS[node].nominal };
  }

  /** Break a piece: into its authored kit fragments if it has them, else the jittered grid. */
  private fractureAny(entry: BuildingV2Entry, localId: number, opts: FracturePieceOptions): FracturePieceResult {
    const p = entry.data.pieces[localId];
    const kit = this.kitShapesFor(entry.bodyOffset + localId);
    return kit ? fractureKitPiece(p, kit.shapes, kit.nominal, opts) : fracturePiece(p, opts);
  }

  /** A released, unbroken kit-fragment piece: it breaks if it lands hard (ground-break.ts). */
  private groundBreakable(body: number): boolean {
    if (body >= this.kitAssign.node.length || this.kitAssign.node[body] < 0) return false;
    const b = this.districtV2.bodyToBuilding[body];
    if (b < 0) return false;
    const entry = this.districtV2.buildings[b];
    const local = this.districtV2.bodyToLocal[body];
    return local >= 0 && entry.sim.fractured[local] === 0 && entry.sim.standing[local] === 0;
  }

  /** Break the pieces that landed hard into their fragments where they lie. */
  private applyGroundBreaks(breaks: readonly GroundBreak[]): void {
    const parked: number[] = [];
    const bonds: number[] = [];
    const chunks: BodySpawn[] = [];
    const parents: number[] = [];
    const debris: MicroDebrisSpawn[] = [];
    for (const g of breaks) {
      if (!this.groundBreakable(g.body)) continue;
      const kit = this.kitShapesFor(g.body);
      if (!kit) continue;
      const entry = this.districtV2.buildings[this.districtV2.bodyToBuilding[g.body]];
      const local = this.districtV2.bodyToLocal[g.body];
      const res = fractureKitPiece(entry.data.pieces[local], kit.shapes, kit.nominal, {
        impactCenter: g.pos,
        impactRadius: 1,
        strength: g.speed,
        mode: 'ground',
        seed: (++this.rngSeq * 4253 + g.body * 7) >>> 0,
        pose: { pos: g.pos, quat: g.quat, vel: g.vel, angVel: g.angVel },
      });
      for (const id of entry.sim.markPieceFractured(local, false)) bonds.push(entry.bondOffset + id);
      parked.push(g.body);
      for (const c of res.chunks) {
        chunks.push(c);
        parents.push(g.body);
      }
      for (const d of res.debris) debris.push(d);
      this.fracturedPiecesCount++;
      this.groundBreaksCount++;
    }
    if (parked.length === 0) return;
    if (bonds.length > 0) this.solver.breakBonds(bonds);
    this.solver.parkBodies(parked);
    this.spawnVoronoiChunks(chunks, parents);
    this.emitDebris(debris);
    this.occludersDirty = true;
  }

  private releaseUnsupportedChunks(entry: BuildingV2Entry): void {
    const patches = this.fractureAttachments.releaseUnsupported(entry.sim);
    if (entry.rebar.exposedCount > 0) this.rebarDirty = true;
    if (patches.length === 0) return;
    this.solver.setBodiesDynamic(patches);
    this.groundWatch = GROUND_BREAK.watchFrames;
  }

  private forceChunksDynamic(
    chunks: BodySpawn[],
    piece: HeroPieceMeta,
    impactCenter: Vec3,
    mode: 'blast' | 'impact' | 'ram',
    ramDir?: Vec3,
    ramSpeed = 65,
    exitConeSpread = 0.5,
  ): BodySpawn[] {
    const out: BodySpawn[] = new Array(chunks.length);
    for (let i = 0; i < chunks.length; i++) {
      const c = chunks[i];
      const isStatic = (c.flags ?? 0) & BodyFlag.Static;
      if (!isStatic && mode !== 'ram') {
        out[i] = c;
        continue;
      }

      const flags = ((c.flags ?? piece.flags) & ~(BodyFlag.Static | BodyFlag.Sleeping | BodyFlag.Parked)) >>> 0;
      let vel: Vec3;
      if (mode === 'ram' && ramDir) {
        vel = computeExitConeVelocity(
          c.pos,
          impactCenter,
          ramDir,
          ramSpeed,
          exitConeSpread,
          (++this.rngSeq * 7919 + i * 131) >>> 0,
        );
      } else {
        const dx = c.pos[0] - impactCenter[0];
        const dy = c.pos[1] - impactCenter[1];
        const dz = c.pos[2] - impactCenter[2];
        const d = Math.hypot(dx, dy, dz) || 1;
        const spd = mode === 'blast' ? 7.5 : 4.2;
        vel = [(dx / d) * spd, (dy / d) * spd, Math.max(-5.5, Math.min(4.0, (dz / d) * spd * 0.45 + 0.6))];
      }

      out[i] = {
        ...c,
        vel,
        angVel: c.angVel ?? [((i % 3) - 1) * 3.5, (((i + 1) % 3) - 1) * 3.5, (((i + 2) % 3) - 1) * 2.5],
        flags,
      };
    }
    return out;
  }

  /**
   * Maps a per-building local `HeroDamageResult` into global solver indices, optionally
   * Voronoi-fractures selected brittle pieces (with exit-cone spalling for rams), updates
   * glass, rebar, SweepGridV2, and emits WorldEvents.
   */
  private applyBuildingDamage(
    entry: BuildingV2Entry,
    res: HeroDamageResult,
    impactCenter: Vec3,
    opts: {
      impactRadius: number;
      strength: number;
      cause: GlassCause;
      mode: 'blast' | 'impact' | 'ram';
      maxFracture: number;
      ramDir?: Vec3;
      ramSpeed?: number;
      exitConeSpread?: number;
      preferLocalIds?: Set<number>;
    },
  ): { piecesCount: number; glassCount: number } {
    // A new hit on a section still standing for its beat sends it now.
    if (opts.impactRadius > 0) this.releaseHeldNear(entry, impactCenter, opts.impactRadius + 3);
    // Picked up by the next refreshObstaclesAndOccluders, which the damage itself asks for.
    this.ledgeFocus = [impactCenter[0], impactCenter[1]];
    (this.floatingDirtyBuildings ??= new Set()).add(entry.id);
    const globalBrokenBonds: number[] = [];
    for (let i = 0; i < res.brokenBondIds.length; i++) {
      globalBrokenBonds.push(entry.bondOffset + res.brokenBondIds[i]);
    }

    const parkedLocalSet = new Set<number>();
    const parkedGlobalList: number[] = [];
    const voronoiChunks: BodySpawn[] = [];
    const voronoiParents: number[] = [];
    const allDebris: MicroDebrisSpawn[] = [];

    // Select brittle concrete/facade/core-wall/partition pieces for Voronoi sub-fracture
    const fracTargets: number[] = [];
    if (opts.maxFracture > 0 && this.solver.bodyCount < this.solver.maxBodies - 256) {
      const candidates: Array<{ localId: number; dist2: number; preferred: boolean }> = [];
      for (let i = 0; i < res.dynamicPatches.length; i++) {
        const localId = res.dynamicPatches[i].index;
        if (entry.sim.fractured[localId] === 1) continue;
        const p = entry.data.pieces[localId];
        if (!p || (!canFracturePiece(p) && !this.kitShapesFor(entry.bodyOffset + localId))) continue;
        const dx = p.pos[0] - impactCenter[0];
        const dy = p.pos[1] - impactCenter[1];
        const dz = p.pos[2] - impactCenter[2];
        const d2 = dx * dx + dy * dy + dz * dz;
        const preferred = opts.preferLocalIds ? opts.preferLocalIds.has(localId) : d2 <= (opts.impactRadius + 3.5) ** 2;
        candidates.push({ localId, dist2: d2, preferred });
      }
      candidates.sort((a, b) => {
        if (a.preferred !== b.preferred) return a.preferred ? -1 : 1;
        return a.dist2 - b.dist2;
      });
      const limit = Math.min(opts.maxFracture, candidates.length);
      for (let i = 0; i < limit; i++) {
        fracTargets.push(candidates[i].localId);
      }
    }

    for (let i = 0; i < fracTargets.length; i++) {
      const localId = fracTargets[i];
      const p = entry.data.pieces[localId];
      const fracRes = this.fractureAny(entry, localId, {
        impactCenter,
        impactDir: opts.ramDir,
        impactRadius: opts.impactRadius,
        strength: opts.strength,
        hullCount: this.hulls.genericCount,
        seed: (++this.rngSeq * 6151 + localId * 197 + entry.id * 31) >>> 0,
        rebar: entry.rebar,
        mode: opts.mode === 'ram' ? 'impact' : opts.mode,
      });

      // (a released concrete column breaking into its fragments takes its element with it)
      const extraBroken = entry.sim.markPieceFractured(localId, p.kind === 'steel-column');
      for (let k = 0; k < extraBroken.length; k++) {
        globalBrokenBonds.push(entry.bondOffset + extraBroken[k]);
      }

      parkedLocalSet.add(localId);
      const globalId = entry.bodyOffset + localId;
      parkedGlobalList.push(globalId);
      this.fracturedPiecesCount++;

      const dynChunks = this.forceChunksDynamic(
        fracRes.chunks,
        p,
        impactCenter,
        opts.mode,
        opts.ramDir,
        opts.ramSpeed,
        opts.exitConeSpread,
      );
      for (let k = 0; k < dynChunks.length; k++) {
        voronoiChunks.push(dynChunks[k]);
        voronoiParents.push(globalId);
      }
      for (let k = 0; k < fracRes.debris.length; k++) allDebris.push(fracRes.debris[k]);
      if (fracRes.exposedRebarCount > 0) {
        this.rebarDirty = true;
      }
    }

    if (globalBrokenBonds.length > 0) {
      this.solver.breakBonds(globalBrokenBonds);
    }
    if (parkedGlobalList.length > 0) {
      this.solver.parkBodies(parkedGlobalList);
    }

    // Offset remaining dynamic patches from local -> global body index
    const globalPatches: DynamicBodyPatch[] = [];
    const releasedLocalIds: number[] = [];
    let piecesCount = 0;

    for (let i = 0; i < res.dynamicPatches.length; i++) {
      const patch = res.dynamicPatches[i];
      const localId = patch.index;
      const globalId = entry.bodyOffset + localId;
      releasedLocalIds.push(localId);

      if (this.markBodyDestroyed(globalId)) {
        piecesCount++;
      }

      if (parkedLocalSet.has(localId)) continue;

      let vel = patch.vel;
      if (opts.mode === 'ram' && opts.ramDir && opts.preferLocalIds?.has(localId)) {
        // Punch non-fractured steel/roof pieces cleanly along ram direction
        const spd = clamp((opts.ramSpeed ?? 60) * 0.28, 7, 22);
        vel = [
          opts.ramDir[0] * spd + (vel ? vel[0] * 0.3 : 0),
          opts.ramDir[1] * spd + (vel ? vel[1] * 0.3 : 0),
          clamp(opts.ramDir[2] * spd + 1.5, -8, 10),
        ];
      }

      globalPatches.push({
        ...patch,
        index: globalId,
        vel,
      });
    }

    if (globalPatches.length > 0) {
      this.solver.setBodiesDynamic(globalPatches);
      this.groundWatch = GROUND_BREAK.watchFrames;
    }
    if (voronoiChunks.length > 0) {
      this.spawnVoronoiChunks(voronoiChunks, voronoiParents);
    }
    this.releaseUnsupportedChunks(entry);

    this.solver.wakeBox(res.wakeVolume);

    // Glass hosted on released pieces + frame distortion cracking on stressed storeys
    if (releasedLocalIds.length > 0) {
      const hostDebris = entry.glass.applyHostDestroyed(releasedLocalIds, opts.ramDir);
      for (let k = 0; k < hostDebris.length; k++) allDebris.push(hostDebris[k]);
    }
    const stressed = entry.sim.getStressedStoreys(0.5);
    if (stressed.size > 0) {
      const distDebris = entry.glass.applyFrameDistortion(stressed, 0.72);
      for (let k = 0; k < distDebris.length; k++) allDebris.push(distDebris[k]);
      this.glassDirty = true;
    }

    const glassCount = this.syncBuildingBrokenGlass(entry, opts.cause);
    this.emitDebris(allDebris);

    if (globalPatches.length > 0 || parkedGlobalList.length > 0) {
      this.buildingDynamicActive[entry.id] = 1;
      this.buildingIdleChecks[entry.id] = 0;
      this.occludersDirty = true;
      this.floatingDirty = true;
      (this.floatingDirtyBuildings ??= new Set()).add(entry.id);
      this.checkBuildingDown(entry);
    }

    if (res.held && res.held.length > 0) {
      let last = 0;
      for (const release of res.held) {
        this.heldGroups.push({
          building: entry.id,
          due: this.simTime + release.delay,
          glassDue: this.simTime + release.delay * 0.45,
          glassDone: false,
          release,
          at: [impactCenter[0], impactCenter[1], impactCenter[2]],
        });
        last = Math.max(last, release.delay);
      }
      // the failure walks on once the beat is over
      this.cascadeDue[entry.id] = this.simTime + last + CASCADE_WAVE_SECONDS;
    }

    return { piecesCount, glassCount };
  }

  /**
   * The beat (AGENTS.md: "A building stands for a beat after it is hit, then goes: glass first").
   * Each held section's windows go a little before it does; then it is released as it would have
   * been at the hit, its internal welds live. Once a building's beat is over its cascade runs on, a
   * stress wave every CASCADE_WAVE_SECONDS, until a wave finds nothing more to fail.
   */
  private tickCollapse(): void {
    for (let i = 0; i < this.heldGroups.length; ) {
      const h = this.heldGroups[i];
      if (!h.glassDone && this.simTime >= h.glassDue) this.breakHeldGlass(h);
      if (this.simTime >= h.due) {
        this.heldGroups.splice(i, 1);
        this.releaseHeld(h);
        continue;
      }
      i++;
    }
    for (let b = 0; b < this.cascadeDue.length; b++) {
      if (!(this.simTime >= this.cascadeDue[b])) continue;
      const entry = this.districtV2.buildings[b];
      const res = entry.sim.continueCascade();
      if (!res) {
        this.cascadeDue[b] = Infinity;
        continue;
      }
      this.cascadeDue[b] = this.simTime + CASCADE_WAVE_SECONDS;
      const w = res.wakeVolume;
      this.applyBuildingDamage(entry, res, [(w.minX + w.maxX) / 2, (w.minY + w.maxY) / 2, (w.minZ + w.maxZ) / 2], {
        impactRadius: 0,
        strength: 10,
        cause: 'collapse',
        mode: 'impact',
        maxFracture: 4,
      });
    }
  }

  private breakHeldGlass(h: HeldGroup): void {
    h.glassDone = true;
    const entry = this.districtV2.buildings[h.building];
    const debris = entry.glass.applyHostDestroyed(h.release.patches.map((p) => p.index));
    this.syncBuildingBrokenGlass(entry, 'collapse');
    this.emitDebris(debris);
  }

  private releaseHeld(h: HeldGroup): void {
    if (!h.glassDone) this.breakHeldGlass(h);
    const entry = this.districtV2.buildings[h.building];
    const res: HeroDamageResult = {
      dynamicPatches: h.release.patches,
      brokenBondIds: [],
      removedCount: 0,
      failedElementsCount: 0,
      yieldingElementsCount: 0,
      detachedCount: h.release.patches.length,
      stressSolveMs: 0,
      wakeVolume: h.release.wakeVolume,
    };
    this.applyBuildingDamage(entry, res, h.at, { impactRadius: 0, strength: 0, cause: 'collapse', mode: 'impact', maxFracture: 0 });
  }

  /** Sends at once every held section of this building with a piece within `reach` of `at`. */
  private releaseHeldNear(entry: BuildingV2Entry, at: Vec3, reach: number): void {
    if (this.heldGroups.length === 0) return;
    const r2 = reach * reach;
    const pieces = entry.data.pieces;
    for (let i = 0; i < this.heldGroups.length; ) {
      const h = this.heldGroups[i];
      let hit = false;
      if (h.building === entry.id) {
        for (const patch of h.release.patches) {
          const pos = pieces[patch.index].pos;
          const dx = pos[0] - at[0];
          const dy = pos[1] - at[1];
          const dz = pos[2] - at[2];
          if (dx * dx + dy * dy + dz * dz <= r2) {
            hit = true;
            break;
          }
        }
      }
      if (hit) {
        this.heldGroups.splice(i, 1);
        this.releaseHeld(h);
        continue;
      }
      i++;
    }
  }

  private applyStreetInteraction(res: StreetInteractionResult): void {
    if (res.brokenBondIds.length > 0) {
      this.solver.breakBonds(res.brokenBondIds);
    }
    if (res.flagSets.length > 0) {
      this.solver.markBodiesFlags(res.flagSets);
    }
    if (res.crushPatches.length > 0) {
      this.solver.scaleBodyHalfExtents(
        res.crushPatches.map((cp) => ({ index: cp.bodyId, halfExtents: cp.newHalfExtents })),
      );
    }
    if (res.dynamicPatches.length > 0) {
      this.solver.setBodiesDynamic(res.dynamicPatches);
      this.groundWatch = GROUND_BREAK.watchFrames;
      for (const p of res.dynamicPatches) {
        this.districtV2.sweepGrid.removeBody(p.index);
      }
      this.streetPropsActive = true;
    }
    if (res.debris.length > 0) {
      this.emitDebris(res.debris);
    }
    if (res.fluidEmitters.length > 0 || res.fluidPuffs.length > 0) {
      this.emitFluid(res.fluidEmitters, res.fluidPuffs);
    }
    if (res.carsIgnited.length > 0 || res.carsCrushed.length > 0 || res.propsBent.length > 0) {
      this.streetPropsActive = true;
    }
  }

  private refreshObstaclesAndOccluders(): void {
    this.occludersDirty = false;
    const fluidBoxes: DebrisObstacleBox[] = [];

    for (let b = 0; b < this.districtV2.buildings.length; b++) {
      const entry = this.districtV2.buildings[b];
      // Add whole-building core/envelope AABB for fast city-wide blast occlusion & fluid wrapping
      const st = entry.sim.standing;
      let minX = Infinity, minY = Infinity, minZ = Infinity;
      let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
      const pieces = entry.data.pieces;
      for (let i = 0; i < pieces.length; i++) {
        if (st[i] !== 1) continue;
        const p = pieces[i];
        if (p.kind !== 'core-wall' && p.kind !== 'facade' && p.kind !== 'slab') continue;
        const x0 = p.pos[0] - p.halfExtents[0];
        const y0 = p.pos[1] - p.halfExtents[1];
        const z0 = p.pos[2] - p.halfExtents[2];
        const x1 = p.pos[0] + p.halfExtents[0];
        const y1 = p.pos[1] + p.halfExtents[1];
        const z1 = p.pos[2] + p.halfExtents[2];
        if (x0 < minX) minX = x0;
        if (y0 < minY) minY = y0;
        if (z0 < minZ) minZ = z0;
        if (x1 > maxX) maxX = x1;
        if (y1 > maxY) maxY = y1;
        if (z1 > maxZ) maxZ = z1;
      }
      if (Number.isFinite(minX) && maxX > minX && maxY > minY && maxZ > minZ) {
        const box: DebrisObstacleBox = { minX, minY, minZ, maxX, maxY, maxZ };
        this.v2Renderer.reflectionBuildings.setBounds(b, box);
        if (!entry.down) fluidBoxes.push(box);
      } else {
        this.v2Renderer.reflectionBuildings.setBounds(b);
      }
    }

    this.cachedOccluders = fluidBoxes;
    this.fluidSim.setObstacleBoxes(fluidBoxes);
    // 64 ledge boxes are shared round-robin between the buildings given. Across all 29 that is two
    // floors each; the LEDGE_BUILDINGS standing nearest the last damage get six or seven.
    const [fx, fy] = this.ledgeFocus ?? [0, 0];
    const near = this.districtV2.buildings
      .filter((entry) => !entry.down)
      .map((entry) => ({ entry, d: Math.hypot((entry.lo[0] + entry.hi[0]) / 2 - fx, (entry.lo[1] + entry.hi[1]) / 2 - fy) }))
      .sort((a, b) => a.d - b.d || a.entry.id - b.entry.id)
      .slice(0, LEDGE_BUILDINGS)
      .map((n) => n.entry.sim);
    this.debrisSim.setObstacles(buildStandingSlabLedges(near));
  }

  private recomputeFloatingStanding(full = false): void {
    const buildings = this.districtV2.buildings;
    const dirty = this.floatingDirtyBuildings;
    let counts = this.floatingByBuilding;
    if (full || !counts || counts.length !== buildings.length || !dirty || dirty.size === 0) {
      counts = this.floatingByBuilding = new Int32Array(buildings.length);
      for (let b = 0; b < buildings.length; b++) counts[b] = buildings[b].sim.auditStandingSupport().floatingStandingPieces;
    } else {
      for (const b of dirty) counts[b] = buildings[b].sim.auditStandingSupport().floatingStandingPieces;
    }
    dirty?.clear();
    let total = 0;
    for (let b = 0; b < counts.length; b++) total += counts[b];
    this.cachedFloatingStanding = total;
    this.floatingDirty = false;
  }

  private collectExposedRebar(): void {
    const out: RebarSegment[] = [];
    for (let b = 0; b < this.districtV2.buildings.length; b++) {
      const entry = this.districtV2.buildings[b];
      const segs = this.fractureAttachments.getVisibleRebar(entry.sim, entry.rebar);
      for (let i = 0; i < segs.length; i++) {
        out.push(segs[i]);
      }
    }
    this.exposedRebarCache = out;
    this.rebarVersion++;
    this.rebarDirty = false;
  }

  private collectActiveScars(): ThermalScar[] {
    const out: ThermalScar[] = [];
    for (let i = 0; i < this.groundScars.length; i++) {
      out.push(this.groundScars[i]);
    }
    for (let b = 0; b < this.thermalBeams.length; b++) {
      const scars = this.thermalBeams[b].scars;
      for (let i = 0; i < scars.length; i++) {
        if (this.fractureAttachments.supportsScar(this.districtV2.buildings[b].sim, scars[i])) out.push(scars[i]);
      }
    }
    return out;
  }

  private addGroundScar(pos: Vec3, normal: Vec3, radius = 0.85): void {
    for (let i = 0; i < this.groundScars.length; i++) {
      const s = this.groundScars[i];
      if (
        (s.pos[0] - pos[0]) ** 2 + (s.pos[1] - pos[1]) ** 2 + (s.pos[2] - pos[2]) ** 2 <
        0.5 * 0.5
      ) {
        s.heat = 1.0;
        s.age = 0;
        s.radius = Math.max(s.radius, radius);
        return;
      }
    }
    const scar: ThermalScar = {
      pos: [pos[0], pos[1], pos[2]],
      normal: [normal[0], normal[1], normal[2]],
      radius,
      heat: 1.0,
      age: 0,
    };
    if (this.groundScars.length < 32) {
      this.groundScars.push(scar);
    } else {
      let oldest = 0;
      for (let i = 1; i < this.groundScars.length; i++) {
        if (this.groundScars[i].age > this.groundScars[oldest].age) oldest = i;
      }
      this.groundScars[oldest] = scar;
    }
  }

  private syncRendererState(): void {
    if (this.occludersDirty) {
      this.refreshObstaclesAndOccluders();
    }
    this.v2Renderer.syncHeightfield(this.heightfield);
    if (this.glassDirty) {
      this.glassVersion++;
      this.v2Renderer.syncGlass(this.allGlassPanes, this.glassVersion);
      this.glassDirty = false;
    }
    if (this.rebarDirty) {
      this.collectExposedRebar();
      this.v2Renderer.syncRebar(this.exposedRebarCache, this.rebarVersion);
    }
    this.v2Renderer.syncScars(this.collectActiveScars());
    this.v2Renderer.syncMelt(this.melt.marks(), this.melt.version, this.simTime);
    this.v2Renderer.syncExplosionLights(this.blastManager.getActiveLights());
  }

  // -------------------------------------------------------------------------
  // Public World API: Damage Calls
  // -------------------------------------------------------------------------

  blast(at: Vec3, radius: number, power = 1): DamageReport {
    const safeRadius = Math.max(1.0, radius);
    const strength = Math.max(10, power * 18);
    const touchedBuildings = new Set<number>();
    let totalPieces = 0;
    let totalGlass = 0;

    const glassReach = safeRadius * 3.5;
    const glassReachSq = glassReach * glassReach;
    const blastReachSq = (safeRadius * 1.25) ** 2;

    for (let b = 0; b < this.districtV2.buildings.length; b++) {
      const entry = this.districtV2.buildings[b];
      const d2 = pointToAabbDistSq(at, entry.lo, entry.hi);
      if (d2 > glassReachSq) continue;

      if (d2 <= blastReachSq) {
        const res = entry.sim.applyBlast(at, safeRadius, strength);
        if (res.dynamicPatches.length > 0 || res.brokenBondIds.length > 0) {
          touchedBuildings.add(b);
          const applied = this.applyBuildingDamage(entry, res, at, {
            impactRadius: safeRadius,
            strength,
            cause: 'blast',
            mode: 'blast',
            maxFracture: 14,
          });
          totalPieces += applied.piecesCount;
          totalGlass += applied.glassCount;
        }
      }

      const glassVersion = entry.glass.version;
      this.emitDebris(entry.glass.applyBlastShock(at, safeRadius, strength));
      if (entry.glass.version !== glassVersion) this.glassDirty = true;
      totalGlass += this.syncBuildingBrokenGlass(entry, 'blast');
    }

    // Apply GPU impulse to loose rubble & cars
    this.solver.applyBlast({
      center: at,
      radius: safeRadius * 1.35,
      strength,
      upwardBias: 0.45,
    });

    // Occluded expanding shockwave + fireball / pyroclastic dust clouds
    if (this.occludersDirty) this.refreshObstaclesAndOccluders();
    const waveRes = this.blastManager.triggerWave({
      center: at,
      radius: safeRadius,
      strength,
      occluders: this.cachedOccluders,
      kind: 'blast',
    });
    this.emitFluid(waveRes.fluidEmitters, waveRes.fluidPuffs);

    const pyro = buildPyroclasticBurst(
      at,
      safeRadius,
      strength,
      (++this.rngSeq * 3571 + Math.round(at[2] * 19)) >>> 0,
      clamp(Math.round(safeRadius * 11 + 40), 70, 160),
      true,
    );
    this.emitFluid(pyro.emitters, pyro.puffs);

    // Multi-part cars & bending lamp posts
    const occFn = (target: Vec3) => computeWallOcclusion(at, target, this.cachedOccluders);
    // (a blast sets off only a car it lands on or right beside: cars-props.ts CAR_RULES.directBlast)
    const streetRes = this.districtV2.streetProps.applyBlastToCarsAndProps(at, safeRadius, strength, occFn, undefined, undefined, { ignite: 'direct' });
    this.applyStreetInteraction(streetRes);

    return {
      pieces: totalPieces,
      glass: totalGlass,
      buildings: Array.from(touchedBuildings),
    };
  }

  tube(from: Vec3, to: Vec3, radius: number, speed: number): DamageReport {
    const safeRadius = Math.max(0.5, radius);
    const dir = normalize3([to[0] - from[0], to[1] - from[1], to[2] - from[2]], [1, 0, 0]);
    const hitKinds: HeroElementKind[] = [];
    const touchedBuildings = new Set<number>();
    let totalPieces = 0;
    let totalGlass = 0;

    // 1. Collect all struck pieces & panes per building first so we compute unified material ram response
    const perBuildingHits: Array<{
      entry: BuildingV2Entry;
      localIds: number[];
      localOnChord: Vec3[];
      paneIds: number[];
      structuralIds: number[];
    }> = [];

    for (let b = 0; b < this.districtV2.buildings.length; b++) {
      const entry = this.districtV2.buildings[b];
      if (!segmentIntersectsInflatedAabb(from, to, entry.lo, entry.hi, safeRadius * 2.0 + 1.5)) {
        continue;
      }

      const localIds: number[] = [];
      const localOnChord: Vec3[] = [];
      const structuralIds: number[] = [];
      const pieces = entry.data.pieces;
      const st = entry.sim.standing;

      for (let i = 0; i < pieces.length; i++) {
        if (st[i] !== 1) continue;
        const p = pieces[i];
        const q = segmentToBoxDist(from, to, p.pos, p.halfExtents);
        if (q.dist <= safeRadius + 0.15) {
          localIds.push(i);
          localOnChord.push(q.onChord);
          hitKinds.push(p.kind);
          if (p.structural || p.kind === 'slab') structuralIds.push(i);
        }
      }

      const paneIds: number[] = [];
      const panes = entry.glass.panes;
      const glassRad = safeRadius * 1.65 + 0.85;
      for (let lp = 0; lp < panes.length; lp++) {
        const pane = panes[lp];
        if (pane.stage === 'broken') continue;
        const hx = Math.abs(pane.right[0]) * pane.halfWidth + Math.abs(pane.normal[0]) * 0.08;
        const hy = Math.abs(pane.right[1]) * pane.halfWidth + Math.abs(pane.normal[1]) * 0.08;
        const hz = pane.halfHeight;
        const q = segmentToBoxDist(from, to, pane.pos, [hx, hy, hz]);
        if (q.dist <= glassRad) {
          paneIds.push(lp);
        }
      }

      if (localIds.length > 0 || paneIds.length > 0) {
        perBuildingHits.push({ entry, localIds, localOnChord, paneIds, structuralIds });
      }
    }

    const response = computeMaterialRamResponse(hitKinds);
    const ramStrength = clamp(speed * 0.34, 12, 28);

    // 2. Apply material-specific Voronoi chipping, directional exit-cone spalling, rebar exposure & 6-DOF stress
    for (let h = 0; h < perBuildingHits.length; h++) {
      const { entry, localIds, localOnChord, paneIds, structuralIds } = perBuildingHits[h];
      touchedBuildings.add(entry.id);

      // Shatter struck glass panes with directional shards
      const glassDebris: MicroDebrisSpawn[] = [];
      for (let i = 0; i < paneIds.length; i++) {
        const shards = entry.glass.shatterPane(paneIds[i], dir);
        for (let k = 0; k < shards.length; k++) glassDebris.push(shards[k]);
      }
      if (glassDebris.length > 0) {
        this.emitDebris(glassDebris);
        this.glassDirty = true;
      }
      totalGlass += this.syncBuildingBrokenGlass(entry, 'tube');

      if (localIds.length === 0) continue;

      // Compute centroid of struck pieces in this building
      let cx = 0, cy = 0, cz = 0;
      for (let i = 0; i < localIds.length; i++) {
        const p = entry.data.pieces[localIds[i]];
        cx += p.pos[0];
        cy += p.pos[1];
        cz += p.pos[2];
      }
      cx /= localIds.length;
      cy /= localIds.length;
      cz /= localIds.length;
      const impactCenter: Vec3 = [cx, cy, cz];
      const hitSet = new Set<number>(localIds);

      if (structuralIds.length > 0) {
        // Compute tight bounding sphere around struck pieces so 6-DOF stress solves accurately
        let maxR = safeRadius + 0.8;
        for (let i = 0; i < localIds.length; i++) {
          const p = entry.data.pieces[localIds[i]];
          const d = Math.hypot(p.pos[0] - cx, p.pos[1] - cy, p.pos[2] - cz);
          if (d + 0.6 > maxR) maxR = Math.min(safeRadius * 2.8, d + 0.6);
        }
        const res = entry.sim.applyBlast(impactCenter, maxR, ramStrength, hitSet);
        if (res.dynamicPatches.length > 0 || res.brokenBondIds.length > 0) {
          const applied = this.applyBuildingDamage(entry, res, impactCenter, {
            impactRadius: Math.max(safeRadius * 1.4, maxR),
            strength: ramStrength,
            cause: 'tube',
            mode: 'ram',
            maxFracture: 14,
            ramDir: dir,
            ramSpeed: speed,
            exitConeSpread: response.exitConeSpread,
            preferLocalIds: hitSet,
          });
          totalPieces += applied.piecesCount;
          totalGlass += applied.glassCount;
        }
      }

      // Ensure any directly struck brittle/non-structural pieces still standing are fractured & punched out!
      const extraBrokenBonds: number[] = [];
      const extraParked: number[] = [];
      const extraDynamic: DynamicBodyPatch[] = [];
      const extraVoronoi: BodySpawn[] = [];
      const extraParents: number[] = [];
      const extraDebris: MicroDebrisSpawn[] = [];
      const extraReleasedLocal: number[] = [];

      for (let i = 0; i < localIds.length; i++) {
        const localId = localIds[i];
        if (entry.sim.standing[localId] !== 1) continue;
        const p = entry.data.pieces[localId];
        const onChord = localOnChord[i];
        const globalId = entry.bodyOffset + localId;

        if (canFracturePiece(p) && entry.sim.fractured[localId] === 0 && this.solver.bodyCount + extraVoronoi.length < this.solver.maxBodies - 128) {
          const fracRes = this.fractureAny(entry, localId, {
            impactCenter: onChord,
            impactDir: dir,
            impactRadius: safeRadius * 1.5,
            strength: ramStrength,
            hullCount: this.hulls.genericCount,
            seed: (++this.rngSeq * 7127 + localId * 131 + entry.id * 17) >>> 0,
            rebar: entry.rebar,
            mode: 'impact',
          });
          const broken = entry.sim.markPieceFractured(localId, false);
          for (let k = 0; k < broken.length; k++) extraBrokenBonds.push(entry.bondOffset + broken[k]);
          extraParked.push(globalId);
          this.fracturedPiecesCount++;

          const dynChunks = this.forceChunksDynamic(
            fracRes.chunks,
            p,
            onChord,
            'ram',
            dir,
            speed,
            response.exitConeSpread,
          );
          for (let k = 0; k < dynChunks.length; k++) {
            extraVoronoi.push(dynChunks[k]);
            extraParents.push(globalId);
          }
          for (let k = 0; k < fracRes.debris.length; k++) extraDebris.push(fracRes.debris[k]);
          if (fracRes.exposedRebarCount > 0) this.rebarDirty = true;
        } else {
          // Non-fracturable piece (roof-unit / steel): break bonds & launch forward in exit cone
          const broken = entry.sim.markPieceFractured(localId, p.structural);
          for (let k = 0; k < broken.length; k++) extraBrokenBonds.push(entry.bondOffset + broken[k]);
          const exitVel = computeExitConeVelocity(
            p.pos,
            onChord,
            dir,
            speed,
            response.exitConeSpread,
            (++this.rngSeq * 5381 + localId) >>> 0,
          );
          extraDynamic.push({
            index: globalId,
            mass: p.dynamicMass,
            halfExtents: p.halfExtents,
            shapeId: p.shapeId,
            vel: exitVel,
            angVel: [(i % 3 - 1) * 3, ((i + 1) % 3 - 1) * 3, 2],
            flags: p.flags & ~(BodyFlag.Static | BodyFlag.Sleeping),
          });
        }

        extraReleasedLocal.push(localId);
        if (this.markBodyDestroyed(globalId, onChord)) {
          totalPieces++;
        }
      }

      if (extraBrokenBonds.length > 0) this.solver.breakBonds(extraBrokenBonds);
      if (extraParked.length > 0) this.solver.parkBodies(extraParked);
      if (extraDynamic.length > 0) this.solver.setBodiesDynamic(extraDynamic);
      if (extraDynamic.length > 0 || extraVoronoi.length > 0) this.groundWatch = GROUND_BREAK.watchFrames;
      if (extraVoronoi.length > 0) this.spawnVoronoiChunks(extraVoronoi, extraParents);
      this.releaseUnsupportedChunks(entry);

      if (extraReleasedLocal.length > 0) {
        const hostDebris = entry.glass.applyHostDestroyed(extraReleasedLocal, dir);
        for (let k = 0; k < hostDebris.length; k++) extraDebris.push(hostDebris[k]);
        totalGlass += this.syncBuildingBrokenGlass(entry, 'tube');
        this.buildingDynamicActive[entry.id] = 1;
        this.occludersDirty = true;
        this.floatingDirty = true;
        (this.floatingDirtyBuildings ??= new Set()).add(entry.id);
        this.checkBuildingDown(entry);
      }

      if (extraDebris.length > 0) {
        this.emitDebris(extraDebris);
      }
    }

    // 3. Street cars & lamp posts along the ram segment, each struck where the segment passes
    // nearest it (not round its midpoint, which missed things near either end). A ram never sets
    // a car off: it crumples it and throws it along her way (cars-props.ts CAR_RULES).
    const carRes = this.districtV2.streetProps.ramCars(from, to, safeRadius, speed);
    if (carRes.carsCrushed.length > 0) {
      this.applyStreetInteraction(carRes);
      totalPieces += carRes.carsCrushed.length;
    }
    for (const lp of this.districtV2.streetProps.props) {
      const probe: Vec3 = [lp.basePos[0], lp.basePos[1], 3.2];
      const near = segmentDistance(probe, from, to);
      if (near.d > safeRadius + 2.2) continue;
      const at: Vec3 = [from[0] + (to[0] - from[0]) * near.t, from[1] + (to[1] - from[1]) * near.t, from[2] + (to[2] - from[2]) * near.t];
      const lampRes = this.districtV2.streetProps.applyBlastToCarsAndProps(at, safeRadius + 2.5, clamp(speed * 0.35, 10, 24), undefined, undefined, undefined, { cars: false });
      this.applyStreetInteraction(lampRes);
      if (lampRes.dynamicPatches.length > 0) totalPieces++;
    }

    // 4. Directional exit-cone concrete chips & billowing dust wake
    if (totalPieces > 0 || totalGlass > 0) {
      // (small chips of broken precast: CHIP_FRACTURE_TONE, half as many as before, which read as confetti)
      const chipCount = clamp(10 + totalPieces * 3, 10, 36);
      const exitChips = generateImpactChips(
        to,
        dir,
        chipCount,
        CHIP_FRACTURE_TONE,
        clamp(speed * 0.28, 8, 22),
        (++this.rngSeq * 2971) >>> 0,
      );
      this.emitDebris(exitChips);

      const wake = buildRamDustWake(
        from,
        to,
        dir,
        speed,
        response.exitConeSpread,
        (++this.rngSeq * 4129) >>> 0,
        clamp(42 + totalPieces * 10, 42, 130),
      );
      this.emitFluid(wake.emitters, wake.puffs);
    }

    return {
      pieces: totalPieces,
      glass: totalGlass,
      buildings: Array.from(touchedBuildings),
      resistance: response.resistance,
      hitstop: response.hitstop,
    };
  }

  groundShock(at: Vec3, radius: number, power = 1): DamageReport {
    const safeRadius = Math.max(2.0, radius);
    const strength = Math.max(14, power * 21);
    const cx = at[0];
    const cy = at[1];
    const groundAt: Vec3 = [cx, cy, this.heightfield.sampleHeight(cx, cy) + 0.6];

    // 1. Physically carve a real 3D crater into DeformableHeightfield (depth 1.8..4.5 m)
    const depth = clamp(1.8 + safeRadius * 0.14 + power * 0.72, 1.8, 4.5);
    const crater = this.heightfield.carveCrater(cx, cy, safeRadius, depth, {
      hullTemplates: this.hulls.templates.slice(0, this.hulls.genericCount),
      slabCount: clamp(Math.round(safeRadius * 2.6), 18, 36),
    });
    if (crater.minZ < this.craterMinZ) {
      this.craterMinZ = crater.minZ;
    }
    this.solver.uploadHeightfield(this.heightfield);
    this.v2Renderer.syncHeightfield(this.heightfield);

    const [minX, minY, maxX, maxY] = crater.dirtyBounds;
    if (maxX > minX && maxY > minY) {
      this.solver.wakeBox({
        minX: minX - 3.0,
        minY: minY - 3.0,
        minZ: Math.min(-12, crater.minZ - 3),
        maxX: maxX + 3.0,
        maxY: maxY + 3.0,
        maxZ: 100,
      });
    }

    const gravelSeed = (++this.rngSeq * 9901 + Math.round(cx * 31 + cy * 57)) >>> 0;
    this.emitDebris(buildCraterGravel(this.heightfield, crater.slabs, 84, gravelSeed));

    // 2. Crush nearby ground-floor columns & core walls + 3-stage glass shock
    const touchedBuildings = new Set<number>();
    let totalPieces = 0;
    let totalGlass = 0;
    const glassReachSq = (safeRadius * 3.5) ** 2;
    const crushReachSq = (safeRadius * 1.25) ** 2;

    for (let b = 0; b < this.districtV2.buildings.length; b++) {
      const entry = this.districtV2.buildings[b];
      const d2 = pointToAabbDistSq([cx, cy, 1.6], entry.lo, entry.hi);
      if (d2 > glassReachSq) continue;

      if (d2 <= crushReachSq) {
        const res = entry.sim.applyBlast([cx, cy, 1.8], safeRadius, strength);
        if (res.dynamicPatches.length > 0 || res.brokenBondIds.length > 0) {
          touchedBuildings.add(b);
          const applied = this.applyBuildingDamage(entry, res, [cx, cy, 1.8], {
            impactRadius: safeRadius,
            strength,
            cause: 'shock',
            mode: 'blast',
            maxFracture: 14,
          });
          totalPieces += applied.piecesCount;
          totalGlass += applied.glassCount;
        }
      }

      // glass: broken as the ring gets to it (api.ts "with a delay by distance"), in the bands the
      // blast shock uses (glass.ts applyBlastShock): out within 1.15 radii, punched within 2.1, cracked within 3.4
      totalGlass += this.queueShockGlass(entry, groundAt, safeRadius);
      totalGlass += this.syncBuildingBrokenGlass(entry, 'shock');
    }

    // 3. Multi-part cars & bending lamp posts (trigger chain explosions across parking lot!)
    if (this.occludersDirty) this.refreshObstaclesAndOccluders();
    const occFn = (target: Vec3) => computeWallOcclusion(groundAt, target, this.cachedOccluders);
    const streetRes = this.districtV2.streetProps.applyBlastToCarsAndProps(
      groundAt,
      safeRadius * 1.5,
      strength * 1.1,
      occFn,
    );
    this.applyStreetInteraction(streetRes);
    // (a ground shock lifts, crumples and throws cars; it sets none off: cars-props.ts CAR_RULES)

    // 4. GPU blast lift + occluded shockwave + giant street-rolling pyroclastic dust surge
    this.solver.applyBlast({
      center: groundAt,
      radius: safeRadius * 1.6,
      strength: strength * 0.9,
      upwardBias: 0.72,
    });

    // The blast acts on the existing rubble; the new slabs carry their own launch velocity.
    const room = Math.max(0, this.solver.maxBodies - this.solver.bodyCount);
    const slabList = crater.slabs.slice(0, room);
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
      this.solver.addBodies(slabSpawns);
      this.v2Renderer.setBodyCount(this.solver.bodyCount);
    }
    totalPieces += slabList.length;

    const waveRes = this.blastManager.triggerWave({
      center: groundAt,
      radius: safeRadius,
      strength,
      occluders: this.cachedOccluders,
      kind: 'blast',
    });
    this.emitFluid(waveRes.fluidEmitters, waveRes.fluidPuffs);

    const surge = buildPyroclasticBurst(
      groundAt,
      safeRadius * 1.15,
      strength * 1.1,
      (++this.rngSeq * 6337) >>> 0,
      clamp(Math.round(safeRadius * 14 + 70), 140, 220),
      false,
    );
    this.emitFluid(surge.emitters, surge.puffs);

    return {
      pieces: totalPieces,
      glass: totalGlass,
      buildings: Array.from(touchedBuildings),
    };
  }

  /** A ground shock's glass for one building, queued to break as its ring passes. Returns the panes queued to break (not those only cracked). */
  private queueShockGlass(entry: BuildingV2Entry, center: Vec3, radius: number): number {
    const coreR = radius * 1.15, midR = radius * 2.1, outerR = radius * 3.4;
    let queued = 0;
    const panes = entry.glass.panes;
    for (let lp = 0; lp < panes.length; lp++) {
      const pane = panes[lp];
      if (pane.stage === 'broken') continue;
      const dx = pane.pos[0] - center[0], dy = pane.pos[1] - center[1], dz = pane.pos[2] - center[2];
      const dist = Math.hypot(dx, dy, dz);
      if (dist >= outerR) continue;
      const stage: QueuedPressurePane['stage'] = dist < coreR ? 'broken' : dist < midR ? 'partial' : 'cracked';
      if (stage === 'cracked' && pane.stage !== 'intact') continue;
      const inv = dist > 1e-4 ? 1 / dist : 0;
      const pushDir = normalize3([dx * inv * 0.72 + pane.normal[0] * 0.28, dy * inv * 0.72 + pane.normal[1] * 0.28, dz * inv * 0.72 + 0.15], pane.normal);
      const [u, v] = entry.glass.pressureCrackOrigin(pane, center);
      this.pressureUnsorted = true;
      this.pressureQueue.push({
        t: this.simTime + dist / SHOCK_GLASS_SPEED,
        cause: 'shock',
        buildingId: entry.id,
        localPaneIdx: lp,
        globalPaneId: entry.paneOffset + lp,
        stage,
        pushDir,
        impactU: u,
        impactV: v,
      });
      if (stage !== 'cracked') queued++;
    }
    return queued;
  }

  pressureWave(from: Vec3, to: Vec3, radius: number, speed: number): DamageReport {
    const safeRadius = Math.max(1.0, radius);
    const safeSpeed = Math.max(20, speed);
    const segDx = to[0] - from[0];
    const segDy = to[1] - from[1];
    const segDz = to[2] - from[2];
    const segLen = Math.hypot(segDx, segDy, segDz);
    const dir = normalize3([segDx, segDy, segDz], [1, 0, 0]);
    const touchedBuildings = new Set<number>();
    let queuedCount = 0;

    for (let b = 0; b < this.districtV2.buildings.length; b++) {
      const entry = this.districtV2.buildings[b];
      if (!segmentIntersectsInflatedAabb(from, to, entry.lo, entry.hi, safeRadius + 1.0)) {
        continue;
      }

      const panes = entry.glass.panes;
      for (let lp = 0; lp < panes.length; lp++) {
        const pane = panes[lp];
        if (pane.stage === 'broken') continue;

        const s = segmentDistance(pane.pos, from, to);
        if (s.d > safeRadius) continue;

        const alongDist = s.t * segLen;
        // (api.ts: when the wave reaches it: the source coming level with it, then sound crossing to it)
        const delay = alongDist / safeSpeed + s.d / SOUND_SPEED;
        const frac = s.d / safeRadius;
        const stage: 'broken' | 'partial' | 'cracked' =
          frac < 0.48 ? 'broken' : frac < 0.78 ? 'partial' : 'cracked';

        // Skip re-queueing an already cracked pane as merely cracked
        if (stage === 'cracked' && pane.stage !== 'intact') continue;

        const onX = from[0] + segDx * s.t;
        const onY = from[1] + segDy * s.t;
        const onZ = from[2] + segDz * s.t;
        const outDir = normalize3(
          [
            (pane.pos[0] - onX) * 0.5 + pane.normal[0] * 0.35 + dir[0] * 0.45,
            (pane.pos[1] - onY) * 0.5 + pane.normal[1] * 0.35 + dir[1] * 0.45,
            (pane.pos[2] - onZ) * 0.25 + 0.15,
          ],
          pane.normal,
        );

        const [u, v] = entry.glass.pressureCrackOrigin(pane, [onX, onY, onZ]);

        this.pressureUnsorted = true;
        this.pressureQueue.push({
          t: this.simTime + delay,
          cause: 'pressure',
          buildingId: b,
          localPaneIdx: lp,
          globalPaneId: entry.paneOffset + lp,
          stage,
          pushDir: outDir,
          impactU: u,
          impactV: v,
        });
        touchedBuildings.add(b);
        queuedCount++;
      }
    }

    // Subtle supersonic street slipstream wake in fluid grid
    const mid: Vec3 = [(from[0] + to[0]) * 0.5, (from[1] + to[1]) * 0.5, (from[2] + to[2]) * 0.5];
    if (mid[2] < 45) {
      this.emitFluid(
        [
          {
            pos: mid,
            radius: 4.5,
            vel: [dir[0] * 18, dir[1] * 18, dir[2] * 18],
            radialSpeed: 8.5,
            dust: 0.25,
            fire: 0.0,
            soot: 0.0,
          },
        ],
        [],
      );
    }

    return {
      pieces: 0,
      glass: queuedCount,
      buildings: Array.from(touchedBuildings),
    };
  }

  beam(at: Vec3, dir: Vec3, depth: number, radius: number): DamageReport {
    const unitDir = normalize3(dir, [1, 0, 0]);
    const safeRadius = Math.max(0.35, radius);
    const origin: Vec3 = [
      at[0] - unitDir[0] * 1.5,
      at[1] - unitDir[1] * 1.5,
      at[2] - unitDir[2] * 1.5,
    ];
    const maxDist = Math.max(depth + 2.8, 5.0);

    const touchedBuildings = new Set<number>();
    let totalPieces = 0;
    let totalGlass = 0;
    let hitSomething = false;

    // 1. Multi-part parked cars. A beam into the fuel tank sets the car off in about 0.3 s; anywhere
    // else on the car it scorches it and breaks its glass, and does not (cars-props.ts CAR_RULES).
    const streetProps = this.districtV2.streetProps;
    const carHit = streetProps.raycastCar(origin, unitDir, maxDist + 3.5);
    let heatedCarId = carHit ? carHit.carId : -1;
    let carSparkPos: Vec3 | null = carHit ? carHit.point : null;
    let carSparkNorm: Vec3 = carHit ? carHit.normal : [0, 0, 1];

    if (heatedCarId < 0) {
      // (a thrown car is turned since it was parked, and the ray's box is the parked one: the
      // beam's end on, or just off, the car's live body)
      let best = safeRadius + 0.3;
      for (const car of streetProps.cars) {
        if (car.exploded) continue;
        const d = streetProps.carBoxDistance(car.id, at);
        if (d < best) {
          best = d;
          heatedCarId = car.id;
          carSparkPos = [at[0], at[1], Math.max(0.6, at[2])];
          carSparkNorm = [-unitDir[0], -unitDir[1], Math.max(0.2, -unitDir[2])];
        }
      }
    }

    if (heatedCarId >= 0) {
      hitSomething = true;
      // the cut: from where the beam meets the car, `depth` on into it (a hand's depth at least)
      const cutFrom = carSparkPos ?? at;
      const cut = streetProps.beamCar(heatedCarId, cutFrom, unitDir, Math.max(depth, 1.2), safeRadius, BEAM_STEP_DT);
      this.applyStreetInteraction(cut.result);
      this.streetPropsActive = true;
      const sp = carSparkPos ?? at;
      this.addGroundScar(sp, carSparkNorm, 0.55);
      const rng = createRng((++this.rngSeq * 3313) >>> 0);
      const sparks: MicroDebrisSpawn[] = [];
      for (let i = 0; i < 10; i++) {
        sparks.push({
          pos: [sp[0], sp[1], sp[2]],
          vel: [
            carSparkNorm[0] * 5 + (rng() - 0.5) * 6,
            carSparkNorm[1] * 5 + (rng() - 0.5) * 6,
            3.5 + rng() * 6,
          ],
          size: 0.04 + rng() * 0.045,
          kind: DebrisKind.Spark,
          color: [1.0, 0.72 + rng() * 0.24, 0.2],
          life: 0.5 + rng() * 0.5,
          heat: 1.0,
          angSpeed: 12,
        });
      }
      this.emitDebris(sparks);
      totalPieces++;
    }

    // 2. The building the beam strikes: what it touches melts (destruction/melt-cut.ts)
    const segEnd: Vec3 = [
      origin[0] + unitDir[0] * maxDist,
      origin[1] + unitDir[1] * maxDist,
      origin[2] + unitDir[2] * maxDist,
    ];

    for (let b = 0; b < this.districtV2.buildings.length; b++) {
      const entry = this.districtV2.buildings[b];
      if (!segmentIntersectsInflatedAabb(origin, segEnd, entry.lo, entry.hi, safeRadius + 1.2)) {
        continue;
      }

      const tb = this.thermalBeams[b];
      const splitCuts = this.melt.splitTargets(b);
      const res = tb.stepBeam({
        origin,
        dir: unitDir,
        dt: BEAM_STEP_DT,
        maxDist,
        sim: entry.sim,
        glass: entry.glass,
        rebar: entry.rebar,
        hullCount: this.hulls.genericCount,
        extraTargets: splitCuts.map((c) => ({ key: c.local, pos: c.pos, halfExtents: c.half, quat: c.quat, material: c.material })),
      });

      if (res.hitKind === 'none' && res.heatUpdates.length === 0 && res.debris.length === 0) {
        continue;
      }

      hitSomething = true;
      touchedBuildings.add(b);
      this.heatedThisStep.add(b);

      // Offset steel heat updates to global solver body indices
      if (res.heatUpdates.length > 0) {
        this.solver.setBodyHeat(
          res.heatUpdates.map((u) => ({ index: entry.bodyOffset + u.index, heat: u.heat })),
        );
      }

      if ((res.hitKind === 'concrete' || res.hitKind === 'steel') && res.hitPoint && res.hitNormal) {
        const local = res.hitBodyId >= 0 ? res.hitBodyId : res.hitTarget;
        if (local >= 0) {
          const melted = this.meltAt(entry, local, res.hitPoint, res.hitNormal, unitDir);
          totalPieces += melted.pieces;
          totalGlass += melted.glass;
        }
      }

      if (res.debris.length > 0) {
        this.emitDebris(res.debris);
      }
      this.glassDirty = true;
      totalGlass += this.syncBuildingBrokenGlass(entry, 'beam');
      break; // Primary struck building handled
    }

    // 3. Ground thermal scar & sparks when beam hits open street/ground
    if (!hitSomething && depth <= 0.35) {
      const groundN = this.heightfield.sampleNormal(at[0], at[1]);
      this.addGroundScar(at, groundN, 0.82);
      const rng = createRng((++this.rngSeq * 5507) >>> 0);
      const groundSparks: MicroDebrisSpawn[] = [];
      for (let i = 0; i < 6; i++) {
        groundSparks.push({
          pos: [at[0], at[1], at[2] + 0.06],
          vel: [(rng() - 0.5) * 6, (rng() - 0.5) * 6, 3.0 + rng() * 5.5],
          size: 0.04 + rng() * 0.04,
          kind: i < 4 ? DebrisKind.Spark : DebrisKind.AsphaltGravel,
          color: i < 4 ? [1.0, 0.72, 0.22] : [0.16, 0.16, 0.18],
          life: i < 4 ? 0.55 : 18,
          heat: i < 4 ? 1.0 : 0,
        });
      }
      this.emitDebris(groundSparks);
    }

    return {
      pieces: totalPieces,
      glass: totalGlass,
      buildings: Array.from(touchedBuildings),
    };
  }

  /**
   * The beam melts piece `local` of `entry` where it struck (destruction/melt-cut.ts): its trench
   * deepens; most of the way through, it becomes two standing bodies that sag; melted through, they
   * part and the building answers. Returns the pieces destroyed and the glass broken.
   */
  private meltAt(entry: BuildingV2Entry, local: number, hit: Vec3, normal: Vec3, dir: Vec3): { pieces: number; glass: number } {
    const piece = entry.data.pieces[local];
    const body = entry.bodyOffset + local;
    const q = entry.data.bodies[local].quat ?? [0, 0, 0, 1];
    const t = this.melt.touch({
      building: entry.id, local, body, pos: piece.pos, quat: q, half: piece.halfExtents, material: piece.material,
      hit, normal, dir, dt: BEAM_STEP_DT, now: this.simTime,
    });
    if (t.debris.length > 0) this.emitDebris(t.debris);
    const cut = t.cut;
    if (cut.stage === 'trench' && cut.progress >= MELT.split && entry.sim.standing[local] === 1) {
      // Two bodies for the halves, gated on free slots as fracture is. With no room the member stays
      // whole: its trench still deepens and, melted through, it drops whole out of the frame.
      if (this.solver.bodyCount + 2 <= this.solver.maxBodies - MELT_HEADROOM) this.splitMember(entry, cut);
      else if (cut.progress >= MELT.through) return this.partWhole(entry, cut, hit, dir);
    }
    if (cut.stage === 'split') {
      if (this.melt.syncReleased(cut)) {
        // Both halves came away with the building before it melted through: nothing left to part.
        cut.stage = 'parted';
        this.melt.version++;
        return { pieces: 0, glass: 0 };
      }
      const poses = this.melt.sagPoses(cut);
      if (poses.length > 0) this.solver.setStaticPoses(poses);
      if (cut.progress >= MELT.through) return this.partMember(entry, cut, hit, dir);
    }
    return { pieces: 0, glass: 0 };
  }

  /** Replace the member by its two halves, standing (Static) where it stood, held as it was. */
  private splitMember(entry: BuildingV2Entry, cut: MeltCut): void {
    const local = cut.local;
    const piece = entry.data.pieces[local];
    const heat = this.thermalBeams[entry.id].heat[local] ?? 0;
    const spawns = this.melt.halfSpawns(cut, piece.flags, piece.dynamicMass, piece.material === StructuralMaterialId.Steel ? heat : 0);
    const bonds = entry.sim.markPieceFractured(local, false);
    if (bonds.length > 0) this.solver.breakBonds(bonds.map((id) => entry.bondOffset + id));
    this.solver.parkBodies([cut.body]);
    const first = this.solver.bodyCount;
    this.solver.addBodies(spawns);
    this.v2Renderer.setBodyCount(this.solver.bodyCount);
    const hold = this.fractureAttachments.trackCut(entry.sim, local, [
      { index: first, body: spawns[0] },
      { index: first + 1, body: spawns[1] },
    ]);
    this.melt.bindHalves(cut, [first, first + 1], spawns, hold, heat);
    this.v2Renderer.addCutHalves(cut.halves.map((h) => ({
      body: h.body, parent: cut.body, axis: cut.axis, offset: h.center[cut.axis], parentHalf: cut.half,
    })));
    this.occludersDirty = true;
  }

  /** Melted through: the halves part, the member leaves the frame and what it held answers. */
  private partMember(entry: BuildingV2Entry, cut: MeltCut, hit: Vec3, dir: Vec3): { pieces: number; glass: number } {
    const shrink = this.melt.part(cut, this.simTime);
    if (shrink.length > 0) {
      this.solver.scaleBodyHalfExtents(shrink.map((s) => ({ index: s.index, halfExtents: s.halfExtents })));
      this.solver.setStaticPoses(shrink);
      this.v2Renderer.updateCutHalves(cut.halves.map((h) => ({ body: h.body, offset: h.center[cut.axis] })));
    }
    this.emitDebris(this.melt.partingDebris(cut));
    return this.answerCut(entry, cut.local, hit, dir, { split: true });
  }

  /** Melted through with no room for two bodies: the member drops whole, unpushed. */
  private partWhole(entry: BuildingV2Entry, cut: MeltCut, hit: Vec3, dir: Vec3): { pieces: number; glass: number } {
    cut.stage = 'parted';
    cut.partedAt = this.simTime;
    this.melt.version++;
    this.emitDebris(this.melt.partingDebris(cut));
    return this.answerCut(entry, cut.local, hit, dir, { drop: true });
  }

  /** The cut member leaves the frame: the building answers by its rules, the glass it held breaks. */
  private answerCut(entry: BuildingV2Entry, local: number, hit: Vec3, dir: Vec3, opts: { split?: boolean; drop?: boolean }): { pieces: number; glass: number } {
    const damage = entry.sim.severPiece(local, hit, dir, opts);
    const applied = this.applyBuildingDamage(entry, damage, hit, {
      impactRadius: 1.5,
      strength: 0,
      cause: 'beam',
      mode: 'impact',
      maxFracture: 0,
    });
    let pieces = applied.piecesCount;
    if (opts.split) {
      if (this.markBodyDestroyed(entry.bodyOffset + local, hit)) pieces++;
      const glassDebris = entry.glass.applyHostDestroyed([local], dir);
      if (glassDebris.length > 0) this.emitDebris(glassDebris);
    }
    this.buildingDynamicActive[entry.id] = 1;
    return { pieces, glass: applied.glassCount + this.syncBuildingBrokenGlass(entry, 'beam') };
  }

  wash(at: Vec3, strength: number): void {
    if (!this.dustOn) return;
    const s = clamp(strength, 0, 1);
    if (s <= 0.02) return;
    const gz = this.heightfield.sampleHeight(at[0], at[1]);
    const rng = createRng((++this.rngSeq * 2069) >>> 0);

    const emitters: FluidEmitter[] = [
      {
        pos: [at[0], at[1], gz + 0.45],
        radius: 2.2 + s * 2.4,
        vel: [0, 0, 0.6],
        radialSpeed: 5.5 + s * 10.5,
        dust: 0.45 * s,
        fire: 0.0,
        soot: 0.0,
      },
    ];

    const puffs: FluidPuffSpawn[] = [];
    const n = Math.max(2, Math.round(2 + s * 4));
    for (let i = 0; i < n; i++) {
      const ang = rng() * Math.PI * 2;
      const spd = (3.5 + rng() * 6.5) * (0.5 + s * 0.7);
      const tone = 0.62 + rng() * 0.14;
      puffs.push({
        pos: [at[0] + Math.cos(ang) * 0.8, at[1] + Math.sin(ang) * 0.8, gz + 0.35 + rng() * 0.35],
        vel: [Math.cos(ang) * spd, Math.sin(ang) * spd, 0.6 + rng() * 1.4],
        radius: 0.65 + rng() * 0.75,
        growRate: 0.65 + rng() * 0.6,
        life: 1.4 + rng() * 1.1,
        density: 0.28 + s * 0.22,
        temp: 0.0,
        kind: FluidPuffKind.Dust,
        color: [tone * 1.08, tone, tone * 0.86],
      });
    }

    this.emitFluid(emitters, puffs);
  }

  setPlayerProxy(pos: Vec3, vel: Vec3, radius: number, active = true): void {
    this.solver.updateKinematicProxy(KINEMATIC_PROXY_BODY_ID, pos, vel, radius, active, FIXED_DT);

    // Inject subtle cyborg flight wake into the 3D fluid grid when streaking fast through the city
    if (active && this.dustOn) {
      const speed = Math.hypot(vel[0], vel[1], vel[2]);
      if (speed > 26 && pos[2] < 48 && Math.abs(pos[0]) < 92 && Math.abs(pos[1]) < 92) {
        this.wakeEmitCounter++;
        if (this.wakeEmitCounter >= 3) {
          this.wakeEmitCounter = 0;
          const inv = 1 / speed;
          const wakeMag = Math.min(20, speed * 0.26);
          this.fluidSim.injectEmitters([
            {
              pos: [pos[0], pos[1], pos[2]],
              radius: 3.2,
              vel: [vel[0] * inv * wakeMag, vel[1] * inv * wakeMag, vel[2] * inv * wakeMag],
              radialSpeed: 4.5,
              dust: 0.0,
              fire: 0.0,
              soot: 0.0,
            },
          ]);
        }
      }
    }
  }

  shove(from: Vec3, to: Vec3, radius: number, velocity: Vec3): ShoveReport {
    // (the solver's own proxy of her still pushes what it touches; the knock below is what she is told about)
    this.solver.updateKinematicProxy(KINEMATIC_PROXY_BODY_ID, to, velocity, radius, true, FIXED_DT);
    const impulse: Vec3 = [0, 0, 0];
    const m = this.looseMirror;
    if (m.count === 0) return { pieces: 0, impulse };
    const now = this.simTime;
    const reach = radius + 4.5;
    const lo = [0, 1, 2].map((a) => Math.min(from[a], to[a]) - reach);
    const hi = [0, 1, 2].map((a) => Math.max(from[a], to[a]) + reach);
    const patches: DynamicBodyPatch[] = [];
    const rng = createRng((++this.rngSeq * 6151) >>> 0);
    for (let k = 0; k < m.count && patches.length < SHOVE.most; k++) {
      const id = m.ids[k];
      if (now - this.shovedAt[id] < SHOVE.rest) continue;
      // where the solver last had it, moved on as it was then moving (it falls meanwhile)
      const dt = Math.max(0, now - m.t[k]);
      const c: Vec3 = [
        m.pos[3 * k] + m.vel[3 * k] * dt,
        m.pos[3 * k + 1] + m.vel[3 * k + 1] * dt,
        Math.max(m.half[3 * k + 2], m.pos[3 * k + 2] + m.vel[3 * k + 2] * dt - 0.5 * GRAVITY * dt * dt),
      ];
      if (c[0] < lo[0] || c[0] > hi[0] || c[1] < lo[1] || c[1] > hi[1] || c[2] < lo[2] || c[2] > hi[2]) continue;
      const rot = m.quat.subarray(4 * k, 4 * k + 4);
      const size = [m.half[3 * k] * 2, m.half[3 * k + 1] * 2, m.half[3 * k + 2] * 2];
      const dir = touch(from, to, radius, c, rot, size);
      if (!dir) continue;
      const moving: Vec3 = [m.vel[3 * k], m.vel[3 * k + 1], m.vel[3 * k + 2] - GRAVITY * dt];
      const hit = knock(dir, velocity, moving, m.mass[k]);
      if (!hit) continue;
      patches.push({
        index: id,
        mass: m.mass[k],
        halfExtents: [m.half[3 * k], m.half[3 * k + 1], m.half[3 * k + 2]],
        shapeId: m.shape[k],
        vel: hit.v,
        angVel: [(rng() - 0.5) * 8, (rng() - 0.5) * 8, (rng() - 0.5) * 6],
      });
      this.shovedAt[id] = now;
      // (the mirror moves with it, so the next call does not meet it where it was)
      m.pos.set(c, 3 * k);
      m.vel.set(hit.v, 3 * k);
      m.t[k] = now;
      impulse[0] += hit.impulse[0];
      impulse[1] += hit.impulse[1];
      impulse[2] += hit.impulse[2];
    }
    if (patches.length > 0) this.solver.setBodiesDynamic(patches);
    return { pieces: patches.length, impulse };
  }

  sweep(from: Vec3, to: Vec3, radius: number): SweepHit | null {
    return this.districtV2.sweepGrid.sweep(from, to, radius, this.heightfield);
  }

  // -------------------------------------------------------------------------
  // Stepping & Periodic Async GPU Readbacks
  // -------------------------------------------------------------------------

  private processPressureQueue(): void {
    if (this.pressureQueue.length === 0) return;

    const shardBatch: MicroDebrisSpawn[] = [];
    let anyChanged = false;
    const rng = createRng((++this.rngSeq * 8861) >>> 0);

    // (a boost queues thousands of panes over a second or more: kept in order, latest first, the
    // panes due now come off the end and the rest are not looked at)
    const queue = this.pressureQueue;
    if (this.pressureUnsorted) {
      queue.sort((a, b) => b.t - a.t);
      this.pressureUnsorted = false;
    }
    while (queue.length > 0 && queue[queue.length - 1].t <= this.simTime) {
      const item = queue.pop()!;

      const entry = this.districtV2.buildings[item.buildingId];
      const pane = entry.glass.panes[item.localPaneIdx];
      if (!pane || pane.stage === 'broken') continue;

      if (item.stage === 'broken') {
        const shards = entry.glass.shatterPane(item.localPaneIdx, item.pushDir);
        for (let k = 0; k < shards.length; k++) shardBatch.push(shards[k]);
        this.syncBuildingBrokenGlass(entry, item.cause);
        anyChanged = true;
      } else if (item.stage === 'partial') {
        if (pane.stage === 'intact' || pane.stage === 'cracked') {
          pane.impactU = item.impactU;
          pane.impactV = item.impactV;
        }
        const punchCount = 5 + Math.floor(rng() * 3); // punch 5..7 sectors, leave jagged teeth!
        let mask = pane.sectorMask;
        const startSec = Math.floor(rng() * GLASS_SECTOR_COUNT);
        let removed = 0;
        for (let k = 0; k < GLASS_SECTOR_COUNT && removed < punchCount; k++) {
          const bit = 1 << ((startSec + k) % GLASS_SECTOR_COUNT);
          if ((mask & bit) !== 0) {
            mask &= ~bit;
            removed++;
          }
        }
        if (popcount12(mask) <= 2) {
          const shards = entry.glass.shatterPane(item.localPaneIdx, item.pushDir);
          for (let k = 0; k < shards.length; k++) shardBatch.push(shards[k]);
          this.syncBuildingBrokenGlass(entry, item.cause);
        } else {
          pane.sectorMask = mask;
          pane.stage = 'partial';
          pane.stress = Math.max(pane.stress, 0.88);
          entry.glass.version++;
          // Emit glittering shards from the punched-out sectors
          const nShards = Math.max(4, removed * 2);
          for (let k = 0; k < nShards; k++) {
            const offW = (rng() * 2 - 1) * pane.halfWidth * 0.8;
            const offH = (rng() * 2 - 1) * pane.halfHeight * 0.8;
            const spd = 4.0 + rng() * 6.5;
            const tint = rng();
            shardBatch.push({
              pos: [
                pane.pos[0] + pane.right[0] * offW + pane.up[0] * offH + pane.normal[0] * 0.08,
                pane.pos[1] + pane.right[1] * offW + pane.up[1] * offH + pane.normal[1] * 0.08,
                pane.pos[2] + pane.right[2] * offW + pane.up[2] * offH + pane.normal[2] * 0.08,
              ],
              vel: [
                (item.pushDir[0] + (rng() - 0.5) * 0.45) * spd,
                (item.pushDir[1] + (rng() - 0.5) * 0.45) * spd,
                (item.pushDir[2] + (rng() - 0.5) * 0.45) * spd + 0.5,
              ],
              size: glassShardSize(rng()),
              kind: DebrisKind.GlassShard,
              color: glassShardColor(tint),
              life: 24 + rng() * 10,
              heat: 0,
              angSpeed: 7 + rng() * 12,
            });
          }
        }
        anyChanged = true;
      } else if (pane.stage === 'intact') {
        pane.impactU = item.impactU;
        pane.impactV = item.impactV;
        pane.stress = Math.max(pane.stress, 0.45 + rng() * 0.35);
        pane.stage = 'cracked';
        entry.glass.version++;
        anyChanged = true;
      }
    }

    if (shardBatch.length > 0) {
      this.emitDebris(shardBatch);
    }
    if (anyChanged) {
      this.glassDirty = true;
    }
  }

  private applyOccludedGlassRing(
    center: Vec3,
    innerR: number,
    outerR: number,
    ringStrength: number,
    occlusionFn: (target: Vec3) => number,
  ): void {
    const outerR2 = outerR * outerR;
    const innerR2 = innerR * innerR;
    const shardBatch: MicroDebrisSpawn[] = [];
    let anyChanged = false;

    for (let b = 0; b < this.districtV2.buildings.length; b++) {
      const entry = this.districtV2.buildings[b];
      if (pointToAabbDistSq(center, entry.lo, entry.hi) > outerR2) continue;
      const panes = entry.glass.panes;
      for (let lp = 0; lp < panes.length; lp++) {
        const pane = panes[lp];
        if (pane.stage === 'broken') continue;
        const dx = pane.pos[0] - center[0];
        const dy = pane.pos[1] - center[1];
        const dz = pane.pos[2] - center[2];
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < innerR2 || d2 > outerR2) continue;

        const trans = occlusionFn(pane.pos);
        const eff = ringStrength * trans;
        if (eff < 1.2) continue;

        if (eff >= 6.5) {
          const shards = entry.glass.shatterPane(lp, normalize3([dx, dy, dz], pane.normal));
          for (let k = 0; k < shards.length; k++) shardBatch.push(shards[k]);
          this.syncBuildingBrokenGlass(entry, 'blast');
          anyChanged = true;
        } else if (entry.glass.crackPaneFromPressure(pane, center, 0.35 + eff * 0.06)) {
          anyChanged = true;
        }
      }
    }

    if (shardBatch.length > 0) this.emitDebris(shardBatch);
    if (anyChanged) this.glassDirty = true;
  }

  private scheduleStatsReadback(): void {
    if (this.statsReadInFlight) return;
    this.statsReadCounter++;
    if (this.statsReadCounter < 20) return;
    this.statsReadCounter = 0;
    this.statsReadInFlight = true;
    const generation = this.resetGeneration;
    const read = this.solver
      .readStats()
      .then((s) => {
        if (generation !== this.resetGeneration) return;
        this.cachedSolverStats = s;
        if (s.activeCount > this.peakLoose) this.peakLoose = s.activeCount;
      })
      .catch(() => {
        // Ignore if disposed mid-readback
      })
      .finally(() => {
        this.statsReadInFlight = false;
        this.pendingReads.delete(read);
      });
    this.pendingReads.add(read);
  }

  private scheduleAsyncImpactAndCrushCheck(): void {
    if (this.impactReadInFlight) return;

    let anyBuildingActive = false;
    for (let b = 0; b < this.buildingDynamicActive.length; b++) {
      if (this.buildingImpactCooldown[b] > 0) this.buildingImpactCooldown[b]--;
      if (this.buildingDynamicActive[b] === 1) anyBuildingActive = true;
    }
    // (a building piece was released lately: it may still be falling, ground-break.ts)
    if (this.groundWatch > 0) this.groundWatch--;
    // (loose bodies: shove needs where they are, and the sweep needs those that come to rest)
    if (this.cachedSolverStats.activeCount > 0) this.looseWatch = 48;
    else if (this.looseWatch > 0) this.looseWatch--;
    if (!anyBuildingActive && !this.streetPropsActive && this.groundWatch <= 0 && this.looseWatch <= 0) return;

    this.impactReadCounter++;
    if (this.impactReadCounter < 12) return;
    this.impactReadCounter = 0;

    const readCount = this.solver.bodyCount;
    if (readCount <= 1) return;

    this.impactReadInFlight = true;
    const generation = this.resetGeneration;
    const readTime = this.simTime;
    const wantBonds = this.streetPropsActive && this.solver.bondCount > 0;
    const read = Promise.all([
      this.solver.readBodies(readCount),
      wantBonds ? this.solver.readBonds(this.solver.bondCount) : Promise.resolve(undefined),
    ])
      .then(([bodiesData, bondData]) => {
        if (generation !== this.resetGeneration) return;
        const nBodies = Math.floor(bodiesData.length / BODY_STRIDE_FLOATS);
        if (nBodies <= 1) return;

        // 0. Rubble at rest into the sweep grid (and out again once it moves); the loose for shove
        this.syncRestingAndLoose(bodiesData, nBodies, readTime);

        // 1. Detect rubble crushing parked cars, detached panels, and plastically bent lamp posts
        if (this.streetPropsActive) {
          const streetRes = this.districtV2.streetProps.detectCrushAndImpacts(
            bodiesData,
            nBodies,
            bondData,
          );
          this.applyStreetInteraction(streetRes);
        }

        // 2. Ground-impact rolling concrete dust puffs when heavy falling slabs hit the street
        if (anyBuildingActive && this.dustOn) {
          const impactPuffs: FluidPuffSpawn[] = [];
          const impactEmitters: FluidEmitter[] = [];
          const rng = createRng((++this.rngSeq * 4999) >>> 0);
          for (let i = 1; i < nBodies && impactPuffs.length < 18; i++) {
            const off = i * BODY_STRIDE_FLOATS;
            const invMass = bodiesData[off + B_INV_MASS];
            if (invMass <= 0 || invMass > 2.2) continue;
            const vz = bodiesData[off + B_VEL_Z];
            if (vz > -4.8) continue;
            const pz = bodiesData[off + B_POS_Z];
            if (pz > 4.2 || pz < -2.0) continue;
            const px = bodiesData[off + B_POS_X];
            const py = bodiesData[off + B_POS_Y];
            if (Math.abs(px) > 92 || Math.abs(py) > 92) continue;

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
            this.emitFluid(impactEmitters, impactPuffs);
          }
        }

        // 2b. Released kit pieces that landed hard break into their fragments where they lie
        if (this.solver.bodyCount < this.solver.maxBodies - GROUND_BREAK.headroom) {
          const breaks = findGroundBreaks(bodiesData, Math.min(nBodies, this.districtV2.bodies.length), this.prevVz, this.prevZ, (i) => this.groundBreakable(i));
          if (breaks.length > 0) this.applyGroundBreaks(breaks);
        }

        // 3. Per-building progressive lower-storey crush-down (3x3 towers with 16-node levels)
        for (let b = 0; b < this.districtV2.buildings.length; b++) {
          if (this.buildingDynamicActive[b] !== 1 || this.buildingImpactCooldown[b] > 0) continue;
          const entry = this.districtV2.buildings[b];
          const standingByStorey = entry.sim.getStandingByStorey();
          let anyStanding = false;
          for (let s = 0; s < standingByStorey.length; s++) {
            if (standingByStorey[s] === 1) {
              anyStanding = true;
              break;
            }
          }
          if (!anyStanding) {
            this.buildingDynamicActive[b] = 0;
            continue;
          }

          // HeroBuildingSim.applyImpactOverload indexes nodesPerFloor nodes a level (16 on the box buildings)
          if (entry.data.nodes.length !== (entry.data.storeys + 1) * (entry.data.nodesPerFloor ?? 16)) continue;

          const loads = computeBuildingDownwardImpactLoads(bodiesData, nBodies, entry, standingByStorey);
          if (loads.length === 0) {
            this.buildingIdleChecks[b]++;
            if (this.buildingIdleChecks[b] >= 24) {
              this.buildingDynamicActive[b] = 0;
            }
            continue;
          }

          this.buildingIdleChecks[b] = 0;
          const { damage, crushedStoreys } = entry.sim.applyImpactOverload(loads);
          if (!damage) continue;

          let peakLoad = loads[0];
          for (let i = 1; i < loads.length; i++) {
            if (loads[i].forceKN > peakLoad.forceKN) peakLoad = loads[i];
          }
          const impactCenter: Vec3 = [
            peakLoad.x,
            peakLoad.y,
            (peakLoad.storey + 1) * entry.data.storeyHeight,
          ];

          this.applyBuildingDamage(entry, damage, impactCenter, {
            impactRadius: 8.0,
            strength: 16,
            cause: 'collapse',
            mode: 'impact',
            maxFracture: 8,
          });

          for (const s of crushedStoreys) {
            this.emit('storeyFailed', {
              building: b,
              storey: s,
              cause: 'crushed',
              at: [entry.spec.center[0], entry.spec.center[1], s * entry.data.storeyHeight + 1.5],
            });
            const surge = buildCrushSurge(
              entry.spec.center,
              s * entry.data.storeyHeight + 1.4,
              entry.data.footprint[0] * 0.5,
              entry.data.footprint[1] * 0.5,
              (++this.rngSeq * 8191 + s * 97 + b * 19) >>> 0,
              90,
            );
            this.emitFluid(surge.emitters, surge.puffs);
          }

          this.buildingImpactCooldown[b] = 24;
        }
      })
      .catch(() => {
        // Ignore if disposed
      })
      .finally(() => {
        this.impactReadInFlight = false;
        this.pendingReads.delete(read);
      });
    this.pendingReads.add(read);
  }

  /**
   * From a body readback: rubble that has come to rest goes into the sweep grid (api.ts: `sweep`
   * sees "rubble that has come to rest"), and comes out again once something moves it; the loose
   * bodies are kept, with where and how fast, for `shove`.
   */
  private syncRestingAndLoose(data: Float32Array, nBodies: number, readTime: number): void {
    const grid = this.districtV2.sweepGrid;
    const base = this.restingEntryBase;
    const district = this.districtV2.bodies.length;
    const loose: number[] = [];
    const n = Math.min(nBodies, MAX_BODIES);
    const flagWords = new Uint32Array(data.buffer, data.byteOffset, data.length);
    for (let i = 1; i < n; i++) {
      const off = i * BODY_STRIDE_FLOATS;
      const invMass = data[off + B_INV_MASS];
      const flags = flagWords[off + B_FLAGS];
      const dynamic = invMass > 0 && (flags & (BodyFlag.Static | BodyFlag.Parked | BodyFlag.Kinematic)) === 0;
      const atRest = dynamic && (flags & BodyFlag.Sleeping) !== 0;
      if (dynamic && !atRest) loose.push(i);
      if (atRest && this.restingInGrid[i] === 0) {
        // (a parked car that has never moved is in the grid already, under its own id)
        if (i < district && grid.has(i)) continue;
        const px = data[off + B_POS_X], py = data[off + B_POS_Y], pz = data[off + B_POS_Z];
        if (!Number.isFinite(px + py + pz)) continue;
        const h = turnedHalf(data[off + B_HALF_X], data[off + B_HALF_Y], data[off + B_HALF_Z], data[off + B_QUAT_X], data[off + B_QUAT_Y], data[off + B_QUAT_Z], data[off + B_QUAT_W]);
        const material: MaterialName = (flags & BodyFlag.Car) !== 0 ? 'vehicle' : (flags & (BodyFlag.Steel | BodyFlag.Prop)) !== 0 ? 'steel' : 'concrete';
        grid.insert(base + i, [px - h[0], py - h[1], pz - h[2]], [px + h[0], py + h[1], pz + h[2]], { kind: 'piece', building: this.bodyBuilding[i], material, id: i });
        this.restingInGrid[i] = 1;
      } else if (!atRest && this.restingInGrid[i] === 1) {
        grid.remove(base + i);
        this.restingInGrid[i] = 0;
      }
    }
    const k = loose.length;
    const m: LooseMirror = {
      count: k, ids: Int32Array.from(loose), pos: new Float32Array(3 * k), vel: new Float32Array(3 * k), quat: new Float32Array(4 * k),
      half: new Float32Array(3 * k), mass: new Float32Array(k), shape: new Uint32Array(k), t: new Float64Array(k).fill(readTime),
    };
    for (let j = 0; j < k; j++) {
      const off = loose[j] * BODY_STRIDE_FLOATS;
      m.pos.set([data[off + B_POS_X], data[off + B_POS_Y], data[off + B_POS_Z]], 3 * j);
      m.vel.set([data[off + B_VEL_X], data[off + B_VEL_Y], data[off + B_VEL_Z]], 3 * j);
      m.quat.set([data[off + B_QUAT_X], data[off + B_QUAT_Y], data[off + B_QUAT_Z], data[off + B_QUAT_W]], 4 * j);
      m.half.set([data[off + B_HALF_X], data[off + B_HALF_Y], data[off + B_HALF_Z]], 3 * j);
      m.mass[j] = 1 / data[off + B_INV_MASS];
      m.shape[j] = flagWords[off + B_SHAPE_ID];
    }
    this.looseMirror = m;
  }

  /** Sweep-grid entries of rubble at rest start after the district's bodies and panes. */
  private get restingEntryBase(): number {
    return this.districtV2.bodies.length + this.districtV2.totalGlassPanes;
  }

  private scheduleAutoCompaction(): void {
    if (this.compactionInFlight) return;
    if (this.solver.bodyCount <= this.districtV2.bodies.length + 350) return;

    this.autoCompactionCounter++;
    if (this.autoCompactionCounter < 420) return;
    this.autoCompactionCounter = 0;

    this.compactionInFlight = true;
    const generation = this.resetGeneration;
    const count = this.solver.bodyCount;
    const bondCount = this.solver.bondCount;
    const read = Promise.all([
      this.solver.readBodies(count),
      bondCount > 0 ? this.solver.readBonds(bondCount) : Promise.resolve(undefined),
    ])
      .then(([bodiesData, bondData]) => {
        if (generation !== this.resetGeneration) return;
        const res = compactBuriedRubble(bodiesData, count, this.heightfield, {
          minSleepSec: 6.5,
          maxCompactedPerPass: 120,
        });
        if (res.compactedCount <= 0) return;

        if (bondData && bondData.length >= BOND_STRIDE_FLOATS) {
          const compactedSet = new Set<number>(res.compactedBodyIds);
          const bondU32 = new Uint32Array(
            bondData.buffer,
            bondData.byteOffset,
            bondData.byteLength / 4,
          );
          const nBonds = Math.floor(bondData.length / BOND_STRIDE_FLOATS);
          const toBreak: number[] = [];
          for (let b = 0; b < nBonds; b++) {
            const off = b * BOND_STRIDE_FLOATS;
            const flags = bondU32[off + 2];
            if ((flags & BondFlag.Active) === 0 || (flags & BondFlag.Broken) !== 0) continue;
            if (compactedSet.has(bondU32[off]) || compactedSet.has(bondU32[off + 1])) {
              toBreak.push(b);
            }
          }
          if (toBreak.length > 0) this.solver.breakBonds(toBreak);
        }

        this.solver.parkBodies(res.compactedBodyIds);
        this.solver.uploadHeightfield(this.heightfield);
        this.v2Renderer.syncHeightfield(this.heightfield);
        if (res.dirtyBounds) {
          this.solver.wakeBox(compactionDirtyToWakeVolume(res.dirtyBounds, res.maxMoundZ, 6.5, 32.0));
        }
        this.compactedChunksCount += res.compactedCount;
        if (res.maxMoundZ > this.moundMaxZ) this.moundMaxZ = res.maxMoundZ;
      })
      .catch(() => {
        // Ignore if disposed
      })
      .finally(() => {
        this.compactionInFlight = false;
        this.pendingReads.delete(read);
      });
    this.pendingReads.add(read);
  }

  private stepFixed(dt: number): void {
    this.simTime += dt;
    this.stepCount++;

    // 1. Delayed supersonic pressure-wave glass breaks
    this.processPressureQueue();
    // 1b. Sections standing for their beat, and cascades walking on
    this.tickCollapse();

    // 2. Cool glowing ground scars & building thermal scars / heated steel
    for (let i = this.groundScars.length - 1; i >= 0; i--) {
      const s = this.groundScars[i];
      s.age += dt;
      s.heat = Math.max(0, 1 - s.age / 4.5);
      if (s.heat <= 0.005) this.groundScars.splice(i, 1);
    }
    for (let b = 0; b < this.thermalBeams.length; b++) {
      if (this.heatedThisStep.has(b)) continue;
      const coolUpdates = this.thermalBeams[b].cool(dt);
      if (coolUpdates.length > 0) {
        const offset = this.districtV2.buildings[b].bodyOffset;
        this.solver.setBodyHeat(coolUpdates.map((u) => ({ index: offset + u.index, heat: u.heat })));
      }
    }
    this.heatedThisStep.clear();
    const halfHeat = this.melt.coolHalves(dt);
    if (halfHeat.length > 0) this.solver.setBodyHeat(halfHeat);

    // 3. Advance occluded expanding blast shockwaves & dynamic explosion lights
    for (let i = this.activeCarWaves.length - 1; i >= 0; i--) {
      this.activeCarWaves[i].ttl -= dt;
      if (this.activeCarWaves[i].ttl <= 0) this.activeCarWaves.splice(i, 1);
    }
    this.blastManager.step(dt, {
      onShockRing: (center, innerR, outerR, ringStrength, occlusionFn) => {
        let isCarWave = false;
        for (let i = 0; i < this.activeCarWaves.length; i++) {
          const c = this.activeCarWaves[i].center;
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
          this.applyOccludedGlassRing(center, innerR, outerR, ringStrength, occlusionFn);
        }
      },
    });

    // 4. Advance multi-part car fuses, detonations, chain reactions, burnt flags & rolling black smoke
    if (this.streetPropsActive) {
      const spStep = this.districtV2.streetProps.step(dt);
      if (spStep.brokenBondIds.length > 0) {
        this.solver.breakBonds(spStep.brokenBondIds);
      }
      if (spStep.burntBodyIds.length > 0) {
        this.solver.markBodiesFlags(
          spStep.burntBodyIds.map((index) => ({ index, setMask: BodyFlag.Burnt })),
        );
      }
      if (spStep.debris.length > 0) {
        this.emitDebris(spStep.debris);
      }
      if (spStep.fluidEmitters.length > 0 || spStep.fluidPuffs.length > 0) {
        this.emitFluid(spStep.fluidEmitters, spStep.fluidPuffs);
      }

      for (const carId of spStep.detonatedCarIds) {
        const car = this.districtV2.streetProps.cars[carId];
        if (!car) continue;
        const val = 28_000;
        this.damageDollars += val;
        for (const bid of car.bodyIds) {
          this.districtV2.sweepGrid.removeBody(bid);
        }
        this.emit('carExploded', {
          piece: car.chassisBodyId,
          value: val,
          at: [car.center[0], car.center[1], car.center[2]],
          chain: car.chained,
        });
      }

      for (const cb of spStep.carBlasts) {
        this.activeCarWaves.push({
          center: [cb.center[0], cb.center[1], cb.center[2]],
          ttl: 0.45,
        });
        const wRes = this.blastManager.triggerWave({
          center: cb.center,
          radius: cb.radius,
          strength: cb.strength,
          occluders: this.cachedOccluders,
          kind: 'car',
        });
        this.emitFluid(wRes.fluidEmitters, wRes.fluidPuffs);
        this.solver.applyBlast({
          center: cb.center,
          radius: cb.radius * 1.45,
          strength: cb.strength * 0.65,
          upwardBias: 0.45,
        });
        const occFn = (target: Vec3) => computeWallOcclusion(cb.center, target, this.cachedOccluders);
        const secondary = this.districtV2.streetProps.applyBlastToCarsAndProps(
          cb.center,
          cb.radius * 1.35,
          cb.strength * 0.85,
          occFn,
          undefined,
          cb.carId,
        );
        this.applyStreetInteraction(secondary);
      }
      // The source parts already have launch velocities from the detonation.
      // Apply them after the surrounding pressure impulses have been queued.
      if (spStep.dynamicPatches.length > 0) {
        this.solver.setBodiesDynamic(spStep.dynamicPatches);
        for (const p of spStep.dynamicPatches) this.districtV2.sweepGrid.removeBody(p.index);
      }
      if (spStep.heatUpdates.length > 0) this.solver.setBodyHeat(spStep.heatUpdates);
    }

    // 5. Step GPU AVBD rigid bodies, 65k debris, and 16k 3D fluid grid
    this.solver.step(dt);
    this.debrisSim.step(dt);
    this.fluidSim.step(dt);

    // 6. Periodic non-blocking GPU readbacks
    this.scheduleStatsReadback();
    this.scheduleAsyncImpactAndCrushCheck();
    this.scheduleAutoCompaction();

    // 7. Dirty-checked renderer syncs
    this.syncRendererState();
  }

  update(dt: number): void {
    if (!(dt > 0) || !Number.isFinite(dt)) return;
    this.acc = Math.min(this.acc + dt, FIXED_DT * 2);
    let steps = 0;
    while (this.acc >= FIXED_DT - 1e-6 && steps < 2) {
      this.acc = Math.max(0, this.acc - FIXED_DT);
      this.stepFixed(FIXED_DT);
      steps++;
    }
  }

  async stepOnce(): Promise<void> {
    const generation = this.resetGeneration;
    this.stepFixed(FIXED_DT);
    // (api.ts: it resolves once everything it read back has been acted on: the stats, and the
    // impact and compaction readbacks, which change bodies, bonds and the ground when they land)
    const [stats] = await Promise.all([this.solver.readStats(), ...this.pendingReads]);
    if (generation !== this.resetGeneration) return;
    this.cachedSolverStats = stats;
    if (this.cachedSolverStats.activeCount > this.peakLoose) {
      this.peakLoose = this.cachedSolverStats.activeCount;
    }
  }

  render(camera: THREE.Camera): void {
    this.v2Renderer.render(camera);
  }

  resize(width: number, height: number): void {
    this.v2Renderer.resize(width, height);
  }

  setDust(on: boolean): void {
    if (this.dustOn === on) return;
    this.dustOn = on;
    this.v2Renderer.setDust(on);
    if (on) this.fluidSim.setObstacleBoxes(this.cachedOccluders);
    else this.fluidSim.reset();
  }

  reset(): void {
    this.resetGeneration++;
    this.cachedSolverStats = this.initialSolverStats;
    this.autoCompactionCounter = this.impactReadCounter = this.statsReadCounter = 0;
    this.heatedThisStep.clear();
    this.rngSeq = 1;
    this.fractureAttachments.clear();
    this.melt.reset();
    this.v2Renderer.clearCutHalves();
    this.exposedRebarCache = [];
    this.heightfield.reset();
    for (let b = 0; b < this.districtV2.buildings.length; b++) {
      const entry = this.districtV2.buildings[b];
      entry.sim.reset();
      entry.glass.reset();
      entry.rebar.reset();
      entry.down = false;
      this.thermalBeams[b].reset();
    }
    this.groundScars.length = 0;
    this.districtV2.streetProps.reset();
    this.blastManager.reset();
    this.pressureQueue.length = 0;
    this.activeCarWaves.length = 0;

    this.solver.reset(this.districtV2.bodies);
    this.solver.addBonds(this.districtV2.bonds);
    this.solver.uploadHeightfield(this.heightfield);
    this.v2Renderer.setBodyCount(this.solver.bodyCount);
    this.debrisSim.reset();
    this.v2Renderer.setDebrisCount(0);
    this.fluidSim.reset();

    this.districtV2.sweepGrid.populateFromDistrict({
      buildings: this.districtV2.buildings,
      streetPropsBuild: this.districtV2.streetPropsBuild,
      bodies: this.districtV2.bodies,
      totalGlassPanes: this.districtV2.totalGlassPanes,
    });

    this.destroyedBodies.fill(0);
    this.brokenPanes.fill(0);
    this.buildingDynamicActive.fill(0);
    this.buildingImpactCooldown.fill(0);
    this.buildingIdleChecks.fill(0);
    this.heldGroups = [];
    this.cascadeDue.fill(Infinity);

    this.damageDollars = 0;
    this.glassBrokenCount = 0;
    this.buildingsDownCount = 0;
    this.peakLoose = 0;
    this.fracturedPiecesCount = 0;
    this.spawnedVoronoiChunksCount = 0;
    this.groundBreaksCount = 0;
    this.prevVz.fill(0);
    this.prevZ.fill(NaN);
    this.groundWatch = 0;
    this.looseWatch = 0;
    this.restingInGrid.fill(0);
    this.looseMirror = NO_LOOSE;
    this.shovedAt.fill(-Infinity);
    this.bodyBuilding.fill(-1, Math.min(MAX_BODIES, this.districtV2.bodies.length));
    this.v2Renderer.clearKitFragments();
    this.compactedChunksCount = 0;
    this.moundMaxZ = 0;
    this.craterMinZ = 0;
    this.streetPropsActive = false;
    this.occludersDirty = true;
    this.glassDirty = true;
    this.rebarDirty = true;
    this.recomputeFloatingStanding(true);
    this.syncRendererState();
  }

  // -------------------------------------------------------------------------
  // Stats & Full Milestone 5 Telemetry
  // -------------------------------------------------------------------------

  stats(): WorldStats {
    const s = this.cachedSolverStats;
    const totalBodies = this.solver.bodyCount;
    const panes = this.districtV2.totalGlassPanes;
    return {
      pieces: totalBodies + panes,
      bodies: totalBodies,
      panes,
      fixed: s.staticCount,
      loose: s.activeCount,
      frozen: s.sleepingCount,
      carried: 0,
      gone: this.compactedChunksCount,
      looseCap: MAX_BODIES,
      peakLoose: Math.max(this.peakLoose, s.activeCount),
      glassBroken: this.glassBrokenCount,
      damage: Math.round(this.damageDollars),
      value: this.district.value,
      buildingsDown: this.buildingsDownCount,
      blocks: 0,
      time: this.simTime,
    };
  }

  v2Stats(): V2WorldStats {
    if (this.floatingDirty) {
      this.recomputeFloatingStanding();
    }

    let glassIntact = 0;
    let glassCracked = 0;
    let glassPartial = 0;
    let glassBroken = 0;
    let exposedRebarCount = 0;

    for (let b = 0; b < this.districtV2.buildings.length; b++) {
      const entry = this.districtV2.buildings[b];
      const gc = entry.glass.getCounts();
      glassIntact += gc.intact;
      glassCracked += gc.cracked;
      glassPartial += gc.partial;
      glassBroken += gc.broken;
      exposedRebarCount += entry.rebar.exposedCount;
    }

    const spStats = this.districtV2.streetProps.getStats();
    const dStats = this.debrisSim.getStats();
    const fStats = this.fluidSim.getStats();
    const s = this.cachedSolverStats;

    return {
      engine: 'v2',
      buildingsTotal: this.districtV2.buildings.length,
      buildingsDown: this.buildingsDownCount,
      bodyCount: this.solver.bodyCount,
      activeBodies: s.activeCount,
      sleepingBodies: s.sleepingCount,
      staticBodies: s.staticCount,
      bondCount: this.solver.bondCount,
      activeBonds: s.activeBondCount ?? 0,
      brokenBonds: s.brokenBondCount ?? 0,
      yieldedBonds: s.yieldedBondCount ?? 0,
      fracturedPieces: this.fracturedPiecesCount,
      spawnedVoronoiChunks: this.spawnedVoronoiChunksCount,
      groundBreaks: this.groundBreaksCount,
      exposedRebarCount,
      visibleRebarCount: this.exposedRebarCache.length,
      glassTotal: this.districtV2.totalGlassPanes,
      glassIntact,
      glassCracked,
      glassPartial,
      glassBroken,
      carsTotal: spStats.carsTotal,
      carsExploded: spStats.carsExploded,
      carsCrushed: spStats.carsCrushed,
      lampPostsTotal: spStats.lampPostsTotal,
      lampPostsBent: spStats.lampPostsBent,
      debrisActive: dStats.activeEstimate,
      fluidActivePuffs: fStats.activePuffsEstimate,
      compactedChunks: this.compactedChunksCount,
      moundMaxZ: this.moundMaxZ,
      craterMinZ: this.craterMinZ,
      gpuPhysicsMs: s.gpuPhysicsMs,
      gpuFluidMs: fStats.gpuFluidMs,
      gpuDebrisMs: dStats.gpuDebrisMs,
      nanBodies: s.nanCount,
      floatingStandingPieces: this.cachedFloatingStanding,
    };
  }
}
