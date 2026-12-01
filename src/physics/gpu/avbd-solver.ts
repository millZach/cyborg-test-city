// Custom WebGPU Breakable-Bond AVBD Rigid-Body Physics Solver (Milestone 1)
// Zero-copy GPU body buffer, spatial hash broadphase, OBB + Voronoi convex hull +
// deformable heightfield narrowphase, substepped 6-DOF Block-Jacobi AVBD solver,
// and support-graph sleep with zero-floating auto-wake.

import {
  BODY_HEAT_MASK,
  BODY_STRIDE_BYTES,
  BODY_STRIDE_FLOATS,
  BOND_STRIDE_BYTES,
  BOND_STRIDE_FLOATS,
  B_ANG_X,
  B_ANG_Y,
  B_ANG_Z,
  B_FLAGS,
  B_FRICTION,
  B_HALF_X,
  B_HALF_Y,
  B_HALF_Z,
  B_INV_I_X,
  B_INV_I_Y,
  B_INV_I_Z,
  B_INV_MASS,
  B_POS_X,
  B_POS_Y,
  B_POS_Z,
  B_PREV_POS_X,
  B_PREV_POS_Y,
  B_PREV_POS_Z,
  B_PREV_QUAT_W,
  B_PREV_QUAT_X,
  B_PREV_QUAT_Y,
  B_PREV_QUAT_Z,
  B_QUAT_W,
  B_QUAT_X,
  B_QUAT_Y,
  B_QUAT_Z,
  B_RESTITUTION,
  B_SHAPE_ID,
  B_SLEEP_TIMER,
  B_VEL_X,
  B_VEL_Y,
  B_VEL_Z,
  BodyFlag,
  BondFlag,
  GRAVITY_Z,
  MAX_BODY_BONDS,
  SHAPE_OBB,
  packBodyHeat,
  type BlastImpulse,
  type BodySpawn,
  type BondSpawn,
  type DynamicBodyPatch,
  type HeightfieldConfig,
  type PackedHullLibrary,
  type SolverConfig,
  type SolverStats,
  type StoreyImpactLoad,
  type Quat,
  type Vec3,
  type WakeVolume,
} from '../types.ts';
import { computeBodyInvInertia } from '../shapes.ts';
import type { DeformableHeightfield } from '../heightfield.ts';

import broadphaseWgsl from './broadphase.wgsl?raw';
import narrowphaseSource from './narrowphase.wgsl?raw';
import solveAvbdWgsl from './solve_avbd.wgsl?raw';
import sleepSource from './sleep.wgsl?raw';
import bondsWgsl from './bonds.wgsl?raw';
import { TYRE_CONTACT_WGSL } from '../tyre-profile.ts';

const narrowphaseWgsl = TYRE_CONTACT_WGSL + narrowphaseSource;
const sleepWgsl = TYRE_CONTACT_WGSL + sleepSource;

/** Broadphase buckets (a power of two). Every body, standing ones included, goes in each step: 131,072 keeps the 5x5 city's ~22k bodies at the load the 3x3 core's ~9.4k had in 65,536. */
export const HASH_TABLE_SIZE = 131072;
export const MAX_CELL_BODIES = 24;
export const MAX_BODY_CONTACTS = 20;
export const MAX_CONTACTS_CAP = 262144;
export const MAX_STORAGE_BUFFER_BINDING_SIZE = 128 * 1024 * 1024; // WebGPU default 128 MiB per-buffer limit
export const CONTACT_STRIDE_BYTES = 80; // 5 x vec4
export const AUX_HEADER_SIZE = 16;
export const SIM_PARAMS_STRIDE_BYTES = 256; // WebGPU minUniformBufferOffsetAlignment
export const STATS_BUFFER_BYTES = 128; // 32 x u32
export const KINEMATIC_PARKED_POS: readonly [number, number, number] = [-40000, -40000, -5000];

// Float offsets within one 128-byte (32-float, 8 x vec4) Bond record matching bonds.wgsl & solve_avbd.wgsl
export const BOND_BODY_A = 0; // bitcast u32
export const BOND_BODY_B = 1; // bitcast u32
export const BOND_FLAGS = 2; // bitcast u32 (BondFlag)
export const BOND_MATERIAL = 3; // bitcast u32 (StructuralMaterialId)

export const BOND_ANCHOR_A_X = 4;
export const BOND_ANCHOR_A_Y = 5;
export const BOND_ANCHOR_A_Z = 6;
export const BOND_K_POS = 7;

export const BOND_ANCHOR_B_X = 8;
export const BOND_ANCHOR_B_Y = 9;
export const BOND_ANCHOR_B_Z = 10;
export const BOND_K_ANG = 11;

export const BOND_REL_QUAT_X = 12;
export const BOND_REL_QUAT_Y = 13;
export const BOND_REL_QUAT_Z = 14;
export const BOND_REL_QUAT_W = 15;

export const BOND_LAM_POS_X = 16;
export const BOND_LAM_POS_Y = 17;
export const BOND_LAM_POS_Z = 18;
export const BOND_MAX_FORCE = 19;

export const BOND_LAM_ANG_X = 20;
export const BOND_LAM_ANG_Y = 21;
export const BOND_LAM_ANG_Z = 22;
export const BOND_MAX_MOMENT = 23;

export const BOND_YIELD_RATIO = 24;
export const BOND_MAX_PLASTIC_ANGLE = 25;
export const BOND_PLASTIC_ANGLE = 26;
export const BOND_UTILIZATION = 27;

export const BOND_AXIS_X = 28;
export const BOND_AXIS_Y = 29;
export const BOND_AXIS_Z = 30;
export const BOND_COMPLIANCE = 31;

// Scratch 4-byte view for exact f32 <-> u32 bitcasting on CPU
const _bitBuf = new ArrayBuffer(4);
const _bitF32 = new Float32Array(_bitBuf);
const _bitU32 = new Uint32Array(_bitBuf);

export function u32ToF32Bits(u: number): number {
  _bitU32[0] = u >>> 0;
  return _bitF32[0];
}

export function f32ToU32Bits(f: number): number {
  _bitF32[0] = f;
  return _bitU32[0] >>> 0;
}

/**
 * Packs a single BodySpawn into a 32-float (128-byte) slice matching types.ts and WGSL `struct Body`.
 */
export function packBody(
  spawn: BodySpawn,
  out: Float32Array,
  offsetFloats: number,
  hulls?: PackedHullLibrary,
): void {
  const mass = spawn.mass;
  const isStatic = mass <= 0 || ((spawn.flags ?? 0) & (BodyFlag.Static | BodyFlag.Kinematic)) !== 0;
  const invMass = isStatic ? 0 : 1 / mass;

  let qx = spawn.quat ? spawn.quat[0] : 0;
  let qy = spawn.quat ? spawn.quat[1] : 0;
  let qz = spawn.quat ? spawn.quat[2] : 0;
  let qw = spawn.quat ? spawn.quat[3] : 1;
  const qLen = Math.hypot(qx, qy, qz, qw);
  if (qLen > 1e-8) {
    qx /= qLen;
    qy /= qLen;
    qz /= qLen;
    qw /= qLen;
  } else {
    qx = 0;
    qy = 0;
    qz = 0;
    qw = 1;
  }

  const vx = spawn.vel ? spawn.vel[0] : 0;
  const vy = spawn.vel ? spawn.vel[1] : 0;
  const vz = spawn.vel ? spawn.vel[2] : 0;

  const wx = spawn.angVel ? spawn.angVel[0] : 0;
  const wy = spawn.angVel ? spawn.angVel[1] : 0;
  const wz = spawn.angVel ? spawn.angVel[2] : 0;

  const shapeId = (spawn.shapeId ?? SHAPE_OBB) >>> 0;
  let flags = (spawn.flags ?? BodyFlag.None) >>> 0;
  if (mass <= 0) {
    flags = (flags | BodyFlag.Static) >>> 0;
  }

  let invI: Vec3;
  if (isStatic) {
    invI = [0, 0, 0];
  } else if (hulls) {
    invI = computeBodyInvInertia(spawn.halfExtents, mass, shapeId, hulls);
  } else {
    // Analytic solid box inverse inertia fallback when hulls library is omitted
    const hx = Math.max(spawn.halfExtents[0], 1e-4);
    const hy = Math.max(spawn.halfExtents[1], 1e-4);
    const hz = Math.max(spawn.halfExtents[2], 1e-4);
    const k = mass / 3; // I = (1/12)*m*( (2y)^2 + (2z)^2 ) = (1/3)*m*(y^2 + z^2)
    invI = [
      1 / (k * (hy * hy + hz * hz)),
      1 / (k * (hx * hx + hz * hz)),
      1 / (k * (hx * hx + hy * hy)),
    ];
  }

  const friction = spawn.friction ?? 0.65;
  const restitution = spawn.restitution ?? 0.08;

  out[offsetFloats + B_POS_X] = spawn.pos[0];
  out[offsetFloats + B_POS_Y] = spawn.pos[1];
  out[offsetFloats + B_POS_Z] = spawn.pos[2];
  out[offsetFloats + B_INV_MASS] = invMass;

  out[offsetFloats + B_QUAT_X] = qx;
  out[offsetFloats + B_QUAT_Y] = qy;
  out[offsetFloats + B_QUAT_Z] = qz;
  out[offsetFloats + B_QUAT_W] = qw;

  out[offsetFloats + B_VEL_X] = vx;
  out[offsetFloats + B_VEL_Y] = vy;
  out[offsetFloats + B_VEL_Z] = vz;
  out[offsetFloats + B_SLEEP_TIMER] = 0;

  out[offsetFloats + B_ANG_X] = wx;
  out[offsetFloats + B_ANG_Y] = wy;
  out[offsetFloats + B_ANG_Z] = wz;
  out[offsetFloats + B_FLAGS] = u32ToF32Bits(flags);

  out[offsetFloats + B_INV_I_X] = invI[0];
  out[offsetFloats + B_INV_I_Y] = invI[1];
  out[offsetFloats + B_INV_I_Z] = invI[2];
  out[offsetFloats + B_FRICTION] = friction;

  out[offsetFloats + B_HALF_X] = spawn.halfExtents[0];
  out[offsetFloats + B_HALF_Y] = spawn.halfExtents[1];
  out[offsetFloats + B_HALF_Z] = spawn.halfExtents[2];
  out[offsetFloats + B_SHAPE_ID] = u32ToF32Bits(shapeId);

  out[offsetFloats + B_PREV_POS_X] = spawn.pos[0];
  out[offsetFloats + B_PREV_POS_Y] = spawn.pos[1];
  out[offsetFloats + B_PREV_POS_Z] = spawn.pos[2];
  out[offsetFloats + B_RESTITUTION] = restitution;

  out[offsetFloats + B_PREV_QUAT_X] = qx;
  out[offsetFloats + B_PREV_QUAT_Y] = qy;
  out[offsetFloats + B_PREV_QUAT_Z] = qz;
  out[offsetFloats + B_PREV_QUAT_W] = qw;
}

export function unpackBodyFlags(buf: Float32Array, offsetFloats: number): number {
  return f32ToU32Bits(buf[offsetFloats + B_FLAGS]);
}

export function unpackBodyShapeId(buf: Float32Array, offsetFloats: number): number {
  return f32ToU32Bits(buf[offsetFloats + B_SHAPE_ID]);
}

/**
 * Packs a zero-lag Kinematic player proxy (128-byte, 32-float `struct Body`) for GPU narrowphase
 * collision against awake and sleeping dynamic rubble.
 * - When `active === false`: parks at [-40000, -40000, -5000] with `Kinematic | Static | Parked` and 0.01m half-extents.
 * - When `active === true`: writes `pos`, `vel`, `prevPos = pos - vel * dt`, `halfExtents = [r, r, r]`,
 *   `shapeId = SHAPE_OBB`, `invMass = 0`, and `flags = BodyFlag.Kinematic` (not Parked, not Sleeping).
 */
export function packKinematicProxy(
  pos: Vec3,
  vel: Vec3,
  radius: number,
  active: boolean,
  out: Float32Array,
  offsetFloats = 0,
  dt = 1 / 60,
): void {
  const friction = 0.35;
  const restitution = 0.15;

  if (!active) {
    const px = KINEMATIC_PARKED_POS[0];
    const py = KINEMATIC_PARKED_POS[1];
    const pz = KINEMATIC_PARKED_POS[2];
    const parkedFlags = (BodyFlag.Kinematic | BodyFlag.Static | BodyFlag.Parked) >>> 0;

    out[offsetFloats + B_POS_X] = px;
    out[offsetFloats + B_POS_Y] = py;
    out[offsetFloats + B_POS_Z] = pz;
    out[offsetFloats + B_INV_MASS] = 0;

    out[offsetFloats + B_QUAT_X] = 0;
    out[offsetFloats + B_QUAT_Y] = 0;
    out[offsetFloats + B_QUAT_Z] = 0;
    out[offsetFloats + B_QUAT_W] = 1;

    out[offsetFloats + B_VEL_X] = 0;
    out[offsetFloats + B_VEL_Y] = 0;
    out[offsetFloats + B_VEL_Z] = 0;
    out[offsetFloats + B_SLEEP_TIMER] = 0;

    out[offsetFloats + B_ANG_X] = 0;
    out[offsetFloats + B_ANG_Y] = 0;
    out[offsetFloats + B_ANG_Z] = 0;
    out[offsetFloats + B_FLAGS] = u32ToF32Bits(parkedFlags);

    out[offsetFloats + B_INV_I_X] = 0;
    out[offsetFloats + B_INV_I_Y] = 0;
    out[offsetFloats + B_INV_I_Z] = 0;
    out[offsetFloats + B_FRICTION] = friction;

    out[offsetFloats + B_HALF_X] = 0.01;
    out[offsetFloats + B_HALF_Y] = 0.01;
    out[offsetFloats + B_HALF_Z] = 0.01;
    out[offsetFloats + B_SHAPE_ID] = u32ToF32Bits(SHAPE_OBB);

    out[offsetFloats + B_PREV_POS_X] = px;
    out[offsetFloats + B_PREV_POS_Y] = py;
    out[offsetFloats + B_PREV_POS_Z] = pz;
    out[offsetFloats + B_RESTITUTION] = restitution;

    out[offsetFloats + B_PREV_QUAT_X] = 0;
    out[offsetFloats + B_PREV_QUAT_Y] = 0;
    out[offsetFloats + B_PREV_QUAT_Z] = 0;
    out[offsetFloats + B_PREV_QUAT_W] = 1;
    return;
  }

  const px = Number.isFinite(pos[0]) ? pos[0] : 0;
  const py = Number.isFinite(pos[1]) ? pos[1] : 0;
  const pz = Number.isFinite(pos[2]) ? pos[2] : 0;
  const vx = Number.isFinite(vel[0]) ? vel[0] : 0;
  const vy = Number.isFinite(vel[1]) ? vel[1] : 0;
  const vz = Number.isFinite(vel[2]) ? vel[2] : 0;
  const r = Math.max(0.01, Number.isFinite(radius) ? radius : 0.5);
  const stepDt = dt > 0 && Number.isFinite(dt) ? dt : 1 / 60;

  out[offsetFloats + B_POS_X] = px;
  out[offsetFloats + B_POS_Y] = py;
  out[offsetFloats + B_POS_Z] = pz;
  out[offsetFloats + B_INV_MASS] = 0;

  out[offsetFloats + B_QUAT_X] = 0;
  out[offsetFloats + B_QUAT_Y] = 0;
  out[offsetFloats + B_QUAT_Z] = 0;
  out[offsetFloats + B_QUAT_W] = 1;

  out[offsetFloats + B_VEL_X] = vx;
  out[offsetFloats + B_VEL_Y] = vy;
  out[offsetFloats + B_VEL_Z] = vz;
  out[offsetFloats + B_SLEEP_TIMER] = 0;

  out[offsetFloats + B_ANG_X] = 0;
  out[offsetFloats + B_ANG_Y] = 0;
  out[offsetFloats + B_ANG_Z] = 0;
  out[offsetFloats + B_FLAGS] = u32ToF32Bits(BodyFlag.Kinematic >>> 0);

  out[offsetFloats + B_INV_I_X] = 0;
  out[offsetFloats + B_INV_I_Y] = 0;
  out[offsetFloats + B_INV_I_Z] = 0;
  out[offsetFloats + B_FRICTION] = friction;

  out[offsetFloats + B_HALF_X] = r;
  out[offsetFloats + B_HALF_Y] = r;
  out[offsetFloats + B_HALF_Z] = r;
  out[offsetFloats + B_SHAPE_ID] = u32ToF32Bits(SHAPE_OBB);

  out[offsetFloats + B_PREV_POS_X] = px - vx * stepDt;
  out[offsetFloats + B_PREV_POS_Y] = py - vy * stepDt;
  out[offsetFloats + B_PREV_POS_Z] = pz - vz * stepDt;
  out[offsetFloats + B_RESTITUTION] = restitution;

  out[offsetFloats + B_PREV_QUAT_X] = 0;
  out[offsetFloats + B_PREV_QUAT_Y] = 0;
  out[offsetFloats + B_PREV_QUAT_Z] = 0;
  out[offsetFloats + B_PREV_QUAT_W] = 1;
}

export interface SolverBufferLayout {
  maxBodies: number;
  maxBonds: number;
  maxContacts: number;
  buffers: Record<string, number>;
  maxSingleBufferBytes: number;
  totalBytes: number;
}

/**
 * Computes exact GPU buffer byte sizes for a given solver capacity so callers and tests can
 * verify WebGPU `maxStorageBufferBindingSize` (128 MiB) and VRAM budget compliance.
 */
export function computeSolverBufferLayout(opts: {
  maxBodies: number;
  maxBonds?: number;
  substeps?: number;
  heightfieldBytes?: number;
  hullDataBytes?: number;
}): SolverBufferLayout {
  const maxBodies = Math.max(1, opts.maxBodies);
  const maxBonds = Math.max(1, opts.maxBonds ?? Math.max(8192, maxBodies * 4));
  const substeps = Math.max(1, Math.min(8, opts.substeps ?? 4));
  const maxContacts = Math.min(MAX_CONTACTS_CAP, Math.max(32768, maxBodies * 16));

  const buffers: Record<string, number> = {
    'avbd-bodies': maxBodies * BODY_STRIDE_BYTES,
    'avbd-sim-params': substeps * SIM_PARAMS_STRIDE_BYTES,
    'avbd-action-params': 32,
    'avbd-body-aabbs': maxBodies * 32,
    'avbd-hash-grid': HASH_TABLE_SIZE * (1 + MAX_CELL_BODIES) * 4,
    'avbd-hull-data': Math.max(16, opts.hullDataBytes ?? 12288),
    'avbd-heightfield': Math.max(16, opts.heightfieldBytes ?? 256 * 256 * 4),
    'avbd-contacts': maxContacts * CONTACT_STRIDE_BYTES,
    'avbd-body-contact-list': maxBodies * MAX_BODY_CONTACTS * 4,
    'avbd-contact-aux': (AUX_HEADER_SIZE + maxBodies * 2) * 4,
    'avbd-pose-state': maxBodies * 2 * 32,
    'avbd-bonds': maxBonds * BOND_STRIDE_BYTES,
    'avbd-bond-incidence': maxBodies * (1 + MAX_BODY_BONDS) * 4,
    'avbd-indirect-args': 16,
    'avbd-stats': STATS_BUFFER_BYTES,
    'avbd-stats-read': STATS_BUFFER_BYTES,
  };

  let maxSingleBufferBytes = 0;
  let totalBytes = 0;
  for (const sz of Object.values(buffers)) {
    if (sz > maxSingleBufferBytes) maxSingleBufferBytes = sz;
    totalBytes += sz;
  }

  return {
    maxBodies,
    maxBonds,
    maxContacts,
    buffers,
    maxSingleBufferBytes,
    totalBytes,
  };
}

/**
 * Packs a single BondSpawn into a 32-float (128-byte, 8 x vec4) slice matching types.ts & WGSL `struct Bond`.
 * Units: force in kN (tonne*m/s^2), moment in kN*m, stiffnessPos in kN/m, stiffnessAng in kN*m/rad.
 */
export function packBond(spawn: BondSpawn, out: Float32Array, offsetFloats: number): void {
  const bodyA = spawn.bodyA >>> 0;
  const bodyB = spawn.bodyB >>> 0;
  const validPair = bodyA !== bodyB;

  let flags = validPair ? BondFlag.Active : BondFlag.Broken;
  if (spawn.ductile) {
    flags = (flags | BondFlag.Ductile) >>> 0;
  }

  let qx = spawn.relQuat ? spawn.relQuat[0] : 0;
  let qy = spawn.relQuat ? spawn.relQuat[1] : 0;
  let qz = spawn.relQuat ? spawn.relQuat[2] : 0;
  let qw = spawn.relQuat ? spawn.relQuat[3] : 1;
  const qLen = Math.hypot(qx, qy, qz, qw);
  if (qLen > 1e-8) {
    qx /= qLen;
    qy /= qLen;
    qz /= qLen;
    qw /= qLen;
  } else {
    qx = 0;
    qy = 0;
    qz = 0;
    qw = 1;
  }

  let ax = spawn.axisLocal ? spawn.axisLocal[0] : 1;
  let ay = spawn.axisLocal ? spawn.axisLocal[1] : 0;
  let az = spawn.axisLocal ? spawn.axisLocal[2] : 0;
  const aLen = Math.hypot(ax, ay, az);
  if (aLen > 1e-8) {
    ax /= aLen;
    ay /= aLen;
    az /= aLen;
  } else {
    ax = 1;
    ay = 0;
    az = 0;
  }

  const maxForce = Math.max(1e-3, spawn.maxForce);
  const maxMoment = Math.max(1e-3, spawn.maxMoment);
  const kPos =
    spawn.stiffnessPos !== undefined && spawn.stiffnessPos > 0
      ? spawn.stiffnessPos
      : Math.max(25000, maxForce * 50);
  const kAng =
    spawn.stiffnessAng !== undefined && spawn.stiffnessAng > 0
      ? spawn.stiffnessAng
      : Math.max(20000, maxMoment * 50);

  const yieldRatio = Math.max(0.1, Math.min(1.0, spawn.yieldRatio ?? (spawn.ductile ? 0.65 : 1.0)));
  const maxPlasticAngle = Math.max(0.01, spawn.maxPlasticAngle ?? (spawn.ductile ? 0.38 : 0.05));
  const compliance = Math.max(0, spawn.compliance ?? 0);

  // vec4 0: info (u32 bitcast)
  out[offsetFloats + BOND_BODY_A] = u32ToF32Bits(bodyA);
  out[offsetFloats + BOND_BODY_B] = u32ToF32Bits(bodyB);
  out[offsetFloats + BOND_FLAGS] = u32ToF32Bits(flags);
  out[offsetFloats + BOND_MATERIAL] = u32ToF32Bits(spawn.material >>> 0);

  // vec4 1: anchorA_kPos
  out[offsetFloats + BOND_ANCHOR_A_X] = spawn.anchorA[0];
  out[offsetFloats + BOND_ANCHOR_A_Y] = spawn.anchorA[1];
  out[offsetFloats + BOND_ANCHOR_A_Z] = spawn.anchorA[2];
  out[offsetFloats + BOND_K_POS] = kPos;

  // vec4 2: anchorB_kAng
  out[offsetFloats + BOND_ANCHOR_B_X] = spawn.anchorB[0];
  out[offsetFloats + BOND_ANCHOR_B_Y] = spawn.anchorB[1];
  out[offsetFloats + BOND_ANCHOR_B_Z] = spawn.anchorB[2];
  out[offsetFloats + BOND_K_ANG] = kAng;

  // vec4 3: relQuat
  out[offsetFloats + BOND_REL_QUAT_X] = qx;
  out[offsetFloats + BOND_REL_QUAT_Y] = qy;
  out[offsetFloats + BOND_REL_QUAT_Z] = qz;
  out[offsetFloats + BOND_REL_QUAT_W] = qw;

  // vec4 4: lamPos_maxF
  out[offsetFloats + BOND_LAM_POS_X] = 0;
  out[offsetFloats + BOND_LAM_POS_Y] = 0;
  out[offsetFloats + BOND_LAM_POS_Z] = 0;
  out[offsetFloats + BOND_MAX_FORCE] = maxForce;

  // vec4 5: lamAng_maxM
  out[offsetFloats + BOND_LAM_ANG_X] = 0;
  out[offsetFloats + BOND_LAM_ANG_Y] = 0;
  out[offsetFloats + BOND_LAM_ANG_Z] = 0;
  out[offsetFloats + BOND_MAX_MOMENT] = maxMoment;

  // vec4 6: plastic_util
  out[offsetFloats + BOND_YIELD_RATIO] = yieldRatio;
  out[offsetFloats + BOND_MAX_PLASTIC_ANGLE] = maxPlasticAngle;
  out[offsetFloats + BOND_PLASTIC_ANGLE] = 0;
  out[offsetFloats + BOND_UTILIZATION] = 0;

  // vec4 7: axis_comp
  out[offsetFloats + BOND_AXIS_X] = ax;
  out[offsetFloats + BOND_AXIS_Y] = ay;
  out[offsetFloats + BOND_AXIS_Z] = az;
  out[offsetFloats + BOND_COMPLIANCE] = compliance;
}

export function unpackBondInfo(
  buf: Float32Array,
  offsetFloats: number,
): { bodyA: number; bodyB: number; flags: number; material: number } {
  return {
    bodyA: f32ToU32Bits(buf[offsetFloats + BOND_BODY_A]),
    bodyB: f32ToU32Bits(buf[offsetFloats + BOND_BODY_B]),
    flags: f32ToU32Bits(buf[offsetFloats + BOND_FLAGS]),
    material: f32ToU32Bits(buf[offsetFloats + BOND_MATERIAL]),
  };
}

export interface PackedBondIncidence {
  /** Flat u32 buffer: [0..maxBodies-1] = bodyBondCount, [maxBodies..] = bodyBondList (entry = (bondIdx << 1) | isB). */
  data: Uint32Array;
  /** View of per-body incident bond counts (clamped to MAX_BODY_BONDS). */
  counts: Uint32Array;
  /** Number of bond endpoints dropped because a body exceeded MAX_BODY_BONDS. */
  overflowCount: number;
}

/**
 * Builds the flat GPU bondIncidence lookup table on CPU (uploaded once on setBonds/addBonds).
 */
export function buildBondIncidence(
  bonds: readonly Pick<BondSpawn, 'bodyA' | 'bodyB'>[],
  maxBodies: number,
): PackedBondIncidence {
  const data = new Uint32Array(maxBodies * (1 + MAX_BODY_BONDS));
  const counts = data.subarray(0, maxBodies);
  let overflowCount = 0;

  for (let bIdx = 0; bIdx < bonds.length; bIdx++) {
    const a = bonds[bIdx].bodyA;
    const b = bonds[bIdx].bodyB;
    if (a < 0 || b < 0 || a >= maxBodies || b >= maxBodies || a === b) {
      continue;
    }

    const cA = counts[a];
    if (cA < MAX_BODY_BONDS) {
      data[maxBodies + a * MAX_BODY_BONDS + cA] = ((bIdx << 1) | 0) >>> 0;
      counts[a] = cA + 1;
    } else {
      overflowCount++;
    }

    const cB = counts[b];
    if (cB < MAX_BODY_BONDS) {
      data[maxBodies + b * MAX_BODY_BONDS + cB] = ((bIdx << 1) | 1) >>> 0;
      counts[b] = cB + 1;
    } else {
      overflowCount++;
    }
  }

  return { data, counts, overflowCount };
}

export interface PackedHullBlob {
  data: Uint32Array;
  headersOff: number;
  vertsOff: number;
  planesOff: number;
  metaOff: number;
  indicesOff: number;
  hullCount: number;
}

/**
 * Concatenates all 5 PackedHullLibrary arrays into a single u32 GPU storage buffer
 * so narrowphase/sleep stay within WebGPU's 8-storage-buffer-per-stage default limit.
 */
export function packHullLibraryBlob(hulls: PackedHullLibrary): PackedHullBlob {
  const headersLen = Math.max(4, hulls.headers.length);
  const vertsLen = Math.max(4, hulls.verts.length);
  const planesLen = Math.max(4, hulls.facePlanes.length);
  const metaLen = Math.max(4, hulls.faceMeta.length);
  const indicesLen = Math.max(4, hulls.faceVertIndices.length);

  const headersOff = 0;
  const vertsOff = headersOff + headersLen;
  const planesOff = vertsOff + vertsLen;
  const metaOff = planesOff + planesLen;
  const indicesOff = metaOff + metaLen;
  const totalWords = indicesOff + indicesLen;

  const data = new Uint32Array(totalWords);
  data.set(hulls.headers, headersOff);

  const vertsAsU32 = new Uint32Array(hulls.verts.buffer, hulls.verts.byteOffset, hulls.verts.length);
  data.set(vertsAsU32, vertsOff);

  const planesAsU32 = new Uint32Array(
    hulls.facePlanes.buffer,
    hulls.facePlanes.byteOffset,
    hulls.facePlanes.length,
  );
  data.set(planesAsU32, planesOff);

  data.set(hulls.faceMeta, metaOff);
  data.set(hulls.faceVertIndices, indicesOff);

  return {
    data,
    headersOff,
    vertsOff,
    planesOff,
    metaOff,
    indicesOff,
    hullCount: hulls.templates.length,
  };
}

export const WGSL_SOURCES = {
  broadphase: broadphaseWgsl,
  narrowphase: narrowphaseWgsl,
  solveAvbd: solveAvbdWgsl,
  sleep: sleepWgsl,
} as const;

export const BONDS_WGSL_SOURCE = bondsWgsl;

/**
 * Inspects dynamic bodies descending fast (vz < -3.0 m/s) into the top Z-band of the highest
 * surviving standing storey beneath them, estimates downward dynamic slam force
 * (F_kN = mass * |vz| / 0.12) summed per storey grid zone, and returns StoreyImpactLoad[]
 * for progressive lower-storey crush-down in HeroBuildingSim.applyImpactOverload().
 */
export function computeDownwardImpactLoads(
  bodiesData: Float32Array,
  bodyCount: number,
  storeys: number,
  storeyHeight: number,
  halfFootprint: number,
  standingByStorey: Uint8Array,
): StoreyImpactLoad[] {
  if (storeys <= 0 || storeyHeight <= 0 || bodyCount <= 0 || halfFootprint <= 0) {
    return [];
  }

  const maxCount = Math.min(bodyCount, Math.floor(bodiesData.length / BODY_STRIDE_FLOATS));
  if (maxCount <= 0) return [];

  const maxStoreyIdx = Math.min(storeys, standingByStorey.length) - 1;
  if (maxStoreyIdx < 0) return [];

  // Quick check: if no storeys are standing at all, nothing to overload.
  let anyStanding = false;
  for (let s = 0; s <= maxStoreyIdx; s++) {
    if (standingByStorey[s] !== 0) {
      anyStanding = true;
      break;
    }
  }
  if (!anyStanding) return [];

  const GRID_N = 4;
  const footMargin = halfFootprint + 1.0;
  const invSpan = GRID_N / (2 * halfFootprint);
  const skipMask = BodyFlag.Static | BodyFlag.Kinematic | BodyFlag.Parked | BodyFlag.Sleeping;

  interface ZoneAccum {
    storey: number;
    forceKN: number;
    wx: number;
    wy: number;
  }
  const zones = new Map<number, ZoneAccum>();

  for (let i = 0; i < maxCount; i++) {
    const off = i * BODY_STRIDE_FLOATS;
    const invMass = bodiesData[off + B_INV_MASS];
    if (!(invMass > 0)) continue;

    const flags = f32ToU32Bits(bodiesData[off + B_FLAGS]);
    if ((flags & skipMask) !== 0) continue;

    const vz = bodiesData[off + B_VEL_Z];
    if (!(vz < -3.0)) continue;

    const px = bodiesData[off + B_POS_X];
    const py = bodiesData[off + B_POS_Y];
    const pz = bodiesData[off + B_POS_Z];
    if (
      !Number.isFinite(px) ||
      !Number.isFinite(py) ||
      !Number.isFinite(pz) ||
      Math.abs(px) > footMargin ||
      Math.abs(py) > footMargin
    ) {
      continue;
    }

    const hz = Math.max(0.1, bodiesData[off + B_HALF_Z]);
    const bodyBottom = pz - hz;
    const speedDown = -vz;

    // Find the highest surviving standing storey beneath (or at) this falling body.
    let hitStorey = -1;
    const upperMargin = Math.max(1.8, speedDown * 0.16);
    const lowerMargin = storeyHeight * 0.45;
    for (let s = maxStoreyIdx; s >= 0; s--) {
      if (standingByStorey[s] === 0) continue;
      const slabZ = (s + 1) * storeyHeight;
      if (slabZ <= pz + lowerMargin) {
        // Highest standing storey below this body — check if the body is inside its impact Z-band
        if (bodyBottom >= slabZ - lowerMargin && bodyBottom <= slabZ + upperMargin) {
          hitStorey = s;
        }
        break;
      }
    }

    if (hitStorey < 0) continue;

    const mass = 1 / invMass;
    const forceKN = (mass * speedDown) / 0.12;
    if (!(forceKN > 0) || !Number.isFinite(forceKN)) continue;

    const gx = Math.max(0, Math.min(GRID_N - 1, Math.floor((px + halfFootprint) * invSpan)));
    const gy = Math.max(0, Math.min(GRID_N - 1, Math.floor((py + halfFootprint) * invSpan)));
    const key = (hitStorey << 8) | (gy << 4) | gx;

    const prev = zones.get(key);
    if (prev) {
      prev.forceKN += forceKN;
      prev.wx += px * forceKN;
      prev.wy += py * forceKN;
    } else {
      zones.set(key, {
        storey: hitStorey,
        forceKN,
        wx: px * forceKN,
        wy: py * forceKN,
      });
    }
  }

  const loads: StoreyImpactLoad[] = [];
  for (const z of zones.values()) {
    loads.push({
      storey: z.storey,
      x: z.wx / z.forceKN,
      y: z.wy / z.forceKN,
      forceKN: z.forceKN,
    });
  }
  loads.sort((a, b) => b.forceKN - a.forceKN);
  return loads;
}

export interface GpuAvbdSolverOptions {
  device: GPUDevice;
  bodyBuffer?: GPUBuffer;
  hulls: PackedHullLibrary;
  heightfield: DeformableHeightfield;
  config: SolverConfig;
}

export class GpuAvbdSolver {
  readonly device: GPUDevice;
  readonly bodyBuffer: GPUBuffer;
  readonly maxBodies: number;
  readonly maxBonds: number;
  bodyCount = 0;
  bondCount = 0;

  private readonly ownsBodyBuffer: boolean;
  private readonly hulls: PackedHullLibrary;
  private readonly hullBlob: PackedHullBlob;
  private readonly maxContacts: number;
  private readonly substeps: number;
  private readonly iterations: number;
  private readonly cellSize: number;
  private readonly sleepLinThresh: number;
  private readonly sleepAngThresh: number;
  private readonly sleepTime: number;
  private hfConfig: HeightfieldConfig;

  // CPU mirror caches for fast targeted patching without GPU readback
  private readonly bodyFlagsCache: Uint32Array;
  private readonly bodyFrictionCache: Float32Array;
  private readonly bondFlagsCache: Uint32Array;
  private readonly bondIncidenceData: Uint32Array;
  private readonly kinematicStaging = new Float32Array(BODY_STRIDE_FLOATS);
  private readonly totalMemoryBytes: number;
  private bodyReadStagingBuf: GPUBuffer | null = null;
  private bodyReadStagingSize = 0;

  // GPU Buffers
  private readonly simParamsBuf: GPUBuffer;
  private readonly simParamsData: ArrayBuffer;
  private readonly actionParamsBuf: GPUBuffer;
  private readonly bodyAabbsBuf: GPUBuffer;
  private readonly hashGridBuf: GPUBuffer;
  private readonly hullDataBuf: GPUBuffer;
  private readonly heightfieldBuf: GPUBuffer;
  private readonly contactsBuf: GPUBuffer;
  private readonly bodyContactListBuf: GPUBuffer;
  private readonly contactAuxBuf: GPUBuffer;
  private readonly poseStateBuf: GPUBuffer;
  private readonly bondsBuf: GPUBuffer;
  private readonly bondIncidenceBuf: GPUBuffer;
  private readonly indirectArgsBuf: GPUBuffer;
  private readonly statsBuf: GPUBuffer;
  private readonly statsReadBuf: GPUBuffer;

  // Optional GPU timestamp query resources
  private readonly hasTimestamps: boolean;
  private readonly querySet: GPUQuerySet | null = null;
  private readonly timestampResolveBuf: GPUBuffer | null = null;
  private readonly timestampReadBuf: GPUBuffer | null = null;
  private timestampReadPending = false;
  private lastGpuPhysicsMs = 0;
  private lastCpuStepMs = 0;
  private stepCount = 0;

  // Pipelines
  private readonly clearGridPipeline: GPUComputePipeline;
  private readonly insertBodiesPipeline: GPUComputePipeline;
  private readonly narrowphaseHfPipeline: GPUComputePipeline;
  private readonly narrowphasePairsPipeline: GPUComputePipeline;
  private readonly prepareIndirectPipeline: GPUComputePipeline;
  private readonly integratePredictPipeline: GPUComputePipeline;
  private readonly solvePrimalPipeline: GPUComputePipeline;
  private readonly syncPosesPipeline: GPUComputePipeline;
  private readonly updateDualPipeline: GPUComputePipeline;
  private readonly prepareBondSubstepPipeline: GPUComputePipeline;
  private readonly updateBondDualPipeline: GPUComputePipeline;
  private readonly deriveVelPipeline: GPUComputePipeline;
  private readonly wakeBoxPipeline: GPUComputePipeline;
  private readonly applyBlastPipeline: GPUComputePipeline;
  private readonly propagateBondWakePipeline: GPUComputePipeline;
  private readonly updateSleepPipeline: GPUComputePipeline;
  private readonly clearStatsPipeline: GPUComputePipeline;
  private readonly computeStatsPipeline: GPUComputePipeline;

  // Bind Groups
  private readonly broadphaseBG: GPUBindGroup;
  private readonly narrowphaseBG: GPUBindGroup;
  private readonly solveBG: GPUBindGroup;
  private readonly bondsBG: GPUBindGroup;
  private readonly indirectBG: GPUBindGroup;
  private readonly sleepBG: GPUBindGroup;

  // Async readback serialization
  private statsReadChain: Promise<SolverStats> = Promise.resolve({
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
  });
  private bodyReadChain: Promise<void> = Promise.resolve();
  private bondReadChain: Promise<void> = Promise.resolve();
  private destroyed = false;

  constructor(opts: GpuAvbdSolverOptions) {
    this.device = opts.device;
    this.hulls = opts.hulls;
    this.maxBodies = Math.max(1, opts.config.maxBodies);
    this.maxBonds = Math.max(1, opts.config.maxBonds ?? Math.max(8192, this.maxBodies * 4));
    this.substeps = Math.max(1, Math.min(8, opts.config.substeps ?? 4));
    this.iterations = Math.max(1, Math.min(16, opts.config.iterations ?? 4));
    this.cellSize = opts.config.cellSize ?? 1.15;
    this.sleepLinThresh = opts.config.sleepLinearThreshold ?? 0.32;
    this.sleepAngThresh = opts.config.sleepAngularThreshold ?? 0.65;
    this.sleepTime = opts.config.sleepTime ?? 0.55;
    this.hfConfig = { ...opts.heightfield.config };
    this.maxContacts = Math.min(MAX_CONTACTS_CAP, Math.max(32768, this.maxBodies * 16));

    this.bodyFlagsCache = new Uint32Array(this.maxBodies);
    this.bodyFrictionCache = new Float32Array(this.maxBodies);
    this.bodyFrictionCache.fill(0.65);
    this.bondFlagsCache = new Uint32Array(this.maxBonds);
    this.bondIncidenceData = new Uint32Array(this.maxBodies * (1 + MAX_BODY_BONDS));

    // Zero-copy body buffer: use caller-provided GPUBuffer (e.g. Three.js StorageInstancedBufferAttribute) if given
    if (opts.bodyBuffer) {
      this.bodyBuffer = opts.bodyBuffer;
      this.ownsBodyBuffer = false;
    } else {
      this.bodyBuffer = this.device.createBuffer({
        label: 'avbd-bodies',
        size: this.maxBodies * BODY_STRIDE_BYTES,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      });
      this.ownsBodyBuffer = true;
    }

    // Uniform buffers (substeps slots of 256 bytes each for dynamic uniform offset)
    this.simParamsData = new ArrayBuffer(this.substeps * SIM_PARAMS_STRIDE_BYTES);
    this.simParamsBuf = this.device.createBuffer({
      label: 'avbd-sim-params',
      size: this.simParamsData.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.actionParamsBuf = this.device.createBuffer({
      label: 'avbd-action-params',
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // Broadphase & spatial hash buffers
    this.bodyAabbsBuf = this.device.createBuffer({
      label: 'avbd-body-aabbs',
      size: this.maxBodies * 32,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const hashGridWords = HASH_TABLE_SIZE * (1 + MAX_CELL_BODIES);
    this.hashGridBuf = this.device.createBuffer({
      label: 'avbd-hash-grid',
      size: hashGridWords * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    // Packed convex hull library buffer
    this.hullBlob = packHullLibraryBlob(opts.hulls);
    this.hullDataBuf = this.device.createBuffer({
      label: 'avbd-hull-data',
      size: Math.max(16, this.hullBlob.data.byteLength),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.hullDataBuf, 0, this.hullBlob.data as BufferSource);

    // Heightfield buffer
    const hfBytes = opts.heightfield.heights.byteLength;
    this.heightfieldBuf = this.device.createBuffer({
      label: 'avbd-heightfield',
      size: Math.max(16, hfBytes),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.uploadHeightfield(opts.heightfield);

    // Contacts & per-body contact incidence lists
    this.contactsBuf = this.device.createBuffer({
      label: 'avbd-contacts',
      size: this.maxContacts * CONTACT_STRIDE_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.bodyContactListBuf = this.device.createBuffer({
      label: 'avbd-body-contact-list',
      size: this.maxBodies * MAX_BODY_CONTACTS * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const auxWords = AUX_HEADER_SIZE + this.maxBodies * 2;
    this.contactAuxBuf = this.device.createBuffer({
      label: 'avbd-contact-aux',
      size: auxWords * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    // Combined solver pose snapshot ([0..maxBodies-1]) + inertial targets ([maxBodies..2*maxBodies-1])
    this.poseStateBuf = this.device.createBuffer({
      label: 'avbd-pose-state',
      size: this.maxBodies * 2 * 32,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    // Live breakable/plastic-yield 6-DOF structural bonds & per-body incident lookup table
    this.bondsBuf = this.device.createBuffer({
      label: 'avbd-bonds',
      size: this.maxBonds * BOND_STRIDE_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    this.bondIncidenceBuf = this.device.createBuffer({
      label: 'avbd-bond-incidence',
      size: this.bondIncidenceData.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.indirectArgsBuf = this.device.createBuffer({
      label: 'avbd-indirect-args',
      size: 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
    });

    // 128-byte stats reduction & readback buffers (body + contact + bond counters)
    this.statsBuf = this.device.createBuffer({
      label: 'avbd-stats',
      size: STATS_BUFFER_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    this.statsReadBuf = this.device.createBuffer({
      label: 'avbd-stats-read',
      size: STATS_BUFFER_BYTES,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    // Optional GPU timestamp queries
    this.hasTimestamps = this.device.features.has('timestamp-query');
    if (this.hasTimestamps) {
      this.querySet = this.device.createQuerySet({
        label: 'avbd-timestamps',
        type: 'timestamp',
        count: 2,
      });
      this.timestampResolveBuf = this.device.createBuffer({
        label: 'avbd-ts-resolve',
        size: 16,
        usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
      });
      this.timestampReadBuf = this.device.createBuffer({
        label: 'avbd-ts-read',
        size: 16,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
    }

    const memLayout = computeSolverBufferLayout({
      maxBodies: this.maxBodies,
      maxBonds: this.maxBonds,
      substeps: this.substeps,
      heightfieldBytes: hfBytes,
      hullDataBytes: this.hullBlob.data.byteLength,
    });
    this.totalMemoryBytes = memLayout.totalBytes + (this.hasTimestamps ? 32 : 0);

    // Compile WGSL Shader Modules
    const broadphaseMod = this.device.createShaderModule({ label: 'broadphase.wgsl', code: broadphaseWgsl });
    const narrowphaseMod = this.device.createShaderModule({ label: 'narrowphase.wgsl', code: narrowphaseWgsl });
    const solveMod = this.device.createShaderModule({ label: 'solve_avbd.wgsl', code: solveAvbdWgsl });
    const bondsMod = this.device.createShaderModule({ label: 'bonds.wgsl', code: bondsWgsl });
    const sleepMod = this.device.createShaderModule({ label: 'sleep.wgsl', code: sleepWgsl });

    // Explicit Bind Group Layouts (allows sharing one bind group across all entry points per module)
    const broadphaseBGL = this.device.createBindGroupLayout({
      label: 'avbd-broadphase-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    const narrowphaseBGL = this.device.createBindGroupLayout({
      label: 'avbd-narrowphase-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    const solveBGL = this.device.createBindGroupLayout({
      label: 'avbd-solve-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      ],
    });
    const bondsBGL = this.device.createBindGroupLayout({
      label: 'avbd-bonds-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    const indirectBGL = this.device.createBindGroupLayout({
      label: 'avbd-indirect-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    const sleepBGL = this.device.createBindGroupLayout({
      label: 'avbd-sleep-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 9, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      ],
    });

    const broadphasePL = this.device.createPipelineLayout({ bindGroupLayouts: [broadphaseBGL] });
    const narrowphasePL = this.device.createPipelineLayout({ bindGroupLayouts: [narrowphaseBGL] });
    const solvePL = this.device.createPipelineLayout({ bindGroupLayouts: [solveBGL] });
    const bondsPL = this.device.createPipelineLayout({ bindGroupLayouts: [bondsBGL] });
    const prepareIndirectPL = this.device.createPipelineLayout({ bindGroupLayouts: [solveBGL, indirectBGL] });
    const sleepPL = this.device.createPipelineLayout({ bindGroupLayouts: [sleepBGL] });

    // Create Compute Pipelines
    this.clearGridPipeline = this.device.createComputePipeline({
      label: 'clear_grid',
      layout: broadphasePL,
      compute: { module: broadphaseMod, entryPoint: 'clear_grid' },
    });
    this.insertBodiesPipeline = this.device.createComputePipeline({
      label: 'insert_bodies',
      layout: broadphasePL,
      compute: { module: broadphaseMod, entryPoint: 'insert_bodies' },
    });

    this.narrowphaseHfPipeline = this.device.createComputePipeline({
      label: 'narrowphase_hf',
      layout: narrowphasePL,
      compute: { module: narrowphaseMod, entryPoint: 'narrowphase_hf' },
    });
    this.narrowphasePairsPipeline = this.device.createComputePipeline({
      label: 'narrowphase_pairs',
      layout: narrowphasePL,
      compute: { module: narrowphaseMod, entryPoint: 'narrowphase_pairs' },
    });

    this.prepareIndirectPipeline = this.device.createComputePipeline({
      label: 'prepare_indirect',
      layout: prepareIndirectPL,
      compute: { module: solveMod, entryPoint: 'prepare_indirect' },
    });
    this.integratePredictPipeline = this.device.createComputePipeline({
      label: 'integrate_predict',
      layout: solvePL,
      compute: { module: solveMod, entryPoint: 'integrate_predict' },
    });
    this.solvePrimalPipeline = this.device.createComputePipeline({
      label: 'solve_primal',
      layout: solvePL,
      compute: { module: solveMod, entryPoint: 'solve_primal' },
    });
    this.syncPosesPipeline = this.device.createComputePipeline({
      label: 'sync_poses',
      layout: solvePL,
      compute: { module: solveMod, entryPoint: 'sync_poses' },
    });
    this.updateDualPipeline = this.device.createComputePipeline({
      label: 'update_dual',
      layout: solvePL,
      compute: { module: solveMod, entryPoint: 'update_dual' },
    });
    this.prepareBondSubstepPipeline = this.device.createComputePipeline({
      label: 'prepare_bond_substep',
      layout: bondsPL,
      compute: { module: bondsMod, entryPoint: 'prepare_bond_substep' },
    });
    this.updateBondDualPipeline = this.device.createComputePipeline({
      label: 'update_bond_dual',
      layout: bondsPL,
      compute: { module: bondsMod, entryPoint: 'update_bond_dual' },
    });
    this.deriveVelPipeline = this.device.createComputePipeline({
      label: 'derive_velocities',
      layout: solvePL,
      compute: { module: solveMod, entryPoint: 'derive_velocities' },
    });

    this.wakeBoxPipeline = this.device.createComputePipeline({
      label: 'wake_box',
      layout: sleepPL,
      compute: { module: sleepMod, entryPoint: 'wake_box' },
    });
    this.applyBlastPipeline = this.device.createComputePipeline({
      label: 'apply_blast',
      layout: sleepPL,
      compute: { module: sleepMod, entryPoint: 'apply_blast' },
    });
    this.propagateBondWakePipeline = this.device.createComputePipeline({
      label: 'propagate_bond_wake',
      layout: sleepPL,
      compute: { module: sleepMod, entryPoint: 'propagate_bond_wake' },
    });
    this.updateSleepPipeline = this.device.createComputePipeline({
      label: 'update_sleep',
      layout: sleepPL,
      compute: { module: sleepMod, entryPoint: 'update_sleep' },
    });
    this.clearStatsPipeline = this.device.createComputePipeline({
      label: 'clear_stats',
      layout: sleepPL,
      compute: { module: sleepMod, entryPoint: 'clear_stats' },
    });
    this.computeStatsPipeline = this.device.createComputePipeline({
      label: 'compute_stats',
      layout: sleepPL,
      compute: { module: sleepMod, entryPoint: 'compute_stats' },
    });

    // Create Bind Groups (binding 0 size = 128 bytes per dynamic slice)
    const simSlice = { buffer: this.simParamsBuf, offset: 0, size: 128 };
    this.broadphaseBG = this.device.createBindGroup({
      label: 'avbd-broadphase-bg',
      layout: broadphaseBGL,
      entries: [
        { binding: 0, resource: simSlice },
        { binding: 1, resource: { buffer: this.bodyBuffer } },
        { binding: 2, resource: { buffer: this.bodyAabbsBuf } },
        { binding: 3, resource: { buffer: this.hashGridBuf } },
        { binding: 4, resource: { buffer: this.contactAuxBuf } },
      ],
    });
    this.narrowphaseBG = this.device.createBindGroup({
      label: 'avbd-narrowphase-bg',
      layout: narrowphaseBGL,
      entries: [
        { binding: 0, resource: simSlice },
        { binding: 1, resource: { buffer: this.bodyBuffer } },
        { binding: 2, resource: { buffer: this.bodyAabbsBuf } },
        { binding: 3, resource: { buffer: this.hashGridBuf } },
        { binding: 4, resource: { buffer: this.hullDataBuf } },
        { binding: 5, resource: { buffer: this.heightfieldBuf } },
        { binding: 6, resource: { buffer: this.contactsBuf } },
        { binding: 7, resource: { buffer: this.bodyContactListBuf } },
        { binding: 8, resource: { buffer: this.contactAuxBuf } },
      ],
    });
    this.solveBG = this.device.createBindGroup({
      label: 'avbd-solve-bg',
      layout: solveBGL,
      entries: [
        { binding: 0, resource: simSlice },
        { binding: 1, resource: { buffer: this.bodyBuffer } },
        { binding: 2, resource: { buffer: this.poseStateBuf } },
        { binding: 3, resource: { buffer: this.contactsBuf } },
        { binding: 4, resource: { buffer: this.bodyContactListBuf } },
        { binding: 5, resource: { buffer: this.contactAuxBuf } },
        { binding: 6, resource: { buffer: this.bondsBuf } },
        { binding: 7, resource: { buffer: this.bondIncidenceBuf } },
      ],
    });
    this.bondsBG = this.device.createBindGroup({
      label: 'avbd-bonds-bg',
      layout: bondsBGL,
      entries: [
        { binding: 0, resource: simSlice },
        { binding: 1, resource: { buffer: this.bodyBuffer } },
        { binding: 2, resource: { buffer: this.poseStateBuf } },
        { binding: 3, resource: { buffer: this.bondsBuf } },
        { binding: 4, resource: { buffer: this.contactAuxBuf } },
      ],
    });
    this.indirectBG = this.device.createBindGroup({
      label: 'avbd-indirect-bg',
      layout: indirectBGL,
      entries: [
        { binding: 0, resource: { buffer: this.indirectArgsBuf } },
      ],
    });
    this.sleepBG = this.device.createBindGroup({
      label: 'avbd-sleep-bg',
      layout: sleepBGL,
      entries: [
        { binding: 0, resource: simSlice },
        { binding: 1, resource: { buffer: this.actionParamsBuf } },
        { binding: 2, resource: { buffer: this.bodyBuffer } },
        { binding: 3, resource: { buffer: this.bodyAabbsBuf } },
        { binding: 4, resource: { buffer: this.hashGridBuf } },
        { binding: 5, resource: { buffer: this.hullDataBuf } },
        { binding: 6, resource: { buffer: this.heightfieldBuf } },
        { binding: 7, resource: { buffer: this.contactAuxBuf } },
        { binding: 8, resource: { buffer: this.statsBuf } },
        { binding: 9, resource: { buffer: this.bondsBuf } },
      ],
    });

    // Write initial SimParams so wakeBox / applyBlast / readStats work before first step()
    this.writeSimParams(1 / 60);
  }

  private writeSimParams(dt: number): void {
    const subDt = dt / this.substeps;
    const invSubDt = 1 / subDt;
    const hfW = this.hfConfig.width;
    const hfH = this.hfConfig.height;
    const hfExtent = this.hfConfig.extent;
    const hfCellX = (2 * hfExtent) / Math.max(1, hfW - 1);
    const hfCellY = (2 * hfExtent) / Math.max(1, hfH - 1);

    for (let s = 0; s < this.substeps; s++) {
      const byteOff = s * SIM_PARAMS_STRIDE_BYTES;
      const u32 = new Uint32Array(this.simParamsData, byteOff, 32);
      const f32 = new Float32Array(this.simParamsData, byteOff, 32);

      u32[0] = this.bodyCount >>> 0;
      u32[1] = this.maxBodies >>> 0;
      u32[2] = this.maxContacts >>> 0;
      u32[3] = HASH_TABLE_SIZE >>> 0;

      f32[4] = dt;
      f32[5] = subDt;
      f32[6] = invSubDt;
      f32[7] = GRAVITY_Z;

      f32[8] = this.cellSize;
      f32[9] = 1 / this.cellSize;
      u32[10] = hfW >>> 0;
      u32[11] = hfH >>> 0;

      f32[12] = hfExtent;
      f32[13] = 1 / hfCellX;
      f32[14] = 1 / hfCellY;
      f32[15] = hfCellX;

      f32[16] = hfCellY;
      f32[17] = this.sleepLinThresh;
      f32[18] = this.sleepAngThresh;
      f32[19] = this.sleepTime;

      u32[20] = this.hullBlob.headersOff >>> 0;
      u32[21] = this.hullBlob.vertsOff >>> 0;
      u32[22] = this.hullBlob.planesOff >>> 0;
      u32[23] = this.hullBlob.metaOff >>> 0;

      u32[24] = this.hullBlob.indicesOff >>> 0;
      u32[25] = this.hullBlob.hullCount >>> 0;
      u32[26] = s >>> 0;
      u32[27] = this.bondCount >>> 0;

      f32[28] = 0.005; // penSlop
      f32[29] = 2.5;   // betaInit
      f32[30] = 80.0;  // betaMax
      f32[31] = 0.990; // damping
    }

    this.device.queue.writeBuffer(this.simParamsBuf, 0, this.simParamsData);
  }

  /**
   * Appends bodies directly into the GPU bodyBuffer and returns the starting body index.
   */
  addBodies(spawns: BodySpawn[]): number {
    if (this.destroyed || spawns.length === 0) {
      return this.bodyCount;
    }
    const startIdx = this.bodyCount;
    const avail = this.maxBodies - startIdx;
    const count = Math.min(spawns.length, avail);
    if (count <= 0) {
      return startIdx;
    }

    const staging = new Float32Array(count * BODY_STRIDE_FLOATS);
    for (let i = 0; i < count; i++) {
      const off = i * BODY_STRIDE_FLOATS;
      packBody(spawns[i], staging, off, this.hulls);
      this.bodyFlagsCache[startIdx + i] = f32ToU32Bits(staging[off + B_FLAGS]);
      this.bodyFrictionCache[startIdx + i] = staging[off + B_FRICTION];
    }

    this.device.queue.writeBuffer(
      this.bodyBuffer,
      startIdx * BODY_STRIDE_BYTES,
      staging as BufferSource,
    );
    this.bodyCount = startIdx + count;
    this.writeSimParams(1 / 60);
    return startIdx;
  }

  /**
   * Replaces all live structural bonds on the GPU, rebuilding the incident bodyBondList once on CPU.
   */
  setBonds(bonds: BondSpawn[]): void {
    if (this.destroyed) return;
    const count = Math.min(bonds.length, this.maxBonds);
    this.bondCount = count;
    this.bondIncidenceData.fill(0);

    if (count > 0) {
      const staging = new Float32Array(count * BOND_STRIDE_FLOATS);
      const slice = bonds.length === count ? bonds : bonds.slice(0, count);
      for (let i = 0; i < count; i++) {
        const off = i * BOND_STRIDE_FLOATS;
        packBond(slice[i], staging, off);
        this.bondFlagsCache[i] = f32ToU32Bits(staging[off + BOND_FLAGS]);
      }
      const incidence = buildBondIncidence(slice, this.maxBodies);
      this.bondIncidenceData.set(incidence.data);

      this.device.queue.writeBuffer(this.bondsBuf, 0, staging as BufferSource);
      this.device.queue.writeBuffer(this.bondIncidenceBuf, 0, this.bondIncidenceData as BufferSource);
    }

    this.writeSimParams(1 / 60);
  }

  /**
   * Appends additional structural bonds to the GPU bond buffer and updates the incident lookup table.
   */
  addBonds(bonds: BondSpawn[]): number {
    if (this.destroyed || bonds.length === 0) {
      return this.bondCount;
    }
    const startIdx = this.bondCount;
    const avail = this.maxBonds - startIdx;
    const count = Math.min(bonds.length, avail);
    if (count <= 0) {
      return startIdx;
    }

    const staging = new Float32Array(count * BOND_STRIDE_FLOATS);
    const counts = this.bondIncidenceData.subarray(0, this.maxBodies);

    for (let i = 0; i < count; i++) {
      const bIdx = startIdx + i;
      const off = i * BOND_STRIDE_FLOATS;
      const sp = bonds[i];
      packBond(sp, staging, off);
      this.bondFlagsCache[bIdx] = f32ToU32Bits(staging[off + BOND_FLAGS]);

      const a = sp.bodyA;
      const b = sp.bodyB;
      if (a >= 0 && b >= 0 && a < this.maxBodies && b < this.maxBodies && a !== b) {
        const cA = counts[a];
        if (cA < MAX_BODY_BONDS) {
          this.bondIncidenceData[this.maxBodies + a * MAX_BODY_BONDS + cA] = ((bIdx << 1) | 0) >>> 0;
          counts[a] = cA + 1;
        }
        const cB = counts[b];
        if (cB < MAX_BODY_BONDS) {
          this.bondIncidenceData[this.maxBodies + b * MAX_BODY_BONDS + cB] = ((bIdx << 1) | 1) >>> 0;
          counts[b] = cB + 1;
        }
      }
    }

    this.device.queue.writeBuffer(
      this.bondsBuf,
      startIdx * BOND_STRIDE_BYTES,
      staging as BufferSource,
    );
    this.device.queue.writeBuffer(this.bondIncidenceBuf, 0, this.bondIncidenceData as BufferSource);
    this.bondCount = startIdx + count;
    this.writeSimParams(1 / 60);
    return startIdx;
  }

  /**
   * Immediately marks the specified bonds Broken (clearing Active and zeroing dual forces/moments) on GPU.
   */
  breakBonds(bondIds: number[]): void {
    if (this.destroyed || bondIds.length === 0 || this.bondCount === 0) return;

    const flagWord = new Uint32Array(1);
    const zeroDual = new Float32Array(3);

    for (let i = 0; i < bondIds.length; i++) {
      const bIdx = bondIds[i];
      if (bIdx < 0 || bIdx >= this.bondCount) continue;

      const nextFlags = ((this.bondFlagsCache[bIdx] & ~BondFlag.Active) | BondFlag.Broken) >>> 0;
      this.bondFlagsCache[bIdx] = nextFlags;
      flagWord[0] = nextFlags;

      const baseBytes = bIdx * BOND_STRIDE_BYTES;
      // info.z (flags) at +8 bytes
      this.device.queue.writeBuffer(this.bondsBuf, baseBytes + BOND_FLAGS * 4, flagWord as BufferSource);
      // Zero lamPos.xyz (+64 bytes, 12B) and lamAng.xyz (+80 bytes, 12B) while preserving maxForce/maxMoment
      this.device.queue.writeBuffer(this.bondsBuf, baseBytes + BOND_LAM_POS_X * 4, zeroDual as BufferSource);
      this.device.queue.writeBuffer(this.bondsBuf, baseBytes + BOND_LAM_ANG_X * 4, zeroDual as BufferSource);
    }
  }

  /** Exposes the GPU heightfield storage buffer so secondary passes (e.g. GpuDebrisSim) can share it zero-copy. */
  get heightfieldBuffer(): GPUBuffer {
    return this.heightfieldBuf;
  }

  /**
   * Transitions static standing bodies to live dynamic rigid bodies without resetting other bodies
   * or altering their standing poses (pos/quat/prevPos/prevQuat/halfExtents/shapeId remain intact).
   */
  setBodiesDynamic(patches: DynamicBodyPatch[]): void {
    if (this.destroyed || patches.length === 0 || this.bodyCount === 0) return;

    const invMassStaging = new Float32Array(patches.length);
    const blockStaging = new Float32Array(patches.length * 12); // vel_sleep(4) + ang_flags(4) + invI_fric(4)
    const clearMask = ~(BodyFlag.Static | BodyFlag.Sleeping | BodyFlag.WakePending | BodyFlag.Kinematic);

    for (let i = 0; i < patches.length; i++) {
      const p = patches[i];
      if (p.index < 0 || p.index >= this.bodyCount || p.mass <= 0) continue;

      const invMass = 1 / p.mass;
      const invI = computeBodyInvInertia(p.halfExtents, p.mass, p.shapeId, this.hulls);
      const existingHeat = this.bodyFlagsCache[p.index] & BODY_HEAT_MASK;
      const existingBurnt = this.bodyFlagsCache[p.index] & BodyFlag.Burnt;
      const baseFlags =
        p.flags !== undefined
          ? ((((p.flags & BODY_HEAT_MASK) !== 0 ? p.flags : (p.flags | existingHeat)) | existingBurnt) >>> 0)
          : this.bodyFlagsCache[p.index];
      const nextFlags = (baseFlags & clearMask) >>> 0;
      this.bodyFlagsCache[p.index] = nextFlags;

      const vx = p.vel ? p.vel[0] : 0;
      const vy = p.vel ? p.vel[1] : 0;
      const vz = p.vel ? p.vel[2] : 0;
      const wx = p.angVel ? p.angVel[0] : 0;
      const wy = p.angVel ? p.angVel[1] : 0;
      const wz = p.angVel ? p.angVel[2] : 0;
      const friction = this.bodyFrictionCache[p.index];

      invMassStaging[i] = invMass;
      const bOff = i * 12;
      blockStaging[bOff + 0] = vx;
      blockStaging[bOff + 1] = vy;
      blockStaging[bOff + 2] = vz;
      blockStaging[bOff + 3] = -0.6; // sleepTimer grace period so newly detached bodies move immediately
      blockStaging[bOff + 4] = wx;
      blockStaging[bOff + 5] = wy;
      blockStaging[bOff + 6] = wz;
      blockStaging[bOff + 7] = u32ToF32Bits(nextFlags);
      blockStaging[bOff + 8] = invI[0];
      blockStaging[bOff + 9] = invI[1];
      blockStaging[bOff + 10] = invI[2];
      blockStaging[bOff + 11] = friction;

      const bodyBase = p.index * BODY_STRIDE_BYTES;
      this.device.queue.writeBuffer(
        this.bodyBuffer,
        bodyBase + B_INV_MASS * 4,
        invMassStaging.subarray(i, i + 1) as BufferSource,
      );
      this.device.queue.writeBuffer(
        this.bodyBuffer,
        bodyBase + B_VEL_X * 4,
        blockStaging.subarray(bOff, bOff + 12) as BufferSource,
      );
    }
  }

  /**
   * Parks replaced Level-0 concrete/facade bodies far out of bounds, zeroes invMass/vel/ang/invI,
   * sets BodyFlag.Static | BodyFlag.Parked, and clears Sleeping/WakePending so broadphase, sleep,
   * stats, and the zero-copy renderer skip them cleanly.
   */
  parkBodies(indices: number[]): void {
    if (this.destroyed || indices.length === 0 || this.bodyCount === 0) return;

    const posInvMass = new Float32Array([-40000, -40000, -5000, 0]);
    const prevPos = new Float32Array([-40000, -40000, -5000]);
    const kinStaging = new Float32Array(indices.length * 12); // vel_sleep(4) + ang_flags(4) + invI_fric(4)
    const clearMask = ~(BodyFlag.Sleeping | BodyFlag.WakePending);

    for (let i = 0; i < indices.length; i++) {
      const idx = indices[i];
      if (idx < 0 || idx >= this.bodyCount) continue;

      const nextFlags =
        (((this.bodyFlagsCache[idx] & clearMask) | BodyFlag.Static | BodyFlag.Parked) >>> 0);
      this.bodyFlagsCache[idx] = nextFlags;

      const off = i * 12;
      kinStaging[off + 7] = u32ToF32Bits(nextFlags);
      kinStaging[off + 11] = this.bodyFrictionCache[idx];

      const bodyBase = idx * BODY_STRIDE_BYTES;
      this.device.queue.writeBuffer(this.bodyBuffer, bodyBase + B_POS_X * 4, posInvMass as BufferSource);
      this.device.queue.writeBuffer(
        this.bodyBuffer,
        bodyBase + B_VEL_X * 4,
        kinStaging.subarray(off, off + 12) as BufferSource,
      );
      this.device.queue.writeBuffer(this.bodyBuffer, bodyBase + B_PREV_POS_X * 4, prevPos as BufferSource);
    }
  }

  /**
   * Updates bits 16..23 (BODY_HEAT_MASK) of Body.flags in bodyBuffer for real-time thermal glow
   * while cleanly preserving all lower flag bits 0..15.
   */
  setBodyHeat(updates: { index: number; heat: number }[]): void {
    if (this.destroyed || updates.length === 0 || this.bodyCount === 0) return;

    const flagStaging = new Uint32Array(updates.length);
    for (let i = 0; i < updates.length; i++) {
      const u = updates[i];
      if (u.index < 0 || u.index >= this.bodyCount) continue;

      const prevFlags = this.bodyFlagsCache[u.index];
      const nextFlags = packBodyHeat(prevFlags, u.heat);
      if (nextFlags === prevFlags) continue;

      this.bodyFlagsCache[u.index] = nextFlags;
      flagStaging[i] = nextFlags;
      this.device.queue.writeBuffer(
        this.bodyBuffer,
        u.index * BODY_STRIDE_BYTES + B_FLAGS * 4,
        flagStaging.subarray(i, i + 1) as BufferSource,
      );
    }
  }

  /**
   * Cleanly sets and/or clears flag bits (e.g. BodyFlag.Burnt) in bodyBuffer on GPU
   * without touching pos/vel/quat/heat/paint bits.
   */
  markBodiesFlags(updates: { index: number; setMask?: number; clearMask?: number }[]): void {
    if (this.destroyed || updates.length === 0 || this.bodyCount === 0) return;

    const flagStaging = new Uint32Array(updates.length);
    for (let i = 0; i < updates.length; i++) {
      const u = updates[i];
      if (u.index < 0 || u.index >= this.bodyCount) continue;

      const prevFlags = this.bodyFlagsCache[u.index];
      const cleared = u.clearMask !== undefined ? (prevFlags & ~u.clearMask) >>> 0 : prevFlags;
      const nextFlags = u.setMask !== undefined ? (cleared | u.setMask) >>> 0 : cleared;
      if (nextFlags === prevFlags) continue;

      this.bodyFlagsCache[u.index] = nextFlags;
      flagStaging[i] = nextFlags;
      this.device.queue.writeBuffer(
        this.bodyBuffer,
        u.index * BODY_STRIDE_BYTES + B_FLAGS * 4,
        flagStaging.subarray(i, i + 1) as BufferSource,
      );
    }
  }

  /**
   * Moves Static bodies to a new pose (position and orientation, the previous pose too, so the
   * solver reads no velocity into it): a member the beams have nearly cut through sagging
   * (destruction/melt-cut.ts). Bodies that are not Static are left alone.
   */
  setStaticPoses(updates: { index: number; pos: Vec3; quat: Quat }[]): void {
    if (this.destroyed || updates.length === 0 || this.bodyCount === 0) return;
    const pose = new Float32Array(8);
    for (const u of updates) {
      if (u.index < 0 || u.index >= this.bodyCount) continue;
      if ((this.bodyFlagsCache[u.index] & BodyFlag.Static) === 0) continue;
      const base = u.index * BODY_STRIDE_BYTES;
      pose.set([u.pos[0], u.pos[1], u.pos[2]], 0);
      pose.set(u.quat, 4);
      this.device.queue.writeBuffer(this.bodyBuffer, base + B_POS_X * 4, pose.subarray(0, 3) as BufferSource);
      this.device.queue.writeBuffer(this.bodyBuffer, base + B_QUAT_X * 4, pose.subarray(4, 8) as BufferSource);
      this.device.queue.writeBuffer(this.bodyBuffer, base + B_PREV_POS_X * 4, pose.subarray(0, 3) as BufferSource);
      this.device.queue.writeBuffer(this.bodyBuffer, base + B_PREV_QUAT_X * 4, pose.subarray(4, 8) as BufferSource);
    }
  }

  /**
   * Updates half_shape.xyz (half-extents) in bodyBuffer without altering shapeId or pose/velocity
   * (e.g. physically flattening/crushing a car cabin roof under a falling concrete slab).
   */
  scaleBodyHalfExtents(updates: { index: number; halfExtents: Vec3 }[]): void {
    if (this.destroyed || updates.length === 0 || this.bodyCount === 0) return;

    const halfStaging = new Float32Array(updates.length * 3);
    for (let i = 0; i < updates.length; i++) {
      const u = updates[i];
      if (u.index < 0 || u.index >= this.bodyCount) continue;

      const off = i * 3;
      halfStaging[off + 0] = Math.max(1e-3, u.halfExtents[0]);
      halfStaging[off + 1] = Math.max(1e-3, u.halfExtents[1]);
      halfStaging[off + 2] = Math.max(1e-3, u.halfExtents[2]);

      this.device.queue.writeBuffer(
        this.bodyBuffer,
        u.index * BODY_STRIDE_BYTES + B_HALF_X * 4,
        halfStaging.subarray(off, off + 3) as BufferSource,
      );
    }
  }

  /**
   * Clears existing bodies & bonds (zeroing old slots so zero-copy instanced renderers hide unused instances)
   * and optionally spawns a fresh batch.
   */
  reset(spawns?: BodySpawn[]): void {
    if (this.destroyed) return;
    const prevCount = this.bodyCount;
    this.bodyCount = 0;
    this.bondCount = 0;
    this.stepCount = 0;
    this.bondIncidenceData.fill(0);

    if (prevCount > 0) {
      const zeros = new Float32Array(prevCount * BODY_STRIDE_FLOATS);
      this.device.queue.writeBuffer(this.bodyBuffer, 0, zeros as BufferSource);
      this.bodyFlagsCache.fill(0, 0, prevCount);
      this.bodyFrictionCache.fill(0.65, 0, prevCount);
    }

    // Clear global contact counters
    const zeroAux = new Uint32Array(AUX_HEADER_SIZE);
    this.device.queue.writeBuffer(this.contactAuxBuf, 0, zeroAux as BufferSource);

    if (spawns && spawns.length > 0) {
      this.addBodies(spawns);
    } else {
      this.writeSimParams(1 / 60);
    }
  }

  /**
   * Uploads the deformable heightfield array to GPU storage memory.
   */
  uploadHeightfield(hf: DeformableHeightfield): void {
    if (this.destroyed) return;
    this.hfConfig = { ...hf.config };
    this.device.queue.writeBuffer(this.heightfieldBuf, 0, hf.heights as BufferSource);
  }

  /**
   * Immediately wakes all dynamic bodies intersecting the given world-space volume
   * (e.g. a full vertical column above a freshly carved crater).
   */
  wakeBox(vol: WakeVolume): void {
    if (this.destroyed || this.bodyCount === 0) return;
    this.writeSimParams(1 / 60);

    const actionData = new Float32Array([
      vol.minX,
      vol.minY,
      vol.minZ,
      -0.6, // wakeTimer grace period (seconds)
      vol.maxX,
      vol.maxY,
      vol.maxZ,
      0,
    ]);
    this.device.queue.writeBuffer(this.actionParamsBuf, 0, actionData as BufferSource);

    const encoder = this.device.createCommandEncoder({ label: 'avbd-wake-box' });
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.wakeBoxPipeline);
    pass.setBindGroup(0, this.sleepBG, [0]);
    pass.dispatchWorkgroups(Math.ceil(this.bodyCount / 64));
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  /**
   * Immediately wakes and applies a radial blast impulse + tumble spin to dynamic bodies in radius.
   */
  applyBlast(blast: BlastImpulse): void {
    if (this.destroyed || this.bodyCount === 0) return;
    this.writeSimParams(1 / 60);

    const actionData = new Float32Array([
      blast.center[0],
      blast.center[1],
      blast.center[2],
      blast.radius,
      blast.strength,
      blast.upwardBias ?? 0.45,
      0,
      0,
    ]);
    this.device.queue.writeBuffer(this.actionParamsBuf, 0, actionData as BufferSource);

    const encoder = this.device.createCommandEncoder({ label: 'avbd-blast' });
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.applyBlastPipeline);
    pass.setBindGroup(0, this.sleepBG, [0]);
    pass.dispatchWorkgroups(Math.ceil(this.bodyCount / 64));
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  /**
   * Advances the physics simulation by dt seconds (clamped for stability).
   */
  step(dt: number): void {
    if (this.destroyed || this.bodyCount === 0) return;
    const t0 = performance.now();

    const clampedDt = Math.max(1 / 240, Math.min(1 / 20, dt));
    this.writeSimParams(clampedDt);

    const bodyGroups = Math.ceil(this.bodyCount / 64);
    const bondGroups = this.bondCount > 0 ? Math.ceil(this.bondCount / 64) : 0;
    const clearGroups = Math.ceil(HASH_TABLE_SIZE / 256);

    const encoder = this.device.createCommandEncoder({ label: 'avbd-step' });
    const wantTimestamp =
      this.hasTimestamps &&
      !this.timestampReadPending &&
      this.querySet !== null &&
      this.timestampResolveBuf !== null &&
      this.timestampReadBuf !== null;

    // Pass A (once per frame): Broadphase + Narrowphase + prepare_indirect
    // Contacts use local body anchors (rA, rB) and speculative margins so all substeps reuse them cleanly.
    const passADesc: GPUComputePassDescriptor = wantTimestamp
      ? {
          label: 'avbd-detect-pass',
          timestampWrites: {
            querySet: this.querySet!,
            beginningOfPassWriteIndex: 0,
          },
        }
      : { label: 'avbd-detect-pass' };

    const passA = encoder.beginComputePass(passADesc);

    passA.setPipeline(this.clearGridPipeline);
    passA.setBindGroup(0, this.broadphaseBG, [0]);
    passA.dispatchWorkgroups(clearGroups);

    passA.setPipeline(this.insertBodiesPipeline);
    passA.setBindGroup(0, this.broadphaseBG, [0]);
    passA.dispatchWorkgroups(bodyGroups);

    passA.setPipeline(this.narrowphaseHfPipeline);
    passA.setBindGroup(0, this.narrowphaseBG, [0]);
    passA.dispatchWorkgroups(bodyGroups);

    passA.setPipeline(this.narrowphasePairsPipeline);
    passA.setBindGroup(0, this.narrowphaseBG, [0]);
    passA.dispatchWorkgroups(bodyGroups);

    passA.setPipeline(this.prepareIndirectPipeline);
    passA.setBindGroup(0, this.solveBG, [0]);
    passA.setBindGroup(1, this.indirectBG);
    passA.dispatchWorkgroups(1);

    passA.end();

    // Pass B (once per frame): All AVBD substeps + end-of-frame sleep/auto-wake
    // indirectArgsBuf is ONLY used as INDIRECT here (never bound as writable STORAGE).
    const passBDesc: GPUComputePassDescriptor = wantTimestamp
      ? {
          label: 'avbd-solve-pass',
          timestampWrites: {
            querySet: this.querySet!,
            endOfPassWriteIndex: 1,
          },
        }
      : { label: 'avbd-solve-pass' };

    const passB = encoder.beginComputePass(passBDesc);

    for (let s = 0; s < this.substeps; s++) {
      const dynOff = [s * SIM_PARAMS_STRIDE_BYTES];

      passB.setPipeline(this.integratePredictPipeline);
      passB.setBindGroup(0, this.solveBG, dynOff);
      passB.dispatchWorkgroups(bodyGroups);

      if (bondGroups > 0) {
        passB.setPipeline(this.prepareBondSubstepPipeline);
        passB.setBindGroup(0, this.bondsBG, dynOff);
        passB.dispatchWorkgroups(bondGroups);
      }

      for (let it = 0; it < this.iterations; it++) {
        passB.setPipeline(this.solvePrimalPipeline);
        passB.setBindGroup(0, this.solveBG, dynOff);
        passB.dispatchWorkgroups(bodyGroups);

        passB.setPipeline(this.syncPosesPipeline);
        passB.setBindGroup(0, this.solveBG, dynOff);
        passB.dispatchWorkgroups(bodyGroups);

        passB.setPipeline(this.updateDualPipeline);
        passB.setBindGroup(0, this.solveBG, dynOff);
        passB.dispatchWorkgroupsIndirect(this.indirectArgsBuf, 0);

        if (bondGroups > 0) {
          passB.setPipeline(this.updateBondDualPipeline);
          passB.setBindGroup(0, this.bondsBG, dynOff);
          passB.dispatchWorkgroups(bondGroups);
        }
      }

      passB.setPipeline(this.deriveVelPipeline);
      passB.setBindGroup(0, this.solveBG, dynOff);
      passB.dispatchWorkgroups(bodyGroups);
    }

    if (bondGroups > 0) {
      passB.setPipeline(this.propagateBondWakePipeline);
      passB.setBindGroup(0, this.sleepBG, [0]);
      passB.dispatchWorkgroups(bondGroups);
    }

    passB.setPipeline(this.updateSleepPipeline);
    passB.setBindGroup(0, this.sleepBG, [0]);
    passB.dispatchWorkgroups(bodyGroups);

    passB.end();

    if (wantTimestamp) {
      encoder.resolveQuerySet(this.querySet!, 0, 2, this.timestampResolveBuf!, 0);
      encoder.copyBufferToBuffer(this.timestampResolveBuf!, 0, this.timestampReadBuf!, 0, 16);
    }

    this.device.queue.submit([encoder.finish()]);
    this.stepCount++;
    this.lastCpuStepMs = performance.now() - t0;

    if (wantTimestamp && this.timestampReadBuf) {
      this.timestampReadPending = true;
      const readBuf = this.timestampReadBuf;
      readBuf
        .mapAsync(GPUMapMode.READ)
        .then(() => {
          if (this.destroyed) {
            try {
              readBuf.unmap();
            } catch {
              // ignore unmap after destroy
            }
            return;
          }
          const times = new BigUint64Array(readBuf.getMappedRange());
          const deltaNs = times[1] >= times[0] ? times[1] - times[0] : 0n;
          this.lastGpuPhysicsMs = Number(deltaNs) * 1e-6;
          readBuf.unmap();
        })
        .catch(() => {
          // Ignore if device lost or buffer destroyed mid-readback
        })
        .finally(() => {
          this.timestampReadPending = false;
        });
    }
  }

  /**
   * Runs a tiny 128-byte GPU stats reduction and returns live body/contact/bond/NaN/timing counters.
   */
  readStats(): Promise<SolverStats> {
    const run = async (): Promise<SolverStats> => {
      if (this.destroyed || this.bodyCount === 0) {
        return {
          bodyCount: this.bodyCount,
          activeCount: 0,
          sleepingCount: 0,
          staticCount: 0,
          contactCount: 0,
          nanCount: 0,
          gpuPhysicsMs: this.lastGpuPhysicsMs,
          cpuStepMs: this.lastCpuStepMs,
          stepCount: this.stepCount,
          bondCount: this.bondCount,
          activeBondCount: 0,
          brokenBondCount: 0,
          yieldedBondCount: 0,
        };
      }

      const statGroups = Math.ceil(Math.max(this.bodyCount, this.bondCount) / 64);
      const encoder = this.device.createCommandEncoder({ label: 'avbd-read-stats' });
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.clearStatsPipeline);
      pass.setBindGroup(0, this.sleepBG, [0]);
      pass.dispatchWorkgroups(1);

      pass.setPipeline(this.computeStatsPipeline);
      pass.setBindGroup(0, this.sleepBG, [0]);
      pass.dispatchWorkgroups(statGroups);
      pass.end();

      encoder.copyBufferToBuffer(this.statsBuf, 0, this.statsReadBuf, 0, STATS_BUFFER_BYTES);
      this.device.queue.submit([encoder.finish()]);

      await this.statsReadBuf.mapAsync(GPUMapMode.READ);
      if (this.destroyed) {
        try {
          this.statsReadBuf.unmap();
        } catch {
          // ignore
        }
        return {
          bodyCount: this.bodyCount,
          activeCount: 0,
          sleepingCount: 0,
          staticCount: 0,
          contactCount: 0,
          nanCount: 0,
          gpuPhysicsMs: this.lastGpuPhysicsMs,
          cpuStepMs: this.lastCpuStepMs,
          stepCount: this.stepCount,
          bondCount: this.bondCount,
          activeBondCount: 0,
          brokenBondCount: 0,
          yieldedBondCount: 0,
        };
      }

      const data = new Uint32Array(this.statsReadBuf.getMappedRange());
      const activeCount = data[0];
      const sleepingCount = data[1];
      const staticCount = data[2];
      const nanCount = data[3];
      const contactCount = data[4];
      const activeBondCount = data[5];
      const brokenBondCount = data[6];
      const yieldedBondCount = data[7];
      this.statsReadBuf.unmap();

      return {
        bodyCount: this.bodyCount,
        activeCount,
        sleepingCount,
        staticCount,
        contactCount,
        nanCount,
        gpuPhysicsMs: this.lastGpuPhysicsMs,
        cpuStepMs: this.lastCpuStepMs,
        stepCount: this.stepCount,
        bondCount: this.bondCount,
        activeBondCount,
        brokenBondCount,
        yieldedBondCount,
      };
    };

    const next = this.statsReadChain.then(run, run);
    this.statsReadChain = next;
    return next;
  }

  /**
   * Returns total GPU buffer memory footprint (in bytes) allocated for this solver instance
   * (including the zero-copy body buffer).
   */
  getMemoryUsageBytes(): number {
    return this.totalMemoryBytes;
  }

  /**
   * Updates a Kinematic player proxy body in-place via a single 128-byte `queue.writeBuffer`
   * with zero heap allocations:
   * - `active === true`: sets `pos`, `vel`, `prevPos = pos - vel * dt`, `halfExtents = [radius, radius, radius]`,
   *   `shapeId = SHAPE_OBB`, `invMass = 0`, and `flags = BodyFlag.Kinematic` (not Parked, not Sleeping).
   * - `active === false`: parks at `[-40000, -40000, -5000]` with `Kinematic | Static | Parked` and 0.01m half-extents.
   */
  updateKinematicProxy(
    index: number,
    pos: Vec3,
    vel: Vec3,
    radius: number,
    active: boolean,
    dt = 1 / 60,
  ): void {
    if (this.destroyed || index < 0 || index >= this.bodyCount) return;

    packKinematicProxy(pos, vel, radius, active, this.kinematicStaging, 0, dt);
    this.bodyFlagsCache[index] = f32ToU32Bits(this.kinematicStaging[B_FLAGS]);
    this.bodyFrictionCache[index] = this.kinematicStaging[B_FRICTION];

    this.device.queue.writeBuffer(
      this.bodyBuffer,
      index * BODY_STRIDE_BYTES,
      this.kinematicStaging as BufferSource,
    );
  }

  /**
   * Optional radial velocity scatter burst around a fast-moving kinematic proxy to disperse
   * loose rubble chunks around high-speed flight wakes.
   */
  applyKinematicScatter(pos: Vec3, vel: Vec3, radius: number): void {
    if (this.destroyed || this.bodyCount === 0) return;
    const speed = Math.hypot(vel[0], vel[1], vel[2]);
    if (speed <= 0.5) return;
    this.applyBlast({
      center: pos,
      radius: Math.max(0.5, radius),
      strength: Math.min(18, speed * 0.55),
      upwardBias: 0.25,
    });
  }

  /**
   * Reads back `count` (defaults to `this.bodyCount`) body records as a flat Float32Array
   * (32 floats per body matching types.ts layout) for verification and floating audits.
   * Reuses an internal MAP_READ staging buffer to avoid GPU heap churn at full-city scale (28,672 bodies = 3.67 MB).
   */
  readBodies(count?: number): Promise<Float32Array> {
    let result = new Float32Array(0);
    const next = this.bodyReadChain.then(async () => {
      if (this.destroyed) {
        result = new Float32Array(0);
        return;
      }
      const n = Math.max(0, Math.min(count ?? this.bodyCount, this.maxBodies));
      if (n === 0) {
        result = new Float32Array(0);
        return;
      }

      const byteSize = n * BODY_STRIDE_BYTES;
      if (!this.bodyReadStagingBuf || this.bodyReadStagingSize < byteSize) {
        if (this.bodyReadStagingBuf) {
          this.bodyReadStagingBuf.destroy();
        }
        this.bodyReadStagingBuf = this.device.createBuffer({
          label: 'avbd-read-bodies-staging',
          size: byteSize,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
        this.bodyReadStagingSize = byteSize;
      }

      const staging = this.bodyReadStagingBuf;
      const encoder = this.device.createCommandEncoder({ label: 'avbd-read-bodies' });
      encoder.copyBufferToBuffer(this.bodyBuffer, 0, staging, 0, byteSize);
      this.device.queue.submit([encoder.finish()]);

      await staging.mapAsync(GPUMapMode.READ);
      try {
        if (this.destroyed) {
          result = new Float32Array(0);
          return;
        }
        const mapped = new Float32Array(staging.getMappedRange(0, byteSize));
        result = new Float32Array(mapped.length);
        result.set(mapped);
      } finally {
        try {
          staging.unmap();
        } catch {
          // ignore if destroyed mid-readback
        }
      }
    });
    this.bodyReadChain = next.catch(() => {});
    return next.then(() => result);
  }

  /**
   * Convenience alias for reading back body positions, velocities, flags, and extents
   * for up to `maxCount` (default `this.bodyCount`) bodies at full-city scale.
   */
  readBodyVelocitiesAndPositions(maxCount?: number): Promise<Float32Array> {
    return this.readBodies(maxCount);
  }

  /**
   * Reads back `count` (defaults to `this.bondCount`) bond records as a flat Float32Array
   * (32 floats per bond matching types.ts & bonds.wgsl layout) for debugging and verification.
   */
  readBonds(count?: number): Promise<Float32Array> {
    let result = new Float32Array(0);
    const next = this.bondReadChain.then(async () => {
      if (this.destroyed) {
        result = new Float32Array(0);
        return;
      }
      const n = Math.max(0, Math.min(count ?? this.bondCount, this.maxBonds));
      if (n === 0) {
        result = new Float32Array(0);
        return;
      }

      const byteSize = n * BOND_STRIDE_BYTES;
      const staging = this.device.createBuffer({
        label: 'avbd-read-bonds-staging',
        size: byteSize,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });

      try {
        const encoder = this.device.createCommandEncoder({ label: 'avbd-read-bonds' });
        encoder.copyBufferToBuffer(this.bondsBuf, 0, staging, 0, byteSize);
        this.device.queue.submit([encoder.finish()]);

        await staging.mapAsync(GPUMapMode.READ);
        const mapped = new Float32Array(staging.getMappedRange());
        result = new Float32Array(mapped.length);
        result.set(mapped);
        staging.unmap();
      } finally {
        staging.destroy();
      }
    });
    this.bondReadChain = next.catch(() => {});
    return next.then(() => result);
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;

    if (this.ownsBodyBuffer) {
      this.bodyBuffer.destroy();
    }
    this.simParamsBuf.destroy();
    this.actionParamsBuf.destroy();
    this.bodyAabbsBuf.destroy();
    this.hashGridBuf.destroy();
    this.hullDataBuf.destroy();
    this.heightfieldBuf.destroy();
    this.contactsBuf.destroy();
    this.bodyContactListBuf.destroy();
    this.contactAuxBuf.destroy();
    this.poseStateBuf.destroy();
    this.bondsBuf.destroy();
    this.bondIncidenceBuf.destroy();
    this.indirectArgsBuf.destroy();
    this.statsBuf.destroy();
    this.statsReadBuf.destroy();

    if (this.bodyReadStagingBuf) {
      this.bodyReadStagingBuf.destroy();
      this.bodyReadStagingBuf = null;
      this.bodyReadStagingSize = 0;
    }
    if (this.querySet) this.querySet.destroy();
    if (this.timestampResolveBuf) this.timestampResolveBuf.destroy();
    if (this.timestampReadBuf) this.timestampReadBuf.destroy();
  }
}
