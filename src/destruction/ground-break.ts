// A falling building piece that hits the ground or the rubble hard breaks into its authored
// fragments where it lands (fracture.ts fractureKitPiece, mode 'ground'). Detected on the CPU from
// the solver's periodic body readback (world-v2.ts): a released piece that was falling fast at one
// readback and has all but stopped at the next has landed. Pure logic, no GPU.

import { B_ANG_X, B_ANG_Y, B_ANG_Z, B_FLAGS, B_INV_MASS, B_POS_X, B_POS_Y, B_POS_Z, B_QUAT_W, B_QUAT_X, B_QUAT_Y, B_QUAT_Z, B_VEL_X, B_VEL_Y, B_VEL_Z, BODY_STRIDE_FLOATS, BodyFlag, type Quat, type Vec3 } from '../physics/types.ts';

export const GROUND_BREAK = {
  /** Falling at least this fast (m/s, downward) at the readback before: a drop of about 2.5 m. */
  minFallSpeed: 7,
  /** ...and at most this share of that speed left at the next: it hit something. */
  keep: 0.45,
  /** At most this many pieces break per readback (the frame's spawn cost), fastest first. */
  maxPerCheck: 24,
  /** No ground breaks once the solver has fewer free body slots than this. */
  headroom: 2500,
  /** Readbacks keep running this many frames after a piece was last released. */
  watchFrames: 900,
} as const;

export interface GroundBreak {
  body: number;
  /** The downward speed it was falling at (m/s). */
  speed: number;
  pos: Vec3;
  quat: Quat;
  vel: Vec3;
  angVel: Vec3;
}

/**
 * The candidate bodies that landed hard between the last readback and this one, fastest first and
 * at most `rule.maxPerCheck`. `prevVz` holds each body's vertical velocity at the last readback and
 * is updated in place (a non-candidate's is cleared, so a piece released later starts fresh).
 */
export function findGroundBreaks(
  data: Float32Array,
  nBodies: number,
  prevVz: Float32Array,
  isCandidate: (body: number) => boolean,
  rule: { minFallSpeed: number; keep: number; maxPerCheck: number } = GROUND_BREAK,
): GroundBreak[] {
  const u32 = new Uint32Array(data.buffer, data.byteOffset, data.length);
  const out: GroundBreak[] = [];
  const n = Math.min(nBodies, prevVz.length, Math.floor(data.length / BODY_STRIDE_FLOATS));
  for (let i = 0; i < n; i++) {
    const o = i * BODY_STRIDE_FLOATS;
    const flags = u32[o + B_FLAGS];
    if (data[o + B_INV_MASS] <= 0 || (flags & BodyFlag.Parked) !== 0 || !isCandidate(i)) {
      prevVz[i] = 0;
      continue;
    }
    const vx = data[o + B_VEL_X];
    const vy = data[o + B_VEL_Y];
    const vz = data[o + B_VEL_Z];
    const prev = prevVz[i];
    prevVz[i] = vz;
    if (prev > -rule.minFallSpeed) continue;
    if (Math.hypot(vx, vy, vz) > rule.keep * -prev) continue;
    out.push({
      body: i,
      speed: -prev,
      pos: [data[o + B_POS_X], data[o + B_POS_Y], data[o + B_POS_Z]],
      quat: [data[o + B_QUAT_X], data[o + B_QUAT_Y], data[o + B_QUAT_Z], data[o + B_QUAT_W]],
      vel: [vx, vy, vz],
      angVel: [data[o + B_ANG_X], data[o + B_ANG_Y], data[o + B_ANG_Z]],
    });
  }
  out.sort((a, b) => b.speed - a.speed);
  return out.length > rule.maxPerCheck ? out.slice(0, rule.maxPerCheck) : out;
}
