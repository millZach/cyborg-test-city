// A falling building piece that hits the ground or the rubble hard breaks into its authored
// fragments where it lands (fracture.ts fractureKitPiece, mode 'ground'). Detected on the CPU from
// the solver's periodic body readback (world-v2.ts): a released piece that has all but stopped at
// one readback, having hit hard since the last. How hard comes from the last readback: its
// downward speed then, and how far it has dropped since (free fall: v^2 = v0^2 + 2 g h), so a
// piece that started falling and landed between two readbacks is caught too. Pure logic, no GPU.

import { B_ANG_X, B_ANG_Y, B_ANG_Z, B_FLAGS, B_INV_MASS, B_POS_X, B_POS_Y, B_POS_Z, B_QUAT_W, B_QUAT_X, B_QUAT_Y, B_QUAT_Z, B_VEL_X, B_VEL_Y, B_VEL_Z, BODY_STRIDE_FLOATS, BodyFlag, type Quat, type Vec3 } from '../physics/types.ts';

export const GROUND_BREAK = {
  /** Hitting at least this fast (m/s, downward): a drop of about 2.5 m. */
  minFallSpeed: 7,
  /** ...and at most this share of that speed left: it hit something. */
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
  /** The downward speed it hit at (m/s), as estimated from the last readback. */
  speed: number;
  pos: Vec3;
  quat: Quat;
  vel: Vec3;
  angVel: Vec3;
}

const GRAVITY = 9.81;

/**
 * The candidate bodies that landed hard between the last readback and this one, fastest first and
 * at most `rule.maxPerCheck`. `prevVz` and `prevZ` hold each body's vertical velocity and height
 * at the last readback and are updated in place: a body not (yet) a candidate keeps its height and
 * no speed, so a piece released and landed between two readbacks counts its drop from where it
 * stood; a parked body is forgotten (NaN height, no drop counted). A body that landed hard but is
 * past the cap keeps its impact on record (its hit speed as its last downward speed), so if it is
 * still stopped at the next readback it breaks then.
 */
export function findGroundBreaks(
  data: Float32Array,
  nBodies: number,
  prevVz: Float32Array,
  prevZ: Float32Array,
  isCandidate: (body: number) => boolean,
  rule: { minFallSpeed: number; keep: number; maxPerCheck: number } = GROUND_BREAK,
): GroundBreak[] {
  const u32 = new Uint32Array(data.buffer, data.byteOffset, data.length);
  const out: GroundBreak[] = [];
  const n = Math.min(nBodies, prevVz.length, Math.floor(data.length / BODY_STRIDE_FLOATS));
  for (let i = 0; i < n; i++) {
    const o = i * BODY_STRIDE_FLOATS;
    const flags = u32[o + B_FLAGS];
    if ((flags & BodyFlag.Parked) !== 0) {
      prevVz[i] = 0;
      prevZ[i] = NaN;
      continue;
    }
    const z = data[o + B_POS_Z];
    if (data[o + B_INV_MASS] <= 0 || !isCandidate(i)) {
      // (a piece still standing keeps its height on record: released between two readbacks, its drop counts)
      prevVz[i] = 0;
      prevZ[i] = z;
      continue;
    }
    const vx = data[o + B_VEL_X];
    const vy = data[o + B_VEL_Y];
    const vz = data[o + B_VEL_Z];
    const v0 = Math.max(0, -prevVz[i]);
    const drop = Number.isFinite(prevZ[i]) ? Math.max(0, prevZ[i] - z) : 0;
    prevVz[i] = vz;
    prevZ[i] = z;
    const hit = Math.sqrt(v0 * v0 + 2 * GRAVITY * drop);
    if (hit < rule.minFallSpeed) continue;
    if (Math.hypot(vx, vy, vz) > rule.keep * hit) continue;
    out.push({
      body: i,
      speed: hit,
      pos: [data[o + B_POS_X], data[o + B_POS_Y], data[o + B_POS_Z]],
      quat: [data[o + B_QUAT_X], data[o + B_QUAT_Y], data[o + B_QUAT_Z], data[o + B_QUAT_W]],
      vel: [vx, vy, vz],
      angVel: [data[o + B_ANG_X], data[o + B_ANG_Y], data[o + B_ANG_Z]],
    });
  }
  out.sort((a, b) => b.speed - a.speed);
  if (out.length <= rule.maxPerCheck) return out;
  // past the cap: carry the impact to the next readback, where it counts again if the piece is still stopped
  for (let k = rule.maxPerCheck; k < out.length; k++) prevVz[out[k].body] = -out[k].speed;
  return out.slice(0, rule.maxPerCheck);
}
