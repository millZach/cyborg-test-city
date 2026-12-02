// Live Breakable & Plastic-Yield 6-DOF Structural Bond Dual Solver (Milestone 2)
// Entry points:
//   - prepare_bond_substep: 1 thread per bond (dispatched once per substep after integrate_predict)
//     Applies AVBD substep warm-start decay (gamma = 0.55) to dual multipliers and keeps
//     penalty stiffnesses well-conditioned relative to effective mass/inertia (4..40 * M_eff / h^2).
//   - update_bond_dual:     1 thread per bond (dispatched after sync_poses each AVBD iteration)
//     Updates AVBD positional (kN) and angular (kN*m) Lagrange multipliers, escalates
//     penalty stiffness moderately, applies ductile steel plastic yield (rotates relQuat),
//     and fractures overloaded/overstretched bonds while waking both endpoint bodies atomically.
//
// Physical Units (matching types.ts & solve_avbd.wgsl):
//   - Length: metres (m), Time: seconds (s), Mass: tonnes (1000 kg)
//   - Force: tonne * m / s^2 = kN  => lamPos is directly in kN (compare directly to maxForce)
//   - Moment: tonne * m^2 / s^2 = kN*m => lamAng is directly in kN*m (compare directly to maxMoment)
//   - Positional stiffness kPos: kN / m (same units as M / subDt^2)
//   - Angular stiffness kAng: kN*m / rad (same units as I / subDt^2)

const FLAG_STATIC: u32 = 1u;
const FLAG_SLEEPING: u32 = 2u;
const FLAG_KINEMATIC: u32 = 16u;

const BOND_FLAG_ACTIVE: u32 = 1u;
const BOND_FLAG_BROKEN: u32 = 2u;
const BOND_FLAG_DUCTILE: u32 = 4u;
const BOND_FLAG_YIELDED: u32 = 8u;

const AUX_HEADER_SIZE: u32 = 16u;

const MAX_BOND_STRETCH: f32 = 0.35; // metres
const MAX_BOND_TWIST: f32 = 0.85;   // radians
const SUBSTEP_DUAL_GAMMA: f32 = 0.55; // AVBD per-substep warm-start decay (prevents integral windup)
const SUBSTEP_STIFF_GAMMA: f32 = 0.85;
const BOND_BETA_MIN: f32 = 4.0;     // min penalty stiffness multiplier in units of mEff / subDt^2
const BOND_BETA_MAX: f32 = 40.0;    // max penalty stiffness multiplier in units of mEff / subDt^2

struct SimParams {
  bodyCount: u32,
  maxBodies: u32,
  maxContacts: u32,
  hashTableSize: u32,

  dt: f32,
  subDt: f32,
  invSubDt: f32,
  gravityZ: f32,

  cellSize: f32,
  invCellSize: f32,
  hfWidth: u32,
  hfHeight: u32,

  hfExtent: f32,
  hfInvCellX: f32,
  hfInvCellY: f32,
  hfCellX: f32,

  hfCellY: f32,
  sleepLinThresh: f32,
  sleepAngThresh: f32,
  sleepTime: f32,

  hullHeadersOff: u32,
  hullVertsOff: u32,
  hullPlanesOff: u32,
  hullMetaOff: u32,

  hullIndicesOff: u32,
  hullCount: u32,
  substepIndex: u32,
  bondCount: u32,

  penSlop: f32,
  betaInit: f32,
  betaMax: f32,
  damping: f32,
};

struct Body {
  pos_invMass: vec4<f32>,
  quat: vec4<f32>,
  vel_sleep: vec4<f32>,
  ang_flags: vec4<f32>,
  invI_fric: vec4<f32>,
  half_shape: vec4<f32>,
  prevPos_rest: vec4<f32>,
  prevQuat: vec4<f32>,
};

struct Pose {
  pos_invMass: vec4<f32>,
  quat: vec4<f32>,
};

struct Bond {
  info: vec4<u32>,          // x = bodyA, y = bodyB, z = flags (BondFlag), w = material
  anchorA_kPos: vec4<f32>,  // xyz = local anchor on A, w = stiffnessPos (kN/m)
  anchorB_kAng: vec4<f32>,  // xyz = local anchor on B, w = stiffnessAng (kN*m/rad)
  relQuat: vec4<f32>,       // rest relative rotation qB_rest = qA * relQuat
  lamPos_maxF: vec4<f32>,   // xyz = dual positional force (kN), w = maxForce (kN)
  lamAng_maxM: vec4<f32>,   // xyz = dual angular moment (kN*m), w = maxMoment (kN*m)
  plastic_util: vec4<f32>,  // x = yieldRatio, y = maxPlasticAngle, z = plasticAngle, w = utilization
  axis_comp: vec4<f32>,     // xyz = axisLocal, w = compliance
};

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> bodies: array<Body>;
@group(0) @binding(2) var<storage, read> poseState: array<Pose>;
@group(0) @binding(3) var<storage, read_write> bonds: array<Bond>;
@group(0) @binding(4) var<storage, read_write> contactAux: array<atomic<u32>>;

// ---------------------------------------------------------------------------
// Math & Quaternion Helpers
// ---------------------------------------------------------------------------

fn isBodyStatic(b: Body) -> bool {
  let flags = bitcast<u32>(b.ang_flags.w);
  return ((flags & (FLAG_STATIC | FLAG_KINEMATIC)) != 0u) || (b.pos_invMass.w <= 0.0);
}

fn isBodySleeping(b: Body) -> bool {
  let flags = bitcast<u32>(b.ang_flags.w);
  return (flags & FLAG_SLEEPING) != 0u;
}

fn quatNormalize(q: vec4<f32>) -> vec4<f32> {
  let lenSq = dot(q, q);
  if (lenSq < 1e-12) {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
  }
  return q * inverseSqrt(lenSq);
}

fn quatConj(q: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(-q.xyz, q.w);
}

fn quatMul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(
    a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
  );
}

fn quatRotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

fn quatRotateInv(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  return quatRotate(quatConj(q), v);
}

// World-space rotation vector taking qRef -> qCur (shortest-arc)
fn quatErrorVec(qCur: vec4<f32>, qRef: vec4<f32>) -> vec3<f32> {
  var qErr = quatMul(qCur, quatConj(qRef));
  if (qErr.w < 0.0) {
    qErr = -qErr;
  }
  let vLen = length(qErr.xyz);
  if (vLen < 1e-6) {
    return 2.0 * qErr.xyz;
  }
  let angle = 2.0 * atan2(vLen, clamp(qErr.w, 0.0, 1.0));
  return (angle / vLen) * qErr.xyz;
}

fn quatFromAxisAngle(axis: vec3<f32>, angle: f32) -> vec4<f32> {
  let halfA = 0.5 * angle;
  return vec4<f32>(axis * sin(halfA), cos(halfA));
}

fn isFiniteVec3(v: vec3<f32>) -> bool {
  return (v.x == v.x) && (abs(v.x) < 1e12) &&
         (v.y == v.y) && (abs(v.y) < 1e12) &&
         (v.z == v.z) && (abs(v.z) < 1e12);
}

// ---------------------------------------------------------------------------
// Entry Point 1: Per-Substep AVBD Warm-Start Decay & Mass-Scaled Stiffness
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn prepare_bond_substep(@builtin(global_invocation_id) gid: vec3<u32>) {
  let bIdx = gid.x;
  if (bIdx >= params.bondCount) {
    return;
  }

  var bond = bonds[bIdx];
  let bFlags = bond.info.z;
  if ((bFlags & BOND_FLAG_ACTIVE) == 0u || (bFlags & BOND_FLAG_BROKEN) != 0u) {
    return;
  }

  let idxA = bond.info.x;
  let idxB = bond.info.y;
  if (idxA >= params.bodyCount || idxB >= params.bodyCount || idxA == idxB) {
    return;
  }

  let bA = bodies[idxA];
  let bB = bodies[idxB];
  let immA = isBodyStatic(bA) || isBodySleeping(bA);
  let immB = isBodyStatic(bB) || isBodySleeping(bB);
  if (immA && immB) {
    return;
  }

  let invH2 = params.invSubDt * params.invSubDt;
  var invMassSum = 0.0;
  var invISum = 0.0;
  if (!immA) {
    invMassSum = invMassSum + bA.pos_invMass.w;
    invISum = invISum + (bA.invI_fric.x + bA.invI_fric.y + bA.invI_fric.z) * (1.0 / 3.0);
  }
  if (!immB) {
    invMassSum = invMassSum + bB.pos_invMass.w;
    invISum = invISum + (bB.invI_fric.x + bB.invI_fric.y + bB.invI_fric.z) * (1.0 / 3.0);
  }

  let mEff = 1.0 / max(invMassSum, 1e-4);
  let iEff = 1.0 / max(invISum, 1e-4);

  let kPosMin = BOND_BETA_MIN * mEff * invH2;
  let kPosMax = BOND_BETA_MAX * mEff * invH2;
  let kAngMin = BOND_BETA_MIN * iEff * invH2;
  let kAngMax = BOND_BETA_MAX * iEff * invH2;

  bond.anchorA_kPos.w = clamp(bond.anchorA_kPos.w * SUBSTEP_STIFF_GAMMA, kPosMin, kPosMax);
  bond.anchorB_kAng.w = clamp(bond.anchorB_kAng.w * SUBSTEP_STIFF_GAMMA, kAngMin, kAngMax);
  bond.lamPos_maxF = vec4<f32>(bond.lamPos_maxF.xyz * SUBSTEP_DUAL_GAMMA, bond.lamPos_maxF.w);
  bond.lamAng_maxM = vec4<f32>(bond.lamAng_maxM.xyz * SUBSTEP_DUAL_GAMMA, bond.lamAng_maxM.w);
  bonds[bIdx] = bond;
}

// ---------------------------------------------------------------------------
// Entry Point 2: Bond Dual Ascent, Plastic Steel Yield & Fracture (1 thread/bond)
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn update_bond_dual(@builtin(global_invocation_id) gid: vec3<u32>) {
  let bIdx = gid.x;
  if (bIdx >= params.bondCount) {
    return;
  }

  var bond = bonds[bIdx];
  var bFlags = bond.info.z;
  if ((bFlags & BOND_FLAG_ACTIVE) == 0u || (bFlags & BOND_FLAG_BROKEN) != 0u) {
    return;
  }

  let idxA = bond.info.x;
  let idxB = bond.info.y;
  if (idxA >= params.bodyCount || idxB >= params.bodyCount || idxA == idxB) {
    return;
  }

  let bA = bodies[idxA];
  let bB = bodies[idxB];
  let immA = isBodyStatic(bA) || isBodySleeping(bA);
  let immB = isBodyStatic(bB) || isBodySleeping(bB);
  if (immA && immB) {
    return;
  }

  let poseA = poseState[idxA];
  let poseB = poseState[idxB];
  let qA = quatNormalize(poseA.quat);
  let qB = quatNormalize(poseB.quat);

  // Positional weld error in world space: ePos = pA - pB (metres)
  let pA = poseA.pos_invMass.xyz + quatRotate(qA, bond.anchorA_kPos.xyz);
  let pB = poseB.pos_invMass.xyz + quatRotate(qB, bond.anchorB_kAng.xyz);
  let ePos = pA - pB;

  // Angular weld error in world space: rotation taking qRestB = qA * relQuat -> qB (radians)
  var relQuat = quatNormalize(bond.relQuat);
  let qRestB = quatNormalize(quatMul(qA, relQuat));
  let eAng = quatErrorVec(qB, qRestB);

  let stretch = length(ePos);
  let twist = length(eAng);

  var kPos = max(bond.anchorA_kPos.w, 1.0);
  var kAng = max(bond.anchorB_kAng.w, 1.0);
  let comp = max(bond.axis_comp.w, 0.0);

  // Compliant AVBD dual update (directly in kN and kN*m):
  //   lam_new = (lam + k * e) / (1 + comp * k)
  let posDenom = 1.0 + comp * kPos;
  let angDenom = 1.0 + comp * kAng;
  var lamPos = (bond.lamPos_maxF.xyz + kPos * ePos) / posDenom;
  var lamAng = (bond.lamAng_maxM.xyz + kAng * eAng) / angDenom;

  if (!isFiniteVec3(lamPos) || !isFiniteVec3(lamAng)) {
    lamPos = vec3<f32>(0.0);
    lamAng = vec3<f32>(0.0);
  }

  let maxForce = max(bond.lamPos_maxF.w, 1e-3);
  let maxMoment = max(bond.lamAng_maxM.w, 1e-3);
  let yieldRatio = clamp(bond.plastic_util.x, 0.1, 1.0);
  let maxPlasticAngle = max(bond.plastic_util.y, 0.01);
  var plasticAngle = bond.plastic_util.z;

  let forceMag = length(lamPos);
  var momentMag = length(lamAng);
  let trialMoment = momentMag;

  let utilPos = forceMag / maxForce;
  let utilAng = trialMoment / maxMoment;
  let util = max(utilPos, utilAng);

  // Ductile plastic steel yield (elasto-plastic return mapping with linear hardening):
  // Shifts relQuat smoothly toward qRelCur = conj(qA) * qB so eAng -> 0 while lamAng holds plateauMoment.
  let isDuctile = (bFlags & BOND_FLAG_DUCTILE) != 0u;
  let yieldMoment = yieldRatio * maxMoment;
  if (isDuctile && momentMag > yieldMoment && momentMag > 1e-4) {
    let hardFrac = clamp(plasticAngle / maxPlasticAngle, 0.0, 1.0);
    let plateauMoment = mix(yieldMoment, maxMoment, hardFrac);
    if (momentMag > plateauMoment) {
      let dirWorld = lamAng / momentMag;
      if (twist > 1e-6) {
        var qRelCur = quatNormalize(quatMul(quatConj(qA), qB));
        if (dot(relQuat, qRelCur) < 0.0) {
          qRelCur = -qRelCur;
        }
        let dPlastic = min(0.08, twist);
        let t = clamp(dPlastic / twist, 0.0, 1.0);
        relQuat = quatNormalize(mix(relQuat, qRelCur, t));
        plasticAngle = plasticAngle + dPlastic;
        bFlags = bFlags | BOND_FLAG_YIELDED;
      }
      // Project angular dual moment back onto the plastic yield plateau
      lamAng = dirWorld * plateauMoment;
      momentMag = plateauMoment;
    }
  }

  // Fracture criteria:
  //   1. Positional force exceeds maxForce (kN)
  //   2. Brittle bending/torsion moment exceeds maxMoment (kN*m)
  //   3. Ductile plastic angle exhausts maxPlasticAngle (rad)
  //   4. Excessive geometric stretch (> 0.35 m) or twist (> 0.85 rad)
  let ductileRupture = isDuctile && (plasticAngle >= maxPlasticAngle);
  let momentFracture = (!isDuctile) && (momentMag > maxMoment);
  let fractured = (forceMag > maxForce) ||
                  momentFracture ||
                  ductileRupture ||
                  (stretch > MAX_BOND_STRETCH) ||
                  (twist > MAX_BOND_TWIST);

  if (fractured) {
    bFlags = (bFlags & (~BOND_FLAG_ACTIVE)) | BOND_FLAG_BROKEN;
    bond.info.z = bFlags;
    bond.relQuat = relQuat;
    bond.lamPos_maxF = vec4<f32>(0.0, 0.0, 0.0, bond.lamPos_maxF.w);
    bond.lamAng_maxM = vec4<f32>(0.0, 0.0, 0.0, bond.lamAng_maxM.w);
    bond.plastic_util = vec4<f32>(bond.plastic_util.x, bond.plastic_util.y, plasticAngle, max(util, 1.0));
    bonds[bIdx] = bond;

    // Atomically signal wake on both bodies (race-free; consumed by update_sleep)
    atomicStore(&contactAux[AUX_HEADER_SIZE + params.maxBodies + idxA], 1u);
    atomicStore(&contactAux[AUX_HEADER_SIZE + params.maxBodies + idxB], 1u);
    return;
  }

  // Moderate AVBD penalty escalation when residual error persists (capped relative to effective mass & bond strength)
  let invH2 = params.invSubDt * params.invSubDt;
  var invMassSum = 0.0;
  var invISum = 0.0;
  if (!immA) {
    invMassSum = invMassSum + bA.pos_invMass.w;
    invISum = invISum + (bA.invI_fric.x + bA.invI_fric.y + bA.invI_fric.z) * (1.0 / 3.0);
  }
  if (!immB) {
    invMassSum = invMassSum + bB.pos_invMass.w;
    invISum = invISum + (bB.invI_fric.x + bB.invI_fric.y + bB.invI_fric.z) * (1.0 / 3.0);
  }
  let mEff = 1.0 / max(invMassSum, 1e-4);
  let iEff = 1.0 / max(invISum, 1e-4);

  let kPosCap = BOND_BETA_MAX * mEff * invH2;
  let kAngCap = BOND_BETA_MAX * iEff * invH2;

  if (stretch > 0.004 && kPos < kPosCap) {
    kPos = min(kPosCap, kPos * 1.15);
  }
  if (twist > 0.008 && kAng < kAngCap) {
    kAng = min(kAngCap, kAng * 1.15);
  }

  bond.info.z = bFlags;
  bond.anchorA_kPos.w = kPos;
  bond.anchorB_kAng.w = kAng;
  bond.relQuat = relQuat;
  bond.lamPos_maxF = vec4<f32>(lamPos, bond.lamPos_maxF.w);
  bond.lamAng_maxM = vec4<f32>(lamAng, bond.lamAng_maxM.w);
  bond.plastic_util = vec4<f32>(bond.plastic_util.x, bond.plastic_util.y, plasticAngle, util);
  bonds[bIdx] = bond;
}
