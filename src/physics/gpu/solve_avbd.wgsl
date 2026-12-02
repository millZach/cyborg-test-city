// Substepped Vertex-Centric AVBD Rigid-Body Contact Solver (6-DOF Coupled Cholesky)
// Entry points:
//   - integrate_predict: saves prevPos/prevQuat, predicts inertial target (x_tilde, q_tilde), seeds poseRead
//   - solve_primal:      1 thread per body, race-free Block-Jacobi AVBD 6x6 Newton step (normal + Coulomb friction)
//   - sync_poses:        copies updated bodies (pos, quat) to poseRead snapshot
//   - update_dual:       1 thread per contact, updates AVBD Lagrange multipliers + adaptive penalty stiffness
//   - derive_velocities: derives post-substep vel & angVel from (pos - prevPos)/h with speed clamp & NaN guard

const FLAG_STATIC: u32 = 1u;
const FLAG_SLEEPING: u32 = 2u;
const FLAG_KINEMATIC: u32 = 16u;

const BOND_FLAG_ACTIVE: u32 = 1u;
const BOND_FLAG_BROKEN: u32 = 2u;
const BOND_FLAG_DUCTILE: u32 = 4u;

const GROUND_BODY: u32 = 0xFFFFFFFFu;
const CONTACT_LIST_OVERFLOW: u32 = 4u;
const MAX_BODY_CONTACTS: u32 = 20u;
const MAX_BODY_BONDS: u32 = 12u;
const AUX_HEADER_SIZE: u32 = 16u;

const MAX_LIN_SPEED: f32 = 120.0;
const MAX_ANG_SPEED: f32 = 40.0;
const MAX_STEP_DX: f32 = 0.22;
const MAX_STEP_DTHETA: f32 = 0.45;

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

struct Contact {
  info: vec4<u32>,
  normal_pen: vec4<f32>,
  rA_fric: vec4<f32>,
  rB_rest: vec4<f32>,
  dual: vec4<f32>,
};

struct Bond {
  info: vec4<u32>,
  anchorA_kPos: vec4<f32>,
  anchorB_kAng: vec4<f32>,
  relQuat: vec4<f32>,
  lamPos_maxF: vec4<f32>,
  lamAng_maxM: vec4<f32>,
  plastic_util: vec4<f32>,
  axis_comp: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read_write> bodies: array<Body>;
// poseState layout: [0 .. maxBodies - 1] = poseRead, [maxBodies .. 2 * maxBodies - 1] = inertialTargets
@group(0) @binding(2) var<storage, read_write> poseState: array<Pose>;
@group(0) @binding(3) var<storage, read_write> contacts: array<Contact>;
@group(0) @binding(4) var<storage, read> bodyContactList: array<u32>;
@group(0) @binding(5) var<storage, read> contactAux: array<u32>;
@group(0) @binding(6) var<storage, read> bonds: array<Bond>;
// bondIncidence layout: [0 .. maxBodies - 1] = bodyBondCount[i], [maxBodies ..] = bodyBondList[i * MAX_BODY_BONDS + slot]
@group(0) @binding(7) var<storage, read> bondIncidence: array<u32>;
@group(1) @binding(0) var<storage, read_write> indirectArgs: array<u32>;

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

// Returns true if bodyA and bodyB currently share an active, unbroken structural bond.
// Used to suppress speculative pair contacts between welded neighbors so contacts don't fight bonds.
fn hasActiveBondBetween(bodyA: u32, bCountA: u32, bodyB: u32) -> bool {
  if (bCountA == 0u || params.bondCount == 0u) {
    return false;
  }
  let bondListBase = params.maxBodies + bodyA * MAX_BODY_BONDS;
  for (var bi = 0u; bi < bCountA; bi = bi + 1u) {
    let entry = bondIncidence[bondListBase + bi];
    let bIdx = entry >> 1u;
    if (bIdx >= params.bondCount) {
      continue;
    }
    let bondInfo = bonds[bIdx].info;
    let bFlags = bondInfo.z;
    if ((bFlags & BOND_FLAG_ACTIVE) != 0u && (bFlags & BOND_FLAG_BROKEN) == 0u) {
      let other = select(bondInfo.y, bondInfo.x, (entry & 1u) != 0u);
      if (other == bodyB) {
        return true;
      }
    }
  }
  return false;
}

fn quatNormalize(q: vec4<f32>) -> vec4<f32> {
  let lenSq = dot(q, q);
  if (lenSq < 1e-12) {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
  }
  return q * inverseSqrt(lenSq);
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

// Allow a small overlap and resolve deep intersections at a speed in metres
// per second, independent of the number of solver substeps.
fn contactSeparation(separation: f32, initialDepth: f32, ground: bool) -> f32 {
  let maxRepair = select(0.8, 2.0, ground) * params.subDt;
  return separation + max(params.penSlop, initialDepth - maxRepair);
}

fn quatToMat3(q: vec4<f32>) -> mat3x3<f32> {
  let x = q.x; let y = q.y; let z = q.z; let w = q.w;
  let x2 = x + x; let y2 = y + y; let z2 = z + z;
  let xx = x * x2; let xy = x * y2; let xz = x * z2;
  let yy = y * y2; let yz = y * z2; let zz = z * z2;
  let wx = w * x2; let wy = w * y2; let wz = w * z2;
  return mat3x3<f32>(
    vec3<f32>(1.0 - (yy + zz), xy + wz, xz - wy),
    vec3<f32>(xy - wz, 1.0 - (xx + zz), yz + wx),
    vec3<f32>(xz + wy, yz - wx, 1.0 - (xx + yy))
  );
}

// Integrates world-space angular displacement w*h onto q using exponential map
fn integrateQuat(q: vec4<f32>, w: vec3<f32>, h: f32) -> vec4<f32> {
  let d = w * h;
  let angle = length(d);
  if (angle < 1e-7) {
    let dq = vec4<f32>(0.5 * d, 1.0);
    return quatNormalize(quatMul(dq, q));
  }
  let halfAngle = 0.5 * angle;
  let axis = d / angle;
  let dq = vec4<f32>(axis * sin(halfAngle), cos(halfAngle));
  return quatNormalize(quatMul(dq, q));
}

// World-space rotation vector taking qRef -> qCur
fn quatErrorVec(qCur: vec4<f32>, qRef: vec4<f32>) -> vec3<f32> {
  let qRefInv = vec4<f32>(-qRef.xyz, qRef.w);
  var qErr = quatMul(qCur, qRefInv);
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

fn buildTangentBasis(n: vec3<f32>) -> mat2x3<f32> {
  let up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.z) > 0.9);
  let t1 = normalize(cross(up, n));
  let t2 = cross(n, t1);
  return mat2x3<f32>(t1, t2);
}

fn isFiniteVec3(v: vec3<f32>) -> bool {
  let okX = (v.x == v.x) && (abs(v.x) < 1e12);
  let okY = (v.y == v.y) && (abs(v.y) < 1e12);
  let okZ = (v.z == v.z) && (abs(v.z) < 1e12);
  return okX && okY && okZ;
}

fn isFiniteVec4(v: vec4<f32>) -> bool {
  return isFiniteVec3(v.xyz) && (v.w == v.w) && (abs(v.w) < 1e12);
}

// ---------------------------------------------------------------------------
// In-Place 6x6 Symmetric Positive-Definite LDL^T Solver: H * x = rhs
// Uses only the lower triangle of H (col <= row) and stores L strictly below
// the diagonal and D on the diagonal to avoid local-memory register spilling.
// ---------------------------------------------------------------------------

fn solve6x6SPDInPlace(H: ptr<function, array<f32, 36>>, rhs: ptr<function, array<f32, 6>>) -> array<f32, 6> {
  for (var j = 0u; j < 6u; j = j + 1u) {
    let jRow = j * 6u;
    let origDiag = (*H)[jRow + j];
    var sum = origDiag;
    for (var k = 0u; k < j; k = k + 1u) {
      let ljk = (*H)[jRow + k];
      sum = sum - ljk * ljk * (*H)[k * 6u + k];
    }
    let diagReg = max(abs(origDiag) * 1e-6, 1e-6);
    let dj = max(sum, diagReg);
    (*H)[jRow + j] = dj;

    let invDj = 1.0 / dj;
    for (var i = j + 1u; i < 6u; i = i + 1u) {
      let iRow = i * 6u;
      var s = (*H)[iRow + j];
      for (var k = 0u; k < j; k = k + 1u) {
        s = s - (*H)[iRow + k] * (*H)[jRow + k] * (*H)[k * 6u + k];
      }
      (*H)[iRow + j] = s * invDj;
    }
  }

  // Forward substitution: L * y = rhs (in-place into rhs)
  for (var i = 0u; i < 6u; i = i + 1u) {
    let iRow = i * 6u;
    var s = (*rhs)[i];
    for (var k = 0u; k < i; k = k + 1u) {
      s = s - (*H)[iRow + k] * (*rhs)[k];
    }
    (*rhs)[i] = s;
  }

  // Diagonal scaling: D * z = y
  for (var i = 0u; i < 6u; i = i + 1u) {
    (*rhs)[i] = (*rhs)[i] / (*H)[i * 6u + i];
  }

  // Backward substitution: L^T * x = z
  var x: array<f32, 6>;
  for (var ii = 0u; ii < 6u; ii = ii + 1u) {
    let i = 5u - ii;
    var s = (*rhs)[i];
    for (var k = i + 1u; k < 6u; k = k + 1u) {
      s = s - (*H)[k * 6u + i] * x[k];
    }
    x[i] = s;
  }

  return x;
}

// ---------------------------------------------------------------------------
// Entry Point 0: Populate Indirect Dispatch Arguments for update_dual
// ---------------------------------------------------------------------------

@compute @workgroup_size(1)
fn prepare_indirect() {
  let activeContacts = min(contactAux[0u], params.maxContacts);
  indirectArgs[0u] = (activeContacts + 63u) / 64u;
  indirectArgs[1u] = 1u;
  indirectArgs[2u] = 1u;
}

// ---------------------------------------------------------------------------
// Entry Point 1: Substep Prediction
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn integrate_predict(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.bodyCount) {
    return;
  }

  var b = bodies[i];
  let pos = b.pos_invMass.xyz;
  let invMass = b.pos_invMass.w;
  let quat = quatNormalize(b.quat);

  if (isBodyStatic(b) || isBodySleeping(b)) {
    let staticPose = Pose(vec4<f32>(pos, invMass), quat);
    poseState[i] = staticPose;
    poseState[params.maxBodies + i] = staticPose;
    return;
  }

  let h = params.subDt;

  // Save substep start state
  b.prevPos_rest = vec4<f32>(pos, b.prevPos_rest.w);
  b.prevQuat = quat;

  // Symplectic gravity prediction
  var vel = b.vel_sleep.xyz + vec3<f32>(0.0, 0.0, params.gravityZ) * h;
  let speed = length(vel);
  if (speed > MAX_LIN_SPEED) {
    vel = vel * (MAX_LIN_SPEED / speed);
  }

  var angVel = b.ang_flags.xyz;
  let angSpeed = length(angVel);
  if (angSpeed > MAX_ANG_SPEED) {
    angVel = angVel * (MAX_ANG_SPEED / angSpeed);
  }

  let xTilde = pos + vel * h;
  let qTilde = integrateQuat(quat, angVel, h);

  b.pos_invMass = vec4<f32>(xTilde, invMass);
  b.quat = qTilde;
  bodies[i] = b;

  let targetPose = Pose(vec4<f32>(xTilde, invMass), qTilde);
  poseState[i] = targetPose;
  poseState[params.maxBodies + i] = targetPose;
}

// ---------------------------------------------------------------------------
// Entry Point 2: Vertex-Centric AVBD Primal Solve (1 thread per body, race-free)
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn solve_primal(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.bodyCount) {
    return;
  }

  var b = bodies[i];
  if (isBodyStatic(b) || isBodySleeping(b)) {
    return;
  }

  let cCount = min(contactAux[AUX_HEADER_SIZE + i], MAX_BODY_CONTACTS);
  var bCount = 0u;
  if (params.bondCount > 0u) {
    bCount = min(bondIncidence[i], MAX_BODY_BONDS);
  }
  if (cCount == 0u && bCount == 0u) {
    return;
  }

  let poseI = poseState[i];
  let posI = poseI.pos_invMass.xyz;
  let quatI = poseI.quat;
  let targetI = poseState[params.maxBodies + i];
  let xTilde = targetI.pos_invMass.xyz;
  let qTilde = targetI.quat;

  let invMass = max(b.pos_invMass.w, 1e-6);
  let mass = 1.0 / invMass;
  let invH2 = params.invSubDt * params.invSubDt;

  // World-space inertia tensor: I_w = R * diag(1 / invI) * R^T
  let R = quatToMat3(quatI);
  let invILoc = max(b.invI_fric.xyz, vec3<f32>(1e-5));
  let ILoc = vec3<f32>(1.0 / invILoc.x, 1.0 / invILoc.y, 1.0 / invILoc.z);
  let RI = mat3x3<f32>(R[0] * ILoc.x, R[1] * ILoc.y, R[2] * ILoc.z);
  // I_w = RI * R^T
  let Iw0 = vec3<f32>(
    RI[0].x * R[0].x + RI[1].x * R[1].x + RI[2].x * R[2].x,
    RI[0].y * R[0].x + RI[1].y * R[1].x + RI[2].y * R[2].x,
    RI[0].z * R[0].x + RI[1].z * R[1].x + RI[2].z * R[2].x
  );
  let Iw1 = vec3<f32>(
    RI[0].x * R[0].y + RI[1].x * R[1].y + RI[2].x * R[2].y,
    RI[0].y * R[0].y + RI[1].y * R[1].y + RI[2].y * R[2].y,
    RI[0].z * R[0].y + RI[1].z * R[1].y + RI[2].z * R[2].y
  );
  let Iw2 = vec3<f32>(
    RI[0].x * R[0].z + RI[1].x * R[1].z + RI[2].x * R[2].z,
    RI[0].y * R[0].z + RI[1].y * R[1].z + RI[2].y * R[2].z,
    RI[0].z * R[0].z + RI[1].z * R[1].z + RI[2].z * R[2].z
  );
  let Iw = mat3x3<f32>(Iw0, Iw1, Iw2);

  // Assemble inertial gradient and 6x6 Hessian
  var H: array<f32, 36>;
  for (var k = 0u; k < 36u; k = k + 1u) { H[k] = 0.0; }

  let mH2 = mass * invH2;
  H[0u] = mH2;
  H[7u] = mH2;
  H[14u] = mH2;

  let IwH2_0 = Iw[0] * invH2;
  let IwH2_1 = Iw[1] * invH2;
  let IwH2_2 = Iw[2] * invH2;
  H[21u] = IwH2_0.x; H[22u] = IwH2_1.x; H[23u] = IwH2_2.x;
  H[27u] = IwH2_0.y; H[28u] = IwH2_1.y; H[29u] = IwH2_2.y;
  H[33u] = IwH2_0.z; H[34u] = IwH2_1.z; H[35u] = IwH2_2.z;

  let linErr = (posI - xTilde) * mH2;
  let phiErr = quatErrorVec(quatI, qTilde);
  let angErr = (Iw * phiErr) * invH2;

  var g: array<f32, 6>;
  g[0] = linErr.x; g[1] = linErr.y; g[2] = linErr.z;
  g[3] = angErr.x; g[4] = angErr.y; g[5] = angErr.z;

  let listBase = i * MAX_BODY_CONTACTS;

  for (var ci = 0u; ci < cCount; ci = ci + 1u) {
    let entry = bodyContactList[listBase + ci];
    let cIdx = entry >> 1u;
    let isB = (entry & 1u) != 0u;
    if (cIdx >= params.maxContacts) {
      continue;
    }

    let c = contacts[cIdx];
    if ((c.info.z & CONTACT_LIST_OVERFLOW) != 0u) { continue; }
    let idxA = c.info.x;
    let idxB = c.info.y;
    let isGround = (idxB == GROUND_BODY);
    if (!isGround && bCount > 0u) {
      let partnerIdx = select(idxB, idxA, isB);
      if (hasActiveBondBetween(i, bCount, partnerIdx)) {
        continue;
      }
    }
    let isDynDyn = (c.info.z & 2u) != 0u;

    let poseA = poseState[idxA];
    let pA = poseA.pos_invMass.xyz + quatRotate(poseA.quat, c.rA_fric.xyz);

    var pB = c.rB_rest.xyz;
    var pB_prev = c.rB_rest.xyz;
    if (!isGround) {
      let poseB = poseState[idxB];
      pB = poseB.pos_invMass.xyz + quatRotate(poseB.quat, c.rB_rest.xyz);
      let bB_prevPos = bodies[idxB].prevPos_rest.xyz;
      let bB_prevQuat = bodies[idxB].prevQuat;
      pB_prev = bB_prevPos + quatRotate(bB_prevQuat, c.rB_rest.xyz);
    }

    let bA_prevPos = bodies[idxA].prevPos_rest.xyz;
    let bA_prevQuat = bodies[idxA].prevQuat;
    let pA_prev = bA_prevPos + quatRotate(bA_prevQuat, c.rA_fric.xyz);

    let n = c.normal_pen.xyz;
    let initDepth = c.normal_pen.w;
    let mu = c.rA_fric.w;

    let lambdaN = c.dual.x;
    let lambdaT1 = c.dual.y;
    let lambdaT2 = c.dual.z;
    let kN = c.dual.w;

    // Limit single-substep depenetration of deep initial overlaps so stacked/spawned contacts don't inject 240 Hz velocity spikes
    let Cn = contactSeparation(dot(pA - pB, n), initDepth, isGround);

    let fnVal = min(0.0, lambdaN + kN * Cn);
    if (fnVal < 0.0) {
      let sgn = select(1.0, -1.0, isB);
      let rI = select(pA - posI, pB - posI, isB);
      // Majorization factor 2.0 for dynamic-dynamic contacts guarantees monotone parallel Jacobi descent
      let hWeight = select(1.0, 2.0, isDynDyn);

      // Normal Jacobian Jn = [sgn * n, cross(rI, sgn * n)]
      let jnLin = n * sgn;
      let jnAng = cross(rI, jnLin);
      var Jn = array<f32, 6>(jnLin.x, jnLin.y, jnLin.z, jnAng.x, jnAng.y, jnAng.z);

      let hkN = hWeight * kN;
      for (var row = 0u; row < 6u; row = row + 1u) {
        g[row] = g[row] + fnVal * Jn[row];
        let rowOff = row * 6u;
        let vRow = hkN * Jn[row];
        for (var col = 0u; col <= row; col = col + 1u) {
          H[rowOff + col] = H[rowOff + col] + vRow * Jn[col];
        }
      }

      // Coulomb friction along orthonormal tangent basis (t1, t2)
      let tb = buildTangentBasis(n);
      let t1 = tb[0];
      let t2 = tb[1];
      let dp = (pA - pA_prev) - (pB - pB_prev);
      let Ct1 = dot(dp, t1);
      let Ct2 = dot(dp, t2);

      let kT = kN * 0.5;
      var ft1 = lambdaT1 + kT * Ct1;
      var ft2 = lambdaT2 + kT * Ct2;

      let fMax = mu * (-fnVal);
      let fMag = sqrt(ft1 * ft1 + ft2 * ft2);
      var fScale = 1.0;
      if (fMag > fMax && fMag > 1e-8) {
        fScale = fMax / fMag;
        ft1 = ft1 * fScale;
        ft2 = ft2 * fScale;
      }

      let jt1Lin = t1 * sgn;
      let jt1Ang = cross(rI, jt1Lin);
      var Jt1 = array<f32, 6>(jt1Lin.x, jt1Lin.y, jt1Lin.z, jt1Ang.x, jt1Ang.y, jt1Ang.z);

      let jt2Lin = t2 * sgn;
      let jt2Ang = cross(rI, jt2Lin);
      var Jt2 = array<f32, 6>(jt2Lin.x, jt2Lin.y, jt2Lin.z, jt2Ang.x, jt2Ang.y, jt2Ang.z);

      let hkT = hWeight * kT * fScale;
      for (var row = 0u; row < 6u; row = row + 1u) {
        g[row] = g[row] + ft1 * Jt1[row] + ft2 * Jt2[row];
        let rowOff = row * 6u;
        let v1 = hkT * Jt1[row];
        let v2 = hkT * Jt2[row];
        for (var col = 0u; col <= row; col = col + 1u) {
          H[rowOff + col] = H[rowOff + col] + v1 * Jt1[col] + v2 * Jt2[col];
        }
      }
    }
  }

  // Accumulate incident 6-DOF breakable/plastic structural bonds (skipped when bondCount == 0)
  if (bCount > 0u) {
    let bondListBase = params.maxBodies + i * MAX_BODY_BONDS;
    for (var bi = 0u; bi < bCount; bi = bi + 1u) {
      let entry = bondIncidence[bondListBase + bi];
      let bIdx = entry >> 1u;
      let isB = (entry & 1u) != 0u;
      if (bIdx >= params.bondCount) {
        continue;
      }

      let bond = bonds[bIdx];
      let bFlags = bond.info.z;
      if ((bFlags & BOND_FLAG_ACTIVE) == 0u || (bFlags & BOND_FLAG_BROKEN) != 0u) {
        continue;
      }

      let idxA = bond.info.x;
      let idxB = bond.info.y;
      if (idxA >= params.bodyCount || idxB >= params.bodyCount) {
        continue;
      }

      let otherIdx = select(idxB, idxA, isB);
      let otherBody = bodies[otherIdx];
      let otherImm = isBodyStatic(otherBody) || isBodySleeping(otherBody);
      // 2x dynamic-dynamic majorization guarantees monotone Block-Jacobi AVBD convergence
      let hWeight = select(2.0, 1.0, otherImm);

      let poseA = poseState[idxA];
      let poseB = poseState[idxB];
      let qA = quatNormalize(poseA.quat);
      let qB = quatNormalize(poseB.quat);

      let pA = poseA.pos_invMass.xyz + quatRotate(qA, bond.anchorA_kPos.xyz);
      let pB = poseB.pos_invMass.xyz + quatRotate(qB, bond.anchorB_kAng.xyz);
      let ePos = pA - pB;

      let qRestB = quatNormalize(quatMul(qA, quatNormalize(bond.relQuat)));
      let eAng = quatErrorVec(qB, qRestB);

      let kPos = max(bond.anchorA_kPos.w, 1.0);
      let kAng = max(bond.anchorB_kAng.w, 1.0);
      let comp = max(bond.axis_comp.w, 0.0);
      let posDenom = 1.0 + comp * kPos;
      let angDenom = 1.0 + comp * kAng;

      // Gradient contributions (units: fPos in kN, fAng in kN*m)
      var fPos = (bond.lamPos_maxF.xyz + kPos * ePos) / posDenom;
      var fAng = (bond.lamAng_maxM.xyz + kAng * eAng) / angDenom;

      // Physical strength cap: a bond can never exert more than maxForce / maxMoment before snapping,
      // preventing unphysical slingshot impulses on the iteration right before update_bond_dual fractures it.
      var posScale = 1.0;
      let maxF = max(bond.lamPos_maxF.w, 1e-3);
      let fPosMag = length(fPos);
      if (fPosMag > maxF && fPosMag > 1e-6) {
        posScale = maxF / fPosMag;
        fPos = fPos * posScale;
      }

      // Angular strength / ductile plastic yield cone projection (rotational analogue of Coulomb friction):
      // Caps resisting moment at plateauM (ductile) or maxMoment (brittle) and softens tangent Hessian by angScale.
      var angScale = 1.0;
      let maxM = max(bond.lamAng_maxM.w, 1e-3);
      var capM = maxM;
      if ((bFlags & BOND_FLAG_DUCTILE) != 0u) {
        let yieldM = clamp(bond.plastic_util.x, 0.1, 1.0) * maxM;
        let hardFrac = clamp(bond.plastic_util.z / max(bond.plastic_util.y, 0.01), 0.0, 1.0);
        capM = mix(yieldM, maxM, hardFrac);
      }
      let fAngMag = length(fAng);
      if (fAngMag > capM && fAngMag > 1e-6) {
        angScale = capM / fAngMag;
        fAng = fAng * angScale;
      }

      let sgnPos = select(1.0, -1.0, isB);
      let sgnAng = select(-1.0, 1.0, isB);
      let rI = select(pA - posI, pB - posI, isB);

      let fPosSgn = fPos * sgnPos;
      let tauPos = cross(rI, fPosSgn);
      let fAngSgn = fAng * sgnAng;

      g[0] = g[0] + fPosSgn.x;
      g[1] = g[1] + fPosSgn.y;
      g[2] = g[2] + fPosSgn.z;
      g[3] = g[3] + tauPos.x + fAngSgn.x;
      g[4] = g[4] + tauPos.y + fAngSgn.y;
      g[5] = g[5] + tauPos.z + fAngSgn.z;

      // Exact closed-form 6x6 lower-triangle Hessian for 3-DOF positional + 3-DOF angular weld
      let hkPos = hWeight * (kPos / posDenom) * posScale;
      let hkAng = hWeight * (kAng / angDenom) * angScale;

      // Linear-linear diagonal block: hkPos * I_3
      H[0u] = H[0u] + hkPos;
      H[7u] = H[7u] + hkPos;
      H[14u] = H[14u] + hkPos;

      // Angular-linear coupling block (rows 3..5, cols 0..2): hkPos * [rI]_x
      H[19u] = H[19u] - hkPos * rI.z;
      H[20u] = H[20u] + hkPos * rI.y;
      H[24u] = H[24u] + hkPos * rI.z;
      H[26u] = H[26u] - hkPos * rI.x;
      H[30u] = H[30u] - hkPos * rI.y;
      H[31u] = H[31u] + hkPos * rI.x;

      // Angular-angular lower triangle: hkPos * (||rI||^2 I_3 - rI rI^T) + hkAng * I_3
      let rx2 = rI.x * rI.x;
      let ry2 = rI.y * rI.y;
      let rz2 = rI.z * rI.z;
      H[21u] = H[21u] + hkPos * (ry2 + rz2) + hkAng;
      H[27u] = H[27u] - hkPos * (rI.x * rI.y);
      H[28u] = H[28u] + hkPos * (rx2 + rz2) + hkAng;
      H[33u] = H[33u] - hkPos * (rI.x * rI.z);
      H[34u] = H[34u] - hkPos * (rI.y * rI.z);
      H[35u] = H[35u] + hkPos * (rx2 + ry2) + hkAng;
    }
  }

  // Solve H * du = -g in-place
  for (var r = 0u; r < 6u; r = r + 1u) {
    g[r] = -g[r];
  }
  let du = solve6x6SPDInPlace(&H, &g);

  var dx = vec3<f32>(du[0], du[1], du[2]);
  var dtheta = vec3<f32>(du[3], du[4], du[5]);

  if (!isFiniteVec3(dx) || !isFiniteVec3(dtheta)) {
    return;
  }

  let dxLen = length(dx);
  if (dxLen > MAX_STEP_DX) {
    dx = dx * (MAX_STEP_DX / dxLen);
  }
  let dtLen = length(dtheta);
  if (dtLen > MAX_STEP_DTHETA) {
    dtheta = dtheta * (MAX_STEP_DTHETA / dtLen);
  }

  let newPos = posI + dx;
  let newQuat = integrateQuat(quatI, dtheta, 1.0);

  if (isFiniteVec3(newPos) && isFiniteVec4(newQuat)) {
    bodies[i].pos_invMass = vec4<f32>(newPos, b.pos_invMass.w);
    bodies[i].quat = newQuat;
  }
}

// ---------------------------------------------------------------------------
// Entry Point 3: Sync Updated Poses into Snapshot Buffer
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn sync_poses(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.bodyCount) {
    return;
  }
  let b = bodies[i];
  poseState[i] = Pose(b.pos_invMass, b.quat);
}

// ---------------------------------------------------------------------------
// Entry Point 4: AVBD Dual Multiplier & Penalty Escalation Update (1 thread/contact)
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn update_dual(@builtin(global_invocation_id) gid: vec3<u32>) {
  let cIdx = gid.x;
  let activeContacts = min(contactAux[0u], params.maxContacts);
  if (cIdx >= activeContacts) {
    return;
  }

  var c = contacts[cIdx];
  if ((c.info.z & CONTACT_LIST_OVERFLOW) != 0u) { return; }
  let idxA = c.info.x;
  let idxB = c.info.y;
  let isGround = (idxB == GROUND_BODY);

  // Suppress contact dual accumulation between bodies currently welded by an active unbroken bond
  if (!isGround && params.bondCount > 0u) {
    let bCountA = min(bondIncidence[idxA], MAX_BODY_BONDS);
    if (hasActiveBondBetween(idxA, bCountA, idxB)) {
      c.dual = vec4<f32>(0.0, 0.0, 0.0, c.dual.w);
      contacts[cIdx] = c;
      return;
    }
  }

  let bA = bodies[idxA];
  let pA = bA.pos_invMass.xyz + quatRotate(bA.quat, c.rA_fric.xyz);
  let pA_prev = bA.prevPos_rest.xyz + quatRotate(bA.prevQuat, c.rA_fric.xyz);

  var pB = c.rB_rest.xyz;
  var pB_prev = c.rB_rest.xyz;
  var invMassSum = bA.pos_invMass.w;

  if (!isGround) {
    let bB = bodies[idxB];
    pB = bB.pos_invMass.xyz + quatRotate(bB.quat, c.rB_rest.xyz);
    pB_prev = bB.prevPos_rest.xyz + quatRotate(bB.prevQuat, c.rB_rest.xyz);
    if ((c.info.z & 2u) != 0u) {
      invMassSum = invMassSum + bB.pos_invMass.w;
    }
  }

  let n = c.normal_pen.xyz;
  let initDepth = c.normal_pen.w;
  let mu = c.rA_fric.w;

  var lambdaN = c.dual.x;
  var lambdaT1 = c.dual.y;
  var lambdaT2 = c.dual.z;
  var kN = c.dual.w;

  let Cn = contactSeparation(dot(pA - pB, n), initDepth, isGround);

  // Dual ascent on unilateral normal multiplier
  lambdaN = min(0.0, lambdaN + kN * Cn);

  if (lambdaN < 0.0) {
    let tb = buildTangentBasis(n);
    let dp = (pA - pA_prev) - (pB - pB_prev);
    let Ct1 = dot(dp, tb[0]);
    let Ct2 = dot(dp, tb[1]);
    let kT = kN * 0.5;
    lambdaT1 = lambdaT1 + kT * Ct1;
    lambdaT2 = lambdaT2 + kT * Ct2;

    let fMax = mu * (-lambdaN);
    let fMag = sqrt(lambdaT1 * lambdaT1 + lambdaT2 * lambdaT2);
    if (fMag > fMax && fMag > 1e-8) {
      let s = fMax / fMag;
      lambdaT1 = lambdaT1 * s;
      lambdaT2 = lambdaT2 * s;
    }

    // Adaptive AVBD penalty escalation when residual penetration remains
    if (Cn < -1e-4) {
      let mEff = 1.0 / max(invMassSum, 1e-4);
      let kMax = params.betaMax * mEff * params.invSubDt * params.invSubDt;
      kN = min(kMax, kN * 1.45);
    }
  } else {
    lambdaT1 = 0.0;
    lambdaT2 = 0.0;
  }

  c.dual = vec4<f32>(lambdaN, lambdaT1, lambdaT2, kN);
  contacts[cIdx] = c;
}

// ---------------------------------------------------------------------------
// Entry Point 5: Post-Substep Velocity Derivation
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn derive_velocities(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.bodyCount) {
    return;
  }

  var b = bodies[i];
  if (isBodyStatic(b) || isBodySleeping(b)) {
    return;
  }

  let pos = b.pos_invMass.xyz;
  let quat = quatNormalize(b.quat);
  let prevPos = b.prevPos_rest.xyz;
  let prevQuat = b.prevQuat;

  if (!isFiniteVec3(pos) || !isFiniteVec4(quat)) {
    b.pos_invMass = vec4<f32>(prevPos, b.pos_invMass.w);
    b.quat = quatNormalize(prevQuat);
    b.vel_sleep = vec4<f32>(0.0, 0.0, 0.0, b.vel_sleep.w);
    b.ang_flags = vec4<f32>(0.0, 0.0, 0.0, b.ang_flags.w);
    bodies[i] = b;
    return;
  }

  var vNew = (pos - prevPos) * params.invSubDt;
  var wNew = quatErrorVec(quat, prevQuat) * params.invSubDt;

  // Damp resting jitter only when a load-bearing contact leads to the terrain or
  // a fixed/sleeping body. Free-falling pieces can share bonds and speculative contacts.
  let cCount = min(contactAux[AUX_HEADER_SIZE + i], MAX_BODY_CONTACTS);
  var hasSupport = false;
  for (var k = 0u; k < cCount; k++) {
    let entry = bodyContactList[i * MAX_BODY_CONTACTS + k];
    let c = contacts[entry >> 1u];
    if ((c.info.z & CONTACT_LIST_OVERFLOW) != 0u) { continue; }
    if (c.dual.x >= 0.0) {
      if (c.normal_pen.w <= params.penSlop) { continue; }
      let other = select(c.info.y, c.info.x, (entry & 1u) != 0u);
      if (other != GROUND_BODY && hasActiveBondBetween(i, min(bondIncidence[i], MAX_BODY_BONDS), other)) {
        continue;
      }
    }
    // Positional overlap repair can move a resting plate by centimetres in a
    // 1/240 s substep. Keep that repair out of the outgoing impact velocity.
    let isB = (entry & 1u) != 0u;
    let normal = select(c.normal_pen.xyz, -c.normal_pen.xyz, isB);
    let limits = unpack2x16float(c.info.w);
    let outwardLimit = select(limits.x, limits.y, isB);
    let arm = quatRotate(quat, select(c.rA_fric.xyz, c.rB_rest.xyz, isB));
    let torque = cross(arm, normal);
    let invITorque = quatRotate(quat, quatRotate(vec4<f32>(-quat.xyz, quat.w), torque) * b.invI_fric.xyz);
    let pointSpeed = dot(vNew, normal) + dot(wNew, torque);
    let excess = max(0.0, pointSpeed - max(0.0, outwardLimit) - 0.1);
    let correction = excess / max(b.pos_invMass.w + dot(torque, invITorque), 1e-5);
    vNew -= normal * (correction * b.pos_invMass.w);
    wNew -= invITorque * correction;
    if ((c.info.z & 2u) == 0u && c.normal_pen.z > 0.35 && c.dual.x < 0.0) {
      hasSupport = true;
    }
  }
  if (hasSupport) {
    vNew = vNew * params.damping;
    wNew = wNew * (params.damping * 0.965);
    let rawLin = length(vNew);
    let rawAng = length(wNew);
    if (rawLin < 0.85 && rawAng < 2.0) {
      vNew = vNew * 0.80;
      wNew = wNew * 0.72;
      if (rawLin < 0.18 && rawAng < 0.40) {
        vNew = vNew * 0.65;
        wNew = wNew * 0.55;
      }
    }
  } else {
    vNew = vNew * 0.9995;
    wNew = wNew * 0.998;
  }

  let linSpeed = length(vNew);
  if (linSpeed > MAX_LIN_SPEED) {
    vNew = vNew * (MAX_LIN_SPEED / linSpeed);
  }
  let angSpeed = length(wNew);
  if (angSpeed > MAX_ANG_SPEED) {
    wNew = wNew * (MAX_ANG_SPEED / angSpeed);
  }

  b.quat = quat;
  b.vel_sleep = vec4<f32>(vNew, b.vel_sleep.w);
  b.ang_flags = vec4<f32>(wNew, b.ang_flags.w);
  bodies[i] = b;
}
