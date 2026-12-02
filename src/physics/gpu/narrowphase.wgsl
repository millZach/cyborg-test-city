// Narrowphase Collision Detection for WebGPU AVBD Rigid-Body Solver
// Entry points:
//   - narrowphase_hf:    dynamic awake bodies vs shared deformable heightfield (up to 4 deepest contacts/body)
//   - narrowphase_pairs: spatial-hash body-body SAT + face-clipping manifolds (OBB-OBB, OBB-Hull, Hull-Hull)

const FLAG_STATIC: u32 = 1u;
const FLAG_SLEEPING: u32 = 2u;
const FLAG_KINEMATIC: u32 = 16u;
const FLAG_PARKED: u32 = 2048u;

const GROUND_BODY: u32 = 0xFFFFFFFFu;
const CONTACT_LIST_OVERFLOW: u32 = 4u;
const MAX_CELL_BODIES: u32 = 24u;
const MAX_BODY_CONTACTS: u32 = 20u;
const AUX_HEADER_SIZE: u32 = 16u;

const HF_SPECULATIVE_MARGIN: f32 = 0.06;
const PAIR_SPECULATIVE_MARGIN: f32 = 0.03;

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
  iterIndex: u32,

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

struct BodyAabb {
  minP: vec4<f32>,
  maxP: vec4<f32>,
};

struct Contact {
  info: vec4<u32>,       // w packs the outgoing contact-point speed limits for A and B (two f16s)
  normal_pen: vec4<f32>, // xyz = normal (from B to A), w = initDepth (>= 0)
  rA_fric: vec4<f32>,    // xyz = local anchor on A, w = friction mu
  rB_rest: vec4<f32>,    // xyz = local anchor on B (or world ground point), w = restitution
  dual: vec4<f32>,       // x = lambdaN, y = lambdaT1, z = lambdaT2, w = penaltyK
};

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> bodies: array<Body>;
@group(0) @binding(2) var<storage, read> bodyAabbs: array<BodyAabb>;
@group(0) @binding(3) var<storage, read> hashGrid: array<u32>;
@group(0) @binding(4) var<storage, read> hullData: array<u32>;
@group(0) @binding(5) var<storage, read> heightfield: array<f32>;
@group(0) @binding(6) var<storage, read_write> contacts: array<Contact>;
@group(0) @binding(7) var<storage, read_write> bodyContactList: array<u32>;
@group(0) @binding(8) var<storage, read_write> contactAux: array<atomic<u32>>;

// ---------------------------------------------------------------------------
// Math Helpers
// ---------------------------------------------------------------------------

fn quatRotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

fn quatRotateInv(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let qInv = vec4<f32>(-q.xyz, q.w);
  return quatRotate(qInv, v);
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

fn isBodyParked(b: Body) -> bool {
  let flags = bitcast<u32>(b.ang_flags.w);
  return (flags & FLAG_PARKED) != 0u;
}

fn isBodyKinematic(b: Body) -> bool {
  let flags = bitcast<u32>(b.ang_flags.w);
  return ((flags & FLAG_KINEMATIC) != 0u) && ((flags & FLAG_PARKED) == 0u);
}

fn isBodyStatic(b: Body) -> bool {
  let flags = bitcast<u32>(b.ang_flags.w);
  return ((flags & (FLAG_STATIC | FLAG_KINEMATIC)) != 0u) || (b.pos_invMass.w <= 0.0);
}

fn isBodySleeping(b: Body) -> bool {
  let flags = bitcast<u32>(b.ang_flags.w);
  return (flags & FLAG_SLEEPING) != 0u;
}

fn hashCell(cx: i32, cy: i32, cz: i32, mask: u32) -> u32 {
  let ux = bitcast<u32>(cx);
  let uy = bitcast<u32>(cy);
  let uz = bitcast<u32>(cz);
  return ((ux * 73856093u) + (uy * 19349663u) + (uz * 83492791u)) & mask;
}

fn computeCellBounds(aabbMin: vec3<f32>, aabbMax: vec3<f32>, center: vec3<f32>, invCell: f32) -> mat2x3<f32> {
  var cMin = floor(aabbMin * invCell);
  var cMax = floor(aabbMax * invCell);
  let span = cMax - cMin + vec3<f32>(1.0);
  if (span.x * span.y * span.z > 8.0) {
    cMin = floor(center * invCell - vec3<f32>(0.5));
    cMax = cMin + vec3<f32>(1.0);
  }
  return mat2x3<f32>(cMin, cMax);
}

// ---------------------------------------------------------------------------
// Packed Hull Accessors
// ---------------------------------------------------------------------------

fn readHullHeader(shapeId: u32) -> vec4<u32> {
  let base = params.hullHeadersOff + shapeId * 4u;
  return vec4<u32>(
    hullData[base + 0u],
    hullData[base + 1u],
    hullData[base + 2u],
    hullData[base + 3u]
  );
}

fn readHullVert(vertIndex: u32) -> vec3<f32> {
  let base = params.hullVertsOff + vertIndex * 4u;
  return vec3<f32>(
    bitcast<f32>(hullData[base + 0u]),
    bitcast<f32>(hullData[base + 1u]),
    bitcast<f32>(hullData[base + 2u])
  );
}

fn readHullPlane(faceIndex: u32) -> vec4<f32> {
  let base = params.hullPlanesOff + faceIndex * 4u;
  return vec4<f32>(
    bitcast<f32>(hullData[base + 0u]),
    bitcast<f32>(hullData[base + 1u]),
    bitcast<f32>(hullData[base + 2u]),
    bitcast<f32>(hullData[base + 3u])
  );
}

fn readHullFaceMeta(faceIndex: u32) -> vec2<u32> {
  let base = params.hullMetaOff + faceIndex * 4u;
  return vec2<u32>(hullData[base + 0u], hullData[base + 1u]);
}

fn readHullFaceVertIdx(idx: u32) -> u32 {
  return hullData[params.hullIndicesOff + idx];
}

// ---------------------------------------------------------------------------
// Deformable Heightfield Sampling (exact bilinear + central-difference normal)
// ---------------------------------------------------------------------------

fn sampleHeight(x: f32, y: f32) -> f32 {
  let maxX = f32(params.hfWidth - 1u);
  let maxY = f32(params.hfHeight - 1u);
  let gx = clamp((x + params.hfExtent) * params.hfInvCellX, 0.0, maxX);
  let gy = clamp((y + params.hfExtent) * params.hfInvCellY, 0.0, maxY);

  let ix0 = u32(floor(gx));
  let iy0 = u32(floor(gy));
  let ix1 = min(ix0 + 1u, params.hfWidth - 1u);
  let iy1 = min(iy0 + 1u, params.hfHeight - 1u);
  let tx = gx - f32(ix0);
  let ty = gy - f32(iy0);

  let row0 = iy0 * params.hfWidth;
  let row1 = iy1 * params.hfWidth;
  let h00 = heightfield[row0 + ix0];
  let h10 = heightfield[row0 + ix1];
  let h01 = heightfield[row1 + ix0];
  let h11 = heightfield[row1 + ix1];

  return mix(mix(h00, h10, tx), mix(h01, h11, tx), ty);
}

fn sampleNormal(x: f32, y: f32) -> vec3<f32> {
  let hx = params.hfCellX * 0.5;
  let hy = params.hfCellY * 0.5;
  let dhdx = (sampleHeight(x + hx, y) - sampleHeight(x - hx, y)) / params.hfCellX;
  let dhdy = (sampleHeight(x, y + hy) - sampleHeight(x, y - hy)) / params.hfCellY;
  return normalize(vec3<f32>(-dhdx, -dhdy, 1.0));
}

// ---------------------------------------------------------------------------
// Contact Emission
// ---------------------------------------------------------------------------

fn emitContact(
  idxA: u32,
  idxB: u32,
  bA: Body,
  bB: Body,
  normal: vec3<f32>,
  initDepth: f32,
  pA_world: vec3<f32>,
  pB_world: vec3<f32>,
  mu: f32,
  rest: f32,
  isGround: bool
) {
  let cIdx = atomicAdd(&contactAux[0u], 1u);
  if (cIdx >= params.maxContacts) {
    atomicAdd(&contactAux[1u], 1u);
    return;
  }

  let rA_local = quatRotateInv(bA.quat, pA_world - bA.pos_invMass.xyz);
  var rB_local = pB_world;
  var invMassSum = bA.pos_invMass.w;
  var cFlags = 0u;

  if (isGround) {
    cFlags = 1u; // ground contact
  } else {
    var pB_adj = pB_world;
    if (isBodyKinematic(bB)) {
      // Transfer kinematic approach velocity into AVBD positional depenetration so
      // derive_velocities yields an immediate outward scatter impulse along normal (B -> A).
      let vApproach = dot(bB.vel_sleep.xyz, normal);
      if (vApproach > 0.25) {
        let kinLead = min(0.06, vApproach * params.subDt);
        pB_adj = pB_world + normal * kinLead;
      }
    }
    rB_local = quatRotateInv(bB.quat, pB_adj - bB.pos_invMass.xyz);
    if (!isBodyStatic(bB) && !isBodySleeping(bB)) {
      invMassSum = invMassSum + bB.pos_invMass.w;
      cFlags = 2u; // dynamic-dynamic contact
    }
  }

  let mEff = 1.0 / max(invMassSum, 1e-4);
  let kInit = params.betaInit * mEff * params.invSubDt * params.invSubDt;
  let pointA = bA.vel_sleep.xyz + cross(bA.ang_flags.xyz, pA_world - bA.pos_invMass.xyz);
  var pointB = vec3<f32>(0.0);
  if (!isGround) {
    pointB = bB.vel_sleep.xyz + cross(bB.ang_flags.xyz, pB_world - bB.pos_invMass.xyz);
  }
  // Outgoing speed at each contact point after a restitution impulse. The
  // position solver uses the same point Jacobians for linear and angular motion.
  let armA = quatRotateInv(bA.quat, cross(pA_world - bA.pos_invMass.xyz, normal));
  let invA = bA.pos_invMass.w + dot(armA * armA, bA.invI_fric.xyz);
  var invB = 0.0;
  if (cFlags == 2u) {
    let armB = quatRotateInv(bB.quat, cross(pB_world - bB.pos_invMass.xyz, normal));
    invB = bB.pos_invMass.w + dot(armB * armB, bB.invI_fric.xyz);
  }
  let closing = max(0.0, dot(pointB - pointA, normal));
  let impactImpulse = (1.0 + rest) * closing / max(invA + invB, 1e-5);
  let outA = dot(pointA, normal) + impactImpulse * invA;
  let outB = dot(pointB, -normal) + impactImpulse * invB;

  // A dynamic pair must participate on both sides. A full incidence list
  // otherwise makes one loose body act like an immovable wall to its neighbor.
  if (!isBodyStatic(bA) && !isBodySleeping(bA)) {
    let slotA = atomicAdd(&contactAux[AUX_HEADER_SIZE + idxA], 1u);
    if (slotA < MAX_BODY_CONTACTS) {
      bodyContactList[idxA * MAX_BODY_CONTACTS + slotA] = (cIdx << 1u) | 0u;
    } else {
      cFlags |= CONTACT_LIST_OVERFLOW;
    }
  }

  if (!isGround && !isBodyStatic(bB) && !isBodySleeping(bB)) {
    let slotB = atomicAdd(&contactAux[AUX_HEADER_SIZE + idxB], 1u);
    if (slotB < MAX_BODY_CONTACTS) {
      bodyContactList[idxB * MAX_BODY_CONTACTS + slotB] = (cIdx << 1u) | 1u;
    } else {
      cFlags |= CONTACT_LIST_OVERFLOW;
    }
  }
  contacts[cIdx] = Contact(
    vec4<u32>(idxA, idxB, cFlags, pack2x16float(vec2<f32>(outA, outB))),
    vec4<f32>(normal, max(0.0, initDepth)),
    vec4<f32>(rA_local, mu),
    vec4<f32>(rB_local, rest),
    vec4<f32>(0.0, 0.0, 0.0, kInit)
  );
}

// ---------------------------------------------------------------------------
// Entry Point 1: Heightfield Narrowphase (1 thread per body)
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn narrowphase_hf(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.bodyCount) {
    return;
  }

  let b = bodies[i];
  if (isBodyStatic(b) || isBodySleeping(b)) {
    return;
  }

  let pos = b.pos_invMass.xyz;
  let quat = b.quat;
  let halfExt = b.half_shape.xyz;
  let shapeId = bitcast<u32>(b.half_shape.w);

  // Quick conservative heightfield reject using center + bounding radius
  let boundR = bodyAabbs[i].minP.w;
  let centerHf = sampleHeight(pos.x, pos.y);
  // Allow generous slope margin (4.0m) in quick reject so steep crater walls are never skipped
  if (pos.z - boundR > centerHf + 4.0) {
    return;
  }

  // Keep up to 4 deepest ground contact candidates (frame-dt velocity-adaptive margin prevents tunneling across substeps)
  let hfMargin = max(HF_SPECULATIVE_MARGIN, length(b.vel_sleep.xyz) * params.dt * 1.4);
  var bestSd = array<f32, 4>(1e9, 1e9, 1e9, 1e9);
  var bestPA = array<vec3<f32>, 4>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
  var bestPG = array<vec3<f32>, 4>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
  var bestN = array<vec3<f32>, 4>(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 0.0, 1.0));
  let tyre = hasTyreProfile(bitcast<u32>(b.ang_flags.w));
  let hull = shapeId > 0u && shapeId <= params.hullCount;
  var sampleCount = 14u; // OBB corners and face centers.
  var vertOff = 0u;
  if (tyre) {
    sampleCount = TYRE_POINT_COUNT;
  } else if (hull) {
    let hdr = readHullHeader(shapeId);
    vertOff = hdr.x;
    sampleCount = min(hdr.y, 64u);
  }
  for (var k = 0u; k < sampleCount; k = k + 1u) {
    var localP = vec3<f32>(0.0);
    if (tyre) {
      localP = tyreContactVertex(k, halfExt);
    } else if (hull) {
      localP = readHullVert(vertOff + k) * halfExt;
    } else if (k < 8u) {
      let sx = select(-1.0, 1.0, (k & 1u) != 0u);
      let sy = select(-1.0, 1.0, (k & 2u) != 0u);
      let sz = select(-1.0, 1.0, (k & 4u) != 0u);
      localP = vec3<f32>(sx * halfExt.x, sy * halfExt.y, sz * halfExt.z);
    } else {
      let f = k - 8u;
      let sgn = select(-1.0, 1.0, (f & 1u) != 0u);
      let ax = f >> 1u;
      localP[ax] = sgn * halfExt[ax];
    }
    let pW = pos + quatRotate(quat, localP);
    let dz = pW.z - sampleHeight(pW.x, pW.y);
    if (dz > hfMargin * 1.5) { continue; }
    let hfN = sampleNormal(pW.x, pW.y);
    let sd = dz * hfN.z;
    if (sd > hfMargin) { continue; }

    var worstSlot = 0u;
    var worstVal = bestSd[0];
    for (var s = 1u; s < 4u; s = s + 1u) {
      if (bestSd[s] > worstVal) {
        worstVal = bestSd[s];
        worstSlot = s;
      }
    }
    if (sd < worstVal) {
      bestSd[worstSlot] = sd;
      bestPA[worstSlot] = pW;
      bestPG[worstSlot] = pW - hfN * sd;
      bestN[worstSlot] = hfN;
    }
  }

  let mu = clamp(b.invI_fric.w, 0.1, 1.5);
  let rest = clamp(b.prevPos_rest.w, 0.0, 0.6);
  var dummyB = b;

  for (var s = 0u; s < 4u; s = s + 1u) {
    if (bestSd[s] <= hfMargin) {
      let depth = max(0.0, -bestSd[s]);
      emitContact(i, GROUND_BODY, b, dummyB, bestN[s], depth, bestPA[s], bestPG[s], mu, rest, true);
      atomicAdd(&contactAux[2u], 1u);
    }
  }
}

// ---------------------------------------------------------------------------
// Unified Convex Polyhedron Helpers (OBB + Voronoi Hull)
// ---------------------------------------------------------------------------

fn getFaceCount(shapeId: u32) -> u32 {
  if (shapeId == 0u || shapeId > params.hullCount) {
    return 6u;
  }
  return min(readHullHeader(shapeId).w, 16u);
}

// Returns world-space outward unit plane (nx, ny, nz, d) where dot(n, p) <= d inside body
fn getFacePlaneWorld(b: Body, R: mat3x3<f32>, faceIdx: u32) -> vec4<f32> {
  let pos = b.pos_invMass.xyz;
  let halfExt = max(b.half_shape.xyz, vec3<f32>(1e-4));
  let shapeId = bitcast<u32>(b.half_shape.w);

  if (shapeId == 0u || shapeId > params.hullCount) {
    let ax = faceIdx >> 1u;
    let sgn = select(-1.0, 1.0, (faceIdx & 1u) != 0u);
    var nW = R[0] * sgn;
    var extent = halfExt.x;
    if (ax == 1u) { nW = R[1] * sgn; extent = halfExt.y; }
    else if (ax == 2u) { nW = R[2] * sgn; extent = halfExt.z; }
    return vec4<f32>(nW, dot(nW, pos) + extent);
  }

  let hdr = readHullHeader(shapeId);
  let plane = readHullPlane(hdr.z + faceIdx);
  // Handle non-uniform halfExtents: plane n_local . v <= d transforms to (n_local / s) . (v * s) <= d
  let nScaledRaw = plane.xyz / halfExt;
  let invLen = 1.0 / max(length(nScaledRaw), 1e-6);
  let nLocal = nScaledRaw * invLen;
  let dLocal = plane.w * invLen;
  let nW = normalize(R * nLocal);
  let dW = dot(nW, pos) + dLocal;
  return vec4<f32>(nW, dW);
}

fn supportPointWorld(b: Body, R: mat3x3<f32>, dirWorld: vec3<f32>) -> vec3<f32> {
  let pos = b.pos_invMass.xyz;
  let halfExt = b.half_shape.xyz;
  let shapeId = bitcast<u32>(b.half_shape.w);

  // Transform dir into body local space: R^T * dirWorld
  let dirLocal = vec3<f32>(dot(R[0], dirWorld), dot(R[1], dirWorld), dot(R[2], dirWorld));

  if (shapeId == 0u || shapeId > params.hullCount) {
    let localP = vec3<f32>(
      select(-halfExt.x, halfExt.x, dirLocal.x >= 0.0),
      select(-halfExt.y, halfExt.y, dirLocal.y >= 0.0),
      select(-halfExt.z, halfExt.z, dirLocal.z >= 0.0)
    );
    return pos + R * localP;
  }

  let hdr = readHullHeader(shapeId);
  let vertOff = hdr.x;
  let vertCount = min(hdr.y, 64u);
  let scaledDir = dirLocal * halfExt;

  var bestDot = -1e30;
  var bestLocal = vec3<f32>(0.0);
  for (var v = 0u; v < vertCount; v = v + 1u) {
    let lv = readHullVert(vertOff + v);
    let d = dot(lv, scaledDir);
    if (d > bestDot) {
      bestDot = d;
      bestLocal = lv * halfExt;
    }
  }
  return pos + R * bestLocal;
}

// Populates CCW world-space vertices of faceIdx on body b (up to 8 verts to keep in GPU registers)
struct Poly8 {
  verts: array<vec3<f32>, 8>,
  count: u32,
};

fn fillFacePolygonWorld(b: Body, R: mat3x3<f32>, faceIdx: u32, outPoly: ptr<function, Poly8>) {
  (*outPoly).count = 0u;
  let pos = b.pos_invMass.xyz;
  let h = b.half_shape.xyz;
  let shapeId = bitcast<u32>(b.half_shape.w);

  if (shapeId == 0u || shapeId > params.hullCount) {
    let ax = faceIdx >> 1u;
    let sgn = select(-1.0, 1.0, (faceIdx & 1u) != 0u);
    var uAxis = R[1];
    var vAxis = R[2];
    var nAxis = R[0] * sgn;
    var hu = h.y;
    var hv = h.z;
    var hn = h.x;
    if (ax == 1u) {
      uAxis = R[2]; vAxis = R[0]; nAxis = R[1] * sgn;
      hu = h.z; hv = h.x; hn = h.y;
    } else if (ax == 2u) {
      uAxis = R[0]; vAxis = R[1]; nAxis = R[2] * sgn;
      hu = h.x; hv = h.y; hn = h.z;
    }
    if (sgn < 0.0) {
      uAxis = -uAxis;
    }
    let center = pos + nAxis * hn;
    (*outPoly).verts[0] = center - uAxis * hu - vAxis * hv;
    (*outPoly).verts[1] = center + uAxis * hu - vAxis * hv;
    (*outPoly).verts[2] = center + uAxis * hu + vAxis * hv;
    (*outPoly).verts[3] = center - uAxis * hu + vAxis * hv;
    (*outPoly).count = 4u;
    return;
  }

  let hdr = readHullHeader(shapeId);
  let faceInfo = readHullFaceMeta(hdr.z + faceIdx);
  let idxOff = faceInfo.x;
  let idxCount = min(faceInfo.y, 8u);
  for (var k = 0u; k < idxCount; k = k + 1u) {
    let vLocalIdx = readHullFaceVertIdx(idxOff + k);
    let lv = readHullVert(hdr.x + vLocalIdx) * h;
    (*outPoly).verts[k] = pos + R * lv;
  }
  (*outPoly).count = idxCount;
}

// Clips polygon inPoly into outPoly keeping points with dot(p, planeN) <= planeD
fn clipPolyPlane(inPoly: ptr<function, Poly8>, outPoly: ptr<function, Poly8>, planeN: vec3<f32>, planeD: f32) {
  (*outPoly).count = 0u;
  let inCount = (*inPoly).count;
  if (inCount < 2u) {
    return;
  }

  var prevP = (*inPoly).verts[inCount - 1u];
  var prevD = dot(prevP, planeN) - planeD;

  for (var k = 0u; k < inCount; k = k + 1u) {
    let curP = (*inPoly).verts[k];
    let curD = dot(curP, planeN) - planeD;

    let prevIn = prevD <= 1e-5;
    let curIn = curD <= 1e-5;

    if (prevIn != curIn) {
      let denom = prevD - curD;
      let t = clamp(prevD / select(denom, 1e-6, abs(denom) < 1e-6), 0.0, 1.0);
      let c = (*outPoly).count;
      if (c < 8u) {
        (*outPoly).verts[c] = mix(prevP, curP, t);
        (*outPoly).count = c + 1u;
      }
    }
    if (curIn) {
      let c = (*outPoly).count;
      if (c < 8u) {
        (*outPoly).verts[c] = curP;
        (*outPoly).count = c + 1u;
      }
    }

    prevP = curP;
    prevD = curD;
  }
}

// Closest points on two line segments (p1, q1) and (p2, q2)
fn closestPointsSegments(p1: vec3<f32>, q1: vec3<f32>, p2: vec3<f32>, q2: vec3<f32>) -> mat2x3<f32> {
  let d1 = q1 - p1;
  let d2 = q2 - p2;
  let r = p1 - p2;
  let a = dot(d1, d1);
  let e = dot(d2, d2);
  let f = dot(d2, r);

  var s = 0.0;
  var t = 0.0;

  if (a <= 1e-8 && e <= 1e-8) {
    return mat2x3<f32>(p1, p2);
  }
  if (a <= 1e-8) {
    t = clamp(f / e, 0.0, 1.0);
  } else {
    let c = dot(d1, r);
    if (e <= 1e-8) {
      s = clamp(-c / a, 0.0, 1.0);
    } else {
      let b = dot(d1, d2);
      let denom = a * e - b * b;
      if (abs(denom) > 1e-8) {
        s = clamp((b * f - c * e) / denom, 0.0, 1.0);
      } else {
        s = 0.0;
      }
      t = (b * s + f) / e;
      if (t < 0.0) {
        t = 0.0;
        s = clamp(-c / a, 0.0, 1.0);
      } else if (t > 1.0) {
        t = 1.0;
        s = clamp((b - c) / a, 0.0, 1.0);
      }
    }
  }
  return mat2x3<f32>(p1 + d1 * s, p2 + d2 * t);
}

// Generates up to 4 clipped manifold contacts from a winning reference face
fn emitFaceManifold(
  idxA: u32,
  idxB: u32,
  bA: Body,
  bB: Body,
  RA: mat3x3<f32>,
  RB: mat3x3<f32>,
  refIsA: bool,
  refFaceIdx: u32,
  refPlane: vec4<f32>,
  mu: f32,
  rest: f32
) -> u32 {
  let refN = refPlane.xyz;
  let refD = refPlane.w;

  // Find most anti-parallel incident face on the other body
  let incCount = select(getFaceCount(bitcast<u32>(bA.half_shape.w)), getFaceCount(bitcast<u32>(bB.half_shape.w)), refIsA);
  var incFaceIdx = 0u;
  var minDot = 1e30;
  for (var f = 0u; f < incCount; f = f + 1u) {
    var incPlane: vec4<f32>;
    if (refIsA) {
      incPlane = getFacePlaneWorld(bB, RB, f);
    } else {
      incPlane = getFacePlaneWorld(bA, RA, f);
    }
    let d = dot(incPlane.xyz, refN);
    if (d < minDot) {
      minDot = d;
      incFaceIdx = f;
    }
  }

  var refPoly: Poly8;
  var polyA: Poly8;
  var polyB: Poly8;
  if (refIsA) {
    fillFacePolygonWorld(bA, RA, refFaceIdx, &refPoly);
    fillFacePolygonWorld(bB, RB, incFaceIdx, &polyA);
  } else {
    fillFacePolygonWorld(bB, RB, refFaceIdx, &refPoly);
    fillFacePolygonWorld(bA, RA, incFaceIdx, &polyA);
  }

  // Clip incident polygon against every outward side plane of the reference face using ping-pong buffers
  var useA = true;
  for (var e = 0u; e < refPoly.count; e = e + 1u) {
    let v0 = refPoly.verts[e];
    let v1 = refPoly.verts[(e + 1u) % refPoly.count];
    let edge = v1 - v0;
    let sideRaw = cross(edge, refN);
    let sideLen = length(sideRaw);
    if (sideLen > 1e-6) {
      let sideN = sideRaw / sideLen;
      let sideD = dot(sideN, v0);
      if (useA) {
        clipPolyPlane(&polyA, &polyB, sideN, sideD);
        useA = false;
        if (polyB.count == 0u) { break; }
      } else {
        clipPolyPlane(&polyB, &polyA, sideN, sideD);
        useA = true;
        if (polyA.count == 0u) { break; }
      }
    }
  }

  // Copy surviving clipped vertices into refPoly (reusing local array!) and filter by PAIR_SPECULATIVE_MARGIN
  let clipCount = select(polyB.count, polyA.count, useA);
  var candSep: array<f32, 8>;
  var candCount = 0u;

  for (var k = 0u; k < clipCount; k = k + 1u) {
    let p = select(polyB.verts[k], polyA.verts[k], useA);
    let sep = dot(p, refN) - refD;
    if (sep <= PAIR_SPECULATIVE_MARGIN) {
      refPoly.verts[candCount] = p;
      candSep[candCount] = sep;
      candCount = candCount + 1u;
    }
  }

  // Fallback if clipping degenerated: use deepest support point on incident body
  if (candCount == 0u) {
    var pSup: vec3<f32>;
    if (refIsA) {
      pSup = supportPointWorld(bB, RB, -refN);
    } else {
      pSup = supportPointWorld(bA, RA, -refN);
    }
    let sep = dot(pSup, refN) - refD;
    if (sep <= PAIR_SPECULATIVE_MARGIN) {
      refPoly.verts[0] = pSup;
      candSep[0] = sep;
      candCount = 1u;
    } else {
      return 0u;
    }
  }

  // Reduce candidate set to at most 4 well-spread points
  var selIdx = array<u32, 4>(0u, 0u, 0u, 0u);
  var selCount = 0u;

  if (candCount <= 4u) {
    for (var k = 0u; k < candCount; k = k + 1u) {
      selIdx[k] = k;
    }
    selCount = candCount;
  } else {
    var i0 = 0u;
    var bestSep = candSep[0];
    for (var k = 1u; k < candCount; k = k + 1u) {
      if (candSep[k] < bestSep) {
        bestSep = candSep[k];
        i0 = k;
      }
    }
    var i1 = i0;
    var maxDistSq = -1.0;
    for (var k = 0u; k < candCount; k = k + 1u) {
      let d = refPoly.verts[k] - refPoly.verts[i0];
      let dSq = dot(d, d);
      if (dSq > maxDistSq) {
        maxDistSq = dSq;
        i1 = k;
      }
    }
    var i2 = i1;
    var maxAreaSq = -1.0;
    let e01 = refPoly.verts[i1] - refPoly.verts[i0];
    for (var k = 0u; k < candCount; k = k + 1u) {
      let c = cross(e01, refPoly.verts[k] - refPoly.verts[i0]);
      let aSq = dot(c, c);
      if (aSq > maxAreaSq) {
        maxAreaSq = aSq;
        i2 = k;
      }
    }
    var i3 = i2;
    var maxSpread = -1.0;
    let triCenter = (refPoly.verts[i0] + refPoly.verts[i1] + refPoly.verts[i2]) * (1.0 / 3.0);
    for (var k = 0u; k < candCount; k = k + 1u) {
      if (k == i0 || k == i1 || k == i2) { continue; }
      let d = refPoly.verts[k] - triCenter;
      let dSq = dot(d, d);
      if (dSq > maxSpread) {
        maxSpread = dSq;
        i3 = k;
      }
    }
    selIdx[0] = i0;
    selIdx[1] = i1;
    selIdx[2] = i2;
    selIdx[3] = i3;
    selCount = 4u;
  }

  // Normal convention: points from B to A
  let contactNormal = select(refN, -refN, refIsA);
  var emitted = 0u;

  for (var s = 0u; s < selCount; s = s + 1u) {
    let idx = selIdx[s];
    let pInc = refPoly.verts[idx];
    let sep = candSep[idx];
    let pRef = pInc - refN * sep;
    let pA = select(pInc, pRef, refIsA);
    let pB = select(pRef, pInc, refIsA);
    emitContact(idxA, idxB, bA, bB, contactNormal, max(0.0, -sep), pA, pB, mu, rest, false);
    emitted = emitted + 1u;
  }

  return emitted;
}

// Full 3D SAT + manifold generation for OBB-OBB, OBB-Hull, and Hull-Hull
fn collidePair(idxA: u32, idxB: u32, bA: Body, bB: Body) -> bool {
  let RA = quatToMat3(bA.quat);
  let RB = quatToMat3(bB.quat);
  let shapeA = bitcast<u32>(bA.half_shape.w);
  let shapeB = bitcast<u32>(bB.half_shape.w);
  let facesA = getFaceCount(shapeA);
  let facesB = getFaceCount(shapeB);

  var bestSep = -1e30;
  var bestIsA = true;
  var bestFace = 0u;
  var bestPlane = vec4<f32>(0.0, 0.0, 1.0, 0.0);

  // 1. Test all face normals of A
  for (var f = 0u; f < facesA; f = f + 1u) {
    let planeA = getFacePlaneWorld(bA, RA, f);
    let pB = supportPointWorld(bB, RB, -planeA.xyz);
    let sep = dot(pB, planeA.xyz) - planeA.w;
    if (sep > PAIR_SPECULATIVE_MARGIN) {
      return false;
    }
    if (sep > bestSep) {
      bestSep = sep;
      bestIsA = true;
      bestFace = f;
      bestPlane = planeA;
    }
  }

  // 2. Test all face normals of B (small relative bias to prevent face flip jitter)
  for (var f = 0u; f < facesB; f = f + 1u) {
    let planeB = getFacePlaneWorld(bB, RB, f);
    let pA = supportPointWorld(bA, RA, -planeB.xyz);
    let sep = dot(pA, planeB.xyz) - planeB.w;
    if (sep > PAIR_SPECULATIVE_MARGIN) {
      return false;
    }
    if (sep > bestSep + 1e-4) {
      bestSep = sep;
      bestIsA = false;
      bestFace = f;
      bestPlane = planeB;
    }
  }

  let mu = sqrt(max(0.01, bA.invI_fric.w * bB.invI_fric.w));
  let rest = min(bA.prevPos_rest.w, bB.prevPos_rest.w);

  // 3. Edge-Edge SAT axes
  let isBothObb = (shapeA == 0u || shapeA > params.hullCount) && (shapeB == 0u || shapeB > params.hullCount);
  if (isBothObb) {
    let posA = bA.pos_invMass.xyz;
    let posB = bB.pos_invMass.xyz;
    let hA = bA.half_shape.xyz;
    let hB = bB.half_shape.xyz;
    let ab = posA - posB;

    var bestEdgeSep = -1e30;
    var bestEdgeN = vec3<f32>(0.0, 0.0, 1.0);
    var bestEA = 0u;
    var bestEB = 0u;
    var hasEdge = false;

    for (var ea = 0u; ea < 3u; ea = ea + 1u) {
      let axisA = RA[ea];
      for (var eb = 0u; eb < 3u; eb = eb + 1u) {
        let axisB = RB[eb];
        let rawN = cross(axisA, axisB);
        let lenSq = dot(rawN, rawN);
        if (lenSq < 1e-5) {
          continue;
        }
        var n = rawN * inverseSqrt(lenSq);
        // Orient n from B to A
        if (dot(ab, n) < 0.0) {
          n = -n;
        }
        let rA = abs(dot(RA[0], n)) * hA.x + abs(dot(RA[1], n)) * hA.y + abs(dot(RA[2], n)) * hA.z;
        let rB = abs(dot(RB[0], n)) * hB.x + abs(dot(RB[1], n)) * hB.y + abs(dot(RB[2], n)) * hB.z;
        let sep = dot(ab, n) - (rA + rB);
        if (sep > PAIR_SPECULATIVE_MARGIN) {
          return false;
        }
        if (sep > bestEdgeSep) {
          bestEdgeSep = sep;
          bestEdgeN = n;
          bestEA = ea;
          bestEB = eb;
          hasEdge = true;
        }
      }
    }

    // Prefer face axis unless edge axis is meaningfully shallower (reduces edge chatter)
    if (hasEdge && bestEdgeSep > bestSep + 0.008) {
      // Supporting edge on A minimizing dot(p, bestEdgeN)
      var cA = posA;
      for (var u = 0u; u < 3u; u = u + 1u) {
        if (u != bestEA) {
          let sgn = select(1.0, -1.0, dot(RA[u], bestEdgeN) > 0.0);
          cA = cA + RA[u] * (sgn * hA[u]);
        }
      }
      let dA = RA[bestEA] * hA[bestEA];

      // Supporting edge on B maximizing dot(p, bestEdgeN)
      var cB = posB;
      for (var v = 0u; v < 3u; v = v + 1u) {
        if (v != bestEB) {
          let sgn = select(-1.0, 1.0, dot(RB[v], bestEdgeN) > 0.0);
          cB = cB + RB[v] * (sgn * hB[v]);
        }
      }
      let dB = RB[bestEB] * hB[bestEB];

      let cp = closestPointsSegments(cA - dA, cA + dA, cB - dB, cB + dB);
      emitContact(idxA, idxB, bA, bB, bestEdgeN, max(0.0, -bestEdgeSep), cp[0], cp[1], mu, rest, false);
      atomicAdd(&contactAux[3u], 1u);
      return true;
    }
  }

  let emitted = emitFaceManifold(idxA, idxB, bA, bB, RA, RB, bestIsA, bestFace, bestPlane, mu, rest);
  if (emitted > 0u) {
    atomicAdd(&contactAux[3u], emitted);
    return true;
  }
  return false;
}

// ---------------------------------------------------------------------------
// Entry Point 2: Body-Body Narrowphase via Spatial Hash (1 thread per body)
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn narrowphase_pairs(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.bodyCount) {
    return;
  }

  let bI = bodies[i];
  if (isBodyParked(bI)) {
    return;
  }
  let staticI = isBodyStatic(bI);
  let kinI = isBodyKinematic(bI);
  let asleepOrStaticI = staticI || isBodySleeping(bI);

  let aabbI = bodyAabbs[i];
  let minPI = aabbI.minP.xyz;
  let maxPI = aabbI.maxP.xyz;

  let boundsI = computeCellBounds(minPI, maxPI, bI.pos_invMass.xyz, params.invCellSize);
  let minCI = vec3<i32>(boundsI[0]);
  let maxCI = vec3<i32>(boundsI[1]);

  let mask = params.hashTableSize - 1u;
  let baseOff = params.hashTableSize;

  for (var cz = minCI.z; cz <= maxCI.z; cz = cz + 1) {
    for (var cy = minCI.y; cy <= maxCI.y; cy = cy + 1) {
      for (var cx = minCI.x; cx <= maxCI.x; cx = cx + 1) {
        let h = hashCell(cx, cy, cz, mask);
        let cellCount = min(hashGrid[h], MAX_CELL_BODIES);
        let listBase = baseOff + h * MAX_CELL_BODIES;

        for (var k = 0u; k < cellCount; k = k + 1u) {
          let j = hashGrid[listBase + k];
          if (j <= i || j >= params.bodyCount) {
            continue;
          }

          let bJ = bodies[j];
          if (isBodyParked(bJ)) {
            continue;
          }
          let staticJ = isBodyStatic(bJ);
          let kinJ = isBodyKinematic(bJ);
          let asleepOrStaticJ = staticJ || isBodySleeping(bJ);
          let kinDynPair = (kinI && !staticJ) || (kinJ && !staticI);

          // Skip static-static, static-sleeping, and sleeping-sleeping pairs,
          // EXCEPT allow active Kinematic vs Dynamic (awake or sleeping) so resting rubble wakes & scatters
          if (asleepOrStaticI && asleepOrStaticJ && !kinDynPair) {
            continue;
          }

          let aabbJ = bodyAabbs[j];
          let minPJ = aabbJ.minP.xyz;
          let maxPJ = aabbJ.maxP.xyz;

          // Exact AABB overlap reject (also rejects spatial hash collisions)
          if (any(max(minPI, minPJ) > min(maxPI, maxPJ))) {
            continue;
          }

          // Fast bounding-sphere reject before matrix / SAT work
          let dCenter = bI.pos_invMass.xyz - bJ.pos_invMass.xyz;
          let sumR = aabbI.minP.w + aabbJ.minP.w + PAIR_SPECULATIVE_MARGIN;
          if (dot(dCenter, dCenter) > sumR * sumR) {
            continue;
          }

          // Canonical shared-cell deduplication so every overlapping pair (i, j) runs SAT exactly once
          let boundsJ = computeCellBounds(minPJ, maxPJ, bJ.pos_invMass.xyz, params.invCellSize);
          let canon = max(minCI, vec3<i32>(boundsJ[0]));
          if (cx != canon.x || cy != canon.y || cz != canon.z) {
            continue;
          }

          // Ensure dynamic body is bodyA when paired with static/kinematic/sleeping body
          // (so contact normal points from kinematic/static B -> dynamic A)
          var hit = false;
          if (!staticI && (!isBodySleeping(bI) || kinJ)) {
            hit = collidePair(i, j, bI, bJ);
          } else {
            hit = collidePair(j, i, bJ, bI);
          }

          // Propagate wake signal when an active kinematic proxy or actively moving/falling awake body impacts a dynamic body
          if (hit) {
            if (kinI && !staticJ) {
              let vKin = bI.vel_sleep.xyz;
              if (isBodySleeping(bJ) || dot(vKin, vKin) > 0.25) {
                atomicOr(&contactAux[AUX_HEADER_SIZE + params.maxBodies + j], 1u);
              }
            } else if (kinJ && !staticI) {
              let vKin = bJ.vel_sleep.xyz;
              if (isBodySleeping(bI) || dot(vKin, vKin) > 0.25) {
                atomicOr(&contactAux[AUX_HEADER_SIZE + params.maxBodies + i], 1u);
              }
            } else if (!asleepOrStaticI && !staticJ && isBodySleeping(bJ)) {
              let vI = bI.vel_sleep.xyz;
              let wI = bI.ang_flags.xyz;
              if (dot(vI, vI) > 0.64 || dot(wI, wI) > 2.25 || vI.z < -0.55) {
                atomicOr(&contactAux[AUX_HEADER_SIZE + params.maxBodies + j], 1u);
              }
            } else if (!asleepOrStaticJ && !staticI && isBodySleeping(bI)) {
              let vJ = bJ.vel_sleep.xyz;
              let wJ = bJ.ang_flags.xyz;
              if (dot(vJ, vJ) > 0.64 || dot(wJ, wJ) > 2.25 || vJ.z < -0.55) {
                atomicOr(&contactAux[AUX_HEADER_SIZE + params.maxBodies + i], 1u);
              }
            }
          }
        }
      }
    }
  }
}
