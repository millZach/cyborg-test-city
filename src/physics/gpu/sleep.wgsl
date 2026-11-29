// Support-Graph Sleep, Zero-Floating Auto-Wake, WakeBox, Blast Impulse & Stats Reduction
// Entry points:
//   - wake_box:      wakes all dynamic bodies overlapping an axis-aligned volume (e.g. crater column)
//   - apply_blast:   applies radial impulse + wake + tumble spin to dynamic bodies in blast radius
//   - update_sleep:  per-frame sleep timer accumulation, neighbor wake propagation, and zero-floating support audit
//   - clear_stats:   zeroes 64-byte stats reduction buffer
//   - compute_stats: counts active/sleeping/static/NaN bodies and copies active contact count

const FLAG_STATIC: u32 = 1u;
const FLAG_SLEEPING: u32 = 2u;
const FLAG_WAKE_PENDING: u32 = 4u;
const FLAG_KINEMATIC: u32 = 16u;
const FLAG_PARKED: u32 = 2048u;

const BOND_FLAG_ACTIVE: u32 = 1u;
const BOND_FLAG_BROKEN: u32 = 2u;
const BOND_FLAG_YIELDED: u32 = 8u;

const MAX_CELL_BODIES: u32 = 24u;
const AABB_MARGIN: f32 = 0.06;
const AUX_HEADER_SIZE: u32 = 16u;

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

// Reused for wake_box (a = minXYZ, wakeTimer; b = maxXYZ, 0)
// and apply_blast (a = centerXYZ, radius; b = strength, upwardBias, 0, 0)
struct ActionParams {
  a: vec4<f32>,
  b: vec4<f32>,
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
@group(0) @binding(1) var<uniform> action: ActionParams;
@group(0) @binding(2) var<storage, read_write> bodies: array<Body>;
@group(0) @binding(3) var<storage, read> bodyAabbs: array<BodyAabb>;
@group(0) @binding(4) var<storage, read> hashGrid: array<u32>;
@group(0) @binding(5) var<storage, read> hullData: array<u32>;
@group(0) @binding(6) var<storage, read> heightfield: array<f32>;
@group(0) @binding(7) var<storage, read_write> contactAux: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> statsBuf: array<atomic<u32>>;
@group(0) @binding(9) var<storage, read> bonds: array<Bond>;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn isBodyParked(b: Body) -> bool {
  let flags = bitcast<u32>(b.ang_flags.w);
  return (flags & FLAG_PARKED) != 0u;
}

fn isBodyStatic(b: Body) -> bool {
  let flags = bitcast<u32>(b.ang_flags.w);
  return ((flags & (FLAG_STATIC | FLAG_KINEMATIC)) != 0u) || (b.pos_invMass.w <= 0.0);
}

fn isBodySleeping(b: Body) -> bool {
  let flags = bitcast<u32>(b.ang_flags.w);
  return (flags & FLAG_SLEEPING) != 0u;
}

fn quatRotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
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

// Returns vec2(minGroundGap, lowestWorldZ) over the body's terrain contact points.
fn computeGroundClearance(b: Body) -> vec2<f32> {
  let pos = b.pos_invMass.xyz;
  let quat = b.quat;
  let h = b.half_shape.xyz;
  let shapeId = bitcast<u32>(b.half_shape.w);

  var minGap = 1e9;
  var lowestZ = 1e9;

  let tyre = hasTyreProfile(bitcast<u32>(b.ang_flags.w));
  let hull = shapeId > 0u && shapeId <= params.hullCount;
  var sampleCount = 8u;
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
      localP = tyreContactVertex(k, h);
    } else if (hull) {
      localP = readHullVert(vertOff + k) * h;
    } else {
      let sx = select(-1.0, 1.0, (k & 1u) != 0u);
      let sy = select(-1.0, 1.0, (k & 2u) != 0u);
      let sz = select(-1.0, 1.0, (k & 4u) != 0u);
      localP = vec3<f32>(sx * h.x, sy * h.y, sz * h.z);
    }
    let pW = pos + quatRotate(quat, localP);
    let hfZ = sampleHeight(pW.x, pW.y);
    minGap = min(minGap, pW.z - hfZ);
    lowestZ = min(lowestZ, pW.z);
  }

  return vec2<f32>(minGap, lowestZ);
}

fn isBadFloat(x: f32) -> bool {
  return !(x == x) || (abs(x) > 1e15);
}

fn hasNaNBody(b: Body) -> bool {
  return isBadFloat(b.pos_invMass.x) || isBadFloat(b.pos_invMass.y) || isBadFloat(b.pos_invMass.z) ||
         isBadFloat(b.quat.x) || isBadFloat(b.quat.y) || isBadFloat(b.quat.z) || isBadFloat(b.quat.w) ||
         isBadFloat(b.vel_sleep.x) || isBadFloat(b.vel_sleep.y) || isBadFloat(b.vel_sleep.z) ||
         isBadFloat(b.ang_flags.x) || isBadFloat(b.ang_flags.y) || isBadFloat(b.ang_flags.z);
}

// ---------------------------------------------------------------------------
// Entry Point 1: Wake Box (e.g. full vertical column over carved crater)
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn wake_box(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.bodyCount) {
    return;
  }

  var b = bodies[i];
  if (isBodyParked(b) || isBodyStatic(b)) {
    return;
  }

  let boxMin = action.a.xyz;
  let boxMax = action.b.xyz;
  let wakeTimer = action.a.w;

  let pos = b.pos_invMass.xyz;
  let r = length(b.half_shape.xyz) + 0.25;
  let bMin = pos - vec3<f32>(r);
  let bMax = pos + vec3<f32>(r);

  if (all(bMax >= boxMin) && all(bMin <= boxMax)) {
    var flags = bitcast<u32>(b.ang_flags.w);
    flags = flags & (~(FLAG_SLEEPING | FLAG_WAKE_PENDING));
    b.ang_flags.w = bitcast<f32>(flags);
    b.vel_sleep.w = min(b.vel_sleep.w, wakeTimer);
    bodies[i] = b;
  }
}

// ---------------------------------------------------------------------------
// Entry Point 2: Radial Blast Impulse
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn apply_blast(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.bodyCount) {
    return;
  }

  var b = bodies[i];
  if (isBodyParked(b) || isBodyStatic(b)) {
    return;
  }

  let center = action.a.xyz;
  let radius = max(action.a.w, 0.01);
  let strength = action.b.x;
  let upwardBias = action.b.y;

  let pos = b.pos_invMass.xyz;
  let delta = pos - center;
  let dist = length(delta);

  if (dist < radius) {
    let falloff = pow(clamp(1.0 - dist / radius, 0.0, 1.0), 1.35);
    var dir = delta + vec3<f32>(0.0, 0.0, upwardBias * radius * 0.25);
    let dirLen = length(dir);
    if (dirLen < 1e-4) {
      dir = vec3<f32>(0.0, 0.0, 1.0);
    } else {
      dir = dir / dirLen;
    }

    let dv = dir * (strength * falloff);
    let newVel = b.vel_sleep.xyz + dv;

    // Deterministic tumble spin scaled by body size and blast strength
    let h = f32((i * 2654435761u) & 1023u) * (1.0 / 1023.0) - 0.5;
    let spinAxis = normalize(cross(dir, vec3<f32>(h, 1.0 - abs(h), 0.35)) + vec3<f32>(1e-4, 0.0, 0.0));
    let charLen = max(length(b.half_shape.xyz), 0.25);
    let spinMag = min(18.0, (strength * falloff * 0.65) / charLen);
    let newAng = b.ang_flags.xyz + spinAxis * spinMag;

    var flags = bitcast<u32>(b.ang_flags.w);
    flags = flags & (~(FLAG_SLEEPING | FLAG_WAKE_PENDING));

    b.vel_sleep = vec4<f32>(newVel, min(b.vel_sleep.w, -0.75));
    b.ang_flags = vec4<f32>(newAng, bitcast<f32>(flags));
    bodies[i] = b;
  }
}

// ---------------------------------------------------------------------------
// Entry Point 3: Support-Graph Sleep & Zero-Floating Auto-Wake
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn update_sleep(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.bodyCount) {
    return;
  }

  var b = bodies[i];
  if (isBodyParked(b) || isBodyStatic(b)) {
    return;
  }

  var flags = bitcast<u32>(b.ang_flags.w);
  let sleeping = (flags & FLAG_SLEEPING) != 0u;
  let wakeSig = atomicLoad(&contactAux[AUX_HEADER_SIZE + params.maxBodies + i]);
  var sleepTimer = b.vel_sleep.w;

  // Immediate wake if flagged by narrowphase contact, bond wake/fracture, pending flag, or negative grace timer
  if (sleeping && (wakeSig != 0u || sleepTimer < 0.0 || (flags & FLAG_WAKE_PENDING) != 0u)) {
    flags = flags & (~(FLAG_SLEEPING | FLAG_WAKE_PENDING));
    b.ang_flags.w = bitcast<f32>(flags);
    b.vel_sleep.w = min(sleepTimer, -0.45);
    bodies[i] = b;
    return;
  }
  if (!sleeping && wakeSig != 0u) {
    sleepTimer = min(sleepTimer, -0.45);
  }

  let clearance = computeGroundClearance(b);
  let minGroundGap = clearance.x;
  let lowestZ = clearance.y;
  let onGround = (minGroundGap <= 0.08);

  // Check spatial hash around body (extended slightly downward) for:
  // 1. Any awake neighbor within wake proximity -> wake sleeping body
  // 2. Any supporting body directly underneath -> prevents floating sleep
  var hasBodySupport = false;
  var hasAwakeNeighbor = false;

  let aabbI = bodyAabbs[i];
  let trueMinI = aabbI.minP.xyz + vec3<f32>(AABB_MARGIN);
  let trueMaxI = aabbI.maxP.xyz - vec3<f32>(AABB_MARGIN);

  let queryMin = vec3<f32>(trueMinI.x - 0.08, trueMinI.y - 0.08, lowestZ - 0.18);
  let queryMax = vec3<f32>(trueMaxI.x + 0.08, trueMaxI.y + 0.08, trueMaxI.z + 0.08);
  let queryCenter = vec3<f32>(b.pos_invMass.x, b.pos_invMass.y, 0.5 * (lowestZ + b.pos_invMass.z));
  let bounds = computeCellBounds(queryMin, queryMax, queryCenter, params.invCellSize);
  let minC = vec3<i32>(bounds[0]);
  let maxC = vec3<i32>(bounds[1]);

  let mask = params.hashTableSize - 1u;
  let baseOff = params.hashTableSize;

  // Only scan hash cells when sleeping (support & wake audit) or awake & slow enough to sleep
  let linSpeed = length(b.vel_sleep.xyz);
  let angSpeed = length(b.ang_flags.xyz);
  let slowEnough = (linSpeed < params.sleepLinThresh) && (angSpeed < params.sleepAngThresh);

  if (sleeping || (slowEnough && sleepTimer >= 0.0 && !onGround)) {
    for (var cz = minC.z; cz <= maxC.z; cz = cz + 1) {
      for (var cy = minC.y; cy <= maxC.y; cy = cy + 1) {
        for (var cx = minC.x; cx <= maxC.x; cx = cx + 1) {
          let h = hashCell(cx, cy, cz, mask);
          let cellCount = min(hashGrid[h], MAX_CELL_BODIES);
          let listBase = baseOff + h * MAX_CELL_BODIES;

          for (var k = 0u; k < cellCount; k = k + 1u) {
            let j = hashGrid[listBase + k];
            if (j == i || j >= params.bodyCount) {
              continue;
            }
            let bJ = bodies[j];
            if (isBodyParked(bJ)) {
              continue;
            }
            let aabbJ = bodyAabbs[j];
            let trueMinJ = aabbJ.minP.xyz + vec3<f32>(AABB_MARGIN);
            let trueMaxJ = aabbJ.maxP.xyz - vec3<f32>(AABB_MARGIN);

            let staticJ = isBodyStatic(bJ);
            let sleepingJ = isBodySleeping(bJ);
            let speedJ = length(bJ.vel_sleep.xyz);

            // Check wake propagation ONLY from genuinely moving or falling nearby awake bodies
            if (sleeping && !staticJ && !sleepingJ) {
              let pad = vec3<f32>(0.08);
              if (all(trueMaxI + pad >= trueMinJ) && all(trueMinI - pad <= trueMaxJ)) {
                let angSpeedJ = length(bJ.ang_flags.xyz);
                if (speedJ > 0.80 || angSpeedJ > 1.50 || bJ.vel_sleep.z < -0.55) {
                  hasAwakeNeighbor = true;
                }
              }
            }

            // Check direct vertical support:
            //   - Bonded structural/prop scenes (bondCount > 0): strict grounded DAG (static or sleeping support only)
            //   - Unbonded loose rubble heaps (bondCount == 0): allow resting-awake support for fast deep-pile sleep cascade
            let allowRestingAwake = (params.bondCount == 0u) && (speedJ < 0.65 && bJ.vel_sleep.z > -0.35);
            if (!onGround && (staticJ || sleepingJ || allowRestingAwake)) {
              let horizOverlap = (trueMaxJ.x >= trueMinI.x - 0.08) && (trueMinJ.x <= trueMaxI.x + 0.08) &&
                                 (trueMaxJ.y >= trueMinI.y - 0.08) && (trueMinJ.y <= trueMaxI.y + 0.08);
              let belowAndTouching = (bJ.pos_invMass.z < b.pos_invMass.z - 0.01) &&
                                     (trueMaxJ.z >= lowestZ - 0.18) &&
                                     (trueMinJ.z <= trueMaxI.z);
              if (horizOverlap && belowAndTouching) {
                hasBodySupport = true;
              }
            }
          }
        }
      }
    }
  }

  let supported = onGround || hasBodySupport;

  if (sleeping) {
    // ZERO-FLOATING GUARANTEE: force-wake any sleeping body that lost ground & body support, or has awake neighbor
    if (hasAwakeNeighbor || !supported) {
      flags = flags & (~(FLAG_SLEEPING | FLAG_WAKE_PENDING));
      b.ang_flags.w = bitcast<f32>(flags);
      b.vel_sleep.w = -0.5;
      if (!supported) {
        b.vel_sleep.z = min(b.vel_sleep.z, -0.02);
      }
      bodies[i] = b;
    } else {
      // Compaction reads elapsed sleep time from this lane.
      bodies[i].vel_sleep.w = sleepTimer + params.dt;
    }
    return;
  }

  // Currently AWAKE dynamic body
  if (sleepTimer < 0.0) {
    sleepTimer = min(0.0, sleepTimer + params.dt);
  } else if (slowEnough && supported) {
    sleepTimer = sleepTimer + params.dt;
    if (sleepTimer >= params.sleepTime) {
      flags = (flags | FLAG_SLEEPING) & (~FLAG_WAKE_PENDING);
      b.vel_sleep = vec4<f32>(0.0);
      b.ang_flags = vec4<f32>(0.0, 0.0, 0.0, bitcast<f32>(flags));
      b.prevPos_rest = vec4<f32>(b.pos_invMass.xyz, b.prevPos_rest.w);
      b.prevQuat = b.quat;
      bodies[i] = b;
      return;
    }
  } else if (supported && linSpeed < params.sleepLinThresh * 2.5 && angSpeed < params.sleepAngThresh * 2.5) {
    // Gentle decay so a 1-frame contact adjustment blip does not wipe accumulated sleep progress
    sleepTimer = max(0.0, sleepTimer - params.dt * 0.35);
  } else {
    sleepTimer = 0.0;
  }

  b.vel_sleep.w = sleepTimer;
  bodies[i] = b;
}

// ---------------------------------------------------------------------------
// Entry Point 3b: Wake Propagation Across Live Structural Bonds
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn propagate_bond_wake(@builtin(global_invocation_id) gid: vec3<u32>) {
  let bIdx = gid.x;
  if (bIdx >= params.bondCount) {
    return;
  }

  let bond = bonds[bIdx];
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
  let staticA = isBodyStatic(bA);
  let staticB = isBodyStatic(bB);
  let sleepA = isBodySleeping(bA);
  let sleepB = isBodySleeping(bB);

  if (!staticA && !sleepA && !staticB && sleepB) {
    let linA = length(bA.vel_sleep.xyz);
    let angA = length(bA.ang_flags.xyz);
    if (linA > 0.75 || angA > 1.40 || bA.vel_sleep.z < -0.50) {
      atomicStore(&contactAux[AUX_HEADER_SIZE + params.maxBodies + idxB], 1u);
    }
  } else if (!staticB && !sleepB && !staticA && sleepA) {
    let linB = length(bB.vel_sleep.xyz);
    let angB = length(bB.ang_flags.xyz);
    if (linB > 0.75 || angB > 1.40 || bB.vel_sleep.z < -0.50) {
      atomicStore(&contactAux[AUX_HEADER_SIZE + params.maxBodies + idxA], 1u);
    }
  }
}

// ---------------------------------------------------------------------------
// Entry Point 4 & 5: 128-byte Stats Reduction (dispatched only on readStats)
// Layout of statsBuf (u32):
//   [0] activeCount, [1] sleepingCount, [2] staticCount, [3] nanCount, [4] contactCount
//   [5] activeBondCount, [6] brokenBondCount, [7] yieldedBondCount
// ---------------------------------------------------------------------------

@compute @workgroup_size(32)
fn clear_stats(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x < 32u) {
    atomicStore(&statsBuf[gid.x], 0u);
  }
}

@compute @workgroup_size(64)
fn compute_stats(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i == 0u) {
    let cc = min(atomicLoad(&contactAux[0u]), params.maxContacts);
    atomicStore(&statsBuf[4u], cc);
  }

  if (i < params.bodyCount) {
    let b = bodies[i];
    if (!isBodyParked(b)) {
      if (hasNaNBody(b)) {
        atomicAdd(&statsBuf[3u], 1u);
      }
      if (isBodyStatic(b)) {
        atomicAdd(&statsBuf[2u], 1u);
      } else if (isBodySleeping(b)) {
        atomicAdd(&statsBuf[1u], 1u);
      } else {
        atomicAdd(&statsBuf[0u], 1u);
      }
    }
  }

  if (i < params.bondCount) {
    let bFlags = bonds[i].info.z;
    if ((bFlags & BOND_FLAG_BROKEN) != 0u) {
      atomicAdd(&statsBuf[6u], 1u);
    } else if ((bFlags & BOND_FLAG_ACTIVE) != 0u) {
      atomicAdd(&statsBuf[5u], 1u);
    }
    if ((bFlags & BOND_FLAG_YIELDED) != 0u) {
      atomicAdd(&statsBuf[7u], 1u);
    }
  }
}
