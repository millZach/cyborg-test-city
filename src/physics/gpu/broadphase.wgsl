// Spatial Hash Broadphase for WebGPU AVBD Rigid-Body Solver
// Entry points:
//   - clear_grid: zeroes hash bucket counters and global contact/aux counters
//   - insert_bodies: computes world AABB per body, resets per-body contact/wake aux, inserts into <= 8 hash cells

const FLAG_STATIC: u32 = 1u;
const FLAG_SLEEPING: u32 = 2u;
const FLAG_KINEMATIC: u32 = 16u;
const FLAG_PARKED: u32 = 2048u;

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

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> bodies: array<Body>;
@group(0) @binding(2) var<storage, read_write> bodyAabbs: array<BodyAabb>;
// Layout of hashGrid:
//   [0 .. hashTableSize - 1]                              : cellCounts (atomic<u32>)
//   [hashTableSize .. hashTableSize * (1 + MAX_CELL_BODIES) - 1] : cellBodies
@group(0) @binding(3) var<storage, read_write> hashGrid: array<atomic<u32>>;
// Layout of contactAux:
//   [0 .. 15]                                  : global counters (0=contactCount, 1=overflow, 2=hfContacts, 3=pairContacts)
//   [16 .. 16 + maxBodies - 1]                 : bodyContactCounts[i]
//   [16 + maxBodies .. 16 + 2 * maxBodies - 1] : bodyWakeSignals[i]
@group(0) @binding(4) var<storage, read_write> contactAux: array<atomic<u32>>;

fn quatToMat3(q: vec4<f32>) -> mat3x3<f32> {
  let x = q.x;
  let y = q.y;
  let z = q.z;
  let w = q.w;
  let x2 = x + x;
  let y2 = y + y;
  let z2 = z + z;
  let xx = x * x2;
  let xy = x * y2;
  let xz = x * z2;
  let yy = y * y2;
  let yz = y * z2;
  let zz = z * z2;
  let wx = w * x2;
  let wy = w * y2;
  let wz = w * z2;
  return mat3x3<f32>(
    vec3<f32>(1.0 - (yy + zz), xy + wz, xz - wy),
    vec3<f32>(xy - wz, 1.0 - (xx + zz), yz + wx),
    vec3<f32>(xz + wy, yz - wx, 1.0 - (xx + yy))
  );
}

// Addition-based prime hash guarantees all 8 cells of any 2x2x2 block map to distinct buckets.
fn hashCell(cx: i32, cy: i32, cz: i32, mask: u32) -> u32 {
  let ux = bitcast<u32>(cx);
  let uy = bitcast<u32>(cy);
  let uz = bitcast<u32>(cz);
  return ((ux * 73856093u) + (uy * 19349663u) + (uz * 83492791u)) & mask;
}

// Deterministic cell bounds clamped to at most 8 cells (max 2x2x2) per body.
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

@compute @workgroup_size(256)
fn clear_grid(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx < params.hashTableSize) {
    atomicStore(&hashGrid[idx], 0u);
  }
  if (idx < AUX_HEADER_SIZE) {
    atomicStore(&contactAux[idx], 0u);
  }
}

@compute @workgroup_size(64)
fn insert_bodies(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.bodyCount) {
    return;
  }

  // Reset per-body contact count and wake signal for this frame
  atomicStore(&contactAux[AUX_HEADER_SIZE + i], 0u);
  atomicStore(&contactAux[AUX_HEADER_SIZE + params.maxBodies + i], 0u);

  let b = bodies[i];
  let bFlags = bitcast<u32>(b.ang_flags.w);
  if ((bFlags & FLAG_PARKED) != 0u) {
    bodyAabbs[i] = BodyAabb(
      vec4<f32>(-40000.0, -40000.0, -5000.0, 0.0),
      vec4<f32>(-40000.0, -40000.0, -5000.0, 0.0)
    );
    return;
  }
  let pos = b.pos_invMass.xyz;
  let quat = b.quat;
  let shapeId = bitcast<u32>(b.half_shape.w);
  var halfExt = b.half_shape.xyz;
  if (shapeId > 0u) {
    // Hull unit templates have boundingRadius <= 1.05
    halfExt = halfExt * 1.05;
  }

  let R = quatToMat3(quat);
  let absR = mat3x3<f32>(abs(R[0]), abs(R[1]), abs(R[2]));
  let worldHalf = absR * halfExt + vec3<f32>(AABB_MARGIN);

  let aabbMin = pos - worldHalf;
  let aabbMax = pos + worldHalf;

  bodyAabbs[i] = BodyAabb(
    vec4<f32>(aabbMin, length(halfExt)),
    vec4<f32>(aabbMax, 0.0)
  );

  let bounds = computeCellBounds(aabbMin, aabbMax, pos, params.invCellSize);
  let minC = vec3<i32>(bounds[0]);
  let maxC = vec3<i32>(bounds[1]);
  let mask = params.hashTableSize - 1u;
  let baseOff = params.hashTableSize;

  for (var cz = minC.z; cz <= maxC.z; cz = cz + 1) {
    for (var cy = minC.y; cy <= maxC.y; cy = cy + 1) {
      for (var cx = minC.x; cx <= maxC.x; cx = cx + 1) {
        let h = hashCell(cx, cy, cz, mask);
        let slot = atomicAdd(&hashGrid[h], 1u);
        if (slot < MAX_CELL_BODIES) {
          atomicStore(&hashGrid[baseOff + h * MAX_CELL_BODIES + slot], i);
        } else {
          atomicAdd(&contactAux[1u], 1u);
        }
      }
    }
  }
}
