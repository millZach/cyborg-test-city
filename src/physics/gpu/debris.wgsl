// 65,536-Particle GPU Secondary Debris Pass (Milestone 3)
// 64 bytes (4 x vec4<f32>) per particle, zero-copy shared with Three.js StorageInstancedBufferAttribute.
// Entry points:
//   - step_debris: 1 thread per particle, integrates gravity/drag/rotation, cools slag/sparks,
//                  collides against up to 64 standing building ledge boxes + shared deformable heightfield,
//                  settles with zero jitter, and auto-wakes if a crater carves or obstacle collapses underneath.

const KIND_CONCRETE_CHIP: u32 = 0u;
const KIND_ASPHALT_GRAVEL: u32 = 1u;
const KIND_GLASS_SHARD: u32 = 2u;
const KIND_MOLTEN_SLAG: u32 = 3u;
const KIND_SPARK: u32 = 4u;

const FLAG_SETTLED: u32 = 1u;
const FLAG_ON_OBSTACLE: u32 = 2u;

const MAX_OBSTACLES: u32 = 64u;
const CRATER_WAKE_DROP: f32 = 0.08;
const TANGENTIAL_FRICTION: f32 = 0.72;

struct DebrisParams {
  maxDebris: u32,
  obstacleCount: u32,
  hfWidth: u32,
  hfHeight: u32,

  dt: f32,
  gravityZ: f32,
  hfExtent: f32,
  hfInvCellX: f32,

  hfInvCellY: f32,
  hfCellX: f32,
  hfCellY: f32,
  timeSec: f32,
};

struct DebrisParticle {
  pos_size: vec4<f32>,
  vel_life: vec4<f32>,
  rot_angSpeed: vec4<f32>,
  color_kindFlags: vec4<f32>,
};

struct ObstacleBox {
  minP: vec4<f32>,
  maxP: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: DebrisParams;
@group(0) @binding(1) var<storage, read_write> particles: array<DebrisParticle>;
@group(0) @binding(2) var<storage, read> heightfield: array<f32>;
@group(0) @binding(3) var<storage, read> obstacles: array<ObstacleBox>;

fn isBadFloat(x: f32) -> bool {
  return !(x == x) || (abs(x) > 1e12);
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

fn sampleHeightNormal(x: f32, y: f32) -> vec3<f32> {
  let x0 = max(-params.hfExtent, x - params.hfCellX);
  let x1 = min(params.hfExtent, x + params.hfCellX);
  let y0 = max(-params.hfExtent, y - params.hfCellY);
  let y1 = min(params.hfExtent, y + params.hfCellY);

  let dx = max(x1 - x0, 1e-4);
  let dy = max(y1 - y0, 1e-4);
  let dhdx = (sampleHeight(x1, y) - sampleHeight(x0, y)) / dx;
  let dhdy = (sampleHeight(x, y1) - sampleHeight(x, y0)) / dy;
  return normalize(vec3<f32>(-dhdx, -dhdy, 1.0));
}

fn kindRestitution(kind: u32) -> f32 {
  if (kind == KIND_GLASS_SHARD) {
    return 0.35;
  }
  if (kind == KIND_MOLTEN_SLAG) {
    return 0.45;
  }
  if (kind == KIND_SPARK) {
    return 0.65;
  }
  if (kind == KIND_ASPHALT_GRAVEL) {
    return 0.26;
  }
  return 0.28;
}

fn kindGravityScale(kind: u32) -> f32 {
  if (kind == KIND_GLASS_SHARD) {
    return 0.78;
  }
  if (kind == KIND_MOLTEN_SLAG) {
    return 0.92;
  }
  if (kind == KIND_SPARK) {
    return 0.44;
  }
  return 1.0;
}

fn kindAirDrag(kind: u32) -> f32 {
  if (kind == KIND_GLASS_SHARD) {
    return 0.75;
  }
  if (kind == KIND_MOLTEN_SLAG) {
    return 0.25;
  }
  if (kind == KIND_SPARK) {
    return 1.35;
  }
  return 0.12;
}

fn seedSpinAxis(seedU: u32) -> vec3<f32> {
  let s = f32(seedU) * 0.024639942; // 2*pi / 255
  let cz = cos(s * 1.73 + 0.4) * 0.85;
  let rad = sqrt(max(0.05, 1.0 - cz * cz));
  return normalize(vec3<f32>(rad * cos(s * 3.1), rad * sin(s * 3.1), cz));
}

fn glassRestRotation(normal: vec3<f32>, yaw: f32) -> vec3<f32> {
  let x = normal.x * cos(yaw) + normal.y * sin(yaw);
  let y = normal.y * cos(yaw) - normal.x * sin(yaw);
  return vec3<f32>(-asin(clamp(y, -1.0, 1.0)), atan2(x, normal.z), yaw);
}

fn packKindFlags(kind: u32, flags: u32, heat01: f32, seedU: u32) -> u32 {
  let hU = u32(round(clamp(heat01, 0.0, 1.0) * 255.0)) & 0xFFu;
  return (kind & 0xFu) | ((flags & 0xFu) << 4u) | (hU << 8u) | ((seedU & 0xFFu) << 16u);
}

fn isSupportedByObstacle(pos: vec3<f32>, radius: f32, obsCount: u32) -> bool {
  for (var oi = 0u; oi < obsCount; oi = oi + 1u) {
    let obsBox = obstacles[oi];
    let bMin = obsBox.minP.xyz;
    let bMax = obsBox.maxP.xyz;
    if (pos.x >= bMin.x - 0.06 && pos.x <= bMax.x + 0.06 &&
        pos.y >= bMin.y - 0.06 && pos.y <= bMax.y + 0.06) {
      let gap = (pos.z - radius) - bMax.z;
      if (gap >= -0.14 && gap <= 0.10) {
        return true;
      }
    }
  }
  return false;
}

@compute @workgroup_size(128)
fn step_debris(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= params.maxDebris) {
    return;
  }

  var p = particles[idx];
  let size = p.pos_size.w;
  var life = p.vel_life.w;

  if (size <= 0.0 || life <= 0.0) {
    return;
  }

  let dt = params.dt;
  let packed = bitcast<u32>(p.color_kindFlags.w);
  let kind = packed & 0xFu;
  var flags = (packed >> 4u) & 0xFu;
  var heat = f32((packed >> 8u) & 0xFFu) * (1.0 / 255.0);
  let seedU = (packed >> 16u) & 0xFFu;

  var settled = (flags & FLAG_SETTLED) != 0u;
  var onObstacle = (flags & FLAG_ON_OBSTACLE) != 0u;

  // Life decay & thermal cooling
  if (kind == KIND_SPARK) {
    life = life - dt;
    heat = max(0.0, heat - dt * 0.85);
  } else if (kind == KIND_MOLTEN_SLAG) {
    life = life - dt;
    heat = max(0.0, heat - dt * 0.24);
  } else if (kind == KIND_GLASS_SHARD) {
    life = life - dt;
  } else {
    // Concrete chips and asphalt gravel remain visible on the ground longer.
    let lifeRate = select(1.0, 0.22, settled);
    life = life - dt * lifeRate;
    heat = max(0.0, heat - dt * 0.5);
  }

  if (life <= 0.0) {
    p.pos_size.w = 0.0;
    p.vel_life = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    particles[idx] = p;
    return;
  }

  var pos = p.pos_size.xyz;
  var vel = p.vel_life.xyz;
  var rot = p.rot_angSpeed.xyz;
  var angSpeed = p.rot_angSpeed.w;

  if (isBadFloat(pos.x) || isBadFloat(pos.y) || isBadFloat(pos.z) ||
      isBadFloat(vel.x) || isBadFloat(vel.y) || isBadFloat(vel.z) ||
      pos.z < -250.0) {
    p.pos_size.w = 0.0;
    p.vel_life = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    particles[idx] = p;
    return;
  }

  let radius = max(size * 0.45, 0.015);
  let glassRadius = max(size * 0.04, 0.002);
  let restingRadius = select(radius, glassRadius, kind == KIND_GLASS_SHARD);
  let obsCount = min(params.obstacleCount, MAX_OBSTACLES);

  // Settled fast-path: zero jitter while supported, instant wake if crater carves or ledge vanishes
  if (settled) {
    var stillSupported = false;
    if (onObstacle) {
      stillSupported = isSupportedByObstacle(pos, restingRadius, obsCount);
    } else {
      let hfZ = sampleHeight(pos.x, pos.y);
      let dropGap = (pos.z - restingRadius) - hfZ;
      if (dropGap <= select(CRATER_WAKE_DROP, 0.015, kind == KIND_GLASS_SHARD)) {
        // Snap gently if ground rose slightly (mound) without waking
        if (kind == KIND_GLASS_SHARD || dropGap < -0.02) {
          pos.z = hfZ + restingRadius;
        }
        stillSupported = true;
      }
    }

    if (stillSupported) {
      let nextPacked = packKindFlags(kind, flags, heat, seedU);
      p.pos_size = vec4<f32>(pos, size);
      p.vel_life = vec4<f32>(0.0, 0.0, 0.0, life);
      p.rot_angSpeed = vec4<f32>(rot, 0.0);
      p.color_kindFlags.w = bitcast<f32>(nextPacked);
      particles[idx] = p;
      return;
    }

    // Crater or collapsed ledge wake!
    settled = false;
    onObstacle = false;
    flags = flags & (~(FLAG_SETTLED | FLAG_ON_OBSTACLE));
    vel = vec3<f32>(0.0, 0.0, -0.18);
    angSpeed = 2.5;
  }

  // Integrate gravity, aerodynamic drag, and tumble rotation
  let gScale = kindGravityScale(kind);
  let drag = kindAirDrag(kind);
  vel.z = vel.z + params.gravityZ * gScale * dt;
  vel = vel * max(0.0, 1.0 - drag * dt);

  // Subtle glass shard flutter while falling through the air so shards catch sunlight
  if (kind == KIND_GLASS_SHARD) {
    let spd = length(vel);
    if (spd > 1.2) {
      let phase = params.timeSec * 7.5 + f32(seedU) * 0.25;
      vel.x = vel.x + cos(phase) * 0.85 * dt;
      vel.y = vel.y + sin(phase * 1.17) * 0.85 * dt;
    }
  }

  pos = pos + vel * dt;
  let spinAxis = seedSpinAxis(seedU);
  rot = rot + spinAxis * (angSpeed * dt);

  let rest = kindRestitution(kind);

  // Standing building ledge / floor slab obstacle box collisions
  for (var oi = 0u; oi < obsCount; oi = oi + 1u) {
    let obsBox = obstacles[oi];
    let bMin = obsBox.minP.xyz;
    let bMax = obsBox.maxP.xyz;

    let closest = clamp(pos, bMin, bMax);
    let diff = pos - closest;
    let distSq = dot(diff, diff);

    if (distSq < radius * radius) {
      var n = vec3<f32>(0.0, 0.0, 1.0);
      var pen = 0.0;

      if (distSq > 1e-8) {
        let dist = sqrt(distSq);
        n = diff / dist;
        pen = radius - dist;
      } else {
        // Particle center is inside box: push out along nearest face (preferring top +Z)
        let dTop = abs(bMax.z - pos.z);
        let dBot = abs(pos.z - bMin.z);
        let dPx = abs(bMax.x - pos.x);
        let dNx = abs(pos.x - bMin.x);
        let dPy = abs(bMax.y - pos.y);
        let dNy = abs(pos.y - bMin.y);

        var bestD = dTop;
        n = vec3<f32>(0.0, 0.0, 1.0);
        if (dBot < bestD) { bestD = dBot; n = vec3<f32>(0.0, 0.0, -1.0); }
        if (dPx < bestD) { bestD = dPx; n = vec3<f32>(1.0, 0.0, 0.0); }
        if (dNx < bestD) { bestD = dNx; n = vec3<f32>(-1.0, 0.0, 0.0); }
        if (dPy < bestD) { bestD = dPy; n = vec3<f32>(0.0, 1.0, 0.0); }
        if (dNy < bestD) { bestD = dNy; n = vec3<f32>(0.0, -1.0, 0.0); }
        pen = bestD + radius;
      }

      pos = pos + n * pen;

      let vn = dot(vel, n);
      if (vn < 0.0) {
        let vTan = vel - n * vn;
        let tanSpeed = length(vTan);
        let fricDrop = TANGENTIAL_FRICTION * (-vn) * (1.0 + rest);
        let tanScale = select(0.0, max(0.0, 1.0 - fricDrop / max(tanSpeed, 1e-4)), tanSpeed > 1e-4);
        let bounceVn = select(0.0, -vn * rest, -vn > 0.35);
        vel = vTan * tanScale + n * bounceVn;
        angSpeed = angSpeed * 0.72;

        if (n.z > 0.70 && length(vel) < 0.36 && kind != KIND_SPARK) {
          settled = true;
          onObstacle = true;
          vel = vec3<f32>(0.0);
          angSpeed = 0.0;
          if (kind == KIND_GLASS_SHARD) {
            pos.z = bMax.z + glassRadius;
            rot = glassRestRotation(vec3<f32>(0.0, 0.0, 1.0), rot.z);
          }
          break;
        }
      }
    }
  }

  // Shared deformable heightfield collision
  if (!settled) {
    let hfZ = sampleHeight(pos.x, pos.y);
    let pen = (hfZ + radius) - pos.z;
    if (pen > 0.0) {
      let hfN = sampleHeightNormal(pos.x, pos.y);
      pos.z = hfZ + radius;

      let vn = dot(vel, hfN);
      if (vn < 0.0) {
        let vTan = vel - hfN * vn;
        let tanSpeed = length(vTan);
        let fricDrop = TANGENTIAL_FRICTION * (-vn) * (1.0 + rest);
        let tanScale = select(0.0, max(0.0, 1.0 - fricDrop / max(tanSpeed, 1e-4)), tanSpeed > 1e-4);
        let bounceVn = select(0.0, -vn * rest, -vn > 0.35);
        vel = vTan * tanScale + hfN * bounceVn;
        angSpeed = angSpeed * 0.65;

        if (hfN.z > 0.55 && length(vel) < 0.36 && kind != KIND_SPARK) {
          settled = true;
          onObstacle = false;
          vel = vec3<f32>(0.0);
          angSpeed = 0.0;
        }
      } else if (hfN.z > 0.55 && length(vel) < 0.25 && kind != KIND_SPARK) {
        settled = true;
        onObstacle = false;
        vel = vec3<f32>(0.0);
        angSpeed = 0.0;
      }
      if (settled && kind == KIND_GLASS_SHARD) {
        pos.z = hfZ + glassRadius;
        rot = glassRestRotation(hfN, rot.z);
      }
    }
  }

  if (settled) {
    flags = flags | FLAG_SETTLED;
    if (onObstacle) {
      flags = flags | FLAG_ON_OBSTACLE;
    } else {
      flags = flags & (~FLAG_ON_OBSTACLE);
    }
  } else {
    flags = flags & (~(FLAG_SETTLED | FLAG_ON_OBSTACLE));
  }

  let nextPacked = packKindFlags(kind, flags, heat, seedU);
  p.pos_size = vec4<f32>(pos, size);
  p.vel_life = vec4<f32>(vel, life);
  p.rot_angSpeed = vec4<f32>(rot, angSpeed);
  p.color_kindFlags.w = bitcast<f32>(nextPacked);
  particles[idx] = p;
}
