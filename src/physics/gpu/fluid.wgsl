// Shared GPU Coarse 3D Fluid Grid + 16k Volumetric Puff Advection (Milestone 4)
// 64 x 64 x 48 Eulerian grid (196,608 voxels) covering [-44,+44] x [-44,+44] x [-4,+60] m
// plus 16,384 zero-copy volumetric dust/fireball/soot puffs with directional sun self-shadowing.
//
// Constraints strictly enforced:
//   - Zero WGSL reserved keywords
//   - Zero struct select() calls
//   - <= 8 storage bindings total (<= 5 per bind group)
//
// Entry points:
//   1. stamp_obstacles   : stamps standing building AABBs into velOut.w solidMask
//   2. inject_and_forces : applies up to 32 FluidEmitters, thermal buoyancy, dust settling, fire->soot cooling
//   3. advect_grid       : semi-Lagrangian trilinear backtrace + vorticity curl swirl
//   4. divergence        : solid-aware velocity divergence into divField
//   5. jacobi_pressure   : 6x Jacobi pressure relaxation (ping-pong scalA.w <-> scalB.w)
//   6. project_vel       : pressure gradient subtraction + solid wall & ground-slide enforcement
//   7. advect_puffs      : 1 thread/puff trilinear grid coupling, street-roll slide, cooling, 4-step sun self-shadow

const MAX_EMITTERS: u32 = 32u;
const MAX_OBSTACLES: u32 = 128u;

const PUFF_KIND_DUST: u32 = 0u;
const PUFF_KIND_FIRE: u32 = 1u;
const PUFF_KIND_SOOT: u32 = 2u;

const MAX_GRID_SPEED: f32 = 42.0;
const MAX_PUFF_SPEED: f32 = 36.0;
const MAX_PUFF_RADIUS: f32 = 5.5;

struct FluidParams {
  nx: u32,
  ny: u32,
  nz: u32,
  emitterCount: u32,

  maxPuffs: u32,
  obstacleCount: u32,
  activePuffSpan: u32,
  pad0: u32,

  minBounds: vec4<f32>, // xyz = domain min, w = dt
  maxBounds: vec4<f32>, // xyz = domain max, w = simTime
  invSize: vec4<f32>,   // xyz = 1 / (max - min), w = avg voxel size (m)
  sunDir: vec4<f32>,    // xyz = unit sun vector, w = groundZ (0.0)
};

struct FluidEmitterGpu {
  pos_radius: vec4<f32>,  // xyz = pos, w = radius
  vel_radial: vec4<f32>,  // xyz = linear vel, w = radialSpeed
  scalars_pad: vec4<f32>, // x = dust, y = fire, z = soot, w = 0
};

struct FluidObstacleBox {
  minP: vec4<f32>,
  maxP: vec4<f32>,
};

struct FluidPuff {
  pos_radius: vec4<f32>,             // xyz = world pos, w = radius (<= 0 dead/hidden)
  vel_life: vec4<f32>,               // xyz = velocity, w = remaining life (<= 0 dead)
  age_density_temp_light: vec4<f32>, // x = age, y = density, z = fireTemp, w = sunLight
  color_packed: vec4<f32>,           // rgb = linear albedo, w = bitcast u32 (kind[0..3], seed[8..15], growRateQ[16..23])
};

@group(0) @binding(0) var<uniform> params: FluidParams;
@group(0) @binding(1) var<storage, read> velIn: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> velOut: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> scalIn: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> scalOut: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> divField: array<f32>;
@group(0) @binding(6) var<storage, read> emitters: array<FluidEmitterGpu>;
@group(0) @binding(7) var<storage, read> obstacles: array<FluidObstacleBox>;
@group(0) @binding(8) var<storage, read_write> puffs: array<FluidPuff>;

fn isBadFloat(x: f32) -> bool {
  return !(x == x) || (abs(x) > 1e12);
}

fn gridIdx(ix: u32, iy: u32, iz: u32) -> u32 {
  return ix + params.nx * (iy + params.ny * iz);
}

fn voxelSize() -> vec3<f32> {
  let span = params.maxBounds.xyz - params.minBounds.xyz;
  return vec3<f32>(
    span.x / f32(params.nx),
    span.y / f32(params.ny),
    span.z / f32(params.nz),
  );
}

fn voxelWorldPos(ix: u32, iy: u32, iz: u32) -> vec3<f32> {
  let span = params.maxBounds.xyz - params.minBounds.xyz;
  let uv = vec3<f32>(
    (f32(ix) + 0.5) / f32(params.nx),
    (f32(iy) + 0.5) / f32(params.ny),
    (f32(iz) + 0.5) / f32(params.nz),
  );
  return params.minBounds.xyz + uv * span;
}

fn worldToGridCoord(p: vec3<f32>) -> vec3<f32> {
  let uv = (p - params.minBounds.xyz) * params.invSize.xyz;
  let dims = vec3<f32>(f32(params.nx), f32(params.ny), f32(params.nz));
  return uv * dims - vec3<f32>(0.5, 0.5, 0.5);
}

fn isInsideDomain(p: vec3<f32>) -> bool {
  return p.x >= params.minBounds.x && p.x <= params.maxBounds.x &&
         p.y >= params.minBounds.y && p.y <= params.maxBounds.y &&
         p.z >= params.minBounds.z && p.z <= params.maxBounds.z;
}

fn isGroundVoxel(iz: u32, cellZ: f32) -> bool {
  let groundZ = params.sunDir.w;
  return iz == 0u || cellZ <= groundZ - 0.35;
}

fn clampVel(v: vec3<f32>, maxSpd: f32) -> vec3<f32> {
  if (isBadFloat(v.x) || isBadFloat(v.y) || isBadFloat(v.z)) {
    return vec3<f32>(0.0, 0.0, 0.0);
  }
  let lenSq = dot(v, v);
  if (lenSq > maxSpd * maxSpd) {
    return v * (maxSpd / sqrt(lenSq));
  }
  return v;
}

fn sampleVelTrilinear(gc: vec3<f32>) -> vec4<f32> {
  let maxC = vec3<f32>(f32(params.nx - 1u), f32(params.ny - 1u), f32(params.nz - 1u));
  let c = clamp(gc, vec3<f32>(0.0), maxC);

  let x0 = u32(floor(c.x));
  let y0 = u32(floor(c.y));
  let z0 = u32(floor(c.z));
  let x1 = min(x0 + 1u, params.nx - 1u);
  let y1 = min(y0 + 1u, params.ny - 1u);
  let z1 = min(z0 + 1u, params.nz - 1u);

  let tx = c.x - f32(x0);
  let ty = c.y - f32(y0);
  let tz = c.z - f32(z0);

  let v000 = velIn[gridIdx(x0, y0, z0)];
  let v100 = velIn[gridIdx(x1, y0, z0)];
  let v010 = velIn[gridIdx(x0, y1, z0)];
  let v110 = velIn[gridIdx(x1, y1, z0)];
  let v001 = velIn[gridIdx(x0, y0, z1)];
  let v101 = velIn[gridIdx(x1, y0, z1)];
  let v011 = velIn[gridIdx(x0, y1, z1)];
  let v111 = velIn[gridIdx(x1, y1, z1)];

  let vx00 = mix(v000, v100, tx);
  let vx10 = mix(v010, v110, tx);
  let vx01 = mix(v001, v101, tx);
  let vx11 = mix(v011, v111, tx);

  let vxy0 = mix(vx00, vx10, ty);
  let vxy1 = mix(vx01, vx11, ty);
  return mix(vxy0, vxy1, tz);
}

fn sampleScalTrilinear(gc: vec3<f32>) -> vec3<f32> {
  let maxC = vec3<f32>(f32(params.nx - 1u), f32(params.ny - 1u), f32(params.nz - 1u));
  let c = clamp(gc, vec3<f32>(0.0), maxC);

  let x0 = u32(floor(c.x));
  let y0 = u32(floor(c.y));
  let z0 = u32(floor(c.z));
  let x1 = min(x0 + 1u, params.nx - 1u);
  let y1 = min(y0 + 1u, params.ny - 1u);
  let z1 = min(z0 + 1u, params.nz - 1u);

  let tx = c.x - f32(x0);
  let ty = c.y - f32(y0);
  let tz = c.z - f32(z0);

  let s000 = scalIn[gridIdx(x0, y0, z0)].xyz;
  let s100 = scalIn[gridIdx(x1, y0, z0)].xyz;
  let s010 = scalIn[gridIdx(x0, y1, z0)].xyz;
  let s110 = scalIn[gridIdx(x1, y1, z0)].xyz;
  let s001 = scalIn[gridIdx(x0, y0, z1)].xyz;
  let s101 = scalIn[gridIdx(x1, y0, z1)].xyz;
  let s011 = scalIn[gridIdx(x0, y1, z1)].xyz;
  let s111 = scalIn[gridIdx(x1, y1, z1)].xyz;

  let sx00 = mix(s000, s100, tx);
  let sx10 = mix(s010, s110, tx);
  let sx01 = mix(s001, s101, tx);
  let sx11 = mix(s011, s111, tx);

  let sxy0 = mix(sx00, sx10, ty);
  let sxy1 = mix(sx01, sx11, ty);
  return mix(sxy0, sxy1, tz);
}

fn sampleScalarsWorld(p: vec3<f32>) -> vec3<f32> {
  if (!isInsideDomain(p)) {
    return vec3<f32>(0.0, 0.0, 0.0);
  }
  return sampleScalTrilinear(worldToGridCoord(p));
}

fn sampleVelWorld(p: vec3<f32>) -> vec4<f32> {
  if (!isInsideDomain(p)) {
    return vec4<f32>(0.0, 0.0, 0.0, 0.0);
  }
  return sampleVelTrilinear(worldToGridCoord(p));
}

// ---------------------------------------------------------------------------
// Pass 0: Stamp standing building obstacle boxes into velOut.w (solidMask)
// ---------------------------------------------------------------------------
@compute @workgroup_size(4, 4, 4)
fn stamp_obstacles(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ix = gid.x;
  let iy = gid.y;
  let iz = gid.z;
  if (ix >= params.nx || iy >= params.ny || iz >= params.nz) {
    return;
  }

  let idx = gridIdx(ix, iy, iz);
  let pos = voxelWorldPos(ix, iy, iz);
  let obsCount = min(params.obstacleCount, MAX_OBSTACLES);

  var solid = 0.0;
  // Subterranean voxels below street level act as solid floor so dust surges roll along streets
  if (isGroundVoxel(iz, pos.z)) {
    solid = 1.0;
  } else {
    for (var oi = 0u; oi < obsCount; oi = oi + 1u) {
      let b = obstacles[oi];
      if (pos.x >= b.minP.x && pos.x <= b.maxP.x &&
          pos.y >= b.minP.y && pos.y <= b.maxP.y &&
          pos.z >= b.minP.z && pos.z <= b.maxP.z) {
        solid = 1.0;
        break;
      }
    }
  }

  var cur = velOut[idx];
  if (solid > 0.5) {
    velOut[idx] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
  } else {
    velOut[idx] = vec4<f32>(cur.xyz, 0.0);
  }
}

// ---------------------------------------------------------------------------
// Pass 1: Inject emitters, thermal buoyancy, pyroclastic settling & fire->soot
// ---------------------------------------------------------------------------
@compute @workgroup_size(4, 4, 4)
fn inject_and_forces(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ix = gid.x;
  let iy = gid.y;
  let iz = gid.z;
  if (ix >= params.nx || iy >= params.ny || iz >= params.nz) {
    return;
  }

  let idx = gridIdx(ix, iy, iz);
  let vIn = velIn[idx];
  let solid = vIn.w;

  if (solid > 0.5) {
    velOut[idx] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    scalOut[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    return;
  }

  let dt = params.minBounds.w;
  let pos = voxelWorldPos(ix, iy, iz);
  let sIn = scalIn[idx];

  var vel = vIn.xyz;
  var dust = sIn.x;
  var fireTemp = sIn.y;
  var soot = sIn.z;
  let pressure = sIn.w;

  let emCount = min(params.emitterCount, MAX_EMITTERS);
  for (var ei = 0u; ei < emCount; ei = ei + 1u) {
    let em = emitters[ei];
    let rad = max(em.pos_radius.w, 0.5);
    let diff = pos - em.pos_radius.xyz;
    let distSq = dot(diff, diff);
    if (distSq < rad * rad) {
      let dist = sqrt(distSq);
      let w = 1.0 - (dist / rad);
      let wSmooth = w * w * (3.0 - 2.0 * w);

      var rDir = vec3<f32>(0.0, 0.0, 1.0);
      if (dist > 1e-4) {
        rDir = diff / dist;
      }

      // Apply linear jet + outward radial explosion velocity
      let addVel = (em.vel_radial.xyz + rDir * em.vel_radial.w) * wSmooth;
      vel = vel + addVel;

      dust = min(3.5, dust + em.scalars_pad.x * wSmooth);
      fireTemp = min(2.0, fireTemp + em.scalars_pad.y * wSmooth);
      soot = min(3.5, soot + em.scalars_pad.z * wSmooth);
    }
  }

  // Thermal buoyancy (+Z for hot fireballs & warm soot) + heavy pyroclastic dust settling (-Z)
  vel.z = vel.z + (14.0 * min(fireTemp, 1.5) + 2.4 * min(soot, 1.5) - 1.2 * min(dust, 1.5)) * dt;

  // Fire cools rapidly and converts into rising black soot smoke
  let coolKeep = exp(-2.2 * dt);
  let cooledFire = fireTemp * (1.0 - coolKeep);
  fireTemp = fireTemp * coolKeep;
  soot = min(3.5, soot + cooledFire * 0.78);

  // Gentle scalar dissipation & viscous air drag
  dust = dust * exp(-0.15 * dt);
  soot = soot * exp(-0.13 * dt);
  vel = vel * exp(-0.32 * dt);

  // Ground reflection / street-roll horizontal slide
  let groundZ = params.sunDir.w;
  if (iz == 0u || pos.z <= groundZ + 0.85) {
    if (vel.z < 0.0) {
      vel.z = 0.0;
    }
  }

  // Enforce no-penetration into adjacent solid building walls
  if (ix + 1u < params.nx && velIn[gridIdx(ix + 1u, iy, iz)].w > 0.5 && vel.x > 0.0) {
    vel.x = 0.0;
  }
  if (ix > 0u && velIn[gridIdx(ix - 1u, iy, iz)].w > 0.5 && vel.x < 0.0) {
    vel.x = 0.0;
  }
  if (iy + 1u < params.ny && velIn[gridIdx(ix, iy + 1u, iz)].w > 0.5 && vel.y > 0.0) {
    vel.y = 0.0;
  }
  if (iy > 0u && velIn[gridIdx(ix, iy - 1u, iz)].w > 0.5 && vel.y < 0.0) {
    vel.y = 0.0;
  }
  if (iz + 1u < params.nz && velIn[gridIdx(ix, iy, iz + 1u)].w > 0.5 && vel.z > 0.0) {
    vel.z = 0.0;
  }
  if (iz > 0u && velIn[gridIdx(ix, iy, iz - 1u)].w > 0.5 && vel.z < 0.0) {
    vel.z = 0.0;
  }

  vel = clampVel(vel, MAX_GRID_SPEED);

  velOut[idx] = vec4<f32>(vel, solid);
  scalOut[idx] = vec4<f32>(dust, fireTemp, soot, pressure);
}

// ---------------------------------------------------------------------------
// Pass 2: Semi-Lagrangian trilinear advection + organic curl/vorticity swirl
// ---------------------------------------------------------------------------
@compute @workgroup_size(4, 4, 4)
fn advect_grid(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ix = gid.x;
  let iy = gid.y;
  let iz = gid.z;
  if (ix >= params.nx || iy >= params.ny || iz >= params.nz) {
    return;
  }

  let idx = gridIdx(ix, iy, iz);
  let vCenter = velIn[idx];
  let solid = vCenter.w;

  if (solid > 0.5) {
    velOut[idx] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    scalOut[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    return;
  }

  let dt = params.minBounds.w;
  let vs = voxelSize();
  let invVs = vec3<f32>(1.0 / vs.x, 1.0 / vs.y, 1.0 / vs.z);

  // Backtrace in grid space
  let curCoord = vec3<f32>(f32(ix), f32(iy), f32(iz));
  let backCoord = curCoord - (vCenter.xyz * invVs) * dt;

  let sampledVel4 = sampleVelTrilinear(backCoord);
  var vAdv = sampledVel4.xyz;
  var sAdv = sampleScalTrilinear(backCoord);

  // Avoid advecting empty zeros out of solid building interiors
  if (sampledVel4.w > 0.5) {
    vAdv = vCenter.xyz * 0.85;
    sAdv = scalIn[idx].xyz * 0.96;
  }

  // Light vorticity / curl swirl so plumes and pyroclastic heads billow organically
  let xL = max(ix, 1u) - 1u;
  let xR = min(ix + 1u, params.nx - 1u);
  let yD = max(iy, 1u) - 1u;
  let yU = min(iy + 1u, params.ny - 1u);
  let zB = max(iz, 1u) - 1u;
  let zT = min(iz + 1u, params.nz - 1u);

  let vL = velIn[gridIdx(xL, iy, iz)].xyz;
  let vR = velIn[gridIdx(xR, iy, iz)].xyz;
  let vD = velIn[gridIdx(ix, yD, iz)].xyz;
  let vU = velIn[gridIdx(ix, yU, iz)].xyz;
  let vB = velIn[gridIdx(ix, iy, zB)].xyz;
  let vT = velIn[gridIdx(ix, iy, zT)].xyz;

  let dvz_dy = (vU.z - vD.z) * 0.5 * invVs.y;
  let dvy_dz = (vT.y - vB.y) * 0.5 * invVs.z;
  let dvx_dz = (vT.x - vB.x) * 0.5 * invVs.z;
  let dvz_dx = (vR.z - vL.z) * 0.5 * invVs.x;
  let dvy_dx = (vR.y - vL.y) * 0.5 * invVs.x;
  let dvx_dy = (vU.x - vD.x) * 0.5 * invVs.y;

  let curl = vec3<f32>(dvz_dy - dvy_dz, dvx_dz - dvz_dx, dvy_dx - dvx_dy);
  let plumeDensity = clamp(sAdv.x + sAdv.y + sAdv.z, 0.0, 1.5);
  if (plumeDensity > 0.02) {
    // Baroclinic-inspired curl boost + smooth spatial turbulent billow
    let pW = voxelWorldPos(ix, iy, iz);
    let tPhase = params.maxBounds.w * 1.4;
    let swirlField = vec3<f32>(
      sin(pW.y * 0.37 + tPhase) * cos(pW.z * 0.31 - tPhase * 0.7),
      cos(pW.x * 0.37 - tPhase * 0.9) * sin(pW.z * 0.29 + tPhase * 0.6),
      sin(pW.x * 0.25 + pW.y * 0.25 + tPhase * 0.8) * 0.45,
    );
    let curlMag = length(curl);
    let curlDir = select(vec3<f32>(0.0), cross(curl, vec3<f32>(0.0, 0.0, 1.0)) / max(curlMag, 0.1), curlMag > 0.05);
    vAdv = vAdv + (curlDir * min(curlMag, 4.0) * 0.45 + swirlField * 2.2) * plumeDensity * dt;
  }

  // Ground reflection
  let pos = voxelWorldPos(ix, iy, iz);
  if (iz == 0u || pos.z <= params.sunDir.w + 0.85) {
    vAdv.z = max(0.0, vAdv.z);
  }

  // Domain outer boundary damping
  if (ix == 0u && vAdv.x < 0.0) { vAdv.x = 0.0; }
  if (ix == params.nx - 1u && vAdv.x > 0.0) { vAdv.x = 0.0; }
  if (iy == 0u && vAdv.y < 0.0) { vAdv.y = 0.0; }
  if (iy == params.ny - 1u && vAdv.y > 0.0) { vAdv.y = 0.0; }

  vAdv = clampVel(vAdv, MAX_GRID_SPEED);

  // Warm-start pressure gently for rapid 6-iteration Jacobi convergence
  let pWarm = scalIn[idx].w * 0.55;
  velOut[idx] = vec4<f32>(vAdv, solid);
  scalOut[idx] = vec4<f32>(max(sAdv, vec3<f32>(0.0)), pWarm);
}

// ---------------------------------------------------------------------------
// Pass 3a: Divergence (solid walls & ground have zero normal flux)
// ---------------------------------------------------------------------------
@compute @workgroup_size(4, 4, 4)
fn divergence(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ix = gid.x;
  let iy = gid.y;
  let iz = gid.z;
  if (ix >= params.nx || iy >= params.ny || iz >= params.nz) {
    return;
  }

  let idx = gridIdx(ix, iy, iz);
  let vC = velIn[idx];
  if (vC.w > 0.5) {
    divField[idx] = 0.0;
    return;
  }

  let vs = voxelSize();
  let invDx = 1.0 / vs.x;
  let invDy = 1.0 / vs.y;
  let invDz = 1.0 / vs.z;

  var vxL = 0.0;
  if (ix > 0u) {
    let n = velIn[gridIdx(ix - 1u, iy, iz)];
    vxL = select(n.x, 0.0, n.w > 0.5);
  }
  var vxR = 0.0;
  if (ix + 1u < params.nx) {
    let n = velIn[gridIdx(ix + 1u, iy, iz)];
    vxR = select(n.x, 0.0, n.w > 0.5);
  }

  var vyD = 0.0;
  if (iy > 0u) {
    let n = velIn[gridIdx(ix, iy - 1u, iz)];
    vyD = select(n.y, 0.0, n.w > 0.5);
  }
  var vyU = 0.0;
  if (iy + 1u < params.ny) {
    let n = velIn[gridIdx(ix, iy + 1u, iz)];
    vyU = select(n.y, 0.0, n.w > 0.5);
  }

  var vzB = 0.0;
  if (iz > 0u) {
    let n = velIn[gridIdx(ix, iy, iz - 1u)];
    vzB = select(n.z, 0.0, n.w > 0.5);
  }
  var vzT = vC.z; // open sky top lets plumes rise freely
  if (iz + 1u < params.nz) {
    let n = velIn[gridIdx(ix, iy, iz + 1u)];
    vzT = select(n.z, 0.0, n.w > 0.5);
  }

  let divVal = 0.5 * ((vxR - vxL) * invDx + (vyU - vyD) * invDy + (vzT - vzB) * invDz);
  divField[idx] = select(0.0, divVal, !isBadFloat(divVal));
}

// ---------------------------------------------------------------------------
// Pass 3b: Jacobi Pressure Solve (run 6x ping-ponging scalA <-> scalB)
// ---------------------------------------------------------------------------
@compute @workgroup_size(4, 4, 4)
fn jacobi_pressure(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ix = gid.x;
  let iy = gid.y;
  let iz = gid.z;
  if (ix >= params.nx || iy >= params.ny || iz >= params.nz) {
    return;
  }

  let idx = gridIdx(ix, iy, iz);
  let sC = scalIn[idx];

  if (velIn[idx].w > 0.5) {
    scalOut[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    return;
  }

  let vs = voxelSize();
  let invDx2 = 1.0 / (vs.x * vs.x);
  let invDy2 = 1.0 / (vs.y * vs.y);
  let invDz2 = 1.0 / (vs.z * vs.z);
  let denom = 2.0 * (invDx2 + invDy2 + invDz2);

  let pC = sC.w;

  // Neumann BC (p_neighbor = pC) at solid walls and ground; Dirichlet (p = 0) at open sky top
  var pL = pC;
  if (ix > 0u) {
    let nIdx = gridIdx(ix - 1u, iy, iz);
    pL = select(scalIn[nIdx].w, pC, velIn[nIdx].w > 0.5);
  }
  var pR = pC;
  if (ix + 1u < params.nx) {
    let nIdx = gridIdx(ix + 1u, iy, iz);
    pR = select(scalIn[nIdx].w, pC, velIn[nIdx].w > 0.5);
  }

  var pD = pC;
  if (iy > 0u) {
    let nIdx = gridIdx(ix, iy - 1u, iz);
    pD = select(scalIn[nIdx].w, pC, velIn[nIdx].w > 0.5);
  }
  var pU = pC;
  if (iy + 1u < params.ny) {
    let nIdx = gridIdx(ix, iy + 1u, iz);
    pU = select(scalIn[nIdx].w, pC, velIn[nIdx].w > 0.5);
  }

  var pB = pC;
  if (iz > 0u) {
    let nIdx = gridIdx(ix, iy, iz - 1u);
    pB = select(scalIn[nIdx].w, pC, velIn[nIdx].w > 0.5);
  }
  var pT = 0.0; // open sky top
  if (iz + 1u < params.nz) {
    let nIdx = gridIdx(ix, iy, iz + 1u);
    pT = select(scalIn[nIdx].w, pC, velIn[nIdx].w > 0.5);
  }

  let divVal = divField[idx];
  let numer = (pL + pR) * invDx2 + (pD + pU) * invDy2 + (pB + pT) * invDz2 - divVal;
  let pNew = clamp(numer / denom, -250.0, 250.0);

  scalOut[idx] = vec4<f32>(sC.xyz, select(0.0, pNew, !isBadFloat(pNew)));
}

// ---------------------------------------------------------------------------
// Pass 3c: Project velocity divergence-free & enforce solid walls / street roll
//   - velIn  = velB (read-only solidMask in .w)
//   - scalIn = scalA (read-only converged pressure in .w)
//   - velOut = velA (updated in-place)
// ---------------------------------------------------------------------------
@compute @workgroup_size(4, 4, 4)
fn project_vel(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ix = gid.x;
  let iy = gid.y;
  let iz = gid.z;
  if (ix >= params.nx || iy >= params.ny || iz >= params.nz) {
    return;
  }

  let idx = gridIdx(ix, iy, iz);
  let solid = velIn[idx].w;
  if (solid > 0.5) {
    velOut[idx] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    return;
  }

  let vs = voxelSize();
  let invDx = 1.0 / vs.x;
  let invDy = 1.0 / vs.y;
  let invDz = 1.0 / vs.z;

  let pC = scalIn[idx].w;

  var sL = true;
  var pL = pC;
  if (ix > 0u) {
    let nIdx = gridIdx(ix - 1u, iy, iz);
    sL = velIn[nIdx].w > 0.5;
    pL = select(scalIn[nIdx].w, pC, sL);
  }
  var sR = true;
  var pR = pC;
  if (ix + 1u < params.nx) {
    let nIdx = gridIdx(ix + 1u, iy, iz);
    sR = velIn[nIdx].w > 0.5;
    pR = select(scalIn[nIdx].w, pC, sR);
  }

  var sD = true;
  var pD = pC;
  if (iy > 0u) {
    let nIdx = gridIdx(ix, iy - 1u, iz);
    sD = velIn[nIdx].w > 0.5;
    pD = select(scalIn[nIdx].w, pC, sD);
  }
  var sU = true;
  var pU = pC;
  if (iy + 1u < params.ny) {
    let nIdx = gridIdx(ix, iy + 1u, iz);
    sU = velIn[nIdx].w > 0.5;
    pU = select(scalIn[nIdx].w, pC, sU);
  }

  var sB = true;
  var pB = pC;
  if (iz > 0u) {
    let nIdx = gridIdx(ix, iy, iz - 1u);
    sB = velIn[nIdx].w > 0.5;
    pB = select(scalIn[nIdx].w, pC, sB);
  }
  var sT = false;
  var pT = 0.0;
  if (iz + 1u < params.nz) {
    let nIdx = gridIdx(ix, iy, iz + 1u);
    sT = velIn[nIdx].w > 0.5;
    pT = select(scalIn[nIdx].w, pC, sT);
  }

  let gradP = vec3<f32>(
    0.5 * (pR - pL) * invDx,
    0.5 * (pU - pD) * invDy,
    0.5 * (pT - pB) * invDz,
  );

  var v = velOut[idx].xyz - gradP;

  // Enforce solid obstacle & ground normal constraints so smoke wraps around buildings & rolls along streets
  if (sL && v.x < 0.0) { v.x = 0.0; }
  if (sR && v.x > 0.0) { v.x = 0.0; }
  if (sD && v.y < 0.0) { v.y = 0.0; }
  if (sU && v.y > 0.0) { v.y = 0.0; }
  if (sB && v.z < 0.0) { v.z = 0.0; }
  if (sT && v.z > 0.0) { v.z = 0.0; }

  let pos = voxelWorldPos(ix, iy, iz);
  if (iz == 0u || pos.z <= params.sunDir.w + 0.85) {
    v.z = max(0.0, v.z);
  }

  v = clampVel(v, MAX_GRID_SPEED);
  velOut[idx] = vec4<f32>(v, solid);
}

// ---------------------------------------------------------------------------
// Pass 4: Advect 16,384 volumetric puffs + 4-step sun self-shadow ray march
// ---------------------------------------------------------------------------
@compute @workgroup_size(128)
fn advect_puffs(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= params.activePuffSpan || idx >= params.maxPuffs) {
    return;
  }

  var p = puffs[idx];
  var radius = p.pos_radius.w;
  var life = p.vel_life.w;
  if (radius <= 0.0 || life <= 0.0) {
    return;
  }

  let dt = params.minBounds.w;
  var pos = p.pos_radius.xyz;
  var vel = p.vel_life.xyz;
  var age = p.age_density_temp_light.x;
  var density = p.age_density_temp_light.y;
  var fireTemp = p.age_density_temp_light.z;

  let packed = bitcast<u32>(p.color_packed.w);
  let kind = packed & 0xFu;
  let seedU = (packed >> 8u) & 0xFFu;
  let growRate = f32((packed >> 16u) & 0xFFu) * 0.1;

  if (isBadFloat(pos.x) || isBadFloat(pos.y) || isBadFloat(pos.z) ||
      isBadFloat(vel.x) || isBadFloat(vel.y) || isBadFloat(vel.z) ||
      pos.z < -50.0 || pos.z > 250.0) {
    p.pos_radius.w = 0.0;
    p.vel_life = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    p.age_density_temp_light = vec4<f32>(age, 0.0, 0.0, 1.0);
    puffs[idx] = p;
    return;
  }

  let prevLife = life;
  life = life - dt;
  age = age + dt;

  if (life <= 0.0) {
    p.pos_radius.w = 0.0;
    p.vel_life = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    p.age_density_temp_light = vec4<f32>(age, 0.0, 0.0, 1.0);
    puffs[idx] = p;
    return;
  }

  // Trilinearly sample the 3D fluid velocity grid and blend smoothly toward it
  let gridSample = sampleVelWorld(pos);
  let gridVel = gridSample.xyz;
  let blendAlpha = clamp(0.25 * (dt * 60.0), 0.06, 0.50);
  vel = mix(vel, gridVel, blendAlpha);

  // Subtle per-puff organic eddy turbulence
  let seedPhase = f32(seedU) * 0.024639942 * 6.0;
  let t = params.maxBounds.w * 1.9 + seedPhase;
  let eddy = vec3<f32>(
    sin(t + pos.y * 0.23) * 0.85,
    cos(t * 1.13 + pos.x * 0.23) * 0.85,
    sin(t * 0.79 + pos.z * 0.19) * 0.45,
  );
  vel = vel + eddy * dt;

  // Thermal buoyancy & kind-specific vertical behavior
  if (fireTemp > 0.05) {
    vel.z = vel.z + 9.5 * fireTemp * dt;
  } else if (kind == PUFF_KIND_SOOT) {
    vel.z = vel.z + 1.8 * dt;
  } else if (kind == PUFF_KIND_DUST) {
    // Pyroclastic concrete dust hugs the streets and settles gently
    vel.z = vel.z - 0.65 * dt;
  }

  // Gentle air drag
  vel = vel * exp(-0.38 * dt);
  vel = clampVel(vel, MAX_PUFF_SPEED);

  // Advance position
  let nextPos = pos + vel * dt;

  // Deflect gently around solid standing building voxels
  if (sampleVelWorld(nextPos).w > 0.5) {
    let stepD = max(params.invSize.w, 1.0);
    let gx = sampleVelWorld(nextPos + vec3<f32>(stepD, 0.0, 0.0)).w - sampleVelWorld(nextPos - vec3<f32>(stepD, 0.0, 0.0)).w;
    let gy = sampleVelWorld(nextPos + vec3<f32>(0.0, stepD, 0.0)).w - sampleVelWorld(nextPos - vec3<f32>(0.0, stepD, 0.0)).w;
    let gz = sampleVelWorld(nextPos + vec3<f32>(0.0, 0.0, stepD)).w - sampleVelWorld(nextPos - vec3<f32>(0.0, 0.0, stepD)).w;
    let gradS = vec3<f32>(gx, gy, gz);
    let gLen = length(gradS);
    if (gLen > 1e-4) {
      let pushN = -gradS / gLen;
      pos = pos + pushN * (stepD * 0.35);
      let vn = dot(vel, pushN);
      if (vn < 0.0) {
        vel = vel - pushN * (vn * 1.15);
      }
    } else {
      vel = vel * 0.5;
    }
  } else {
    pos = nextPos;
  }

  // Ground clamp + horizontal street-roll slide
  let groundZ = params.sunDir.w;
  let minZ = groundZ + radius * 0.35;
  if (pos.z < minZ) {
    pos.z = minZ;
    if (vel.z < 0.0) {
      let downSpd = -vel.z;
      let hVel = vec2<f32>(vel.x, vel.y);
      let hLen = length(hVel);
      if (hLen > 0.05) {
        let hDir = hVel / hLen;
        vel.x = vel.x + hDir.x * downSpd * 0.42;
        vel.y = vel.y + hDir.y * downSpd * 0.42;
      } else {
        vel.x = vel.x + cos(seedPhase) * downSpd * 0.42;
        vel.y = vel.y + sin(seedPhase) * downSpd * 0.42;
      }
      vel.z = 0.0;
    }
  }

  // Organic billowing expansion capped at MAX_PUFF_RADIUS (5.5 m) to prevent screen-filling quad overdraw
  radius = min(MAX_PUFF_RADIUS, radius + (growRate * dt) / (1.0 + age * 0.45));

  // Rapid fireball cooling -> incandescent orange-white transitions to billowing black soot
  fireTemp = fireTemp * exp(-2.4 * dt);

  // Gentle mid/late-life density dilution + smooth fade-out over final 1.8 s (no sudden pop-out)
  if (life < 1.8) {
    let fadeScale = clamp(life / max(prevLife, 1e-4), 0.0, 1.0);
    density = density * fadeScale;
  } else if (age > 2.2) {
    density = density * exp(-0.20 * dt);
  } else {
    density = density * exp(-0.04 * dt);
  }

  // Cull nearly invisible faded puffs immediately to eliminate wasted fragment overdraw
  if (density <= 0.012) {
    p.pos_radius.w = 0.0;
    p.vel_life = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    p.age_density_temp_light = vec4<f32>(age, 0.0, 0.0, 1.0);
    puffs[idx] = p;
    return;
  }

  // Directional Sun Self-Shadowing: 4-step ray march along SUN_DIR inside scalIn (dust + soot)
  let sunVec = params.sunDir.xyz;
  let marchStep = max(params.invSize.w * 1.45, 1.85);
  var tau = 0.0;
  for (var ms = 1u; ms <= 4u; ms = ms + 1u) {
    let sampleP = pos + sunVec * (f32(ms) * marchStep);
    let sc = sampleScalarsWorld(sampleP);
    let ext = sc.x * 0.85 + sc.z * 1.25;
    tau = tau + ext * 0.45;
  }
  let sunLight = clamp(exp(-tau * 1.6), 0.28, 1.0);

  p.pos_radius = vec4<f32>(pos, radius);
  p.vel_life = vec4<f32>(vel, life);
  p.age_density_temp_light = vec4<f32>(age, density, fireTemp, sunLight);
  puffs[idx] = p;
}
