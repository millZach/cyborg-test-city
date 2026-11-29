// Shared deformable heightfield for 3D craters, buckled asphalt rims, and rubble mounds.
// Coordinate system: Z-up, world coverage [-extent, +extent] on X and Y,
// row-major grid layout `heights[iy * width + ix]`, with `ix = 0 -> -extent`, `iy = 0 -> -extent`.

import {
  BodyFlag,
  DebrisKind,
  SHAPE_OBB,
  type ConvexHullTemplate,
  type CraterResult,
  type EjectedSlab,
  type HeightfieldConfig,
  type MicroDebrisSpawn,
  type Quat,
  type Vec3,
} from './types.ts';

export const DEFAULT_HEIGHTFIELD: HeightfieldConfig = {
  width: 256,
  height: 256,
  extent: 64,
};

const BOX_GROUND_PROBES: readonly Vec3[] = [
  [-1, -1, -1], [1, -1, -1], [-1, 1, -1], [1, 1, -1],
  [-1, -1, 1], [1, -1, 1], [-1, 1, 1], [1, 1, 1],
  [-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1],
];

function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hash2D(ix: number, iy: number, seed: number): number {
  let h = Math.imul(ix, 374761393) ^ Math.imul(iy, 668265263) ^ Math.imul(seed, 1442695041);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h = h ^ (h >>> 16);
  return (h >>> 0) / 4294967295;
}

/** Smooth 2D value noise in [-1, 1] for deterministic broken-earth crater roughness. */
function valueNoise2D(x: number, y: number, seed: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);

  const n00 = hash2D(ix, iy, seed);
  const n10 = hash2D(ix + 1, iy, seed);
  const n01 = hash2D(ix, iy + 1, seed);
  const n11 = hash2D(ix + 1, iy + 1, seed);

  const a = n00 + (n10 - n00) * ux;
  const b = n01 + (n11 - n01) * ux;
  return (a + (b - a) * uy) * 2 - 1;
}

function fbmNoise2D(x: number, y: number, seed: number): number {
  const n1 = valueNoise2D(x, y, seed);
  const n2 = valueNoise2D(x * 2.13 + 17.3, y * 2.13 - 9.1, seed ^ 0x9e3779b9);
  return n1 * 0.65 + n2 * 0.35;
}

function smoothstep01(t: number): number {
  const c = Math.max(0, Math.min(1, t));
  return c * c * (3 - 2 * c);
}

function clampToExtent(value: number, extent: number): number {
  return Math.max(-extent, Math.min(extent, value));
}

// The rendered desert skirts are flat, and CPU/GPU samplers clamp to these same edge vertices.
function edgeFalloff(ix: number, iy: number, width: number, height: number): number {
  return smoothstep01(Math.min(ix, iy, width - 1 - ix, height - 1 - iy) / 2);
}

/** Build a unit quaternion from axis (need not be unit) and angle (radians). */
function quatFromAxisAngle(ax: number, ay: number, az: number, angle: number): Quat {
  const len = Math.hypot(ax, ay, az);
  if (len < 1e-9) return [0, 0, 0, 1];
  const half = angle * 0.5;
  const s = Math.sin(half) / len;
  return [ax * s, ay * s, az * s, Math.cos(half)];
}

function quatMul(a: Quat, b: Quat): Quat {
  const qx = a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1];
  const qy = a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0];
  const qz = a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3];
  const qw = a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2];
  const inv = 1 / Math.hypot(qx, qy, qz, qw);
  return [qx * inv, qy * inv, qz * inv, qw * inv];
}

/** Clear the ground at the same rotated shape probes used by the heightfield narrowphase. */
function slabSpawnHeight(
  heightfield: DeformableHeightfield,
  pos: Vec3,
  quat: Quat,
  halfExtents: Vec3,
  probes: readonly Vec3[],
): number {
  const [x, y, launchZ] = pos;
  const [qx, qy, qz, qw] = quat;
  const [hx, hy, hz] = halfExtents;
  let z = launchZ;
  for (const [px, py, pz] of probes) {
    const vx = px * hx;
    const vy = py * hy;
    const vz = pz * hz;
    const tx = 2 * (qy * vz - qz * vy);
    const ty = 2 * (qz * vx - qx * vz);
    const tz = 2 * (qx * vy - qy * vx);
    const dx = vx + qw * tx + qy * tz - qz * ty;
    const dy = vy + qw * ty + qz * tx - qx * tz;
    const dz = vz + qw * tz + qx * ty - qy * tx;
    z = Math.max(z, heightfield.sampleHeight(x + dx, y + dy) - dz + 0.02);
  }
  return z;
}

export class DeformableHeightfield {
  readonly config: HeightfieldConfig;
  readonly cellSizeX: number;
  readonly cellSizeY: number;
  readonly heights: Float32Array;
  version = 0;

  constructor(config: HeightfieldConfig = DEFAULT_HEIGHTFIELD) {
    if (config.width < 2 || config.height < 2) {
      throw new Error(
        `Heightfield dimensions must be >= 2, got ${config.width}x${config.height}`,
      );
    }
    if (!(config.extent > 0)) {
      throw new Error(`Heightfield extent must be positive, got ${config.extent}`);
    }
    this.config = {
      width: config.width,
      height: config.height,
      extent: config.extent,
    };
    this.cellSizeX = (2 * this.config.extent) / (this.config.width - 1);
    this.cellSizeY = (2 * this.config.extent) / (this.config.height - 1);
    this.heights = new Float32Array(this.config.width * this.config.height);
  }

  /** Reset all heights to flat z = 0 and bump version. */
  reset(): void {
    this.heights.fill(0);
    this.version++;
  }

  /**
   * Bilinear height lookup matching WGSL heightfield sampling.
   * Coordinates outside `[-extent, +extent]` clamp smoothly to the border.
   */
  sampleHeight(x: number, y: number): number {
    const { width, height, extent } = this.config;
    const gx = Math.max(0, Math.min(width - 1, (x + extent) / this.cellSizeX));
    const gy = Math.max(0, Math.min(height - 1, (y + extent) / this.cellSizeY));

    const ix0 = Math.min(Math.floor(gx), width - 2);
    const iy0 = Math.min(Math.floor(gy), height - 2);
    const ix1 = ix0 + 1;
    const iy1 = iy0 + 1;

    const fx = gx - ix0;
    const fy = gy - iy0;

    const row0 = iy0 * width;
    const row1 = iy1 * width;
    const h00 = this.heights[row0 + ix0];
    const h10 = this.heights[row0 + ix1];
    const h01 = this.heights[row1 + ix0];
    const h11 = this.heights[row1 + ix1];

    const h0 = h00 + (h10 - h00) * fx;
    const h1 = h01 + (h11 - h01) * fx;
    return h0 + (h1 - h0) * fy;
  }

  /** Central-difference unit surface normal pointing in +Z. */
  sampleNormal(x: number, y: number): Vec3 {
    const { extent } = this.config;
    const x0 = Math.max(-extent, x - this.cellSizeX);
    const x1 = Math.min(extent, x + this.cellSizeX);
    const y0 = Math.max(-extent, y - this.cellSizeY);
    const y1 = Math.min(extent, y + this.cellSizeY);

    const dhdx =
      x1 > x0 ? (this.sampleHeight(x1, y) - this.sampleHeight(x0, y)) / (x1 - x0) : 0;
    const dhdy =
      y1 > y0 ? (this.sampleHeight(x, y1) - this.sampleHeight(x, y0)) / (y1 - y0) : 0;

    const invLen = 1 / Math.hypot(dhdx, dhdy, 1);
    return [(-dhdx * invLen) || 0, (-dhdy * invLen) || 0, invLen];
  }

  /**
   * Carve an irregular bowl and broken rim, with ejected slabs ready for the rigid-body solver.
   * All terrain changes are inside `1.45 * radius` of the impact.
   */
  carveCrater(
    cx: number,
    cy: number,
    radius: number,
    depth: number,
    opts?: {
      rimHeight?: number;
      slabCount?: number;
      hullCount?: number;
      hullTemplates?: readonly ConvexHullTemplate[];
      seed?: number;
    },
  ): CraterResult {
    const { width, height, extent } = this.config;
    const safeRadius = Math.max(radius, 0.25);
    const safeDepth = Math.max(depth, 0);
    const rimHeight = opts?.rimHeight ?? safeDepth * 0.22;
    const slabCount = Math.max(0, Math.floor(opts?.slabCount ?? 28));
    const hullTemplates = opts?.hullTemplates;
    const hullCount = hullTemplates?.length ?? Math.max(0, Math.floor(opts?.hullCount ?? 12));

    const defaultSeed =
      (Math.imul(Math.round(cx * 73), 374761393) ^
        Math.imul(Math.round(cy * 97), 668265263) ^
        Math.imul(Math.round(safeRadius * 100), 2147483647) ^
        Math.imul(Math.round(safeDepth * 100), 1597334677) ^
        0x517cc1b7) >>>
      0;
    const seed = (opts?.seed ?? defaultSeed) >>> 0;

    const outerR = 1.45 * safeRadius;
    const minX = clampToExtent(cx - outerR, extent);
    const maxX = clampToExtent(cx + outerR, extent);
    const minY = clampToExtent(cy - outerR, extent);
    const maxY = clampToExtent(cy + outerR, extent);

    const ixMin = Math.max(0, Math.floor((minX + extent) / this.cellSizeX));
    const ixMax = Math.min(width - 1, Math.ceil((maxX + extent) / this.cellSizeX));
    const iyMin = Math.max(0, Math.floor((minY + extent) / this.cellSizeY));
    const iyMax = Math.min(height - 1, Math.ceil((maxY + extent) / this.cellSizeY));

    const bowlEdge = 0.94;
    const rimStart = 0.76;
    const rimPeak = 0.99;
    const noiseFreq = 3.4 / safeRadius;
    const turn = 2 * Math.PI;

    const profileRng = createRng(seed ^ 0x27d4eb2d);
    const longAxis = profileRng() * turn;
    const lobePhase = profileRng() * turn;
    const chipPhase = profileRng() * turn;
    const mainBreach = profileRng() * turn;
    const otherBreach = mainBreach + 2.15 + profileRng() * 1.35;
    const thirdThrow = otherBreach + 0.85 + profileRng() * 0.45;
    const reachAt = (angle: number) => 0.95
      + 0.155 * Math.cos(2 * (angle - longAxis))
      + 0.09 * Math.cos(3 * angle + lobePhase)
      + 0.048 * Math.sin(5 * angle + chipPhase)
      + 0.022 * Math.sin(9 * angle + lobePhase - chipPhase);

    // Filter this edit on the grid before applying it. Narrow peaks that fit between just
    // a few vertices disagree between the bilinear collider and the triangular ground mesh.
    const patchStride = ixMax - ixMin + 3;
    const edits = new Float32Array(patchStride * (iyMax - iyMin + 3));

    for (let iy = iyMin; iy <= iyMax; iy++) {
      const wy = -extent + iy * this.cellSizeY;
      const dy = wy - cy;
      const editRow = (iy - iyMin + 1) * patchStride;

      for (let ix = ixMin; ix <= ixMax; ix++) {
        const wx = -extent + ix * this.cellSizeX;
        const dx = wx - cx;
        const r = Math.hypot(dx, dy);
        if (r >= outerR) continue;
        const angle = Math.atan2(dy, dx);
        const reach = reachAt(angle);
        const u = r / (safeRadius * reach);
        const rimEnd = Math.min(1.42, rimPeak * reach + 0.24) / reach;
        if (u > rimEnd) continue;

        let delta = 0;

        // Smooth carved bowl inside radius with rough broken-earth modulation.
        if (u < bowlEdge) {
          const t = u / bowlEdge;
          const bowlProfile = Math.pow(1 - t * t, 1.25);
          const n = fbmNoise2D(wx * noiseFreq, wy * noiseFreq, seed);
          // Modest floor noise + rougher fractured walls, tapering to 0 at bowlEdge.
          const roughWeight = (0.035 + 0.12 * Math.sin(Math.PI * t)) * (1 - t * t);
          delta -= safeDepth * Math.max(0, bowlProfile + n * roughWeight);
        }

        // Ejecta cut through two sections of the lip, with worn-down shoulders at each breach.
        if (u >= rimStart && u <= rimEnd && rimHeight > 0) {
          const rimFactor =
            u <= rimPeak
              ? smoothstep01((u - rimStart) / (rimPeak - rimStart))
              : smoothstep01((rimEnd - u) / (rimEnd - rimPeak));
          const nRim = fbmNoise2D(
            wx * noiseFreq * 1.35 + 31.7,
            wy * noiseFreq * 1.35 - 14.2,
            seed ^ 0x27d4eb2d,
          );
          const mainShoulder = smoothstep01((1 - Math.cos(angle - mainBreach) - 0.08) / 0.15);
          const otherShoulder = smoothstep01((1 - Math.cos(angle - otherBreach) - 0.04) / 0.14);
          delta += rimHeight * rimFactor * mainShoulder * otherShoulder * (1 + 0.42 * nRim);
        }

        edits[editRow + ix - ixMin + 1] = delta;
      }
    }

    const outerFade = Math.max(this.cellSizeX, this.cellSizeY);
    let minZ = Infinity;
    for (let iy = iyMin; iy <= iyMax; iy++) {
      const dy = -extent + iy * this.cellSizeY - cy;
      const editRow = (iy - iyMin + 1) * patchStride;
      for (let ix = ixMin; ix <= ixMax; ix++) {
        const dx = -extent + ix * this.cellSizeX - cx;
        const r = Math.hypot(dx, dy);
        if (r >= outerR) continue;

        const i = editRow + ix - ixMin + 1;
        const above = i - patchStride;
        const below = i + patchStride;
        // Compact 3x3 binomial filter with a one-cell zero border around the patch.
        const corners = edits[above - 1] + edits[above + 1] + edits[below - 1] + edits[below + 1];
        const sides = edits[above] + edits[below] + edits[i - 1] + edits[i + 1];
        const smoothEdit = (4 * edits[i] + 2 * sides + corners) / 16;
        const boundaryWeight = edgeFalloff(ix, iy, width, height) * smoothstep01((outerR - r) / outerFade);
        const index = iy * width + ix;
        this.heights[index] += smoothEdit * boundaryWeight;
        minZ = Math.min(minZ, this.heights[index]);
      }
    }

    if (!Number.isFinite(minZ)) {
      minZ = this.sampleHeight(cx, cy);
    }

    this.version++;

    // Generate jagged ejected broken asphalt / curb slabs.
    const rng = createRng(seed ^ 0x85ebca6b);
    const slabs: EjectedSlab[] = [];
    const energyScale = Math.sqrt(Math.max(safeDepth, 0.75) / 3.5);

    for (let i = 0; i < slabCount; i++) {
      const choice = rng();
      const heading = choice < 0.52 ? mainBreach : choice < 0.82 ? otherBreach : thirdThrow;
      const angle = heading + (rng() + rng() - 1) * 0.78;
      const dirX = Math.cos(angle);
      const dirY = Math.sin(angle);

      // The bulk of the rubble caves in or rolls over the rim; a smaller share travels well beyond it.
      const longThrow = rng() > 0.77;
      const radialU = 0.45 + rng() * 0.64;
      const distance = radialU * safeRadius * reachAt(angle);
      const sx = cx + dirX * distance;
      const sy = cy + dirY * distance;

      // Small broken pieces dominate, with a few wide paving slabs and chunky curb pieces.
      const size = 0.50 + rng() ** 1.5 * 0.94;
      const hx = size * (0.36 + rng() * 0.56);
      const hy = size * (0.25 + rng() * 0.46);
      const hz = size * (0.08 + rng() * 0.10);

      const groundZ = this.sampleHeight(sx, sy);

      // Tilt slab outward away from the crater + random yaw around Z.
      const yawQ = quatFromAxisAngle(0, 0, 1, rng() * turn);
      const tiltAxisX = -dirY;
      const tiltAxisY = dirX;
      const tiltAngle = -(0.1 + rng() * 0.76);
      const tiltQ = quatFromAxisAngle(tiltAxisX, tiltAxisY, 0, tiltAngle);
      const quat = quatMul(tiltQ, yawQ);
      const lift = Math.hypot(hx, hy) * Math.abs(Math.sin(tiltAngle)) + hz;
      const launchZ = groundZ + lift + 0.2 + rng() * 0.38;

      const outSpeed = (longThrow ? 5.4 + rng() * 5.6 : 0.8 + rng() * 3.4) * energyScale;
      const upSpeed = (longThrow ? 4.2 + rng() * 4.1 : 1.8 + rng() * 4.0) * energyScale;
      const vel: Vec3 = [dirX * outSpeed, dirY * outSpeed, upSpeed];

      const angVel: Vec3 = [
        (rng() * 2 - 1) * 5.5,
        (rng() * 2 - 1) * 5.5,
        (rng() * 2 - 1) * 3.0,
      ];

      // ~75% jagged Voronoi hulls, ~25% rectangular curb OBBs.
      const useHull = hullCount > 0 && rng() < 0.75;
      const shapeId = useHull ? 1 + Math.floor(rng() * hullCount) : SHAPE_OBB;
      const halfExtents: Vec3 = [hx, hy, hz];
      const probes = hullTemplates?.[shapeId - 1]?.verts ?? BOX_GROUND_PROBES;
      const pos: Vec3 = [sx, sy, launchZ];
      pos[2] = slabSpawnHeight(this, pos, quat, halfExtents, probes);

      // Asphalt/concrete mass (~2.3 t/m^3), adjusted for hull fill factor.
      const fillFactor = shapeId === SHAPE_OBB ? 1.0 : 0.62;
      const volume = 8 * hx * hy * hz * fillFactor;
      const mass = Math.max(0.15, Math.min(3.5, volume * 2.3));

      slabs.push({
        pos,
        quat,
        halfExtents,
        vel,
        angVel,
        mass,
        shapeId,
        flags: BodyFlag.Asphalt,
      });
    }

    return {
      dirtyBounds: [minX, minY, maxX, maxY],
      slabs,
      minZ,
    };
  }

  /**
   * Smoothly raise a circular mound (for future rubble compaction)
   * and return its world-space dirty AABB `[minX, minY, maxX, maxY]`.
   */
  raiseMound(
    cx: number,
    cy: number,
    radius: number,
    height: number,
  ): [number, number, number, number] {
    const { width, height: gridH, extent } = this.config;
    const safeRadius = Math.max(radius, 0.25);

    const minX = clampToExtent(cx - safeRadius, extent);
    const maxX = clampToExtent(cx + safeRadius, extent);
    const minY = clampToExtent(cy - safeRadius, extent);
    const maxY = clampToExtent(cy + safeRadius, extent);

    const ixMin = Math.max(0, Math.floor((minX + extent) / this.cellSizeX));
    const ixMax = Math.min(width - 1, Math.ceil((maxX + extent) / this.cellSizeX));
    const iyMin = Math.max(0, Math.floor((minY + extent) / this.cellSizeY));
    const iyMax = Math.min(gridH - 1, Math.ceil((maxY + extent) / this.cellSizeY));

    for (let iy = iyMin; iy <= iyMax; iy++) {
      const wy = -extent + iy * this.cellSizeY;
      const dy = wy - cy;
      const rowOff = iy * width;

      for (let ix = ixMin; ix <= ixMax; ix++) {
        const wx = -extent + ix * this.cellSizeX;
        const dx = wx - cx;
        const u = Math.hypot(dx, dy) / safeRadius;
        if (u >= 1) continue;

        const w = 1 - u * u;
        this.heights[rowOff + ix] += height * w * w * edgeFalloff(ix, iy, width, gridH);
      }
    }

    this.version++;
    return [minX, minY, maxX, maxY];
  }
}

/** Scatter gravel around the same breaks in the lip as the rigid slabs. */
export function buildCraterGravel(
  heightfield: DeformableHeightfield,
  slabs: readonly EjectedSlab[],
  count: number,
  seed: number,
): MicroDebrisSpawn[] {
  if (slabs.length === 0) return [];
  const rng = createRng(seed);
  const gravel: MicroDebrisSpawn[] = [];
  for (let i = 0; i < count; i++) {
    const slab = slabs[Math.floor(rng() * slabs.length)];
    const [vx, vy, vz] = slab.vel;
    const spread = 0.45 + 0.85 * slab.halfExtents[0];
    const x = slab.pos[0] + (rng() + rng() - 1) * spread;
    const y = slab.pos[1] + (rng() + rng() - 1) * spread;
    const size = 0.04 + rng() ** 1.7 * 0.10;
    const speed = 0.7 + rng() * 0.72;
    const tone = 0.12 + rng() * 0.12;
    gravel.push({
      pos: [x, y, heightfield.sampleHeight(x, y) + size + 0.09 + rng() * 0.22],
      vel: [vx * speed + (rng() - 0.5) * 1.8, vy * speed + (rng() - 0.5) * 1.8, vz * speed + 0.6],
      size,
      kind: DebrisKind.AsphaltGravel,
      color: [tone, tone * 0.97, tone * 0.94],
      life: 30,
    });
  }
  return gravel;
}
