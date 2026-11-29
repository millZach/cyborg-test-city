// Shared deformable heightfield for 3D craters, buckled asphalt rims, and rubble mounds.
// Coordinate system: Z-up, world coverage [-extent, +extent] on X and Y,
// row-major grid layout `heights[iy * width + ix]`, with `ix = 0 -> -extent`, `iy = 0 -> -extent`.

import {
  BodyFlag,
  SHAPE_OBB,
  type CraterResult,
  type EjectedSlab,
  type HeightfieldConfig,
  type Quat,
  type Vec3,
} from './types.ts';

export const DEFAULT_HEIGHTFIELD: HeightfieldConfig = {
  width: 256,
  height: 256,
  extent: 64,
};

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
   * Carve a 3D blast crater into the heightfield with rough broken-earth bowl,
   * raised buckled rim around `[0.85 * radius, 1.35 * radius]`, and ejected
   * jagged asphalt/curb slabs ready to spawn into the rigid-body solver.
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
      seed?: number;
    },
  ): CraterResult {
    const { width, height, extent } = this.config;
    const safeRadius = Math.max(radius, 0.25);
    const safeDepth = Math.max(depth, 0);
    const rimHeight = opts?.rimHeight ?? safeDepth * 0.22;
    const slabCount = Math.max(0, Math.floor(opts?.slabCount ?? 28));
    const hullCount = Math.max(0, Math.floor(opts?.hullCount ?? 12));

    const defaultSeed =
      (Math.imul(Math.round(cx * 73), 374761393) ^
        Math.imul(Math.round(cy * 97), 668265263) ^
        Math.imul(Math.round(safeRadius * 100), 2147483647) ^
        Math.imul(Math.round(safeDepth * 100), 1597334677) ^
        0x517cc1b7) >>>
      0;
    const seed = (opts?.seed ?? defaultSeed) >>> 0;

    const outerR = 1.45 * safeRadius;
    const minX = Math.max(-extent, cx - outerR);
    const maxX = Math.min(extent, cx + outerR);
    const minY = Math.max(-extent, cy - outerR);
    const maxY = Math.min(extent, cy + outerR);

    const ixMin = Math.max(0, Math.floor((minX + extent) / this.cellSizeX));
    const ixMax = Math.min(width - 1, Math.ceil((maxX + extent) / this.cellSizeX));
    const iyMin = Math.max(0, Math.floor((minY + extent) / this.cellSizeY));
    const iyMax = Math.min(height - 1, Math.ceil((maxY + extent) / this.cellSizeY));

    const bowlEdge = 0.94;
    const rimStart = 0.82;
    const rimPeak = 1.08;
    const rimEnd = 1.38;
    const noiseFreq = 2.4 / safeRadius;

    let minZ = Infinity;

    for (let iy = iyMin; iy <= iyMax; iy++) {
      const wy = -extent + iy * this.cellSizeY;
      const dy = wy - cy;
      const rowOff = iy * width;

      for (let ix = ixMin; ix <= ixMax; ix++) {
        const wx = -extent + ix * this.cellSizeX;
        const dx = wx - cx;
        const r = Math.hypot(dx, dy);
        const u = r / safeRadius;

        if (u > rimEnd) continue;

        let delta = 0;

        // Smooth carved bowl inside radius with rough broken-earth modulation.
        if (u < bowlEdge) {
          const t = u / bowlEdge;
          const bowlProfile = Math.pow(1 - t * t, 1.25);
          const n = fbmNoise2D(wx * noiseFreq, wy * noiseFreq, seed);
          // Modest floor noise + rougher fractured walls, tapering to 0 at bowlEdge.
          const roughWeight = (0.03 + 0.065 * Math.sin(Math.PI * t)) * (1 - t * t);
          delta += -safeDepth * (bowlProfile + n * roughWeight);
        }

        // Raised buckled rim around [0.85 * radius, 1.35 * radius].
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
          delta += rimHeight * rimFactor * (1 + 0.2 * nRim);
        }

        const idx = rowOff + ix;
        const nextH = this.heights[idx] + delta;
        this.heights[idx] = nextH;
        if (nextH < minZ) minZ = nextH;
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
      const baseAngle = ((i + 0.5) / Math.max(slabCount, 1)) * Math.PI * 2;
      const angle = baseAngle + (rng() - 0.5) * (Math.PI / Math.max(slabCount, 4)) * 1.6;
      const dirX = Math.cos(angle);
      const dirY = Math.sin(angle);

      // Mix of inner crater floor slabs and buckled rim slabs.
      const radialU = 0.28 + rng() * 0.84;
      const sx = Math.max(-extent + 0.5, Math.min(extent - 0.5, cx + dirX * radialU * safeRadius));
      const sy = Math.max(-extent + 0.5, Math.min(extent - 0.5, cy + dirY * radialU * safeRadius));

      // Flat asphalt / curb slab dimensions.
      const hx = 0.35 + rng() * 0.6;
      const hy = 0.28 + rng() * 0.52;
      const hz = 0.08 + rng() * 0.12;

      const groundZ = this.sampleHeight(sx, sy);
      const sz = Math.max(groundZ, -safeDepth * 0.5) + hz + 0.25 + rng() * 0.6;

      // Tilt slab outward away from the crater + random yaw around Z.
      const yawQ = quatFromAxisAngle(0, 0, 1, angle + (rng() - 0.5) * 0.9);
      const tiltAxisX = -dirY;
      const tiltAxisY = dirX;
      const tiltAngle = -(0.22 + rng() * 0.55);
      const tiltQ = quatFromAxisAngle(tiltAxisX, tiltAxisY, 0, tiltAngle);
      const quat = quatMul(tiltQ, yawQ);

      const outSpeed = (2.2 + rng() * 5.2) * energyScale * (0.65 + 0.55 * radialU);
      const upSpeed = (4.8 + rng() * 6.2) * energyScale * (1.15 - 0.35 * radialU);
      const vel: Vec3 = [dirX * outSpeed, dirY * outSpeed, upSpeed];

      const angVel: Vec3 = [
        (rng() * 2 - 1) * 5.5,
        (rng() * 2 - 1) * 5.5,
        (rng() * 2 - 1) * 3.0,
      ];

      // ~75% jagged Voronoi hulls, ~25% rectangular curb OBBs.
      const useHull = hullCount > 0 && rng() < 0.75;
      const shapeId = useHull ? 1 + Math.floor(rng() * hullCount) : SHAPE_OBB;

      // Asphalt/concrete mass (~2.3 t/m^3), adjusted for hull fill factor.
      const fillFactor = shapeId === SHAPE_OBB ? 1.0 : 0.62;
      const volume = 8 * hx * hy * hz * fillFactor;
      const mass = Math.max(0.15, Math.min(3.5, volume * 2.3));

      slabs.push({
        pos: [sx, sy, sz],
        quat,
        halfExtents: [hx, hy, hz],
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

    const minX = Math.max(-extent, cx - safeRadius);
    const maxX = Math.min(extent, cx + safeRadius);
    const minY = Math.max(-extent, cy - safeRadius);
    const maxY = Math.min(extent, cy + safeRadius);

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
        this.heights[rowOff + ix] += height * w * w;
      }
    }

    this.version++;
    return [minX, minY, maxX, maxY];
  }
}
