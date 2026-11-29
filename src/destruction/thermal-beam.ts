// Material-Specific Thermal Eye Beam Controller (Milestone 3).
// - Glass: instant radial splintering / shattering with glittering GlassShard bursts.
// - Concrete/Facade/Core/Partition: glowing cooling ThermalScars + narrow Voronoi gouging (exposing rebar).
// - Steel Columns/Girders: rapid heating (0 -> 1.0 in ~0.4 s) with molten slag & sparks -> severPiece + 6-DOF check!
// Coordinate system: Z-up, metres, seconds.

import {
  DebrisKind,
  StructuralMaterialId,
  type FracturePieceResult,
  type MicroDebrisSpawn,
  type Quat,
  type ThermalScar,
  type Vec3,
} from '../physics/types.ts';
import type { DeformableHeightfield } from '../physics/heightfield.ts';
import { canFracturePiece, fracturePiece, generateImpactChips } from './fracture.ts';
import type { HeroGlassSystem } from './glass.ts';
import type { HeroBuildingSim, HeroDamageResult } from './hero-building.ts';
import type { RebarCageStore } from './rebar.ts';

export type ThermalHitKind = 'none' | 'steel' | 'concrete' | 'glass' | 'ground';

export interface ThermalBeamStepOptions {
  origin: Vec3;
  dir: Vec3;
  dt: number;
  maxDist?: number;
  sim: HeroBuildingSim;
  glass: HeroGlassSystem;
  rebar: RebarCageStore;
  heightfield?: DeformableHeightfield;
  hullCount: number;
}

export interface ThermalBeamResult {
  hitPoint: Vec3 | null;
  hitNormal: Vec3 | null;
  hitKind: ThermalHitKind;
  hitBodyId: number;
  heatUpdates: { index: number; heat: number }[];
  fractured: FracturePieceResult[];
  damage: HeroDamageResult | null;
  debris: MicroDebrisSpawn[];
  steelSevered: boolean;
}

const MAX_SCARS = 64;
const SCAR_LIFETIME = 4.5; // seconds from heat 1.0 -> 0.0
const STEEL_HEAT_RATE = 2.65; // ~0.38-0.40 s to reach 1.0 on direct steel hit
const STEEL_COOL_RATE = 0.22; // cools slowly over ~4.5 s when beam moves away
const CONCRETE_CUT_INTERVAL = 1 / 14; // ~14 Voronoi gouge cuts/sec while held on concrete
const BEAM_PLASMA_RADIUS = 0.72; // finite twin-beam plasma envelope radius for grazing steel girders/columns

function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function normalize3(v: Vec3): Vec3 {
  const len = Math.hypot(v[0], v[1], v[2]);
  if (len < 1e-8) return [0, 0, -1];
  return [v[0] / len, v[1] / len, v[2] / len];
}

function rotateVecByQuat(v: Vec3, q: Quat): Vec3 {
  const [qx, qy, qz, qw] = q;
  const [vx, vy, vz] = v;
  const tx = 2 * (qy * vz - qz * vy);
  const ty = 2 * (qz * vx - qx * vz);
  const tz = 2 * (qx * vy - qy * vx);
  return [
    vx + qw * tx + (qy * tz - qz * ty),
    vy + qw * ty + (qz * tx - qx * tz),
    vz + qw * tz + (qx * ty - qy * tx),
  ];
}

function rotateVecByInvQuat(v: Vec3, q: Quat): Vec3 {
  return rotateVecByQuat(v, [-q[0], -q[1], -q[2], q[3]]);
}

function isIdentityQuat(q?: Quat): boolean {
  if (!q) return true;
  return Math.abs(q[0]) < 1e-6 && Math.abs(q[1]) < 1e-6 && Math.abs(q[2]) < 1e-6;
}

/**
 * Exact analytic ray-OBB intersection returning hit distance `t` and outward world normal.
 */
function intersectRayObb(
  origin: Vec3,
  dir: Vec3,
  boxPos: Vec3,
  halfExtents: Vec3,
  quat: Quat | undefined,
  maxDist: number,
): { t: number; normal: Vec3 } | null {
  const relOrigin: Vec3 = [origin[0] - boxPos[0], origin[1] - boxPos[1], origin[2] - boxPos[2]];
  const identity = isIdentityQuat(quat);
  const localO = identity ? relOrigin : rotateVecByInvQuat(relOrigin, quat!);
  const localD = identity ? dir : rotateVecByInvQuat(dir, quat!);

  let tMin = 0.001;
  let tMax = maxDist;
  let hitAxis = -1;
  let hitSign = 1;

  for (let axis = 0; axis < 3; axis++) {
    const o = localO[axis];
    const d = localD[axis];
    const h = halfExtents[axis];

    if (Math.abs(d) < 1e-8) {
      if (o < -h || o > h) return null;
    } else {
      const invD = 1 / d;
      let t1 = (-h - o) * invD;
      let t2 = (h - o) * invD;
      let sign = -1;
      if (t1 > t2) {
        const tmp = t1;
        t1 = t2;
        t2 = tmp;
        sign = 1;
      }
      if (t1 > tMin) {
        tMin = t1;
        hitAxis = axis;
        hitSign = sign;
      }
      if (t2 < tMax) {
        tMax = t2;
      }
      if (tMin > tMax) return null;
    }
  }

  if (tMin >= maxDist || tMax < 0.001) return null;

  let localNormal: Vec3;
  if (hitAxis === 0) localNormal = [hitSign, 0, 0];
  else if (hitAxis === 1) localNormal = [0, hitSign, 0];
  else if (hitAxis === 2) localNormal = [0, 0, hitSign];
  else {
    // Ray originated inside OBB — push normal opposite ray direction
    localNormal = [-localD[0], -localD[1], -localD[2]];
  }

  const worldNormal = identity ? localNormal : normalize3(rotateVecByQuat(localNormal, quat!));
  return { t: tMin, normal: worldNormal };
}

/**
 * Signed distance from a world point to an axis-aligned / oriented box surface (0 if inside).
 */
function pointToBoxDist(point: Vec3, boxPos: Vec3, halfExtents: Vec3, quat?: Quat): number {
  const rel: Vec3 = [point[0] - boxPos[0], point[1] - boxPos[1], point[2] - boxPos[2]];
  const local = isIdentityQuat(quat) ? rel : rotateVecByInvQuat(rel, quat!);
  const dx = Math.max(0, Math.abs(local[0]) - halfExtents[0]);
  const dy = Math.max(0, Math.abs(local[1]) - halfExtents[1]);
  const dz = Math.max(0, Math.abs(local[2]) - halfExtents[2]);
  return Math.hypot(dx, dy, dz);
}

/**
 * Computes minimum distance from a ray segment `[origin, origin + dir * segLen]` to an OBB,
 * returning the closest point on the ray and surface distance if within `maxRadius`.
 */
function raySegmentToObbClosest(
  origin: Vec3,
  dir: Vec3,
  segLen: number,
  boxPos: Vec3,
  halfExtents: Vec3,
  quat: Quat | undefined,
  maxRadius: number,
): { dist: number; point: Vec3 } | null {
  // Project box center onto ray segment for quick bounding-sphere reject
  const bx = boxPos[0] - origin[0];
  const by = boxPos[1] - origin[1];
  const bz = boxPos[2] - origin[2];
  const tProj = Math.max(0, Math.min(segLen, bx * dir[0] + by * dir[1] + bz * dir[2]));
  const cx = origin[0] + dir[0] * tProj - boxPos[0];
  const cy = origin[1] + dir[1] * tProj - boxPos[1];
  const cz = origin[2] + dir[2] * tProj - boxPos[2];
  const boundR = Math.hypot(halfExtents[0], halfExtents[1], halfExtents[2]) + maxRadius;
  if (cx * cx + cy * cy + cz * cz > boundR * boundR) return null;

  // Test expanded OBB intersection along the ray up to segLen + maxRadius
  const expanded: Vec3 = [
    halfExtents[0] + maxRadius,
    halfExtents[1] + maxRadius,
    halfExtents[2] + maxRadius,
  ];
  const expHit = intersectRayObb(origin, dir, boxPos, expanded, quat, segLen + maxRadius);
  if (!expHit) return null;

  // Check best of entry point, midpoint inside expanded box, projected center, and segment endpoint
  const tCandidates = [
    Math.min(segLen, expHit.t),
    Math.min(segLen, expHit.t + maxRadius * 0.65),
    Math.min(segLen, expHit.t + maxRadius * 1.2),
    tProj,
    segLen,
  ];
  let bestDist = Infinity;
  let bestT = tProj;
  for (const tc of tCandidates) {
    const pt: Vec3 = [origin[0] + dir[0] * tc, origin[1] + dir[1] * tc, origin[2] + dir[2] * tc];
    const d = pointToBoxDist(pt, boxPos, halfExtents, quat);
    if (d < bestDist) {
      bestDist = d;
      bestT = tc;
    }
  }
  if (bestDist > maxRadius) return null;
  return {
    dist: bestDist,
    point: [origin[0] + dir[0] * bestT, origin[1] + dir[1] * bestT, origin[2] + dir[2] * bestT],
  };
}

/**
 * Ray-march + binary refinement against DeformableHeightfield.
 */
function intersectRayHeightfield(
  origin: Vec3,
  dir: Vec3,
  hf: DeformableHeightfield,
  maxDist: number,
): { t: number; point: Vec3; normal: Vec3 } | null {
  const extent = hf.config.extent;
  const stepSize = Math.max(0.35, Math.min(hf.cellSizeX, hf.cellSizeY) * 0.9);
  const steps = Math.min(800, Math.ceil(maxDist / stepSize));

  let prevT = 0.01;
  let prevZ = origin[2] + dir[2] * prevT - hf.sampleHeight(origin[0] + dir[0] * prevT, origin[1] + dir[1] * prevT);

  for (let i = 1; i <= steps; i++) {
    const t = Math.min(maxDist, i * stepSize);
    const x = origin[0] + dir[0] * t;
    const y = origin[1] + dir[1] * t;
    const z = origin[2] + dir[2] * t;

    if (Math.abs(x) <= extent && Math.abs(y) <= extent) {
      const diff = z - hf.sampleHeight(x, y);
      if (diff <= 0 && prevZ >= 0) {
        // Binary refine crossing in [prevT, t]
        let lo = prevT;
        let hi = t;
        for (let b = 0; b < 8; b++) {
          const mid = (lo + hi) * 0.5;
          const mx = origin[0] + dir[0] * mid;
          const my = origin[1] + dir[1] * mid;
          const mz = origin[2] + dir[2] * mid;
          if (mz - hf.sampleHeight(mx, my) <= 0) hi = mid;
          else lo = mid;
        }
        const hitT = (lo + hi) * 0.5;
        const hx = origin[0] + dir[0] * hitT;
        const hy = origin[1] + dir[1] * hitT;
        const hz = hf.sampleHeight(hx, hy);
        return {
          t: hitT,
          point: [hx, hy, hz],
          normal: hf.sampleNormal(hx, hy),
        };
      }
      prevZ = diff;
    } else if (dir[2] < -1e-4 && z <= 0 && prevZ > 0) {
      // Flat outside-extent ground plane z = 0
      const hitT = -origin[2] / dir[2];
      if (hitT > 0.01 && hitT < maxDist) {
        return {
          t: hitT,
          point: [origin[0] + dir[0] * hitT, origin[1] + dir[1] * hitT, 0],
          normal: [0, 0, 1],
        };
      }
    }
    prevT = t;
  }

  return null;
}

function mergeDamageResults(a: HeroDamageResult | null, b: HeroDamageResult): HeroDamageResult {
  if (!a) return b;
  const seenPatches = new Set<number>(a.dynamicPatches.map((p) => p.index));
  const mergedPatches = [...a.dynamicPatches];
  for (const p of b.dynamicPatches) {
    if (!seenPatches.has(p.index)) {
      seenPatches.add(p.index);
      mergedPatches.push(p);
    }
  }
  const seenBonds = new Set<number>(a.brokenBondIds);
  const mergedBonds = [...a.brokenBondIds];
  for (const id of b.brokenBondIds) {
    if (!seenBonds.has(id)) {
      seenBonds.add(id);
      mergedBonds.push(id);
    }
  }
  return {
    dynamicPatches: mergedPatches,
    brokenBondIds: mergedBonds,
    removedCount: a.removedCount + b.removedCount,
    failedElementsCount: a.failedElementsCount + b.failedElementsCount,
    yieldingElementsCount: Math.max(a.yieldingElementsCount, b.yieldingElementsCount),
    detachedCount: a.detachedCount + b.detachedCount,
    stressSolveMs: a.stressSolveMs + b.stressSolveMs,
    wakeVolume: {
      minX: Math.min(a.wakeVolume.minX, b.wakeVolume.minX),
      minY: Math.min(a.wakeVolume.minY, b.wakeVolume.minY),
      minZ: Math.min(a.wakeVolume.minZ, b.wakeVolume.minZ),
      maxX: Math.max(a.wakeVolume.maxX, b.wakeVolume.maxX),
      maxY: Math.max(a.wakeVolume.maxY, b.wakeVolume.maxY),
      maxZ: Math.max(a.wakeVolume.maxZ, b.wakeVolume.maxZ),
    },
  };
}

export class ThermalBeamController {
  heat: Float32Array;
  readonly scars: ThermalScar[] = [];
  version = 0;

  private readonly seed: number;
  private rng: () => number;
  private readonly heatedBodies = new Set<number>();
  private cutCooldown = 0;
  private stepCounter = 0;

  constructor(bodyCount = 0, seed = 7771) {
    this.seed = seed >>> 0;
    this.rng = createRng(this.seed);
    this.heat = new Float32Array(Math.max(0, bodyCount));
  }

  private ensureHeatCapacity(count: number): void {
    if (this.heat.length >= count) return;
    const next = new Float32Array(count);
    next.set(this.heat);
    this.heat = next;
  }

  private addOrRefreshScar(pos: Vec3, normal: Vec3, radius: number, piece?: number): void {
    // Refresh an existing nearby scar instead of stacking duplicates
    for (let i = 0; i < this.scars.length; i++) {
      const s = this.scars[i];
      const dx = s.pos[0] - pos[0];
      const dy = s.pos[1] - pos[1];
      const dz = s.pos[2] - pos[2];
      if (s.piece === piece && dx * dx + dy * dy + dz * dz < (radius * 0.55) ** 2 &&
        s.normal[0] * normal[0] + s.normal[1] * normal[1] + s.normal[2] * normal[2] > 0.96) {
        s.pos[0] = s.pos[0] * 0.5 + pos[0] * 0.5;
        s.pos[1] = s.pos[1] * 0.5 + pos[1] * 0.5;
        s.pos[2] = s.pos[2] * 0.5 + pos[2] * 0.5;
        s.normal[0] = normal[0];
        s.normal[1] = normal[1];
        s.normal[2] = normal[2];
        s.heat = 1.0;
        s.age = 0;
        s.radius = Math.max(s.radius, radius);
        this.version++;
        return;
      }
    }

    const scar: ThermalScar = {
      piece,
      pos: [pos[0], pos[1], pos[2]],
      normal: [normal[0], normal[1], normal[2]],
      radius,
      heat: 1.0,
      age: 0,
    };

    if (this.scars.length < MAX_SCARS) {
      this.scars.push(scar);
    } else {
      // Overwrite oldest / coolest scar
      let oldestIdx = 0;
      let maxAge = -1;
      for (let i = 0; i < this.scars.length; i++) {
        if (this.scars[i].age > maxAge) {
          maxAge = this.scars[i].age;
          oldestIdx = i;
        }
      }
      this.scars[oldestIdx] = scar;
    }
    this.version++;
  }

  private traceWallCut(pos: Vec3, normal: Vec3, piece: number): void {
    // Bridge consecutive samples on one face. A jump across an opening starts a fresh cut.
    let previous: ThermalScar | undefined;
    let nearest = 1.9;
    for (const scar of this.scars) {
      if (scar.piece !== piece || scar.age > 0.17) continue;
      const dx = pos[0] - scar.pos[0], dy = pos[1] - scar.pos[1], dz = pos[2] - scar.pos[2];
      if (Math.abs(dx * normal[0] + dy * normal[1] + dz * normal[2]) > 0.06 ||
        scar.normal[0] * normal[0] + scar.normal[1] * normal[1] + scar.normal[2] * normal[2] < 0.98) continue;
      const distance = Math.hypot(dx, dy, dz);
      if (distance < nearest) { nearest = distance; previous = scar; }
    }
    if (previous) {
      const from = [...previous.pos];
      const steps = Math.ceil(nearest / 0.17);
      for (let i = 1; i < steps; i++) {
        const t = i / steps;
        this.addOrRefreshScar([from[0] + (pos[0] - from[0]) * t, from[1] + (pos[1] - from[1]) * t,
          from[2] + (pos[2] - from[2]) * t], normal, 0.19, piece);
      }
    }
    this.addOrRefreshScar(pos, normal, 0.19, piece);
  }

  private emitSparksAndSlag(
    hitPoint: Vec3,
    hitNormal: Vec3,
    sparkCount: number,
    slagCount: number,
    out: MicroDebrisSpawn[],
  ): void {
    for (let i = 0; i < sparkCount; i++) {
      const speed = 5.5 + this.rng() * 11.5;
      const sx = hitNormal[0] * 0.65 + (this.rng() * 2 - 1) * 0.85;
      const sy = hitNormal[1] * 0.65 + (this.rng() * 2 - 1) * 0.85;
      const sz = hitNormal[2] * 0.65 + (this.rng() * 2 - 1) * 0.7 + 0.35;
      const len = Math.hypot(sx, sy, sz) || 1;
      out.push({
        pos: [
          hitPoint[0] + hitNormal[0] * 0.06,
          hitPoint[1] + hitNormal[1] * 0.06,
          hitPoint[2] + hitNormal[2] * 0.06,
        ],
        vel: [(sx / len) * speed, (sy / len) * speed, (sz / len) * speed],
        size: 0.035 + this.rng() * 0.055,
        kind: DebrisKind.Spark,
        color: [1.0, 0.72 + this.rng() * 0.25, 0.22 + this.rng() * 0.3],
        life: 0.45 + this.rng() * 0.75,
        heat: 1.0,
        angSpeed: 10 + this.rng() * 16,
      });
    }

    for (let i = 0; i < slagCount; i++) {
      const speed = 2.4 + this.rng() * 5.8;
      const sx = hitNormal[0] * 0.75 + (this.rng() * 2 - 1) * 0.65;
      const sy = hitNormal[1] * 0.75 + (this.rng() * 2 - 1) * 0.65;
      const sz = hitNormal[2] * 0.45 + (this.rng() * 2 - 1) * 0.45 - 0.15;
      const len = Math.hypot(sx, sy, sz) || 1;
      out.push({
        pos: [
          hitPoint[0] + hitNormal[0] * 0.08,
          hitPoint[1] + hitNormal[1] * 0.08,
          hitPoint[2] + hitNormal[2] * 0.08,
        ],
        vel: [(sx / len) * speed, (sy / len) * speed, (sz / len) * speed],
        size: 0.055 + this.rng() * 0.07,
        kind: DebrisKind.MoltenSlag,
        color: [1.0, 0.36 + this.rng() * 0.2, 0.05 + this.rng() * 0.08],
        life: 2.2 + this.rng() * 2.4,
        heat: 1.0,
        angSpeed: 4 + this.rng() * 8,
      });
    }
  }

  /**
   * Cools active thermal scars (1.0 -> 0.0 over 4.5 s) and heated steel bodies.
   * Call this every frame when the thermal beam is OFF (called automatically inside `stepBeam`).
   */
  cool(dt: number, skipBodies?: Set<number>): { index: number; heat: number }[] {
    const safeDt = Math.max(0, dt);
    const updates: { index: number; heat: number }[] = [];
    if (safeDt <= 0) return updates;

    // 1. Cool & prune ThermalScars
    let scarsChanged = false;
    for (let i = this.scars.length - 1; i >= 0; i--) {
      const s = this.scars[i];
      s.age += safeDt;
      s.heat = Math.max(0, 1.0 - s.age / SCAR_LIFETIME);
      scarsChanged = true;
      if (s.heat <= 0.001) {
        this.scars.splice(i, 1);
      }
    }
    if (scarsChanged) {
      this.version++;
    }

    // 2. Cool steel bodies not currently under the beam
    for (const bodyId of Array.from(this.heatedBodies)) {
      if (skipBodies && skipBodies.has(bodyId)) continue;
      const prev = this.heat[bodyId];
      const next = Math.max(0, prev - safeDt * STEEL_COOL_RATE);
      this.heat[bodyId] = next;
      updates.push({ index: bodyId, heat: next });
      if (next <= 0) {
        this.heatedBodies.delete(bodyId);
      }
    }

    return updates;
  }

  /**
   * Advances one frame of the material-specific thermal eye beam.
   */
  stepBeam(opts: ThermalBeamStepOptions): ThermalBeamResult {
    const { origin, dt, sim, glass, rebar, heightfield, hullCount } = opts;
    const safeDt = Math.max(0.001, dt);
    const maxDist = opts.maxDist ?? 220;
    const unitDir = normalize3(opts.dir);

    this.stepCounter++;
    this.ensureHeatCapacity(sim.data.bodies.length);

    const debris: MicroDebrisSpawn[] = [];
    const fractured: FracturePieceResult[] = [];
    const heatUpdates: { index: number; heat: number }[] = [];
    const heatedThisStep = new Set<number>();
    let damage: HeroDamageResult | null = null;
    let steelSevered = false;

    const { pieces, bodies } = sim.data;

    // -----------------------------------------------------------------------
    // 1. Analytic ray-OBB intersection against all standing non-parked pieces
    // -----------------------------------------------------------------------
    let bestSolidT = maxDist;
    let bestPieceId = -1;
    let bestSolidNormal: Vec3 | null = null;
    let bestSolidPoint: Vec3 | null = null;
    let hitGround = false;

    for (let i = 0; i < pieces.length; i++) {
      if (sim.standing[i] !== 1) continue;
      const p = pieces[i];
      const b = bodies[i];
      const hit = intersectRayObb(origin, unitDir, p.pos, p.halfExtents, b.quat, bestSolidT);
      if (hit && hit.t < bestSolidT) {
        bestSolidT = hit.t;
        bestPieceId = i;
        bestSolidNormal = hit.normal;
        bestSolidPoint = [
          origin[0] + unitDir[0] * hit.t,
          origin[1] + unitDir[1] * hit.t,
          origin[2] + unitDir[2] * hit.t,
        ];
      }
    }

    // Check heightfield ground intersection up to bestSolidT
    if (heightfield) {
      const groundHit = intersectRayHeightfield(origin, unitDir, heightfield, bestSolidT);
      if (groundHit && groundHit.t < bestSolidT) {
        bestSolidT = groundHit.t;
        bestPieceId = -1;
        bestSolidPoint = groundHit.point;
        bestSolidNormal = groundHit.normal;
        hitGround = true;
      }
    }

    // -----------------------------------------------------------------------
    // 2. Glass hits along the beam path up to `bestSolidT`
    //    Thermal beam pierces thin glass, punching radial holes & spraying shards!
    // -----------------------------------------------------------------------
    let firstGlassPoint: Vec3 | null = null;
    let firstGlassNormal: Vec3 | null = null;
    let glassRayOrigin: Vec3 = [origin[0], origin[1], origin[2]];
    let remainingGlassDist = bestSolidT;

    for (let pass = 0; pass < 3 && remainingGlassDist > 0.05; pass++) {
      const gRes = glass.hitByRay(glassRayOrigin, unitDir, remainingGlassDist);
      if (!gRes.hit) break;

      if (!firstGlassPoint) {
        firstGlassPoint = gRes.hit.point;
        firstGlassNormal = [gRes.hit.pane.normal[0], gRes.hit.pane.normal[1], gRes.hit.pane.normal[2]];
      }
      for (const d of gRes.debris) debris.push(d);

      const advance = gRes.hit.t + 0.06;
      glassRayOrigin = [
        glassRayOrigin[0] + unitDir[0] * advance,
        glassRayOrigin[1] + unitDir[1] * advance,
        glassRayOrigin[2] + unitDir[2] * advance,
      ];
      remainingGlassDist -= advance;
    }

    // Helper to heat a steel body and sever it if heat reaches 1.0
    const heatSteelBody = (
      bodyId: number,
      heatDelta: number,
      impactPos: Vec3,
      impactNormal: Vec3,
      isDirectHit: boolean,
    ): void => {
      if (sim.standing[bodyId] !== 1) return;
      const nextHeat = Math.min(1.0, this.heat[bodyId] + heatDelta);
      this.heat[bodyId] = nextHeat;
      this.heatedBodies.add(bodyId);
      heatedThisStep.add(bodyId);
      heatUpdates.push({ index: bodyId, heat: nextHeat });

      if (isDirectHit) {
        this.emitSparksAndSlag(impactPos, impactNormal, 7, 4, debris);
      }

      if (nextHeat >= 1.0) {
        const severRes = sim.severPiece(bodyId, impactPos, unitDir);
        damage = mergeDamageResults(damage, severRes);
        steelSevered = true;

        // Dramatic molten severance burst!
        this.emitSparksAndSlag(impactPos, impactNormal, 22, 14, debris);

        // Shatter any glass hosted on released pieces
        if (severRes.dynamicPatches.length > 0) {
          const releasedIds = severRes.dynamicPatches.map((patch) => patch.index);
          const gDebris = glass.applyHostDestroyed(releasedIds, unitDir);
          for (const d of gDebris) debris.push(d);
        }
      }
    };

    // -----------------------------------------------------------------------
    // 3. Process primary solid hit (Steel vs Concrete vs Ground vs Glass-only)
    // -----------------------------------------------------------------------
    let hitKind: ThermalHitKind = 'none';
    let hitPoint: Vec3 | null = bestSolidPoint;
    let hitNormal: Vec3 | null = bestSolidNormal;
    let hitBodyId = bestPieceId;

    if (bestPieceId >= 0 && bestSolidPoint && bestSolidNormal) {
      const piece = pieces[bestPieceId];

      if (piece.material === StructuralMaterialId.Steel) {
        // STEEL COLUMN / GIRDER: rapid heating -> molten orange -> severPiece!
        hitKind = 'steel';
        heatSteelBody(bestPieceId, safeDt * STEEL_HEAT_RATE, bestSolidPoint, bestSolidNormal, true);
      } else {
        // CONCRETE / FACADE / CORE / PARTITION: ThermalScar + Voronoi gouging + exposed rebar!
        hitKind = 'concrete';
        this.traceWallCut(bestSolidPoint, bestSolidNormal, bestPieceId);
        this.emitSparksAndSlag(bestSolidPoint, bestSolidNormal, 9, 0, debris);

        this.cutCooldown -= safeDt;
        if (this.cutCooldown <= 0) {
          if (canFracturePiece(piece)) {
            this.cutCooldown = CONCRETE_CUT_INTERVAL;
            const fracRes = fracturePiece(piece, {
              impactCenter: bestSolidPoint,
              impactDir: unitDir,
              impactRadius: 1.35,
              strength: 14,
              hullCount: Math.max(1, hullCount),
              seed: (this.seed ^ (bestPieceId * 2654435761) ^ (this.stepCounter * 97)) >>> 0,
              rebar,
              mode: 'beam',
            });
            fractured.push(fracRes);
            for (const d of fracRes.debris) debris.push(d);
            this.emitSparksAndSlag(bestSolidPoint, bestSolidNormal, 6, 0, debris);

            // Once parked, a core wall or slab can no longer carry structural loads.
            // Its ragged fragments can still cling to nearby standing pieces.
            if (piece.structural || piece.kind === 'slab') {
              const severRes = sim.severPiece(bestPieceId, bestSolidPoint, unitDir);
              sim.fractured[bestPieceId] = 1;
              const filteredPatches = severRes.dynamicPatches.filter((p) => p.index !== bestPieceId);
              damage = mergeDamageResults(damage, {
                ...severRes,
                dynamicPatches: filteredPatches,
              });
              const releasedIds = [bestPieceId, ...filteredPatches.map((p) => p.index)];
              const gDebris = glass.applyHostDestroyed(releasedIds, unitDir);
              for (const d of gDebris) debris.push(d);
            } else {
              const brokenBondIds = sim.markPieceFractured(bestPieceId, false);
              if (brokenBondIds.length > 0) {
                damage = mergeDamageResults(damage, {
                  dynamicPatches: [],
                  brokenBondIds,
                  removedCount: 1,
                  failedElementsCount: 0,
                  yieldingElementsCount: 0,
                  detachedCount: 0,
                  stressSolveMs: 0,
                  wakeVolume: {
                    minX: piece.pos[0] - piece.halfExtents[0] - 1.5,
                    minY: piece.pos[1] - piece.halfExtents[1] - 1.5,
                    minZ: Math.max(0, piece.pos[2] - piece.halfExtents[2] - 1.5),
                    maxX: piece.pos[0] + piece.halfExtents[0] + 1.5,
                    maxY: piece.pos[1] + piece.halfExtents[1] + 1.5,
                    maxZ: piece.pos[2] + piece.halfExtents[2] + 1.5,
                  },
                });
              }
              const gDebris = glass.applyHostDestroyed([bestPieceId], unitDir);
              for (const d of gDebris) debris.push(d);
            }
          } else {
            // Non-fracturable concrete piece (e.g. stair / roof-unit): emit spalling chips
            this.cutCooldown = CONCRETE_CUT_INTERVAL;
            const chips = generateImpactChips(
              bestSolidPoint,
              bestSolidNormal,
              6,
              [0.52, 0.5, 0.48],
              6.5,
              this.seed ^ this.stepCounter,
            );
            for (const c of chips) debris.push(c);
          }
        }
      }

      // Twin-beam plasma sheath heating: heats any standing steel girder/column grazed along the
      // beam cylinder (up to BEAM_PLASMA_RADIUS from the beam axis up to the impact point)
      for (let i = 0; i < pieces.length; i++) {
        if (i === bestPieceId || sim.standing[i] !== 1) continue;
        const p = pieces[i];
        if (p.material !== StructuralMaterialId.Steel) continue;

        const grazing = raySegmentToObbClosest(
          origin,
          unitDir,
          bestSolidT,
          p.pos,
          p.halfExtents,
          bodies[i].quat,
          BEAM_PLASMA_RADIUS,
        );
        if (grazing) {
          // Smooth falloff from intense heating near beam core to warming at outer plasma sheath
          const falloff = Math.max(0.45, 1.0 - (grazing.dist / BEAM_PLASMA_RADIUS) * 0.55);
          heatSteelBody(
            i,
            safeDt * STEEL_HEAT_RATE * falloff,
            grazing.point,
            bestSolidNormal,
            grazing.dist < 0.35,
          );
        }
      }
    } else if (hitGround && bestSolidPoint && bestSolidNormal) {
      hitKind = 'ground';
      hitBodyId = -1;
      this.addOrRefreshScar(bestSolidPoint, bestSolidNormal, 0.85);
      this.emitSparksAndSlag(bestSolidPoint, bestSolidNormal, 5, 1, debris);
      // Emit dark asphalt gravel chips
      for (let i = 0; i < 3; i++) {
        const speed = 2.5 + this.rng() * 5.0;
        debris.push({
          pos: [bestSolidPoint[0], bestSolidPoint[1], bestSolidPoint[2] + 0.08],
          vel: [
            (this.rng() * 2 - 1) * speed * 0.7,
            (this.rng() * 2 - 1) * speed * 0.7,
            2.5 + this.rng() * 4.0,
          ],
          size: 0.05 + this.rng() * 0.06,
          kind: DebrisKind.AsphaltGravel,
          color: [0.16, 0.16, 0.18],
          life: 24,
          heat: 0,
          angSpeed: 5 + this.rng() * 8,
        });
      }
    } else if (firstGlassPoint && firstGlassNormal) {
      hitKind = 'glass';
      hitPoint = firstGlassPoint;
      hitNormal = firstGlassNormal;
      hitBodyId = -1;
    }

    // -----------------------------------------------------------------------
    // 4. Cool scars and steel bodies not heated during this step
    // -----------------------------------------------------------------------
    const coolUpdates = this.cool(safeDt, heatedThisStep);
    for (const u of coolUpdates) {
      heatUpdates.push(u);
    }

    return {
      hitPoint,
      hitNormal,
      hitKind,
      hitBodyId,
      heatUpdates,
      fractured,
      damage,
      debris,
      steelSevered,
    };
  }

  reset(): void {
    this.heat.fill(0);
    this.heatedBodies.clear();
    this.scars.length = 0;
    this.cutCooldown = 0;
    this.stepCounter = 0;
    this.rng = createRng(this.seed);
    this.version++;
  }
}
