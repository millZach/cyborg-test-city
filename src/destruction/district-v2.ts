// Full 10-Building Mixed Steel-Frame + RC District v2 Generator & Fast CPU SweepGridV2 (Milestone 5).
// Coordinate system: Z-up, metres, seconds, tonnes, kN, kPa, dollars. Gravity acts along -Z.

import {
  BodyFlag,
  DebrisKind,
  GLASS_ALL_SECTORS,
  GLASS_SECTOR_COUNT,
  MAX_BODY_BONDS,
  SHAPE_OBB,
  StructuralMaterialId,
  packBodyPaint,
  type BendingProp,
  type BodySpawn,
  type BondSpawn,
  type BuildingArchetype,
  type CarPartKind,
  type DistrictBuildingV2Spec,
  type GlassPaneState,
  type HeroBuildingData,
  type HeroElementKind,
  type HeroPieceMeta,
  type MicroDebrisSpawn,
  type MultiPartCar,
  type Quat,
  type StructuralElement,
  type StructuralNode,
  type Vec3,
} from '../physics/types.ts';
import type { DeformableHeightfield } from '../physics/heightfield.ts';
import type { SweepHit } from '../world/api.ts';
import {
  Facade,
  Kind,
  Material,
  type Building,
  type Carrier,
  type District,
  type MaterialName,
  type Pane,
  type Piece,
  type Prop,
} from '../world/types.ts';
import { HeroBuildingSim } from './hero-building.ts';
import { HeroGlassSystem, glassShardColor, glassShardSize } from './glass.ts';
import { RebarCageStore } from './rebar.ts';
import { buildMassedBuildingV2, liftCoreNode, MASSED_PIECES_DEFAULT, type MassedPieceOptions } from './massed-building.ts';
import { MASSING_UNTRIMMED, planDowntownMassing, type LotMassing, type MassingLot, type MassingTrims } from './massing.ts';
import {
  CAR_AXLE_WELD,
  CAR_PAINT_COUNT,
  CAR_SHELL_WELD,
  CAR_WHEEL_PAINT_ID,
  StreetPropsManager,
  type CarPartMeta,
  type PropPartMeta,
  type StreetPropsBuildResult,
} from './cars-props.ts';

// ---------------------------------------------------------------------------
// Public District v2 Constants
// ---------------------------------------------------------------------------

/** Reserved global body index 0 for the cyborg's zero-lag kinematic GPU proxy. */
export const KINEMATIC_PROXY_BODY_ID = 0;

/**
 * Block grid. The core is the original 3x3 blocks (the same grid as src/world/generate.ts, and for
 * a given seed the same ten buildings, cars and lamps as before the city grew); a ring of 16 outer
 * blocks round it makes the city 5x5 blocks. Blocks are PITCH apart, streets STREET wide, so a
 * block is 44 m square and streets run at x, y = +-29 and +-87.
 */
export const DISTRICT_V2_PITCH = 58;
export const DISTRICT_V2_STREET = 14;
/** Blocks out from the centre block: 1 for the original 3x3 core, 2 for the 5x5 city. */
export const DISTRICT_V2_CORE_RINGS = 1;
export const DISTRICT_V2_RINGS = 2;
/** Half the side of the square a city of `rings` sits in: the outer block edge plus a 6 m apron. */
export function districtV2ExtentOf(rings: number): number {
  return rings * DISTRICT_V2_PITCH + DISTRICT_V2_PITCH * 0.5 - DISTRICT_V2_STREET * 0.5 + 6;
}
/** The original 3x3 core: 86 m. */
export const DISTRICT_V2_CORE_EXTENT = districtV2ExtentOf(DISTRICT_V2_CORE_RINGS);
/** The whole 5x5 city: 144 m. */
export const DISTRICT_V2_EXTENT = districtV2ExtentOf(DISTRICT_V2_RINGS);
export const DISTRICT_V2_STOREY_HEIGHT = 3.6;

/**
 * Deformable heightfield half-extent (metres) and grid side. It covers the city plus the 26 m
 * margin the 3x3 core had (112 against 86): [-170, +170] m at 384x384 is 0.888 m a cell, as fine
 * as the old 0.878 m (224 m at 256x256), so craters keep their shape out to the outer blocks.
 */
export const DISTRICT_V2_HEIGHTFIELD_EXTENT = DISTRICT_V2_EXTENT + 26;
export const DISTRICT_V2_HEIGHTFIELD_RES = 384;

/**
 * GPU solver capacity for the whole city. The Downtown city stands at 26,317 bodies and 57,714 bonds
 * (seed 7). Bodies only grow in a session (every chunk and fragment takes a new slot), so the cap
 * is not the budget: the frame time is. On the RTX 5070 Laptop the in-turn heavy session
 * (tools/worst-case.mjs heavy: three tall buildings, then the worst case) grew the city by about
 * 7,700 bodies at its peak and held 60 fps at the median and p95; heavier sessions slip past
 * 16.7 ms well before the cap (shapes-polish.result.md). Fracture stops 256 slots short of the cap
 * and ground breaks 2,500 short, so the standing set must leave the session's growth and that
 * headroom free. Bonds are only uploaded at load and reset, and their passes run over the bonds
 * there are, so the bond cap only needs margin over the standing set.
 */
export const DISTRICT_V2_MAX_BODIES = 40_960;
export const DISTRICT_V2_MAX_BONDS = 81_920;

/** Where a run starts: the north end of the core's west street, looking south down it (as before the city grew). */
export const DISTRICT_V2_START = { x: -DISTRICT_V2_PITCH * 0.5, y: DISTRICT_V2_CORE_EXTENT + 34, yaw: -Math.PI / 2 } as const;
const BAY_SPACING = 6.0;
const BRICK_TONE_START = 3;
const FACADE_TONE_COUNT = 6;

// ---------------------------------------------------------------------------
// Deterministic PRNG & Math Helpers
// ---------------------------------------------------------------------------

function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hash2(a: number, b: number): number {
  let h = Math.imul(a | 0, 374761393) ^ Math.imul(b | 0, 668265263);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return (h ^ (h >>> 16)) >>> 0;
}

function pickInt(rng: () => number, lo: number, hi: number): number {
  return lo + Math.floor(rng() * (hi - lo + 1));
}

function shuffle<T>(rng: () => number, list: T[]): T[] {
  const out = [...list];
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

const IDENTITY_QUAT: Quat = [0, 0, 0, 1];

function quatFromAxisY(angleRad: number): Quat {
  const half = angleRad * 0.5;
  return [0, Math.sin(half), 0, Math.cos(half)];
}

function quatFromAxisZ(angleRad: number): Quat {
  const half = angleRad * 0.5;
  return [0, 0, Math.sin(half), Math.cos(half)];
}

function quatConj(q: Quat): Quat {
  return [-q[0], -q[1], -q[2], q[3]];
}

function quatMul(a: Quat, b: Quat): Quat {
  const [ax, ay, az, aw] = a;
  const [bx, by, bz, bw] = b;
  const x = aw * bx + ax * bw + ay * bz - az * by;
  const y = aw * by - ax * bz + ay * bw + az * bx;
  const z = aw * bz + ax * by - ay * bx + az * bw;
  const w = aw * bw - ax * bx - ay * by - az * bz;
  const len = Math.hypot(x, y, z, w) || 1;
  return [x / len, y / len, z / len, w / len];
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
  return rotateVecByQuat(v, quatConj(q));
}

function rotateXY(local: Vec3, yaw: number): Vec3 {
  const c = Math.cos(yaw);
  const s = Math.sin(yaw);
  return [local[0] * c - local[1] * s, local[0] * s + local[1] * c, local[2]];
}

function add3(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

function sub3(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function normalize3(v: Vec3, fallback: Vec3 = [0, 0, 1]): Vec3 {
  const len = Math.hypot(v[0], v[1], v[2]);
  if (len < 1e-8) return [fallback[0], fallback[1], fallback[2]];
  return [v[0] / len, v[1] / len, v[2] / len];
}

function popcount12(mask: number): number {
  let m = mask & GLASS_ALL_SECTORS;
  let count = 0;
  while (m !== 0) {
    m &= m - 1;
    count++;
  }
  return count;
}

// ---------------------------------------------------------------------------
// Generalized Multi-Bay 3-Stage Glass System (extends HeroGlassSystem)
// ---------------------------------------------------------------------------

const EMPTY_HERO_DATA: HeroBuildingData = {
  storeys: 0,
  storeyHeight: DISTRICT_V2_STOREY_HEIGHT,
  footprint: [0, 0],
  center: [0, 0],
  bodies: [],
  bonds: [],
  pieces: [],
  nodes: [],
  elements: [],
  bodyToBonds: [],
  totalMass: 0,
};

/**
 * Per-building 3-stage procedural glass system supporting arbitrary [2..3, 2..3] bay footprints
 * and both steel-frame curtain walls and RC ribbon/punched windows.
 * Extends HeroGlassSystem so all M3 shockwave, distortion, ray-punch, count, and reset
 * methods work identically while host-body mapping accurately tracks each building's own panels.
 */
export class DistrictGlassSystem extends HeroGlassSystem {
  private readonly v2HostToPanes = new Map<number, number[]>();
  private readonly v2Seed: number;
  private v2Rng: () => number;

  constructor(
    hero: HeroBuildingData,
    bays: [number, number],
    archetype: BuildingArchetype,
    facadeTone: number,
    seed = 2026,
  ) {
    super(
      {
        ...EMPTY_HERO_DATA,
        storeyHeight: hero.storeyHeight,
        footprint: hero.footprint,
        center: hero.center,
      },
      seed,
    );
    this.v2Seed = seed >>> 0;
    this.v2Rng = createRng(this.v2Seed ^ 0x9e3779b9);
    this.buildDistrictPanes(hero, bays, archetype, facadeTone);
  }

  private buildDistrictPanes(
    hero: HeroBuildingData,
    bays: [number, number],
    archetype: BuildingArchetype,
    facadeTone: number,
  ): void {
    const [nx, ny] = bays;
    const { storeys, storeyHeight: H, center, pieces } = hero;
    const [cx, cy] = center;

    const gx = Array.from({ length: nx + 1 }, (_, i) => (i - nx * 0.5) * BAY_SPACING);
    const gy = Array.from({ length: ny + 1 }, (_, j) => (j - ny * 0.5) * BAY_SPACING);
    const halfX = (nx * BAY_SPACING) * 0.5;
    const halfY = (ny * BAY_SPACING) * 0.5;
    const glassOffsetX = halfX + 0.28;
    const glassOffsetY = halfY + 0.28;

    const hostsByStorey: number[][] = Array.from({ length: storeys }, () => []);
    for (let i = 0; i < pieces.length; i++) {
      const p = pieces[i];
      if (p.storey < 0 || p.storey >= storeys) continue;
      if (p.kind === 'facade' || p.kind === 'steel-girder' || p.kind === 'steel-column') {
        hostsByStorey[p.storey].push(i);
      }
    }

    const linkHost = (bodyId: number, paneIdx: number): void => {
      if (bodyId < 0) return;
      let list = this.v2HostToPanes.get(bodyId);
      if (!list) {
        list = [];
        this.v2HostToPanes.set(bodyId, list);
      }
      if (!list.includes(paneIdx)) {
        list.push(paneIdx);
      }
    };

    // Archetype-specific window band:
    // - steel-frame: tall panoramic curtain wall (z0 + 0.16 .. z1 - 0.60)
    // - rc-concrete (concrete tone): ribbon windows (z0 + 0.98 .. z1 - 0.62)
    // - rc-concrete (brick tone >= 3): punched windows inset cleanly inside brick bays
    const isCurtain = archetype === 'steel-frame';
    const isPunched = archetype === 'rc-concrete' && facadeTone >= BRICK_TONE_START;

    const winBottomOffset = isCurtain ? 0.18 : 0.98;
    const winTopOffset = isCurtain ? H - 0.62 : H - 0.64;
    const winCenterOffset = (winBottomOffset + winTopOffset) * 0.5;
    const winHalfHeight = Math.max(0.25, (winTopOffset - winBottomOffset) * 0.5 - 0.015);

    const panesPerBay = 2;
    const baySpan = isPunched ? 4.4 : 5.44;
    const paneStep = baySpan / panesPerBay;
    const paneHalfWidth = paneStep * 0.5 - (isPunched ? 0.16 : 0.02);

    const faces: Array<{
      axis: 'x' | 'y';
      sign: -1 | 1;
      normal: Vec3;
      right: Vec3;
      up: Vec3;
      bayCount: number;
      coords: number[];
      offset: number;
    }> = [
      { axis: 'y', sign: -1, normal: [0, -1, 0], right: [1, 0, 0], up: [0, 0, 1], bayCount: nx, coords: gx, offset: glassOffsetY }, // South
      { axis: 'y', sign: 1, normal: [0, 1, 0], right: [-1, 0, 0], up: [0, 0, 1], bayCount: nx, coords: gx, offset: glassOffsetY }, // North
      { axis: 'x', sign: -1, normal: [-1, 0, 0], right: [0, -1, 0], up: [0, 0, 1], bayCount: ny, coords: gy, offset: glassOffsetX }, // West
      { axis: 'x', sign: 1, normal: [1, 0, 0], right: [0, 1, 0], up: [0, 0, 1], bayCount: ny, coords: gy, offset: glassOffsetX }, // East
    ];

    let paneId = 0;

    if (hero.faces) {
      // a height-map building: two panes on every exposed bay of every storey, hung from that bay's panels
      for (const f of hero.faces) {
        const zCenter = f.storey * H + winCenterOffset;
        const n: Vec3 = [f.normal[0], f.normal[1], 0];
        const right: Vec3 = [-f.normal[1], f.normal[0], 0];
        for (let sub = 0; sub < panesPerBay; sub++) {
          const along = -baySpan * 0.5 + (sub + 0.5) * paneStep;
          const pos: Vec3 = [f.x + n[0] * 0.28 + right[0] * along, f.y + n[1] * 0.28 + right[1] * along, zCenter];
          let host = -1;
          let hostD2 = Infinity;
          for (const bid of f.facades) {
            const p = pieces[bid];
            const d2 = (p.pos[0] - pos[0]) ** 2 + (p.pos[1] - pos[1]) ** 2 + (p.pos[2] - pos[2]) ** 2;
            if (d2 < hostD2) { hostD2 = d2; host = bid; }
          }
          if (host < 0) host = f.girder;
          this.panes.push({
            id: paneId,
            pos,
            normal: n,
            right,
            up: [0, 0, 1],
            halfWidth: paneHalfWidth,
            halfHeight: winHalfHeight,
            storey: f.storey,
            hostBodyId: host,
            stress: 0,
            impactU: 0,
            impactV: 0,
            sectorMask: GLASS_ALL_SECTORS,
            stage: 'intact',
          });
          linkHost(host, paneId);
          if (f.girder >= 0 && f.girder !== host) linkHost(f.girder, paneId);
          paneId++;
        }
      }
      this.version++;
      return;
    }

    for (let s = 0; s < storeys; s++) {
      const zCenter = s * H + winCenterOffset;
      const candidates = hostsByStorey[s];

      for (const face of faces) {
        for (let bay = 0; bay < face.bayCount; bay++) {
          const bayMid = (face.coords[bay] + face.coords[bay + 1]) * 0.5;

          for (let sub = 0; sub < panesPerBay; sub++) {
            const subOffset = -baySpan * 0.5 + (sub + 0.5) * paneStep;
            const along = bayMid + subOffset;

            const pos: Vec3 =
              face.axis === 'y'
                ? [cx + along, cy + face.sign * face.offset, zCenter]
                : [cx + face.sign * face.offset, cy + along, zCenter];

            let bestHostId = -1;
            let bestHostDist2 = Infinity;
            let nearestGirderId = -1;
            let nearestGirderDist2 = Infinity;

            for (const bid of candidates) {
              const p = pieces[bid];
              const dx = p.pos[0] - pos[0];
              const dy = p.pos[1] - pos[1];
              const dz = p.pos[2] - pos[2];
              const d2 = dx * dx + dy * dy + dz * dz;
              if (p.kind === 'facade') {
                if (d2 < bestHostDist2) {
                  bestHostDist2 = d2;
                  bestHostId = bid;
                }
              } else if (p.kind === 'steel-girder') {
                if (d2 < nearestGirderDist2) {
                  nearestGirderDist2 = d2;
                  nearestGirderId = bid;
                }
              }
            }

            if (bestHostId < 0) {
              bestHostId = nearestGirderId;
            }

            const pane: GlassPaneState = {
              id: paneId,
              pos,
              normal: [face.normal[0], face.normal[1], face.normal[2]],
              right: [face.right[0], face.right[1], face.right[2]],
              up: [face.up[0], face.up[1], face.up[2]],
              halfWidth: paneHalfWidth,
              halfHeight: winHalfHeight,
              storey: s,
              hostBodyId: bestHostId,
              stress: 0,
              impactU: 0,
              impactV: 0,
              sectorMask: GLASS_ALL_SECTORS,
              stage: 'intact',
            };

            this.panes.push(pane);
            linkHost(bestHostId, paneId);
            if (nearestGirderId >= 0 && nearestGirderDist2 < 14.0) {
              linkHost(nearestGirderId, paneId);
            }
            paneId++;
          }
        }
      }
    }

    this.version++;
  }

  private emitShards(
    pane: GlassPaneState,
    count: number,
    pushDir: Vec3,
    speedMin: number,
    speedMax: number,
    out: MicroDebrisSpawn[],
  ): void {
    const pLen = Math.hypot(pushDir[0], pushDir[1], pushDir[2]);
    const px = pLen > 1e-5 ? pushDir[0] / pLen : pane.normal[0];
    const py = pLen > 1e-5 ? pushDir[1] / pLen : pane.normal[1];
    const pz = pLen > 1e-5 ? pushDir[2] / pLen : pane.normal[2];

    for (let i = 0; i < count; i++) {
      const u = (this.v2Rng() * 2 - 1) * 0.9;
      const v = (this.v2Rng() * 2 - 1) * 0.9;
      const offW = u * pane.halfWidth;
      const offH = v * pane.halfHeight;
      const nudge = 0.04 + this.v2Rng() * 0.08;
      const speed = speedMin + this.v2Rng() * (speedMax - speedMin);
      const spread = 0.42;
      const tint = this.v2Rng();
      out.push({
        pos: [
          pane.pos[0] + pane.right[0] * offW + pane.up[0] * offH + pane.normal[0] * nudge,
          pane.pos[1] + pane.right[1] * offW + pane.up[1] * offH + pane.normal[1] * nudge,
          pane.pos[2] + pane.right[2] * offW + pane.up[2] * offH + pane.normal[2] * nudge,
        ],
        vel: [
          (px + (this.v2Rng() * 2 - 1) * spread) * speed,
          (py + (this.v2Rng() * 2 - 1) * spread) * speed,
          (pz + (this.v2Rng() * 2 - 1) * spread) * speed + (this.v2Rng() * 1.2 - 0.35),
        ],
        size: glassShardSize(this.v2Rng()),
        kind: DebrisKind.GlassShard,
        color: glassShardColor(tint),
        life: 10 + this.v2Rng() * 8,
        heat: 0,
        angSpeed: 6 + this.v2Rng() * 13,
      });
    }
  }

  override applyHostDestroyed(bodyIds: Iterable<number>, pushDir?: Vec3): MicroDebrisSpawn[] {
    const debris: MicroDebrisSpawn[] = [];
    const affected = new Set<number>();

    for (const bid of bodyIds) {
      const list = this.v2HostToPanes.get(bid);
      if (!list) continue;
      for (const idx of list) affected.add(idx);
    }

    let changed = false;
    for (const idx of affected) {
      const pane = this.panes[idx];
      if (!pane || pane.stage === 'broken') continue;
      const remaining = popcount12(pane.sectorMask);
      pane.sectorMask = 0;
      pane.stage = 'broken';
      pane.stress = 1.0;
      changed = true;

      const dir: Vec3 = pushDir
        ? [pushDir[0] * 0.65 + pane.normal[0] * 0.35, pushDir[1] * 0.65 + pane.normal[1] * 0.35, pushDir[2] * 0.65 - 0.35]
        : [pane.normal[0] * 0.65, pane.normal[1] * 0.65, -0.6];
      const shardCount = Math.max(4, Math.round((remaining / GLASS_SECTOR_COUNT) * 14));
      this.emitShards(pane, shardCount, dir, 2.2, 6.2, debris);
    }

    if (changed) this.version++;
    return debris;
  }

  /** Shatter a specific local pane immediately (e.g., direct ram/tube or delayed pressure wave). */
  shatterPane(localPaneIdx: number, pushDir?: Vec3): MicroDebrisSpawn[] {
    const pane = this.panes[localPaneIdx];
    if (!pane || pane.stage === 'broken') return [];
    const remaining = popcount12(pane.sectorMask);
    pane.sectorMask = 0;
    pane.stage = 'broken';
    pane.stress = 1.0;
    this.version++;
    const debris: MicroDebrisSpawn[] = [];
    const dir: Vec3 = pushDir ?? [pane.normal[0], pane.normal[1], 0.15];
    this.emitShards(pane, Math.max(4, Math.round((remaining / GLASS_SECTOR_COUNT) * 14)), dir, 4.0, 10.5, debris);
    return debris;
  }

  override reset(): void {
    this.v2Rng = createRng(this.v2Seed ^ 0x9e3779b9);
    super.reset();
  }
}

// ---------------------------------------------------------------------------
// Generalized Multi-Bay Steel-Frame & RC-Concrete Building Generator
// ---------------------------------------------------------------------------

/**
 * Generates a complete, structurally calibrated 6-DOF building of any bay size
 * ([2,2], [2,3], [3,2], [3,3]) and height (6..20 storeys), supporting both
 * 'steel-frame' (curtain wall + ductile steel skeleton) and 'rc-concrete'
 * (reinforced concrete columns/spandrels with rebar + brick/concrete facade tones).
 *
 * Uses exact 16-node-per-floor stride (`iz * 16 + iy * 4 + ix`) with unused slots
 * marked `fixed: true, mass: 0` so `HeroBuildingSim` (including `applyImpactOverload`)
 * works natively with zero extra DOFs in the 6-DOF stiffness matrix.
 */
export function buildDistrictBuildingV2(spec: DistrictBuildingV2Spec): HeroBuildingData {
  const storeys = Math.max(2, Math.floor(spec.storeys));
  const [nx, ny] = spec.bays;
  const [cx, cy] = spec.center;
  const H = DISTRICT_V2_STOREY_HEIGHT;
  const isSteel = spec.archetype === 'steel-frame';
  const isBrick = !isSteel && spec.facadeTone >= BRICK_TONE_START;

  const gx = Array.from({ length: nx + 1 }, (_, i) => (i - nx * 0.5) * BAY_SPACING);
  const gy = Array.from({ length: ny + 1 }, (_, j) => (j - ny * 0.5) * BAY_SPACING);
  const halfX = (nx * BAY_SPACING) * 0.5;
  const halfY = (ny * BAY_SPACING) * 0.5;

  // 1. Structural nodes with exact 16-node/floor stride for HeroBuildingSim compatibility
  const nodes: StructuralNode[] = [];
  const nodeId = (ix: number, iy: number, iz: number): number => iz * 16 + iy * 4 + ix;
  for (let iz = 0; iz <= storeys; iz++) {
    const z = iz * H;
    for (let iy = 0; iy < 4; iy++) {
      for (let ix = 0; ix < 4; ix++) {
        const active = ix <= nx && iy <= ny;
        nodes.push({
          id: nodeId(ix, iy, iz),
          pos: active ? [cx + gx[ix], cy + gy[iy], z] : [cx, cy, 0],
          fixed: !active || iz === 0,
          mass: 0,
          bodies: [],
        });
      }
    }
  }

  const bodies: BodySpawn[] = [];
  const pieces: HeroPieceMeta[] = [];
  const pieceQuats: Quat[] = [];
  const elements: StructuralElement[] = [];
  let totalMass = 0;

  function addPiece(p: {
    kind: HeroElementKind;
    material: StructuralMaterialId;
    storey: number;
    structural: boolean;
    dynamicMass: number;
    pos: Vec3;
    halfExtents: Vec3;
    quat?: Quat;
    flags: number;
    nodeIds: number[];
    hasRebar: boolean;
    friction?: number;
    restitution?: number;
  }): number {
    const bodyId = bodies.length;
    const quat = p.quat ?? IDENTITY_QUAT;
    const staticFlags = (p.flags | BodyFlag.Static) >>> 0;

    bodies.push({
      pos: [p.pos[0], p.pos[1], p.pos[2]],
      quat: [quat[0], quat[1], quat[2], quat[3]],
      halfExtents: [p.halfExtents[0], p.halfExtents[1], p.halfExtents[2]],
      mass: 0, // Static while standing (0 jelly sag, 0 idle GPU cost)
      shapeId: SHAPE_OBB,
      friction: p.friction ?? 0.62,
      restitution: p.restitution ?? 0.06,
      flags: staticFlags,
    });

    pieces.push({
      bodyId,
      kind: p.kind,
      material: p.material,
      storey: p.storey,
      structural: p.structural,
      dynamicMass: p.dynamicMass,
      halfExtents: [p.halfExtents[0], p.halfExtents[1], p.halfExtents[2]],
      pos: [p.pos[0], p.pos[1], p.pos[2]],
      shapeId: SHAPE_OBB,
      flags: p.flags >>> 0,
      nodeIds: [...p.nodeIds],
      elementId: -1,
      hasRebar: p.hasRebar,
    });
    pieceQuats.push(quat);
    totalMass += p.dynamicMass;

    if (p.nodeIds.length > 0) {
      const share = p.dynamicMass / p.nodeIds.length;
      for (const nid of p.nodeIds) {
        nodes[nid].mass += share;
        nodes[nid].bodies.push(bodyId);
      }
    }
    return bodyId;
  }

  function addElement(e: Omit<StructuralElement, 'id' | 'bondIds' | 'alive'>): number {
    const id = elements.length;
    elements.push({ ...e, id, bondIds: [], alive: true });
    if (e.bodyId >= 0) {
      pieces[e.bodyId].elementId = id;
    }
    return id;
  }

  // Indexing tables for clean bond assembly
  const colBody = new Map<string, number>();
  const girderXBody = new Map<string, number>();
  const girderYBody = new Map<string, number>();
  const coreBody = new Map<string, number>();
  const storeySlabs: Array<Array<{ bodyId: number; x: number; y: number; hx: number; hy: number; supportTargets: number[] }>> =
    Array.from({ length: storeys }, () => []);
  const facadeLowerX = new Map<string, number>();
  const facadeUpperX = new Map<string, number>();
  const facadeLowerY = new Map<string, number>();
  const facadeUpperY = new Map<string, number>();
  const cornerMullion = new Map<string, number>();
  const stairLinks: Array<{ bodyId: number; targets: number[] }> = [];
  const partitionMeta: Array<{ bodyId: number; storey: number; x: number; y: number }> = [];

  const facadeFlagsPainted = packBodyPaint(BodyFlag.Facade, spec.facadeTone);
  const facadeMat = isBrick ? StructuralMaterialId.Brick : StructuralMaterialId.Concrete;
  const rcConcreteColFlags = packBodyPaint(BodyFlag.Concrete | BodyFlag.Rebar, spec.facadeTone);
  const coreFlags = (BodyFlag.Concrete | BodyFlag.Core | BodyFlag.Rebar) >>> 0;
  const slabFlags = (BodyFlag.Concrete | BodyFlag.Rebar) >>> 0;

  // Core geometry half-widths (centered at cx, cy)
  const coreHalfX = nx === 3 ? 3.0 : 1.5;
  const coreHalfY = ny === 3 ? 3.0 : 1.5;

  for (let s = 0; s < storeys; s++) {
    const z0 = s * H;
    const z1 = (s + 1) * H;
    const izTop = s + 1;
    const storeysAbove = storeys - s;

    // -----------------------------------------------------------------------
    // 1. Perimeter Columns (Steel H-Columns or Reinforced Concrete Columns)
    // -----------------------------------------------------------------------
    // Height-scaled tapered column sections so 6..20 storey towers stay around 0.15..0.48 initial util,
    // while losing the core + mid-side columns decisively crushes the 4 surviving corner columns!
    const colAreaSteel = 0.010 + storeysAbove * 0.00085;
    const colISteel = colAreaSteel * 0.034;
    const colWSteel = colAreaSteel * 0.155;
    const colJSteel = colAreaSteel * 0.0064;
    const colMassSteel = 0.95 + Math.min(0.75, storeysAbove * 0.038);

    const colAreaRC = 0.22 + storeysAbove * 0.013; // 0.23..0.48 m^2 RC column
    const colIRC = colAreaRC * 0.034;
    const colWRC = colAreaRC * 0.112;
    const colJRC = colAreaRC * 0.022;
    const colMassRC = 2.4 + Math.min(1.6, storeysAbove * 0.075);

    const colHalfXY = isSteel ? 0.225 : 0.31;

    for (let iy = 0; iy <= ny; iy++) {
      for (let ix = 0; ix <= nx; ix++) {
        const isPerimeter = ix === 0 || ix === nx || iy === 0 || iy === ny;
        if (!isPerimeter) continue;

        const nBot = nodeId(ix, iy, s);
        const nTop = nodeId(ix, iy, izTop);
        const bid = addPiece({
          kind: 'steel-column',
          material: isSteel ? StructuralMaterialId.Steel : StructuralMaterialId.Concrete,
          storey: s,
          structural: true,
          dynamicMass: isSteel ? colMassSteel : colMassRC,
          pos: [cx + gx[ix], cy + gy[iy], z0 + 1.67],
          halfExtents: [colHalfXY, colHalfXY, 1.665],
          flags: isSteel ? BodyFlag.Steel : rcConcreteColFlags,
          nodeIds: [nTop],
          hasRebar: !isSteel,
          friction: isSteel ? 0.55 : 0.7,
        });
        colBody.set(`${ix},${iy},${s}`, bid);

        addElement({
          nodeA: nBot,
          nodeB: nTop,
          material: isSteel ? StructuralMaterialId.Steel : StructuralMaterialId.Concrete,
          area: isSteel ? colAreaSteel : colAreaRC,
          Iy: isSteel ? colISteel : colIRC,
          Iz: isSteel ? colISteel : colIRC,
          J: isSteel ? colJSteel : colJRC,
          Wy: isSteel ? colWSteel : colWRC,
          Wz: isSteel ? colWSteel : colWRC,
          bodyId: bid,
          kind: 'steel-column',
          storey: s,
        });
      }
    }

    // -----------------------------------------------------------------------
    // 2. Horizontal Girders / Spandrel Beams (Steel I-Beams or RC Beams)
    // -----------------------------------------------------------------------
    // Steel W16x40 or cracked-section ACI 318 RC spandrel beam:
    // low intact utilization (< 0.48 even at 20 storeys) while cleanly failing in cantilever!
    const girderZ = z1 - 0.48;
    const girderProps = isSteel
      ? {
          material: StructuralMaterialId.Steel,
          area: 0.0082,
          Iy: 0.00021,
          Iz: 0.000025,
          J: 0.000009,
          Wy: 0.00098,
          Wz: 0.00018,
          mass: 0.82,
          halfThick: 0.15,
          halfH: 0.22,
          flags: BodyFlag.Steel,
          hasRebar: false,
          friction: 0.55,
        }
      : {
          material: StructuralMaterialId.Concrete,
          area: 0.22,
          // ACI 318 cracked flexural stiffness (0.30 Ig) with reinforced steel tension section modulus Wy
          Iy: 0.00145,
          Iz: 0.0008,
          J: 0.0004,
          Wy: 0.026,
          Wz: 0.016,
          mass: 1.55,
          halfThick: 0.19,
          halfH: 0.22,
          flags: rcConcreteColFlags,
          hasRebar: true,
          friction: 0.7,
        };

    // X-Girders
    for (let iy = 0; iy <= ny; iy++) {
      for (let ix = 0; ix < nx; ix++) {
        // Skip interior core wall spans on [3,3] and [3,2]
        if (nx === 3 && ny === 3 && ix === 1 && (iy === 1 || iy === 2)) continue;
        if (nx === 3 && ny === 2 && ix === 1 && iy === 1) continue;

        const nA = nodeId(ix, iy, izTop);
        const nB = nodeId(ix + 1, iy, izTop);

        // Trim beam end cleanly where it meets a 3 m wide core shaft (when nx === 2)
        let xStart = gx[ix] + colHalfXY + 0.02;
        let xEnd = gx[ix + 1] - colHalfXY - 0.02;
        const hitsCoreLineY =
          (ny === 2 && iy === 1) || (ny === 3 && (iy === 1 || iy === 2));
        if (nx === 2 && hitsCoreLineY) {
          if (ix === 0) xEnd = -coreHalfX - 0.20;
          if (ix === 1) xStart = coreHalfX + 0.20;
        }
        const halfLen = Math.max(0.8, (xEnd - xStart) * 0.5);
        const xMid = cx + (xStart + xEnd) * 0.5;

        const bid = addPiece({
          kind: 'steel-girder',
          material: girderProps.material,
          storey: s,
          structural: true,
          dynamicMass: girderProps.mass * (halfLen / 2.75),
          pos: [xMid, cy + gy[iy], girderZ],
          halfExtents: [halfLen, girderProps.halfThick, girderProps.halfH],
          flags: girderProps.flags,
          nodeIds: [nA, nB],
          hasRebar: girderProps.hasRebar,
          friction: girderProps.friction,
        });
        girderXBody.set(`${ix},${iy},${s}`, bid);

        addElement({
          nodeA: nA,
          nodeB: nB,
          material: girderProps.material,
          area: girderProps.area,
          Iy: girderProps.Iy,
          Iz: girderProps.Iz,
          J: girderProps.J,
          Wy: girderProps.Wy,
          Wz: girderProps.Wz,
          bodyId: bid,
          kind: 'steel-girder',
          storey: s,
        });
      }
    }

    // Y-Girders
    for (let ix = 0; ix <= nx; ix++) {
      for (let iy = 0; iy < ny; iy++) {
        // Skip interior core wall spans on [3,3] and [2,3]
        if (nx === 3 && ny === 3 && iy === 1 && (ix === 1 || ix === 2)) continue;
        if (nx === 2 && ny === 3 && iy === 1 && ix === 1) continue;

        const nA = nodeId(ix, iy, izTop);
        const nB = nodeId(ix, iy + 1, izTop);

        let yStart = gy[iy] + colHalfXY + 0.02;
        let yEnd = gy[iy + 1] - colHalfXY - 0.02;
        const hitsCoreLineX =
          (nx === 2 && ix === 1) || (nx === 3 && (ix === 1 || ix === 2));
        if (ny === 2 && hitsCoreLineX) {
          if (iy === 0) yEnd = -coreHalfY - 0.20;
          if (iy === 1) yStart = coreHalfY + 0.20;
        }
        const halfLen = Math.max(0.8, (yEnd - yStart) * 0.5);
        const yMid = cy + (yStart + yEnd) * 0.5;

        const bid = addPiece({
          kind: 'steel-girder',
          material: girderProps.material,
          storey: s,
          structural: true,
          dynamicMass: girderProps.mass * (halfLen / 2.75),
          pos: [cx + gx[ix], yMid, girderZ],
          halfExtents: [girderProps.halfThick, halfLen, girderProps.halfH],
          flags: girderProps.flags,
          nodeIds: [nA, nB],
          hasRebar: girderProps.hasRebar,
          friction: girderProps.friction,
        });
        girderYBody.set(`${ix},${iy},${s}`, bid);

        addElement({
          nodeA: nA,
          nodeB: nB,
          material: girderProps.material,
          area: girderProps.area,
          Iy: girderProps.Iy,
          Iz: girderProps.Iz,
          J: girderProps.J,
          Wy: girderProps.Wy,
          Wz: girderProps.Wz,
          bodyId: bid,
          kind: 'steel-girder',
          storey: s,
        });
      }
    }

    // -----------------------------------------------------------------------
    // 3. Central RC Shear Core + Interior Concrete Stairs
    // -----------------------------------------------------------------------
    if (nx === 3 && ny === 3) {
      // Full 6m x 6m central lift core (identical proven topology to hero-building.ts)
      const c00 = nodeId(1, 1, s), c10 = nodeId(2, 1, s), c01 = nodeId(1, 2, s), c11 = nodeId(2, 2, s);
      const t00 = nodeId(1, 1, izTop), t10 = nodeId(2, 1, izTop), t01 = nodeId(1, 2, izTop), t11 = nodeId(2, 2, izTop);

      const corePiers: Array<{ tag: string; pos: Vec3; half: Vec3; mass: number; nBot: number; nTop: number; area: number }> = [
        { tag: 'SL', pos: [cx - 1.595, cy - 3.0, z0 + 1.67], half: [1.585, 0.19, 1.665], mass: 7.4, nBot: c00, nTop: t00, area: 0.92 },
        { tag: 'SR', pos: [cx + 1.595, cy - 3.0, z0 + 1.67], half: [1.585, 0.19, 1.665], mass: 7.4, nBot: c10, nTop: t10, area: 0.92 },
        { tag: 'WS', pos: [cx - 3.0, cy - 1.405, z0 + 1.67], half: [0.19, 1.395, 1.665], mass: 6.5, nBot: c00, nTop: t00, area: 0.88 },
        { tag: 'WN', pos: [cx - 3.0, cy + 1.405, z0 + 1.67], half: [0.19, 1.395, 1.665], mass: 6.5, nBot: c01, nTop: t01, area: 0.88 },
        { tag: 'ES', pos: [cx + 3.0, cy - 1.405, z0 + 1.67], half: [0.19, 1.395, 1.665], mass: 6.5, nBot: c10, nTop: t10, area: 0.88 },
        { tag: 'EN', pos: [cx + 3.0, cy + 1.405, z0 + 1.67], half: [0.19, 1.395, 1.665], mass: 6.5, nBot: c11, nTop: t11, area: 0.88 },
        { tag: 'NL', pos: [cx - 2.14, cy + 3.0, z0 + 1.67], half: [1.04, 0.19, 1.665], mass: 5.0, nBot: c01, nTop: t01, area: 0.80 },
        { tag: 'NR', pos: [cx + 2.14, cy + 3.0, z0 + 1.67], half: [1.04, 0.19, 1.665], mass: 5.0, nBot: c11, nTop: t11, area: 0.80 },
      ];
      for (const cp of corePiers) {
        const bid = addPiece({
          kind: 'core-wall',
          material: StructuralMaterialId.Concrete,
          storey: s,
          structural: true,
          dynamicMass: cp.mass,
          pos: cp.pos,
          halfExtents: cp.half,
          flags: coreFlags,
          nodeIds: [cp.nTop],
          hasRebar: true,
          friction: 0.72,
        });
        coreBody.set(`${cp.tag},${s}`, bid);
        addElement({
          nodeA: cp.nBot,
          nodeB: cp.nTop,
          material: StructuralMaterialId.Concrete,
          area: cp.area,
          Iy: 0.55,
          Iz: 0.55,
          J: 0.16,
          Wy: 0.68,
          Wz: 0.68,
          bodyId: bid,
          kind: 'core-wall',
          storey: s,
        });
      }

      const lintelBid = addPiece({
        kind: 'core-wall',
        material: StructuralMaterialId.Concrete,
        storey: s,
        structural: true,
        dynamicMass: 1.9,
        pos: [cx, cy + 3.0, z0 + 2.8675],
        halfExtents: [1.08, 0.19, 0.4675],
        flags: coreFlags,
        nodeIds: [t01, t11],
        hasRebar: true,
        friction: 0.72,
      });
      coreBody.set(`NH,${s}`, lintelBid);
      addElement({
        nodeA: t01,
        nodeB: t11,
        material: StructuralMaterialId.Concrete,
        area: 0.36,
        Iy: 0.028,
        Iz: 0.012,
        J: 0.01,
        Wy: 0.06,
        Wz: 0.04,
        bodyId: lintelBid,
        kind: 'core-wall',
        storey: s,
      });

      for (const [na, nb] of [[t00, t10], [t00, t01], [t10, t11]] as Array<[number, number]>) {
        addElement({
          nodeA: na,
          nodeB: nb,
          material: StructuralMaterialId.Concrete,
          area: 0.45,
          Iy: 0.045,
          Iz: 0.018,
          J: 0.015,
          Wy: 0.085,
          Wz: 0.055,
          bodyId: -1,
          kind: 'core-wall',
          storey: s,
        });
      }

      // 2 Interior concrete stair pieces (landing + sloped flight)
      const landingBid = addPiece({
        kind: 'core-stair',
        material: StructuralMaterialId.Concrete,
        storey: s,
        structural: false,
        dynamicMass: 1.6,
        pos: [cx - 2.05, cy - 1.55, z0 + 1.8],
        halfExtents: [0.65, 1.15, 0.1],
        flags: coreFlags,
        nodeIds: [t00],
        hasRebar: true,
        friction: 0.7,
      });
      const flightBid = addPiece({
        kind: 'core-stair',
        material: StructuralMaterialId.Concrete,
        storey: s,
        structural: false,
        dynamicMass: 1.5,
        pos: [cx + 0.3, cy - 1.55, z0 + 1.78],
        halfExtents: [1.55, 0.65, 0.1],
        quat: quatFromAxisY(0.4636),
        flags: coreFlags,
        nodeIds: [t00, t10],
        hasRebar: true,
        friction: 0.7,
      });
      stairLinks.push({ bodyId: landingBid, targets: [coreBody.get(`WS,${s}`)!, coreBody.get(`SL,${s}`)!] });
      stairLinks.push({ bodyId: flightBid, targets: [landingBid, coreBody.get(`SR,${s}`)!] });
    } else if (nx === 2 && ny === 3) {
      // 3m x 6m central lift core around interior nodes (1,1) and (1,2)
      const c0 = nodeId(1, 1, s), c1 = nodeId(1, 2, s);
      const t0 = nodeId(1, 1, izTop), t1 = nodeId(1, 2, izTop);
      const corePiers: Array<{ tag: string; pos: Vec3; half: Vec3; mass: number; nBot: number; nTop: number; area: number }> = [
        { tag: 'S', pos: [cx, cy - 3.0, z0 + 1.67], half: [1.68, 0.19, 1.665], mass: 6.2, nBot: c0, nTop: t0, area: 0.90 },
        { tag: 'WS', pos: [cx - 1.5, cy - 1.40, z0 + 1.67], half: [0.19, 1.39, 1.665], mass: 5.5, nBot: c0, nTop: t0, area: 0.84 },
        { tag: 'WN', pos: [cx - 1.5, cy + 1.40, z0 + 1.67], half: [0.19, 1.39, 1.665], mass: 5.5, nBot: c1, nTop: t1, area: 0.84 },
        { tag: 'ES', pos: [cx + 1.5, cy - 1.40, z0 + 1.67], half: [0.19, 1.39, 1.665], mass: 5.5, nBot: c0, nTop: t0, area: 0.84 },
        { tag: 'EN', pos: [cx + 1.5, cy + 1.40, z0 + 1.67], half: [0.19, 1.39, 1.665], mass: 5.5, nBot: c1, nTop: t1, area: 0.84 },
        { tag: 'N', pos: [cx, cy + 3.0, z0 + 1.67], half: [1.68, 0.19, 1.665], mass: 6.2, nBot: c1, nTop: t1, area: 0.90 },
      ];
      for (const cp of corePiers) {
        const bid = addPiece({
          kind: 'core-wall',
          material: StructuralMaterialId.Concrete,
          storey: s,
          structural: true,
          dynamicMass: cp.mass,
          pos: cp.pos,
          halfExtents: cp.half,
          flags: coreFlags,
          nodeIds: [cp.nTop],
          hasRebar: true,
          friction: 0.72,
        });
        coreBody.set(`${cp.tag},${s}`, bid);
        addElement({
          nodeA: cp.nBot,
          nodeB: cp.nTop,
          material: StructuralMaterialId.Concrete,
          area: cp.area,
          Iy: 0.48,
          Iz: 0.48,
          J: 0.14,
          Wy: 0.60,
          Wz: 0.60,
          bodyId: bid,
          kind: 'core-wall',
          storey: s,
        });
      }
      addElement({
        nodeA: t0,
        nodeB: t1,
        material: StructuralMaterialId.Concrete,
        area: 0.45,
        Iy: 0.045,
        Iz: 0.018,
        J: 0.015,
        Wy: 0.085,
        Wz: 0.055,
        bodyId: -1,
        kind: 'core-wall',
        storey: s,
      });

      const flightBid = addPiece({
        kind: 'core-stair',
        material: StructuralMaterialId.Concrete,
        storey: s,
        structural: false,
        dynamicMass: 1.4,
        pos: [cx, cy - 0.8, z0 + 1.75],
        halfExtents: [0.95, 1.45, 0.1],
        quat: quatFromAxisY(0.35),
        flags: coreFlags,
        nodeIds: [t0, t1],
        hasRebar: true,
        friction: 0.7,
      });
      stairLinks.push({ bodyId: flightBid, targets: [coreBody.get(`WS,${s}`)!, coreBody.get(`ES,${s}`)!] });
    } else if (nx === 3 && ny === 2) {
      // 6m x 3m central lift core around interior nodes (1,1) and (2,1)
      const c0 = nodeId(1, 1, s), c1 = nodeId(2, 1, s);
      const t0 = nodeId(1, 1, izTop), t1 = nodeId(2, 1, izTop);
      const corePiers: Array<{ tag: string; pos: Vec3; half: Vec3; mass: number; nBot: number; nTop: number; area: number }> = [
        { tag: 'W', pos: [cx - 3.0, cy, z0 + 1.67], half: [0.19, 1.68, 1.665], mass: 6.2, nBot: c0, nTop: t0, area: 0.90 },
        { tag: 'SW', pos: [cx - 1.40, cy - 1.5, z0 + 1.67], half: [1.39, 0.19, 1.665], mass: 5.5, nBot: c0, nTop: t0, area: 0.84 },
        { tag: 'SE', pos: [cx + 1.40, cy - 1.5, z0 + 1.67], half: [1.39, 0.19, 1.665], mass: 5.5, nBot: c1, nTop: t1, area: 0.84 },
        { tag: 'NW', pos: [cx - 1.40, cy + 1.5, z0 + 1.67], half: [1.39, 0.19, 1.665], mass: 5.5, nBot: c0, nTop: t0, area: 0.84 },
        { tag: 'NE', pos: [cx + 1.40, cy + 1.5, z0 + 1.67], half: [1.39, 0.19, 1.665], mass: 5.5, nBot: c1, nTop: t1, area: 0.84 },
        { tag: 'E', pos: [cx + 3.0, cy, z0 + 1.67], half: [0.19, 1.68, 1.665], mass: 6.2, nBot: c1, nTop: t1, area: 0.90 },
      ];
      for (const cp of corePiers) {
        const bid = addPiece({
          kind: 'core-wall',
          material: StructuralMaterialId.Concrete,
          storey: s,
          structural: true,
          dynamicMass: cp.mass,
          pos: cp.pos,
          halfExtents: cp.half,
          flags: coreFlags,
          nodeIds: [cp.nTop],
          hasRebar: true,
          friction: 0.72,
        });
        coreBody.set(`${cp.tag},${s}`, bid);
        addElement({
          nodeA: cp.nBot,
          nodeB: cp.nTop,
          material: StructuralMaterialId.Concrete,
          area: cp.area,
          Iy: 0.48,
          Iz: 0.48,
          J: 0.14,
          Wy: 0.60,
          Wz: 0.60,
          bodyId: bid,
          kind: 'core-wall',
          storey: s,
        });
      }
      addElement({
        nodeA: t0,
        nodeB: t1,
        material: StructuralMaterialId.Concrete,
        area: 0.45,
        Iy: 0.045,
        Iz: 0.018,
        J: 0.015,
        Wy: 0.085,
        Wz: 0.055,
        bodyId: -1,
        kind: 'core-wall',
        storey: s,
      });

      const flightBid = addPiece({
        kind: 'core-stair',
        material: StructuralMaterialId.Concrete,
        storey: s,
        structural: false,
        dynamicMass: 1.4,
        pos: [cx - 0.8, cy, z0 + 1.75],
        halfExtents: [1.45, 0.95, 0.1],
        quat: quatFromAxisY(0.35),
        flags: coreFlags,
        nodeIds: [t0, t1],
        hasRebar: true,
        friction: 0.7,
      });
      stairLinks.push({ bodyId: flightBid, targets: [coreBody.get(`SW,${s}`)!, coreBody.get(`NW,${s}`)!] });
    } else {
      // [2,2]: compact 3m x 3m central RC shear core around node (1,1) at (0,0)
      const c0 = nodeId(1, 1, s);
      const t0 = nodeId(1, 1, izTop);
      const corePiers: Array<{ tag: string; pos: Vec3; half: Vec3; mass: number }> = [
        { tag: 'S', pos: [cx, cy - 1.5, z0 + 1.67], half: [1.68, 0.19, 1.665], mass: 5.2 },
        { tag: 'N', pos: [cx, cy + 1.5, z0 + 1.67], half: [1.68, 0.19, 1.665], mass: 5.2 },
        { tag: 'W', pos: [cx - 1.5, cy, z0 + 1.67], half: [0.19, 1.30, 1.665], mass: 4.5 },
        { tag: 'E', pos: [cx + 1.5, cy, z0 + 1.67], half: [0.19, 1.30, 1.665], mass: 4.5 },
      ];
      for (const cp of corePiers) {
        const bid = addPiece({
          kind: 'core-wall',
          material: StructuralMaterialId.Concrete,
          storey: s,
          structural: true,
          dynamicMass: cp.mass,
          pos: cp.pos,
          halfExtents: cp.half,
          flags: coreFlags,
          nodeIds: [t0],
          hasRebar: true,
          friction: 0.72,
        });
        coreBody.set(`${cp.tag},${s}`, bid);
        addElement({
          nodeA: c0,
          nodeB: t0,
          material: StructuralMaterialId.Concrete,
          area: 0.72,
          Iy: 0.36,
          Iz: 0.36,
          J: 0.11,
          Wy: 0.48,
          Wz: 0.48,
          bodyId: bid,
          kind: 'core-wall',
          storey: s,
        });
      }

      const flightBid = addPiece({
        kind: 'core-stair',
        material: StructuralMaterialId.Concrete,
        storey: s,
        structural: false,
        dynamicMass: 1.1,
        pos: [cx, cy, z0 + 1.75],
        halfExtents: [1.05, 0.6, 0.1],
        quat: quatFromAxisY(0.45),
        flags: coreFlags,
        nodeIds: [t0],
        hasRebar: true,
        friction: 0.7,
      });
      stairLinks.push({ bodyId: flightBid, targets: [coreBody.get(`W,${s}`)!, coreBody.get(`E,${s}`)!] });
    }

    // -----------------------------------------------------------------------
    // 4. Reinforced Concrete Floor Slabs (non-overlapping, rebar-embedded)
    // -----------------------------------------------------------------------
    const slabZ = z1 - 0.13;
    const isRoof = s === storeys - 1;

    const addSlabRect = (
      lx0: number,
      lx1: number,
      ly0: number,
      ly1: number,
      nIds: number[],
      supportTargets: number[],
    ) => {
      const hx = (lx1 - lx0) * 0.5 - 0.015;
      const hy = (ly1 - ly0) * 0.5 - 0.015;
      if (hx < 0.25 || hy < 0.25) return;
      const px = cx + (lx0 + lx1) * 0.5;
      const py = cy + (ly0 + ly1) * 0.5;
      const areaM2 = (2 * hx) * (2 * hy);
      const bid = addPiece({
        kind: 'slab',
        material: StructuralMaterialId.Concrete,
        storey: s,
        structural: false,
        dynamicMass: Math.max(1.8, areaM2 * 0.24 * 2.35),
        pos: [px, py, slabZ],
        halfExtents: [hx, hy, 0.12],
        flags: slabFlags,
        nodeIds: nIds,
        hasRebar: true,
        friction: 0.7,
      });
      storeySlabs[s].push({ bodyId: bid, x: px, y: py, hx, hy, supportTargets });
    };

    if (nx === 3 && ny === 3) {
      // 2x1 panels per bay (alternating split direction per storey for staggered joints!)
      const splitAlongX = s % 2 === 0;
      for (let by = 0; by < 3; by++) {
        for (let bx = 0; bx < 3; bx++) {
          const isCore = bx === 1 && by === 1;
          if (isCore && !isRoof) continue;
          const x0 = gx[bx], x1 = gx[bx + 1];
          const y0 = gy[by], y1 = gy[by + 1];
          const nBL = nodeId(bx, by, izTop);
          const nBR = nodeId(bx + 1, by, izTop);
          const nTL = nodeId(bx, by + 1, izTop);
          const nTR = nodeId(bx + 1, by + 1, izTop);

          const gBot = girderXBody.get(`${bx},${by},${s}`);
          const gTop = girderXBody.get(`${bx},${by + 1},${s}`);
          const gLeft = girderYBody.get(`${bx},${by},${s}`);
          const gRight = girderYBody.get(`${bx + 1},${by},${s}`);
          const coreSup = isCore
            ? [coreBody.get(`SL,${s}`), coreBody.get(`SR,${s}`), coreBody.get(`NL,${s}`), coreBody.get(`NR,${s}`)].filter((v): v is number => v !== undefined)
            : [];

          if (splitAlongX) {
            const xm = (x0 + x1) * 0.5;
            addSlabRect(x0, xm, y0, y1, [nBL, nTL], [gBot, gTop, gLeft, ...coreSup].filter((v): v is number => v !== undefined));
            addSlabRect(xm, x1, y0, y1, [nBR, nTR], [gBot, gTop, gRight, ...coreSup].filter((v): v is number => v !== undefined));
          } else {
            const ym = (y0 + y1) * 0.5;
            addSlabRect(x0, x1, y0, ym, [nBL, nBR], [gBot, gLeft, gRight, ...coreSup].filter((v): v is number => v !== undefined));
            addSlabRect(x0, x1, ym, y1, [nTL, nTR], [gTop, gLeft, gRight, ...coreSup].filter((v): v is number => v !== undefined));
          }
        }
      }
    } else if (nx === 2 && ny === 3) {
      // North/South bay rows (by=0, by=2): 2 panels per bay
      for (const by of [0, 2]) {
        for (let bx = 0; bx < 2; bx++) {
          const x0 = gx[bx], x1 = gx[bx + 1], xm = (x0 + x1) * 0.5;
          const y0 = gy[by], y1 = gy[by + 1];
          const nBL = nodeId(bx, by, izTop), nBR = nodeId(bx + 1, by, izTop);
          const nTL = nodeId(bx, by + 1, izTop), nTR = nodeId(bx + 1, by + 1, izTop);
          const gBot = girderXBody.get(`${bx},${by},${s}`);
          const gTop = girderXBody.get(`${bx},${by + 1},${s}`);
          const gLeft = girderYBody.get(`${bx},${by},${s}`);
          const gRight = girderYBody.get(`${bx + 1},${by},${s}`);
          addSlabRect(x0, xm, y0, y1, [nBL, nTL], [gBot, gTop, gLeft].filter((v): v is number => v !== undefined));
          addSlabRect(xm, x1, y0, y1, [nBR, nTR], [gBot, gTop, gRight].filter((v): v is number => v !== undefined));
        }
      }
      // Middle row (by=1, y in [-3,+3]): flanks left/right of 3m core [-1.5,+1.5]
      const cWS = coreBody.get(`WS,${s}`), cWN = coreBody.get(`WN,${s}`);
      const cES = coreBody.get(`ES,${s}`), cEN = coreBody.get(`EN,${s}`);
      addSlabRect(-6, -1.5, -3, 0, [nodeId(0, 1, izTop), nodeId(1, 1, izTop)], [girderYBody.get(`0,1,${s}`), girderXBody.get(`0,1,${s}`), cWS].filter((v): v is number => v !== undefined));
      addSlabRect(-6, -1.5, 0, 3, [nodeId(0, 2, izTop), nodeId(1, 2, izTop)], [girderYBody.get(`0,1,${s}`), girderXBody.get(`0,2,${s}`), cWN].filter((v): v is number => v !== undefined));
      addSlabRect(1.5, 6, -3, 0, [nodeId(2, 1, izTop), nodeId(1, 1, izTop)], [girderYBody.get(`2,1,${s}`), girderXBody.get(`1,1,${s}`), cES].filter((v): v is number => v !== undefined));
      addSlabRect(1.5, 6, 0, 3, [nodeId(2, 2, izTop), nodeId(1, 2, izTop)], [girderYBody.get(`2,1,${s}`), girderXBody.get(`1,2,${s}`), cEN].filter((v): v is number => v !== undefined));
      if (isRoof) {
        addSlabRect(-1.5, 1.5, -3, 0, [nodeId(1, 1, izTop)], [cWS, cES, coreBody.get(`S,${s}`)].filter((v): v is number => v !== undefined));
        addSlabRect(-1.5, 1.5, 0, 3, [nodeId(1, 2, izTop)], [cWN, cEN, coreBody.get(`N,${s}`)].filter((v): v is number => v !== undefined));
      }
    } else if (nx === 3 && ny === 2) {
      // West/East bay columns (bx=0, bx=2): 2 panels per bay
      for (const bx of [0, 2]) {
        for (let by = 0; by < 2; by++) {
          const x0 = gx[bx], x1 = gx[bx + 1];
          const y0 = gy[by], y1 = gy[by + 1], ym = (y0 + y1) * 0.5;
          const nBL = nodeId(bx, by, izTop), nBR = nodeId(bx + 1, by, izTop);
          const nTL = nodeId(bx, by + 1, izTop), nTR = nodeId(bx + 1, by + 1, izTop);
          const gBot = girderXBody.get(`${bx},${by},${s}`);
          const gTop = girderXBody.get(`${bx},${by + 1},${s}`);
          const gLeft = girderYBody.get(`${bx},${by},${s}`);
          const gRight = girderYBody.get(`${bx + 1},${by},${s}`);
          addSlabRect(x0, x1, y0, ym, [nBL, nBR], [gBot, gLeft, gRight].filter((v): v is number => v !== undefined));
          addSlabRect(x0, x1, ym, y1, [nTL, nTR], [gTop, gLeft, gRight].filter((v): v is number => v !== undefined));
        }
      }
      // Middle column (bx=1, x in [-3,+3]): flanks south/north of 3m core [-1.5,+1.5]
      const cSW = coreBody.get(`SW,${s}`), cSE = coreBody.get(`SE,${s}`);
      const cNW = coreBody.get(`NW,${s}`), cNE = coreBody.get(`NE,${s}`);
      addSlabRect(-3, 0, -6, -1.5, [nodeId(1, 0, izTop), nodeId(1, 1, izTop)], [girderXBody.get(`1,0,${s}`), girderYBody.get(`1,0,${s}`), cSW].filter((v): v is number => v !== undefined));
      addSlabRect(0, 3, -6, -1.5, [nodeId(2, 0, izTop), nodeId(2, 1, izTop)], [girderXBody.get(`1,0,${s}`), girderYBody.get(`2,0,${s}`), cSE].filter((v): v is number => v !== undefined));
      addSlabRect(-3, 0, 1.5, 6, [nodeId(1, 2, izTop), nodeId(1, 1, izTop)], [girderXBody.get(`1,2,${s}`), girderYBody.get(`1,1,${s}`), cNW].filter((v): v is number => v !== undefined));
      addSlabRect(0, 3, 1.5, 6, [nodeId(2, 2, izTop), nodeId(2, 1, izTop)], [girderXBody.get(`1,2,${s}`), girderYBody.get(`2,1,${s}`), cNE].filter((v): v is number => v !== undefined));
      if (isRoof) {
        addSlabRect(-3, 0, -1.5, 1.5, [nodeId(1, 1, izTop)], [cSW, cNW, coreBody.get(`W,${s}`)].filter((v): v is number => v !== undefined));
        addSlabRect(0, 3, -1.5, 1.5, [nodeId(2, 1, izTop)], [cSE, cNE, coreBody.get(`E,${s}`)].filter((v): v is number => v !== undefined));
      }
    } else {
      // [2,2]: 8 non-overlapping panels cleanly framing the central 3m x 3m core
      const cS = coreBody.get(`S,${s}`), cN = coreBody.get(`N,${s}`);
      const cW = coreBody.get(`W,${s}`), cE = coreBody.get(`E,${s}`);
      // 4 corners
      addSlabRect(-6, -1.5, -6, -1.5, [nodeId(0, 0, izTop), nodeId(1, 1, izTop)], [girderXBody.get(`0,0,${s}`), girderYBody.get(`0,0,${s}`)].filter((v): v is number => v !== undefined));
      addSlabRect(1.5, 6, -6, -1.5, [nodeId(2, 0, izTop), nodeId(1, 1, izTop)], [girderXBody.get(`1,0,${s}`), girderYBody.get(`2,0,${s}`)].filter((v): v is number => v !== undefined));
      addSlabRect(-6, -1.5, 1.5, 6, [nodeId(0, 2, izTop), nodeId(1, 1, izTop)], [girderXBody.get(`0,2,${s}`), girderYBody.get(`0,1,${s}`)].filter((v): v is number => v !== undefined));
      addSlabRect(1.5, 6, 1.5, 6, [nodeId(2, 2, izTop), nodeId(1, 1, izTop)], [girderXBody.get(`1,2,${s}`), girderYBody.get(`2,1,${s}`)].filter((v): v is number => v !== undefined));
      // 4 center flanks
      addSlabRect(-6, -1.5, -1.5, 1.5, [nodeId(0, 1, izTop), nodeId(1, 1, izTop)], [girderXBody.get(`0,1,${s}`), cW].filter((v): v is number => v !== undefined));
      addSlabRect(1.5, 6, -1.5, 1.5, [nodeId(2, 1, izTop), nodeId(1, 1, izTop)], [girderXBody.get(`1,1,${s}`), cE].filter((v): v is number => v !== undefined));
      addSlabRect(-1.5, 1.5, -6, -1.5, [nodeId(1, 0, izTop), nodeId(1, 1, izTop)], [girderYBody.get(`1,0,${s}`), cS].filter((v): v is number => v !== undefined));
      addSlabRect(-1.5, 1.5, 1.5, 6, [nodeId(1, 2, izTop), nodeId(1, 1, izTop)], [girderYBody.get(`1,1,${s}`), cN].filter((v): v is number => v !== undefined));
      if (isRoof) {
        addSlabRect(-1.5, 1.5, -1.5, 1.5, [nodeId(1, 1, izTop)], [cS, cN, cW, cE].filter((v): v is number => v !== undefined));
      }
    }

    // Horizontal floor diaphragm diagonal links (keep floors acting as rigid XY diaphragms)
    for (let by = 0; by < ny; by++) {
      for (let bx = 0; bx < nx; bx++) {
        if (nx === 3 && ny === 3 && bx === 1 && by === 1) continue;
        const flip = (bx + by) % 2 === 0;
        const nDiagA = flip ? nodeId(bx, by, izTop) : nodeId(bx + 1, by, izTop);
        const nDiagB = flip ? nodeId(bx + 1, by + 1, izTop) : nodeId(bx, by + 1, izTop);
        addElement({
          nodeA: nDiagA,
          nodeB: nDiagB,
          material: StructuralMaterialId.Concrete,
          area: 0.24,
          Iy: 0.00011,
          Iz: 0.035,
          J: 0.0004,
          Wy: 0.0036,
          Wz: 0.055,
          bodyId: -1,
          kind: 'slab',
          storey: s,
        });
      }
    }

    // -----------------------------------------------------------------------
    // 5. Architectural Facade Cladding (painted with spec.facadeTone 0..5!)
    // -----------------------------------------------------------------------
    const facadeOffX = halfX + 0.34;
    const facadeOffY = halfY + 0.34;

    // South (side=0) & North (side=1) faces
    for (let side = 0; side < 2; side++) {
      const iy = side === 0 ? 0 : ny;
      const yPos = cy + (side === 0 ? -facadeOffY : facadeOffY);
      for (let bx = 0; bx < nx; bx++) {
        const xMid = cx + (gx[bx] + gx[bx + 1]) * 0.5;
        const nA = nodeId(bx, iy, izTop);
        const nB = nodeId(bx + 1, iy, izTop);

        if (!isSteel) {
          // RC-concrete: lower spandrel sill panel
          const lowBid = addPiece({
            kind: 'facade',
            material: facadeMat,
            storey: s,
            structural: false,
            dynamicMass: 1.65,
            pos: [xMid, yPos, z0 + 0.49],
            halfExtents: [2.75, 0.09, 0.47],
            flags: facadeFlagsPainted,
            nodeIds: [nA, nB],
            hasRebar: false,
            friction: 0.65,
          });
          facadeLowerX.set(`${bx},${side},${s}`, lowBid);
        }

        // Upper fascia / spandrel band (both steel-frame curtain-wall and RC-concrete)
        const upBid = addPiece({
          kind: 'facade',
          material: facadeMat,
          storey: s,
          structural: false,
          dynamicMass: isSteel ? 1.1 : 1.25,
          pos: [xMid, yPos, z1 - 0.31],
          halfExtents: [2.75, isSteel ? 0.07 : 0.09, 0.30],
          flags: facadeFlagsPainted,
          nodeIds: [nA, nB],
          hasRebar: false,
          friction: 0.65,
        });
        facadeUpperX.set(`${bx},${side},${s}`, upBid);
      }
    }

    // West (side=0) & East (side=1) faces
    for (let side = 0; side < 2; side++) {
      const ix = side === 0 ? 0 : nx;
      const xPos = cx + (side === 0 ? -facadeOffX : facadeOffX);
      for (let by = 0; by < ny; by++) {
        const yMid = cy + (gy[by] + gy[by + 1]) * 0.5;
        const nA = nodeId(ix, by, izTop);
        const nB = nodeId(ix, by + 1, izTop);

        if (!isSteel) {
          const lowBid = addPiece({
            kind: 'facade',
            material: facadeMat,
            storey: s,
            structural: false,
            dynamicMass: 1.65,
            pos: [xPos, yMid, z0 + 0.49],
            halfExtents: [0.09, 2.75, 0.47],
            flags: facadeFlagsPainted,
            nodeIds: [nA, nB],
            hasRebar: false,
            friction: 0.65,
          });
          facadeLowerY.set(`${by},${side},${s}`, lowBid);
        }

        const upBid = addPiece({
          kind: 'facade',
          material: facadeMat,
          storey: s,
          structural: false,
          dynamicMass: isSteel ? 1.1 : 1.25,
          pos: [xPos, yMid, z1 - 0.31],
          halfExtents: [isSteel ? 0.07 : 0.09, 2.75, 0.30],
          flags: facadeFlagsPainted,
          nodeIds: [nA, nB],
          hasRebar: false,
          friction: 0.65,
        });
        facadeUpperY.set(`${by},${side},${s}`, upBid);
      }
    }

    // 4 Corner Architectural Pilasters / Mullions
    for (const cxi of [0, nx]) {
      for (const cyi of [0, ny]) {
        const px = cx + (cxi === 0 ? -facadeOffX : facadeOffX);
        const py = cy + (cyi === 0 ? -facadeOffY : facadeOffY);
        const bid = addPiece({
          kind: 'facade',
          material: facadeMat,
          storey: s,
          structural: false,
          dynamicMass: 0.85,
          pos: [px, py, z0 + 1.8],
          halfExtents: [0.16, 0.16, 1.78],
          flags: facadeFlagsPainted,
          nodeIds: [nodeId(cxi, cyi, izTop)],
          hasRebar: false,
          friction: 0.65,
        });
        cornerMullion.set(`${cxi},${cyi},${s}`, bid);
      }
    }

    // -----------------------------------------------------------------------
    // 6. Interior Breakable Drywall Partitions
    // -----------------------------------------------------------------------
    const partSpecs: Array<{ pos: Vec3; half: Vec3; nodes: number[] }> = [];
    if (nx === 3 && ny === 3) {
      partSpecs.push(
        { pos: [cx - 6.0, cy - 6.0, z0 + 1.66], half: [0.07, 2.5, 1.64], nodes: [nodeId(0, 0, izTop), nodeId(1, 0, izTop)] },
        { pos: [cx + 6.0, cy - 6.0, z0 + 1.66], half: [0.07, 2.5, 1.64], nodes: [nodeId(2, 0, izTop), nodeId(3, 0, izTop)] },
        { pos: [cx - 6.0, cy + 6.0, z0 + 1.66], half: [0.07, 2.5, 1.64], nodes: [nodeId(0, 3, izTop), nodeId(1, 3, izTop)] },
        { pos: [cx + 6.0, cy + 6.0, z0 + 1.66], half: [0.07, 2.5, 1.64], nodes: [nodeId(2, 3, izTop), nodeId(3, 3, izTop)] },
      );
    } else if (nx === 2 && ny === 3) {
      partSpecs.push(
        { pos: [cx - 3.0, cy - 6.0, z0 + 1.66], half: [0.07, 2.4, 1.64], nodes: [nodeId(0, 0, izTop), nodeId(1, 0, izTop)] },
        { pos: [cx + 3.0, cy + 6.0, z0 + 1.66], half: [0.07, 2.4, 1.64], nodes: [nodeId(1, 3, izTop), nodeId(2, 3, izTop)] },
        { pos: [cx - 3.7, cy, z0 + 1.66], half: [1.8, 0.07, 1.64], nodes: [nodeId(0, 1, izTop), nodeId(1, 1, izTop)] },
      );
    } else if (nx === 3 && ny === 2) {
      partSpecs.push(
        { pos: [cx - 6.0, cy - 3.0, z0 + 1.66], half: [2.4, 0.07, 1.64], nodes: [nodeId(0, 0, izTop), nodeId(0, 1, izTop)] },
        { pos: [cx + 6.0, cy + 3.0, z0 + 1.66], half: [2.4, 0.07, 1.64], nodes: [nodeId(3, 1, izTop), nodeId(3, 2, izTop)] },
        { pos: [cx, cy - 3.7, z0 + 1.66], half: [0.07, 1.8, 1.64], nodes: [nodeId(1, 0, izTop), nodeId(1, 1, izTop)] },
      );
    } else {
      partSpecs.push(
        { pos: [cx - 3.7, cy - 3.7, z0 + 1.66], half: [0.07, 1.8, 1.64], nodes: [nodeId(0, 0, izTop), nodeId(1, 1, izTop)] },
        { pos: [cx + 3.7, cy + 3.7, z0 + 1.66], half: [0.07, 1.8, 1.64], nodes: [nodeId(2, 2, izTop), nodeId(1, 1, izTop)] },
      );
    }

    for (const ps of partSpecs) {
      const bid = addPiece({
        kind: 'partition',
        material: StructuralMaterialId.Drywall,
        storey: s,
        structural: false,
        dynamicMass: 0.6,
        pos: ps.pos,
        halfExtents: ps.half,
        flags: BodyFlag.Partition,
        nodeIds: ps.nodes,
        hasRebar: false,
        friction: 0.55,
      });
      partitionMeta.push({ bodyId: bid, storey: s, x: ps.pos[0], y: ps.pos[1] });
    }
  }

  // -------------------------------------------------------------------------
  // 7. Rooftop Plant Room, Parapets, HVAC Units & Mast
  // -------------------------------------------------------------------------
  const zRoof = storeys * H;
  const topStorey = storeys - 1;
  const roofNodeTop = (ix: number, iy: number) => nodeId(ix, iy, storeys);
  const topSlabs = storeySlabs[topStorey];
  const findNearestTopSlab = (px: number, py: number): number | undefined => {
    let bestId: number | undefined;
    let bestD2 = Infinity;
    for (const sl of topSlabs) {
      const d2 = (sl.x - px) ** 2 + (sl.y - py) ** 2;
      if (d2 < bestD2) {
        bestD2 = d2;
        bestId = sl.bodyId;
      }
    }
    return bestId;
  };

  const roofUnitLinks: Array<{ bodyId: number; targets: number[]; material: StructuralMaterialId; maxF: number; maxM: number }> = [];
  const coreNodesTop =
    nx === 3 && ny === 3
      ? [roofNodeTop(1, 1), roofNodeTop(2, 1), roofNodeTop(1, 2), roofNodeTop(2, 2)]
      : nx === 2 && ny === 3
        ? [roofNodeTop(1, 1), roofNodeTop(1, 2)]
        : nx === 3 && ny === 2
          ? [roofNodeTop(1, 1), roofNodeTop(2, 1)]
          : [roofNodeTop(1, 1)];

  // Penthouse mechanical enclosure over central core
  const pentHX = coreHalfX + 0.12;
  const pentHY = coreHalfY + 0.12;
  const pentWalls: Array<{ pos: Vec3; half: Vec3 }> = [
    { pos: [cx, cy - coreHalfY, zRoof + 1.35], half: [pentHX, 0.18, 1.34] },
    { pos: [cx, cy + coreHalfY, zRoof + 1.35], half: [pentHX, 0.18, 1.34] },
    { pos: [cx - coreHalfX, cy, zRoof + 1.35], half: [0.18, Math.max(0.6, coreHalfY - 0.18), 1.34] },
    { pos: [cx + coreHalfX, cy, zRoof + 1.35], half: [0.18, Math.max(0.6, coreHalfY - 0.18), 1.34] },
  ];
  const pentWallIds: number[] = [];
  for (const pw of pentWalls) {
    const bid = addPiece({
      kind: 'roof-unit',
      material: StructuralMaterialId.Concrete,
      storey: topStorey,
      structural: false,
      dynamicMass: 4.5,
      pos: pw.pos,
      halfExtents: pw.half,
      flags: coreFlags,
      nodeIds: coreNodesTop,
      hasRebar: true,
    });
    pentWallIds.push(bid);
    const sId = findNearestTopSlab(pw.pos[0], pw.pos[1]);
    if (sId !== undefined) {
      roofUnitLinks.push({ bodyId: bid, targets: [sId], material: StructuralMaterialId.Concrete, maxF: 400, maxM: 170 });
    }
  }

  const pentRoofId = addPiece({
    kind: 'roof-unit',
    material: StructuralMaterialId.Concrete,
    storey: topStorey,
    structural: false,
    dynamicMass: 7.5,
    pos: [cx, cy, zRoof + 2.82],
    halfExtents: [pentHX + 0.05, pentHY + 0.05, 0.12],
    flags: coreFlags,
    nodeIds: coreNodesTop,
    hasRebar: true,
  });
  roofUnitLinks.push({ bodyId: pentRoofId, targets: pentWallIds, material: StructuralMaterialId.Concrete, maxF: 380, maxM: 160 });

  // Tall buildings (>= 14 storeys) get a rooftop antenna/communications spire
  if (storeys >= 14) {
    const spireId = addPiece({
      kind: 'roof-unit',
      material: StructuralMaterialId.Steel,
      storey: topStorey,
      structural: false,
      dynamicMass: 1.2,
      pos: [cx, cy, zRoof + 4.95],
      halfExtents: [0.18, 0.18, 2.0],
      flags: BodyFlag.Steel,
      nodeIds: coreNodesTop,
      hasRebar: false,
    });
    roofUnitLinks.push({ bodyId: spireId, targets: [pentRoofId], material: StructuralMaterialId.Steel, maxF: 260, maxM: 120 });
  }

  // 2 HVAC chiller units on opposite roof corners
  const hvacCornerX = halfX - 2.4;
  const hvacCornerY = halfY - 2.4;
  const hvacSpecs: Array<{ pos: Vec3; node: number }> = [
    { pos: [cx - hvacCornerX, cy - hvacCornerY, zRoof + 0.85], node: roofNodeTop(0, 0) },
    { pos: [cx + hvacCornerX, cy + hvacCornerY, zRoof + 0.85], node: roofNodeTop(nx, ny) },
  ];
  for (const hv of hvacSpecs) {
    const bid = addPiece({
      kind: 'roof-unit',
      material: StructuralMaterialId.Steel,
      storey: topStorey,
      structural: false,
      dynamicMass: 2.6,
      pos: hv.pos,
      halfExtents: [1.1, 0.8, 0.84],
      flags: BodyFlag.Steel,
      nodeIds: [hv.node],
      hasRebar: false,
    });
    const sId = findNearestTopSlab(hv.pos[0], hv.pos[1]);
    if (sId !== undefined) {
      roofUnitLinks.push({ bodyId: bid, targets: [sId], material: StructuralMaterialId.Steel, maxF: 280, maxM: 130 });
    }
  }

  // 4 Perimeter Roof Parapet Walls (1 per edge)
  const parapetSpecs: Array<{ pos: Vec3; half: Vec3; nodes: number[] }> = [
    { pos: [cx, cy - (halfY + 0.12), zRoof + 0.48], half: [halfX, 0.12, 0.46], nodes: [roofNodeTop(0, 0), roofNodeTop(nx, 0)] },
    { pos: [cx, cy + (halfY + 0.12), zRoof + 0.48], half: [halfX, 0.12, 0.46], nodes: [roofNodeTop(0, ny), roofNodeTop(nx, ny)] },
    { pos: [cx - (halfX + 0.12), cy, zRoof + 0.48], half: [0.12, halfY - 0.12, 0.46], nodes: [roofNodeTop(0, 0), roofNodeTop(0, ny)] },
    { pos: [cx + (halfX + 0.12), cy, zRoof + 0.48], half: [0.12, halfY - 0.12, 0.46], nodes: [roofNodeTop(nx, 0), roofNodeTop(nx, ny)] },
  ];
  for (const pp of parapetSpecs) {
    const bid = addPiece({
      kind: 'roof-unit',
      material: facadeMat,
      storey: topStorey,
      structural: false,
      dynamicMass: 2.4,
      pos: pp.pos,
      halfExtents: pp.half,
      flags: facadeFlagsPainted,
      nodeIds: pp.nodes,
      hasRebar: false,
    });
    const sId = findNearestTopSlab(pp.pos[0], pp.pos[1]);
    if (sId !== undefined) {
      roofUnitLinks.push({ bodyId: bid, targets: [sId], material: StructuralMaterialId.Concrete, maxF: 240, maxM: 100 });
    }
  }

  // -------------------------------------------------------------------------
  // 8. Live GPU Bond Assembly (Strict Priority Order & <= MAX_BODY_BONDS = 12)
  // -------------------------------------------------------------------------
  const bonds: BondSpawn[] = [];
  const bodyToBonds: number[][] = Array.from({ length: bodies.length }, () => []);
  const pairSet = new Set<number>();
  const bodyCountStride = Math.max(bodies.length, 1);

  function tryAddBond(
    a: number | undefined,
    b: number | undefined,
    cfg: {
      material: StructuralMaterialId;
      maxForce: number;
      maxMoment: number;
      ductile?: boolean;
      yieldRatio?: number;
      maxPlasticAngle?: number;
      worldAnchor?: Vec3;
    },
  ): number {
    if (a === undefined || b === undefined || a === b) return -1;
    if (bodyToBonds[a].length >= MAX_BODY_BONDS || bodyToBonds[b].length >= MAX_BODY_BONDS) {
      return -1;
    }
    const lo = a < b ? a : b;
    const hi = a < b ? b : a;
    const key = lo * bodyCountStride + hi;
    if (pairSet.has(key)) return -1;

    const pA = pieces[a].pos;
    const pB = pieces[b].pos;
    const qA = pieceQuats[a];
    const qB = pieceQuats[b];

    const worldAnchor: Vec3 = cfg.worldAnchor ?? [
      (pA[0] + pB[0]) * 0.5,
      (pA[1] + pB[1]) * 0.5,
      (pA[2] + pB[2]) * 0.5,
    ];
    const anchorA = rotateVecByInvQuat([worldAnchor[0] - pA[0], worldAnchor[1] - pA[1], worldAnchor[2] - pA[2]], qA);
    const anchorB = rotateVecByInvQuat([worldAnchor[0] - pB[0], worldAnchor[1] - pB[1], worldAnchor[2] - pB[2]], qB);
    const relQuat = quatMul(quatConj(qA), qB);
    const axisWorld = normalize3([pB[0] - pA[0], pB[1] - pA[1], pB[2] - pA[2]]);
    const axisLocal = rotateVecByInvQuat(axisWorld, qA);

    const bondId = bonds.length;
    bonds.push({
      bodyA: a,
      bodyB: b,
      anchorA,
      anchorB,
      relQuat,
      axisLocal,
      material: cfg.material,
      maxForce: cfg.maxForce,
      maxMoment: cfg.maxMoment,
      ductile: cfg.ductile ?? false,
      yieldRatio: cfg.yieldRatio ?? (cfg.ductile ? 0.65 : 1.0),
      maxPlasticAngle: cfg.maxPlasticAngle ?? (cfg.ductile ? 0.38 : 0.08),
    });
    pairSet.add(key);
    bodyToBonds[a].push(bondId);
    bodyToBonds[b].push(bondId);
    return bondId;
  }

  const FRAME_BOND = isSteel
    ? { material: StructuralMaterialId.Steel, maxForce: 1400, maxMoment: 520, ductile: true, yieldRatio: 0.65, maxPlasticAngle: 0.38 }
    : { material: StructuralMaterialId.Concrete, maxForce: 1350, maxMoment: 480, ductile: false };
  const CORE_FRAME_BOND = isSteel
    ? { material: StructuralMaterialId.Steel, maxForce: 1200, maxMoment: 460, ductile: true, yieldRatio: 0.65, maxPlasticAngle: 0.38 }
    : { material: StructuralMaterialId.Concrete, maxForce: 1250, maxMoment: 450, ductile: false };
  const CORE_WALL_BOND = { material: StructuralMaterialId.Concrete, maxForce: 1850, maxMoment: 820, ductile: false };
  const SLAB_SUPPORT_BOND = { material: StructuralMaterialId.Concrete, maxForce: 620, maxMoment: 240, ductile: false };
  const SLAB_SLAB_BOND = { material: StructuralMaterialId.Concrete, maxForce: 480, maxMoment: 190, ductile: false };
  const STAIR_BOND = { material: StructuralMaterialId.Concrete, maxForce: 420, maxMoment: 200, ductile: false };
  const FACADE_BOND = { material: facadeMat, maxForce: 260, maxMoment: 105, ductile: false };
  const PARTITION_BOND = { material: StructuralMaterialId.Drywall, maxForce: 65, maxMoment: 25, ductile: false };

  const coreTags =
    nx === 3 && ny === 3
      ? ['SL', 'SR', 'WS', 'WN', 'ES', 'EN', 'NL', 'NR']
      : nx === 2 && ny === 3
        ? ['S', 'WS', 'WN', 'ES', 'EN', 'N']
        : nx === 3 && ny === 2
          ? ['W', 'SW', 'SE', 'NW', 'NE', 'E']
          : ['S', 'N', 'W', 'E'];

  const coreHorizPairs: Array<[string, string]> =
    nx === 3 && ny === 3
      ? [['SL', 'SR'], ['WS', 'WN'], ['ES', 'EN'], ['SL', 'WS'], ['SR', 'ES'], ['NL', 'WN'], ['NR', 'EN'], ['NL', 'NH'], ['NR', 'NH']]
      : nx === 2 && ny === 3
        ? [['WS', 'WN'], ['ES', 'EN'], ['S', 'WS'], ['S', 'ES'], ['N', 'WN'], ['N', 'EN']]
        : nx === 3 && ny === 2
          ? [['SW', 'SE'], ['NW', 'NE'], ['W', 'SW'], ['W', 'NW'], ['E', 'SE'], ['E', 'NE']]
          : [['S', 'W'], ['S', 'E'], ['N', 'W'], ['N', 'E']];

  // Priority 1: Columns, Core Walls, and Girders
  for (let s = 0; s < storeys; s++) {
    const z1 = (s + 1) * H;

    if (s + 1 < storeys) {
      // Vertical column splices
      for (let iy = 0; iy <= ny; iy++) {
        for (let ix = 0; ix <= nx; ix++) {
          const cA = colBody.get(`${ix},${iy},${s}`);
          const cB = colBody.get(`${ix},${iy},${s + 1}`);
          if (cA !== undefined && cB !== undefined) {
            tryAddBond(cA, cB, { ...FRAME_BOND, worldAnchor: [cx + gx[ix], cy + gy[iy], z1 - 0.13] });
          }
        }
      }
      // Vertical core splices
      for (const tag of coreTags) {
        const wA = coreBody.get(`${tag},${s}`);
        const wB = coreBody.get(`${tag},${s + 1}`);
        if (wA !== undefined && wB !== undefined) {
          const pA = pieces[wA].pos;
          tryAddBond(wA, wB, { ...CORE_WALL_BOND, worldAnchor: [pA[0], pA[1], z1 - 0.13] });
        }
      }
    }

    // Horizontal core box continuity
    for (const [tA, tB] of coreHorizPairs) {
      tryAddBond(coreBody.get(`${tA},${s}`), coreBody.get(`${tB},${s}`), CORE_WALL_BOND);
    }

    // X-Girders <-> End Columns or Core Walls
    for (let iy = 0; iy <= ny; iy++) {
      for (let ix = 0; ix < nx; ix++) {
        const gId = girderXBody.get(`${ix},${iy},${s}`);
        if (gId === undefined) continue;
        const leftCol = colBody.get(`${ix},${iy},${s}`);
        const rightCol = colBody.get(`${ix + 1},${iy},${s}`);
        if (leftCol !== undefined) {
          tryAddBond(leftCol, gId, FRAME_BOND);
        } else {
          const cTag = nx === 3 && ny === 3 ? (iy === 1 ? 'ES' : 'EN') : nx === 2 && ny === 3 ? (iy === 1 ? 'ES' : 'EN') : 'E';
          tryAddBond(coreBody.get(`${cTag},${s}`), gId, CORE_FRAME_BOND);
        }
        if (rightCol !== undefined) {
          tryAddBond(rightCol, gId, FRAME_BOND);
        } else {
          const cTag = nx === 3 && ny === 3 ? (iy === 1 ? 'WS' : 'WN') : nx === 2 && ny === 3 ? (iy === 1 ? 'WS' : 'WN') : 'W';
          tryAddBond(coreBody.get(`${cTag},${s}`), gId, CORE_FRAME_BOND);
        }
      }
    }

    // Y-Girders <-> End Columns or Core Walls
    for (let ix = 0; ix <= nx; ix++) {
      for (let iy = 0; iy < ny; iy++) {
        const gId = girderYBody.get(`${ix},${iy},${s}`);
        if (gId === undefined) continue;
        const botCol = colBody.get(`${ix},${iy},${s}`);
        const topCol = colBody.get(`${ix},${iy + 1},${s}`);
        if (botCol !== undefined) {
          tryAddBond(botCol, gId, FRAME_BOND);
        } else {
          const cTag = nx === 3 && ny === 3 ? (ix === 1 ? 'NL' : 'NR') : nx === 3 && ny === 2 ? (ix === 1 ? 'NW' : 'NE') : 'N';
          tryAddBond(coreBody.get(`${cTag},${s}`), gId, CORE_FRAME_BOND);
        }
        if (topCol !== undefined) {
          tryAddBond(topCol, gId, FRAME_BOND);
        } else {
          const cTag = nx === 3 && ny === 3 ? (ix === 1 ? 'SL' : 'SR') : nx === 3 && ny === 2 ? (ix === 1 ? 'SW' : 'SE') : 'S';
          tryAddBond(coreBody.get(`${cTag},${s}`), gId, CORE_FRAME_BOND);
        }
      }
    }
  }

  // Priority 2: Floor Slabs <-> Supporting Girders/Core & Adjacent Slabs
  for (let s = 0; s < storeys; s++) {
    const slabs = storeySlabs[s];
    for (let i = 0; i < slabs.length; i++) {
      const a = slabs[i];
      for (const sup of a.supportTargets) {
        tryAddBond(a.bodyId, sup, SLAB_SUPPORT_BOND);
      }
      // Adjacent touching slabs on the same floor
      for (let j = i + 1; j < slabs.length; j++) {
        const b = slabs[j];
        const dx = Math.abs(a.x - b.x) - (a.hx + b.hx);
        const dy = Math.abs(a.y - b.y) - (a.hy + b.hy);
        if ((dx < 0.12 && dy < -0.5) || (dy < 0.12 && dx < -0.5)) {
          tryAddBond(a.bodyId, b.bodyId, SLAB_SLAB_BOND);
        }
      }
    }
  }

  // Priority 3: Core Stairs, Facade Cladding, and Roof Units
  for (const sl of stairLinks) {
    for (const t of sl.targets) tryAddBond(sl.bodyId, t, STAIR_BOND);
  }

  for (let s = 0; s < storeys; s++) {
    for (let side = 0; side < 2; side++) {
      const iy = side === 0 ? 0 : ny;
      for (let bx = 0; bx < nx; bx++) {
        const upId = facadeUpperX.get(`${bx},${side},${s}`);
        const lowId = facadeLowerX.get(`${bx},${side},${s}`);
        const gCur = girderXBody.get(`${bx},${iy},${s}`);
        const gPrev = s > 0 ? girderXBody.get(`${bx},${iy},${s - 1}`) : undefined;
        tryAddBond(upId, gCur, FACADE_BOND);
        if (lowId !== undefined) {
          if (gPrev !== undefined) tryAddBond(lowId, gPrev, FACADE_BOND);
          else {
            tryAddBond(lowId, colBody.get(`${bx},${iy},${s}`), FACADE_BOND);
            tryAddBond(lowId, colBody.get(`${bx + 1},${iy},${s}`), FACADE_BOND);
          }
        }
      }
    }
    for (let side = 0; side < 2; side++) {
      const ix = side === 0 ? 0 : nx;
      for (let by = 0; by < ny; by++) {
        const upId = facadeUpperY.get(`${by},${side},${s}`);
        const lowId = facadeLowerY.get(`${by},${side},${s}`);
        const gCur = girderYBody.get(`${ix},${by},${s}`);
        const gPrev = s > 0 ? girderYBody.get(`${ix},${by},${s - 1}`) : undefined;
        tryAddBond(upId, gCur, FACADE_BOND);
        if (lowId !== undefined) {
          if (gPrev !== undefined) tryAddBond(lowId, gPrev, FACADE_BOND);
          else {
            tryAddBond(lowId, colBody.get(`${ix},${by},${s}`), FACADE_BOND);
            tryAddBond(lowId, colBody.get(`${ix},${by + 1},${s}`), FACADE_BOND);
          }
        }
      }
    }
    for (const cxi of [0, nx]) {
      for (const cyi of [0, ny]) {
        tryAddBond(cornerMullion.get(`${cxi},${cyi},${s}`), colBody.get(`${cxi},${cyi},${s}`), FACADE_BOND);
      }
    }
  }

  for (const rl of roofUnitLinks) {
    for (const target of rl.targets) {
      tryAddBond(rl.bodyId, target, {
        material: rl.material,
        maxForce: rl.maxF,
        maxMoment: rl.maxM,
        ductile: rl.material === StructuralMaterialId.Steel,
      });
    }
  }

  // Priority 4: Drywall Partitions -> Nearest Ceiling/Floor Slabs
  for (const pm of partitionMeta) {
    const slabsUp = storeySlabs[pm.storey];
    let bestUp: number | undefined;
    let bestUpD2 = Infinity;
    for (const sl of slabsUp) {
      const d2 = (sl.x - pm.x) ** 2 + (sl.y - pm.y) ** 2;
      if (d2 < bestUpD2) {
        bestUpD2 = d2;
        bestUp = sl.bodyId;
      }
    }
    tryAddBond(pm.bodyId, bestUp, PARTITION_BOND);
    if (pm.storey > 0) {
      const slabsDown = storeySlabs[pm.storey - 1];
      let bestDown: number | undefined;
      let bestDownD2 = Infinity;
      for (const sl of slabsDown) {
        const d2 = (sl.x - pm.x) ** 2 + (sl.y - pm.y) ** 2;
        if (d2 < bestDownD2) {
          bestDownD2 = d2;
          bestDown = sl.bodyId;
        }
      }
      tryAddBond(pm.bodyId, bestDown, PARTITION_BOND);
    }
  }

  for (const el of elements) {
    if (el.bodyId >= 0) {
      el.bondIds = [...bodyToBonds[el.bodyId]];
    }
  }

  return {
    storeys,
    storeyHeight: H,
    footprint: [nx * BAY_SPACING, ny * BAY_SPACING],
    center: [cx, cy],
    bodies,
    bonds,
    pieces,
    nodes,
    elements,
    bodyToBonds,
    totalMass,
  };
}

// ---------------------------------------------------------------------------
// Multi-Part City Cars & Bending Lamp Posts Builder (compatible with StreetPropsManager)
// ---------------------------------------------------------------------------

interface CarPartTemplate {
  kind: CarPartKind;
  localOffset: Vec3;
  halfExtents: Vec3;
  mass: number;
  isWheel?: boolean;
  isPanel?: boolean;
}

const CAR_PART_TEMPLATES: readonly CarPartTemplate[] = [
  { kind: 'chassis', localOffset: [0.0, 0.0, 0.52], halfExtents: [2.1, 0.925, 0.275], mass: 1.15 },
  { kind: 'cabin', localOffset: [-0.15, 0.0, 1.08], halfExtents: [1.05, 0.825, 0.29], mass: 0.32 },
  { kind: 'hood', localOffset: [1.54, 0.0, 0.86], halfExtents: [0.625, 0.86, 0.07], mass: 0.06, isPanel: true },
  { kind: 'trunk', localOffset: [-1.69, 0.0, 0.86], halfExtents: [0.475, 0.86, 0.07], mass: 0.05, isPanel: true },
  { kind: 'door-l', localOffset: [-0.08, 0.92, 0.68], halfExtents: [0.875, 0.07, 0.325], mass: 0.05, isPanel: true },
  { kind: 'door-r', localOffset: [-0.08, -0.92, 0.68], halfExtents: [0.875, 0.07, 0.325], mass: 0.05, isPanel: true },
  { kind: 'wheel-fl', localOffset: [1.35, 0.86, 0.34], halfExtents: [0.34, 0.14, 0.34], mass: 0.035, isWheel: true },
  { kind: 'wheel-fr', localOffset: [1.35, -0.86, 0.34], halfExtents: [0.34, 0.14, 0.34], mass: 0.035, isWheel: true },
  { kind: 'wheel-rl', localOffset: [-1.35, 0.86, 0.34], halfExtents: [0.34, 0.14, 0.34], mass: 0.035, isWheel: true },
  { kind: 'wheel-rr', localOffset: [-1.35, -0.86, 0.34], halfExtents: [0.34, 0.14, 0.34], mass: 0.035, isWheel: true },
];

interface CarBondSpec {
  a: number;
  b: number;
  jointLocal: Vec3;
  maxForce: number;
  maxMoment: number;
  ductile?: boolean;
  yieldRatio?: number;
  maxPlasticAngle?: number;
  compliance?: number;
}

const CAR_BOND_SPECS: readonly CarBondSpec[] = [
  { a: 0, b: 1, jointLocal: [-0.15, 0.0, 0.79], ...CAR_SHELL_WELD },
  { a: 0, b: 2, jointLocal: [1.45, 0.0, 0.79], maxForce: 14, maxMoment: 5 },
  { a: 0, b: 3, jointLocal: [-1.62, 0.0, 0.79], maxForce: 14, maxMoment: 5 },
  { a: 0, b: 4, jointLocal: [-0.08, 0.88, 0.58], maxForce: 16, maxMoment: 6 },
  { a: 0, b: 5, jointLocal: [-0.08, -0.88, 0.58], maxForce: 16, maxMoment: 6 },
  { a: 1, b: 4, jointLocal: [-0.08, 0.86, 0.94], maxForce: 10, maxMoment: 4 },
  { a: 1, b: 5, jointLocal: [-0.08, -0.86, 0.94], maxForce: 10, maxMoment: 4 },
  { a: 0, b: 6, jointLocal: [1.35, 0.82, 0.36], ...CAR_AXLE_WELD },
  { a: 0, b: 7, jointLocal: [1.35, -0.82, 0.36], ...CAR_AXLE_WELD },
  { a: 0, b: 8, jointLocal: [-1.35, 0.82, 0.36], ...CAR_AXLE_WELD },
  { a: 0, b: 9, jointLocal: [-1.35, -0.82, 0.36], ...CAR_AXLE_WELD },
];

const LAMP_SEGMENT_TEMPLATES: readonly { localOffset: Vec3; halfExtents: Vec3; mass: number }[] = [
  { localOffset: [0.0, 0.0, 1.1], halfExtents: [0.16, 0.16, 1.1], mass: 12.0 },
  { localOffset: [0.0, 0.0, 3.25], halfExtents: [0.11, 0.11, 1.05], mass: 0.18 },
  { localOffset: [0.0, 0.0, 5.3], halfExtents: [0.09, 0.09, 1.0], mass: 0.14 },
  { localOffset: [0.66, 0.0, 6.39], halfExtents: [0.75, 0.11, 0.09], mass: 0.08 },
];

interface CarPlacement {
  x: number;
  y: number;
  heading: number;
  paintId: number;
}

interface LampPlacement {
  x: number;
  y: number;
  yaw: number;
}

function buildDistrictStreetCarsAndProps(
  rng: () => number,
  startBodyId: number,
  startBondId: number,
  streets: { xs: number[]; ys: number[]; width: number },
  parkingLotCenter: [number, number],
  outer: { cars: readonly CarPlacement[]; lamps: readonly LampPlacement[] } = { cars: [], lamps: [] },
): StreetPropsBuildResult {
  const bodies: BodySpawn[] = [];
  const bonds: BondSpawn[] = [];
  const cars: MultiPartCar[] = [];
  const props: BendingProp[] = [];
  const carParts: CarPartMeta[] = [];
  const propParts: PropPartMeta[] = [];

  const carPlacements: CarPlacement[] = [];

  // 1. Open Parking Lot Block: 14 multi-part cars in 2 tight chain-reaction rows (5.2 m pitch < 7.2 m chain radius!)
  const [lotX, lotY] = parkingLotCenter;
  const rowOffsetsY = [-8.0, 8.0];
  for (let r = 0; r < rowOffsetsY.length; r++) {
    for (let k = -3; k <= 3; k++) {
      carPlacements.push({
        x: lotX + k * 4.8 + (rng() - 0.5) * 0.25,
        y: lotY + rowOffsetsY[r] + (rng() - 0.5) * 0.25,
        heading: (r === 0 ? Math.PI * 0.5 : -Math.PI * 0.5) + (rng() - 0.5) * 0.06,
        paintId: pickInt(rng, 0, CAR_PAINT_COUNT - 1),
      });
    }
  }

  // 2. Street-Parked & Queued Multi-Part Cars (18 cars along both N-S and E-W streets, clear of crossings & start lane)
  const kerb = streets.width * 0.5; // 7.0 m
  const curbLane = kerb - 1.5; // 5.5 m from street centerline (cleanly on asphalt inside kerb)
  const streetCarSpecs: Array<{ x: number; y: number; heading: number }> = [
    // West street (x = -29): visible right down the opening sightline!
    { x: -29 - curbLane, y: 52, heading: -Math.PI * 0.5 },
    { x: -29 - curbLane, y: 46, heading: -Math.PI * 0.5 },
    { x: -29 + curbLane, y: 12, heading: Math.PI * 0.5 },
    { x: -29 + curbLane, y: 6, heading: Math.PI * 0.5 },
    { x: -29 + curbLane, y: 0, heading: Math.PI * 0.5 },
    { x: -29 - curbLane, y: -10, heading: -Math.PI * 0.5 },
    { x: -29 + curbLane, y: -50, heading: Math.PI * 0.5 },
    { x: -29 - curbLane, y: -56, heading: -Math.PI * 0.5 },
    // East street (x = +29)
    { x: 29 + curbLane, y: 50, heading: Math.PI * 0.5 },
    { x: 29 - curbLane, y: 10, heading: -Math.PI * 0.5 },
    { x: 29 - curbLane, y: 4, heading: -Math.PI * 0.5 },
    { x: 29 + curbLane, y: -12, heading: Math.PI * 0.5 },
    { x: 29 - curbLane, y: -52, heading: -Math.PI * 0.5 },
    // North street (y = +29)
    { x: -52, y: 29 + curbLane, heading: 0 },
    { x: -6, y: 29 - curbLane, heading: 0 },
    { x: 0, y: 29 - curbLane, heading: 0 },
    { x: 52, y: 29 + curbLane, heading: Math.PI },
    // South street (y = -29)
    { x: -6, y: -29 + curbLane, heading: Math.PI },
    { x: 0, y: -29 + curbLane, heading: Math.PI },
    { x: 52, y: -29 - curbLane, heading: 0 },
  ];
  for (const sc of streetCarSpecs) {
    carPlacements.push({
      x: sc.x,
      y: sc.y,
      heading: sc.heading + (rng() - 0.5) * 0.04,
      paintId: pickInt(rng, 0, CAR_PAINT_COUNT - 1),
    });
  }

  // 2b. The outer ring's cars (its parking lots and kerbs), after the core's so the core keeps its ids.
  for (const c of outer.cars) carPlacements.push(c);

  for (let cIdx = 0; cIdx < carPlacements.length; cIdx++) {
    const spec = carPlacements[cIdx];
    const carPaint = ((spec.paintId % CAR_PAINT_COUNT) + CAR_PAINT_COUNT) % CAR_PAINT_COUNT;
    const quat = quatFromAxisZ(spec.heading);
    const carOrigin: Vec3 = [spec.x, spec.y, 0];

    const bodyIds: number[] = [];
    const panelBodyIds: number[] = [];
    const wheelBodyIds: number[] = [];
    let chassisBodyId = -1;
    let cabinBodyId = -1;

    for (let pIdx = 0; pIdx < CAR_PART_TEMPLATES.length; pIdx++) {
      const tmpl = CAR_PART_TEMPLATES[pIdx];
      const bodyId = startBodyId + bodies.length;
      const pos = add3(carOrigin, rotateXY(tmpl.localOffset, spec.heading));
      const paintId = tmpl.isWheel ? CAR_WHEEL_PAINT_ID : carPaint;
      const baseFlags = packBodyPaint(BodyFlag.Car | BodyFlag.Sleeping, paintId);

      bodies.push({
        pos,
        quat: [quat[0], quat[1], quat[2], quat[3]],
        halfExtents: [tmpl.halfExtents[0], tmpl.halfExtents[1], tmpl.halfExtents[2]],
        mass: tmpl.mass,
        shapeId: SHAPE_OBB,
        friction: tmpl.isWheel ? 0.92 : 0.58,
        restitution: 0.08,
        flags: baseFlags,
      });

      bodyIds.push(bodyId);
      if (tmpl.kind === 'chassis') chassisBodyId = bodyId;
      else if (tmpl.kind === 'cabin') cabinBodyId = bodyId;
      else if (tmpl.isPanel) panelBodyIds.push(bodyId);
      else if (tmpl.isWheel) wheelBodyIds.push(bodyId);

      carParts.push({
        bodyId,
        carId: cIdx,
        kind: tmpl.kind,
        localOffset: [tmpl.localOffset[0], tmpl.localOffset[1], tmpl.localOffset[2]],
        halfExtents: [tmpl.halfExtents[0], tmpl.halfExtents[1], tmpl.halfExtents[2]],
        dynamicMass: tmpl.mass,
        flags: packBodyPaint(BodyFlag.Car, paintId),
        paintId,
      });
    }

    const bondIds: number[] = [];
    for (let bIdx = 0; bIdx < CAR_BOND_SPECS.length; bIdx++) {
      const bs = CAR_BOND_SPECS[bIdx];
      const partA = CAR_PART_TEMPLATES[bs.a];
      const partB = CAR_PART_TEMPLATES[bs.b];
      const anchorA = sub3(bs.jointLocal, partA.localOffset);
      const anchorB = sub3(bs.jointLocal, partB.localOffset);
      const axisLocal = normalize3(sub3(partB.localOffset, partA.localOffset), [0, 0, 1]);
      const bondId = startBondId + bonds.length;

      bonds.push({
        bodyA: bodyIds[bs.a],
        bodyB: bodyIds[bs.b],
        anchorA,
        anchorB,
        relQuat: [0, 0, 0, 1],
        axisLocal,
        material: StructuralMaterialId.Steel,
        maxForce: bs.maxForce,
        maxMoment: bs.maxMoment,
        ductile: bs.ductile ?? false,
        yieldRatio: bs.yieldRatio ?? 1.0,
        maxPlasticAngle: bs.maxPlasticAngle ?? 0.08,
        compliance: bs.compliance ?? 0,
      });
      bondIds.push(bondId);
    }

    cars.push({
      id: cIdx,
      center: [spec.x, spec.y, 0.72],
      heading: spec.heading,
      paintId: carPaint,
      bodyIds,
      chassisBodyId,
      cabinBodyId,
      panelBodyIds,
      wheelBodyIds,
      bondIds,
      heat: 0,
      fuseTimer: -1,
      crushed: false,
      exploded: false,
      chained: false,
      burnRemaining: 0,
    });
  }

  // 3. 20 Plastically Bending 4-Segment Steel Street Lamp Posts along intersections & sidewalks
  const lampOff = kerb + 1.0; // 8.0 m from street centerline (cleanly on sidewalk)
  const lampPlacements: LampPlacement[] = [
    // 4 corners at each of the 4 intersections = 16 intersection lamps (luminaire arm aims inward over street)
    ...streets.xs.flatMap((cx) =>
      streets.ys.flatMap((cy) => [
        { x: cx - lampOff, y: cy - lampOff, yaw: 0 },
        { x: cx + lampOff, y: cy - lampOff, yaw: Math.PI },
        { x: cx - lampOff, y: cy + lampOff, yaw: 0 },
        { x: cx + lampOff, y: cy + lampOff, yaw: Math.PI },
      ]),
    ),
    // 4 mid-block avenue lamps along west & east streets
    { x: -29 - lampOff, y: 0, yaw: 0 },
    { x: -29 + lampOff, y: 58, yaw: Math.PI },
    { x: 29 + lampOff, y: 0, yaw: Math.PI },
    { x: 29 - lampOff, y: -58, yaw: 0 },
  ];

  // 3b. The outer ring's lamps, after the core's.
  for (const l of outer.lamps) lampPlacements.push(l);

  for (let lIdx = 0; lIdx < lampPlacements.length; lIdx++) {
    const lp = lampPlacements[lIdx];
    const quat = quatFromAxisZ(lp.yaw);
    const basePos: Vec3 = [lp.x, lp.y, 0];

    const bodyIds: number[] = [];
    for (let sIdx = 0; sIdx < LAMP_SEGMENT_TEMPLATES.length; sIdx++) {
      const seg = LAMP_SEGMENT_TEMPLATES[sIdx];
      const bodyId = startBodyId + bodies.length;
      const pos = add3(basePos, rotateXY(seg.localOffset, lp.yaw));
      const propFlags = (BodyFlag.Prop | BodyFlag.Steel | BodyFlag.Sleeping) >>> 0;

      bodies.push({
        pos,
        quat: [quat[0], quat[1], quat[2], quat[3]],
        halfExtents: [seg.halfExtents[0], seg.halfExtents[1], seg.halfExtents[2]],
        mass: seg.mass,
        shapeId: SHAPE_OBB,
        friction: sIdx === 0 ? 1.0 : 0.62,
        restitution: 0.06,
        flags: propFlags,
      });

      bodyIds.push(bodyId);
      propParts.push({
        bodyId,
        propId: lIdx,
        segmentIndex: sIdx,
        localOffset: [seg.localOffset[0], seg.localOffset[1], seg.localOffset[2]],
        halfExtents: [seg.halfExtents[0], seg.halfExtents[1], seg.halfExtents[2]],
        dynamicMass: seg.mass,
        flags: (BodyFlag.Prop | BodyFlag.Steel) >>> 0,
      });
    }

    const bondIds: number[] = [];
    const jointConfigs: Array<{ a: number; b: number; jointLocal: Vec3; axis: Vec3; maxForce: number; maxMoment: number }> = [
      { a: 0, b: 1, jointLocal: [0, 0, 2.2], axis: [0, 0, 1], maxForce: 85, maxMoment: 18 },
      { a: 1, b: 2, jointLocal: [0, 0, 4.3], axis: [0, 0, 1], maxForce: 70, maxMoment: 16 },
      { a: 2, b: 3, jointLocal: [0, 0, 6.3], axis: [1, 0, 0], maxForce: 45, maxMoment: 12 },
    ];
    for (const jc of jointConfigs) {
      const segA = LAMP_SEGMENT_TEMPLATES[jc.a];
      const segB = LAMP_SEGMENT_TEMPLATES[jc.b];
      const bondId = startBondId + bonds.length;
      bonds.push({
        bodyA: bodyIds[jc.a],
        bodyB: bodyIds[jc.b],
        anchorA: sub3(jc.jointLocal, segA.localOffset),
        anchorB: sub3(jc.jointLocal, segB.localOffset),
        relQuat: [0, 0, 0, 1],
        axisLocal: jc.axis,
        material: StructuralMaterialId.Steel,
        maxForce: jc.maxForce,
        maxMoment: jc.maxMoment,
        ductile: true,
        yieldRatio: 0.42,
        maxPlasticAngle: 0.65,
        compliance: 0,
      });
      bondIds.push(bondId);
    }

    props.push({
      id: lIdx,
      kind: 'lamp-post',
      basePos,
      bodyIds,
      bondIds,
      bent: false,
      snapped: false,
    });
  }

  return {
    bodies,
    bonds,
    cars,
    props,
    carParts,
    propParts,
    startBodyId,
    startBondId,
  };
}

// ---------------------------------------------------------------------------
// SweepGridV2: Pure-CPU Fast Swept-Capsule Collision + DeformableHeightfield
// ---------------------------------------------------------------------------

export interface SweepEntryMeta {
  kind: 'piece' | 'pane';
  building: number;
  material: MaterialName;
  /** Global bodyId (for 'piece') or global paneId (for 'pane'). */
  id: number;
}

const MAT_NAME_TO_CODE: Record<MaterialName, number> = {
  concrete: 0,
  brick: 1,
  glass: 2,
  steel: 3,
  vehicle: 4,
};

const CODE_TO_MAT_NAME: readonly MaterialName[] = ['concrete', 'brick', 'glass', 'steel', 'vehicle'];

export class SweepGridV2 {
  readonly cell: number;
  /** Entry ID offset where global glass pane IDs begin: entryId = paneEntryOffset + globalPaneId. */
  paneEntryOffset: number;

  private capacity: number;
  private nextDynamicId: number;
  private readonly cells = new Map<number, number[]>();
  private lo: Float32Array;
  private hi: Float32Array;
  private present: Uint8Array;
  private stamp: Uint32Array;
  private kindCode: Uint8Array; // 0 = piece, 1 = pane
  private matCode: Uint8Array; // 0..4 index into CODE_TO_MAT_NAME
  private bldgId: Int16Array;
  private refId: Int32Array;
  private tick = 0;

  constructor(initialCapacity = 16384, paneEntryOffset = 12000, cell = 4.0) {
    this.cell = cell;
    this.paneEntryOffset = Math.max(0, paneEntryOffset);
    this.capacity = Math.max(256, initialCapacity);
    this.nextDynamicId = this.capacity;

    this.lo = new Float32Array(3 * this.capacity);
    this.hi = new Float32Array(3 * this.capacity);
    this.present = new Uint8Array(this.capacity);
    this.stamp = new Uint32Array(this.capacity);
    this.kindCode = new Uint8Array(this.capacity);
    this.matCode = new Uint8Array(this.capacity);
    this.bldgId = new Int16Array(this.capacity);
    this.refId = new Int32Array(this.capacity);
  }

  private ensureCapacity(id: number): void {
    if (id < this.capacity) return;
    let nextCap = this.capacity;
    while (nextCap <= id) nextCap = Math.max(nextCap * 2, id + 256);

    const growF32 = (old: Float32Array, stride: number) => {
      const n = new Float32Array(nextCap * stride);
      n.set(old);
      return n;
    };
    const growU8 = (old: Uint8Array) => {
      const n = new Uint8Array(nextCap);
      n.set(old);
      return n;
    };
    const growU32 = (old: Uint32Array) => {
      const n = new Uint32Array(nextCap);
      n.set(old);
      return n;
    };
    const growI16 = (old: Int16Array) => {
      const n = new Int16Array(nextCap);
      n.set(old);
      return n;
    };
    const growI32 = (old: Int32Array) => {
      const n = new Int32Array(nextCap);
      n.set(old);
      return n;
    };

    this.lo = growF32(this.lo, 3);
    this.hi = growF32(this.hi, 3);
    this.present = growU8(this.present);
    this.stamp = growU32(this.stamp);
    this.kindCode = growU8(this.kindCode);
    this.matCode = growU8(this.matCode);
    this.bldgId = growI16(this.bldgId);
    this.refId = growI32(this.refId);
    this.capacity = nextCap;
  }

  private key(i: number, j: number, k: number): number {
    return ((i + 4096) * 8192 + (j + 4096)) * 512 + (k + 64);
  }

  /** Insert or update an indexed box entry at `entryId`. */
  insert(entryId: number, lo: ArrayLike<number>, hi: ArrayLike<number>, meta: SweepEntryMeta): void {
    this.ensureCapacity(entryId);
    if (entryId >= this.nextDynamicId) {
      this.nextDynamicId = entryId + 1;
    }

    const o = 3 * entryId;
    this.lo[o] = lo[0];
    this.lo[o + 1] = lo[1];
    this.lo[o + 2] = lo[2];
    this.hi[o] = hi[0];
    this.hi[o + 1] = hi[1];
    this.hi[o + 2] = hi[2];
    this.present[entryId] = 1;
    this.kindCode[entryId] = meta.kind === 'pane' ? 1 : 0;
    this.matCode[entryId] = MAT_NAME_TO_CODE[meta.material] ?? 0;
    this.bldgId[entryId] = meta.building;
    this.refId[entryId] = meta.id;

    const c = this.cell;
    const ix0 = Math.floor(lo[0] / c);
    const ix1 = Math.floor(hi[0] / c);
    const iy0 = Math.floor(lo[1] / c);
    const iy1 = Math.floor(hi[1] / c);
    const iz0 = Math.floor(lo[2] / c);
    const iz1 = Math.floor(hi[2] / c);

    for (let i = ix0; i <= ix1; i++) {
      for (let j = iy0; j <= iy1; j++) {
        for (let k = iz0; k <= iz1; k++) {
          const kId = this.key(i, j, k);
          const list = this.cells.get(kId);
          if (!list) this.cells.set(kId, [entryId]);
          else if (list[list.length - 1] !== entryId) list.push(entryId);
        }
      }
    }
  }

  /**
   * Add a dynamic box (e.g. settled rubble chunk or custom obstacle) to the grid.
   * Returns its assigned `entryId` so it can later be removed via `remove(entryId)`.
   */
  addDynamicBox(
    lo: Vec3,
    hi: Vec3,
    meta: Partial<SweepEntryMeta> & { entryId?: number } = {},
  ): number {
    const entryId = meta.entryId !== undefined && meta.entryId >= 0 ? meta.entryId : this.nextDynamicId++;
    this.insert(entryId, lo, hi, {
      kind: meta.kind ?? 'piece',
      building: meta.building ?? -1,
      material: meta.material ?? 'concrete',
      id: meta.id ?? entryId,
    });
    return entryId;
  }

  /** Remove entry `entryId` in O(1). */
  remove(entryId: number): void {
    if (entryId >= 0 && entryId < this.capacity) {
      this.present[entryId] = 0;
    }
  }

  /** Remove a global body index (building piece, car part, or lamp segment). */
  removeBody(globalBodyId: number): void {
    this.remove(globalBodyId);
  }

  /** Remove a global glass pane index. */
  removePane(globalPaneId: number): void {
    this.remove(this.paneEntryOffset + globalPaneId);
  }

  has(entryId: number): boolean {
    return entryId >= 0 && entryId < this.capacity && this.present[entryId] === 1;
  }

  clear(): void {
    this.cells.clear();
    this.present.fill(0);
  }

  /** Populate (or repopulate on reset) all standing pieces, alive glass panes, cars & lamp posts. */
  populateFromDistrict(data: {
    buildings: BuildingV2Entry[];
    streetPropsBuild: StreetPropsBuildResult;
    bodies: BodySpawn[];
    totalGlassPanes: number;
  }): void {
    this.clear();
    this.paneEntryOffset = data.bodies.length;
    const neededCap = data.bodies.length + data.totalGlassPanes + 256;
    this.ensureCapacity(neededCap - 1);
    this.nextDynamicId = data.bodies.length + data.totalGlassPanes;

    // 1. Standing building pieces
    for (let b = 0; b < data.buildings.length; b++) {
      const entry = data.buildings[b];
      const pieces = entry.data.pieces;
      const bodies = entry.data.bodies;
      for (let localId = 0; localId < pieces.length; localId++) {
        if (entry.sim.standing[localId] !== 1) continue;
        const p = pieces[localId];
        const body = bodies[localId];
        const globalId = entry.bodyOffset + localId;
        const [hx, hy, hz] = computeAabbHalfExtents(body.halfExtents, body.quat);
        const mat: MaterialName =
          p.material === StructuralMaterialId.Steel
            ? 'steel'
            : p.material === StructuralMaterialId.Brick
              ? 'brick'
              : 'concrete';
        this.insert(
          globalId,
          [p.pos[0] - hx, p.pos[1] - hy, p.pos[2] - hz],
          [p.pos[0] + hx, p.pos[1] + hy, p.pos[2] + hz],
          { kind: 'piece', building: b, material: mat, id: globalId },
        );
      }

      // 2. Alive intact/cracked/partial glass panes
      const panes = entry.glass.panes;
      for (let lp = 0; lp < panes.length; lp++) {
        const pane = panes[lp];
        if (pane.stage === 'broken' || pane.sectorMask === 0) continue;
        const globalPaneId = entry.paneOffset + lp;
        const hx = Math.abs(pane.right[0]) * pane.halfWidth + Math.abs(pane.normal[0]) * 0.04;
        const hy = Math.abs(pane.right[1]) * pane.halfWidth + Math.abs(pane.normal[1]) * 0.04;
        const hz = pane.halfHeight;
        this.insert(
          this.paneEntryOffset + globalPaneId,
          [pane.pos[0] - hx, pane.pos[1] - hy, pane.pos[2] - hz],
          [pane.pos[0] + hx, pane.pos[1] + hy, pane.pos[2] + hz],
          { kind: 'pane', building: b, material: 'glass', id: globalPaneId },
        );
      }
    }

    // 3. Parked cars & bending lamp posts (building = -1)
    const { startBodyId, bodies: streetBodies, cars, props } = data.streetPropsBuild;
    const carBodySet = new Set<number>();
    for (const car of cars) {
      for (const bid of car.bodyIds) carBodySet.add(bid);
    }
    const propBodySet = new Set<number>();
    for (const pr of props) {
      for (const bid of pr.bodyIds) propBodySet.add(bid);
    }
    for (let i = 0; i < streetBodies.length; i++) {
      const globalId = startBodyId + i;
      const body = streetBodies[i];
      const [hx, hy, hz] = computeAabbHalfExtents(body.halfExtents, body.quat);
      const mat: MaterialName = carBodySet.has(globalId) ? 'vehicle' : propBodySet.has(globalId) ? 'steel' : 'concrete';
      this.insert(
        globalId,
        [body.pos[0] - hx, body.pos[1] - hy, body.pos[2] - hz],
        [body.pos[0] + hx, body.pos[1] + hy, body.pos[2] + hz],
        { kind: 'piece', building: -1, material: mat, id: globalId },
      );
    }
  }

  /**
   * Swept-capsule collision against all indexed building pieces, glass panes, street props,
   * dynamic boxes, and exact analytic/bisected collision against `DeformableHeightfield`
   * (or flat z = 0 if omitted).
   */
  sweep(
    from: Vec3,
    to: Vec3,
    radius: number,
    heightfield?: DeformableHeightfield,
  ): SweepHit | null {
    const dx = to[0] - from[0];
    const dy = to[1] - from[1];
    const dz = to[2] - from[2];
    const length = Math.hypot(dx, dy, dz);

    // 1. Box grid sweep (ray vs Minkowski-inflated AABBs)
    const c = this.cell;
    const steps = Math.max(1, Math.ceil(length / c));
    const stamp = ++this.tick;

    let bestT = Infinity;
    let bestId = -1;
    let bestAxis = 0;
    let bestSign = 0;

    for (let s = 0; s < steps; s++) {
      const t0 = s / steps;
      const t1 = (s + 1) / steps;
      if (bestT <= t0) break;

      const x0 = from[0] + dx * t0, x1 = from[0] + dx * t1;
      const y0 = from[1] + dy * t0, y1 = from[1] + dy * t1;
      const z0 = from[2] + dz * t0, z1 = from[2] + dz * t1;

      const ix0 = Math.floor((Math.min(x0, x1) - radius) / c);
      const ix1 = Math.floor((Math.max(x0, x1) + radius) / c);
      const iy0 = Math.floor((Math.min(y0, y1) - radius) / c);
      const iy1 = Math.floor((Math.max(y0, y1) + radius) / c);
      const iz0 = Math.floor((Math.min(z0, z1) - radius) / c);
      const iz1 = Math.floor((Math.max(z0, z1) + radius) / c);

      for (let i = ix0; i <= ix1; i++) {
        for (let j = iy0; j <= iy1; j++) {
          for (let k = iz0; k <= iz1; k++) {
            const list = this.cells.get(this.key(i, j, k));
            if (!list) continue;
            for (let m = 0; m < list.length; m++) {
              const id = list[m];
              if (this.stamp[id] === stamp || this.present[id] === 0) continue;
              this.stamp[id] = stamp;

              const o = 3 * id;
              let enter = -Infinity;
              let exit = Infinity;
              let axis = 0;
              let sign = 0;

              // X slab
              const lx = this.lo[o] - radius;
              const hx = this.hi[o] + radius;
              if (Math.abs(dx) < 1e-12) {
                if (from[0] < lx || from[0] > hx) continue;
              } else {
                const ta = (lx - from[0]) / dx;
                const tb = (hx - from[0]) / dx;
                const near = ta < tb ? ta : tb;
                const far = ta < tb ? tb : ta;
                if (near > enter) {
                  enter = near;
                  axis = 0;
                  sign = dx > 0 ? -1 : 1;
                }
                if (far < exit) exit = far;
              }

              // Y slab
              const ly = this.lo[o + 1] - radius;
              const hy = this.hi[o + 1] + radius;
              if (Math.abs(dy) < 1e-12) {
                if (from[1] < ly || from[1] > hy) continue;
              } else {
                const ta = (ly - from[1]) / dy;
                const tb = (hy - from[1]) / dy;
                const near = ta < tb ? ta : tb;
                const far = ta < tb ? tb : ta;
                if (near > enter) {
                  enter = near;
                  axis = 1;
                  sign = dy > 0 ? -1 : 1;
                }
                if (far < exit) exit = far;
              }

              // Z slab
              const lz = this.lo[o + 2] - radius;
              const hz = this.hi[o + 2] + radius;
              if (Math.abs(dz) < 1e-12) {
                if (from[2] < lz || from[2] > hz) continue;
              } else {
                const ta = (lz - from[2]) / dz;
                const tb = (hz - from[2]) / dz;
                const near = ta < tb ? ta : tb;
                const far = ta < tb ? tb : ta;
                if (near > enter) {
                  enter = near;
                  axis = 2;
                  sign = dz > 0 ? -1 : 1;
                }
                if (far < exit) exit = far;
              }

              if (enter > exit || exit < 0 || enter > 1) continue;
              const t = enter > 0 ? enter : 0;
              if (t < bestT) {
                bestT = t;
                bestId = id;
                bestAxis = axis;
                bestSign = enter < 0 ? 0 : sign;
              }
            }
          }
        }
      }
    }

    // 2. Analytic / high-precision DeformableHeightfield ground sweep
    const groundHit = this.sweepGround(from, to, dx, dy, dz, length, radius, heightfield, bestT);
    if (groundHit && groundHit.t < bestT) {
      return {
        point: groundHit.point,
        normal: groundHit.normal,
        distance: groundHit.t * length,
        building: -1,
        material: 'ground',
        kind: 'ground',
        id: -1,
      };
    }

    if (bestId < 0) return null;

    const point: Vec3 = [from[0] + dx * bestT, from[1] + dy * bestT, from[2] + dz * bestT];
    const normal: Vec3 = [0, 0, 0];
    if (bestSign !== 0) {
      normal[bestAxis] = bestSign;
    } else if (length > 0) {
      normal[0] = -dx / length;
      normal[1] = -dy / length;
      normal[2] = -dz / length;
    } else {
      normal[2] = 1;
    }

    return {
      point,
      normal,
      distance: bestT * length,
      building: this.bldgId[bestId],
      material: CODE_TO_MAT_NAME[this.matCode[bestId]] ?? 'concrete',
      kind: this.kindCode[bestId] === 1 ? 'pane' : 'piece',
      id: this.refId[bestId],
    };
  }

  private sweepGround(
    from: Vec3,
    _to: Vec3,
    dx: number,
    dy: number,
    dz: number,
    length: number,
    radius: number,
    heightfield: DeformableHeightfield | undefined,
    maxT: number,
  ): { t: number; point: Vec3; normal: Vec3 } | null {
    const tCap = maxT < 1 ? maxT : 1;

    // Flat z = 0 fast path when no heightfield is supplied
    if (!heightfield) {
      const tg = from[2] <= radius ? (dz <= 0 || length < 1e-8 ? 0 : Infinity) : dz < 0 ? (radius - from[2]) / dz : Infinity;
      if (tg <= tCap) {
        return {
          t: tg,
          point: [from[0] + dx * tg, from[1] + dy * tg, from[2] + dz * tg],
          normal: [0, 0, 1],
        };
      }
      return null;
    }

    const horizDist = Math.hypot(dx, dy);

    // O(1) exact vertical probe fast path (most frequent foot/grounding query!)
    if (horizDist < 1e-6) {
      const h = heightfield.sampleHeight(from[0], from[1]);
      const n = heightfield.sampleNormal(from[0], from[1]);
      const surfZ = h + radius;
      if (from[2] <= surfZ) {
        if (dz <= 0 || length < 1e-8) {
          return { t: 0, point: [from[0], from[1], from[2]], normal: n };
        }
        return null;
      }
      if (dz < 0) {
        const tg = (surfZ - from[2]) / dz;
        if (tg >= 0 && tg <= tCap) {
          return { t: tg, point: [from[0], from[1], surfZ], normal: n };
        }
      }
      return null;
    }

    // General 3D segment march + 10-step bisection against continuous bilinear heightfield
    const evalClearance = (t: number): number => {
      const px = from[0] + dx * t;
      const py = from[1] + dy * t;
      const pz = from[2] + dz * t;
      return pz - (heightfield.sampleHeight(px, py) + radius);
    };

    const g0 = evalClearance(0);
    if (g0 <= 0) {
      const n0 = heightfield.sampleNormal(from[0], from[1]);
      const movingInto = dx * n0[0] + dy * n0[1] + dz * n0[2] <= 1e-4;
      if (movingInto || g0 < -0.05) {
        return { t: 0, point: [from[0], from[1], from[2]], normal: n0 };
      }
    }

    const cellStep = Math.max(0.25, Math.min(heightfield.cellSizeX, heightfield.cellSizeY) * 0.5);
    const numSteps = Math.max(4, Math.min(256, Math.ceil((horizDist * tCap) / cellStep)));
    let prevT = 0;
    let prevG = g0;

    for (let i = 1; i <= numSteps; i++) {
      const curT = (i / numSteps) * tCap;
      const curG = evalClearance(curT);
      if (prevG > 0 && curG <= 0) {
        // Refine exact crossing to < 1e-4 precision via bisection
        let loT = prevT;
        let hiT = curT;
        for (let iter = 0; iter < 10; iter++) {
          const midT = (loT + hiT) * 0.5;
          if (evalClearance(midT) > 0) loT = midT;
          else hiT = midT;
        }
        const tg = hiT;
        const hx = from[0] + dx * tg;
        const hy = from[1] + dy * tg;
        const hz = from[2] + dz * tg;
        return {
          t: tg,
          point: [hx, hy, hz],
          normal: heightfield.sampleNormal(hx, hy),
        };
      }
      prevT = curT;
      prevG = curG;
    }

    return null;
  }
}

function computeAabbHalfExtents(halfExtents: Vec3, quat?: Quat): Vec3 {
  if (!quat || (quat[0] === 0 && quat[1] === 0 && quat[2] === 0)) {
    return [halfExtents[0], halfExtents[1], halfExtents[2]];
  }
  const [qx, qy, qz, qw] = quat;
  const xx = qx * qx, yy = qy * qy, zz = qz * qz;
  const xy = qx * qy, xz = qx * qz, yz = qy * qz;
  const wx = qw * qx, wy = qw * qy, wz = qw * qz;

  const m00 = Math.abs(1 - 2 * (yy + zz));
  const m01 = Math.abs(2 * (xy - wz));
  const m02 = Math.abs(2 * (xz + wy));
  const m10 = Math.abs(2 * (xy + wz));
  const m11 = Math.abs(1 - 2 * (xx + zz));
  const m12 = Math.abs(2 * (yz - wx));
  const m20 = Math.abs(2 * (xz - wy));
  const m21 = Math.abs(2 * (yz + wx));
  const m22 = Math.abs(1 - 2 * (xx + yy));

  const [hx, hy, hz] = halfExtents;
  return [
    m00 * hx + m01 * hy + m02 * hz,
    m10 * hx + m11 * hy + m12 * hz,
    m20 * hx + m21 * hy + m22 * hz,
  ];
}

// ---------------------------------------------------------------------------
// Public DistrictV2Data & BuildingV2Entry Contracts
// ---------------------------------------------------------------------------

export interface BuildingV2Entry {
  id: number;
  spec: DistrictBuildingV2Spec;
  data: HeroBuildingData;
  /** Global body index range [bodyOffset, bodyOffset + bodyCount) in GpuAvbdSolver. */
  bodyOffset: number;
  bodyCount: number;
  /** Global bond index range [bondOffset, bondOffset + bondCount) in GpuAvbdSolver. */
  bondOffset: number;
  bondCount: number;
  /** Global glass pane index range [paneOffset, paneOffset + paneCount). */
  paneOffset: number;
  paneCount: number;
  /** Independent local 0..bodyCount-1 6-DOF structural damage controller. */
  sim: HeroBuildingSim;
  /** Independent local 3-stage glass system (extends HeroGlassSystem). */
  glass: DistrictGlassSystem;
  /** Independent local rebar cage store (world-space rods, local hostBodyId). */
  rebar: RebarCageStore;
  lo: Vec3;
  hi: Vec3;
  value: number;
  down: boolean;
}

export interface DistrictV2Data {
  seed: number;
  /** Compatible District metadata for World.district, startOf(district), and World.stats(). */
  district: District;
  /** One BuildingV2Entry a building: the core's 10, then the outer ring's. */
  buildings: BuildingV2Entry[];
  /** Flat BodySpawn[] for GpuAvbdSolver (index 0 = KINEMATIC_PROXY_BODY_ID). */
  bodies: BodySpawn[];
  /** Flat BondSpawn[] with global body indices for GpuAvbdSolver. */
  bonds: BondSpawn[];
  /** Global-indexed multi-part cars & bending lamp posts build data. */
  streetPropsBuild: StreetPropsBuildResult;
  /** Ready-to-use StreetPropsManager managing all cars and lamp posts. */
  streetProps: StreetPropsManager;
  /** Center [x, y] of the core's open parking lot block (the original 3x3 district's one lot). */
  parkingLotCenter: [number, number];
  /** Centres [x, y] of every open parking lot block, the core's first. Each is a 44 m square block. */
  parkingLots: [number, number][];
  /** Buildings 0..coreBuildingCount-1 are the original 3x3 core's; the rest are the outer ring's. */
  coreBuildingCount: number;
  /** O(1) lookup: global bodyId -> building index, or -1 for proxy/cars/lamps. */
  bodyToBuilding: Int32Array;
  /** O(1) lookup: global bodyId -> local bodyId inside building entry, or -1. */
  bodyToLocal: Int32Array;
  /** O(1) lookup: global bodyId -> replacement value in dollars. */
  bodyToValue: Float32Array;
  /** O(1) lookup: global paneId -> building index. */
  paneToBuilding: Int32Array;
  /** O(1) lookup: global paneId -> local pane index inside building's glass.panes[]. */
  paneToLocal: Int32Array;
  totalBuildingBodies: number;
  totalBuildingBonds: number;
  totalGlassPanes: number;
  totalCars: number;
  totalLampPosts: number;
  /** Pre-populated fast CPU swept-capsule collision grid. */
  sweepGrid: SweepGridV2;
}

// ---------------------------------------------------------------------------
// Replacement Cost Helpers (matching src/world/building.ts scale)
// ---------------------------------------------------------------------------

function pieceDollarValue(p: HeroPieceMeta): number {
  const vol = 8 * p.halfExtents[0] * p.halfExtents[1] * p.halfExtents[2];
  switch (p.kind) {
    case 'steel-column':
    case 'steel-girder':
      return Math.round(vol * 1450);
    case 'core-wall':
    case 'core-stair':
      return Math.round(vol * 1150);
    case 'slab':
      return Math.round(vol * 950);
    case 'facade':
      return Math.round(vol * 1500);
    case 'partition':
      return Math.round(vol * 420);
    case 'roof-unit':
      return Math.round(vol * 900);
  }
}

function heroKindToDistrictKind(kind: HeroElementKind): Kind {
  switch (kind) {
    case 'steel-column':
    case 'steel-girder':
      return Kind.Column;
    case 'core-wall':
    case 'core-stair':
      return Kind.Wall;
    case 'slab':
      return Kind.Slab;
    case 'facade':
    case 'partition':
      return Kind.Panel;
    case 'roof-unit':
      return Kind.Roof;
  }
}

function structuralMatToDistrictMat(mat: StructuralMaterialId): Material {
  switch (mat) {
    case StructuralMaterialId.Steel:
      return Material.Steel;
    case StructuralMaterialId.Brick:
      return Material.Brick;
    default:
      return Material.Concrete;
  }
}

// ---------------------------------------------------------------------------
// Full 10-Building District v2 Generator
// ---------------------------------------------------------------------------

interface LotPlan {
  i: number;
  j: number;
  x: number;
  y: number;
  split: -1 | 0 | 1; // -1 = full block, 0 = split along X, 1 = split along Y
  near: number[];
  storeys: number;
  bays: [number, number];
  archetype: BuildingArchetype;
  facadeTone: number;
}

/** The 16 outer-ring blocks of the 5x5 city, in a fixed order (row by row from the south-west). */
function outerRingBlocks(): [number, number][] {
  const out: [number, number][] = [];
  for (let j = -DISTRICT_V2_RINGS; j <= DISTRICT_V2_RINGS; j++) {
    for (let i = -DISTRICT_V2_RINGS; i <= DISTRICT_V2_RINGS; i++) {
      if (Math.max(Math.abs(i), Math.abs(j)) > DISTRICT_V2_CORE_RINGS) out.push([i, j]);
    }
  }
  return out;
}

/**
 * Plans the outer ring on its own random stream, so the core's draws (and so its buildings, cars
 * and lamps) are the ones the 3x3 city had for the same seed. Of the 16 blocks, 2 are open parking
 * lots (never side by side), 5 hold two mid-rises and 9 one: 19 buildings, 6 to 14 storeys, the
 * same steel-frame and RC archetypes and support rules as the core, every piece breakable.
 */
function planOuterLots(rng: () => number, core: readonly LotPlan[]): { lots: LotPlan[]; parking: [number, number][] } {
  const PITCH = DISTRICT_V2_PITCH;
  const blocks = shuffle(rng, outerRingBlocks());
  const first = blocks[0];
  const second = blocks.find((b) => Math.max(Math.abs(b[0] - first[0]), Math.abs(b[1] - first[1])) >= 2)!;
  const parkingBlocks = [first, second];
  const rest = blocks.filter((b) => b !== first && b !== second);
  const doubles = new Set(rest.slice(0, 5));

  const lots: LotPlan[] = [];
  for (const block of rest) {
    const [i, j] = block;
    const cx = i * PITCH;
    const cy = j * PITCH;
    if (doubles.has(block)) {
      const alongX = rng() < 0.5;
      for (const side of [-1, 1]) {
        lots.push({
          i,
          j,
          x: cx + (alongX ? side * 10.5 : 0),
          y: cy + (alongX ? 0 : side * 10.5),
          split: alongX ? 0 : 1,
          near: [],
          storeys: 8,
          bays: [2, 2],
          archetype: 'rc-concrete',
          facadeTone: 0,
        });
      }
    } else {
      lots.push({ i, j, x: cx, y: cy, split: -1, near: [], storeys: 10, bays: [2, 3], archetype: 'steel-frame', facadeTone: 0 });
    }
  }

  // Neighbours across the whole city: `near` indexes [...core, ...lots]. Core lots stay as they are.
  const all = [...core, ...lots];
  const off = core.length;
  for (let m = 0; m < lots.length; m++) {
    const a = lots[m];
    a.near = [];
    for (let n = 0; n < all.length; n++) {
      if (n === off + m) continue;
      if (Math.abs(a.i - all[n].i) + Math.abs(a.j - all[n].j) <= 1) a.near.push(n);
    }
  }
  const clash = (key: (l: LotPlan) => number, apart: number): number => {
    let c = 0;
    for (const l of lots) for (const k of l.near) if (Math.abs(key(l) - key(all[k])) < apart) c++;
    return c;
  };
  const settle = (key: (l: LotPlan) => number, apart: number, swap: (a: LotPlan, b: LotPlan) => void, ok: () => boolean, tries: number) => {
    for (let t = 0; t < tries && clash(key, apart) > 0; t++) {
      const a = lots[pickInt(rng, 0, lots.length - 1)];
      const b = lots[pickInt(rng, 0, lots.length - 1)];
      const before = clash(key, apart);
      swap(a, b);
      if (clash(key, apart) > before || !ok()) swap(a, b);
    }
  };

  // Heights: mid-rise, 6 to 14 storeys; a lot that shares its block stays at 11 or under.
  const singles = lots.filter((l) => l.split < 0);
  const halves = lots.filter((l) => l.split >= 0);
  const singleHeights = shuffle(rng, [7, 8, 9, 10, 11, 12, 13, 14, 12]);
  const halfHeights = shuffle(rng, [6, 7, 8, 9, 10, 11, 6, 8, 9, 10]);
  singles.forEach((l, k) => (l.storeys = singleHeights[k % singleHeights.length]));
  halves.forEach((l, k) => (l.storeys = halfHeights[k % halfHeights.length]));
  const halvesLow = () => !halves.some((l) => l.storeys > 11);
  settle((l) => l.storeys, 2, (a, b) => ([a.storeys, b.storeys] = [b.storeys, a.storeys]), halvesLow, 600);

  // Archetypes: half each, alternating with neighbours (the core's included).
  const pool = shuffle(
    rng,
    lots.map((_, k): BuildingArchetype => (k % 2 === 0 ? 'steel-frame' : 'rc-concrete')),
  );
  lots.forEach((l, k) => (l.archetype = pool[k]));
  settle(
    (l) => (l.archetype === 'steel-frame' ? 0 : 1),
    1,
    (a, b) => ([a.archetype, b.archetype] = [b.archetype, a.archetype]),
    () => true,
    400,
  );

  // Facade tones, nudged off any neighbour's.
  for (const l of lots) {
    l.facadeTone =
      l.archetype === 'steel-frame'
        ? pickInt(rng, 0, BRICK_TONE_START - 1)
        : rng() < 0.65
          ? pickInt(rng, BRICK_TONE_START, FACADE_TONE_COUNT - 1)
          : pickInt(rng, 0, BRICK_TONE_START - 1);
  }
  for (let pass = 0; pass < 8; pass++) {
    for (const l of lots) {
      if (!l.near.some((k) => all[k].facadeTone === l.facadeTone)) continue;
      l.facadeTone =
        l.facadeTone >= BRICK_TONE_START
          ? BRICK_TONE_START + ((l.facadeTone - BRICK_TONE_START + 1) % (FACADE_TONE_COUNT - BRICK_TONE_START))
          : (l.facadeTone + 1) % BRICK_TONE_START;
    }
  }

  // Footprints: mid-rise plates 12 to 18 m a side. No 3x3 plates in the ring: that keeps body headroom.
  for (const l of lots) {
    if (l.split === 0) l.bays = l.storeys >= 9 ? [2, 3] : rng() < 0.5 ? [2, 2] : [2, 3];
    else if (l.split === 1) l.bays = l.storeys >= 9 ? [3, 2] : rng() < 0.5 ? [2, 2] : [3, 2];
    else {
      const opts: [number, number][] = l.storeys >= 10 ? [[3, 2], [2, 3]] : [[2, 3], [3, 2], [2, 2]];
      l.bays = opts[pickInt(rng, 0, opts.length - 1)];
    }
  }

  return { lots, parking: parkingBlocks.map(([i, j]): [number, number] => [i * PITCH, j * PITCH]) };
}

/**
 * The outer ring's street furniture: the outer parking lots' cars (the core lot's two rows, a few
 * bays empty), cars parked along both kerbs of every street stretch the core did not already
 * furnish, and lamps at the four corners of every crossing outside the core. Cars stay clear of
 * the crossings and leave the start (the core's west street, north of y = 100) open.
 */
function planOuterStreetProps(
  rng: () => number,
  streets: { xs: number[]; ys: number[]; width: number },
  coreStreets: { xs: number[]; ys: number[] },
  parking: readonly [number, number][],
): { cars: CarPlacement[]; lamps: LampPlacement[] } {
  const cars: CarPlacement[] = [];
  const lamps: LampPlacement[] = [];
  const paint = () => pickInt(rng, 0, CAR_PAINT_COUNT - 1);

  for (const [lx, ly] of parking) {
    for (let r = 0; r < 2; r++) {
      for (let k = -3; k <= 3; k++) {
        if (rng() < 0.18) continue; // a few empty bays
        cars.push({
          x: lx + k * 4.8 + (rng() - 0.5) * 0.25,
          y: ly + (r === 0 ? -8 : 8) + (rng() - 0.5) * 0.25,
          heading: (r === 0 ? Math.PI * 0.5 : -Math.PI * 0.5) + (rng() - 0.5) * 0.06,
          paintId: paint(),
        });
      }
    }
  }

  const kerb = streets.width * 0.5;
  const lane = kerb - 1.5;
  const half = DISTRICT_V2_PITCH * 0.5 - kerb; // 22 m: half a block, kerb line of one crossing to the block's middle
  const span = DISTRICT_V2_RINGS * DISTRICT_V2_PITCH;
  const coreSpan = DISTRICT_V2_CORE_RINGS * DISTRICT_V2_PITCH;
  // axis 0: north-south streets (cars along y); axis 1: east-west streets (cars along x)
  for (const axis of [0, 1] as const) {
    const lines = axis === 0 ? streets.xs : streets.ys;
    const coreLines = axis === 0 ? coreStreets.xs : coreStreets.ys;
    for (const line of lines) {
      const coreLine = coreLines.includes(line);
      for (let c = -span; c <= span; c += DISTRICT_V2_PITCH) {
        if (coreLine && Math.abs(c) <= coreSpan) continue; // the core's own stretches keep their fixed cars
        for (const side of [-1, 1]) {
          const count = pickInt(rng, 0, 3);
          const taken: number[] = [];
          for (let n = 0; n < count * 4 && taken.length < count; n++) {
            // 5.3 m of car plus 3 m from each crossing's kerb line
            const along = c + (rng() * 2 - 1) * (half - 3 - 2.3);
            if (taken.some((t) => Math.abs(t - along) < 6.2)) continue;
            const x = axis === 0 ? line + side * lane : along;
            const y = axis === 0 ? along : line + side * lane;
            if (axis === 0 && line === DISTRICT_V2_START.x && y > 100) continue; // keep the start clear
            taken.push(along);
            // right-hand traffic: east kerb drives north, west kerb south; north kerb west, south kerb east
            const heading = axis === 0 ? (side > 0 ? Math.PI * 0.5 : -Math.PI * 0.5) : side > 0 ? Math.PI : 0;
            cars.push({ x, y, heading: heading + (rng() - 0.5) * 0.04, paintId: paint() });
          }
        }
      }
    }
  }

  const lampOff = kerb + 1.0;
  for (const cx of streets.xs) {
    for (const cy of streets.ys) {
      if (coreStreets.xs.includes(cx) && coreStreets.ys.includes(cy)) continue;
      lamps.push(
        { x: cx - lampOff, y: cy - lampOff, yaw: 0 },
        { x: cx + lampOff, y: cy - lampOff, yaw: Math.PI },
        { x: cx - lampOff, y: cy + lampOff, yaw: 0 },
        { x: cx + lampOff, y: cy + lampOff, yaw: Math.PI },
      );
    }
  }
  return { cars, lamps };
}

/**
 * Generates the mixed Steel-Frame + RC District v2 on a 5x5 block grid (`streets: { xs: [-87, -29,
 * 29, 87], ys: the same, width: 14 }`, `extent: 144`). The 3x3 core is the original district
 * (10 buildings, 1 open parking lot, its street cars and 20 lamps), drawn from the seed's own
 * stream exactly as before; the outer ring (19 more buildings, 2 more parking lots, kerb cars along
 * every outer stretch of street, lamps at every outer crossing) comes from a second stream after
 * it. Buildings 0..9 are the core's, in the old order, then the ring's. Body 0 is the kinematic
 * proxy; `SweepGridV2` is filled for all of it.
 */
/** How the city's buildings are shaped: the Downtown height maps (trimmed to fit) or the old plain boxes. */
export interface DistrictV2Options {
  massing: 'downtown' | 'box';
  trims: MassingTrims;
  pieces: MassedPieceOptions;
}

/**
 * The trims and piece choices the city ships with. shapes-build.result.md has PR #10's measured trims;
 * shapes-polish.result.md the height won back under the measured session rule: L- and U-plans to 9
 * storeys, all nine outer full blocks L or U, podiums of 2 or 3 storeys. (Wider cake tops and the
 * interior beams each failed the session.)
 */
export const DISTRICT_V2_TRIMS: MassingTrims = {
  ...MASSING_UNTRIMMED,
  outerMaxStoreys: 9,
  uMaxBays: 5,
  lMaxBays: 4,
  podiumMaxBays: 5,
  podiumMaxStoreys: 3,
};
/** One piece trim: no beams on interior grid lines (flat-plate floors on columns); perimeter spandrels stay. */
export const DISTRICT_V2_PIECES: MassedPieceOptions = { ...MASSED_PIECES_DEFAULT, interiorGirders: false, partitionEvery: 8 };
export const DISTRICT_V2_OPTIONS: DistrictV2Options = { massing: 'downtown', trims: DISTRICT_V2_TRIMS, pieces: DISTRICT_V2_PIECES };

/**
 * The rectangle a lot's bay grid may cover: 2 m of walk from the kerb to the facades (which stand
 * 0.5 m outside the grid), and 1 m each side of a split block's middle line.
 */
function lotRect(l: LotPlan): [number, number, number, number] {
  const bx = l.i * DISTRICT_V2_PITCH;
  const by = l.j * DISTRICT_V2_PITCH;
  const inner = (DISTRICT_V2_PITCH - DISTRICT_V2_STREET) * 0.5 - 2.6;
  if (l.split === 0) return l.x < bx ? [bx - inner, by - inner, bx - 1, by + inner] : [bx + 1, by - inner, bx + inner, by + inner];
  if (l.split === 1) return l.y < by ? [bx - inner, by - inner, bx + inner, by - 1] : [bx - inner, by + 1, bx + inner, by + inner];
  return [bx - inner, by - inner, bx + inner, by + inner];
}

/** The middle of a height-map building's tallest tier (where its lift core stands). */
/** The centre of a height-map building's lift shaft (the generator's own `liftCoreNode`), or null if it has none. */
function massedCore(m: LotMassing): [number, number] | null {
  const node = liftCoreNode(m.nx, m.ny, m.heights);
  if (!node) return null;
  return [m.center[0] + (node.ix - m.nx * 0.5) * BAY_SPACING, m.center[1] + (node.iy - m.ny * 0.5) * BAY_SPACING];
}

/** Where a height-map building's number goes: on the faces of its tallest tier. */
function massedStencil(m: LotMassing, storeys: number): Building['stencil'] {
  const B = BAY_SPACING;
  const ox = m.center[0] - m.nx * B * 0.5;
  const oy = m.center[1] - m.ny * B * 0.5;
  const top: [number, number][] = [];
  for (let x = 0; x < m.nx; x++) for (let y = 0; y < m.ny; y++) if (m.heights[x * m.ny + y] === storeys) top.push([x, y]);
  const x0 = Math.min(...top.map((t) => t[0])), x1 = Math.max(...top.map((t) => t[0])) + 1;
  const y0 = Math.min(...top.map((t) => t[1])), y1 = Math.max(...top.map((t) => t[1])) + 1;
  // faces looking along x if the tier is deeper in y (the number reads along its long side)
  const axis: 0 | 1 = y1 - y0 > x1 - x0 ? 0 : 1;
  const has = (x: number, y: number) => top.some((t) => t[0] === x && t[1] === y);
  // a bay row (or column) the tier holds on both of its outer faces, nearest its middle
  const span = axis === 0 ? [y0, y1] : [x0, x1];
  let pick = Math.floor((span[0] + span[1] - 1) / 2);
  let best = Infinity;
  for (let k = span[0]; k < span[1]; k++) {
    const both = axis === 0 ? has(x0, k) && has(x1 - 1, k) : has(k, y0) && has(k, y1 - 1);
    const d = Math.abs(k + 0.5 - (span[0] + span[1]) / 2) + (both ? 0 : 100);
    if (d < best) { best = d; pick = k; }
  }
  const along = axis === 0 ? oy + (pick + 0.5) * B : ox + (pick + 0.5) * B;
  const lo = axis === 0 ? ox + x0 * B : oy + y0 * B;
  const hi = axis === 0 ? ox + x1 * B : oy + y1 * B;
  const sTop = Math.max(1, storeys - 2);
  return {
    axis,
    a0: along - 3,
    a1: along + 3,
    z0: sTop * DISTRICT_V2_STOREY_HEIGHT,
    z1: (sTop + 1) * DISTRICT_V2_STOREY_HEIGHT,
    mid: (lo + hi) / 2,
    planes: [lo - 0.45, hi + 0.45],
  };
}

export function generateDistrictV2(seed = 7, options: DistrictV2Options = DISTRICT_V2_OPTIONS): DistrictV2Data {
  const rng = createRng(seed);
  const outerRng = createRng(hash2(seed, 5501));
  const PITCH = DISTRICT_V2_PITCH;
  const STREET = DISTRICT_V2_STREET;
  const halfPitch = PITCH * 0.5;
  const coreStreets = { xs: [-halfPitch, halfPitch], ys: [-halfPitch, halfPitch], width: STREET };
  const lines: number[] = [];
  for (let k = -DISTRICT_V2_RINGS; k < DISTRICT_V2_RINGS; k++) lines.push((k + 0.5) * PITCH);
  const streets = { xs: [...lines], ys: [...lines], width: STREET };
  const extent = DISTRICT_V2_EXTENT;

  // 1. 3x3 block city grid -> 1 open parking lot block, 2 double-building blocks, 6 single-building blocks = 10 buildings!
  const allBlocks: [number, number][] = [];
  for (let j = -1; j <= 1; j++) {
    for (let i = -1; i <= 1; i++) {
      allBlocks.push([i, j]);
    }
  }
  const outerBlocks = shuffle(rng, allBlocks.filter(([i, j]) => i !== 0 || j !== 0));
  const emptyBlock = outerBlocks[0];
  const doubleBlocks = outerBlocks.slice(1, 3);
  const sameBlock = (a: [number, number], b: [number, number]) => a[0] === b[0] && a[1] === b[1];

  const parkingLotCenter: [number, number] = [emptyBlock[0] * PITCH, emptyBlock[1] * PITCH];

  const lots: LotPlan[] = [];
  for (const [i, j] of allBlocks) {
    if (sameBlock(emptyBlock, [i, j])) continue;
    const cx = i * PITCH;
    const cy = j * PITCH;
    if (doubleBlocks.some((d) => sameBlock(d, [i, j]))) {
      const alongX = rng() < 0.5;
      for (const side of [-1, 1]) {
        lots.push({
          i,
          j,
          x: cx + (alongX ? side * 10.5 : 0),
          y: cy + (alongX ? 0 : side * 10.5),
          split: alongX ? 0 : 1,
          near: [],
          storeys: 8,
          bays: [2, 2],
          archetype: 'rc-concrete',
          facadeTone: 0,
        });
      }
    } else {
      lots.push({
        i,
        j,
        x: cx,
        y: cy,
        split: -1,
        near: [],
        storeys: 12,
        bays: [3, 3],
        archetype: 'steel-frame',
        facadeTone: 0,
      });
    }
  }

  // Adjacency graph for height, archetype, and tone alternation
  for (let m = 0; m < lots.length; m++) {
    for (let n = 0; n < lots.length; n++) {
      if (m !== n && Math.abs(lots[m].i - lots[n].i) + Math.abs(lots[m].j - lots[n].j) <= 1) {
        lots[m].near.push(n);
      }
    }
  }

  // 2. Assign heights: always one 20-storey tower and one 6-storey low-rise; total ~122 storeys!
  const midHeights = shuffle(rng, [8, 9, 10, 11, 12, 13, 15, 17]);
  const heights = shuffle(rng, [20, 6, ...midHeights]);
  lots.forEach((l, k) => (l.storeys = heights[k]));

  const countClash = (key: (l: LotPlan) => number, apart: number): number => {
    let clashes = 0;
    for (const l of lots) {
      for (const k of l.near) {
        if (Math.abs(key(l) - key(lots[k])) < apart) clashes++;
      }
    }
    return clashes;
  };

  // Ensure tall towers (> 13 storeys) always sit on full single-building blocks (never split blocks)
  const tallOnHalf = () => lots.some((l) => l.split >= 0 && l.storeys > 13);
  for (let tries = 0; tries < 400 && tallOnHalf(); tries++) {
    const a = lots.find((l) => l.split >= 0 && l.storeys > 13)!;
    const b = lots[pickInt(rng, 0, lots.length - 1)];
    if (b.split < 0 && b.storeys <= 13) {
      [a.storeys, b.storeys] = [b.storeys, a.storeys];
    }
  }

  // Settle heights so neighboring buildings alternate dramatically (>= 3 storeys apart)
  for (let tries = 0; tries < 600 && countClash((l) => l.storeys, 3) > 0; tries++) {
    const a = lots[pickInt(rng, 0, lots.length - 1)];
    const b = lots[pickInt(rng, 0, lots.length - 1)];
    const before = countClash((l) => l.storeys, 3);
    const [va, vb] = [a.storeys, b.storeys];
    a.storeys = vb;
    b.storeys = va;
    if (countClash((l) => l.storeys, 3) > before || tallOnHalf()) {
      a.storeys = va;
      b.storeys = vb;
    }
  }

  // 3. Assign archetypes (5 steel-frame + 5 rc-concrete, alternating neighbors)
  const archetypePool: BuildingArchetype[] = shuffle(rng, [
    'steel-frame', 'steel-frame', 'steel-frame', 'steel-frame', 'steel-frame',
    'rc-concrete', 'rc-concrete', 'rc-concrete', 'rc-concrete', 'rc-concrete',
  ]);
  lots.forEach((l, k) => (l.archetype = archetypePool[k]));
  for (let tries = 0; tries < 400 && countClash((l) => (l.archetype === 'steel-frame' ? 0 : 1), 1) > 0; tries++) {
    const a = lots[pickInt(rng, 0, lots.length - 1)];
    const b = lots[pickInt(rng, 0, lots.length - 1)];
    const before = countClash((l) => (l.archetype === 'steel-frame' ? 0 : 1), 1);
    [a.archetype, b.archetype] = [b.archetype, a.archetype];
    if (countClash((l) => (l.archetype === 'steel-frame' ? 0 : 1), 1) > before) {
      [a.archetype, b.archetype] = [b.archetype, a.archetype];
    }
  }

  // 4. Assign facade tones (0..5: 0..2 concrete tones, 3..5 brick tones) with neighbor diversity
  for (const l of lots) {
    if (l.archetype === 'steel-frame') {
      l.facadeTone = pickInt(rng, 0, BRICK_TONE_START - 1);
    } else {
      l.facadeTone = rng() < 0.65 ? pickInt(rng, BRICK_TONE_START, FACADE_TONE_COUNT - 1) : pickInt(rng, 0, BRICK_TONE_START - 1);
    }
  }
  for (let pass = 0; pass < 8; pass++) {
    for (const l of lots) {
      if (!l.near.some((k) => lots[k].facadeTone === l.facadeTone)) continue;
      if (l.archetype === 'steel-frame') {
        l.facadeTone = (l.facadeTone + 1) % BRICK_TONE_START;
      } else if (l.facadeTone >= BRICK_TONE_START) {
        l.facadeTone = BRICK_TONE_START + ((l.facadeTone - BRICK_TONE_START + 1) % (FACADE_TONE_COUNT - BRICK_TONE_START));
      } else {
        l.facadeTone = (l.facadeTone + 1) % BRICK_TONE_START;
      }
    }
  }

  // 5. Assign bay footprints ([2,2], [2,3], [3,2], [3,3]) matching lot room and height
  for (const l of lots) {
    if (l.split === 0) {
      l.bays = l.storeys >= 10 ? [2, 3] : rng() < 0.5 ? [2, 2] : [2, 3];
    } else if (l.split === 1) {
      l.bays = l.storeys >= 10 ? [3, 2] : rng() < 0.5 ? [2, 2] : [3, 2];
    } else if (l.storeys >= 15) {
      l.bays = [3, 3];
    } else if (l.storeys >= 11) {
      const opts: [number, number][] = [[3, 3], [3, 2], [2, 3]];
      l.bays = opts[pickInt(rng, 0, opts.length - 1)];
    } else {
      const opts: [number, number][] = [[2, 3], [3, 2], [2, 2]];
      l.bays = opts[pickInt(rng, 0, opts.length - 1)];
    }
  }

  // 6. Building stencil numbers (deterministic 2-digit numbers matching src/world/generate.ts).
  // The core takes the first ten as before; the ring takes the next ones, then 40 and up.
  const numbers = shuffle(
    rng,
    Array.from({ length: 38 }, (_, k) => k + 2).filter((n) => n !== 11),
  ).map((n) => String(n).padStart(2, '0'));

  // 7. The outer ring, from its own stream: its lots follow the core's, so buildings 0..9 keep their ids.
  const coreLotCount = lots.length;
  const outerPlan = planOuterLots(outerRng, lots);
  for (const l of outerPlan.lots) lots.push(l);
  for (let k = numbers.length; k < lots.length; k++) numbers.push(String(40 + k - 37));
  const parkingLots: [number, number][] = [parkingLotCenter, ...outerPlan.parking];

  // 8. The Downtown height maps, on each lot's own bay grid (src/destruction/massing.ts).
  const massings: (LotMassing | null)[] =
    options.massing === 'downtown'
      ? planDowntownMassing(
          lots.map((l, id): MassingLot => ({ id, core: id < coreLotCount, split: l.split, center: [l.x, l.y], rect: lotRect(l), storeys: l.storeys, bays: [l.bays[0], l.bays[1]] })),
          options.trims,
        )
      : lots.map(() => null);

  // -------------------------------------------------------------------------
  // Assemble global BodySpawn[] and BondSpawn[] (Body 0 = Kinematic Proxy!)
  // -------------------------------------------------------------------------
  const bodies: BodySpawn[] = [
    {
      // Reserved KINEMATIC_PROXY_BODY_ID = 0: parked/hidden placeholder updated per-frame by WorldV2
      pos: [-40000, -40000, -5000],
      quat: [0, 0, 0, 1],
      halfExtents: [0.01, 0.01, 0.01],
      mass: 0,
      shapeId: SHAPE_OBB,
      friction: 0.4,
      restitution: 0.1,
      flags: (BodyFlag.Kinematic | BodyFlag.Static | BodyFlag.Parked) >>> 0,
    },
  ];
  const bonds: BondSpawn[] = [];

  const buildingEntries: BuildingV2Entry[] = [];
  const districtBuildings: Building[] = [];
  const districtPieces: Piece[] = [];
  const districtPanes: Pane[] = [];
  const districtProps: Prop[] = [];

  let totalBuildingBodies = 0;
  let totalBuildingBonds = 0;
  let totalGlassPanes = 0;

  for (let id = 0; id < lots.length; id++) {
    const l = lots[id];
    const m = massings[id];
    const spec: DistrictBuildingV2Spec = {
      id,
      number: numbers[id],
      archetype: l.archetype,
      center: m ? [m.center[0], m.center[1]] : [l.x, l.y],
      storeys: m ? Math.max(...m.heights) : l.storeys,
      bays: m ? [m.nx, m.ny] : [l.bays[0], l.bays[1]],
      facadeTone: l.facadeTone,
      seed: hash2(seed, id + 1),
    };
    if (m) {
      spec.heights = [...m.heights];
      spec.plant = m.plant.map(([x, y]) => [x, y] as [number, number]);
    }

    const data = m ? buildMassedBuildingV2(spec, options.pieces) : buildDistrictBuildingV2(spec);
    const sim = new HeroBuildingSim(data);
    const glass = new DistrictGlassSystem(data, spec.bays, spec.archetype, spec.facadeTone, hash2(seed, 1000 + id));
    const rebar = new RebarCageStore(data.pieces, hash2(seed, 2000 + id));

    const bodyOffset = bodies.length;
    const bodyCount = data.bodies.length;
    const bondOffset = bonds.length;
    const bondCount = data.bonds.length;
    const paneOffset = totalGlassPanes;
    const paneCount = glass.panes.length;

    // Append building bodies directly into global array
    for (let i = 0; i < data.bodies.length; i++) {
      bodies.push(data.bodies[i]);
    }

    // Offset building bond endpoints to global body indices
    for (let i = 0; i < data.bonds.length; i++) {
      const b = data.bonds[i];
      bonds.push({
        ...b,
        bodyA: bodyOffset + b.bodyA,
        bodyB: bodyOffset + b.bodyB,
      });
    }

    // Build compatible District.buildings[id], District.pieces[], District.panes[]
    const pieceFirst = districtPieces.length;
    const paneFirst = districtPanes.length;
    const lo: Vec3 = [Infinity, Infinity, 0];
    const hi: Vec3 = [-Infinity, -Infinity, 0];
    const storeyMass = new Array<number>(spec.storeys).fill(0);
    const carriers: Carrier[][] = Array.from({ length: spec.storeys }, () => []);
    let buildingValue = 0;

    for (let localId = 0; localId < data.pieces.length; localId++) {
      const hp = data.pieces[localId];
      const val = pieceDollarValue(hp);
      buildingValue += val;
      if (hp.storey >= 0 && hp.storey < spec.storeys) {
        storeyMass[hp.storey] += hp.dynamicMass;
      }

      const [hx, hy, hz] = computeAabbHalfExtents(hp.halfExtents, data.bodies[localId].quat);
      lo[0] = Math.min(lo[0], hp.pos[0] - hx);
      lo[1] = Math.min(lo[1], hp.pos[1] - hy);
      lo[2] = Math.min(lo[2], Math.max(0, hp.pos[2] - hz));
      hi[0] = Math.max(hi[0], hp.pos[0] + hx);
      hi[1] = Math.max(hi[1], hp.pos[1] + hy);
      hi[2] = Math.max(hi[2], hp.pos[2] + hz);

      const dPieceId = districtPieces.length;
      let carrierIdx = -1;
      if ((hp.kind === 'steel-column' || hp.kind === 'core-wall') && hp.storey >= 0 && hp.storey < spec.storeys) {
        carrierIdx = carriers[hp.storey].length;
        carriers[hp.storey].push({
          area: 4 * hp.halfExtents[0] * hp.halfExtents[1],
          x: hp.pos[0],
          y: hp.pos[1],
          pieces: [dPieceId],
        });
      }

      districtPieces.push({
        id: dPieceId,
        kind: heroKindToDistrictKind(hp.kind),
        material: structuralMatToDistrictMat(hp.material),
        building: id,
        storey: hp.storey,
        pos: [hp.pos[0], hp.pos[1], hp.pos[2]],
        size: [2 * hx, 2 * hy, 2 * hz],
        mass: hp.dynamicMass,
        value: val,
        carrier: carrierIdx,
        structural: hp.structural,
        shade: ((localId * 2654435761) >>> 0) / 4294967296,
        tint: hp.kind === 'facade' ? spec.facadeTone : 0,
        prop: -1,
        heading: 0,
      });
    }

    for (let lp = 0; lp < glass.panes.length; lp++) {
      const gp = glass.panes[lp];
      const paneArea = 4 * gp.halfWidth * gp.halfHeight;
      const paneVal = Math.round(paneArea * 700);
      buildingValue += paneVal;
      const face =
        gp.normal[0] < -0.5 ? 0 : gp.normal[0] > 0.5 ? 1 : gp.normal[1] < -0.5 ? 2 : 3;
      const sx = Math.abs(gp.right[0]) * 2 * gp.halfWidth + Math.abs(gp.normal[0]) * 0.06;
      const sy = Math.abs(gp.right[1]) * 2 * gp.halfWidth + Math.abs(gp.normal[1]) * 0.06;
      districtPanes.push({
        id: districtPanes.length,
        building: id,
        storey: gp.storey,
        face,
        out: [gp.normal[0], gp.normal[1]],
        pos: [gp.pos[0], gp.pos[1], gp.pos[2]],
        size: [sx, sy, 2 * gp.halfHeight],
        host: gp.hostBodyId >= 0 ? pieceFirst + gp.hostBodyId : pieceFirst,
        value: paneVal,
      });
    }

    const facadeStyle: Facade =
      spec.archetype === 'steel-frame'
        ? Facade.Curtain
        : spec.facadeTone >= BRICK_TONE_START
          ? Facade.Punched
          : Facade.Ribbon;

    const massedStencilRect = m ? massedStencil(m, spec.storeys) : null;
    const stencilAxis: 0 | 1 = spec.bays[1] > spec.bays[0] ? 0 : 1;
    const stencilCenter = stencilAxis === 0 ? spec.center[1] : spec.center[0];
    const sTop = Math.max(1, spec.storeys - 2);

    districtBuildings.push({
      id,
      number: spec.number,
      x: spec.center[0],
      y: spec.center[1],
      storeys: spec.storeys,
      bays: [spec.bays[0], spec.bays[1]],
      core: m ? massedCore(m) : [spec.center[0], spec.center[1]],
      facade: facadeStyle,
      tone: spec.facadeTone,
      first: pieceFirst,
      end: districtPieces.length,
      paneFirst,
      paneEnd: districtPanes.length,
      lo,
      hi,
      carriers,
      mass: data.totalMass,
      storeyMass,
      value: buildingValue,
      stencil: massedStencilRect ?? {
        axis: stencilAxis,
        a0: stencilCenter - 3,
        a1: stencilCenter + 3,
        z0: sTop * DISTRICT_V2_STOREY_HEIGHT,
        z1: (sTop + 1) * DISTRICT_V2_STOREY_HEIGHT,
      },
    });

    buildingEntries.push({
      id,
      spec,
      data,
      bodyOffset,
      bodyCount,
      bondOffset,
      bondCount,
      paneOffset,
      paneCount,
      sim,
      glass,
      rebar,
      lo,
      hi,
      value: buildingValue,
      down: false,
    });

    totalBuildingBodies += bodyCount;
    totalBuildingBonds += bondCount;
    totalGlassPanes += paneCount;
  }

  // -------------------------------------------------------------------------
  // Multi-Part Cars & Bending Steel Lamp Posts
  // -------------------------------------------------------------------------
  const streetStartBodyId = bodies.length;
  const streetStartBondId = bonds.length;
  const streetPropsBuild = buildDistrictStreetCarsAndProps(
    rng,
    streetStartBodyId,
    streetStartBondId,
    coreStreets,
    parkingLotCenter,
    planOuterStreetProps(outerRng, streets, coreStreets, outerPlan.parking),
  );
  const streetProps = new StreetPropsManager(streetPropsBuild, hash2(seed, 8804));

  for (const b of streetPropsBuild.bodies) bodies.push(b);
  for (const bd of streetPropsBuild.bonds) bonds.push(bd);

  // Add street props into compatible District.props & District.pieces
  const CAR_VALUES = [24000, 31000, 19000, 42000, 27000, 36000];
  for (const car of streetPropsBuild.cars) {
    const propIdx = districtProps.length;
    const pId = districtPieces.length;
    const val = CAR_VALUES[car.paintId % CAR_VALUES.length];
    const [sx, sy] = Math.abs(Math.cos(car.heading)) > 0.7 ? [4.4, 1.85] : [1.85, 4.4];
    districtPieces.push({
      id: pId,
      kind: Kind.Car,
      material: Material.Vehicle,
      building: -1,
      storey: -1,
      pos: [car.center[0], car.center[1], 0.72],
      size: [sx, sy, 1.42],
      mass: 1.82,
      value: val,
      carrier: -1,
      structural: false,
      shade: 0.5,
      tint: car.paintId,
      prop: propIdx,
      heading: Math.abs(Math.cos(car.heading)) > 0.7 ? 0 : 1,
    });
    districtProps.push({ type: 'car', pieces: [pId], x: car.center[0], y: car.center[1] });
  }
  for (const lp of streetPropsBuild.props) {
    const propIdx = districtProps.length;
    const pId = districtPieces.length;
    districtPieces.push({
      id: pId,
      kind: Kind.Post,
      material: Material.Steel,
      building: -1,
      storey: -1,
      pos: [lp.basePos[0], lp.basePos[1], 3.25],
      size: [0.32, 0.32, 6.5],
      mass: 12.4,
      value: 4200,
      carrier: -1,
      structural: false,
      shade: 0.5,
      tint: 0,
      prop: propIdx,
      heading: 0,
    });
    districtProps.push({ type: 'lamp', pieces: [pId], x: lp.basePos[0], y: lp.basePos[1] });
  }

  // O(1) Global Lookup Tables
  const bodyToBuilding = new Int32Array(bodies.length).fill(-1);
  const bodyToLocal = new Int32Array(bodies.length).fill(-1);
  const bodyToValue = new Float32Array(bodies.length);

  for (let b = 0; b < buildingEntries.length; b++) {
    const entry = buildingEntries[b];
    for (let l = 0; l < entry.bodyCount; l++) {
      const gid = entry.bodyOffset + l;
      bodyToBuilding[gid] = b;
      bodyToLocal[gid] = l;
      bodyToValue[gid] = pieceDollarValue(entry.data.pieces[l]);
    }
  }
  for (const car of streetPropsBuild.cars) {
    const partVal = Math.round(CAR_VALUES[car.paintId % CAR_VALUES.length] / car.bodyIds.length);
    for (const gid of car.bodyIds) {
      bodyToValue[gid] = partVal;
    }
  }
  for (const lp of streetPropsBuild.props) {
    for (const gid of lp.bodyIds) {
      bodyToValue[gid] = 1050;
    }
  }

  const paneToBuilding = new Int32Array(totalGlassPanes);
  const paneToLocal = new Int32Array(totalGlassPanes);
  for (let b = 0; b < buildingEntries.length; b++) {
    const entry = buildingEntries[b];
    for (let lp = 0; lp < entry.paneCount; lp++) {
      const gpId = entry.paneOffset + lp;
      paneToBuilding[gpId] = b;
      paneToLocal[gpId] = lp;
    }
  }

  // Total District replacement value
  let totalDistrictValue = 0;
  for (const p of districtPieces) totalDistrictValue += p.value;
  for (const p of districtPanes) totalDistrictValue += p.value;

  const district: District = {
    seed,
    pieces: districtPieces,
    panes: districtPanes,
    buildings: districtBuildings,
    props: districtProps,
    welds: { a: new Int32Array(0), b: new Int32Array(0) },
    streets,
    extent,
    value: totalDistrictValue,
    start: { ...DISTRICT_V2_START },
  };

  // Pre-populated fast CPU swept-capsule collision grid
  const sweepGrid = new SweepGridV2(bodies.length + totalGlassPanes + 256, bodies.length, 4.0);
  sweepGrid.populateFromDistrict({
    buildings: buildingEntries,
    streetPropsBuild,
    bodies,
    totalGlassPanes,
  });

  return {
    seed,
    district,
    buildings: buildingEntries,
    bodies,
    bonds,
    streetPropsBuild,
    streetProps,
    parkingLotCenter,
    parkingLots,
    coreBuildingCount: coreLotCount,
    bodyToBuilding,
    bodyToLocal,
    bodyToValue,
    paneToBuilding,
    paneToLocal,
    totalBuildingBodies,
    totalBuildingBonds,
    totalGlassPanes,
    totalCars: streetPropsBuild.cars.length,
    totalLampPosts: streetPropsBuild.props.length,
    sweepGrid,
  };
}
