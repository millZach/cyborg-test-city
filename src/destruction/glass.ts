// 3-Stage Procedural Curtain-Wall Glass System (Milestone 3).
// Stages: intact -> cracked (spiderweb stress) -> partial (jagged radial frame teeth) -> broken.
// Coordinate system: Z-up, metres, seconds.

import {
  DebrisKind,
  GLASS_ALL_SECTORS,
  GLASS_SECTOR_COUNT,
  type GlassPaneState,
  type GlassStage,
  type HeroBuildingData,
  type MicroDebrisSpawn,
  type Vec3,
} from '../physics/types.ts';

const GRID_COORDS = [-9, -3, 3, 9] as const;
const PANES_PER_BAY = 3; // 3 panes x 3 bays x 4 faces x 15 storeys = 540 panes
const GLASS_FACE_OFFSET = 9.28; // Recessed cleanly inside facade spandrel plane (±9.32)

function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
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

function sectorIndexFromUV(u: number, v: number, impactU: number, impactV: number): number {
  const angle = Math.atan2(v - impactV, u - impactU); // [-PI, PI]
  const norm = (angle + Math.PI) / (Math.PI * 2); // [0, 1]
  const idx = Math.floor(norm * GLASS_SECTOR_COUNT) % GLASS_SECTOR_COUNT;
  return idx < 0 ? idx + GLASS_SECTOR_COUNT : idx;
}

function sectorCenterAngle(sector: number): number {
  return -Math.PI + ((sector + 0.5) / GLASS_SECTOR_COUNT) * Math.PI * 2;
}

function dot3(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function glassShardSize(sample: number): number {
  return 0.025 + sample * sample * 0.085;
}

export function glassShardColor(tint: number): Vec3 {
  return [0.13 + tint * 0.12, 0.22 + tint * 0.15, 0.25 + tint * 0.16];
}

export function glassPaneSeed(pane: GlassPaneState): number {
  const [x, y, z] = pane.pos;
  const hash = Math.imul(Math.round(x * 100), 0x9e3779b1)
    ^ Math.imul(Math.round(y * 100), 0x85ebca6b)
    ^ Math.imul(Math.round(z * 100), 0xc2b2ae35)
    ^ pane.id;
  return (Math.imul(hash ^ (hash >>> 16), 0x7feb352d) >>> 0) / 0xffffffff;
}

export interface GlassCounts {
  total: number;
  intact: number;
  cracked: number;
  partial: number;
  broken: number;
}

export interface GlassRayHit {
  pane: GlassPaneState;
  point: Vec3;
  t: number;
}

export class HeroGlassSystem {
  readonly panes: GlassPaneState[] = [];
  version = 0;

  private readonly seed: number;
  private rng: () => number;
  /** Maps primary hostBodyId and supporting bay frame bodyIds -> pane indices. */
  private readonly hostToPanes = new Map<number, number[]>();

  constructor(hero: HeroBuildingData, seed = 2026) {
    this.seed = seed >>> 0;
    this.rng = createRng(this.seed);
    this.buildPanes(hero);
  }

  private buildPanes(hero: HeroBuildingData): void {
    const { storeys, storeyHeight: H, center, pieces } = hero;
    const [cx, cy] = center;

    // Group candidate host bodies (facade spandrels + perimeter steel girders) by storey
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
      let list = this.hostToPanes.get(bodyId);
      if (!list) {
        list = [];
        this.hostToPanes.set(bodyId, list);
      }
      if (!list.includes(paneIdx)) {
        list.push(paneIdx);
      }
    };

    // Open panoramic window band: lower facade top = z0 + 1.04, upper facade bottom = z1 - 0.66
    const winBottomOffset = 1.04;
    const winTopOffset = H - 0.66;
    const winCenterOffset = (winBottomOffset + winTopOffset) * 0.5;
    const winHalfHeight = Math.max(0.25, (winTopOffset - winBottomOffset) * 0.5 - 0.01);

    // Bay clear width between columns (5.50 m) split into PANES_PER_BAY panes
    const baySpan = 5.5;
    const paneStep = baySpan / PANES_PER_BAY;
    const paneHalfWidth = paneStep * 0.5 - 0.015;

    // 4 building faces with right-handed orthonormal (right, up, normal) frames (right x up = normal)
    const faces: Array<{
      axis: 'x' | 'y';
      sign: -1 | 1;
      normal: Vec3;
      right: Vec3;
      up: Vec3;
    }> = [
      { axis: 'y', sign: -1, normal: [0, -1, 0], right: [1, 0, 0], up: [0, 0, 1] }, // South
      { axis: 'y', sign: 1, normal: [0, 1, 0], right: [-1, 0, 0], up: [0, 0, 1] }, // North
      { axis: 'x', sign: -1, normal: [-1, 0, 0], right: [0, -1, 0], up: [0, 0, 1] }, // West
      { axis: 'x', sign: 1, normal: [1, 0, 0], right: [0, 1, 0], up: [0, 0, 1] }, // East
    ];

    let paneId = 0;

    for (let s = 0; s < storeys; s++) {
      const zCenter = s * H + winCenterOffset;
      const candidates = hostsByStorey[s];

      for (const face of faces) {
        for (let bay = 0; bay < 3; bay++) {
          const bayMid = (GRID_COORDS[bay] + GRID_COORDS[bay + 1]) * 0.5;

          for (let sub = 0; sub < PANES_PER_BAY; sub++) {
            const subOffset = -baySpan * 0.5 + (sub + 0.5) * paneStep;
            const along = bayMid + subOffset;

            const pos: Vec3 =
              face.axis === 'y'
                ? [cx + along, cy + face.sign * GLASS_FACE_OFFSET, zCenter]
                : [cx + face.sign * GLASS_FACE_OFFSET, cy + along, zCenter];

            // Find nearest facade spandrel (primary host) and supporting perimeter girder on this storey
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
            if (nearestGirderId >= 0 && nearestGirderDist2 < 12.0) {
              linkHost(nearestGirderId, paneId);
            }
            paneId++;
          }
        }
      }
    }

    this.version++;
  }

  pressureCrackOrigin(pane: GlassPaneState, worldPoint: Vec3): [number, number] {
    const dx = worldPoint[0] - pane.pos[0];
    const dy = worldPoint[1] - pane.pos[1];
    const dz = worldPoint[2] - pane.pos[2];
    const u = (dx * pane.right[0] + dy * pane.right[1] + dz * pane.right[2]) / pane.halfWidth;
    const v = (dx * pane.up[0] + dy * pane.up[1] + dz * pane.up[2]) / pane.halfHeight;
    // A distant pressure wave loads the frame, so its projected origin only biases where glass fails.
    const seed = glassPaneSeed(pane);
    const jitterU = seed * 2 - 1;
    const jitterV = ((seed * 19.618) % 1) * 2 - 1;
    const pressureU = u / (1 + Math.abs(u));
    const pressureV = v / (1 + Math.abs(v));
    return [pressureU * 0.46 + jitterU * 0.33, pressureV * 0.46 + jitterV * 0.33];
  }

  /** First visible crack from a passing pressure front. */
  crackPaneFromPressure(pane: GlassPaneState, center: Vec3, stress: number): boolean {
    if (pane.stage !== 'intact') return false;
    [pane.impactU, pane.impactV] = this.pressureCrackOrigin(pane, center);
    pane.stress = clamp(stress, 0.25, 0.92);
    pane.stage = 'cracked';
    this.version++;
    return true;
  }

  private emitPaneShards(
    pane: GlassPaneState,
    count: number,
    pushDir: Vec3,
    speedMin: number,
    speedMax: number,
    sectorMaskRemoved: number,
    out: MicroDebrisSpawn[],
  ): void {
    // Collect list of removed sectors to spawn shards directly from the punched-out glass regions
    const removedSectors: number[] = [];
    for (let s = 0; s < GLASS_SECTOR_COUNT; s++) {
      if (((sectorMaskRemoved >>> s) & 1) !== 0) {
        removedSectors.push(s);
      }
    }

    const pLen = Math.hypot(pushDir[0], pushDir[1], pushDir[2]);
    const px = pLen > 1e-5 ? pushDir[0] / pLen : pane.normal[0];
    const py = pLen > 1e-5 ? pushDir[1] / pLen : pane.normal[1];
    const pz = pLen > 1e-5 ? pushDir[2] / pLen : pane.normal[2];

    for (let i = 0; i < count; i++) {
      let u: number;
      let v: number;
      if (removedSectors.length > 0 && removedSectors.length < GLASS_SECTOR_COUNT) {
        const sec = removedSectors[i % removedSectors.length];
        const ang = sectorCenterAngle(sec) + (this.rng() - 0.5) * 0.32;
        const dx = Math.cos(ang);
        const dy = Math.sin(ang);
        // Stop the ray at the pane edge without clamping coordinates across a sector boundary.
        const edgeU = (Math.sign(dx) * 0.95 - pane.impactU) / dx;
        const edgeV = (Math.sign(dy) * 0.95 - pane.impactV) / dy;
        const rad = Math.min(edgeU, edgeV) * (0.25 + this.rng() * 0.68);
        u = pane.impactU + dx * rad;
        v = pane.impactV + dy * rad;
      } else {
        u = (this.rng() * 2 - 1) * 0.92;
        v = (this.rng() * 2 - 1) * 0.92;
      }

      const offW = u * pane.halfWidth;
      const offH = v * pane.halfHeight;
      const normalNudge = 0.04 + this.rng() * 0.08;
      const pos: Vec3 = [
        pane.pos[0] + pane.right[0] * offW + pane.up[0] * offH + pane.normal[0] * normalNudge,
        pane.pos[1] + pane.right[1] * offW + pane.up[1] * offH + pane.normal[1] * normalNudge,
        pane.pos[2] + pane.right[2] * offW + pane.up[2] * offH + pane.normal[2] * normalNudge,
      ];

      const speed = speedMin + this.rng() * (speedMax - speedMin);
      const spread = 0.42;
      const vx = (px + (this.rng() * 2 - 1) * spread) * speed;
      const vy = (py + (this.rng() * 2 - 1) * spread) * speed;
      const vz = (pz + (this.rng() * 2 - 1) * spread) * speed + (this.rng() * 1.4 - 0.35);

      const tint = this.rng();
      out.push({
        pos,
        vel: [vx, vy, vz],
        size: glassShardSize(this.rng()),
        kind: DebrisKind.GlassShard,
        color: glassShardColor(tint),
        life: 10 + this.rng() * 8,
        heat: 0,
        angSpeed: 6 + this.rng() * 13,
      });
    }
  }

  /**
   * 3-Zone blast overpressure shockwave:
   * - Inner core (dist < radius * 1.15): full shatter ('broken'), 14-22 shards flying outward.
   * - Mid ring (radius * 1.15 <= dist < radius * 2.1): partial radial splintering ('partial')
   *   punching 4-9 sectors while retaining 3-8 jagged teeth clinging to the frame!
   * - Outer ring (radius * 2.1 <= dist < radius * 3.4): spiderweb stress cracks ('cracked').
   */
  applyBlastShock(center: Vec3, radius: number, strength: number): MicroDebrisSpawn[] {
    const debris: MicroDebrisSpawn[] = [];
    const safeRadius = Math.max(0.5, radius);
    const coreR = safeRadius * 1.15;
    const midR = safeRadius * 2.1;
    const outerR = safeRadius * 3.4;
    const outerR2 = outerR * outerR;
    const speedScale = Math.max(0.45, Math.min(2.2, strength / 18));

    let changed = false;

    for (let i = 0; i < this.panes.length; i++) {
      const pane = this.panes[i];
      if (pane.stage === 'broken') continue;

      const dx = pane.pos[0] - center[0];
      const dy = pane.pos[1] - center[1];
      const dz = pane.pos[2] - center[2];
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 >= outerR2) continue;

      const dist = Math.sqrt(d2);
      const invD = dist > 1e-4 ? 1 / dist : 0;
      const outDir: Vec3 =
        invD > 0
          ? [
              dx * invD * 0.72 + pane.normal[0] * 0.28,
              dy * invD * 0.72 + pane.normal[1] * 0.28,
              dz * invD * 0.72 + 0.15,
            ]
          : [pane.normal[0], pane.normal[1], 0.2];

      const [u, v] = this.pressureCrackOrigin(pane, center);

      if (dist < coreR) {
        // Stage 3: Full shatter
        const removedMask = pane.sectorMask;
        const surviving = popcount12(removedMask);
        if (pane.stage !== 'partial') {
          pane.impactU = u;
          pane.impactV = v;
        }
        pane.stress = 1.0;
        pane.sectorMask = 0;
        pane.stage = 'broken';
        changed = true;

        const baseCount = 14 + Math.floor(this.rng() * 9); // 14..22 shards
        const shardCount =
          surviving >= GLASS_SECTOR_COUNT
            ? baseCount
            : Math.max(4, Math.round((baseCount * surviving) / GLASS_SECTOR_COUNT));
        const falloff = 1.0 - (dist / coreR) * 0.35;
        this.emitPaneShards(
          pane,
          shardCount,
          outDir,
          6.5 * speedScale * falloff,
          14.5 * speedScale * falloff,
          removedMask,
          debris,
        );
      } else if (dist < midR) {
        // Stage 2: Partial Radial Splintering — punch out 4..9 sectors, keep 3..8 jagged teeth!
        const t = (dist - coreR) / Math.max(1e-4, midR - coreR); // 0 near core -> 1 near outer edge
        const wasPartial = pane.stage === 'partial';
        if (!wasPartial) {
          pane.impactU = u;
          pane.impactV = v;
        }

        const prevMask = pane.sectorMask;
        const prevCount = popcount12(prevMask);

        // Near core: punch 7..9 sectors; near mid outer edge: punch 4..6 sectors
        const desiredPunch = Math.round(4 + (1 - t) * 4 + this.rng() * 1.5);
        const clampedPunch = clamp(desiredPunch, 4, 9);

        // Prefer punching sectors facing the blast direction in pane UV space
        const blastAng = Math.atan2(v - pane.impactV * 0.5, u - pane.impactU * 0.5);
        const candidates: Array<{ sec: number; score: number }> = [];
        for (let sec = 0; sec < GLASS_SECTOR_COUNT; sec++) {
          if (((prevMask >>> sec) & 1) === 0) continue;
          const angDiff = Math.abs(Math.atan2(Math.sin(sectorCenterAngle(sec) - blastAng), Math.cos(sectorCenterAngle(sec) - blastAng)));
          // Lower score = closer to blast + jagged randomness so surviving teeth look organic
          candidates.push({ sec, score: angDiff + (this.rng() - 0.5) * 1.35 });
        }
        candidates.sort((a, b) => a.score - b.score);

        // For intact/cracked panes, guarantee 3..8 surviving jagged teeth clinging to the frame!
        const minSurviving = wasPartial ? 0 : 3;
        const maxCanPunch = Math.max(0, prevCount - minSurviving);
        const actualPunch = Math.min(clampedPunch, maxCanPunch);

        let removedMask = 0;
        let nextMask = prevMask;
        for (let k = 0; k < actualPunch; k++) {
          const bit = 1 << candidates[k].sec;
          nextMask &= ~bit;
          removedMask |= bit;
        }

        const remaining = popcount12(nextMask);
        if (remaining <= 1) {
          removedMask |= nextMask;
          nextMask = 0;
          pane.stage = 'broken';
          pane.stress = 1.0;
        } else {
          pane.stage = 'partial';
          pane.stress = Math.max(pane.stress, 0.85);
        }
        pane.sectorMask = nextMask;

        if (removedMask !== 0) {
          changed = true;
          const detachedSectors = popcount12(removedMask);
          const shardCount = Math.max(3, detachedSectors * 2);
          this.emitPaneShards(
            pane,
            shardCount,
            outDir,
            3.5 * speedScale * (1 - t * 0.4),
            8.5 * speedScale * (1 - t * 0.4),
            removedMask,
            debris,
          );
        }
      } else {
        // Stage 1: Outer Shock Ring — Spiderweb stress cracks (pane stays intact in frame!)
        const t = (dist - midR) / Math.max(1e-4, outerR - midR); // 0..1
        const deltaStress = 0.35 + (1 - t) * 0.4; // +0.35 .. +0.75
        if (pane.stage === 'intact') {
          pane.impactU = u;
          pane.impactV = v;
          pane.stress = clamp(pane.stress + deltaStress, 0, 1);
          pane.stage = 'cracked';
          changed = true;
        } else if (pane.stage === 'cracked') {
          pane.stress = clamp(pane.stress + deltaStress * 0.65, 0, 1);
          changed = true;
        } else if (pane.stage === 'partial') {
          pane.stress = clamp(pane.stress + deltaStress * 0.4, 0, 1);
          changed = true;
        }
      }
    }

    if (changed) {
      this.version++;
    }
    return debris;
  }

  /**
   * Shatters panes whose hosting facade spandrel or perimeter girder detached/collapsed.
   */
  applyHostDestroyed(bodyIds: Iterable<number>, pushDir?: Vec3): MicroDebrisSpawn[] {
    const debris: MicroDebrisSpawn[] = [];
    const affectedPanes = new Set<number>();

    for (const bid of bodyIds) {
      const list = this.hostToPanes.get(bid);
      if (!list) continue;
      for (const idx of list) {
        affectedPanes.add(idx);
      }
    }

    let changed = false;
    for (const idx of affectedPanes) {
      const pane = this.panes[idx];
      if (pane.stage === 'broken') continue;

      const removedMask = pane.sectorMask;
      const remaining = popcount12(removedMask);
      pane.sectorMask = 0;
      pane.stage = 'broken';
      pane.stress = 1.0;
      changed = true;

      const dir: Vec3 = pushDir
        ? [pushDir[0] * 0.65 + pane.normal[0] * 0.35, pushDir[1] * 0.65 + pane.normal[1] * 0.35, pushDir[2] * 0.65 - 0.35]
        : [pane.normal[0] * 0.65, pane.normal[1] * 0.65, -0.6];

      const shardCount = Math.max(4, Math.round((remaining / GLASS_SECTOR_COUNT) * 14));
      this.emitPaneShards(pane, shardCount, dir, 2.2, 6.2, removedMask, debris);
    }

    if (changed) {
      this.version++;
    }
    return debris;
  }

  /**
   * Cracks panes on heavily stressed/overloaded storeys ahead of structural collapse
   * and shakes loose remaining jagged teeth on partial panes.
   */
  applyFrameDistortion(stressedStoreys: Set<number>, intensity = 0.65): MicroDebrisSpawn[] {
    if (stressedStoreys.size === 0) return [];
    const debris: MicroDebrisSpawn[] = [];
    const clampedIntensity = clamp(intensity, 0.1, 1.0);
    let changed = false;

    for (let i = 0; i < this.panes.length; i++) {
      const pane = this.panes[i];
      if (pane.stage === 'broken' || !stressedStoreys.has(pane.storey)) continue;

      if (pane.stage === 'intact') {
        // Racking frame stress initiates spiderweb cracks from a frame corner
        pane.impactU = (this.rng() < 0.5 ? -1 : 1) * (0.45 + this.rng() * 0.4);
        pane.impactV = (this.rng() < 0.5 ? -1 : 1) * (0.45 + this.rng() * 0.4);
        pane.stress = clamp(pane.stress + 0.28 + clampedIntensity * 0.42, 0.25, 1.0);
        pane.stage = 'cracked';
        changed = true;
      } else if (pane.stage === 'cracked') {
        pane.stress = clamp(pane.stress + 0.18 + clampedIntensity * 0.32, 0, 1);
        changed = true;
        if (pane.stress >= 0.92 && clampedIntensity >= 0.7 && this.rng() < 0.45) {
          // Extreme frame distortion pops 3-5 sectors out into partial stage
          const toDrop = 3 + Math.floor(this.rng() * 3);
          let removedMask = 0;
          let dropped = 0;
          const start = Math.floor(this.rng() * GLASS_SECTOR_COUNT);
          for (let k = 0; k < GLASS_SECTOR_COUNT && dropped < toDrop; k++) {
            const sec = (start + k) % GLASS_SECTOR_COUNT;
            const bit = 1 << sec;
            if ((pane.sectorMask & bit) !== 0) {
              pane.sectorMask &= ~bit;
              removedMask |= bit;
              dropped++;
            }
          }
          if (removedMask !== 0) {
            pane.stage = popcount12(pane.sectorMask) <= 1 ? 'broken' : 'partial';
            if (pane.stage === 'broken') pane.sectorMask = 0;
            this.emitPaneShards(
              pane,
              Math.max(4, dropped * 2),
              [pane.normal[0] * 0.7, pane.normal[1] * 0.7, -0.5],
              1.6,
              4.2,
              removedMask,
              debris,
            );
          }
        }
      } else if (pane.stage === 'partial') {
        // Shake loose 1-3 clinging teeth
        const toDrop = 1 + Math.floor(this.rng() * (1 + clampedIntensity * 2.2));
        let removedMask = 0;
        let dropped = 0;
        const start = Math.floor(this.rng() * GLASS_SECTOR_COUNT);
        for (let k = 0; k < GLASS_SECTOR_COUNT && dropped < toDrop; k++) {
          const sec = (start + k) % GLASS_SECTOR_COUNT;
          const bit = 1 << sec;
          if ((pane.sectorMask & bit) !== 0) {
            pane.sectorMask &= ~bit;
            removedMask |= bit;
            dropped++;
          }
        }
        if (removedMask !== 0) {
          changed = true;
          if (popcount12(pane.sectorMask) <= 1) {
            removedMask |= pane.sectorMask;
            pane.sectorMask = 0;
            pane.stage = 'broken';
          }
          this.emitPaneShards(
            pane,
            Math.max(2, dropped * 2),
            [pane.normal[0] * 0.5, pane.normal[1] * 0.5, -0.75],
            1.2,
            3.5,
            removedMask,
            debris,
          );
        }
      }
    }

    if (changed) {
      this.version++;
    }
    return debris;
  }

  /**
   * Analytic ray intersection against surviving glass panes (for thermal eye beams).
   * Punches a localized radial hole with clinging jagged teeth ('partial') or shatters
   * completely on repeated/wide sweep hits, emitting glittering GlassShard bursts.
   */
  hitByRay(
    origin: Vec3,
    dir: Vec3,
    maxDist = 180,
  ): { hit: GlassRayHit | null; debris: MicroDebrisSpawn[] } {
    const dLen = Math.hypot(dir[0], dir[1], dir[2]);
    if (dLen < 1e-8) return { hit: null, debris: [] };
    const dx = dir[0] / dLen;
    const dy = dir[1] / dLen;
    const dz = dir[2] / dLen;
    const unitDir: Vec3 = [dx, dy, dz];

    let bestT = maxDist;
    let bestPane: GlassPaneState | null = null;
    let bestPoint: Vec3 | null = null;
    let bestU = 0;
    let bestV = 0;

    for (let i = 0; i < this.panes.length; i++) {
      const pane = this.panes[i];
      if (pane.stage === 'broken' || pane.sectorMask === 0) continue;

      const denom = dot3(unitDir, pane.normal);
      if (Math.abs(denom) < 1e-5) continue;

      const ox = pane.pos[0] - origin[0];
      const oy = pane.pos[1] - origin[1];
      const oz = pane.pos[2] - origin[2];
      const t = (ox * pane.normal[0] + oy * pane.normal[1] + oz * pane.normal[2]) / denom;
      if (t <= 0.01 || t >= bestT) continue;

      const hx = origin[0] + dx * t;
      const hy = origin[1] + dy * t;
      const hz = origin[2] + dz * t;

      const rx = hx - pane.pos[0];
      const ry = hy - pane.pos[1];
      const rz = hz - pane.pos[2];

      const u = (rx * pane.right[0] + ry * pane.right[1] + rz * pane.right[2]) / pane.halfWidth;
      if (u < -1.0 || u > 1.0) continue;
      const v = (rx * pane.up[0] + ry * pane.up[1] + rz * pane.up[2]) / pane.halfHeight;
      if (v < -1.0 || v > 1.0) continue;

      // If already partial, still allow hitting surviving sectors or widening the burn hole
      bestT = t;
      bestPane = pane;
      bestPoint = [hx, hy, hz];
      bestU = clamp(u, -0.88, 0.88);
      bestV = clamp(v, -0.88, 0.88);
    }

    if (!bestPane || !bestPoint) {
      return { hit: null, debris: [] };
    }

    const debris: MicroDebrisSpawn[] = [];
    const prevMask = bestPane.sectorMask;
    const prevCount = popcount12(prevMask);

    let removedMask = 0;
    if (bestPane.stage === 'intact' || bestPane.stage === 'cracked') {
      // First beam hit punches a localized radial hole (5-7 sectors) leaving sharp frame teeth!
      bestPane.impactU = bestU;
      bestPane.impactV = bestV;
      const punchCount = 5 + Math.floor(this.rng() * 3); // 5..7 sectors removed, 5..7 teeth remain
      const centerSec = sectorIndexFromUV(bestU + 0.01, bestV + 0.01, 0, 0);

      let nextMask = prevMask;
      for (let k = 0; k < punchCount; k++) {
        // Alternate outward from hit direction with slight skip for jagged teeth
        const offset = k % 2 === 0 ? Math.floor(k / 2) : -Math.ceil(k / 2);
        const sec = ((centerSec + offset) % GLASS_SECTOR_COUNT + GLASS_SECTOR_COUNT) % GLASS_SECTOR_COUNT;
        const bit = 1 << sec;
        if ((nextMask & bit) !== 0) {
          nextMask &= ~bit;
          removedMask |= bit;
        }
      }
      bestPane.sectorMask = nextMask;
      bestPane.stress = Math.max(bestPane.stress, 0.9);
      bestPane.stage = popcount12(nextMask) <= 1 ? 'broken' : 'partial';
      if (bestPane.stage === 'broken') {
        removedMask |= bestPane.sectorMask;
        bestPane.sectorMask = 0;
      }
    } else {
      // Sustained sweep on already-partial pane widens hole and shatters remaining teeth
      const punchCount = Math.min(prevCount, 4 + Math.floor(this.rng() * 3));
      let nextMask = prevMask;
      let punched = 0;
      const startSec = sectorIndexFromUV(bestU, bestV, bestPane.impactU, bestPane.impactV);
      for (let k = 0; k < GLASS_SECTOR_COUNT && punched < punchCount; k++) {
        const sec = (startSec + k) % GLASS_SECTOR_COUNT;
        const bit = 1 << sec;
        if ((nextMask & bit) !== 0) {
          nextMask &= ~bit;
          removedMask |= bit;
          punched++;
        }
      }
      if (popcount12(nextMask) <= 2) {
        removedMask |= nextMask;
        nextMask = 0;
        bestPane.stage = 'broken';
        bestPane.stress = 1.0;
      } else {
        bestPane.stage = 'partial';
        bestPane.stress = 1.0;
      }
      bestPane.sectorMask = nextMask;
    }

    // Spray glittering shards along the beam direction + outward normal splash
    const sprayDir: Vec3 = [
      dx * 0.65 + bestPane.normal[0] * 0.35,
      dy * 0.65 + bestPane.normal[1] * 0.35,
      dz * 0.65 + 0.12,
    ];
    const removedCount = Math.max(3, popcount12(removedMask));
    this.emitPaneShards(bestPane, removedCount * 2, sprayDir, 4.5, 11.0, removedMask, debris);

    this.version++;
    return {
      hit: { pane: bestPane, point: bestPoint, t: bestT },
      debris,
    };
  }

  getCounts(): GlassCounts {
    let intact = 0;
    let cracked = 0;
    let partial = 0;
    let broken = 0;

    for (let i = 0; i < this.panes.length; i++) {
      const st: GlassStage = this.panes[i].stage;
      if (st === 'intact') intact++;
      else if (st === 'cracked') cracked++;
      else if (st === 'partial') partial++;
      else broken++;
    }

    return {
      total: this.panes.length,
      intact,
      cracked,
      partial,
      broken,
    };
  }

  reset(): void {
    this.rng = createRng(this.seed);
    for (let i = 0; i < this.panes.length; i++) {
      const p = this.panes[i];
      p.stress = 0;
      p.impactU = 0;
      p.impactV = 0;
      p.sectorMask = GLASS_ALL_SECTORS;
      p.stage = 'intact';
    }
    this.version++;
  }
}
