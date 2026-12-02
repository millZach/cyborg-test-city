// Embedded Steel Rebar Cage Store for Reinforced Concrete Pieces (Milestone 3).
// Pre-generates internal steel rod grids for every HeroPieceMeta with hasRebar === true
// (core-wall, slab, core-stair). All rods start hidden (exposed = false) for zero intact
// render cost, and are revealed with permanent outward plastic bend when concrete fractures.

import type { HeroPieceMeta, RebarSegment, Vec3 } from '../physics/types.ts';

// ---------------------------------------------------------------------------
// Deterministic Mulberry32 PRNG & Vector Helpers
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

function hashUint(a: number, b: number): number {
  let h = (a ^ Math.imul(b, 0x9e3779b1)) >>> 0;
  h = Math.imul(h ^ (h >>> 16), 0x85ebca6b) >>> 0;
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35) >>> 0;
  return (h ^ (h >>> 16)) >>> 0;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function normalize3(x: number, y: number, z: number, fallback: Vec3 = [0, 0, 1]): Vec3 {
  const len = Math.hypot(x, y, z);
  if (!(len > 1e-6)) return [fallback[0], fallback[1], fallback[2]];
  return [x / len, y / len, z / len];
}

function cross3(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

interface RodRecord {
  segment: RebarSegment;
  minorAxis: 0 | 1 | 2;
  rodSeed: number;
}

/**
 * Generates and manages exposed rebar rod cages for reinforced concrete building pieces.
 * Segments are created once on construction and cached by monotonic `version` for
 * zero-overhead GPU instance updates.
 */
export class RebarCageStore {
  readonly totalCount: number;

  private readonly allRecords: RodRecord[] = [];
  private readonly byBody = new Map<number, RodRecord[]>();
  private readonly baseSeed: number;

  private _exposedCount = 0;
  private _version = 0;
  private cachedExposed: RebarSegment[] = [];
  private cachedVersion = -1;

  constructor(pieces: HeroPieceMeta[], seed = 0x52454241) {
    this.baseSeed = seed >>> 0;

    for (let i = 0; i < pieces.length; i++) {
      const piece = pieces[i];
      if (!piece.hasRebar) continue;

      const rng = createRng(hashUint(this.baseSeed, piece.bodyId + 1));
      const records = this.buildCageForPiece(piece, rng);
      if (records.length === 0) continue;

      this.byBody.set(piece.bodyId, records);
      for (let j = 0; j < records.length; j++) {
        this.allRecords.push(records[j]);
      }
    }

    this.totalCount = this.allRecords.length;
  }

  get exposedCount(): number {
    return this._exposedCount;
  }

  get version(): number {
    return this._version;
  }

  /**
   * Marks all rebar rods belonging to `bodyId` as exposed and applies a permanent
   * outward plastic bend away from `impactCenter` with deterministic noise.
   * Returns the number of newly exposed rods (0 if body has no rebar or was already exposed).
   */
  exposeForBody(bodyId: number, impactCenter?: Vec3, bendStrength?: number): number {
    const records = this.byBody.get(bodyId);
    if (!records || records.length === 0) return 0;

    const strengthScale =
      bendStrength === undefined ? 1.0 : clamp(bendStrength, 0, 1.5);

    let newlyExposed = 0;

    for (let i = 0; i < records.length; i++) {
      const rec = records[i];
      const seg = rec.segment;
      if (seg.exposed) continue;

      seg.exposed = true;
      newlyExposed++;
      this._exposedCount++;

      const rng = createRng(hashUint(rec.rodSeed, 0x7f4a7c15));

      // Compute midpoint and rod tangent
      const mx = (seg.a[0] + seg.b[0]) * 0.5;
      const my = (seg.a[1] + seg.b[1]) * 0.5;
      const mz = (seg.a[2] + seg.b[2]) * 0.5;
      const rodDir = normalize3(
        seg.b[0] - seg.a[0],
        seg.b[1] - seg.a[1],
        seg.b[2] - seg.a[2],
        [1, 0, 0],
      );

      // Build perpendicular basis around the rod for realistic lateral splay
      const helper: Vec3 = Math.abs(rodDir[2]) < 0.85 ? [0, 0, 1] : [1, 0, 0];
      const perpU = normalize3(
        ...cross3(rodDir, helper),
        [0, 1, 0],
      );
      const perpV = cross3(rodDir, perpU);

      // Default fallback outward direction along the piece's minor thickness axis
      const minorSign = rng() < 0.5 ? -1 : 1;
      const fallbackDir: Vec3 = [
        rec.minorAxis === 0 ? minorSign : 0,
        rec.minorAxis === 1 ? minorSign : 0,
        rec.minorAxis === 2 ? minorSign : 0,
      ];

      let outDir: Vec3;
      if (impactCenter) {
        const dx = mx - impactCenter[0];
        const dy = my - impactCenter[1];
        const dz = mz - impactCenter[2];
        const dist = Math.hypot(dx, dy, dz);
        if (dist > 1e-4) {
          outDir = [dx / dist, dy / dist, dz / dist];
        } else {
          outDir = fallbackDir;
        }
      } else {
        outDir = fallbackDir;
      }

      // Blend deterministic lateral splay so neighboring rods twist organically
      const splayU = (rng() - 0.5) * 0.55;
      const splayV = (rng() - 0.5) * 0.55;
      const bendDir = normalize3(
        outDir[0] + perpU[0] * splayU + perpV[0] * splayV,
        outDir[1] + perpU[1] * splayU + perpV[1] * splayV,
        outDir[2] + perpU[2] * splayU + perpV[2] * splayV,
        fallbackDir,
      );

      // Permanent outward bend: 0.18..0.35 m at default strengthScale = 1.0
      const baseMag = 0.18 + rng() * 0.17;
      const mag = Math.min(0.35, baseMag * strengthScale);

      seg.bendOffset = [
        bendDir[0] * mag,
        bendDir[1] * mag,
        bendDir[2] * mag,
      ];
    }

    if (newlyExposed > 0) {
      this._version++;
    }

    return newlyExposed;
  }

  /**
   * Returns all currently exposed rebar segments (cached by `version`).
   */
  getExposedSegments(): RebarSegment[] {
    if (this.cachedVersion !== this._version) {
      const out: RebarSegment[] = [];
      for (let i = 0; i < this.allRecords.length; i++) {
        const seg = this.allRecords[i].segment;
        if (seg.exposed) out.push(seg);
      }
      this.cachedExposed = out;
      this.cachedVersion = this._version;
    }
    return this.cachedExposed;
  }

  /**
   * Returns all rebar segments belonging to a specific host body (exposed or hidden).
   */
  getSegmentsForBody(bodyId: number): RebarSegment[] {
    const records = this.byBody.get(bodyId);
    if (!records) return [];
    const out: RebarSegment[] = new Array(records.length);
    for (let i = 0; i < records.length; i++) {
      out[i] = records[i].segment;
    }
    return out;
  }

  /**
   * Hides all rebar rods and clears permanent plastic bends (e.g. on scene reset).
   */
  reset(): void {
    for (let i = 0; i < this.allRecords.length; i++) {
      const seg = this.allRecords[i].segment;
      seg.exposed = false;
      seg.bendOffset = [0, 0, 0];
    }
    this._exposedCount = 0;
    this._version++;
    this.cachedExposed = [];
    this.cachedVersion = this._version;
  }

  private buildCageForPiece(piece: HeroPieceMeta, rng: () => number): RodRecord[] {
    const h = piece.halfExtents;
    const p = piece.pos;

    // Sort local axes [0, 1, 2] descending by halfExtent so rods span the two longest axes
    const axes: [0 | 1 | 2, 0 | 1 | 2, 0 | 1 | 2] = [0, 1, 2];
    axes.sort((a, b) => h[b] - h[a]);
    const major0 = axes[0];
    const major1 = axes[1];
    const minor = axes[2];

    const h0 = h[major0];
    const h1 = h[major1];
    const hMinor = h[minor];

    if (h0 < 0.05 || h1 < 0.05) return [];

    // Target spacing ~0.65-0.90 m apart, yielding 4-8 rods per concrete piece
    const spacing = 0.65 + rng() * 0.25;
    let countAlong0 = Math.max(2, Math.round((2 * h1 * 0.86) / spacing));
    let countAlong1 = Math.max(2, Math.round((2 * h0 * 0.86) / spacing));

    while (countAlong0 + countAlong1 > 8) {
      if (countAlong0 >= countAlong1 && countAlong0 > 2) {
        countAlong0--;
      } else if (countAlong1 > 2) {
        countAlong1--;
      } else {
        break;
      }
    }

    const cover0 = Math.min(0.06, h0 * 0.1);
    const cover1 = Math.min(0.06, h1 * 0.1);
    const span0 = Math.max(0.02, h0 - cover0);
    const span1 = Math.max(0.02, h1 - cover1);

    // Slight layer separation along the thin axis so crossing steel mats don't z-fight
    const layerOffset = Math.min(0.028, hMinor * 0.28);

    const records: RodRecord[] = [];
    let rodIdx = 0;

    // Layer A: rods running along major0, distributed across major1
    for (let i = 0; i < countAlong0; i++) {
      const t = countAlong0 === 1 ? 0 : (i / (countAlong0 - 1)) * 2 - 1;
      const jitter = (rng() - 0.5) * 0.08 * (span1 / Math.max(1, countAlong0));
      const off1 = clamp(t * span1 * 0.88 + jitter, -span1, span1);

      const a: Vec3 = [p[0], p[1], p[2]];
      const b: Vec3 = [p[0], p[1], p[2]];
      a[major0] = p[major0] - span0;
      b[major0] = p[major0] + span0;
      a[major1] = p[major1] + off1;
      b[major1] = p[major1] + off1;
      a[minor] = p[minor] - layerOffset;
      b[minor] = p[minor] - layerOffset;

      const radius = 0.018 + rng() * 0.006; // 0.018..0.024 m
      records.push({
        segment: {
          a,
          b,
          radius,
          hostBodyId: piece.bodyId,
          exposed: false,
          bendOffset: [0, 0, 0],
        },
        minorAxis: minor,
        rodSeed: hashUint(this.baseSeed, (piece.bodyId << 4) ^ rodIdx++),
      });
    }

    // Layer B: rods running along major1, distributed across major0
    for (let i = 0; i < countAlong1; i++) {
      const t = countAlong1 === 1 ? 0 : (i / (countAlong1 - 1)) * 2 - 1;
      const jitter = (rng() - 0.5) * 0.08 * (span0 / Math.max(1, countAlong1));
      const off0 = clamp(t * span0 * 0.88 + jitter, -span0, span0);

      const a: Vec3 = [p[0], p[1], p[2]];
      const b: Vec3 = [p[0], p[1], p[2]];
      a[major1] = p[major1] - span1;
      b[major1] = p[major1] + span1;
      a[major0] = p[major0] + off0;
      b[major0] = p[major0] + off0;
      a[minor] = p[minor] + layerOffset;
      b[minor] = p[minor] + layerOffset;

      const radius = 0.018 + rng() * 0.006; // 0.018..0.024 m
      records.push({
        segment: {
          a,
          b,
          radius,
          hostBodyId: piece.bodyId,
          exposed: false,
          bendOffset: [0, 0, 0],
        },
        minorAxis: minor,
        rodSeed: hashUint(this.baseSeed, (piece.bodyId << 4) ^ rodIdx++),
      });
    }

    return records;
  }
}
