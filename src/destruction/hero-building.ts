// 15-Storey Steel/RC Hero Building generator & pure-CPU 6-DOF structural damage controller (Milestone 2).
// Coordinate system: Z-up, metres, seconds, tonnes, kN, kPa. Gravity acts along -Z.

import {
  BodyFlag,
  MAX_BODY_BONDS,
  SHAPE_OBB,
  StructuralMaterialId,
  type BodySpawn,
  type BondSpawn,
  type DynamicBodyPatch,
  type HeroBuildingData,
  type HeroElementKind,
  type HeroPieceMeta,
  type Quat,
  type StoreyImpactLoad,
  type StressSolveResult,
  type StructuralElement,
  type StructuralNode,
  type Vec3,
  type WakeVolume,
} from '../physics/types.ts';
import {
  StructuralStressSolver,
  type CantileverMotion,
} from '../physics/stress.ts';

export const DEFAULT_STOREYS = 15;
export const STOREY_HEIGHT = 3.6;
export const BAY_SPACING = 6.0;
const GRID_COORDS = [-9, -3, 3, 9] as const;

export interface HeroBuildingOptions {
  storeys?: number;
  center?: [number, number];
  seed?: number;
}

export interface HeroDamageResult {
  dynamicPatches: DynamicBodyPatch[];
  brokenBondIds: number[];
  removedCount: number;
  failedElementsCount: number;
  yieldingElementsCount: number;
  detachedCount: number;
  stressSolveMs: number;
  wakeVolume: WakeVolume;
  /**
   * Pieces that lost their support but stand for a beat before they go (AGENTS.md: "A building
   * stands for a beat after it is hit, then goes"). They are no longer standing in the support
   * graph, and their bonds to what still stands are already in `brokenBondIds`, but the world keeps
   * them fixed until `delay` seconds after the hit, then releases `patches` as it would have at once.
   */
  held?: HeldRelease[];
}

export interface HeldRelease {
  /** Seconds after the hit. */
  delay: number;
  patches: DynamicBodyPatch[];
  wakeVolume: WakeVolume;
}

/** How long a section that lost its support stands before it goes (the tower prototype's `BEAT`), plus up to `BEAT_JITTER`. */
export const BEAT_SECONDS = 0.8;
export const BEAT_JITTER = 0.3;
/** Members that fail under the redistributed load go this long before the section they held. */
export const BEAT_MEMBER_LEAD = 0.25;
/** After the beat, the failure walks on: one more stress wave every `CASCADE_WAVE_SECONDS` (the prototype's `wave`). */
export const CASCADE_WAVE_SECONDS = 0.3;
/** A cascade never runs more than this many later waves after one hit. */
export const CASCADE_MAX_WAVES = 40;

export interface StandingSupportAudit {
  standingCount: number;
  floatingStandingPieces: number;
}

// ---------------------------------------------------------------------------
// Small deterministic RNG & quaternion helpers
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

const IDENTITY_QUAT: Quat = [0, 0, 0, 1];

function quatFromAxisY(angleRad: number): Quat {
  const half = angleRad * 0.5;
  return [0, Math.sin(half), 0, Math.cos(half)];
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

function normalize3(v: Vec3): Vec3 {
  const len = Math.hypot(v[0], v[1], v[2]);
  if (len < 1e-8) return [0, 0, 1];
  return [v[0] / len, v[1] / len, v[2] / len];
}

// ---------------------------------------------------------------------------
// 15-Storey Steel / RC Hero Building Generator
// ---------------------------------------------------------------------------
export function buildHeroBuilding(opts: HeroBuildingOptions = {}): HeroBuildingData {
  const storeys = Math.max(2, Math.floor(opts.storeys ?? DEFAULT_STOREYS));
  const cx = opts.center?.[0] ?? 0;
  const cy = opts.center?.[1] ?? 0;
  const H = STOREY_HEIGHT;

  // 1. Structural 4x4 grid nodes across levels iz = 0..storeys
  const nodes: StructuralNode[] = [];
  const nodeId = (ix: number, iy: number, iz: number): number => iz * 16 + iy * 4 + ix;
  for (let iz = 0; iz <= storeys; iz++) {
    const z = iz * H;
    for (let iy = 0; iy < 4; iy++) {
      for (let ix = 0; ix < 4; ix++) {
        nodes.push({
          id: nodeId(ix, iy, iz),
          pos: [cx + GRID_COORDS[ix], cy + GRID_COORDS[iy], z],
          fixed: iz === 0,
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

  // Helper to add a standing architectural piece (starts Static, mass=0 in BodySpawn)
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
    const staticFlags = p.flags | BodyFlag.Static;

    bodies.push({
      pos: [p.pos[0], p.pos[1], p.pos[2]],
      quat: [quat[0], quat[1], quat[2], quat[3]],
      halfExtents: [p.halfExtents[0], p.halfExtents[1], p.halfExtents[2]],
      mass: 0, // Static until released by blast or 6-DOF stress collapse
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
      flags: p.flags, // Base flags (without Static, for clean dynamic release)
      nodeIds: [...p.nodeIds],
      elementId: -1,
      hasRebar: p.hasRebar,
    });
    pieceQuats.push(quat);

    totalMass += p.dynamicMass;

    // Distribute dead-load mass accurately onto attached structural nodes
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
    elements.push({
      ...e,
      id,
      bondIds: [],
      alive: true,
    });
    if (e.bodyId >= 0) {
      pieces[e.bodyId].elementId = id;
    }
    return id;
  }

  // Indexing tables for clean bond assembly
  const colBody = new Map<string, number>(); // `${ix},${iy},${s}` -> bodyId
  const girderXBody = new Map<string, number>(); // `${ix},${iy},${s}` (spans ix..ix+1 at iy)
  const girderYBody = new Map<string, number>(); // `${ix},${iy},${s}` (spans iy..iy+1 at ix)
  const coreBody = new Map<string, number>(); // `${tag},${s}` -> bodyId
  const slabBody = new Map<string, number>(); // `${bx},${by},${qx},${qy},${s}` -> bodyId
  const facadeLowerX = new Map<string, number>(); // `${bx},${side},${s}` (side 0=south, 1=north)
  const facadeUpperX = new Map<string, number>();
  const facadeLowerY = new Map<string, number>(); // `${by},${side},${s}` (side 0=west, 1=east)
  const facadeUpperY = new Map<string, number>();
  const cornerMullion = new Map<string, number>(); // `${cxIdx},${cyIdx},${s}` (0 or 3)
  const stairBodies: Array<{ landing: number; flight1: number; flight2: number }> = [];
  const partitionMeta: Array<{ bodyId: number; storey: number; supportSlabs: number[] }> = [];

  // -------------------------------------------------------------------------
  // Build each storey s = 0 .. storeys - 1
  // -------------------------------------------------------------------------
  for (let s = 0; s < storeys; s++) {
    const z0 = s * H;
    const z1 = (s + 1) * H;
    const izTop = s + 1;

    // Tapered steel H-column section properties (W14x132 -> W14x90 -> W14x68, Strong-Column / Weak-Beam!)
    // Calibrated so undamaged ground columns sit around ~0.27-0.35 utilization,
    // corner blasts snap the weaker girders while surviving perimeter columns hold the rest of the tower,
    // and mid-height core+side loss decisively crushes all 4 surviving corner columns!
    const tier = s < Math.floor(storeys / 3) ? 0 : s < Math.floor((2 * storeys) / 3) ? 1 : 2;
    const colArea = tier === 0 ? 0.022 : tier === 1 ? 0.016 : 0.012;
    const colI = tier === 0 ? 0.00075 : tier === 1 ? 0.00056 : 0.0004;
    const colW = tier === 0 ? 0.0034 : tier === 1 ? 0.0025 : 0.0018;
    const colJ = tier === 0 ? 0.00014 : tier === 1 ? 0.0001 : 0.00007;
    const colMass = tier === 0 ? 1.35 : tier === 1 ? 1.15 : 0.95;

    // 1. Perimeter Steel H-Columns (12 per storey)
    for (let iy = 0; iy < 4; iy++) {
      for (let ix = 0; ix < 4; ix++) {
        const isPerimeter = ix === 0 || ix === 3 || iy === 0 || iy === 3;
        if (!isPerimeter) continue;

        const nBot = nodeId(ix, iy, s);
        const nTop = nodeId(ix, iy, izTop);
        const bid = addPiece({
          kind: 'steel-column',
          material: StructuralMaterialId.Steel,
          storey: s,
          structural: true,
          dynamicMass: colMass,
          pos: [cx + GRID_COORDS[ix], cy + GRID_COORDS[iy], z0 + 1.67],
          halfExtents: [0.225, 0.225, 1.665], // 0.45 x 0.45 x 3.33 m, flush below slab
          flags: BodyFlag.Steel,
          nodeIds: [nTop],
          hasRebar: false,
          friction: 0.55,
        });
        colBody.set(`${ix},${iy},${s}`, bid);

        addElement({
          nodeA: nBot,
          nodeB: nTop,
          material: StructuralMaterialId.Steel,
          area: colArea,
          Iy: colI,
          Iz: colI,
          J: colJ,
          Wy: colW,
          Wz: colW,
          bodyId: bid,
          kind: 'steel-column',
          storey: s,
        });
      }
    }

    // 2. Horizontal Steel I-Beam Girders (20 per floor: 10 along X + 10 along Y, skipping 4 core wall faces)
    // W16x36-W16x40 class I-beam: stable at ~0.25-0.35 under undamaged dead load,
    // guaranteed 6-DOF cantilever bending failure (> 1.15 util) when lower corner columns are blasted!
    const girderA = 0.0072;
    const girderIy = 0.000185;
    const girderIz = 0.000022;
    const girderWy = 0.00084;
    const girderWz = 0.00015;
    const girderJ = 0.000008;
    const girderMass = 0.78;
    const girderZ = z1 - 0.48; // [z1 - 0.70, z1 - 0.26], flush under slab [z1 - 0.25, z1 - 0.01]

    // X-girders
    for (let iy = 0; iy < 4; iy++) {
      for (let ix = 0; ix < 3; ix++) {
        // Skip central core South (ix=1, iy=1) and North (ix=1, iy=2) edges (core walls occupy them)
        if (ix === 1 && (iy === 1 || iy === 2)) continue;
        const nA = nodeId(ix, iy, izTop);
        const nB = nodeId(ix + 1, iy, izTop);
        const xMid = cx + (GRID_COORDS[ix] + GRID_COORDS[ix + 1]) * 0.5;
        const bid = addPiece({
          kind: 'steel-girder',
          material: StructuralMaterialId.Steel,
          storey: s,
          structural: true,
          dynamicMass: girderMass,
          pos: [xMid, cy + GRID_COORDS[iy], girderZ],
          halfExtents: [2.76, 0.15, 0.22], // 5.52 x 0.30 x 0.44 m
          flags: BodyFlag.Steel,
          nodeIds: [nA, nB],
          hasRebar: false,
          friction: 0.55,
        });
        girderXBody.set(`${ix},${iy},${s}`, bid);

        addElement({
          nodeA: nA,
          nodeB: nB,
          material: StructuralMaterialId.Steel,
          area: girderA,
          Iy: girderIy,
          Iz: girderIz,
          J: girderJ,
          Wy: girderWy,
          Wz: girderWz,
          bodyId: bid,
          kind: 'steel-girder',
          storey: s,
        });
      }
    }

    // Y-girders
    for (let ix = 0; ix < 4; ix++) {
      for (let iy = 0; iy < 3; iy++) {
        // Skip central core West (ix=1, iy=1) and East (ix=2, iy=1) edges
        if (iy === 1 && (ix === 1 || ix === 2)) continue;
        const nA = nodeId(ix, iy, izTop);
        const nB = nodeId(ix, iy + 1, izTop);
        const yMid = cy + (GRID_COORDS[iy] + GRID_COORDS[iy + 1]) * 0.5;
        const bid = addPiece({
          kind: 'steel-girder',
          material: StructuralMaterialId.Steel,
          storey: s,
          structural: true,
          dynamicMass: girderMass,
          pos: [cx + GRID_COORDS[ix], yMid, girderZ],
          halfExtents: [0.15, 2.76, 0.22], // 0.30 x 5.52 x 0.44 m
          flags: BodyFlag.Steel,
          nodeIds: [nA, nB],
          hasRebar: false,
          friction: 0.55,
        });
        girderYBody.set(`${ix},${iy},${s}`, bid);

        addElement({
          nodeA: nA,
          nodeB: nB,
          material: StructuralMaterialId.Steel,
          area: girderA,
          Iy: girderIy,
          Iz: girderIz,
          J: girderJ,
          Wy: girderWy,
          Wz: girderWz,
          bodyId: bid,
          kind: 'steel-girder',
          storey: s,
        });
      }
    }

    // 3. Reinforced Concrete Shear Lift Core (9 wall panels + 3 interior concrete stair pieces per storey)
    const c00 = nodeId(1, 1, s);
    const c10 = nodeId(2, 1, s);
    const c01 = nodeId(1, 2, s);
    const c11 = nodeId(2, 2, s);
    const t00 = nodeId(1, 1, izTop);
    const t10 = nodeId(2, 1, izTop);
    const t01 = nodeId(1, 2, izTop);
    const t11 = nodeId(2, 2, izTop);

    const coreFlags = BodyFlag.Concrete | BodyFlag.Core | BodyFlag.Rebar;
    const corePierSpecs: Array<{
      tag: string;
      pos: Vec3;
      half: Vec3;
      mass: number;
      nBot: number;
      nTop: number;
      area: number;
    }> = [
      // South face (y = -3), 2 panels
      { tag: 'SL', pos: [cx - 1.595, cy - 3.0, z0 + 1.67], half: [1.585, 0.19, 1.665], mass: 7.4, nBot: c00, nTop: t00, area: 0.90 },
      { tag: 'SR', pos: [cx + 1.595, cy - 3.0, z0 + 1.67], half: [1.585, 0.19, 1.665], mass: 7.4, nBot: c10, nTop: t10, area: 0.90 },
      // West face (x = -3), 2 panels fitting between South & North walls
      { tag: 'WS', pos: [cx - 3.0, cy - 1.405, z0 + 1.67], half: [0.19, 1.395, 1.665], mass: 6.5, nBot: c00, nTop: t00, area: 0.86 },
      { tag: 'WN', pos: [cx - 3.0, cy + 1.405, z0 + 1.67], half: [0.19, 1.395, 1.665], mass: 6.5, nBot: c01, nTop: t01, area: 0.86 },
      // East face (x = +3), 2 panels fitting between South & North walls
      { tag: 'ES', pos: [cx + 3.0, cy - 1.405, z0 + 1.67], half: [0.19, 1.395, 1.665], mass: 6.5, nBot: c10, nTop: t10, area: 0.86 },
      { tag: 'EN', pos: [cx + 3.0, cy + 1.405, z0 + 1.67], half: [0.19, 1.395, 1.665], mass: 6.5, nBot: c11, nTop: t11, area: 0.86 },
      // North face (y = +3) WITH elevator doorway opening x in [-1.10, +1.10], z in [z0, z0 + 2.40]
      { tag: 'NL', pos: [cx - 2.14, cy + 3.0, z0 + 1.67], half: [1.04, 0.19, 1.665], mass: 5.0, nBot: c01, nTop: t01, area: 0.78 },
      { tag: 'NR', pos: [cx + 2.14, cy + 3.0, z0 + 1.67], half: [1.04, 0.19, 1.665], mass: 5.0, nBot: c11, nTop: t11, area: 0.78 },
    ];

    for (const spec of corePierSpecs) {
      const bid = addPiece({
        kind: 'core-wall',
        material: StructuralMaterialId.Concrete,
        storey: s,
        structural: true,
        dynamicMass: spec.mass,
        pos: spec.pos,
        halfExtents: spec.half,
        flags: coreFlags,
        nodeIds: [spec.nTop],
        hasRebar: true,
        friction: 0.72,
      });
      coreBody.set(`${spec.tag},${s}`, bid);

      addElement({
        nodeA: spec.nBot,
        nodeB: spec.nTop,
        material: StructuralMaterialId.Concrete,
        area: spec.area,
        Iy: 0.55, // True 3.0m x 0.38m RC shear wall in-plane stiffness & section modulus
        Iz: 0.55,
        J: 0.16,
        Wy: 0.68,
        Wz: 0.68,
        bodyId: bid,
        kind: 'core-wall',
        storey: s,
      });
    }

    // North elevator doorway header lintel beam (physical piece + horizontal coupling element t01 -> t11)
    const lintelBid = addPiece({
      kind: 'core-wall',
      material: StructuralMaterialId.Concrete,
      storey: s,
      structural: true,
      dynamicMass: 1.9,
      pos: [cx, cy + 3.0, z0 + 2.8675],
      halfExtents: [1.08, 0.19, 0.4675], // 2.16 x 0.38 x 0.935 m above 2.40 m doorway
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

    // Virtual horizontal concrete coupling links along top of South, West, East core walls
    // (tie the 4 core corner nodes into a closed concrete shear box; backed by core panels)
    const coreCouplings: Array<[number, number]> = [
      [t00, t10],
      [t00, t01],
      [t10, t11],
    ];
    for (const [na, nb] of coreCouplings) {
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

    // Interior Concrete Stair Landing + 2 Sloped Stair Flights inside the -Y half of the lift core
    const stairFlags = BodyFlag.Concrete | BodyFlag.Core | BodyFlag.Rebar;
    const stairNodes = [t00, t10];
    const landingBid = addPiece({
      kind: 'core-stair',
      material: StructuralMaterialId.Concrete,
      storey: s,
      structural: false,
      dynamicMass: 1.6,
      pos: [cx - 2.05, cy - 1.55, z0 + 1.8],
      halfExtents: [0.65, 1.15, 0.1],
      flags: stairFlags,
      nodeIds: [t00],
      hasRebar: true,
      friction: 0.7,
    });
    const flight1Bid = addPiece({
      kind: 'core-stair',
      material: StructuralMaterialId.Concrete,
      storey: s,
      structural: false,
      dynamicMass: 1.5,
      pos: [cx + 0.3, cy - 2.15, z0 + 0.98],
      halfExtents: [1.52, 0.5, 0.1],
      quat: quatFromAxisY(0.4636), // +26.6 deg: rises from +X (low) to -X (mid-landing)
      flags: stairFlags,
      nodeIds: stairNodes,
      hasRebar: true,
      friction: 0.7,
    });
    const flight2Bid = addPiece({
      kind: 'core-stair',
      material: StructuralMaterialId.Concrete,
      storey: s,
      structural: false,
      dynamicMass: 1.5,
      pos: [cx + 0.3, cy - 0.95, z0 + 2.58],
      halfExtents: [1.52, 0.5, 0.1],
      quat: quatFromAxisY(-0.4636), // -26.6 deg: rises from -X (mid-landing) to +X (upper floor)
      flags: stairFlags,
      nodeIds: stairNodes,
      hasRebar: true,
      friction: 0.7,
    });
    stairBodies.push({ landing: landingBid, flight1: flight1Bid, flight2: flight2Bid });

    // 4. Reinforced Concrete Floor Slabs (2x2 panels per 6m x 6m bay; central core bay capped on roof)
    const slabZ = z1 - 0.13; // [z1 - 0.25, z1 - 0.01]
    const slabFlags = BodyFlag.Concrete | BodyFlag.Rebar;
    for (let by = 0; by < 3; by++) {
      for (let bx = 0; bx < 3; bx++) {
        const isCoreShaft = bx === 1 && by === 1;
        if (isCoreShaft && s < storeys - 1) continue; // Open elevator/stair shaft on storeys 0..13

        const xBay0 = GRID_COORDS[bx];
        const yBay0 = GRID_COORDS[by];

        for (let qy = 0; qy < 2; qy++) {
          for (let qx = 0; qx < 2; qx++) {
            const px = cx + xBay0 + 1.5 + qx * 3.0;
            const py = cy + yBay0 + 1.5 + qy * 3.0;
            // Nearest bay corner node at floor level izTop
            const cornerNid = nodeId(bx + qx, by + qy, izTop);
            const bid = addPiece({
              kind: 'slab',
              material: StructuralMaterialId.Concrete,
              storey: s,
              structural: false,
              dynamicMass: 5.0, // ~2.13 m^3 * 2.35 t/m^3
              pos: [px, py, slabZ],
              halfExtents: [1.485, 1.485, 0.12], // 2.97 x 2.97 x 0.24 m (0.03 m joint gap)
              flags: slabFlags,
              nodeIds: [cornerNid],
              hasRebar: true,
              friction: 0.7,
            });
            slabBody.set(`${bx},${by},${qx},${qy},${s}`, bid);
          }
        }

        // Horizontal floor-slab diaphragm diagonal link (keeps floors acting as rigid XY diaphragms
        // without creating artificial vertical truss resistance; cracked out-of-plane Iy snaps in cantilever)
        if (!isCoreShaft) {
          const flip = (bx + by) % 2 === 0;
          const nDiagA = flip ? nodeId(bx, by, izTop) : nodeId(bx + 1, by, izTop);
          const nDiagB = flip ? nodeId(bx + 1, by + 1, izTop) : nodeId(bx, by + 1, izTop);
          addElement({
            nodeA: nDiagA,
            nodeB: nDiagB,
            material: StructuralMaterialId.Concrete,
            area: 0.24,
            Iy: 0.00011, // Cracked slab vertical bending stiffness (stays ~0.22 undamaged, cracks on corner loss)
            Iz: 0.035, // Strong in-plane diaphragm stiffness
            J: 0.0004,
            Wy: 0.0036,
            Wz: 0.055,
            bodyId: -1,
            kind: 'slab',
            storey: s,
          });
        }
      }
    }

    // 5. Architectural Facade Spandrel/Fascia Panels + 4 Corner Mullions (28 pieces per storey)
    // Open panoramic window band from z0 + 1.04 to z1 - 0.66 (~1.90 m tall) reveals steel & interiors!
    const facadeFlags = BodyFlag.Facade;
    // South (side=0, y=-9.32) & North (side=1, y=+9.32)
    for (let side = 0; side < 2; side++) {
      const iy = side === 0 ? 0 : 3;
      const yPos = cy + (side === 0 ? -9.32 : 9.32);
      for (let bx = 0; bx < 3; bx++) {
        const xMid = cx + (GRID_COORDS[bx] + GRID_COORDS[bx + 1]) * 0.5;
        const nA = nodeId(bx, iy, izTop);
        const nB = nodeId(bx + 1, iy, izTop);

        const lowBid = addPiece({
          kind: 'facade',
          material: StructuralMaterialId.Brick,
          storey: s,
          structural: false,
          dynamicMass: 1.75,
          pos: [xMid, yPos, z0 + 0.53],
          halfExtents: [2.75, 0.08, 0.51],
          flags: facadeFlags,
          nodeIds: [nA, nB],
          hasRebar: false,
          friction: 0.65,
        });
        facadeLowerX.set(`${bx},${side},${s}`, lowBid);

        const upBid = addPiece({
          kind: 'facade',
          material: StructuralMaterialId.Concrete,
          storey: s,
          structural: false,
          dynamicMass: 1.15,
          pos: [xMid, yPos, z1 - 0.34],
          halfExtents: [2.75, 0.08, 0.32],
          flags: facadeFlags,
          nodeIds: [nA, nB],
          hasRebar: false,
          friction: 0.65,
        });
        facadeUpperX.set(`${bx},${side},${s}`, upBid);
      }
    }

    // West (side=0, x=-9.32) & East (side=1, x=+9.32)
    for (let side = 0; side < 2; side++) {
      const ix = side === 0 ? 0 : 3;
      const xPos = cx + (side === 0 ? -9.32 : 9.32);
      for (let by = 0; by < 3; by++) {
        const yMid = cy + (GRID_COORDS[by] + GRID_COORDS[by + 1]) * 0.5;
        const nA = nodeId(ix, by, izTop);
        const nB = nodeId(ix, by + 1, izTop);

        const lowBid = addPiece({
          kind: 'facade',
          material: StructuralMaterialId.Brick,
          storey: s,
          structural: false,
          dynamicMass: 1.75,
          pos: [xPos, yMid, z0 + 0.53],
          halfExtents: [0.08, 2.75, 0.51],
          flags: facadeFlags,
          nodeIds: [nA, nB],
          hasRebar: false,
          friction: 0.65,
        });
        facadeLowerY.set(`${by},${side},${s}`, lowBid);

        const upBid = addPiece({
          kind: 'facade',
          material: StructuralMaterialId.Concrete,
          storey: s,
          structural: false,
          dynamicMass: 1.15,
          pos: [xPos, yMid, z1 - 0.34],
          halfExtents: [0.08, 2.75, 0.32],
          flags: facadeFlags,
          nodeIds: [nA, nB],
          hasRebar: false,
          friction: 0.65,
        });
        facadeUpperY.set(`${by},${side},${s}`, upBid);
      }
    }

    // 4 Corner Architectural Pilasters / Mullions
    for (const cxi of [0, 3]) {
      for (const cyi of [0, 3]) {
        const px = cx + (cxi === 0 ? -9.32 : 9.32);
        const py = cy + (cyi === 0 ? -9.32 : 9.32);
        const bid = addPiece({
          kind: 'facade',
          material: StructuralMaterialId.Concrete,
          storey: s,
          structural: false,
          dynamicMass: 0.85,
          pos: [px, py, z0 + 1.8],
          halfExtents: [0.16, 0.16, 1.78],
          flags: facadeFlags,
          nodeIds: [nodeId(cxi, cyi, izTop)],
          hasRebar: false,
          friction: 0.65,
        });
        cornerMullion.set(`${cxi},${cyi},${s}`, bid);
      }
    }

    // 6. Interior Breakable Drywall Partitions (6 per storey, positioned mid-bay clear of girders)
    const partFlags = BodyFlag.Partition;
    const partSpecs: Array<{
      pos: Vec3;
      half: Vec3;
      nodes: number[];
      slabKeys: Array<[number, number, number, number]>;
    }> = [
      // 4 corner-bay partitions along x = +-6
      {
        pos: [cx - 6.0, cy - 6.0, z0 + 1.66],
        half: [0.07, 2.55, 1.65],
        nodes: [nodeId(0, 0, izTop), nodeId(1, 0, izTop)],
        slabKeys: [[0, 0, 0, 0], [0, 0, 1, 1]],
      },
      {
        pos: [cx - 6.0, cy + 6.0, z0 + 1.66],
        half: [0.07, 2.55, 1.65],
        nodes: [nodeId(0, 3, izTop), nodeId(1, 3, izTop)],
        slabKeys: [[0, 2, 0, 1], [0, 2, 1, 0]],
      },
      {
        pos: [cx + 6.0, cy - 6.0, z0 + 1.66],
        half: [0.07, 2.55, 1.65],
        nodes: [nodeId(2, 0, izTop), nodeId(3, 0, izTop)],
        slabKeys: [[2, 0, 0, 0], [2, 0, 1, 1]],
      },
      {
        pos: [cx + 6.0, cy + 6.0, z0 + 1.66],
        half: [0.07, 2.55, 1.65],
        nodes: [nodeId(2, 3, izTop), nodeId(3, 3, izTop)],
        slabKeys: [[2, 2, 0, 1], [2, 2, 1, 0]],
      },
      // 2 central-corridor partitions along y = +-6
      {
        pos: [cx, cy - 6.0, z0 + 1.66],
        half: [2.55, 0.07, 1.65],
        nodes: [nodeId(1, 0, izTop), nodeId(2, 0, izTop)],
        slabKeys: [[1, 0, 0, 0], [1, 0, 1, 1]],
      },
      {
        pos: [cx, cy + 6.0, z0 + 1.66],
        half: [2.55, 0.07, 1.65],
        nodes: [nodeId(1, 3, izTop), nodeId(2, 3, izTop)],
        slabKeys: [[1, 2, 0, 1], [1, 2, 1, 0]],
      },
    ];

    for (const ps of partSpecs) {
      const bid = addPiece({
        kind: 'partition',
        material: StructuralMaterialId.Drywall,
        storey: s,
        structural: false,
        dynamicMass: 0.65,
        pos: ps.pos,
        halfExtents: ps.half,
        flags: partFlags,
        nodeIds: ps.nodes,
        hasRebar: false,
        friction: 0.55,
      });
      const supportSlabs: number[] = [];
      for (const [bx, by, qx, qy] of ps.slabKeys) {
        const upSlab = slabBody.get(`${bx},${by},${qx},${qy},${s}`);
        if (upSlab !== undefined) supportSlabs.push(upSlab);
        if (s > 0) {
          const downSlab = slabBody.get(`${bx},${by},${qx},${qy},${s - 1}`);
          if (downSlab !== undefined) supportSlabs.push(downSlab);
        }
      }
      partitionMeta.push({ bodyId: bid, storey: s, supportSlabs });
    }
  }

  // -------------------------------------------------------------------------
  // 7. Rooftop Plant Room, Parapets, HVAC Units & Spire (18 roof-unit pieces)
  // -------------------------------------------------------------------------
  const zRoof = storeys * H;
  const topStorey = storeys - 1;
  const roofNodeTop = (ix: number, iy: number) => nodeId(ix, iy, storeys);
  const roofUnitLinks: Array<{ bodyId: number; targets: number[]; material: StructuralMaterialId; maxF: number; maxM: number }> = [];

  // 4 Penthouse walls over central core
  const pentWalls: Array<{ pos: Vec3; half: Vec3; nodes: number[]; slabKey: string }> = [
    { pos: [cx, cy - 3.0, zRoof + 1.51], half: [3.18, 0.19, 1.5], nodes: [roofNodeTop(1, 1), roofNodeTop(2, 1)], slabKey: `1,1,0,0,${topStorey}` },
    { pos: [cx, cy + 3.0, zRoof + 1.51], half: [3.18, 0.19, 1.5], nodes: [roofNodeTop(1, 2), roofNodeTop(2, 2)], slabKey: `1,1,1,1,${topStorey}` },
    { pos: [cx - 3.0, cy, zRoof + 1.51], half: [0.19, 2.8, 1.5], nodes: [roofNodeTop(1, 1), roofNodeTop(1, 2)], slabKey: `1,1,0,1,${topStorey}` },
    { pos: [cx + 3.0, cy, zRoof + 1.51], half: [0.19, 2.8, 1.5], nodes: [roofNodeTop(2, 1), roofNodeTop(2, 2)], slabKey: `1,1,1,0,${topStorey}` },
  ];
  const pentWallIds: number[] = [];
  for (const pw of pentWalls) {
    const bid = addPiece({
      kind: 'roof-unit',
      material: StructuralMaterialId.Concrete,
      storey: topStorey,
      structural: false,
      dynamicMass: 7.2,
      pos: pw.pos,
      halfExtents: pw.half,
      flags: BodyFlag.Concrete | BodyFlag.Core | BodyFlag.Rebar,
      nodeIds: pw.nodes,
      hasRebar: true,
    });
    pentWallIds.push(bid);
    const sId = slabBody.get(pw.slabKey);
    if (sId !== undefined) {
      roofUnitLinks.push({ bodyId: bid, targets: [sId], material: StructuralMaterialId.Concrete, maxF: 420, maxM: 180 });
    }
  }

  // Penthouse roof cap slab
  const pentRoofId = addPiece({
    kind: 'roof-unit',
    material: StructuralMaterialId.Concrete,
    storey: topStorey,
    structural: false,
    dynamicMass: 12.0,
    pos: [cx, cy, zRoof + 3.14],
    halfExtents: [3.2, 3.2, 0.12],
    flags: BodyFlag.Concrete | BodyFlag.Core | BodyFlag.Rebar,
    nodeIds: [roofNodeTop(1, 1), roofNodeTop(2, 1), roofNodeTop(1, 2), roofNodeTop(2, 2)],
    hasRebar: true,
  });
  roofUnitLinks.push({ bodyId: pentRoofId, targets: pentWallIds, material: StructuralMaterialId.Concrete, maxF: 400, maxM: 180 });

  // Communications mast / spire atop penthouse
  const mastId = addPiece({
    kind: 'roof-unit',
    material: StructuralMaterialId.Steel,
    storey: topStorey,
    structural: false,
    dynamicMass: 1.4,
    pos: [cx, cy, zRoof + 5.27],
    halfExtents: [0.2, 0.2, 2.0],
    flags: BodyFlag.Steel,
    nodeIds: [roofNodeTop(1, 1), roofNodeTop(2, 2)],
    hasRebar: false,
  });
  roofUnitLinks.push({ bodyId: mastId, targets: [pentRoofId], material: StructuralMaterialId.Steel, maxF: 260, maxM: 120 });

  // 4 HVAC Chiller Units on the 4 corner roof bays
  const hvacSpecs: Array<{ pos: Vec3; node: number; slabKey: string }> = [
    { pos: [cx - 6.0, cy - 6.0, zRoof + 0.91], node: roofNodeTop(0, 0), slabKey: `0,0,0,0,${topStorey}` },
    { pos: [cx + 6.0, cy - 6.0, zRoof + 0.91], node: roofNodeTop(3, 0), slabKey: `2,0,1,0,${topStorey}` },
    { pos: [cx - 6.0, cy + 6.0, zRoof + 0.91], node: roofNodeTop(0, 3), slabKey: `0,2,0,1,${topStorey}` },
    { pos: [cx + 6.0, cy + 6.0, zRoof + 0.91], node: roofNodeTop(3, 3), slabKey: `2,2,1,1,${topStorey}` },
  ];
  for (const hv of hvacSpecs) {
    const bid = addPiece({
      kind: 'roof-unit',
      material: StructuralMaterialId.Steel,
      storey: topStorey,
      structural: false,
      dynamicMass: 3.2,
      pos: hv.pos,
      halfExtents: [1.2, 0.85, 0.9],
      flags: BodyFlag.Steel,
      nodeIds: [hv.node],
      hasRebar: false,
    });
    const sId = slabBody.get(hv.slabKey);
    if (sId !== undefined) {
      roofUnitLinks.push({ bodyId: bid, targets: [sId], material: StructuralMaterialId.Steel, maxF: 300, maxM: 140 });
    }
  }

  // 8 Roof Parapet Walls around perimeter (2 per edge)
  const parapetSpecs: Array<{ pos: Vec3; half: Vec3; nodes: number[]; slabKey: string }> = [
    { pos: [cx - 4.5, cy - 9.1, zRoof + 0.51], half: [4.45, 0.12, 0.5], nodes: [roofNodeTop(0, 0), roofNodeTop(1, 0)], slabKey: `0,0,1,0,${topStorey}` },
    { pos: [cx + 4.5, cy - 9.1, zRoof + 0.51], half: [4.45, 0.12, 0.5], nodes: [roofNodeTop(2, 0), roofNodeTop(3, 0)], slabKey: `2,0,0,0,${topStorey}` },
    { pos: [cx - 4.5, cy + 9.1, zRoof + 0.51], half: [4.45, 0.12, 0.5], nodes: [roofNodeTop(0, 3), roofNodeTop(1, 3)], slabKey: `0,2,1,1,${topStorey}` },
    { pos: [cx + 4.5, cy + 9.1, zRoof + 0.51], half: [4.45, 0.12, 0.5], nodes: [roofNodeTop(2, 3), roofNodeTop(3, 3)], slabKey: `2,2,0,1,${topStorey}` },
    { pos: [cx - 9.1, cy - 4.5, zRoof + 0.51], half: [0.12, 4.35, 0.5], nodes: [roofNodeTop(0, 0), roofNodeTop(0, 1)], slabKey: `0,0,0,1,${topStorey}` },
    { pos: [cx - 9.1, cy + 4.5, zRoof + 0.51], half: [0.12, 4.35, 0.5], nodes: [roofNodeTop(0, 2), roofNodeTop(0, 3)], slabKey: `0,2,0,0,${topStorey}` },
    { pos: [cx + 9.1, cy - 4.5, zRoof + 0.51], half: [0.12, 4.35, 0.5], nodes: [roofNodeTop(3, 0), roofNodeTop(3, 1)], slabKey: `2,0,1,1,${topStorey}` },
    { pos: [cx + 9.1, cy + 4.5, zRoof + 0.51], half: [0.12, 4.35, 0.5], nodes: [roofNodeTop(3, 2), roofNodeTop(3, 3)], slabKey: `2,2,1,0,${topStorey}` },
  ];
  for (const pp of parapetSpecs) {
    const bid = addPiece({
      kind: 'roof-unit',
      material: StructuralMaterialId.Concrete,
      storey: topStorey,
      structural: false,
      dynamicMass: 2.1,
      pos: pp.pos,
      halfExtents: pp.half,
      flags: BodyFlag.Concrete | BodyFlag.Facade,
      nodeIds: pp.nodes,
      hasRebar: false,
    });
    const sId = slabBody.get(pp.slabKey);
    if (sId !== undefined) {
      roofUnitLinks.push({ bodyId: bid, targets: [sId], material: StructuralMaterialId.Concrete, maxF: 240, maxM: 100 });
    }
  }

  // -------------------------------------------------------------------------
  // Live GPU Bond Assembly (Strict Priority Order & <= MAX_BODY_BONDS = 12)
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
      stiffnessPos?: number;
      stiffnessAng?: number;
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

    // Exact shared world anchor so initial positional/angular error is identically 0
    const worldAnchor: Vec3 = cfg.worldAnchor ?? [
      (pA[0] + pB[0]) * 0.5,
      (pA[1] + pB[1]) * 0.5,
      (pA[2] + pB[2]) * 0.5,
    ];
    const anchorA = rotateVecByInvQuat(
      [worldAnchor[0] - pA[0], worldAnchor[1] - pA[1], worldAnchor[2] - pA[2]],
      qA,
    );
    const anchorB = rotateVecByInvQuat(
      [worldAnchor[0] - pB[0], worldAnchor[1] - pB[1], worldAnchor[2] - pB[2]],
      qB,
    );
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
      stiffnessPos: cfg.stiffnessPos,
      stiffnessAng: cfg.stiffnessAng,
    });
    pairSet.add(key);
    bodyToBonds[a].push(bondId);
    bodyToBonds[b].push(bondId);
    return bondId;
  }

  const STEEL_BOND = {
    material: StructuralMaterialId.Steel,
    maxForce: 1400,
    maxMoment: 520,
    ductile: true,
    yieldRatio: 0.65,
    maxPlasticAngle: 0.38,
  };
  const CORE_STEEL_BOND = {
    material: StructuralMaterialId.Steel,
    maxForce: 1200,
    maxMoment: 460,
    ductile: true,
    yieldRatio: 0.65,
    maxPlasticAngle: 0.38,
  };
  const CORE_WALL_BOND = {
    material: StructuralMaterialId.Concrete,
    maxForce: 1850,
    maxMoment: 820,
    ductile: false,
  };
  const SLAB_SUPPORT_BOND = {
    material: StructuralMaterialId.Concrete,
    maxForce: 620,
    maxMoment: 240,
    ductile: false,
  };
  const SLAB_SLAB_BOND = {
    material: StructuralMaterialId.Concrete,
    maxForce: 480,
    maxMoment: 190,
    ductile: false,
  };
  const STAIR_BOND = {
    material: StructuralMaterialId.Concrete,
    maxForce: 420,
    maxMoment: 200,
    ductile: false,
  };
  const FACADE_BOND = {
    material: StructuralMaterialId.Concrete,
    maxForce: 260,
    maxMoment: 105,
    ductile: false,
  };
  const PARTITION_BOND = {
    material: StructuralMaterialId.Drywall,
    maxForce: 65,
    maxMoment: 25,
    ductile: false,
  };

  // Priority 1: Primary Steel Frame & Core Skeleton Bonds
  const coreTags = ['SL', 'SR', 'WS', 'WN', 'ES', 'EN', 'NL', 'NR'] as const;
  for (let s = 0; s < storeys; s++) {
    const z1 = (s + 1) * H;

    // Column <-> Column vertical splices
    if (s + 1 < storeys) {
      for (let iy = 0; iy < 4; iy++) {
        for (let ix = 0; ix < 4; ix++) {
          const cA = colBody.get(`${ix},${iy},${s}`);
          const cB = colBody.get(`${ix},${iy},${s + 1}`);
          if (cA !== undefined && cB !== undefined) {
            tryAddBond(cA, cB, {
              ...STEEL_BOND,
              worldAnchor: [cx + GRID_COORDS[ix], cy + GRID_COORDS[iy], z1 - 0.13],
            });
          }
        }
      }
    }

    // Core wall <-> Core wall vertical continuity
    if (s + 1 < storeys) {
      for (const tag of coreTags) {
        const wA = coreBody.get(`${tag},${s}`);
        const wB = coreBody.get(`${tag},${s + 1}`);
        if (wA !== undefined && wB !== undefined) {
          const pA = pieces[wA].pos;
          tryAddBond(wA, wB, {
            ...CORE_WALL_BOND,
            worldAnchor: [pA[0], pA[1], z1 - 0.13],
          });
        }
      }
    }

    // Core wall horizontal continuity (same-face splices, corner L-joints, doorway lintel)
    const coreHorizPairs: Array<[string, string, Vec3]> = [
      ['SL', 'SR', [cx, cy - 3.0, s * H + 1.67]],
      ['WS', 'WN', [cx - 3.0, cy, s * H + 1.67]],
      ['ES', 'EN', [cx + 3.0, cy, s * H + 1.67]],
      ['SL', 'WS', [cx - 3.0, cy - 3.0, s * H + 1.67]],
      ['SR', 'ES', [cx + 3.0, cy - 3.0, s * H + 1.67]],
      ['NL', 'WN', [cx - 3.0, cy + 3.0, s * H + 1.67]],
      ['NR', 'EN', [cx + 3.0, cy + 3.0, s * H + 1.67]],
      ['NL', 'NH', [cx - 1.1, cy + 3.0, s * H + 2.87]],
      ['NR', 'NH', [cx + 1.1, cy + 3.0, s * H + 2.87]],
    ];
    for (const [tA, tB, anchor] of coreHorizPairs) {
      tryAddBond(coreBody.get(`${tA},${s}`), coreBody.get(`${tB},${s}`), {
        ...CORE_WALL_BOND,
        worldAnchor: anchor,
      });
    }

    // X-Girders <-> End Columns / Core Walls (ductile steel moment joints!)
    for (let iy = 0; iy < 4; iy++) {
      for (let ix = 0; ix < 3; ix++) {
        const gId = girderXBody.get(`${ix},${iy},${s}`);
        if (gId === undefined) continue;
        const gZ = pieces[gId].pos[2];

        // Left end (ix, iy)
        const leftCol = colBody.get(`${ix},${iy},${s}`);
        if (leftCol !== undefined) {
          tryAddBond(leftCol, gId, {
            ...STEEL_BOND,
            worldAnchor: [cx + GRID_COORDS[ix] + 0.23, cy + GRID_COORDS[iy], gZ],
          });
        } else if (ix === 2 && (iy === 1 || iy === 2)) {
          const coreTag = iy === 1 ? 'ES' : 'EN';
          tryAddBond(coreBody.get(`${coreTag},${s}`), gId, {
            ...CORE_STEEL_BOND,
            worldAnchor: [cx + 3.19, cy + GRID_COORDS[iy], gZ],
          });
        }

        // Right end (ix + 1, iy)
        const rightCol = colBody.get(`${ix + 1},${iy},${s}`);
        if (rightCol !== undefined) {
          tryAddBond(rightCol, gId, {
            ...STEEL_BOND,
            worldAnchor: [cx + GRID_COORDS[ix + 1] - 0.23, cy + GRID_COORDS[iy], gZ],
          });
        } else if (ix === 0 && (iy === 1 || iy === 2)) {
          const coreTag = iy === 1 ? 'WS' : 'WN';
          tryAddBond(coreBody.get(`${coreTag},${s}`), gId, {
            ...CORE_STEEL_BOND,
            worldAnchor: [cx - 3.19, cy + GRID_COORDS[iy], gZ],
          });
        }
      }
    }

    // Y-Girders <-> End Columns / Core Walls (ductile steel moment joints!)
    for (let ix = 0; ix < 4; ix++) {
      for (let iy = 0; iy < 3; iy++) {
        const gId = girderYBody.get(`${ix},${iy},${s}`);
        if (gId === undefined) continue;
        const gZ = pieces[gId].pos[2];

        // South end (ix, iy)
        const botCol = colBody.get(`${ix},${iy},${s}`);
        if (botCol !== undefined) {
          tryAddBond(botCol, gId, {
            ...STEEL_BOND,
            worldAnchor: [cx + GRID_COORDS[ix], cy + GRID_COORDS[iy] + 0.23, gZ],
          });
        } else if (iy === 2 && (ix === 1 || ix === 2)) {
          const coreTag = ix === 1 ? 'NL' : 'NR';
          tryAddBond(coreBody.get(`${coreTag},${s}`), gId, {
            ...CORE_STEEL_BOND,
            worldAnchor: [cx + GRID_COORDS[ix], cy + 3.19, gZ],
          });
        }

        // North end (ix, iy + 1)
        const topCol = colBody.get(`${ix},${iy + 1},${s}`);
        if (topCol !== undefined) {
          tryAddBond(topCol, gId, {
            ...STEEL_BOND,
            worldAnchor: [cx + GRID_COORDS[ix], cy + GRID_COORDS[iy + 1] - 0.23, gZ],
          });
        } else if (iy === 0 && (ix === 1 || ix === 2)) {
          const coreTag = ix === 1 ? 'SL' : 'SR';
          tryAddBond(coreBody.get(`${coreTag},${s}`), gId, {
            ...CORE_STEEL_BOND,
            worldAnchor: [cx + GRID_COORDS[ix], cy - 3.19, gZ],
          });
        }
      }
    }
  }

  // Priority 2: Floor Slabs <-> Supporting Girders / Core Walls & Slab <-> Slab continuity
  for (let s = 0; s < storeys; s++) {
    const zSlabBot = (s + 1) * H - 0.255;
    const zSlabMid = (s + 1) * H - 0.13;

    // 2a. Slab <-> Supporting girder/core below (each panel rests on its X-edge girder and Y-edge girder!)
    for (let by = 0; by < 3; by++) {
      for (let bx = 0; bx < 3; bx++) {
        for (let qy = 0; qy < 2; qy++) {
          for (let qx = 0; qx < 2; qx++) {
            const sId = slabBody.get(`${bx},${by},${qx},${qy},${s}`);
            if (sId === undefined) continue;
            const pS = pieces[sId].pos;

            // X-girder along horizontal bay edge iy = by + qy
            const gX = girderXBody.get(`${bx},${by + qy},${s}`);
            if (gX !== undefined) {
              tryAddBond(sId, gX, {
                ...SLAB_SUPPORT_BOND,
                worldAnchor: [pS[0], cy + GRID_COORDS[by + qy], zSlabBot],
              });
            } else if (bx === 1) {
              // Core South (by+qy=1) or North (by+qy=2) wall
              const cTag = by + qy === 1 ? (qx === 0 ? 'SL' : 'SR') : qx === 0 ? 'NL' : 'NR';
              tryAddBond(sId, coreBody.get(`${cTag},${s}`), {
                ...SLAB_SUPPORT_BOND,
                worldAnchor: [pS[0], cy + GRID_COORDS[by + qy], zSlabBot],
              });
            }

            // Y-girder along vertical bay edge ix = bx + qx
            const gY = girderYBody.get(`${bx + qx},${by},${s}`);
            if (gY !== undefined) {
              tryAddBond(sId, gY, {
                ...SLAB_SUPPORT_BOND,
                worldAnchor: [cx + GRID_COORDS[bx + qx], pS[1], zSlabBot],
              });
            } else if (by === 1) {
              const cTag = bx + qx === 1 ? (qy === 0 ? 'WS' : 'WN') : qy === 0 ? 'ES' : 'EN';
              tryAddBond(sId, coreBody.get(`${cTag},${s}`), {
                ...SLAB_SUPPORT_BOND,
                worldAnchor: [cx + GRID_COORDS[bx + qx], pS[1], zSlabBot],
              });
            }
          }
        }
      }
    }

    // 2b. Slab <-> Adjacent Slab panels across the 6x6 sub-panel floor grid
    for (let gySub = 0; gySub < 6; gySub++) {
      for (let gxSub = 0; gxSub < 6; gxSub++) {
        const bx = Math.floor(gxSub / 2);
        const qx = gxSub % 2;
        const by = Math.floor(gySub / 2);
        const qy = gySub % 2;
        const a = slabBody.get(`${bx},${by},${qx},${qy},${s}`);
        if (a === undefined) continue;

        // +X neighbor
        if (gxSub + 1 < 6) {
          const b = slabBody.get(`${Math.floor((gxSub + 1) / 2)},${by},${(gxSub + 1) % 2},${qy},${s}`);
          if (b !== undefined) {
            tryAddBond(a, b, {
              ...SLAB_SLAB_BOND,
              worldAnchor: [(pieces[a].pos[0] + pieces[b].pos[0]) * 0.5, pieces[a].pos[1], zSlabMid],
            });
          }
        }
        // +Y neighbor
        if (gySub + 1 < 6) {
          const b = slabBody.get(`${bx},${Math.floor((gySub + 1) / 2)},${qx},${(gySub + 1) % 2},${s}`);
          if (b !== undefined) {
            tryAddBond(a, b, {
              ...SLAB_SLAB_BOND,
              worldAnchor: [pieces[a].pos[0], (pieces[a].pos[1] + pieces[b].pos[1]) * 0.5, zSlabMid],
            });
          }
        }
      }
    }
  }

  // Priority 3: Core Stairs, Facade Cladding & Roof Units
  for (let s = 0; s < storeys; s++) {
    const st = stairBodies[s];
    tryAddBond(st.landing, coreBody.get(`WS,${s}`), STAIR_BOND);
    tryAddBond(st.landing, coreBody.get(`SL,${s}`), STAIR_BOND);
    tryAddBond(st.flight1, st.landing, STAIR_BOND);
    tryAddBond(st.flight1, coreBody.get(`SR,${s}`), STAIR_BOND);
    tryAddBond(st.flight2, st.landing, STAIR_BOND);
    tryAddBond(st.flight2, coreBody.get(`ES,${s}`), STAIR_BOND);

    // Facade South/North spandrels -> girders & columns
    for (let side = 0; side < 2; side++) {
      const iy = side === 0 ? 0 : 3;
      for (let bx = 0; bx < 3; bx++) {
        const upId = facadeUpperX.get(`${bx},${side},${s}`);
        const lowId = facadeLowerX.get(`${bx},${side},${s}`);
        const gCur = girderXBody.get(`${bx},${iy},${s}`);
        const gPrev = s > 0 ? girderXBody.get(`${bx},${iy},${s - 1}`) : undefined;
        tryAddBond(upId, gCur, FACADE_BOND);
        if (gPrev !== undefined) {
          tryAddBond(lowId, gPrev, FACADE_BOND);
        } else {
          tryAddBond(lowId, colBody.get(`${bx},${iy},${s}`), FACADE_BOND);
          tryAddBond(lowId, colBody.get(`${bx + 1},${iy},${s}`), FACADE_BOND);
        }
      }
    }

    // Facade West/East spandrels -> girders & columns
    for (let side = 0; side < 2; side++) {
      const ix = side === 0 ? 0 : 3;
      for (let by = 0; by < 3; by++) {
        const upId = facadeUpperY.get(`${by},${side},${s}`);
        const lowId = facadeLowerY.get(`${by},${side},${s}`);
        const gCur = girderYBody.get(`${ix},${by},${s}`);
        const gPrev = s > 0 ? girderYBody.get(`${ix},${by},${s - 1}`) : undefined;
        tryAddBond(upId, gCur, FACADE_BOND);
        if (gPrev !== undefined) {
          tryAddBond(lowId, gPrev, FACADE_BOND);
        } else {
          tryAddBond(lowId, colBody.get(`${ix},${by},${s}`), FACADE_BOND);
          tryAddBond(lowId, colBody.get(`${ix},${by + 1},${s}`), FACADE_BOND);
        }
      }
    }

    // Corner mullions -> corner steel columns
    for (const cxi of [0, 3]) {
      for (const cyi of [0, 3]) {
        tryAddBond(cornerMullion.get(`${cxi},${cyi},${s}`), colBody.get(`${cxi},${cyi},${s}`), FACADE_BOND);
      }
    }
  }

  // Roof unit bonds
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

  // Priority 4: Lightweight Interior Drywall Partitions -> Ceiling / Floor Slabs (lowest priority)
  for (const pm of partitionMeta) {
    for (const sId of pm.supportSlabs) {
      tryAddBond(pm.bodyId, sId, PARTITION_BOND);
    }
  }

  // Populate each StructuralElement.bondIds from its backing physical body's bonds
  for (const el of elements) {
    if (el.bodyId >= 0) {
      el.bondIds = [...bodyToBonds[el.bodyId]];
    }
  }

  return {
    storeys,
    storeyHeight: H,
    footprint: [18, 18],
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

/**
 * The plan columns of a building's nodes, for the damage front: node `n` stands over plan point
 * `n % planCount` when the nodes come a level at a time in the same plan order (every builder lays
 * them out so). `planNear[k]` lists the plan points within a bay of `k`, the bay being the widest
 * gap from a plan point to its nearest neighbour. Null when the nodes aren't stacked so.
 */
function buildPlanColumns(data: HeroBuildingData): { planCount: number; planNear: number[][] | null } {
  const { nodes, storeys } = data;
  const npf = data.nodesPerFloor ?? 16;
  if (npf <= 0 || nodes.length !== (storeys + 1) * npf) return { planCount: npf, planNear: null };
  for (let i = npf; i < nodes.length; i++) {
    const a = nodes[i].pos;
    // (a height-map building parks the nodes above a lower tier at its centre, on the ground: no column there)
    if (a[2] < 0.01) continue;
    const b = nodes[i % npf].pos;
    if (Math.abs(a[0] - b[0]) > 0.05 || Math.abs(a[1] - b[1]) > 0.05) return { planCount: npf, planNear: null };
  }
  let bay = 0;
  for (let k = 0; k < npf; k++) {
    let nearest = Infinity;
    for (let j = 0; j < npf; j++) {
      if (j === k) continue;
      const d = Math.hypot(nodes[j].pos[0] - nodes[k].pos[0], nodes[j].pos[1] - nodes[k].pos[1]);
      if (d > 0.05 && d < nearest) nearest = d;
    }
    if (Number.isFinite(nearest)) bay = Math.max(bay, nearest);
  }
  const reach = bay * 1.05 + 0.05;
  const planNear: number[][] = [];
  for (let k = 0; k < npf; k++) {
    const near: number[] = [];
    for (let j = 0; j < npf; j++) {
      if (Math.hypot(nodes[j].pos[0] - nodes[k].pos[0], nodes[j].pos[1] - nodes[k].pos[1]) <= reach) near.push(j);
    }
    planNear.push(near);
  }
  return { planCount: npf, planNear };
}

// ---------------------------------------------------------------------------
// HeroBuildingSim: Pure-CPU 6-DOF Structural Damage & Collapse Controller
// ---------------------------------------------------------------------------
export class HeroBuildingSim {
  readonly data: HeroBuildingData;
  readonly solver: StructuralStressSolver;
  readonly standing: Uint8Array;
  readonly fractured: Uint8Array;
  readonly bondBroken: Uint8Array;
  readonly elementStress: Float32Array;
  readonly initialStress: StressSolveResult;

  // Map from physical bodyId -> virtual StructuralElement indices it backs (core couplings, slab diaphragms)
  private readonly bodyToVirtualElements: Map<number, number[]>;
  // Map from virtual StructuralElement id -> physical bodyIds backing it (for cleanup when element fails)
  private readonly virtualElementToBodies: Map<number, number[]>;
  private blastCounter = 0;
  /** Each node's dead load as built (tonnes); a removed piece takes its share off its nodes. */
  private readonly builtNodeMass: Float64Array;
  /**
   * The damage front, in plan. Nodes stand in columns: node `n` sits over plan point `n % planCount`.
   * A member may only fail in a stress wave if one of its ends is within a bay (in plan) of a column
   * line that has already lost something. Failure walks out from the damage a bay a wave, the way a
   * frame unzips; it doesn't jump across the building. (A linear solve of a frame that has just
   * become a near-mechanism reports huge stresses far from the damage: 30 to 100 times on the far
   * side of a 7-storey L whose wing end was blasted. Without this rule those take the whole L down.)
   * Null when the nodes are not stacked in columns; then every member may fail.
   */
  private readonly planCount: number;
  private readonly planNear: number[][] | null;
  private readonly frontNear: Uint8Array;
  /** Waves left in the current cascade (`continueCascade`); 0 once a wave finds nothing to fail. */
  private cascadeWavesLeft = 0;

  constructor(data: HeroBuildingData) {
    this.data = data;
    this.builtNodeMass = Float64Array.from(data.nodes, (n) => n.mass);
    const front = buildPlanColumns(data);
    this.planCount = front.planCount;
    this.planNear = front.planNear;
    this.frontNear = new Uint8Array(Math.max(1, this.planCount));
    this.solver = new StructuralStressSolver(data.nodes, data.elements);
    this.standing = new Uint8Array(data.bodies.length);
    this.standing.fill(1);
    this.fractured = new Uint8Array(data.bodies.length);
    this.bondBroken = new Uint8Array(data.bonds.length);
    this.elementStress = new Float32Array(data.elements.length);

    this.bodyToVirtualElements = new Map();
    this.virtualElementToBodies = new Map();
    this.indexVirtualElements();

    this.initialStress = this.solver.solve();
    this.recordStresses(this.initialStress);
  }

  private indexVirtualElements(): void {
    const { elements, nodes, pieces } = this.data;
    for (const el of elements) {
      if (el.bodyId >= 0) continue;
      // Find physical pieces on the same storey attached to either endpoint node of this virtual element
      const backing: number[] = [];
      const nA = nodes[el.nodeA];
      const nB = nodes[el.nodeB];
      const candidateSet = new Set<number>([...nA.bodies, ...nB.bodies]);
      for (const bid of candidateSet) {
        const p = pieces[bid];
        if (p.storey !== el.storey) continue;
        if (el.kind === 'core-wall' && p.kind === 'core-wall') {
          backing.push(bid);
        } else if (el.kind === 'slab' && p.kind === 'slab') {
          backing.push(bid);
        }
      }
      this.virtualElementToBodies.set(el.id, backing);
      for (const bid of backing) {
        let list = this.bodyToVirtualElements.get(bid);
        if (!list) {
          list = [];
          this.bodyToVirtualElements.set(bid, list);
        }
        list.push(el.id);
      }
    }
  }

  private recordStresses(res: StressSolveResult): void {
    this.elementStress.fill(0);
    for (const s of res.stresses) {
      if (s && s.elementId >= 0 && s.elementId < this.elementStress.length) {
        this.elementStress[s.elementId] = s.utilization;
      }
    }
  }

  get standingCount(): number {
    let count = 0;
    for (let i = 0; i < this.standing.length; i++) {
      if (this.standing[i] === 1) count++;
    }
    return count;
  }

  get dynamicCount(): number {
    return this.standing.length - this.standingCount;
  }

  get maxInitialUtil(): number {
    let maxU = 0;
    for (const s of this.initialStress.stresses) {
      if (s && s.utilization > maxU) maxU = s.utilization;
    }
    return maxU;
  }

  get standingStable(): boolean {
    return (
      this.initialStress.failedElements.length === 0 &&
      this.initialStress.detachedIslands.length === 0 &&
      this.auditStandingSupport().floatingStandingPieces === 0
    );
  }

  reset(): void {
    this.standing.fill(1);
    for (let i = 0; i < this.data.nodes.length; i++) this.data.nodes[i].mass = this.builtNodeMass[i];
    this.frontNear.fill(0);
    this.cascadeWavesLeft = 0;
    this.fractured.fill(0);
    this.bondBroken.fill(0);
    this.solver.restoreAll();
    this.blastCounter = 0;
    const res = this.solver.solve();
    this.recordStresses(res);
  }

  /**
   * A standing piece leaves the frame (blasted, failed, released or fractured): it stops standing
   * and its weight comes off the nodes it hung on, so later solves don't keep loading them with it.
   * The builders spread a piece's mass evenly over its nodes; this takes the same share back.
   */
  private unstand(i: number): void {
    if (this.standing[i] !== 1) return;
    this.standing[i] = 0;
    const p = this.data.pieces[i];
    if (p.nodeIds.length === 0 || (globalThis as any).process?.env?.NODL) return;
    const share = p.dynamicMass / p.nodeIds.length;
    for (const nid of p.nodeIds) {
      const n = this.data.nodes[nid];
      n.mass = Math.max(0, n.mass - share);
    }
  }

  /** The column lines through these nodes have lost something: members within a bay of them may now fail. */
  private markFrontNodes(nodeIds: Iterable<number>): void {
    if (!this.planNear) return;
    for (const nid of nodeIds) {
      const near = this.planNear[nid % this.planCount];
      if (!near) continue;
      for (const k of near) this.frontNear[k] = 1;
    }
  }

  private markFrontPieces(pieceIds: Iterable<number>): void {
    for (const i of pieceIds) this.markFrontNodes(this.data.pieces[i].nodeIds);
  }

  private nearFront(el: StructuralElement): boolean {
    if (!this.planNear) return true;
    return this.frontNear[el.nodeA % this.planCount] === 1 || this.frontNear[el.nodeB % this.planCount] === 1;
  }

  /**
   * How a section that has just lost its support starts to move. It starts from rest: the elastic
   * sag of a frame that has just become a mechanism is not a velocity (taken as one, over 0.12 s, it
   * gave islands up to 1.5 rad/s, and a roof unit 9 m from the centre went up at 12.7 m/s). It drops
   * slowly, drifts out from the building, and tilts toward its open side so slowly that no point of
   * it moves faster than `TILT_EDGE_SPEED` relative to its centre, so nothing in it goes up.
   */
  private seedIslandMotion(island: readonly number[], crushBias: boolean | undefined): CantileverMotion {
    const { nodes, center } = this.data;
    let m = 0;
    let cx = 0;
    let cy = 0;
    let cz = 0;
    for (const nid of island) {
      const n = nodes[nid];
      const w = n.mass > 0 ? n.mass : 1;
      m += w;
      cx += n.pos[0] * w;
      cy += n.pos[1] * w;
      cz += n.pos[2] * w;
    }
    if (m > 0) {
      cx /= m;
      cy /= m;
      cz /= m;
    }
    let rMax = 1;
    for (const nid of island) {
      const n = nodes[nid];
      rMax = Math.max(rMax, Math.hypot(n.pos[0] - cx, n.pos[1] - cy, n.pos[2] - cz));
    }
    const ox = cx - center[0];
    const oy = cy - center[1];
    const oLen = Math.hypot(ox, oy);
    const tx = oLen > 1 ? ox / oLen : 0;
    const ty = oLen > 1 ? oy / oLen : 0;
    const DROP = crushBias ? 1.4 : 0.6;
    const TILT_EDGE_SPEED = 0.4;
    const w = oLen > 1.5 ? Math.min(0.08, TILT_EDGE_SPEED / rMax) : 0;
    return { vel: [tx * 0.3, ty * 0.3, -DROP], angVel: [-ty * w, tx * w, 0], com: [cx, cy, cz] };
  }

  /**
   * Patches for what a cascade released: failed members and the pieces of detached sections, each
   * section moving as one rigid body (v = v_com + w x r) so its live welds start unstrained.
   */
  private cascadePatches(
    cascade: { failedPieces: Set<number>; detachedPieces: Set<number>; detachedNodeMotion: Map<number, CantileverMotion> },
    exclude: ReadonlySet<number>,
    rng: () => number,
    style: 'snap' | 'crush',
  ): { failed: DynamicBodyPatch[]; detached: DynamicBodyPatch[]; wake: WakeVolume } {
    const { pieces, center } = this.data;
    const failed: DynamicBodyPatch[] = [];
    const detached: DynamicBodyPatch[] = [];
    let minX = Infinity;
    let minY = Infinity;
    let minZ = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    let maxZ = -Infinity;
    const expandWake = (p: HeroPieceMeta): void => {
      minX = Math.min(minX, p.pos[0] - p.halfExtents[0] - 2.0);
      minY = Math.min(minY, p.pos[1] - p.halfExtents[1] - 2.0);
      minZ = Math.min(minZ, Math.max(0, p.pos[2] - p.halfExtents[2] - 2.0));
      maxX = Math.max(maxX, p.pos[0] + p.halfExtents[0] + 2.0);
      maxY = Math.max(maxY, p.pos[1] + p.halfExtents[1] + 2.0);
      maxZ = Math.max(maxZ, p.pos[2] + p.halfExtents[2] + 2.0);
    };

    for (const pid of cascade.failedPieces) {
      if (exclude.has(pid)) continue;
      const p = pieces[pid];
      const outDx = p.pos[0] - center[0];
      const outDy = p.pos[1] - center[1];
      const outLen = Math.hypot(outDx, outDy) || 1;
      let vel: Vec3;
      let angVel: Vec3;
      if (style === 'crush') {
        // crushed members buckle outward and down
        const outSpeed = 1.8 + rng() * 1.8;
        vel = [(outDx / outLen) * outSpeed, (outDy / outLen) * outSpeed, -2.4 - rng() * 1.4];
        angVel = [(rng() - 0.5) * 1.5, (rng() - 0.5) * 1.5, (rng() - 0.5) * 0.9];
      } else {
        vel = [(outDx / outLen) * 0.6, (outDy / outLen) * 0.6, -1.0];
        angVel = [(rng() - 0.5) * 0.7, (rng() - 0.5) * 0.7, (rng() - 0.5) * 0.5];
      }
      failed.push({ index: pid, mass: p.dynamicMass, halfExtents: p.halfExtents, shapeId: p.shapeId, vel, angVel, flags: p.flags & ~(BodyFlag.Static | BodyFlag.Sleeping) });
      expandWake(p);
    }

    const baseVz = style === 'crush' ? -1.6 : -0.8;
    for (const pid of cascade.detachedPieces) {
      if (exclude.has(pid) || cascade.failedPieces.has(pid)) continue;
      const p = pieces[pid];
      let vx = 0;
      let vy = 0;
      let vz = 0;
      let wx = 0;
      let wy = 0;
      let wz = 0;
      let matched = 0;
      for (const nid of p.nodeIds) {
        const m = cascade.detachedNodeMotion.get(nid);
        if (!m) continue;
        const rx = p.pos[0] - m.com[0];
        const ry = p.pos[1] - m.com[1];
        const rz = p.pos[2] - m.com[2];
        vx += m.vel[0] + (m.angVel[1] * rz - m.angVel[2] * ry);
        vy += m.vel[1] + (m.angVel[2] * rx - m.angVel[0] * rz);
        vz += m.vel[2] + (m.angVel[0] * ry - m.angVel[1] * rx);
        wx += m.angVel[0];
        wy += m.angVel[1];
        wz += m.angVel[2];
        matched++;
      }
      if (matched > 0) {
        const invM = 1 / matched;
        vx *= invM;
        vy *= invM;
        vz *= invM;
        wx *= invM;
        wy *= invM;
        wz *= invM;
      } else {
        vz = baseVz;
      }
      // a support failure never throws anything upward
      vz = Math.min(vz, 0);
      detached.push({ index: pid, mass: p.dynamicMass, halfExtents: p.halfExtents, shapeId: p.shapeId, vel: [vx, vy, vz], angVel: [wx, wy, wz], flags: p.flags & ~(BodyFlag.Static | BodyFlag.Sleeping) });
      expandWake(p);
    }
    if (!Number.isFinite(minX)) {
      minX = center[0] - 10;
      minY = center[1] - 10;
      minZ = 0;
      maxX = center[0] + 10;
      maxY = center[1] + 10;
      maxZ = 20;
    }
    return { failed, detached, wake: { minX, minY, minZ, maxX, maxY, maxZ } };
  }

  /** Failed members and detached sections stand for the beat, the members going a little first. */
  private holdForBeat(failed: DynamicBodyPatch[], detached: DynamicBodyPatch[], wake: WakeVolume, rng: () => number): HeldRelease[] {
    const beat = BEAT_SECONDS + rng() * BEAT_JITTER;
    const held: HeldRelease[] = [];
    if (failed.length > 0) held.push({ delay: Math.max(0.3, beat - BEAT_MEMBER_LEAD), patches: failed, wakeVolume: wake });
    if (detached.length > 0) held.push({ delay: beat, patches: detached, wakeVolume: wake });
    if (held.length > 0) this.cascadeWavesLeft = CASCADE_MAX_WAVES;
    return held;
  }

  /**
   * One more stress wave of the failure that started at the last hit, run by the world every
   * `CASCADE_WAVE_SECONDS` once the beat is over, so a tear walks on (a cantilever left at a torn
   * edge snaps a moment later) instead of stopping after the two waves run at the hit. What it
   * releases goes at once. Null once a wave finds nothing more to fail near the damage.
   */
  continueCascade(): HeroDamageResult | null {
    if (this.cascadeWavesLeft <= 0) return null;
    this.cascadeWavesLeft--;
    this.blastCounter++;
    const rng = createRng(7717 + this.blastCounter * 7919);
    const brokenBondIds: number[] = [];
    const none = new Set<number>();
    const cascade = this.resolveProgressiveFailure({ brokenBondIds, excludedPieces: none, rng, maxWaves: 1, growFront: false, failAt: 2 });
    if (cascade.failedPieces.size === 0 && cascade.detachedPieces.size === 0) {
      this.cascadeWavesLeft = 0;
      return null;
    }
    const { failed, detached, wake } = this.cascadePatches(cascade, none, rng, 'snap');
    return {
      dynamicPatches: [...failed, ...detached],
      brokenBondIds,
      removedCount: 0,
      failedElementsCount: cascade.failedElementsCount,
      yieldingElementsCount: cascade.yieldingElementsCount,
      detachedCount: failed.length + detached.length,
      stressSolveMs: cascade.totalSolveMs,
      wakeVolume: wake,
    };
  }

  /** True while a cascade still has waves to run (`continueCascade`). */
  get cascading(): boolean {
    return this.cascadeWavesLeft > 0;
  }

  private breakBond(bondId: number, brokenList: number[]): void {
    if (bondId < 0 || bondId >= this.bondBroken.length) return;
    if (this.bondBroken[bondId] === 0) {
      this.bondBroken[bondId] = 1;
      brokenList.push(bondId);
    }
  }

  private computeGroundedNodes(): Uint8Array {
    const { nodes, elements } = this.data;
    const nCount = nodes.length;
    const adj: number[][] = Array.from({ length: nCount }, () => []);
    for (const el of elements) {
      if (!el.alive) continue;
      adj[el.nodeA].push(el.nodeB);
      adj[el.nodeB].push(el.nodeA);
    }

    const grounded = new Uint8Array(nCount);
    const queue: number[] = [];
    for (let i = 0; i < nCount; i++) {
      if (nodes[i].fixed) {
        grounded[i] = 1;
        queue.push(i);
      }
    }

    let head = 0;
    while (head < queue.length) {
      const u = queue[head++];
      for (const v of adj[u]) {
        if (grounded[v] === 0) {
          grounded[v] = 1;
          queue.push(v);
        }
      }
    }
    return grounded;
  }

  private computeGroundedBodies(): Uint8Array {
    const { pieces, bodyToBonds, bonds } = this.data;
    const grounded = new Uint8Array(pieces.length);
    const queue: number[] = [];
    for (const piece of pieces) {
      if (this.standing[piece.bodyId] === 1 && piece.pos[2] - piece.halfExtents[2] <= 0.08) {
        grounded[piece.bodyId] = 1;
        queue.push(piece.bodyId);
      }
    }
    for (let head = 0; head < queue.length; head++) {
      const body = queue[head];
      for (const bondId of bodyToBonds[body]) {
        if (this.bondBroken[bondId]) continue;
        const bond = bonds[bondId];
        const other = bond.bodyA === body ? bond.bodyB : bond.bodyA;
        if (this.standing[other] === 1 && !grounded[other]) {
          grounded[other] = 1;
          queue.push(other);
        }
      }
    }
    return grounded;
  }

  /**
   * Audit both the stress model and the actual surviving body joints.
   * A grounded stress node can remain after its panel lost every physical connection.
   */
  auditStandingSupport(): StandingSupportAudit {
    const grounded = this.computeGroundedNodes();
    const groundedBodies = this.computeGroundedBodies();
    const { pieces, elements } = this.data;
    let standingCount = 0;
    let floatingStandingPieces = 0;

    for (let i = 0; i < pieces.length; i++) {
      if (this.standing[i] !== 1) continue;
      standingCount++;
      const p = pieces[i];
      let supported = groundedBodies[i] === 1 && p.nodeIds.length > 0;
      if (supported && p.elementId >= 0) {
        const el = elements[p.elementId];
        if (!el.alive || grounded[el.nodeA] === 0 || grounded[el.nodeB] === 0) {
          supported = false;
        }
      }
      if (supported) {
        for (const nid of p.nodeIds) {
          if (grounded[nid] === 0) {
            supported = false;
            break;
          }
        }
      }
      if (!supported) {
        floatingStandingPieces++;
      }
    }

    return { standingCount, floatingStandingPieces };
  }

  /**
   * Applies a localized explosive blast to the standing Hero Building, running
   * progressive 6-DOF structural stress waves so overloaded cantilevers snap
   * and detached islands release with their internal GPU bonds KEPT LIVE.
   */
  applyBlast(center: Vec3, radius: number, strength = 22, directlyHit?: ReadonlySet<number>): HeroDamageResult {
    this.blastCounter++;
    const rng = createRng(1337 + this.blastCounter * 7919);
    const { pieces, bodyToBonds } = this.data;

    const brokenBondIds: number[] = [];
    const blastedPieces = new Set<number>();
    const toRemoveElements = new Set<number>();

    const [bx, by, bz] = center;
    const r2 = radius * radius;

    // -----------------------------------------------------------------------
    // 1. Direct blast sphere destruction
    // -----------------------------------------------------------------------
    for (let i = 0; i < pieces.length; i++) {
      if (this.standing[i] !== 1) continue;
      const p = pieces[i];
      const dx = p.pos[0] - bx;
      const dy = p.pos[1] - by;
      const dz = p.pos[2] - bz;
      if (dx * dx + dy * dy + dz * dz <= r2 || directlyHit?.has(i)) {
        this.unstand(i);
        blastedPieces.add(i);

        // Break all bonds touching directly blasted pieces
        for (const bondId of bodyToBonds[i]) {
          this.breakBond(bondId, brokenBondIds);
        }

        // Queue associated structural elements (physical + virtual) for removal
        if (p.elementId >= 0) {
          toRemoveElements.add(p.elementId);
        }
        const virtList = this.bodyToVirtualElements.get(i);
        if (virtList) {
          for (const vId of virtList) {
            toRemoveElements.add(vId);
          }
        }
      }
    }

    if (toRemoveElements.size > 0) {
      this.solver.removeElements(toRemoveElements);
    }

    // -----------------------------------------------------------------------
    // 2-4. The cascade: two stress waves now, islands, the standing cleanup and the boundary bonds
    //      (shared with severPiece; later waves run from continueCascade after the beat)
    // -----------------------------------------------------------------------
    this.markFrontPieces(blastedPieces);
    const cascade = this.resolveProgressiveFailure({ brokenBondIds, excludedPieces: blastedPieces, rng });
    const totalSolveMs = cascade.totalSolveMs;
    const failedElementsCount = cascade.failedElementsCount;
    const yieldingElementsCount = cascade.yieldingElementsCount;

    // -----------------------------------------------------------------------
    // 5. Build DynamicBodyPatch[] and WakeVolume for all released pieces
    // -----------------------------------------------------------------------
    const dynamicPatches: DynamicBodyPatch[] = [];
    let minX = bx - radius;
    let minY = by - radius;
    let minZ = Math.max(0, bz - radius);
    let maxX = bx + radius;
    let maxY = by + radius;
    let maxZ = bz + radius;

    const expandWake = (p: HeroPieceMeta): void => {
      minX = Math.min(minX, p.pos[0] - p.halfExtents[0] - 2.0);
      minY = Math.min(minY, p.pos[1] - p.halfExtents[1] - 2.0);
      minZ = Math.min(minZ, Math.max(0, p.pos[2] - p.halfExtents[2] - 2.0));
      maxX = Math.max(maxX, p.pos[0] + p.halfExtents[0] + 2.0);
      maxY = Math.max(maxY, p.pos[1] + p.halfExtents[1] + 2.0);
      maxZ = Math.max(maxZ, p.pos[2] + p.halfExtents[2] + 2.0);
    };

    // 5a. Directly blasted pieces (realistic demolition outward kick, capped upward vz so debris piles cleanly)
    for (const pid of blastedPieces) {
      const p = pieces[pid];
      const dx = p.pos[0] - bx;
      const dy = p.pos[1] - by;
      const dz = p.pos[2] - bz;
      const dist = Math.hypot(dx, dy, dz);
      const falloff = Math.max(0.15, 1.0 - dist / (radius * 1.15));
      const kindScale = p.kind === 'partition' ? 1.15 : p.kind === 'facade' ? 0.95 : 0.78;
      const speed = Math.min(15.5, strength * 0.54 * falloff * kindScale);
      const invD = dist > 0.2 ? 1 / dist : 0;
      const nx = invD > 0 ? dx * invD : (rng() - 0.5) * 2;
      const ny = invD > 0 ? dy * invD : (rng() - 0.5) * 2;
      const nz = invD > 0 ? dz * invD : 0.25;

      // Cap upward ejection so heavy beams & slabs don't launch 50+ m into the sky
      const vz = Math.max(-7.5, Math.min(4.2, nz * speed * 0.42 + 0.75 * falloff));
      const vel: Vec3 = [nx * speed, ny * speed, vz];
      const angVel: Vec3 = [
        (rng() - 0.5) * 2.2 * falloff,
        (rng() - 0.5) * 2.2 * falloff,
        (rng() - 0.5) * 2.2 * falloff,
      ];

      dynamicPatches.push({
        index: pid,
        mass: p.dynamicMass,
        halfExtents: p.halfExtents,
        shapeId: p.shapeId,
        vel,
        angVel,
        flags: p.flags & ~(BodyFlag.Static | BodyFlag.Sleeping),
      });
      expandWake(p);
    }

    // 5b/5c. Failed members and detached sections stand for the beat, then go
    const released = this.cascadePatches(cascade, blastedPieces, rng, 'snap');
    const held = this.holdForBeat(released.failed, released.detached, released.wake, rng);

    const removedCount = blastedPieces.size;
    const detachedCount = released.failed.length + released.detached.length;

    return {
      dynamicPatches,
      brokenBondIds,
      removedCount,
      failedElementsCount,
      yieldingElementsCount,
      detachedCount,
      stressSolveMs: totalSolveMs,
      wakeVolume: { minX, minY, minZ, maxX, maxY, maxZ },
      held,
    };
  }

  /**
   * Returns a Uint8Array of length `storeys` where entry `s` is 1 if storey `s`
   * still has at least one standing structural piece (0 otherwise).
   */
  getStandingByStorey(): Uint8Array {
    const res = new Uint8Array(this.data.storeys);
    const { pieces } = this.data;
    for (let i = 0; i < pieces.length; i++) {
      if (this.standing[i] !== 1) continue;
      const p = pieces[i];
      if (p.structural && p.storey >= 0 && p.storey < res.length) {
        res[p.storey] = 1;
      }
    }
    return res;
  }

  /**
   * Returns the set of storeys whose alive structural elements exceed `threshold` utilization.
   */
  getStressedStoreys(threshold = 0.55): Set<number> {
    const out = new Set<number>();
    const { elements } = this.data;
    for (let i = 0; i < elements.length; i++) {
      const el = elements[i];
      if (!el.alive) continue;
      if (this.elementStress[el.id] >= threshold) {
        out.add(el.storey);
      }
    }
    return out;
  }

  /**
   * Marks a Level-0 piece as fractured/replaced by Voronoi sub-chunks.
   * Always clears `standing[bodyId]` and breaks all GPU bonds attached to the parked piece
   * so parked bodies never yank neighbors. If `fullyRemoved` is true (all sub-chunks detached),
   * also removes its structural/virtual elements from the 6-DOF stress solver; otherwise keeps
   * structural support intact while clinging Voronoi chunks & rebar remain on the facade/wall.
   */
  markPieceFractured(bodyId: number, fullyRemoved = false): number[] {
    const { pieces, bodyToBonds } = this.data;
    if (bodyId < 0 || bodyId >= pieces.length) return [];

    this.fractured[bodyId] = 1;
    this.unstand(bodyId);

    const brokenBondIds: number[] = [];
    for (const bondId of bodyToBonds[bodyId]) {
      this.breakBond(bondId, brokenBondIds);
    }

    if (fullyRemoved) {
      const p = pieces[bodyId];
      const toRemove: number[] = [];
      if (p.elementId >= 0) {
        toRemove.push(p.elementId);
      }
      const virtList = this.bodyToVirtualElements.get(bodyId);
      if (virtList) {
        for (const vId of virtList) toRemove.push(vId);
      }
      if (toRemove.length > 0) {
        this.solver.removeElements(toRemove);
      }
    }

    return brokenBondIds;
  }

  /**
   * Shared helper: runs 6-DOF progressive stress waves, zero-floating standing cleanup,
   * boundary bond separation (keeping detached internal GPU bonds LIVE), and builds
   * DynamicBodyPatch[] for failed + detached pieces.
   */
  private resolveProgressiveFailure(opts: {
    brokenBondIds: number[];
    excludedPieces: Set<number>;
    rng: () => number;
    extraNodalLoads?: Map<number, Vec3>;
    initialSolveResult?: StressSolveResult;
    crushBias?: boolean;
    affectedStoreys?: Set<number>;
    minFailStorey?: number;
    /** Stress waves to run now (2 at a hit; `continueCascade` runs 1 at a time). */
    maxWaves?: number;
    /** Fail only members near the damage front (the default); the impact crush loads its own nodes and fails anywhere. */
    local?: boolean;
    /**
     * What fails or comes away here widens the damage front (the default, for the waves run at a hit).
     * The later waves (`continueCascade`) don't widen it: they finish what the hit started within a
     * bay of it, a torn edge's cantilever, and stop. Widening it every wave let a tear walk a bay a
     * wave right through the 9-storey body of #35 from its blasted wing, over 18 waves.
     */
    growFront?: boolean;
    /**
     * Utilisation at which a member fails (1 at a hit). The later waves fail a member only past 2:
     * after the beat the load has redistributed through a frame that has plastic reserve, and a
     * linear static progressive-collapse check (the GSA guidelines) accepts members up to about
     * twice their elastic capacity. At 1, a 2.3x member on #35's 9-storey body, a bay from its
     * blasted wing, set off a walk through the body's top two storeys; the torn-edge cantilever
     * this exists to catch runs at 15 to 27.
     */
    failAt?: number;
  }): {
    failedPieces: Set<number>;
    detachedPieces: Set<number>;
    detachedNodeMotion: Map<number, CantileverMotion>;
    failedElementsCount: number;
    yieldingElementsCount: number;
    totalSolveMs: number;
  } {
    const { pieces, elements, bonds, bodyToBonds } = this.data;
    const {
      brokenBondIds,
      excludedPieces,
      extraNodalLoads,
      crushBias,
      affectedStoreys,
      minFailStorey = 0,
      maxWaves = 2,
      local = true,
      growFront = true,
      failAt = 1,
    } = opts;
    const eligible = (el: StructuralElement, u: number): boolean =>
      el.alive && u >= failAt && el.storey >= minFailStorey && (!local || this.nearFront(el));

    const failedPieces = new Set<number>();
    const detachedPieces = new Set<number>();
    const prevDisp = new Float64Array(this.solver.lastDisp);
    const detachedNodeMotion = new Map<number, CantileverMotion>();

    const releaseDetachedIslands = (islands: number[][], dispSnapshot: Float64Array): void => {
      if (islands.length === 0) return;
      const allIslandNodes = new Set<number>();
      for (const island of islands) {
        for (const nid of island) allIslandNodes.add(nid);

        const motion = this.seedIslandMotion(island, crushBias);
        for (const nid of island) {
          detachedNodeMotion.set(nid, motion);
        }
      }

      if (growFront) this.markFrontNodes(allIslandNodes);
      const islandElementsToKill: number[] = [];
      for (const el of elements) {
        if (el.alive && (allIslandNodes.has(el.nodeA) || allIslandNodes.has(el.nodeB))) {
          islandElementsToKill.push(el.id);
        }
      }
      if (islandElementsToKill.length > 0) {
        this.solver.removeElements(islandElementsToKill);
      }

      for (let i = 0; i < pieces.length; i++) {
        if (this.standing[i] !== 1) continue;
        const p = pieces[i];
        let touchesIsland = false;
        for (const nid of p.nodeIds) {
          if (allIslandNodes.has(nid)) {
            touchesIsland = true;
            break;
          }
        }
        if (touchesIsland) {
          this.unstand(i);
          detachedPieces.add(i);
        }
      }
    };

    releaseDetachedIslands(this.solver.findDetachedIslands(), prevDisp);

    let totalSolveMs = 0;
    let failedElementsCount = 0;
    let yieldingElementsCount = 0;

    for (let wave = 0; wave < maxWaves; wave++) {
      let res: StressSolveResult;
      if (wave === 0 && opts.initialSolveResult) {
        res = opts.initialSolveResult;
      } else {
        // Wave 0 uses extraNodalLoads if not pre-solved; Wave 1 solves under pure dead load so
        // orphaned counter-shear forces never remain on lower storeys after the slammed floor detaches!
        const waveLoads = wave === 0 ? extraNodalLoads : undefined;
        res = this.solver.solve({ tol: 1e-3, maxIterations: 130, extraNodalLoads: waveLoads });
      }
      totalSolveMs += res.solveMs;
      this.recordStresses(res);
      yieldingElementsCount = res.yieldingElements.length;

      const hasFailed = res.failedElements.length > 0;
      const hasIslands = res.detachedIslands.length > 0;
      if (!hasFailed && !hasIslands) {
        break;
      }

      if (hasIslands) {
        releaseDetachedIslands(res.detachedIslands, prevDisp);
      }

      if (hasFailed) {
        prevDisp.set(this.solver.lastDisp);

        let worstPhysUtil = 1.0;
        let alivePhysFailed = 0;
        for (const elId of res.failedElements) {
          const el = elements[elId];
          if (el.bodyId < 0 || !eligible(el, res.stresses[elId]?.utilization ?? 1.0)) continue;
          alivePhysFailed++;
          const u = res.stresses[elId]?.utilization ?? 1.0;
          if (u > worstPhysUtil) worstPhysUtil = u;
        }

        // Worst first. A member is often overloaded only by its neighbour that is failing in the
        // same wave (a column bent by the cantilever it holds); once that neighbour lets go, so does
        // the load. So a wave fails only the members within WORST_SHARE of the worst and solves again.
        // Failing every overloaded member at once unzipped a whole 7-storey L from one blasted wing
        // end, a bay a wave. (The impact crush keeps its own rule: it is calibrated on its loads.)
        let worstUtil = 1.0;
        for (const elId of res.failedElements) {
          const el = elements[elId];
          const u = res.stresses[elId]?.utilization ?? 1.0;
          if (eligible(el, u)) worstUtil = Math.max(worstUtil, u);
        }
        const WORST_SHARE = 0.5;
        const physCutoff = local
          ? Math.max(1.0, worstUtil * WORST_SHARE)
          : alivePhysFailed > 60
            ? Math.max(1.0, worstPhysUtil * 0.42)
            : 1.0;
        const maxPhysPerWave = local ? 48 : alivePhysFailed > 60 ? 48 : alivePhysFailed;

        const waveFailBatch: number[] = [];
        let physAdded = 0;
        for (const elId of res.failedElements) {
          const el = elements[elId];
          const u = res.stresses[elId]?.utilization ?? 1.0;
          if (!eligible(el, u)) continue;
          if (el.bodyId < 0) {
            if (!local || u >= physCutoff) waveFailBatch.push(elId);
          } else if (u >= physCutoff && physAdded < maxPhysPerWave) {
            waveFailBatch.push(elId);
            physAdded++;
          }
        }
        if (waveFailBatch.length === 0) {
          for (const elId of res.failedElements) {
            if (eligible(elements[elId], res.stresses[elId]?.utilization ?? 1.0)) {
              waveFailBatch.push(elId);
              if (waveFailBatch.length >= 16) break;
            }
          }
        }

        if (waveFailBatch.length === 0) {
          if (!hasIslands) break;
          continue;
        }

        failedElementsCount += waveFailBatch.length;
        this.solver.removeElements(waveFailBatch);

        for (const elId of waveFailBatch) {
          const el = elements[elId];
          if (growFront) this.markFrontNodes([el.nodeA, el.nodeB]);
          if (affectedStoreys && el.bodyId >= 0) {
            affectedStoreys.add(el.storey);
          }
          for (const bondId of el.bondIds) {
            this.breakBond(bondId, brokenBondIds);
          }
          if (el.bodyId >= 0 && this.standing[el.bodyId] === 1) {
            this.unstand(el.bodyId);
            failedPieces.add(el.bodyId);
            for (const bondId of bodyToBonds[el.bodyId]) {
              this.breakBond(bondId, brokenBondIds);
            }
            const virtList = this.bodyToVirtualElements.get(el.bodyId);
            if (virtList) {
              this.solver.removeElements(virtList);
            }
          } else if (el.bodyId < 0) {
            const backing = this.virtualElementToBodies.get(elId);
            if (backing) {
              for (const bid of backing) {
                for (const bondId of bodyToBonds[bid]) {
                  const bd = bonds[bondId];
                  const other = bd.bodyA === bid ? bd.bodyB : bd.bodyA;
                  if (
                    pieces[other].kind === el.kind &&
                    pieces[other].storey === el.storey &&
                    this.standing[other] === 0
                  ) {
                    this.breakBond(bondId, brokenBondIds);
                  }
                }
              }
            }
          }
        }

        const postFailIslands = this.solver.findDetachedIslands();
        if (postFailIslands.length > 0) {
          releaseDetachedIslands(postFailIslands, prevDisp);
        }
      } else {
        prevDisp.set(this.solver.lastDisp);
        break;
      }
    }

    // Zero-Floating Standing Cleanup (fixed-point BFS guarantee)
    let changed = true;
    while (changed) {
      changed = false;
      const grounded = this.computeGroundedNodes();
      const groundedBodies = this.computeGroundedBodies();
      const extraDeadElements: number[] = [];

      for (let i = 0; i < pieces.length; i++) {
        if (this.standing[i] !== 1) continue;
        const p = pieces[i];
        let supported = groundedBodies[i] === 1 && p.nodeIds.length > 0;
        if (supported && p.elementId >= 0) {
          const el = elements[p.elementId];
          if (!el.alive || grounded[el.nodeA] === 0 || grounded[el.nodeB] === 0) {
            supported = false;
          }
        }
        if (supported) {
          for (const nid of p.nodeIds) {
            if (grounded[nid] === 0) {
              supported = false;
              break;
            }
          }
        }
        if (!supported) {
          this.unstand(i);
          detachedPieces.add(i);
          changed = true;
          if (p.elementId >= 0 && elements[p.elementId].alive) {
            extraDeadElements.push(p.elementId);
          }
          const virtList = this.bodyToVirtualElements.get(i);
          if (virtList) {
            for (const vId of virtList) {
              if (elements[vId].alive) extraDeadElements.push(vId);
            }
          }
        }
      }

      if (extraDeadElements.length > 0) {
        this.solver.removeElements(extraDeadElements);
      }
    }

    // Boundary bond separation: break ONLY bonds crossing detached -> standing
    for (const pid of detachedPieces) {
      if (excludedPieces.has(pid)) continue;
      for (const bondId of bodyToBonds[pid]) {
        if (this.bondBroken[bondId] === 1) continue;
        const bd = bonds[bondId];
        const other = bd.bodyA === pid ? bd.bodyB : bd.bodyA;
        if (this.standing[other] === 1) {
          this.breakBond(bondId, brokenBondIds);
        }
      }
    }

    return {
      failedPieces,
      detachedPieces,
      detachedNodeMotion,
      failedElementsCount,
      yieldingElementsCount,
      totalSolveMs,
    };
  }

  /**
   * Severs a single standing structural/non-structural piece (e.g. molten thermal beam cut
   * through a steel girder/column or gouged-through core wall), breaks its bonds, runs the
   * 6-DOF stress solver to check cantilever/tower stability, and releases newly detached islands
   * with their internal GPU bonds kept live.
   */
  /**
   * Take a piece out of the frame (its element and the couplings it backs go) and let the building
   * answer: the pieces that fail or come away are returned as patches. The piece itself is kicked
   * along `pushDir` unless `opts.drop` (it drops where it stands, unpushed). `opts.split`: the
   * beams have already split it into two bodies of its own (markPieceFractured), so it has no patch
   * of its own and is taken out of the frame now it has melted through.
   */
  severPiece(bodyId: number, hitPoint: Vec3, pushDir: Vec3, opts: { drop?: boolean; split?: boolean } = {}): HeroDamageResult {
    const { pieces, bodyToBonds } = this.data;
    const eligible = this.standing[bodyId] === 1 || (opts.split === true && this.fractured[bodyId] === 1);
    if (bodyId < 0 || bodyId >= pieces.length || !eligible) {
      return {
        dynamicPatches: [],
        brokenBondIds: [],
        removedCount: 0,
        failedElementsCount: 0,
        yieldingElementsCount: 0,
        detachedCount: 0,
        stressSolveMs: 0,
        wakeVolume: { minX: 0, minY: 0, minZ: 0, maxX: 0, maxY: 0, maxZ: 0 },
      };
    }

    this.blastCounter++;
    const rng = createRng(4099 + this.blastCounter * 7919 + bodyId * 131);
    const brokenBondIds: number[] = [];

    this.unstand(bodyId);
    for (const bondId of bodyToBonds[bodyId]) {
      this.breakBond(bondId, brokenBondIds);
    }

    const pHit = pieces[bodyId];
    const toRemoveElements: number[] = [];
    if (pHit.elementId >= 0) {
      toRemoveElements.push(pHit.elementId);
    }
    const virtList = this.bodyToVirtualElements.get(bodyId);
    if (virtList) {
      for (const vId of virtList) toRemoveElements.push(vId);
    }
    if (toRemoveElements.length > 0) {
      this.solver.removeElements(toRemoveElements);
    }

    const severedSet = new Set<number>([bodyId]);
    this.markFrontPieces(severedSet);
    const cascade = this.resolveProgressiveFailure({
      brokenBondIds,
      excludedPieces: severedSet,
      rng,
    });

    const dynamicPatches: DynamicBodyPatch[] = [];
    let minX = pHit.pos[0] - pHit.halfExtents[0] - 2.0;
    let minY = pHit.pos[1] - pHit.halfExtents[1] - 2.0;
    let minZ = Math.max(0, pHit.pos[2] - pHit.halfExtents[2] - 2.0);
    let maxX = pHit.pos[0] + pHit.halfExtents[0] + 2.0;
    let maxY = pHit.pos[1] + pHit.halfExtents[1] + 2.0;
    let maxZ = pHit.pos[2] + pHit.halfExtents[2] + 2.0;


    // Severed piece kick along beam pushDir + lever-arm spin around hitPoint
    const unitPush = normalize3(pushDir);
    const leverX = hitPoint[0] - pHit.pos[0];
    const leverY = hitPoint[1] - pHit.pos[1];
    const leverZ = hitPoint[2] - pHit.pos[2];
    const kickSpeed = 3.8;
    const angX = Math.max(-2.5, Math.min(2.5, (leverY * unitPush[2] - leverZ * unitPush[1]) * 0.75 + (rng() - 0.5) * 0.6));
    const angY = Math.max(-2.5, Math.min(2.5, (leverZ * unitPush[0] - leverX * unitPush[2]) * 0.75 + (rng() - 0.5) * 0.6));
    const angZ = Math.max(-2.5, Math.min(2.5, (leverX * unitPush[1] - leverY * unitPush[0]) * 0.75 + (rng() - 0.5) * 0.6));

    if (!opts.split) {
      dynamicPatches.push({
        index: bodyId,
        mass: pHit.dynamicMass,
        halfExtents: pHit.halfExtents,
        shapeId: pHit.shapeId,
        vel: opts.drop ? [0, 0, 0] : [unitPush[0] * kickSpeed, unitPush[1] * kickSpeed, unitPush[2] * kickSpeed - 1.1],
        angVel: opts.drop ? [0, 0, 0] : [angX, angY, angZ],
        flags: pHit.flags & ~(BodyFlag.Static | BodyFlag.Sleeping),
      });
    }

    // Failed members and detached sections stand for the beat, then go
    const released = this.cascadePatches(cascade, severedSet, rng, 'snap');
    const held = this.holdForBeat(released.failed, released.detached, released.wake, rng);

    return {
      dynamicPatches,
      brokenBondIds,
      removedCount: 1,
      failedElementsCount: cascade.failedElementsCount,
      yieldingElementsCount: cascade.yieldingElementsCount,
      detachedCount: released.failed.length + released.detached.length,
      stressSolveMs: cascade.totalSolveMs,
      wakeVolume: { minX, minY, minZ, maxX, maxY, maxZ },
      held,
    };
  }

  /**
   * Impact-to-Stress Progressive Lower-Storey Crush-Down:
   * Maps dynamic downward impact loads onto nearest grounded structural nodes at `storey + 1`,
   * solves 6-DOF equilibrium with `extraNodalLoads`, and progressively crushes overloaded lower
   * storeys downward while guaranteeing zero floating standing pieces.
   */
  applyImpactOverload(
    impacts: StoreyImpactLoad[],
  ): { damage: HeroDamageResult | null; crushedStoreys: number[] } {
    if (impacts.length === 0) {
      return { damage: null, crushedStoreys: [] };
    }

    const { nodes, elements, storeys, center } = this.data;
    const grounded = this.computeGroundedNodes();
    const extraNodalLoads = new Map<number, Vec3>();

    // Dynamic impact amplification (shock wave / punching shear) + self-equilibrating
    // storey-local eccentric racking couple so upper-tower slams crush storeys TOP-DOWN
    // (one storey at a time) rather than generating artificial cantilever overturning at F0!
    // Calibrated so:
    // - Light rubble scatter (< 3,200 kN, e.g. 200-1,500 kN) leaves standing floors untouched.
    // - Heavy upper-tower slams (> 4,000-25,000 kN) progressively pancake storeys 5 -> 4 -> 3 -> 2.
    // - Reinforced bedrock-anchored foundation podium storeys F0-F1 resist post-cascade rubble
    //   (F1 >= 45,000 kN, F0 >= 90,000 kN) so a realistic jagged 1-2 storey base remains standing
    //   with visible spiderweb-cracked & partial-teeth glass and grounded exposed rebar!
    const MIN_STOREY_IMPACT_KN = 3200;
    const PODIUM_F1_MIN_KN = 45000;
    const PODIUM_F0_MIN_KN = 90000;
    const VERTICAL_DAF = 2.4;
    const PODIUM_VERTICAL_DAF = 1.0;
    const LATERAL_ECCENTRIC = 0.45;
    const PODIUM_LATERAL_ECCENTRIC = 0.04;

    const minForceForStorey = (storeyIdx: number): number => {
      if (storeyIdx <= 0) return PODIUM_F0_MIN_KN;
      if (storeyIdx === 1) return PODIUM_F1_MIN_KN;
      return MIN_STOREY_IMPACT_KN;
    };

    const npf = this.data.nodesPerFloor ?? 16;
    // Aggregate total impact force per target storey first to reject light scatter cleanly
    const storeyTotals = new Map<number, number>();
    for (const imp of impacts) {
      if (!(imp.forceKN > 0) || !Number.isFinite(imp.forceKN)) continue;
      const sKey = Math.max(0, Math.min(storeys - 1, Math.floor(imp.storey)));
      storeyTotals.set(sKey, (storeyTotals.get(sKey) ?? 0) + imp.forceKN);
    }

    const addNodalLoad = (nid: number, fx: number, fy: number, fz: number): void => {
      const prev = extraNodalLoads.get(nid);
      if (prev) {
        prev[0] += fx;
        prev[1] += fy;
        prev[2] += fz;
      } else {
        extraNodalLoads.set(nid, [fx, fy, fz]);
      }
    };

    for (const imp of impacts) {
      if (!(imp.forceKN > 0) || !Number.isFinite(imp.forceKN)) continue;
      const sKey = Math.max(0, Math.min(storeys - 1, Math.floor(imp.storey)));
      const storeySum = storeyTotals.get(sKey) ?? 0;
      if (storeySum < minForceForStorey(sKey)) continue;

      let targetIz = Math.max(1, Math.min(storeys, sKey + 1));
      let floorNodes: Array<{ id: number; dist: number }> = [];

      // Find grounded free nodes on the slammed floor slab (or step downward if already cleared)
      while (targetIz >= 1 && floorNodes.length === 0) {
        const baseIdx = targetIz * npf;
        for (let k = 0; k < npf; k++) {
          const nid = baseIdx + k;
          if (nid >= nodes.length) continue;
          if (grounded[nid] === 1 && !nodes[nid].fixed) {
            const dx = nodes[nid].pos[0] - imp.x;
            const dy = nodes[nid].pos[1] - imp.y;
            floorNodes.push({ id: nid, dist: Math.hypot(dx, dy) });
          }
        }
        if (floorNodes.length === 0) targetIz--;
      }

      if (floorNodes.length === 0) continue;
      // Re-check tiered threshold if fallback stepped down into foundation storeys (iz <= 2 -> storey <= 1)
      const effectiveStorey = targetIz - 1;
      if (storeySum < minForceForStorey(effectiveStorey)) continue;

      floorNodes.sort((a, b) => a.dist - b.dist);

      // Select up to 4 nearest grounded nodes within 10.5 m (always at least 1)
      const selected: Array<{ id: number; weight: number }> = [];
      let wSum = 0;
      for (let k = 0; k < floorNodes.length && selected.length < 4; k++) {
        if (k > 0 && floorNodes[k].dist > 10.5) break;
        const d = floorNodes[k].dist;
        const w = 1.0 / (d * d + 4.0);
        selected.push({ id: floorNodes[k].id, weight: w });
        wSum += w;
      }
      if (wSum <= 0) continue;

      // Eccentric impact sway direction (eccentricity from tower center, or deterministic drift)
      const ex = imp.x - center[0];
      const ey = imp.y - center[1];
      const eLen = Math.hypot(ex, ey);
      const swayX = eLen > 0.75 ? ex / eLen : 0.86;
      const swayY = eLen > 0.75 ? ey / eLen : 0.51;

      const vertDaf = effectiveStorey <= 1 ? PODIUM_VERTICAL_DAF : VERTICAL_DAF;
      const latRatio = effectiveStorey <= 1 ? PODIUM_LATERAL_ECCENTRIC : LATERAL_ECCENTRIC;
      const fzTotal = -imp.forceKN * vertDaf;
      const fxTotal = imp.forceKN * latRatio * swayX;
      const fyTotal = imp.forceKN * latRatio * swayY;

      for (const s of selected) {
        const frac = s.weight / wSum;
        const fx = fxTotal * frac;
        const fy = fyTotal * frac;
        const fz = fzTotal * frac;
        addNodalLoad(s.id, fx, fy, fz);

        // Apply equal-and-opposite horizontal counter-shear on the node directly beneath (targetIz - 1)
        // so the lateral impact racking stays LOCAL to the slammed storey with ZERO net base overturning!
        if (targetIz >= 2) {
          const belowNid = s.id - npf;
          if (belowNid >= 0 && grounded[belowNid] === 1 && !nodes[belowNid].fixed) {
            addNodalLoad(belowNid, -fx, -fy, 0);
          }
        }
      }
    }

    if (extraNodalLoads.size === 0) {
      return { damage: null, crushedStoreys: [] };
    }

    // Solve 6-DOF equilibrium with dynamic slam loads
    const initialRes = this.solver.solve({
      tol: 1e-3,
      maxIterations: 130,
      extraNodalLoads,
    });
    this.recordStresses(initialRes);

    // Determine minimum storey allowed to crush based on reinforced podium thresholds
    const f0Sum = storeyTotals.get(0) ?? 0;
    const f1Sum = storeyTotals.get(1) ?? 0;
    const minFailStorey = f0Sum >= PODIUM_F0_MIN_KN ? 0 : f1Sum >= PODIUM_F1_MIN_KN ? 1 : 2;

    // Require at least one real physical structural element at/above minFailStorey to overload
    let hasPhysicalFailure = false;
    for (const elId of initialRes.failedElements) {
      const el = elements[elId];
      if (el && el.bodyId >= 0 && el.storey >= minFailStorey) {
        hasPhysicalFailure = true;
        break;
      }
    }
    if (!hasPhysicalFailure && initialRes.detachedIslands.length === 0) {
      return { damage: null, crushedStoreys: [] };
    }

    this.blastCounter++;
    const rng = createRng(9127 + this.blastCounter * 7919);
    const brokenBondIds: number[] = [];
    const affectedStoreys = new Set<number>();

    const cascade = this.resolveProgressiveFailure({
      brokenBondIds,
      excludedPieces: new Set<number>(),
      rng,
      extraNodalLoads,
      initialSolveResult: initialRes,
      crushBias: true,
      affectedStoreys,
      minFailStorey,
      local: false,
    });

    if (cascade.failedPieces.size === 0 && cascade.detachedPieces.size === 0) {
      return { damage: null, crushedStoreys: [] };
    }

    // Also record any storey where standing structural elements dropped to 0 or failed directly
    const crushedStoreys = Array.from(affectedStoreys).sort((a, b) => a - b);

    const released = this.cascadePatches(cascade, new Set<number>(), rng, 'crush');
    const dynamicPatches = [...released.failed, ...released.detached];
    this.markFrontPieces(cascade.failedPieces);

    return {
      damage: {
        dynamicPatches,
        brokenBondIds,
        removedCount: 0,
        failedElementsCount: cascade.failedElementsCount,
        yieldingElementsCount: cascade.yieldingElementsCount,
        detachedCount: dynamicPatches.length,
        stressSolveMs: cascade.totalSolveMs,
        wakeVolume: released.wake,
      },
      crushedStoreys,
    };
  }
}
