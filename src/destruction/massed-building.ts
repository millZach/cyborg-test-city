// The height-map building generator: one building over its own 6 m bay grid (up to 6 x 6 bays),
// each bay standing a whole number of 3.6 m storeys. Podiums, wedding-cake setbacks and L- and
// U-plans round courtyards are all one rule: a storey stands on a bay only where the bay below it
// stands, so every setback sits on the columns of the floor below and there are no transfers.
//
// The pieces, their sizes, masses, sections and bond strengths are district-v2.ts's box builder's
// (buildDistrictBuildingV2), laid out over the height map instead of a box: columns stop at each
// tier, there is a roof slab at every level, and facades, parapets and pilasters go on every
// exposed tier edge, courtyard face and re-entrant corner. Plant rooms are the roof-unit pieces.
// Coordinate system: Z-up, metres, tonnes, kN.

import {
  BodyFlag,
  MAX_BODY_BONDS,
  SHAPE_OBB,
  StructuralMaterialId,
  packBodyPaint,
  type BodySpawn,
  type BondSpawn,
  type BuildingFaceBay,
  type DistrictBuildingV2Spec,
  type HeroBuildingData,
  type HeroElementKind,
  type HeroPieceMeta,
  type Quat,
  type StructuralElement,
  type StructuralNode,
  type Vec3,
} from '../physics/types.ts';

export const MASSED_BAY = 6.0;
export const MASSED_STOREY = 3.6;
export const MASSED_MAX_BAYS = 6;
export const MASSED_MAX_STOREYS = 20;
const BRICK_TONE_START = 3;
/** A facade panel end at a re-entrant corner stops this much further in (m): building-kit.ts HEIGHTMAP_CORNER_SETBACK. */
const CORNER_SETBACK = 0.25 + (3.0 - 2.75 - 0.045);

/** Piece-level choices: the trims that come after the massing trims (shapes-build.md). */
export interface MassedPieceOptions {
  /** Girders on interior grid lines too (true, as the box buildings), or only on the perimeter (flat-plate interior). */
  interiorGirders: boolean;
  /** One drywall partition in about every `partitionEvery` bays a storey (0 = none). */
  partitionEvery: number;
}

export const MASSED_PIECES_DEFAULT: MassedPieceOptions = { interiorGirders: true, partitionEvery: 3 };

// ---------------------------------------------------------------------------
// Small quaternion helpers (Z-up)
// ---------------------------------------------------------------------------

const IDENTITY_QUAT: Quat = [0, 0, 0, 1];
function quatFromAxisY(a: number): Quat {
  const h = a * 0.5;
  return [0, Math.sin(h), 0, Math.cos(h)];
}
function quatConj(q: Quat): Quat {
  return [-q[0], -q[1], -q[2], q[3]];
}
function quatMul(a: Quat, b: Quat): Quat {
  const [ax, ay, az, aw] = a;
  const [bx, by, bz, bw] = b;
  return [
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
    aw * bw - ax * bx - ay * by - az * bz,
  ];
}
function rotateVecByQuat(v: Vec3, q: Quat): Vec3 {
  const [qx, qy, qz, qw] = q;
  const tx = 2 * (qy * v[2] - qz * v[1]);
  const ty = 2 * (qz * v[0] - qx * v[2]);
  const tz = 2 * (qx * v[1] - qy * v[0]);
  return [v[0] + qw * tx + (qy * tz - qz * ty), v[1] + qw * ty + (qz * tx - qx * tz), v[2] + qw * tz + (qx * ty - qy * tx)];
}
function rotateVecByInvQuat(v: Vec3, q: Quat): Vec3 {
  return rotateVecByQuat(v, quatConj(q));
}
function normalize3(v: Vec3): Vec3 {
  const l = Math.hypot(v[0], v[1], v[2]);
  return l > 1e-9 ? [v[0] / l, v[1] / l, v[2] / l] : [0, 0, 1];
}

// ---------------------------------------------------------------------------
// The height map
// ---------------------------------------------------------------------------

/** A spec's height map, or a plain box's. */
export function specHeights(spec: DistrictBuildingV2Spec): number[] {
  const [nx, ny] = spec.bays;
  return spec.heights && spec.heights.length === nx * ny ? spec.heights : new Array(nx * ny).fill(Math.floor(spec.storeys));
}

/** The rules every height map keeps (shapes-build.md): whole bays, 6..20 storeys tall, no storey without one under it. */
export function heightMapProblems(nx: number, ny: number, h: readonly number[]): string[] {
  const out: string[] = [];
  if (nx < 1 || ny < 1 || nx > MASSED_MAX_BAYS || ny > MASSED_MAX_BAYS) out.push(`grid ${nx} x ${ny} outside 1..6`);
  if (h.length !== nx * ny) out.push('height map size');
  const top = Math.max(0, ...h);
  if (top < 6 || top > MASSED_MAX_STOREYS) out.push(`tallest ${top} outside 6..20`);
  for (const v of h) if (!Number.isInteger(v) || v < 0) out.push(`bad height ${v}`);
  // one connected building
  const seen = new Uint8Array(nx * ny);
  const start = h.findIndex((v) => v > 0);
  let reached = 0;
  if (start >= 0) {
    const q = [start];
    seen[start] = 1;
    while (q.length) {
      const k = q.pop()!;
      reached++;
      const x = Math.floor(k / ny), y = k % ny;
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        const xx = x + dx, yy = y + dy;
        if (xx < 0 || yy < 0 || xx >= nx || yy >= ny) continue;
        const kk = xx * ny + yy;
        if (!seen[kk] && h[kk] > 0) {
          seen[kk] = 1;
          q.push(kk);
        }
      }
    }
  }
  if (reached !== h.filter((v) => v > 0).length) out.push('not one connected building');
  return out;
}

/** Sum over the bays of storeys: the floor plates. */
export function bayStoreys(h: readonly number[]): number {
  return h.reduce((a, b) => a + b, 0);
}

// ---------------------------------------------------------------------------
// The builder
// ---------------------------------------------------------------------------

interface SlabRec {
  bodyId: number;
  x: number;
  y: number;
  hx: number;
  hy: number;
  supportTargets: number[];
}

/**
 * Where a height-map building's lift core stands: the 3 x 3 m RC shaft goes round the interior grid
 * node (ix, iy) whose four bays reach highest (`top` storeys), nearest the centroid of the tallest bays.
 * Null when no interior node has all four bays standing (a 1-bay-deep arm, some courtyard blocks):
 * such a building has no shaft. Heights are indexed `h[x * ny + y]`.
 */
export function liftCoreNode(nx: number, ny: number, h: readonly number[]): { ix: number; iy: number; top: number } | null {
  const hAt = (x: number, y: number): number => (x < 0 || y < 0 || x >= nx || y >= ny ? 0 : h[x * ny + y]);
  const storeys = Math.max(1, ...h);
  let core: { ix: number; iy: number; top: number } | null = null;
  let best = -1;
  let bestD = Infinity;
  // centroid of the tallest bays
  let sx = 0, sy = 0, n = 0;
  for (let x = 0; x < nx; x++) for (let y = 0; y < ny; y++) if (hAt(x, y) === storeys) { sx += x + 0.5; sy += y + 0.5; n++; }
  const mx = sx / Math.max(1, n), my = sy / Math.max(1, n);
  for (let ix = 1; ix < nx; ix++) {
    for (let iy = 1; iy < ny; iy++) {
      const low = Math.min(hAt(ix - 1, iy - 1), hAt(ix, iy - 1), hAt(ix - 1, iy), hAt(ix, iy));
      if (low <= 0) continue;
      const d = (ix - mx) ** 2 + (iy - my) ** 2;
      if (low > best || (low === best && d < bestD)) {
        best = low;
        bestD = d;
        core = { ix, iy, top: low };
      }
    }
  }
  return core;
}

export function buildMassedBuildingV2(spec: DistrictBuildingV2Spec, opts: MassedPieceOptions = MASSED_PIECES_DEFAULT): HeroBuildingData {
  const [nx, ny] = spec.bays;
  const hmap = specHeights(spec);
  const storeys = Math.max(1, ...hmap);
  const [cx, cy] = spec.center;
  const H = MASSED_STOREY;
  const B = MASSED_BAY;
  const isSteel = spec.archetype === 'steel-frame';
  const isBrick = !isSteel && spec.facadeTone >= BRICK_TONE_START;

  const gx = Array.from({ length: nx + 1 }, (_, i) => (i - nx * 0.5) * B);
  const gy = Array.from({ length: ny + 1 }, (_, j) => (j - ny * 0.5) * B);

  const hAt = (x: number, y: number): number => (x < 0 || y < 0 || x >= nx || y >= ny ? 0 : hmap[x * ny + y]);
  const present = (x: number, y: number, s: number): boolean => hAt(x, y) > s;
  /** Tallest of the (up to) four bays round grid node (ix, iy). */
  const nodeTopOf = (ix: number, iy: number): number => Math.max(hAt(ix - 1, iy - 1), hAt(ix, iy - 1), hAt(ix - 1, iy), hAt(ix, iy));
  /** How many of the four bays round node (ix, iy) stand at storey s. */
  const nodeBaysAt = (ix: number, iy: number, s: number): number =>
    (present(ix - 1, iy - 1, s) ? 1 : 0) + (present(ix, iy - 1, s) ? 1 : 0) + (present(ix - 1, iy, s) ? 1 : 0) + (present(ix, iy, s) ? 1 : 0);

  // 1. Structural nodes: (nx + 1)(ny + 1) a level; a node stands at a level if a bay round it reaches it.
  const NPF = (nx + 1) * (ny + 1);
  const nodeId = (ix: number, iy: number, iz: number): number => iz * NPF + iy * (nx + 1) + ix;
  const nodes: StructuralNode[] = [];
  for (let iz = 0; iz <= storeys; iz++) {
    for (let iy = 0; iy <= ny; iy++) {
      for (let ix = 0; ix <= nx; ix++) {
        const top = nodeTopOf(ix, iy);
        const active = top > 0 && iz <= top;
        nodes.push({
          id: nodeId(ix, iy, iz),
          pos: active ? [cx + gx[ix], cy + gy[iy], iz * H] : [cx, cy, 0],
          fixed: !active || iz === 0,
          mass: 0,
          bodies: [],
        });
      }
    }
  }

  // 2. The lift core: a 3 x 3 m RC shaft round the interior node with all four bays tallest.
  const core = liftCoreNode(nx, ny, hmap);
  const coreAt = (ix: number, iy: number, s: number): boolean => !!core && core.ix === ix && core.iy === iy && s < core.top;
  const CORE_HALF = 1.5;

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
    face?: number;
  }): number {
    const bodyId = bodies.length;
    const quat = p.quat ?? IDENTITY_QUAT;
    bodies.push({
      pos: [p.pos[0], p.pos[1], p.pos[2]],
      quat: [quat[0], quat[1], quat[2], quat[3]],
      halfExtents: [p.halfExtents[0], p.halfExtents[1], p.halfExtents[2]],
      mass: 0,
      shapeId: SHAPE_OBB,
      friction: p.friction ?? 0.62,
      restitution: p.restitution ?? 0.06,
      flags: (p.flags | BodyFlag.Static) >>> 0,
    });
    const meta: HeroPieceMeta = {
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
    };
    if (p.face !== undefined) meta.face = p.face;
    pieces.push(meta);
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
    if (e.bodyId >= 0) pieces[e.bodyId].elementId = id;
    return id;
  }

  const colBody = new Map<string, number>();
  const girderXBody = new Map<string, number>();
  const girderYBody = new Map<string, number>();
  const coreBody = new Map<string, number>();
  const storeySlabs: SlabRec[][] = Array.from({ length: storeys }, () => []);
  /** Slabs of each bay and storey, key `x,y,s`. */
  const baySlabs = new Map<string, number[]>();
  const facadeUpper = new Map<string, number>(); // key `X|Y,i,j,s` (edge) -> body
  const facadeLower = new Map<string, number>();
  const pilasters: Array<{ bodyId: number; ix: number; iy: number; s: number }> = [];
  const stairLinks: Array<{ bodyId: number; targets: number[] }> = [];
  const partitionMeta: Array<{ bodyId: number; storey: number; x: number; y: number }> = [];
  const faces: BuildingFaceBay[] = [];

  const facadeFlagsPainted = packBodyPaint(BodyFlag.Facade, spec.facadeTone);
  const facadeMat = isBrick ? StructuralMaterialId.Brick : StructuralMaterialId.Concrete;
  const rcConcreteColFlags = packBodyPaint(BodyFlag.Concrete | BodyFlag.Rebar, spec.facadeTone);
  const coreFlags = (BodyFlag.Concrete | BodyFlag.Core | BodyFlag.Rebar) >>> 0;
  const slabFlags = (BodyFlag.Concrete | BodyFlag.Rebar) >>> 0;
  const colHalfXY = isSteel ? 0.225 : 0.31;

  const girderProps = isSteel
    ? { material: StructuralMaterialId.Steel, area: 0.0082, Iy: 0.00021, Iz: 0.000025, J: 0.000009, Wy: 0.00098, Wz: 0.00018, mass: 0.82, halfThick: 0.15, halfH: 0.22, flags: BodyFlag.Steel as number, hasRebar: false, friction: 0.55 }
    : { material: StructuralMaterialId.Concrete, area: 0.22, Iy: 0.00145, Iz: 0.0008, J: 0.0004, Wy: 0.026, Wz: 0.016, mass: 1.55, halfThick: 0.19, halfH: 0.22, flags: rcConcreteColFlags, hasRebar: true, friction: 0.7 };

  const coreTags = ['S', 'N', 'W', 'E'] as const;

  for (let s = 0; s < storeys; s++) {
    const z0 = s * H;
    const z1 = (s + 1) * H;
    const izTop = s + 1;

    // --- Columns: every node a standing bay touches, stopping at its tallest bay (the tier's top).
    for (let iy = 0; iy <= ny; iy++) {
      for (let ix = 0; ix <= nx; ix++) {
        if (nodeBaysAt(ix, iy, s) === 0 || coreAt(ix, iy, s)) continue;
        const storeysAbove = nodeTopOf(ix, iy) - s;
        const colAreaSteel = 0.010 + storeysAbove * 0.00085;
        const colAreaRC = 0.22 + storeysAbove * 0.013;
        const area = isSteel ? colAreaSteel : colAreaRC;
        const nBot = nodeId(ix, iy, s);
        const nTop = nodeId(ix, iy, izTop);
        const bid = addPiece({
          kind: 'steel-column',
          material: isSteel ? StructuralMaterialId.Steel : StructuralMaterialId.Concrete,
          storey: s,
          structural: true,
          dynamicMass: isSteel ? 0.95 + Math.min(0.75, storeysAbove * 0.038) : 2.4 + Math.min(1.6, storeysAbove * 0.075),
          pos: [cx + gx[ix], cy + gy[iy], z0 + 1.67],
          halfExtents: [colHalfXY, colHalfXY, 1.665],
          flags: isSteel ? BodyFlag.Steel : rcConcreteColFlags,
          nodeIds: [nTop],
          hasRebar: !isSteel,
          friction: isSteel ? 0.55 : 0.7,
        });
        colBody.set(`${ix},${iy},${s}`, bid);
        const I = area * 0.034;
        const W = area * (isSteel ? 0.155 : 0.112);
        const J = area * (isSteel ? 0.0064 : 0.022);
        addElement({ nodeA: nBot, nodeB: nTop, material: isSteel ? StructuralMaterialId.Steel : StructuralMaterialId.Concrete, area, Iy: I, Iz: I, J, Wy: W, Wz: W, bodyId: bid, kind: 'steel-column', storey: s });
      }
    }

    // --- The core shaft (4 walls round its node) and its stair.
    if (core && s < core.top) {
      const kx = cx + gx[core.ix];
      const ky = cy + gy[core.iy];
      const c0 = nodeId(core.ix, core.iy, s);
      const t0 = nodeId(core.ix, core.iy, izTop);
      const walls: Array<{ tag: (typeof coreTags)[number]; pos: Vec3; half: Vec3; mass: number; face: number }> = [
        { tag: 'S', pos: [kx, ky - CORE_HALF, z0 + 1.67], half: [1.68, 0.19, 1.665], mass: 5.2, face: 0 },
        { tag: 'N', pos: [kx, ky + CORE_HALF, z0 + 1.67], half: [1.68, 0.19, 1.665], mass: 5.2, face: 2 },
        { tag: 'W', pos: [kx - CORE_HALF, ky, z0 + 1.67], half: [0.19, 1.3, 1.665], mass: 4.5, face: 3 },
        { tag: 'E', pos: [kx + CORE_HALF, ky, z0 + 1.67], half: [0.19, 1.3, 1.665], mass: 4.5, face: 1 },
      ];
      for (const w of walls) {
        const bid = addPiece({ kind: 'core-wall', material: StructuralMaterialId.Concrete, storey: s, structural: true, dynamicMass: w.mass, pos: w.pos, halfExtents: w.half, flags: coreFlags, nodeIds: [t0], hasRebar: true, friction: 0.72, face: w.face });
        coreBody.set(`${w.tag},${s}`, bid);
        addElement({ nodeA: c0, nodeB: t0, material: StructuralMaterialId.Concrete, area: 0.72, Iy: 0.36, Iz: 0.36, J: 0.11, Wy: 0.48, Wz: 0.48, bodyId: bid, kind: 'core-wall', storey: s });
      }
      const flight = addPiece({ kind: 'core-stair', material: StructuralMaterialId.Concrete, storey: s, structural: false, dynamicMass: 1.1, pos: [kx, ky, z0 + 1.75], halfExtents: [1.05, 0.6, 0.1], quat: quatFromAxisY(0.45), flags: coreFlags, nodeIds: [t0], hasRebar: true, friction: 0.7 });
      stairLinks.push({ bodyId: flight, targets: [coreBody.get(`W,${s}`)!, coreBody.get(`E,${s}`)!] });
    }

    // --- Girders on every grid edge a standing bay touches (interior ones optional).
    const girderZ = z1 - 0.48;
    const girderElement = (nA: number, nB: number, bid: number): void => {
      addElement({ nodeA: nA, nodeB: nB, material: girderProps.material, area: girderProps.area, Iy: girderProps.Iy, Iz: girderProps.Iz, J: girderProps.J, Wy: girderProps.Wy, Wz: girderProps.Wz, bodyId: bid, kind: 'steel-girder', storey: s });
    };
    const virtualTie = (nA: number, nB: number): void => {
      // a flat-plate strip (3 m wide, 240 mm deep, cracked: soft in bending so it sheds moment to the columns): the slab carries the frame action where there is no beam (backed by the slabs it touches)
      addElement({ nodeA: nA, nodeB: nB, material: StructuralMaterialId.Concrete, area: 0.72, Iy: 0.0009, Iz: 0.54, J: 0.004, Wy: 0.04, Wz: 0.36, bodyId: -1, kind: 'slab', storey: s });
    };
    for (let iy = 0; iy <= ny; iy++) {
      for (let ix = 0; ix < nx; ix++) {
        const a = present(ix, iy - 1, s), b = present(ix, iy, s);
        if (!a && !b) continue;
        const nA = nodeId(ix, iy, izTop), nB = nodeId(ix + 1, iy, izTop);
        if (a && b && !opts.interiorGirders) { virtualTie(nA, nB); continue; }
        let x0 = gx[ix] + colHalfXY + 0.02;
        let x1 = gx[ix + 1] - colHalfXY - 0.02;
        if (coreAt(ix, iy, s)) x0 = gx[ix] + CORE_HALF + 0.2;
        if (coreAt(ix + 1, iy, s)) x1 = gx[ix + 1] - CORE_HALF - 0.2;
        const halfLen = Math.max(0.8, (x1 - x0) * 0.5);
        const bid = addPiece({ kind: 'steel-girder', material: girderProps.material, storey: s, structural: true, dynamicMass: girderProps.mass * (halfLen / 2.75), pos: [cx + (x0 + x1) * 0.5, cy + gy[iy], girderZ], halfExtents: [halfLen, girderProps.halfThick, girderProps.halfH], flags: girderProps.flags, nodeIds: [nA, nB], hasRebar: girderProps.hasRebar, friction: girderProps.friction });
        girderXBody.set(`${ix},${iy},${s}`, bid);
        girderElement(nA, nB, bid);
      }
    }
    for (let ix = 0; ix <= nx; ix++) {
      for (let iy = 0; iy < ny; iy++) {
        const a = present(ix - 1, iy, s), b = present(ix, iy, s);
        if (!a && !b) continue;
        const nA = nodeId(ix, iy, izTop), nB = nodeId(ix, iy + 1, izTop);
        if (a && b && !opts.interiorGirders) { virtualTie(nA, nB); continue; }
        let y0 = gy[iy] + colHalfXY + 0.02;
        let y1 = gy[iy + 1] - colHalfXY - 0.02;
        if (coreAt(ix, iy, s)) y0 = gy[iy] + CORE_HALF + 0.2;
        if (coreAt(ix, iy + 1, s)) y1 = gy[iy + 1] - CORE_HALF - 0.2;
        const halfLen = Math.max(0.8, (y1 - y0) * 0.5);
        const bid = addPiece({ kind: 'steel-girder', material: girderProps.material, storey: s, structural: true, dynamicMass: girderProps.mass * (halfLen / 2.75), pos: [cx + gx[ix], cy + (y0 + y1) * 0.5, girderZ], halfExtents: [girderProps.halfThick, halfLen, girderProps.halfH], flags: girderProps.flags, nodeIds: [nA, nB], hasRebar: girderProps.hasRebar, friction: girderProps.friction });
        girderYBody.set(`${ix},${iy},${s}`, bid);
        girderElement(nA, nB, bid);
      }
    }

    // --- Floor slabs: a roof slab on every bay at its own top, a floor below that.
    const slabZ = z1 - 0.13;
    const addSlabRect = (bx: number, by: number, lx0: number, lx1: number, ly0: number, ly1: number, nIds: number[], supportTargets: number[]): void => {
      const hx = (lx1 - lx0) * 0.5 - 0.015;
      const hy = (ly1 - ly0) * 0.5 - 0.015;
      if (hx < 0.25 || hy < 0.25) return;
      const px = cx + (lx0 + lx1) * 0.5;
      const py = cy + (ly0 + ly1) * 0.5;
      const bid = addPiece({ kind: 'slab', material: StructuralMaterialId.Concrete, storey: s, structural: false, dynamicMass: Math.max(1.8, 4 * hx * hy * 0.24 * 2.35), pos: [px, py, slabZ], halfExtents: [hx, hy, 0.12], flags: slabFlags, nodeIds: nIds, hasRebar: true, friction: 0.7 });
      storeySlabs[s].push({ bodyId: bid, x: px, y: py, hx, hy, supportTargets: supportTargets.filter((v) => v !== undefined) });
      const key = `${bx},${by},${s}`;
      const list = baySlabs.get(key) ?? [];
      list.push(bid);
      baySlabs.set(key, list);
    };
    for (let bx = 0; bx < nx; bx++) {
      for (let by = 0; by < ny; by++) {
        if (!present(bx, by, s)) continue;
        const x0 = gx[bx], x1 = gx[bx + 1], y0 = gy[by], y1 = gy[by + 1];
        const nBL = nodeId(bx, by, izTop), nBR = nodeId(bx + 1, by, izTop);
        const nTL = nodeId(bx, by + 1, izTop), nTR = nodeId(bx + 1, by + 1, izTop);
        const gBot = girderXBody.get(`${bx},${by},${s}`);
        const gTop = girderXBody.get(`${bx},${by + 1},${s}`);
        const gLeft = girderYBody.get(`${bx},${by},${s}`);
        const gRight = girderYBody.get(`${bx + 1},${by},${s}`);
        const col = (ix: number, iy: number) => colBody.get(`${ix},${iy},${s}`);
        // where an edge has no beam (flat plate), the slab sits on that edge's columns
        const edge = (g: number | undefined, c0: number | undefined, c1: number | undefined): (number | undefined)[] => (g !== undefined ? [g] : [c0, c1]);
        const sBot = edge(gBot, col(bx, by), col(bx + 1, by));
        const sTop = edge(gTop, col(bx, by + 1), col(bx + 1, by + 1));
        const sLeft = edge(gLeft, col(bx, by), col(bx, by + 1));
        const sRight = edge(gRight, col(bx + 1, by), col(bx + 1, by + 1));
        // the core's corner of this bay, if the core stands at one of its corners
        let cornerX = 0, cornerY = 0;
        if (core && s < core.top) {
          if ((core.ix === bx || core.ix === bx + 1) && (core.iy === by || core.iy === by + 1)) {
            cornerX = core.ix === bx ? -1 : 1;
            cornerY = core.iy === by ? -1 : 1;
          }
        }
        if (cornerX !== 0) {
          // two panels round the shaft's corner: one full across, one beside the shaft
          const wallY = coreBody.get(`${cornerY < 0 ? 'N' : 'S'},${s}`);
          const wallX = coreBody.get(`${cornerX < 0 ? 'E' : 'W'},${s}`);
          const yCut = cornerY < 0 ? y0 + CORE_HALF : y1 - CORE_HALF;
          const xCut = cornerX < 0 ? x0 + CORE_HALF : x1 - CORE_HALF;
          if (cornerY < 0) {
            addSlabRect(bx, by, x0, x1, yCut, y1, [nTL, nTR], [...sTop, ...sLeft, ...sRight, wallY] as number[]);
            addSlabRect(bx, by, cornerX < 0 ? xCut : x0, cornerX < 0 ? x1 : xCut, y0, yCut, cornerX < 0 ? [nBR] : [nBL], [...sBot, cornerX < 0 ? sRight : sLeft, wallX].flat() as number[]);
          } else {
            addSlabRect(bx, by, x0, x1, y0, yCut, [nBL, nBR], [...sBot, ...sLeft, ...sRight, wallY] as number[]);
            addSlabRect(bx, by, cornerX < 0 ? xCut : x0, cornerX < 0 ? x1 : xCut, yCut, y1, cornerX < 0 ? [nTR] : [nTL], [...sTop, cornerX < 0 ? sRight : sLeft, wallX].flat() as number[]);
          }
        } else if ((s + bx + by) % 2 === 0) {
          const xm = (x0 + x1) * 0.5;
          addSlabRect(bx, by, x0, xm, y0, y1, [nBL, nTL], [...sBot, ...sTop, ...sLeft] as number[]);
          addSlabRect(bx, by, xm, x1, y0, y1, [nBR, nTR], [...sBot, ...sTop, ...sRight] as number[]);
        } else {
          const ym = (y0 + y1) * 0.5;
          addSlabRect(bx, by, x0, x1, y0, ym, [nBL, nBR], [...sBot, ...sLeft, ...sRight] as number[]);
          addSlabRect(bx, by, x0, x1, ym, y1, [nTL, nTR], [...sTop, ...sLeft, ...sRight] as number[]);
        }
        // the diaphragm diagonal that keeps each floor rigid in plan
        const flip = (bx + by) % 2 === 0;
        addElement({ nodeA: flip ? nBL : nBR, nodeB: flip ? nTR : nTL, material: StructuralMaterialId.Concrete, area: 0.24, Iy: 0.00011, Iz: 0.035, J: 0.0004, Wy: 0.0036, Wz: 0.055, bodyId: -1, kind: 'slab', storey: s });
      }
    }
    if (core && s === core.top - 1) {
      // the cap over the shaft at its top
      const kx = gx[core.ix], ky = gy[core.iy];
      addSlabRect(core.ix, core.iy, kx - CORE_HALF, kx + CORE_HALF, ky - CORE_HALF, ky + CORE_HALF, [nodeId(core.ix, core.iy, izTop)], coreTags.map((t) => coreBody.get(`${t},${s}`)!) );
    }

    // --- Facades on every exposed edge (outer walls, courtyard faces, tier walls above a lower roof).
    const facadeOff = 0.34;
    const placeFacade = (axis: 'X' | 'Y', i: number, j: number, outSign: -1 | 1, shortenLo: boolean, shortenHi: boolean): void => {
      // axis X: the edge runs along x from node (i, j) to (i + 1, j); Y: along y from (i, j) to (i, j + 1)
      // (an end at a re-entrant corner stops short, so drawn with the kit's reveal it meets the corner pilaster)
      const lo = (axis === 'X' ? gx[i] : gy[j]) + 0.25 + (shortenLo ? CORNER_SETBACK : 0);
      const hi = (axis === 'X' ? gx[i + 1] : gy[j + 1]) - 0.25 - (shortenHi ? CORNER_SETBACK : 0);
      const mid = (lo + hi) * 0.5;
      const half = (hi - lo) * 0.5;
      const line = (axis === 'X' ? gy[j] : gx[i]) + outSign * facadeOff;
      const face = axis === 'X' ? (outSign < 0 ? 0 : 2) : outSign < 0 ? 3 : 1;
      const nA = nodeId(i, j, izTop);
      const nB = axis === 'X' ? nodeId(i + 1, j, izTop) : nodeId(i, j + 1, izTop);
      const pos = (z: number): Vec3 => (axis === 'X' ? [cx + mid, cy + line, z] : [cx + line, cy + mid, z]);
      const ext = (t: number, hz: number): Vec3 => (axis === 'X' ? [half, t, hz] : [t, half, hz]);
      const key = `${axis},${i},${j},${s}`;
      const ids: number[] = [];
      if (!isSteel) {
        const low = addPiece({ kind: 'facade', material: facadeMat, storey: s, structural: false, dynamicMass: 1.65 * (half / 2.75), pos: pos(z0 + 0.49), halfExtents: ext(0.09, 0.47), flags: facadeFlagsPainted, nodeIds: [nA, nB], hasRebar: false, friction: 0.65, face });
        facadeLower.set(key, low);
        ids.push(low);
      }
      const up = addPiece({ kind: 'facade', material: facadeMat, storey: s, structural: false, dynamicMass: (isSteel ? 1.1 : 1.25) * (half / 2.75), pos: pos(z1 - 0.31), halfExtents: ext(isSteel ? 0.07 : 0.09, 0.3), flags: facadeFlagsPainted, nodeIds: [nA, nB], hasRebar: false, friction: 0.65, face });
      facadeUpper.set(key, up);
      ids.push(up);
      const girder = (axis === 'X' ? girderXBody : girderYBody).get(`${i},${j},${s}`) ?? -1;
      const edgeMid = axis === 'X' ? [cx + (gx[i] + gx[i + 1]) * 0.5, cy + gy[j]] : [cx + gx[i], cy + (gy[j] + gy[j + 1]) * 0.5];
      faces.push({ storey: s, x: edgeMid[0], y: edgeMid[1], normal: axis === 'X' ? [0, outSign] : [outSign, 0], facades: ids, girder });
    };
    for (let iy = 0; iy <= ny; iy++) {
      for (let ix = 0; ix < nx; ix++) {
        const below = present(ix, iy - 1, s), above = present(ix, iy, s);
        if (below === above) continue;
        const outSign: -1 | 1 = above ? -1 : 1; // the open side
        const oy = outSign < 0 ? iy - 1 : iy; // the open bay's row
        placeFacade('X', ix, iy, outSign, present(ix - 1, oy, s), present(ix + 1, oy, s));
      }
    }
    for (let ix = 0; ix <= nx; ix++) {
      for (let iy = 0; iy < ny; iy++) {
        const left = present(ix - 1, iy, s), right = present(ix, iy, s);
        if (left === right) continue;
        const outSign: -1 | 1 = right ? -1 : 1;
        const ox = outSign < 0 ? ix - 1 : ix;
        placeFacade('Y', ix, iy, outSign, present(ox, iy - 1, s), present(ox, iy + 1, s));
      }
    }

    // --- Pilasters at every outside corner (one bay of four standing) and re-entrant corner (three).
    for (let iy = 0; iy <= ny; iy++) {
      for (let ix = 0; ix <= nx; ix++) {
        const n = nodeBaysAt(ix, iy, s);
        if (n !== 1 && n !== 3) continue;
        // the diagonal toward the open side: for one bay standing, away from it; for three, toward the missing one
        let dx = 0, dy = 0;
        const quad: Array<[number, number, number, number]> = [[ix - 1, iy - 1, -1, -1], [ix, iy - 1, 1, -1], [ix - 1, iy, -1, 1], [ix, iy, 1, 1]];
        for (const [bx, by, sx, sy] of quad) {
          const p = present(bx, by, s);
          if (n === 1 && p) { dx = -sx; dy = -sy; }
          if (n === 3 && !p) { dx = sx; dy = sy; }
        }
        if (n === 1 && (dx === 0 || dy === 0)) continue;
        const bid = addPiece({ kind: 'facade', material: facadeMat, storey: s, structural: false, dynamicMass: 0.85, pos: [cx + gx[ix] + dx * facadeOff, cy + gy[iy] + dy * facadeOff, z0 + 1.8], halfExtents: [0.16, 0.16, 1.78], flags: facadeFlagsPainted, nodeIds: [nodeId(ix, iy, izTop)], hasRebar: false, friction: 0.65 });
        pilasters.push({ bodyId: bid, ix, iy, s });
      }
    }

    // --- Drywall partitions: one across about every `partitionEvery` bays, clear of the core.
    if (opts.partitionEvery > 0) {
      for (let bx = 0; bx < nx; bx++) {
        for (let by = 0; by < ny; by++) {
          if (!present(bx, by, s)) continue;
          if (core && s < core.top && Math.abs(bx + 0.5 - core.ix) < 1 && Math.abs(by + 0.5 - core.iy) < 1) continue;
          if (((bx * 7 + by * 5 + s * 3) % opts.partitionEvery) !== 0) continue;
          const alongX = (bx + by + s) % 2 === 0;
          const px = cx + (gx[bx] + gx[bx + 1]) * 0.5;
          const py = cy + (gy[by] + gy[by + 1]) * 0.5;
          const bid = addPiece({
            kind: 'partition', material: StructuralMaterialId.Drywall, storey: s, structural: false, dynamicMass: 0.6,
            pos: [px, py, z0 + 1.66], halfExtents: alongX ? [2.4, 0.07, 1.64] : [0.07, 2.4, 1.64], flags: BodyFlag.Partition,
            nodeIds: alongX ? [nodeId(bx, by, izTop), nodeId(bx + 1, by, izTop)] : [nodeId(bx, by, izTop), nodeId(bx, by + 1, izTop)],
            hasRebar: false, friction: 0.55,
          });
          partitionMeta.push({ bodyId: bid, storey: s, x: px, y: py });
        }
      }
    }
  }

  // -------------------------------------------------------------------------
  // Roofs: parapets on every roof edge above something lower, plant rooms, HVAC and the mast
  // -------------------------------------------------------------------------
  const roofUnitLinks: Array<{ bodyId: number; targets: number[]; material: StructuralMaterialId; maxF: number; maxM: number }> = [];
  const nearestSlab = (s: number, px: number, py: number, among?: Set<number>): number | undefined => {
    let best: number | undefined;
    let bestD2 = Infinity;
    for (const sl of storeySlabs[s] ?? []) {
      if (among && !among.has(sl.bodyId)) continue;
      const d2 = (sl.x - px) ** 2 + (sl.y - py) ** 2;
      if (d2 < bestD2) {
        bestD2 = d2;
        best = sl.bodyId;
      }
    }
    return best;
  };
  const roofSlabsOf = (bx: number, by: number): Set<number> => new Set(baySlabs.get(`${bx},${by},${hAt(bx, by) - 1}`) ?? []);

  // Parapet runs: consecutive bay edges on one line, one level, facing the same way.
  for (let L = 1; L <= storeys; L++) {
    const s = L - 1;
    const zRoof = L * H;
    // X runs (edges along x on line iy), facing -y (roof bay above the line) or +y
    for (let iy = 0; iy <= ny; iy++) {
      for (const outSign of [-1, 1] as const) {
        let ix = 0;
        while (ix < nx) {
          const roofRow = outSign < 0 ? iy : iy - 1;
          const openRow = outSign < 0 ? iy - 1 : iy;
          const isEdge = (x: number) => hAt(x, roofRow) === L && hAt(x, openRow) < L;
          if (!isEdge(ix)) { ix++; continue; }
          let end = ix;
          while (end + 1 < nx && isEdge(end + 1)) end++;
          // a true outside corner at an end: the roof turns there (nothing at this level beyond the end on either side)
          const convexLo = hAt(ix - 1, roofRow) < L && hAt(ix - 1, openRow) < L;
          const convexHi = hAt(end + 1, roofRow) < L && hAt(end + 1, openRow) < L;
          const lo = gx[ix] - (convexLo ? 0.24 : 0);
          const hi = gx[end + 1] + (convexHi ? 0.24 : 0);
          const py = cy + gy[iy] + outSign * 0.12;
          const px = cx + (lo + hi) * 0.5;
          const bid = addPiece({ kind: 'roof-unit', material: facadeMat, storey: s, structural: false, dynamicMass: 2.4 * ((hi - lo) / 12), pos: [px, py, zRoof + 0.48], halfExtents: [(hi - lo) * 0.5, 0.12, 0.46], flags: facadeFlagsPainted, nodeIds: [nodeId(ix, iy, L), nodeId(end + 1, iy, L)], hasRebar: false, face: outSign < 0 ? 0 : 2 });
          const targets = new Set<number>();
          for (const x of [ix, end]) {
            const t = nearestSlab(s, cx + (gx[x] + gx[x + 1]) * 0.5, py, roofSlabsOf(x, roofRow));
            if (t !== undefined) targets.add(t);
          }
          roofUnitLinks.push({ bodyId: bid, targets: [...targets], material: StructuralMaterialId.Concrete, maxF: 240, maxM: 100 });
          ix = end + 1;
        }
      }
    }
    // Y runs (edges along y on line ix), facing -x or +x; they stop short where an X run takes the corner
    for (let ix = 0; ix <= nx; ix++) {
      for (const outSign of [-1, 1] as const) {
        let iy = 0;
        while (iy < ny) {
          const roofCol = outSign < 0 ? ix : ix - 1;
          const openCol = outSign < 0 ? ix - 1 : ix;
          const isEdge = (y: number) => hAt(roofCol, y) === L && hAt(openCol, y) < L;
          if (!isEdge(iy)) { iy++; continue; }
          let end = iy;
          while (end + 1 < ny && isEdge(end + 1)) end++;
          // an inside corner at an end (this level carries on beyond it on the open side): the X run holds the corner
          const insideLo = hAt(openCol, iy - 1) >= L;
          const insideHi = hAt(openCol, end + 1) >= L;
          const lo = gy[iy] + (insideLo ? 0.24 : 0);
          const hi = gy[end + 1] - (insideHi ? 0.24 : 0);
          const px = cx + gx[ix] + outSign * 0.12;
          const py = cy + (lo + hi) * 0.5;
          const bid = addPiece({ kind: 'roof-unit', material: facadeMat, storey: s, structural: false, dynamicMass: 2.4 * ((hi - lo) / 12), pos: [px, py, zRoof + 0.48], halfExtents: [0.12, (hi - lo) * 0.5, 0.46], flags: facadeFlagsPainted, nodeIds: [nodeId(ix, iy, L), nodeId(ix, end + 1, L)], hasRebar: false, face: outSign < 0 ? 3 : 1 });
          const targets = new Set<number>();
          for (const y of [iy, end]) {
            const t = nearestSlab(s, px, cy + (gy[y] + gy[y + 1]) * 0.5, roofSlabsOf(roofCol, y));
            if (t !== undefined) targets.add(t);
          }
          roofUnitLinks.push({ bodyId: bid, targets: [...targets], material: StructuralMaterialId.Concrete, maxF: 240, maxM: 100 });
          iy = end + 1;
        }
      }
    }
  }

  // Plant rooms: a 4.8 m square, 3 m high room of the roof-unit walls and slab, 0.6 m in from the bay lines.
  const plantBays = (spec.plant ?? []).filter(([x, y]) => hAt(x, y) > 0);
  let mastBase: { id: number; x: number; y: number; z: number } | null = null;
  let capSlab = -1;
  if (core && core.top === storeys) {
    const kx = cx + gx[core.ix], ky = cy + gy[core.iy];
    for (const sl of storeySlabs[storeys - 1]) if (Math.abs(sl.x - kx) < 0.01 && Math.abs(sl.y - ky) < 0.01) capSlab = sl.bodyId;
  }
  for (const [bx, by] of plantBays) {
    const top = hAt(bx, by);
    const s = top - 1;
    const zRoof = top * H;
    const px = cx + (gx[bx] + gx[bx + 1]) * 0.5;
    const py = cy + (gy[by] + gy[by + 1]) * 0.5;
    const roofNodes = [nodeId(bx, by, top), nodeId(bx + 1, by, top), nodeId(bx, by + 1, top), nodeId(bx + 1, by + 1, top)];
    const R = 2.4;
    const walls: Array<{ pos: Vec3; half: Vec3; face: number }> = [
      { pos: [px, py - R + 0.18, zRoof + 1.35], half: [R, 0.18, 1.34], face: 0 },
      { pos: [px, py + R - 0.18, zRoof + 1.35], half: [R, 0.18, 1.34], face: 2 },
      { pos: [px - R + 0.18, py, zRoof + 1.35], half: [0.18, R - 0.36, 1.34], face: 3 },
      { pos: [px + R - 0.18, py, zRoof + 1.35], half: [0.18, R - 0.36, 1.34], face: 1 },
    ];
    const wallIds: number[] = [];
    const slabs = roofSlabsOf(bx, by);
    for (const w of walls) {
      const bid = addPiece({ kind: 'roof-unit', material: StructuralMaterialId.Concrete, storey: s, structural: false, dynamicMass: 4.5, pos: w.pos, halfExtents: w.half, flags: coreFlags, nodeIds: roofNodes, hasRebar: true, face: w.face });
      wallIds.push(bid);
      const t = nearestSlab(s, w.pos[0], w.pos[1], slabs);
      if (t !== undefined) roofUnitLinks.push({ bodyId: bid, targets: [t], material: StructuralMaterialId.Concrete, maxF: 400, maxM: 170 });
    }
    const roofId = addPiece({ kind: 'roof-unit', material: StructuralMaterialId.Concrete, storey: s, structural: false, dynamicMass: 7.5, pos: [px, py, zRoof + 2.82], halfExtents: [R + 0.05, R + 0.05, 0.12], flags: coreFlags, nodeIds: roofNodes, hasRebar: true });
    roofUnitLinks.push({ bodyId: roofId, targets: wallIds, material: StructuralMaterialId.Concrete, maxF: 380, maxM: 160 });
    if (top === storeys && !mastBase) mastBase = { id: roofId, x: px, y: py, z: zRoof + 2.94 };
  }

  // HVAC chillers: on the top roof's bays without a plant room, the first and the last.
  const topBays: Array<[number, number]> = [];
  for (let bx = 0; bx < nx; bx++) for (let by = 0; by < ny; by++) if (hAt(bx, by) === storeys && !plantBays.some(([x, y]) => x === bx && y === by)) topBays.push([bx, by]);
  const hvacBays = topBays.length > 1 ? [topBays[0], topBays[topBays.length - 1]] : topBays;
  for (const [bx, by] of hvacBays) {
    const px = cx + (gx[bx] + gx[bx + 1]) * 0.5;
    const py = cy + (gy[by] + gy[by + 1]) * 0.5;
    const bid = addPiece({ kind: 'roof-unit', material: StructuralMaterialId.Steel, storey: storeys - 1, structural: false, dynamicMass: 2.6, pos: [px, py, storeys * H + 0.85], halfExtents: [1.1, 0.8, 0.84], flags: BodyFlag.Steel, nodeIds: [nodeId(bx, by, storeys)], hasRebar: false });
    const t = nearestSlab(storeys - 1, px, py, roofSlabsOf(bx, by));
    if (t !== undefined) roofUnitLinks.push({ bodyId: bid, targets: [t], material: StructuralMaterialId.Steel, maxF: 280, maxM: 130 });
  }

  // The communications mast on a tall one (14 storeys up): on its top plant room, or its core cap.
  if (storeys >= 14) {
    let base = mastBase;
    if (!base && core && core.top === storeys) {
      const capId = capSlab >= 0 ? capSlab : undefined;
      if (capId !== undefined) base = { id: capId, x: cx + gx[core.ix], y: cy + gy[core.iy], z: storeys * H - 0.01 };
    }
    if (base) {
      const nid = core ? nodeId(core.ix, core.iy, Math.min(core.top, storeys)) : nodeId(0, 0, 0);
      const spire = addPiece({ kind: 'roof-unit', material: StructuralMaterialId.Steel, storey: storeys - 1, structural: false, dynamicMass: 1.2, pos: [base.x, base.y, base.z + 2.01], halfExtents: [0.18, 0.18, 2.0], flags: BodyFlag.Steel, nodeIds: [nid], hasRebar: false });
      roofUnitLinks.push({ bodyId: spire, targets: [base.id], material: StructuralMaterialId.Steel, maxF: 260, maxM: 120 });
    }
  }

  // -------------------------------------------------------------------------
  // GPU bonds, in the box builder's priority order (<= MAX_BODY_BONDS a body)
  // -------------------------------------------------------------------------
  const bonds: BondSpawn[] = [];
  const bodyToBonds: number[][] = Array.from({ length: bodies.length }, () => []);
  const pairSet = new Set<number>();
  const stride = Math.max(bodies.length, 1);
  function tryAddBond(a: number | undefined, b: number | undefined, cfg: { material: StructuralMaterialId; maxForce: number; maxMoment: number; ductile?: boolean; yieldRatio?: number; maxPlasticAngle?: number; worldAnchor?: Vec3 }): number {
    if (a === undefined || b === undefined || a === b || a < 0 || b < 0) return -1;
    if (bodyToBonds[a].length >= MAX_BODY_BONDS || bodyToBonds[b].length >= MAX_BODY_BONDS) return -1;
    const key = Math.min(a, b) * stride + Math.max(a, b);
    if (pairSet.has(key)) return -1;
    const pA = pieces[a].pos, pB = pieces[b].pos;
    const qA = pieceQuats[a], qB = pieceQuats[b];
    const wa: Vec3 = cfg.worldAnchor ?? [(pA[0] + pB[0]) * 0.5, (pA[1] + pB[1]) * 0.5, (pA[2] + pB[2]) * 0.5];
    const bondId = bonds.length;
    bonds.push({
      bodyA: a,
      bodyB: b,
      anchorA: rotateVecByInvQuat([wa[0] - pA[0], wa[1] - pA[1], wa[2] - pA[2]], qA),
      anchorB: rotateVecByInvQuat([wa[0] - pB[0], wa[1] - pB[1], wa[2] - pB[2]], qB),
      relQuat: quatMul(quatConj(qA), qB),
      axisLocal: rotateVecByInvQuat(normalize3([pB[0] - pA[0], pB[1] - pA[1], pB[2] - pA[2]]), qA),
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

  /** The core wall a beam running into the core node from `side` meets. */
  const coreWallFacing = (side: 'W' | 'E' | 'S' | 'N', s: number) => coreBody.get(`${side},${s}`);

  // Priority 1: column and core splices, the core box, girders to their columns or the core
  for (let s = 0; s < storeys; s++) {
    const z1 = (s + 1) * H;
    if (s + 1 < storeys) {
      for (let iy = 0; iy <= ny; iy++) {
        for (let ix = 0; ix <= nx; ix++) {
          const cA = colBody.get(`${ix},${iy},${s}`);
          const cB = colBody.get(`${ix},${iy},${s + 1}`);
          if (cA !== undefined && cB !== undefined) tryAddBond(cA, cB, { ...FRAME_BOND, worldAnchor: [cx + gx[ix], cy + gy[iy], z1 - 0.13] });
          else if (cB !== undefined && core && core.ix === ix && core.iy === iy) {
            // a column carrying on above the core's top stands on the shaft's walls
            for (const t of coreTags) tryAddBond(coreBody.get(`${t},${s}`), cB, CORE_FRAME_BOND);
          }
        }
      }
      for (const tag of coreTags) {
        const wA = coreBody.get(`${tag},${s}`);
        const wB = coreBody.get(`${tag},${s + 1}`);
        if (wA !== undefined && wB !== undefined) tryAddBond(wA, wB, { ...CORE_WALL_BOND, worldAnchor: [pieces[wA].pos[0], pieces[wA].pos[1], z1 - 0.13] });
      }
    }
    for (const [a, b] of [['S', 'W'], ['S', 'E'], ['N', 'W'], ['N', 'E']] as const) tryAddBond(coreBody.get(`${a},${s}`), coreBody.get(`${b},${s}`), CORE_WALL_BOND);

    for (let iy = 0; iy <= ny; iy++) {
      for (let ix = 0; ix < nx; ix++) {
        const g = girderXBody.get(`${ix},${iy},${s}`);
        if (g === undefined) continue;
        const l = colBody.get(`${ix},${iy},${s}`);
        const r = colBody.get(`${ix + 1},${iy},${s}`);
        if (l !== undefined) tryAddBond(l, g, FRAME_BOND);
        else if (coreAt(ix, iy, s)) tryAddBond(coreWallFacing('E', s), g, CORE_FRAME_BOND);
        if (r !== undefined) tryAddBond(r, g, FRAME_BOND);
        else if (coreAt(ix + 1, iy, s)) tryAddBond(coreWallFacing('W', s), g, CORE_FRAME_BOND);
      }
    }
    for (let ix = 0; ix <= nx; ix++) {
      for (let iy = 0; iy < ny; iy++) {
        const g = girderYBody.get(`${ix},${iy},${s}`);
        if (g === undefined) continue;
        const b = colBody.get(`${ix},${iy},${s}`);
        const t = colBody.get(`${ix},${iy + 1},${s}`);
        if (b !== undefined) tryAddBond(b, g, FRAME_BOND);
        else if (coreAt(ix, iy, s)) tryAddBond(coreWallFacing('N', s), g, CORE_FRAME_BOND);
        if (t !== undefined) tryAddBond(t, g, FRAME_BOND);
        else if (coreAt(ix, iy + 1, s)) tryAddBond(coreWallFacing('S', s), g, CORE_FRAME_BOND);
      }
    }
  }

  // Priority 2: slabs to their beams (or columns, or the core) and to the slabs they touch
  for (let s = 0; s < storeys; s++) {
    const slabs = storeySlabs[s];
    for (const a of slabs) for (const sup of a.supportTargets) tryAddBond(a.bodyId, sup, SLAB_SUPPORT_BOND);
  }
  // (roof units take their slab before the slabs fill up with slab-to-slab ties)
  for (const rl of roofUnitLinks) {
    const cfg = { material: rl.material, maxForce: rl.maxF, maxMoment: rl.maxM, ductile: rl.material === StructuralMaterialId.Steel };
    let made = 0;
    for (const t of rl.targets) if (tryAddBond(rl.bodyId, t, cfg) >= 0) made++;
    if (made === 0) {
      // every chosen support was full: take the nearest roof slab under it that still has room
      const p = pieces[rl.bodyId];
      const under = (storeySlabs[p.storey] ?? [])
        .filter((sl) => Math.abs(sl.x - p.pos[0]) <= sl.hx + p.halfExtents[0] + 0.3 && Math.abs(sl.y - p.pos[1]) <= sl.hy + p.halfExtents[1] + 0.3)
        .sort((a, b) => (a.x - p.pos[0]) ** 2 + (a.y - p.pos[1]) ** 2 - ((b.x - p.pos[0]) ** 2 + (b.y - p.pos[1]) ** 2));
      for (const sl of under) if (tryAddBond(rl.bodyId, sl.bodyId, cfg) >= 0) break;
    }
  }

  for (let s = 0; s < storeys; s++) {
    const slabs = storeySlabs[s];
    for (let i = 0; i < slabs.length; i++) {
      const a = slabs[i];
      for (let j = i + 1; j < slabs.length; j++) {
        const b = slabs[j];
        const dx = Math.abs(a.x - b.x) - (a.hx + b.hx);
        const dy = Math.abs(a.y - b.y) - (a.hy + b.hy);
        if ((dx < 0.12 && dy < -0.5) || (dy < 0.12 && dx < -0.5)) tryAddBond(a.bodyId, b.bodyId, SLAB_SLAB_BOND);
      }
    }
  }

  // Priority 3: stairs, facades, pilasters, roof units
  for (const sl of stairLinks) for (const t of sl.targets) tryAddBond(sl.bodyId, t, STAIR_BOND);
  for (const [key, up] of facadeUpper) {
    const [axis, si, sj, ss] = key.split(',');
    const i = +si, j = +sj, s = +ss;
    const gMap = axis === 'X' ? girderXBody : girderYBody;
    const gCur = gMap.get(`${i},${j},${s}`);
    if (gCur !== undefined) tryAddBond(up, gCur, FACADE_BOND);
    else {
      // a flat-plate edge has no beam: the head band hangs off the edge columns
      const [a, b] = axis === 'X' ? [`${i},${j}`, `${i + 1},${j}`] : [`${i},${j}`, `${i},${j + 1}`];
      tryAddBond(up, colBody.get(`${a},${s}`), FACADE_BOND);
      tryAddBond(up, colBody.get(`${b},${s}`), FACADE_BOND);
    }
    const low = facadeLower.get(key);
    if (low !== undefined) {
      const gPrev = s > 0 ? gMap.get(`${i},${j},${s - 1}`) : undefined;
      if (gPrev !== undefined) tryAddBond(low, gPrev, FACADE_BOND);
      else {
        const [a, b] = axis === 'X' ? [`${i},${j}`, `${i + 1},${j}`] : [`${i},${j}`, `${i},${j + 1}`];
        tryAddBond(low, colBody.get(`${a},${s}`), FACADE_BOND);
        tryAddBond(low, colBody.get(`${b},${s}`), FACADE_BOND);
      }
    }
  }
  for (const p of pilasters) tryAddBond(p.bodyId, colBody.get(`${p.ix},${p.iy},${p.s}`), FACADE_BOND);
  // Priority 4: partitions to the nearest ceiling and floor slabs
  for (const pm of partitionMeta) {
    tryAddBond(pm.bodyId, nearestSlab(pm.storey, pm.x, pm.y), PARTITION_BOND);
    if (pm.storey > 0) tryAddBond(pm.bodyId, nearestSlab(pm.storey - 1, pm.x, pm.y), PARTITION_BOND);
  }

  for (const el of elements) if (el.bodyId >= 0) el.bondIds = [...bodyToBonds[el.bodyId]];

  return {
    storeys,
    storeyHeight: H,
    footprint: [nx * B, ny * B],
    center: [cx, cy],
    bodies,
    bonds,
    pieces,
    nodes,
    elements,
    bodyToBonds,
    totalMass,
    nodesPerFloor: NPF,
    faces,
    bayHeights: { nx, ny, h: [...hmap] },
  };
}
