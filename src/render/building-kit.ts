// The precast building kit (.zstack/building-kit/contract.md and contract-cw.md): which kit mesh
// each physics piece wears, how it is turned to face out of its building, and how a kit vertex
// lands on the piece's live box. Pure logic, no GPU: kit-meshes.ts draws it, building-kit-glb.ts
// reads the meshes from precast-kit.glb, building-kit-stub.ts makes stand-ins in code.

import type { HeroElementKind } from '../physics/types.ts';

export type Vec3 = [number, number, number];

/** How a kit mesh's axis is fitted to a piece: stretched to the piece's half extent, or kept in metres. */
export type FitMode = 'scale' | 'metres';

export interface KitNodeSpec {
  name: KitMeshName;
  /** Nominal half extents (m): the box the mesh fills, divided out before the piece's own are applied. */
  nominal: Vec3;
  xy: FitMode;
  z: FitMode;
  /** Hard triangle cap from the contract. */
  budget: number;
}

/** The nodes precast-kit.glb holds: the 15 of contract.md, then the 2 curtain-wall parts of contract-cw.md. */
export const KIT_NODE_NAMES = [
  'facade_sill',
  'facade_sill_ground',
  'facade_head',
  'facade_pilaster',
  'parapet',
  'column',
  'girder',
  'slab',
  'slab_ceiling',
  'desk_cluster',
  'core_wall',
  'partition',
  'plant_wall',
  'hvac',
  'mast',
  'cw_head',
  'cw_pilaster',
] as const;
export type KitNodeName = (typeof KIT_NODE_NAMES)[number];

/**
 * The precast pier the renderer draws in the open strips beside punched windows (see
 * punchedPierSpans). It is made in code, not modelled, and is not part of the GLB.
 */
export const WINDOW_PIER = 'window_pier';
/** Every mesh the kit look draws: the GLB's nodes and the window pier. */
export type KitMeshName = KitNodeName | typeof WINDOW_PIER;

export const KIT_NODES: Record<KitMeshName, KitNodeSpec> = {
  facade_sill: { name: 'facade_sill', nominal: [2.75, 0.09, 0.47], xy: 'scale', z: 'scale', budget: 400 },
  facade_sill_ground: { name: 'facade_sill_ground', nominal: [2.75, 0.09, 0.47], xy: 'scale', z: 'scale', budget: 400 },
  facade_head: { name: 'facade_head', nominal: [2.75, 0.09, 0.3], xy: 'scale', z: 'scale', budget: 300 },
  facade_pilaster: { name: 'facade_pilaster', nominal: [0.16, 0.16, 1.78], xy: 'scale', z: 'scale', budget: 200 },
  parapet: { name: 'parapet', nominal: [3.0, 0.12, 0.46], xy: 'scale', z: 'scale', budget: 200 },
  column: { name: 'column', nominal: [0.225, 0.225, 1.665], xy: 'scale', z: 'scale', budget: 150 },
  girder: { name: 'girder', nominal: [2.76, 0.15, 0.22], xy: 'scale', z: 'scale', budget: 100 },
  slab: { name: 'slab', nominal: [1.5, 1.5, 0.12], xy: 'scale', z: 'metres', budget: 200 },
  slab_ceiling: { name: 'slab_ceiling', nominal: [1.5, 1.5, 1], xy: 'scale', z: 'metres', budget: 1200 },
  desk_cluster: { name: 'desk_cluster', nominal: [1, 1, 1], xy: 'metres', z: 'metres', budget: 2500 },
  core_wall: { name: 'core_wall', nominal: [1.585, 0.19, 1.665], xy: 'scale', z: 'scale', budget: 150 },
  partition: { name: 'partition', nominal: [2.5, 0.07, 1.64], xy: 'scale', z: 'scale', budget: 100 },
  plant_wall: { name: 'plant_wall', nominal: [3.0, 0.18, 1.34], xy: 'scale', z: 'scale', budget: 600 },
  hvac: { name: 'hvac', nominal: [1.1, 0.8, 0.84], xy: 'scale', z: 'scale', budget: 800 },
  mast: { name: 'mast', nominal: [0.18, 0.18, 2.0], xy: 'scale', z: 'scale', budget: 400 },
  cw_head: { name: 'cw_head', nominal: [2.75, 0.07, 0.3], xy: 'scale', z: 'scale', budget: 250 },
  cw_pilaster: { name: 'cw_pilaster', nominal: [0.16, 0.16, 1.78], xy: 'scale', z: 'scale', budget: 160 },
  // (in the sill's own frame, in metres: it is drawn only while the sill stands, at its rest size)
  window_pier: { name: 'window_pier', nominal: [1, 1, 1], xy: 'metres', z: 'metres', budget: 200 },
};

/** The material names the contracts allow, in the order of the per-vertex slot id the shader reads. */
export const KIT_MATERIALS = [
  'precast',
  'sealant',
  'concrete_cast',
  'steel',
  'drywall',
  'ceiling',
  'plant_metal',
  'louvre',
  'wood',
  'aluminium',
  'spandrel_glass',
  // the pre-broken fragments (precast-fragments.glb): broken concrete faces and rebar stubs
  'fracture',
  'rebar',
] as const;
export type KitMaterialName = (typeof KIT_MATERIALS)[number];

/** Long walls are authored long along X with their outward face to -Y: they are turned to face out. */
const FACING: ReadonlySet<KitNodeName> = new Set<KitNodeName>([
  'facade_sill', 'facade_sill_ground', 'facade_head', 'cw_head', 'parapet', 'core_wall', 'partition', 'plant_wall',
]);

export interface KitPieceInput {
  kind: HeroElementKind;
  storey: number;
  halfExtents: readonly [number, number, number];
  pos: readonly [number, number, number];
  /** The way a wall piece faces out, in quarter turns (a height-map building sets it: see HeroPieceMeta.face). */
  face?: number;
}

/** How a building is drawn: the city is pale precast, with a few steel-frame buildings kept as glass towers. */
export interface KitBuildingInfo {
  center: readonly [number, number];
  storeys: number;
  /** A glass tower (glass-towers.ts): its head bands and corner mullions are the curtain-wall parts. */
  glassTower: boolean;
  /** Punched windows (rc-concrete with a former brick tone): a precast pier fills the strips beside each window. */
  punched: boolean;
  /** A height-map building's storeys on each bay (HeroBuildingData.bayHeights): which slabs are roofs. */
  bays?: { nx: number; ny: number; h: readonly number[] };
}

/** The storeys standing on the bay under (x, y), or the building's own storeys for a box. */
export function storeysAt(building: KitBuildingInfo, x: number, y: number): number {
  const b = building.bays;
  if (!b) return building.storeys;
  const bx = Math.min(b.nx - 1, Math.max(0, Math.floor((x - building.center[0]) / (BAY_HALF * 2) + b.nx * 0.5)));
  const by = Math.min(b.ny - 1, Math.max(0, Math.floor((y - building.center[1]) / (BAY_HALF * 2) + b.ny * 0.5)));
  return b.h[bx * b.ny + by];
}

export interface KitAssignment {
  node: KitNodeName | null;
  /** Quarter turns about Z, kit frame to piece frame: 0 face -Y, 1 face +X, 2 face +Y, 3 face -X. */
  quarter: number;
  /** A suspended ceiling hangs below it while it stands. */
  ceiling: boolean;
  /** A desk cluster sits on it while it stands. */
  desks: boolean;
  /** Window piers stand on it while it stands (a sill panel of a punched-window building). */
  piers: boolean;
  /**
   * Metres added to each end of the piece's long axis while it stands (drawing only; the solver's
   * box is unchanged): facade panels widen to leave the kit's 90 mm reveal at each 6 m grid line,
   * and the short east-west parapet runs reach the corner, closing the coping notch.
   */
  extend: number;
}

/** District bays are 6 m (district-v2.ts BAY_SPACING); the kit's panels read best with a 90 mm reveal between them. */
export const BAY_HALF = 3.0;
const PANEL_REVEAL = 0.09;
/** A height-map building's panels are drawn this much longer at each end: a full bay's reveal. */
export const HEIGHTMAP_PANEL_EXTEND = BAY_HALF - 2.75 - PANEL_REVEAL / 2;
/** And a panel end at a re-entrant corner stops this far further in (m), so drawn it meets the corner pilaster. */
export const HEIGHTMAP_CORNER_SETBACK = 0.25 + HEIGHTMAP_PANEL_EXTEND;
/** East-west parapet runs stop 0.12 m short of the corner, and the north-south runs sit 0.24 m thick outside it. */
const PARAPET_CORNER = 0.36;

/**
 * The kit mesh a piece wears, told apart by its kind and its half extents (district-v2.ts makes
 * every piece), and how it is turned: a long wall runs along the piece's long axis with its outward
 * face away from the building's centre.
 */
export function classifyKitPiece(piece: KitPieceInput, building: KitBuildingInfo): KitAssignment {
  const [hx, hy, hz] = piece.halfExtents;
  const long = Math.max(hx, hy);
  const thin = Math.min(hx, hy);
  let node: KitNodeName | null = null;
  let ceiling = false;
  let desks = false;
  switch (piece.kind) {
    case 'steel-column':
      node = 'column';
      break;
    case 'steel-girder':
      node = 'girder';
      break;
    case 'core-wall':
      node = 'core_wall';
      break;
    case 'core-stair':
      node = 'slab';
      break;
    case 'partition':
      node = 'partition';
      break;
    case 'slab':
      node = 'slab';
      ceiling = true;
      // (no desks on the roof, nor on a strip too narrow for the 1.39 x 1.54 m cluster, turned either way)
      desks = piece.storey < storeysAt(building, piece.pos[0], piece.pos[1]) - 1 && thin >= 0.9;
      break;
    case 'facade':
      if (long < 0.3 && hz > 1.0) node = building.glassTower ? 'cw_pilaster' : 'facade_pilaster';
      else if (hz >= 0.4) node = piece.storey === 0 ? 'facade_sill_ground' : 'facade_sill';
      else node = building.glassTower ? 'cw_head' : 'facade_head';
      break;
    case 'roof-unit':
      if (hz < 0.2) node = 'slab';
      else if (hz > 1.8 && long < 0.3) node = 'mast';
      else if (hz > 1.0 && thin < 0.25) node = 'plant_wall';
      else if (thin >= 0.5) node = 'hvac';
      else if (thin < 0.2 && hz < 0.6) node = 'parapet';
      break;
  }
  let extend = 0;
  const panel = node === 'facade_sill' || node === 'facade_sill_ground' || node === 'facade_head' || node === 'cw_head';
  if (piece.face !== undefined) {
    // a height-map building sizes its own parapet runs to close their corners, and its panels as a
    // full bay's (2.75 m half) with any end at a re-entrant corner set back by HEIGHTMAP_CORNER_SETBACK
    if (panel) extend = HEIGHTMAP_PANEL_EXTEND;
  } else if (panel) {
    extend = Math.max(0, BAY_HALF - long - PANEL_REVEAL / 2);
  } else if (node === 'parapet' && hy > hx) {
    extend = PARAPET_CORNER;
  }
  let quarter = 0;
  if (node && FACING.has(node) && piece.face !== undefined) {
    quarter = piece.face & 3;
  } else if (node && FACING.has(node)) {
    const alongX = hx >= hy;
    const out = alongX ? piece.pos[1] - building.center[1] : piece.pos[0] - building.center[0];
    quarter = alongX ? (out > 0 ? 2 : 0) : out > 0 ? 1 : 3;
  } else if (node === 'girder' || node === 'hvac') {
    // (authored long along X: a piece long along Y takes a quarter turn)
    quarter = hy > hx ? 1 : 0;
  }
  const piers = building.punched && (node === 'facade_sill' || node === 'facade_sill_ground');
  return { node, quarter, ceiling, desks, piers, extend };
}

/** Turn (x, y) by `quarter` quarter turns anticlockwise about Z. */
export function turnQuarter(x: number, y: number, quarter: number): [number, number] {
  switch (quarter & 3) {
    case 1:
      return [-y, x];
    case 2:
      return [-x, -y];
    case 3:
      return [y, -x];
    default:
      return [x, y];
  }
}

/**
 * Where kit vertex `v` of a mesh with `spec` lands in a piece's own frame (half extents `h`, turned
 * `quarter`): divided by the nominal half extents, turned, and multiplied by the piece's (the
 * contract's rule, as vehicle-meshes.ts does for car parts). An axis in metres is not stretched.
 * The vertex shader in kit-meshes.ts does the same; this is the reference the tests check.
 */
export function kitToPiece(v: Vec3, spec: KitNodeSpec, quarter: number, h: Vec3): Vec3 {
  const [n0, n1, n2] = spec.nominal;
  const ux = spec.xy === 'scale' ? v[0] / n0 : v[0];
  const uy = spec.xy === 'scale' ? v[1] / n1 : v[1];
  const [rx, ry] = turnQuarter(ux, uy, quarter);
  return [
    spec.xy === 'scale' ? rx * h[0] : rx,
    spec.xy === 'scale' ? ry * h[1] : ry,
    spec.z === 'scale' ? (v[2] / n2) * h[2] : v[2],
  ];
}

/**
 * The punched windows of district-v2.ts (buildDistrictPanes): two panes per 6 m bay at +-1.1 m
 * from the bay's centre, each 0.94 m half wide, set between the sill panel's top and the head
 * band's foot. That leaves open strips of the bay with no glass and no panel: one at the bay's
 * centre and one at each end. These are those strips along a sill's long axis (m from its centre,
 * positive half; the pier mirrors them), reaching the end of the sill as drawn while it stands.
 */
export const PUNCHED_PANE_CENTRE = 1.1;
export const PUNCHED_PANE_HALF_WIDTH = 0.94;
export function punchedPierSpans(sillHalfLength: number, extend: number): [number, number][] {
  const inner = PUNCHED_PANE_CENTRE - PUNCHED_PANE_HALF_WIDTH;
  const outer = PUNCHED_PANE_CENTRE + PUNCHED_PANE_HALF_WIDTH;
  return [
    [0, inner],
    [outer, sillHalfLength + extend],
  ];
}

/**
 * The pier's height (m) from the sill's top to the head band's foot. district-v2.ts sets the sill
 * 0.02 m above its floor and the head band 0.01 m below the next.
 */
export function punchedPierHeight(storeyHeight: number, sillHalfZ: number, headHalfZ: number): number {
  return storeyHeight - 2 * sillHalfZ - 2 * headHalfZ - 0.03;
}

// ---------------------------------------------------------------------------
// Kit geometry: what the GLB holds, or the stand-ins of building-kit-stub.ts
// ---------------------------------------------------------------------------

export interface KitGeometryData {
  positions: Float32Array;
  normals: Float32Array;
  /** UV0 in metres. */
  uvs: Float32Array;
  /** COLOR_0: R ambient occlusion, G edge wear, B grime. */
  colors: Float32Array;
  /** Per-vertex index into KIT_MATERIALS. */
  materials: Float32Array;
  /** Index buffer, or null for a non-indexed soup. */
  index: Uint32Array | null;
}

export interface KitSet {
  nodes: Partial<Record<KitMeshName, KitGeometryData>>;
  /** Triangles per node, to check against the contract's budgets. */
  triangles: Partial<Record<KitMeshName, number>>;
  /** Where each node came from: the GLB, or a stand-in made in code. */
  from: Partial<Record<KitMeshName, 'glb' | 'stub'>>;
}

export function triangleCount(d: KitGeometryData): number {
  return (d.index ? d.index.length : d.positions.length / 3) / 3;
}

// ---------------------------------------------------------------------------
// The distance fallback
// ---------------------------------------------------------------------------

/** Past this distance (m) from the camera a piece is drawn as its textured box instead of its kit mesh. */
export const KIT_DISTANCE = 110;
/** Ceilings and desks are drawn only this near (m), and only while their slab stands. */
export const KIT_DRESSING_DISTANCE = 60;
/** How far (m) beyond the cut a piece's rest place may lie and still be listed: it may have fallen nearer. */
export const KIT_LIST_MARGIN = 40;
/** The camera moves this far (m), or turns this far (degrees), before the instance lists are rebuilt. */
export const KIT_RELIST_STEP = 6;
export const KIT_RELIST_TURN = 7;

/**
 * Which mesh draws a building piece this frame. The kit mesh draws it while it is listed (its rest
 * place within reach, listKitInstances), an intact box (not a fracture chunk) and within
 * `kitDistance` of the eye; the textured box draws it otherwise. The box and kit shaders make
 * exactly this test against the same eye, so a piece is never drawn twice or not at all.
 */
export function drawnBy(piece: { listed: boolean; fractured: boolean; distance: number }, kitDistance = KIT_DISTANCE): 'kit' | 'box' {
  return piece.listed && !piece.fractured && piece.distance <= kitDistance ? 'kit' : 'box';
}

/**
 * A view cone to cull the lists with: the eye, the unit view direction, and the cosine of the
 * half angle that holds the whole (widened) view. A piece outside it is not listed, so its box
 * draws it: off screen that costs nothing, and its shadow is the box's.
 */
export interface KitViewCone {
  eye: readonly [number, number, number];
  forward: readonly [number, number, number];
  cosHalfAngle: number;
}

/** The view is widened by this much (degrees) and each piece taken as a sphere this big (m), so a turn of the camera between relists shows no boxes. */
export const KIT_CULL_MARGIN = { degrees: 14, radius: 4 } as const;

/**
 * The list entries (indices into `bodies`) whose rest place (xyz per body in `rest`) is within
 * `reach` of the eye and, given a `cone`, inside it (as a sphere of KIT_CULL_MARGIN.radius).
 */
export function listKitInstances(bodies: Int32Array, rest: Float32Array, eye: readonly [number, number, number], reach: number, cone?: KitViewCone): number[] {
  const out: number[] = [];
  const r2 = reach * reach;
  const sinHalf = cone ? Math.sqrt(Math.max(0, 1 - cone.cosHalfAngle * cone.cosHalfAngle)) : 0;
  for (let i = 0; i < bodies.length; i++) {
    const b = bodies[i] * 3;
    const dx = rest[b] - eye[0], dy = rest[b + 1] - eye[1], dz = rest[b + 2] - eye[2];
    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 > r2) continue;
    if (cone) {
      // Inside the cone, or within the margin radius of its surface (a sphere-cone test).
      const along = dx * cone.forward[0] + dy * cone.forward[1] + dz * cone.forward[2];
      const across = Math.sqrt(Math.max(0, d2 - along * along));
      const outside = across * cone.cosHalfAngle - along * sinHalf;
      if (outside > KIT_CULL_MARGIN.radius && d2 > KIT_CULL_MARGIN.radius * KIT_CULL_MARGIN.radius) continue;
    }
    out.push(i);
  }
  return out;
}

/** The cone that holds a perspective camera's whole view (vertical fov and aspect), widened by the margin. */
export function viewConeHalfAngle(fovDegrees: number, aspect: number): number {
  const t = Math.tan((fovDegrees * Math.PI) / 360);
  const corner = Math.atan(Math.hypot(t, t * aspect));
  return corner + (KIT_CULL_MARGIN.degrees * Math.PI) / 180;
}
