// The authored kit fragments as physics shapes, and which building piece breaks into which set.
//
// Every fragment of fragment-layout.ts becomes one hull template per quarter turn (the four ways a
// kit wall can face out of its building), appended after the random Voronoi hulls, so a fragment
// body at rest has the identity orientation and world-axis half extents like every other body (the
// support and attachment rules read bodies as boxes). A body of shape `shapeId` is fragment
// `fragment` of `node` turned `quarter`, centred `com` in its piece's frame at nominal size; on a
// piece of half extents h each axis is stretched by k = h / (the nominal turned), as the kit mesh is.

import { buildFragmentCell, buildHullLibrary, packHullTemplates } from '../physics/shapes.ts';
import { StructuralMaterialId, type ConvexHullTemplate, type HeroPieceMeta, type PackedHullLibrary } from '../physics/types.ts';
import { classifyKitPiece, turnQuarter, type KitNodeName } from '../render/building-kit.ts';
import { pickGlassTowers } from '../render/glass-towers.ts';
import { FRAGMENT_LAYOUTS, FRAGMENT_NODES, isFragmentNode, layoutLeaves, type FragmentNode, type Plane4, type Vec3 } from './fragment-layout.ts';

/** The random Voronoi hulls kept for loose rubble and the grid fracture (ids 1..12, as before). */
export const GENERIC_HULL_COUNT = 12;

export interface KitFragmentShape {
  shapeId: number;
  node: FragmentNode;
  /** Index among the node's fragments (layoutLeaves order). */
  fragment: number;
  quarter: number;
  /** Centre of mass in the piece's frame at nominal size (m). */
  com: Vec3;
  /** Half extents about `com` in the piece's frame at nominal size (m). */
  half: Vec3;
  /** Share of the part's volume. */
  share: number;
}

export interface KitHullLibrary {
  hulls: PackedHullLibrary;
  /** Indexed by shapeId - GENERIC_HULL_COUNT - 1. */
  shapes: KitFragmentShape[];
  /** Per node, per quarter turn: the shapes of its fragments in order. */
  sets: Record<FragmentNode, KitFragmentShape[][]>;
}

/** The nominal half extents turned a quarter (the long axis to Y on odd turns). */
export function turnedNominal(nominal: Vec3, quarter: number): Vec3 {
  return quarter & 1 ? [nominal[1], nominal[0], nominal[2]] : [nominal[0], nominal[1], nominal[2]];
}

function turnPlane(p: Plane4, quarter: number): Plane4 {
  const [x, y] = turnQuarter(p[0], p[1], quarter);
  return [x, y, p[2], p[3]];
}

let cached: KitHullLibrary | null = null;

/** The random hulls then every kit fragment, once per quarter turn. Deterministic; built once. */
export function buildKitHullLibrary(): KitHullLibrary {
  if (cached) return cached;
  const generic = buildHullLibrary(GENERIC_HULL_COUNT, 42);
  const templates: ConvexHullTemplate[] = [...generic.templates];
  const shapes: KitFragmentShape[] = [];
  const sets = {} as Record<FragmentNode, KitFragmentShape[][]>;
  for (const node of FRAGMENT_NODES) {
    const layout = FRAGMENT_LAYOUTS[node];
    const leaves = layoutLeaves(layout);
    const total = 8 * layout.nominal[0] * layout.nominal[1] * layout.nominal[2];
    sets[node] = [];
    for (let quarter = 0; quarter < 4; quarter++) {
      const set: KitFragmentShape[] = [];
      leaves.forEach((leaf, fragment) => {
        const id = templates.length + 1;
        const cell = buildFragmentCell(id, turnedNominal(layout.nominal, quarter), leaf.planes.map((p) => turnPlane(p, quarter)));
        templates.push(cell.template);
        const shape: KitFragmentShape = { shapeId: id, node, fragment, quarter, com: cell.com, half: cell.half, share: cell.volume / total };
        shapes.push(shape);
        set.push(shape);
      });
      sets[node].push(set);
    }
  }
  cached = { hulls: packHullTemplates(templates, GENERIC_HULL_COUNT), shapes, sets };
  return cached;
}

/** The fragment shape a body of `shapeId` is, or null for a box or a random hull. */
export function kitFragmentShape(lib: KitHullLibrary, shapeId: number): KitFragmentShape | null {
  return lib.shapes[shapeId - GENERIC_HULL_COUNT - 1] ?? null;
}

/** One building, as world-v2.ts's district entry describes it. */
export interface KitFragmentBuilding {
  bodyOffset: number;
  bodyCount: number;
  spec: { id: number; archetype: string; storeys: number; facadeTone: number };
  data: { center: readonly [number, number]; storeys: number; pieces: readonly HeroPieceMeta[]; bayHeights?: { nx: number; ny: number; h: readonly number[] } };
}

/** district-v2.ts BRICK_TONE_START, as kit-meshes.ts reads it: punched windows from tone 3 up. */
const PUNCHED_TONE_START = 3;

/** Per body: the fragment node it breaks into (index into FRAGMENT_NODES, -1 none) and its quarter turn. */
export interface KitFragmentAssignment {
  node: Int8Array;
  quarter: Uint8Array;
}

/**
 * Which bodies break into authored fragments: every piece the kit draws as a precast panel,
 * pilaster, slab, cased concrete column or core wall (building-kit.ts classifyKitPiece, with the
 * same glass towers the renderer picks). Steel columns and girders, curtain wall, partitions and
 * roof plant keep the grid fracture or none.
 */
export function assignKitFragments(buildings: readonly KitFragmentBuilding[], seed: number, bodyCount: number): KitFragmentAssignment {
  const node = new Int8Array(bodyCount).fill(-1);
  const quarter = new Uint8Array(bodyCount);
  const towers = pickGlassTowers(buildings.map((b) => ({ ...b.spec, center: b.data.center })), seed);
  for (const b of buildings) {
    const info = {
      center: b.data.center,
      storeys: b.data.storeys,
      glassTower: towers.has(b.spec.id),
      punched: b.spec.archetype === 'rc-concrete' && b.spec.facadeTone >= PUNCHED_TONE_START,
      bays: b.data.bayHeights,
    };
    for (let local = 0; local < b.bodyCount && local < b.data.pieces.length; local++) {
      const body = b.bodyOffset + local;
      if (body >= bodyCount) break;
      const piece = b.data.pieces[local];
      if (piece.kind === 'core-stair' || piece.kind === 'roof-unit') continue;
      const a = classifyKitPiece(piece, info);
      const name: KitNodeName | null = a.node;
      if (!isFragmentNode(name)) continue;
      if (name === 'column' && piece.material !== StructuralMaterialId.Concrete) continue;
      node[body] = FRAGMENT_NODES.indexOf(name);
      quarter[body] = a.quarter & 3;
    }
  }
  return { node, quarter };
}
