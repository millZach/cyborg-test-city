// The authored break-up of each concrete kit part: how a precast panel, slab, column or core wall
// comes apart. One source for both sides: the physics builds a convex hull template from each
// fragment's planes (physics/shapes.ts buildFragmentCell), and the forge Blender script
// (building-kit/build_fragments.py, fed by tools/fragment-layout-json.mjs) cuts the kit mesh along
// the same planes, made jagged, with a `fracture` material and rebar stubs on the broken faces.
//
// Each layout is a binary space partition of the part's nominal box (building-kit.ts KIT_NODES), in
// the kit's own frame: long along X, outward face to -Y, Z up, metres at nominal size. A cut is a
// plane through `at` with normal `n`; `below` is the side n.(x - at) <= 0. The leaves, taken below
// first, are the fragments, so the cells tile the box exactly. Sizes follow how the members fail:
// a precast panel cracks into a few large pieces, a slab into plates, a column and a pilaster
// spall at their ends around a long core, a core wall shears into blocks.

export type Vec3 = [number, number, number];
/** A half-space n.x <= d with |n| = 1. */
export type Plane4 = [number, number, number, number];

export interface BspCut {
  n: Vec3;
  at: Vec3;
  below: BspCut | null;
  above: BspCut | null;
}

/** The kit nodes that break into authored fragments. */
export const FRAGMENT_NODES = [
  'facade_sill',
  'facade_sill_ground',
  'facade_head',
  'facade_pilaster',
  'column',
  'slab',
  'core_wall',
  // (added after the first seven, so their hull shape ids stay as they were)
  'facade_pilaster_inner',
] as const;
export type FragmentNode = (typeof FRAGMENT_NODES)[number];

export interface FragmentLayout {
  node: FragmentNode;
  /** The node's nominal half extents (building-kit.ts KIT_NODES; a test keeps them equal). */
  nominal: Vec3;
  tree: BspCut;
}

const leaf = null;
const cut = (n: Vec3, at: Vec3, below: BspCut | null = leaf, above: BspCut | null = leaf): BspCut => ({ n, at, below, above });

// Precast spandrel panel, 5.5 m by 0.94 m: three slanted through-cracks and a corner knocked off.
const sillTree = cut([1, 0.06, 0.32], [-0.45, 0, 0],
  cut([1, -0.05, -0.45], [-1.75, 0, 0]),
  cut([1, 0.07, 0.22], [1.05, 0, 0],
    leaf,
    cut([0.9, 0, 1], [2.2, 0, 0.28])));

export const FRAGMENT_LAYOUTS: Record<FragmentNode, FragmentLayout> = {
  facade_sill: { node: 'facade_sill', nominal: [2.75, 0.09, 0.47], tree: sillTree },
  facade_sill_ground: {
    node: 'facade_sill_ground',
    nominal: [2.75, 0.09, 0.47],
    tree: cut([1, -0.05, -0.3], [0.35, 0, 0],
      cut([1, 0.06, 0.4], [-1.45, 0, 0],
        cut([-0.8, 0, 1], [-2.25, 0, 0.25])),
      cut([1, -0.06, 0.28], [1.7, 0, 0])),
  },
  // Head band, 5.5 m by 0.6 m: two cracks into three long pieces.
  facade_head: {
    node: 'facade_head',
    nominal: [2.75, 0.09, 0.3],
    tree: cut([1, 0.06, 0.35], [-0.8, 0, 0], leaf, cut([1, -0.05, -0.3], [1.15, 0, 0])),
  },
  // Pilaster, 3.56 m tall: each end spalls into two wedges around a long core.
  facade_pilaster: {
    node: 'facade_pilaster',
    nominal: [0.16, 0.16, 1.78],
    tree: cut([0.25, 0.15, 1], [0, 0, 1.25],
      cut([-0.2, 0.3, 1], [0, 0, -1.2],
        cut([0.5, -1, 0.1], [0, 0.01, -1.5])),
      cut([1, 0.55, 0.12], [0.02, 0, 1.52])),
  },
  // Cased column, 3.33 m tall: the same end spalling, a little shorter.
  column: {
    node: 'column',
    nominal: [0.225, 0.225, 1.665],
    tree: cut([0.3, -0.2, 1], [0, 0, 1.2],
      cut([-0.3, 0.25, 1], [0, 0, -1.15],
        cut([0.6, -1, 0.1], [0.01, 0, -1.42])),
      cut([1, 0.7, 0.15], [0, 0.02, 1.43])),
  },
  // Floor slab, a 3 m square at nominal (6 m bays stretch it): plates split by near-vertical cracks.
  slab: {
    node: 'slab',
    nominal: [1.5, 1.5, 0.12],
    tree: cut([1, 0.3, 0.06], [0.15, 0, 0],
      cut([0.25, 1, -0.05], [0, -0.35, 0]),
      cut([-0.35, 1, 0.05], [0, 0.45, 0],
        cut([1, -0.45, 0.04], [0.95, -0.4, 0]))),
  },
  // Board-marked core wall, 3.17 m by 3.33 m: a diagonal shear crack, then blocks either side.
  core_wall: {
    node: 'core_wall',
    nominal: [1.585, 0.19, 1.665],
    tree: cut([1, 0.04, 0.55], [0.1, 0, 0],
      cut([0.3, 0.05, 1], [0, 0, -0.35]),
      cut([-0.4, 0.05, 1], [0, 0, 0.55],
        leaf,
        cut([1, 0, 0.3], [0.95, 0, 0]))),
  },
  // Inside-corner pilaster, the L-section of the outer one's box (open quadrant to -X -Y): each end
  // spalls off, and the bottom and top wedges split along the corner diagonal, a leg to each side.
  facade_pilaster_inner: {
    node: 'facade_pilaster_inner',
    nominal: [0.16, 0.16, 1.78],
    tree: cut([0.2, -0.25, 1], [0, 0, 1.22],
      cut([-0.25, 0.2, 1], [0, 0, -1.25],
        cut([1, -1, 0.1], [0.02, 0, -1.5])),
      cut([1, -1.1, 0.12], [0, 0.02, 1.5])),
  },
};

export function isFragmentNode(name: string | null | undefined): name is FragmentNode {
  return !!name && (FRAGMENT_NODES as readonly string[]).includes(name);
}

function planeOf(c: BspCut, side: 1 | -1): Plane4 {
  const l = Math.hypot(c.n[0], c.n[1], c.n[2]);
  const n: Vec3 = [c.n[0] / l, c.n[1] / l, c.n[2] / l];
  const d = n[0] * c.at[0] + n[1] * c.at[1] + n[2] * c.at[2];
  return side === 1 ? [n[0], n[1], n[2], d] : [-n[0], -n[1], -n[2], -d];
}

/** One fragment: the cut planes that bound it (inside n.x <= d), and which cuts, on which side. */
export interface FragmentLeaf {
  planes: Plane4[];
  /** Per plane: the index of the cut in cutList order, and +1 below or -1 above it. */
  path: { cut: number; side: 1 | -1 }[];
}

/** The cuts of a layout, depth first, each once. */
export function cutList(layout: FragmentLayout): Plane4[] {
  const out: Plane4[] = [];
  const walk = (c: BspCut | null) => {
    if (!c) return;
    out.push(planeOf(c, 1));
    walk(c.below);
    walk(c.above);
  };
  walk(layout.tree);
  return out;
}

/** The fragments of a layout, below first, depth first. */
export function layoutLeaves(layout: FragmentLayout): FragmentLeaf[] {
  const leaves: FragmentLeaf[] = [];
  let next = 0;
  const walk = (c: BspCut | null, path: { cut: number; side: 1 | -1; plane: Plane4 }[]) => {
    if (!c) {
      leaves.push({ planes: path.map((p) => p.plane), path: path.map(({ cut, side }) => ({ cut, side })) });
      return;
    }
    const id = next++;
    walk(c.below, [...path, { cut: id, side: 1, plane: planeOf(c, 1) }]);
    walk(c.above, [...path, { cut: id, side: -1, plane: planeOf(c, -1) }]);
  };
  walk(layout.tree, []);
  return leaves;
}
