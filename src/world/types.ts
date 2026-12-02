// The district as data: what the generator makes and everything else reads.
// z is up, metres, tonnes (so forces are kN), seconds, dollars.

export type Vec3 = [number, number, number];
export type Quat = [number, number, number, number];

/** What a piece is. Slab, Column and Wall are structure; the rest hang on it or stand in the street. */
export const Kind = { Slab: 0, Column: 1, Wall: 2, Panel: 3, Roof: 4, Car: 5, Post: 6, Sign: 7, Mast: 8 } as const;
export type Kind = (typeof Kind)[keyof typeof Kind];

export const Material = { Concrete: 0, Brick: 1, Glass: 2, Steel: 3, Vehicle: 4 } as const;
export type Material = (typeof Material)[keyof typeof Material];
export const MATERIAL_NAMES = ['concrete', 'brick', 'glass', 'steel', 'vehicle'] as const;
export type MaterialName = (typeof MATERIAL_NAMES)[number];

/** Facade types: a spandrel band over ribbon glazing, a wall with punched windows, a glass curtain wall. */
export const Facade = { Ribbon: 0, Punched: 1, Curtain: 2 } as const;
export type Facade = (typeof Facade)[keyof typeof Facade];
export const FACADE_NAMES = ['ribbon', 'punched', 'curtain'] as const;

/** Storey height, slab thickness, clear height under a slab, half the joint between pieces. */
export const H = 3.3;
export const SLAB = 0.3;
export const CLEAR = H - SLAB;
export const GAP = 0.012;
/** Column grid spacing, column side, slab overhang past the outer grid line, core half-width, core wall thickness. */
export const BAY = 6;
export const COL = 0.7;
export const EDGE = 0.35;
export const CORE = 3;
export const WALL_T = 0.3;
/** Glass height under a ribbon building's spandrel band. */
export const SILL = 2.25;
export const G = 9.81;

/** One built piece: an axis-aligned box as built, with a material and what it costs to replace. */
export interface Piece {
  id: number;
  kind: Kind;
  material: Material;
  /** Index into `District.buildings`, or -1 for things in the street. */
  building: number;
  /** Storey it belongs to (its struts stand on that floor; its slab is the one over them), or -1. */
  storey: number;
  pos: Vec3;
  size: Vec3;
  /** Tonnes. */
  mass: number;
  /** Replacement value, dollars. */
  value: number;
  /** Index into its building's `carriers[storey]` if it holds the building up, else -1. */
  carrier: number;
  /** Slab, column or core wall: what "connected to the ground through intact structure" runs through. */
  structural: boolean;
  /** 0..1, a tone variation of its own. */
  shade: number;
  /** Car paint, or a facade variant (1: carries the stencilled number, 2: a wall panel with a window in it). */
  tint: number;
  /** Index into `District.props` for street things, else -1. */
  prop: number;
  /** Cars and signs face along x (0) or y (1). */
  heading: number;
}

/** A pane of glass. Not a solver body: it hangs from `host` and shatters into shards. */
export interface Pane {
  id: number;
  building: number;
  storey: number;
  /** 0: -x face, 1: +x, 2: -y, 3: +y. */
  face: number;
  /** Unit outward normal in the ground plane. */
  out: [number, number];
  pos: Vec3;
  size: Vec3;
  /** The piece it hangs from (the band above it, or the wall panel it sits in). */
  host: number;
  value: number;
}

/** One thing that carries a storey: a column, or a strip of core wall. */
export interface Carrier {
  area: number;
  x: number;
  y: number;
  pieces: number[];
}

export interface Building {
  id: number;
  /** The stencilled number, two digits. */
  number: string;
  /** Centre of the footprint. */
  x: number;
  y: number;
  storeys: number;
  bays: [number, number];
  /**
   * Centre of the lift core shaft. Null for a height-map building with no shaft: one with no
   * interior grid node that all four of its bays stand round (a one-bay arm, some courtyard blocks).
   */
  core: [number, number] | null;
  facade: Facade;
  /** Index into the tone table (render/pieces.ts): concrete and brick tones. */
  tone: number;
  /** Pieces `first` to `end - 1` and panes `paneFirst` to `paneEnd - 1` are this building's. */
  first: number;
  end: number;
  paneFirst: number;
  paneEnd: number;
  /** Bounds as built. */
  lo: Vec3;
  hi: Vec3;
  /** carriers[s]: what holds up everything above storey s's floor. */
  carriers: Carrier[][];
  /** Tonnes: all its pieces, and by storey. */
  mass: number;
  storeyMass: number[];
  /** Replacement value of the whole building, dollars. */
  value: number;
  /** Where the number is stencilled: on both faces across `axis`, `a0`..`a1` along the face, `z0`..`z1` up it. */
  stencil: {
    axis: 0 | 1;
    a0: number;
    a1: number;
    z0: number;
    z1: number;
    /** A height-map building's tallest tier: its middle line across the axis and its two facade planes there (else the centre and the bounds). */
    mid?: number;
    planes?: [number, number];
  };
}

export interface Prop {
  type: 'car' | 'lamp' | 'sign' | 'mast';
  pieces: number[];
  x: number;
  y: number;
}

/** A pair of pieces whose faces touch (ids), found from the boxes. */
export interface Welds {
  a: Int32Array;
  b: Int32Array;
}

export interface District {
  seed: number;
  pieces: Piece[];
  panes: Pane[];
  buildings: Building[];
  props: Prop[];
  welds: Welds;
  /** Street centre lines: north-south streets at these x, east-west streets at these y, and their width. */
  streets: { xs: number[]; ys: number[]; width: number };
  /** Half the side of the square the district sits in. */
  extent: number;
  /**
   * Where a run starts, if the district says: standing at (x, y) looking along `yaw`. Without it a
   * run starts at the north end of the west street, `extent + 34` up it (see `startOf`).
   */
  start?: { x: number; y: number; yaw: number };
  /** Replacement value of everything, dollars. */
  value: number;
}
