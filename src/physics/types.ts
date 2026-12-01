// Shared data contracts and GPU buffer layouts for the custom WebGPU AVBD physics engine (Milestone 1).
// All GPU structs are 16-byte aligned (multiples of vec4<f32> / vec4<u32>).
// Coordinate system: Z-up, metres, seconds, tonnes. Gravity acts along -Z.

export type Vec3 = [number, number, number];
export type Quat = [number, number, number, number]; // [x, y, z, w]

/** Gravity magnitude (m/s^2, applied along -Z). */
export const GRAVITY_Z = -9.81;

// ---------------------------------------------------------------------------
// Body GPU Layout: 32 floats = 128 bytes = 8 x vec4 per body
// ---------------------------------------------------------------------------
export const BODY_STRIDE_FLOATS = 32;
export const BODY_STRIDE_BYTES = BODY_STRIDE_FLOATS * 4;
export const BODY_VEC4_COUNT = 8;

// Float offsets within one body record (in f32 indices):
export const B_POS_X = 0;
export const B_POS_Y = 1;
export const B_POS_Z = 2;
export const B_INV_MASS = 3; // 0 = static/fixed

export const B_QUAT_X = 4;
export const B_QUAT_Y = 5;
export const B_QUAT_Z = 6;
export const B_QUAT_W = 7;

export const B_VEL_X = 8;
export const B_VEL_Y = 9;
export const B_VEL_Z = 10;
export const B_SLEEP_TIMER = 11; // seconds below threshold; < 0 forces awake

export const B_ANG_X = 12;
export const B_ANG_Y = 13;
export const B_ANG_Z = 14;
export const B_FLAGS = 15; // bitcast u32 (BodyFlags)

export const B_INV_I_X = 16; // local principal inverse inertia diagonal
export const B_INV_I_Y = 17;
export const B_INV_I_Z = 18;
export const B_FRICTION = 19;

export const B_HALF_X = 20; // OBB half-extents, or hull scale (uniform scale in x/y/z)
export const B_HALF_Y = 21;
export const B_HALF_Z = 22;
export const B_SHAPE_ID = 23; // bitcast u32: 0 = OBB, 1..N = Voronoi convex hull template index

export const B_PREV_POS_X = 24;
export const B_PREV_POS_Y = 25;
export const B_PREV_POS_Z = 26;
export const B_RESTITUTION = 27;

export const B_PREV_QUAT_X = 28;
export const B_PREV_QUAT_Y = 29;
export const B_PREV_QUAT_Z = 30;
export const B_PREV_QUAT_W = 31;

export const BodyFlag = {
  None: 0,
  Static: 1 << 0,
  Sleeping: 1 << 1,
  WakePending: 1 << 2,
  Asphalt: 1 << 3,
  Kinematic: 1 << 4,
  // Material / structural role bits (M2+) read directly by zero-copy renderer:
  Steel: 1 << 5,
  Concrete: 1 << 6,
  Facade: 1 << 7,
  Partition: 1 << 8,
  Core: 1 << 9,
  Rebar: 1 << 10,
  // Milestone 3 fracture / thermal bits:
  Parked: 1 << 11, // Level-0 piece replaced by Voronoi sub-chunks (hidden & skipped by solver)
  FracturedChunk: 1 << 12, // Level-1 Voronoi sub-chunk
  // Milestone 4 cars & props bits:
  Car: 1 << 13, // multi-part bonded vehicle body/panel
  Burnt: 1 << 14, // charred/burnt wreckage after fuel-tank detonation
  Prop: 1 << 15, // street lamp post, sign, or metal prop
  // (bits 16..27 are heat and paint, below)
  GlassOut: 1 << 28, // a car whose windows are broken out: its glass is drawn empty
} as const;

/** 8-bit thermal heat (0..255 -> 0.0..1.0) packed in bits 16..23 of Body.flags. */
export const BODY_HEAT_SHIFT = 16;
export const BODY_HEAT_MASK = 0xff << BODY_HEAT_SHIFT;

/** 4-bit paint / sub-part variant (0..15) packed in bits 24..27 of Body.flags (e.g. car paint / wheel). */
export const BODY_PAINT_SHIFT = 24;
export const BODY_PAINT_MASK = 0x0f << BODY_PAINT_SHIFT;

export function packBodyPaint(flags: number, paintId: number): number {
  const p = Math.max(0, Math.min(15, paintId | 0));
  return ((flags & ~BODY_PAINT_MASK) | (p << BODY_PAINT_SHIFT)) >>> 0;
}

export function unpackBodyPaint(flags: number): number {
  return (flags >>> BODY_PAINT_SHIFT) & 0x0f;
}

export function packBodyHeat(flags: number, heat01: number): number {
  const q = Math.max(0, Math.min(255, Math.round(heat01 * 255)));
  return ((flags & ~BODY_HEAT_MASK) | (q << BODY_HEAT_SHIFT)) >>> 0;
}

export function unpackBodyHeat(flags: number): number {
  return ((flags >>> BODY_HEAT_SHIFT) & 0xff) / 255;
}

export const SHAPE_OBB = 0;

// ---------------------------------------------------------------------------
// Voronoi Convex Hull Library Contracts (8-12 planar faces per hull)
// ---------------------------------------------------------------------------
export interface HullFace {
  /** Outward unit normal. */
  normal: Vec3;
  /** Plane distance from origin (dot(normal, p) <= dist for interior points). */
  dist: number;
  /** Counter-clockwise vertex indices when viewed from outside. */
  verts: number[];
}

export interface ConvexHullTemplate {
  /** 1-based shapeId (0 is reserved for OBB). */
  id: number;
  /** Vertices in local principal-inertia frame, centered at COM, bounding radius ~ 1.0. */
  verts: Vec3[];
  /** 8 to 12 convex planar faces with outward unit normals. */
  faces: HullFace[];
  /** Triangulated indices (CCW outward) for direct Three.js BufferGeometry rendering. */
  triIndices: Uint16Array;
  /** Volume at unit scale (m^3). */
  unitVolume: number;
  /** Diagonal inertia tensor for unit mass at unit scale [Ix, Iy, Iz]. */
  unitInertia: Vec3;
  /** Bounding sphere radius at unit scale (<= 1.05). */
  boundingRadius: number;
}

/** Flat GPU-ready buffers packed from ConvexHullTemplate[]. */
export interface PackedHullLibrary {
  templates: ConvexHullTemplate[];
  /**
   * How many templates, from id 1, are the random Voronoi hulls that loose rubble and the grid
   * fracture pick from. Templates after them are authored kit fragments (destruction/kit-fragments.ts).
   */
  genericCount: number;
  /** 4 u32 per shapeId (index 0 is dummy OBB): [vertOff, vertCount, faceOff, faceCount]. */
  headers: Uint32Array;
  /** 4 f32 per vertex: [x, y, z, 0]. */
  verts: Float32Array;
  /** 4 f32 per face: [nx, ny, nz, dist]. */
  facePlanes: Float32Array;
  /** 4 u32 per face: [idxOff, idxCount, 0, 0]. */
  faceMeta: Uint32Array;
  /** Flat vertex indices (local to each hull's vertOff) for face polygon clipping. */
  faceVertIndices: Uint32Array;
}

// ---------------------------------------------------------------------------
// Shared Deformable Heightfield Contracts (3D Craters & Rubble Mounds)
// ---------------------------------------------------------------------------
export interface HeightfieldConfig {
  /** Grid width along X (cells = width - 1). Default 256. */
  width: number;
  /** Grid height along Y (cells = height - 1). Default 256. */
  height: number;
  /** World half-extent in metres: covers [-extent, +extent] on X and Y. Default 64. */
  extent: number;
}

export interface EjectedSlab {
  pos: Vec3;
  quat: Quat;
  halfExtents: Vec3;
  vel: Vec3;
  angVel: Vec3;
  mass: number;
  shapeId: number;
  flags: number;
}

export interface CraterResult {
  /** World-space dirty AABB [minX, minY, maxX, maxY] to wake sleeping bodies above it. */
  dirtyBounds: [number, number, number, number];
  /** Ejected broken asphalt/curb slabs to spawn into the rigid-body solver. */
  slabs: EjectedSlab[];
  /** Deepest carved z value (negative metres). */
  minZ: number;
}

// ---------------------------------------------------------------------------
// Rigid-Body Spawn & Solver API Contracts
// ---------------------------------------------------------------------------
export interface BodySpawn {
  pos: Vec3;
  quat?: Quat;
  vel?: Vec3;
  angVel?: Vec3;
  halfExtents: Vec3;
  mass: number; // 0 = static
  shapeId?: number; // 0 = OBB, 1..N = Voronoi hull template id
  friction?: number;
  restitution?: number;
  flags?: number;
}

export interface WakeVolume {
  minX: number;
  minY: number;
  minZ: number;
  maxX: number;
  maxY: number;
  maxZ: number;
}

export interface BlastImpulse {
  center: Vec3;
  radius: number;
  strength: number; // impulse/velocity kick scale (m/s at center)
  upwardBias?: number;
}

export interface SolverStats {
  bodyCount: number;
  activeCount: number;
  sleepingCount: number;
  staticCount: number;
  contactCount: number;
  nanCount: number;
  gpuPhysicsMs: number;
  cpuStepMs: number;
  stepCount: number;
  // Milestone 2 live breakable-bond counters (0 when no bonds exist):
  bondCount?: number;
  activeBondCount?: number;
  brokenBondCount?: number;
  yieldedBondCount?: number;
}

export interface SolverConfig {
  maxBodies: number;
  maxBonds?: number;
  substeps?: number;
  iterations?: number;
  cellSize?: number;
  sleepLinearThreshold?: number;
  sleepAngularThreshold?: number;
  sleepTime?: number;
  heightfield?: HeightfieldConfig;
}

// ---------------------------------------------------------------------------
// Milestone 2: Live Breakable & Plastic-Yield Bond GPU Layout (128B = 8 vec4)
// ---------------------------------------------------------------------------
export const BOND_STRIDE_FLOATS = 32;
export const BOND_STRIDE_BYTES = BOND_STRIDE_FLOATS * 4;
export const MAX_BODY_BONDS = 12;

export const BondFlag = {
  None: 0,
  Active: 1 << 0,
  Broken: 1 << 1,
  Ductile: 1 << 2, // steel: yields plastically (rotates relQuat) before snapping
  Yielded: 1 << 3, // has accumulated plastic bend
} as const;

export const StructuralMaterialId = {
  Concrete: 0,
  Steel: 1,
  Brick: 2,
  Drywall: 3,
} as const;
export type StructuralMaterialId = (typeof StructuralMaterialId)[keyof typeof StructuralMaterialId];

export interface BondSpawn {
  bodyA: number;
  bodyB: number;
  /** Local anchor on bodyA (metres, bodyA local frame). */
  anchorA: Vec3;
  /** Local anchor on bodyB (metres, bodyB local frame). */
  anchorB: Vec3;
  /** Rest relative rotation qB_rest = qA * relQuat (default identity). */
  relQuat?: Quat;
  /** Unit bond direction in bodyA local frame (axial axis). */
  axisLocal?: Vec3;
  material: StructuralMaterialId;
  /** Max force (kN, i.e. tonne * m/s^2) before fracture. */
  maxForce: number;
  /** Max bending/torsion moment (kN*m) before fracture. */
  maxMoment: number;
  /** Ductile steel yields plastically at yieldRatio * maxMoment (0..1). */
  ductile?: boolean;
  yieldRatio?: number;
  /** Maximum plastic bend angle (radians) before ductile rupture. */
  maxPlasticAngle?: number;
  /** Initial AVBD penalty stiffness for position / angular constraints. */
  stiffnessPos?: number;
  stiffnessAng?: number;
  /** Soft compliance (0 = rigid weld). */
  compliance?: number;
}

export interface DynamicBodyPatch {
  index: number;
  mass: number;
  halfExtents: Vec3;
  shapeId: number;
  vel?: Vec3;
  angVel?: Vec3;
  flags?: number;
}

// ---------------------------------------------------------------------------
// Milestone 2: Pure CPU 6-DOF Structural Frame/Plate Stress Solver Contracts
// ---------------------------------------------------------------------------
export interface MaterialProps {
  id: StructuralMaterialId;
  /** Young's modulus E (kPa = kN/m^2). */
  E: number;
  /** Shear modulus G (kPa). */
  G: number;
  /** Tensile yield/failure stress (kPa). */
  tensileLimit: number;
  /** Compressive failure stress (kPa). */
  compressiveLimit: number;
  /** Shear failure stress (kPa). */
  shearLimit: number;
  /** True for structural steel (yields plastically before fracture). */
  ductile: boolean;
  /** Yield stress fraction before ultimate failure (e.g. 0.65 for steel). */
  yieldRatio: number;
}

export interface StructuralNode {
  id: number;
  pos: Vec3;
  /** Grounded (fixed 6-DOF support at foundation z <= 0.1). */
  fixed: boolean;
  /** Nodal dead-load mass (tonnes) applied as gravity along -Z. */
  mass: number;
  /** Associated rigid body indices attached to this structural node. */
  bodies: number[];
}

export interface StructuralElement {
  id: number;
  nodeA: number;
  nodeB: number;
  material: StructuralMaterialId;
  /** Cross-sectional area A (m^2). */
  area: number;
  /** Second moments of area Iy, Iz (m^4) and torsional constant J (m^4). */
  Iy: number;
  Iz: number;
  J: number;
  /** Section moduli Wy, Wz (m^3) for bending stress sigma = M / W. */
  Wy: number;
  Wz: number;
  /** Associated GPU body index (or -1 if virtual connection) and GPU bond indices. */
  bodyId: number;
  bondIds: number[];
  /** Element kind for failure prioritization & visualization. */
  kind: HeroElementKind;
  storey: number;
  /** True while intact and participating in the standing 6-DOF stiffness matrix. */
  alive: boolean;
}

export interface ElementStress {
  elementId: number;
  /** Axial force (kN, +tension / -compression). */
  axial: number;
  /** Shear force magnitude (kN). */
  shear: number;
  /** Max bending moment magnitude (kN*m). */
  moment: number;
  /** Torsion moment (kN*m). */
  torsion: number;
  /** Peak stress utilization ratio (0 = unstressed, >= 1.0 = fails). */
  utilization: number;
  /** Dominant failure mode when utilization >= 1.0. */
  mode: 'none' | 'tension' | 'compression' | 'bending' | 'shear';
  /** True if ductile steel is in plastic yield (yieldRatio <= util < 1.0). */
  yielding: boolean;
}

export interface StressSolveResult {
  converged: boolean;
  iterations: number;
  solveMs: number;
  /** Max displacement magnitude across standing nodes (m). */
  maxDisp: number;
  /** Element IDs exceeding utilization >= 1.0 (sorted worst first). */
  failedElements: number[];
  /** Ductile steel element IDs in plastic yield zone. */
  yieldingElements: number[];
  /** Disconnected node islands with no path to any fixed ground node. */
  detachedIslands: number[][];
  /** Per-element stress map (indexed by elementId). */
  stresses: ElementStress[];
}

// ---------------------------------------------------------------------------
// Milestone 2: 15-Storey Hero Building Anatomy Contracts
// ---------------------------------------------------------------------------
export type HeroElementKind =
  | 'steel-column'
  | 'steel-girder'
  | 'core-wall'
  | 'core-stair'
  | 'slab'
  | 'facade'
  | 'partition'
  | 'roof-unit';

export interface HeroPieceMeta {
  bodyId: number;
  kind: HeroElementKind;
  material: StructuralMaterialId;
  storey: number;
  /** True if this piece is part of the primary load-bearing skeleton. */
  structural: boolean;
  /** Mass when released into dynamic GPU simulation (tonnes). */
  dynamicMass: number;
  halfExtents: Vec3;
  pos: Vec3;
  shapeId: number;
  flags: number;
  /** Structural node IDs this piece attaches to (for stress & detachment sync). */
  nodeIds: number[];
  /** Structural element ID if this piece IS a primary structural element (-1 otherwise). */
  elementId: number;
  /** Embedded rebar cage metadata for reinforced concrete pieces (Milestone 3 ready). */
  hasRebar: boolean;
  /**
   * Which way a wall piece faces out of its building, in quarter turns (0 -Y, 1 +X, 2 +Y, 3 -X).
   * Set by the height-map builder, where "away from the centre" is wrong on courtyard faces,
   * re-entrant corners and setback tiers; unset on the box buildings.
   */
  face?: number;
}

export interface HeroBuildingData {
  storeys: number;
  storeyHeight: number;
  footprint: [number, number]; // [widthX, depthY] in metres
  center: [number, number];
  /** Initial BodySpawn[] (all standing pieces start Static for 0 jelly sag). */
  bodies: BodySpawn[];
  /** Live GPU bonds connecting every touching/structural pair. */
  bonds: BondSpawn[];
  /** Per-body architectural metadata (1:1 with bodies). */
  pieces: HeroPieceMeta[];
  /** 6-DOF structural graph for the CPU stress solver. */
  nodes: StructuralNode[];
  elements: StructuralElement[];
  /** Map from bodyId -> bondIds touching that body. */
  bodyToBonds: number[][];
  /** Total building mass (tonnes). */
  totalMass: number;
  /** Structural nodes per level (node id = level * nodesPerFloor + ...). Unset means 16 (the 4 x 4 box grid). */
  nodesPerFloor?: number;
  /** Every exposed face bay of a height-map building, one per storey: where its glass goes. Unset on the box buildings. */
  faces?: BuildingFaceBay[];
  /** Storeys standing on each bay, h[x * ny + y], for a height-map building. */
  bayHeights?: { nx: number; ny: number; h: number[] };
}

/** One 6 m bay of exposed wall on one storey of a height-map building. */
export interface BuildingFaceBay {
  storey: number;
  /** World centre of the bay at the wall's grid line. */
  x: number;
  y: number;
  /** Outward unit normal in the plane (one of the four axis directions). */
  normal: [number, number];
  /** Body ids (local) of the facade panels on this bay and storey. */
  facades: number[];
  /** Body id (local) of the edge girder, or -1. */
  girder: number;
}

// ---------------------------------------------------------------------------
// Milestone 3: 65k GPU Secondary Debris Pass (64 bytes = 4 x vec4 per item)
// ---------------------------------------------------------------------------
export const DEBRIS_STRIDE_FLOATS = 16;
export const DEBRIS_STRIDE_BYTES = DEBRIS_STRIDE_FLOATS * 4;
export const DEBRIS_VEC4_COUNT = 4;
export const DEFAULT_MAX_DEBRIS = 65536;

export const DebrisKind = {
  ConcreteChip: 0,
  AsphaltGravel: 1,
  GlassShard: 2,
  MoltenSlag: 3,
  Spark: 4,
} as const;
export type DebrisKind = (typeof DebrisKind)[keyof typeof DebrisKind];

export interface MicroDebrisSpawn {
  pos: Vec3;
  vel: Vec3;
  size: number;
  kind: DebrisKind;
  color: Vec3; // linear RGB
  life: number; // seconds
  heat?: number; // 0..1 emissive glow (slag/sparks)
  angSpeed?: number;
}

export interface DebrisObstacleBox {
  minX: number;
  minY: number;
  minZ: number;
  maxX: number;
  maxY: number;
  maxZ: number;
}

export interface DebrisStats {
  capacity: number;
  emittedTotal: number;
  activeEstimate: number;
  gpuDebrisMs: number;
}

// ---------------------------------------------------------------------------
// Milestone 3: 3-Level Voronoi Chipping & Exposed Rebar Contracts
// ---------------------------------------------------------------------------
export interface RebarSegment {
  /** World-space start/end endpoints of this rebar rod. */
  a: Vec3;
  b: Vec3;
  radius: number;
  /** Host concrete piece bodyId (rebar is hidden while host is intact!). */
  hostBodyId: number;
  /** Exposed = true once host concrete has fractured/chipped away. */
  exposed: boolean;
  /** Permanent outward bend offset at midpoint (m) from blast/impact. */
  bendOffset: Vec3;
}

export interface FracturePieceResult {
  /** Original Level-0 bodyId to park/hide. */
  originalBodyId: number;
  /** Newly generated Voronoi sub-chunks (detached dynamic + surviving bonded chunks). */
  chunks: BodySpawn[];
  /** Indices within `chunks` that stay static/clinging to the ragged edge (vs detached). */
  clingingLocalIndices: number[];
  /** Local bonds tying clinging sub-chunks to each other or neighboring anchors. */
  clingingCount: number;
  /** Secondary micro-chips & gravel to emit into the 65k GPU debris pass. */
  debris: MicroDebrisSpawn[];
  /** Number of rebar rods exposed by this fracture. */
  exposedRebarCount: number;
}

// ---------------------------------------------------------------------------
// Milestone 3: 3-Stage Glass & Material-Specific Thermal Beam Contracts
// ---------------------------------------------------------------------------
export const GLASS_SECTOR_COUNT = 12;
export const GLASS_ALL_SECTORS = (1 << GLASS_SECTOR_COUNT) - 1; // 0xFFF

export type GlassStage = 'intact' | 'cracked' | 'partial' | 'broken';

export interface GlassPaneState {
  id: number;
  pos: Vec3;
  /** Outward unit normal of the pane. */
  normal: Vec3;
  /** Unit tangent along pane width. */
  right: Vec3;
  /** Unit tangent along pane height (usually [0,0,1]). */
  up: Vec3;
  halfWidth: number;
  halfHeight: number;
  storey: number;
  /** Standing structural/facade piece hosting this pane. */
  hostBodyId: number;
  /** Stress 0..1: >= 0.15 renders spiderweb cracks. */
  stress: number;
  /** Normalized impact center in pane UV [-1..1, -1..1]. */
  impactU: number;
  impactV: number;
  /** 12-bit mask of surviving radial Voronoi glass sectors (0xFFF = full, 0 = gone). */
  sectorMask: number;
  stage: GlassStage;
}

export interface ThermalScar {
  /** Local wall piece for a traced cut, absent for an isolated impact. */
  piece?: number;
  pos: Vec3;
  normal: Vec3;
  radius: number;
  heat: number; // 1.0 fresh -> cools to 0.0
  age: number;
}

export interface StoreyImpactLoad {
  storey: number;
  x: number;
  y: number;
  /** Downward impact force in kN (positive magnitude). */
  forceKN: number;
}

export interface M3Stats {
  fracturedPieces: number;
  spawnedVoronoiChunks: number;
  /** Rods exposed since the last reset, including those whose supports fell. */
  exposedRebarCount: number;
  /** Supported rebar segments submitted at the last renderer update. */
  visibleRebarCount: number;
  glassTotal: number;
  glassIntact: number;
  glassCracked: number;
  glassPartial: number;
  glassBroken: number;
  debrisActive: number;
  heatedSteelSevered: number;
  crushedLowerStoreys: number;
  thermalScarsActive: number;
}

// ---------------------------------------------------------------------------
// Milestone 4: Shared GPU 3D Fluid Grid (Pyroclastic Dust, Fireballs & Soot)
// ---------------------------------------------------------------------------
export const FLUID_PUFF_STRIDE_FLOATS = 16;
export const FLUID_PUFF_STRIDE_BYTES = FLUID_PUFF_STRIDE_FLOATS * 4;
export const FLUID_PUFF_VEC4_COUNT = 4;
export const DEFAULT_MAX_FLUID_PUFFS = 16384;

export const FluidPuffKind = {
  Dust: 0, // concrete/masonry pyroclastic cloud
  Fire: 1, // incandescent explosion fireball -> cools into black soot
  Soot: 2, // thick rolling black fuel smoke
} as const;
export type FluidPuffKind = (typeof FluidPuffKind)[keyof typeof FluidPuffKind];

export interface FluidGridConfig {
  nx: number; // default 64
  ny: number; // default 64
  nz: number; // default 48
  /** World bounds of the 3D fluid domain (metres, Z-up). */
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  minZ: number;
  maxZ: number;
  maxPuffs?: number;
}

export interface FluidEmitter {
  pos: Vec3;
  radius: number;
  vel: Vec3;
  /** Radial outward burst speed added around pos (m/s). */
  radialSpeed: number;
  dust: number; // 0..1 dust density injection
  fire: number; // 0..1 fireball temperature injection
  soot: number; // 0..1 black soot injection
}

export interface FluidPuffSpawn {
  pos: Vec3;
  vel: Vec3;
  radius: number; // initial puff radius (m)
  growRate: number; // radius expansion (m/s)
  life: number; // seconds
  density: number; // 0..1 opacity/density
  temp: number; // 0..1 fireball temperature (cools -> dark soot)
  kind: FluidPuffKind;
  color: Vec3; // base dust/smoke albedo (linear RGB)
}

export interface FluidStats {
  gridVoxels: number;
  maxPuffs: number;
  activePuffsEstimate: number;
  emittedTotal: number;
  gpuFluidMs: number;
}

// ---------------------------------------------------------------------------
// Milestone 4: Multi-Part Cars, Bending Props, Occluded Blasts & Compaction
// ---------------------------------------------------------------------------
export type CarPartKind =
  | 'chassis'
  | 'cabin'
  | 'hood'
  | 'trunk'
  | 'door-l'
  | 'door-r'
  | 'wheel-fl'
  | 'wheel-fr'
  | 'wheel-rl'
  | 'wheel-rr';

export interface MultiPartCar {
  id: number;
  center: Vec3;
  heading: number;
  paintId: number;
  /** Body indices in GpuAvbdSolver belonging to this car. */
  bodyIds: number[];
  chassisBodyId: number;
  cabinBodyId: number;
  panelBodyIds: number[]; // hood, trunk, doors
  wheelBodyIds: number[];
  /** GPU bond indices tying this car's parts together. */
  bondIds: number[];
  /** Thermal/impact fuse state. */
  heat: number; // 0..1 (reaches 1.0 -> ignites)
  fuseTimer: number; // < 0 unlit, >= 0 counts down to detonation
  crushed: boolean;
  exploded: boolean;
  chained: boolean;
  burnRemaining: number; // seconds wreck keeps emitting fire/black smoke
}

export interface BendingProp {
  id: number;
  kind: 'lamp-post' | 'street-sign';
  basePos: Vec3;
  bodyIds: number[];
  bondIds: number[]; // ductile steel bonds along pole
  bent: boolean;
  snapped: boolean;
}

export interface ExplosionLightState {
  pos: Vec3;
  intensity: number;
  radius: number;
  color: Vec3;
  age: number;
  duration: number;
}

export interface CompactionResult {
  compactedBodyIds: number[];
  compactedCount: number;
  dirtyBounds: [number, number, number, number] | null;
  maxMoundZ: number;
  volumeAddedM3: number;
}

export interface M4Stats {
  carsTotal: number;
  carsExploded: number;
  carsCrushed: number;
  carsChainExploded: number;
  carPartsDetached: number;
  lampPostsTotal: number;
  lampPostsBent: number;
  fluidActivePuffs: number;
  fluidGpuMs: number;
  compactedChunks: number;
  moundMaxZ: number;
  activeExplosionLights: number;
  occludedBlastsCount: number;
}

// ---------------------------------------------------------------------------
// Milestone 5: Full 10-Building District v2 & Cyborg Coupling Contracts
// ---------------------------------------------------------------------------
export type BuildingArchetype = 'steel-frame' | 'rc-concrete';

export interface DistrictBuildingV2Spec {
  id: number;
  number: string;
  archetype: BuildingArchetype;
  center: [number, number];
  storeys: number;
  bays: [number, number]; // e.g. [2,2], [2,3], [3,3]; up to [6,6] with a height map
  facadeTone: number; // 0..5 (0..2 concrete tones, 3..5 brick tones)
  seed: number;
  /**
   * A height map over the bay grid: storeys on each bay, heights[x * bays[1] + y] (0 = no bay).
   * Unset means a plain box of `storeys` on every bay. `storeys` is the tallest bay.
   */
  heights?: number[];
  /** Roof plant rooms, one on each listed bay [x, y] (on that bay's roof). */
  plant?: [number, number][];
}

export interface V2WorldStats {
  engine: 'v2';
  buildingsTotal: number;
  buildingsDown: number;
  bodyCount: number;
  activeBodies: number;
  sleepingBodies: number;
  staticBodies: number;
  bondCount: number;
  activeBonds: number;
  brokenBonds: number;
  yieldedBonds: number;
  fracturedPieces: number;
  spawnedVoronoiChunks: number;
  /** Released kit pieces that broke into their fragments on landing hard (destruction/ground-break.ts). */
  groundBreaks?: number;
  /** Rods exposed since the last reset, including those whose supports fell. */
  exposedRebarCount: number;
  /** Supported rebar segments submitted at the last renderer update. */
  visibleRebarCount: number;
  glassTotal: number;
  glassIntact: number;
  glassCracked: number;
  glassPartial: number;
  glassBroken: number;
  carsTotal: number;
  carsExploded: number;
  carsCrushed: number;
  lampPostsTotal: number;
  lampPostsBent: number;
  debrisActive: number;
  fluidActivePuffs: number;
  compactedChunks: number;
  moundMaxZ: number;
  craterMinZ: number;
  gpuPhysicsMs: number;
  gpuFluidMs: number;
  gpuDebrisMs: number;
  nanBodies: number;
  floatingStandingPieces: number;
}
