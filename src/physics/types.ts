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
} as const;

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
}

export interface SolverConfig {
  maxBodies: number;
  substeps?: number;
  iterations?: number;
  cellSize?: number;
  sleepLinearThreshold?: number;
  sleepAngularThreshold?: number;
  sleepTime?: number;
  heightfield?: HeightfieldConfig;
}
