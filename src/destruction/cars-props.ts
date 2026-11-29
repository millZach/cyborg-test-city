// Multi-Part GPU-Bonded Cars & Plastically Bending Street Lamp Posts/Props (Milestone 4).
// Coordinate system: Z-up, metres, seconds, tonnes, kN. Gravity acts along -Z.
//
// All car parts and lamp-post segments spawn Dynamic + Sleeping (mass > 0, BodyFlag.Sleeping)
// with grounded support hierarchy (wheels & heavy 12 t lamp-post base footings touching z = 0,
// upper parts directly supported from below) so they:
//   - incur 0 GPU AVBD cost while untouched,
//   - preserve solver.staticCount === standingBuildingCount for M2/M3 compatibility,
//   - satisfy sleep.wgsl's zero-floating support check and auditFloating() cleanly,
//   - immediately wake and deform/detonate when hit by blasts, thermal beams, or falling rubble.

import {
  B_FLAGS,
  B_HALF_X,
  B_HALF_Y,
  B_HALF_Z,
  B_INV_MASS,
  B_POS_X,
  B_POS_Y,
  B_POS_Z,
  B_QUAT_W,
  B_QUAT_X,
  B_QUAT_Y,
  B_VEL_Z,
  BODY_STRIDE_FLOATS,
  BOND_STRIDE_FLOATS,
  BodyFlag,
  BondFlag,
  DebrisKind,
  FluidPuffKind,
  SHAPE_OBB,
  StructuralMaterialId,
  packBodyHeat,
  packBodyPaint,
  type BendingProp,
  type BodySpawn,
  type BondSpawn,
  type CarPartKind,
  type DynamicBodyPatch,
  type ExplosionLightState,
  type FluidEmitter,
  type FluidPuffSpawn,
  type MicroDebrisSpawn,
  type MultiPartCar,
  type Quat,
  type Vec3,
} from '../physics/types.ts';
import { CAR_WHEEL_PAINT_ID } from '../physics/tyre-profile.ts';
import { glassShardColor, glassShardSize } from './glass.ts';

// ---------------------------------------------------------------------------
// Public Paint Constants & Types
// ---------------------------------------------------------------------------

/** Paint ID for dark rubber car tires/wheels (bits 24..27 of Body.flags). */
export { CAR_WHEEL_PAINT_ID };
/** Paint ID for tinted automotive glass (bits 24..27 of Body.flags). */
export const CAR_GLASS_PAINT_ID = 14;
/** Number of distinct civic vehicle body paint colors (paintId 0..5). */
export const CAR_PAINT_COUNT = 6;

// Load-bearing welds withstand a wreck's landing. Doors, loose panels and the
// axle selected for detachment still separate explicitly during the blast/fuse.
export const CAR_SHELL_WELD = {
  maxForce: 480, maxMoment: 160, ductile: true, yieldRatio: 0.55, maxPlasticAngle: 0.38,
} as const;
// The suspension gives under peak tyre load but can tear at its finite limits.
export const CAR_AXLE_WELD = { maxForce: 135, maxMoment: 45, compliance: 0.001 } as const;

// Bond buffer float offsets matching src/physics/gpu/avbd-solver.ts & bonds.wgsl
const BOND_OFF_FLAGS = 2;
const BOND_OFF_PLASTIC_ANGLE = 26;

// Scratch view for f32 <-> u32 bitcasting when inspecting GPU readback Float32Arrays
const _bitBuf = new ArrayBuffer(4);
const _bitF32 = new Float32Array(_bitBuf);
const _bitU32 = new Uint32Array(_bitBuf);

function f32ToU32Bits(f: number): number {
  _bitF32[0] = f;
  return _bitU32[0] >>> 0;
}

export interface StreetPropsBuildOptions {
  startBodyId?: number;
  startBondId?: number;
  seed?: number;
  buildingHalfExtent?: number;
}

export interface CarPartMeta {
  bodyId: number;
  carId: number;
  kind: CarPartKind;
  localOffset: Vec3;
  halfExtents: Vec3;
  dynamicMass: number;
  flags: number;
  paintId: number;
}

export interface PropPartMeta {
  bodyId: number;
  propId: number;
  segmentIndex: number; // 0 = base anchor, 1 = mid pole, 2 = upper pole, 3 = luminaire arm
  localOffset: Vec3;
  halfExtents: Vec3;
  dynamicMass: number;
  flags: number;
}

export interface StreetPropsBuildResult {
  bodies: BodySpawn[];
  bonds: BondSpawn[];
  cars: MultiPartCar[];
  props: BendingProp[];
  carParts: CarPartMeta[];
  propParts: PropPartMeta[];
  startBodyId: number;
  startBondId: number;
}

export interface CarCrushPatch {
  bodyId: number;
  /** Multiplicative scale for solver.scaleBodyHalfExtents (e.g. [1.06, 1.05, 0.45]). */
  scale: Vec3;
  /** Resulting flattened half-extents [hx, hy, hz]. */
  newHalfExtents: Vec3;
}

export interface CarBlastDescriptor {
  carId: number;
  center: Vec3;
  radius: number;
  strength: number;
}

export interface StreetInteractionResult {
  dynamicPatches: DynamicBodyPatch[];
  brokenBondIds: number[];
  crushPatches: CarCrushPatch[];
  debris: MicroDebrisSpawn[];
  fluidEmitters: FluidEmitter[];
  fluidPuffs: FluidPuffSpawn[];
  carsIgnited: number[];
  carsCrushed: number[];
  propsBent: number[];
}

export interface StreetStepResult {
  dynamicPatches: DynamicBodyPatch[];
  brokenBondIds: number[];
  burntBodyIds: number[];
  flagUpdates: { index: number; flags: number }[];
  heatUpdates: { index: number; heat: number }[];
  fluidEmitters: FluidEmitter[];
  fluidPuffs: FluidPuffSpawn[];
  debris: MicroDebrisSpawn[];
  lights: ExplosionLightState[];
  carBlasts: CarBlastDescriptor[];
  detonatedCarIds: number[];
}

export interface StreetPropsStats {
  carsTotal: number;
  carsExploded: number;
  carsCrushed: number;
  carsChainExploded: number;
  carPartsDetached: number;
  lampPostsTotal: number;
  lampPostsBent: number;
}

export interface CarRaycastHit {
  carId: number;
  bodyId: number;
  t: number;
  point: Vec3;
  normal: Vec3;
}

// ---------------------------------------------------------------------------
// Deterministic RNG & Small Math Helpers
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

function quatFromAxisZ(angleRad: number): Quat {
  const half = angleRad * 0.5;
  return [0, 0, Math.sin(half), Math.cos(half)];
}

function rotateXY(local: Vec3, yaw: number): Vec3 {
  const c = Math.cos(yaw);
  const s = Math.sin(yaw);
  return [local[0] * c - local[1] * s, local[0] * s + local[1] * c, local[2]];
}

function add3(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

function sub3(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function cross3(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function normalize3(v: Vec3, fallback: Vec3 = [0, 0, 1]): Vec3 {
  const len = Math.hypot(v[0], v[1], v[2]);
  if (len < 1e-6) return [fallback[0], fallback[1], fallback[2]];
  return [v[0] / len, v[1] / len, v[2] / len];
}

function wreckHeat(kind: CarPartKind, heat: number): number {
  if (kind === 'chassis') return heat;
  if (kind === 'cabin') return heat * 0.58;
  return heat * (kind.startsWith('wheel-') ? 0.12 : 0.32);
}

// ---------------------------------------------------------------------------
// Car Part Specification (10-body GPU AVBD Bonded Assembly)
// ---------------------------------------------------------------------------

interface CarPartTemplate {
  kind: CarPartKind;
  localOffset: Vec3;
  halfExtents: Vec3;
  mass: number;
  isWheel?: boolean;
  isPanel?: boolean;
}

// Dimensions verified for sleep.wgsl support & zero unintended unbonded overlap:
//   - Wheels bottom at z = 0.00 (onGround = true)
//   - Chassis rests on wheels (pos.z = 0.52 > 0.34 + 0.01, minZ = 0.245 <= wheel maxZ 0.68)
//   - Cabin, hood, trunk, doors all rest on/overlap chassis with pos.z > 0.52 + 0.01
const CAR_PART_TEMPLATES: readonly CarPartTemplate[] = [
  { kind: 'chassis', localOffset: [0.0, 0.0, 0.52], halfExtents: [2.1, 0.925, 0.275], mass: 1.15 },
  { kind: 'cabin', localOffset: [-0.15, 0.0, 1.08], halfExtents: [1.05, 0.825, 0.29], mass: 0.32 },
  { kind: 'hood', localOffset: [1.54, 0.0, 0.86], halfExtents: [0.625, 0.86, 0.07], mass: 0.06, isPanel: true },
  { kind: 'trunk', localOffset: [-1.69, 0.0, 0.86], halfExtents: [0.475, 0.86, 0.07], mass: 0.05, isPanel: true },
  { kind: 'door-l', localOffset: [-0.08, 0.92, 0.68], halfExtents: [0.875, 0.07, 0.325], mass: 0.05, isPanel: true },
  { kind: 'door-r', localOffset: [-0.08, -0.92, 0.68], halfExtents: [0.875, 0.07, 0.325], mass: 0.05, isPanel: true },
  { kind: 'wheel-fl', localOffset: [1.35, 0.86, 0.34], halfExtents: [0.34, 0.14, 0.34], mass: 0.035, isWheel: true },
  { kind: 'wheel-fr', localOffset: [1.35, -0.86, 0.34], halfExtents: [0.34, 0.14, 0.34], mass: 0.035, isWheel: true },
  { kind: 'wheel-rl', localOffset: [-1.35, 0.86, 0.34], halfExtents: [0.34, 0.14, 0.34], mass: 0.035, isWheel: true },
  { kind: 'wheel-rr', localOffset: [-1.35, -0.86, 0.34], halfExtents: [0.34, 0.14, 0.34], mass: 0.035, isWheel: true },
];

// 11 bonds per car (max incident bonds on chassis = 9 <= MAX_BODY_BONDS = 12):
// [partIdxA, partIdxB, jointLocalPos, maxForceKN, maxMomentKNm, ductile]
interface CarBondSpec {
  a: number;
  b: number;
  jointLocal: Vec3;
  maxForce: number;
  maxMoment: number;
  ductile?: boolean;
  yieldRatio?: number;
  maxPlasticAngle?: number;
  compliance?: number;
  detachable: boolean;
}

const CAR_BOND_SPECS: readonly CarBondSpec[] = [
  // 0: chassis <-> cabin (strong ductile frame weld)
  { a: 0, b: 1, jointLocal: [-0.15, 0.0, 0.79], ...CAR_SHELL_WELD, detachable: false },
  // 1: chassis <-> hood
  { a: 0, b: 2, jointLocal: [1.45, 0.0, 0.79], maxForce: 14, maxMoment: 5, detachable: true },
  // 2: chassis <-> trunk
  { a: 0, b: 3, jointLocal: [-1.62, 0.0, 0.79], maxForce: 14, maxMoment: 5, detachable: true },
  // 3: chassis <-> door-l
  { a: 0, b: 4, jointLocal: [-0.08, 0.88, 0.58], maxForce: 16, maxMoment: 6, detachable: true },
  // 4: chassis <-> door-r
  { a: 0, b: 5, jointLocal: [-0.08, -0.88, 0.58], maxForce: 16, maxMoment: 6, detachable: true },
  // 5: cabin <-> door-l (upper door frame)
  { a: 1, b: 4, jointLocal: [-0.08, 0.86, 0.94], maxForce: 10, maxMoment: 4, detachable: true },
  // 6: cabin <-> door-r (upper door frame)
  { a: 1, b: 5, jointLocal: [-0.08, -0.86, 0.94], maxForce: 10, maxMoment: 4, detachable: true },
  // 7..10: chassis <-> 4 wheels (breakable axle mounts)
  { a: 0, b: 6, jointLocal: [1.35, 0.82, 0.36], ...CAR_AXLE_WELD, detachable: true },
  { a: 0, b: 7, jointLocal: [1.35, -0.82, 0.36], ...CAR_AXLE_WELD, detachable: true },
  { a: 0, b: 8, jointLocal: [-1.35, 0.82, 0.36], ...CAR_AXLE_WELD, detachable: true },
  { a: 0, b: 9, jointLocal: [-1.35, -0.82, 0.36], ...CAR_AXLE_WELD, detachable: true },
];

// ---------------------------------------------------------------------------
// Lamp Post Specification (4-segment Ductile Steel Bending Pole)
// ---------------------------------------------------------------------------

interface LampSegmentTemplate {
  localOffset: Vec3;
  halfExtents: Vec3;
  mass: number;
}

// Heavy 12 t dynamic-sleeping base anchor stays planted while upper segments bend plastically.
const LAMP_SEGMENT_TEMPLATES: readonly LampSegmentTemplate[] = [
  { localOffset: [0.0, 0.0, 1.1], halfExtents: [0.16, 0.16, 1.1], mass: 12.0 }, // 0: base (minZ=0.00, maxZ=2.20)
  { localOffset: [0.0, 0.0, 3.25], halfExtents: [0.11, 0.11, 1.05], mass: 0.18 }, // 1: mid (minZ=2.20, maxZ=4.30)
  { localOffset: [0.0, 0.0, 5.3], halfExtents: [0.09, 0.09, 1.0], mass: 0.14 }, // 2: upper (minZ=4.30, maxZ=6.30)
  { localOffset: [0.66, 0.0, 6.39], halfExtents: [0.75, 0.11, 0.09], mass: 0.08 }, // 3: luminaire arm (minZ=6.30, covers x=[-0.09, 1.41])
];

// ---------------------------------------------------------------------------
// Street Builder: 10 Multi-Part Cars + 8 Ductile Bending Lamp Posts
// ---------------------------------------------------------------------------

export function buildStreetCarsAndProps(opts: StreetPropsBuildOptions = {}): StreetPropsBuildResult {
  const startBodyId = Math.max(0, Math.floor(opts.startBodyId ?? 0));
  const startBondId = Math.max(0, Math.floor(opts.startBondId ?? 0));
  const seed = opts.seed ?? 4040;
  const halfExt = Math.max(6.0, opts.buildingHalfExtent ?? 10.0);
  const rng = createRng(seed);

  const padEdge = halfExt + 3.2; // default 13.2 m from center

  const bodies: BodySpawn[] = [];
  const bonds: BondSpawn[] = [];
  const cars: MultiPartCar[] = [];
  const props: BendingProp[] = [];
  const carParts: CarPartMeta[] = [];
  const propParts: PropPartMeta[] = [];

  // 10 parked cars around the Hero Building perimeter:
  //   - Front -Y street (5 cars, 5.0 m pitch -> clean chain reaction down the whole row!)
  //   - Right +X street (3 cars, right next to +X,+Y corner collapse & blast zone)
  //   - Left  -X street (2 cars)
  const carPlacements: { x: number; y: number; heading: number; paintId: number }[] = [
    // Front row (-Y): 5 cars spaced 5.0 m apart (bumper gap ~0.8 m, chain radius 7.2 m)
    { x: -10.0, y: -padEdge, heading: 0.0 + (rng() - 0.5) * 0.04, paintId: 0 },
    { x: -5.0, y: -padEdge, heading: 0.0 + (rng() - 0.5) * 0.04, paintId: 1 },
    { x: 0.0, y: -padEdge, heading: 0.0 + (rng() - 0.5) * 0.04, paintId: 2 },
    { x: 5.0, y: -padEdge, heading: 0.0 + (rng() - 0.5) * 0.04, paintId: 3 },
    { x: 10.0, y: -padEdge, heading: Math.PI + (rng() - 0.5) * 0.04, paintId: 4 },
    // Right street (+X): 3 cars facing +Y
    { x: padEdge, y: -5.5, heading: Math.PI * 0.5 + (rng() - 0.5) * 0.04, paintId: 5 },
    { x: padEdge, y: 0.0, heading: Math.PI * 0.5 + (rng() - 0.5) * 0.04, paintId: 0 },
    { x: padEdge, y: 5.5, heading: Math.PI * 0.5 + (rng() - 0.5) * 0.04, paintId: 1 },
    // Left street (-X): 2 cars facing -Y
    { x: -padEdge, y: -4.5, heading: -Math.PI * 0.5 + (rng() - 0.5) * 0.04, paintId: 2 },
    { x: -padEdge, y: 4.5, heading: -Math.PI * 0.5 + (rng() - 0.5) * 0.04, paintId: 3 },
  ];

  for (let cIdx = 0; cIdx < carPlacements.length; cIdx++) {
    const spec = carPlacements[cIdx];
    const carPaint = ((spec.paintId % CAR_PAINT_COUNT) + CAR_PAINT_COUNT) % CAR_PAINT_COUNT;
    const quat = quatFromAxisZ(spec.heading);
    const carOrigin: Vec3 = [spec.x, spec.y, 0];

    const bodyIds: number[] = [];
    const panelBodyIds: number[] = [];
    const wheelBodyIds: number[] = [];
    let chassisBodyId = -1;
    let cabinBodyId = -1;

    for (let pIdx = 0; pIdx < CAR_PART_TEMPLATES.length; pIdx++) {
      const tmpl = CAR_PART_TEMPLATES[pIdx];
      const bodyId = startBodyId + bodies.length;
      const worldOffset = rotateXY(tmpl.localOffset, spec.heading);
      const pos = add3(carOrigin, worldOffset);
      const paintId = tmpl.isWheel ? CAR_WHEEL_PAINT_ID : carPaint;
      const baseFlags = packBodyPaint(BodyFlag.Car | BodyFlag.Sleeping, paintId);

      bodies.push({
        pos,
        quat: [quat[0], quat[1], quat[2], quat[3]],
        halfExtents: [tmpl.halfExtents[0], tmpl.halfExtents[1], tmpl.halfExtents[2]],
        mass: tmpl.mass,
        shapeId: SHAPE_OBB,
        friction: tmpl.isWheel ? 0.92 : 0.58,
        restitution: 0.08,
        flags: baseFlags,
      });

      bodyIds.push(bodyId);
      if (tmpl.kind === 'chassis') chassisBodyId = bodyId;
      else if (tmpl.kind === 'cabin') cabinBodyId = bodyId;
      else if (tmpl.isPanel) panelBodyIds.push(bodyId);
      else if (tmpl.isWheel) wheelBodyIds.push(bodyId);

      carParts.push({
        bodyId,
        carId: cIdx,
        kind: tmpl.kind,
        localOffset: [tmpl.localOffset[0], tmpl.localOffset[1], tmpl.localOffset[2]],
        halfExtents: [tmpl.halfExtents[0], tmpl.halfExtents[1], tmpl.halfExtents[2]],
        dynamicMass: tmpl.mass,
        flags: packBodyPaint(BodyFlag.Car, paintId),
        paintId,
      });
    }

    const bondIds: number[] = [];
    for (let bIdx = 0; bIdx < CAR_BOND_SPECS.length; bIdx++) {
      const bs = CAR_BOND_SPECS[bIdx];
      const partA = CAR_PART_TEMPLATES[bs.a];
      const partB = CAR_PART_TEMPLATES[bs.b];
      const anchorA = sub3(bs.jointLocal, partA.localOffset);
      const anchorB = sub3(bs.jointLocal, partB.localOffset);
      const axisLocal = normalize3(sub3(partB.localOffset, partA.localOffset), [0, 0, 1]);
      const bondId = startBondId + bonds.length;

      bonds.push({
        bodyA: bodyIds[bs.a],
        bodyB: bodyIds[bs.b],
        anchorA,
        anchorB,
        relQuat: [0, 0, 0, 1],
        axisLocal,
        material: StructuralMaterialId.Steel,
        maxForce: bs.maxForce,
        maxMoment: bs.maxMoment,
        ductile: bs.ductile ?? false,
        yieldRatio: bs.yieldRatio ?? 1.0,
        maxPlasticAngle: bs.maxPlasticAngle ?? 0.08,
        compliance: bs.compliance ?? 0,
      });
      bondIds.push(bondId);
    }

    cars.push({
      id: cIdx,
      center: [spec.x, spec.y, 0.72],
      heading: spec.heading,
      paintId: carPaint,
      bodyIds,
      chassisBodyId,
      cabinBodyId,
      panelBodyIds,
      wheelBodyIds,
      bondIds,
      heat: 0,
      fuseTimer: -1,
      crushed: false,
      exploded: false,
      chained: false,
      burnRemaining: 0,
    });
  }

  // 8 plastically bending steel street lamp posts around the 4 corners & street edges (~15-17 m)
  const lampOuter = halfExt + 5.6; // default 15.6 m
  const lampCorner = halfExt + 3.8; // default 13.8 m (puts corner lamps right in blast/collapse path)
  const lampPlacements: [number, number][] = [
    [-lampCorner, -lampOuter + 0.4], // 0: front-left corner
    [-2.5, -lampOuter], // 1: front-mid-left
    [7.5, -lampOuter], // 2: front-mid-right
    [lampOuter - 0.2, -lampCorner], // 3: front-right corner
    [lampOuter, 1.5], // 4: right street mid
    [lampCorner, lampCorner - 1.0], // 5: back-right corner (near +9,+9 corner blast!)
    [-lampOuter, -0.5], // 6: left street mid
    [-lampCorner, lampCorner - 0.6], // 7: back-left corner
  ];

  for (let lIdx = 0; lIdx < lampPlacements.length; lIdx++) {
    const [lx, ly] = lampPlacements[lIdx];
    // Aim luminaire arm inward toward the street/building center
    const yaw = Math.atan2(-ly, -lx);
    const quat = quatFromAxisZ(yaw);
    const basePos: Vec3 = [lx, ly, 0];

    const bodyIds: number[] = [];
    for (let sIdx = 0; sIdx < LAMP_SEGMENT_TEMPLATES.length; sIdx++) {
      const seg = LAMP_SEGMENT_TEMPLATES[sIdx];
      const bodyId = startBodyId + bodies.length;
      const worldOffset = rotateXY(seg.localOffset, yaw);
      const pos = add3(basePos, worldOffset);
      const propFlags = (BodyFlag.Prop | BodyFlag.Steel | BodyFlag.Sleeping) >>> 0;

      bodies.push({
        pos,
        quat: [quat[0], quat[1], quat[2], quat[3]],
        halfExtents: [seg.halfExtents[0], seg.halfExtents[1], seg.halfExtents[2]],
        mass: seg.mass,
        shapeId: SHAPE_OBB,
        friction: sIdx === 0 ? 1.0 : 0.62,
        restitution: 0.06,
        flags: propFlags,
      });

      bodyIds.push(bodyId);
      propParts.push({
        bodyId,
        propId: lIdx,
        segmentIndex: sIdx,
        localOffset: [seg.localOffset[0], seg.localOffset[1], seg.localOffset[2]],
        halfExtents: [seg.halfExtents[0], seg.halfExtents[1], seg.halfExtents[2]],
        dynamicMass: seg.mass,
        flags: (BodyFlag.Prop | BodyFlag.Steel) >>> 0,
      });
    }

    // 3 ductile steel bonds along the pole & arm (yieldRatio=0.42, maxPlasticAngle=0.65, maxMoment=18 kN*m)
    const bondIds: number[] = [];
    const jointConfigs: { a: number; b: number; jointLocal: Vec3; axis: Vec3; maxForce: number; maxMoment: number }[] = [
      { a: 0, b: 1, jointLocal: [0, 0, 2.2], axis: [0, 0, 1], maxForce: 85, maxMoment: 18 },
      { a: 1, b: 2, jointLocal: [0, 0, 4.3], axis: [0, 0, 1], maxForce: 70, maxMoment: 16 },
      { a: 2, b: 3, jointLocal: [0, 0, 6.3], axis: [1, 0, 0], maxForce: 45, maxMoment: 12 },
    ];

    for (let j = 0; j < jointConfigs.length; j++) {
      const jc = jointConfigs[j];
      const segA = LAMP_SEGMENT_TEMPLATES[jc.a];
      const segB = LAMP_SEGMENT_TEMPLATES[jc.b];
      const bondId = startBondId + bonds.length;

      bonds.push({
        bodyA: bodyIds[jc.a],
        bodyB: bodyIds[jc.b],
        anchorA: sub3(jc.jointLocal, segA.localOffset),
        anchorB: sub3(jc.jointLocal, segB.localOffset),
        relQuat: [0, 0, 0, 1],
        axisLocal: jc.axis,
        material: StructuralMaterialId.Steel,
        maxForce: jc.maxForce,
        maxMoment: jc.maxMoment,
        ductile: true,
        yieldRatio: 0.42,
        maxPlasticAngle: 0.65,
        compliance: 0,
      });
      bondIds.push(bondId);
    }

    props.push({
      id: lIdx,
      kind: 'lamp-post',
      basePos,
      bodyIds,
      bondIds,
      bent: false,
      snapped: false,
    });
  }

  return {
    bodies,
    bonds,
    cars,
    props,
    carParts,
    propParts,
    startBodyId,
    startBondId,
  };
}

// ---------------------------------------------------------------------------
// StreetPropsManager: Thermal Heating, Blast Interaction, Rubble Crush,
// Chain Explosions, Burnt Wreckage & Ductile Lamp-Post Tracking
// ---------------------------------------------------------------------------

const CAR_CHAIN_RADIUS = 7.2; // metres between car centers for fuel-tank chain detonation
const CAR_HEAT_RATE = 3.3; // 0 -> 1.0 in ~0.30 s under thermal eye beam
const CAR_BURN_DURATION = 7.0; // seconds burning wreck emits fire/black smoke
const BURN_EMIT_INTERVAL = 0.085; // seconds between ongoing wreck fire/soot puffs
const RUBBLE_CRUSH_MIN_MASS = 0.22; // tonnes
const RUBBLE_CRUSH_MIN_DOWN_SPEED = -3.0; // m/s (vz < -3.0)

export class StreetPropsManager {
  readonly cars: MultiPartCar[];
  readonly props: BendingProp[];

  private readonly initialCarCenters: Vec3[];
  private readonly initialPartHalfExtents: Map<number, Vec3>;
  private readonly carPartByBody = new Map<number, CarPartMeta>();
  private readonly propPartByBody = new Map<number, PropPartMeta>();
  private readonly carPartsList: CarPartMeta[][];
  private readonly propPartsList: PropPartMeta[][];
  private readonly bondToDetachablePartBody = new Map<number, number>();
  private readonly detachedPartBodyIds = new Set<number>();
  private readonly brokenBondIds = new Set<number>();
  private readonly burnEmitAccum: Float32Array;
  private readonly dirtyHeatCars = new Set<number>();
  private readonly seed: number;
  private rng: () => number;

  constructor(build: StreetPropsBuildResult, seed = 8804) {
    this.seed = seed;
    this.rng = createRng(seed);

    this.cars = build.cars.map((c) => ({
      ...c,
      center: [c.center[0], c.center[1], c.center[2]],
      bodyIds: [...c.bodyIds],
      panelBodyIds: [...c.panelBodyIds],
      wheelBodyIds: [...c.wheelBodyIds],
      bondIds: [...c.bondIds],
    }));

    this.props = build.props.map((p) => ({
      ...p,
      basePos: [p.basePos[0], p.basePos[1], p.basePos[2]],
      bodyIds: [...p.bodyIds],
      bondIds: [...p.bondIds],
    }));

    this.initialCarCenters = this.cars.map((c) => [c.center[0], c.center[1], c.center[2]]);
    this.initialPartHalfExtents = new Map();
    this.carPartsList = this.cars.map(() => []);
    this.propPartsList = this.props.map(() => []);
    this.burnEmitAccum = new Float32Array(this.cars.length);

    for (const part of build.carParts) {
      const cloned: CarPartMeta = {
        ...part,
        localOffset: [part.localOffset[0], part.localOffset[1], part.localOffset[2]],
        halfExtents: [part.halfExtents[0], part.halfExtents[1], part.halfExtents[2]],
      };
      this.carPartByBody.set(cloned.bodyId, cloned);
      this.carPartsList[cloned.carId]?.push(cloned);
      this.initialPartHalfExtents.set(cloned.bodyId, [
        cloned.halfExtents[0],
        cloned.halfExtents[1],
        cloned.halfExtents[2],
      ]);
    }

    for (const part of build.propParts) {
      const cloned: PropPartMeta = {
        ...part,
        localOffset: [part.localOffset[0], part.localOffset[1], part.localOffset[2]],
        halfExtents: [part.halfExtents[0], part.halfExtents[1], part.halfExtents[2]],
      };
      this.propPartByBody.set(cloned.bodyId, cloned);
      this.propPartsList[cloned.propId]?.push(cloned);
    }

    // Map each car's detachable bonds (indices 1..10) -> the detachable panel/wheel bodyId
    for (let c = 0; c < this.cars.length; c++) {
      const car = this.cars[c];
      for (let b = 0; b < CAR_BOND_SPECS.length && b < car.bondIds.length; b++) {
        const spec = CAR_BOND_SPECS[b];
        if (spec.detachable) {
          this.bondToDetachablePartBody.set(car.bondIds[b], car.bodyIds[spec.b]);
        }
      }
    }
  }

  /** Lookup car part metadata by GPU body index. */
  getCarPart(bodyId: number): CarPartMeta | undefined {
    return this.carPartByBody.get(bodyId);
  }

  /** Lookup lamp-post segment metadata by GPU body index. */
  getPropPart(bodyId: number): PropPartMeta | undefined {
    return this.propPartByBody.get(bodyId);
  }

  /** Wake a car with a chassis velocity and shared angular velocity. */
  wakeCar(carId: number, vel: Vec3 = [0, 0, 0], angVel: Vec3 = [0, 0, 0]): DynamicBodyPatch[] {
    const car = this.cars[carId];
    if (!car) return [];
    const parts = this.carPartsList[carId];
    const patches: DynamicBodyPatch[] = [];
    for (let i = 0; i < parts.length; i++) {
      const p = parts[i];
      let flags = p.flags;
      if (car.exploded) flags = (flags | BodyFlag.Burnt) >>> 0;
      if (car.heat > 0) flags = packBodyHeat(flags, car.heat);
      patches.push({
        index: p.bodyId,
        mass: p.dynamicMass,
        halfExtents: [p.halfExtents[0], p.halfExtents[1], p.halfExtents[2]],
        shapeId: SHAPE_OBB,
        vel: this.carPartVelocity(car, p, vel, angVel),
        angVel: [angVel[0], angVel[1], angVel[2]],
        flags,
      });
    }
    return patches;
  }

  /** Light a car's fuel-tank fuse so it detonates after `delaySec`. */
  igniteCar(carId: number, delaySec?: number, chained = false): void {
    const car = this.cars[carId];
    if (!car || car.exploded) return;

    const resolvedDelay =
      delaySec !== undefined
        ? Math.max(0, delaySec)
        : chained
          ? 0.28 + this.rng() * 0.24
          : 0.05;

    if (car.fuseTimer < 0) {
      car.fuseTimer = resolvedDelay;
      if (chained) {
        car.chained = true;
      }
    } else if (resolvedDelay < car.fuseTimer) {
      car.fuseTimer = resolvedDelay;
    }
  }

  /**
   * Apply thermal eye-beam heating to a car (`heat += dt * 3.3`, reaching 1.0 in ~0.3 s).
   * Returns true once the car reaches ignition temperature and lights its fuel-tank fuse.
   */
  heatCar(carId: number, dt: number): boolean {
    const car = this.cars[carId];
    if (!car || car.exploded || dt <= 0) return false;

    car.heat = Math.min(1.0, car.heat + dt * CAR_HEAT_RATE);
    this.dirtyHeatCars.add(carId);
    if (car.heat >= 1.0) {
      this.igniteCar(carId, 0.02, false);
      return true;
    }
    return false;
  }

  /** Analytic ray-AABB query against parked cars (for thermal eye-beam / click targeting). */
  raycastCar(origin: Vec3, dir: Vec3, maxDist = 220, bodiesData?: Float32Array): CarRaycastHit | null {
    const dLen = Math.hypot(dir[0], dir[1], dir[2]);
    if (dLen < 1e-8) return null;
    const dx = dir[0] / dLen;
    const dy = dir[1] / dLen;
    const dz = dir[2] / dLen;
    const invX = Math.abs(dx) > 1e-8 ? 1 / dx : 1e9;
    const invY = Math.abs(dy) > 1e-8 ? 1 / dy : 1e9;
    const invZ = Math.abs(dz) > 1e-8 ? 1 / dz : 1e9;

    let bestT = maxDist;
    let bestCarId = -1;
    let bestBodyId = -1;
    let bestNormal: Vec3 = [0, 0, 1];

    for (let i = 0; i < this.cars.length; i++) {
      const car = this.cars[i];
      let cx = car.center[0];
      let cy = car.center[1];
      let cz = car.center[2];
      if (bodiesData) {
        const off = car.chassisBodyId * BODY_STRIDE_FLOATS;
        if (off + B_POS_Z < bodiesData.length) {
          cx = bodiesData[off + B_POS_X];
          cy = bodiesData[off + B_POS_Y];
          cz = bodiesData[off + B_POS_Z] + 0.2;
        }
      }

      const c = Math.abs(Math.cos(car.heading));
      const s = Math.abs(Math.sin(car.heading));
      const hx = c * 2.15 + s * 1.0;
      const hy = s * 2.15 + c * 1.0;
      const hz = 0.72;

      const t1x = (cx - hx - origin[0]) * invX;
      const t2x = (cx + hx - origin[0]) * invX;
      const t1y = (cy - hy - origin[1]) * invY;
      const t2y = (cy + hy - origin[1]) * invY;
      const t1z = (cz - hz - origin[2]) * invZ;
      const t2z = (cz + hz - origin[2]) * invZ;

      const tMinX = Math.min(t1x, t2x);
      const tMaxX = Math.max(t1x, t2x);
      const tMinY = Math.min(t1y, t2y);
      const tMaxY = Math.max(t1y, t2y);
      const tMinZ = Math.min(t1z, t2z);
      const tMaxZ = Math.max(t1z, t2z);

      const tMin = Math.max(tMinX, tMinY, tMinZ);
      const tMax = Math.min(tMaxX, tMaxY, tMaxZ);
      if (tMax < Math.max(tMin, 0.01) || tMin >= bestT) continue;

      bestT = tMin >= 0.01 ? tMin : tMax;
      bestCarId = car.id;
      bestBodyId = car.chassisBodyId;

      if (tMin === tMinX) bestNormal = [dx > 0 ? -1 : 1, 0, 0];
      else if (tMin === tMinY) bestNormal = [0, dy > 0 ? -1 : 1, 0];
      else bestNormal = [0, 0, dz > 0 ? -1 : 1];
    }

    if (bestCarId < 0) return null;
    return {
      carId: bestCarId,
      bodyId: bestBodyId,
      t: bestT,
      point: [origin[0] + dx * bestT, origin[1] + dy * bestT, origin[2] + dz * bestT],
      normal: bestNormal,
    };
  }

  /**
   * Apply a blast or shockwave ring to parked cars and bending street lamp posts,
   * respecting optional wall-occlusion attenuation (0..1).
   */
  applyBlastToCarsAndProps(
    center: Vec3,
    radius: number,
    strength: number,
    occlusionFn?: (target: Vec3) => number,
    bodiesData?: Float32Array,
    sourceCarId?: number,
  ): StreetInteractionResult {
    this.syncCarCenters(bodiesData);

    const dynamicPatches: DynamicBodyPatch[] = [];
    const brokenBondIds: number[] = [];
    const crushPatches: CarCrushPatch[] = [];
    const debris: MicroDebrisSpawn[] = [];
    const fluidEmitters: FluidEmitter[] = [];
    const fluidPuffs: FluidPuffSpawn[] = [];
    const carsIgnited: number[] = [];
    const carsCrushed: number[] = [];
    const propsBent: number[] = [];

    const safeRadius = Math.max(0.5, radius);
    const wakeRange = safeRadius * 1.45;

    // 1. Cars within blast/shockwave envelope
    for (let i = 0; i < this.cars.length; i++) {
      const car = this.cars[i];
      if (car.id === sourceCarId) continue;
      const dx = car.center[0] - center[0];
      const dy = car.center[1] - center[1];
      const dz = car.center[2] - center[2];
      const dist = Math.hypot(dx, dy, dz);
      if (dist > wakeRange) continue;

      const atten = occlusionFn ? Math.max(0, Math.min(1, occlusionFn(car.center))) : 1.0;
      if (atten < 0.05) continue;

      const falloff = Math.pow(Math.max(0, 1 - dist / wakeRange), 1.15);
      const effStrength = strength * falloff * atten;
      if (effStrength < 0.35) continue;

      const outDir = normalize3([dx, dy, dz + 0.8], [0, 0, 1]);
      const pushSpeed = Math.min(14, effStrength * 0.52);
      const spinAxis = normalize3(cross3(outDir, [0, 0, 1]), [1, 0, 0]);
      const parts = this.carPartsList[i];

      // Release both joints of each door before its loose-panel impulse.
      if (dist <= safeRadius * 0.9 && effStrength >= 4.0) {
        for (let b = 1; b <= 6 && b < car.bondIds.length; b++) {
          const bondId = car.bondIds[b];
          if (!this.brokenBondIds.has(bondId)) {
            this.brokenBondIds.add(bondId);
            brokenBondIds.push(bondId);
            const detachedBody = this.bondToDetachablePartBody.get(bondId);
            if (detachedBody !== undefined) {
              this.detachedPartBodyIds.add(detachedBody);
            }
          }
        }
      }

      const frameVelocity: Vec3 = [
        outDir[0] * pushSpeed * 0.85,
        outDir[1] * pushSpeed * 0.85,
        Math.max(1.2, outDir[2] * pushSpeed * 0.85 + 1.8 * falloff * atten),
      ];
      const frameSpin: Vec3 = [
        spinAxis[0] * effStrength * 0.22 * 0.85,
        spinAxis[1] * effStrength * 0.22 * 0.85,
        (this.rng() - 0.5) * effStrength * 0.2,
      ];

      // The cabin and attached wheels inherit one rigid velocity field.
      for (let p = 0; p < parts.length; p++) {
        const part = parts[p];
        const detached = this.detachedPartBodyIds.has(part.bodyId);
        let flags = part.flags;
        if (car.exploded) flags = (flags | BodyFlag.Burnt) >>> 0;
        if (!car.exploded && car.heat > 0) flags = packBodyHeat(flags, car.heat);
        dynamicPatches.push({
          index: part.bodyId,
          mass: part.dynamicMass,
          halfExtents: [part.halfExtents[0], part.halfExtents[1], part.halfExtents[2]],
          shapeId: SHAPE_OBB,
          vel: detached
            ? [
              outDir[0] * pushSpeed * 1.25,
              outDir[1] * pushSpeed * 1.25,
              Math.max(1.2, outDir[2] * pushSpeed * 1.25 + 1.8 * falloff * atten),
            ]
            : this.carPartVelocity(car, part, frameVelocity, frameSpin),
          angVel: detached
            ? [
              spinAxis[0] * effStrength * 0.22 * 1.25,
              spinAxis[1] * effStrength * 0.22 * 1.25,
              (this.rng() - 0.5) * effStrength * 0.2,
            ]
            : frameSpin,
          flags,
        });
      }

      // Shatter car windshields into glittering GlassShard debris
      if (!car.exploded && dist <= safeRadius * 1.25 && effStrength >= 1.8) {
        this.emitWindshieldShards(car.center, outDir, Math.min(18, Math.round(8 + effStrength * 0.6)), debris);
      }

      // Ignite fuel tank when inside blast ignition radius (1.15 * radius) with sufficient unoccluded pressure
      if (!car.exploded && dist <= safeRadius * 1.15 && effStrength >= 2.2) {
        const wasUnlit = car.fuseTimer < 0;
        const delay = dist <= safeRadius * 0.55 ? 0.08 + this.rng() * 0.12 : 0.22 + this.rng() * 0.26;
        this.igniteCar(car.id, delay, false);
        if (wasUnlit) {
          carsIgnited.push(car.id);
        }
      }
    }

    // 2. Plastically bending steel lamp posts within blast range
    for (let i = 0; i < this.props.length; i++) {
      const prop = this.props[i];
      const probePos: Vec3 = [prop.basePos[0], prop.basePos[1], 3.2];
      const dx = probePos[0] - center[0];
      const dy = probePos[1] - center[1];
      const dz = probePos[2] - center[2];
      const dist = Math.hypot(dx, dy, dz);
      if (dist > wakeRange * 1.05) continue;

      const atten = occlusionFn ? Math.max(0, Math.min(1, occlusionFn(probePos))) : 1.0;
      if (atten < 0.05) continue;

      const falloff = Math.pow(Math.max(0, 1 - dist / (wakeRange * 1.05)), 1.1);
      const effStrength = strength * falloff * atten;
      if (effStrength < 0.5) continue;

      const horizDir = normalize3([dx, dy, 0], [1, 0, 0]);
      const bendAxis = normalize3(cross3([0, 0, 1], horizDir), [0, 1, 0]);
      const segs = this.propPartsList[i];

      // Keep heavy 12 t base footing stationary/planted while bending upper segments laterally
      for (let s = 0; s < segs.length; s++) {
        const seg = segs[s];
        const heightGain = s === 0 ? 0.02 : s === 1 ? 0.65 : s === 2 ? 1.15 : 1.35;
        const latSpeed = Math.min(14.0, effStrength * 0.58 * heightGain);
        const bendSpin = Math.min(7.5, effStrength * 0.32 * heightGain);

        dynamicPatches.push({
          index: seg.bodyId,
          mass: seg.dynamicMass,
          halfExtents: [seg.halfExtents[0], seg.halfExtents[1], seg.halfExtents[2]],
          shapeId: SHAPE_OBB,
          vel: [
            horizDir[0] * latSpeed,
            horizDir[1] * latSpeed,
            s === 0 ? 0 : Math.min(2.5, effStrength * 0.08 * heightGain),
          ],
          angVel: [
            bendAxis[0] * bendSpin,
            bendAxis[1] * bendSpin,
            0,
          ],
          flags: seg.flags,
        });
      }

      if (!prop.bent && effStrength >= 3.2) {
        prop.bent = true;
        propsBent.push(prop.id);
        this.emitSparks([prop.basePos[0], prop.basePos[1], 2.3], horizDir, 8, debris);
      }
    }

    return {
      dynamicPatches,
      brokenBondIds,
      crushPatches,
      debris,
      fluidEmitters,
      fluidPuffs,
      carsIgnited,
      carsCrushed,
      propsBent,
    };
  }

  /**
   * Inspect live GPU rigid-body & bond readback buffers to detect:
   *  1. Heavy falling rubble crushing parked cars (flattens cabin roof, shatters windshield, sparks, lights fuse)
   *  2. Detached car panels/wheels from broken GPU bonds
   *  3. Ductile plastic bending or snapping of street lamp posts
   */
  detectCrushAndImpacts(
    bodiesData: Float32Array,
    bodyCount: number,
    bondData?: Float32Array,
  ): StreetInteractionResult {
    this.syncCarCenters(bodiesData);

    const dynamicPatches: DynamicBodyPatch[] = [];
    const brokenBondIds: number[] = [];
    const crushPatches: CarCrushPatch[] = [];
    const debris: MicroDebrisSpawn[] = [];
    const fluidEmitters: FluidEmitter[] = [];
    const fluidPuffs: FluidPuffSpawn[] = [];
    const carsIgnited: number[] = [];
    const carsCrushed: number[] = [];
    const propsBent: number[] = [];

    const maxBodies = Math.min(bodyCount, Math.floor(bodiesData.length / BODY_STRIDE_FLOATS));

    // Precompute car AABBs for fast rubble-overlap detection
    const carCount = this.cars.length;
    const carMinX = new Float32Array(carCount);
    const carMaxX = new Float32Array(carCount);
    const carMinY = new Float32Array(carCount);
    const carMaxY = new Float32Array(carCount);
    const carMaxZ = new Float32Array(carCount);

    for (let c = 0; c < carCount; c++) {
      const car = this.cars[c];
      const cosH = Math.abs(Math.cos(car.heading));
      const sinH = Math.abs(Math.sin(car.heading));
      const hx = cosH * 2.25 + sinH * 1.15;
      const hy = sinH * 2.25 + cosH * 1.15;
      carMinX[c] = car.center[0] - hx;
      carMaxX[c] = car.center[0] + hx;
      carMinY[c] = car.center[1] - hy;
      carMaxY[c] = car.center[1] + hy;
      carMaxZ[c] = car.center[2] + 1.35;
    }

    // 1. Scan heavy falling dynamic rubble colliding onto cars or bending lamp posts
    for (let i = 0; i < maxBodies; i++) {
      const off = i * BODY_STRIDE_FLOATS;
      const invMass = bodiesData[off + B_INV_MASS];
      if (invMass <= 0) continue;

      const flags = f32ToU32Bits(bodiesData[off + B_FLAGS]);
      if ((flags & (BodyFlag.Static | BodyFlag.Parked | BodyFlag.Car | BodyFlag.Prop | BodyFlag.Kinematic)) !== 0) {
        continue;
      }

      const vz = bodiesData[off + B_VEL_Z];
      if (vz >= RUBBLE_CRUSH_MIN_DOWN_SPEED) continue;

      const mass = 1 / invMass;
      if (mass < RUBBLE_CRUSH_MIN_MASS) continue;

      const px = bodiesData[off + B_POS_X];
      const py = bodiesData[off + B_POS_Y];
      const pz = bodiesData[off + B_POS_Z];
      const hx = Math.max(0.25, bodiesData[off + B_HALF_X]);
      const hy = Math.max(0.25, bodiesData[off + B_HALF_Y]);
      const hz = Math.max(0.2, bodiesData[off + B_HALF_Z]);
      const rMinZ = pz - hz;
      const rMaxZ = pz + hz;

      // Check car crush
      if (rMinZ <= 2.4 && rMaxZ >= -0.1) {
        for (let c = 0; c < carCount; c++) {
          const car = this.cars[c];
          if (car.crushed) continue;
          if (
            px + hx >= carMinX[c] &&
            px - hx <= carMaxX[c] &&
            py + hy >= carMinY[c] &&
            py - hy <= carMaxY[c] &&
            rMinZ <= carMaxZ[c]
          ) {
            car.crushed = true;
            carsCrushed.push(car.id);

            // Flatten cabin roof half-extent (z * 0.45) and widen slightly
            const cabinPart = this.carPartByBody.get(car.cabinBodyId);
            if (cabinPart) {
              const scale: Vec3 = [1.06, 1.05, 0.45];
              cabinPart.halfExtents = [
                cabinPart.halfExtents[0] * scale[0],
                cabinPart.halfExtents[1] * scale[1],
                cabinPart.halfExtents[2] * scale[2],
              ];
              crushPatches.push({
                bodyId: car.cabinBodyId,
                scale,
                newHalfExtents: [
                  cabinPart.halfExtents[0],
                  cabinPart.halfExtents[1],
                  cabinPart.halfExtents[2],
                ],
              });
            }

            // Wake car parts with impact recoil
            const wakePatches = this.wakeCar(
              car.id,
              [(this.rng() - 0.5) * 2.2, (this.rng() - 0.5) * 2.2, 0.6],
              [(this.rng() - 0.5) * 1.5, (this.rng() - 0.5) * 1.5, 0],
            );
            for (let k = 0; k < wakePatches.length; k++) {
              dynamicPatches.push(wakePatches[k]);
            }

            // Shatter windshield + metal sparks + dust puff
            this.emitWindshieldShards(car.center, [0, 0, 1], 18, debris);
            this.emitSparks([car.center[0], car.center[1], car.center[2] + 0.5], [0, 0, 1], 16, debris);
            fluidPuffs.push({
              pos: [car.center[0], car.center[1], car.center[2] + 0.7],
              vel: [0, 0, 2.5],
              radius: 1.4,
              growRate: 1.6,
              life: 2.2,
              density: 0.55,
              temp: 0.1,
              kind: FluidPuffKind.Dust,
              color: [0.58, 0.56, 0.52],
            });

            // Light fuel-tank fuse so crushed car cooks off
            if (!car.exploded) {
              const wasUnlit = car.fuseTimer < 0;
              this.igniteCar(car.id, 0.35 + this.rng() * 0.25, false);
              if (wasUnlit) carsIgnited.push(car.id);
            }
          }
        }
      }

      // Check heavy rubble striking upper lamp-post shaft directly
      if (rMinZ <= 6.8 && rMaxZ >= 1.5) {
        for (let l = 0; l < this.props.length; l++) {
          const prop = this.props[l];
          if (prop.bent) continue;
          const distXY = Math.hypot(px - prop.basePos[0], py - prop.basePos[1]);
          if (distXY <= Math.max(hx, hy) + 0.95) {
            prop.bent = true;
            propsBent.push(prop.id);
            const pushDir = normalize3([prop.basePos[0] - px, prop.basePos[1] - py, 0], [1, 0, 0]);
            const bendAxis = normalize3(cross3([0, 0, 1], pushDir), [0, 1, 0]);
            const segs = this.propPartsList[l];
            for (let s = 1; s < segs.length; s++) {
              const seg = segs[s];
              dynamicPatches.push({
                index: seg.bodyId,
                mass: seg.dynamicMass,
                halfExtents: [seg.halfExtents[0], seg.halfExtents[1], seg.halfExtents[2]],
                shapeId: SHAPE_OBB,
                vel: [pushDir[0] * 4.5 * s, pushDir[1] * 4.5 * s, -1.5],
                angVel: [bendAxis[0] * 2.8 * s, bendAxis[1] * 2.8 * s, 0],
                flags: seg.flags,
              });
            }
            this.emitSparks([prop.basePos[0], prop.basePos[1], Math.min(5.5, pz)], pushDir, 10, debris);
          }
        }
      }
    }

    // 2. Inspect live GPU bond readback (if provided) for broken car parts & yielded lamp posts
    if (bondData && bondData.length >= BOND_STRIDE_FLOATS) {
      const maxBonds = Math.floor(bondData.length / BOND_STRIDE_FLOATS);

      for (let c = 0; c < this.cars.length; c++) {
        const car = this.cars[c];
        for (let b = 0; b < car.bondIds.length; b++) {
          const bondId = car.bondIds[b];
          if (bondId < 0 || bondId >= maxBonds) continue;
          const bFlags = f32ToU32Bits(bondData[bondId * BOND_STRIDE_FLOATS + BOND_OFF_FLAGS]);
          if ((bFlags & BondFlag.Broken) !== 0) {
            this.brokenBondIds.add(bondId);
            const partBody = this.bondToDetachablePartBody.get(bondId);
            if (partBody !== undefined) {
              this.detachedPartBodyIds.add(partBody);
            }
          }
        }
      }

      for (let l = 0; l < this.props.length; l++) {
        const prop = this.props[l];
        for (let b = 0; b < prop.bondIds.length; b++) {
          const bondId = prop.bondIds[b];
          if (bondId < 0 || bondId >= maxBonds) continue;
          const off = bondId * BOND_STRIDE_FLOATS;
          const bFlags = f32ToU32Bits(bondData[off + BOND_OFF_FLAGS]);
          const plasticAngle = bondData[off + BOND_OFF_PLASTIC_ANGLE];

          if ((bFlags & BondFlag.Broken) !== 0) {
            prop.snapped = true;
            if (!prop.bent) {
              prop.bent = true;
              propsBent.push(prop.id);
            }
          } else if ((bFlags & BondFlag.Yielded) !== 0 || plasticAngle > 0.04) {
            if (!prop.bent) {
              prop.bent = true;
              propsBent.push(prop.id);
            }
          }
        }
      }
    }

    // 3. Geometric tilt fallback for lamp posts (detects physical bending from bodiesData even without bondData)
    for (let l = 0; l < this.props.length; l++) {
      const prop = this.props[l];
      if (prop.bent) continue;
      const upperId = prop.bodyIds[2];
      const off = upperId * BODY_STRIDE_FLOATS;
      if (off + B_QUAT_W >= bodiesData.length) continue;

      const ux = bodiesData[off + B_POS_X];
      const uy = bodiesData[off + B_POS_Y];
      const driftXY = Math.hypot(ux - prop.basePos[0], uy - prop.basePos[1]);

      // Local +Z axis world z-component = 1 - 2*(qx^2 + qy^2); tilt > 0.18 rad => cos < 0.984
      const qx = bodiesData[off + B_QUAT_X];
      const qy = bodiesData[off + B_QUAT_Y];
      const upZ = 1 - 2 * (qx * qx + qy * qy);

      if (driftXY > 0.35 || upZ < 0.98) {
        prop.bent = true;
        propsBent.push(prop.id);
      }
    }

    return {
      dynamicPatches,
      brokenBondIds,
      crushPatches,
      debris,
      fluidEmitters,
      fluidPuffs,
      carsIgnited,
      carsCrushed,
      propsBent,
    };
  }

  /**
   * Advance car fuel-tank fuses, detonate expired cars (blowing off panels/wheels, flipping
   * burnt chassis/cabin, triggering chain fuses on neighbors within 7.2 m, emitting pressurized
   * fireball/soot fluid emitters & puffs + sparks/shards + explosion point light), and emit
   * ongoing licking flames & thick black smoke from burning wrecks.
   */
  step(dt: number, bodiesData?: Float32Array): StreetStepResult {
    this.syncCarCenters(bodiesData);

    const dynamicPatches: DynamicBodyPatch[] = [];
    const brokenBondIds: number[] = [];
    const burntBodyIds: number[] = [];
    const flagUpdates: { index: number; flags: number }[] = [];
    const heatUpdates: { index: number; heat: number }[] = [];
    const fluidEmitters: FluidEmitter[] = [];
    const fluidPuffs: FluidPuffSpawn[] = [];
    const debris: MicroDebrisSpawn[] = [];
    const lights: ExplosionLightState[] = [];
    const carBlasts: CarBlastDescriptor[] = [];
    const detonatedCarIds: number[] = [];

    if (dt <= 0) {
      return {
        dynamicPatches,
        brokenBondIds,
        burntBodyIds,
        flagUpdates,
        heatUpdates,
        fluidEmitters,
        fluidPuffs,
        debris,
        lights,
        carBlasts,
        detonatedCarIds,
      };
    }

    // Flush thermal beam heat updates for heated cars
    if (this.dirtyHeatCars.size > 0) {
      for (const carId of this.dirtyHeatCars) {
        const car = this.cars[carId];
        if (!car) continue;
        for (let k = 0; k < car.bodyIds.length; k++) {
          heatUpdates.push({ index: car.bodyIds[k], heat: car.heat });
        }
      }
      this.dirtyHeatCars.clear();
    }

    // 1. Tick fuses & detonate cars reaching 0
    for (let i = 0; i < this.cars.length; i++) {
      const car = this.cars[i];
      if (car.exploded || car.fuseTimer < 0) continue;

      car.fuseTimer -= dt;
      if (car.fuseTimer > 0) continue;

      // DETONATE CAR!
      car.exploded = true;
      car.fuseTimer = -1;
      car.burnRemaining = CAR_BURN_DURATION;
      car.heat = 0.38;
      detonatedCarIds.push(car.id);

      const cx = car.center[0];
      const cy = car.center[1];
      const cz = car.center[2];

      // Panels and one axle separate. Leaving the other axle attached keeps a readable wreck silhouette.
      const retainedAxle = this.rng() < 0.5 ? 7 : 9;
      for (let b = 1; b < car.bondIds.length; b++) {
        if (b === retainedAxle || b === retainedAxle + 1) continue;
        const bondId = car.bondIds[b];
        if (!this.brokenBondIds.has(bondId)) {
          this.brokenBondIds.add(bondId);
          brokenBondIds.push(bondId);
        }
        const detachedBody = this.bondToDetachablePartBody.get(bondId);
        if (detachedBody !== undefined) {
          this.detachedPartBodyIds.add(detachedBody);
        }
      }

      const parts = this.carPartsList[i];
      const rollSign = this.rng() < 0.5 ? 1 : -1;
      const frameVelocity = rotateXY([0.2, rollSign * (1.2 + this.rng() * 0.8), 2.3 + this.rng() * 0.7], car.heading);
      const frameSpin = rotateXY([rollSign * (1.2 + this.rng() * 0.7), 0.15, 0.22 * rollSign], car.heading);
      for (let p = 0; p < parts.length; p++) {
        const part = parts[p];
        const burntFlags = packBodyHeat(part.flags | BodyFlag.Burnt, wreckHeat(part.kind, car.heat));
        burntBodyIds.push(part.bodyId);
        flagUpdates.push({ index: part.bodyId, flags: burntFlags });

        const worldOff = rotateXY(part.localOffset, car.heading);
        let vel: Vec3;
        let angVel: Vec3;

        if (!this.detachedPartBodyIds.has(part.bodyId)) {
          vel = this.carPartVelocity(car, part, frameVelocity, frameSpin);
          angVel = frameSpin;
        } else {
          const outDir = normalize3([worldOff[0], worldOff[1], 0.55], [0, 0, 1]);
          const horizSpeed = 3.2 + this.rng() * 2.9;
          const upSpeed = 2.8 + this.rng() * 2.0;

          vel = [
            outDir[0] * horizSpeed + (this.rng() - 0.5) * 1.8,
            outDir[1] * horizSpeed + (this.rng() - 0.5) * 1.8,
            upSpeed,
          ];
          angVel = [
            (this.rng() - 0.5) * 20,
            (this.rng() - 0.5) * 20,
            (this.rng() - 0.5) * 16,
          ];
        }

        dynamicPatches.push({
          index: part.bodyId,
          mass: part.dynamicMass,
          halfExtents: [part.halfExtents[0], part.halfExtents[1], part.halfExtents[2]],
          shapeId: SHAPE_OBB,
          vel,
          angVel,
          flags: burntFlags,
        });
      }

      // Chain-detonate neighboring unexploded cars within 7.2 m
      for (let j = 0; j < this.cars.length; j++) {
        if (j === i) continue;
        const neighbor = this.cars[j];
        if (neighbor.exploded) continue;
        const dist = Math.hypot(neighbor.center[0] - cx, neighbor.center[1] - cy);
        if (dist <= CAR_CHAIN_RADIUS) {
          const chainDelay = 0.25 + this.rng() * 0.25;
          this.igniteCar(neighbor.id, chainDelay, true);
        }
      }

      // Pressurized explosion payload:
      // 1) Hot fireball + soot 3D FluidEmitter
      fluidEmitters.push({
        pos: [cx, cy, cz + 0.9],
        radius: 2.6,
        vel: [0, 0, 7.5],
        radialSpeed: 18.0,
        dust: 0.25,
        fire: 1.0,
        soot: 0.9,
      });

      // 2) Billowing orange fireball puffs + thick rolling black soot smoke puffs
      for (let k = 0; k < 28; k++) {
        const ang = this.rng() * Math.PI * 2;
        const elev = (this.rng() - 0.12) * Math.PI * 0.45;
        const r = 0.35 + this.rng() * 1.4;
        const spd = 4.5 + this.rng() * 8.5;
        fluidPuffs.push({
          pos: [cx + Math.cos(ang) * r, cy + Math.sin(ang) * r, cz + 0.4 + this.rng() * 1.1],
          vel: [
            Math.cos(ang) * Math.cos(elev) * spd,
            Math.sin(ang) * Math.cos(elev) * spd,
            4.0 + Math.sin(elev) * spd + this.rng() * 4.5,
          ],
          radius: 0.95 + this.rng() * 0.95,
          growRate: 2.4 + this.rng() * 1.8,
          life: 1.3 + this.rng() * 1.1,
          density: 0.85 + this.rng() * 0.15,
          temp: 0.85 + this.rng() * 0.15,
          kind: FluidPuffKind.Fire,
          color: [1.0, 0.42 + this.rng() * 0.18, 0.08],
        });
      }

      for (let k = 0; k < 24; k++) {
        const ang = this.rng() * Math.PI * 2;
        const r = 0.5 + this.rng() * 1.9;
        const spd = 3.0 + this.rng() * 5.8;
        fluidPuffs.push({
          pos: [cx + Math.cos(ang) * r, cy + Math.sin(ang) * r, cz + 0.9 + this.rng() * 1.4],
          vel: [Math.cos(ang) * spd, Math.sin(ang) * spd, 4.5 + this.rng() * 5.5],
          radius: 1.2 + this.rng() * 1.1,
          growRate: 1.8 + this.rng() * 1.4,
          life: 4.0 + this.rng() * 2.8,
          density: 0.78 + this.rng() * 0.2,
          temp: 0.05 + this.rng() * 0.1,
          kind: FluidPuffKind.Soot,
          color: [0.06, 0.06, 0.07],
        });
      }

      // 3) Micro-debris shower: shattered glass + incandescent sparks + molten slag
      this.emitWindshieldShards([cx, cy, cz + 0.4], [0, 0, 1], 18, debris);
      this.emitSparks([cx, cy, cz + 0.6], [0, 0, 1], 24, debris);
      for (let k = 0; k < 12; k++) {
        const ang = this.rng() * Math.PI * 2;
        const spd = 5.0 + this.rng() * 9.0;
        debris.push({
          pos: [cx + Math.cos(ang) * 0.7, cy + Math.sin(ang) * 0.7, cz + 0.6 + this.rng() * 0.6],
          vel: [Math.cos(ang) * spd, Math.sin(ang) * spd, 6.0 + this.rng() * 7.5],
          size: 0.06 + this.rng() * 0.07,
          kind: DebrisKind.MoltenSlag,
          color: [1.0, 0.46, 0.1],
          life: 2.2 + this.rng() * 1.6,
          heat: 0.92,
          angSpeed: 6 + this.rng() * 10,
        });
      }

      // 4) Flickering warm orange dynamic point light
      lights.push({
        pos: [cx, cy, cz + 1.8],
        intensity: 280,
        radius: 28,
        color: [1.0, 0.48, 0.14],
        age: 0,
        duration: 1.25,
      });

      // 5) Secondary blast descriptor for occluded pressure-wave & glass system
      carBlasts.push({
        carId: car.id,
        center: [cx, cy, cz + 0.8],
        radius: 5.5,
        strength: 16,
      });
    }

    // 2. Burning wrecks periodically emit licking orange flames & rising thick black soot smoke
    for (let i = 0; i < this.cars.length; i++) {
      const car = this.cars[i];
      if (!car.exploded || car.burnRemaining <= 0) continue;
      if (detonatedCarIds.includes(car.id)) continue;

      car.burnRemaining = Math.max(0, car.burnRemaining - dt);
      if (car.heat > 0) {
        car.heat = Math.max(0, car.heat - dt * 0.24);
        for (const part of this.carPartsList[i]) {
          heatUpdates.push({ index: part.bodyId, heat: wreckHeat(part.kind, car.heat) });
        }
      }
      this.burnEmitAccum[i] += dt;

      if (this.burnEmitAccum[i] >= BURN_EMIT_INTERVAL) {
        this.burnEmitAccum[i] -= BURN_EMIT_INTERVAL;
        const intensity = Math.min(1, car.burnRemaining / 2.5);
        const cx = car.center[0];
        const cy = car.center[1];
        const cz = car.center[2];

        fluidEmitters.push({
          pos: [cx + (this.rng() - 0.5) * 1.1, cy + (this.rng() - 0.5) * 0.7, cz + 0.6],
          radius: 1.35,
          vel: [(this.rng() - 0.5) * 1.0, (this.rng() - 0.5) * 1.0, 4.8 + intensity * 2.2],
          radialSpeed: 1.6,
          dust: 0.0,
          fire: 0.65 * intensity,
          soot: 0.85,
        });

        // Licking flame puff
        if (intensity > 0.15) {
          fluidPuffs.push({
            pos: [cx + (this.rng() - 0.5) * 1.2, cy + (this.rng() - 0.5) * 0.8, cz + 0.45],
            vel: [(this.rng() - 0.5) * 1.4, (this.rng() - 0.5) * 1.4, 3.2 + this.rng() * 2.4],
            radius: 0.55 + this.rng() * 0.45,
            growRate: 0.85,
            life: 0.65 + this.rng() * 0.45,
            density: 0.75 * intensity,
            temp: 0.78 + this.rng() * 0.2,
            kind: FluidPuffKind.Fire,
            color: [1.0, 0.38, 0.06],
          });
        }

        // Rising black fuel smoke puffs
        for (let s = 0; s < 2; s++) {
          fluidPuffs.push({
            pos: [cx + (this.rng() - 0.5) * 1.4, cy + (this.rng() - 0.5) * 0.9, cz + 0.9 + this.rng() * 0.5],
            vel: [(this.rng() - 0.5) * 1.8, (this.rng() - 0.5) * 1.8, 3.6 + this.rng() * 2.8],
            radius: 0.85 + this.rng() * 0.65,
            growRate: 1.15 + this.rng() * 0.7,
            life: 3.4 + this.rng() * 2.2,
            density: 0.68 + this.rng() * 0.2,
            temp: 0.04,
            kind: FluidPuffKind.Soot,
            color: [0.06, 0.06, 0.07],
          });
        }

        // Occasional rising ember spark
        if (this.rng() < 0.45 * intensity) {
          debris.push({
            pos: [cx + (this.rng() - 0.5) * 1.2, cy + (this.rng() - 0.5) * 0.8, cz + 0.6],
            vel: [(this.rng() - 0.5) * 2.4, (this.rng() - 0.5) * 2.4, 3.5 + this.rng() * 3.5],
            size: 0.035 + this.rng() * 0.025,
            kind: DebrisKind.Spark,
            color: [1.0, 0.62, 0.16],
            life: 0.9 + this.rng() * 0.8,
            heat: 1.0,
            angSpeed: 10,
          });
        }
      }
    }

    return {
      dynamicPatches,
      brokenBondIds,
      burntBodyIds,
      flagUpdates,
      heatUpdates,
      fluidEmitters,
      fluidPuffs,
      debris,
      lights,
      carBlasts,
      detonatedCarIds,
    };
  }

  /** Return live M4 car & lamp-post telemetry counters. */
  getStats(): StreetPropsStats {
    let carsExploded = 0;
    let carsCrushed = 0;
    let carsChainExploded = 0;
    for (let i = 0; i < this.cars.length; i++) {
      const c = this.cars[i];
      if (c.exploded) {
        carsExploded++;
        if (c.chained) carsChainExploded++;
      }
      if (c.crushed) carsCrushed++;
    }

    let lampPostsBent = 0;
    for (let i = 0; i < this.props.length; i++) {
      if (this.props[i].bent) lampPostsBent++;
    }

    return {
      carsTotal: this.cars.length,
      carsExploded,
      carsCrushed,
      carsChainExploded,
      carPartsDetached: this.detachedPartBodyIds.size,
      lampPostsTotal: this.props.length,
      lampPostsBent,
    };
  }

  /** Reset all cars and lamp posts to pristine initial state. */
  reset(): void {
    this.rng = createRng(this.seed);
    this.detachedPartBodyIds.clear();
    this.brokenBondIds.clear();
    this.dirtyHeatCars.clear();
    this.burnEmitAccum.fill(0);

    for (let i = 0; i < this.cars.length; i++) {
      const c = this.cars[i];
      const initCenter = this.initialCarCenters[i];
      c.center = [initCenter[0], initCenter[1], initCenter[2]];
      c.heat = 0;
      c.fuseTimer = -1;
      c.crushed = false;
      c.exploded = false;
      c.chained = false;
      c.burnRemaining = 0;
    }

    for (const [bodyId, initHalf] of this.initialPartHalfExtents) {
      const part = this.carPartByBody.get(bodyId);
      if (part) {
        part.halfExtents = [initHalf[0], initHalf[1], initHalf[2]];
      }
    }

    for (let i = 0; i < this.props.length; i++) {
      this.props[i].bent = false;
      this.props[i].snapped = false;
    }
  }

  // -------------------------------------------------------------------------
  // Internal Helpers
  // -------------------------------------------------------------------------

  private carPartVelocity(car: MultiPartCar, part: CarPartMeta, velocity: Vec3, spin: Vec3): Vec3 {
    const chassisOffset = this.carPartByBody.get(car.chassisBodyId)?.localOffset ?? [0, 0, 0];
    const offset = rotateXY(sub3(part.localOffset, chassisOffset), car.heading);
    return add3(velocity, cross3(spin, offset));
  }

  private syncCarCenters(bodiesData?: Float32Array): void {
    if (!bodiesData) return;
    for (let i = 0; i < this.cars.length; i++) {
      const car = this.cars[i];
      const off = car.chassisBodyId * BODY_STRIDE_FLOATS;
      if (off + B_POS_Z < bodiesData.length) {
        const px = bodiesData[off + B_POS_X];
        const py = bodiesData[off + B_POS_Y];
        const pz = bodiesData[off + B_POS_Z];
        if (Number.isFinite(px) && Number.isFinite(py) && Number.isFinite(pz)) {
          car.center = [px, py, pz + 0.2];
        }
      }
    }
  }

  private emitWindshieldShards(
    center: Vec3,
    biasDir: Vec3,
    count: number,
    out: MicroDebrisSpawn[],
  ): void {
    for (let k = 0; k < count; k++) {
      const ang = this.rng() * Math.PI * 2;
      const spd = 3.5 + this.rng() * 7.5;
      out.push({
        pos: [
          center[0] + (this.rng() - 0.5) * 1.4,
          center[1] + (this.rng() - 0.5) * 1.2,
          center[2] + 0.45 + this.rng() * 0.35,
        ],
        vel: [
          Math.cos(ang) * spd * 0.7 + biasDir[0] * 3.0,
          Math.sin(ang) * spd * 0.7 + biasDir[1] * 3.0,
          2.5 + this.rng() * 5.0 + Math.max(0, biasDir[2]) * 2.0,
        ],
        size: glassShardSize(this.rng()) * 0.8,
        kind: DebrisKind.GlassShard,
        color: glassShardColor(0.4),
        life: 6.0 + this.rng() * 4.0,
        heat: 0,
        angSpeed: 8 + this.rng() * 14,
      });
    }
  }

  private emitSparks(
    center: Vec3,
    biasDir: Vec3,
    count: number,
    out: MicroDebrisSpawn[],
  ): void {
    for (let k = 0; k < count; k++) {
      const ang = this.rng() * Math.PI * 2;
      const spd = 6.0 + this.rng() * 12.0;
      out.push({
        pos: [
          center[0] + (this.rng() - 0.5) * 0.9,
          center[1] + (this.rng() - 0.5) * 0.9,
          center[2] + this.rng() * 0.5,
        ],
        vel: [
          Math.cos(ang) * spd + biasDir[0] * 2.5,
          Math.sin(ang) * spd + biasDir[1] * 2.5,
          4.5 + this.rng() * 8.5,
        ],
        size: 0.03 + this.rng() * 0.035,
        kind: DebrisKind.Spark,
        color: [1.0, 0.72 + this.rng() * 0.22, 0.2],
        life: 0.8 + this.rng() * 0.9,
        heat: 1.0,
        angSpeed: 12 + this.rng() * 12,
      });
    }
  }
}
