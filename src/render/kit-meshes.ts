// The precast kit drawn on the live physics pieces. One instanced mesh per kit node; each instance
// is a body. The vertex shader reads the body's pose and live half extents straight from the
// solver's storage buffer (zero copy), so the kit moves, tilts and falls with the piece. Near the
// camera a building piece wears its kit mesh; past KIT_DISTANCE, or once it fractures, the textured
// box in world-v2-render.ts draws it instead (building-kit.ts drawnBy).

import {
  abs,
  attribute,
  bitAnd,
  cameraPosition,
  clamp,
  dot,
  float,
  floatBitsToUint,
  fract,
  length,
  max,
  mix,
  mx_fractal_noise_float,
  mx_noise_float,
  mx_worley_noise_float,
  normalGeometry,
  normalize,
  positionGeometry,
  positionWorld,
  pow,
  reflect,
  select,
  shiftRight,
  sin,
  smoothstep,
  transformNormalToView,
  uint,
  uniform,
  uniformArray,
  varying,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import * as THREE from 'three/webgpu';
import { BODY_HEAT_SHIFT, BODY_PAINT_SHIFT, BODY_VEC4_COUNT, BodyFlag, SHAPE_OBB, type HeroElementKind, type Vec3 } from '../physics/types.ts';
import {
  classifyKitPiece,
  KIT_DISTANCE,
  KIT_DRESSING_DISTANCE,
  KIT_LIST_MARGIN,
  KIT_MATERIALS,
  KIT_NODE_NAMES,
  KIT_NODES,
  KIT_RELIST_STEP,
  KIT_RELIST_TURN,
  listKitInstances,
  viewConeHalfAngle,
  WINDOW_PIER,
  type KitGeometryData,
  type KitMaterialName,
  type KitMeshName,
} from './building-kit.ts';
import { fragmentNodeName, type LoadedKit } from './building-kit-glb.ts';
import { kitFragmentShape, type KitHullLibrary } from '../destruction/kit-fragments.ts';
import { skyColor } from './golden-hour.ts';
import { AO_PREPASS_SKIP, SCREEN_AO_MASK } from './post-pipeline.ts';
import { boxProject, precastToneNode, toneGrey, toneKeepHue, triplanar, type ScannedTextures } from './scanned-textures.ts';
import { rotateByQuat, stencilInkNode, type N } from './tsl-helpers.ts';

/** district-v2.ts BRICK_TONE_START: rc-concrete buildings with a tone from 3 up have punched windows. */
export const PUNCHED_TONE_START = 3;

/**
 * building-kit.ts detailDrawn as a shader node: the body's detailed mesh draws it while it is
 * listed, intact and within `cut` of the eye; its coarse drawing (box or planar cell) otherwise.
 * The kit meshes, the box pass (world-v2-render.ts) and both fragment drawings all test this.
 */
export function detailDrawnNode(listed: N, intact: N, distance: N, cut: number): N {
  return listed.and(intact).and(distance.lessThanEqual(cut));
}

/** One building, as world-v2.ts's DistrictV2Data describes it. */
export interface KitBuildingSource {
  bodyOffset: number;
  bodyCount: number;
  spec: { id: number; archetype: string; storeys: number; facadeTone: number };
  data: {
    center: readonly [number, number];
    storeys: number;
    pieces: readonly { kind: HeroElementKind; storey: number; halfExtents: Vec3; pos: Vec3; face?: number }[];
    bayHeights?: { nx: number; ny: number; h: readonly number[] };
  };
}

interface KitList {
  name: KitMeshName;
  /** Every body that wears this mesh. */
  bodies: Int32Array;
  quarters: Uint8Array;
  /** Metres added to each end of the long axis while standing (building-kit.ts KitAssignment.extend). */
  extends: Float32Array;
  /** Per body, the instance's fourth value: the window piers' shift to their bay's centre (KitAssignment.pierShift). */
  shifts: Float32Array;
  /** Drawn only within KIT_DRESSING_DISTANCE: the ceilings and desks indoors. */
  dressing: boolean;
  /** Drawn only while its piece stands: the dressing, and the window piers on their sills. */
  standingOnly: boolean;
  geometry: THREE.InstancedBufferGeometry;
  mesh: THREE.Mesh;
  inst: THREE.InstancedBufferAttribute;
  inkA: THREE.InstancedBufferAttribute;
  inkB: THREE.InstancedBufferAttribute;
}

export interface KitMeshesOptions {
  scene: THREE.Scene;
  /** The solver's body storage buffer, as a read-only vec4 node. */
  bodyNode: N;
  maxBodies: number;
  kit: LoadedKit;
  textures: ScannedTextures;
  digitAtlas: THREE.Texture;
  sunDir: N;
  kitDistance?: number;
}

export class KitMeshes {
  /** The eye the kit's distance cut is measured from (the box pass reads it too). */
  readonly uEye = uniform(new THREE.Vector3());
  readonly kitDistance: number;
  /** Cull the lists to the view (?kitcull=0 turns it off, for measuring). */
  private readonly cull = new URLSearchParams(location.search).get('kitcull') !== '0';
  /** Per body: 1 while a kit list holds it, so the box pass leaves it to the kit when near. */
  readonly listedAttr: THREE.InstancedBufferAttribute;
  /** Per body: 1 for a piece of a glass tower (glass-towers.ts), so its far box shades as curtain wall. */
  readonly glassTowerAttr: THREE.InstancedBufferAttribute;

  private readonly opts: KitMeshesOptions;
  private lists: KitList[] = [];
  private rest = new Float32Array(0);
  private ink: { a: Float32Array; b: Float32Array } | null = null;
  private readonly listedAt = new THREE.Vector3(1e9, 1e9, 1e9);
  private readonly listedFacing = new THREE.Vector3();
  private listedFov = 0;
  private readonly forward = new THREE.Vector3();
  private readonly materials = new Map<KitMeshName, THREE.MeshStandardNodeMaterial>();
  private towers: number[] = [];
  /** Bodies kept listed whatever the relist finds: the halves of cut kit pieces, drawn by kit-cut-meshes.ts. */
  private readonly pinned = new Set<number>();

  constructor(opts: KitMeshesOptions) {
    this.opts = opts;
    this.kitDistance = opts.kitDistance ?? KIT_DISTANCE;
    this.listedAttr = new THREE.InstancedBufferAttribute(new Float32Array(opts.maxBodies), 1);
    this.glassTowerAttr = new THREE.InstancedBufferAttribute(new Float32Array(opts.maxBodies), 1);
  }

  /**
   * Which kit mesh every building body wears (building-kit.ts classifyKitPiece), and one
   * instanced mesh per node. `rest` is each body's spawn position, `inkA` and `inkB` the painted
   * number's placement per body (world-v2-render.ts syncBuildingNumbers).
   */
  build(buildings: readonly KitBuildingSource[], glassTowers: ReadonlySet<number>, rest: readonly { pos: Vec3 }[], inkA: Float32Array, inkB: Float32Array): void {
    this.clear();
    this.towers = [...glassTowers].sort((a, b) => a - b);
    const { maxBodies } = this.opts;
    const per = new Map<KitMeshName, { bodies: number[]; quarters: number[]; extends: number[]; shifts: number[] }>();
    const push = (name: KitMeshName, body: number, quarter: number, extend = 0, shift = 0) => {
      let e = per.get(name);
      if (!e) per.set(name, (e = { bodies: [], quarters: [], extends: [], shifts: [] }));
      e.bodies.push(body);
      e.quarters.push(quarter);
      e.extends.push(extend);
      e.shifts.push(shift);
    };
    this.rest = new Float32Array(maxBodies * 3);
    for (let i = 0; i < rest.length && i < maxBodies; i++) this.rest.set(rest[i].pos, i * 3);
    const tower = this.glassTowerAttr.array as Float32Array;
    tower.fill(0);
    for (const entry of buildings) {
      const glassTower = glassTowers.has(entry.spec.id);
      const info = {
        center: entry.data.center,
        storeys: entry.data.storeys,
        glassTower,
        punched: entry.spec.archetype === 'rc-concrete' && entry.spec.facadeTone >= PUNCHED_TONE_START,
        bays: entry.data.bayHeights,
      };
      for (let local = 0; local < entry.bodyCount && local < entry.data.pieces.length; local++) {
        const body = entry.bodyOffset + local;
        if (body >= maxBodies) break;
        if (glassTower) tower[body] = 1;
        const a = classifyKitPiece(entry.data.pieces[local], info);
        if (!a.node) continue;
        push(a.node, body, a.quarter, a.extend);
        if (a.ceiling) push('slab_ceiling', body, 0);
        if (a.desks) push('desk_cluster', body, body & 3);
        // (the piers reach the sill's ends as drawn, so they take its extend; the upstand rides on the sill)
        if (a.piers) push(WINDOW_PIER, body, a.quarter, a.extend, a.pierShift);
        if (a.upstand) push('roof_upstand', body, a.quarter, a.extend);
      }
    }
    this.glassTowerAttr.needsUpdate = true;
    this.ink = { a: inkA, b: inkB };
    for (const name of [...KIT_NODE_NAMES, WINDOW_PIER] as KitMeshName[]) {
      const e = per.get(name);
      const data = this.opts.kit.nodes[name];
      if (!e || !data) continue;
      const n = e.bodies.length;
      const geometry = new THREE.InstancedBufferGeometry();
      geometry.setAttribute('position', new THREE.BufferAttribute(data.positions, 3));
      geometry.setAttribute('normal', new THREE.BufferAttribute(data.normals, 3));
      geometry.setAttribute('uv', new THREE.BufferAttribute(data.uvs, 2));
      geometry.setAttribute('aKitCol', new THREE.BufferAttribute(data.colors, 3));
      geometry.setAttribute('aKitMat', new THREE.BufferAttribute(data.materials, 1));
      if (data.index) geometry.setIndex(new THREE.BufferAttribute(data.index, 1));
      const inst = new THREE.InstancedBufferAttribute(new Float32Array(n * 4), 4);
      const listInkA = new THREE.InstancedBufferAttribute(new Float32Array(n * 4), 4);
      const listInkB = new THREE.InstancedBufferAttribute(new Float32Array(n * 4), 4);
      for (const a of [inst, listInkA, listInkB]) a.setUsage(THREE.DynamicDrawUsage);
      geometry.setAttribute('aKitInst', inst);
      geometry.setAttribute('aInkA', listInkA);
      geometry.setAttribute('aInkB', listInkB);
      geometry.instanceCount = 0;
      const dressing = name === 'slab_ceiling' || name === 'desk_cluster';
      const standingOnly = dressing || name === WINDOW_PIER;
      const mesh = new THREE.Mesh(geometry, this.material(name, dressing, standingOnly));
      mesh.frustumCulled = false;
      // (ceilings and desks sit indoors; the piers stand in the facade and do cast)
      mesh.castShadow = name !== 'slab_ceiling' && name !== 'desk_cluster';
      // (the AO prepass draws the facade, frame and slabs; the furniture indoors is left out of it)
      if (name === 'slab_ceiling' || name === 'desk_cluster') mesh.layers.set(AO_PREPASS_SKIP);
      mesh.receiveShadow = true;
      this.opts.scene.add(mesh);
      this.lists.push({
        name, bodies: Int32Array.from(e.bodies), quarters: Uint8Array.from(e.quarters), extends: Float32Array.from(e.extends), shifts: Float32Array.from(e.shifts),
        dressing, standingOnly, geometry, mesh, inst, inkA: listInkA, inkB: listInkB,
      });
    }
    this.listedAt.set(1e9, 1e9, 1e9);
  }

  /**
   * Point the distance cut at the camera, and relist the instances near it and in its view once it
   * has moved or turned far enough (building-kit.ts listKitInstances). Off-view pieces are left to
   * their boxes, which every pass draws anyway, so the kit costs only what is on screen.
   */
  update(camera: THREE.Camera): void {
    const eye = camera.position;
    this.uEye.value.copy(eye);
    camera.getWorldDirection(this.forward);
    const persp = camera as THREE.PerspectiveCamera;
    const fov = persp.isPerspectiveCamera ? persp.fov * (persp.aspect >= 1 ? 1 : 1 / persp.aspect) : 90;
    const turned = this.forward.dot(this.listedFacing) < Math.cos((KIT_RELIST_TURN * Math.PI) / 180);
    if (eye.distanceToSquared(this.listedAt) < KIT_RELIST_STEP * KIT_RELIST_STEP && !turned && fov === this.listedFov) return;
    this.listedAt.copy(eye);
    this.listedFacing.copy(this.forward);
    this.listedFov = fov;
    if (!this.ink) return;
    const listed = this.listedAttr.array as Float32Array;
    listed.fill(0);
    const { a: inkA, b: inkB } = this.ink;
    const at: [number, number, number] = [eye.x, eye.y, eye.z];
    const half = persp.isPerspectiveCamera ? viewConeHalfAngle(persp.fov, persp.aspect) : Math.PI;
    const cone = this.cull ? { eye: at, forward: [this.forward.x, this.forward.y, this.forward.z] as const, cosHalfAngle: Math.cos(Math.min(half, Math.PI)) } : undefined;
    for (const l of this.lists) {
      const reach = l.dressing ? KIT_DRESSING_DISTANCE + 4 : this.kitDistance + KIT_LIST_MARGIN;
      const near = listKitInstances(l.bodies, this.rest, at, reach, cone);
      const inst = l.inst.array as Float32Array;
      const la = l.inkA.array as Float32Array;
      const lb = l.inkB.array as Float32Array;
      near.forEach((i, k) => {
        const b = l.bodies[i];
        inst[k * 4] = b;
        inst[k * 4 + 1] = l.quarters[i];
        inst[k * 4 + 2] = l.extends[i];
        inst[k * 4 + 3] = l.shifts[i];
        for (let c = 0; c < 4; c++) {
          la[k * 4 + c] = inkA[b * 4 + c];
          lb[k * 4 + c] = inkB[b * 4 + c];
        }
        // (a part riding on another piece's body leaves the box decision to that piece's own list)
        if (!l.standingOnly && !KIT_NODES[l.name].ride) listed[b] = 1;
      });
      l.geometry.instanceCount = near.length;
      for (const a of [l.inst, l.inkA, l.inkB]) {
        a.clearUpdateRanges();
        a.addUpdateRange(0, near.length * 4);
        a.needsUpdate = true;
      }
    }
    for (const b of this.pinned) listed[b] = 1;
    this.listedAttr.needsUpdate = true;
  }

  /**
   * Keep `bodies` listed (or stop, `on` false), so the box pass leaves them to another kit drawing
   * while near: the halves of a cut kit piece (kit-cut-meshes.ts).
   */
  pin(bodies: readonly number[], on = true): void {
    const listed = this.listedAttr.array as Float32Array;
    for (const b of bodies) {
      if (b < 0 || b >= listed.length) continue;
      if (on) this.pinned.add(b);
      else this.pinned.delete(b);
      listed[b] = on ? 1 : 0;
    }
    this.listedAttr.needsUpdate = true;
  }

  /** Stop keeping any body listed (the world was reset). */
  unpinAll(): void {
    this.pin([...this.pinned], false);
  }

  /** Each body's painted-number placement (world-v2-render.ts syncBuildingNumbers), once built. */
  inkArrays(): { a: Float32Array; b: Float32Array } | null {
    return this.ink;
  }

  /** What the kit drew from, its triangles per node and its instance counts, for the tools. */
  report(): { summary: string; glassTowers: number[]; from: Record<string, string>; triangles: Record<string, number>; listed: Record<string, number>; total: Record<string, number> } {
    const listed: Record<string, number> = {};
    const total: Record<string, number> = {};
    for (const l of this.lists) {
      listed[l.name] = l.geometry.instanceCount;
      total[l.name] = l.bodies.length;
    }
    const { kit } = this.opts;
    return { summary: kit.summary, glassTowers: [...this.towers], from: { ...kit.from }, triangles: { ...kit.triangles } as Record<string, number>, listed, total };
  }

  dispose(): void {
    this.clear();
    for (const m of this.materials.values()) m.dispose();
    this.materials.clear();
  }

  private clear(): void {
    for (const l of this.lists) {
      this.opts.scene.remove(l.mesh);
      l.geometry.dispose();
    }
    this.lists = [];
  }

  private material(name: KitMeshName, dressing: boolean, standingOnly: boolean): THREE.MeshStandardNodeMaterial {
    let m = this.materials.get(name);
    if (!m) this.materials.set(name, (m = this.createMaterial(name, dressing, standingOnly)));
    return m;
  }

  /**
   * One kit node's material. The vertex stage: each kit vertex divided by the node's nominal half
   * extents, turned by the instance's quarter turns and multiplied by the body's live half extents
   * (building-kit.ts kitToPiece), then posed by the body. The fragment stage: the slot's material
   * from the scans, the baked occlusion, wear and grime, water staining, the painted number and
   * the beams' heat.
   */
  private createMaterial(name: KitMeshName, dressing: boolean, standingOnly: boolean): THREE.MeshStandardNodeMaterial {
    const { bodyNode } = this.opts;
    const spec = KIT_NODES[name];
    const inst: N = attribute('aKitInst', 'vec4');
    const bodyId: N = uint(inst.x);
    const quarter: N = inst.y;
    const at = bodyId.mul(BODY_VEC4_COUNT);
    const pos: N = bodyNode.element(at).xyz;
    const quat: N = bodyNode.element(at.add(1));
    const flagsU: N = floatBitsToUint(bodyNode.element(at.add(3)).w);
    const halfAndShape: N = bodyNode.element(at.add(5));
    const shapeU: N = floatBitsToUint(halfAndShape.w);
    // While it stands, a facade panel or parapet run is drawn a little longer along its long axis
    // (aKitInst.z metres each end) to close the reveal or the corner; once released, its true size.
    const standing: N = bitAnd(flagsU, uint(BodyFlag.Static)).notEqual(uint(0));
    const extend: N = select(standing, inst.z, float(0));
    const longIsX: N = abs(quarter.sub(1)).greaterThan(0.5).and(abs(quarter.sub(3)).greaterThan(0.5));
    const h: N = halfAndShape.xyz.add(select(longIsX, vec3(extend, 0, 0), vec3(0, extend, 0)));
    const hidden: N = bitAnd(flagsU, uint(BodyFlag.Parked | BodyFlag.Kinematic)).notEqual(uint(0));
    const intact: N = bitAnd(flagsU, uint(BodyFlag.FracturedChunk)).equal(uint(0));
    // (an instance is in the list, so listed; the box pass reads the same list's flag per body)
    let show: N = shapeU.equal(uint(SHAPE_OBB)).and(h.x.greaterThan(1e-5)).and(hidden.not())
      .and(detailDrawnNode(float(1).greaterThan(0), intact, length(pos.sub(this.uEye)), dressing ? KIT_DRESSING_DISTANCE : this.kitDistance));
    if (standingOnly) show = show.and(standing);

    const [n0, n1, n2] = spec.nominal;
    const scaleXY = spec.xy === 'scale';
    const scaleZ = spec.z === 'scale';
    const turn = (v: N): N => {
      const q1: N = abs(quarter.sub(1)).lessThan(0.5);
      const q2: N = abs(quarter.sub(2)).lessThan(0.5);
      const q3: N = abs(quarter.sub(3)).lessThan(0.5);
      return select(q1, vec3(v.y.negate(), v.x, v.z), select(q2, vec3(v.x.negate(), v.y.negate(), v.z), select(q3, vec3(v.y, v.x.negate(), v.z), v)));
    };
    const g: N = positionGeometry;
    const ng: N = normalGeometry;
    let local: N;
    let nLocal: N;
    // (the piece's long half length as drawn, read in the kit frame: on odd turns it is the piece's Y)
    const longHalf: N = select(longIsX, h.x, h.y);
    if (spec.ride) {
      // A part riding on its piece (building-kit.ts kitToPiece): X stretched to the piece's drawn
      // length, Y and Z in metres, moved by the offset, then turned.
      const [o0, o1, o2] = spec.ride.offset;
      const k: N = longHalf.div(n0);
      local = turn(vec3(g.x.mul(k).add(o0), g.y.add(o1), g.z.add(o2)));
      nLocal = normalize(turn(vec3(ng.x.div(max(k, 1e-4)), ng.y, ng.z)));
    } else {
      // The window piers are drawn about their bay's centre (aKitInst.w), clipped to the sill as drawn.
      const gx: N = name === WINDOW_PIER ? clamp(g.x.add(inst.w), longHalf.negate(), longHalf) : g.x;
      const unit: N = vec3(scaleXY ? gx.div(n0) : gx, scaleXY ? g.y.div(n1) : g.y, scaleZ ? g.z.div(n2) : g.z);
      const turned: N = turn(unit);
      local = vec3(scaleXY ? turned.x.mul(h.x) : turned.x, scaleXY ? turned.y.mul(h.y) : turned.y, scaleZ ? turned.z.mul(h.z) : turned.z);
      // (desks sit on the slab's top face)
      if (name === 'desk_cluster') local = local.add(vec3(0, 0, h.z));
      // Normals take the inverse of the stretch: times the nominal, turned, divided by the live half extents.
      const nUnit: N = vec3(scaleXY ? ng.x.mul(n0) : ng.x, scaleXY ? ng.y.mul(n1) : ng.y, scaleZ ? ng.z.mul(n2) : ng.z);
      const nTurned: N = turn(nUnit);
      nLocal = normalize(vec3(
        scaleXY ? nTurned.x.div(max(h.x, 1e-4)) : nTurned.x,
        scaleXY ? nTurned.y.div(max(h.y, 1e-4)) : nTurned.y,
        scaleZ ? nTurned.z.div(max(h.z, 1e-4)) : nTurned.z,
      ));
    }
    const worldPos: N = rotateByQuat(quat, local).add(pos);

    const material = new THREE.MeshStandardNodeMaterial();
    material.positionNode = select(show, worldPos, vec3(0, 0, -5000));
    shadeKit(material, this.opts, name, { local, nLocal, quat, flagsU, hashId: bodyId });
    return material;
  }
}

/** What the kit shading reads from a vertex stage: the piece-frame position and normal, the pose and the body. */
export interface KitStage {
  /** Position in the piece's own frame at its live size (m). */
  local: N;
  /** Normal in the piece's own frame. */
  nLocal: N;
  /** The piece's orientation. */
  quat: N;
  /** The body's flags (paint tone, heat). */
  flagsU: N;
  /** The body the wear and staining noise is seeded from (a fragment uses its parent's). */
  hashId: N;
}

/**
 * One kit node's surface: the slot's material from the scans, the baked occlusion, wear and grime,
 * water staining, the painted number, the beams' heat, and the broken faces and rebar of the
 * pre-broken fragments. Shared by the kit meshes and their fragments, so a panel and the pieces it
 * breaks into wear the same surface in the same place.
 */
export function shadeKit(material: THREE.MeshStandardNodeMaterial, opts: KitMeshesOptions, name: KitMeshName | 'fragment', stage: KitStage): void {
  const { textures: T } = opts;
  const { flagsU } = stage;
  const vLocal: N = varying(stage.local);
  const vN: N = varying(stage.nLocal);
  const vQuat: N = varying(stage.quat);
  const paintU: N = bitAnd(shiftRight(flagsU, uint(BODY_PAINT_SHIFT)), uint(0x0f));
  const heatF: N = float(bitAnd(shiftRight(flagsU, uint(BODY_HEAT_SHIFT)), uint(0xff))).div(255.0);
  const vBody: N = varying(vec4(float(paintU), heatF, fract(sin(float(stage.hashId).mul(12.9898).add(78.233)).mul(43758.5453)), 0));
  const vMat: N = varying(attribute('aKitMat', 'float'));
  const vCol: N = varying(attribute('aKitCol', 'vec3'));
  const is = (slot: KitMaterialName): N => abs(vMat.sub(KIT_MATERIALS.indexOf(slot))).lessThan(0.5);

  // A fragment carries only precast, sealant, cast concrete, broken faces and rebar: its shader
  // leaves out the kit's steel, drywall, ceiling, plant, louvre, wood, aluminium and spandrel glass,
  // and the kit's own nodes leave out the broken faces. Both stay small to compile: a big fragment
  // shader still compiling as the flight began doubled the hitch there (fly:time, measured).
  const frag = name === 'fragment';
  const pc = boxProject(T.precast, vLocal, vN);
  const st = frag ? null : boxProject(T.steel, vLocal, vN);
  const dw = frag ? null : boxProject(T.drywall, vLocal, vN);
  const broken = frag ? triplanar(T.broken, vLocal, vN) : null;
  const pcMod: N = toneKeepHue(T.precast, pc.albedo, vec3(1, 1, 1));
  const vary: N = float(0.95).add(vBody.z.mul(0.1));
  let col: N = precastToneNode(vBody.x).mul(pcMod).mul(vary);
  let rough: N = float(0.84);
  let metal: N = float(0.02);
  col = select(is('sealant'), vec3(0.075, 0.075, 0.08), col);
  col = select(is('concrete_cast'), vec3(0.5, 0.48, 0.45).mul(pcMod).mul(vary), col);
  rough = select(is('sealant'), float(0.6), rough);
  // (in the ceiling, `louvre` is the troffer and diffuser faces: a soft office light, kit author's note)
  const lamp: N = name === 'slab_ceiling' ? is('louvre') : float(0).greaterThan(1);
  let bump: N = select(is('precast').or(is('concrete_cast')), pc.bump.mul(0.55), vec3(0, 0, 0));
  if (st && dw) {
    // (structural steel is painted: a grey dielectric coat, not bare metal)
    col = select(is('steel'), vec3(0.3, 0.31, 0.32).mul(toneGrey(T.steel, st.albedo, vec3(1, 1, 1))), col);
    col = select(is('drywall'), vec3(0.78, 0.76, 0.72).mul(toneGrey(T.drywall, dw.albedo, vec3(1, 1, 1))), col);
    col = select(is('ceiling'), vec3(0.8, 0.8, 0.78), col);
    col = select(is('plant_metal'), vec3(0.5, 0.52, 0.53), col);
    col = select(is('louvre'), select(lamp, vec3(0.55, 0.55, 0.53), vec3(0.1, 0.105, 0.11)), col);
    col = select(is('wood'), vec3(0.42, 0.3, 0.2), col);
    // Anodised aluminium: a satin mid-grey that catches the low sun, not a mirror (no environment map).
    col = select(is('aluminium'), vec3(0.4, 0.42, 0.44), col);
    rough = select(is('steel'), float(0.5), rough);
    rough = select(is('drywall').or(is('ceiling')), float(0.9), rough);
    rough = select(is('plant_metal'), float(0.45), rough);
    rough = select(is('louvre'), float(0.55), rough);
    rough = select(is('wood'), float(0.6), rough);
    rough = select(is('aluminium'), float(0.38), rough);
    metal = select(is('steel'), float(0.05), metal);
    metal = select(is('plant_metal'), float(0.6), metal);
    metal = select(is('louvre'), float(0.4), metal);
    metal = select(is('aluminium'), float(0.35), metal);
    bump = select(is('steel'), st.bump.mul(0.3), select(is('drywall'), dw.bump.mul(0.25), bump));
  }

  // The broken faces of the pre-broken fragments (building-kit/build_fragments.py): the gravel
  // concrete scan, greyer and paler than the weathered skin, with aggregate picked out, and rusted
  // rebar stubs. Their vertex colours carry occlusion only.
  if (broken) {
    const agg: N = mx_worley_noise_float(vLocal.mul(26.0));
    const stone: N = smoothstep(0.34, 0.18, agg);
    const stoneTone: N = mx_noise_float(vLocal.mul(11.0)).mul(0.5).add(0.5);
    const paste: N = toneGrey(T.broken, broken.albedo, vec3(0.62, 0.6, 0.56));
    const fractureCol: N = mix(paste, mix(vec3(0.27, 0.25, 0.22), vec3(0.6, 0.56, 0.5), stoneTone), stone.mul(0.55));
    col = select(is('fracture'), fractureCol, col);
    const rust: N = mx_noise_float(vLocal.mul(40.0)).mul(0.5).add(0.5);
    col = select(is('rebar'), mix(vec3(0.16, 0.08, 0.045), vec3(0.34, 0.17, 0.07), rust), col);
    bump = select(is('fracture'), broken.bump.mul(0.9), bump);
    rough = select(is('fracture'), float(0.96), rough);
    rough = select(is('rebar'), float(0.7), rough);
    metal = select(is('rebar'), float(0.3), metal);
  }

  // The baked vertex colours: chipped edges a touch paler, grime washed down from sills. The baked
  // occlusion (R) goes on the ambient and indirect light only (material.aoNode, below), never the sun.
  const bakedAo: N = mix(float(1), vCol.x, 0.85);
  col = mix(col, col.mul(1.18).add(0.03), vCol.y.mul(0.5));
  // Water staining: the baked grime mask (B) gates a vertical streak noise run in the piece's own
  // frame (narrow across, long down the face), over a broad mottle across whole panels (kit author's note).
  const across: N = vLocal.x.add(vLocal.y);
  const streakN: N = mx_fractal_noise_float(vec3(across.mul(3.2), vLocal.z.mul(0.35), vBody.z.mul(31.0)), 3, 2, 0.5, 1).mul(0.5).add(0.5);
  const mottle: N = mx_fractal_noise_float(vec3(across.mul(0.45), vLocal.z.mul(0.6), vBody.z.mul(17.0).add(5.0)), 3, 2, 0.5, 1).mul(0.5).add(0.5);
  const concrete: N = is('precast').or(is('concrete_cast'));
  const stain: N = clamp(vCol.z.mul(smoothstep(0.35, 0.75, streakN).mul(1.1).add(0.25)).add(smoothstep(0.45, 0.8, mottle).mul(0.32)), 0, 1)
    .mul(select(concrete, float(1), float(0.5)));
  col = mix(col, col.mul(vec3(0.6, 0.55, 0.47)), stain.mul(0.75));

  // The building's painted number, as on the boxes: each body's ink placement read in the piece's frame.
  const inkA: N = varying(attribute('aInkA', 'vec4'));
  const inkB: N = varying(attribute('aInkB', 'vec4'));
  const inkRight: N = inkA.zw;
  const facesOut: N = dot(vN.xy, vec2(inkRight.y, inkRight.x.negate())).greaterThan(0.5);
  const ink: N = stencilInkNode(opts.digitAtlas, inkA.x.add(dot(vLocal.xy, inkRight)), inkA.y.add(vLocal.z), inkB.y, inkB.x.sub(1.0))
    .mul(select(inkB.x.greaterThan(0.5).and(facesOut).and(concrete), float(1), float(0)));
  col = mix(col, vec3(0.05, 0.05, 0.055), ink.mul(0.92));
  rough = mix(rough, float(0.9), ink);

  const nWorld: N = normalize(rotateByQuat(vQuat, normalize(vN.add(bump))));
  // Spandrel glass: opaque back-painted glass, dark, reflecting the sky as the windows do.
  let glassEmissive: N = vec3(0, 0, 0);
  let ao: N = bakedAo;
  if (!frag) {
    const spandrel: N = is('spandrel_glass');
    // (no occlusion on glass: neither the baked one nor the screen-space one, post-pipeline.ts SCREEN_AO_MASK)
    ao = select(spandrel, float(1), bakedAo);
    (material.userData as Record<string, unknown>)[SCREEN_AO_MASK] = select(spandrel, float(0), float(1));
    const eye: N = normalize(cameraPosition.sub(positionWorld));
    const ndv: N = clamp(dot(nWorld, eye), 0, 1);
    const fres: N = float(0.04).add(float(0.96).mul(pow(float(1).sub(ndv), 5)));
    const rDir: N = reflect(eye.negate(), nWorld);
    const glassRefl: N = mix(vec3(0.12, 0.12, 0.115), skyColor(rDir, opts.sunDir, false), smoothstep(-0.06, 0.28, rDir.z));
    col = select(spandrel, vec3(0.025, 0.035, 0.04), col);
    rough = select(spandrel, float(0.08), rough);
    glassEmissive = select(spandrel, glassRefl.mul(vec3(0.62, 0.72, 0.78)).mul(fres.mul(0.8).add(0.12)), vec3(0, 0, 0));
  }

  // Heated by the beams: the same blackbody ramp as the boxes, simplified.
  const heat: N = vBody.y;
  const glow: N = mix(mix(vec3(0.55, 0.02, 0.0), vec3(2.8, 0.48, 0.03), smoothstep(0.02, 0.48, heat)), vec3(4.8, 1.85, 0.2), smoothstep(0.48, 0.84, heat));

  material.colorNode = col;
  material.aoNode = ao;
  material.roughnessNode = rough;
  material.metalnessNode = metal;
  material.emissiveNode = glow.mul(smoothstep(0.02, 0.08, heat))
    .add(select(lamp, vec3(0.2, 0.19, 0.17), vec3(0, 0, 0)))
    .add(glassEmissive);
  material.normalNode = transformNormalToView(nWorld);
}

// ---------------------------------------------------------------------------
// The pre-broken fragments (destruction/kit-fragments.ts, precast-fragments.glb)
// ---------------------------------------------------------------------------

/** The fragments' meshes and the physics shapes they are drawn on. */
export interface KitFragmentSource {
  lib: KitHullLibrary;
  /** Per `<node>__<i>`: the fragment's mesh in the kit node's nominal frame. */
  meshes: Map<string, KitGeometryData>;
}

/** Fragments farther than this (m) from the eye are drawn as their planar physics cell, not their detailed mesh. */
export const FRAGMENT_DETAIL_DISTANCE = 60;
/** How far (m) beyond the cut a fragment's spawn place may lie and still be listed for detail: it may have flown nearer. */
const FRAGMENT_LIST_MARGIN = 30;

/** One drawn list: a mesh and its per-instance attributes (body, parent, quarter, shape; the parent's ink). */
interface FragmentDraw {
  geometry: THREE.InstancedBufferGeometry;
  mesh: THREE.Mesh;
  a: THREE.InstancedBufferAttribute;
  inkA: THREE.InstancedBufferAttribute;
  inkB: THREE.InstancedBufferAttribute;
  count: number;
}

/** Every body of one fragment: drawn as the planar cell (all of them) and the detailed mesh (those near). */
interface FragmentList {
  far: FragmentDraw;
  near: FragmentDraw;
  /** Per instance, 12 floats: body, parent, quarter, shape, ink A (4), ink B (4); and its spawn place. */
  rows: number[];
  at: number[];
  /** Per instance: its slot in the far drawing, whose quarter carries +4 while the near list holds it. */
  farSlot: number[];
}

/** A far row's quarter value: the fragment's quarter turn, plus 4 while its near list holds it (detailDrawn's `listed`). */
export const FRAGMENT_LISTED_FLAG = 4;

/**
 * A fragment's planar physics cell as a kit-frame mesh: the far drawing of every fragment, and the
 * near one of a fragment the GLB lacks. Faces on the part's own box keep the precast surface; faces
 * on a cut are broken concrete.
 */
function cellGeometry(lib: KitHullLibrary, shapeId: number): KitGeometryData {
  const shape = kitFragmentShape(lib, shapeId)!;
  const t = lib.hulls.templates[shapeId - 1];
  const p: number[] = [], n: number[] = [], m: number[] = [];
  const fracture = KIT_MATERIALS.indexOf('fracture');
  for (const f of t.faces) {
    const onBox = Math.max(Math.abs(f.normal[0]), Math.abs(f.normal[1]), Math.abs(f.normal[2])) > 0.9999;
    for (let i = 1; i < f.verts.length - 1; i++) {
      for (const k of [f.verts[0], f.verts[i], f.verts[i + 1]]) {
        const v = t.verts[k];
        p.push(shape.com[0] + v[0] * shape.half[0], shape.com[1] + v[1] * shape.half[1], shape.com[2] + v[2] * shape.half[2]);
        n.push(f.normal[0] / shape.half[0], f.normal[1] / shape.half[1], f.normal[2] / shape.half[2]);
        m.push(onBox ? 0 : fracture);
      }
    }
  }
  for (let i = 0; i < n.length; i += 3) {
    const l = Math.hypot(n[i], n[i + 1], n[i + 2]) || 1;
    n[i] /= l; n[i + 1] /= l; n[i + 2] /= l;
  }
  const count = p.length / 3;
  return {
    positions: new Float32Array(p),
    normals: new Float32Array(n),
    uvs: new Float32Array(count * 2),
    colors: new Float32Array(count * 3).map((_, i) => (i % 3 === 0 ? 0.9 : 0)),
    materials: new Float32Array(m),
    index: null,
  };
}

/**
 * Draws every authored fragment body: near the eye with its fragment's detailed mesh (the kit's
 * outer surface where the part was finished, jagged broken concrete and rebar where it was cut),
 * farther than FRAGMENT_DETAIL_DISTANCE as its planar physics cell. Per fragment (its four
 * quarter-turn shapes together) one list for each, holding only the bodies of that fragment
 * (world-v2.ts tells it which, as they spawn). The near lists are rebuilt as the eye moves, from
 * the fragments' spawn places; the shaders make the exact cut on the live position, so a fragment
 * is drawn once. Every list shares one material per drawing, warmed at load, so a break
 * mid-collapse never compiles a pipeline.
 *
 * The vertex stage stretches the mesh as the kit stretches its node (k = the body's live half
 * extents over the fragment's nominal ones) about the fragment's centre of mass, and poses it by
 * the body. The surface is shaded in the parent piece's frame and seeded by the parent body, so a
 * fragment wears exactly the texture, wear, staining and number the panel had where it came from.
 */
export class KitFragmentMeshes {
  /** Every fragment mesh, in the scene: world-v2-render.ts compiles it while the city loads. */
  readonly group = new THREE.Group();
  private readonly lists = new Map<string, FragmentList>();
  private readonly geometries = new Map<string, Record<string, THREE.BufferAttribute | null>>();
  /** One material for both drawings (fewer pipelines to compile): a far instance stores its parent as -(parent + 1). */
  private material: THREE.MeshStandardNodeMaterial | null = null;
  private total = 0;
  private readonly listedAt = new THREE.Vector3(1e9, 1e9, 1e9);
  /** Frames left in which every list is drawn (its one hidden instance), so each sets up while the city loads. */
  private warmFrames = 8;

  constructor(
    private readonly opts: KitMeshesOptions,
    private readonly source: KitFragmentSource,
    private readonly ink: () => { a: Float32Array; b: Float32Array } | null,
    /** The eye the detail cut is measured from (KitMeshes.uEye, set every frame). */
    private readonly uEye: N,
  ) {
    this.opts.scene.add(this.group);
    // (?fragwarm=0 skips the warm-up, for measuring)
    if (new URLSearchParams(location.search).get('fragwarm') !== '0') this.warm();
    else this.warmFrames = 0;
  }

  /**
   * Every list is made now, each with one permanent hidden instance in slot 0 (body 0, the
   * kinematic proxy, never drawn: its shape id cannot match), and all are drawn for the first few
   * frames: the materials, their shadow pipelines and every mesh's bindings are set up while the
   * city loads, not on the frame a piece first breaks (hitches of 0.1 to 1.5 s, measured).
   */
  private warm(): void {
    for (const node of Object.keys(this.source.lib.sets) as (keyof KitHullLibrary['sets'])[]) {
      for (const shape of this.source.lib.sets[node][0]) {
        const l = this.list(shape.shapeId);
        if (!l) continue;
        for (const d of [l.far, l.near]) {
          (d.a.array as Float32Array).set([0, 0, 0, 65535], 0);
          d.count = 1;
          d.geometry.instanceCount = 1;
          d.mesh.visible = true;
        }
      }
    }
  }

  /** Bodies that have just spawned as fragments, each with the body it broke from and where. */
  add(frags: readonly { body: number; shapeId: number; parent: number; pos: readonly [number, number, number] }[]): void {
    const ink = this.ink();
    const eye = this.listedAt;
    const reach2 = (FRAGMENT_DETAIL_DISTANCE + FRAGMENT_LIST_MARGIN) ** 2;
    const touched = new Map<FragmentDraw, number>();
    const push = (d: FragmentDraw, row: ArrayLike<number>, far: boolean, listed = false): number => {
      if (d.count >= d.a.count) this.grow(d);
      const i = d.count++;
      if (!touched.has(d)) touched.set(d, i);
      (d.a.array as Float32Array).set([row[0], far ? -row[1] - 1 : row[1], row[2] + (listed ? FRAGMENT_LISTED_FLAG : 0), row[3]], i * 4);
      (d.inkA.array as Float32Array).set([row[4], row[5], row[6], row[7]], i * 4);
      (d.inkB.array as Float32Array).set([row[8], row[9], row[10], row[11]], i * 4);
      return i;
    };
    for (const f of frags) {
      const shape = kitFragmentShape(this.source.lib, f.shapeId);
      const l = shape ? this.list(f.shapeId) : null;
      if (!shape || !l) continue;
      const row = [f.body, f.parent, shape.quarter, f.shapeId, 0, 0, 0, 0, 0, 0, 0, 0];
      if (ink) {
        for (let c = 0; c < 4; c++) {
          row[4 + c] = ink.a[f.parent * 4 + c];
          row[8 + c] = ink.b[f.parent * 4 + c];
        }
      }
      l.rows.push(...row);
      l.at.push(f.pos[0], f.pos[1], f.pos[2]);
      const dx = f.pos[0] - eye.x, dy = f.pos[1] - eye.y, dz = f.pos[2] - eye.z;
      const listed = dx * dx + dy * dy + dz * dz <= reach2;
      l.farSlot.push(push(l.far, row, true, listed));
      if (listed) push(l.near, row, false);
      this.total++;
    }
    for (const [d, from] of touched) this.upload(d, from);
  }

  /** Relist the detailed fragments near the eye once it has moved far enough (as KitMeshes.update). */
  update(eye: THREE.Vector3): void {
    if (this.warmFrames > 0 && --this.warmFrames === 0) {
      for (const l of this.lists.values()) for (const d of [l.far, l.near]) d.mesh.visible = d.count > 1;
    }
    if (eye.distanceToSquared(this.listedAt) < KIT_RELIST_STEP * KIT_RELIST_STEP) return;
    this.listedAt.copy(eye);
    const reach2 = (FRAGMENT_DETAIL_DISTANCE + FRAGMENT_LIST_MARGIN) ** 2;
    for (const l of this.lists.values()) {
      const d = l.near;
      // (a fragment no body is drawing has nothing to relist: no upload, every 6 m of flight)
      if (l.at.length === 0 && d.count <= 1) continue;
      d.count = 1;
      const n = l.at.length / 3;
      const farA = l.far.a.array as Float32Array;
      for (let i = 0; i < n; i++) {
        const dx = l.at[i * 3] - eye.x, dy = l.at[i * 3 + 1] - eye.y, dz = l.at[i * 3 + 2] - eye.z;
        const listed = dx * dx + dy * dy + dz * dz <= reach2;
        // (the far drawing learns the near list's choice, so the two test one predicate)
        farA[l.farSlot[i] * 4 + 2] = l.rows[i * 12 + 2] + (listed ? FRAGMENT_LISTED_FLAG : 0);
        if (!listed) continue;
        if (d.count >= d.a.count) this.grow(d);
        const k = d.count++;
        const r = i * 12;
        (d.a.array as Float32Array).set(l.rows.slice(r, r + 4), k * 4);
        (d.inkA.array as Float32Array).set(l.rows.slice(r + 4, r + 8), k * 4);
        (d.inkB.array as Float32Array).set(l.rows.slice(r + 8, r + 12), k * 4);
      }
      this.upload(d, 0);
      if (n > 0) this.upload(l.far, 0);
    }
  }

  /** Forget every fragment (the world was reset). */
  clear(): void {
    for (const l of this.lists.values()) {
      l.rows.length = 0;
      l.at.length = 0;
      l.farSlot.length = 0;
      for (const d of [l.far, l.near]) {
        d.count = 1;
        d.geometry.instanceCount = 1;
        d.mesh.visible = this.warmFrames > 0;
      }
    }
    this.total = 0;
  }

  /** Fragment bodies, how many are listed for detail, and how many lists draw them. */
  report(): { bodies: number; near: number; lists: number; fromGlb: number } {
    let near = 0, lists = 0;
    for (const l of this.lists.values()) {
      near += l.near.count - 1;
      if (l.far.count > 1) lists++;
    }
    return { bodies: this.total, near, lists, fromGlb: this.source.meshes.size };
  }

  dispose(): void {
    for (const l of this.lists.values()) {
      for (const d of [l.far, l.near]) {
        this.group.remove(d.mesh);
        d.geometry.dispose();
      }
    }
    this.lists.clear();
    this.material?.dispose();
  }

  private upload(d: FragmentDraw, from: number): void {
    for (const attr of [d.a, d.inkA, d.inkB]) {
      attr.clearUpdateRanges();
      attr.addUpdateRange(from * 4, Math.max(0, d.count - from) * 4);
      attr.needsUpdate = true;
    }
    d.geometry.instanceCount = d.count;
    d.mesh.visible = d.count > 1 || this.warmFrames > 0;
  }

  private vertexAttributes(shapeId: number, detail: boolean): Record<string, THREE.BufferAttribute | null> {
    const shape = kitFragmentShape(this.source.lib, shapeId)!;
    const name = fragmentNodeName(shape.node, shape.fragment);
    const key = (detail ? 'near:' : 'far:') + name;
    let attrs = this.geometries.get(key);
    if (!attrs) {
      // (the GLB's mesh is in the unturned kit frame; the cell is built from the unturned shape)
      const unturned = this.source.lib.sets[shape.node][0][shape.fragment].shapeId;
      const data = (detail ? this.source.meshes.get(name) : undefined) ?? cellGeometry(this.source.lib, unturned);
      attrs = {
        position: new THREE.BufferAttribute(data.positions, 3),
        normal: new THREE.BufferAttribute(data.normals, 3),
        aKitCol: new THREE.BufferAttribute(data.colors, 3),
        aKitMat: new THREE.BufferAttribute(data.materials, 1),
        index: data.index ? new THREE.BufferAttribute(data.index, 1) : null,
      };
      this.geometries.set(key, attrs);
    }
    return attrs;
  }

  private draw(shapeId: number, detail: boolean): FragmentDraw {
    const geometry = new THREE.InstancedBufferGeometry();
    for (const [name, attr] of Object.entries(this.vertexAttributes(shapeId, detail))) {
      if (name === 'index') {
        if (attr) geometry.setIndex(attr);
      } else if (attr) geometry.setAttribute(name, attr);
    }
    const make = () => {
      const x = new THREE.InstancedBufferAttribute(new Float32Array(32 * 4), 4);
      x.setUsage(THREE.DynamicDrawUsage);
      return x;
    };
    // (WebGPU allows 8 vertex buffers: 4 per vertex, these 3 per instance; each shape's centre and
    // half extents come from a uniform array instead)
    const [a, inkA, inkB] = [make(), make(), make()];
    geometry.setAttribute('aFragA', a);
    geometry.setAttribute('aInkA', inkA);
    geometry.setAttribute('aInkB', inkB);
    geometry.instanceCount = 0;
    const mesh = new THREE.Mesh(geometry, this.sharedMaterial());
    mesh.frustumCulled = false;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    mesh.visible = false;
    this.group.add(mesh);
    return { geometry, mesh, a, inkA, inkB, count: 0 };
  }

  /** The lists that draw `shapeId`: one pair per fragment, holding all four quarter turns (aFragA.z). */
  private list(shapeId: number): FragmentList | null {
    const shape = kitFragmentShape(this.source.lib, shapeId);
    if (!shape) return null;
    const key = shape.node + '/' + shape.fragment;
    let l = this.lists.get(key);
    if (l) return l;
    l = { far: this.draw(shapeId, false), near: this.draw(shapeId, true), rows: [], at: [], farSlot: [] };
    this.lists.set(key, l);
    return l;
  }

  /** Double a drawing's instance buffers (new GPU buffers, the old contents copied). */
  private grow(d: FragmentDraw): void {
    const names = ['aFragA', 'aInkA', 'aInkB'] as const;
    const keys = ['a', 'inkA', 'inkB'] as const;
    keys.forEach((k, i) => {
      const old = d[k];
      const arr = new Float32Array(old.array.length * 2);
      arr.set(old.array as Float32Array);
      const next = new THREE.InstancedBufferAttribute(arr, 4);
      next.setUsage(THREE.DynamicDrawUsage);
      d.geometry.setAttribute(names[i], next);
      d[k] = next;
      next.needsUpdate = true;
    });
  }

  private sharedMaterial(): THREE.MeshStandardNodeMaterial {
    if (this.material) return this.material;
    const { bodyNode } = this.opts;
    const fa: N = attribute('aFragA', 'vec4');
    // Per shape id: centre of mass and half extents at nominal size, in the piece's frame.
    const n = this.source.lib.hulls.templates.length + 1;
    const coms = Array.from({ length: n }, () => new THREE.Vector4());
    const halves = Array.from({ length: n }, () => new THREE.Vector4(1, 1, 1, 0));
    for (const sh of this.source.lib.shapes) {
      coms[sh.shapeId].set(sh.com[0], sh.com[1], sh.com[2], 0);
      halves[sh.shapeId].set(sh.half[0], sh.half[1], sh.half[2], 0);
    }
    const shapeIndex: N = uint(fa.w);
    const com: N = (uniformArray(coms, 'vec4').element(shapeIndex) as N).xyz;
    const half: N = (uniformArray(halves, 'vec4').element(shapeIndex) as N).xyz;
    const bodyId: N = uint(fa.x);
    // (a far row's quarter carries FRAGMENT_LISTED_FLAG while the near list holds its body)
    const nearListed: N = fa.z.greaterThan(FRAGMENT_LISTED_FLAG - 0.5);
    const quarter: N = select(nearListed, fa.z.sub(FRAGMENT_LISTED_FLAG), fa.z);
    const at = bodyId.mul(BODY_VEC4_COUNT);
    const pos: N = bodyNode.element(at).xyz;
    const quat: N = bodyNode.element(at.add(1));
    const flagsU: N = floatBitsToUint(bodyNode.element(at.add(3)).w);
    const halfAndShape: N = bodyNode.element(at.add(5));
    const h: N = halfAndShape.xyz;
    const hidden: N = bitAnd(flagsU, uint(BodyFlag.Parked | BodyFlag.Kinematic)).notEqual(uint(0));
    // (a stale entry, a body id reused after a reset the list missed, is not drawn)
    const shapeU: N = floatBitsToUint(halfAndShape.w);
    const far: N = fa.y.lessThan(-0.5);
    // detailDrawn: a near row is listed by being in the near list; a far row reads its flag
    const detailed: N = detailDrawnNode(select(far, nearListed, float(1).greaterThan(0)), float(1).greaterThan(0), length(pos.sub(this.uEye)), FRAGMENT_DETAIL_DISTANCE);
    const parent: N = select(far, fa.y.negate().sub(1), fa.y);
    const show: N = shapeU.equal(uint(fa.w)).and(h.x.greaterThan(1e-5)).and(hidden.not()).and(select(far, detailed.not(), detailed));
    const turn = (v: N): N => {
      const q1: N = abs(quarter.sub(1)).lessThan(0.5);
      const q2: N = abs(quarter.sub(2)).lessThan(0.5);
      const q3: N = abs(quarter.sub(3)).lessThan(0.5);
      return select(q1, vec3(v.y.negate(), v.x, v.z), select(q2, vec3(v.x.negate(), v.y.negate(), v.z), select(q3, vec3(v.y, v.x.negate(), v.z), v)));
    };
    const k: N = h.div(max(half, vec3(1e-4)));
    const t: N = turn(positionGeometry);
    const local: N = t.sub(com).mul(k);
    const worldPos: N = rotateByQuat(quat, local).add(pos);
    const nLocal: N = normalize(turn(normalGeometry).div(max(k, vec3(1e-4))));
    const material = new THREE.MeshStandardNodeMaterial();
    material.positionNode = select(show, worldPos, vec3(0, 0, -5000));
    shadeKit(material, this.opts, 'fragment', { local: t.mul(k), nLocal, quat, flagsU, hashId: uint(parent) });
    this.material = material;
    return material;
  }
}
