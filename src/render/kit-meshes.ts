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
import { AO_PREPASS_SKIP } from './post-pipeline.ts';
import { boxProject, precastToneNode, toneGrey, toneKeepHue, triplanar, type ScannedTextures } from './scanned-textures.ts';
import { rotateByQuat, stencilInkNode, type N } from './tsl-helpers.ts';

/** district-v2.ts BRICK_TONE_START: rc-concrete buildings with a tone from 3 up have punched windows. */
const PUNCHED_TONE_START = 3;

/** One building, as world-v2.ts's DistrictV2Data describes it. */
export interface KitBuildingSource {
  bodyOffset: number;
  bodyCount: number;
  spec: { id: number; archetype: string; storeys: number; facadeTone: number };
  data: {
    center: readonly [number, number];
    storeys: number;
    pieces: readonly { kind: HeroElementKind; storey: number; halfExtents: Vec3; pos: Vec3 }[];
  };
}

interface KitList {
  name: KitMeshName;
  /** Every body that wears this mesh. */
  bodies: Int32Array;
  quarters: Uint8Array;
  /** Metres added to each end of the long axis while standing (building-kit.ts KitAssignment.extend). */
  extends: Float32Array;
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
    const per = new Map<KitMeshName, { bodies: number[]; quarters: number[]; extends: number[] }>();
    const push = (name: KitMeshName, body: number, quarter: number, extend = 0) => {
      let e = per.get(name);
      if (!e) per.set(name, (e = { bodies: [], quarters: [], extends: [] }));
      e.bodies.push(body);
      e.quarters.push(quarter);
      e.extends.push(extend);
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
        if (a.piers) push(WINDOW_PIER, body, a.quarter);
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
        name, bodies: Int32Array.from(e.bodies), quarters: Uint8Array.from(e.quarters), extends: Float32Array.from(e.extends),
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
        for (let c = 0; c < 4; c++) {
          la[k * 4 + c] = inkA[b * 4 + c];
          lb[k * 4 + c] = inkB[b * 4 + c];
        }
        if (!l.standingOnly) listed[b] = 1;
      });
      l.geometry.instanceCount = near.length;
      for (const a of [l.inst, l.inkA, l.inkB]) {
        a.clearUpdateRanges();
        a.addUpdateRange(0, near.length * 4);
        a.needsUpdate = true;
      }
    }
    this.listedAttr.needsUpdate = true;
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
    const hidden: N = bitAnd(flagsU, uint(BodyFlag.Parked | BodyFlag.Kinematic | BodyFlag.FracturedChunk)).notEqual(uint(0));
    let show: N = shapeU.equal(uint(SHAPE_OBB)).and(h.x.greaterThan(1e-5)).and(hidden.not())
      .and(length(pos.sub(this.uEye)).lessThanEqual(dressing ? KIT_DRESSING_DISTANCE : this.kitDistance));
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
    const unit: N = vec3(scaleXY ? g.x.div(n0) : g.x, scaleXY ? g.y.div(n1) : g.y, scaleZ ? g.z.div(n2) : g.z);
    const turned: N = turn(unit);
    let local: N = vec3(scaleXY ? turned.x.mul(h.x) : turned.x, scaleXY ? turned.y.mul(h.y) : turned.y, scaleZ ? turned.z.mul(h.z) : turned.z);
    // (desks sit on the slab's top face)
    if (name === 'desk_cluster') local = local.add(vec3(0, 0, h.z));
    const worldPos: N = rotateByQuat(quat, local).add(pos);
    // Normals take the inverse of the stretch: times the nominal, turned, divided by the live half extents.
    const ng: N = normalGeometry;
    const nUnit: N = vec3(scaleXY ? ng.x.mul(n0) : ng.x, scaleXY ? ng.y.mul(n1) : ng.y, scaleZ ? ng.z.mul(n2) : ng.z);
    const nTurned: N = turn(nUnit);
    const nLocal: N = normalize(vec3(
      scaleXY ? nTurned.x.div(max(h.x, 1e-4)) : nTurned.x,
      scaleXY ? nTurned.y.div(max(h.y, 1e-4)) : nTurned.y,
      scaleZ ? nTurned.z.div(max(h.z, 1e-4)) : nTurned.z,
    ));

    const material = new THREE.MeshStandardNodeMaterial();
    material.positionNode = select(show, worldPos, vec3(0, 0, -5000));
    shadeKit(material, this.opts, name, { local, nLocal, quat, flagsU, hashId: bodyId });
    return material;
  }
}

/** What the kit shading reads from a vertex stage: the piece-frame position and normal, the pose and the body. */
interface KitStage {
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
function shadeKit(material: THREE.MeshStandardNodeMaterial, opts: KitMeshesOptions, name: KitMeshName | 'fragment', stage: KitStage): void {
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

  const pc = boxProject(T.precast, vLocal, vN);
  const st = boxProject(T.steel, vLocal, vN);
  const dw = boxProject(T.drywall, vLocal, vN);
  const broken = triplanar(T.broken, vLocal, vN);
  const pcMod: N = toneKeepHue(T.precast, pc.albedo, vec3(1, 1, 1));
  const vary: N = float(0.95).add(vBody.z.mul(0.1));
  let col: N = precastToneNode(vBody.x).mul(pcMod).mul(vary);
  let rough: N = float(0.84);
  let metal: N = float(0.02);
  col = select(is('sealant'), vec3(0.075, 0.075, 0.08), col);
  col = select(is('concrete_cast'), vec3(0.5, 0.48, 0.45).mul(pcMod).mul(vary), col);
  // (structural steel is painted: a grey dielectric coat, not bare metal)
  col = select(is('steel'), vec3(0.3, 0.31, 0.32).mul(toneGrey(T.steel, st.albedo, vec3(1, 1, 1))), col);
  col = select(is('drywall'), vec3(0.78, 0.76, 0.72).mul(toneGrey(T.drywall, dw.albedo, vec3(1, 1, 1))), col);
  col = select(is('ceiling'), vec3(0.8, 0.8, 0.78), col);
  col = select(is('plant_metal'), vec3(0.5, 0.52, 0.53), col);
  // (in the ceiling, `louvre` is the troffer and diffuser faces: a soft office light, kit author's note)
  const lamp: N = name === 'slab_ceiling' ? is('louvre') : float(0).greaterThan(1);
  col = select(is('louvre'), select(lamp, vec3(0.55, 0.55, 0.53), vec3(0.1, 0.105, 0.11)), col);
  col = select(is('wood'), vec3(0.42, 0.3, 0.2), col);
  // Anodised aluminium: a satin mid-grey that catches the low sun, not a mirror (no environment map).
  col = select(is('aluminium'), vec3(0.4, 0.42, 0.44), col);
  rough = select(is('sealant'), float(0.6), rough);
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
  const bump: N = select(is('steel'), st.bump.mul(0.3), select(is('drywall'), dw.bump.mul(0.25),
    select(is('precast').or(is('concrete_cast')), pc.bump.mul(0.55), select(is('fracture'), broken.bump.mul(0.9), vec3(0, 0, 0)))));

  // The broken faces of the pre-broken fragments (building-kit/build_fragments.py): the gravel
  // concrete scan, greyer and paler than the weathered skin, with aggregate picked out, and rusted
  // rebar stubs. Their vertex colours carry occlusion only.
  const agg: N = mx_worley_noise_float(vLocal.mul(26.0));
  const stone: N = smoothstep(0.34, 0.18, agg);
  const stoneTone: N = mx_noise_float(vLocal.mul(11.0)).mul(0.5).add(0.5);
  const paste: N = toneGrey(T.broken, broken.albedo, vec3(0.62, 0.6, 0.56));
  const fractureCol: N = mix(paste, mix(vec3(0.27, 0.25, 0.22), vec3(0.6, 0.56, 0.5), stoneTone), stone.mul(0.55));
  col = select(is('fracture'), fractureCol, col);
  const rust: N = mx_noise_float(vLocal.mul(40.0)).mul(0.5).add(0.5);
  col = select(is('rebar'), mix(vec3(0.16, 0.08, 0.045), vec3(0.34, 0.17, 0.07), rust), col);
  rough = select(is('fracture'), float(0.96), rough);
  rough = select(is('rebar'), float(0.7), rough);
  metal = select(is('rebar'), float(0.3), metal);

  // The baked vertex colours: occlusion, chipped edges a touch paler, grime washed down from sills.
  col = col.mul(mix(float(1), vCol.x, 0.85));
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
  const spandrel: N = is('spandrel_glass');
  const eye: N = normalize(cameraPosition.sub(positionWorld));
  const ndv: N = clamp(dot(nWorld, eye), 0, 1);
  const fres: N = float(0.04).add(float(0.96).mul(pow(float(1).sub(ndv), 5)));
  const rDir: N = reflect(eye.negate(), nWorld);
  const glassRefl: N = mix(vec3(0.12, 0.12, 0.115), skyColor(rDir, opts.sunDir, false), smoothstep(-0.06, 0.28, rDir.z));
  col = select(spandrel, vec3(0.025, 0.035, 0.04), col);
  rough = select(spandrel, float(0.08), rough);

  // Heated by the beams: the same blackbody ramp as the boxes, simplified.
  const heat: N = vBody.y;
  const glow: N = mix(mix(vec3(0.55, 0.02, 0.0), vec3(2.8, 0.48, 0.03), smoothstep(0.02, 0.48, heat)), vec3(4.8, 1.85, 0.2), smoothstep(0.48, 0.84, heat));

  material.colorNode = col;
  material.roughnessNode = rough;
  material.metalnessNode = metal;
  material.emissiveNode = glow.mul(smoothstep(0.02, 0.08, heat))
    .add(select(lamp, vec3(0.2, 0.19, 0.17), vec3(0, 0, 0)))
    .add(select(spandrel, glassRefl.mul(vec3(0.62, 0.72, 0.78)).mul(fres.mul(0.8).add(0.12)), vec3(0, 0, 0)));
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

interface FragmentList {
  shapeId: number;
  geometry: THREE.InstancedBufferGeometry;
  mesh: THREE.Mesh;
  /** Per instance: body, parent body, quarter turn, shape id. */
  a: THREE.InstancedBufferAttribute;
  inkA: THREE.InstancedBufferAttribute;
  inkB: THREE.InstancedBufferAttribute;
  count: number;
}

/** A fragment's planar physics cell as a kit-frame mesh, for a fragment the GLB lacks. */
function cellGeometry(lib: KitHullLibrary, shapeId: number): KitGeometryData {
  const shape = kitFragmentShape(lib, shapeId)!;
  const t = lib.hulls.templates[shapeId - 1];
  const p: number[] = [], n: number[] = [];
  for (const f of t.faces) {
    for (let i = 1; i < f.verts.length - 1; i++) {
      for (const k of [f.verts[0], f.verts[i], f.verts[i + 1]]) {
        const v = t.verts[k];
        p.push(shape.com[0] + v[0] * shape.half[0], shape.com[1] + v[1] * shape.half[1], shape.com[2] + v[2] * shape.half[2]);
        n.push(f.normal[0] / shape.half[0], f.normal[1] / shape.half[1], f.normal[2] / shape.half[2]);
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
    colors: new Float32Array(count * 3).map((_, i) => (i % 3 === 0 ? 1 : 0)),
    materials: new Float32Array(count),
    index: null,
  };
}

/**
 * Draws every authored fragment body with its fragment's detailed mesh: the kit's outer surface
 * where the part was finished, broken concrete and rebar where it was cut. One instanced mesh per
 * fragment shape, listing only the bodies of that shape (world-v2.ts tells it which, as they
 * spawn), all sharing one material so a break mid-collapse never compiles a pipeline.
 *
 * The vertex stage stretches the mesh as the kit stretches its node (k = the body's live half
 * extents over the fragment's nominal ones) about the fragment's centre of mass, and poses it by
 * the body. The surface is shaded in the parent piece's frame and seeded by the parent body, so a
 * fragment wears exactly the texture, wear, staining and number the panel had where it came from.
 */
export class KitFragmentMeshes {
  private readonly lists = new Map<number, FragmentList>();
  private readonly geometries = new Map<string, Record<string, THREE.BufferAttribute | null>>();
  private material: THREE.MeshStandardNodeMaterial | null = null;
  private total = 0;

  constructor(
    private readonly opts: KitMeshesOptions,
    private readonly source: KitFragmentSource,
    private readonly ink: () => { a: Float32Array; b: Float32Array } | null,
  ) {}

  /** Bodies that have just spawned as fragments, each with the body it broke from. */
  add(frags: readonly { body: number; shapeId: number; parent: number }[]): void {
    const touched = new Map<FragmentList, number>();
    const ink = this.ink();
    for (const f of frags) {
      const shape = kitFragmentShape(this.source.lib, f.shapeId);
      if (!shape) continue;
      const l = this.list(f.shapeId);
      if (!l) continue;
      if (l.count >= l.a.count) this.grow(l);
      const i = l.count++;
      if (!touched.has(l)) touched.set(l, i);
      (l.a.array as Float32Array).set([f.body, f.parent, shape.quarter, f.shapeId], i * 4);
      if (ink) {
        (l.inkA.array as Float32Array).set(ink.a.subarray(f.parent * 4, f.parent * 4 + 4), i * 4);
        (l.inkB.array as Float32Array).set(ink.b.subarray(f.parent * 4, f.parent * 4 + 4), i * 4);
      }
      this.total++;
    }
    for (const [l, from] of touched) {
      for (const attr of [l.a, l.inkA, l.inkB]) {
        attr.clearUpdateRanges();
        attr.addUpdateRange(from * 4, (l.count - from) * 4);
        attr.needsUpdate = true;
      }
      l.geometry.instanceCount = l.count;
      l.mesh.visible = true;
    }
  }

  /** Forget every fragment (the world was reset). */
  clear(): void {
    for (const l of this.lists.values()) {
      l.count = 0;
      l.geometry.instanceCount = 0;
      l.mesh.visible = false;
    }
    this.total = 0;
  }

  /** Fragment bodies drawn, and how many meshes draw them. */
  report(): { bodies: number; meshes: number; fromGlb: number } {
    return { bodies: this.total, meshes: [...this.lists.values()].filter((l) => l.count > 0).length, fromGlb: this.source.meshes.size };
  }

  dispose(): void {
    for (const l of this.lists.values()) {
      this.opts.scene.remove(l.mesh);
      l.geometry.dispose();
    }
    this.lists.clear();
    this.material?.dispose();
  }

  private vertexAttributes(shapeId: number): Record<string, THREE.BufferAttribute | null> {
    const shape = kitFragmentShape(this.source.lib, shapeId)!;
    const key = fragmentNodeName(shape.node, shape.fragment);
    let attrs = this.geometries.get(key);
    if (!attrs) {
      // (the GLB's mesh is in the unturned kit frame; the fallback cell is built from the unturned shape)
      const data = this.source.meshes.get(key) ?? cellGeometry(this.source.lib, this.source.lib.sets[shape.node][0][shape.fragment].shapeId);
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

  private list(shapeId: number): FragmentList | null {
    let l = this.lists.get(shapeId);
    if (l) return l;
    const attrs = this.vertexAttributes(shapeId);
    const geometry = new THREE.InstancedBufferGeometry();
    for (const [name, attr] of Object.entries(attrs)) {
      if (name === 'index') {
        if (attr) geometry.setIndex(attr);
      } else if (attr) geometry.setAttribute(name, attr);
    }
    const cap = 32;
    const make = () => {
      const a = new THREE.InstancedBufferAttribute(new Float32Array(cap * 4), 4);
      a.setUsage(THREE.DynamicDrawUsage);
      return a;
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
    this.opts.scene.add(mesh);
    l = { shapeId, geometry, mesh, a, inkA, inkB, count: 0 };
    this.lists.set(shapeId, l);
    return l;
  }

  /** Double a list's instance buffers (new GPU buffers, the old contents copied). */
  private grow(l: FragmentList): void {
    const names = ['aFragA', 'aInkA', 'aInkB'] as const;
    const keys = ['a', 'inkA', 'inkB'] as const;
    keys.forEach((k, i) => {
      const old = l[k];
      const arr = new Float32Array(old.array.length * 2);
      arr.set(old.array as Float32Array);
      const next = new THREE.InstancedBufferAttribute(arr, 4);
      next.setUsage(THREE.DynamicDrawUsage);
      l.geometry.setAttribute(names[i], next);
      l[k] = next;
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
    const quarter: N = fa.z;
    const at = bodyId.mul(BODY_VEC4_COUNT);
    const pos: N = bodyNode.element(at).xyz;
    const quat: N = bodyNode.element(at.add(1));
    const flagsU: N = floatBitsToUint(bodyNode.element(at.add(3)).w);
    const halfAndShape: N = bodyNode.element(at.add(5));
    const h: N = halfAndShape.xyz;
    const hidden: N = bitAnd(flagsU, uint(BodyFlag.Parked | BodyFlag.Kinematic)).notEqual(uint(0));
    // (a stale entry, a body id reused after a reset the list missed, is not drawn)
    const shapeU: N = floatBitsToUint(halfAndShape.w);
    const show: N = shapeU.equal(uint(fa.w)).and(h.x.greaterThan(1e-5)).and(hidden.not());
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
    shadeKit(material, this.opts, 'fragment', { local: t.mul(k), nLocal, quat, flagsU, hashId: uint(fa.y) });
    this.material = material;
    return material;
  }
}
