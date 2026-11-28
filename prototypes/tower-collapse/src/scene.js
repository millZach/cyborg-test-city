// What is drawn: a desert range in late-afternoon light, and the tower's pieces straight from the
// solver's body buffer (one instanced draw). z is up.
//
// The idea of drawing instances from the solver's own buffer (a storage attribute three.js owns,
// handed to the solver) is Voxel City's (sbobyn/three-voxel-destruction, MIT). The look, the
// tower and every shader here are this prototype's own.

import {
  abs, attribute, cameraPosition, clamp, cross, dot, Fn, float, fract, frontFacing, instanceIndex, max, min, mix, mx_fractal_noise_float, mx_noise_float, normalGeometry, normalize, positionGeometry,
  positionWorld, pow, reflect, select, sign, sin, smoothstep, step, storage, texture, transformNormalToView, uniform, varying, vec2, vec3, vec4,
} from 'three/tsl';
import * as THREE from 'three/webgpu';
import { BODY_FLOATS, B_POS, B_ROT, B_SIZE } from 'three-avbd/advanced';
import { Kind, STENCIL } from './tower.js';

/** Where the sun is (unit, from the scene towards it): low in the west, a little north. */
export const SUN = new THREE.Vector3(-0.92, 0.2, 0.33).normalize();
const HORIZON = new THREE.Color(0.86, 0.68, 0.47);

/** v turned by the unit quaternion q. */
export const rotate = (q, v) => {
  const t = cross(q.xyz, v).mul(2);
  return v.add(t.mul(q.w)).add(cross(q.xyz, t));
};

const sunDir = uniform(SUN.clone());

/** The sky in direction `dir` (linear HDR): a warm hazy horizon under a deep blue, the sun and its glow. */
export const skyColour = Fn(([dir]) => {
  const up = max(dir.z, 0);
  const sd = max(dot(dir, sunDir), 0);
  // peach at the horizon, pale blue a hand above it, deep blue overhead
  const low = mix(vec3(0.95, 0.74, 0.5), vec3(0.42, 0.6, 0.86), smoothstep(0.0, 0.16, up));
  const col = mix(low, vec3(0.1, 0.25, 0.6), smoothstep(0.1, 0.85, up)).toVar();
  // haze brightens and warms towards the sun
  col.addAssign(vec3(1.0, 0.6, 0.28).mul(pow(sd, 5).mul(0.5)).mul(float(1).sub(up.mul(0.7))));
  col.addAssign(vec3(1.0, 0.84, 0.62).mul(pow(sd, 80).mul(1.3)));
  // high thin cloud, lit warm
  const p = dir.xy.div(dir.z.add(0.2));
  const wisp = smoothstep(0.0, 0.8, mx_fractal_noise_float(vec3(p.x.mul(0.7), p.y.mul(2.1), 1.7), 4, 2, 0.55, 1)).mul(smoothstep(0.015, 0.2, dir.z)).mul(0.55);
  col.assign(mix(col, vec3(1.0, 0.83, 0.66), wisp));
  col.addAssign(vec3(1.0, 0.93, 0.8).mul(smoothstep(0.99975, 0.99992, dot(dir, sunDir)).mul(60)));
  return mix(vec3(0.5, 0.38, 0.27), col, smoothstep(-0.03, 0.0, dir.z));
});

export class View {
  constructor(canvas) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGPURenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(1);
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 0.78;
    this.scene = new THREE.Scene();
    this.scene.fog = new THREE.FogExp2(HORIZON, 0.0005);
    this.time = uniform(0);

    // the fixed long-lens range camera, and a free one
    this.range = new THREE.PerspectiveCamera(13.2, 16 / 9, 2, 14000);
    this.range.up.set(0, 0, 1);
    this.range.position.set(-262, -352, 38);
    this.range.lookAt(7, 0, 31);
    this.free = new THREE.PerspectiveCamera(42, 16 / 9, 0.5, 14000);
    this.free.up.set(0, 0, 1);
    this.free.position.set(-66, -92, 26);
    this.free.lookAt(0, 0, 26);
    this.camera = this.range;

    const sun = (this.sun = new THREE.DirectionalLight(new THREE.Color(1.0, 0.78, 0.54), 3.4));
    sun.position.copy(SUN).multiplyScalar(700).add(new THREE.Vector3(20, 0, 0));
    sun.target.position.set(20, 0, 0);
    sun.castShadow = true;
    sun.shadow.mapSize.set(4096, 4096);
    Object.assign(sun.shadow.camera, { left: -150, right: 250, top: 190, bottom: -190, near: 100, far: 1500 });
    sun.shadow.bias = -0.0006;
    sun.shadow.normalBias = 0.05;
    const hemi = new THREE.HemisphereLight(new THREE.Color(0.5, 0.66, 0.95), new THREE.Color(0.5, 0.36, 0.24), 0.62);
    hemi.position.set(0, 0, 1);
    this.scene.add(sun, sun.target, hemi);

    this.addSky();
    this.addGround();
    this.addFarThings();
  }

  async init() {
    const gpu = navigator.gpu;
    if (!gpu) throw new Error('WebGPU is not available in this browser');
    const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No WebGPU adapter');
    const i = adapter.info ?? {};
    this.adapter = { vendor: i.vendor ?? '', architecture: i.architecture ?? '', device: i.device ?? '', description: i.description ?? '', fallback: Boolean(adapter.isFallbackAdapter ?? i.isFallbackAdapter), webglRenderer: webglRenderer() };
    const want = 1 << 30;
    this.renderer.backend.parameters.requiredLimits = {
      maxStorageBufferBindingSize: Math.min(want, adapter.limits.maxStorageBufferBindingSize),
      maxBufferSize: Math.min(want, adapter.limits.maxBufferSize),
      maxStorageBuffersPerShaderStage: Math.min(10, adapter.limits.maxStorageBuffersPerShaderStage),
    };
    await this.renderer.init();
    this.device = this.renderer.backend.device;
    this.timestamps = this.device.features.has('timestamp-query');
    return this.device;
  }

  resize(w, h) {
    this.renderer.setSize(w, h, false);
    for (const c of [this.range, this.free]) {
      c.aspect = w / h;
      c.updateProjectionMatrix();
    }
  }

  addSky() {
    const m = new THREE.MeshBasicNodeMaterial({ side: THREE.BackSide, depthWrite: false, fog: false });
    m.colorNode = skyColour(normalize(positionWorld.sub(cameraPosition)));
    const dome = new THREE.Mesh(new THREE.SphereGeometry(9000, 48, 24), m);
    dome.frustumCulled = false;
    dome.renderOrder = -10;
    this.dome = dome;
    this.scene.add(dome);
  }

  addGround() {
    const m = new THREE.MeshStandardNodeMaterial();
    const p = positionWorld.xy;
    // sand: broad patches, wind ripples, grit
    const broad = mx_noise_float(vec3(p.mul(0.012), 0.3)).mul(0.5).add(0.5);
    const mid = mx_fractal_noise_float(vec3(p.mul(0.09), 4.0), 3, 2, 0.5, 1).mul(0.5).add(0.5);
    const grit = mx_noise_float(vec3(p.mul(2.3), 9.0)).mul(0.5).add(0.5);
    const sand = mix(vec3(0.5, 0.31, 0.18), vec3(0.72, 0.5, 0.3), broad.mul(0.6).add(mid.mul(0.4))).mul(grit.mul(0.16).add(0.92));
    // scrub: dark specks, thinning near the pad
    const cell = fract(p.mul(0.23)).sub(0.5);
    const id = mx_noise_float(vec3(p.mul(0.23).floor(), 2.0));
    const scrub = smoothstep(0.16, 0.05, cell.length().add(id.mul(0.1))).mul(step(0.42, id)).mul(smoothstep(40, 90, p.length()));
    // the pad the article stands on, with its pour joints
    const padEdge = max(abs(p.x).sub(21), abs(p.y).sub(25));
    const pad = smoothstep(0.35, -0.35, padEdge.add(mx_noise_float(vec3(p.mul(0.7), 1.0)).mul(0.5)));
    const joint = min(abs(fract(p.x.div(6)).sub(0.5)), abs(fract(p.y.div(6)).sub(0.5))).mul(6);
    const padCol = vec3(0.56, 0.54, 0.5).mul(grit.mul(0.1).add(0.93)).mul(mix(0.72, 1.0, smoothstep(0.02, 0.07, joint))).mul(mid.mul(0.2).add(0.86));
    // the road: asphalt, edge lines, a dashed centre line, and a spur up to the pad
    const ry = p.y.add(32);
    const spur = max(abs(p.x.add(2)).sub(3.6), max(p.y.add(25.2), p.y.negate().sub(29)));
    const roadEdge = min(abs(ry).sub(4.1), spur);
    const road = smoothstep(0.25, -0.25, roadEdge.add(mx_noise_float(vec3(p.mul(1.1), 3.0)).mul(0.22)));
    const asphalt = vec3(0.105, 0.1, 0.098).mul(grit.mul(0.35).add(0.8)).mul(mid.mul(0.3).add(0.82));
    const edgeLine = smoothstep(0.09, 0.05, abs(abs(ry).sub(3.55)));
    const dash = smoothstep(0.08, 0.04, abs(ry)).mul(step(fract(p.x.div(12)), 0.3));
    const paint = max(edgeLine, dash).mul(grit.mul(0.5).add(0.5));
    let col = mix(sand, vec3(0.3, 0.23, 0.17), scrub.mul(0.8));
    col = mix(col, padCol, pad);
    col = mix(col, mix(asphalt, vec3(0.62, 0.6, 0.52), paint), road);
    m.colorNode = col;
    m.roughnessNode = mix(float(0.96), float(0.82), road);
    m.metalnessNode = float(0);
    const g = new THREE.Mesh(new THREE.PlaneGeometry(26000, 26000), m);
    g.receiveShadow = true;
    this.scene.add(g);
  }

  /** Far things, in the haze: mesas on the horizon and a few other numbered articles of the test city. */
  addFarThings() {
    const rock = new THREE.MeshStandardNodeMaterial({ roughness: 1 });
    rock.colorNode = mix(vec3(0.42, 0.26, 0.17), vec3(0.58, 0.4, 0.27), mx_fractal_noise_float(vec3(positionWorld.xy.mul(0.004), positionWorld.z.mul(0.035)), 3, 2, 0.5, 1).mul(0.5).add(0.5));
    const mesas = [
      [1800, 5200, 2600, 900, 260], [5200, 4300, 1700, 1300, 190], [-2600, 6100, 3400, 1100, 330], [7400, 1100, 1200, 2600, 220],
      [3500, 7600, 4200, 1400, 400], [-6200, 3600, 1500, 2200, 240], [800, 8800, 5200, 1200, 300],
    ];
    for (const [x, y, w, d, h] of mesas) {
      const geo = new THREE.CylinderGeometry(0.72, 1, 1, 9, 1);
      geo.rotateX(Math.PI / 2);
      const mesa = new THREE.Mesh(geo, rock);
      mesa.scale.set(w / 2, d / 2, h);
      mesa.position.set(x, y, h / 2 - 2);
      mesa.rotation.z = x * 0.001;
      this.scene.add(mesa);
    }
    // other test articles: plain blocks with floor bands, not destructible here
    const block = new THREE.MeshStandardNodeMaterial({ roughness: 0.9 });
    const band = smoothstep(0.52, 0.6, fract(positionWorld.z.div(3.3)));
    block.colorNode = mix(vec3(0.1, 0.12, 0.14), vec3(0.56, 0.53, 0.48), band);
    const blocks = [
      [150, 330, 22, 30, 13], [-10, 520, 30, 20, 9], [330, 250, 18, 18, 16], [260, 560, 40, 22, 7], [520, 420, 20, 28, 11], [-150, 760, 24, 24, 14], [120, 880, 34, 20, 6],
    ];
    for (const [x, y, w, d, storeys] of blocks) {
      const b = new THREE.Mesh(new THREE.BoxGeometry(w, d, storeys * 3.3), block);
      b.position.set(x, y, (storeys * 3.3) / 2);
      b.castShadow = true;
      this.scene.add(b);
    }
  }

  /**
   * The body buffer: made here as a storage attribute three.js can draw from, and handed to the
   * solver to own (it steps the bodies in it; nothing is copied back to draw them).
   */
  makeBodies(capacity) {
    this.capacity = capacity;
    this.bodies = new THREE.StorageInstancedBufferAttribute(new Float32Array(capacity * BODY_FLOATS), 4);
    this.bodyNode = storage(this.bodies, 'vec4', capacity * (BODY_FLOATS / 4)).toReadOnly();
    // a body carried by another (the leaning block) is drawn at that body's pose plus an offset in its frame
    this.links = new THREE.StorageInstancedBufferAttribute(new Float32Array(capacity * 4).fill(-1), 4);
    this.linkNode = storage(this.links, 'vec4', capacity).toReadOnly();
    const backend = this.renderer.backend;
    backend.createStorageAttribute(this.bodies);
    const buffer = backend.get(this.bodies).buffer;
    if (!buffer) throw new Error('three.js did not create a GPU buffer for the bodies');
    return buffer;
  }

  /** Bodies drawn on `parent` (a body index) at `offsets` (xyz each, in its frame), or let go (parent -1). */
  setLinks(bodies, parent, offsets) {
    const a = this.links.array;
    for (let k = 0; k < bodies.length; k++) {
      const o = 4 * bodies[k];
      if (parent < 0) a.set([0, 0, 0, -1], o);
      else a.set([offsets[3 * k], offsets[3 * k + 1], offsets[3 * k + 2], parent], o);
    }
    this.links.needsUpdate = true;
  }

  /** Where body `index` (a uint node) is drawn: its own pose, or its carrier's with its offset. */
  poseOf(index) {
    const link = this.linkNode.element(index);
    const linked = link.w.greaterThanEqual(0);
    const parent = select(linked, link.w.toUint(), index);
    const base = parent.mul(BODY_FLOATS / 4);
    const ppos = this.bodyNode.element(base.add(B_POS / 4));
    const rot = this.bodyNode.element(base.add(B_ROT / 4));
    const pos = select(linked, rotate(rot, link.xyz).add(ppos.xyz), ppos.xyz);
    return { pos, rot };
  }

  /** The pieces, one instanced draw: body g is piece i where bodyOfPiece[i] = g. The ground (hundreds of metres across) is not drawn. */
  attachPieces(tower, bodyOfPiece) {
    const n = this.capacity;
    const bodies = this.bodyNode;
    const info = new Float32Array(n * 4).fill(-1);
    const home = new Float32Array(n * 4);
    // how broken each body is (0 as built, 1 broken off or crushed): set by main from the welds it has lost
    this.damage = new THREE.InstancedBufferAttribute(new Float32Array(n), 1);
    this.damage.setUsage(THREE.DynamicDrawUsage);
    tower.pieces.forEach((p, i) => {
      const g = bodyOfPiece[i];
      info.set([p.kind, p.shade, p.stencil, p.tint ?? 0], 4 * g);
      home.set([p.pos[0], p.pos[1], p.pos[2], 0], 4 * g);
    });
    const { pos, rot } = this.poseOf(instanceIndex);
    const size = bodies.element(instanceIndex.mul(BODY_FLOATS / 4).add(B_SIZE / 4));
    const local = positionGeometry.mul(size.xyz);
    const hidden = attribute('aInfo', 'vec4').x.lessThan(-0.5);
    const material = new THREE.MeshStandardNodeMaterial();
    material.positionNode = select(hidden, vec3(0, 0, -50), rotate(rot, local).add(pos));
    const nWorld = varying(rotate(rot, normalGeometry));
    const vRot = varying(rot);

    const vInfo = varying(attribute('aInfo', 'vec4'));
    const vDamage = varying(attribute('aDamage', 'float'));
    const vHome = varying(attribute('aHome', 'vec4'));
    const vLocal = varying(local);
    const vHalf = varying(size.xyz.mul(0.5));
    const vN = varying(normalGeometry);
    const kind = vInfo.x;
    const is = (k) => abs(kind.sub(k)).lessThan(0.5);
    // where this point of the piece was when the tower stood (pieces are built square to the axes)
    const built = vHome.xyz.add(vLocal);
    const an = abs(vN);
    const face = select(an.x.greaterThan(0.5), vLocal.yz, select(an.y.greaterThan(0.5), vLocal.xz, vLocal.xy));
    const faceBuilt = select(an.x.greaterThan(0.5), built.yz, select(an.y.greaterThan(0.5), built.xz, built.xy));
    // concrete: cloudy, pitted, a little streaked down its faces
    const cloud = mx_fractal_noise_float(vec3(faceBuilt.mul(0.55), vHome.x.mul(0.37)), 3, 2, 0.5, 1).mul(0.5).add(0.5);
    const pit = mx_noise_float(vec3(faceBuilt.mul(7), 1.0)).mul(0.5).add(0.5);
    const streak = mx_noise_float(vec3(faceBuilt.x.mul(2.2), faceBuilt.y.mul(0.12), 5.0)).mul(0.5).add(0.5);
    const e = vHalf.sub(abs(vLocal));
    const edge = max(min(e.x, e.y), min(max(e.x, e.y), e.z));
    const worn = mix(0.78, 1.0, smoothstep(0.0, 0.06, edge));
    let concrete = vec3(0.5, 0.485, 0.455);
    concrete = select(is(Kind.Column), vec3(0.47, 0.455, 0.43), concrete);
    concrete = select(is(Kind.Wall), vec3(0.4, 0.385, 0.365), concrete);
    concrete = select(is(Kind.Plant), vec3(0.43, 0.42, 0.4), concrete);
    concrete = select(is(Kind.Spandrel).or(is(Kind.Stencil)), vec3(0.64, 0.61, 0.55), concrete);
    const side = an.z.lessThan(0.5);
    let col = concrete.mul(vInfo.y.mul(0.14).add(0.93)).mul(cloud.mul(0.28).add(0.82)).mul(pit.mul(0.1).add(0.94)).mul(worn);
    col = col.mul(select(side, streak.mul(0.22).add(0.86), float(1)));
    // the stencilled number, on the outward face of the panels that carry it
    const su = STENCIL.y0 - STENCIL.y1;
    const stUv = vec2(float(STENCIL.y0).sub(built.y).div(su), built.z.sub(STENCIL.z0).div(STENCIL.z1 - STENCIL.z0));
    const inRect = stUv.x.greaterThan(0).and(stUv.x.lessThan(1)).and(stUv.y.greaterThan(0)).and(stUv.y.lessThan(1));
    const ink = texture(stencilTexture(), clamp(stUv, 0, 1)).r.mul(select(inRect.and(vInfo.z.greaterThan(0.5)).and(vN.x.lessThan(-0.5)), float(1), float(0)));
    col = mix(col, vec3(0.045, 0.045, 0.05), ink.mul(pit.mul(0.25).add(0.72)));
    // cars: paint over dark sills and tyres, a dark glasshouse
    const paints = [vec3(0.55, 0.54, 0.51), vec3(0.3, 0.09, 0.07), vec3(0.09, 0.14, 0.22), vec3(0.42, 0.36, 0.2)];
    let paint = paints[0];
    for (let k = 1; k < paints.length; k++) paint = select(abs(vInfo.w.sub(k)).lessThan(0.5), paints[k], paint);
    const sill = smoothstep(-0.16, -0.1, vLocal.z);
    col = select(is(Kind.CarBody), mix(vec3(0.03, 0.03, 0.03), paint, sill), col);
    col = select(is(Kind.CarCab), mix(vec3(0.03, 0.04, 0.05), paint, select(an.z.greaterThan(0.5), float(1), float(0))), col);
    col = select(is(Kind.Post), vec3(0.3, 0.31, 0.32), col);
    // A piece that has broken off is drawn with its corners knocked off: the solver's shapes are
    // boxes, and a heap of boxes reads as toy blocks. Across the piece's two long ways, each corner
    // loses a wedge of its own size (none while the piece is whole). What shows through the gap is
    // the far side of the box, drawn as the broken face.
    const hash = (x) => fract(sin(x).mul(43758.5453));
    const thinX = vHalf.x.lessThan(vHalf.y).and(vHalf.x.lessThan(vHalf.z));
    const thinY = thinX.not().and(vHalf.y.lessThan(vHalf.z));
    const p2 = select(thinX, vLocal.yz, select(thinY, vLocal.xz, vLocal.xy));
    const h2 = select(thinX, vHalf.yz, select(thinY, vHalf.xz, vHalf.xy));
    const corner = step(0, p2.x).add(step(0, p2.y).mul(2));
    const seed = vInfo.y.mul(57.3).add(vHome.z.mul(1.37)).add(vHome.x.mul(0.71)).add(corner.mul(7.13));
    const r1 = hash(seed.mul(12.9898));
    const r2 = hash(seed.mul(78.233).add(1.7));
    const r3 = hash(seed.mul(37.719).add(4.1));
    const ofTower = kind.lessThan(Kind.CarBody - 0.5).or(kind.greaterThan(Kind.Post + 0.5));
    const amount = vDamage.mul(step(0.22, r3)).mul(select(ofTower, float(1), float(0)));
    const cutA = h2.x.mul(r1.mul(0.7).add(0.12)).mul(amount).max(1e-4);
    const cutB = h2.y.mul(r2.mul(0.7).add(0.12)).mul(amount).max(1e-4);
    const inside = h2.x.sub(abs(p2.x)).div(cutA).add(h2.y.sub(abs(p2.y)).div(cutB));
    const cut = amount.greaterThan(0.02).and(inside.lessThan(1));
    material.side = THREE.DoubleSide;
    material.alphaTest = 0.5;
    material.opacityNode = select(cut, float(0), float(1));
    // the broken face: rough, a little darker, aggregate showing; lit as the plane of the cut
    const n2 = normalize(vec2(sign(p2.x).div(cutA), sign(p2.y).div(cutB)));
    const capLocal = select(thinX, vec3(0, n2.x, n2.y), select(thinY, vec3(n2.x, 0, n2.y), vec3(n2.x, n2.y, 0)));
    const capWorld = rotate(vRot, capLocal);
    const stones = mx_noise_float(vLocal.mul(9)).mul(0.5).add(0.5);
    const broken = concrete.mul(0.62).mul(stones.mul(0.5).add(0.72));
    material.normalNode = transformNormalToView(normalize(select(frontFacing, nWorld, capWorld)));
    col = select(frontFacing, col, broken);
    material.colorNode = col;
    const car = is(Kind.CarBody).or(is(Kind.CarCab));
    material.roughnessNode = select(car, float(0.35), select(is(Kind.Post), float(0.5), float(0.93)));
    material.metalnessNode = select(is(Kind.Post), float(0.7), select(car, float(0.25), float(0)));

    const box = new THREE.BoxGeometry(1, 1, 1);
    const geometry = new THREE.InstancedBufferGeometry();
    geometry.index = box.index;
    geometry.setAttribute('position', box.getAttribute('position'));
    geometry.setAttribute('normal', box.getAttribute('normal'));
    geometry.setAttribute('aInfo', new THREE.InstancedBufferAttribute(info, 4));
    geometry.setAttribute('aHome', new THREE.InstancedBufferAttribute(home, 4));
    geometry.setAttribute('aDamage', this.damage);
    geometry.instanceCount = n;
    const mesh = new THREE.Mesh(geometry, material);
    mesh.frustumCulled = false;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    this.scene.add(mesh);
    this.pieces = mesh;
  }

  /**
   * The glass: each pane hangs from the spandrel above it (a body) and is drawn at that body's
   * pose, until it shatters (its `alive` goes to 0 and shards take over, effects.js).
   */
  attachGlass(tower, bodyOfPiece) {
    const { panes, pieces } = tower;
    const n = panes.length;
    const a = new Float32Array(n * 4); // offset from the parent's centre, parent body
    const b = new Float32Array(n * 4); // size, alive
    panes.forEach((p, i) => {
      const parent = pieces[p.above];
      a.set([p.pos[0] - parent.pos[0], p.pos[1] - parent.pos[1], p.pos[2] - parent.pos[2], bodyOfPiece[p.above]], 4 * i);
      b.set([p.size[0], p.size[1], p.size[2], 1], 4 * i);
    });
    this.paneState = new THREE.InstancedBufferAttribute(b, 4);
    this.paneState.setUsage(THREE.DynamicDrawUsage);
    const aOff = attribute('aOff', 'vec4');
    const aPane = attribute('aPane', 'vec4');
    const { pos, rot } = this.poseOf(aOff.w.toUint());
    const local = positionGeometry.mul(aPane.xyz);
    const material = new THREE.MeshStandardNodeMaterial();
    material.positionNode = select(aPane.w.lessThan(0.5), vec3(0, 0, -50), rotate(rot, aOff.xyz.add(local)).add(pos));
    const nWorld = varying(rotate(rot, normalGeometry));
    material.normalNode = transformNormalToView(normalize(nWorld));
    const vLocal = varying(local);
    const vHalf = varying(aPane.xyz.mul(0.5));
    const vSeed = varying(aOff.x.mul(3.1).add(aOff.z.mul(1.7)).add(aOff.w.mul(0.37)));
    // frame at the pane's edge (across its two long ways)
    const e = vHalf.sub(abs(vLocal));
    const inPlane = select(vHalf.x.lessThan(vHalf.y), vec2(e.y, e.z), vec2(e.x, e.z));
    const frame = smoothstep(0.075, 0.055, min(inPlane.x, inPlane.y));
    // mirror glass: the sky (or the ground) in it, more at a glancing angle
    const view = normalize(positionWorld.sub(cameraPosition));
    const nrm = normalize(nWorld);
    const fres = pow(float(1).sub(max(dot(view.negate(), nrm), 0)), 5).mul(0.62).add(0.38);
    const wob = vec3(mx_noise_float(vec3(vSeed, 0.3, 0.7)), mx_noise_float(vec3(vSeed, 2.3, 0.1)), 0).mul(0.035);
    const sky = skyColour(normalize(reflect(view, nrm).add(wob)));
    const tint = vec3(0.62, 0.78, 0.84);
    material.colorNode = mix(vec3(0.012, 0.018, 0.022), vec3(0.05, 0.05, 0.055), frame);
    material.emissiveNode = sky.mul(tint).mul(fres).mul(float(1).sub(frame)).mul(0.82);
    material.roughnessNode = mix(float(0.06), float(0.45), frame);
    material.metalnessNode = float(0);
    const box = new THREE.BoxGeometry(1, 1, 1);
    const geometry = new THREE.InstancedBufferGeometry();
    geometry.index = box.index;
    geometry.setAttribute('position', box.getAttribute('position'));
    geometry.setAttribute('normal', box.getAttribute('normal'));
    geometry.setAttribute('aOff', new THREE.InstancedBufferAttribute(a, 4));
    geometry.setAttribute('aPane', this.paneState);
    geometry.instanceCount = n;
    const mesh = new THREE.Mesh(geometry, material);
    mesh.frustumCulled = false;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    this.scene.add(mesh);
    this.glass = mesh;
  }

  setPane(i, alive) {
    this.paneState.array[4 * i + 3] = alive ? 1 : 0;
    this.paneState.needsUpdate = true;
  }

  render() {
    this.dome.position.copy(this.camera.position);
    this.renderer.render(this.scene, this.camera);
  }
}

/** The GPU's own name, as WebGL reports it (WebGPU gives only the vendor and the architecture). */
function webglRenderer() {
  try {
    const gl = document.createElement('canvas').getContext('webgl2', { powerPreference: 'high-performance' });
    const ext = gl?.getExtension('WEBGL_debug_renderer_info');
    const name = ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : '';
    gl?.getExtension('WEBGL_lose_context')?.loseContext();
    return name;
  } catch {
    return '';
  }
}

let stencil = null;
/** "07", stencilled: drawn once to a canvas (white on black; the red channel is the ink). */
function stencilTexture() {
  if (stencil) return stencil;
  const c = document.createElement('canvas');
  c.width = 1024;
  c.height = 512;
  const g = c.getContext('2d');
  g.fillStyle = '#000';
  g.fillRect(0, 0, c.width, c.height);
  g.fillStyle = '#fff';
  g.textAlign = 'center';
  g.textBaseline = 'middle';
  g.font = '900 430px "Arial Black", "Arial", sans-serif';
  g.fillText('07', c.width / 2, c.height / 2 + 18);
  // stencil bridges: bars cut through the numerals
  g.fillStyle = '#000';
  g.fillRect(0, c.height / 2 - 9, c.width, 18);
  for (const x of [330, 690]) g.fillRect(x - 8, 0, 16, c.height);
  // a ruled box around it
  g.strokeStyle = '#fff';
  g.lineWidth = 12;
  g.strokeRect(36, 30, c.width - 72, c.height - 60);
  stencil = new THREE.CanvasTexture(c);
  stencil.colorSpace = THREE.NoColorSpace;
  stencil.anisotropy = 8;
  return stencil;
}
