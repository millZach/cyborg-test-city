// The district's pieces, glass and cars, each one instanced draw.
//
// Pieces are drawn straight from the solver's body buffer: a storage attribute three.js owns
// and the solver steps, so nothing is copied back to draw a body (Voxel City's zero-copy idea,
// sbobyn/three-voxel-destruction, MIT, src/render.ts; the setup is rewritten, the materials are ours).
//
// A piece is drawn as its box until it breaks; then the box's surface points are pulled in by
// the chunk table (world/chunks.ts), the same table its collision hull is built from. A piece
// riding a falling block is drawn at the block's pose instead of its own body's.

import {
  abs, attribute, cameraPosition, clamp, dot, float, floor, fract, fwidth, instanceIndex, length, max, min, mix, mod, mx_fractal_noise_float, mx_noise_float, normalGeometry, normalize,
  positionGeometry, positionView, positionWorld, pow, reflect, select, sin, smoothstep, step, storage, texture, transformNormalToView, uniformArray, varying, vec2, vec3, vec4,
} from 'three/tsl';
import * as THREE from 'three/webgpu';
import { BODY_FLOATS } from 'three-avbd/advanced';
import type { Bodies } from '../world/bodies.ts';
import { LATTICE } from '../world/chunks.ts';
import { type District, Kind } from '../world/types.ts';
import { type N, rotate, skyColour } from './view.ts';

export const MAX_BLOCKS = 8;
const MAX_BUILDINGS = 16;

/** Facade tones, linear: three of concrete, three of brick (world/building.ts BRICK_TONE says where brick starts). */
const TONES: [number, number, number][] = [
  [0.64, 0.61, 0.55], [0.6, 0.53, 0.43], [0.68, 0.6, 0.46], [0.42, 0.17, 0.11], [0.6, 0.45, 0.28], [0.27, 0.14, 0.1],
];
const CAR_PAINT: [number, number, number][] = [[0.55, 0.54, 0.51], [0.3, 0.09, 0.07], [0.09, 0.14, 0.22], [0.42, 0.36, 0.2], [0.04, 0.045, 0.05], [0.62, 0.62, 0.6]];

export class PieceMeshes {
  /** The body buffer as three.js sees it. Its GPU buffer goes to the solver. */
  readonly bodies: THREE.StorageInstancedBufferAttribute;
  readonly buffer: GPUBuffer;
  private readonly bodyNode: N;
  private readonly capacity: number;
  private readonly blockOrigin = Array.from({ length: MAX_BLOCKS }, () => new THREE.Vector4());
  private readonly blockPos = Array.from({ length: MAX_BLOCKS }, () => new THREE.Vector4());
  private readonly blockRot = Array.from({ length: MAX_BLOCKS }, () => new THREE.Vector4(0, 0, 0, 1));
  private readonly uOrigin: N = uniformArray(this.blockOrigin, 'vec4');
  private readonly uPos: N = uniformArray(this.blockPos, 'vec4');
  private readonly uRot: N = uniformArray(this.blockRot, 'vec4');
  private box!: THREE.InstancedBufferAttribute;
  private frame!: THREE.InstancedBufferAttribute;
  private link!: THREE.InstancedBufferAttribute;
  private paneDyn!: THREE.InstancedBufferAttribute;
  /** Per car: its body, its paint, its heading, and 1 once it has burnt. Indexed as `carOf` says. */
  private carDyn: THREE.InstancedBufferAttribute | null = null;
  private readonly carOf = new Map<number, number>();

  constructor(renderer: THREE.WebGPURenderer, capacity: number) {
    this.capacity = capacity;
    this.bodies = new THREE.StorageInstancedBufferAttribute(new Float32Array(capacity * BODY_FLOATS), 4);
    this.bodyNode = storage(this.bodies, 'vec4', capacity * (BODY_FLOATS / 4)).toReadOnly();
    const backend = renderer.backend as N;
    backend.createStorageAttribute(this.bodies);
    const buffer = backend.get(this.bodies).buffer as GPUBuffer | undefined;
    if (!buffer) throw new Error('three.js did not create a GPU buffer for the bodies');
    this.buffer = buffer;
  }

  /** Falling block `k` is at `pos`, turned by `rot`; its pieces were built around `origin`. */
  setBlock(k: number, origin: ArrayLike<number>, pos: ArrayLike<number>, rot: ArrayLike<number>): void {
    this.blockOrigin[k].set(origin[0], origin[1], origin[2], 0);
    this.blockPos[k].set(pos[0], pos[1], pos[2], 0);
    this.blockRot[k].set(rot[0], rot[1], rot[2], rot[3]);
  }

  /** The pose something built at `home` is drawn at: block `link`'s pose applied to it (link < 0: `own`). */
  private carried(link: N, home: N, own: { pos: N; rot: N }): { pos: N; rot: N } {
    const linked = link.greaterThanEqual(0);
    const k = max(link, 0).toInt();
    const rot = this.uRot.element(k);
    return { pos: select(linked, rotate(rot, home.sub(this.uOrigin.element(k).xyz)).add(this.uPos.element(k).xyz), own.pos), rot: select(linked, rot, own.rot) };
  }

  /** The pieces: body g is piece i where bodies.body[i] = g. */
  attachPieces(scene: THREE.Scene, district: District, bodies: Bodies): void {
    const n = this.capacity;
    const info = new Float32Array(n * 4).fill(-1);
    const home = new Float32Array(n * 4);
    district.pieces.forEach((p, i) => {
      const g = bodies.body[i];
      info.set([p.kind, p.shade, p.tint, p.building], 4 * g);
      home.set([p.pos[0], p.pos[1], p.pos[2], p.heading], 4 * g);
    });
    this.box = new THREE.InstancedBufferAttribute(bodies.box, 4);
    this.frame = new THREE.InstancedBufferAttribute(bodies.frame, 4);
    this.link = new THREE.InstancedBufferAttribute(bodies.link, 4);
    for (const a of [this.box, this.frame, this.link]) a.setUsage(THREE.DynamicDrawUsage);
    bodies.onDraw = () => {
      this.box.needsUpdate = this.frame.needsUpdate = this.link.needsUpdate = true;
    };
    const chunkTable = storage(new THREE.StorageBufferAttribute(bodies.chunkTable, 1), 'float', bodies.chunkTable.length).toReadOnly();

    // per building: its tone, where its number is stencilled, and which cell of the atlas holds it
    const tone = Array.from({ length: MAX_BUILDINGS }, () => new THREE.Vector4(0.6, 0.6, 0.6, 0));
    const rect = Array.from({ length: MAX_BUILDINGS }, () => new THREE.Vector4());
    const meta = Array.from({ length: MAX_BUILDINGS }, () => new THREE.Vector4());
    district.buildings.forEach((b, k) => {
      tone[k].set(...TONES[b.tone], b.tone >= 3 ? 1 : 0);
      rect[k].set(b.stencil.a0, b.stencil.a1, b.stencil.z0, b.stencil.z1);
      meta[k].set(b.stencil.axis, k, b.facade, 0);
    });
    const uTone: N = uniformArray(tone, 'vec4');
    const uRect: N = uniformArray(rect, 'vec4');
    const uMeta: N = uniformArray(meta, 'vec4');

    const aInfo: N = attribute('aInfo', 'vec4');
    const aHome: N = attribute('aHome', 'vec4');
    const aBox: N = attribute('aBox', 'vec4');
    const aFrame: N = attribute('aFrame', 'vec4');
    const aLink: N = attribute('aLink', 'vec4');
    const at = instanceIndex.mul(BODY_FLOATS / 4);
    const { pos, rot } = this.carried(aLink.w, aHome.xyz, { pos: this.bodyNode.element(at).xyz, rot: this.bodyNode.element(at.add(1)) });
    // broken: each surface point of the box pulled in by the chunk table
    const broken = step(1, aBox.w);
    const variant = floor(max(aBox.w.sub(1), 0));
    const lat = positionGeometry.add(0.5).mul(2).round();
    const pull = chunkTable.element(variant.mul(LATTICE).add(lat.x.mul(9)).add(lat.y.mul(3)).add(lat.z).toInt());
    const keep = mix(float(1), pull, broken);
    const local = positionGeometry.mul(aBox.xyz);
    const material = new THREE.MeshStandardNodeMaterial();
    material.positionNode = rotate(rot, rotate(aFrame, local.mul(keep).sub(aLink.xyz))).add(pos);
    // A whole piece is lit by its box's own normals; a broken one, whose faces have been pulled about, by the
    // facets as they lie. (Flat shading for all of them left the sun's shadow with no normal to offset along,
    // and every lit wall crawled with shadow acne.)
    const smooth: N = varying(rotate(rot, rotate(aFrame, normalGeometry)));
    const facet = positionView.dFdx().cross(positionView.dFdy()).normalize();
    const vBroken: N = varying(broken);
    material.normalNode = select(vBroken.greaterThan(0.5), facet, transformNormalToView(normalize(smooth)));

    const vInfo: N = varying(aInfo);
    const vHome: N = varying(aHome);
    const vLocal: N = varying(local);
    const vHalf: N = varying(aBox.xyz.mul(0.5));
    const vN: N = varying(normalGeometry);
    const vBreak: N = varying(float(1).sub(keep));
    const vState: N = varying(aBox.w);
    const kind = vInfo.x;
    const is = (k: number): N => abs(kind.sub(k)).lessThan(0.5);
    // (rounded, not truncated: a per-instance number arrives interpolated, and 2.9999998 truncates to the building next door,
    // which speckled every brick wall with its neighbour's tone)
    const b = max(vInfo.w, 0).add(0.5).toInt();
    // where this point of the piece was when its building stood (pieces are built square to the axes)
    const built = vHome.xyz.add(vLocal);
    const an: N = abs(vN);
    const sideX = an.x.greaterThan(0.5);
    const sideY = an.y.greaterThan(0.5);
    const faceBuilt: N = select(sideX, built.yz, select(sideY, built.xz, built.xy));
    const range = length(positionWorld.sub(cameraPosition));
    // concrete: cloudy, pitted, a little streaked down its faces, darker at its edges
    const cloud = mx_fractal_noise_float(vec3(faceBuilt.mul(0.55), vHome.x.mul(0.37)), 3, 2, 0.5, 1).mul(0.5).add(0.5);
    const pit = mx_noise_float(vec3(faceBuilt.mul(7), 1.0)).mul(0.5).add(0.5);
    const streak = mx_noise_float(vec3(faceBuilt.x.mul(2.2), faceBuilt.y.mul(0.12), 5.0)).mul(0.5).add(0.5);
    const e = vHalf.sub(abs(vLocal));
    const edge = max(min(e.x, e.y), min(max(e.x, e.y), e.z));
    const worn = mix(0.78, 1.0, smoothstep(0.0, 0.06, edge));
    const upright = an.z.lessThan(0.5);
    const tones: N = uTone.element(b);
    let base: N = vec3(0.5, 0.485, 0.455);
    base = select(is(Kind.Column), vec3(0.47, 0.455, 0.43), base);
    base = select(is(Kind.Wall), vec3(0.4, 0.385, 0.365), base);
    base = select(is(Kind.Roof), vec3(0.45, 0.44, 0.42), base);
    base = select(is(Kind.Panel), tones.xyz, base);
    const finish = base.mul(vInfo.y.mul(0.14).add(0.93)).mul(cloud.mul(0.28).add(0.82)).mul(pit.mul(0.1).add(0.94)).mul(worn).mul(select(upright, streak.mul(0.22).add(0.86), float(1)));
    // brick: courses in running bond, each brick a tone of its own, pale mortar (faded out at range, where it would shimmer)
    const course = faceBuilt.y.div(0.085);
    const row = floor(course);
    const along = faceBuilt.x.div(0.225).add(mod(row, 2).mul(0.5));
    const mortar = max(step(fract(course), 0.14), step(fract(along), 0.05));
    // (a tone of its own per brick: a hash of which brick it is, not noise, which bands when it is sampled brick by brick)
    const each = fract(sin(floor(along).mul(12.9898).add(row.mul(78.233)).add(vHome.y.mul(3.7))).mul(43758.5453));
    // (how many courses a pixel covers: with fewer than about three pixels to a course the pattern is only shimmer, so it fades to the wall's tone)
    const near = smoothstep(0.42, 0.16, fwidth(course)).mul(smoothstep(150, 40, range));
    const brickCol = mix(tones.xyz.mul(each.sub(0.5).mul(0.26).mul(near).add(1)), vec3(0.6, 0.57, 0.52), mortar.mul(0.7).mul(near)).mul(cloud.mul(0.3).add(0.8)).mul(worn);
    const bricked = is(Kind.Panel).and(tones.w.greaterThan(0.5)).and(upright);
    let col: N = select(bricked, brickCol, finish);
    // a wall panel's window: the dark opening behind its pane, a pale reveal round it
    const thinX = vHalf.x.lessThan(vHalf.y);
    const outer = select(thinX, sideX, sideY);
    const u = select(thinX, vLocal.y, vLocal.x);
    const halfU = select(thinX, vHalf.y, vHalf.x);
    const wide = min(float(0.75), halfU.sub(0.44));
    const up = vLocal.z.add(vHalf.z);
    const inWindow = max(abs(u).sub(wide), max(float(0.95).sub(up), up.sub(2.55)));
    const windowed = is(Kind.Panel).and(abs(vInfo.z.sub(2)).lessThan(0.5)).and(outer);
    col = select(windowed, mix(vec3(0.02, 0.022, 0.025), mix(vec3(0.7, 0.68, 0.62), col, smoothstep(0.06, 0.1, inWindow)), smoothstep(-0.02, 0.0, inWindow)), col);
    // the stencilled number, on the outward faces of the panels that carry it
    const r: N = uRect.element(b);
    const m: N = uMeta.element(b);
    const acrossX = m.x.lessThan(0.5);
    const a = select(acrossX, built.y, built.x);
    const outward = select(acrossX, vN.x, vN.y);
    const flip = select(acrossX, outward.lessThan(0), outward.greaterThan(0));
    const su = a.sub(r.x).div(r.y.sub(r.x));
    const st: N = vec2(select(flip, float(1).sub(su), su), built.z.sub(r.z).div(r.w.sub(r.z)));
    const inRect = st.x.greaterThan(0).and(st.x.lessThan(1)).and(st.y.greaterThan(0)).and(st.y.lessThan(1));
    const cellU = mod(m.y, 4);
    const cellV = floor(m.y.div(4));
    const sc: N = clamp(st, 0.004, 0.996);
    const atlas = vec2(cellU.add(sc.x).div(4), float(1).sub(cellV.add(float(1).sub(sc.y)).div(4)));
    const carries = is(Kind.Panel).and(abs(vInfo.z.sub(1)).lessThan(0.5)).and(abs(outward).greaterThan(0.5)).and(inRect);
    const ink = texture(stencilAtlas(district), atlas).r.mul(select(carries, float(1), float(0)));
    // (pale ink on dark brick, dark ink on everything else)
    const inkCol = select(dot(tones.xyz, vec3(0.33)).lessThan(0.3), vec3(0.74, 0.72, 0.66), vec3(0.045, 0.045, 0.05));
    col = mix(col, inkCol, ink.mul(pit.mul(0.25).add(0.72)));
    // street things: steel posts, range signs in hazard stripes, the camera housing
    const steel = vec3(0.3, 0.31, 0.32).mul(cloud.mul(0.3).add(0.8));
    const stripes = step(fract(faceBuilt.x.add(faceBuilt.y).mul(2.2)), 0.5);
    const plates = [vec3(0.78, 0.6, 0.06), vec3(0.72, 0.72, 0.7), vec3(0.75, 0.3, 0.06), vec3(0.1, 0.22, 0.5)];
    let plate: N = plates[0];
    for (let k = 1; k < plates.length; k++) plate = select(abs(vInfo.z.sub(k)).lessThan(0.5), plates[k], plate);
    const border = smoothstep(0.1, 0.06, min(max(e.x, e.y), e.z));
    col = select(is(Kind.Post), steel, col);
    col = select(is(Kind.Sign), mix(mix(plate, vec3(0.04, 0.04, 0.045), stripes.mul(step(vInfo.z, 0.5).add(step(1.5, vInfo.z).mul(step(vInfo.z, 2.5))))), vec3(0.04, 0.04, 0.045), border), col);
    col = select(is(Kind.Mast), mix(steel.mul(0.8), vec3(0.74, 0.74, 0.72), step(0.5, vInfo.z)), col);
    // cracked (still whole): dark veins. Broken: the pulled-in parts show the broken face, rough and darker, aggregate showing
    const cracked = clamp(vState, 0, 1).mul(float(1).sub(broken));
    const vein = smoothstep(0.9, 0.97, float(1).sub(abs(mx_noise_float(vec3(faceBuilt.mul(0.9), vHome.z.mul(0.7))))));
    col = col.mul(float(1).sub(vein.mul(cracked).mul(0.8)));
    const stones = mx_noise_float(vLocal.mul(9)).mul(0.5).add(0.5);
    const raw = select(bricked.or(is(Kind.Panel).and(tones.w.greaterThan(0.5))), tones.xyz.mul(0.8), base.mul(0.62)).mul(stones.mul(0.5).add(0.72));
    col = mix(col, raw, smoothstep(0.02, 0.16, vBreak));
    material.colorNode = col;
    const metal = is(Kind.Post).or(is(Kind.Mast));
    material.roughnessNode = select(metal, float(0.5), float(0.93));
    material.metalnessNode = select(metal, float(0.7), float(0));

    const box = new THREE.BoxGeometry(1, 1, 1, 2, 2, 2);
    const geometry = new THREE.InstancedBufferGeometry();
    geometry.index = box.index;
    geometry.setAttribute('position', box.getAttribute('position'));
    geometry.setAttribute('normal', box.getAttribute('normal'));
    geometry.setAttribute('aInfo', new THREE.InstancedBufferAttribute(info, 4));
    geometry.setAttribute('aHome', new THREE.InstancedBufferAttribute(home, 4));
    geometry.setAttribute('aBox', this.box);
    geometry.setAttribute('aFrame', this.frame);
    geometry.setAttribute('aLink', this.link);
    geometry.instanceCount = n;
    const mesh = new THREE.Mesh(geometry, material);
    mesh.frustumCulled = false;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    scene.add(mesh);
  }

  /** The glass: a pane is drawn where it was built, or on the falling block that carries its host, until it shatters. */
  attachGlass(scene: THREE.Scene, district: District): void {
    const { panes } = district;
    const n = Math.max(1, panes.length);
    const where = new Float32Array(n * 4);
    const size = new Float32Array(n * 4);
    const dyn = new Float32Array(n * 4);
    panes.forEach((p, i) => {
      where.set([p.pos[0], p.pos[1], p.pos[2], p.building], 4 * i);
      size.set([p.size[0], p.size[1], p.size[2], (i * 0.618) % 1], 4 * i);
      dyn.set([1, -1, 0, 0], 4 * i);
    });
    this.paneDyn = new THREE.InstancedBufferAttribute(dyn, 4);
    this.paneDyn.setUsage(THREE.DynamicDrawUsage);
    const aWhere: N = attribute('aWhere', 'vec4');
    const aSize: N = attribute('aSize', 'vec4');
    const aDyn: N = attribute('aDyn', 'vec4');
    const local = positionGeometry.mul(aSize.xyz);
    const { pos, rot } = this.carried(aDyn.y, aWhere.xyz, { pos: aWhere.xyz, rot: vec4(0, 0, 0, 1) });
    const material = new THREE.MeshStandardNodeMaterial();
    material.positionNode = select(aDyn.x.lessThan(0.5), vec3(0, 0, -50), rotate(rot, local).add(pos));
    const nWorld: N = varying(rotate(rot, normalGeometry));
    const vLocal: N = varying(local);
    const vHalf: N = varying(aSize.xyz.mul(0.5));
    const vSeed: N = varying(aSize.w.mul(17).add(aWhere.z.mul(0.7)));
    // frame at the pane's edge (across its two long ways)
    const e = vHalf.sub(abs(vLocal));
    const inPlane: N = select(vHalf.x.lessThan(vHalf.y), vec2(e.y, e.z), vec2(e.x, e.z));
    const frame = smoothstep(0.075, 0.055, min(inPlane.x, inPlane.y));
    // mirror glass: the sky (or the ground) in it, more at a glancing angle
    const view: N = normalize(positionWorld.sub(cameraPosition));
    const nrm: N = normalize(nWorld);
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
    geometry.setAttribute('aWhere', new THREE.InstancedBufferAttribute(where, 4));
    geometry.setAttribute('aSize', new THREE.InstancedBufferAttribute(size, 4));
    geometry.setAttribute('aDyn', this.paneDyn);
    geometry.instanceCount = panes.length;
    const mesh = new THREE.Mesh(geometry, material);
    mesh.frustumCulled = false;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    scene.add(mesh);
  }

  /** Pane `i` is whole (drawn) or broken (not), and rides block `link` (-1: stands where it was built). */
  setPane(i: number, alive: boolean, link = -1): void {
    this.paneDyn.array[4 * i] = alive ? 1 : 0;
    this.paneDyn.array[4 * i + 1] = link;
    this.paneDyn.needsUpdate = true;
  }

  resetPanes(): void {
    const a = this.paneDyn.array;
    for (let i = 0; i < a.length; i += 4) {
      a[i] = 1;
      a[i + 1] = -1;
    }
    this.paneDyn.needsUpdate = true;
  }

  /** Car piece `id` is drawn burnt out (or, `on` false, in its paint again). */
  setCarBurnt(id: number, on: boolean): void {
    const i = this.carOf.get(id);
    if (i === undefined || !this.carDyn) return;
    this.carDyn.array[4 * i + 3] = on ? 1 : 0;
    this.carDyn.needsUpdate = true;
  }

  resetCars(): void {
    if (!this.carDyn) return;
    for (let i = 0; i < this.carDyn.count; i++) this.carDyn.array[4 * i + 3] = 0;
    this.carDyn.needsUpdate = true;
  }

  /** Cars: one solver body each (a box), drawn as a body, a cabin and four wheels. */
  attachCars(scene: THREE.Scene, district: District, bodies: Bodies): void {
    const cars = district.pieces.filter((p) => p.kind === Kind.Car);
    if (!cars.length) return;
    const parts: THREE.BufferGeometry[] = [];
    const part = (g: THREE.BufferGeometry, x: number, y: number, z: number, code: number) => {
      g.translate(x, y, z);
      const n = g.getAttribute('position').count;
      g.setAttribute('aPart', new THREE.BufferAttribute(new Float32Array(n).fill(code), 1));
      parts.push(g);
    };
    // (the body's box is 1.42 high; z here is from its middle)
    part(new THREE.BoxGeometry(4.4, 1.8, 0.62), 0, 0, -0.2, 0);
    const cabin = new THREE.BoxGeometry(2.4, 1.64, 0.56);
    const cp = cabin.getAttribute('position');
    for (let i = 0; i < cp.count; i++) {
      // tapered: the roof shorter and narrower than the waist
      if (cp.getZ(i) > 0) cp.setXYZ(i, cp.getX(i) * 0.7, cp.getY(i) * 0.9, cp.getZ(i));
    }
    part(cabin, -0.25, 0, 0.39, 1);
    for (const [wx, wy] of [[1.38, 0.82], [1.38, -0.82], [-1.38, 0.82], [-1.38, -0.82]]) {
      const wheel = new THREE.CylinderGeometry(0.33, 0.33, 0.24, 14);
      part(wheel, wx, wy, -0.38, 2);
    }
    const count = parts.reduce((a, g) => a + g.getAttribute('position').count, 0);
    const position = new Float32Array(count * 3);
    const partCode = new Float32Array(count);
    const index: number[] = [];
    let o = 0;
    for (const g of parts) {
      const src = g.getAttribute('position');
      position.set(src.array as Float32Array, o * 3);
      partCode.set(g.getAttribute('aPart').array as Float32Array, o);
      for (const k of g.index!.array) index.push(k + o);
      o += src.count;
    }
    const inst = new Float32Array(cars.length * 4);
    cars.forEach((c, i) => {
      inst.set([bodies.body[c.id], c.tint, c.heading, 0], 4 * i);
      this.carOf.set(c.id, i);
    });
    this.carDyn = new THREE.InstancedBufferAttribute(inst, 4);
    this.carDyn.setUsage(THREE.DynamicDrawUsage);
    const aCar: N = attribute('aCar', 'vec4');
    const aPart: N = attribute('aPart', 'float');
    const at = aCar.x.toInt().mul(BODY_FLOATS / 4);
    const pos = this.bodyNode.element(at).xyz;
    const rot = this.bodyNode.element(at.add(1));
    // a car built along y is the same car turned a quarter
    const p: N = positionGeometry;
    const turned = select(aCar.z.greaterThan(0.5), vec3(p.y.negate(), p.x, p.z), p);
    const material = new THREE.MeshStandardNodeMaterial({ flatShading: true });
    material.positionNode = rotate(rot, turned).add(pos);
    const vPart: N = varying(aPart);
    const vTint: N = varying(aCar.y);
    const vP: N = varying(p);
    let paint: N = vec3(...CAR_PAINT[0]);
    for (let k = 1; k < CAR_PAINT.length; k++) paint = select(abs(vTint.sub(k)).lessThan(0.5), vec3(...CAR_PAINT[k]), paint);
    const sill = smoothstep(-0.47, -0.4, vP.z);
    const body = mix(vec3(0.03, 0.03, 0.03), paint, sill);
    const glasshouse = mix(vec3(0.03, 0.04, 0.05), paint, step(0.655, vP.z));
    // (burnt out: paint, glass and tyres all gone to the same scorched black)
    const vBurnt: N = varying(aCar.w);
    const fresh = select(vPart.lessThan(0.5), body, select(vPart.lessThan(1.5), glasshouse, vec3(0.025, 0.025, 0.027)));
    material.colorNode = mix(fresh, vec3(0.05, 0.044, 0.04), vBurnt.mul(0.88));
    material.roughnessNode = mix(select(vPart.greaterThan(1.5), float(0.9), float(0.35)), float(0.95), vBurnt);
    material.metalnessNode = select(vPart.greaterThan(1.5), float(0), float(0.25)).mul(float(1).sub(vBurnt));
    const geometry = new THREE.InstancedBufferGeometry();
    geometry.setIndex(index);
    geometry.setAttribute('position', new THREE.BufferAttribute(position, 3));
    geometry.setAttribute('aPart', new THREE.BufferAttribute(partCode, 1));
    geometry.setAttribute('aCar', this.carDyn);
    geometry.instanceCount = cars.length;
    const mesh = new THREE.Mesh(geometry, material);
    mesh.frustumCulled = false;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    scene.add(mesh);
  }
}

let atlasTexture: THREE.CanvasTexture | null = null;
/** Every building's number, stencilled, in a 4 by 4 atlas (white on black; the red channel is the ink). */
function stencilAtlas(district: District): THREE.CanvasTexture {
  if (atlasTexture) return atlasTexture;
  const [cw, ch] = [512, 256];
  const c = document.createElement('canvas');
  c.width = cw * 4;
  c.height = ch * 4;
  const g = c.getContext('2d')!;
  g.fillStyle = '#000';
  g.fillRect(0, 0, c.width, c.height);
  district.buildings.forEach((b, k) => {
    const [x, y] = [(k % 4) * cw, Math.floor(k / 4) * ch];
    g.save();
    g.beginPath();
    g.rect(x, y, cw, ch);
    g.clip();
    g.fillStyle = '#fff';
    g.textAlign = 'center';
    g.textBaseline = 'middle';
    g.font = '900 210px "Arial Black", "Arial", sans-serif';
    g.fillText(b.number, x + cw / 2, y + ch / 2 + 10);
    // stencil bridges: bars cut through the numerals
    g.fillStyle = '#000';
    g.fillRect(x, y + ch / 2 - 5, cw, 10);
    for (const bx of [cw * 0.33, cw * 0.67]) g.fillRect(x + bx - 4, y, 8, ch);
    // a ruled box around it
    g.strokeStyle = '#fff';
    g.lineWidth = 7;
    g.strokeRect(x + 22, y + 18, cw - 44, ch - 36);
    g.restore();
  });
  atlasTexture = new THREE.CanvasTexture(c);
  atlasTexture.colorSpace = THREE.NoColorSpace;
  atlasTexture.anisotropy = 8;
  return atlasTexture;
}
