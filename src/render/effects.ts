// What breaking throws off besides the pieces themselves: dust that hangs and takes the sun,
// glass shards, and fragments of concrete and brick. None of it collides. Shards and fragments
// fly a ballistic arc worked out in the vertex shader (nothing per frame on the CPU) and lie
// where they land; dust is a few thousand soft puffs moved on the CPU and shaded against a
// coarse grid of their own density, so a cloud is lit on its sunny side and dark in its core.
// A puff can be hot: it is drawn as fire while it cools, and is smoke after. Embers are sparks
// and glowing scars: bright streaks that fly, fall and go out, worked out in the vertex shader.
//
// Ported from the tower prototype's effects.js. (The self-shadowing grid is the idea Voxel
// City's particles use, MIT, sbobyn; this is a small CPU version, not its code.)

import {
  abs, attribute, cameraFar, cameraNear, cameraPosition, cameraViewMatrix, clamp, cos, cross, dot, float, floor, length, max, mix, normalGeometry, perspectiveDepthToViewZ, positionGeometry, positionView,
  pow, screenUV, select, sin, sqrt, storage, texture, transformNormalToView, uniform, uv, varying, vec2, vec3, viewportDepthTexture,
} from 'three/tsl';
import * as THREE from 'three/webgpu';
import { CHUNK_VARIANTS, LATTICE } from '../world/chunks.ts';
import type { Pane } from '../world/types.ts';
import { type N, SUN } from './view.ts';

const G = 9.81;
const rand = (a: number, b: number) => a + Math.random() * (b - a);

// ------------------------------------------------------------------------------------------
// Ballistic bits: shards of glass, and fragments of whatever broke
// ------------------------------------------------------------------------------------------

class Bits {
  readonly capacity: number;
  live = 0;
  private next = 0;
  private dirty = false;
  private readonly p0: THREE.InstancedBufferAttribute; // xyz, born (0: unused)
  private readonly v0: THREE.InstancedBufferAttribute; // xyz, seed
  private readonly sz: THREE.InstancedBufferAttribute; // size xyz, spin
  private readonly tone: THREE.InstancedBufferAttribute; // rgb, 0

  /** `chunkTable`: fragments drawn as irregular chunks (world/chunks.ts); none: thin glinting shards of glass. */
  constructor(scene: THREE.Scene, time: N, capacity: number, chunkTable: Float32Array | null) {
    const glass = !chunkTable;
    this.capacity = capacity;
    this.p0 = new THREE.InstancedBufferAttribute(new Float32Array(capacity * 4), 4);
    this.v0 = new THREE.InstancedBufferAttribute(new Float32Array(capacity * 4), 4);
    this.sz = new THREE.InstancedBufferAttribute(new Float32Array(capacity * 4), 4);
    this.tone = new THREE.InstancedBufferAttribute(new Float32Array(capacity * 4), 4);
    for (const a of [this.p0, this.v0, this.sz, this.tone]) a.setUsage(THREE.DynamicDrawUsage);
    const p0: N = attribute('aP0', 'vec4');
    const v0: N = attribute('aV0', 'vec4');
    const sz: N = attribute('aSz', 'vec4');
    const age = time.sub(p0.w);
    // lands when its arc reaches the ground, and lies there
    const drop = max(p0.z.sub(0.06), 0);
    const land = v0.z.add(sqrt(v0.z.mul(v0.z).add(drop.mul(2 * G)))).div(G);
    const t = clamp(age, 0, land);
    const lying = age.greaterThan(land);
    // (air drag: sideways speed dies off, so a burst hangs out from the facade rather than flying on)
    const k = float(0.3);
    const reach = float(1).sub(k.mul(t).negate().exp()).div(k);
    const centre = vec3(p0.x.add(v0.x.mul(reach)), p0.y.add(v0.y.mul(reach)), p0.z.add(v0.z.mul(t)).sub(t.mul(t).mul(G / 2)));
    const seed = v0.w;
    const axis = vec3(sin(seed.mul(12.9)), cos(seed.mul(7.3)), sin(seed.mul(3.7).add(1))).normalize();
    const angle = select(lying, seed.mul(40), t.mul(sz.w).add(seed.mul(6.28)));
    const flat = select(lying, vec3(0, 0, 1), axis).normalize();
    const turn = (v: N): N => {
      // Rodrigues: v about `flat` by `angle`
      const c = cos(angle);
      const s = sin(angle);
      return v.mul(c).add(cross(flat, v).mul(s)).add(flat.mul(dot(flat, v)).mul(float(1).sub(c)));
    };
    const gone = p0.w.lessThanEqual(0).or(age.lessThan(0)).or(age.greaterThan(glass ? land.add(9) : 1e6));
    let local: N = positionGeometry.mul(sz.xyz);
    const material = new THREE.MeshStandardNodeMaterial({ flatShading: !glass });
    if (chunkTable) {
      // an irregular chunk: the box's surface points pulled in by the chunk table
      const table = storage(new THREE.StorageBufferAttribute(chunkTable, 1), 'float', chunkTable.length).toReadOnly();
      const lat = positionGeometry.add(0.5).mul(2).round();
      const variant = floor(seed.mul(CHUNK_VARIANTS - 0.01));
      local = local.mul(table.element(variant.mul(LATTICE).add(lat.x.mul(9)).add(lat.y.mul(3)).add(lat.z).toInt()));
      const shade: N = varying(sin(seed.mul(91.7)).mul(0.5).add(0.5));
      const vTone: N = varying(attribute('aTone', 'vec4'));
      material.colorNode = vTone.xyz.mul(mix(0.6, 1.0, shade));
      material.roughnessNode = float(0.95);
    } else {
      const n: N = varying(turn(normalGeometry));
      material.normalNode = transformNormalToView(n.normalize());
      // glints as it turns
      const glint = pow(abs(sin(angle.mul(0.5).add(seed.mul(20)))), 48);
      // (lying on the ground it is a dull green-grey fleck with the odd glint, not a white tile)
      const vGlint: N = varying(select(lying, pow(abs(sin(seed.mul(77))), 40).mul(0.25), glint));
      const vLying: N = varying(select(lying, float(1), float(0)));
      material.colorNode = vec3(0.07, 0.1, 0.11);
      material.emissiveNode = mix(vec3(0.3, 0.42, 0.5).mul(mix(float(0.16), float(0.05), vLying)), vec3(1.0, 0.9, 0.75).mul(4), vGlint);
      material.roughnessNode = mix(float(0.1), float(0.6), vLying);
    }
    // (a lying fragment sits half its height up, so it rests on the ground and not in it)
    const rest = select(lying, vec3(0, 0, sz.z.mul(glass ? 0 : 0.3)), vec3(0, 0, 0));
    material.positionNode = select(gone, vec3(0, 0, -60), turn(local).add(centre).add(rest));
    const box = glass ? new THREE.BoxGeometry(1, 1, 1) : new THREE.BoxGeometry(1, 1, 1, 2, 2, 2);
    const geometry = new THREE.InstancedBufferGeometry();
    geometry.index = box.index;
    geometry.setAttribute('position', box.getAttribute('position'));
    geometry.setAttribute('normal', box.getAttribute('normal'));
    geometry.setAttribute('aP0', this.p0);
    geometry.setAttribute('aV0', this.v0);
    geometry.setAttribute('aSz', this.sz);
    if (!glass) geometry.setAttribute('aTone', this.tone);
    geometry.instanceCount = capacity;
    const mesh = new THREE.Mesh(geometry, material);
    mesh.frustumCulled = false;
    mesh.castShadow = !glass;
    scene.add(mesh);
  }

  add(at: ArrayLike<number>, vel: ArrayLike<number>, size: ArrayLike<number>, spin: number, born: number, tone: ArrayLike<number> = [0.5, 0.48, 0.45]): void {
    const i = this.next;
    this.next = (this.next + 1) % this.capacity;
    this.live = Math.min(this.capacity, this.live + 1);
    this.p0.array.set([at[0], at[1], at[2], Math.max(born, 1e-3)], 4 * i);
    this.v0.array.set([vel[0], vel[1], vel[2], Math.random()], 4 * i);
    this.sz.array.set([size[0], size[1], size[2], spin], 4 * i);
    this.tone.array.set([tone[0], tone[1], tone[2], 0], 4 * i);
    this.dirty = true;
  }

  flush(): void {
    if (!this.dirty) return;
    this.dirty = false;
    for (const a of [this.p0, this.v0, this.sz, this.tone]) a.needsUpdate = true;
  }

  clear(): void {
    (this.p0.array as Float32Array).fill(0);
    this.next = 0;
    this.live = 0;
    this.dirty = true;
  }
}

// ------------------------------------------------------------------------------------------
// Embers: sparks, and the glowing scar a beam leaves
// ------------------------------------------------------------------------------------------

class Embers {
  readonly capacity: number;
  private next = 0;
  private dirty = false;
  private readonly p0: THREE.InstancedBufferAttribute; // xyz, born (0: unused)
  private readonly v0: THREE.InstancedBufferAttribute; // xyz, how much of gravity it feels (0: it stays where it is put)
  private readonly look: THREE.InstancedBufferAttribute; // width (m), length per m/s of its speed, life (s), 0
  private readonly tone: THREE.InstancedBufferAttribute; // rgb, 0

  constructor(scene: THREE.Scene, time: N, capacity: number) {
    this.capacity = capacity;
    this.p0 = new THREE.InstancedBufferAttribute(new Float32Array(capacity * 4), 4);
    this.v0 = new THREE.InstancedBufferAttribute(new Float32Array(capacity * 4), 4);
    this.look = new THREE.InstancedBufferAttribute(new Float32Array(capacity * 4), 4);
    this.tone = new THREE.InstancedBufferAttribute(new Float32Array(capacity * 4), 4);
    for (const a of [this.p0, this.v0, this.look, this.tone]) a.setUsage(THREE.DynamicDrawUsage);
    const p0: N = attribute('eP0', 'vec4');
    const v0: N = attribute('eV0', 'vec4');
    const look: N = attribute('eLook', 'vec4');
    const age = time.sub(p0.w);
    const life = max(look.z, 0.01);
    // (air drag: a spark is quick off the mark and soon spent)
    const k = float(1.6);
    const spent = k.mul(age).negate().exp();
    const fallen = age.mul(age).mul(G / 2).mul(v0.w);
    const flown = p0.xyz.add(v0.xyz.mul(float(1).sub(spent).div(k)));
    const centre = vec3(flown.x, flown.y, max(flown.z.sub(fallen), 0.04));
    const vel = vec3(v0.x.mul(spent), v0.y.mul(spent), v0.z.mul(spent).sub(age.mul(G).mul(v0.w)));
    const speed = length(vel);
    // a card that faces the camera, drawn out along the way the spark is going
    const vm: N = cameraViewMatrix;
    const up = vec3(vm.element(0).y, vm.element(1).y, vm.element(2).y);
    const along = select(speed.greaterThan(0.3), vel.div(max(speed, 0.001)), up);
    const side = cross(along, cameraPosition.sub(centre)).normalize();
    const q: N = positionGeometry.xy;
    const half = look.x.mul(0.5);
    const gone = p0.w.lessThanEqual(0).or(age.lessThan(0)).or(age.greaterThan(life));
    const material = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, fog: false, blending: THREE.AdditiveBlending });
    material.positionNode = select(gone, vec3(0, 0, -60), centre.add(along.mul(q.x.mul(half.add(speed.mul(look.y))))).add(side.mul(q.y.mul(half))));
    // white hot, then its own colour, then out
    const left: N = varying(clamp(float(1).sub(age.div(life)), 0, 1));
    const vTone: N = varying(attribute('eTone', 'vec4'));
    const d: N = uv().sub(0.5).mul(2);
    material.colorNode = mix(vTone.xyz, vec3(1.6, 1.5, 1.3).mul(max(vTone.x, max(vTone.y, vTone.z))), pow(left, 6)).mul(pow(left, 1.4));
    material.opacityNode = clamp(float(1).sub(dot(d, d)), 0, 1);
    const quad = new THREE.PlaneGeometry(2, 2);
    const geometry = new THREE.InstancedBufferGeometry();
    geometry.index = quad.index;
    geometry.setAttribute('position', quad.getAttribute('position'));
    geometry.setAttribute('uv', quad.getAttribute('uv'));
    geometry.setAttribute('eP0', this.p0);
    geometry.setAttribute('eV0', this.v0);
    geometry.setAttribute('eLook', this.look);
    geometry.setAttribute('eTone', this.tone);
    geometry.instanceCount = capacity;
    const mesh = new THREE.Mesh(geometry, material);
    mesh.frustumCulled = false;
    mesh.renderOrder = 11;
    scene.add(mesh);
  }

  /** `gravity`: 1 falls as a spark does, 0 stays where it is put. `streak`: metres of length per m/s of its speed. */
  add(at: ArrayLike<number>, vel: ArrayLike<number>, width: number, life: number, born: number, tone: ArrayLike<number>, gravity = 1, streak = 0.02): void {
    const i = this.next;
    this.next = (this.next + 1) % this.capacity;
    this.p0.array.set([at[0], at[1], at[2], Math.max(born, 1e-3)], 4 * i);
    this.v0.array.set([vel[0], vel[1], vel[2], gravity], 4 * i);
    this.look.array.set([width, streak, life, 0], 4 * i);
    this.tone.array.set([tone[0], tone[1], tone[2], 0], 4 * i);
    this.dirty = true;
  }

  flush(): void {
    if (!this.dirty) return;
    this.dirty = false;
    for (const a of [this.p0, this.v0, this.look, this.tone]) a.needsUpdate = true;
  }

  clear(): void {
    (this.p0.array as Float32Array).fill(0);
    this.next = 0;
    this.dirty = true;
  }
}

// ------------------------------------------------------------------------------------------
// Dust
// ------------------------------------------------------------------------------------------

const MAX_DUST = 6000;
/** Metres from the camera: dust nearer than the first is not drawn, and it is at full strength from the second on. */
const NEAR_FADE = [1.5, 9];
/** The grid dust shades itself against: cells of CELL metres over the district. */
const CELL = 4;
const GRID = [72, 72, 26];
const ORIGIN = [-144, -144, 0];
/** Dust colours (linear): pulverised concrete, brick, and the desert floor it kicks up. */
export const DUST = { concrete: [0.56, 0.53, 0.48], brick: [0.52, 0.36, 0.28], sand: [0.58, 0.46, 0.32], smoke: [0.07, 0.065, 0.06] } as const;
/** Sparks: what a beam strikes off concrete, and what a burning car throws. */
const SPARK = { beam: [2.2, 3.4, 4.2], hot: [4.5, 2.2, 0.6], scar: [3.6, 1.1, 0.2] } as const;

/** A soft, lumpy puff (alpha in every channel), built once. */
function puffTexture(size = 128): THREE.DataTexture {
  const hash = (x: number, y: number, s: number) => {
    let h = Math.imul(x, 374761393) ^ Math.imul(y, 668265263) ^ Math.imul(s, 2246822519);
    h = Math.imul(h ^ (h >>> 13), 1274126177);
    return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
  };
  const noise = (x: number, y: number, s: number) => {
    const x0 = Math.floor(x), y0 = Math.floor(y);
    const fx = x - x0, fy = y - y0;
    const sx = fx * fx * (3 - 2 * fx), sy = fy * fy * (3 - 2 * fy);
    const a = hash(x0, y0, s), b = hash(x0 + 1, y0, s), c = hash(x0, y0 + 1, s), d = hash(x0 + 1, y0 + 1, s);
    return a + (b - a) * sx + (c - a) * sy + (a - b - c + d) * sx * sy;
  };
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const u = ((x + 0.5) / size) * 2 - 1, v = ((y + 0.5) / size) * 2 - 1;
      const lump = 0.5 * noise(u * 2.2 + 7, v * 2.2 + 3, 1) + 0.3 * noise(u * 4.6, v * 4.6, 2) + 0.2 * noise(u * 9.4, v * 9.4, 3);
      // billows: the edge pushed in and out by the lumps, firm rather than feathered
      const r = Math.hypot(u, v) + (lump - 0.5) * 0.8;
      const e = Math.max(0, Math.min(1, (0.92 - r) / 0.42));
      const a = e * e * (3 - 2 * e) * (0.78 + 0.44 * lump);
      const o = 4 * (y * size + x);
      data[o] = data[o + 1] = data[o + 2] = data[o + 3] = Math.round(255 * Math.min(1, a));
    }
  }
  const t = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  t.magFilter = THREE.LinearFilter;
  t.minFilter = THREE.LinearMipmapLinearFilter;
  t.generateMipmaps = true;
  t.needsUpdate = true;
  return t;
}

export interface PuffOptions {
  /** Radius (m), growth (m/s at first), life (s), alpha. */
  size: number;
  growth: number;
  life: number;
  alpha: number;
  /** Drag (1/s), lift (m/s2 upward), tint. */
  drag?: number;
  lift?: number;
  tint?: readonly number[];
  /** Fire: how hot it starts (0: it is dust; 1: flame; more: white at the heart) and the seconds it takes to cool to smoke of its tint. */
  heat?: number;
  cool?: number;
}

class Dust {
  enabled = true;
  live = 0;
  private next = 0;
  private readonly pos = new Float32Array(MAX_DUST * 3);
  private readonly vel = new Float32Array(MAX_DUST * 3);
  private readonly par = new Float32Array(MAX_DUST * 8); // size, growth, age, life, alpha, drag, lift, seed
  private readonly tint = new Float32Array(MAX_DUST * 3);
  private readonly heat = new Float32Array(MAX_DUST * 2); // heat at first, seconds to cool
  private readonly alive = new Uint8Array(MAX_DUST);
  private readonly density = new Float32Array(GRID[0] * GRID[1] * GRID[2]);
  private readonly aPos = new THREE.InstancedBufferAttribute(new Float32Array(MAX_DUST * 4), 4); // xyz, size
  private readonly aCol = new THREE.InstancedBufferAttribute(new Float32Array(MAX_DUST * 4), 4); // rgb, alpha
  private readonly aLit = new THREE.InstancedBufferAttribute(new Float32Array(MAX_DUST * 4), 4); // sunlight, turn, seed, heat
  private readonly sunView = uniform(new THREE.Vector3(0, 0, 1));
  private readonly mesh: THREE.Mesh;

  constructor(scene: THREE.Scene) {
    for (const a of [this.aPos, this.aCol, this.aLit]) a.setUsage(THREE.DynamicDrawUsage);
    const aPos: N = attribute('aPos', 'vec4');
    const aCol: N = attribute('aCol', 'vec4');
    const aLit: N = attribute('aLit', 'vec4');
    // a camera-facing card, turned about the view axis
    const vm: N = cameraViewMatrix;
    const right = vec3(vm.element(0).x, vm.element(1).x, vm.element(2).x);
    const up = vec3(vm.element(0).y, vm.element(1).y, vm.element(2).y);
    const c = cos(aLit.y);
    const s = sin(aLit.y);
    const q: N = positionGeometry.xy;
    const corner: N = vec2(q.x.mul(c).sub(q.y.mul(s)), q.x.mul(s).add(q.y.mul(c))).mul(aPos.w);
    const material = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false });
    material.positionNode = select(aCol.w.lessThanEqual(0.001), vec3(0, 0, -80), aPos.xyz.add(right.mul(corner.x)).add(up.mul(corner.y)));
    const vCol: N = varying(aCol);
    const vLit: N = varying(aLit);
    const vTurn: N = varying(vec2(c, s));
    const vSize: N = varying(aPos.w);
    const puff = texture(puffTexture(), uv());
    // lit as a ball: its sunward side bright, the far side in its own shade
    const d: N = uv().sub(0.5).mul(2);
    const ball = vec3(d.x.mul(vTurn.x).sub(d.y.mul(vTurn.y)), d.x.mul(vTurn.y).add(d.y.mul(vTurn.x)), sqrt(max(float(1).sub(dot(d, d)), 0.0)));
    const facing = dot(ball.normalize(), this.sunView).mul(0.5).add(0.5);
    const sun = vec3(1.0, 0.8, 0.58).mul(1.9).mul(vLit.x).mul(mix(0.22, 1.0, facing.mul(facing)));
    const skyLight = vec3(0.4, 0.46, 0.56).mul(mix(0.6, 1.0, ball.y.mul(0.5).add(0.5))).mul(vLit.x.mul(0.4).add(0.6));
    // hot, it gives its own light: deep red as it cools, orange, then yellow-white at the heart, mottled by the puff's lumps
    const hot = clamp(vLit.w, 0, 1.5);
    const flame = mix(mix(vec3(0.45, 0.04, 0.0), vec3(1.0, 0.36, 0.04), clamp(hot.mul(1.5), 0, 1)), vec3(1.0, 0.72, 0.3), clamp(hot.sub(0.9).mul(2), 0, 1));
    const fire = flame.mul(hot.mul(3.2).add(0.25)).mul(mix(0.2, 1.0, puff.r.mul(puff.r)));
    material.colorNode = mix(vCol.rgb.mul(sun.add(skyLight)), fire, clamp(hot.mul(3), 0, 1));
    // soft where it meets the ground and the pieces
    const sceneZ = perspectiveDepthToViewZ(viewportDepthTexture(screenUV).r, cameraNear, cameraFar);
    const soft = clamp(positionView.z.sub(sceneZ).div(vSize.mul(0.45)), 0, 1);
    // thin close to the camera: a camera inside a cloud sees a few metres through it, not a flat sheet
    const near = clamp(positionView.z.negate().sub(NEAR_FADE[0]).div(NEAR_FADE[1] - NEAR_FADE[0]), 0, 1);
    material.opacityNode = puff.a.mul(vCol.a).mul(soft).mul(near.mul(near));
    const quad = new THREE.PlaneGeometry(2, 2);
    const geometry = new THREE.InstancedBufferGeometry();
    geometry.index = quad.index;
    geometry.setAttribute('position', quad.getAttribute('position'));
    geometry.setAttribute('uv', quad.getAttribute('uv'));
    geometry.setAttribute('aPos', this.aPos);
    geometry.setAttribute('aCol', this.aCol);
    geometry.setAttribute('aLit', this.aLit);
    geometry.instanceCount = MAX_DUST;
    this.mesh = new THREE.Mesh(geometry, material);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 10;
    scene.add(this.mesh);
  }

  puff(at: ArrayLike<number>, vel: ArrayLike<number>, o: PuffOptions): void {
    if (!this.enabled) return;
    const i = this.next;
    this.next = (this.next + 1) % MAX_DUST;
    if (!this.alive[i]) this.live++;
    this.alive[i] = 1;
    this.pos.set([at[0], at[1], at[2]], 3 * i);
    this.vel.set([vel[0], vel[1], vel[2]], 3 * i);
    this.par.set([o.size, o.growth, 0, o.life, o.alpha, o.drag ?? 1.4, o.lift ?? 0.12, Math.random()], 8 * i);
    const shade = 0.86 + 0.28 * Math.random();
    const tint = o.tint ?? DUST.concrete;
    this.tint.set([tint[0] * shade, tint[1] * shade, tint[2] * shade], 3 * i);
    this.heat.set([o.heat ?? 0, o.cool ?? 1], 2 * i);
  }

  clear(): void {
    this.alive.fill(0);
    this.live = 0;
    (this.aCol.array as Float32Array).fill(0);
    this.aCol.needsUpdate = true;
  }

  update(dt: number, camera: THREE.Camera | null): void {
    // (drawn even when empty, so its pipeline is built at load and not at the first puff)
    this.mesh.visible = this.enabled;
    if (!this.enabled || this.live === 0 || dt <= 0) return;
    const { pos, vel, par, density } = this;
    density.fill(0);
    const [gx, gy, gz] = GRID;
    const cellOf = (x: number, y: number, z: number) => {
      const i = Math.floor((x - ORIGIN[0]) / CELL), j = Math.floor((y - ORIGIN[1]) / CELL), k = Math.floor((z - ORIGIN[2]) / CELL);
      return i < 0 || j < 0 || k < 0 || i >= gx || j >= gy || k >= gz ? -1 : (k * gy + j) * gx + i;
    };
    const P = this.aPos.array as Float32Array, C = this.aCol.array as Float32Array, L = this.aLit.array as Float32Array;
    for (let i = 0; i < MAX_DUST; i++) {
      if (!this.alive[i]) continue;
      const o = 8 * i;
      const age = (par[o + 2] += dt);
      const life = par[o + 3];
      if (age >= life) {
        this.alive[i] = 0;
        this.live--;
        C[4 * i + 3] = 0;
        continue;
      }
      const seed = par[o + 7];
      const drag = par[o + 5];
      const x = pos[3 * i], y = pos[3 * i + 1], z = pos[3 * i + 2];
      // slow rolling: a swirl that varies over tens of metres, and a light breeze to the east
      const sw = 0.9;
      const wx = 0.7 + sw * Math.sin(y * 0.045 + z * 0.06 + seed * 6.3 + age * 0.21);
      const wy = 0.15 + sw * Math.sin(x * 0.05 - z * 0.04 + seed * 4.1 + age * 0.17);
      const wz = 0.2 + 0.75 * Math.sin(x * 0.06 + y * 0.05 + seed * 5.2 + age * 0.26);
      const f = 1 - Math.exp(-drag * dt);
      vel[3 * i] += (wx - vel[3 * i]) * f;
      vel[3 * i + 1] += (wy - vel[3 * i + 1]) * f;
      vel[3 * i + 2] += (wz - vel[3 * i + 2]) * f + par[o + 6] * dt;
      // it billows out fast, then hangs: growth dies away, so a puff ends a few times its first size
      const size = (par[o] += (par[o + 1] * dt) / (1 + (age / 1.6) ** 2));
      pos[3 * i] = x + vel[3 * i] * dt;
      pos[3 * i + 1] = y + vel[3 * i + 1] * dt;
      let nz = z + vel[3 * i + 2] * dt;
      // it rolls along the ground, it does not sink into it
      const floor = size * 0.42;
      if (nz < floor) {
        nz += (floor - nz) * Math.min(1, 4 * dt);
        if (vel[3 * i + 2] < 0) vel[3 * i + 2] *= 0.5;
      }
      pos[3 * i + 2] = nz;
      // thins as it spreads and as it ages
      const fade = Math.min(1, age / 0.25) * Math.min(1, ((life - age) / life) * 2.2) ** 1.3;
      const alpha = par[o + 4] * fade;
      P[4 * i] = pos[3 * i]; P[4 * i + 1] = pos[3 * i + 1]; P[4 * i + 2] = nz; P[4 * i + 3] = size;
      C[4 * i] = this.tint[3 * i]; C[4 * i + 1] = this.tint[3 * i + 1]; C[4 * i + 2] = this.tint[3 * i + 2]; C[4 * i + 3] = alpha;
      L[4 * i + 1] = seed * 6.283 + age * (seed - 0.5) * 0.25;
      L[4 * i + 2] = seed;
      L[4 * i + 3] = this.heat[2 * i] > 0 ? this.heat[2 * i] * Math.max(0, 1 - age / this.heat[2 * i + 1]) ** 1.5 : 0;
      // its optical depth, in its own cell (the grid is as coarse as a puff)
      const cell = cellOf(pos[3 * i], pos[3 * i + 1], nz);
      if (cell >= 0) density[cell] += alpha * Math.min(4, (size * size) / (CELL * CELL));
    }
    // each puff looks towards the sun through the grid
    const stride = CELL * 1.1;
    for (let i = 0; i < MAX_DUST; i++) {
      if (!this.alive[i]) continue;
      let depth = 0;
      for (let k = 1; k <= 7; k++) {
        const cell = cellOf(pos[3 * i] + SUN.x * stride * k, pos[3 * i + 1] + SUN.y * stride * k, pos[3 * i + 2] + SUN.z * stride * k);
        if (cell >= 0) depth += density[cell];
      }
      // (never black: a dust cloud is bright all through from light scattered inside it)
      L[4 * i] = 0.3 + 0.7 * Math.exp(-0.2 * depth);
    }
    this.aPos.needsUpdate = this.aCol.needsUpdate = this.aLit.needsUpdate = true;
    if (camera) this.sunView.value.copy(SUN).transformDirection(camera.matrixWorldInverse);
  }
}

// ------------------------------------------------------------------------------------------

export class Effects {
  readonly dust: Dust;
  readonly shards: Bits;
  readonly chunks: Bits;
  readonly embers: Embers;

  constructor(scene: THREE.Scene, time: N, panes: number, chunkTable: Float32Array) {
    this.embers = new Embers(scene, time, 4000);
    this.dust = new Dust(scene);
    this.shards = new Bits(scene, time, Math.min(30000, Math.max(4000, panes * 8)), null);
    this.chunks = new Bits(scene, time, 16000, chunkTable);
  }

  get dustOn(): boolean {
    return this.dust.enabled;
  }
  set dustOn(on: boolean) {
    this.dust.enabled = on;
    if (!on) this.dust.clear();
  }

  clear(): void {
    this.dust.clear();
    this.shards.clear();
    this.chunks.clear();
    this.embers.clear();
  }

  update(dt: number, camera: THREE.Camera | null): void {
    this.dust.update(dt, camera);
    this.shards.flush();
    this.chunks.flush();
    this.embers.flush();
  }

  /** Sparks struck off `at`, thrown mostly along `dir` (unit) at up to `speed` m/s. */
  sparks(at: ArrayLike<number>, dir: ArrayLike<number>, n: number, speed: number, now: number, tone: readonly number[] = SPARK.hot): void {
    for (let k = 0; k < n; k++) {
      const sp = speed * rand(0.25, 1);
      const v = [dir[0] * sp + rand(-0.45, 0.45) * speed, dir[1] * sp + rand(-0.45, 0.45) * speed, dir[2] * sp + rand(-0.3, 0.6) * speed];
      this.embers.add([at[0], at[1], Math.max(0.05, at[2])], v, rand(0.035, 0.07), rand(0.35, 1.1), now, tone);
    }
  }

  /**
   * A cutting beam strikes `at`, coming along `dir` (unit): a white point where it strikes, sparks
   * thrown back off it, a wisp of smoke, and a scar left glowing for a few seconds.
   */
  burn(at: ArrayLike<number>, dir: ArrayLike<number>, now: number): void {
    // (a hand's breadth off the face it struck, so the face does not hide them)
    const off = [at[0] - dir[0] * 0.12, at[1] - dir[1] * 0.12, at[2] - dir[2] * 0.12];
    for (let k = 0; k < 6; k++) {
      const sp = rand(3, 12);
      this.embers.add(off, [-dir[0] * sp + rand(-5, 5), -dir[1] * sp + rand(-5, 5), -dir[2] * sp + rand(-2, 6)], rand(0.1, 0.2), rand(0.4, 1.1), now, Math.random() < 0.5 ? SPARK.beam : SPARK.hot, 1, 0.035);
    }
    this.embers.add(off, [0, 0, 0], rand(0.5, 0.7), rand(3, 4.5), now, SPARK.scar, 0, 0);
    if (Math.random() < 0.35) this.dust.puff(at, [-dir[0] * 1.5, -dir[1] * 1.5, 1.2], { size: rand(0.3, 0.5), growth: rand(0.8, 1.4), life: rand(1.2, 2.2), alpha: rand(0.18, 0.28), drag: 1.5, lift: 0.6, tint: DUST.smoke });
  }

  /**
   * Something full of fuel goes up at `at`: a flash, a ball of fire that rolls up and out and
   * cools to black smoke, sparks thrown high, and a column of smoke after. `size` 1 is a car.
   */
  fireball(at: ArrayLike<number>, now: number, size = 1): void {
    const z = Math.max(0.8, at[2]);
    // the flash: one great puff at white heat, gone in a blink
    this.dust.puff([at[0], at[1], z + 0.4], [0, 0, 2], { size: 1.6 * size, growth: 9 * size, life: 0.22, alpha: 0.7, drag: 3, lift: 0, tint: DUST.smoke, heat: 1.4, cool: 0.5 });
    // the ball: fire all ways and up, each puff cooling to smoke
    for (let k = 0; k < 14; k++) {
      const a = Math.random() * 6.283;
      const out = rand(2, 8) * size;
      this.dust.puff([at[0] + Math.cos(a) * rand(0, 1.2), at[1] + Math.sin(a) * rand(0, 1.2), z + rand(-0.3, 1)], [Math.cos(a) * out, Math.sin(a) * out, rand(2, 10) * size], {
        size: rand(0.8, 1.4) * size, growth: rand(2.6, 4.6) * size, life: rand(1.5, 2.6), alpha: rand(0.75, 0.92), drag: 2.4, lift: rand(1, 2.4), tint: DUST.smoke, heat: rand(1, 1.4), cool: rand(0.6, 1.1),
      });
    }
    // the column after: black smoke that climbs and thins
    for (let k = 0; k < 5; k++) {
      this.dust.puff([at[0] + rand(-1, 1), at[1] + rand(-1, 1), z + rand(0, 1.5)], [rand(-1.5, 1.5), rand(-1.5, 1.5), rand(3, 8)], {
        size: rand(1, 1.6) * size, growth: rand(1.4, 2.4), life: rand(4, 7), alpha: rand(0.32, 0.48), drag: 1, lift: rand(0.6, 1.3), tint: DUST.smoke, heat: 0.5, cool: rand(0.3, 0.6),
      });
    }
    for (let k = 0; k < 70; k++) {
      const a = Math.random() * 6.283;
      const sp = rand(6, 30) * size;
      const up = rand(0.1, 1);
      const c = Math.sqrt(1 - up * up);
      this.embers.add([at[0] + rand(-0.8, 0.8), at[1] + rand(-0.8, 0.8), z + rand(0, 0.8)], [Math.cos(a) * c * sp, Math.sin(a) * c * sp, up * sp], rand(0.05, 0.11), rand(0.5, 1.6), now, SPARK.hot);
    }
    // what it was made of, in black bits
    this.chips([at[0], at[1], z], [0, 0, 7], 14, 15 * size, now, 0.42, [0.05, 0.05, 0.05]);
  }

  /** A wreck burning at `at`: a lick of flame and a puff of black smoke. Call it while it burns. */
  flame(at: ArrayLike<number>, strength: number): void {
    this.dust.puff([at[0] + rand(-0.6, 0.6), at[1] + rand(-0.6, 0.6), at[2] + rand(0.2, 0.7)], [rand(-0.5, 0.5), rand(-0.5, 0.5), rand(1.5, 3.5)], {
      size: rand(0.3, 0.55) * (0.6 + 0.4 * strength), growth: rand(0.6, 1.2), life: rand(0.5, 0.9), alpha: rand(0.5, 0.75), drag: 1.2, lift: 2.2, tint: DUST.smoke, heat: rand(0.7, 1.1), cool: rand(0.45, 0.8),
    });
    if (Math.random() < 0.35) this.dust.puff([at[0], at[1], at[2] + 1.2], [rand(-0.6, 0.6), rand(-0.6, 0.6), rand(2, 4)], { size: rand(0.5, 0.9), growth: rand(0.9, 1.7), life: rand(2.5, 4.5), alpha: rand(0.2, 0.34) * strength, drag: 0.8, lift: 0.7, tint: DUST.smoke });
  }

  /** A jet blowing on the ground at `at`, `strength` 0 to 1: dust lifted there and rolled outward. */
  wash(at: ArrayLike<number>, strength: number): void {
    const a = Math.random() * 6.283;
    const sp = rand(3, 8) * (0.4 + 0.6 * strength);
    this.dust.puff([at[0] + Math.cos(a) * rand(0.2, 0.8), at[1] + Math.sin(a) * rand(0.2, 0.8), 0.4], [Math.cos(a) * sp, Math.sin(a) * sp, rand(0.3, 1.2)], {
      size: rand(0.5, 0.9), growth: rand(1.2, 2.4), life: rand(1.6, 3), alpha: rand(0.12, 0.24) * (0.4 + 0.6 * strength), drag: 1.8, lift: 0.1, tint: DUST.sand,
    });
  }

  /** A pane breaks at `centre`: shards from across it, thrown along `push` (m/s) and carried with whatever it hung on (`vel`). */
  shatter(pane: Pane, centre: ArrayLike<number>, vel: ArrayLike<number>, push: ArrayLike<number>, now: number): void {
    const alongX = pane.size[0] > pane.size[1];
    const wide = alongX ? pane.size[0] : pane.size[1];
    const high = pane.size[2];
    const cols = Math.max(2, Math.min(5, Math.round(wide / 0.75)));
    const rows = 2;
    for (let a = 0; a < cols; a++) {
      for (let b = 0; b < rows; b++) {
        const u = ((a + Math.random()) / cols - 0.5) * wide;
        const w = ((b + Math.random()) / rows - 0.5) * high;
        const at = [centre[0] + (alongX ? u : 0) + pane.out[0] * 0.1, centre[1] + (alongX ? 0 : u) + pane.out[1] * 0.1, Math.max(0.1, centre[2] + w)];
        const k = rand(0.3, 1.3);
        const v = [vel[0] + push[0] * k + rand(-1.2, 1.2), vel[1] + push[1] * k + rand(-1.2, 1.2), vel[2] + push[2] * k + rand(-1, 1.5)];
        const s = rand(0.14, 0.52);
        this.shards.add(at, v, alongX ? [s, 0.02, s * rand(0.5, 1.2)] : [0.02, s, s * rand(0.5, 1.2)], rand(3, 11), now);
      }
    }
  }

  /** Small fragments thrown from `at`, all ways. */
  chips(at: ArrayLike<number>, vel: ArrayLike<number>, n: number, speed: number, now: number, big = 0.4, tone?: ArrayLike<number>): void {
    for (let k = 0; k < n; k++) {
      const a = Math.random() * 6.283;
      const sp = speed * rand(0.25, 1);
      const s = rand(0.1, big);
      this.chunks.add(
        [at[0] + rand(-0.4, 0.4), at[1] + rand(-0.4, 0.4), Math.max(0.1, at[2] + rand(-0.6, 0.6))],
        [vel[0] + Math.cos(a) * sp, vel[1] + Math.sin(a) * sp, vel[2] + rand(-0.3, 0.8) * speed * 0.5],
        [s, s * rand(0.5, 1), s * rand(0.35, 0.8)], rand(2, 9), now, tone,
      );
    }
  }

  /** A piece of `size` at `at` turned to fragments: a few chunks of it, flying on as it was (`vel`), and dust. */
  fragments(at: ArrayLike<number>, vel: ArrayLike<number>, size: ArrayLike<number>, tone: ArrayLike<number>, now: number, dust: readonly number[] = DUST.concrete): void {
    const volume = size[0] * size[1] * size[2];
    const n = Math.max(2, Math.min(6, Math.round(volume / 0.35)));
    const small = Math.min(size[0], size[1], size[2]);
    for (let k = 0; k < n; k++) {
      const s = [rand(0.18, 0.42) * Math.max(size[0], 0.4), rand(0.18, 0.42) * Math.max(size[1], 0.4), Math.max(0.1, rand(0.5, 1) * small)];
      this.chunks.add(
        [at[0] + rand(-0.4, 0.4) * size[0], at[1] + rand(-0.4, 0.4) * size[1], Math.max(0.1, at[2] + rand(-0.4, 0.4) * size[2])],
        [vel[0] + rand(-2, 2), vel[1] + rand(-2, 2), vel[2] + rand(-1, 2)], s, rand(1, 6), now, tone,
      );
    }
    this.dust.puff(at, [vel[0] * 0.5, vel[1] * 0.5, vel[2] * 0.4], { size: rand(0.9, 1.6), growth: rand(1.6, 3), life: rand(5, 9), alpha: rand(0.24, 0.36), tint: dust });
  }

  /** A blast of `radius` at `at`: a hard burst of pale dust all ways, and grit off the ground if it is low. */
  blast(at: ArrayLike<number>, radius: number, tint: readonly number[] = DUST.concrete): void {
    const n = Math.round(10 + radius * 2.5);
    for (let k = 0; k < n; k++) {
      const a = Math.random() * 6.283;
      const up = rand(-0.5, 0.8);
      const sp = rand(0.6, 1.8) * radius;
      const c = Math.sqrt(1 - Math.min(0.99, up * up));
      this.dust.puff([at[0] + rand(-1, 1), at[1] + rand(-1, 1), Math.max(0.6, at[2] + rand(-1, 1))], [Math.cos(a) * c * sp, Math.sin(a) * c * sp, up * sp * 0.6], {
        size: rand(0.9, 1.7) * (0.6 + radius / 10), growth: rand(2.5, 4.5), life: rand(5, 9), alpha: rand(0.34, 0.5), drag: 2.2, lift: 0.22, tint,
      });
    }
    if (at[2] < radius) {
      for (let k = 0; k < 6; k++) {
        const a = Math.random() * 6.283;
        this.dust.puff([at[0], at[1], 0.6], [Math.cos(a) * rand(4, 9), Math.sin(a) * rand(4, 9), 0.3], { size: 1.4, growth: rand(3, 5), life: rand(9, 14), alpha: 0.32, drag: 1.7, lift: 0.05, tint: DUST.sand });
      }
    }
  }

  /** A storey being crushed, or a support going: dust driven out sideways along `out` (unit, in the ground plane), going down with the floors (`vz`). */
  squib(at: ArrayLike<number>, out: ArrayLike<number>, vz: number, tint: readonly number[] = DUST.concrete): void {
    for (let k = 0; k < 2; k++) {
      const speed = rand(5, 14);
      const a = rand(-0.6, 0.6);
      const dx = out[0] * Math.cos(a) - out[1] * Math.sin(a);
      const dy = out[0] * Math.sin(a) + out[1] * Math.cos(a);
      this.dust.puff([at[0] + dx * 1.5, at[1] + dy * 1.5, Math.max(0.8, at[2] + rand(-1, 1))], [dx * speed, dy * speed, vz * 0.55 + rand(-0.5, 1)], {
        size: rand(1.2, 2.2), growth: rand(2.2, 4.2), life: rand(6, 10), alpha: rand(0.36, 0.52), drag: 1.5, lift: rand(0.02, 0.2), tint,
      });
    }
  }

  /** Something heavy stopping on the ground at `at`: a rolling skirt of dust, concrete and desert, spreading away from `from`. */
  surge(at: ArrayLike<number>, strength: number, from: ArrayLike<number> = at): void {
    for (let k = 0; k < 2; k++) {
      const away = Math.atan2(at[1] - from[1], at[0] - from[0]);
      const a = (at === from ? Math.random() * 6.283 : away) + rand(-1.2, 1.2);
      const sp = rand(3, 11) * strength;
      const sand = Math.random() < 0.4;
      this.dust.puff([at[0] + rand(-2, 2), at[1] + rand(-2, 2), Math.max(0.8, at[2] + rand(-0.4, 1.4))], [Math.cos(a) * sp, Math.sin(a) * sp, rand(0.2, 2.2)], {
        size: rand(1.8, 3.4) * (0.45 + 0.55 * Math.min(1, strength)), growth: rand(2.4, 5) * Math.min(1, strength), life: rand(7, 12), alpha: rand(0.34, 0.5), drag: 0.75, lift: rand(0.05, 0.55),
        tint: sand ? DUST.sand : DUST.concrete,
      });
    }
  }

  /** Something small breaking off: a wisp that goes on with the piece. */
  wisp(at: ArrayLike<number>, vel: ArrayLike<number>, tint: readonly number[] = DUST.concrete): void {
    this.dust.puff(at, [vel[0] * 0.6 + rand(-2, 2), vel[1] * 0.6 + rand(-2, 2), vel[2] * 0.6 + rand(-1, 1)], { size: rand(0.7, 1.2), growth: rand(1.5, 2.8), life: rand(3, 6), alpha: rand(0.16, 0.26), drag: 1.1, lift: 0.05, tint });
  }

  /**
   * A shock through the ground at `at`: a low wall of the desert floor that races out from the
   * middle and dies at about `radius`, and a thin haze behind it that is gone in a second or two.
   * The middle is left clear: what made the shock is standing there, and so is the mark it leaves.
   */
  ring(at: ArrayLike<number>, radius: number): void {
    const n = Math.round(24 + radius * 2);
    for (let k = 0; k < n; k++) {
      const a = (k / n) * 6.283 + rand(-0.1, 0.1);
      const r = rand(0.12, 0.3) * radius;
      const sp = rand(1.6, 2.4) * radius;
      this.dust.puff([at[0] + Math.cos(a) * r, at[1] + Math.sin(a) * r, 0.6], [Math.cos(a) * sp, Math.sin(a) * sp, rand(0.3, 1.5)], {
        size: rand(0.8, 1.3), growth: rand(1.4, 2.4), life: rand(3, 5.5), alpha: rand(0.3, 0.42), drag: 2.2, lift: 0.05, tint: Math.random() < 0.7 ? DUST.sand : DUST.concrete,
      });
    }
    for (let k = 0; k < 8; k++) {
      const a = Math.random() * 6.283;
      const r = rand(0.1, 0.45) * radius;
      this.dust.puff([at[0] + Math.cos(a) * r, at[1] + Math.sin(a) * r, 0.5], [Math.cos(a) * rand(1, 4), Math.sin(a) * rand(1, 4), rand(0.5, 2)], { size: rand(0.8, 1.2), growth: rand(1, 1.8), life: rand(1.4, 2.4), alpha: rand(0.1, 0.16), drag: 1.5, lift: 0.3, tint: DUST.sand });
    }
  }
}
