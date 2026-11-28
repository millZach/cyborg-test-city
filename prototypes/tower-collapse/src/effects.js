// What a collapse throws off besides its pieces: dust that hangs and takes the sun, glass
// shards, and small chips of concrete. None of it collides: the shards and chips fly a
// ballistic arc worked out in the vertex shader (nothing per frame on the CPU), and the dust is
// a few thousand soft puffs moved on the CPU and shaded against a coarse grid of their own
// density, so a cloud is lit on its sunny side and dark in its core.
//
// (The self-shadowing grid is the idea Voxel City's particles use, MIT, sbobyn; this is a small
// CPU version written for this prototype, not its code.)

import {
  abs, attribute, cameraFar, cameraNear, cameraViewMatrix, clamp, cos, cross, dot, float, max, min, mix, normalGeometry, perspectiveDepthToViewZ, positionGeometry, positionView, pow, screenUV, select,
  sin, smoothstep, sqrt, texture, transformNormalToView, uniform, uv, varying, vec2, vec3, vec4, viewportDepthTexture,
} from 'three/tsl';
import * as THREE from 'three/webgpu';
import { SUN } from './scene.js';

const G = 9.81;
const rand = (a, b) => a + Math.random() * (b - a);

// ------------------------------------------------------------------------------------------
// Ballistic bits: shards of glass and chips of concrete
// ------------------------------------------------------------------------------------------

class Bits {
  /** `glass`: thin glinting shards; else lit chips of concrete. */
  constructor(scene, time, capacity, glass) {
    this.capacity = capacity;
    this.next = 0;
    this.live = 0;
    this.p0 = new THREE.InstancedBufferAttribute(new Float32Array(capacity * 4), 4); // xyz, born (0: unused)
    this.v0 = new THREE.InstancedBufferAttribute(new Float32Array(capacity * 4), 4); // xyz, seed
    this.sz = new THREE.InstancedBufferAttribute(new Float32Array(capacity * 4), 4); // size xyz, spin
    for (const a of [this.p0, this.v0, this.sz]) a.setUsage(THREE.DynamicDrawUsage);
    const p0 = attribute('aP0', 'vec4');
    const v0 = attribute('aV0', 'vec4');
    const sz = attribute('aSz', 'vec4');
    const age = time.sub(p0.w);
    // lands when its arc reaches the ground, and lies there
    const drop = max(p0.z.sub(0.04), 0);
    const land = v0.z.add(sqrt(v0.z.mul(v0.z).add(drop.mul(2 * G)))).div(G);
    const t = clamp(age, 0, land);
    const lying = age.greaterThan(land);
    // (air drag: sideways speed dies off, so a burst hangs out from the facade rather than flying on)
    const k = float(glass ? 0.3 : 0.3);
    const reach = float(1).sub(k.mul(t).negate().exp()).div(k);
    const centre = vec3(p0.x.add(v0.x.mul(reach)), p0.y.add(v0.y.mul(reach)), p0.z.add(v0.z.mul(t)).sub(t.mul(t).mul(G / 2)));
    const seed = v0.w;
    const axis = vec3(sin(seed.mul(12.9)), cos(seed.mul(7.3)), sin(seed.mul(3.7).add(1))).normalize();
    const angle = select(lying, seed.mul(40), t.mul(sz.w).add(seed.mul(6.28)));
    const flat = select(lying, vec3(0, 0, 1), axis).normalize();
    const turn = (v) => {
      // Rodrigues: v about `flat` by `angle`
      const c = cos(angle);
      const s = sin(angle);
      return v.mul(c).add(cross(flat, v).mul(s)).add(flat.mul(dot(flat, v)).mul(float(1).sub(c)));
    };
    const gone = p0.w.lessThanEqual(0).or(age.lessThan(0)).or(age.greaterThan(glass ? land.add(7) : 1e6));
    const local = positionGeometry.mul(sz.xyz);
    const material = new THREE.MeshStandardNodeMaterial();
    material.positionNode = select(gone, vec3(0, 0, -60), turn(local).add(centre));
    const n = varying(turn(normalGeometry));
    material.normalNode = transformNormalToView(n.normalize());
    if (glass) {
      // glints as it turns
      const glint = pow(abs(sin(angle.mul(0.5).add(seed.mul(20)))), 48);
      const vGlint = varying(select(lying, float(0.03), glint));
      material.colorNode = vec3(0.07, 0.1, 0.11);
      material.emissiveNode = mix(vec3(0.3, 0.42, 0.5).mul(0.16), vec3(1.0, 0.9, 0.75).mul(4), vGlint);
      material.roughnessNode = float(0.1);
    } else {
      const shade = varying(sin(seed.mul(91.7)).mul(0.5).add(0.5));
      material.colorNode = mix(vec3(0.34, 0.33, 0.31), vec3(0.56, 0.54, 0.5), shade);
      material.roughnessNode = float(0.95);
    }
    const box = new THREE.BoxGeometry(1, 1, 1);
    const geometry = new THREE.InstancedBufferGeometry();
    geometry.index = box.index;
    geometry.setAttribute('position', box.getAttribute('position'));
    geometry.setAttribute('normal', box.getAttribute('normal'));
    geometry.setAttribute('aP0', this.p0);
    geometry.setAttribute('aV0', this.v0);
    geometry.setAttribute('aSz', this.sz);
    geometry.instanceCount = capacity;
    this.mesh = new THREE.Mesh(geometry, material);
    this.mesh.frustumCulled = false;
    this.mesh.castShadow = !glass;
    scene.add(this.mesh);
  }

  add(at, vel, size, spin, born) {
    const i = this.next;
    this.next = (this.next + 1) % this.capacity;
    this.live = Math.min(this.capacity, this.live + 1);
    this.p0.array.set([at[0], at[1], at[2], Math.max(born, 1e-3)], 4 * i);
    this.v0.array.set([vel[0], vel[1], vel[2], Math.random()], 4 * i);
    this.sz.array.set([size[0], size[1], size[2], spin], 4 * i);
    this.dirty = true;
  }

  flush() {
    if (!this.dirty) return;
    this.dirty = false;
    for (const a of [this.p0, this.v0, this.sz]) a.needsUpdate = true;
  }

  clear() {
    this.p0.array.fill(0);
    this.next = 0;
    this.live = 0;
    this.dirty = true;
  }
}

// ------------------------------------------------------------------------------------------
// Dust
// ------------------------------------------------------------------------------------------

const MAX_DUST = 5200;
/** The grid dust shades itself against: cells of CELL metres over the range floor. */
const GRID = [56, 52, 26];
const CELL = 4;
const ORIGIN = [-92, -104, 0];
/** Dust colours (linear): pulverised concrete, and the desert floor it kicks up. */
const CONCRETE = [0.56, 0.53, 0.48];
const SAND = [0.58, 0.46, 0.32];

/** A soft, lumpy puff (alpha in every channel), built once. */
function puffTexture(size = 128) {
  const hash = (x, y, s) => {
    let h = Math.imul(x, 374761393) ^ Math.imul(y, 668265263) ^ Math.imul(s, 2246822519);
    h = Math.imul(h ^ (h >>> 13), 1274126177);
    return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
  };
  const noise = (x, y, s) => {
    const x0 = Math.floor(x), y0 = Math.floor(y);
    const fx = x - x0, fy = y - y0;
    const sx = fx * fx * (3 - 2 * fx), sy = fy * fy * (3 - 2 * fy);
    const a = hash(x0, y0, s), b = hash(x0 + 1, y0, s), c = hash(x0, y0 + 1, s), d = hash(x0 + 1, y0 + 1, s);
    return a + (b - a) * sx + (c - a) * sy + (a - b - c + d) * sx * sy;
  };
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const u = (x + 0.5) / size * 2 - 1, v = (y + 0.5) / size * 2 - 1;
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

class Dust {
  constructor(scene) {
    this.n = 0;
    this.next = 0;
    // per puff, on the CPU
    this.pos = new Float32Array(MAX_DUST * 3);
    this.vel = new Float32Array(MAX_DUST * 3);
    this.par = new Float32Array(MAX_DUST * 8); // size, growth, age, life, alpha, drag, lift, seed
    this.tint = new Float32Array(MAX_DUST * 3);
    this.alive = new Uint8Array(MAX_DUST);
    this.live = 0;
    this.density = new Float32Array(GRID[0] * GRID[1] * GRID[2]);
    this.enabled = true;

    this.aPos = new THREE.InstancedBufferAttribute(new Float32Array(MAX_DUST * 4), 4); // xyz, size
    this.aCol = new THREE.InstancedBufferAttribute(new Float32Array(MAX_DUST * 4), 4); // rgb, alpha
    this.aLit = new THREE.InstancedBufferAttribute(new Float32Array(MAX_DUST * 4), 4); // sunlight, turn, seed, 0
    for (const a of [this.aPos, this.aCol, this.aLit]) a.setUsage(THREE.DynamicDrawUsage);

    const aPos = attribute('aPos', 'vec4');
    const aCol = attribute('aCol', 'vec4');
    const aLit = attribute('aLit', 'vec4');
    this.sunView = uniform(new THREE.Vector3(0, 0, 1));
    // a camera-facing card, turned about the view axis
    const right = vec3(cameraViewMatrix.element(0).x, cameraViewMatrix.element(1).x, cameraViewMatrix.element(2).x);
    const up = vec3(cameraViewMatrix.element(0).y, cameraViewMatrix.element(1).y, cameraViewMatrix.element(2).y);
    const c = cos(aLit.y);
    const s = sin(aLit.y);
    const q = positionGeometry.xy;
    const corner = vec2(q.x.mul(c).sub(q.y.mul(s)), q.x.mul(s).add(q.y.mul(c))).mul(aPos.w);
    const material = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false });
    material.positionNode = select(aCol.w.lessThanEqual(0.001), vec3(0, 0, -80), aPos.xyz.add(right.mul(corner.x)).add(up.mul(corner.y)));
    const vCol = varying(aCol);
    const vLit = varying(aLit);
    const vTurn = varying(vec2(c, s));
    const vSize = varying(aPos.w);
    const puff = texture(puffTexture(), uv());
    // lit as a ball: its sunward side bright, the far side in its own shade
    const d = uv().sub(0.5).mul(2);
    const ball = vec3(d.x.mul(vTurn.x).sub(d.y.mul(vTurn.y)), d.x.mul(vTurn.y).add(d.y.mul(vTurn.x)), sqrt(max(float(1).sub(dot(d, d)), 0.0)));
    const facing = dot(ball.normalize(), this.sunView).mul(0.5).add(0.5);
    const sun = vec3(1.0, 0.8, 0.58).mul(1.9).mul(vLit.x).mul(mix(0.22, 1.0, facing.mul(facing)));
    const skyLight = vec3(0.4, 0.46, 0.56).mul(mix(0.6, 1.0, ball.y.mul(0.5).add(0.5))).mul(vLit.x.mul(0.4).add(0.6));
    material.colorNode = vCol.rgb.mul(sun.add(skyLight));
    // soft where it meets the ground and the pieces
    const sceneZ = perspectiveDepthToViewZ(viewportDepthTexture(screenUV).r, cameraNear, cameraFar);
    const soft = clamp(positionView.z.sub(sceneZ).div(vSize.mul(0.45)), 0, 1);
    material.opacityNode = puff.a.mul(vCol.a).mul(soft);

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

  /**
   * A puff. `o`: size (m, radius), growth (m/s at first), life (s), alpha, drag (1/s), lift
   * (m/s² upward), tint.
   */
  puff(at, vel, o) {
    if (!this.enabled) return;
    const i = this.next;
    this.next = (this.next + 1) % MAX_DUST;
    if (!this.alive[i]) this.live++;
    this.alive[i] = 1;
    this.pos.set(at, 3 * i);
    this.vel.set(vel, 3 * i);
    this.par.set([o.size, o.growth, 0, o.life, o.alpha, o.drag ?? 1.4, o.lift ?? 0.12, Math.random()], 8 * i);
    const shade = 0.86 + 0.28 * Math.random();
    this.tint.set((o.tint ?? CONCRETE).map((c) => c * shade), 3 * i);
  }

  clear() {
    this.alive.fill(0);
    this.live = 0;
    this.aCol.array.fill(0);
    this.aCol.needsUpdate = true;
  }

  update(dt, camera) {
    // (drawn even when empty, so its pipeline is built at load and not at the first puff)
    this.mesh.visible = this.enabled;
    if (!this.enabled || this.live === 0) return;
    const { pos, vel, par, density } = this;
    density.fill(0);
    const [gx, gy, gz] = GRID;
    const cellOf = (x, y, z) => {
      const i = Math.floor((x - ORIGIN[0]) / CELL), j = Math.floor((y - ORIGIN[1]) / CELL), k = Math.floor((z - ORIGIN[2]) / CELL);
      return i < 0 || j < 0 || k < 0 || i >= gx || j >= gy || k >= gz ? -1 : (k * gy + j) * gx + i;
    };
    const P = this.aPos.array, C = this.aCol.array, L = this.aLit.array;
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
      // its optical depth, shared out over the cells it covers (its own cell: the grid is as coarse as a puff)
      const cell = cellOf(pos[3 * i], pos[3 * i + 1], nz);
      if (cell >= 0) density[cell] += alpha * Math.min(4, (size * size) / (CELL * CELL));
    }
    // each puff looks towards the sun through the grid
    const step = CELL * 1.1;
    for (let i = 0; i < MAX_DUST; i++) {
      if (!this.alive[i]) continue;
      let depth = 0;
      for (let k = 1; k <= 7; k++) {
        const cell = cellOf(pos[3 * i] + SUN.x * step * k, pos[3 * i + 1] + SUN.y * step * k, pos[3 * i + 2] + SUN.z * step * k);
        if (cell >= 0) depth += density[cell];
      }
      // (never black: a dust cloud is bright all through from light scattered inside it)
      L[4 * i] = 0.3 + 0.7 * Math.exp(-0.2 * depth);
    }
    this.aPos.needsUpdate = this.aCol.needsUpdate = this.aLit.needsUpdate = true;
    this.sunView.value.copy(SUN).transformDirection(camera.matrixWorldInverse);
  }
}

// ------------------------------------------------------------------------------------------

export class Effects {
  constructor(scene, time, tower) {
    this.time = time;
    this.dust = new Dust(scene);
    this.shards = new Bits(scene, time, Math.min(24000, tower.panes.length * 16), true);
    this.chips = new Bits(scene, time, 14000, false);
  }

  get dustOn() {
    return this.dust.enabled;
  }
  set dustOn(on) {
    this.dust.enabled = on;
    if (!on) this.dust.clear();
  }

  clear() {
    this.dust.clear();
    this.shards.clear();
    this.chips.clear();
  }

  update(dt, camera) {
    this.dust.update(dt, camera);
    this.shards.flush();
    this.chips.flush();
  }

  /** A pane breaks: shards from across it, thrown out from the face and carried with the wall they hung on. */
  shatter(pane, centre, rot, vel, push, now) {
    const along = pane.axis === 1 ? [0, 1, 0] : [1, 0, 0];
    const wide = pane.axis === 1 ? pane.size[1] : pane.size[0];
    const high = pane.size[2];
    const cols = Math.max(2, Math.round(wide / 0.75));
    const rows = 2;
    for (let a = 0; a < cols; a++) {
      for (let b = 0; b < rows; b++) {
        const u = ((a + Math.random()) / cols - 0.5) * wide;
        const w = ((b + Math.random()) / rows - 0.5) * high;
        const at = [centre[0] + along[0] * u + pane.out[0] * 0.1, centre[1] + along[1] * u + pane.out[1] * 0.1, Math.max(0.1, centre[2] + w)];
        const out = push * rand(0.3, 1.3);
        const v = [vel[0] + pane.out[0] * out + rand(-1.2, 1.2), vel[1] + pane.out[1] * out + rand(-1.2, 1.2), vel[2] + rand(-1, 1.5)];
        const s = rand(0.14, 0.52);
        this.shards.add(at, v, pane.axis === 1 ? [0.02, s, s * rand(0.5, 1.2)] : [s, 0.02, s * rand(0.5, 1.2)], rand(3, 11), now);
      }
    }
  }

  /** Chips of concrete thrown from `at`. */
  chipsFrom(at, vel, n, speed, now, big = 0.4) {
    for (let k = 0; k < n; k++) {
      const a = Math.random() * 6.283;
      const sp = speed * rand(0.25, 1);
      const s = rand(0.1, big);
      this.chips.add([at[0] + rand(-0.4, 0.4), at[1] + rand(-0.4, 0.4), Math.max(0.1, at[2] + rand(-0.6, 0.6))], [vel[0] + Math.cos(a) * sp, vel[1] + Math.sin(a) * sp, vel[2] + rand(-0.3, 0.8) * speed * 0.5], [s, s * rand(0.5, 1), s * rand(0.35, 0.8)], rand(2, 9), now);
    }
  }

  /** A charge going off at the foot of a column: a hard flat burst of pale dust, and grit off the ground. */
  blast(at) {
    for (let k = 0; k < 10; k++) {
      const a = Math.random() * 6.283;
      const sp = rand(5, 15);
      this.dust.puff([at[0], at[1], at[2] + rand(-0.8, 0.8)], [Math.cos(a) * sp, Math.sin(a) * sp, rand(-0.5, 2.5)], { size: rand(0.8, 1.5), growth: rand(2.5, 4.5), life: rand(7, 12), alpha: rand(0.36, 0.5), drag: 2.4, lift: 0.25 });
    }
    for (let k = 0; k < 4; k++) {
      const a = Math.random() * 6.283;
      this.dust.puff([at[0], at[1], 0.6], [Math.cos(a) * rand(4, 9), Math.sin(a) * rand(4, 9), 0.3], { size: 1.4, growth: rand(3, 5), life: rand(9, 14), alpha: 0.32, drag: 1.7, lift: 0.05, tint: SAND });
    }
  }

  /** A storey being crushed: dust driven out sideways between the floors, going down with them. */
  squib(at, vel) {
    const l = Math.hypot(at[0], at[1]) || 1;
    for (let k = 0; k < 2; k++) {
      const out = rand(5, 14);
      const a = rand(-0.6, 0.6);
      const dx = (at[0] / l) * Math.cos(a) - (at[1] / l) * Math.sin(a);
      const dy = (at[0] / l) * Math.sin(a) + (at[1] / l) * Math.cos(a);
      this.dust.puff([at[0] + dx * 1.5, at[1] + dy * 1.5, Math.max(0.8, at[2] + rand(-1, 1))], [dx * out, dy * out, vel[2] * 0.55 + rand(-0.5, 1)], { size: rand(1.2, 2.2), growth: rand(2.2, 4.2), life: rand(10, 18), alpha: rand(0.36, 0.52), drag: 1.5, lift: rand(0.02, 0.2) });
    }
  }

  /** Something heavy stopping on the ground: a rolling skirt of dust, concrete and desert. */
  surge(at, strength) {
    for (let k = 0; k < 2; k++) {
      const a = Math.atan2(at[1], at[0]) + rand(-1.2, 1.2);
      const sp = rand(3, 11) * strength;
      const sand = Math.random() < 0.4;
      this.dust.puff([at[0] + rand(-2, 2), at[1] + rand(-2, 2), rand(0.8, 2.6)], [Math.cos(a) * sp, Math.sin(a) * sp, rand(0.2, 2.2)], { size: rand(1.8, 3.4), growth: rand(2.4, 5), life: rand(16, 30), alpha: rand(0.34, 0.5), drag: 0.75, lift: rand(0.05, 0.55), tint: sand ? SAND : CONCRETE });
    }
  }

  /** A weld letting go: a wisp that goes on with the piece. */
  wisp(at, vel) {
    this.dust.puff(at, [vel[0] * 0.8 + rand(-2, 2), vel[1] * 0.8 + rand(-2, 2), vel[2] * 0.8 + rand(-1, 1)], { size: rand(0.7, 1.2), growth: rand(1.5, 2.8), life: rand(3, 6), alpha: rand(0.16, 0.26), drag: 1.1, lift: 0.05 });
  }
}
