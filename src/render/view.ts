// What is drawn besides the pieces: the renderer, a low late-afternoon sun, the sky, the desert
// floor with the district's streets painted on it, and mesas on the horizon. z is up.
// Ported from the tower prototype's scene.js; the street grid and the crater marks are new.

import {
  abs, cameraPosition, cross, dot, Fn, float, fract, length, max, min, mix, mx_fractal_noise_float, mx_noise_float, normalize, positionWorld, pow, smoothstep, step, uniform,
  uniformArray, vec2, vec3,
} from 'three/tsl';
import * as THREE from 'three/webgpu';
import type { District } from '../world/types.ts';

// TSL nodes are typed loosely here: the node types fight more than they help in long expressions.
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type N = any;

/** Where the sun is (unit, from the scene towards it): low in the west, a little north. */
export const SUN = new THREE.Vector3(-0.9, 0.26, 0.34).normalize();
const HORIZON = new THREE.Color(0.86, 0.68, 0.47);
export const MAX_CRATERS = 8;

/** v turned by the unit quaternion q. */
export const rotate = (q: N, v: N): N => {
  const t = cross(q.xyz, v).mul(2);
  return v.add(t.mul(q.w)).add(cross(q.xyz, t));
};

const sunDir = uniform(SUN.clone());

/** The sky in direction `dir` (linear HDR): a warm hazy horizon under a deep blue, the sun and its glow. */
export const skyColour: (dir: N) => N = Fn(([dir]: [N]) => {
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
}) as N;

export interface AdapterInfo {
  vendor: string;
  architecture: string;
  description: string;
  fallback: boolean;
  webglRenderer: string;
}

export class View {
  readonly canvas: HTMLCanvasElement;
  readonly renderer: THREE.WebGPURenderer;
  readonly scene = new THREE.Scene();
  /** World time in seconds, for shaders. */
  readonly time = uniform(0);
  device!: GPUDevice;
  adapter: AdapterInfo = { vendor: '', architecture: '', description: '', fallback: false, webglRenderer: '' };
  timestamps = false;
  private dome!: THREE.Mesh;
  private readonly craters = Array.from({ length: MAX_CRATERS }, () => new THREE.Vector4(0, 0, 0, -1));
  private readonly craterNode = uniformArray(this.craters, 'vec4');
  private nextCrater = 0;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGPURenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(1);
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 0.78;
    this.scene.fog = new THREE.FogExp2(HORIZON, 0.0005);

    const sun = new THREE.DirectionalLight(new THREE.Color(1.0, 0.78, 0.54), 3.4);
    sun.position.copy(SUN).multiplyScalar(700);
    sun.target.position.set(0, 0, 0);
    sun.castShadow = true;
    sun.shadow.mapSize.set(4096, 4096);
    Object.assign(sun.shadow.camera, { left: -190, right: 190, top: 200, bottom: -170, near: 100, far: 1500 });
    sun.shadow.bias = -0.0006;
    sun.shadow.normalBias = 0.05;
    const hemi = new THREE.HemisphereLight(new THREE.Color(0.5, 0.66, 0.95), new THREE.Color(0.5, 0.36, 0.24), 0.62);
    hemi.position.set(0, 0, 1);
    this.scene.add(sun, sun.target, hemi);
    this.addSky();
    this.addMesas();
  }

  async init(): Promise<GPUDevice> {
    const gpu = navigator.gpu;
    if (!gpu) throw new Error('WebGPU is not available in this browser');
    const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No WebGPU adapter');
    const i = adapter.info;
    this.adapter = {
      vendor: i?.vendor ?? '', architecture: i?.architecture ?? '', description: i?.description ?? '',
      fallback: Boolean((adapter as unknown as { isFallbackAdapter?: boolean }).isFallbackAdapter ?? (i as unknown as { isFallbackAdapter?: boolean })?.isFallbackAdapter),
      webglRenderer: webglRenderer(),
    };
    const want = 1 << 30;
    // (three.js passes these on when it asks for the device; the solver's hull kernels need a ninth storage buffer)
    (this.renderer.backend as N).parameters.requiredLimits = {
      maxStorageBufferBindingSize: Math.min(want, adapter.limits.maxStorageBufferBindingSize),
      maxBufferSize: Math.min(want, adapter.limits.maxBufferSize),
      maxStorageBuffersPerShaderStage: Math.min(10, adapter.limits.maxStorageBuffersPerShaderStage),
    };
    await this.renderer.init();
    this.device = (this.renderer.backend as N).device as GPUDevice;
    this.timestamps = this.device.features.has('timestamp-query');
    return this.device;
  }

  resize(w: number, h: number): void {
    this.renderer.setSize(w, h, false);
  }

  private addSky(): void {
    const m = new THREE.MeshBasicNodeMaterial({ side: THREE.BackSide, depthWrite: false, fog: false });
    m.colorNode = skyColour(normalize(positionWorld.sub(cameraPosition)));
    const dome = new THREE.Mesh(new THREE.SphereGeometry(9000, 48, 24), m);
    dome.frustumCulled = false;
    dome.renderOrder = -10;
    this.dome = dome;
    this.scene.add(dome);
  }

  /** The desert floor, with the district's streets, kerbs, markings and paved blocks, and the marks ground shocks leave. */
  addGround(district: District): void {
    const m = new THREE.MeshStandardNodeMaterial();
    const p: N = positionWorld.xy;
    const half = district.streets.xs[1];
    const kerb = district.streets.width / 2;
    const extent = district.extent;
    // sand: broad patches, wind ripples, grit
    const broad = mx_noise_float(vec3(p.mul(0.012), 0.3)).mul(0.5).add(0.5);
    const mid = mx_fractal_noise_float(vec3(p.mul(0.09), 4.0), 3, 2, 0.5, 1).mul(0.5).add(0.5);
    const grit = mx_noise_float(vec3(p.mul(2.3), 9.0)).mul(0.5).add(0.5);
    const sand = mix(vec3(0.5, 0.31, 0.18), vec3(0.72, 0.5, 0.3), broad.mul(0.6).add(mid.mul(0.4))).mul(grit.mul(0.16).add(0.92));
    // scrub: dark specks, none inside the district
    const cell = fract(p.mul(0.23)).sub(0.5);
    const id = mx_noise_float(vec3(p.mul(0.23).floor(), 2.0));
    const outside = max(abs(p.x), abs(p.y)).sub(extent);
    const scrub = smoothstep(0.16, 0.05, length(cell).add(id.mul(0.1))).mul(step(0.42, id)).mul(smoothstep(8, 60, outside));
    // the paved blocks: concrete with pour joints, its edge ragged where it meets the sand
    const pad = smoothstep(0.5, -0.5, outside.add(mx_noise_float(vec3(p.mul(0.6), 1.0)).mul(0.7)));
    const joint = min(abs(fract(p.x.div(6)).sub(0.5)), abs(fract(p.y.div(6)).sub(0.5))).mul(6);
    const padCol = vec3(0.56, 0.54, 0.5).mul(grit.mul(0.1).add(0.93)).mul(mix(0.74, 1.0, smoothstep(0.02, 0.07, joint))).mul(mid.mul(0.2).add(0.86));
    // the streets: two each way. d = distance from the nearest centre line of each pair
    const dx = abs(abs(p.x).sub(half));
    const dy = abs(abs(p.y).sub(half));
    const reach = float(extent + 46);
    const onX = step(dx, kerb).mul(step(abs(p.y), reach)); // a north-south street
    const onY = step(dy, kerb).mul(step(abs(p.x), reach));
    const road = max(onX, onY);
    const junction = onX.mul(onY).mul(step(dx, kerb)).mul(step(dy, kerb));
    const asphalt = vec3(0.105, 0.1, 0.098).mul(grit.mul(0.35).add(0.8)).mul(mid.mul(0.3).add(0.82));
    // markings along a street: a dashed centre line, a line at each parking lane, a stop line and a crossing before each junction
    const marks = (d: N, along: N, across: N): N => {
      const centre = smoothstep(0.09, 0.05, d).mul(step(fract(along.div(9)), 0.4));
      const lane = smoothstep(0.08, 0.04, abs(d.sub(kerb - 2.5)));
      const near = abs(abs(along).sub(half)); // distance along the street from the nearest cross street's centre
      const clear = step(kerb + 4.6, near); // no lane lines inside a junction or its crossings
      const zebra = step(kerb + 1.2, near).mul(step(near, kerb + 3.8)).mul(step(fract(across.div(1.1)), 0.5)).mul(step(d, kerb - 0.5));
      const stop = smoothstep(0.22, 0.16, abs(near.sub(kerb + 4.4))).mul(step(d, kerb - 0.5));
      return max(max(centre, lane).mul(clear), max(zebra, stop));
    };
    const paint = max(marks(dx, p.y, p.x).mul(onX), marks(dy, p.x, p.y).mul(onY)).mul(float(1).sub(junction)).mul(grit.mul(0.5).add(0.5));
    // the kerb: a pale line at the road's edge
    const kerbLine = max(smoothstep(0.16, 0.08, abs(dx.sub(kerb + 0.1))).mul(step(abs(p.y), extent)), smoothstep(0.16, 0.08, abs(dy.sub(kerb + 0.1))).mul(step(abs(p.x), extent))).mul(float(1).sub(road));
    let col: N = mix(sand, vec3(0.3, 0.23, 0.17), scrub.mul(0.8));
    col = mix(col, padCol, pad);
    col = mix(col, vec3(0.66, 0.64, 0.6), kerbLine.mul(pad));
    col = mix(col, mix(asphalt, vec3(0.64, 0.62, 0.54), paint), road);
    // marks left by ground shocks: scorched and broken ground, a pale thrown rim
    for (let k = 0; k < MAX_CRATERS; k++) {
      const c: N = this.craterNode.element(k);
      const d = length(p.sub(c.xy)).div(max(c.z, 0.01));
      const on = step(0, c.w);
      const rough = mx_fractal_noise_float(vec3(p.sub(c.xy).mul(0.9), c.z), 3, 2, 0.5, 1).mul(0.5).add(0.5);
      const scorch = smoothstep(1.0, 0.25, d.add(rough.mul(0.3))).mul(on);
      const rays = smoothstep(0.55, 0.9, mx_noise_float(vec3(normalize(p.sub(c.xy).add(vec2(1e-4, 0))).mul(5), c.z))).mul(smoothstep(1.7, 0.6, d)).mul(on);
      const rim = smoothstep(0.22, 0.0, abs(d.sub(1.02).add(rough.mul(0.16)))).mul(on);
      col = mix(col, vec3(0.05, 0.045, 0.04).add(rough.mul(0.05)), max(scorch.mul(0.86), rays.mul(0.45)));
      col = mix(col, vec3(0.5, 0.42, 0.33), rim.mul(0.6));
    }
    m.colorNode = col;
    m.roughnessNode = mix(float(0.96), float(0.82), road);
    m.metalnessNode = float(0);
    const g = new THREE.Mesh(new THREE.PlaneGeometry(26000, 26000), m);
    g.receiveShadow = true;
    this.scene.add(g);
  }

  /** A crater mark of `radius` at (x, y). The oldest goes when there are too many. */
  addCrater(x: number, y: number, radius: number): void {
    this.craters[this.nextCrater].set(x, y, radius, 1);
    this.nextCrater = (this.nextCrater + 1) % MAX_CRATERS;
  }

  clearCraters(): void {
    for (const c of this.craters) c.set(0, 0, 0, -1);
    this.nextCrater = 0;
  }

  /** Mesas on the horizon, in the haze. */
  private addMesas(): void {
    const rock = new THREE.MeshStandardNodeMaterial({ roughness: 1 });
    rock.colorNode = mix(vec3(0.42, 0.26, 0.17), vec3(0.58, 0.4, 0.27), mx_fractal_noise_float(vec3(positionWorld.xy.mul(0.004), positionWorld.z.mul(0.035)), 3, 2, 0.5, 1).mul(0.5).add(0.5));
    const mesas = [
      [1800, 5200, 2600, 900, 260], [5200, 4300, 1700, 1300, 190], [-2600, 6100, 3400, 1100, 330], [7400, 1100, 1200, 2600, 220], [3500, 7600, 4200, 1400, 400],
      [-6200, 3600, 1500, 2200, 240], [800, 8800, 5200, 1200, 300], [-5200, -4600, 2400, 1500, 280], [4200, -6400, 3200, 1300, 230], [-7600, -900, 1300, 2800, 210],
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
  }

  render(camera: THREE.Camera): void {
    this.dome.position.copy(camera.position);
    this.renderer.render(this.scene, camera);
  }
}

/** The GPU's own name, as WebGL reports it (WebGPU gives only the vendor and the architecture). */
function webglRenderer(): string {
  try {
    const gl = document.createElement('canvas').getContext('webgl2', { powerPreference: 'high-performance' });
    const ext = gl?.getExtension('WEBGL_debug_renderer_info');
    const name = ext ? (gl!.getParameter(ext.UNMASKED_RENDERER_WEBGL) as string) : '';
    gl?.getExtension('WEBGL_lose_context')?.loseContext();
    return name;
  } catch {
    return '';
  }
}
