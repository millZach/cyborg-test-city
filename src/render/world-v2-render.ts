// Full-City Zero-Copy WebGPU Renderer for WorldV2 (Milestone 5).
// Owns the Three.js WebGPU scene, renderer, and zero-copy StorageInstancedBufferAttributes
// for up to 28,672 rigid bodies (OBBs + 12 faceted Voronoi convex hulls), 65,536 secondary
// micro-debris shards, and 16,384 3D fluid dust/fireball/soot puffs, plus the city-scale
// deformable 256x256 heightfield with desert streets & markings, 3-stage spiderweb/radial
// cutout glass (5,120 panes), exposed bent rebar cages (16,384 segments), 96 cooling
// thermal scars, and 4 pooled dynamic explosion point lights.

import {
  abs,
  atan,
  attribute,
  bitAnd,
  cameraPosition,
  clamp,
  cos,
  cross,
  dot,
  float,
  floatBitsToUint,
  floor,
  fract,
  instanceIndex,
  length,
  max,
  min,
  mix,
  mx_fractal_noise_float,
  mx_noise_float,
  normalGeometry,
  normalize,
  PI,
  positionGeometry,
  positionWorld,
  pow,
  reflect,
  select,
  shiftRight,
  sin,
  smoothstep,
  step,
  storage,
  texture,
  transformNormalToView,
  TWO_PI,
  uint,
  uniform,
  varying,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import * as THREE from 'three/webgpu';
import type { CarPartMeta } from '../destruction/cars-props.ts';
import { glassPaneSeed } from '../destruction/glass.ts';
import type { DeformableHeightfield } from '../physics/heightfield.ts';
import {
  BODY_HEAT_SHIFT,
  BODY_PAINT_SHIFT,
  BODY_STRIDE_FLOATS,
  BODY_VEC4_COUNT,
  BodyFlag,
  DEBRIS_STRIDE_FLOATS,
  DEBRIS_VEC4_COUNT,
  DEFAULT_MAX_DEBRIS,
  DEFAULT_MAX_FLUID_PUFFS,
  DebrisKind,
  FLUID_PUFF_STRIDE_FLOATS,
  FLUID_PUFF_VEC4_COUNT,
  FluidPuffKind,
  GLASS_ALL_SECTORS,
  GLASS_SECTOR_COUNT,
  SHAPE_OBB,
  type ConvexHullTemplate,
  type ExplosionLightState,
  type GlassPaneState,
  type PackedHullLibrary,
  type RebarSegment,
  type ThermalScar,
  type Vec3,
} from '../physics/types.ts';
import { buildDeformedGround } from './deformed-ground.ts';
import { buildVehicleMeshes, createVehicleEnvironment, VehicleSurface } from './vehicle-meshes.ts';
import { createGlassDebrisMesh } from './glass-debris.ts';

// TSL nodes have deeply nested generic types that obscure readable shader graphs.
// eslint-disable-next-line @typescript-eslint/no-explicit-any
type N = any;

export interface WorldV2AdapterInfo {
  vendor: string;
  architecture: string;
  description: string;
  fallback: boolean;
  webglRenderer: string;
}

export interface WorldV2Streets {
  xs: number[];
  ys: number[];
  width: number;
}

export interface WorldV2RendererOptions {
  canvas: HTMLCanvasElement;
  hulls: PackedHullLibrary;
  heightfield: DeformableHeightfield;
  streets: WorldV2Streets;
  extent: number;
  maxBodies?: number;
  maxDebris?: number;
  maxFluidPuffs?: number;
  maxGlassPanes?: number;
  maxRebarSegments?: number;
  dust?: boolean;
}

const DEFAULT_MAX_BODIES = 28672;
const DEFAULT_MAX_GLASS_PANES = 5120;
const DEFAULT_MAX_REBAR_SEGMENTS = 16384;
const MAX_THERMAL_SCARS = 96;
const MAX_EXPLOSION_LIGHTS = 4;

/** Low late-afternoon desert sun matching fly.html / src/render/view.ts (Z-up, unit). */
const CITY_SUN_DIR = new THREE.Vector3(-0.9, 0.26, 0.34).normalize();
const HORIZON_COLOR = new THREE.Color(0.86, 0.68, 0.47);
const UNIT_Y = new THREE.Vector3(0, 1, 0);

/** Convert an sRGB hex color into a TSL linear-RGB vec3 matching Three.js color management. */
function hexVec3(hex: string): N {
  const c = new THREE.Color(hex);
  return vec3(c.r, c.g, c.b);
}

/** Rotate vector v by unit quaternion q = (x, y, z, w). */
function rotateByQuat(q: N, v: N): N {
  const t = cross(q.xyz, v).mul(2);
  return v.add(t.mul(q.w)).add(cross(q.xyz, t));
}

/** Rotate vector v by Euler angles (rx, ry, rz) in ZYX order. */
function rotateByEuler(e: N, v: N): N {
  const cx: N = cos(e.x);
  const sx: N = sin(e.x);
  const cy: N = cos(e.y);
  const sy: N = sin(e.y);
  const cz: N = cos(e.z);
  const sz: N = sin(e.z);

  // Rx
  const y1: N = v.y.mul(cx).sub(v.z.mul(sx));
  const z1: N = v.y.mul(sx).add(v.z.mul(cx));
  // Ry
  const x2: N = v.x.mul(cy).add(z1.mul(sy));
  const z2: N = z1.mul(cy).sub(v.x.mul(sy));
  // Rz
  const x3: N = x2.mul(cz).sub(y1.mul(sz));
  const y3: N = x2.mul(sz).add(y1.mul(cz));
  return vec3(x3, y3, z2);
}

/** Procedural late-afternoon desert sky matching src/render/view.ts (used for sky dome & glass reflections). */
function evaluateSkyColor(dir: N, sunDir: N, includeSunDisc: boolean): N {
  const up: N = max(dir.z, 0);
  const sd: N = max(dot(dir, sunDir), 0);

  const low: N = mix(vec3(0.95, 0.74, 0.5), vec3(0.42, 0.6, 0.86), smoothstep(0.0, 0.16, up));
  let col: N = mix(low, vec3(0.1, 0.25, 0.6), smoothstep(0.1, 0.85, up))
    .add(vec3(1.0, 0.6, 0.28).mul(pow(sd, 5).mul(0.5)).mul(float(1).sub(up.mul(0.7))))
    .add(vec3(1.0, 0.84, 0.62).mul(pow(sd, 80).mul(1.3)));

  if (includeSunDisc) {
    const p: N = dir.xy.div(dir.z.add(0.2));
    const wisp: N = smoothstep(
      0.0,
      0.8,
      mx_fractal_noise_float(vec3(p.x.mul(0.7), p.y.mul(2.1), 1.7), 4, 2, 0.55, 1),
    )
      .mul(smoothstep(0.015, 0.2, dir.z))
      .mul(0.55);
    col = mix(col, vec3(1.0, 0.83, 0.66), wisp);
    col = col.add(vec3(1.0, 0.93, 0.8).mul(smoothstep(0.99975, 0.99992, dot(dir, sunDir)).mul(60)));
  }

  return mix(vec3(0.5, 0.38, 0.27), col, smoothstep(-0.03, 0.0, dir.z));
}

/** Build a non-indexed faceted BufferGeometry from a Voronoi ConvexHullTemplate. */
function buildFacetedHullGeometry(template: ConvexHullTemplate): THREE.InstancedBufferGeometry {
  const tri = template.triIndices;
  const vertCount = tri.length;
  const positions = new Float32Array(vertCount * 3);
  const normals = new Float32Array(vertCount * 3);

  for (let t = 0; t < vertCount; t += 3) {
    const v0 = template.verts[tri[t]];
    const v1 = template.verts[tri[t + 1]];
    const v2 = template.verts[tri[t + 2]];

    const e1x = v1[0] - v0[0];
    const e1y = v1[1] - v0[1];
    const e1z = v1[2] - v0[2];
    const e2x = v2[0] - v0[0];
    const e2y = v2[1] - v0[1];
    const e2z = v2[2] - v0[2];

    let nx = e1y * e2z - e1z * e2y;
    let ny = e1z * e2x - e1x * e2z;
    let nz = e1x * e2y - e1y * e2x;
    const len = Math.hypot(nx, ny, nz) || 1;
    nx /= len;
    ny /= len;
    nz /= len;

    // Ensure normal points outward from COM (origin).
    if (nx * v0[0] + ny * v0[1] + nz * v0[2] < 0) {
      nx = -nx;
      ny = -ny;
      nz = -nz;
    }

    const base = t * 3;
    positions[base + 0] = v0[0];
    positions[base + 1] = v0[1];
    positions[base + 2] = v0[2];
    positions[base + 3] = v1[0];
    positions[base + 4] = v1[1];
    positions[base + 5] = v1[2];
    positions[base + 6] = v2[0];
    positions[base + 7] = v2[1];
    positions[base + 8] = v2[2];

    for (let k = 0; k < 3; k++) {
      normals[base + k * 3 + 0] = nx;
      normals[base + k * 3 + 1] = ny;
      normals[base + k * 3 + 2] = nz;
    }
  }

  const geom = new THREE.InstancedBufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geom.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  geom.instanceCount = 0;
  return geom;
}

/** Build an instanced unit OBB geometry spanning [-1, +1] on each axis (scales cleanly by halfExtents). */
function buildObbGeometry(): THREE.InstancedBufferGeometry {
  const box = new THREE.BoxGeometry(2, 2, 2);
  const geom = new THREE.InstancedBufferGeometry();
  geom.index = box.index;
  geom.setAttribute('position', box.getAttribute('position'));
  geom.setAttribute('normal', box.getAttribute('normal'));
  geom.instanceCount = 0;
  return geom;
}

/** Build a jagged 6-triangle faceted chip/shard geometry for the 65k GPU debris pass. */
function buildDebrisShardGeometry(): THREE.InstancedBufferGeometry {
  const pts: Vec3[] = [
    [1.05, 0.12, 0.0],
    [-0.62, 0.82, 0.05],
    [-0.55, -0.78, -0.05],
    [0.08, 0.06, 0.72],
    [-0.08, -0.05, -0.68],
  ];
  const tris: [number, number, number][] = [
    [0, 1, 3],
    [1, 2, 3],
    [2, 0, 3],
    [1, 0, 4],
    [2, 1, 4],
    [0, 2, 4],
  ];
  const positions = new Float32Array(tris.length * 9);
  const normals = new Float32Array(tris.length * 9);

  for (let i = 0; i < tris.length; i++) {
    const [ia, ib, ic] = tris[i];
    const a = pts[ia];
    const b = pts[ib];
    const c = pts[ic];

    const e1x = b[0] - a[0];
    const e1y = b[1] - a[1];
    const e1z = b[2] - a[2];
    const e2x = c[0] - a[0];
    const e2y = c[1] - a[1];
    const e2z = c[2] - a[2];

    let nx = e1y * e2z - e1z * e2y;
    let ny = e1z * e2x - e1x * e2z;
    let nz = e1x * e2y - e1y * e2x;
    const len = Math.hypot(nx, ny, nz) || 1;
    nx /= len;
    ny /= len;
    nz /= len;

    const base = i * 9;
    positions[base + 0] = a[0];
    positions[base + 1] = a[1];
    positions[base + 2] = a[2];
    positions[base + 3] = b[0];
    positions[base + 4] = b[1];
    positions[base + 5] = b[2];
    positions[base + 6] = c[0];
    positions[base + 7] = c[1];
    positions[base + 8] = c[2];
    for (let k = 0; k < 3; k++) {
      normals[base + k * 3 + 0] = nx;
      normals[base + k * 3 + 1] = ny;
      normals[base + k * 3 + 2] = nz;
    }
  }

  const geom = new THREE.InstancedBufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geom.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  geom.instanceCount = 0;
  return geom;
}

/** Bake a 128x128 seamlessly tileable multi-octave FBM cloud DataTexture (R=broad billow, G=fine detail, B=swirl). */
function buildTileableCloudTexture(size = 128): THREE.DataTexture {
  const hash2 = (ix: number, iy: number, period: number, seed: number): number => {
    const x = ((ix % period) + period) % period;
    const y = ((iy % period) + period) % period;
    let h = Math.imul(x, 374761393) ^ Math.imul(y, 668265263) ^ Math.imul(seed, 1442695041);
    h = Math.imul(h ^ (h >>> 13), 1274126177);
    return ((h ^ (h >>> 16)) >>> 0) / 4294967295;
  };

  const tileNoise = (u: number, v: number, period: number, seed: number): number => {
    const gx = u * period;
    const gy = v * period;
    const x0 = Math.floor(gx);
    const y0 = Math.floor(gy);
    const fx = gx - x0;
    const fy = gy - y0;
    const sx = fx * fx * (3 - 2 * fx);
    const sy = fy * fy * (3 - 2 * fy);
    const n00 = hash2(x0, y0, period, seed);
    const n10 = hash2(x0 + 1, y0, period, seed);
    const n01 = hash2(x0, y0 + 1, period, seed);
    const n11 = hash2(x0 + 1, y0 + 1, period, seed);
    const nx0 = n00 + (n10 - n00) * sx;
    const nx1 = n01 + (n11 - n01) * sx;
    return nx0 + (nx1 - nx0) * sy;
  };

  const tileFbm = (u: number, v: number, baseFreq: number, octaves: number, seed: number): number => {
    let sum = 0;
    let amp = 0.5;
    let norm = 0;
    let freq = baseFreq;
    for (let o = 0; o < octaves; o++) {
      sum += tileNoise(u, v, freq, seed + o * 31) * amp;
      norm += amp;
      amp *= 0.52;
      freq *= 2;
    }
    return sum / norm;
  };

  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const broad = tileFbm(u, v, 4, 4, 17);
      const detail = tileFbm(u + 0.37, v + 0.61, 8, 3, 97);
      const swirl = tileFbm(u + 0.19, v + 0.83, 6, 3, 211);
      const o = (y * size + x) * 4;
      data[o + 0] = Math.max(0, Math.min(255, Math.round(broad * 255)));
      data[o + 1] = Math.max(0, Math.min(255, Math.round(detail * 255)));
      data[o + 2] = Math.max(0, Math.min(255, Math.round(swirl * 255)));
      data[o + 3] = 255;
    }
  }

  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.needsUpdate = true;
  return tex;
}

/** Query the GPU's own name via WebGL2 debug_renderer_info (WebGPU only gives vendor/architecture). */
function webglRendererName(): string {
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

export class WorldV2Renderer {
  readonly scene = new THREE.Scene();
  readonly renderer: THREE.WebGPURenderer;
  readonly sun: THREE.Vector3 = CITY_SUN_DIR.clone();

  readonly maxBodies: number;
  readonly maxDebris: number;
  readonly maxFluidPuffs: number;
  readonly maxGlassPanes: number;
  readonly maxRebarSegments: number;

  private _device!: GPUDevice;
  private _adapter: WorldV2AdapterInfo = {
    vendor: '',
    architecture: '',
    description: '',
    fallback: false,
    webglRenderer: '',
  };
  private _bodyBuffer!: GPUBuffer;
  private _debrisBuffer!: GPUBuffer;
  private _puffBuffer!: GPUBuffer;

  get device(): GPUDevice {
    return this._device;
  }
  get adapter(): WorldV2AdapterInfo {
    return this._adapter;
  }
  get bodyBuffer(): GPUBuffer {
    return this._bodyBuffer;
  }
  get debrisBuffer(): GPUBuffer {
    return this._debrisBuffer;
  }
  get puffBuffer(): GPUBuffer {
    return this._puffBuffer;
  }

  private readonly uSunDir = uniform(CITY_SUN_DIR.clone());
  private bodiesAttr!: THREE.StorageInstancedBufferAttribute;
  private debrisAttr!: THREE.StorageInstancedBufferAttribute;
  private puffAttr!: THREE.StorageInstancedBufferAttribute;
  private bodyNode!: N;
  private debrisNode!: N;
  private puffNode!: N;

  private dome!: THREE.Mesh;
  private readonly disposables: Array<{ dispose(): void }> = [];
  private readonly explosionLights: THREE.PointLight[] = [];

  private shapeGeometries: THREE.InstancedBufferGeometry[] = [];
  private vehicleMeshes: THREE.Mesh<THREE.InstancedBufferGeometry, THREE.MeshStandardNodeMaterial>[] = [];
  private vehicleMaterial: THREE.MeshStandardNodeMaterial | null = null;
  private debrisGeometry: THREE.InstancedBufferGeometry | null = null;
  private glassDebrisMesh: ReturnType<typeof createGlassDebrisMesh> | null = null;
  private puffGeometry: THREE.InstancedBufferGeometry | null = null;
  private puffMesh: THREE.Mesh | null = null;
  private fluidCloudTexture: THREE.DataTexture | null = null;

  // City deformable heightfield
  private hfMesh: THREE.Mesh | null = null;
  private hfGeometry: THREE.PlaneGeometry | null = null;
  private lastHfVersion = -1;

  // City-scale 3-stage glass (default 5,120 panes)
  private glassGeometry: THREE.InstancedBufferGeometry | null = null;
  private glassPosAttr!: THREE.InstancedBufferAttribute;
  private glassRightAttr!: THREE.InstancedBufferAttribute;
  private glassUpAttr!: THREE.InstancedBufferAttribute;
  private glassFracAttr!: THREE.InstancedBufferAttribute;
  private lastGlassCount = -1;
  private lastGlassVersion = -1;

  // City-scale exposed rebar cage (2 bent half-segments per exposed rod)
  private rebarMesh: THREE.InstancedMesh | null = null;
  private readonly maxRebarHalves: number;
  private lastRebarVersion = -1;
  private readonly tmpMat4 = new THREE.Matrix4();
  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpScale = new THREE.Vector3();
  private readonly tmpDir = new THREE.Vector3();

  // 96 cooling additive thermal scars
  private scarGeometry: THREE.InstancedBufferGeometry | null = null;
  private scarPosAttr!: THREE.InstancedBufferAttribute;
  private scarRightAttr!: THREE.InstancedBufferAttribute;
  private scarUpAttr!: THREE.InstancedBufferAttribute;

  private constructor(opts: WorldV2RendererOptions) {
    this.maxBodies = opts.maxBodies ?? DEFAULT_MAX_BODIES;
    this.maxDebris = opts.maxDebris ?? DEFAULT_MAX_DEBRIS;
    this.maxFluidPuffs = opts.maxFluidPuffs ?? DEFAULT_MAX_FLUID_PUFFS;
    this.maxGlassPanes = opts.maxGlassPanes ?? DEFAULT_MAX_GLASS_PANES;
    this.maxRebarSegments = opts.maxRebarSegments ?? DEFAULT_MAX_REBAR_SEGMENTS;
    this.maxRebarHalves = this.maxRebarSegments * 2;

    this.renderer = new THREE.WebGPURenderer({
      canvas: opts.canvas,
      antialias: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 0.80;

    this.scene.fog = new THREE.FogExp2(HORIZON_COLOR, 0.0005);
    this.setupLighting();
    this.setupSky();
    this.setupMesas();
  }

  static async create(opts: WorldV2RendererOptions): Promise<WorldV2Renderer> {
    const instance = new WorldV2Renderer(opts);
    await instance.init(opts);
    return instance;
  }

  private async init(opts: WorldV2RendererOptions): Promise<void> {
    const gpu = navigator.gpu;
    if (!gpu) throw new Error('WebGPU is not available in this browser');

    const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No WebGPU adapter available');

    const info = adapter.info;
    this._adapter = {
      vendor: info?.vendor ?? '',
      architecture: info?.architecture ?? '',
      description: info?.description ?? '',
      fallback: Boolean(
        (adapter as unknown as { isFallbackAdapter?: boolean }).isFallbackAdapter ??
          (info as unknown as { isFallbackAdapter?: boolean })?.isFallbackAdapter,
      ),
      webglRenderer: webglRendererName(),
    };

    const wantBytes = 1 << 30;
    (this.renderer.backend as N).parameters.requiredLimits = {
      maxStorageBufferBindingSize: Math.min(wantBytes, adapter.limits.maxStorageBufferBindingSize),
      maxBufferSize: Math.min(wantBytes, adapter.limits.maxBufferSize),
      maxStorageBuffersPerShaderStage: Math.min(16, adapter.limits.maxStorageBuffersPerShaderStage),
    };

    await this.renderer.init();
    const backend = this.renderer.backend as N;
    this._device = backend.device as GPUDevice;

    // 1. Zero-copy rigid body StorageInstancedBufferAttribute (32 f32 = 8 vec4 per body).
    this.bodiesAttr = new THREE.StorageInstancedBufferAttribute(
      new Float32Array(this.maxBodies * BODY_STRIDE_FLOATS),
      4,
    );
    this.bodyNode = storage(this.bodiesAttr, 'vec4', this.maxBodies * BODY_VEC4_COUNT).toReadOnly();
    backend.createStorageAttribute(this.bodiesAttr);
    const gpuBodyBuf = backend.get(this.bodiesAttr)?.buffer as GPUBuffer | undefined;
    if (!gpuBodyBuf) {
      throw new Error('Three.js WebGPU backend failed to allocate GPU buffer for body storage attribute');
    }
    this._bodyBuffer = gpuBodyBuf;

    // 2. Zero-copy 65k secondary debris StorageInstancedBufferAttribute (16 f32 = 4 vec4 per shard).
    this.debrisAttr = new THREE.StorageInstancedBufferAttribute(
      new Float32Array(this.maxDebris * DEBRIS_STRIDE_FLOATS),
      4,
    );
    this.debrisNode = storage(this.debrisAttr, 'vec4', this.maxDebris * DEBRIS_VEC4_COUNT).toReadOnly();
    backend.createStorageAttribute(this.debrisAttr);
    const gpuDebrisBuf = backend.get(this.debrisAttr)?.buffer as GPUBuffer | undefined;
    if (!gpuDebrisBuf) {
      throw new Error('Three.js WebGPU backend failed to allocate GPU buffer for debris storage attribute');
    }
    this._debrisBuffer = gpuDebrisBuf;

    // 3. Zero-copy 16k 3D fluid puff StorageInstancedBufferAttribute (16 f32 = 4 vec4 per puff).
    this.puffAttr = new THREE.StorageInstancedBufferAttribute(
      new Float32Array(this.maxFluidPuffs * FLUID_PUFF_STRIDE_FLOATS),
      4,
    );
    this.puffNode = storage(this.puffAttr, 'vec4', this.maxFluidPuffs * FLUID_PUFF_VEC4_COUNT).toReadOnly();
    backend.createStorageAttribute(this.puffAttr);
    const gpuPuffBuf = backend.get(this.puffAttr)?.buffer as GPUBuffer | undefined;
    if (!gpuPuffBuf) {
      throw new Error('Three.js WebGPU backend failed to allocate GPU buffer for fluid puff storage attribute');
    }
    this._puffBuffer = gpuPuffBuf;

    this.setupShapeMeshes(opts.hulls);
    this.setupDebrisMesh();
    this.setupFluidMesh();
    this.setupGlassMesh();
    this.setupRebarMesh();
    this.setupThermalScars();
    this.setupGround(opts.heightfield, opts.streets, opts.extent);
    this.syncHeightfield(opts.heightfield);
    this.setDust(opts.dust ?? true);
  }

  private setupLighting(): void {
    const sun = new THREE.DirectionalLight(new THREE.Color(1.0, 0.80, 0.56), 3.4);
    sun.position.copy(this.sun).multiplyScalar(300).add(new THREE.Vector3(0, 0, 20));
    sun.target.position.set(0, 0, 20);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    Object.assign(sun.shadow.camera, {
      left: -155,
      right: 155,
      top: 155,
      bottom: -155,
      near: 20,
      far: 600,
    });
    sun.shadow.bias = -0.00006;
    sun.shadow.normalBias = 0.012;

    const hemi = new THREE.HemisphereLight(
      new THREE.Color(0.52, 0.68, 0.96),
      new THREE.Color(0.50, 0.36, 0.24),
      0.72,
    );
    hemi.position.set(0, 0, 1);

    this.scene.add(sun, sun.target, hemi);

    // Pool of 4 real-time dynamic explosion point lights (intensity 0 when idle).
    for (let i = 0; i < MAX_EXPLOSION_LIGHTS; i++) {
      const pt = new THREE.PointLight(0xff7b24, 0, 64, 2);
      pt.position.set(0, 0, -100);
      pt.castShadow = false;
      this.scene.add(pt);
      this.explosionLights.push(pt);
    }
  }

  private setupSky(): void {
    const dir: N = normalize(positionWorld.sub(cameraPosition));
    const skyMat = new THREE.MeshBasicNodeMaterial({
      side: THREE.BackSide,
      depthWrite: false,
      fog: false,
    });
    skyMat.colorNode = evaluateSkyColor(dir, this.uSunDir, true);

    const geo = new THREE.SphereGeometry(9000, 48, 24);
    this.disposables.push(geo, skyMat);
    this.dome = new THREE.Mesh(geo, skyMat);
    this.dome.frustumCulled = false;
    this.dome.renderOrder = -10;
    this.scene.add(this.dome);
  }

  private setupMesas(): void {
    const rock = new THREE.MeshStandardNodeMaterial({ roughness: 1.0, metalness: 0.0 });
    const strata = mx_fractal_noise_float(
      vec3(positionWorld.xy.mul(0.004), positionWorld.z.mul(0.035)),
      3,
      2,
      0.5,
      1,
    )
      .mul(0.5)
      .add(0.5);
    rock.colorNode = mix(vec3(0.42, 0.26, 0.17), vec3(0.58, 0.40, 0.27), strata);
    this.disposables.push(rock);

    const geo = new THREE.CylinderGeometry(0.72, 1.0, 1, 9, 1);
    geo.rotateX(Math.PI / 2);
    this.disposables.push(geo);

    const mesas: [number, number, number, number, number][] = [
      [1800, 5200, 2600, 900, 260],
      [5200, 4300, 1700, 1300, 190],
      [-2600, 6100, 3400, 1100, 330],
      [7400, 1100, 1200, 2600, 220],
      [3500, 7600, 4200, 1400, 400],
      [-6200, 3600, 1500, 2200, 240],
      [800, 8800, 5200, 1200, 300],
      [-5200, -4600, 2400, 1500, 280],
      [4200, -6400, 3200, 1300, 230],
      [-7600, -900, 1300, 2800, 210],
    ];
    for (const [x, y, w, d, h] of mesas) {
      const mesa = new THREE.Mesh(geo, rock);
      mesa.scale.set(w / 2, d / 2, h);
      mesa.position.set(x, y, h / 2 - 2);
      mesa.rotation.z = x * 0.001;
      this.scene.add(mesa);
    }
  }

  private createBodyMaterial(targetShapeId: number, vehicle = false): THREE.MeshStandardNodeMaterial {
    const bodyId: N = vehicle ? uint(attribute('aVehicleBodyId', 'float')) : instanceIndex;
    const at = bodyId.mul(BODY_VEC4_COUNT);
    const posAndInvMass = this.bodyNode.element(at);
    const quat = this.bodyNode.element(at.add(1));
    const angAndFlags = this.bodyNode.element(at.add(3));
    const halfAndShape = this.bodyNode.element(at.add(5));

    const pos: N = posAndInvMass.xyz;
    const halfExtents: N = halfAndShape.xyz;
    const flagsU: N = floatBitsToUint(angAndFlags.w);
    const shapeIdU: N = floatBitsToUint(halfAndShape.w);

    // Skip BodyFlag.Parked (2048u) AND BodyFlag.Kinematic (16u) so replaced Level-0 pieces
    // and the invisible cyborg proxy capsule never render or cast shadows.
    const hiddenMask = BodyFlag.Parked | BodyFlag.Kinematic;
    const isHidden: N = bitAnd(flagsU, uint(hiddenMask)).notEqual(uint(0));
    let match: N = shapeIdU
      .equal(uint(targetShapeId))
      .and(halfExtents.x.greaterThan(1e-5))
      .and(isHidden.not());

    if (!vehicle) match = match.and(bitAnd(flagsU, uint(BodyFlag.Car)).equal(uint(0)));
    let localScaled: N = positionGeometry.mul(halfExtents);
    if (vehicle) {
      const restHalfZ: N = attribute('aVehicleRestHalfZ', 'float');
      // Crush the visible cabin toward its belt line while the solver keeps the weld pivot fixed.
      localScaled = localScaled.add(vec3(0, 0, min(halfExtents.z.sub(restHalfZ), 0)));
    }
    const worldPos: N = rotateByQuat(quat, localScaled).add(pos);

    const localNormal: N = normalize(normalGeometry.div(max(halfExtents, vec3(1e-4))));
    const worldNormal: N = varying(rotateByQuat(quat, localNormal));

    const staticF: N = select(bitAnd(flagsU, uint(BodyFlag.Static)).notEqual(uint(0)), float(1), float(0));

    // Unpack 8-bit thermal heat (bits 16..23) and 4-bit paint/facade tone id (bits 24..27).
    const heatU: N = bitAnd(shiftRight(flagsU, uint(BODY_HEAT_SHIFT)), uint(0xff));
    const heatF: N = float(heatU).div(255.0);
    const paintU: N = bitAnd(shiftRight(flagsU, uint(BODY_PAINT_SHIFT)), uint(0x0f));
    const paintF: N = float(paintU);
    const isFracChunkF: N = select(
      bitAnd(flagsU, uint(BodyFlag.FracturedChunk)).notEqual(uint(0)),
      float(1),
      float(0),
    );
    const isBurntF: N = select(
      bitAnd(flagsU, uint(BodyFlag.Burnt)).notEqual(uint(0)),
      float(1),
      float(0),
    );

    // Classify city material straight from GPU BodyFlag bits (zero-copy):
    // 0 = fallback rubble, 1 = Asphalt, 2 = Concrete, 3 = Core, 4 = Steel,
    // 5 = Facade, 6 = Partition, 7 = Prop, 8 = Car
    let matCode: N = float(0);
    matCode = select(bitAnd(flagsU, uint(BodyFlag.Concrete)).notEqual(uint(0)), float(2), matCode);
    matCode = select(bitAnd(flagsU, uint(BodyFlag.Core)).notEqual(uint(0)), float(3), matCode);
    matCode = select(bitAnd(flagsU, uint(BodyFlag.Facade)).notEqual(uint(0)), float(5), matCode);
    matCode = select(bitAnd(flagsU, uint(BodyFlag.Partition)).notEqual(uint(0)), float(6), matCode);
    matCode = select(bitAnd(flagsU, uint(BodyFlag.Steel)).notEqual(uint(0)), float(4), matCode);
    matCode = select(bitAnd(flagsU, uint(BodyFlag.Asphalt)).notEqual(uint(0)), float(1), matCode);
    matCode = select(bitAnd(flagsU, uint(BodyFlag.Prop)).notEqual(uint(0)), float(7), matCode);
    matCode = select(bitAnd(flagsU, uint(BodyFlag.Car)).notEqual(uint(0)), float(8), matCode);

    const instF: N = float(bodyId);
    const shadeHash: N = fract(sin(instF.mul(12.9898).add(78.233)).mul(43758.5453));

    const vState: N = varying(vec4(staticF, matCode, shadeHash, paintF));
    const vThermal: N = varying(vec3(heatF, isFracChunkF, isBurntF));
    const vLocal: N = varying(localScaled);

    const material = new THREE.MeshStandardNodeMaterial();
    material.positionNode = select(match, worldPos, vec3(0, 0, -5000));
    material.normalNode = transformNormalToView(normalize(worldNormal));

    const isStatic = vState.x.greaterThan(0.5);
    const mCode = vState.y;
    const vHash = vState.z;
    const vPaint = vState.w;
    const vHeat: N = vThermal.x;
    const vFracChunk: N = vThermal.y;
    const vBurnt = vThermal.z.greaterThan(0.5);

    const isAsphalt = abs(mCode.sub(1.0)).lessThan(0.3);
    const isConcrete = abs(mCode.sub(2.0)).lessThan(0.3);
    const isCore = abs(mCode.sub(3.0)).lessThan(0.3);
    const isSteel = abs(mCode.sub(4.0)).lessThan(0.3);
    const isFacade = abs(mCode.sub(5.0)).lessThan(0.3);
    const isPartition = abs(mCode.sub(6.0)).lessThan(0.3);
    const isProp = abs(mCode.sub(7.0)).lessThan(0.3);
    const isCar = abs(mCode.sub(8.0)).lessThan(0.3);

    // Local-space aggregate & weathering so surface grain rolls physically with every falling piece.
    const grit: N = mx_noise_float(vLocal.mul(5.8).add(vHash.mul(17.0))).mul(0.5).add(0.5);
    const cloud: N = mx_fractal_noise_float(vLocal.mul(1.6).add(vHash.mul(9.0)), 3, 2, 0.5, 1)
      .mul(0.5)
      .add(0.5);
    const grain: N = cloud.mul(0.24).add(0.84).mul(grit.mul(0.14).add(0.92));
    const fineGrain: N = cloud.mul(0.14).add(0.91).mul(grit.mul(0.10).add(0.95));

    // Fallback rubble / static palette
    const rubbleBase: N = mix(
      mix(vec3(0.44, 0.41, 0.37), vec3(0.64, 0.58, 0.49), vHash),
      vec3(0.55, 0.44, 0.35),
      smoothstep(0.65, 0.95, vHash),
    );
    const staticGrey: N = vec3(0.36, 0.37, 0.40).mul(grain);

    // Architectural concrete, steel, core, partition, asphalt
    const steelCol: N = mix(hexVec3('#3a434d'), hexVec3('#495461'), vHash.mul(0.6)).mul(
      grit.mul(0.14).add(0.93),
    );
    const coreCol: N = hexVec3('#7d776e').mul(grain);
    const concreteSlabCol: N = mix(hexVec3('#a7a095'), hexVec3('#968f84'), vHash.mul(0.45)).mul(fineGrain);
    const partitionCol: N = hexVec3('#e2ddd3').mul(grit.mul(0.08).add(0.96));
    const asphaltCol: N = hexVec3('#26272a').mul(grit.mul(0.42).add(0.76));

    // 6 distinct architectural concrete & brick facade tones across the 10 buildings (linear RGB matching pieces.ts):
    // 0: warm limestone concrete, 1: tan architectural concrete, 2: desert sandstone concrete,
    // 3: terracotta red brick, 4: ochre-buff brick, 5: dark russet brick
    let facadeToneCol: N = vec3(0.64, 0.61, 0.55);
    facadeToneCol = select(abs(vPaint.sub(1.0)).lessThan(0.4), vec3(0.60, 0.53, 0.43), facadeToneCol);
    facadeToneCol = select(abs(vPaint.sub(2.0)).lessThan(0.4), vec3(0.68, 0.60, 0.46), facadeToneCol);
    facadeToneCol = select(abs(vPaint.sub(3.0)).lessThan(0.4), vec3(0.42, 0.17, 0.11), facadeToneCol);
    facadeToneCol = select(abs(vPaint.sub(4.0)).lessThan(0.4), vec3(0.60, 0.45, 0.28), facadeToneCol);
    facadeToneCol = select(abs(vPaint.sub(5.0)).lessThan(0.4), vec3(0.27, 0.14, 0.10), facadeToneCol);

    // Subtle coursed brick mortar texture on brick facades (paintId 3..5) vs clean concrete grain (0..2).
    const isBrickFacade: N = isFacade.and(vPaint.greaterThan(2.5));
    const brickRow: N = floor(vLocal.z.mul(9.5));
    const brickU: N = fract(vLocal.x.add(vLocal.y).mul(3.2).add(brickRow.mul(0.5)));
    const brickV: N = fract(vLocal.z.mul(9.5));
    const mortarEdge: N = max(
      smoothstep(0.08, 0.02, min(brickU, float(1.0).sub(brickU))),
      smoothstep(0.15, 0.04, min(brickV, float(1.0).sub(brickV))),
    );
    const brickShade: N = facadeToneCol
      .mul(fineGrain)
      .mul(float(0.92).add(vHash.mul(0.16)));
    const brickWithMortar: N = mix(brickShade, vec3(0.32, 0.29, 0.25), mortarEdge.mul(0.52));
    const concreteFacadeCol: N = facadeToneCol
      .mul(fineGrain)
      .mul(float(0.94).add(vHash.mul(0.12)));
    const facadeCol: N = select(isBrickFacade, brickWithMortar, concreteFacadeCol);

    // Street props & multi-part cars (paintId 15 = rubber wheels, 14 = cabin glass, 0..5 = metallic car paint)
    const propCol: N = hexVec3('#4e5760').mul(grit.mul(0.14).add(0.92));
    const isCarWheel: N = isCar.and(vPaint.greaterThan(14.5));
    const surface: N = vehicle ? varying(attribute('aVehicleSurface', 'float')) : float(VehicleSurface.Paint);
    const isCarGlass: N = isCar.and(abs(surface.sub(VehicleSurface.Window)).lessThan(0.25));
    let carPaintCol: N = hexVec3('#b82424'); // 0: crimson red
    carPaintCol = select(abs(vPaint.sub(1.0)).lessThan(0.4), hexVec3('#2f557d'), carPaintCol); // 1: slate blue
    carPaintCol = select(abs(vPaint.sub(2.0)).lessThan(0.4), hexVec3('#b8bec7'), carPaintCol); // 2: metallic silver
    carPaintCol = select(abs(vPaint.sub(3.0)).lessThan(0.4), hexVec3('#d99e26'), carPaintCol); // 3: taxi ochre
    carPaintCol = select(abs(vPaint.sub(4.0)).lessThan(0.4), hexVec3('#e2dfd7'), carPaintCol); // 4: pearl white
    carPaintCol = select(abs(vPaint.sub(5.0)).lessThan(0.4), hexVec3('#2d3e36'), carPaintCol); // 5: forest charcoal
    const carTireCol: N = hexVec3('#36383b').mul(grit.mul(0.18).add(0.90));
    const carGlassCol: N = hexVec3('#213541');
    let carCol: N = carPaintCol.mul(grit.mul(0.06).add(0.97));
    carCol = select(isCarGlass, carGlassCol, carCol);
    carCol = select(isCarWheel, carTireCol, carCol);

    let burntCol: N = hexVec3('#181716').mul(cloud.mul(0.38).add(0.72));
    const isHub: N = abs(surface.sub(VehicleSurface.Hub)).lessThan(0.25);
    const isMechanical: N = abs(surface.sub(VehicleSurface.Mechanical)).lessThan(0.25);
    if (vehicle) {
      const isUnderbody: N = abs(surface.sub(VehicleSurface.Underbody)).lessThan(0.25);
      const isFrontLamp: N = abs(surface.sub(VehicleSurface.Headlight)).lessThan(0.25);
      const isRearLamp: N = abs(surface.sub(VehicleSurface.Taillight)).lessThan(0.25);
      const isTrim: N = abs(surface.sub(VehicleSurface.Trim)).lessThan(0.25);
      carCol = select(isHub, hexVec3('#8e9598'), carCol);
      carCol = select(isMechanical, hexVec3('#74716a'), carCol);
      carCol = select(isUnderbody, hexVec3('#484b4d'), carCol);
      carCol = select(isFrontLamp, hexVec3('#c7c5ae'), carCol);
      carCol = select(isRearLamp, hexVec3('#874139'), carCol);
      carCol = select(isTrim, hexVec3('#3d4144'), carCol);

      // Soot leaves traces of the paint and a cooler charcoal on metal edges.
      const soot: N = smoothstep(0.19, 0.75, cloud);
      const scorchedPaint: N = mix(carCol, hexVec3('#353230'), soot.mul(0.19).add(0.79));
      const scorchedMaterials: N = carCol.mul(grit.mul(0.32).add(0.56));
      const isHardware: N = isHub.or(isMechanical).or(isUnderbody).or(isCarWheel).or(isTrim);
      burntCol = select(isHardware, scorchedMaterials, scorchedPaint);

      const environment = createVehicleEnvironment();
      material.envMap = environment;
      material.envMapIntensity = 0.72;
      this.disposables.push(environment);
      material.opacityNode = select(isCarGlass.and(vBurnt), float(0), float(1));
      material.alphaTestNode = float(0.5);
    }

    let naturalCol: N = select(isStatic, staticGrey, rubbleBase.mul(grain));
    naturalCol = select(isConcrete, concreteSlabCol, naturalCol);
    naturalCol = select(isCore, coreCol, naturalCol);
    naturalCol = select(isFacade, facadeCol, naturalCol);
    naturalCol = select(isPartition, partitionCol, naturalCol);
    naturalCol = select(isSteel, steelCol, naturalCol);
    naturalCol = select(isAsphalt, asphaltCol, naturalCol);
    naturalCol = select(isProp, propCol, naturalCol);
    naturalCol = select(isCar, carCol, naturalCol);

    // Freshly fractured Voronoi sub-chunks expose rougher, slightly brighter dusty interior aggregate.
    const rawAggregate: N = naturalCol.mul(grit.mul(0.28).add(0.82)).add(vec3(0.045, 0.040, 0.034));
    naturalCol = mix(naturalCol, rawAggregate, vFracChunk.mul(0.55));
    naturalCol = select(vBurnt, burntCol, naturalCol);

    let rough: N = float(0.92);
    rough = select(isConcrete, float(0.88), rough);
    rough = select(isCore, float(0.90), rough);
    rough = select(isFacade, select(isBrickFacade, float(0.88), float(0.82)), rough);
    rough = select(isPartition, float(0.94), rough);
    rough = select(isAsphalt, float(0.82), rough);
    rough = select(isSteel, float(0.36), rough);
    rough = select(isProp, float(0.42), rough);
    const carRough: N = select(isHub, float(0.38),
      select(isCarWheel, float(0.86), select(isCarGlass, float(0.12), float(0.34))));
    rough = select(isCar, carRough, rough);
    rough = mix(rough, float(0.95), vFracChunk.mul(0.5));
    const burntRough: N = vehicle ? select(isHub.or(isMechanical), float(0.60), float(0.85)) : float(0.88);
    rough = select(vBurnt, burntRough, rough);

    let metal: N = float(0.02);
    metal = select(isFacade, float(0.03), metal);
    metal = select(isPartition, float(0.0), metal);
    metal = select(isSteel, float(0.48), metal);
    metal = select(isProp, float(0.62), metal);
    const carMetal: N = select(isHub.or(isMechanical), float(0.42),
      select(isCarWheel.or(isCarGlass), float(0.02), float(0.14)));
    metal = select(isCar, carMetal, metal);
    const burntMetal: N = vehicle ? select(isHub.or(isMechanical), float(0.28), float(0.09)) : float(0.18);
    metal = select(vBurnt, burntMetal, metal);

    // Blackbody thermal glow: cherry-red -> molten-orange -> yellow -> white-hot on heated steel/pieces,
    // plus smoldering ember cracks on burnt wreckage when heated.
    const heatOn: N = smoothstep(0.02, 0.08, vHeat);
    const cherryToOrange: N = mix(vec3(0.55, 0.02, 0.0), vec3(2.8, 0.48, 0.03), smoothstep(0.02, 0.48, vHeat));
    const orangeToYellow: N = mix(cherryToOrange, vec3(4.8, 1.85, 0.20), smoothstep(0.48, 0.84, vHeat));
    const whiteHotTip: N = mix(orangeToYellow, vec3(7.5, 5.4, 2.8), smoothstep(0.84, 1.0, vHeat));
    const heatMod: N = grit.mul(0.24).add(0.88);
    const viewDirWorld: N = normalize(cameraPosition.sub(positionWorld));
    const rimFactor: N = pow(max(float(1.0).sub(abs(dot(viewDirWorld, normalize(worldNormal)))), float(0.0)), 2.2);
    const emberPattern: N = smoothstep(0.66, 0.91, cloud).mul(rimFactor.mul(0.38).add(0.25));
    const burntEmber: N = vec3(0.48, 0.065, 0.005)
      .mul(emberPattern)
      .mul(heatOn)
      .mul(vHeat.mul(0.85).add(0.15));
    const blackbodyEmissive: N = select(vBurnt, burntEmber, whiteHotTip.mul(heatOn).mul(heatMod)
      .mul(select(isCar, float(0.18), float(1))));

    material.colorNode = naturalCol;
    material.emissiveNode = blackbodyEmissive;
    material.roughnessNode = rough;
    material.metalnessNode = metal;
    this.disposables.push(material);
    return material;
  }

  private setupShapeMeshes(hulls: PackedHullLibrary): void {
    this.shapeGeometries = [];

    // Shape 0: OBB
    const obbGeom = buildObbGeometry();
    const obbMesh = new THREE.Mesh(obbGeom, this.createBodyMaterial(SHAPE_OBB));
    obbMesh.frustumCulled = false;
    obbMesh.castShadow = true;
    obbMesh.receiveShadow = true;
    this.scene.add(obbMesh);
    this.shapeGeometries.push(obbGeom);
    this.disposables.push(obbGeom);

    // Shapes 1..N: 12 Faceted Voronoi Convex Hull templates
    for (const template of hulls.templates) {
      const hullGeom = buildFacetedHullGeometry(template);
      const hullMesh = new THREE.Mesh(hullGeom, this.createBodyMaterial(template.id));
      hullMesh.frustumCulled = false;
      hullMesh.castShadow = true;
      hullMesh.receiveShadow = true;
      this.scene.add(hullMesh);
      this.shapeGeometries.push(hullGeom);
      this.disposables.push(hullGeom);
    }
  }

  syncVehicles(parts: readonly CarPartMeta[]): void {
    for (const mesh of this.vehicleMeshes) {
      this.scene.remove(mesh);
      mesh.geometry.dispose();
    }
    this.vehicleMeshes = [];
    if (parts.length === 0) return;
    this.vehicleMaterial ??= this.createBodyMaterial(SHAPE_OBB, true);
    for (const geometry of buildVehicleMeshes(parts)) {
      const mesh = new THREE.Mesh(geometry, this.vehicleMaterial);
      mesh.frustumCulled = false;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      this.scene.add(mesh);
      this.vehicleMeshes.push(mesh);
    }
  }

  /** Zero-copy 65k GPU secondary debris pass (concrete chips, gravel, glittering glass shards, slag, sparks). */
  private setupDebrisMesh(): void {
    const at = instanceIndex.mul(DEBRIS_VEC4_COUNT);
    const posSize: N = this.debrisNode.element(at);
    const velLife: N = this.debrisNode.element(at.add(1));
    const rotAng: N = this.debrisNode.element(at.add(2));
    const colMeta: N = this.debrisNode.element(at.add(3));

    const pPos: N = posSize.xyz;
    const pSize: N = posSize.w;
    const pVel: N = velLife.xyz;
    const pLife: N = velLife.w;
    const pRot: N = rotAng.xyz;
    const pCol: N = colMeta.xyz;
    const metaU: N = floatBitsToUint(colMeta.w);

    const kindU: N = bitAnd(metaU, uint(0x0f));
    const heatU: N = bitAnd(shiftRight(metaU, uint(8)), uint(0xff));
    const heatF: N = float(heatU).div(255.0);
    const kindF: N = float(kindU);

    const alive: N = pSize.greaterThan(1e-4).and(pLife.greaterThan(1e-4));
    const isGlass: N = kindU.equal(uint(DebrisKind.GlassShard));
    const isSlag: N = kindU.equal(uint(DebrisKind.MoltenSlag));
    const isSpark: N = kindU.equal(uint(DebrisKind.Spark));
    let localScale: N = vec3(pSize, pSize.mul(0.85), pSize.mul(0.75));
    localScale = select(isSlag, vec3(pSize.mul(1.15), pSize.mul(0.95), pSize.mul(0.95)), localScale);
    localScale = select(isSpark, vec3(pSize.mul(2.4), pSize.mul(0.55), pSize.mul(0.55)), localScale);

    const localPos: N = positionGeometry.mul(localScale);
    const rotPos: N = rotateByEuler(pRot, localPos);
    const rotNorm: N = normalize(rotateByEuler(pRot, normalGeometry));

    const speed: N = length(pVel);
    const velDir: N = select(speed.greaterThan(0.5), pVel.div(max(speed, float(0.5))), vec3(1, 0, 0));
    const sparkStreak: N = velDir.mul(positionGeometry.x.mul(min(speed.mul(0.018), float(0.45))));
    const worldPos: N = pPos.add(select(isSpark, rotPos.add(sparkStreak), rotPos));

    const vCol: N = varying(pCol);
    const vKindHeat: N = varying(vec2(kindF, heatF));
    const vWorldNorm: N = varying(rotNorm);

    const mat = new THREE.MeshStandardNodeMaterial();
    mat.positionNode = select(alive.and(isGlass.not()), worldPos, vec3(0, 0, -5000));
    mat.normalNode = transformNormalToView(normalize(vWorldNorm));

    const kCode: N = vKindHeat.x;
    const vHeat: N = vKindHeat.y;
    const fIsSlag: N = abs(kCode.sub(float(DebrisKind.MoltenSlag))).lessThan(0.3);
    const fIsSpark: N = abs(kCode.sub(float(DebrisKind.Spark))).lessThan(0.3);
    const fIsHot: N = fIsSlag.or(fIsSpark);

    const hotCol: N = mix(vec3(1.8, 0.25, 0.01), vec3(8.0, 5.2, 1.9), clamp(vHeat, 0.0, 1.0));
    const hotEmissive: N = hotCol
      .mul(select(fIsSpark, float(1.45), float(1.0)))
      .mul(smoothstep(0.02, 0.15, vHeat));

    mat.colorNode = select(fIsHot, vec3(0.12, 0.05, 0.03), vCol);
    mat.emissiveNode = select(fIsHot, hotEmissive, vec3(0, 0, 0));
    mat.roughnessNode = select(fIsHot, float(0.45), float(0.90));
    mat.metalnessNode = select(fIsSlag, float(0.35), float(0.0));

    const geom = buildDebrisShardGeometry();

    const mesh = new THREE.Mesh(geom, mat);
    mesh.frustumCulled = false;
    mesh.castShadow = false;
    mesh.receiveShadow = true;
    this.scene.add(mesh);
    this.debrisGeometry = geom;
    this.disposables.push(geom, mat);

    this.glassDebrisMesh = createGlassDebrisMesh(this.debrisNode, this.uSunDir, evaluateSkyColor, rotateByEuler);
    this.scene.add(this.glassDebrisMesh);
    this.disposables.push(this.glassDebrisMesh.geometry, this.glassDebrisMesh.material);
  }

  /** Zero-copy 16k GPU 3D fluid dust / fireball / black soot volumetric billboard pass with near-camera fade. */
  private setupFluidMesh(): void {
    const quad = new THREE.PlaneGeometry(2, 2);
    const geom = new THREE.InstancedBufferGeometry();
    geom.index = quad.index;
    geom.setAttribute('position', quad.getAttribute('position'));
    // Draw full ring buffer; dead/empty slots collapse in vertex shader.
    geom.instanceCount = this.maxFluidPuffs;

    this.fluidCloudTexture = buildTileableCloudTexture(128);

    const at = instanceIndex.mul(FLUID_PUFF_VEC4_COUNT);
    const posRad: N = this.puffNode.element(at);
    const velLife: N = this.puffNode.element(at.add(1));
    const ageDenTempLight: N = this.puffNode.element(at.add(2));
    const colMeta: N = this.puffNode.element(at.add(3));

    const pPos: N = posRad.xyz;
    const pRadiusRaw: N = posRad.w;
    const pLife: N = velLife.w;
    const pAge: N = ageDenTempLight.x;
    const pDensityRaw: N = ageDenTempLight.y;
    const pTemp: N = ageDenTempLight.z;
    const pSunLight: N = ageDenTempLight.w;
    const pCol: N = colMeta.xyz;
    const metaU: N = floatBitsToUint(colMeta.w);

    const kindU: N = bitAnd(metaU, uint(0x0f));
    const seedU: N = bitAnd(shiftRight(metaU, uint(8)), uint(0xff));
    const seedF: N = float(seedU).div(255.0);

    // Smooth near-camera fade (2.5m..9.0m) so flying through pyroclastic dust never blacks out the view.
    const toCamVec: N = cameraPosition.sub(pPos);
    const camDist: N = max(length(toCamVec), float(1e-3));
    const toCam: N = toCamVec.div(camDist);
    const nearFade: N = smoothstep(2.5, 9.0, camDist);

    const lifeFade: N = smoothstep(0.0, 0.85, pLife);
    const effDensity: N = clamp(pDensityRaw, 0.0, 1.0).mul(lifeFade);
    const pRadius: N = min(pRadiusRaw, float(5.5));

    const alive: N = pRadius
      .greaterThan(0.02)
      .and(pLife.greaterThan(0.02))
      .and(effDensity.greaterThan(0.015))
      .and(nearFade.greaterThan(0.01));

    const refUp: N = select(abs(toCam.z).lessThan(0.98), vec3(0, 0, 1), vec3(0, 1, 0));
    const right: N = normalize(cross(refUp, toCam));
    const up: N = cross(toCam, right);

    const rotAngle: N = seedF.mul(TWO_PI).add(pAge.mul(seedF.sub(0.5)).mul(0.75));
    const cR: N = cos(rotAngle);
    const sR: N = sin(rotAngle);
    const bRight: N = right.mul(cR).add(up.mul(sR));
    const bUp: N = up.mul(cR).sub(right.mul(sR));

    const worldPos: N = pPos
      .add(bRight.mul(positionGeometry.x.mul(pRadius)))
      .add(bUp.mul(positionGeometry.y.mul(pRadius)));

    const vUV: N = varying(positionGeometry.xy);
    const vCloud: N = varying(vec4(pAge, effDensity, pTemp, pSunLight));
    const vColSeed: N = varying(vec4(pCol, seedF));
    const vKindFade: N = varying(vec2(float(kindU), nearFade));

    const mat = new THREE.MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    mat.positionNode = select(alive, worldPos, vec3(0, 0, -5000));

    const vAge: N = vCloud.x;
    const vDensity: N = clamp(vCloud.y, 0.0, 1.0);
    const vTemp: N = clamp(vCloud.z, 0.0, 1.2);
    const vSunLight: N = clamp(vCloud.w, 0.25, 1.0);
    const vAlbedo: N = vColSeed.xyz;
    const vSeed: N = vColSeed.w;
    const vKind: N = vKindFade.x;
    const vNearFade: N = vKindFade.y;

    const isSootKind: N = abs(vKind.sub(float(FluidPuffKind.Soot))).lessThan(0.3);
    const isFireKind: N = abs(vKind.sub(float(FluidPuffKind.Fire))).lessThan(0.3);

    // Pre-baked 128x128 tileable FBM cloud lookup (fast 60 fps volumetric billow shading).
    const r: N = length(vUV);
    const uvNoise: N = vec2(
      vUV.x.mul(0.42).add(vSeed.mul(1.73)).add(vAge.mul(0.03)),
      vUV.y.mul(0.42).add(vSeed.mul(2.91)).sub(vAge.mul(0.06)),
    );
    const cloudSample: N = texture(this.fluidCloudTexture, uvNoise);
    const fbm: N = cloudSample.r;
    const detail: N = cloudSample.g;
    const billow: N = fbm.mul(0.68).add(detail.mul(0.32));

    const warpedR: N = r.add(float(0.47).sub(billow).mul(0.74));
    const cloudMask: N = smoothstep(0.95, 0.22, warpedR);

    const topLight: N = clamp(vUV.y.mul(0.32).add(0.72), 0.42, 1.12);
    const crevice: N = billow.mul(0.40).add(0.66);
    const rimScatter: N = smoothstep(0.26, 0.86, warpedR).mul(cloudMask).mul(vSunLight);

    // 1. Pyroclastic concrete dust
    const dustCol: N = vAlbedo
      .mul(vSunLight)
      .mul(topLight)
      .mul(crevice)
      .add(vec3(0.24, 0.17, 0.10).mul(rimScatter));

    // 2. Thick rolling black fuel soot
    const sootBase: N = hexVec3('#0e0e10');
    const sootCrest: N = vec3(0.055, 0.052, 0.058);
    const sootCol: N = mix(sootBase, sootCrest, billow.mul(vSunLight).mul(topLight));

    // 3. Fireball-to-soot blackbody ramp
    const flameCore: N = smoothstep(0.88, 0.10, warpedR.sub(detail.mul(0.16)));
    const tLocal: N = clamp(
      vTemp.mul(flameCore.mul(0.85).add(0.35)).mul(billow.mul(0.60).add(0.68)),
      0.0,
      1.25,
    );
    const sootToCrimson: N = mix(sootCol, vec3(2.1, 0.24, 0.015), smoothstep(0.06, 0.34, tLocal));
    const crimsonToOrange: N = mix(sootToCrimson, vec3(5.0, 1.38, 0.09), smoothstep(0.34, 0.68, tLocal));
    const orangeToCore: N = mix(crimsonToOrange, vec3(9.2, 6.8, 3.0), smoothstep(0.68, 1.08, tLocal));

    const fireMix: N = smoothstep(0.08, 0.20, vTemp);
    const smokeCol: N = select(isSootKind.or(isFireKind), sootCol, dustCol);
    const finalCol: N = mix(smokeCol, orangeToCore, fireMix);

    const baseOpacity: N = select(
      fireMix.greaterThan(0.25),
      float(0.88),
      select(isSootKind.or(isFireKind), float(0.72), float(0.62)),
    );
    const alpha: N = clamp(cloudMask.mul(vDensity).mul(vNearFade).mul(baseOpacity), 0.0, 0.92);

    mat.colorNode = finalCol;
    mat.opacityNode = alpha;
    mat.alphaTestNode = float(0.015);

    const mesh = new THREE.Mesh(geom, mat);
    mesh.frustumCulled = false;
    mesh.castShadow = false;
    mesh.receiveShadow = false;
    mesh.renderOrder = 5;
    this.scene.add(mesh);
    this.puffMesh = mesh;
    this.puffGeometry = geom;
    this.disposables.push(quad, geom, mat, this.fluidCloudTexture);
  }

  /** City-scale 3-Stage Instanced Glass Renderer (intact -> spiderweb cracks -> partial radial teeth -> broken). */
  private setupGlassMesh(): void {
    const quad = new THREE.PlaneGeometry(2, 2);
    const geom = new THREE.InstancedBufferGeometry();
    geom.index = quad.index;
    geom.setAttribute('position', quad.getAttribute('position'));
    geom.setAttribute('normal', quad.getAttribute('normal'));

    this.glassPosAttr = new THREE.InstancedBufferAttribute(new Float32Array(this.maxGlassPanes * 4), 4);
    this.glassRightAttr = new THREE.InstancedBufferAttribute(new Float32Array(this.maxGlassPanes * 4), 4);
    this.glassUpAttr = new THREE.InstancedBufferAttribute(new Float32Array(this.maxGlassPanes * 4), 4);
    this.glassFracAttr = new THREE.InstancedBufferAttribute(new Float32Array(this.maxGlassPanes * 4), 4);

    this.glassPosAttr.setUsage(THREE.DynamicDrawUsage);
    this.glassRightAttr.setUsage(THREE.DynamicDrawUsage);
    this.glassUpAttr.setUsage(THREE.DynamicDrawUsage);
    this.glassFracAttr.setUsage(THREE.DynamicDrawUsage);

    geom.setAttribute('aGlassPos', this.glassPosAttr);
    geom.setAttribute('aGlassRight', this.glassRightAttr);
    geom.setAttribute('aGlassUp', this.glassUpAttr);
    geom.setAttribute('aGlassFrac', this.glassFracAttr);
    geom.instanceCount = 0;

    const aPos: N = attribute('aGlassPos', 'vec4'); // xyz = center, w = halfWidth
    const aRight: N = attribute('aGlassRight', 'vec4'); // xyz = right, w = halfHeight
    const aUp: N = attribute('aGlassUp', 'vec4'); // xyz = up, w = stress
    const aFrac: N = attribute('aGlassFrac', 'vec4'); // x = impactU, y = impactV, z = sectorMask, w = seed

    const uCoord: N = positionGeometry.x;
    const vCoord: N = positionGeometry.y;
    const hasAnySector: N = aFrac.z.greaterThan(0.5);

    const worldPos: N = aPos.xyz
      .add(aRight.xyz.mul(uCoord.mul(aPos.w)))
      .add(aUp.xyz.mul(vCoord.mul(aRight.w)));
    const paneNormal: N = normalize(cross(aRight.xyz, aUp.xyz));

    const vUV: N = varying(vec2(uCoord, vCoord));
    const vNormal: N = varying(paneNormal);
    const vStress: N = varying(aUp.w);
    const vFrac: N = varying(aFrac);

    const mat = new THREE.MeshStandardNodeMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    mat.positionNode = select(hasAnySector, worldPos, vec3(0, 0, -5000));
    mat.normalNode = transformNormalToView(normalize(vNormal));

    const impactU: N = vFrac.x;
    const impactV: N = vFrac.y;
    const maskVal: N = vFrac.z;
    const seed: N = vFrac.w;
    const maskU: N = uint(floor(maskVal.add(0.5)));
    const isPartial: N = maskU.lessThan(uint(GLASS_ALL_SECTORS));

    const du: N = vUV.x.sub(impactU);
    const dv: N = vUV.y.sub(impactV);
    const dist: N = length(vec2(du, dv));
    const ang: N = atan(dv, du);
    const ang01: N = fract(ang.add(PI).div(TWO_PI));

    const toothJitter: N = sin(dist.mul(13.0).add(seed.mul(19.0))).mul(0.014);
    const sectorF: N = clamp(
      floor(fract(ang01.add(toothJitter)).mul(float(GLASS_SECTOR_COUNT))),
      0.0,
      float(GLASS_SECTOR_COUNT - 1),
    );
    const sectorU: N = uint(sectorF);
    const shiftedMask: N = shiftRight(maskU, sectorU);
    const sectorAlive: N = bitAnd(shiftedMask, uint(1)).notEqual(uint(0));

    const holeRad: N = float(0.18).add(sin(ang.mul(5.0).add(seed.mul(7.0))).mul(0.055));
    const inCenterHole: N = isPartial.and(dist.lessThan(holeRad));

    const edgeDist: N = max(abs(vUV.x), abs(vUV.y));
    const inMullion: N = edgeDist.greaterThan(0.935);
    const pixelVisible: N = inMullion.or(sectorAlive.and(inCenterHole.not()));

    // Thin, irregular fractures read as damaged edges against reflected glass.
    const branchCount: N = floor(seed.mul(6.0)).add(6.0);
    const crackAngle: N = ang01.add(seed.mul(0.34)).add(sin(dist.mul(11).add(seed.mul(19))).mul(0.014));
    const spokePhase: N = fract(crackAngle.mul(branchCount));
    const spokeDist: N = min(spokePhase, float(1).sub(spokePhase)).mul(dist.add(0.12));
    const spread: N = mix(float(0.55), float(1.08), seed).mul(vStress.mul(0.45).add(0.55));
    const radialCrack: N = float(1).sub(smoothstep(0.003, 0.014, spokeDist))
      .mul(float(1).sub(smoothstep(spread.mul(0.65), spread, dist)));

    const ringPhase: N = fract(dist.mul(seed.mul(2.0).add(3.3))
      .add(sin(ang.mul(5.0).add(seed.mul(13.0))).mul(0.18)));
    const ringDist: N = min(ringPhase, float(1).sub(ringPhase));
    const ringCrack: N = float(1).sub(smoothstep(0.009, 0.040, ringDist))
      .mul(smoothstep(0.10, 0.20, dist))
      .mul(float(1).sub(smoothstep(0.42, 0.68, dist)));

    const crackStrength: N = smoothstep(0.20, 0.89, vStress);
    const fractureEdge: N = select(
      isPartial.and(sectorAlive),
      float(1).sub(smoothstep(holeRad, holeRad.add(0.045), dist)).mul(0.8),
      float(0),
    );
    const crackMask: N = max(max(radialCrack, ringCrack.mul(0.68)).mul(crackStrength), fractureEdge);


    const frameMask: N = smoothstep(0.92, 0.96, edgeDist);
    const viewDir: N = normalize(positionWorld.sub(cameraPosition));
    const nrm: N = normalize(vNormal);
    const ndotv: N = clamp(abs(dot(viewDir.negate(), nrm)), 0.0, 1.0);
    const fresnel: N = pow(float(1.0).sub(ndotv), 4.0).mul(0.62).add(0.38);

    const wobble: N = vec3(
      mx_noise_float(vec3(seed.mul(7.3), vUV.x.mul(1.5), 0.3)),
      mx_noise_float(vec3(seed.mul(4.1), vUV.y.mul(1.5), 1.7)),
      0.0,
    ).mul(0.025);
    const reflDir: N = normalize(reflect(viewDir, nrm).add(wobble));
    const skyRefl: N = evaluateSkyColor(reflDir, this.uSunDir, false);
    const sunSpec: N = pow(max(dot(reflDir, this.uSunDir), 0.0), 64.0);

    const glassTint: N = vec3(0.56, 0.78, 0.88);
    const frameCol: N = vec3(0.055, 0.062, 0.070);
    const glassBodyCol: N = vec3(0.04, 0.09, 0.12);
    const crackGlint: N = vec3(0.11, 0.15, 0.19).mul(crackMask).mul(fresnel.mul(0.75).add(0.25));

    const glassEmissive: N = skyRefl
      .mul(glassTint)
      .mul(fresnel)
      .mul(0.78)
      .add(vec3(1.8, 1.65, 1.4).mul(sunSpec))
      .add(crackGlint)
      .mul(float(1.0).sub(frameMask));

    const baseOpacity: N = clamp(
      mix(float(0.36).add(fresnel.mul(0.40)).add(crackMask.mul(0.20)), float(0.96), frameMask),
      0.0,
      0.98,
    );

    mat.colorNode = mix(mix(glassBodyCol, vec3(0.40, 0.51, 0.57), crackMask.mul(0.65)), frameCol, frameMask);
    mat.emissiveNode = glassEmissive;
    mat.roughnessNode = mix(mix(float(0.06), float(0.38), crackMask), float(0.45), frameMask);
    mat.metalnessNode = mix(float(0.10), float(0.55), frameMask);
    mat.opacityNode = select(pixelVisible, baseOpacity, float(0.0));
    mat.alphaTestNode = float(0.05);

    const mesh = new THREE.Mesh(geom, mat);
    mesh.frustumCulled = false;
    mesh.castShadow = false;
    mesh.receiveShadow = true;
    mesh.renderOrder = 3;
    this.scene.add(mesh);
    this.glassGeometry = geom;
    this.disposables.push(quad, geom, mat);
  }

  /** Exposed rusted steel rebar cage instanced mesh (2 bent half-segments per exposed rod). */
  private setupRebarMesh(): void {
    const cyl = new THREE.CylinderGeometry(1, 1, 1, 6, 1);
    const mat = new THREE.MeshStandardNodeMaterial({
      roughness: 0.62,
      metalness: 0.68,
    });
    const rustNoise: N = mx_noise_float(positionWorld.mul(4.5)).mul(0.5).add(0.5);
    mat.colorNode = mix(hexVec3('#4a362c'), hexVec3('#6b422d'), rustNoise);

    const mesh = new THREE.InstancedMesh(cyl, mat, this.maxRebarHalves);
    mesh.count = 0;
    mesh.frustumCulled = false;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    this.scene.add(mesh);
    this.rebarMesh = mesh;
    this.disposables.push(cyl, mat);
  }

  /** Instanced additive glowing orange-red cooling thermal scars (up to 96 active). */
  private setupThermalScars(): void {
    const quad = new THREE.PlaneGeometry(2, 2);
    const geom = new THREE.InstancedBufferGeometry();
    geom.index = quad.index;
    geom.setAttribute('position', quad.getAttribute('position'));

    this.scarPosAttr = new THREE.InstancedBufferAttribute(new Float32Array(MAX_THERMAL_SCARS * 4), 4);
    this.scarRightAttr = new THREE.InstancedBufferAttribute(new Float32Array(MAX_THERMAL_SCARS * 4), 4);
    this.scarUpAttr = new THREE.InstancedBufferAttribute(new Float32Array(MAX_THERMAL_SCARS * 4), 4);

    this.scarPosAttr.setUsage(THREE.DynamicDrawUsage);
    this.scarRightAttr.setUsage(THREE.DynamicDrawUsage);
    this.scarUpAttr.setUsage(THREE.DynamicDrawUsage);

    geom.setAttribute('aScarPos', this.scarPosAttr); // xyz = pos, w = radius
    geom.setAttribute('aScarRight', this.scarRightAttr); // xyz = right, w = heat
    geom.setAttribute('aScarUp', this.scarUpAttr); // xyz = up, w = age
    geom.instanceCount = 0;

    const aPos: N = attribute('aScarPos', 'vec4');
    const aRight: N = attribute('aScarRight', 'vec4');
    const aUp: N = attribute('aScarUp', 'vec4');

    const worldPos: N = aPos.xyz
      .add(aRight.xyz.mul(positionGeometry.x.mul(aPos.w)))
      .add(aUp.xyz.mul(positionGeometry.y.mul(aPos.w)));

    const vUV: N = varying(positionGeometry.xy);
    const vHeatAge: N = varying(vec2(aRight.w, aUp.w));

    const mat = new THREE.MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
    });
    mat.positionNode = worldPos;

    const heat: N = clamp(vHeatAge.x, 0.0, 1.0);
    const noise: N = mx_noise_float(vec3(vUV.mul(3.8), vHeatAge.y.mul(0.5))).mul(0.22);
    const r: N = length(vUV).add(noise);
    const glowFalloff: N = smoothstep(1.0, 0.12, r);
    const coreFalloff: N = smoothstep(0.55, 0.0, r);

    const outerEmber: N = vec3(2.4, 0.28, 0.02);
    const hotOrange: N = vec3(4.5, 1.35, 0.12);
    const whiteCore: N = vec3(7.2, 5.2, 2.4);
    const col: N = mix(outerEmber, hotOrange, smoothstep(0.15, 0.75, heat)).add(
      whiteCore.mul(coreFalloff).mul(smoothstep(0.55, 1.0, heat)),
    );

    mat.colorNode = col.mul(glowFalloff).mul(heat);
    mat.opacityNode = glowFalloff.mul(heat);

    const mesh = new THREE.Mesh(geom, mat);
    mesh.frustumCulled = false;
    mesh.renderOrder = 6;
    this.scene.add(mesh);
    this.scarGeometry = geom;
    this.disposables.push(quad, geom, mat);
  }

  /**
   * Build the city-scale deformable ground mesh (256x256 over [-hfExtent, +hfExtent])
   * plus seamless desert skirt, procedurally shaded with desert sand/scrub, concrete
   * sidewalks & block pads, 2x2 asphalt street grid with crisp dashed lanes, parking
   * stripes, zebra crossings & stop bars, plus 3D crater subsoil & compacted rubble mounds.
   */
  private setupGround(
    hf: DeformableHeightfield,
    streets: WorldV2Streets,
    districtExtent: number,
  ): void {
    const { width, height, extent: hfExtent } = hf.config;
    const size = hfExtent * 2;
    const kerb = streets.width / 2;
    const streetReach = districtExtent + 46;

    const buildCitySurface = (includeDeformation: boolean) => {
      const p: N = positionWorld.xy;

      const broad: N = mx_noise_float(vec3(p.mul(0.012), 0.3)).mul(0.5).add(0.5);
      const mid: N = mx_fractal_noise_float(vec3(p.mul(0.09), 4.0), 3, 2, 0.5, 1).mul(0.5).add(0.5);
      const grit: N = mx_noise_float(vec3(p.mul(2.3), 9.0)).mul(0.5).add(0.5);

      // Desert sand + distant scrub outside city blocks
      const sand: N = mix(vec3(0.50, 0.31, 0.18), vec3(0.72, 0.50, 0.30), broad.mul(0.6).add(mid.mul(0.4))).mul(
        grit.mul(0.16).add(0.92),
      );
      const cell: N = fract(p.mul(0.23)).sub(0.5);
      const cellId: N = mx_noise_float(vec3(p.mul(0.23).floor(), 2.0));
      const outside: N = max(abs(p.x), abs(p.y)).sub(districtExtent);
      const scrub: N = smoothstep(0.16, 0.05, length(cell).add(cellId.mul(0.1)))
        .mul(step(0.42, cellId))
        .mul(smoothstep(8.0, 60.0, outside));

      // Paved city block pads & concrete sidewalks with 6m pour joints
      const pad: N = smoothstep(0.5, -0.5, outside.add(mx_noise_float(vec3(p.mul(0.6), 1.0)).mul(0.7)));
      const joint: N = min(abs(fract(p.x.div(6.0)).sub(0.5)), abs(fract(p.y.div(6.0)).sub(0.5))).mul(6.0);
      const padCol: N = vec3(0.56, 0.54, 0.50)
        .mul(grit.mul(0.10).add(0.93))
        .mul(mix(0.74, 1.0, smoothstep(0.02, 0.07, joint)))
        .mul(mid.mul(0.20).add(0.86));

      // Distance from nearest north-south (dx) and east-west (dy) street center lines
      let dx: N = float(1e6);
      for (const sx of streets.xs) {
        dx = min(dx, abs(p.x.sub(sx)));
      }
      let dy: N = float(1e6);
      for (const sy of streets.ys) {
        dy = min(dy, abs(p.y.sub(sy)));
      }

      const onX: N = step(dx, kerb).mul(step(abs(p.y), streetReach));
      const onY: N = step(dy, kerb).mul(step(abs(p.x), streetReach));
      const road: N = max(onX, onY);
      const junction: N = onX.mul(onY);
      const asphalt: N = vec3(0.105, 0.10, 0.098).mul(grit.mul(0.35).add(0.80)).mul(mid.mul(0.30).add(0.82));
      const deformation = includeDeformation ? buildDeformedGround(mix(padCol, asphalt, road), max(road, pad), grit) : undefined;
      const remainingPaint = deformation?.remainingPaint ?? 1;

      // Crisp road markings: dashed centerline, parking lane stripe, crosswalk zebra, stop bars
      const marks = (d: N, along: N, across: N, nearCross: N): N => {
        const centre: N = smoothstep(0.09, 0.05, d).mul(step(fract(along.div(9.0)), 0.4));
        const lane: N = smoothstep(0.08, 0.04, abs(d.sub(kerb - 2.5)));
        const clear: N = step(kerb + 4.6, nearCross);
        const zebra: N = step(kerb + 1.2, nearCross)
          .mul(step(nearCross, kerb + 3.8))
          .mul(step(fract(across.div(1.1)), 0.5))
          .mul(step(d, kerb - 0.5));
        const stop: N = smoothstep(0.22, 0.16, abs(nearCross.sub(kerb + 4.4))).mul(step(d, kerb - 0.5));
        return max(max(centre, lane).mul(clear), max(zebra, stop));
      };
      const paint: N = max(
        marks(dx, p.y, p.x, dy).mul(onX),
        marks(dy, p.x, p.y, dx).mul(onY),
      )
        .mul(float(1.0).sub(junction))
        .mul(grit.mul(0.5).add(0.5));

      // Pale concrete kerb edging along streets
      const kerbLine: N = max(
        smoothstep(0.16, 0.08, abs(dx.sub(kerb + 0.1))).mul(step(abs(p.y), districtExtent)),
        smoothstep(0.16, 0.08, abs(dy.sub(kerb + 0.1))).mul(step(abs(p.x), districtExtent)),
      ).mul(float(1.0).sub(road));

      let col: N = mix(sand, vec3(0.30, 0.23, 0.17), scrub.mul(0.8));
      col = mix(col, padCol, pad);
      col = mix(col, vec3(0.66, 0.64, 0.60), kerbLine.mul(pad).mul(remainingPaint));
      col = mix(col, mix(asphalt, vec3(0.64, 0.62, 0.54), paint.mul(remainingPaint)), road);

      let rough: N = mix(float(0.96), float(0.82), road);

      if (deformation) {
        col = mix(col, deformation.color, deformation.coverage);
        rough = mix(rough, float(0.97), deformation.coverage);
      }

      const mat = new THREE.MeshStandardNodeMaterial();
      mat.colorNode = col;
      mat.roughnessNode = rough;
      mat.metalnessNode = float(0.0);
      this.disposables.push(mat);
      return mat;
    };

    // Center deformable 256x256 heightfield mesh in XY (Z-up)
    const hfGeom = new THREE.PlaneGeometry(size, size, width - 1, height - 1);
    const posAttr = hfGeom.getAttribute('position') as THREE.BufferAttribute;
    posAttr.setUsage(THREE.DynamicDrawUsage);
    const normAttr = hfGeom.getAttribute('normal') as THREE.BufferAttribute;
    normAttr.setUsage(THREE.DynamicDrawUsage);

    const hfMat = buildCitySurface(true);
    const hfMesh = new THREE.Mesh(hfGeom, hfMat);
    hfMesh.receiveShadow = true;
    this.scene.add(hfMesh);
    this.hfGeometry = hfGeom;
    this.hfMesh = hfMesh;
    this.disposables.push(hfGeom);

    // Seamless outer desert + street-extension skirt with hollow cutout around [-hfExtent, +hfExtent]
    // so carved 3D craters never intersect a flat backdrop plane.
    // Split into a finely subdivided inner collar [hfExtent..midExtent] (~10 m quads around spawn & road
    // extensions to avoid GPU guard-band interpolation drift on huge near-camera quads) plus subdivided
    // outer desert strips [midExtent..11000].
    const skirtMat = buildCitySurface(false);
    const midExtent = Math.max(hfExtent + 68, streetReach + 48);
    const innerBand = midExtent - hfExtent;
    const innerCenter = hfExtent + innerBand / 2;
    const outer = 11000;
    const outerBand = outer - midExtent;
    const outerCenter = midExtent + outerBand / 2;

    const strips: [number, number, number, number, number, number][] = [
      // Inner collar [hfExtent..midExtent]
      [0, innerCenter, midExtent * 2, innerBand, 36, 8], // Inner North
      [0, -innerCenter, midExtent * 2, innerBand, 36, 8], // Inner South
      [-innerCenter, 0, innerBand, size, 8, 24], // Inner West
      [innerCenter, 0, innerBand, size, 8, 24], // Inner East
      // Outer desert skirt [midExtent..outer]
      [0, outerCenter, outer * 2, outerBand, 32, 16], // Outer North
      [0, -outerCenter, outer * 2, outerBand, 32, 16], // Outer South
      [-outerCenter, 0, outerBand, midExtent * 2, 16, 4], // Outer West
      [outerCenter, 0, outerBand, midExtent * 2, 16, 4], // Outer East
    ];
    for (const [cx, cy, w, h, segX, segY] of strips) {
      const stripGeo = new THREE.PlaneGeometry(w, h, segX, segY);
      const strip = new THREE.Mesh(stripGeo, skirtMat);
      strip.position.set(cx, cy, 0);
      strip.receiveShadow = true;
      this.scene.add(strip);
      this.disposables.push(stripGeo);
    }
  }

  setBodyCount(n: number): void {
    const clamped = Math.max(0, Math.min(n | 0, this.maxBodies));
    for (const geom of this.shapeGeometries) {
      geom.instanceCount = clamped;
    }
  }

  setDebrisCount(n: number): void {
    const instances = Math.max(0, Math.min(n | 0, this.maxDebris));
    if (this.debrisGeometry) this.debrisGeometry.instanceCount = instances;
    if (this.glassDebrisMesh) this.glassDebrisMesh.geometry.instanceCount = instances;
  }

  setFluidPuffCount(n: number): void {
    if (!this.puffGeometry) return;
    this.puffGeometry.instanceCount = Math.max(0, Math.min(n | 0, this.maxFluidPuffs));
  }

  /** Sync heightfield Z positions and surface normals whenever hf.version changes (zero-alloc hot path). */
  syncHeightfield(hf: DeformableHeightfield): void {
    if (!this.hfGeometry || hf.version === this.lastHfVersion) return;
    this.lastHfVersion = hf.version;

    const posAttr = this.hfGeometry.getAttribute('position') as THREE.BufferAttribute;
    const normAttr = this.hfGeometry.getAttribute('normal') as THREE.BufferAttribute;
    const posArr = posAttr.array as Float32Array;
    const normArr = normAttr.array as Float32Array;
    const count = posAttr.count;
    const { width: w, height: h } = hf.config;

    if (count === w * h) {
      const heights = hf.heights;
      const cellX = hf.cellSizeX;
      const cellY = hf.cellSizeY;
      for (let iy = 0; iy < h; iy++) {
        // PlaneGeometry row 0 is at +extent; heightfield row 0 is at -extent.
        const hy = h - 1 - iy;
        const hyD = hy > 0 ? hy - 1 : 0;
        const hyU = hy + 1 < h ? hy + 1 : h - 1;
        const spanY = (hyU - hyD) * cellY;
        const row = hy * w;
        const rowD = hyD * w;
        const rowU = hyU * w;
        const vRow = iy * w;

        for (let ix = 0; ix < w; ix++) {
          const i3 = (vRow + ix) * 3;
          const ixL = ix > 0 ? ix - 1 : 0;
          const ixR = ix + 1 < w ? ix + 1 : w - 1;
          const spanX = (ixR - ixL) * cellX;

          posArr[i3 + 2] = heights[row + ix];

          const dhdx = spanX > 0 ? (heights[row + ixR] - heights[row + ixL]) / spanX : 0;
          const dhdy = spanY > 0 ? (heights[rowU + ix] - heights[rowD + ix]) / spanY : 0;
          const invLen = 1 / Math.hypot(dhdx, dhdy, 1);
          normArr[i3 + 0] = -dhdx * invLen || 0;
          normArr[i3 + 1] = -dhdy * invLen || 0;
          normArr[i3 + 2] = invLen;
        }
      }
    } else {
      for (let i = 0; i < count; i++) {
        const i3 = i * 3;
        const x = posArr[i3];
        const y = posArr[i3 + 1];
        posArr[i3 + 2] = hf.sampleHeight(x, y);
        const n = hf.sampleNormal(x, y);
        normArr[i3 + 0] = n[0];
        normArr[i3 + 1] = n[1];
        normArr[i3 + 2] = n[2];
      }
    }

    posAttr.needsUpdate = true;
    normAttr.needsUpdate = true;
    this.hfGeometry.computeBoundingSphere();
  }

  /** Sync 3-stage glass panes across all 10 buildings (dirty-checked; optional version fast-path). */
  syncGlass(panes: readonly GlassPaneState[], version?: number): void {
    if (!this.glassGeometry) return;
    if (version !== undefined && version === this.lastGlassVersion) return;

    const count = Math.min(panes.length, this.maxGlassPanes);
    const posArr = this.glassPosAttr.array as Float32Array;
    const rightArr = this.glassRightAttr.array as Float32Array;
    const upArr = this.glassUpAttr.array as Float32Array;
    const fracArr = this.glassFracAttr.array as Float32Array;

    let dirty = count !== this.lastGlassCount;
    for (let i = 0; i < count; i++) {
      const p = panes[i];
      const o = i * 4;
      const mask = p.sectorMask & GLASS_ALL_SECTORS;
      const seed = glassPaneSeed(p);

      if (
        !dirty &&
        posArr[o + 0] === Math.fround(p.pos[0]) &&
        posArr[o + 1] === Math.fround(p.pos[1]) &&
        posArr[o + 2] === Math.fround(p.pos[2]) &&
        posArr[o + 3] === Math.fround(p.halfWidth) &&
        rightArr[o + 3] === Math.fround(p.halfHeight) &&
        upArr[o + 3] === Math.fround(p.stress) &&
        fracArr[o + 0] === Math.fround(p.impactU) &&
        fracArr[o + 1] === Math.fround(p.impactV) &&
        fracArr[o + 2] === mask
      ) {
        continue;
      }

      dirty = true;
      posArr[o + 0] = p.pos[0];
      posArr[o + 1] = p.pos[1];
      posArr[o + 2] = p.pos[2];
      posArr[o + 3] = p.halfWidth;

      rightArr[o + 0] = p.right[0];
      rightArr[o + 1] = p.right[1];
      rightArr[o + 2] = p.right[2];
      rightArr[o + 3] = p.halfHeight;

      upArr[o + 0] = p.up[0];
      upArr[o + 1] = p.up[1];
      upArr[o + 2] = p.up[2];
      upArr[o + 3] = p.stress;

      fracArr[o + 0] = p.impactU;
      fracArr[o + 1] = p.impactV;
      fracArr[o + 2] = mask;
      fracArr[o + 3] = seed;
    }

    if (version !== undefined) this.lastGlassVersion = version;
    if (!dirty) return;

    this.lastGlassCount = count;
    this.glassPosAttr.needsUpdate = true;
    this.glassRightAttr.needsUpdate = true;
    this.glassUpAttr.needsUpdate = true;
    this.glassFracAttr.needsUpdate = true;
    this.glassGeometry.instanceCount = count;
  }

  /** Sync supported exposed rebar across the district when its revision changes. */
  syncRebar(segments: readonly RebarSegment[], version: number): void {
    if (!this.rebarMesh || version === this.lastRebarVersion) return;
    this.lastRebarVersion = version;

    let written = 0;
    const writeRod = (
      ax: number,
      ay: number,
      az: number,
      bx: number,
      by: number,
      bz: number,
      radius: number,
    ) => {
      if (written >= this.maxRebarHalves) return;
      const dx = bx - ax;
      const dy = by - ay;
      const dz = bz - az;
      const len = Math.hypot(dx, dy, dz);
      if (len < 1e-4) return;

      this.tmpPos.set((ax + bx) * 0.5, (ay + by) * 0.5, (az + bz) * 0.5);
      this.tmpDir.set(dx / len, dy / len, dz / len);
      this.tmpQuat.setFromUnitVectors(UNIT_Y, this.tmpDir);
      const r = Math.max(0.024, radius * 1.25);
      this.tmpScale.set(r, len, r);
      this.tmpMat4.compose(this.tmpPos, this.tmpQuat, this.tmpScale);
      this.rebarMesh!.setMatrixAt(written++, this.tmpMat4);
    };

    for (let i = 0; i < segments.length && written < this.maxRebarHalves; i++) {
      const seg = segments[i];
      if (!seg.exposed) continue;
      const mx = (seg.a[0] + seg.b[0]) * 0.5 + seg.bendOffset[0];
      const my = (seg.a[1] + seg.b[1]) * 0.5 + seg.bendOffset[1];
      const mz = (seg.a[2] + seg.b[2]) * 0.5 + seg.bendOffset[2];
      writeRod(seg.a[0], seg.a[1], seg.a[2], mx, my, mz, seg.radius);
      writeRod(mx, my, mz, seg.b[0], seg.b[1], seg.b[2], seg.radius);
    }

    this.rebarMesh.count = written;
    this.rebarMesh.instanceMatrix.needsUpdate = true;
  }

  /** Sync glowing additive thermal scar decals (up to 96 active). */
  syncScars(scars: readonly ThermalScar[]): void {
    if (!this.scarGeometry) return;
    if (scars.length === 0 && this.scarGeometry.instanceCount === 0) return;

    const posArr = this.scarPosAttr.array as Float32Array;
    const rightArr = this.scarRightAttr.array as Float32Array;
    const upArr = this.scarUpAttr.array as Float32Array;

    let written = 0;
    for (let i = 0; i < scars.length && written < MAX_THERMAL_SCARS; i++) {
      const s = scars[i];
      if (s.heat <= 0.01 || s.radius <= 0.01) continue;

      const nx = s.normal[0];
      const ny = s.normal[1];
      const nz = s.normal[2];
      const nLen = Math.hypot(nx, ny, nz) || 1;
      const ux = nx / nLen;
      const uy = ny / nLen;
      const uz = nz / nLen;

      const refX = Math.abs(uz) < 0.9 ? 0 : 1;
      const refY = 0;
      const refZ = Math.abs(uz) < 0.9 ? 1 : 0;

      let rx = refY * uz - refZ * uy;
      let ry = refZ * ux - refX * uz;
      let rz = refX * uy - refY * ux;
      const rLen = Math.hypot(rx, ry, rz) || 1;
      rx /= rLen;
      ry /= rLen;
      rz /= rLen;

      const tx = uy * rz - uz * ry;
      const ty = uz * rx - ux * rz;
      const tz = ux * ry - uy * rx;

      const o = written * 4;
      posArr[o + 0] = s.pos[0] + ux * 0.035;
      posArr[o + 1] = s.pos[1] + uy * 0.035;
      posArr[o + 2] = s.pos[2] + uz * 0.035;
      posArr[o + 3] = s.radius;

      rightArr[o + 0] = rx;
      rightArr[o + 1] = ry;
      rightArr[o + 2] = rz;
      rightArr[o + 3] = s.heat;

      upArr[o + 0] = tx;
      upArr[o + 1] = ty;
      upArr[o + 2] = tz;
      upArr[o + 3] = s.age;

      written++;
    }

    this.scarPosAttr.needsUpdate = true;
    this.scarRightAttr.needsUpdate = true;
    this.scarUpAttr.needsUpdate = true;
    this.scarGeometry.instanceCount = written;
  }

  /** Update the 4 pooled dynamic explosion PointLights. */
  syncExplosionLights(lights: readonly ExplosionLightState[]): void {
    for (let i = 0; i < this.explosionLights.length; i++) {
      const pt = this.explosionLights[i];
      if (i < lights.length && lights[i].intensity > 0.01) {
        const src = lights[i];
        pt.position.set(src.pos[0], src.pos[1], src.pos[2]);
        pt.intensity = src.intensity * 18.0;
        pt.distance = Math.max(18, src.radius * 2.4);
        pt.color.setRGB(src.color[0], src.color[1], src.color[2]);
      } else {
        pt.intensity = 0;
        pt.position.set(0, 0, -100);
      }
    }
  }

  /** Toggle visibility of the fluid dust/fireball/soot mesh cleanly. */
  setDust(on: boolean): void {
    if (this.puffMesh) {
      this.puffMesh.visible = on;
    }
  }

  render(camera: THREE.Camera): void {
    this.dome.position.copy(camera.position);
    this.renderer.render(this.scene, camera);
  }

  resize(width: number, height: number): void {
    this.renderer.setSize(width, height, false);
  }

  dispose(): void {
    for (const pt of this.explosionLights) {
      this.scene.remove(pt);
    }
    this.explosionLights.length = 0;
    if (this.hfMesh) this.scene.remove(this.hfMesh);
    if (this.rebarMesh) this.scene.remove(this.rebarMesh);
    if (this.puffMesh) this.scene.remove(this.puffMesh);
    for (const d of this.disposables) {
      d.dispose();
    }
    this.disposables.length = 0;
    this.shapeGeometries = [];
    this.syncVehicles([]);
    this.vehicleMaterial = null;
    this.hfGeometry = null;
    this.debrisGeometry = null;
    if (this.glassDebrisMesh) this.scene.remove(this.glassDebrisMesh);
    this.glassDebrisMesh = null;
    this.puffGeometry = null;
    this.glassGeometry = null;
    this.scarGeometry = null;
    this.fluidCloudTexture = null;
    this.renderer.dispose();
  }
}
