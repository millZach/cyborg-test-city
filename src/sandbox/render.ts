// Zero-copy Three.js WebGPU renderer for the Milestone 1 + 2 + 3 + 4 AVBD Physics Sandbox.
// Owns the GPU body, 65k debris, and 16k 3D fluid puff StorageInstancedBufferAttributes
// (handed directly to GpuAvbdSolver, GpuDebrisSim, and GpuFluidSim), renders OBBs and Voronoi
// convex hulls directly from GPU memory via TSL (skipping BodyFlag.Parked, shading architectural
// materials, metallic multi-part cars, lamp posts, charred burnt wreckage, and blackbody heated
// steel), renders zero-copy 3D fluid dust/fireball/soot billowing clouds, dynamic explosion point
// lights, 3-stage spiderweb/splintering glass, exposed bent rebar cages, twin thermal cutting
// laser beams, cooling thermal scars, and the deformable heightfield.

import {
  abs,
  atan,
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
  normalView,
  normalize,
  PI,
  positionGeometry,
  positionViewDirection,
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
  attribute,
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
import { buildDeformedGround } from '../render/deformed-ground.ts';
import { buildVehicleMeshes, createVehicleEnvironment, VehicleSurface } from '../render/vehicle-meshes.ts';
import { createGlassDebrisMesh } from '../render/glass-debris.ts';

// TSL nodes have deeply nested generic types that obscure readable shader graphs.
// eslint-disable-next-line @typescript-eslint/no-explicit-any
type N = any;

export interface SandboxAdapterInfo {
  vendor: string;
  architecture: string;
  description: string;
  fallback: boolean;
}

const MAX_GLASS_PANES = 1024;
const MAX_REBAR_HALVES = 12288;
const MAX_THERMAL_SCARS = 64;
const MAX_EXPLOSION_LIGHTS = 4;

/** Sun direction (unit vector pointing toward the sun in Z-up world coordinates). */
const SUN_DIR = new THREE.Vector3(-0.68, -0.42, 0.60).normalize();
const HORIZON_COLOR = new THREE.Color(0.84, 0.68, 0.50);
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

/** Procedural desert sky radiance used by the sky dome, reflective glass, and glass shards. */
function evaluateSkyColor(dir: N, sunDir: N, includeSunDisc: boolean): N {
  const up: N = max(dir.z, 0);
  const sd: N = max(dot(dir, sunDir), 0);

  const low: N = mix(vec3(0.94, 0.75, 0.53), vec3(0.44, 0.64, 0.90), smoothstep(0.0, 0.18, up));
  let col: N = mix(low, vec3(0.11, 0.27, 0.62), smoothstep(0.12, 0.85, up))
    .add(vec3(1.0, 0.65, 0.34).mul(pow(sd, 6).mul(0.45)).mul(float(1).sub(up.mul(0.65))))
    .add(vec3(1.0, 0.88, 0.68).mul(pow(sd, 90).mul(1.2)));
  if (includeSunDisc) {
    col = col.add(vec3(1.0, 0.95, 0.84).mul(smoothstep(0.9996, 0.9999, dot(dir, sunDir)).mul(40)));
  }
  return mix(vec3(0.48, 0.36, 0.26), col, smoothstep(-0.04, 0.0, dir.z));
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
  // Irregular triangular bipyramid centered at origin: jagged angular concrete chips & sharp glass splinters.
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

export class SandboxRenderer {
  readonly canvas: HTMLCanvasElement;
  readonly renderer: THREE.WebGPURenderer;
  readonly scene = new THREE.Scene();
  readonly maxBodies: number;
  readonly maxDebris: number;
  readonly maxFluidPuffs: number;

  device!: GPUDevice;
  adapter: SandboxAdapterInfo = { vendor: '', architecture: '', description: '', fallback: false };
  bodiesAttr!: THREE.StorageInstancedBufferAttribute;
  bodyBuffer!: GPUBuffer;
  debrisAttr!: THREE.StorageInstancedBufferAttribute;
  debrisBuffer!: GPUBuffer;
  fluidAttr!: THREE.StorageInstancedBufferAttribute;
  fluidBuffer!: GPUBuffer;

  private bodyNode!: N;
  private debrisNode!: N;
  private fluidNode!: N;
  private readonly uSleepTint = uniform(0);
  private readonly uSunDir = uniform(SUN_DIR.clone());
  private sleepTintOn = false;
  private dome!: THREE.Mesh;
  private shapeGeometries: THREE.InstancedBufferGeometry[] = [];
  private vehicleMeshes: THREE.Mesh<THREE.InstancedBufferGeometry, THREE.MeshStandardNodeMaterial>[] = [];
  private vehicleMaterial: THREE.MeshStandardNodeMaterial | null = null;
  private debrisGeometry: THREE.InstancedBufferGeometry | null = null;
  private glassDebrisMesh: ReturnType<typeof createGlassDebrisMesh> | null = null;
  private fluidGeometry: THREE.InstancedBufferGeometry | null = null;
  private fluidCloudTexture: THREE.DataTexture | null = null;
  private readonly explosionLights: THREE.PointLight[] = [];
  private hfMesh: THREE.Mesh | null = null;
  private hfGeometry: THREE.PlaneGeometry | null = null;
  private lastHfVersion = -1;

  // Milestone 3: 3-Stage Glass instanced mesh
  private glassGeometry: THREE.InstancedBufferGeometry | null = null;
  private glassPosAttr!: THREE.InstancedBufferAttribute;
  private glassRightAttr!: THREE.InstancedBufferAttribute;
  private glassUpAttr!: THREE.InstancedBufferAttribute;
  private glassFracAttr!: THREE.InstancedBufferAttribute;
  private lastGlassVersion = -1;

  // Milestone 3: Exposed Rebar cage instanced mesh
  private rebarMesh: THREE.InstancedMesh | null = null;
  private lastRebarVersion = -1;
  private readonly tmpMat4 = new THREE.Matrix4();
  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpScale = new THREE.Vector3();
  private readonly tmpDir = new THREE.Vector3();

  // Milestone 3: Twin Thermal Eye Beams + Impact Flare
  private readonly beamGroup = new THREE.Group();
  private readonly beamLines: { core: THREE.Mesh; glow: THREE.Mesh }[] = [];
  private readonly beamOriginFlares: THREE.Mesh[] = [];
  private beamImpactCore!: THREE.Mesh;
  private beamImpactHalo!: THREE.Mesh;
  private readonly uBeamTime = uniform(0);
  private readonly uBeamPower = uniform(0);
  private readonly uBeamFar = uniform(1);
  private beamPower = 0;
  private beamTime = 0;

  // Milestone 3: Instanced additive cooling Thermal Scars
  private scarGeometry: THREE.InstancedBufferGeometry | null = null;
  private scarPosAttr!: THREE.InstancedBufferAttribute;
  private scarRightAttr!: THREE.InstancedBufferAttribute;
  private scarUpAttr!: THREE.InstancedBufferAttribute;

  constructor(
    canvas: HTMLCanvasElement,
    maxBodies: number,
    maxDebris = DEFAULT_MAX_DEBRIS,
    maxFluidPuffs = DEFAULT_MAX_FLUID_PUFFS,
  ) {
    this.canvas = canvas;
    this.maxBodies = maxBodies;
    this.maxDebris = maxDebris;
    this.maxFluidPuffs = maxFluidPuffs;

    this.renderer = new THREE.WebGPURenderer({
      canvas,
      antialias: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 0.85;

    this.scene.fog = new THREE.FogExp2(HORIZON_COLOR, 0.00055);
    this.setupLighting();
    this.setupSky();
    this.setupMesas();
  }

  async init(
    hulls: PackedHullLibrary,
    heightfield: DeformableHeightfield,
  ): Promise<{
    device: GPUDevice;
    bodyBuffer: GPUBuffer;
    debrisBuffer: GPUBuffer;
    fluidBuffer: GPUBuffer;
    adapter: SandboxAdapterInfo;
  }> {
    const gpu = navigator.gpu;
    if (!gpu) throw new Error('WebGPU is not available in this browser');

    const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No WebGPU adapter available');

    const info = adapter.info;
    this.adapter = {
      vendor: info?.vendor ?? '',
      architecture: info?.architecture ?? '',
      description: info?.description ?? '',
      fallback: Boolean(
        (adapter as unknown as { isFallbackAdapter?: boolean }).isFallbackAdapter ??
          (info as unknown as { isFallbackAdapter?: boolean })?.isFallbackAdapter,
      ),
    };

    const wantBytes = 1 << 30;
    (this.renderer.backend as N).parameters.requiredLimits = {
      maxStorageBufferBindingSize: Math.min(wantBytes, adapter.limits.maxStorageBufferBindingSize),
      maxBufferSize: Math.min(wantBytes, adapter.limits.maxBufferSize),
      maxStorageBuffersPerShaderStage: Math.min(16, adapter.limits.maxStorageBuffersPerShaderStage),
    };

    await this.renderer.init();
    const backend = this.renderer.backend as N;
    this.device = backend.device as GPUDevice;

    // 1. Zero-copy StorageInstancedBufferAttribute for rigid bodies (32 f32 = 8 vec4 per body).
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
    this.bodyBuffer = gpuBodyBuf;

    // 2. Zero-copy StorageInstancedBufferAttribute for 65k GPU debris (16 f32 = 4 vec4 per particle = 4 MB).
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
    this.debrisBuffer = gpuDebrisBuf;

    // 3. Zero-copy StorageInstancedBufferAttribute for 16k GPU 3D fluid puffs (16 f32 = 4 vec4 per puff = 1 MB).
    this.fluidAttr = new THREE.StorageInstancedBufferAttribute(
      new Float32Array(this.maxFluidPuffs * FLUID_PUFF_STRIDE_FLOATS),
      4,
    );
    this.fluidNode = storage(this.fluidAttr, 'vec4', this.maxFluidPuffs * FLUID_PUFF_VEC4_COUNT).toReadOnly();
    backend.createStorageAttribute(this.fluidAttr);
    const gpuFluidBuf = backend.get(this.fluidAttr)?.buffer as GPUBuffer | undefined;
    if (!gpuFluidBuf) {
      throw new Error('Three.js WebGPU backend failed to allocate GPU buffer for fluid puff storage attribute');
    }
    this.fluidBuffer = gpuFluidBuf;

    this.setupShapeMeshes(hulls);
    this.setupDebrisMesh();
    this.setupFluidMesh();
    this.setupGlassMesh();
    this.setupRebarMesh();
    this.setupThermalBeams();
    this.setupThermalScars();
    this.setupGround(heightfield);
    this.syncHeightfield(heightfield);

    return {
      device: this.device,
      bodyBuffer: this.bodyBuffer,
      debrisBuffer: this.debrisBuffer,
      fluidBuffer: this.fluidBuffer,
      adapter: this.adapter,
    };
  }

  private setupLighting(): void {
    const sun = new THREE.DirectionalLight(new THREE.Color(1.0, 0.84, 0.64), 3.3);
    sun.position.copy(SUN_DIR).multiplyScalar(170).add(new THREE.Vector3(0, 0, 18));
    sun.target.position.set(0, 0, 18);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    Object.assign(sun.shadow.camera, {
      left: -68,
      right: 68,
      top: 68,
      bottom: -68,
      near: 10,
      far: 360,
    });
    sun.shadow.bias = -0.00006;
    sun.shadow.normalBias = 0.012;

    const hemi = new THREE.HemisphereLight(
      new THREE.Color(0.55, 0.72, 0.98),
      new THREE.Color(0.48, 0.35, 0.23),
      0.75,
    );
    hemi.position.set(0, 0, 1);

    this.scene.add(sun, sun.target, hemi);

    // Milestone 4: Pool of 4 real-time dynamic explosion point lights (intensity 0 when idle).
    for (let i = 0; i < MAX_EXPLOSION_LIGHTS; i++) {
      const pt = new THREE.PointLight(0xff7b24, 0, 56, 2);
      pt.position.set(0, 0, -100);
      pt.castShadow = false;
      this.scene.add(pt);
      this.explosionLights.push(pt);
    }
  }

  private setupSky(): void {
    const dir = normalize(positionWorld.sub(cameraPosition));
    const skyMat = new THREE.MeshBasicNodeMaterial({
      side: THREE.BackSide,
      depthWrite: false,
      fog: false,
    });
    skyMat.colorNode = evaluateSkyColor(dir, this.uSunDir, true);

    this.dome = new THREE.Mesh(new THREE.SphereGeometry(6000, 40, 20), skyMat);
    this.dome.frustumCulled = false;
    this.dome.renderOrder = -10;
    this.scene.add(this.dome);
  }

  private setupMesas(): void {
    const rock = new THREE.MeshStandardNodeMaterial({ roughness: 1.0, metalness: 0.0 });
    const strata = mx_fractal_noise_float(
      vec3(positionWorld.xy.mul(0.004), positionWorld.z.mul(0.04)),
      3,
      2,
      0.5,
      1,
    )
      .mul(0.5)
      .add(0.5);
    rock.colorNode = mix(vec3(0.40, 0.25, 0.17), vec3(0.60, 0.42, 0.28), strata);

    const mesas: [number, number, number, number, number][] = [
      [1400, 3800, 2000, 750, 210],
      [-2100, 4400, 2800, 950, 280],
      [4200, 1200, 1100, 2100, 180],
      [-4500, 1800, 1200, 2000, 220],
      [2600, -4200, 2400, 1000, 190],
      [-3400, -3600, 2200, 1100, 240],
    ];
    for (const [x, y, w, d, h] of mesas) {
      const geo = new THREE.CylinderGeometry(0.72, 1.0, 1, 9, 1);
      geo.rotateX(Math.PI / 2);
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

    // Skip BodyFlag.Parked (2048u) so replaced Level-0 pieces vanish instantaneously in zero-copy vertex shader.
    const isParked: N = bitAnd(flagsU, uint(BodyFlag.Parked)).notEqual(uint(0));
    let match: N = shapeIdU.equal(uint(targetShapeId)).and(halfExtents.x.greaterThan(1e-5)).and(isParked.not());
    if (!vehicle) match = match.and(bitAnd(flagsU, uint(BodyFlag.Car)).equal(uint(0)));

    let localScaled: N = positionGeometry.mul(halfExtents);
    if (vehicle) {
      const restHalfZ: N = attribute('aVehicleRestHalfZ', 'float');
      localScaled = localScaled.add(vec3(0, 0, min(halfExtents.z.sub(restHalfZ), 0)));
    }
    const worldPos: N = rotateByQuat(quat, localScaled).add(pos);

    const localNormal: N = normalize(normalGeometry.div(max(halfExtents, vec3(1e-4))));
    const worldNormal: N = varying(rotateByQuat(quat, localNormal));

    const sleepingF: N = select(bitAnd(flagsU, uint(BodyFlag.Sleeping)).notEqual(uint(0)), float(1), float(0));
    const staticF: N = select(bitAnd(flagsU, uint(BodyFlag.Static)).notEqual(uint(0)), float(1), float(0));

    // Unpack 8-bit thermal heat (bits 16..23) and 4-bit paint/variant id (bits 24..27).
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

    // Classify architectural & M4 material directly from GPU BodyFlag bits (zero-copy):
    // 0 = default M1 rubble, 1 = Asphalt, 2 = Concrete, 3 = Core, 4 = Steel, 5 = Facade, 6 = Partition,
    // 7 = Prop (street lamp / sign steel), 8 = Car (multi-part vehicle)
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

    const vState: N = varying(vec4(sleepingF, staticF, matCode, shadeHash));
    const vThermal: N = varying(vec4(heatF, isFracChunkF, paintF, isBurntF));
    const vLocal: N = varying(localScaled);

    const material = new THREE.MeshStandardNodeMaterial();
    material.positionNode = select(match, worldPos, vec3(0, 0, -5000));
    material.normalNode = transformNormalToView(normalize(worldNormal));

    const isSleeping = vState.x.greaterThan(0.5);
    const isStatic = vState.y.greaterThan(0.5);
    const mCode = vState.z;
    const vHash = vState.w;
    const vHeat: N = vThermal.x;
    const vFracChunk: N = vThermal.y;
    const vPaint: N = vThermal.z;
    const vBurnt = vThermal.w.greaterThan(0.5);

    const isAsphalt = abs(mCode.sub(1.0)).lessThan(0.3);
    const isConcrete = abs(mCode.sub(2.0)).lessThan(0.3);
    const isCore = abs(mCode.sub(3.0)).lessThan(0.3);
    const isSteel = abs(mCode.sub(4.0)).lessThan(0.3);
    const isFacade = abs(mCode.sub(5.0)).lessThan(0.3);
    const isPartition = abs(mCode.sub(6.0)).lessThan(0.3);
    const isProp = abs(mCode.sub(7.0)).lessThan(0.3);
    const isCar = abs(mCode.sub(8.0)).lessThan(0.3);

    // Procedural aggregate & weathering in local chunk space so texture rolls with the body.
    const grit = mx_noise_float(vLocal.mul(6.0).add(vHash.mul(17.0))).mul(0.5).add(0.5);
    const cloud = mx_fractal_noise_float(vLocal.mul(1.7).add(vHash.mul(9.0)), 3, 2, 0.5, 1).mul(0.5).add(0.5);
    const grain = cloud.mul(0.24).add(0.84).mul(grit.mul(0.14).add(0.92));
    const fineGrain = cloud.mul(0.14).add(0.91).mul(grit.mul(0.10).add(0.95));

    // Milestone 1 default rubble / static fallback palette (flags without M2 material bits).
    const rubbleA = vec3(0.44, 0.41, 0.37);
    const rubbleB = vec3(0.64, 0.58, 0.49);
    const rubbleWarm = vec3(0.55, 0.44, 0.35);
    const rubbleBase = mix(mix(rubbleA, rubbleB, vHash), rubbleWarm, smoothstep(0.65, 0.95, vHash));
    const staticGrey = vec3(0.36, 0.37, 0.40).mul(grain);

    // Milestone 2 architectural palette (read straight from BodyFlag bits):
    const steelCol = mix(hexVec3('#3a434d'), hexVec3('#495461'), vHash.mul(0.6)).mul(grit.mul(0.14).add(0.93));
    const coreCol = hexVec3('#7d776e').mul(grain);
    const concreteSlabCol = mix(hexVec3('#a7a095'), hexVec3('#999287'), vHash.mul(0.45)).mul(fineGrain);
    const facadeCol = mix(hexVec3('#b89e7c'), hexVec3('#9c6f52'), smoothstep(0.15, 0.85, vHash)).mul(fineGrain);
    const partitionCol = hexVec3('#e2ddd3').mul(grit.mul(0.08).add(0.96));
    const asphaltCol = hexVec3('#2c2d30').mul(grit.mul(0.42).add(0.76));

    // Milestone 4 street props & multi-part car paint palette:
    const propCol = hexVec3('#4e5760').mul(grit.mul(0.14).add(0.92));
    const isCarWheel = isCar.and(vPaint.greaterThan(14.5));
    const surface: N = vehicle ? varying(attribute('aVehicleSurface', 'float')) : float(VehicleSurface.Paint);
    const isCarGlass: N = isCar.and(abs(surface.sub(VehicleSurface.Window)).lessThan(0.25));
    let carPaintCol: N = hexVec3('#b82424'); // 0: crimson red
    carPaintCol = select(abs(vPaint.sub(1.0)).lessThan(0.4), hexVec3('#2f557d'), carPaintCol); // 1: slate blue
    carPaintCol = select(abs(vPaint.sub(2.0)).lessThan(0.4), hexVec3('#b8bec7'), carPaintCol); // 2: metallic silver
    carPaintCol = select(abs(vPaint.sub(3.0)).lessThan(0.4), hexVec3('#d99e26'), carPaintCol); // 3: taxi ochre
    carPaintCol = select(abs(vPaint.sub(4.0)).lessThan(0.4), hexVec3('#e2dfd7'), carPaintCol); // 4: pearl white
    carPaintCol = select(abs(vPaint.sub(5.0)).lessThan(0.4), hexVec3('#2d3e36'), carPaintCol); // 5: forest charcoal
    const carTireCol = hexVec3('#36383b').mul(grit.mul(0.18).add(0.90));
    const carGlassCol = hexVec3('#213541');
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
      carCol = select(abs(surface.sub(VehicleSurface.Interior)).lessThan(0.25), hexVec3('#2d2a27'), carCol);
      carCol = select(abs(surface.sub(VehicleSurface.Plate)).lessThan(0.25), hexVec3('#dcd9cf'), carCol);

      const soot: N = smoothstep(0.19, 0.75, cloud);
      const scorchedPaint: N = mix(carCol, hexVec3('#353230'), soot.mul(0.19).add(0.79));
      const scorchedMaterials: N = carCol.mul(grit.mul(0.32).add(0.56));
      const isHardware: N = isHub.or(isMechanical).or(isUnderbody).or(isCarWheel).or(isTrim);
      burntCol = select(isHardware, scorchedMaterials, scorchedPaint);

      material.envMap = createVehicleEnvironment();
      material.envMapIntensity = 0.72;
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

    // Freshly fractured Voronoi sub-chunks expose rougher, slightly dusty interior concrete aggregate.
    const rawConcrete = naturalCol.mul(grit.mul(0.28).add(0.82)).add(vec3(0.04, 0.036, 0.03));
    naturalCol = mix(naturalCol, rawConcrete, vFracChunk.mul(0.55));
    naturalCol = select(vBurnt, burntCol, naturalCol);

    // Sleep / Stress-State overlay palette (T or 8 key / ?sleepTint=1):
    const awakeTint = mix(vec3(0.76, 0.34, 0.16), vec3(0.88, 0.49, 0.24), vHash).mul(grain);
    const sleepTint = mix(vec3(0.21, 0.34, 0.48), vec3(0.32, 0.46, 0.60), vHash).mul(grain);
    const standingOverlayCol = mix(staticGrey, naturalCol, float(0.18));
    const asphaltTint = select(
      isSleeping,
      vec3(0.055, 0.062, 0.078),
      vec3(0.13, 0.088, 0.068),
    ).mul(grit.mul(0.4).add(0.78));

    let stateCol: N = select(isSleeping, sleepTint, awakeTint);
    stateCol = select(isStatic, standingOverlayCol, stateCol);
    stateCol = select(isAsphalt, asphaltTint, stateCol);

    let rough: N = float(0.92);
    rough = select(isConcrete, float(0.88), rough);
    rough = select(isCore, float(0.90), rough);
    rough = select(isFacade, float(0.82), rough);
    rough = select(isPartition, float(0.94), rough);
    rough = select(isAsphalt, float(0.82), rough);
    rough = select(isSteel, mix(float(0.36), float(0.72), this.uSleepTint), rough);
    rough = select(isProp, mix(float(0.42), float(0.74), this.uSleepTint), rough);
    const carRough: N = select(isHub, float(0.38),
      select(isCarWheel, float(0.86), select(isCarGlass, float(0.12), float(0.34))));
    rough = select(isCar, mix(carRough, float(0.72), this.uSleepTint), rough);
    rough = mix(rough, float(0.95), vFracChunk.mul(0.5));
    const burntRough: N = vehicle ? select(isHub.or(isMechanical), float(0.60), float(0.85)) : float(0.88);
    rough = select(vBurnt, burntRough, rough);

    let metal: N = float(0.02);
    metal = select(isFacade, float(0.03), metal);
    metal = select(isPartition, float(0.0), metal);
    metal = select(isSteel, mix(float(0.48), float(0.10), this.uSleepTint), metal);
    metal = select(isProp, mix(float(0.62), float(0.10), this.uSleepTint), metal);
    const carMetal: N = select(isHub.or(isMechanical), float(0.42),
      select(isCarWheel.or(isCarGlass), float(0.02), float(0.14)));
    metal = select(isCar, mix(carMetal, float(0.08), this.uSleepTint), metal);
    const burntMetal: N = vehicle ? select(isHub.or(isMechanical), float(0.28), float(0.09)) : float(0.18);
    metal = select(vBurnt, burntMetal, metal);

    // Milestone 3 + 4: Vivid blackbody heated steel emissive glow + glowing charred ember rim on burnt cars.
    const heatOn: N = smoothstep(0.02, 0.08, vHeat);
    const cherryToOrange: N = mix(vec3(0.55, 0.02, 0.0), vec3(2.8, 0.48, 0.03), smoothstep(0.02, 0.48, vHeat));
    const orangeToYellow: N = mix(cherryToOrange, vec3(4.8, 1.85, 0.20), smoothstep(0.48, 0.84, vHeat));
    const whiteHotTip: N = mix(orangeToYellow, vec3(7.5, 5.4, 2.8), smoothstep(0.84, 1.0, vHeat));
    const heatMod: N = grit.mul(0.24).add(0.88);
    const rim: N = pow(float(1.0).sub(abs(dot(normalize(positionViewDirection), normalize(normalView)))), 2.2);
    const emberPattern: N = smoothstep(0.66, 0.91, cloud).mul(rim.mul(0.38).add(0.25));
    const burntEmber: N = vec3(0.48, 0.065, 0.005).mul(emberPattern).mul(heatOn).mul(vHeat.mul(0.85).add(0.15));
    const blackbodyEmissive: N = select(vBurnt, burntEmber, whiteHotTip.mul(heatOn).mul(heatMod)
      .mul(select(isCar, float(0.18), float(1))));

    material.colorNode = mix(naturalCol, stateCol, this.uSleepTint);
    material.emissiveNode = blackbodyEmissive;
    material.roughnessNode = rough;
    material.metalnessNode = metal;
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

    // Shapes 1..N: Voronoi Convex Hull templates
    for (const template of hulls.templates) {
      const hullGeom = buildFacetedHullGeometry(template);
      const hullMesh = new THREE.Mesh(hullGeom, this.createBodyMaterial(template.id));
      hullMesh.frustumCulled = false;
      hullMesh.castShadow = true;
      hullMesh.receiveShadow = true;
      this.scene.add(hullMesh);
      this.shapeGeometries.push(hullGeom);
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

  /** Milestone 3: Zero-copy 65k GPU secondary debris pass (chips, glass shards, molten slag, sparks). */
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
    const sparkStreak: N = velDir.mul(positionGeometry.x.mul(min(speed.mul(0.009), float(0.18))));
    const worldPos: N = pPos.add(select(isSpark, rotPos.mul(0.13).add(sparkStreak), rotPos));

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

    const hotCol: N = mix(vec3(1.8, 0.18, 0.008), vec3(7.2, 1.9, 0.19), clamp(vHeat, 0.0, 1.0));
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

    this.glassDebrisMesh = createGlassDebrisMesh(this.debrisNode, this.uSunDir, evaluateSkyColor, rotateByEuler);
    this.scene.add(this.glassDebrisMesh);
  }

  /** Milestone 4: Zero-copy 16k GPU 3D fluid dust / fireball / black soot volumetric billboard pass. */
  private setupFluidMesh(): void {
    // Layout matches src/physics/gpu/fluid-sim.ts (4 x vec4 = 16 floats = 64 bytes per puff):
    // vec4[0]: pos.xyz, radius (<= 0 = dead/hidden)
    // vec4[1]: vel.xyz, life (<= 0 = dead)
    // vec4[2]: age, density (0..1), fireTemp (0..1), sunLight (0.25..1.0)
    // vec4[3]: color.rgb (linear albedo), bitcast<f32>(kind4 | (seed8 << 8) | (grow8 << 16))
    const quad = new THREE.PlaneGeometry(2, 2);
    const geom = new THREE.InstancedBufferGeometry();
    geom.index = quad.index;
    geom.setAttribute('position', quad.getAttribute('position'));
    geom.instanceCount = 0;

    this.fluidCloudTexture = buildTileableCloudTexture(128);

    const at = instanceIndex.mul(FLUID_PUFF_VEC4_COUNT);
    const posRad: N = this.fluidNode.element(at);
    const velLife: N = this.fluidNode.element(at.add(1));
    const ageDenTempLight: N = this.fluidNode.element(at.add(2));
    const colMeta: N = this.fluidNode.element(at.add(3));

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

    // Distance fade near camera so flying/orbiting close to dust never blacks out the viewport.
    const toCamVec: N = cameraPosition.sub(pPos);
    const camDist: N = max(length(toCamVec), float(1e-3));
    const toCam: N = toCamVec.div(camDist);
    const nearFade: N = smoothstep(2.0, 8.0, camDist);

    // Smooth late-life fade + hard radius cap (<= 5.2 m) to keep fragment overdraw locked at 60 FPS.
    const lifeFade: N = smoothstep(0.0, 0.85, pLife);
    const effDensity: N = clamp(pDensityRaw, 0.0, 1.0).mul(lifeFade);
    const pRadius: N = min(pRadiusRaw, float(5.2));

    // Collapse dead, faded, or camera-clipped puffs to degenerate zero-area tris in vertex shader.
    const alive: N = pRadius
      .greaterThan(0.02)
      .and(pLife.greaterThan(0.02))
      .and(effDensity.greaterThan(0.015))
      .and(nearFade.greaterThan(0.01));

    // Camera-facing Z-up billboard basis with gentle per-puff swirl rotation.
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

    // Fast single-lookup pre-baked 128x128 tileable FBM cloud texture (~10x faster than per-pixel 3D FBM).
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

    // Volumetric shading illusion across billow crests & undersides + GPU directional sunLight.
    const topLight: N = clamp(vUV.y.mul(0.32).add(0.72), 0.42, 1.12);
    const crevice: N = billow.mul(0.40).add(0.66);
    const rimScatter: N = smoothstep(0.26, 0.86, warpedR).mul(cloudMask).mul(vSunLight);

    // 1. Pyroclastic concrete dust: sunlit sandy/concrete cloud with GPU self-shadowing + warm rim scatter.
    const dustCol: N = vAlbedo
      .mul(vSunLight)
      .mul(topLight)
      .mul(crevice)
      .add(vec3(0.24, 0.17, 0.10).mul(rimScatter));

    // 2. Thick rolling dark charcoal black soot (#0e0e10 base with subtle volumetric sunlit billow crests).
    const sootBase: N = hexVec3('#0e0e10');
    const sootCrest: N = vec3(0.055, 0.052, 0.058);
    const sootCol: N = mix(sootBase, sootCrest, billow.mul(vSunLight).mul(topLight));

    // 3. Fireball-to-Soot Blackbody Ramp: incandescent yellow-white core -> fiery orange-red -> rolling black soot.
    const flameCore: N = smoothstep(0.88, 0.10, warpedR.sub(detail.mul(0.16)));
    const tLocal: N = clamp(vTemp.mul(flameCore.mul(0.85).add(0.35)).mul(billow.mul(0.60).add(0.68)), 0.0, 1.25);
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
    this.fluidGeometry = geom;
  }

  /** Milestone 3: 3-Stage Instanced Glass Renderer (intact -> spiderweb cracks -> partial jagged teeth -> broken). */
  private setupGlassMesh(): void {
    const quad = new THREE.PlaneGeometry(2, 2);
    const geom = new THREE.InstancedBufferGeometry();
    geom.index = quad.index;
    geom.setAttribute('position', quad.getAttribute('position'));
    geom.setAttribute('normal', quad.getAttribute('normal'));

    this.glassPosAttr = new THREE.InstancedBufferAttribute(new Float32Array(MAX_GLASS_PANES * 4), 4);
    this.glassRightAttr = new THREE.InstancedBufferAttribute(new Float32Array(MAX_GLASS_PANES * 4), 4);
    this.glassUpAttr = new THREE.InstancedBufferAttribute(new Float32Array(MAX_GLASS_PANES * 4), 4);
    this.glassFracAttr = new THREE.InstancedBufferAttribute(new Float32Array(MAX_GLASS_PANES * 4), 4);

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

    const uCoord: N = positionGeometry.x; // [-1, +1]
    const vCoord: N = positionGeometry.y; // [-1, +1]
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

    // Sector mask evaluation around (impactU, impactV) -> 12 radial Voronoi sectors.
    const impactU: N = vFrac.x;
    const impactV: N = vFrac.y;
    const maskVal: N = vFrac.z;
    const seed: N = vFrac.w;
    const maskU: N = uint(floor(maskVal.add(0.5)));
    const isPartial: N = maskU.lessThan(uint(GLASS_ALL_SECTORS));

    const du: N = vUV.x.sub(impactU);
    const dv: N = vUV.y.sub(impactV);
    const dist: N = length(vec2(du, dv));
    const ang: N = atan(dv, du); // [-PI, PI]
    // Match HeroGlassSystem sectorIndexFromUV: norm = (atan2(dv, du) + PI) / (2 * PI)
    const ang01: N = fract(ang.add(PI).div(TWO_PI)); // [0, 1)

    // Slight jagged edge wobble so missing sectors leave razor-sharp triangular glass teeth.
    const toothJitter: N = sin(dist.mul(13.0).add(seed.mul(19.0))).mul(0.014);
    const sectorF: N = clamp(floor(fract(ang01.add(toothJitter)).mul(float(GLASS_SECTOR_COUNT))), 0.0, float(GLASS_SECTOR_COUNT - 1));
    const sectorU: N = uint(sectorF);
    const shiftedMask: N = shiftRight(maskU, sectorU);
    const sectorAlive: N = bitAnd(shiftedMask, uint(1)).notEqual(uint(0));

    // Punch a crisp jagged central hole around impact point on partial panes so teeth visibly point inward from frame.
    const holeRad: N = float(0.18).add(sin(ang.mul(5.0).add(seed.mul(7.0))).mul(0.055));
    const inCenterHole: N = isPartial.and(dist.lessThan(holeRad));

    // Keep thin outer aluminum mullion frame visible even around partial holes unless pane is fully broken.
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


    // Sky reflection + Fresnel highlight + sunlit spiderweb cracks.
    const frameMask: N = smoothstep(0.92, 0.96, edgeDist);
    const viewDir: N = normalize(positionWorld.sub(cameraPosition));
    const nrm: N = normalize(vNormal);
    const ndotv: N = abs(dot(viewDir.negate(), nrm));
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
  }

  /** Milestone 3: Exposed rusted steel rebar cage instanced mesh (2 bent half-segments per exposed rod). */
  private setupRebarMesh(): void {
    const cyl = new THREE.CylinderGeometry(1, 1, 1, 6, 1);
    const mat = new THREE.MeshStandardNodeMaterial({
      roughness: 0.62,
      metalness: 0.68,
    });
    const rustNoise: N = mx_noise_float(positionWorld.mul(4.5)).mul(0.5).add(0.5);
    mat.colorNode = mix(hexVec3('#4a362c'), hexVec3('#6b422d'), rustNoise);

    const mesh = new THREE.InstancedMesh(cyl, mat, MAX_REBAR_HALVES);
    mesh.count = 0;
    mesh.frustumCulled = false;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    this.scene.add(mesh);
    this.rebarMesh = mesh;
  }

  /** Milestone 3: Twin intense thermal cutting laser beams + blazing impact flare sphere. */
  private setupThermalBeams(): void {
    const tube = new THREE.CylinderGeometry(0.5, 0.5, 1, 12, 1, true).translate(0, 0.5, 0);
    const makeBeamMat = (color: THREE.Color, soft: number) => {
      const m = new THREE.MeshBasicNodeMaterial({
        transparent: true,
        depthWrite: false,
        fog: false,
        blending: THREE.AdditiveBlending,
        side: THREE.DoubleSide,
      });
      const facing: N = pow(abs(dot(normalView, positionViewDirection)), soft);
      const at: N = positionGeometry;
      const shimmer: N = sin(at.y.mul(120).sub(this.uBeamTime.mul(85))).mul(0.14).add(0.86);
      const wide: N = at.y.mul(this.uBeamFar.sub(1)).add(1);
      m.positionNode = vec3(at.x.mul(wide), at.y, at.z.mul(wide));
      m.colorNode = uniform(color).mul(this.uBeamPower).mul(shimmer);
      m.opacityNode = facing.mul(this.uBeamPower);
      return m;
    };

    const coreMat = makeBeamMat(new THREE.Color(7.5, 6.4, 5.2), 0.45);
    const glowMat = makeBeamMat(new THREE.Color(3.8, 0.52, 0.06), 1.35);

    const flareGeo = new THREE.SphereGeometry(1, 16, 12);
    const makeFlareMat = (color: THREE.Color, falloff: number) => {
      const m = new THREE.MeshBasicNodeMaterial({
        transparent: true,
        depthWrite: false,
        fog: false,
        blending: THREE.AdditiveBlending,
      });
      const rim: N = pow(abs(dot(normalView, positionViewDirection)), falloff);
      m.colorNode = uniform(color).mul(this.uBeamPower);
      m.opacityNode = rim.mul(this.uBeamPower);
      return m;
    };

    const eyeFlareMat = makeFlareMat(new THREE.Color(4.5, 1.4, 0.25), 1.6);
    const impactCoreMat = makeFlareMat(new THREE.Color(9.0, 7.6, 5.2), 0.7);
    const impactHaloMat = makeFlareMat(new THREE.Color(4.2, 0.75, 0.08), 2.1);

    for (let k = 0; k < 2; k++) {
      const core = new THREE.Mesh(tube, coreMat);
      const glow = new THREE.Mesh(tube, glowMat);
      for (const m of [core, glow]) {
        m.frustumCulled = false;
        m.renderOrder = 8;
        this.beamGroup.add(m);
      }
      this.beamLines.push({ core, glow });

      const originFlare = new THREE.Mesh(flareGeo, eyeFlareMat);
      originFlare.frustumCulled = false;
      originFlare.renderOrder = 9;
      this.beamOriginFlares.push(originFlare);
      this.beamGroup.add(originFlare);
    }

    this.beamImpactCore = new THREE.Mesh(flareGeo, impactCoreMat);
    this.beamImpactCore.frustumCulled = false;
    this.beamImpactCore.renderOrder = 9;

    this.beamImpactHalo = new THREE.Mesh(flareGeo, impactHaloMat);
    this.beamImpactHalo.frustumCulled = false;
    this.beamImpactHalo.renderOrder = 8;

    this.beamGroup.add(this.beamImpactCore, this.beamImpactHalo);
    this.beamGroup.visible = false;
    this.scene.add(this.beamGroup);
  }

  /** Milestone 3: Instanced additive glowing orange-red thermal scars on concrete/core/ground. */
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
  }

  private setupGround(hf: DeformableHeightfield): void {
    const { width, height, extent } = hf.config;
    const size = extent * 2;

    // Deformable center heightfield mesh in XY (Z-up).
    const hfGeom = new THREE.PlaneGeometry(size, size, width - 1, height - 1);
    const posAttr = hfGeom.getAttribute('position') as THREE.BufferAttribute;
    posAttr.setUsage(THREE.DynamicDrawUsage);
    const normAttr = hfGeom.getAttribute('normal') as THREE.BufferAttribute;
    normAttr.setUsage(THREE.DynamicDrawUsage);

    const p: N = positionWorld.xy;

    const broad = mx_noise_float(vec3(p.mul(0.018), 0.3)).mul(0.5).add(0.5);
    const mid = mx_fractal_noise_float(vec3(p.mul(0.14), 4.0), 3, 2, 0.5, 1).mul(0.5).add(0.5);
    const grit = mx_noise_float(vec3(p.mul(2.4), 9.0)).mul(0.5).add(0.5);

    // Desert sand outside the test pad
    const sand = mix(vec3(0.52, 0.34, 0.20), vec3(0.74, 0.54, 0.34), broad.mul(0.55).add(mid.mul(0.45))).mul(
      grit.mul(0.16).add(0.92),
    );

    // Dark asphalt test pad in the center ([-24, +24] m) with concrete apron & test-range markings
    const padDist = max(abs(p.x), abs(p.y));
    const ragged = mx_noise_float(vec3(p.mul(0.45), 2.1)).mul(0.8);
    const onApron = smoothstep(28.5, 27.2, padDist.add(ragged));
    const onPad = smoothstep(23.5, 22.8, padDist.add(ragged.mul(0.35)));

    const apronCol = vec3(0.53, 0.50, 0.45).mul(mid.mul(0.2).add(0.88)).mul(grit.mul(0.12).add(0.93));
    const asphaltCol = vec3(0.095, 0.095, 0.10).mul(grit.mul(0.35).add(0.80)).mul(mid.mul(0.28).add(0.84));
    const deformation = buildDeformedGround(mix(apronCol, asphaltCol, onPad), onApron, grit);

    // Crisp subtle range markings on the asphalt pad (crosshair + 10m target ring)
    const r = length(p);
    const ring10 = smoothstep(0.16, 0.06, abs(r.sub(10.0)));
    const ring20 = smoothstep(0.14, 0.05, abs(r.sub(20.0)));
    const axisLine = max(
      smoothstep(0.10, 0.04, abs(p.x)).mul(step(abs(p.y), 21.5)),
      smoothstep(0.10, 0.04, abs(p.y)).mul(step(abs(p.x), 21.5)),
    );
    const paintMask = max(max(ring10, ring20.mul(0.65)), axisLine.mul(0.55)).mul(onPad).mul(grit.mul(0.35).add(0.65));
    const padWithMarks = mix(asphaltCol, vec3(0.66, 0.58, 0.34), paintMask.mul(0.65).mul(deformation.remainingPaint));

    let groundCol: N = mix(sand, apronCol, onApron);
    groundCol = mix(groundCol, padWithMarks, onPad);
    groundCol = mix(groundCol, deformation.color, deformation.coverage);

    const hfMat = new THREE.MeshStandardNodeMaterial();
    hfMat.colorNode = groundCol;
    hfMat.roughnessNode = mix(mix(float(0.96), float(0.84), onPad), float(0.97), deformation.coverage);
    hfMat.metalnessNode = float(0.0);

    const hfMesh = new THREE.Mesh(hfGeom, hfMat);
    hfMesh.receiveShadow = true;
    this.scene.add(hfMesh);
    this.hfGeometry = hfGeom;
    this.hfMesh = hfMesh;

    // Outer flat desert skirt around [-extent, +extent] with a hollow cutout so craters never intersect it.
    const skirtMat = new THREE.MeshStandardNodeMaterial({ roughness: 0.97, metalness: 0.0 });
    skirtMat.colorNode = sand;

    const outer = 6000;
    const sideLen = outer - extent;
    const sideCenter = extent + sideLen / 2;
    const strips: [number, number, number, number][] = [
      [0, sideCenter, outer * 2, sideLen], // North
      [0, -sideCenter, outer * 2, sideLen], // South
      [-sideCenter, 0, sideLen, size], // West
      [sideCenter, 0, sideLen, size], // East
    ];
    for (const [cx, cy, w, h] of strips) {
      const strip = new THREE.Mesh(new THREE.PlaneGeometry(w, h), skirtMat);
      strip.position.set(cx, cy, 0);
      strip.receiveShadow = true;
      this.scene.add(strip);
    }
  }

  /** Sync heightfield Z positions and normals when hf.version changes. Returns true if updated. */
  syncHeightfield(hf: DeformableHeightfield): boolean {
    if (!this.hfGeometry || hf.version === this.lastHfVersion) return false;
    this.lastHfVersion = hf.version;

    const posAttr = this.hfGeometry.getAttribute('position') as THREE.BufferAttribute;
    const normAttr = this.hfGeometry.getAttribute('normal') as THREE.BufferAttribute;
    const posArr = posAttr.array as Float32Array;
    const normArr = normAttr.array as Float32Array;
    const count = posAttr.count;

    for (let i = 0; i < count; i++) {
      const i3 = i * 3;
      const x = posArr[i3];
      const y = posArr[i3 + 1];
      posArr[i3 + 2] = hf.sampleHeight(x, y);
      const n = hf.sampleNormal(x, y);
      normArr[i3] = n[0];
      normArr[i3 + 1] = n[1];
      normArr[i3 + 2] = n[2];
    }

    posAttr.needsUpdate = true;
    normAttr.needsUpdate = true;
    this.hfGeometry.computeBoundingSphere();
    return true;
  }

  /** Sync 3-stage glass instance attributes whenever glass.version bumps. */
  syncGlass(panes: readonly GlassPaneState[], version: number): void {
    if (!this.glassGeometry || version === this.lastGlassVersion) return;
    this.lastGlassVersion = version;

    const count = Math.min(panes.length, MAX_GLASS_PANES);
    const posArr = this.glassPosAttr.array as Float32Array;
    const rightArr = this.glassRightAttr.array as Float32Array;
    const upArr = this.glassUpAttr.array as Float32Array;
    const fracArr = this.glassFracAttr.array as Float32Array;

    for (let i = 0; i < count; i++) {
      const p = panes[i];
      const o = i * 4;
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
      fracArr[o + 2] = p.sectorMask & GLASS_ALL_SECTORS;
      fracArr[o + 3] = glassPaneSeed(p);
    }

    this.glassPosAttr.needsUpdate = true;
    this.glassRightAttr.needsUpdate = true;
    this.glassUpAttr.needsUpdate = true;
    this.glassFracAttr.needsUpdate = true;
    this.glassGeometry.instanceCount = count;
  }

  clearGlass(): void {
    if (this.glassGeometry) {
      this.glassGeometry.instanceCount = 0;
    }
    this.lastGlassVersion = -1;
  }

  /** Sync exposed rebar cage segments (2 bent half-segments per exposed rod) when rebar.version changes. */
  syncRebar(segments: readonly RebarSegment[], version: number): void {
    if (!this.rebarMesh || version === this.lastRebarVersion) return;
    this.lastRebarVersion = version;

    let written = 0;
    const writeRod = (ax: number, ay: number, az: number, bx: number, by: number, bz: number, radius: number) => {
      if (written >= MAX_REBAR_HALVES) return;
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

    for (let i = 0; i < segments.length && written < MAX_REBAR_HALVES; i++) {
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

  clearRebar(): void {
    if (this.rebarMesh) {
      this.rebarMesh.count = 0;
    }
    this.lastRebarVersion = -1;
  }

  /** Update twin thermal cutting laser beams & bright impact flare sphere. */
  updateThermalBeam(
    active: boolean,
    origins: [Vec3, Vec3] | null,
    hitPoint: Vec3 | null,
    dt: number,
  ): void {
    this.beamTime += dt;
    this.uBeamTime.value = this.beamTime;

    const isFiring = active && origins !== null && hitPoint !== null;
    this.beamPower = Math.max(0, Math.min(1, this.beamPower + (isFiring ? dt / 0.04 : -dt / 0.08)));
    this.uBeamPower.value = this.beamPower;

    if (this.beamPower <= 0.001) {
      this.beamGroup.visible = false;
      return;
    }

    this.beamGroup.visible = true;
    if (!origins || !hitPoint) return;

    const flicker = 1 + 0.10 * Math.sin(this.beamTime * 87) + 0.06 * Math.sin(this.beamTime * 143);
    const to = new THREE.Vector3(hitPoint[0], hitPoint[1], hitPoint[2]);
    let reach = 1;

    for (let k = 0; k < 2; k++) {
      const from = new THREE.Vector3(origins[k][0], origins[k][1], origins[k][2]);
      const d = to.clone().sub(from);
      const len = Math.max(0.05, d.length());
      if (k === 0) reach = len;
      const q = new THREE.Quaternion().setFromUnitVectors(UNIT_Y, d.divideScalar(len));

      const pair = this.beamLines[k];
      pair.core.position.copy(from);
      pair.core.quaternion.copy(q);
      pair.core.scale.set(0.11, len, 0.11);

      pair.glow.position.copy(from);
      pair.glow.quaternion.copy(q);
      pair.glow.scale.set(0.62 * flicker, len, 0.62 * flicker);

      const eyeFlare = this.beamOriginFlares[k];
      eyeFlare.position.copy(from);
      eyeFlare.scale.setScalar(Math.max(0.01, 0.26 * this.beamPower * flicker));
    }

    this.uBeamFar.value = 1 + reach * 0.02;

    // Pull impact flare slightly back toward beam origin so building face doesn't bisect it.
    const backDir = new THREE.Vector3(origins[0][0] - hitPoint[0], origins[0][1] - hitPoint[1], origins[0][2] - hitPoint[2]);
    const backLen = backDir.length();
    if (backLen > 1e-4) backDir.multiplyScalar(Math.min(0.35, backLen * 0.25) / backLen);
    const flarePos = to.clone().add(backDir);

    this.beamImpactCore.position.copy(flarePos);
    this.beamImpactCore.scale.setScalar(Math.max(0.01, (0.48 + reach * 0.008) * this.beamPower * flicker));

    this.beamImpactHalo.position.copy(flarePos);
    this.beamImpactHalo.scale.setScalar(Math.max(0.01, (1.45 + reach * 0.02) * this.beamPower * (0.9 + 0.2 * flicker)));
  }

  /** Sync glowing additive thermal scar decals on concrete/core/ground. */
  syncThermalScars(scars: readonly ThermalScar[]): void {
    if (!this.scarGeometry) return;
    const posArr = this.scarPosAttr.array as Float32Array;
    const rightArr = this.scarRightAttr.array as Float32Array;
    const upArr = this.scarUpAttr.array as Float32Array;

    let written = 0;
    for (let i = 0; i < scars.length && written < MAX_THERMAL_SCARS; i++) {
      const s = scars[i];
      if (s.heat <= 0.01 || s.radius <= 0.01) continue;

      // Orthonormal tangent basis (right, up) perpendicular to scar.normal.
      const nx = s.normal[0];
      const ny = s.normal[1];
      const nz = s.normal[2];
      const nLen = Math.hypot(nx, ny, nz) || 1;
      const ux = nx / nLen;
      const uy = ny / nLen;
      const uz = nz / nLen;

      // Pick reference axis not parallel to normal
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
      // Offset 0.035m along surface normal to prevent z-fighting.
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

  setBodyCount(count: number): void {
    const clamped = Math.max(0, Math.min(count, this.maxBodies));
    for (const geom of this.shapeGeometries) {
      geom.instanceCount = clamped;
    }
  }

  setDebrisCount(count: number): void {
    const instances = Math.max(0, Math.min(count, this.maxDebris));
    if (this.debrisGeometry) this.debrisGeometry.instanceCount = instances;
    if (this.glassDebrisMesh) this.glassDebrisMesh.geometry.instanceCount = instances;
  }

  setFluidPuffCount(count: number): void {
    if (!this.fluidGeometry) return;
    this.fluidGeometry.instanceCount = Math.max(0, Math.min(count, this.maxFluidPuffs));
  }

  /** Milestone 4: Update pooled dynamic explosion PointLights from OccludedBlastManager. */
  syncExplosionLights(lights: readonly ExplosionLightState[]): void {
    for (let i = 0; i < this.explosionLights.length; i++) {
      const pt = this.explosionLights[i];
      if (i < lights.length && lights[i].intensity > 0.01) {
        const src = lights[i];
        pt.position.set(src.pos[0], src.pos[1], src.pos[2]);
        // Scale physical decay=2 point light so fireballs dramatically illuminate nearby walls & asphalt.
        pt.intensity = src.intensity * 18.0;
        pt.distance = Math.max(18, src.radius * 2.4);
        pt.color.setRGB(src.color[0], src.color[1], src.color[2]);
      } else {
        pt.intensity = 0;
        pt.position.set(0, 0, -100);
      }
    }
  }

  setSleepTint(on: boolean): void {
    this.sleepTintOn = on;
    this.uSleepTint.value = on ? 1 : 0;
  }

  getSleepTint(): boolean {
    return this.sleepTintOn;
  }

  resize(width: number, height: number): void {
    this.renderer.setSize(width, height, false);
  }

  render(camera: THREE.Camera): void {
    this.dome.position.copy(camera.position);
    this.renderer.render(this.scene, camera);
  }

  destroy(): void {
    if (this.hfMesh) {
      this.scene.remove(this.hfMesh);
    }
    this.hfGeometry?.dispose();
    for (const g of this.shapeGeometries) g.dispose();
    this.syncVehicles([]);
    this.vehicleMaterial?.envMap?.dispose();
    this.vehicleMaterial?.dispose();
    this.vehicleMaterial = null;
    this.debrisGeometry?.dispose();
    if (this.glassDebrisMesh) {
      this.scene.remove(this.glassDebrisMesh);
      this.glassDebrisMesh.geometry.dispose();
      this.glassDebrisMesh.material.dispose();
      this.glassDebrisMesh = null;
    }
    this.fluidGeometry?.dispose();
    this.fluidCloudTexture?.dispose();
    this.glassGeometry?.dispose();
    this.scarGeometry?.dispose();
    for (const pt of this.explosionLights) {
      this.scene.remove(pt);
    }
    if (this.rebarMesh) {
      this.rebarMesh.geometry.dispose();
      this.scene.remove(this.rebarMesh);
    }
    this.scene.remove(this.beamGroup);
    this.renderer.dispose();
  }
}
