// Full-City Zero-Copy WebGPU Renderer for WorldV2 (Milestone 5).
// Owns the Three.js WebGPU scene, renderer, and zero-copy StorageInstancedBufferAttributes
// for the district's rigid bodies (OBBs + 12 faceted Voronoi convex hulls), 65,536 secondary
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
  materialOpacity,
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
  wgslFn,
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
  type BodySpawn,
  type ConvexHullTemplate,
  type ExplosionLightState,
  type GlassPaneState,
  type PackedHullLibrary,
  type RebarSegment,
  type ThermalScar,
  type Vec3,
} from '../physics/types.ts';
import { buildDeformedGround } from './deformed-ground.ts';
import {
  createDigitAtlas,
  stencilBodyInk,
  stencilFaces,
  onStencilPlane,
  type NumberedBuilding,
  type StencilFace,
} from './stencil-digits.ts';
import { buildVehicleMeshes, createVehicleEnvironment, VehicleSurface } from './vehicle-meshes.ts';
import { createGlassDebrisMesh } from './glass-debris.ts';
import { ReflectionBuildings } from './reflection-buildings.ts';
import reflectedFacadeSource from './reflected-facade.wgsl?raw';
import type { Building } from '../world/types.ts';
import type { WorldGlow } from '../world/api.ts';
import { loadFragments, loadKit } from './building-kit-glb.ts';
import { pickGlassTowers } from './glass-towers.ts';
import { FILL_INTENSITY, GROUND_BOUNCE, skyColor, SKY_FILL, SUN_COLOR, SUN_DIR, SUN_INTENSITY } from './golden-hour.ts';
import { detailDrawnNode, KitFragmentMeshes, KitMeshes, type KitBuildingSource } from './kit-meshes.ts';
import { KitCutMeshes, type CutHalfDraw } from './kit-cut-meshes.ts';
import { MeltMarks } from './melt-marks.ts';
import type { MeltMark } from '../destruction/melt-cut.ts';
import { buildKitHullLibrary } from '../destruction/kit-fragments.ts';
import { AO_PREPASS_SKIP, createPostPipeline, hazeAt, type PostPipeline } from './post-pipeline.ts';
import { boxProject, loadScannedTextures, precastToneNode, toneGrey, toneKeepHue, triplanar, type ScannedTextures } from './scanned-textures.ts';
import { rotateByQuat, stencilInkNode } from './tsl-helpers.ts';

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
  reflectionBuildings?: readonly Building[];
  /** Centres [x, y] of the open parking-lot blocks (44 m square): painted as asphalt with bays. */
  parkingLots?: readonly (readonly [number, number])[];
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

const UNIT_Y = new THREE.Vector3(0, 1, 0);

/** Convert an sRGB hex color into a TSL linear-RGB vec3 matching Three.js color management. */
function hexVec3(hex: string): N {
  const c = new THREE.Color(hex);
  return vec3(c.r, c.g, c.b);
}

/**
 * The sun's shadow box for a district `extent` metres to each side: it holds every corner of the
 * city's volume (the apron, and up past the 20-storey limit) from any roll of the shadow camera,
 * and uses a 4096 map where 2048 would make texels coarser than the 3x3 core's 0.15 m.
 */
export function fitSunShadow(sunDir: THREE.Vector3, extent: number): {
  position: THREE.Vector3;
  target: THREE.Vector3;
  mapSize: number;
  frustum: { left: number; right: number; top: number; bottom: number; near: number; far: number };
} {
  const d = sunDir.clone().normalize();
  const target = new THREE.Vector3(0, 0, 20);
  const reach = extent + 6;
  let radius = 0;
  let minAlong = Infinity;
  let maxAlong = -Infinity;
  const p = new THREE.Vector3();
  for (const x of [-reach, reach]) {
    for (const y of [-reach, reach]) {
      for (const z of [0, 76]) {
        p.set(x, y, z).sub(target);
        const along = p.dot(d);
        minAlong = Math.min(minAlong, along);
        maxAlong = Math.max(maxAlong, along);
        radius = Math.max(radius, Math.sqrt(Math.max(0, p.lengthSq() - along * along)));
      }
    }
  }
  const half = Math.ceil(radius + 8);
  const dist = maxAlong + 40;
  const mapSize = (2 * half) / 2048 > 0.16 ? 4096 : 2048;
  return {
    position: target.clone().addScaledVector(d, dist),
    target,
    mapSize,
    frustum: { left: -half, right: half, top: half, bottom: -half, near: Math.max(1, dist - maxAlong - 10), far: dist - minAlong + 10 },
  };
}

/** What the renderer needs to paint each building's test-article number; world-v2.ts passes its DistrictV2Data. */
export interface BuildingNumberSource {
  district: { buildings: readonly NumberedBuilding[] };
  /** Each building's body range, archetype and pieces (the kit, and which are glass towers). */
  buildings: readonly KitBuildingSource[];
  bodies: readonly BodySpawn[];
  /** The district's seed: the glass towers are chosen from it (glass-towers.ts). */
  seed: number;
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

/** Build the 12-facet chip geometry for the 65k GPU debris pass (chips, gravel, slag and sparks; glass has its own). */
function buildDebrisShardGeometry(): THREE.InstancedBufferGeometry {
  // A broken-concrete chip: an irregular faceted lump (a hexagonal bipyramid, its equator jittered
  // in radius and height, its apexes off centre), 12 flat facets that catch the light differently.
  // The former 5-point shard read as flat paper triangles against pale precast.
  const ring: [number, number, number][] = [[1.0, 0.0, 0.08], [0.78, 0.95, -0.1], [-0.42, 0.98, 0.14], [-1.0, 0.1, -0.06], [-0.55, -0.9, 0.12], [0.5, -0.92, -0.12]];
  const pts: Vec3[] = [
    ...ring.map(([x, y, z]) => [x * 0.92, y * 0.8, z] as Vec3),
    [0.14, -0.08, 0.86],
    [-0.12, 0.1, -0.8],
  ];
  const tris: [number, number, number][] = [];
  for (let i = 0; i < 6; i++) {
    const j = (i + 1) % 6;
    tris.push([i, j, 6]);
    tris.push([j, i, 7]);
  }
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
  readonly sun: THREE.Vector3 = SUN_DIR.clone();
  private glowApi: WorldGlow | null = null;

  /** api.ts World.glow: the post pipeline's glow pass, after the smoke (post-pipeline.ts, step 6). */
  get glow(): WorldGlow {
    return (this.glowApi ??= {
      scene: this.post.glow,
      occlude: (material: THREE.Material) => {
        const m = material as THREE.NodeMaterial;
        const opacity: N = m.opacityNode ?? materialOpacity;
        m.opacityNode = opacity.mul(this.post.inFrontOfScene);
        m.needsUpdate = true;
      },
    });
  }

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

  private readonly uSunDir = uniform(SUN_DIR.clone());
  private bodiesAttr!: THREE.StorageInstancedBufferAttribute;
  /**
   * Per body: the thin axis (0 x, 1 y, 2 z, in its own frame) of the piece a fracture chunk broke
   * from, or 3 where it is not known (setChunkParents). fracture.ts cuts a piece across its two long
   * axes in the piece's own frame, so a chunk face along this axis is the parent's finished surface.
   */
  private chunkThinAttr!: THREE.StorageInstancedBufferAttribute;
  private chunkThinNode!: N;
  /** The district's spawn bodies (their rest half extents give a chunk's parent's thin axis). */
  private restBodies: readonly BodySpawn[] = [];
  private debrisAttr!: THREE.StorageInstancedBufferAttribute;
  private puffAttr!: THREE.StorageInstancedBufferAttribute;
  private bodyNode!: N;
  private debrisNode!: N;
  private puffNode!: N;

  private dome!: THREE.Mesh;
  private readonly disposables: Array<{ dispose(): void }> = [];
  private readonly explosionLights: THREE.PointLight[] = [];

  private shapeGeometries: THREE.InstancedBufferGeometry[] = [];
  private vehicleMeshes: THREE.Mesh<THREE.InstancedBufferGeometry>[] = [];
  private vehicleMaterial: THREE.MeshStandardNodeMaterial | null = null;
  private vehicleGlazing: THREE.MeshStandardNodeMaterial | null = null;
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
  readonly reflectionBuildings: ReflectionBuildings;
  private glassPosAttr!: THREE.InstancedBufferAttribute;
  private glassRightAttr!: THREE.InstancedBufferAttribute;
  private glassUpAttr!: THREE.InstancedBufferAttribute;
  private glassFracAttr!: THREE.InstancedBufferAttribute;
  private lastGlassCount = -1;
  private lastGlassVersion = -1;
  private paneRoleSource: readonly GlassPaneState[] | null = null;
  private paneRoleCount = -1;
  private paneRoleCache = new Uint8Array(0);
  // Test-article numbers: per-body ink placement for the box pass, per-pane ink for the glass.
  private readonly digitAtlas = createDigitAtlas();
  /** The four scanned materials the buildings wear. */
  private textures!: ScannedTextures;
  /** The precast kit on the building pieces near the camera. */
  private kit!: KitMeshes;
  private fragments: KitFragmentMeshes | null = null;
  /** The beams' trenches and cut caps, and the kit surface on the halves of cut pieces. */
  private meltMarks!: MeltMarks;
  private kitCuts!: KitCutMeshes;
  /** AO and haze after the scene's geometry. */
  private post!: PostPipeline;
  private inkAttrA!: THREE.InstancedBufferAttribute;
  private inkAttrB!: THREE.InstancedBufferAttribute;
  private glassInkAttr!: THREE.InstancedBufferAttribute;
  private stencilFaceList: StencilFace[] = [];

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
    this.reflectionBuildings = new ReflectionBuildings(opts.reflectionBuildings ?? [], this.maxGlassPanes);
    this.disposables.push(this.reflectionBuildings.texture);
    this.maxRebarSegments = opts.maxRebarSegments ?? DEFAULT_MAX_REBAR_SEGMENTS;
    this.maxRebarHalves = this.maxRebarSegments * 2;

    this.renderer = new THREE.WebGPURenderer({
      canvas: opts.canvas,
      antialias: true,
      powerPreference: 'high-performance',
      // (?gputime=1: GPU timestamp queries on every render pass, for measuring the frame)
      ...(new URLSearchParams(location.search).get('gputime') === '1' ? { trackTimestamp: true } : {}),
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 0.80;

    // (no scene fog: the haze is drawn from the depth in post-pipeline.ts)
    this.setupLighting(opts.extent);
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
    this.chunkThinAttr = new THREE.StorageInstancedBufferAttribute(new Float32Array(this.maxBodies).fill(3), 1);
    this.chunkThinNode = storage(this.chunkThinAttr, 'float', this.maxBodies).toReadOnly();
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

    const base = import.meta.env.BASE_URL;
    const [textures, kit, frags] = await Promise.all([
      loadScannedTextures(base),
      loadKit(`${base}assets/building-kit/precast-kit.glb`),
      loadFragments(`${base}assets/building-kit/precast-fragments.glb`),
    ]);
    console.info(`[kit] ${kit.summary}; ${frags.summary}`);
    this.textures = textures;
    for (const set of Object.values(textures)) this.disposables.push(set.albedo, set.normal);
    this.kit = new KitMeshes({
      scene: this.scene, bodyNode: this.bodyNode, maxBodies: this.maxBodies, kit, textures, digitAtlas: this.digitAtlas, sunDir: this.uSunDir,
    });
    this.disposables.push(this.kit);
    // (the same library the world built its hulls from: buildKitHullLibrary is built once)
    const kitOpts = { scene: this.scene, bodyNode: this.bodyNode, maxBodies: this.maxBodies, kit, textures, digitAtlas: this.digitAtlas, sunDir: this.uSunDir };
    // (?fragments=0 leaves the fragment meshes out, for measuring: fragment bodies are then not drawn)
    if (new URLSearchParams(location.search).get('fragments') !== '0') {
      this.fragments = new KitFragmentMeshes(kitOpts, { lib: buildKitHullLibrary(), meshes: frags.meshes }, () => this.kit.inkArrays(), this.kit.uEye);
      this.disposables.push(this.fragments);
    }
    this.meltMarks = new MeltMarks({ scene: this.scene, bodyNode: this.bodyNode, sunDir: this.uSunDir });
    this.kitCuts = new KitCutMeshes(kitOpts, this.kit);
    this.disposables.push(this.meltMarks, this.kitCuts);
    // (?ao=0 leaves the AO out and ?aodebug=1 shows it alone, for measuring and checking it)
    const q = new URLSearchParams(location.search);
    this.post = createPostPipeline(this.renderer, this.scene, this.sun, { noAo: q.get('ao') === '0', showAo: q.get('aodebug') === '1' });

    this.setupShapeMeshes(opts.hulls);
    this.setupDebrisMesh();
    this.setupFluidMesh();
    this.setupGlassMesh();
    this.setupRebarMesh();
    this.setupThermalScars();
    this.setupGround(opts.heightfield, opts.streets, opts.extent, opts.parkingLots ?? []);
    this.syncHeightfield(opts.heightfield);
    this.setDust(opts.dust ?? true);
  }

  private setupLighting(districtExtent: number): void {
    const sun = new THREE.DirectionalLight(SUN_COLOR.clone(), SUN_INTENSITY);
    const fit = fitSunShadow(this.sun, districtExtent);
    sun.position.copy(fit.position);
    sun.target.position.copy(fit.target);
    sun.castShadow = true;
    sun.shadow.mapSize.set(fit.mapSize, fit.mapSize);
    Object.assign(sun.shadow.camera, fit.frustum);
    sun.shadow.bias = -0.00006;
    sun.shadow.normalBias = 0.012;

    const hemi = new THREE.HemisphereLight(SKY_FILL.clone(), GROUND_BOUNCE.clone(), FILL_INTENSITY);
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
    skyMat.colorNode = skyColor(dir, this.uSunDir, true);

    const geo = new THREE.SphereGeometry(9000, 48, 24);
    this.disposables.push(geo, skyMat);
    this.dome = new THREE.Mesh(geo, skyMat);
    this.dome.frustumCulled = false;
    this.dome.renderOrder = -10;
    this.dome.layers.set(AO_PREPASS_SKIP);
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

  private createBodyMaterial(targetShapeId: number, vehicle = false, glazing = false): THREE.MeshStandardNodeMaterial {
    // (hull meshes start at the first body that can be a fracture chunk: see setBodyCount)
    const bodyId: N = vehicle ? uint(attribute('aVehicleBodyId', 'float'))
      : targetShapeId === SHAPE_OBB ? instanceIndex : instanceIndex.add(this.uFirstChunkBody);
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
    // A building piece the kit lists, intact and within the kit's distance, is drawn by its kit mesh
    // instead (the same test, against the same eye, as kit-meshes.ts makes; building-kit.ts drawnBy).
    if (!vehicle && !glazing && targetShapeId === SHAPE_OBB) {
      const listed: N = attribute('aKitListed', 'float').greaterThan(0.5);
      const intact: N = bitAnd(flagsU, uint(BodyFlag.FracturedChunk)).equal(uint(0));
      match = match.and(detailDrawnNode(listed, intact, length(pos.sub(this.kit.uEye)), this.kit.kitDistance).not());
    }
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
    // (a car whose windows are broken out, or burnt: its glass is drawn empty)
    const glassGoneF: N = select(
      bitAnd(flagsU, uint(BodyFlag.GlassOut | BodyFlag.Burnt)).notEqual(uint(0)),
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
    const vThermal: N = varying(vec4(heatF, isFracChunkF, isBurntF, glassGoneF));
    const vLocal: N = varying(localScaled);
    const vHalf: N = varying(halfExtents);
    // Building pieces wear the scanned textures, mapped in the body's own frame.
    const textured = !vehicle && !glazing;
    const vBodyNormal: N = textured ? varying(localNormal) : null;
    const vThinAxis: N = textured ? varying(this.chunkThinNode.element(bodyId)) : null;
    const vBodyQuat: N = textured ? varying(quat) : null;

    const material = vehicle ? new THREE.MeshPhysicalNodeMaterial() : new THREE.MeshStandardNodeMaterial();
    material.positionNode = select(match, worldPos, vec3(0, 0, -5000));

    // Architectural boxes shade as rounded boxes: a few centimetres of arris on every edge catch
    // the low sun as cast and cut edges do. The normal is built in the piece's own frame from its
    // live half extents, so it rolls with the piece; the solver's box is unchanged.
    let architecture: { normal: N; worldUp: N } | null = null;
    if (!vehicle && targetShapeId === SHAPE_OBB) {
      const vQuat: N = varying(quat);
      const vLocalNormal: N = varying(localNormal);
      const arris: N = clamp(min(min(vHalf.x, vHalf.y), vHalf.z).mul(0.35), 0.004, 0.03);
      const core: N = max(vHalf.sub(arris), vec3(0, 0, 0));
      const offset: N = vLocal.sub(max(min(vLocal, core), core.negate()));
      const rounded: N = select(length(offset).greaterThan(1e-5), normalize(offset), normalize(vLocalNormal));
      const roundedWorld: N = normalize(rotateByQuat(vQuat, rounded));
      material.normalNode = transformNormalToView(roundedWorld);
      architecture = { normal: rounded, worldUp: roundedWorld.z };
    } else {
      material.normalNode = transformNormalToView(normalize(worldNormal));
    }

    if (glazing) {
      const n: N = normalize(worldNormal);
      const eye: N = normalize(cameraPosition.sub(positionWorld));
      const reflected: N = reflect(eye.negate(), n);
      const grazing: N = pow(float(1).sub(abs(dot(n, eye))), 3.0);
      const sky: N = skyColor(reflected, this.uSunDir, false);
      const reflection: N = mix(vec3(0.11, 0.11, 0.10), sky, smoothstep(-0.06, 0.28, reflected.z));
      material.colorNode = vec3(0.024, 0.046, 0.052);
      material.emissiveNode = reflection.mul(vec3(0.40, 0.53, 0.60)).mul(grazing.mul(0.65).add(0.30));
      material.roughnessNode = float(0.085);
      material.metalnessNode = float(0);
      material.transparent = true;
      material.depthWrite = false;
      material.opacityNode = select(vThermal.w.greaterThan(0.5), float(0), grazing.mul(0.49).add(0.33));
      material.alphaTestNode = float(0.01);
      this.disposables.push(material);
      return material;
    }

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

    // The scans in the body's own frame: one projection per box face, a blend of three on the
    // faceted hulls, so they stay on a piece as it falls. Only hulls show broken faces, and steel
    // never fractures into hulls.
    const T = this.textures;
    const isHullShape = targetShapeId !== SHAPE_OBB;
    let scans: { precast: N; drywall: N; steel: N | null; broken: N | null; pcBump: N; dwBump: N; stBump: N | null; brBump: N | null } | null = null;
    if (textured) {
      const project = isHullShape ? triplanar : boxProject;
      const pc = project(T.precast, vLocal, vBodyNormal);
      const dw = project(T.drywall, vLocal, vBodyNormal);
      const st = isHullShape ? null : project(T.steel, vLocal, vBodyNormal);
      const br = isHullShape ? project(T.broken, vLocal, vBodyNormal) : null;
      const one: N = vec3(1, 1, 1);
      scans = {
        precast: toneKeepHue(T.precast, pc.albedo, one),
        drywall: toneGrey(T.drywall, dw.albedo, one),
        steel: st ? toneGrey(T.steel, st.albedo, one) : null,
        broken: br ? toneKeepHue(T.broken, br.albedo, one) : null,
        pcBump: pc.bump,
        dwBump: dw.bump,
        stBump: st ? st.bump : null,
        brBump: br ? br.bump : null,
      };
    }
    const precastScan: N = scans ? scans.precast : fineGrain;

    // Architectural concrete, painted steel, core, partition, asphalt
    const steelCol: N = scans?.steel
      ? vec3(0.3, 0.31, 0.32).mul(scans.steel).mul(float(0.94).add(vHash.mul(0.12)))
      : vec3(0.3, 0.31, 0.32).mul(grit.mul(0.14).add(0.93));
    const coreCol: N = vec3(0.47, 0.45, 0.42).mul(precastScan);
    const concreteSlabCol: N = vec3(0.55, 0.53, 0.5).mul(precastScan).mul(float(0.95).add(vHash.mul(0.1)));
    const partitionCol: N = vec3(0.78, 0.76, 0.72).mul(scans ? scans.drywall : grit.mul(0.08).add(0.96));
    const asphaltCol: N = hexVec3('#26272a').mul(grit.mul(0.42).add(0.76));

    // Every building is pale precast: three close tones keyed off its paint id.
    const facadeToneCol: N = precastToneNode(vPaint);
    const concreteFacadeCol: N = facadeToneCol.mul(precastScan).mul(float(0.94).add(vHash.mul(0.12)));
    let facadeCol: N = concreteFacadeCol;
    let facadeRough: N = float(0.82);
    let facadeMetal: N = float(0.03);
    const hash1 = (x: N): N => fract(sin(x.mul(127.1).add(vHash.mul(311.7))).mul(43758.5453));
    let plantCol: N = steelCol;
    let plantRough: N = float(0.36);
    let plantMetal: N = float(0.48);
    let isPlant: N = float(0).greaterThan(1);
    let dustCover: N = float(0);

    if (architecture) {
      // Detail in each piece's own frame, so it stays on the piece as it stands, cracks, falls or
      // burns. Pieces are told apart by their half extents (district-v2.ts, hero-building.ts):
      // spandrel bands (long, under 1.1 m tall), storey-tall corner piers, 0.12 m thick parapets and
      // rooftop plant (steel boxes about 1.7 m tall).
      const nL: N = architecture.normal;
      const hx: N = vHalf.x;
      const hy: N = vHalf.y;
      const hz: N = vHalf.z;
      const alongX: N = hx.greaterThan(hy);
      const along: N = select(alongX, vLocal.x, vLocal.y);
      const across: N = select(alongX, vLocal.y, vLocal.x);
      const halfAlong: N = max(hx, hy);
      const thin: N = min(hx, hy);
      const zl: N = vLocal.z;
      const wall: N = abs(nL.z).lessThan(0.5);
      const faceCoord: N = select(abs(nL.x).greaterThan(0.5), vLocal.y, vLocal.x);
      const intact: N = vFracChunk.lessThan(0.5);
      const isBand: N = isFacade.and(intact).and(halfAlong.greaterThan(1.5)).and(hz.lessThan(0.55));
      const isParapet: N = isBand.and(thin.greaterThan(0.105));
      const isSpandrel: N = isBand.and(isParapet.not());
      // (only the glass towers keep curtain-wall bands; every other building's are precast)
      const glassTower: N = varying(attribute('aGlassTower', 'float')).greaterThan(0.5);
      const isCurtainBand: N = isSpandrel.and(thin.lessThan(0.075)).and(glassTower);
      const isSill: N = isSpandrel.and(hz.greaterThan(0.4));
      const isPier: N = isFacade.and(intact).and(halfAlong.lessThan(0.3)).and(hz.greaterThan(1.0));
      isPlant = isSteel.and(intact).and(hz.greaterThan(0.55)).and(hz.lessThan(1.0)).and(thin.greaterThan(0.5));
      const fromTop: N = hz.sub(zl);
      const fromBottom: N = zl.add(hz);
      const on = (condition: N): N => select(condition, float(1), float(0));

      // Precast joints: three panels per bay on concrete spandrels, 3 m on parapets.
      const pitch: N = select(isParapet, float(3.0), halfAlong.mul(2.0 / 3.0));
      const toJoint: N = abs(fract(along.add(halfAlong).div(pitch).add(0.5)).sub(0.5)).mul(pitch);
      const joint: N = float(1).sub(smoothstep(0.006, 0.014, toJoint))
        .mul(on(isBand.and(isCurtainBand.not())));
      // Pier flutes and rusticated block joints.
      const flute: N = float(1).sub(smoothstep(0.008, 0.016, abs(faceCoord)))
        .add(float(1).sub(smoothstep(0.005, 0.011, abs(fract(zl.div(1.19).add(0.5)).sub(0.5)).mul(1.19))))
        .mul(on(isPier.and(wall)));
      // Desert grime washed down from every sill and coping, and splash at the foot.
      const streakAt: N = along.mul(2.3);
      const streakNoise: N = mix(hash1(floor(streakAt)), hash1(floor(streakAt).add(1.0)), smoothstep(0.0, 1.0, fract(streakAt)));
      const streak: N = smoothstep(0.55, 0.9, streakNoise).mul(fromBottom.div(hz.mul(2)).mul(0.5).add(0.5));
      const footGrime: N = float(1).sub(smoothstep(0.0, 0.3, fromBottom));
      const weather: N = float(1).sub(streak.mul(0.08)).sub(footGrime.mul(0.07));

      // A drip groove under each sill, the soffit shadow at each window head, and a pressed metal
      // coping on parapets.
      const dripTop: N = float(0.035);
      const drip: N = on(isSill.and(wall).and(fromTop.greaterThan(dripTop)).and(fromTop.lessThan(dripTop.add(0.02))));
      const soffit: N = on(isSpandrel.and(isSill.not()).and(wall)).mul(float(1).sub(smoothstep(0.0, 0.05, fromBottom)));
      const coping: N = isParapet.and(fromTop.lessThan(0.06));
      const copingDrip: N = on(isParapet.and(wall).and(fromTop.greaterThan(0.06)).and(fromTop.lessThan(0.08)));

      let detailed: N = facadeCol;
      detailed = detailed.mul(float(1).sub(joint.mul(0.5))).mul(float(1).sub(flute.mul(0.4)));
      detailed = detailed.mul(float(1).sub(drip.mul(0.45))).mul(float(1).sub(soffit.mul(0.35)))
        .mul(float(1).sub(copingDrip.mul(0.4)));
      detailed = select(coping, vec3(0.52, 0.53, 0.52).mul(grit.mul(0.08).add(0.94)), detailed);

      // A glass tower's far curtain-wall bands, as its cw_head kit part: dark spandrel glass between
      // aluminium transom caps and end plates.
      const toMullion: N = abs(fract(along.div(halfAlong).add(0.5)).sub(0.5)).mul(halfAlong);
      const cap: N = isCurtainBand.and(toMullion.lessThan(0.04).or(fromTop.lessThan(0.05)).or(fromBottom.lessThan(0.05)));
      const curtainPanel: N = vec3(0.05, 0.065, 0.075).mul(grit.mul(0.05).add(0.97));
      detailed = select(isCurtainBand, select(cap, vec3(0.4, 0.42, 0.44), curtainPanel), detailed);
      facadeCol = detailed.mul(select(isCurtainBand.or(coping), float(1), weather));
      facadeRough = select(isCurtainBand, select(cap, float(0.38), float(0.12)), select(coping, float(0.42), facadeRough));
      facadeMetal = select(isCurtainBand, select(cap, float(0.35), float(0.1)), select(coping, float(0.6), facadeMetal));

      // Rooftop plant: galvanized casings with louvred intakes, seams, and two fan grilles on top.
      const galv: N = vec3(0.56, 0.58, 0.58).mul(grit.mul(0.10).add(0.92));
      const louvre: N = select(wall.and(zl.lessThan(hz.mul(0.25))),
        mix(float(0.35), float(1.0), smoothstep(0.3, 0.5, fract(zl.mul(14.0)))), float(1));
      const seam: N = select(wall.and(abs(fract(faceCoord.div(0.55).add(0.5)).sub(0.5)).mul(0.55).lessThan(0.006)),
        float(0.6), float(1));
      const fanD: N = length(vec2(abs(along).sub(halfAlong.mul(0.5)), across));
      const onTop: N = nL.z.greaterThan(0.5);
      const fan: N = onTop.and(fanD.lessThan(0.34));
      const shroud: N = onTop.and(fanD.greaterThanEqual(0.34)).and(fanD.lessThan(0.38));
      const grille: N = mix(vec3(0.05, 0.05, 0.05), vec3(0.42, 0.43, 0.43),
        max(step(0.78, fract(fanD.mul(28.0))), on(fanD.lessThan(0.07))));
      plantCol = select(fan, grille, select(shroud, galv.mul(1.12), galv.mul(louvre).mul(seam)));
      plantRough = select(fan, float(0.7), float(0.45));
      plantMetal = select(fan, float(0.25), float(0.55));

      // Fine desert dust settles on everything that faces up.
      // The building's test-article number, painted across the facade bands that carry it: each
      // body knows where its rest place sits on the painted rectangle (syncBuildingNumbers), so the
      // ink stays on the piece as it moves.
      const inkA: N = varying(attribute('aInkA', 'vec4'));
      const inkB: N = varying(attribute('aInkB', 'vec4'));
      const inkRight: N = inkA.zw;
      const facesOut: N = dot(nL.xy, vec2(inkRight.y, inkRight.x.negate())).greaterThan(0.5);
      const inkU: N = inkA.x.add(dot(vLocal.xy, inkRight));
      const inkV: N = inkA.y.add(vLocal.z);
      const ink: N = stencilInkNode(this.digitAtlas, inkU, inkV, inkB.y, inkB.x.sub(1.0))
        .mul(on(inkB.x.greaterThan(0.5).and(facesOut).and(isFacade)))
        .mul(grit.mul(0.18).add(0.78));
      facadeCol = mix(facadeCol, vec3(0.05, 0.05, 0.055), ink);
      facadeRough = mix(facadeRough, float(0.9), ink);
      facadeMetal = mix(facadeMetal, float(0.0), ink);

      dustCover = smoothstep(0.7, 0.95, architecture.worldUp).mul(cloud.mul(0.25).add(0.08))
        .mul(on(isFacade.or(isConcrete).or(isCore).or(isPlant)));
    }

    // Street props & multi-part cars (paintId 15 = tyres, 0..5 = car paint). Car parts carry a
    // per-vertex surface id from vehicle-meshes.ts.
    const propCol: N = hexVec3('#4e5760').mul(grit.mul(0.14).add(0.92));
    const isCarWheel: N = isCar.and(vPaint.greaterThan(14.5));
    const surface: N = vehicle ? varying(attribute('aVehicleSurface', 'float')) : float(VehicleSurface.Paint);
    const isSurface = (id: number): N => abs(surface.sub(id)).lessThan(0.25);
    const isCarGlass: N = isCar.and(isSurface(VehicleSurface.Window));
    // Paint ids 0..5, as on a real street (and the reference frames' dark, glossy sedans): mostly
    // black, greys, silver and white, with a dark red and a navy.
    let carPaintCol: N = hexVec3('#5e1316'); // 0: dark red
    carPaintCol = select(abs(vPaint.sub(1.0)).lessThan(0.4), hexVec3('#1b2840'), carPaintCol); // 1: navy
    carPaintCol = select(abs(vPaint.sub(2.0)).lessThan(0.4), hexVec3('#a9afb6'), carPaintCol); // 2: metallic silver
    carPaintCol = select(abs(vPaint.sub(3.0)).lessThan(0.4), hexVec3('#0e0f11'), carPaintCol); // 3: black
    carPaintCol = select(abs(vPaint.sub(4.0)).lessThan(0.4), hexVec3('#d8d6d0'), carPaintCol); // 4: white
    carPaintCol = select(abs(vPaint.sub(5.0)).lessThan(0.4), hexVec3('#3a3e43'), carPaintCol); // 5: metallic gunmetal
    const carTireCol: N = hexVec3('#232425').mul(grit.mul(0.18).add(0.90));
    let carCol: N = carPaintCol.mul(grit.mul(0.06).add(0.97));
    carCol = select(isCarGlass, hexVec3('#0c1215'), carCol);
    carCol = select(isCarWheel, carTireCol, carCol);

    let burntCol: N = hexVec3('#181716').mul(cloud.mul(0.38).add(0.72));
    let carRough: N = select(isCarWheel, float(0.86), select(isCarGlass, float(0.12), float(0.34)));
    let carMetal: N = select(isCarWheel.or(isCarGlass), float(0.02), float(0.14));
    let burntRough: N = float(0.88);
    let burntMetal: N = float(0.18);
    let carEmissive: N = vec3(0, 0, 0);
    if (vehicle) {
      const isHub: N = isSurface(VehicleSurface.Hub);
      const isMechanical: N = isSurface(VehicleSurface.Mechanical);
      const isUnderbody: N = isSurface(VehicleSurface.Underbody);
      const isFrontLamp: N = isSurface(VehicleSurface.Headlight);
      const isRearLamp: N = isSurface(VehicleSurface.Taillight);
      const isTrim: N = isSurface(VehicleSurface.Trim);
      const isInterior: N = isSurface(VehicleSurface.Interior);
      const isPlate: N = isSurface(VehicleSurface.Plate);
      const isTyre: N = isCarWheel.and(isSurface(VehicleSurface.Rubber));
      const isPaint: N = isSurface(VehicleSurface.Paint).and(isCarWheel.not());
      const isSilver: N = abs(vPaint.sub(2.0)).lessThan(0.4).or(abs(vPaint.sub(5.0)).lessThan(0.4));
      carCol = select(isHub, hexVec3('#b4b8bb'), carCol);
      carCol = select(isMechanical, hexVec3('#4a4845'), carCol);
      carCol = select(isUnderbody, hexVec3('#2b2c2d'), carCol);
      carCol = select(isFrontLamp, hexVec3('#e6e6df'), carCol);
      carCol = select(isRearLamp, hexVec3('#7a0f0c'), carCol);
      carCol = select(isTrim, hexVec3('#1b1c1e'), carCol);
      carCol = select(isInterior, hexVec3('#2d2a27').mul(grit.mul(0.12).add(0.94)), carCol);
      carCol = select(isPlate, hexVec3('#dcd9cf'), carCol);

      // Clear-coated paint over a metallic or solid base; alloy rims; chrome lamp bowls behind
      // clear lenses; satin black plastics; rubber; glass that is almost all reflection.
      carRough = select(isSilver, float(0.34), float(0.40));
      carRough = select(isHub, float(0.28), carRough);
      carRough = select(isTyre, float(0.88), carRough);
      carRough = select(isCarGlass, float(0.03), carRough);
      carRough = select(isFrontLamp, float(0.08), carRough);
      carRough = select(isRearLamp, float(0.16), carRough);
      carRough = select(isTrim, float(0.62), carRough);
      carRough = select(isMechanical, float(0.55), carRough);
      carRough = select(isUnderbody.or(isInterior), float(0.88), carRough);
      carRough = select(isPlate, float(0.45), carRough);
      carMetal = select(isSilver, float(0.6), float(0.05));
      carMetal = select(isHub.or(isFrontLamp), float(0.9), carMetal);
      carMetal = select(isMechanical, float(0.5), carMetal);
      carMetal = select(isCarGlass.or(isRearLamp).or(isTrim).or(isUnderbody).or(isInterior).or(isPlate).or(isTyre),
        float(0.0), carMetal);
      carEmissive = select(isRearLamp, vec3(0.035, 0.002, 0.001), vec3(0, 0, 0));

      // A burnt-out car keeps its shape and its materials apart: charred paint broken by patches of
      // cooked rust, white ash and darkened original colour; oxidized grey rims; melted black trim;
      // empty lamp housings; a charcoal interior seen through the empty window frames.
      const patch: N = mx_fractal_noise_float(vLocal.mul(3.1).add(vHash.mul(5.0)), 3, 2, 0.5, 1).mul(0.5).add(0.5);
      const surviving: N = mx_noise_float(vLocal.mul(1.7).add(vec3(vHash.mul(11.0), 3.0, 7.0))).mul(0.5).add(0.5);
      const charcoal: N = vec3(0.035, 0.033, 0.031).mul(cloud.mul(0.5).add(0.75));
      const ash: N = vec3(0.30, 0.29, 0.27);
      const rust: N = vec3(0.128, 0.092, 0.066).mul(grit.mul(0.38).add(0.80));
      let charred: N = mix(charcoal, rust, smoothstep(0.52, 0.74, patch).mul(0.68));
      const flaked: N = smoothstep(0.62, 0.76, patch).mul(smoothstep(0.5, 0.85, grit));
      charred = mix(charred, ash, flaked.mul(0.52));
      charred = mix(charred, carPaintCol.mul(0.35), smoothstep(0.65, 0.85, surviving).mul(0.44));
      charred = select(isHub, hexVec3('#6d6a66').mul(grit.mul(0.2).add(0.85)), charred);
      charred = select(isTyre, mix(vec3(0.018, 0.018, 0.018), ash.mul(0.5), step(0.82, grit)), charred);
      charred = select(isTrim.or(isUnderbody), vec3(0.022, 0.021, 0.02).mul(grit.mul(0.4).add(0.8)), charred);
      charred = select(isFrontLamp.or(isRearLamp), mix(vec3(0.03, 0.03, 0.03), vec3(0.32, 0.31, 0.30), step(0.7, grit)), charred);
      charred = select(isInterior, mix(charcoal, ash, step(0.74, grit).mul(0.6)), charred);
      charred = select(isMechanical, mix(charcoal, rust, 0.5), charred);
      charred = select(isPlate, hexVec3('#5a5650'), charred);
      burntCol = charred;
      burntRough = select(isHub, float(0.62), select(isPlate, float(0.6), float(0.88)));
      burntMetal = select(isHub, float(0.45), select(isPaint, smoothstep(0.45, 0.70, patch).mul(0.3), float(0.05)));

      const physical = material as THREE.MeshPhysicalNodeMaterial;
      physical.clearcoatNode = select(isPaint.and(vBurnt.not()), float(1), float(0));
      physical.clearcoatRoughnessNode = float(0.05);

      const environment = createVehicleEnvironment();
      material.envMap = environment;
      material.envMapIntensity = 0.8;
      this.disposables.push(environment);
      material.opacityNode = select(isCarGlass.and(vThermal.w.greaterThan(0.5)), float(0), float(1));
      material.alphaTestNode = float(0.5);
    }

    let naturalCol: N = select(isStatic, staticGrey, rubbleBase.mul(grain));
    naturalCol = select(isConcrete, concreteSlabCol, naturalCol);
    naturalCol = select(isCore, coreCol, naturalCol);
    naturalCol = select(isFacade, facadeCol, naturalCol);
    naturalCol = select(isPartition, partitionCol, naturalCol);
    naturalCol = select(isSteel, select(isPlant, plantCol, steelCol), naturalCol);
    naturalCol = select(isAsphalt, asphaltCol, naturalCol);
    naturalCol = select(isProp, propCol, naturalCol);
    naturalCol = select(isCar, carCol, naturalCol);
    naturalCol = mix(naturalCol, vec3(0.60, 0.53, 0.43).mul(grit.mul(0.1).add(0.95)), dustCover);

    // Fracture faces. A chunk keeps its parent's thin axis (fracture.ts splits a piece across its
    // two long axes), so a hull face whose normal lies along that axis is the parent's own surface,
    // and every other face is broken: concrete shows its aggregate, drywall its pale gypsum core.
    // The axis is the parent's (setChunkParents), not guessed from the chunk's own size: a chunk cut
    // short along one of the parent's long axes can be thinner that way than through the panel.
    let fractureFace: N = vFracChunk.mul(0.55);
    if (scans?.broken) {
      const known: N = vThinAxis.lessThan(2.5);
      const guessX: N = vHalf.x.lessThanEqual(vHalf.y).and(vHalf.x.lessThanEqual(vHalf.z));
      const guessY: N = guessX.not().and(vHalf.y.lessThanEqual(vHalf.z));
      const thinX: N = select(known, vThinAxis.lessThan(0.5), guessX);
      const thinY: N = select(known, vThinAxis.greaterThan(0.5).and(vThinAxis.lessThan(1.5)), guessY);
      const nThin: N = abs(select(thinX, vBodyNormal.x, select(thinY, vBodyNormal.y, vBodyNormal.z)));
      fractureFace = vFracChunk.mul(float(1).sub(smoothstep(0.72, 0.82, nThin)));
      const brokenTone: N = select(isPartition, vec3(0.8, 0.78, 0.74).mul(dot(scans.broken, vec3(0.3333)).mul(0.5).add(0.5)),
        vec3(0.52, 0.49, 0.44).mul(scans.broken));
      naturalCol = mix(naturalCol, brokenTone, fractureFace);
    } else {
      // (cars and the box chunks: rougher, slightly brighter dusty aggregate)
      const rawAggregate: N = naturalCol.mul(grit.mul(0.28).add(0.82)).add(vec3(0.045, 0.040, 0.034));
      naturalCol = mix(naturalCol, rawAggregate, fractureFace);
    }
    naturalCol = select(vBurnt, burntCol, naturalCol);

    let rough: N = float(0.92);
    rough = select(isConcrete, float(0.88), rough);
    rough = select(isCore, float(0.90), rough);
    rough = select(isFacade, facadeRough, rough);
    rough = select(isPartition, float(0.94), rough);
    rough = select(isAsphalt, float(0.82), rough);
    // (structural steel is painted: a grey dielectric coat, not bare metal)
    rough = select(isSteel, select(isPlant, plantRough, float(textured ? 0.55 : 0.36)), rough);
    rough = select(isProp, float(0.42), rough);
    rough = select(isCar, carRough, rough);
    rough = mix(rough, float(0.95), fractureFace);
    rough = select(vBurnt, burntRough, rough);

    let metal: N = float(0.02);
    metal = select(isFacade, facadeMetal, metal);
    metal = select(isPartition, float(0.0), metal);
    metal = select(isSteel, select(isPlant, plantMetal, float(textured ? 0.05 : 0.48)), metal);
    metal = select(isProp, float(0.62), metal);
    metal = select(isCar, carMetal, metal);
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
      .mul(select(isCar, float(0.18), float(1))).add(carEmissive));

    if (scans) {
      // The scans' normal maps tilt the body-frame normal (the box's rounded arris, or the hull's facet).
      let bump: N = select(isPartition, scans.dwBump.mul(0.25), scans.pcBump.mul(0.55));
      if (scans.stBump) bump = select(isSteel.and(isPlant.not()), scans.stBump.mul(0.3), bump);
      if (scans.brBump) bump = mix(bump, scans.brBump.mul(0.9), fractureFace);
      const building: N = isFacade.or(isConcrete).or(isCore).or(isPartition).or(isSteel.and(isPlant.not()));
      const baseLocal: N = architecture ? architecture.normal : vBodyNormal;
      const tilted: N = normalize(baseLocal.add(select(building, bump, vec3(0, 0, 0))));
      material.normalNode = transformNormalToView(normalize(rotateByQuat(vBodyQuat, tilted)));
    }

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
    this.inkAttrA = new THREE.InstancedBufferAttribute(new Float32Array(this.maxBodies * 4), 4);
    this.inkAttrB = new THREE.InstancedBufferAttribute(new Float32Array(this.maxBodies * 4), 4);
    obbGeom.setAttribute('aInkA', this.inkAttrA);
    obbGeom.setAttribute('aInkB', this.inkAttrB);
    // Per body: listed by the kit (it draws the piece while near), and a glass tower's piece.
    obbGeom.setAttribute('aKitListed', this.kit.listedAttr);
    obbGeom.setAttribute('aGlassTower', this.kit.glassTowerAttr);
    this.disposables.push(this.digitAtlas);
    const obbMesh = new THREE.Mesh(obbGeom, this.createBodyMaterial(SHAPE_OBB));
    obbMesh.frustumCulled = false;
    obbMesh.castShadow = true;
    obbMesh.receiveShadow = true;
    this.scene.add(obbMesh);
    this.shapeGeometries.push(obbGeom);
    this.disposables.push(obbGeom);

    // Shapes 1..N: 12 Faceted Voronoi Convex Hull templates
    // (only the random hulls: authored kit fragments are drawn by KitFragmentMeshes)
    for (const template of hulls.templates.slice(0, hulls.genericCount)) {
      const hullGeom = buildFacetedHullGeometry(template);
      const hullMesh = new THREE.Mesh(hullGeom, this.createBodyMaterial(template.id));
      hullMesh.frustumCulled = false;
      hullMesh.castShadow = true;
      hullMesh.receiveShadow = true;
      hullMesh.layers.set(AO_PREPASS_SKIP);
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
    this.vehicleGlazing ??= this.createBodyMaterial(SHAPE_OBB, true, true);
    for (const geometry of buildVehicleMeshes(parts)) {
      const mesh = new THREE.Mesh(geometry, geometry.groups.length ? [this.vehicleMaterial, this.vehicleGlazing] : this.vehicleMaterial);
      mesh.frustumCulled = false;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      mesh.layers.set(AO_PREPASS_SKIP);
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
    mesh.layers.set(AO_PREPASS_SKIP);
    this.scene.add(mesh);
    this.debrisGeometry = geom;
    this.disposables.push(geom, mat);

    this.glassDebrisMesh = createGlassDebrisMesh(this.debrisNode, this.uSunDir, skyColor, rotateByEuler);
    this.glassDebrisMesh.layers.set(AO_PREPASS_SKIP);
    this.scene.add(this.glassDebrisMesh);
    this.disposables.push(this.glassDebrisMesh.geometry, this.glassDebrisMesh.material);
  }

  /**
   * Zero-copy 16k GPU 3D fluid dust / fireball / soot volumetric billboards with near-camera fade. They are drawn in
   * the post pipeline's smoke pass, after the haze (post-pipeline.ts, step 5): hazed by their own distance, faded
   * softly where they meet the ground and buildings, and never covering more than SMOKE_MAX_COVER of a pixel.
   */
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
    const vRadius: N = varying(pRadius);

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

    // 2. Rolling fuel soot: charcoal, lit like the dust by the low sun on its crests and by the sky in its folds, so a
    // cloud of it reads as grey-black billows and not as a flat black cut-out
    const sootAlbedo: N = vec3(0.058, 0.056, 0.055);
    const sootLight: N = vSunLight.mul(topLight).mul(crevice).mul(1.7).add(0.5);
    const sootCol: N = sootAlbedo.mul(sootLight).add(vec3(0.05, 0.035, 0.02).mul(rimScatter));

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

    // soot thins as it spreads: a puff grown to twice its first size lets more through
    const sootThin: N = clamp(float(2.6).div(max(vRadius, float(0.1))), 0.55, 1.0);
    const baseOpacity: N = select(
      fireMix.greaterThan(0.25),
      float(0.88),
      select(isSootKind.or(isFireKind), sootThin.mul(0.74), float(0.62)),
    );
    // soft where it meets the ground, the cars and the buildings, instead of cut along them
    const toFrag: N = positionWorld.sub(cameraPosition);
    const fragDist: N = length(toFrag);
    const soft: N = clamp(this.post.sceneDistance.sub(fragDist).div(vRadius.mul(0.35).add(0.8)), 0.0, 1.0);
    const alpha: N = clamp(cloudMask.mul(vDensity).mul(vNearFade).mul(baseOpacity).mul(soft), 0.0, 0.92);
    // hazed by its own distance (it is drawn after the frame's haze)
    const haze = hazeAt(cameraPosition, toFrag.div(max(fragDist, float(1e-3))), fragDist, this.uSunDir);

    mat.colorNode = mix(haze.colour, finalCol, haze.transmit);
    mat.opacityNode = alpha;
    mat.alphaTestNode = float(0.015);

    const mesh = new THREE.Mesh(geom, mat);
    mesh.frustumCulled = false;
    mesh.castShadow = false;
    mesh.receiveShadow = false;
    mesh.renderOrder = 5;
    this.post.smoke.add(mesh);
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
    geom.setAttribute('aGlassOwner', new THREE.InstancedBufferAttribute(this.reflectionBuildings.paneOwners, 1));
    this.glassInkAttr = new THREE.InstancedBufferAttribute(new Float32Array(this.maxGlassPanes * 4), 4);
    geom.setAttribute('aGlassInk', this.glassInkAttr); // u0, v0, digits + 1 + 128 * tone, rectangle height
    geom.instanceCount = 0;

    const aPos: N = attribute('aGlassPos', 'vec4'); // xyz = center, w = halfWidth
    const aRight: N = attribute('aGlassRight', 'vec4'); // xyz = right, w = halfHeight
    const aUp: N = attribute('aGlassUp', 'vec4'); // xyz = up, w = stress
    const aFrac: N = attribute('aGlassFrac', 'vec4'); // x = impactU, y = impactV, z = sectorMask, w = role + seed

    const uCoord: N = positionGeometry.x;
    const vCoord: N = positionGeometry.y;
    const hasAnySector: N = aFrac.z.greaterThan(0.5);

    // Role (see paneRole): 0 upper floor, 1 street-level lobby glazing, 2 a building entrance. An
    // entrance pane drops to the pavement and steps 0.16 m out, in front of its sill, as a glazed
    // door set; it stays part of the pane and breaks and goes with it.
    const role: N = floor(aFrac.w);
    const isEntranceV: N = abs(role.sub(2.0)).lessThan(0.5);
    const isInfillV: N = role.greaterThan(2.5);
    // A number-carrying infill pane closes the joint to its neighbours, so the digits run on.
    const halfW: N = aPos.w.add(select(isInfillV, select(aPos.w.lessThan(1.1), float(0.16), float(0.02)), float(0)));
    const halfH: N = aRight.w;
    const dropToStreet: N = select(isEntranceV, max(aPos.z.sub(halfH).sub(0.02), float(0)), float(0));
    const yMetric: N = mix(halfH.add(dropToStreet).negate(), halfH, vCoord.mul(0.5).add(0.5));
    const xMetric: N = uCoord.mul(halfW);
    const paneNormal: N = normalize(cross(aRight.xyz, aUp.xyz));
    const worldPos: N = aPos.xyz
      .add(aRight.xyz.mul(xMetric))
      .add(aUp.xyz.mul(yMetric))
      .add(paneNormal.mul(select(isEntranceV, float(0.16), float(0))));

    const vUV: N = varying(vec2(uCoord, vCoord));
    const vNormal: N = varying(paneNormal);
    const vRight: N = varying(aRight.xyz);
    const vUp: N = varying(aUp.xyz);
    const vStress: N = varying(aUp.w);
    const vFrac: N = varying(aFrac);
    const vMetric: N = varying(vec4(xMetric, yMetric, halfW, halfH));
    const vRole: N = varying(vec2(role, dropToStreet));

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
    const seed: N = fract(vFrac.w);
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

    // Glazing types from the pane's size (district-v2.ts, glass.ts): punched apartment windows are
    // under 2.2 m wide, curtain-wall offices run floor to ceiling, ribbon offices sit on a sill.
    const xm: N = vMetric.x;
    const ym: N = vMetric.y;
    const hw: N = vMetric.z;
    const hh: N = vMetric.w;
    const infill: N = vRole.x.greaterThan(2.5);
    const street: N = vRole.x.greaterThan(0.5).and(infill.not());
    const entrance: N = abs(vRole.x.sub(2.0)).lessThan(0.5);
    const apartment: N = hw.lessThan(1.1).and(street.not());
    const curtain: N = hh.greaterThan(1.2).and(street.not());
    const on = (condition: N): N => select(condition, float(1), float(0));

    // Frames in metres: mullions and transoms survive the glass between them.
    const edge: N = min(hw.sub(abs(xm)), min(hh.sub(ym), ym.add(hh).add(vRole.y)));
    const frameWidth: N = select(curtain, float(0.035), select(apartment, float(0.06), float(0.05)));
    let frame: N = edge.lessThan(frameWidth);
    frame = frame.or(curtain.and(abs(ym.add(hh).sub(0.85)).lessThan(0.025)));
    frame = frame.or(apartment.and(abs(xm).lessThan(0.03).or(abs(ym.sub(hh.sub(0.55))).lessThan(0.02))));
    frame = frame.or(street.and(entrance.not()).and(abs(ym.sub(hh.sub(0.45))).lessThan(0.03)));
    // Entrance: a pair of glazed doors with push bars under a transom, between side lights.
    const doorY: N = ym.add(hh).add(vRole.y);
    const ax: N = abs(xm);
    const doorFrame: N = entrance.and(
      ax.greaterThan(0.89).and(ax.lessThan(0.95)).and(doorY.lessThan(2.31))
        .or(ax.lessThan(0.03).and(doorY.lessThan(2.25)))
        .or(doorY.greaterThan(2.19).and(doorY.lessThan(2.31)).and(ax.lessThan(0.95)))
        .or(doorY.lessThan(0.12).and(ax.lessThan(0.95)))
        .or(doorY.greaterThan(0.98).and(doorY.lessThan(1.04)).and(ax.greaterThan(0.12)).and(ax.lessThan(0.82))),
    );
    frame = frame.or(doorFrame).and(infill.not());
    const frameMask: N = on(frame);
    const frameCol: N = select(street, vec3(0.16, 0.12, 0.08),
      select(curtain, vec3(0.28, 0.29, 0.30), select(apartment, vec3(0.78, 0.78, 0.75), vec3(0.07, 0.075, 0.08))));
    const frameRough: N = select(apartment, float(0.5), float(0.35));
    const frameMetal: N = select(apartment, float(0.0), select(curtain.or(street), float(0.8), float(0.55)));

    const viewDir: N = normalize(positionWorld.sub(cameraPosition));
    const nrm: N = normalize(vNormal);
    const ndotv: N = clamp(abs(dot(viewDir.negate(), nrm)), 0.0, 1.0);
    const fresnel: N = pow(float(1.0).sub(ndotv), 4.0).mul(0.62).add(0.38);
    const outside: N = dot(viewDir, nrm).lessThan(0.0);

    // Room behind the glass (interior mapping): the view ray continues into a box of the room's
    // size behind the pane and picks up its back wall, side walls, floor, ceiling and one layer of
    // furniture. Lobbies are deep and lit; offices have ceiling troffers; flats have a lamp.
    const right: N = normalize(vRight);
    const up: N = normalize(vUp);
    const dl: N = vec3(dot(viewDir, right), dot(viewDir, up), max(dot(viewDir, nrm.negate()), float(0.02)));
    const safe = (d: N): N => select(d.greaterThanEqual(0.0), max(d, float(1e-4)), min(d, float(-1e-4)));
    const roomHalf: N = select(street, hw.mul(2.0), hw.add(0.25));
    const yFloor: N = hh.add(select(street, vRole.y.add(select(entrance, float(0), float(0.9))),
      select(curtain, float(0.05), float(0.85)))).negate();
    const yCeil: N = hh.add(select(street, float(0.7), float(0.3)));
    const depth: N = select(street, float(7.0), select(apartment, float(3.8), float(5.0)));
    const tX: N = select(dl.x.greaterThanEqual(0.0), roomHalf.sub(xm), roomHalf.negate().sub(xm)).div(safe(dl.x));
    const tY: N = select(dl.y.greaterThanEqual(0.0), yCeil.sub(ym), yFloor.sub(ym)).div(safe(dl.y));
    const tZ: N = depth.div(dl.z);
    const tHit: N = min(min(tX, tY), tZ);
    const hit: N = vec3(xm, ym, 0).add(dl.mul(tHit));
    const backHit: N = tZ.lessThanEqual(min(tX, tY));
    const sideHit: N = backHit.not().and(tX.lessThanEqual(tY));
    const floorHit: N = backHit.not().and(sideHit.not()).and(dl.y.lessThan(0.0));
    const ceilingHit: N = backHit.not().and(sideHit.not()).and(floorHit.not());

    const lit: N = fract(seed.mul(7.31)).lessThan(select(street, float(1.01), select(apartment, float(0.35), float(0.6))));
    const wallTone: N = fract(seed.mul(13.7));
    const wallCol: N = select(apartment,
      mix(vec3(0.66, 0.60, 0.52), vec3(0.55, 0.60, 0.55), wallTone),
      mix(vec3(0.62, 0.60, 0.56), vec3(0.50, 0.54, 0.56), wallTone));
    const floorCol: N = select(street, vec3(0.42, 0.40, 0.37), select(apartment, vec3(0.30, 0.20, 0.12), vec3(0.17, 0.18, 0.20)));
    const ceilingCol: N = vec3(0.72, 0.72, 0.70);
    const fyHit: N = hit.y.sub(yFloor);
    const cabinets: N = backHit.and(apartment.not()).and(street.not()).and(fyHit.lessThan(0.9))
      .and(fract(seed.mul(3.3)).lessThan(0.5));
    const artX: N = fract(seed.mul(4.7)).sub(0.5).mul(hw);
    const artwork: N = backHit.and(apartment).and(abs(hit.x.sub(artX)).lessThan(0.35))
      .and(fyHit.greaterThan(1.3)).and(fyHit.lessThan(1.8));
    let roomCol: N = select(backHit, wallCol, select(sideHit, wallCol.mul(0.85), select(floorHit, floorCol, ceilingCol)));
    roomCol = select(cabinets, vec3(0.30, 0.29, 0.27), roomCol);
    roomCol = select(artwork, mix(vec3(0.55, 0.25, 0.15), vec3(0.15, 0.30, 0.45), fract(seed.mul(9.9))), roomCol);

    const daylightAt = (z: N): N => vec3(0.91, 0.94, 1.0).mul(mix(float(0.37), float(0.045), smoothstep(0.0, depth, z)));
    const electric: N = select(lit, select(apartment, vec3(0.20, 0.15, 0.10), vec3(0.18, 0.18, 0.16)), vec3(0, 0, 0));
    const troffer: N = ceilingHit.and(apartment.not()).and(lit)
      .and(abs(fract(hit.x.div(1.8).add(0.5)).sub(0.5)).mul(1.8).lessThan(0.3))
      .and(abs(fract(hit.z.div(2.4).add(0.25)).sub(0.5)).mul(2.4).lessThan(0.6));
    const pendant: N = ceilingHit.and(apartment).and(lit).and(length(vec2(hit.x, hit.z.sub(depth.mul(0.5)))).lessThan(0.22));
    let roomLight: N = roomCol.mul(daylightAt(hit.z).add(electric));
    roomLight = select(troffer, vec3(2.2, 2.15, 2.0), roomLight);
    roomLight = select(pendant, vec3(2.4, 1.9, 1.3), roomLight);

    // One plane of furniture partway in: desks and screens, a sofa and floor lamp, or a lobby desk.
    const zCard: N = depth.mul(fract(seed.mul(3.7)).mul(0.2).add(0.35));
    const tCard: N = zCard.div(dl.z);
    const card: N = vec3(xm, ym, 0).add(dl.mul(tCard));
    const fy: N = card.y.sub(yFloor);
    const fx: N = card.x.sub(fract(seed.mul(5.3)).sub(0.5).mul(hw).mul(0.6));
    const inBand = (v: N, lo: number, hi: number): N => v.greaterThan(lo).and(v.lessThan(hi));
    const desk: N = inBand(fy, 0.70, 0.76).and(abs(fx).lessThan(0.75))
      .or(inBand(fy, 0.25, 0.70).and(abs(fx).lessThan(0.72)))
      .or(inBand(fy, 0.80, 1.15).and(abs(fx.sub(0.15)).lessThan(0.24)))
      .or(inBand(fy, 0.45, 1.05).and(abs(fx.add(0.42)).lessThan(0.2)));
    const sofa: N = inBand(fy, 0.0, 0.42).and(abs(fx).lessThan(0.95))
      .or(inBand(fy, 0.42, 0.85).and(abs(fx).lessThan(0.95)).and(abs(fx).greaterThan(0.75).or(fy.lessThan(0.8))))
      .or(abs(fx.sub(1.25)).lessThan(0.025).and(fy.lessThan(1.5)))
      .or(abs(fx.sub(1.25)).lessThan(0.18).and(inBand(fy, 1.5, 1.75)));
    const counter: N = fy.lessThan(1.05).and(abs(fx).lessThan(1.1))
      .or(abs(fx.sub(1.7)).lessThan(0.3).and(fy.lessThan(0.6)));
    const furniture: N = tCard.lessThan(tHit).and(
      street.and(counter)
        .or(street.not().and(apartment).and(sofa))
        .or(street.not().and(apartment.not()).and(desk)),
    );
    const furnitureCol: N = select(apartment, mix(vec3(0.26, 0.18, 0.12), vec3(0.20, 0.24, 0.30), fract(seed.mul(6.1))),
      vec3(0.09, 0.09, 0.10));
    const interiorLight: N = select(furniture, furnitureCol.mul(daylightAt(zCard).add(electric)), roomLight);

    // Blinds lowered to a different height in each office; curtains drawn part-way in each flat.
    const blindsDown: N = street.not().and(apartment.not()).and(fract(seed.mul(17.1)).lessThan(select(curtain, float(0.4), float(0.6))));
    const blindLine: N = hh.sub(hh.mul(2.0).mul(fract(seed.mul(11.3))).mul(0.8));
    const blinds: N = blindsDown.and(ym.greaterThan(blindLine));
    const slat: N = select(fract(ym.mul(28.0)).lessThan(0.18), float(0.7), float(1.0));
    const drawn: N = apartment.and(ax.greaterThan(hw.mul(fract(seed.mul(9.1)).mul(0.4).add(0.45))));
    const fabric: N = mix(vec3(0.70, 0.66, 0.58), vec3(0.45, 0.30, 0.25), fract(seed.mul(2.9)))
      .mul(sin(xm.mul(38.0)).mul(0.12).add(0.88));
    let behindGlass: N = select(blinds, vec3(0.75, 0.74, 0.70).mul(slat).mul(0.7), interiorLight);
    behindGlass = select(drawn, fabric.mul(0.6), behindGlass);

    const wobble: N = vec3(
      mx_noise_float(vec3(seed.mul(7.3), vUV.x.mul(1.5), 0.3)),
      mx_noise_float(vec3(seed.mul(4.1), vUV.y.mul(1.5), 1.7)),
      0.0,
    ).mul(0.009);
    const reflDir: N = normalize(reflect(viewDir, nrm).add(wobble));
    const skyRefl: N = skyColor(reflDir, this.uSunDir, false);
    const face: N = wgslFn(reflectedFacadeSource)(
      texture(this.reflectionBuildings.texture), positionWorld, reflDir,
      varying(attribute('aGlassOwner', 'float')), this.uSunDir,
    );
    // Mirror the district's six-metre bays and actual curtain, ribbon and punched window bands.
    const style: N = floor(face.z.div(8));
    const exteriorTone: N = precastToneNode(face.z.sub(style.mul(8)));
    const bay: N = abs(fract(face.x.div(6)).sub(0.5)).mul(6);
    const floorZ: N = fract(face.y.div(3.6)).mul(3.6);
    const punched: N = style.equal(1);
    const sill: N = select(style.equal(2), float(0.18), float(0.98));
    const glazingMask: N = smoothstep(sill, sill.add(0.10), floorZ).mul(float(1).sub(smoothstep(2.86, 3.0, floorZ)))
      .mul(float(1).sub(smoothstep(select(punched, float(1.95), float(2.58)), select(punched, float(2.20), float(2.76)), bay)))
      .mul(smoothstep(0.03, 0.12, bay));
    const wall: N = exteriorTone.mul(vec3(0.95, 0.92, 0.86)).mul(face.w.mul(0.82).add(0.20));
    const glazing: N = mix(vec3(0.035, 0.058, 0.082), vec3(0.16, 0.22, 0.27), clamp(reflDir.z.mul(1.4).add(0.20), 0, 1));
    const reflectedSurface: N = select(face.y.lessThan(0), vec3(0.24, 0.23, 0.22), mix(wall, glazing, glazingMask));
    const reflectsBuilding: N = outside.and(face.z.greaterThanEqual(0));
    const exterior: N = select(reflectsBuilding, reflectedSurface, skyRefl);
    const sunSpec: N = select(reflectsBuilding, float(0), pow(max(dot(reflDir, this.uSunDir), 0.0), 64.0));

    // Coated curtain-wall glass is the most reflective and the most tinted; flats and lobbies use
    // clear glass. Schlick Fresnel from each type's reflectance at normal incidence.
    const f0: N = select(street, float(0.05), select(curtain, float(0.24), select(apartment, float(0.07), float(0.12))));
    const schlick: N = f0.add(float(1).sub(f0).mul(pow(float(1).sub(ndotv), 5.0)));
    // (the golden sky and daylit rooms are bright: the coated glass passes less and tints more than clear glass)
    const transmit: N = select(street, float(0.8), select(curtain, float(0.28), select(apartment, float(0.65), float(0.5))));
    const reflTint: N = select(curtain, vec3(0.6, 0.74, 0.82), vec3(0.85, 0.9, 0.93));
    const glassTint: N = vec3(0.56, 0.78, 0.88);
    const glassBodyCol: N = vec3(0.02, 0.03, 0.035);
    const crackGlint: N = vec3(0.11, 0.15, 0.19).mul(crackMask).mul(fresnel.mul(0.75).add(0.25));

    const reflectionOut: N = exterior.mul(reflTint).mul(schlick).add(vec3(1.8, 1.65, 1.4).mul(sunSpec).mul(schlick.mul(0.6).add(0.4)));
    const roomSeen: N = behindGlass.mul(vec3(0.5, 0.6, 0.63)).mul(transmit)
      .mul(float(1).sub(schlick)).mul(float(1).sub(crackMask.mul(0.5)));
    const reflectionIn: N = skyRefl.mul(glassTint).mul(fresnel).mul(0.78).add(vec3(1.8, 1.65, 1.4).mul(sunSpec));
    const glassEmissive: N = select(outside, reflectionOut.add(roomSeen), reflectionIn)
      .add(crackGlint)
      .mul(float(1.0).sub(frameMask));

    const insideOpacity: N = float(0.36).add(fresnel.mul(0.40)).add(crackMask.mul(0.20));
    const baseOpacity: N = clamp(
      mix(select(outside, float(0.97), insideOpacity), float(1.0), frameMask),
      0.0,
      1.0,
    );

    const inMullion: N = frame;
    const pixelVisible: N = inMullion.or(sectorAlive.and(inCenterHole.not()));

    // Number infill: opaque spandrel glass, back-fritted to the facade tone, carrying the painted
    // number across the storey the district reserves for it. It is still glass and breaks as glass.
    const vInk: N = varying(attribute('aGlassInk', 'vec4'));
    const inkCode: N = vInk.z.sub(floor(vInk.z.div(128.0)).mul(128.0));
    const infillTone: N = precastToneNode(floor(vInk.z.div(128.0)));
    const infillInk: N = stencilInkNode(this.digitAtlas, vInk.x.add(xm), vInk.y.add(ym), vInk.w, inkCode.sub(1.0));
    const infillJoint: N = on(edge.lessThan(0.012));
    let infillCol: N = infillTone.mul(0.9).mul(float(1).sub(infillJoint.mul(0.5)));
    infillCol = mix(infillCol,
      select(dot(infillTone, vec3(0.3333)).lessThan(0.3), vec3(0.72, 0.70, 0.64), vec3(0.05, 0.05, 0.055)),
      infillInk.mul(0.9));
    infillCol = mix(infillCol, vec3(0.40, 0.51, 0.57), crackMask.mul(0.5));
    const infillSchlick: N = float(0.04).add(float(0.96).mul(pow(float(1).sub(ndotv), 5.0)));
    const infillEmissive: N = exterior.mul(infillSchlick).add(vec3(1.8, 1.65, 1.4).mul(sunSpec).mul(infillSchlick))
      .add(crackGlint);

    mat.colorNode = select(infill, infillCol,
      mix(mix(glassBodyCol, vec3(0.40, 0.51, 0.57), crackMask.mul(0.65)), frameCol, frameMask));
    mat.emissiveNode = select(infill, infillEmissive, glassEmissive);
    mat.roughnessNode = select(infill, mix(float(0.3), float(0.5), crackMask),
      mix(mix(float(0.05), float(0.38), crackMask), frameRough, frameMask));
    mat.metalnessNode = select(infill, float(0.0), mix(float(0.05), frameMetal, frameMask));
    mat.opacityNode = select(pixelVisible, select(infill, float(1.0), baseOpacity), float(0.0));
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
    mesh.layers.set(AO_PREPASS_SKIP);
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
   * sidewalks, block pads, asphalt streets, lane markings, parking
   * stripes, zebra crossings & stop bars, plus 3D crater subsoil & compacted rubble mounds.
   */
  private setupGround(
    hf: DeformableHeightfield,
    streets: WorldV2Streets,
    districtExtent: number,
    parkingLots: readonly (readonly [number, number])[],
  ): void {
    const { width, height, extent: hfExtent } = hf.config;
    const sidewalk = 4.5; // kerb to the back of the walk, metres
    const blockHalf = (streets.xs.length > 1 ? Math.abs(streets.xs[1] - streets.xs[0]) : 58) / 2 - streets.width / 2;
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
      // Two broad wheel paths in each travelled lane. In crossings the tracks fade, and a little
      // pale desert grit collects against the kerb where tyres rarely pass.
      const fromMedian: N = min(dx, dy);
      const laneOffset: N = fromMedian.sub(2.32).add(mid.sub(0.5).mul(0.46));
      const wheelPath: N = float(1).sub(smoothstep(0.12, 0.57, abs(abs(laneOffset).sub(0.82))))
        .mul(float(1).sub(junction)).mul(broad.mul(0.45).add(0.52));
      const gutter: N = smoothstep(kerb - 0.9, kerb, fromMedian).mul(grit.mul(0.36).add(0.31));
      const asphalt: N = mix(vec3(0.115, 0.112, 0.111), vec3(0.19, 0.167, 0.141), gutter)
        .mul(grit.mul(0.38).add(0.78)).mul(mid.mul(0.3).add(0.82)).mul(float(1).sub(wheelPath.mul(0.2)));
      const deformation = includeDeformation ? buildDeformedGround(mix(padCol, asphalt, road), max(road, pad), grit) : undefined;
      const remainingPaint = deformation?.remainingPaint ?? 1;

      // White lane edges, crossings and stop bars. The painted median breaks before each crossing.
      const marks = (d: N, across: N, nearCross: N): N => {
        const lane: N = smoothstep(0.08, 0.04, abs(d.sub(kerb - 2.5)));
        const clear: N = step(kerb + 4.6, nearCross);
        const zebra: N = step(kerb + 1.2, nearCross)
          .mul(step(nearCross, kerb + 3.8))
          .mul(step(fract(across.div(1.1)), 0.5))
          .mul(step(d, kerb - 0.5));
        const stop: N = smoothstep(0.22, 0.16, abs(nearCross.sub(kerb + 4.4))).mul(step(d, kerb - 0.5));
        return max(lane.mul(clear), max(zebra, stop));
      };
      const paint: N = max(
        marks(dx, p.x, dy).mul(onX),
        marks(dy, p.y, dx).mul(onY),
      )
        .mul(float(1.0).sub(junction))
        .mul(grit.mul(0.5).add(0.5));

      // Pale concrete kerb edging along streets
      const kerbLine: N = max(
        smoothstep(0.16, 0.08, abs(dx.sub(kerb + 0.1))).mul(step(abs(p.y), districtExtent)),
        smoothstep(0.16, 0.08, abs(dy.sub(kerb + 0.1))).mul(step(abs(p.x), districtExtent)),
      ).mul(float(1.0).sub(road));

      // Sidewalks: a 4.5 m band of paler, finer-jointed concrete (1.5 m flags) behind every kerb.
      const nearX: N = step(dx, dy);
      const walk: N = step(min(dx, dy), kerb + sidewalk).mul(float(1.0).sub(road)).mul(pad);
      const flag: N = mix(abs(fract(p.y.div(1.5)).sub(0.5)), abs(fract(p.x.div(1.5)).sub(0.5)), float(1.0).sub(nearX)).mul(1.5);
      const walkCol: N = vec3(0.63, 0.61, 0.57)
        .mul(grit.mul(0.08).add(0.95))
        .mul(mix(0.80, 1.0, smoothstep(0.015, 0.045, flag)))
        .mul(mid.mul(0.12).add(0.92));

      // Open parking lots: asphalt inside the walks, two rows of 4.8 m bays at +-8 m (the cars' rows).
      let lot: N = float(0.0);
      let bay: N = float(0.0);
      for (const [lx, ly] of parkingLots) {
        const ox: N = p.x.sub(lx);
        const oy: N = p.y.sub(ly);
        const inLot: N = step(max(abs(ox), abs(oy)), blockHalf - sidewalk);
        lot = max(lot, inLot);
        const row: N = abs(abs(oy).sub(8.0));
        const divider: N = smoothstep(0.08, 0.04, abs(fract(ox.div(4.8)).sub(0.5)).mul(4.8))
          .mul(step(abs(ox), 4.8 * 3.5 + 0.05))
          .mul(step(row, 2.7));
        const back: N = smoothstep(0.08, 0.04, abs(abs(oy).sub(10.7))).mul(step(abs(ox), 4.8 * 3.5 + 0.05));
        bay = max(bay, max(divider, back).mul(inLot));
      }
      const lotCol: N = vec3(0.15, 0.145, 0.14).mul(grit.mul(0.30).add(0.82)).mul(mid.mul(0.25).add(0.85));

      let col: N = mix(sand, vec3(0.30, 0.23, 0.17), scrub.mul(0.8));
      col = mix(col, padCol, pad);
      col = mix(col, walkCol, walk);
      col = mix(col, mix(lotCol, vec3(0.70, 0.68, 0.60), bay.mul(grit.mul(0.4).add(0.6)).mul(remainingPaint)), lot.mul(pad));
      col = mix(col, vec3(0.66, 0.64, 0.60), kerbLine.mul(pad).mul(remainingPaint));
      col = mix(col, mix(asphalt, vec3(0.64, 0.62, 0.54), paint.mul(remainingPaint)), road);
      const median: N = max(smoothstep(0.085, 0.045, abs(dx.sub(0.13))).mul(onX).mul(step(kerb + 4.6, dy)),
        smoothstep(0.085, 0.045, abs(dy.sub(0.13))).mul(onY).mul(step(kerb + 4.6, dx)));
      col = mix(col, vec3(0.69, 0.45, 0.105), median.mul(grit.mul(0.42).add(0.48)).mul(remainingPaint));

      let rough: N = mix(float(0.96), float(0.82), max(road, lot.mul(pad)));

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

  /**
   * Fracture chunks just spawned as bodies first .. first + count - 1, each with the body it broke
   * from (world-v2.ts spawnVoronoiChunks): its parent's thin axis, for the broken-face shading.
   */
  setChunkParents(first: number, count: number, parents?: readonly number[]): void {
    if (!this.chunkThinAttr) return;
    const thin = this.chunkThinAttr.array as Float32Array;
    for (let i = 0; i < count && first + i < this.maxBodies; i++) {
      const h = parents && parents[i] !== undefined ? this.restBodies[parents[i]]?.halfExtents : undefined;
      thin[first + i] = h ? (h[0] <= h[1] && h[0] <= h[2] ? 0 : h[1] <= h[2] ? 1 : 2) : 3;
    }
    this.chunkThinAttr.needsUpdate = true;
  }

  setBodyCount(n: number): void {
    this.bodyCount = Math.max(0, Math.min(n | 0, this.maxBodies));
    this.shapeGeometries.forEach((geom, shape) => {
      // Fracture chunks (every hull-shaped body) are appended after the district's spawn bodies, all
      // boxes, so each hull mesh draws only the bodies from there on: none until something breaks.
      geom.instanceCount = shape === SHAPE_OBB ? this.bodyCount : Math.max(0, this.bodyCount - this.uFirstChunkBody.value);
    });
  }
  private bodyCount = 0;
  /** The first body that can be a fracture chunk: the count of the district's spawn bodies. */
  private readonly uFirstChunkBody = uniform(0, 'uint');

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

  /**
   * Paint each building's test-article number (world/types.ts Building.stencil): ink placement for
   * every facade body that carries part of it; the panes inside the rectangle become opaque spandrel
   * glass with their share of the digits. Call once the district's bodies are loaded.
   */
  syncBuildingNumbers(source: BuildingNumberSource): void {
    const inkA = this.inkAttrA.array as Float32Array;
    const inkB = this.inkAttrB.array as Float32Array;
    inkA.fill(0);
    inkB.fill(0);
    this.stencilFaceList = [];
    source.district.buildings.forEach((building, k) => {
      const entry = source.buildings[k];
      if (!entry) return;
      const faces = stencilFaces(building);
      this.stencilFaceList.push(...faces);
      stencilBodyInk(faces, source.bodies, entry.bodyOffset, entry.bodyOffset + entry.bodyCount,
        (flags) => (flags & BodyFlag.Facade) !== 0, inkA, inkB);
    });
    this.inkAttrA.needsUpdate = true;
    this.inkAttrB.needsUpdate = true;
    this.uFirstChunkBody.value = source.bodies.length;
    this.restBodies = source.bodies;
    this.setBodyCount(this.bodyCount);
    const towers = pickGlassTowers(source.buildings.map((b) => ({ ...b.spec, center: b.data.center })), source.seed);
    this.kit.build(source.buildings, towers, source.bodies, inkA, inkB);
    this.kitCuts.build(source.buildings, towers);
    // Re-derive pane roles and re-upload the glass on the next sync.
    this.paneRoleSource = null;
    this.lastGlassVersion = -1;
    this.lastGlassCount = -1;
  }

  /**
   * Per pane: 0 for an upper-floor window, 1 for street-level lobby glazing, 2 for the entrance at
   * the middle of each building face's run of street-level panes, 3 for opaque spandrel glass inside
   * a building's number rectangle (its ink goes to aGlassInk). Kept until the pane list changes.
   */
  private paneRoles(panes: readonly GlassPaneState[], count: number): Uint8Array {
    if (panes === this.paneRoleSource && count === this.paneRoleCount) return this.paneRoleCache;
    const roles = new Uint8Array(count);
    const faces = new Map<string, number[]>();
    for (let i = 0; i < count; i++) {
      const p = panes[i];
      if (p.storey !== 0) continue;
      roles[i] = 1;
      const plane = p.pos[0] * p.normal[0] + p.pos[1] * p.normal[1];
      const key = `${Math.round(p.normal[0])},${Math.round(p.normal[1])},${Math.round(plane * 2)}`;
      let list = faces.get(key);
      if (!list) faces.set(key, (list = []));
      list.push(i);
    }
    const along = (i: number) => panes[i].pos[0] * panes[i].right[0] + panes[i].pos[1] * panes[i].right[1];
    for (const list of faces.values()) {
      list.sort((a, b) => along(a) - along(b));
      let run: number[] = [];
      const close = () => {
        if (run.length >= 3) roles[run[Math.floor(run.length / 2)]] = 2;
        run = [];
      };
      for (const i of list) {
        const last = run[run.length - 1];
        if (last !== undefined && along(i) - along(last) > panes[i].halfWidth * 2 + 1.5) close();
        run.push(i);
      }
      close();
    }
    const ink = this.glassInkAttr.array as Float32Array;
    ink.fill(0);
    for (let i = 0; i < count && i * 4 < ink.length; i++) {
      const p = panes[i];
      for (const f of this.stencilFaceList) {
        if (p.normal[0] * f.normal[0] + p.normal[1] * f.normal[1] < 0.9) continue;
        if (!onStencilPlane(f, p.pos[0], p.pos[1])) continue;
        const dx = p.pos[0] - f.centre[0];
        const dy = p.pos[1] - f.centre[1];
        const u0 = dx * f.right[0] + dy * f.right[1];
        const v0 = p.pos[2] - f.centre[2];
        if (Math.abs(u0) > f.width / 2 || Math.abs(v0) > f.height / 2) continue;
        roles[i] = 3;
        ink.set([u0, v0, f.digits + 1 + 128 * f.tone, f.height], i * 4);
        break;
      }
    }
    this.glassInkAttr.needsUpdate = true;
    this.paneRoleSource = panes;
    this.paneRoleCount = count;
    this.paneRoleCache = roles;
    return roles;
  }

  /** Sync the district's glass panes when their fracture state changes. */
  syncGlass(panes: readonly GlassPaneState[], version?: number): void {
    if (!this.glassGeometry) return;
    if (version !== undefined && version === this.lastGlassVersion) return;

    const count = Math.min(panes.length, this.maxGlassPanes);
    const posArr = this.glassPosAttr.array as Float32Array;
    const rightArr = this.glassRightAttr.array as Float32Array;
    const upArr = this.glassUpAttr.array as Float32Array;
    const fracArr = this.glassFracAttr.array as Float32Array;

    const roles = this.paneRoles(panes, count);
    let dirty = count !== this.lastGlassCount;
    for (let i = 0; i < count; i++) {
      const p = panes[i];
      const o = i * 4;
      const mask = p.sectorMask & GLASS_ALL_SECTORS;
      // Role in the integer part, the pane's crack seed in the fraction.
      const seed = roles[i] + Math.min(glassPaneSeed(p), 0.999);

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
        fracArr[o + 2] === mask &&
        fracArr[o + 3] === Math.fround(seed)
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
    this.kit.update(camera);
    this.kitCuts.tick();
    this.fragments?.update(camera.position);
    this.post.render(camera);
  }

  /** What the kit drew from and how many of each node it lists now, for the tools. */
  /** Bodies that just spawned as authored kit fragments (world-v2.ts spawnVoronoiChunks). */
  addKitFragments(frags: readonly { body: number; shapeId: number; parent: number; pos: readonly [number, number, number] }[]): void {
    this.fragments?.add(frags);
  }

  clearKitFragments(): void {
    this.fragments?.clear();
  }

  /** The beams' trench grooves and cut caps (destruction/melt-cut.ts), and the world's clock. */
  syncMelt(marks: readonly MeltMark[], version: number, now: number): void {
    this.meltMarks.sync(marks, version, now);
  }

  /** The halves of pieces the beams have just cut: a half of a kit piece wears its parent's kit. */
  addCutHalves(halves: readonly CutHalfDraw[]): void {
    this.kitCuts.add(halves);
  }

  /** Cut halves whose centre has moved in their parent's frame (the kerf opened as they parted). */
  updateCutHalves(halves: readonly { body: number; offset: number }[]): void {
    this.kitCuts.update(halves);
  }

  clearCutHalves(): void {
    this.kitCuts.clear();
    this.meltMarks.clear();
  }

  /** Marks and cut halves drawn now, for the tools. */
  meltReport(): { grooves: number; caps: number; halves: number } {
    return { ...this.meltMarks.report(), ...this.kitCuts.report() };
  }

  fragmentReport(): ReturnType<KitFragmentMeshes['report']> | null {
    return this.fragments?.report() ?? null;
  }

  kitReport(): ReturnType<KitMeshes['report']> {
    return this.kit.report();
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
    if (this.puffMesh) this.puffMesh.removeFromParent();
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
