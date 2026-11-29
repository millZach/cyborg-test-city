// Zero-copy Three.js WebGPU renderer for the Milestone 1 AVBD Physics Sandbox.
// Owns the GPU body StorageInstancedBufferAttribute (handed directly to GpuAvbdSolver),
// renders OBBs and Voronoi convex hulls directly from GPU memory via TSL, and syncs
// the 3D deformable heightfield mesh whenever its version increments.

import {
  abs,
  cameraPosition,
  cross,
  dot,
  float,
  floatBitsToUint,
  fract,
  instanceIndex,
  length,
  max,
  mix,
  mx_fractal_noise_float,
  mx_noise_float,
  normalGeometry,
  normalize,
  positionGeometry,
  positionWorld,
  pow,
  select,
  sin,
  smoothstep,
  step,
  storage,
  transformNormalToView,
  uint,
  uniform,
  varying,
  vec3,
} from 'three/tsl';
import * as THREE from 'three/webgpu';
import type { DeformableHeightfield } from '../physics/heightfield.ts';
import {
  BODY_STRIDE_FLOATS,
  BODY_VEC4_COUNT,
  BodyFlag,
  type ConvexHullTemplate,
  type PackedHullLibrary,
  SHAPE_OBB,
} from '../physics/types.ts';

// TSL nodes have deeply nested generic types that obscure readable shader graphs.
// eslint-disable-next-line @typescript-eslint/no-explicit-any
type N = any;

export interface SandboxAdapterInfo {
  vendor: string;
  architecture: string;
  description: string;
  fallback: boolean;
}

/** Sun direction (unit vector pointing toward the sun in Z-up world coordinates). */
const SUN_DIR = new THREE.Vector3(-0.68, -0.42, 0.60).normalize();
const HORIZON_COLOR = new THREE.Color(0.84, 0.68, 0.50);

/** Rotate vector v by unit quaternion q = (x, y, z, w). */
function rotateByQuat(q: N, v: N): N {
  const t = cross(q.xyz, v).mul(2);
  return v.add(t.mul(q.w)).add(cross(q.xyz, t));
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

export class SandboxRenderer {
  readonly canvas: HTMLCanvasElement;
  readonly renderer: THREE.WebGPURenderer;
  readonly scene = new THREE.Scene();
  readonly maxBodies: number;

  device!: GPUDevice;
  adapter: SandboxAdapterInfo = { vendor: '', architecture: '', description: '', fallback: false };
  bodiesAttr!: THREE.StorageInstancedBufferAttribute;
  bodyBuffer!: GPUBuffer;

  private bodyNode!: N;
  private readonly uSleepTint = uniform(0);
  private readonly uSunDir = uniform(SUN_DIR.clone());
  private sleepTintOn = false;
  private dome!: THREE.Mesh;
  private shapeGeometries: THREE.InstancedBufferGeometry[] = [];
  private hfMesh: THREE.Mesh | null = null;
  private hfGeometry: THREE.PlaneGeometry | null = null;
  private lastHfVersion = -1;

  constructor(canvas: HTMLCanvasElement, maxBodies: number) {
    this.canvas = canvas;
    this.maxBodies = maxBodies;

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
  ): Promise<{ device: GPUDevice; bodyBuffer: GPUBuffer; adapter: SandboxAdapterInfo }> {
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
      maxStorageBuffersPerShaderStage: Math.min(12, adapter.limits.maxStorageBuffersPerShaderStage),
    };

    await this.renderer.init();
    const backend = this.renderer.backend as N;
    this.device = backend.device as GPUDevice;

    // Create zero-copy StorageInstancedBufferAttribute for all rigid bodies (32 f32 = 8 vec4 per body).
    this.bodiesAttr = new THREE.StorageInstancedBufferAttribute(
      new Float32Array(this.maxBodies * BODY_STRIDE_FLOATS),
      4,
    );
    this.bodyNode = storage(this.bodiesAttr, 'vec4', this.maxBodies * BODY_VEC4_COUNT).toReadOnly();
    backend.createStorageAttribute(this.bodiesAttr);
    const gpuBuf = backend.get(this.bodiesAttr)?.buffer as GPUBuffer | undefined;
    if (!gpuBuf) {
      throw new Error('Three.js WebGPU backend failed to allocate GPU buffer for body storage attribute');
    }
    this.bodyBuffer = gpuBuf;

    this.setupShapeMeshes(hulls);
    this.setupGround(heightfield);
    this.syncHeightfield(heightfield);

    return {
      device: this.device,
      bodyBuffer: this.bodyBuffer,
      adapter: this.adapter,
    };
  }

  private setupLighting(): void {
    const sun = new THREE.DirectionalLight(new THREE.Color(1.0, 0.84, 0.64), 3.3);
    sun.position.copy(SUN_DIR).multiplyScalar(140);
    sun.target.position.set(0, 0, 0);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    Object.assign(sun.shadow.camera, {
      left: -48,
      right: 48,
      top: 48,
      bottom: -48,
      near: 20,
      far: 280,
    });
    sun.shadow.bias = -0.0005;
    sun.shadow.normalBias = 0.04;

    const hemi = new THREE.HemisphereLight(
      new THREE.Color(0.55, 0.72, 0.98),
      new THREE.Color(0.48, 0.35, 0.23),
      0.72,
    );
    hemi.position.set(0, 0, 1);

    this.scene.add(sun, sun.target, hemi);
  }

  private setupSky(): void {
    const dir = normalize(positionWorld.sub(cameraPosition));
    const up = max(dir.z, 0);
    const sd = max(dot(dir, this.uSunDir), 0);

    const low = mix(vec3(0.94, 0.75, 0.53), vec3(0.44, 0.64, 0.90), smoothstep(0.0, 0.18, up));
    const col = mix(low, vec3(0.11, 0.27, 0.62), smoothstep(0.12, 0.85, up))
      .add(vec3(1.0, 0.65, 0.34).mul(pow(sd, 6).mul(0.45)).mul(float(1).sub(up.mul(0.65))))
      .add(vec3(1.0, 0.88, 0.68).mul(pow(sd, 90).mul(1.2)))
      .add(vec3(1.0, 0.95, 0.84).mul(smoothstep(0.9996, 0.9999, dot(dir, this.uSunDir)).mul(40)));

    const skyMat = new THREE.MeshBasicNodeMaterial({
      side: THREE.BackSide,
      depthWrite: false,
      fog: false,
    });
    skyMat.colorNode = mix(vec3(0.48, 0.36, 0.26), col, smoothstep(-0.04, 0.0, dir.z));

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

  private createBodyMaterial(targetShapeId: number): THREE.MeshStandardNodeMaterial {
    const at = instanceIndex.mul(BODY_VEC4_COUNT);
    const posAndInvMass = this.bodyNode.element(at);
    const quat = this.bodyNode.element(at.add(1));
    const angAndFlags = this.bodyNode.element(at.add(3));
    const halfAndShape = this.bodyNode.element(at.add(5));

    const pos: N = posAndInvMass.xyz;
    const halfExtents: N = halfAndShape.xyz;
    const flagsU: N = floatBitsToUint(angAndFlags.w);
    const shapeIdU: N = floatBitsToUint(halfAndShape.w);

    const match: N = shapeIdU.equal(uint(targetShapeId)).and(halfExtents.x.greaterThan(1e-5));
    const localScaled: N = positionGeometry.mul(halfExtents);
    const worldPos: N = rotateByQuat(quat, localScaled).add(pos);

    const localNormal: N = normalize(normalGeometry.div(max(halfExtents, vec3(1e-4))));
    const worldNormal: N = varying(rotateByQuat(quat, localNormal));

    const sleepingF: N = select(flagsU.bitAnd(uint(BodyFlag.Sleeping)).notEqual(uint(0)), float(1), float(0));
    const asphaltF: N = select(flagsU.bitAnd(uint(BodyFlag.Asphalt)).notEqual(uint(0)), float(1), float(0));
    const staticF: N = select(flagsU.bitAnd(uint(BodyFlag.Static)).notEqual(uint(0)), float(1), float(0));

    const instF: N = float(instanceIndex);
    const shadeHash: N = fract(sin(instF.mul(12.9898).add(78.233)).mul(43758.5453));

    const vState: N = varying(vec3(sleepingF, asphaltF, staticF));
    const vHash: N = varying(shadeHash);
    const vLocal: N = varying(localScaled);

    const material = new THREE.MeshStandardNodeMaterial();
    material.positionNode = select(match, worldPos, vec3(0, 0, -5000));
    material.normalNode = transformNormalToView(normalize(worldNormal));

    // Procedural concrete aggregate & weathering in local chunk space so texture rolls with the body.
    const grit = mx_noise_float(vLocal.mul(6.0).add(vHash.mul(17.0))).mul(0.5).add(0.5);
    const cloud = mx_fractal_noise_float(vLocal.mul(1.7).add(vHash.mul(9.0)), 3, 2, 0.5, 1).mul(0.5).add(0.5);
    const grain = cloud.mul(0.24).add(0.84).mul(grit.mul(0.14).add(0.92));

    const isSleeping = vState.x.greaterThan(0.5);
    const isAsphalt = vState.y.greaterThan(0.5);
    const isStatic = vState.z.greaterThan(0.5);

    // Realistic concrete / rubble / asphalt palette.
    const concreteA = vec3(0.44, 0.41, 0.37);
    const concreteB = vec3(0.64, 0.58, 0.49);
    const concreteWarm = vec3(0.55, 0.44, 0.35);
    const concreteBase = mix(mix(concreteA, concreteB, vHash), concreteWarm, smoothstep(0.65, 0.95, vHash));
    const staticCol = vec3(0.36, 0.37, 0.40).mul(grain);
    const asphaltCol = vec3(0.068, 0.070, 0.076).mul(grit.mul(0.42).add(0.76));

    let naturalCol: N = concreteBase.mul(grain);
    naturalCol = select(isStatic, staticCol, naturalCol);
    naturalCol = select(isAsphalt, asphaltCol, naturalCol);

    // Sleep-state visualization palette (T key / ?sleepTint=1):
    // awake = warm terracotta/concrete, sleeping = cool blue-grey, asphalt = dark charcoal.
    const awakeTint = mix(vec3(0.76, 0.34, 0.16), vec3(0.88, 0.49, 0.24), vHash).mul(grain);
    const sleepTint = mix(vec3(0.21, 0.34, 0.48), vec3(0.32, 0.46, 0.60), vHash).mul(grain);
    const asphaltTint = select(
      isSleeping,
      vec3(0.055, 0.062, 0.078),
      vec3(0.13, 0.088, 0.068),
    ).mul(grit.mul(0.4).add(0.78));

    let stateCol: N = select(isSleeping, sleepTint, awakeTint);
    stateCol = select(isStatic, staticCol, stateCol);
    stateCol = select(isAsphalt, asphaltTint, stateCol);

    material.colorNode = mix(naturalCol, stateCol, this.uSleepTint);
    material.roughnessNode = select(isAsphalt, float(0.82), float(0.92));
    material.metalnessNode = float(0.02);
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
    const wz: N = positionWorld.z;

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

    // Crisp subtle range markings on the asphalt pad (crosshair + 10m target ring)
    const r = length(p);
    const ring10 = smoothstep(0.16, 0.06, abs(r.sub(10.0)));
    const ring20 = smoothstep(0.14, 0.05, abs(r.sub(20.0)));
    const axisLine = max(
      smoothstep(0.10, 0.04, abs(p.x)).mul(step(abs(p.y), 21.5)),
      smoothstep(0.10, 0.04, abs(p.y)).mul(step(abs(p.x), 21.5)),
    );
    const paintMask = max(max(ring10, ring20.mul(0.65)), axisLine.mul(0.55)).mul(onPad).mul(grit.mul(0.35).add(0.65));
    const padWithMarks = mix(asphaltCol, vec3(0.66, 0.58, 0.34), paintMask.mul(0.65));

    let groundCol: N = mix(sand, apronCol, onApron);
    groundCol = mix(groundCol, padWithMarks, onPad);

    // Crater interior (z < -0.05): rough brown subsoil, dark scorched center, cracked concrete lip
    const craterNoise = mx_fractal_noise_float(vec3(p.mul(0.55), wz.mul(0.9)), 3, 2, 0.5, 1).mul(0.5).add(0.5);
    const inCrater = smoothstep(-0.04, -0.22, wz);
    const deepScorch = smoothstep(-0.8, -3.6, wz);
    const lipConcrete = smoothstep(-0.03, -0.14, wz).mul(smoothstep(-0.65, -0.22, wz));

    const dirtSubsoil = mix(vec3(0.20, 0.13, 0.08), vec3(0.38, 0.25, 0.15), craterNoise).mul(grit.mul(0.26).add(0.84));
    const craterFloor = mix(dirtSubsoil, vec3(0.08, 0.065, 0.055).add(craterNoise.mul(0.06)), deepScorch.mul(0.75));
    const crackedLip = vec3(0.34, 0.31, 0.27).mul(craterNoise.mul(0.35).add(0.72));

    groundCol = mix(groundCol, craterFloor, inCrater);
    groundCol = mix(groundCol, crackedLip, lipConcrete.mul(0.65));

    // Buckled rim / mound (z > 0.05): upturned dirt & fractured dusty asphalt/concrete
    const inRim = smoothstep(0.04, 0.24, wz);
    const rimCol = mix(vec3(0.33, 0.23, 0.15), vec3(0.48, 0.39, 0.30), craterNoise).mul(grit.mul(0.24).add(0.86));
    groundCol = mix(groundCol, rimCol, inRim.mul(0.92));

    const hfMat = new THREE.MeshStandardNodeMaterial();
    hfMat.colorNode = groundCol;
    hfMat.roughnessNode = mix(float(0.96), float(0.84), onPad.mul(float(1).sub(max(inCrater, inRim))));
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

  setBodyCount(count: number): void {
    const clamped = Math.max(0, Math.min(count, this.maxBodies));
    for (const geom of this.shapeGeometries) {
      geom.instanceCount = clamped;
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
    this.renderer.dispose();
  }
}
