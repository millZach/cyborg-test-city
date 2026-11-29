import {
  abs, attribute, bitAnd, cameraPosition, clamp, dot, float, floatBitsToUint, instanceIndex,
  max, mix, normalize, positionGeometry, positionWorld, pow, reflect, select, shiftRight,
  smoothstep, uint, varying, vec2, vec3,
} from 'three/tsl';
import * as THREE from 'three/webgpu';
import { DEBRIS_FLAG_SETTLED, DEBRIS_KIND_MASK, DEBRIS_SEED_SHIFT } from '../physics/gpu/debris-sim.ts';
import { DEBRIS_VEC4_COUNT, DebrisKind, type Vec3 } from '../physics/types.ts';

// TSL's nested generics obscure the material graph.
// eslint-disable-next-line @typescript-eslint/no-explicit-any
type N = any;

/** A single thin face with four bevel directions. The vertex shader varies its proportions per shard. */
function buildSliverGeometry(): THREE.InstancedBufferGeometry {
  const outline: readonly Vec3[] = [
    [-0.96, -0.22, 0], [-0.20, -0.38, 0], [1.07, 0.07, 0], [-0.56, 0.36, 0],
  ];
  const positions: number[] = [];
  const edgeWeights: number[] = [];
  const bevelNormals: number[] = [];
  for (let i = 0; i < outline.length; i++) {
    const a = outline[i];
    const b = outline[(i + 1) % outline.length];
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const len = Math.hypot(dx, dy);
    const bevel = [dy * 0.48 / len, -dx * 0.48 / len, 1];
    positions.push(0, 0, 0, ...a, ...b);
    edgeWeights.push(0, 1, 1);
    bevelNormals.push(...bevel, ...bevel, ...bevel);
  }
  const geometry = new THREE.InstancedBufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('aSliverEdge', new THREE.Float32BufferAttribute(edgeWeights, 1));
  geometry.setAttribute('aSliverBevel', new THREE.Float32BufferAttribute(bevelNormals, 3));
  geometry.instanceCount = 0;
  return geometry;
}

export function createGlassDebrisMesh(
  debrisNode: N,
  sunDir: N,
  evaluateSkyColor: (direction: N, sun: N, includeSunDisc: boolean) => N,
  rotateByEuler: (euler: N, direction: N) => N,
): THREE.Mesh<THREE.InstancedBufferGeometry, THREE.MeshBasicNodeMaterial> {
  const index: N = instanceIndex.mul(DEBRIS_VEC4_COUNT);
  const positionAndSize: N = debrisNode.element(index);
  const velocityAndLife: N = debrisNode.element(index.add(1));
  const rotation: N = debrisNode.element(index.add(2)).xyz;
  const colorAndFlags: N = debrisNode.element(index.add(3));
  const flags: N = floatBitsToUint(colorAndFlags.w);
  const liveGlass: N = bitAnd(flags, uint(DEBRIS_KIND_MASK)).equal(uint(DebrisKind.GlassShard))
    .and(positionAndSize.w.greaterThan(1e-4)).and(velocityAndLife.w.greaterThan(1e-4));
  const settled: N = select(bitAnd(flags, uint(DEBRIS_FLAG_SETTLED)).notEqual(uint(0)), float(1), float(0));
  const seed: N = float(bitAnd(shiftRight(flags, uint(DEBRIS_SEED_SHIFT)), uint(0xff))).div(255);
  const fade: N = smoothstep(0, 0.55, velocityAndLife.w);

  const width: N = seed.mul(seed).mul(0.56).add(0.28);
  const length: N = float(1.25).sub(seed.mul(0.35));
  const shear: N = seed.sub(0.5).mul(0.65);
  const x: N = positionGeometry.x;
  const y: N = positionGeometry.y;
  const profile: N = vec3(x.mul(length), y.mul(width).add(x.mul(shear)), 0);
  const local: N = profile.mul(positionAndSize.w.mul(fade));
  const worldPos: N = rotateByEuler(rotation, local).add(positionAndSize.xyz);

  const vEdge: N = varying(attribute('aSliverEdge', 'float'));
  const vFaceNormal: N = varying(rotateByEuler(rotation, vec3(0, 0, 1)));
  const vBevelNormal: N = varying(rotateByEuler(rotation, attribute('aSliverBevel', 'vec3')));
  const vTint: N = varying(colorAndFlags.xyz);
  const vState: N = varying(vec2(settled, fade));

  const edge: N = smoothstep(0.65, 0.95, vEdge);
  const bevel: N = mix(vFaceNormal, vBevelNormal, edge);
  const normal: N = normalize(bevel);
  const view: N = normalize(positionWorld.sub(cameraPosition));
  const facing: N = clamp(abs(dot(view, normal)), 0, 1);
  const fresnel: N = pow(float(1).sub(facing), 5);
  const reflection: N = reflect(view, normal);
  const sky: N = evaluateSkyColor(reflection, sunDir, false);
  const glint: N = pow(max(dot(reflection, sunDir), 0), 48).mul(mix(float(0.28), float(0.09), vState.x));
  const faceColor: N = mix(vTint.mul(vec3(0.32, 0.70, 0.72)), sky.mul(0.83), fresnel.mul(0.55).add(0.14));
  // Tinted cut edges alternate with a sky reflection as the bevel turns.
  const bevelLight: N = smoothstep(0.10, 0.88, dot(normal, sunDir));
  const edgeColor: N = mix(vec3(0.022, 0.095, 0.082), sky.mul(vec3(0.87, 1.05, 1.10)), bevelLight.mul(0.8));
  const faceAlpha: N = fresnel.mul(0.29).add(0.20);
  const edgeAlpha: N = fresnel.mul(0.16).add(0.64);

  // A sparse, low-opacity batch can let opaque scene color show through without sorting GPU slots on the CPU.
  const material = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide });
  material.forceSinglePass = true;
  material.positionNode = select(liveGlass, worldPos, vec3(0, 0, -5000));
  material.colorNode = mix(faceColor, edgeColor, edge).add(vec3(0.94, 0.92, 0.82).mul(glint.mul(edge)));
  material.opacityNode = mix(faceAlpha, edgeAlpha, edge).mul(vState.y);

  const mesh = new THREE.Mesh(buildSliverGeometry(), material);
  mesh.frustumCulled = false;
  mesh.renderOrder = 2;
  return mesh;
}
