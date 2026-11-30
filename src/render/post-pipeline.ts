// The frame after the scene's geometry: ambient occlusion on ambient and indirect light only, and
// haze with aerial perspective.
//
// 1. A depth-and-normal prepass of the scene's big opaque occluders (the standing boxes, the kit,
//    the ground), at half resolution. Objects on layer AO_PREPASS_SKIP stay out of it: drawing
//    every one of the 12 hull meshes, the cars and the debris a second time costs more than the AO
//    they add (measured in .zstack/building-kit/fold-in.result.md).
// 2. Ground-truth AO (three.js GTAONode) from that depth and those normals, denoised into a
//    half-resolution texture.
// 3. The scene pass (4x MSAA) reads that texture as the materials' ambient occlusion
//    (builtinAOContext). three applies it to indirect light only, so it never darkens the sun, and
//    it skips transparent materials, so never the glass. It is this frame's AO: three renders the
//    prepass, AO and denoise first, the moment the scene pass draws its first material.
// 4. Haze from the scene's depth (golden-hour.ts HAZE), the sky left as it is.

import {
  abs,
  builtinAOContext,
  dot,
  exp,
  float,
  getViewPosition,
  length,
  max,
  mix,
  mrt,
  normalize,
  normalView,
  packNormalToRGB,
  pass,
  pow,
  rtt,
  sample,
  screenUV,
  select,
  uniform,
  unpackRGBToNormal,
  vec3,
  vec4,
} from 'three/tsl';
import * as THREE from 'three/webgpu';
import { ao } from 'three/examples/jsm/tsl/display/GTAONode.js';
import { denoise } from 'three/examples/jsm/tsl/display/DenoiseNode.js';
import { HAZE } from './golden-hour.ts';

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type N = any;

/** Objects on this layer are drawn in the frame but left out of the AO prepass. */
export const AO_PREPASS_SKIP = 1;

/**
 * A material may carry a node under this userData key: 1 where the screen-space AO applies, 0
 * where it must not (the kit's opaque spandrel glass shares its material with the aluminium).
 */
export const SCREEN_AO_MASK = 'screenAoMask';

/** The AO's reach and strength (m and unitless), tuned on the district's 6 m bays and 3.6 m storeys. */
const AO = { radius: 2.4, thickness: 2.5, distanceFallOff: 1.0, scale: 1.6, samples: 16, resolution: 0.5 } as const;

export interface PostPipelineOptions {
  /** Leave the AO out (for measuring what it costs). */
  noAo?: boolean;
  /** Show the AO texture instead of the frame. */
  showAo?: boolean;
}

export interface PostPipeline {
  /** Draw the frame through `camera`. */
  render(camera: THREE.Camera): void;
}

export function createPostPipeline(renderer: THREE.WebGPURenderer, scene: THREE.Scene, sunDir: THREE.Vector3, opts: PostPipelineOptions = {}): PostPipeline {
  // (the passes hold one camera; each frame's camera is copied into it)
  const camera = new THREE.PerspectiveCamera(50, 1, 0.25, 14000);
  camera.up.set(0, 0, 1);
  camera.layers.enable(AO_PREPASS_SKIP);
  // (the prepass sees layer 0 only)
  const preCamera = new THREE.PerspectiveCamera(50, 1, 0.25, 14000);
  preCamera.up.set(0, 0, 1);
  const pipeline = new THREE.RenderPipeline(renderer);
  const scenePass = pass(scene, camera, { samples: 4 });
  const colorNode: N = scenePass.getTextureNode('output');
  const depthNode: N = scenePass.getTextureNode('depth');

  let aoNode: N = null;
  if (!opts.noAo) {
    const prePass = pass(scene, preCamera);
    prePass.name = 'AO prepass';
    prePass.transparent = false;
    prePass.setResolutionScale(AO.resolution);
    prePass.setMRT(mrt({ output: packNormalToRGB(normalView) }));
    prePass.getTexture('output').type = THREE.UnsignedByteType;
    const preDepth: N = prePass.getTextureNode('depth');
    const preNormalTex: N = prePass.getTextureNode('output');
    const preNormal: N = sample((uv: N) => unpackRGBToNormal(preNormalTex.sample(uv)));

    const gtao: N = ao(preDepth, preNormal, camera);
    gtao.resolutionScale = AO.resolution;
    gtao.radius.value = AO.radius;
    gtao.thickness.value = AO.thickness;
    gtao.distanceFallOff.value = AO.distanceFallOff;
    gtao.scale.value = AO.scale;
    gtao.samples.value = AO.samples;
    const denoised: N = denoise(gtao.getTextureNode(), preDepth, preNormal, camera);
    denoised.radius.value = 14;
    denoised.lumaPhi.value = 8;
    // Denoised once into a texture, read at each pixel's screen position by the scene's materials.
    aoNode = rtt(denoised, null, null, { type: THREE.HalfFloatType, resolutionScale: AO.resolution });
    aoNode.uvNode = screenUV;
    // (three's builtinAOContext, plus a material's SCREEN_AO_MASK: opaque glass in a shared material takes none)
    const screenAo: N = aoNode.r;
    const aoContext: N = builtinAOContext(screenAo);
    scenePass.contextNode = aoContext;
    const getAO = aoContext.value.getAO;
    aoContext.value.getAO = (input: N, ctx: { material: THREE.Material }): N => {
      const mask: N = ctx.material.userData?.[SCREEN_AO_MASK];
      if (!mask || ctx.material.transparent) return getAO(input, ctx);
      const masked: N = mix(float(1), screenAo, mask);
      return input !== null ? input.mul(masked) : masked;
    };
  }

  const uProjInv = uniform(new THREE.Matrix4());
  const uCamWorld = uniform(new THREE.Matrix4());
  const uCamPos = uniform(new THREE.Vector3());
  const uSun = uniform(sunDir.clone().normalize());

  const depth: N = depthNode.sample(screenUV).r;
  // (only the cleared background is sky: in this projection depth 0.99999 is just 9 km off)
  const isSky: N = depth.greaterThanEqual(1.0);
  const viewPos: N = getViewPosition(screenUV, depth, uProjInv);
  const dist: N = length(viewPos);
  const dirWorld: N = normalize(uCamWorld.mul(vec4(viewPos, 0)).xyz);
  const pz: N = uCamPos.z.add(dirWorld.z.mul(dist));
  // Height fog, density d0 * exp(-z / H), integrated along the ray from the eye to the surface.
  const H = HAZE.scaleHeight;
  const zc: N = max(uCamPos.z, float(0));
  const zp: N = max(pz, float(0));
  const dz: N = zp.sub(zc);
  const level: N = abs(dz).lessThan(0.05);
  const avg: N = select(level, exp(zc.div(-H)), exp(zc.div(-H)).sub(exp(zp.div(-H))).mul(H).div(select(level, float(1), dz)));
  const optical: N = float(HAZE.groundDensity).mul(dist).mul(avg)
    .add(max(dist.sub(HAZE.distanceStart), float(0)).mul(HAZE.distanceDensity));
  const transmit: N = exp(optical.negate());
  const toSun: N = max(dot(dirWorld, uSun), float(0));
  const glow: N = pow(toSun, float(6)).mul(0.75).add(pow(toSun, float(40)).mul(0.6)).clamp(0, 1);
  const hazeCol: N = mix(vec3(HAZE.away.r, HAZE.away.g, HAZE.away.b), vec3(HAZE.sunward.r, HAZE.sunward.g, HAZE.sunward.b), glow);
  const hazed: N = colorNode.rgb.mul(transmit).add(hazeCol.mul(float(1).sub(transmit)));
  pipeline.outputNode = opts.showAo && aoNode ? vec4(vec3(aoNode.r), 1) : vec4(select(isSky, colorNode.rgb, hazed), colorNode.a);

  return {
    render(frameCamera: THREE.Camera) {
      const src = frameCamera as THREE.PerspectiveCamera;
      if (src.isPerspectiveCamera) {
        camera.fov = src.fov;
        camera.aspect = src.aspect;
        camera.near = src.near;
        camera.far = src.far;
        camera.zoom = src.zoom;
      }
      camera.position.copy(frameCamera.position);
      camera.quaternion.copy(frameCamera.quaternion);
      camera.updateProjectionMatrix();
      camera.updateMatrixWorld(true);
      preCamera.copy(camera, false);
      preCamera.layers.set(0);
      preCamera.updateMatrixWorld(true);
      uProjInv.value.copy(camera.projectionMatrixInverse);
      uCamWorld.value.copy(camera.matrixWorld);
      uCamPos.value.copy(camera.position);
      pipeline.render();
    },
  };
}
