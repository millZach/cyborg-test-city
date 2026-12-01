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
// 5. Smoke and fire (the `smoke` scene) in a pass of their own after the haze, laid over the hazed
//    frame. They are hazed by their own distance in their shader (`hazeAt`), and fade out against
//    the scene's depth (`sceneDistance`) instead of being cut by it. In the scene pass they took the
//    haze of whatever lay behind them: none over the sky, nearly all over the far desert, so a dark
//    cloud in front of the horizon was cut along it into a black band over a pale one. Their cover
//    is capped at SMOKE_MAX_COVER, so the frame always shows through.
// 6. Glows (the `glow` scene: the eye beams) added over the smoked frame, so smoke never covers a
//    beam in front of it. They are hidden behind the scene's surfaces in their own shader
//    (`inFrontOfScene`), as the scene pass's depth test hid them.

import {
  abs,
  builtinAOContext,
  depth as fragmentDepth,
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

/** The most of the frame the smoke and fire may cover at any pixel: never a black-out. */
export const SMOKE_MAX_COVER = 0.86;

/**
 * Height fog, density d0 * exp(-z / H), integrated along the ray from `eye` (world) in direction `dir` (unit) for
 * `dist` metres: how much of what is there comes through (transmit, 0 to 1), and the haze colour that takes the rest.
 */
export function hazeAt(eye: N, dir: N, dist: N, sunDir: N): { transmit: N; colour: N } {
  const pz: N = eye.z.add(dir.z.mul(dist));
  const H = HAZE.scaleHeight;
  const zc: N = max(eye.z, float(0));
  const zp: N = max(pz, float(0));
  const dz: N = zp.sub(zc);
  const level: N = abs(dz).lessThan(0.05);
  const avg: N = select(level, exp(zc.div(-H)), exp(zc.div(-H)).sub(exp(zp.div(-H))).mul(H).div(select(level, float(1), dz)));
  const optical: N = float(HAZE.groundDensity).mul(dist).mul(avg)
    .add(max(dist.sub(HAZE.distanceStart), float(0)).mul(HAZE.distanceDensity));
  const toSun: N = max(dot(dir, sunDir), float(0));
  const glow: N = pow(toSun, float(6)).mul(0.75).add(pow(toSun, float(40)).mul(0.6)).clamp(0, 1);
  return {
    transmit: exp(optical.negate()),
    colour: mix(vec3(HAZE.away.r, HAZE.away.g, HAZE.away.b), vec3(HAZE.sunward.r, HAZE.sunward.g, HAZE.sunward.b), glow),
  };
}

export interface PostPipelineOptions {
  /** Leave the AO out (for measuring what it costs). */
  noAo?: boolean;
  /** Show the AO texture instead of the frame. */
  showAo?: boolean;
}

export interface PostPipeline {
  /** Draw the frame through `camera`. */
  render(camera: THREE.Camera): void;
  /** Smoke and fire: what is added here is drawn after the haze, over the frame (see 5 above), with normal blending. */
  readonly smoke: THREE.Scene;
  /** Metres from the eye to the scene's opaque surface at this pixel (very far over the sky), for the smoke's materials. */
  readonly sceneDistance: N;
  /** Glows: what is added here is drawn after the smoke, added to the frame (see 6 above). */
  readonly glow: THREE.Scene;
  /** 1 where a glow material's fragment lies in front of the scene's surface at its pixel, 0 behind it. */
  readonly inFrontOfScene: N;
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
  const haze = hazeAt(uCamPos, dirWorld, dist, uSun);
  const hazed: N = colorNode.rgb.mul(haze.transmit).add(haze.colour.mul(float(1).sub(haze.transmit)));
  const frame: N = select(isSky, colorNode.rgb, hazed);

  // 5. The smoke, over the hazed frame. Its pass starts clear (black, alpha 0) and, with normal blending, ends
  // with its colour laid over black and its alpha the share of the pixel it covers. The cover is capped, and the
  // smoke's own colour scaled with it.
  renderer.setClearColor(0x000000, 0);
  const smoke = new THREE.Scene();
  smoke.name = 'smoke';
  const smokePass = pass(smoke, camera);
  smokePass.name = 'smoke';
  const smokeTex: N = smokePass.getTextureNode('output');
  const cover: N = smokeTex.a.clamp(0, 1);
  const capped: N = cover.min(SMOKE_MAX_COVER);
  const smoked: N = frame.mul(float(1).sub(capped)).add(smokeTex.rgb.mul(capped.div(max(cover, float(1e-4)))));
  // 6. The glows, added over the smoked frame. Their pass starts clear too; with additive blending its colour is
  // the light they add.
  const glow = new THREE.Scene();
  glow.name = 'glow';
  const glowPass = pass(glow, camera);
  glowPass.name = 'glow';
  const glowTex: N = glowPass.getTextureNode('output');
  pipeline.outputNode = opts.showAo && aoNode ? vec4(vec3(aoNode.r), 1) : vec4(smoked.add(glowTex.rgb), colorNode.a);
  const sceneDistance: N = length(getViewPosition(screenUV, depthNode.sample(screenUV).r, uProjInv));
  const inFrontOfScene: N = select(fragmentDepth.lessThanEqual(depthNode.sample(screenUV).r), float(1), float(0));

  return {
    smoke,
    sceneDistance,
    glow,
    inFrontOfScene,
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
