import {
  abs,
  clamp,
  float,
  mix,
  mx_noise_float,
  mx_worley_noise_vec2,
  normalWorldGeometry,
  positionWorld,
  smoothstep,
  vec2,
  vec3,
} from 'three/tsl';

// Use the same ground treatment in the city and the sandbox.
// eslint-disable-next-line @typescript-eslint/no-explicit-any
type N = any;

export function buildDeformedGround(paving: N, paved: N, grit: N) {
  const xy = positionWorld.xy;
  const z = positionWorld.z;
  const depth = float(0).sub(z);
  const tilt = float(1).sub(clamp(normalWorldGeometry.z, 0, 1));
  // The inner wall and the lip cross z=0 even though the pavement is still torn there.
  const disturbance = abs(z).add(tilt.mul(0.85));
  const remainingPaint = float(1).sub(smoothstep(0.008, 0.055, disturbance));
  const coverage = smoothstep(0.012, 0.12, disturbance);

  const patch = mx_noise_float(xy.mul(0.74).add(vec2(18.7, -23.1))).mul(0.5).add(0.5);
  const dirt = mix(vec3(0.125, 0.083, 0.058), vec3(0.25, 0.18, 0.12), patch)
    .mul(grit.mul(0.38).add(0.83));
  const scorch = vec3(0.065, 0.053, 0.044).mul(patch.mul(0.36).add(0.82));
  const subsoil = mix(dirt, scorch, smoothstep(0.75, 3.6, depth).mul(0.78));

  // Irregular plates and dark fracture seams keep the rolled lip from reading as one band of dirt.
  const cells = mx_worley_noise_vec2(xy.mul(1.12).add(vec2(z.mul(0.21), z.mul(-0.15))));
  const plate = smoothstep(0.018, 0.15, cells.y.sub(cells.x));
  const brokenPaving = mix(paving.mul(0.47), paving.mul(0.88).add(vec3(0.019, 0.016, 0.013)), patch)
    .mul(plate.mul(0.43).add(0.57))
    .mul(grit.mul(0.34).add(0.82));
  const exposedCut = smoothstep(0.10, 0.74, depth.add(patch.sub(0.5).mul(0.27)));
  const patchyPaving = mix(0.13, 0.98, smoothstep(0.32, 0.67, patch));
  const pavingLeft = paved.mul(patchyPaving).mul(float(1).sub(exposedCut));
  const brokenGround = mix(subsoil, brokenPaving, pavingLeft);

  const rubble = mix(vec3(0.28, 0.25, 0.22), vec3(0.40, 0.37, 0.32), patch)
    .mul(grit.mul(0.36).add(0.82));
  const color = mix(brokenGround, rubble, smoothstep(1.0, 1.7, z));
  return { color, coverage, remainingPaint };
}
