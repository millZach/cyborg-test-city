// The city's light: a low golden-hour sun, a clear pale blue-teal sky warm only toward it, a strong
// sky fill and warm desert bounce, and the haze that fades the city's edge and the mesas. Tuned
// against Zach's reference frames (laser-2.45 and laser-3.35 in .zstack/city-expansion/).

import { dot, float, max, mix, mx_fractal_noise_float, pow, smoothstep, vec3 } from 'three/tsl';
import * as THREE from 'three/webgpu';

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type N = any;

/** The sun, 11 degrees up from the west-north-west (Z-up, unit). */
export const SUN_DIR = new THREE.Vector3(-0.9, 0.3, 0.19).normalize();
export const SUN_COLOR = new THREE.Color(1.0, 0.7, 0.44);
export const SUN_INTENSITY = 3.9;

/** Sky fill from above and warm bounce off the sunlit desert, so faces turned from the sun stay pale concrete. */
export const SKY_FILL = new THREE.Color(0.6, 0.71, 0.84);
export const GROUND_BOUNCE = new THREE.Color(0.8, 0.64, 0.48);
export const FILL_INTENSITY = 1.15;

/**
 * The haze (post-pipeline.ts): a light exponential height fog, so the street and buildings 100 to
 * 150 m off stay crisp, plus a distance haze past `distanceStart`, so the city's edge softens and
 * the mesas fade. Its colour is the pale cool air, warming toward the sun.
 */
export const HAZE = {
  groundDensity: 0.00105,
  scaleHeight: 70,
  distanceStart: 300,
  distanceDensity: 0.00034,
  away: new THREE.Color(0.6, 0.63, 0.64),
  sunward: new THREE.Color(1.15, 0.9, 0.62),
} as const;

/**
 * The sky's colour in direction `dir` (unit, world): a pale band at the horizon, blue-teal
 * overhead, a warm glow only toward the low sun, and, on the dome (`withSunAndCloud`), the sun's
 * disc and thin warm wisps. Reflections use it without the disc and wisps.
 */
export function skyColor(dir: N, sunDir: N, withSunAndCloud: boolean): N {
  const up: N = max(dir.z, 0);
  const sd: N = max(dot(dir, sunDir), 0);
  const band: N = mix(vec3(0.74, 0.79, 0.8), vec3(0.5, 0.64, 0.72), smoothstep(0.0, 0.25, up));
  let col: N = mix(band, vec3(0.26, 0.43, 0.58), smoothstep(0.2, 0.95, up))
    .add(vec3(1.0, 0.6, 0.3).mul(pow(sd, 6).mul(0.7)).mul(float(1).sub(up.mul(0.7))))
    .add(vec3(1.0, 0.8, 0.55).mul(pow(sd, 48).mul(1.8)));
  if (withSunAndCloud) {
    const p: N = dir.xy.div(dir.z.add(0.2));
    const wisp: N = smoothstep(0.25, 0.9, mx_fractal_noise_float(vec3(p.x.mul(0.7), p.y.mul(2.1), 1.7), 4, 2, 0.55, 1))
      .mul(smoothstep(0.015, 0.2, dir.z))
      .mul(0.22);
    col = mix(col, vec3(0.95, 0.85, 0.75).mul(sd.mul(0.5).add(0.7)), wisp);
    col = col.add(vec3(1.0, 0.86, 0.62).mul(smoothstep(0.99972, 0.9999, dot(dir, sunDir)).mul(50)));
  }
  // (below the horizon: the desert floor's warm brown)
  return mix(vec3(0.55, 0.47, 0.38), col, smoothstep(-0.03, 0.0, dir.z));
}
