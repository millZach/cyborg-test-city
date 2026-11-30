// The four scanned CC0 materials the buildings wear (Poly Haven, 1K, listed in
// THIRD-PARTY-NOTICES.md), and how they are mapped: in each body's own frame, one projection per box
// face or a blend of three on faceted hulls, so a texture stays on a piece as it falls.

import { abs, dot, float, max, pow, select, texture, vec3 } from 'three/tsl';
import * as THREE from 'three/webgpu';

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type N = any;

/** One scanned material: albedo and OpenGL normal map, its real width (m), and its mean linear albedo. */
export interface ScannedMaterial {
  albedo: THREE.Texture;
  normal: THREE.Texture;
  metres: number;
  mean: THREE.Color;
}

export interface ScannedTextures {
  precast: ScannedMaterial;
  broken: ScannedMaterial;
  steel: ScannedMaterial;
  drywall: ScannedMaterial;
}

/** The Poly Haven sets (CC0, listed in THIRD-PARTY-NOTICES.md), 1K, in public/assets/building-kit/textures/. */
const SETS: Record<keyof ScannedTextures, { id: string; metres: number; mean: [number, number, number] }> = {
  precast: { id: 'concrete_wall_009', metres: 1.805, mean: [0.3561, 0.3187, 0.2621] },
  broken: { id: 'gravel_embedded_concrete', metres: 2.0, mean: [0.3094, 0.2825, 0.2393] },
  steel: { id: 'green_metal_rust', metres: 1.0, mean: [0.0499, 0.074, 0.0342] },
  drywall: { id: 'beige_wall_001', metres: 3.0, mean: [0.3404, 0.2622, 0.1879] },
};

/** Load the four scans from the game's base URL. */
export async function loadScannedTextures(base: string): Promise<ScannedTextures> {
  const loader = new THREE.TextureLoader();
  const load = async (file: string, srgb: boolean) => {
    const t = await loader.loadAsync(`${base}assets/building-kit/textures/${file}`);
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    t.anisotropy = 8;
    t.generateMipmaps = true;
    t.minFilter = THREE.LinearMipmapLinearFilter;
    return t;
  };
  const out: Partial<ScannedTextures> = {};
  await Promise.all(
    (Object.keys(SETS) as (keyof ScannedTextures)[]).map(async (k) => {
      const s = SETS[k];
      const [albedo, normal] = await Promise.all([load(`${s.id}_diff_1k.jpg`, true), load(`${s.id}_nor_gl_1k.jpg`, false)]);
      out[k] = { albedo, normal, metres: s.metres, mean: new THREE.Color(...s.mean) };
    }),
  );
  return out as ScannedTextures;
}

/**
 * A texture sampled across a box face in the body's own frame: `local` is the position in metres,
 * `axis` the face's dominant axis (0, 1, 2) as a float node. Returns albedo (rgb) and the normal's
 * tangent-plane offset turned into the body frame (vec3).
 */
export function boxProject(m: ScannedMaterial, local: N, faceNormal: N): { albedo: N; bump: N } {
  const a: N = abs(faceNormal);
  const onX: N = a.x.greaterThanEqual(a.y).and(a.x.greaterThanEqual(a.z));
  const onY: N = onX.not().and(a.y.greaterThanEqual(a.z));
  const uvm: N = select(onX, local.yz, select(onY, local.xz, local.xy));
  const uv: N = uvm.div(m.metres);
  const albedo: N = texture(m.albedo, uv).rgb;
  const t: N = texture(m.normal, uv).xy.mul(2).sub(1);
  // (the map's u and v run along the two axes in the face's plane)
  const bump: N = select(onX, vec3(0, t.x, t.y), select(onY, vec3(t.x, 0, t.y), vec3(t.x, t.y, 0)));
  return { albedo, bump };
}

/** The same, blended over the three axes (for faceted hulls whose faces lie at any angle). */
export function triplanar(m: ScannedMaterial, local: N, faceNormal: N): { albedo: N; bump: N } {
  const w0: N = pow(abs(faceNormal), vec3(4, 4, 4));
  const w: N = w0.div(max(w0.x.add(w0.y).add(w0.z), float(1e-4)));
  const ux: N = local.yz.div(m.metres);
  const uy: N = local.xz.div(m.metres);
  const uz: N = local.xy.div(m.metres);
  const albedo: N = texture(m.albedo, ux).rgb.mul(w.x).add(texture(m.albedo, uy).rgb.mul(w.y)).add(texture(m.albedo, uz).rgb.mul(w.z));
  const tx: N = texture(m.normal, ux).xy.mul(2).sub(1);
  const ty: N = texture(m.normal, uy).xy.mul(2).sub(1);
  const tz: N = texture(m.normal, uz).xy.mul(2).sub(1);
  const bump: N = vec3(0, tx.x, tx.y).mul(w.x).add(vec3(ty.x, 0, ty.y).mul(w.y)).add(vec3(tz.x, tz.y, 0).mul(w.z));
  return { albedo, bump };
}

/** Albedo keeping the scan's own hue, rescaled so its mean is `tone`. */
export function toneKeepHue(m: ScannedMaterial, albedo: N, tone: N): N {
  return albedo.mul(tone).div(vec3(m.mean.r, m.mean.g, m.mean.b));
}

/** Albedo from the scan's brightness only (its hue dropped), rescaled so its mean is `tone`. */
export function toneGrey(m: ScannedMaterial, albedo: N, tone: N): N {
  const meanLum = m.mean.r * 0.2126 + m.mean.g * 0.7152 + m.mean.b * 0.0722;
  return tone.mul(dot(albedo, vec3(0.2126, 0.7152, 0.0722)).div(meanLum));
}

/** Pale precast tones (linear RGB): three close greys, chosen by each building's paint id mod 3. */
export const PRECAST_TONES: readonly (readonly [number, number, number])[] = [[0.6, 0.575, 0.53], [0.57, 0.55, 0.51], [0.62, 0.59, 0.545]];

/** The precast tone node for paint id `paint` (a float node). */
export function precastToneNode(paint: N): N {
  const k: N = paint.sub(paint.div(3.0).floor().mul(3.0));
  const [t0, t1, t2] = PRECAST_TONES;
  return select(abs(k.sub(1.0)).lessThan(0.4), vec3(...t1), select(abs(k.sub(2.0)).lessThan(0.4), vec3(...t2), vec3(...t0)));
}
