// Small shader pieces the body, kit and glass materials share.

import { clamp, cross, float, floor, select, texture, vec2 } from 'three/tsl';
import type * as THREE from 'three/webgpu';
import { STENCIL_GAP, STENCIL_GLYPH_ASPECT, STENCIL_TEXT_HEIGHT } from './stencil-digits.ts';

// TSL nodes have deeply nested generic types that obscure readable shader graphs.
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type N = any;

/** Rotate vector v by unit quaternion q = (x, y, z, w). */
export function rotateByQuat(q: N, v: N): N {
  const t = cross(q.xyz, v).mul(2);
  return v.add(t.mul(q.w)).add(cross(q.xyz, t));
}

/**
 * Ink coverage of a two-digit number painted in a rectangle `rectH` tall: (u, v) are metres from
 * the rectangle's centre, u along the reader's right and v up. `digits` is 0..99.
 */
export function stencilInkNode(atlas: THREE.Texture, u: N, v: N, rectH: N, digits: N): N {
  const textH: N = rectH.mul(STENCIL_TEXT_HEIGHT);
  const digitW: N = textH.div(STENCIL_GLYPH_ASPECT);
  const gap: N = digitW.mul(STENCIL_GAP);
  const second: N = u.greaterThan(0.0);
  const left: N = select(second, gap.mul(0.5), gap.mul(0.5).add(digitW).negate());
  const gu: N = u.sub(left).div(digitW);
  const gv: N = v.add(textH.mul(0.5)).div(textH);
  const tens: N = floor(digits.div(10.0).add(1e-3));
  const digit: N = select(second, digits.sub(tens.mul(10.0)), tens);
  const inside: N = gu.greaterThan(0.0).and(gu.lessThan(1.0)).and(gv.greaterThan(0.0)).and(gv.lessThan(1.0));
  const uv: N = vec2(digit.add(clamp(gu, 0.01, 0.99)).div(10.0), clamp(gv, 0.01, 0.99));
  return texture(atlas, uv).r.mul(select(inside, float(1), float(0)));
}
