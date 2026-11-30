import * as THREE from 'three/webgpu';
import type { BodySpawn } from '../physics/types.ts';

// Test-article numbers painted on the buildings: our own bold stroke digits, built from line and
// arc strokes rather than a system font, rasterized once into a 10-cell atlas. Each glyph cell is
// 1 wide by 1.6 tall in glyph units.

export const DIGIT_CELL_W = 64;
export const DIGIT_CELL_H = 104;
const GLYPH_ASPECT = 1.6;
const STROKE = 0.155;
/** Superellipse exponent for the bowls: squarer than circles, like a grotesque numeral. */
const SQUARE = 3.2;

type P = [number, number];

function arcPoints(cx: number, cy: number, rx: number, ry: number, fromDeg: number, toDeg: number, steps = 32): P[] {
  const e = 2 / SQUARE;
  const f = (v: number) => Math.sign(v) * Math.abs(v) ** e;
  return Array.from({ length: steps + 1 }, (_, i) => {
    const a = (fromDeg + (toDeg - fromDeg) * i / steps) * Math.PI / 180;
    return [cx + rx * f(Math.cos(a)), cy + ry * f(Math.sin(a))];
  });
}

/** Each digit as polylines in a 1 x 1.6 box, y up. Strokes are STROKE half-width either side. */
const DIGITS: P[][][] = [
  /* 0 */ [arcPoints(0.5, 0.8, 0.33, 0.63, 0, 360, 48)],
  /* 1 */ [[[0.6, 0.17], [0.6, 1.43], [0.27, 1.17]]],
  /* 2 */ [[...arcPoints(0.5, 1.1, 0.33, 0.33, 165, -30), [0.17, 0.17], [0.85, 0.17]]],
  /* 3 */ [[...arcPoints(0.5, 1.15, 0.3, 0.28, 155, -90)], [...arcPoints(0.5, 0.5, 0.34, 0.33, 90, -160)]],
  /* 4 */ [[[0.62, 1.43], [0.15, 0.55], [0.88, 0.55]], [[0.64, 1.43], [0.64, 0.17]]],
  /* 5 */ [[[0.82, 1.43], [0.24, 1.43], [0.2, 0.86], ...arcPoints(0.5, 0.52, 0.34, 0.35, 120, -155)]],
  /* 6 */ [arcPoints(0.5, 0.52, 0.33, 0.35, 0, 360, 40), [[0.17, 0.52], [0.2, 0.95], [0.33, 1.27], [0.55, 1.43], [0.78, 1.38]]],
  /* 7 */ [[[0.15, 1.43], [0.85, 1.43], [0.4, 0.17]]],
  /* 8 */ [arcPoints(0.5, 1.15, 0.28, 0.28, 0, 360, 40), arcPoints(0.5, 0.5, 0.34, 0.33, 0, 360, 40)],
  /* 9 */ [arcPoints(0.5, 1.08, 0.33, 0.35, 0, 360, 40), [[0.83, 1.08], [0.8, 0.65], [0.67, 0.33], [0.45, 0.17], [0.22, 0.22]]],
];

function segmentDistance(px: number, py: number, a: P, b: P): number {
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const t = Math.max(0, Math.min(1, ((px - a[0]) * dx + (py - a[1]) * dy) / (dx * dx + dy * dy || 1)));
  return Math.hypot(px - a[0] - dx * t, py - a[1] - dy * t);
}

/** Ink coverage (0..1) of digit `d` at glyph coordinates (x 0..1, y 0..1.6), anti-aliased over `aa`. */
export function digitCoverage(d: number, x: number, y: number, aa = 0.012): number {
  let dist = Infinity;
  for (const line of DIGITS[d]) {
    for (let i = 0; i < line.length - 1; i++) dist = Math.min(dist, segmentDistance(x, y, line[i], line[i + 1]));
  }
  return Math.max(0, Math.min(1, (STROKE + aa - dist) / (2 * aa)));
}

/** Ten digit cells side by side; red is the ink. Linear-filtered. */
export function createDigitAtlas(): THREE.DataTexture {
  const width = DIGIT_CELL_W * 10;
  const height = DIGIT_CELL_H;
  const pixels = new Uint8Array(width * height * 4);
  for (let d = 0; d < 10; d++) {
    for (let py = 0; py < height; py++) {
      for (let px = 0; px < DIGIT_CELL_W; px++) {
        const x = (px + 0.5) / DIGIT_CELL_W;
        const y = (py + 0.5) / DIGIT_CELL_H * GLYPH_ASPECT;
        const o = (py * width + d * DIGIT_CELL_W + px) * 4;
        const ink = Math.round(digitCoverage(d, x, y, 0.5 / DIGIT_CELL_W) * 255);
        pixels[o] = ink;
        pixels[o + 1] = ink;
        pixels[o + 2] = ink;
        pixels[o + 3] = 255;
      }
    }
  }
  const atlas = new THREE.DataTexture(pixels, width, height);
  atlas.colorSpace = THREE.NoColorSpace;
  atlas.magFilter = THREE.LinearFilter;
  atlas.minFilter = THREE.LinearFilter;
  atlas.generateMipmaps = false;
  atlas.needsUpdate = true;
  return atlas;
}

/** Glyph layout inside a stencil rectangle: digit height as a share of the rectangle's height. */
export const STENCIL_TEXT_HEIGHT = 0.8;
export const STENCIL_GLYPH_ASPECT = GLYPH_ASPECT;
/** Gap between the two digits, as a share of a digit's width. */
export const STENCIL_GAP = 0.14;

export interface StencilRect {
  axis: 0 | 1;
  a0: number;
  a1: number;
  z0: number;
  z1: number;
  mid?: number;
  planes?: [number, number];
}

export interface NumberedBuilding {
  number: string;
  tone: number;
  x: number;
  y: number;
  /** Bounds as built (facades included). */
  lo: readonly number[];
  hi: readonly number[];
  stencil: StencilRect;
}

/** One painted face: the rectangle's centre, the viewer's right along the face, and the number. */
export interface StencilFace {
  /** Outward normal (unit, horizontal). */
  normal: [number, number];
  /** The reader's right along the face: up x normal. */
  right: [number, number];
  /** Rectangle centre in world metres, on the building's middle line. */
  centre: [number, number, number];
  /** The building's outer bound along the normal, from the centre: its facade plane. */
  plane: number;
  width: number;
  height: number;
  /** Two digits as 0..99. */
  digits: number;
  tone: number;
}

/** Whether a point lies on this face's facade plane (within `slack` metres), not a building behind it. */
export function onStencilPlane(f: StencilFace, x: number, y: number, slack = 1.5): boolean {
  const out = (x - f.centre[0]) * f.normal[0] + (y - f.centre[1]) * f.normal[1];
  return out > 2.0 && Math.abs(out - f.plane) < slack;
}

/** Both faces across the stencil axis, as the district describes them (see world/types.ts Building.stencil). */
export function stencilFaces(b: NumberedBuilding): StencilFace[] {
  const s = b.stencil;
  const digits = Number.parseInt(b.number, 10);
  if (!Number.isFinite(digits) || digits < 0 || digits > 99) return [];
  const along = (s.a0 + s.a1) / 2;
  const z = (s.z0 + s.z1) / 2;
  return [1, -1].map((sign): StencilFace => {
    // axis 0: faces look along +-x and the number runs along y; axis 1: faces look along +-y.
    const normal: [number, number] = s.axis === 0 ? [sign, 0] : [0, sign];
    const right: [number, number] = [-normal[1], normal[0]];
    const mid = s.mid ?? (s.axis === 0 ? b.x : b.y);
    const centre: [number, number, number] = s.axis === 0 ? [mid, along, z] : [along, mid, z];
    const k = s.axis === 0 ? 0 : 1;
    const plane = sign > 0 ? (s.planes ? s.planes[1] : b.hi[k]) - centre[k] : centre[k] - (s.planes ? s.planes[0] : b.lo[k]);
    return { normal, right, centre, plane, width: s.a1 - s.a0, height: s.z1 - s.z0, digits, tone: b.tone };
  });
}

/**
 * Per body: where its outward face sits on a painted rectangle. A facade body (thin along the face
 * normal, on that side of the building, overlapping the rectangle) gets
 * a = (u0, v0, right.x, right.y) and b = (digits + 1, rectangle height, 0, 0); others stay zero.
 * u0 and v0 are the body's rest centre in the rectangle's reading frame, from its centre.
 */
export function stencilBodyInk(
  faces: readonly StencilFace[],
  bodies: readonly BodySpawn[],
  first: number,
  end: number,
  isFacade: (flags: number) => boolean,
  inkA: Float32Array,
  inkB: Float32Array,
): number {
  let painted = 0;
  for (let id = first; id < end && id * 4 < inkA.length; id++) {
    const body = bodies[id];
    if (!isFacade(body.flags ?? 0)) continue;
    const [hx, hy, hz] = body.halfExtents;
    for (const f of faces) {
      const thinAlongNormal = f.normal[0] !== 0 ? hx < hy : hy < hx;
      if (!thinAlongNormal) continue;
      if (!onStencilPlane(f, body.pos[0], body.pos[1])) continue;
      const u0 = (body.pos[0] - f.centre[0]) * f.right[0] + (body.pos[1] - f.centre[1]) * f.right[1];
      const v0 = body.pos[2] - f.centre[2];
      const halfAlong = Math.abs(f.right[0]) * hx + Math.abs(f.right[1]) * hy;
      if (Math.abs(u0) - halfAlong > f.width / 2 || Math.abs(v0) - hz > f.height / 2) continue;
      inkA.set([u0, v0, f.right[0], f.right[1]], id * 4);
      inkB.set([f.digits + 1, f.height, f.tone, 0], id * 4);
      painted++;
      break;
    }
  }
  return painted;
}
