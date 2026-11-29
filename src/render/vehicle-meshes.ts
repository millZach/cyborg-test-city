import * as THREE from 'three/webgpu';
import type { CarPartMeta } from '../destruction/cars-props.ts';
import type { Vec3 } from '../physics/types.ts';
import { SIDEWALL_RADIUS, TREAD_HALF_WIDTH, TYRE_SIDES } from '../physics/tyre-profile.ts';

// One instanced mesh per part kind. Each mesh is authored in metres in the parked car's frame
// (x forward, y left, z up, ground at z = 0), then mapped into the part's normalized OBB frame so
// the vertex shader scales it by the body's live half extents. The solver's boxes and tyre contact
// rings are unchanged; only what is drawn on them is.

type VehicleShape = 'chassis' | 'cabin' | 'hood' | 'trunk' | 'door-l' | 'door-r' | 'wheel';
const SHAPE_ORDER: readonly VehicleShape[] = ['chassis', 'cabin', 'hood', 'trunk', 'door-l', 'door-r', 'wheel'];

export const VehicleSurface = {
  Paint: 0,
  Window: 1,
  Rubber: 2,
  Hub: 3,
  Headlight: 4,
  Taillight: 5,
  Trim: 6,
  Underbody: 7,
  Mechanical: 8,
  Interior: 9,
  Plate: 10,
} as const;

/** Low-resolution sky and pavement radiance for the vehicle material's indirect reflection. */
export function createVehicleEnvironment(): THREE.DataTexture {
  const width = 64;
  const height = 32;
  const pixels = new Uint8Array(width * height * 4);
  const pavement: Vec3 = [0.24, 0.21, 0.18];
  const horizon: Vec3 = [0.57, 0.61, 0.65];
  const sky: Vec3 = [0.41, 0.57, 0.80];
  for (let y = 0; y < height; y++) {
    const elevation = ((y + 0.5) / height - 0.5) * Math.PI;
    for (let x = 0; x < width; x++) {
      // Three's atlas uses Y as polar up, while the scene's vertical direction is Z.
      const azimuth = ((x + 0.5) / width - 0.5) * 2 * Math.PI;
      const up = Math.cos(elevation) * Math.sin(azimuth);
      const color = up > 0
        ? interpolate(horizon, sky, up)
        : interpolate(horizon, pavement, Math.sqrt(-up));
      const offset = (y * width + x) * 4;
      pixels[offset] = Math.round(color[0] * 255);
      pixels[offset + 1] = Math.round(color[1] * 255);
      pixels[offset + 2] = Math.round(color[2] * 255);
      pixels[offset + 3] = 255;
    }
  }
  const environment = new THREE.DataTexture(pixels, width, height);
  environment.mapping = THREE.EquirectangularReflectionMapping;
  environment.colorSpace = THREE.LinearSRGBColorSpace;
  environment.wrapS = THREE.RepeatWrapping;
  environment.magFilter = THREE.LinearFilter;
  environment.minFilter = THREE.LinearFilter;
  environment.needsUpdate = true;
  return environment;
}

function interpolate(a: Vec3, b: Vec3, t: number): Vec3 {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

function sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function normalize(a: Vec3): Vec3 {
  const l = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
}

function smoothstep(e0: number, e1: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
}

/** Newell normal of a planar-ish polygon (unnormalized). */
function polygonNormal(vertices: readonly Vec3[]): Vec3 {
  const n: Vec3 = [0, 0, 0];
  for (let i = 0; i < vertices.length; i++) {
    const a = vertices[i];
    const b = vertices[(i + 1) % vertices.length];
    n[0] += (a[1] - b[1]) * (a[2] + b[2]);
    n[1] += (a[2] - b[2]) * (a[0] + b[0]);
    n[2] += (a[0] - b[0]) * (a[1] + b[1]);
  }
  return n;
}

/** Triangle soup in car-frame metres with one surface id per triangle. */
class PartBuilder {
  readonly positions: number[] = [];
  readonly surfaces: number[] = [];

  get triangleCount(): number {
    return this.surfaces.length;
  }

  tri(a: Vec3, b: Vec3, c: Vec3, surface: number): void {
    const n = cross(sub(b, a), sub(c, a));
    if (dot(n, n) < 1e-16) return;
    this.positions.push(...a, ...b, ...c);
    this.surfaces.push(surface);
  }

  /** Convex polygon as a fan. With a hint, the winding is flipped so the face looks along it. */
  poly(vertices: readonly Vec3[], surface: number, hint?: Vec3): void {
    let v = vertices;
    if (hint && dot(polygonNormal(v), hint) < 0) v = [...v].reverse();
    for (let i = 1; i < v.length - 1; i++) this.tri(v[0], v[i], v[i + 1], surface);
  }

  /** Axis-aligned box; `faces` picks a surface per face (+x, -x, +y, -y, +z, -z). */
  box(min: Vec3, max: Vec3, surface: number | readonly number[]): void {
    const s = (i: number) => (typeof surface === 'number' ? surface : surface[i]);
    const [x0, y0, z0] = min;
    const [x1, y1, z1] = max;
    this.poly([[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]], s(0), [1, 0, 0]);
    this.poly([[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]], s(1), [-1, 0, 0]);
    this.poly([[x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0]], s(2), [0, 1, 0]);
    this.poly([[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]], s(3), [0, -1, 0]);
    this.poly([[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], s(4), [0, 0, 1]);
    this.poly([[x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [x1, y0, z0]], s(5), [0, 0, -1]);
  }

  /** Append an ExtrudeGeometry's triangles through a proper rotation, classified per triangle. */
  appendExtrusion(
    geometry: THREE.BufferGeometry,
    map: (p: Vec3) => Vec3,
    classify: (centroid: Vec3, normal: Vec3) => number,
  ): void {
    const source = geometry.index ? geometry.toNonIndexed() : geometry;
    const p = source.getAttribute('position');
    for (let i = 0; i < p.count; i += 3) {
      const a = map([p.getX(i), p.getY(i), p.getZ(i)]);
      const b = map([p.getX(i + 1), p.getY(i + 1), p.getZ(i + 1)]);
      const c = map([p.getX(i + 2), p.getY(i + 2), p.getZ(i + 2)]);
      const n = normalize(cross(sub(b, a), sub(c, a)));
      const centroid: Vec3 = [(a[0] + b[0] + c[0]) / 3, (a[1] + b[1] + c[1]) / 3, (a[2] + b[2] + c[2]) / 3];
      this.tri(a, b, c, classify(centroid, n));
    }
    if (source !== geometry) source.dispose();
    geometry.dispose();
  }

  /** Apply a deformation to every vertex added since `fromTriangle`. */
  deform(fn: (p: Vec3) => Vec3, fromTriangle = 0): void {
    for (let i = fromTriangle * 9; i < this.positions.length; i += 3) {
      const q = fn([this.positions[i], this.positions[i + 1], this.positions[i + 2]]);
      this.positions[i] = q[0];
      this.positions[i + 1] = q[1];
      this.positions[i + 2] = q[2];
    }
  }

  /** Copy triangles [from, to) mirrored across y = 0, keeping them front-facing. */
  mirrorY(from: number, to: number, surfaceMap?: (surface: number) => number): void {
    for (let t = from; t < to; t++) {
      const o = t * 9;
      const at = (k: number): Vec3 => [this.positions[o + k * 3], -this.positions[o + k * 3 + 1], this.positions[o + k * 3 + 2]];
      const s = this.surfaces[t];
      this.tri(at(0), at(2), at(1), surfaceMap ? surfaceMap(s) : s);
    }
  }

  /** Reversed copies of triangles [from, to) scaled about `center`: the inner face of a shell. */
  innerShell(from: number, to: number, center: Vec3, scale: number, surface: number): void {
    for (let t = from; t < to; t++) {
      // Glass has no inner copy, so a shell whose windows have burnt out is open to look into.
      if (this.surfaces[t] === VehicleSurface.Window) continue;
      const o = t * 9;
      const at = (k: number): Vec3 => [0, 1, 2].map((j) =>
        center[j] + (this.positions[o + k * 3 + j] - center[j]) * scale) as Vec3;
      this.tri(at(0), at(2), at(1), surface);
    }
  }

  /** Lathe around the y axis (the wheel axle) on the solver's tyre angles. */
  lathe(
    profile: readonly [number, number][],
    sides: number,
    surface: number | ((segment: number) => number),
    toMetric: (r: number, y: number, angle: number) => Vec3,
  ): void {
    for (let k = 0; k < profile.length - 1; k++) {
      const [r0, y0] = profile[k];
      const [r1, y1] = profile[k + 1];
      const s = typeof surface === 'number' ? surface : surface(k);
      // Segment normal in (r, y), turned so it faces away from the solid.
      const nr = -(y1 - y0);
      const ny = r1 - r0;
      for (let i = 0; i < sides; i++) {
        const a0 = -i * Math.PI * 2 / sides;
        const a1 = -(i + 1) * Math.PI * 2 / sides;
        const mid = (a0 + a1) * 0.5;
        const hint: Vec3 = [nr * Math.cos(mid), ny, nr * Math.sin(mid)];
        this.poly([toMetric(r0, y0, a0), toMetric(r0, y0, a1), toMetric(r1, y1, a1), toMetric(r1, y1, a0)], s, hint);
      }
    }
  }

  /**
   * A planar quad (b0, b1 along the bottom; t1, t0 along the top) cut into a grid. Glass cells are
   * set back into the body behind a dark seal; the rest is the frame surface.
   */
  punchedQuad(
    corners: [Vec3, Vec3, Vec3, Vec3],
    sBreaks: readonly number[],
    tBreaks: readonly number[],
    isGlass: (si: number, ti: number) => boolean,
    frameSurface: number,
    outward: Vec3,
    inset = 0.012,
    bottomSurface = frameSurface,
  ): void {
    const [b0, b1, t1, t0] = corners;
    let n = normalize(polygonNormal([b0, b1, t1, t0]));
    if (dot(n, outward) < 0) n = [-n[0], -n[1], -n[2]];
    const at = (s: number, t: number): Vec3 => interpolate(interpolate(b0, b1, s), interpolate(t0, t1, s), t);
    for (let ti = 0; ti < tBreaks.length - 1; ti++) {
      for (let si = 0; si < sBreaks.length - 1; si++) {
        const q: Vec3[] = [
          at(sBreaks[si], tBreaks[ti]), at(sBreaks[si + 1], tBreaks[ti]),
          at(sBreaks[si + 1], tBreaks[ti + 1]), at(sBreaks[si], tBreaks[ti + 1]),
        ];
        if (!isGlass(si, ti)) {
          this.poly(q, ti === 0 ? bottomSurface : frameSurface, n);
          continue;
        }
        const g = q.map((p): Vec3 => [p[0] - n[0] * inset, p[1] - n[1] * inset, p[2] - n[2] * inset]);
        this.poly(g, VehicleSurface.Window, n);
        for (let e = 0; e < 4; e++) {
          const e1 = (e + 1) % 4;
          const mid = interpolate(interpolate(q[e], q[e1], 0.5), interpolate(g[e], g[e1], 0.5), 0.5);
          const center = interpolate(interpolate(g[0], g[2], 0.5), interpolate(g[1], g[3], 0.5), 0.5);
          this.poly([q[e], q[e1], g[e1], g[e]], VehicleSurface.Trim, sub(center, mid));
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Car-frame body shape shared by every painted panel
// ---------------------------------------------------------------------------

const ARCH_X = 1.35;
const ARCH_Z = 0.34;
const ARCH_R = 0.40;
const BODY_HALF_WIDTH = 0.935;

/** Plan-view nose and tail rounding plus tumblehome; panels share it so their shut lines meet. */
function bodyWidthScale(x: number, z: number): number {
  const t = Math.min(1, Math.max(0, (Math.abs(x) - 1.55) / 0.56));
  const plan = 1 - 0.10 * t * t;
  const low = Math.min(1, Math.max(0, (0.47 - z) / 0.17));
  const high = Math.min(1, Math.max(0, (z - 0.70) / 0.09));
  return plan * (1 - 0.035 * low * low - 0.02 * high * high);
}

function deformBody(p: Vec3): Vec3 {
  return [p[0], p[1] * bodyWidthScale(p[0], p[2]), p[2]];
}

function arc(cx: number, cz: number, r: number, fromDeg: number, toDeg: number, steps: number): [number, number][] {
  const out: [number, number][] = [];
  for (let i = 0; i <= steps; i++) {
    const a = (fromDeg + (toDeg - fromDeg) * (i / steps)) * Math.PI / 180;
    out.push([cx + r * Math.cos(a), cz + r * Math.sin(a)]);
  }
  return out;
}

function makeShape(points: readonly [number, number][]): THREE.Shape {
  // Drop near-duplicate neighbours (arc ends meeting literal corners): a zero-length edge breaks
  // the extrusion's bevel offset.
  const kept: [number, number][] = [];
  for (const p of points) {
    const last = kept[kept.length - 1];
    if (!last || Math.hypot(p[0] - last[0], p[1] - last[1]) > 1e-3) kept.push(p);
  }
  while (kept.length > 3 && Math.hypot(kept[0][0] - kept[kept.length - 1][0], kept[0][1] - kept[kept.length - 1][1]) <= 1e-3) kept.pop();
  return new THREE.Shape(kept.map(([x, y]) => new THREE.Vector2(x, y)));
}

interface Bevel {
  thickness: number;
  size: number;
  segments: number;
}

/** Split long edges so the body taper bends caps and walls through the same vertices. */
function densify(points: readonly [number, number][], maxEdge: number): [number, number][] {
  const out: [number, number][] = [];
  for (let i = 0; i < points.length; i++) {
    const a = points[i];
    const b = points[(i + 1) % points.length];
    const steps = Math.max(1, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / maxEdge));
    for (let k = 0; k < steps; k++) out.push([a[0] + (b[0] - a[0]) * k / steps, a[1] + (b[1] - a[1]) * k / steps]);
  }
  return out;
}

function extrudeProfile(points: readonly [number, number][], span: number, bevel: Bevel): THREE.ExtrudeGeometry {
  return new THREE.ExtrudeGeometry(makeShape(densify(points, 0.25)), {
    depth: Math.max(1e-4, span - 2 * bevel.thickness),
    steps: 1,
    curveSegments: 1,
    bevelEnabled: true,
    bevelThickness: bevel.thickness,
    bevelSize: bevel.size,
    bevelOffset: -bevel.size,
    bevelSegments: bevel.segments,
  });
}

/** Side profile (x, z) extruded across y in [y0, y1]. */
function extrudeAcrossY(b: PartBuilder, points: readonly [number, number][], y0: number, y1: number, bevel: Bevel,
  classify: (c: Vec3, n: Vec3) => number): void {
  const geometry = extrudeProfile(points, y1 - y0, bevel);
  const top = y1 - bevel.thickness;
  b.appendExtrusion(geometry, ([sx, sy, sz]) => [sx, top - sz, sy], classify);
}

/** Cross-section (y, z) extruded along x in [x0, x1]. */
function extrudeAlongX(b: PartBuilder, points: readonly [number, number][], x0: number, x1: number, bevel: Bevel,
  classify: (c: Vec3, n: Vec3) => number): void {
  const geometry = extrudeProfile(points, x1 - x0, bevel);
  const start = x0 + bevel.thickness;
  b.appendExtrusion(geometry, ([sx, sy, sz]) => [start + sz, sx, sy], classify);
}

function profileX(points: readonly [number, number][], z: number): number {
  for (let i = 0; i < points.length - 1; i++) {
    const [xa, za] = points[i];
    const [xb, zb] = points[i + 1];
    if ((z - za) * (z - zb) <= 0 && za !== zb) return xa + (xb - xa) * (z - za) / (zb - za);
  }
  return points[points.length - 1][0];
}

function inArch(c: Vec3): boolean {
  const dx = Math.abs(c[0]) - ARCH_X;
  const dz = c[2] - ARCH_Z;
  return Math.hypot(dx, dz) < ARCH_R + 0.045 && c[2] > 0.29;
}

const FRONT_FACE: [number, number][] = [[2.10, 0.44], [2.115, 0.52], [2.12, 0.62], [2.11, 0.70], [2.085, 0.755], [2.04, 0.785]];
const REAR_FACE: [number, number][] = [[-2.10, 0.44], [-2.105, 0.50], [-2.11, 0.58], [-2.10, 0.70], [-2.08, 0.76], [-2.04, 0.785]];

/** A strip that follows a front or rear profile between heights, set just proud of it. */
function profileStrip(b: PartBuilder, face: readonly [number, number][], zs: readonly number[], y0: number, y1: number,
  proud: number, surface: number): void {
  const dir = face[0][0] > 0 ? 1 : -1;
  for (let i = 0; i < zs.length - 1; i++) {
    const xa = profileX(face, zs[i]) + dir * proud;
    const xb = profileX(face, zs[i + 1]) + dir * proud;
    b.poly([[xa, y0, zs[i]], [xa, y1, zs[i]], [xb, y1, zs[i + 1]], [xb, y0, zs[i + 1]]], surface, [dir, 0, 0]);
  }
}

function buildChassis(b: PartBuilder): void {
  const front = arc(ARCH_X, ARCH_Z, ARCH_R, 165.52, 14.48, 12);
  const rear = arc(-ARCH_X, ARCH_Z, ARCH_R, 165.52, 14.48, 12);
  const upper: [number, number][] = [
    [-2.10, 0.44], ...rear, ...front, [2.10, 0.44],
    ...FRONT_FACE.slice(1),
    ...[...REAR_FACE].reverse().slice(0, -1),
  ];
  extrudeAcrossY(b, upper, -BODY_HALF_WIDTH, BODY_HALF_WIDTH, { thickness: 0.04, size: 0.012, segments: 2 }, (c, n) => {
    if (Math.abs(n[1]) > 0.9) return VehicleSurface.Paint;
    if (inArch(c)) return VehicleSurface.Underbody;
    if (n[2] < -0.7) return VehicleSurface.Underbody;
    if (n[2] > 0.7 && Math.abs(c[1]) < 0.86) return VehicleSurface.Underbody;
    return VehicleSurface.Paint;
  });

  // Black lower cladding: bumper valences and the sill between the arches.
  const trimBevel = { thickness: 0.025, size: 0.022, segments: 1 };
  const trimClass = (c: Vec3, n: Vec3) => (inArch(c) || n[2] < -0.7 ? VehicleSurface.Underbody : VehicleSurface.Trim);
  const lowHalf = BODY_HALF_WIDTH - 0.018;
  extrudeAcrossY(b, [
    [1.7485, 0.305], [2.00, 0.305], [2.075, 0.35], [2.10, 0.44], ...arc(ARCH_X, ARCH_Z, ARCH_R, 14.48, -5.02, 4),
  ], -lowHalf, lowHalf, trimBevel, trimClass);
  extrudeAcrossY(b, [
    [-0.9515, 0.305], [0.9515, 0.305], ...arc(ARCH_X, ARCH_Z, ARCH_R, 185.02, 165.52, 4).slice(1, -1),
    [0.963, 0.44], [-0.963, 0.44], ...arc(-ARCH_X, ARCH_Z, ARCH_R, 14.48, -5.02, 4).slice(1, -1),
  ], -lowHalf, lowHalf, trimBevel, trimClass);
  extrudeAcrossY(b, [
    [-2.00, 0.305], [-1.7485, 0.305], ...arc(-ARCH_X, ARCH_Z, ARCH_R, 185.02, 165.52, 4).slice(1),
    [-2.10, 0.44], [-2.075, 0.35],
  ], -lowHalf, lowHalf, trimBevel, trimClass);

  // Fenders rise to the hood line beside the hood; the rear quarters beside the trunk lid.
  const fenderBevel = { thickness: 0.02, size: 0.02, segments: 1 };
  const fenderClass = (_c: Vec3, n: Vec3) => (n[2] < -0.7 ? VehicleSurface.Underbody : VehicleSurface.Paint);
  const frontFender: [number, number][] = [
    [0.80, 0.758], [2.075, 0.758], [2.09, 0.80], [2.07, 0.85], [2.0, 0.89], [1.9, 0.903], [0.80, 0.905],
  ];
  const rearQuarter: [number, number][] = [
    [-2.075, 0.758], [-0.96, 0.758], [-0.96, 0.905], [-1.9, 0.903], [-2.0, 0.89], [-2.07, 0.85], [-2.09, 0.80],
  ];
  for (const profile of [frontFender, rearQuarter]) {
    // Five millimetres proud of the body side, so the two never share a plane.
    extrudeAcrossY(b, profile, 0.862, BODY_HALF_WIDTH + 0.005, fenderBevel, fenderClass);
    extrudeAcrossY(b, profile, -BODY_HALF_WIDTH - 0.005, -0.862, fenderBevel, fenderClass);
  }

  // Wheel-well liners close the arch tunnels behind each tyre.
  for (const ax of [ARCH_X, -ARCH_X]) {
    const liner = arc(ax, ARCH_Z, ARCH_R + 0.01, -5.02, 185.02, 12).map(([x, z]): [number, number] => [x, Math.max(z, 0.305)]);
    for (const side of [1, -1]) {
      b.poly(liner.map(([x, z]): Vec3 => [x, side * 0.60, z]), VehicleSurface.Underbody, [0, side, 0]);
    }
  }

  // Front: grille with slats, lower intake, headlamp lenses with projector bowls.
  b.poly([[2.124, -0.46, 0.53], [2.124, 0.46, 0.53], [2.125, 0.46, 0.64], [2.125, -0.46, 0.64]], VehicleSurface.Trim, [1, 0, 0]);
  for (const z of [0.555, 0.585, 0.615]) {
    b.poly([[2.129, -0.44, z], [2.129, 0.44, z], [2.129, 0.44, z + 0.012], [2.129, -0.44, z + 0.012]], VehicleSurface.Mechanical, [1, 0, 0]);
  }
  for (const side of [1, -1]) {
    const lo = side > 0 ? 0.52 : -0.88;
    const hi = side > 0 ? 0.88 : -0.52;
    // A dark perimeter and reflector separate the clear lens from a silver bonnet in daylight.
    profileStrip(b, FRONT_FACE, [0.625, 0.70, 0.766], lo - 0.018, hi + 0.018, 0.012, VehicleSurface.Trim);
    profileStrip(b, FRONT_FACE, [0.638, 0.70, 0.751], lo, hi, 0.018, VehicleSurface.Headlight);
    const plo = side > 0 ? 0.60 : -0.74;
    const phi = side > 0 ? 0.74 : -0.60;
    profileStrip(b, FRONT_FACE, [0.655, 0.70, 0.725], plo, phi, 0.022, VehicleSurface.Hub);
    // Intake on the valence slope.
    const intakeLo = side > 0 ? 0.08 : -0.62;
    const intakeHi = side > 0 ? 0.62 : -0.08;
    const xAt = (z: number) => 2.075 + (z - 0.35) / 0.09 * 0.025 + 0.006;
    b.poly([[xAt(0.36), intakeLo, 0.36], [xAt(0.36), intakeHi, 0.36], [xAt(0.42), intakeHi, 0.42], [xAt(0.42), intakeLo, 0.42]],
      VehicleSurface.Mechanical, [1, 0, -0.3]);

    // Rear: tail lamps, reversing lamp.
    profileStrip(b, REAR_FACE, [0.60, 0.70, 0.75], lo, hi, 0.006, VehicleSurface.Taillight);
    const rlo = side > 0 ? 0.56 : -0.68;
    const rhi = side > 0 ? 0.68 : -0.56;
    profileStrip(b, REAR_FACE, [0.62, 0.665], rlo, rhi, 0.009, VehicleSurface.Headlight);
  }
  profileStrip(b, REAR_FACE, [0.48, 0.50, 0.585], -0.27, 0.27, 0.006, VehicleSurface.Plate);

  // Underside: raised floor pan details, exhaust, tank and subframe below it.
  b.box([-2.12, 0.40, 0.268], [0.60, 0.48, 0.30], VehicleSurface.Mechanical);
  b.box([-1.30, -0.45, 0.272], [-0.70, 0.20, 0.305], VehicleSurface.Mechanical);
  b.box([0.95, -0.36, 0.275], [1.70, 0.36, 0.305], VehicleSurface.Mechanical);
  b.box([-0.9, -0.62, 0.285], [0.9, -0.50, 0.305], VehicleSurface.Underbody);
  b.box([-0.9, 0.50, 0.285], [0.9, 0.62, 0.305], VehicleSurface.Underbody);

  b.deform(deformBody);
}

/** Crowned lid on a flat inner skin, as a grid so the shared body taper bends it. */
function panelSlab(b: PartBuilder, x0: number, x1: number, halfY: number, zBottom: number,
  topZ: (x: number, y: number) => number, nx: number, ny: number): void {
  const xs = Array.from({ length: nx + 1 }, (_, i) => x0 + (x1 - x0) * i / nx);
  const ys = Array.from({ length: ny + 1 }, (_, j) => -halfY + 2 * halfY * j / ny);
  const top = (i: number, j: number): Vec3 => [xs[i], ys[j], topZ(xs[i], ys[j])];
  const bottom = (i: number, j: number): Vec3 => [xs[i], ys[j], zBottom];
  for (let i = 0; i < nx; i++) {
    for (let j = 0; j < ny; j++) {
      b.poly([top(i, j), top(i + 1, j), top(i + 1, j + 1), top(i, j + 1)], VehicleSurface.Paint, [0, 0, 1]);
      b.poly([bottom(i, j), bottom(i + 1, j), bottom(i + 1, j + 1), bottom(i, j + 1)], VehicleSurface.Underbody, [0, 0, -1]);
    }
  }
  for (let i = 0; i < nx; i++) {
    b.poly([bottom(i, 0), bottom(i + 1, 0), top(i + 1, 0), top(i, 0)], VehicleSurface.Paint, [0, -1, 0]);
    b.poly([bottom(i, ny), bottom(i + 1, ny), top(i + 1, ny), top(i, ny)], VehicleSurface.Paint, [0, 1, 0]);
  }
  for (let j = 0; j < ny; j++) {
    b.poly([bottom(0, j), bottom(0, j + 1), top(0, j + 1), top(0, j)], VehicleSurface.Paint, [-1, 0, 0]);
    b.poly([bottom(nx, j), bottom(nx, j + 1), top(nx, j + 1), top(nx, j)], VehicleSurface.Paint, [1, 0, 0]);
  }
  b.deform(deformBody);
}

function buildHood(b: PartBuilder): void {
  panelSlab(b, 0.918, 2.13, 0.858, 0.792, (x, y) =>
    0.928 - 0.02 * (y / 0.86) ** 2 - 0.07 * smoothstep(1.88, 2.13, x) ** 1.4, 10, 8);
}

function buildTrunk(b: PartBuilder): void {
  panelSlab(b, -2.13, -1.218, 0.858, 0.792, (x, y) =>
    0.922 - 0.018 * (y / 0.86) ** 2 + 0.012 * Math.exp(-(((x + 2.03) / 0.04) ** 2)) - 0.055 * smoothstep(2.05, 2.13, -x), 8, 8);
}

function buildCabin(b: PartBuilder): void {
  // Chamfered rings: front edge, A-pillar chamfer, side, C-pillar chamfer, rear edge, and back.
  const ring = (z: number, xf: number, xr: number, w: number, cf: number, cr: number): Vec3[] => [
    [xf, -w + cf, z], [xf, w - cf, z], [xf - cf, w, z], [xr + cr, w, z],
    [xr, w - cr, z], [xr, -w + cr, z], [xr + cr, -w, z], [xf - cf, -w, z],
  ];
  const belt = ring(0.79, 0.90, -1.20, 0.825, 0.10, 0.12);
  const roof = ring(1.33, 0.07, -0.62, 0.66, 0.08, 0.10);
  const crown = ring(1.37, -0.01, -0.55, 0.55, 0.06, 0.08);
  const center: Vec3 = [-0.15, 0, 1.08];
  const out = (vs: Vec3[]): Vec3 => sub(interpolate(interpolate(vs[0], vs[1], 0.5), interpolate(vs[2], vs[3], 0.5), 0.5), center);
  const start = b.triangleCount;

  for (let i = 0; i < 8; i++) {
    const j = (i + 1) % 8;
    const corners: [Vec3, Vec3, Vec3, Vec3] = [belt[i], belt[j], roof[j], roof[i]];
    const outward = out(corners);
    if (i === 0) {
      // Windshield behind a black cowl and header.
      b.punchedQuad(corners, [0, 0.03, 0.97, 1], [0, 0.16, 0.93, 1], (si, ti) => si === 1 && ti === 1,
        VehicleSurface.Paint, outward, 0.012, VehicleSurface.Trim);
    } else if (i === 4) {
      b.punchedQuad(corners, [0, 0.045, 0.955, 1], [0, 0.12, 0.90, 1], (si, ti) => si === 1 && ti === 1,
        VehicleSurface.Paint, outward);
    } else if (i === 2 || i === 6) {
      // Side glass: front and rear door windows split by the B-pillar at the door shut line.
      const forward = i === 2;
      const sb = forward ? 0.381 : 1 - 0.381;
      const s = forward
        ? [0, 0.025, sb - 0.03, sb + 0.03, 0.955, 1]
        : [0, 0.045, sb - 0.03, sb + 0.03, 0.975, 1];
      b.punchedQuad(corners, s, [0, 0.10, 0.90, 1], (si, ti) => ti === 1 && (si === 1 || si === 3),
        VehicleSurface.Paint, outward);
    } else {
      b.poly(corners, VehicleSurface.Paint, outward);
    }
    b.poly([roof[i], roof[j], crown[j], crown[i]], VehicleSurface.Paint, sub(interpolate(roof[i], crown[j], 0.5), [center[0], 0, 0.9]));
  }
  b.poly(crown, VehicleSurface.Paint, [0, 0, 1]);
  const shellEnd = b.triangleCount;
  b.poly(belt, VehicleSurface.Interior, [0, 0, -1]);

  // Headliner and pillar trim, seat backs, headrests, rear bench and dashboard: seen once the
  // glass is gone, which keeps a burnt-out shell readable as a car.
  b.innerShell(start, shellEnd, center, 0.95, VehicleSurface.Interior);
  for (const y of [0.37, -0.37]) {
    b.box([-0.12, y - 0.24, 0.79], [0.0, y + 0.24, 1.12], VehicleSurface.Interior);
    b.box([-0.10, y - 0.10, 1.12], [-0.02, y + 0.10, 1.22], VehicleSurface.Interior);
  }
  b.box([-0.88, -0.66, 0.79], [-0.76, 0.66, 1.02], VehicleSurface.Interior);
  b.box([0.45, -0.70, 0.79], [0.66, 0.70, 0.89], VehicleSurface.Interior);
}

function buildDoorLeft(b: PartBuilder): void {
  const section: [number, number][] = [
    [0.855, 0.36], [0.95, 0.36], [0.965, 0.40], [0.975, 0.44], [0.99, 0.62], [0.985, 0.72],
    [0.975, 0.80], [0.955, 0.87], [0.925, 0.90], [0.855, 0.90],
  ];
  const classify = (c: Vec3, n: Vec3) => {
    if (n[1] < -0.7) return VehicleSurface.Interior;
    if (n[2] > 0.55 && c[2] > 0.86) return VehicleSurface.Trim;
    if (c[2] < 0.445 && Math.abs(n[0]) < 0.7) return VehicleSurface.Trim;
    return VehicleSurface.Paint;
  };
  const bevel = { thickness: 0.012, size: 0.01, segments: 2 };
  extrudeAlongX(b, section, -0.05, 0.795, bevel, classify);
  extrudeAlongX(b, section, -0.955, -0.06, bevel, classify);

  // The ends of the window guides rise through the belt seal to the top of the
  // door collider. They stay with a torn-off door when it lands upside down.
  for (const x of [-0.94, -0.075, 0.77]) {
    b.box([x, 0.825, 0.884], [x + 0.022, 0.859, 1.005], VehicleSurface.Trim);
  }

  // Pull handles, and the mirror on the front door's leading corner.
  b.box([0.28, 0.975, 0.745], [0.44, 0.998, 0.775], VehicleSurface.Trim);
  b.box([-0.66, 0.975, 0.745], [-0.50, 0.998, 0.775], VehicleSurface.Trim);
  b.box([0.66, 0.93, 0.885], [0.76, 1.0, 0.92], VehicleSurface.Trim);
  b.box([0.62, 0.99, 0.90], [0.78, 1.17, 1.02], [
    VehicleSurface.Paint, VehicleSurface.Window, VehicleSurface.Paint,
    VehicleSurface.Paint, VehicleSurface.Paint, VehicleSurface.Paint,
  ]);
  b.deform(deformBody);
}

function buildWheel(b: PartBuilder, half: Vec3): void {
  const tyreMetric = (r: number, y: number, a: number): Vec3 => [r * Math.cos(a) * half[0], y * half[1], r * Math.sin(a) * half[2]];
  const w = TREAD_HALF_WIDTH;
  const s = SIDEWALL_RADIUS;
  // Bead, sidewall bulge, shoulder and tread on the solver's tyre angles; its four contact rings
  // (r = 1 at the tread edges, the sidewall radius at the faces) stay the outermost points.
  b.lathe([
    [0.62, 0.84], [s, 1], [0.885, 0.88], [1, w], [1, -w], [0.885, -0.88], [s, -1], [0.62, -0.84],
  ], TYRE_SIDES, VehicleSurface.Rubber, tyreMetric);

  const start = b.triangleCount;
  // Rim lip, the barrel seen between the spokes, and the brake rotor behind them.
  b.lathe([[0.0, 0.30], [0.56, 0.30], [0.575, 0.80], [0.60, 0.885], [0.665, 0.85]], 20,
    (k) => (k === 0 ? VehicleSurface.Mechanical : VehicleSurface.Hub), tyreMetric);
  // Hub boss and centre cap.
  b.lathe([[0.0, 0.89], [0.10, 0.88], [0.16, 0.86], [0.19, 0.82], [0.19, 0.62]], 12,
    (k) => (k === 0 ? VehicleSurface.Mechanical : VehicleSurface.Hub), tyreMetric);
  // Five spokes dished from the hub out to the rim.
  for (let k = 0; k < 5; k++) {
    const a = k * Math.PI * 2 / 5 + Math.PI / 10;
    const radial = (r: number, t: number, y: number): Vec3 => {
      const x = r * Math.cos(a) - t * Math.sin(a);
      const z = r * Math.sin(a) + t * Math.cos(a);
      return [x * half[0], y * half[1], z * half[2]];
    };
    const [r0, r1, w0, w1, y0, y1, yb] = [0.17, 0.585, 0.075, 0.05, 0.855, 0.805, 0.66];
    const tan: Vec3 = [-Math.sin(a), 0, Math.cos(a)];
    b.poly([radial(r0, -w0, y0), radial(r1, -w1, y1), radial(r1, w1, y1), radial(r0, w0, y0)], VehicleSurface.Hub, [0, 1, 0]);
    b.poly([radial(r0, w0, y0), radial(r1, w1, y1), radial(r1, w1, yb), radial(r0, w0, yb)], VehicleSurface.Hub, tan);
    b.poly([radial(r0, -w0, y0), radial(r0, -w0, yb), radial(r1, -w1, yb), radial(r1, -w1, y1)], VehicleSurface.Hub,
      [-tan[0], -tan[1], -tan[2]]);
  }
  const end = b.triangleCount;
  b.mirrorY(start, end);
}

/** Smooth normals across edges flatter than the crease angle; sharp edges stay sharp. */
function creasedNormals(positions: readonly number[], creaseDegrees: number): Float64Array {
  const triangles = positions.length / 9;
  const faceNormals = new Float64Array(triangles * 3);
  for (let t = 0; t < triangles; t++) {
    const o = t * 9;
    const a: Vec3 = [positions[o], positions[o + 1], positions[o + 2]];
    const b: Vec3 = [positions[o + 3], positions[o + 4], positions[o + 5]];
    const c: Vec3 = [positions[o + 6], positions[o + 7], positions[o + 8]];
    const n = cross(sub(b, a), sub(c, a));
    faceNormals.set(n, t * 3);
  }
  const key = (i: number) => `${Math.round(positions[i] * 2e4)},${Math.round(positions[i + 1] * 2e4)},${Math.round(positions[i + 2] * 2e4)}`;
  const shared = new Map<string, number[]>();
  for (let v = 0; v < triangles * 3; v++) {
    const k = key(v * 3);
    let list = shared.get(k);
    if (!list) shared.set(k, (list = []));
    list.push(Math.floor(v / 3));
  }
  const cosCrease = Math.cos(creaseDegrees * Math.PI / 180);
  const unit = (t: number): Vec3 => normalize([faceNormals[t * 3], faceNormals[t * 3 + 1], faceNormals[t * 3 + 2]]);
  const normals = new Float64Array(triangles * 9);
  for (let v = 0; v < triangles * 3; v++) {
    const t = Math.floor(v / 3);
    const own = unit(t);
    const sum: Vec3 = [0, 0, 0];
    for (const other of shared.get(key(v * 3))!) {
      if (dot(unit(other), own) < cosCrease) continue;
      sum[0] += faceNormals[other * 3];
      sum[1] += faceNormals[other * 3 + 1];
      sum[2] += faceNormals[other * 3 + 2];
    }
    normals.set(normalize(sum), v * 3);
  }
  return normals;
}

/** Map car-frame metres into the part's normalized OBB frame ([-1, 1] spans its half extents). */
function toPartGeometry(b: PartBuilder, offset: Vec3, half: Vec3, creaseDegrees: number): THREE.InstancedBufferGeometry {
  const normalsMetric = creasedNormals(b.positions, creaseDegrees);
  const corners = b.positions.length / 3;
  const positions: number[] = [];
  const normals: number[] = [];
  const surfaces: number[] = [];
  const index: number[] = [];
  // Corners with the same position, normal and surface share one vertex, so each instance runs
  // the vertex shader a few times per smooth vertex rather than once per triangle corner.
  const unique = new Map<string, number>();
  for (let v = 0; v < corners; v++) {
    const p = [0, 1, 2].map((k) => (b.positions[v * 3 + k] - offset[k]) / half[k]);
    // The shader divides the normal by the half extents, so store it multiplied by them.
    const n = normalize([normalsMetric[v * 3] * half[0], normalsMetric[v * 3 + 1] * half[1], normalsMetric[v * 3 + 2] * half[2]]);
    const s = b.surfaces[Math.floor(v / 3)];
    const key = `${p.map((x) => Math.round(x * 1e5)).join()},${n.map((x) => Math.round(x * 1e3)).join()},${s}`;
    let id = unique.get(key);
    if (id === undefined) {
      id = surfaces.length;
      unique.set(key, id);
      positions.push(...p);
      normals.push(...n);
      surfaces.push(s);
    }
    index.push(id);
  }
  const geometry = new THREE.InstancedBufferGeometry();
  geometry.setIndex(index);
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geometry.setAttribute('aVehicleSurface', new THREE.Float32BufferAttribute(surfaces, 1));
  return geometry;
}

/** Render profiles in the same normalized coordinates as their GPU OBBs. */
function buildVehicleGeometry(shape: VehicleShape, template: CarPartMeta): THREE.InstancedBufferGeometry {
  const b = new PartBuilder();
  const half = template.halfExtents;
  // Body parts are authored around the parked car; the wheel is authored around its own axle.
  let offset: Vec3 = [template.localOffset[0], template.localOffset[1], template.localOffset[2]];
  let crease = 40;
  switch (shape) {
    case 'chassis': buildChassis(b); break;
    case 'cabin': buildCabin(b); crease = 30; break;
    case 'hood': buildHood(b); break;
    case 'trunk': buildTrunk(b); break;
    case 'door-l': buildDoorLeft(b); break;
    case 'door-r': {
      buildDoorLeft(b);
      const n = b.triangleCount;
      b.mirrorY(0, n);
      b.positions.splice(0, n * 9);
      b.surfaces.splice(0, n);
      break;
    }
    case 'wheel': buildWheel(b, half); offset = [0, 0, 0]; crease = 35; break;
  }
  const geometry = toPartGeometry(b, offset, half, crease);
  if (shape === 'cabin') {
    // Draw the cabin before its windows. Both groups use the same live body transform.
    const index = geometry.index!;
    const surface = geometry.getAttribute('aVehicleSurface');
    const body: number[] = [], panes: number[] = [];
    for (let i = 0; i < index.count; i += 3) {
      const a = index.getX(i);
      const group = surface.getX(a) === VehicleSurface.Window ? panes : body;
      group.push(a, index.getX(i + 1), index.getX(i + 2));
    }
    geometry.setIndex(body.concat(panes));
    geometry.addGroup(0, body.length, 0);
    geometry.addGroup(body.length, panes.length, 1);
  }
  return geometry;
}

function shapeOf(kind: CarPartMeta['kind']): VehicleShape {
  if (kind.startsWith('wheel-')) return 'wheel';
  return kind as VehicleShape;
}

export function buildVehicleMeshes(parts: readonly CarPartMeta[]): THREE.InstancedBufferGeometry[] {
  const byShape = new Map<VehicleShape, CarPartMeta[]>(SHAPE_ORDER.map((shape) => [shape, []]));
  for (const part of parts) byShape.get(shapeOf(part.kind))!.push(part);
  return SHAPE_ORDER.flatMap((shape) => {
    const group = byShape.get(shape)!;
    if (group.length === 0) return [];
    const geometry = buildVehicleGeometry(shape, group[0]);
    const ids = Float32Array.from(group, (part) => part.bodyId);
    const restHalfZ = Float32Array.from(group, (part) => shape === 'cabin' ? part.halfExtents[2] : 0);
    geometry.setAttribute('aVehicleBodyId', new THREE.InstancedBufferAttribute(ids, 1));
    geometry.setAttribute('aVehicleRestHalfZ', new THREE.InstancedBufferAttribute(restHalfZ, 1));
    geometry.instanceCount = group.length;
    return [geometry];
  });
}
