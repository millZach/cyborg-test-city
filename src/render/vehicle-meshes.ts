import * as THREE from 'three/webgpu';
import type { CarPartMeta } from '../destruction/cars-props.ts';
import type { Vec3 } from '../physics/types.ts';
import { SIDEWALL_RADIUS, TREAD_HALF_WIDTH, wheelRing } from '../physics/tyre-profile.ts';

type VehicleShape = 'chassis' | 'cabin' | 'panel' | 'wheel';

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

function chamferedRing(z: number, length: number, width: number, corner: number, x = 0): Vec3[] {
  return [
    [x + length, -width + corner, z], [x + length, width - corner, z],
    [x + length - corner, width, z], [x - length + corner, width, z],
    [x - length, width - corner, z], [x - length, -width + corner, z],
    [x - length + corner, -width, z], [x + length - corner, -width, z],
  ];
}

function interpolate(a: Vec3, b: Vec3, t: number): Vec3 {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

/** Render profiles in the same normalized coordinates as their GPU OBBs. */
function buildVehicleGeometry(shape: VehicleShape): THREE.InstancedBufferGeometry {
  const positions: number[] = [];
  const surfaces: number[] = [];

  function face(vertices: Vec3[], surface: number = VehicleSurface.Paint): void {
    for (let i = 1; i < vertices.length - 1; i++) {
      positions.push(...vertices[0], ...vertices[i], ...vertices[i + 1]);
      surfaces.push(surface, surface, surface);
    }
  }

  function ringSides(lower: Vec3[], upper: Vec3[], surface: number = VehicleSurface.Paint): void {
    for (let i = 0; i < lower.length; i++) {
      const next = (i + 1) % lower.length;
      face([lower[i], lower[next], upper[next], upper[i]], surface);
    }
  }

  function underbodyDetail(x: number, y: number, length: number, width: number, z: number, surface: number): void {
    const corner = Math.min(length, width) * 0.38;
    const bottom = chamferedRing(z, length * 0.85, width * 0.8, corner, x);
    const top = chamferedRing(-0.70, length, width, corner, x);
    for (const point of [...bottom, ...top]) point[1] += y;
    ringSides(bottom, top, surface);
    face(bottom.reverse(), surface);
  }

  if (shape === 'wheel') {
    const front = wheelRing(1, SIDEWALL_RADIUS);
    const back = wheelRing(-1, SIDEWALL_RADIUS);
    const outerFront = wheelRing(TREAD_HALF_WIDTH, 1);
    const outerBack = wheelRing(-TREAD_HALF_WIDTH, 1);
    const frontHub = wheelRing(1.02, 0.50);
    const backHub = wheelRing(-1.02, 0.50);
    const frontCap = wheelRing(1.04, 0.26);
    const backCap = wheelRing(-1.04, 0.26);
    ringSides(backHub, back, VehicleSurface.Rubber);
    ringSides(back, outerBack, VehicleSurface.Rubber);
    ringSides(outerBack, outerFront, VehicleSurface.Rubber);
    ringSides(outerFront, front, VehicleSurface.Rubber);
    ringSides(front, frontHub, VehicleSurface.Rubber);
    ringSides(frontHub, frontCap, VehicleSurface.Hub);
    ringSides(backCap, backHub, VehicleSurface.Hub);
    face(frontCap, VehicleSurface.Mechanical);
    face(backCap.reverse(), VehicleSurface.Mechanical);
  } else if (shape === 'cabin') {
    const belt = chamferedRing(-1, 1, 1, 0.12);
    const roof = chamferedRing(0.94, 0.65, 0.80, 0.15, -0.12);
    for (let i = 0; i < belt.length; i++) {
      const next = (i + 1) % belt.length;
      const a = belt[i], b = belt[next], c = roof[next], d = roof[i];
      if (i % 2 !== 0) {
        face([a, b, c, d]);
        continue;
      }
      const e = interpolate(interpolate(a, b, 0.06), interpolate(d, c, 0.06), 0.08);
      const f = interpolate(interpolate(a, b, 0.94), interpolate(d, c, 0.94), 0.08);
      const g = interpolate(interpolate(a, b, 0.94), interpolate(d, c, 0.94), 0.88);
      const h = interpolate(interpolate(a, b, 0.06), interpolate(d, c, 0.06), 0.88);
      face([a, b, f, e]);
      face([b, c, g, f]);
      face([c, d, h, g]);
      face([d, a, e, h]);
      if (i % 4 === 2) {
        const left = interpolate(e, f, 0.44), right = interpolate(e, f, 0.54);
        const upperLeft = interpolate(h, g, 0.44), upperRight = interpolate(h, g, 0.54);
        face([e, left, upperLeft, h], VehicleSurface.Window);
        face([left, right, upperRight, upperLeft]);
        face([right, f, g, upperRight], VehicleSurface.Window);
      } else {
        face([e, f, g, h], VehicleSurface.Window);
      }
    }
    face(roof);
  } else {
    const chassis = shape === 'chassis';
    const bottom = chamferedRing(chassis ? -0.74 : -1, 0.90, chassis ? 0.82 : 0.91, 0.14);
    const shoulder = chamferedRing(chassis ? -0.39 : -0.2, 1, 1, 0.16);
    const top = chamferedRing(1, chassis ? 0.94 : 0.88, 0.91, 0.13);
    ringSides(bottom, shoulder, chassis ? VehicleSurface.Trim : VehicleSurface.Paint);
    ringSides(shoulder, top);
    face(bottom.reverse(), chassis ? VehicleSurface.Underbody : VehicleSurface.Paint);
    face(top);

    if (chassis) {
      for (const side of [-1, 1]) {
        underbodyDetail(0, side * 0.54, 0.70, 0.15, -0.94, VehicleSurface.Underbody);
        underbodyDetail(side * 0.61, 0, 0.105, 0.60, -0.95, VehicleSurface.Underbody);
      }
      underbodyDetail(0.12, 0.20, 0.52, 0.08, -0.92, VehicleSurface.Mechanical);
      underbodyDetail(-0.56, 0.20, 0.20, 0.18, -0.98, VehicleSurface.Mechanical);
      underbodyDetail(-0.79, 0.20, 0.10, 0.075, -0.93, VehicleSurface.Mechanical);
      for (const x of [1, -1]) {
        const lamp = x > 0 ? VehicleSurface.Headlight : VehicleSurface.Taillight;
        for (const y of [-0.60, 0.60]) {
          face([
            [x * 0.995, y - x * 0.17, 0.0], [x * 0.995, y + x * 0.17, 0.0],
            [x * 0.976, y + x * 0.17, 0.52], [x * 0.976, y - x * 0.17, 0.52],
          ], lamp);
        }
      }
    }
  }

  const geometry = new THREE.InstancedBufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('aVehicleSurface', new THREE.Float32BufferAttribute(surfaces, 1));
  geometry.computeVertexNormals();
  return geometry;
}

export function buildVehicleMeshes(parts: readonly CarPartMeta[]): THREE.InstancedBufferGeometry[] {
  const byShape: Record<VehicleShape, CarPartMeta[]> = { chassis: [], cabin: [], panel: [], wheel: [] };
  for (const part of parts) {
    const kind = part.kind;
    const shape = kind === 'chassis' || kind === 'cabin' ? kind : kind.startsWith('wheel-') ? 'wheel' : 'panel';
    byShape[shape].push(part);
  }
  return (Object.keys(byShape) as VehicleShape[]).flatMap((shape) => {
    const group = byShape[shape];
    if (group.length === 0) return [];
    const geometry = buildVehicleGeometry(shape);
    const ids = Float32Array.from(group, (part) => part.bodyId);
    const restHalfZ = Float32Array.from(group, (part) => shape === 'cabin' ? part.halfExtents[2] : 0);
    geometry.setAttribute('aVehicleBodyId', new THREE.InstancedBufferAttribute(ids, 1));
    geometry.setAttribute('aVehicleRestHalfZ', new THREE.InstancedBufferAttribute(restHalfZ, 1));
    geometry.instanceCount = group.length;
    return [geometry];
  });
}
