import { BODY_PAINT_MASK, BodyFlag, packBodyPaint, type Vec3 } from './types.ts';

export const CAR_WHEEL_PAINT_ID = 15;
export const TYRE_SIDES = 16;
export const TREAD_HALF_WIDTH = 0.72;
export const SIDEWALL_RADIUS = 0.81;

export function wheelRing(y: number, radius: number): Vec3[] {
  return Array.from({ length: TYRE_SIDES }, (_, i): Vec3 => {
    const angle = -i * Math.PI * 2 / TYRE_SIDES;
    return [Math.cos(angle) * radius, y, Math.sin(angle) * radius];
  });
}

export const TYRE_CONTACT_VERTICES = [
  ...wheelRing(-TREAD_HALF_WIDTH, 1), ...wheelRing(TREAD_HALF_WIDTH, 1),
  ...wheelRing(-1, SIDEWALL_RADIUS), ...wheelRing(1, SIDEWALL_RADIUS),
];

const tyreFlagMask = BodyFlag.Car | BODY_PAINT_MASK;
const tyreFlags = packBodyPaint(BodyFlag.Car, CAR_WHEEL_PAINT_ID);

export function hasTyreProfile(flags: number): boolean {
  return (flags & tyreFlagMask) === tyreFlags;
}

// Both GPU stages sample the rendered tyre rings. Other body collision shapes remain unchanged.
export const TYRE_CONTACT_WGSL = /* wgsl */ `
const TYRE_POINT_COUNT: u32 = ${TYRE_SIDES * 4}u;

fn hasTyreProfile(flags: u32) -> bool {
  return (flags & ${tyreFlagMask}u) == ${tyreFlags}u;
}

fn tyreContactVertex(i: u32, halfExtents: vec3<f32>) -> vec3<f32> {
  let ring = i / ${TYRE_SIDES}u;
  let angle = f32(i % ${TYRE_SIDES}u) * ${-Math.PI * 2 / TYRE_SIDES};
  let signY = select(-1.0, 1.0, (ring & 1u) != 0u);
  let sidewall = ring >= 2u;
  let y = signY * select(${TREAD_HALF_WIDTH}, 1.0, sidewall);
  let radius = select(1.0, ${SIDEWALL_RADIUS}, sidewall);
  return vec3<f32>(radius * cos(angle), y, radius * sin(angle)) * halfExtents;
}
`;
