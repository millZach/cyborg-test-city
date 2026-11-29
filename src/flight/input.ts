// What the keys and the mouse mean, apart from the page that listens for them (so the route
// planner in tools/fly.mjs reads a set of held keys exactly as fly.html does).

import { CHASE } from './chase.ts';
import type { FlightInput } from './controller.ts';

/** Radians of look per pixel the mouse moves (fly.html?sens= sets another). */
export const SENSITIVITY = 0.0022;

/** The keys the game uses, by `KeyboardEvent.code`. */
export const KEYS = {
  forward: ['KeyW'], back: ['KeyS'], right: ['KeyD'], left: ['KeyA'],
  up: ['Space'], down: ['KeyC', 'ControlLeft', 'ControlRight'],
  boost: ['ShiftLeft', 'ShiftRight'], walk: ['AltLeft', 'AltRight'], cut: ['KeyX'], laser: ['KeyF'], reset: ['KeyR'], hide: ['KeyH'],
};
export const GAME_KEYS = new Set(Object.values(KEYS).flat());

/** The code for a key event that carries none (some synthetic events), from its `key`. */
const BY_KEY: Record<string, string> = { w: 'KeyW', a: 'KeyA', s: 'KeyS', d: 'KeyD', c: 'KeyC', x: 'KeyX', f: 'KeyF', r: 'KeyR', h: 'KeyH', ' ': 'Space', shift: 'ShiftLeft', control: 'ControlLeft', alt: 'AltLeft' };
export const codeOf = (e: { code: string; key: string }): string => e.code || BY_KEY[e.key.toLowerCase()] || e.key;

export interface Look {
  yaw: number;
  pitch: number;
}

/** The mouse moved (dx, dy) pixels: right turns right, up looks up. */
export function turnLook(look: Look, dx: number, dy: number, sensitivity = SENSITIVITY): void {
  look.yaw -= dx * sensitivity;
  look.pitch = Math.max(-CHASE.pitchLimit, Math.min(CHASE.pitchLimit, look.pitch - dy * sensitivity));
}

/** What the held keys ask of the pilot. */
export function inputFrom(held: ReadonlySet<string>, look: Look): FlightInput {
  const any = (keys: string[]) => (keys.some((k) => held.has(k)) ? 1 : 0);
  return {
    forward: any(KEYS.forward) - any(KEYS.back), strafe: any(KEYS.right) - any(KEYS.left), climb: any(KEYS.up) - any(KEYS.down),
    boost: any(KEYS.boost) === 1, walk: any(KEYS.walk) === 1, cut: any(KEYS.cut) === 1, yaw: look.yaw, pitch: look.pitch,
  };
}
