// The filmed route: what a player's hands do, second by second, as key presses, mouse movement
// and clicks. tools/fly.mjs plays it into fly.html with real input, and plans it without a GPU.
//
//   take off, cruise south down the west street, turn back, boost north up the east street,
//   turn back, ram through a building, climb, dive slam on a crossroads, blast the tall tower.
//
// Times are seconds from the start and are played at 30 a second (every second step of the
// game's sixty). `turn` is degrees: right and up are positive, as the mouse moves.

/** Frames a second the route is played and filmed at, and the game steps in each. */
export const FPS = 30;
export const STEPS = 2;
/**
 * Radians of look per pixel of mouse in a tool run: three times the game's own. A window that
 * does not have the keyboard focus cannot lock the pointer, so the tools play with ?lock=0, where
 * the mouse has only the window's width to move in: at this setting half a turn is 476 pixels.
 */
export const SENSITIVITY = 0.0066;

export const SECONDS = 24;

/** The beats, for the log and the contact sheets. */
export const BEATS = [
  [0.4, 'take off'], [1, 'cruise down the west street'], [4, 'turn back'], [5, 'boost up the east street'], [6.6, 'turn back'], [10.4, 'ram through building 27'], [10.8, 'climb'], [12.3, 'dive'], [14, 'slam in the parking lot'], [15.7, 'blast building 27'],
];

const ROUTE = [
  // take off, and up to the middle of the sixth storey (18 m)
  { t: 0.4, down: 'Space' },
  { t: 1.5333, up: 'Space' },
  // cruise south down the west street
  { t: 1.0, down: 'KeyW' },
  // turn back to the left onto the east street
  { t: 4.03, turn: [-180, 0], over: 0.9 },
  // boost north up it
  { t: 4.77, down: 'ShiftLeft' },
  { t: 4.92, up: 'ShiftLeft' },
  // turn back to the right, and a little more, to come down on the east side of building 27
  { t: 6.57, turn: [190, 0], over: 0.9 },
  { t: 9.47, turn: [-10, 0], over: 0.2 },
  // (the ram: straight through its outer bay, between the columns and between the floors)
  // climb over the parking lot, and stop at the top
  { t: 10.77, turn: [0, 78], over: 0.15 },
  { t: 11.2, up: 'KeyW' },
  // look down at the lot, and dive
  { t: 11.7, turn: [90, -161], over: 0.45 },
  { t: 12.3, down: 'KeyW' },
  // (the slam)
  { t: 14.2, up: 'KeyW' },
  // up again, face the tower she went through, and blast it
  { t: 14.2, turn: [90, 104], over: 0.8 },
  { t: 14.8, down: 'Space' },
  { t: 15.4, up: 'Space' },
  { t: 15.7, click: true }, { t: 16.05, click: true }, { t: 16.4, click: true }, { t: 16.75, click: true },
];

/**
 * The route as what to do at each frame: `keys` ([code, down] pairs), `mouse` ([dx, dy] whole
 * pixels) and `click`. Movement asked for over a time is spread evenly, with no pixel lost.
 */
export function frames(route = ROUTE, seconds = SECONDS, sensitivity = SENSITIVITY) {
  const PX = Math.PI / 180 / sensitivity;
  const out = Array.from({ length: Math.round(seconds * FPS) }, () => ({ keys: [], mouse: [0, 0], click: false }));
  const at = (t) => Math.max(0, Math.round(t * FPS));
  for (const a of route) {
    // (a shorter run than the route: what comes after its end is left out)
    const first = out[at(a.t)];
    if (!first) continue;
    if (a.down) first.keys.push([a.down, true]);
    if (a.up) first.keys.push([a.up, false]);
    if (a.click) first.click = true;
    if (a.turn) {
      const n = Math.max(1, Math.round((a.over ?? 0) * FPS));
      const total = [a.turn[0] * PX, -a.turn[1] * PX];
      let sent = [0, 0];
      for (let k = 1; k <= n; k++) {
        const now = [Math.round((total[0] * k) / n), Math.round((total[1] * k) / n)];
        const f = out[at(a.t) + k - 1];
        if (!f) break;
        f.mouse[0] += now[0] - sent[0];
        f.mouse[1] += now[1] - sent[1];
        sent = now;
      }
    }
  }
  return out;
}

export { ROUTE };
