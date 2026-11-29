// The filmed route: what a player's hands do, second by second, as key presses, mouse movement
// and clicks. tools/fly.mjs plays it into fly.html with real input, and plans it without a GPU.
//
//   take off, boost south down the west street, a wide fast turn in the desert onto the east
//   street, a tight turn round inside a crossroads, climb, dive slam in the parking lot, blast the
//   tower, fly through what the blasts threw and on through the tower, turn round, back through
//   its top as it comes down, and watch it go.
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
  [0.4, 'take off'], [1.6, 'boost down the west street'], [3.35, 'a wide turn onto the east street'], [8.13, 'turn round in the crossroads'], [8.8, 'climb over the parking lot'], [10.4, 'dive'],
  [11.6, 'slam in the parking lot'], [14.2, 'blast building 27'], [15, 'through the rubble and the tower'], [17.9, 'turn round'], [19.3, 'back through its top as it falls'], [20.4, 'watch it go'],
];

const ROUTE = [
  // take off, and forward
  { t: 0.4, down: 'Space' },
  { t: 1.5333, up: 'Space' },
  { t: 1.0, down: 'KeyW' },
  // boost south down the west street
  { t: 1.6, down: 'ShiftLeft' },
  { t: 1.75, up: 'ShiftLeft' },
  // out in the desert: a slow sweep of the mouse, a wide turn at speed, onto the line of the east street
  { t: 3.35, turn: [-180, 0], over: 0.97 },
  // north up it, and in the crossroads a quick half turn of the mouse: she sheds her speed and comes round inside it
  { t: 8.13, turn: [180, 0], over: 0.4 },
  // up and across to over the parking lot, and stop
  { t: 8.8, turn: [-35, 36], over: 0.25 },
  { t: 9.5, up: 'KeyW' },
  // face the tower beyond the lot, look down, and dive
  { t: 9.8, turn: [-152, -116], over: 0.5 },
  { t: 10.4, down: 'KeyW' },
  // (the slam: the camera backs off and the line of sight is brought up to 36 degrees down)
  { t: 12.2, up: 'KeyW' },
  // up, look at the tower, and blast it
  { t: 13.3, down: 'Space' },
  { t: 13.9, up: 'Space' },
  { t: 13.3, turn: [0, 58], over: 0.5 },
  { t: 14.2, click: true }, { t: 14.55, click: true }, { t: 14.9, click: true },
  // into what the blasts threw out, level off, and on through the tower between two floors
  { t: 15.0, down: 'KeyW' },
  { t: 16.2, turn: [0, -22], over: 0.1 },
  // out the far side: turn round and come back through its top, which is on its way down by now
  { t: 17.9, turn: [180, 8], over: 0.4 },
  { t: 19.9, turn: [0, -8], over: 0.1 },
  // stop over the lot, and look back at it
  { t: 20.3, up: 'KeyW' },
  { t: 20.4, turn: [180, -18], over: 0.5 },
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
