// The filmed routes: what a player's hands do, second by second, as key presses, mouse movement
// and clicks. There are two: the flight (below) and, at the end of the file, a route on foot. tools/fly.mjs plays it into fly.html with real input, and plans it without a GPU.
//
//   take off, boost south down the west street, a wide fast turn in the desert onto the east
//   street, a tight turn round inside a crossroads, climb, dive slam among the cars of the parking
//   lot (they go up), cut across the tower with the beams from her eyes, blast it, fly through
//   what that threw and on through the tower, turn round, back through its top as it comes
//   down, and watch it go.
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
  [11.6, 'slam in the parking lot: the cars go up'], [14.2, 'the beams across building 27'], [15.6, 'blast it'], [16.4, 'through the rubble and the tower'], [19.3, 'turn round'], [20.7, 'back through its top as it falls'], [22.1, 'watch it go'],
];

const ROUTE = [
  // a hop (a tap of Space), Space again in the air to light the thrusters and held to climb, and forward
  { t: 0.4, down: 'Space' },
  { t: 0.4667, up: 'Space' },
  { t: 0.6, down: 'Space' },
  { t: 1.5, up: 'Space' },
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
  // up, look at the foot of the tower's east edge, and draw the beams across its face, one storey, edge to edge
  { t: 13.2, down: 'Space' },
  { t: 13.2667, up: 'Space' },
  { t: 13.4, down: 'Space' },
  { t: 14.0, up: 'Space' },
  { t: 13.3, turn: [14, 38], over: 0.5 },
  { t: 14.2, down: 'KeyF' },
  { t: 14.25, turn: [-28, 0], over: 1.0 },
  { t: 15.3, up: 'KeyF' },
  // up to its middle, and blast it three times
  { t: 15.3, turn: [14, 20], over: 0.2 },
  { t: 15.6, click: true }, { t: 15.95, click: true }, { t: 16.3, click: true },
  // into what that threw out, level off, and on through the tower between two floors
  { t: 16.4, down: 'KeyW' },
  { t: 17.6, turn: [0, -22], over: 0.1 },
  // out the far side: turn round and come back through its top, which is on its way down by now
  { t: 19.3, turn: [180, 8], over: 0.4 },
  { t: 21.3, turn: [0, -8], over: 0.1 },
  // stop over the lot, and look back at it
  { t: 22.0, up: 'KeyW' },
  { t: 22.1, turn: [180, -18], over: 0.5 },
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

// ---------------------------------------------------------------------------------------------
// The route on foot (`--route foot`):
//
//   walk, run, sprint down a street and through the front of a building and out of its back, run
//   on, crouch and leap over the next tower, light the thrusters at the top, set down gently on
//   its roof, sprint off the edge, and fall into the parking lot: a slam among the cars.
// ---------------------------------------------------------------------------------------------

export const FOOT_SECONDS = 20;

/** The beats; those with a third entry get a contact sheet of their own under that name, a frame every tenth of a second. */
export const FOOT_BEATS = [
  [0.5, 'walk', 'gaits'], [1.3, 'run'], [2.3, 'sprint'], [4.1, 'through building 21', 'sprint'], [6.0, 'run on'], [6.6, 'crouch', 'jump'], [7.7, 'leap'], [9.9, 'thrusters'],
  [11.6, 'down onto the roof of building 37', 'roof'], [14.2, 'sprint off the edge', 'edge'], [16.8, 'slam in the parking lot'],
];

export const FOOT_ROUTE = [
  // walk (Alt) down the west street, then run
  { t: 0.3, down: 'AltLeft' },
  { t: 0.3, down: 'KeyW' },
  { t: 1.3, up: 'AltLeft' },
  // sprint, bearing left across the street, and straighten up to go through the north face of building 21
  { t: 2.3, down: 'ShiftLeft' },
  { t: 2.3, turn: [-45, 0], over: 0.2 },
  { t: 3.45, turn: [45, 0], over: 0.3 },
  // out of its south face: back to a run
  { t: 6.0, up: 'ShiftLeft' },
  // Space held for a second while she runs: the crouch, and the leap on letting go
  { t: 6.6, down: 'Space' },
  { t: 7.7, up: 'Space' },
  { t: 9.2, up: 'KeyW' },
  // at the top: Space again lights the thrusters; look down at the roof and come down onto it
  { t: 9.9, down: 'Space' },
  { t: 10.0, up: 'Space' },
  { t: 9.9, turn: [0, -40], over: 0.4 },
  { t: 10.4, down: 'KeyC' },
  { t: 12.9, up: 'KeyC' },
  { t: 12.6, turn: [0, 32], over: 0.4 },
  // east is to the left: sprint across the roof and off its edge, over the street to the parking lot
  { t: 13.2, turn: [-90, 0], over: 0.4 },
  { t: 13.8, down: 'KeyW' },
  { t: 13.8, down: 'ShiftLeft' },
  { t: 16.5, up: 'ShiftLeft' },
  { t: 16.5, up: 'KeyW' },
];
