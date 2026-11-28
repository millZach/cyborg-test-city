# Cyborg Test City

A browser game, working title: fly a cyborg through a purpose-built test city and break it, and the buildings fail the way buildings fail. Population 0: the city is a test range, every structure a numbered test article.

**Where it stands.** The world exists; the player does not yet. This build is a small district of the test city whose buildings can be damaged at any point and answer by two rules. The cyborg, flight, the powers, the damage counter and sound come next, built on one interface file: [`src/world/api.ts`](src/world/api.ts).

`AGENTS.md` says what is expensive to get wrong and how to prove a change. This file says what is here and how it works.

## Run it

Needs a browser with WebGPU (Chrome or Edge). There is no fallback: the physics is on the GPU.

```
npm install
npm run dev          # http://127.0.0.1:5340/debug.html
```

`debug.html` is the district on its own with a free camera. Keys: `1` blast, `2` tube, `3` ground shock, `4` pressure wave, `B` big blast, each fired at what the camera looks at; `R` reset; `F` dust; `C` next camera; `H` hide the readout; `W A S D Q E` fly (Shift: fast), drag or arrow keys to look.

With no input: `debug.html?scene=midblast` (or `tube`, `shock`, `wave`, `worst`, `stress`). Other parameters: `seed=7`, `dust=0`, `hud=0`, `cam=range|corner|street|over|tall`, `eye=x,y,z&look=x,y,z`, `cap=3000`, `hulls=1`, `iterations=8`.

```
npm run typecheck    # tsc
npm test             # unit tests of the pure logic (no GPU)
npm run build        # dist/
npm run play         # the harness by real key presses in a real window
npm run film         # four clips and contact sheets into captures/
npm run time         # the worst case, free-running, into captures/timings.json
```

## The district

`generateDistrict(seed)` (`src/world/generate.ts`) is pure and seeded: the same seed gives the same district. Two streets each way cut the ground into nine blocks. Most hold one building, one or two hold a pair of small ones, one may be a parking lot. Eight to twelve buildings of 6 to 20 storeys, always one of 20 and one of 6; neighbours never share a height, a facade or a tone.

A building (`src/world/building.ts`) is architectural pieces, each an axis-aligned box as built, each with a material and a replacement value in dollars: columns on a 6 m grid, a lift core of wall strips, floor slabs in panels whose joints wander, and one of three facades (a spandrel band over ribbon glazing; a brick or concrete wall with punched windows; a glass curtain wall). A two-digit number is stencilled on two opposite faces. Glass panes are not solver bodies: each hangs from a piece and shatters into shards.

In the streets: cars (parked, and queued at the stop lines), lamp posts, range signs, two camera masts.

Seed 7: 10 buildings, 12,363 solver bodies and 3,892 panes, worth $39.1 million.

## Damage, and what a building does about it

Four calls, each usable from code with no player (`src/world/api.ts` has the exact contracts):

| Call | What it does |
| --- | --- |
| `blast(at, radius, power)` | Breaks out the pieces inside the radius and throws them; glass breaks out to three radii, nearest first |
| `tube(from, to, radius, speed)` | A body flying through: knocks loose the pieces along the path and pushes them along it, leaving a hole |
| `groundShock(at, radius, power)` | A crater mark, the ground-floor supports inside the radius crushed, cars lifted, glass broken further out |
| `pressureWave(from, to, radius, speed)` | Glass only, each pane breaking as the wave reaches it |

After any of them the building answers by two rules (`src/world/structure.ts`):

1. **Connection.** The pieces and the pairs that touch are a graph. Whatever no longer reaches the ground through standing structure falls: a small part as loose pieces at once, a big part as one block after hanging for half a second. Facade carries nothing.
2. **Overload.** Each storey's carriers (columns and strips of core wall) are checked as supports under a rigid load: each takes its share of the weight above by area, plus its share of the overturning moment when the supports are no longer under the centre of the load. A carrier asked for more than 1.7 times what its storey was sized for fails, the most loaded line first, a wave every 0.3 s after a 0.8 s beat. If what is left is one line beside the load, that line holds as a hinge and the part above turns on it.

A falling block (`src/world/collapse.ts`) is one rigid body. What it comes down on pushes back like columns being crushed: up to a plateau and no more. So a heavy block runs to the ground, crushing the storeys under it one at a time and then its own storeys against the heap, and a light top section pancakes a floor or two and stops. A building that keeps enough support stands with a hole in it.

## What is rules and what is physics

So nobody mistakes one for the other. "Rules" run on the CPU and are authored: thresholds, timers and a small rigid-body model of our own. "Solver" is three-avbd on the GPU.

| Behaviour | Rules and timers | The solver |
| --- | --- | --- |
| Standing | Every piece is a fixed body; nothing is stepped while nothing is loose (0 solver steps while standing) | Nothing |
| A blast, a tube, a ground shock | Which pieces break out (inside the radius), which of them go straight to dust and drawn fragments (the nearest and smallest), the velocity each starts with, which neighbours are left standing but broken (the ragged edge of a hole), the crater mark | Every piece from the step it is released: flight, landing, piling, cars and lamp posts knocked about |
| Glass | All of it. A pane breaks when a call reaches it (with a delay by distance), when its host piece leaves, or at a rate while it rides a falling block. Shards are drawn only | Nothing |
| What no longer stands | The graph search; the line between a small part and a big one (10 structural pieces); the half second a big part hangs | The pieces of a small part, falling |
| Overload | The statics rule, the 1.7 margin, the 0.8 s beat, the 0.3 s waves, the hinge | The chunks the crushed carriers become |
| A falling block | Its whole motion: one rigid body integrated on the CPU (gravity; resistance at nine points of its underside, capped at 0.24 of what the storey being crushed held when sound; half of each crushed storey's mass joining it; a hinge of stiff springs that gives at 0.1 rad or 0.2 s after the low edge lands; spin lost while crushing). This is our model, not the solver's. Also: which lower storey is crushed when, the facade and glass it sheds on the way and how fast, the cracks drawn on it, when a piece that has reached the heap is let go | Each piece after it leaves the block |
| Rubble | A piece that hits hard (loses more than 3.5 m/s between readbacks) breaks into an irregular chunk; a piece lying still for 1.5 s (0.45 s near the cap) is frozen where it lies; past the cap of loose bodies, new releases become drawn fragments instead | Piling, sliding and coming to rest |
| Dust and fragments | Drawn only: nothing collides | Nothing |
| The swept capsule | All of it, on the CPU, against boxes the generator knows | Nothing |

Broken pieces are drawn as irregular chunks (the box's 26 surface points pulled in, `src/world/chunks.ts`). They collide as a box a little inside the chunk by default. With `hulls=1` they collide as the chunk's convex hull, built from the same points: what is drawn is then exactly what collides, at two to three times the solver step (Budgets, below).

## Budgets

All measured on Zach's laptop (NVIDIA GeForce RTX 5070 Laptop GPU; WebGPU reports `nvidia`, `blackwell`, not a fallback adapter), Edge, 2026-11-27, seed 7, free-running with nothing captured, on the build these numbers are committed with. Source: `captures/timings.json`. Frame times are the gaps between animation frames, so they cannot read below the display's 16.7 ms. "Physics" is one solver step timed on the GPU by timestamp queries. "Script" is the page's own work in a frame.

The worst case is `scene=worst`: one tower brought down at 1 s, then the 20-storey tower by a mid-height blast at 9 s while the first heap still lies there, 24 s in all. `scene=stress` is more than the game should ask for: the four tallest towers cut at once, 16 s.

| Run | Frames | Median ms | 95th | 99th | Worst | Over 20 ms | Physics ms (median / 95th / worst) | Script ms (median / worst) | Peak loose | Frozen at the end | To fragments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Worst case, headless 1280x720 | 1,441 | 16.7 | 16.8 | 16.8 | 18.0 | 0.0% | 1.76 / 2.52 / 3.19 | 4.2 / 20.0 | 1,691 | 3,509 | 465 |
| Worst case, real window 1256x671 | 1,441 | 16.7 | 16.8 | 16.9 | 19.0 | 0.0% | 1.82 / 2.33 / 3.73 | 3.4 / 15.4 | 1,699 | 3,528 | 446 |
| Stress, headless | 961 | 16.7 | 16.8 | 16.8 | 17.0 | 0.0% | 2.01 / 2.77 / 3.79 | 4.5 / 15.6 | 3,000 (the cap) | 5,872 | 1,724 |
| Stress with the cap at 6,000 (`cap=6000`), headless | 961 | 16.7 | 16.8 | 16.8 | 17.0 | 0.0% | 2.23 / 2.97 / 3.45 | 4.6 / 23.8 | 4,831 | 6,803 | 790 |
| Worst case with hull colliders (`hulls=1`), headless | 1,428 | 16.7 | 16.8 | 16.9 | 66.7 | 0.6% | 3.94 / 6.14 / 8.83 | 3.7 / 56.2 | 1,791 | 3,517 | 444 |

- **The cap on loose bodies is 3,000.** In the worst case the brief names, about 1,700 are loose at the peak, so the cap leaves room for a player adding blasts to a collapse in progress. Only the four-towers stress reaches it, and there the frame holds (worst 17.0 ms) with 1,724 pieces turned to drawn fragments instead of bodies. The solver has room for more on this laptop (the same stress with the cap at 6,000 had 4,831 loose for 2.23 ms a step at the median), but the script's worst frame grows with what is loose (23.8 ms there against 15.6), and the weakest device this has to run on is a phone, where the prototype's 2,867 loose bodies are the most anybody has seen run smoothly. 3,000 stays inside that. Nothing here has been measured on a phone.
- **Holding the cap.** Pieces are handed to the solver 70 a step at most (in earlier builds today, 240 a step cost 33 ms frames at the moment of a blast, and 110 a step still cost five of them in a real window). Rubble lying still is frozen after 1.5 s, or 0.45 s when four fifths of the cap is in use. Past the cap, a released piece becomes drawn fragments and dust (cars and street things excepted).
- **Hull colliders** work and are off by default: about twice the solver step at the median and nearly three times at worst, late frames when many hulls are first built (66.7 ms at the worst), and no difference that shows from ten metres.
- **A frame's script can run long without a frame being late.** The worst script frame in the worst case was 20.0 ms headless; the worst gap between frames was 18.0 ms. Animation-frame gaps do not always register one long script frame, so count the moment of a big blast as a frame that may be shown late.
- **Load is slow.** In a fresh browser profile (no shader cache), unbundled from the dev server, the district is ready about 2.5 s after the page is asked for, but frames are not flowing until about 10 s in a real window (9.7 and 10.3 s in two runs; 12.7 s headless in one): the GPU builds every pipeline in the first few frames and shows nothing meanwhile. `npm run play` prints both figures. The tower prototype took 4.4 s. Nothing in the timings above includes this: they start at the first damage call.
- Another Edge with its own GPU process (a different job on this laptop, not started here) was running throughout. One windowed timing run, before these, never became ready and was repeated; why is not known.

## Layout

| Path | What |
| --- | --- |
| `src/world/api.ts` | The interface. Player code imports this and nothing else from `src/world` or `src/render` |
| `src/world/generate.ts`, `building.ts`, `welds.ts`, `rng.ts`, `types.ts` | The district as data: pure, seeded |
| `src/world/structure.ts` | The connection and overload rules: pure |
| `src/world/collapse.ts` | A falling block as one rigid body: pure |
| `src/world/grid.ts` | The coarse grid and the swept capsule test: pure |
| `src/world/chunks.ts` | The shape of a broken piece, shared by the CPU (hulls) and the shader (drawing) |
| `src/world/bodies.ts` | The pieces in the GPU solver: fixed, loose, frozen, carried, gone |
| `src/world/district.ts` | The world at run time: the four calls, the rules on the clock, the cap, events |
| `src/render/` | The renderer, sky, ground and streets; pieces, glass and cars; dust, shards and fragments |
| `src/debug/main.ts`, `debug.html` | The harness |
| `tests/` | Unit tests (Vitest) for everything marked pure |
| `tools/` | Edge driven over the DevTools protocol: `film.mjs`, `time.mjs`, `play.mjs`, `stills.mjs` |
| `captures/` | Contact sheets and `timings.json` (clips, stills and logs stay local) |

Licences and what was learned from where: `THIRD-PARTY-NOTICES.md`.
