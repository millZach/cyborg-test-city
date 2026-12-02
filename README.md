# Cyborg Test City

A browser game, working title: fly a cyborg through a purpose-built test city and break it, and the buildings fail the way buildings fail. Every structure is a numbered test article, and the people in the city panic, flee and, in uniform, fight back.

**Where it stands.** The world exists, and a first test flight through it. This build is a small district of the test city whose buildings can be damaged at any point and answer by two rules, and `fly.html`, where the pilot is flown through it from a chase camera with the keyboard and the mouse: flight, a ram, a dive slam, a boost, a blast and the damage total. Sound, touch controls, goals and the game's own page come next. Everything outside the world is built on one interface file: [`src/world/api.ts`](src/world/api.ts).

`AGENTS.md` says what is expensive to get wrong and how to prove a change. This file says what is here and how it works.

## Run it

Needs a browser with WebGPU (Chrome or Edge). There is no fallback: the physics is on the GPU.

```
npm install
npm run dev          # http://127.0.0.1:5340/debug.html
```

`fly.html` (http://127.0.0.1:5340/fly.html) is the test flight: see "The test flight" below.

`debug.html` is the district on its own with a free camera. Keys: `1` blast, `2` tube, `3` ground shock, `4` pressure wave, `B` big blast, each fired at what the camera looks at; `R` reset; `F` dust; `C` next camera; `H` hide the readout; `W A S D Q E` fly (Shift: fast), drag or arrow keys to look.

With no input: `debug.html?scene=midblast` (or `tube`, `shock`, `wave`, `worst`, `stress`). Other parameters: `seed=7`, `dust=0`, `hud=0`, `cam=range|corner|street|over|tall`, `eye=x,y,z&look=x,y,z`, `cap=3000`, `hulls=1`, `iterations=8`.

```
npm run typecheck    # tsc
npm test             # unit tests of the pure logic (no GPU)
npm run build        # dist/
npm run play         # the harness by real key presses in a real window
npm run film         # four clips and contact sheets into captures/
npm run time         # the worst case, free-running, into captures/timings.json
npm run fly:film     # the test flight along a fixed route, by real keys and mouse: captures/fly.mp4 and contact sheets
npm run fly:time     # the same route free-running, nothing captured: captures/fly-timings.json
npm run fly:plan     # where that route goes, worked out with no browser and no GPU
```

## The district

`generateDistrict(seed)` (`src/world/generate.ts`) is pure and seeded: the same seed gives the same district. Two streets each way cut the ground into nine blocks. Most hold one building, one or two hold a pair of small ones, one may be a parking lot. Eight to twelve buildings of 6 to 20 storeys, always one of 20 and one of 6; neighbours never share a height, a facade or a tone.

A building (`src/world/building.ts`) is architectural pieces, each an axis-aligned box as built, each with a material and a replacement value in dollars: columns on a 6 m grid, a lift core of wall strips, floor slabs in panels whose joints wander, and one of three facades (a spandrel band over ribbon glazing; a brick or concrete wall with punched windows; a glass curtain wall). A two-digit number is stencilled on two opposite faces. Glass panes are not solver bodies: each hangs from a piece and shatters into shards.

In the streets: cars (parked, and queued at the stop lines), lamp posts, range signs, two camera masts.

Seed 7, this legacy generator: 10 buildings, 12,363 solver bodies and 3,892 panes, worth $39.1 million (measured 2026-11-27 on the legacy world; not re-measured since, because the legacy harness no longer starts).

Seed 7 on the v2 world `fly.html` runs (`generateDistrictV2`, the Downtown massing): 29 buildings of 6 to 20 storeys, 26,317 solver bodies standing (24,634 of them building pieces), 55,959 bonds, 8,484 panes, 141 cars and 68 lamp posts, worth $86.1 million. Counted on the CPU (`node tools/body-budget.ts --stable` and the generator's own totals) on the build these numbers are committed with, 2026-11-30.

## Damage, and what a building does about it

Five calls, each usable from code with no player (`src/world/api.ts` has the exact contracts):

| Call | What it does |
| --- | --- |
| `blast(at, radius, power)` | Breaks out the pieces inside the radius and throws them; glass breaks out to three radii, nearest first |
| `tube(from, to, radius, speed)` | A body flying through: knocks loose the pieces along the path and pushes them along it, leaving a hole |
| `groundShock(at, radius, power)` | A crater mark, the ground-floor supports inside the radius crushed, cars lifted, glass broken further out |
| `pressureWave(from, to, radius, speed)` | Glass only, each pane breaking as the wave reaches it |
| `beam(at, dir, depth, radius)` | A cutting beam where it strikes: the pieces there are cut out and drop, the glass breaks, and a scar is left glowing. Called a dozen times a second while a beam is held |

**Cars go up.** A blast, a tube, a ground shock or a beam that reaches a car sets it off. A moment later it explodes: a small blast of its own (radius 3.2 m), a ball of fire that cools to black smoke, sparks, the car thrown and left burnt out and burning for a few seconds. Cars within 5.5 m are set off in turn, 0.2 to 0.5 s later, so a row of parked cars goes up one after another. The world tells listeners with a `carExploded` event. Nothing else in the district burns.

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
| Cars | All of it: what sets one off, the fuse, the chain, how it is thrown. The fire, smoke and sparks are drawn only | The thrown car, and what its blast knocks loose |
| Glass | All of it. A pane breaks when a call reaches it (with a delay by distance), when its host piece leaves, or at a rate while it rides a falling block. Shards are drawn only | Nothing |
| What no longer stands | The graph search; the line between a small part and a big one (10 structural pieces); the half second a big part hangs | The pieces of a small part, falling |
| Overload | The statics rule, the 1.7 margin, the 0.8 s beat, the 0.3 s waves, the hinge | The chunks the crushed carriers become |
| A falling block | Its whole motion: one rigid body integrated on the CPU (gravity; resistance at nine points of its underside, capped at 0.24 of what the storey being crushed held when sound; a quarter of each crushed storey's mass joining it; a hinge of stiff springs that gives at 0.1 rad or 0.2 s after the low edge lands; spin lost while crushing). This is our model, not the solver's. Also: which lower storey is crushed when, the facade and glass it sheds on the way and how fast, the cracks drawn on it, when a piece that has reached the heap is let go | Each piece after it leaves the block |
| Rubble | A piece that hits hard (loses more than 3.5 m/s between readbacks) breaks into an irregular chunk; a piece lying still for 1.5 s (0.45 s near the cap) is frozen where it lies; past the cap of loose bodies, new releases become drawn fragments instead | Piling, sliding and coming to rest |
| Dust and fragments | Drawn only: nothing collides | Nothing |
| The swept capsule | All of it, on the CPU, against boxes the generator knows | Nothing |

Broken pieces are drawn as irregular chunks (the box's 26 surface points pulled in, `src/world/chunks.ts`). They collide as a box a little inside the chunk by default. With `hulls=1` they collide as the chunk's convex hull, built from the same points: what is drawn is then exactly what collides, at two to three times the solver step (Budgets, below).

## Budgets

Measured on Zach's laptop (NVIDIA GeForce RTX 5070 Laptop GPU; WebGPU reports `nvidia`, `blackwell`, not a fallback adapter), Edge with `--disable-extensions`, 2026-11-30, seed 7, on the v2 world of the build these numbers are committed with (PR #15, the folded browser version). Frame times are the gaps between animation frames, so with vsync on they cannot read below the display's 16.7 ms. "Script" is the page's own work in a frame. The laptop was shared with two Unreal builds throughout (a GPU lock kept the browser runs one at a time, but not the builds' CPU load), so these are not numbers from a quiet machine.

The worst case is `node tools/worst-case.mjs time`: the tallest building (#33, 20 storeys) brought down at mid-height at 9 s across a 24 m street onto the heap of its neighbour (#21, 11 storeys, blasted at 30% of its height at 1 s), 24 s, headless 1280x720, seen from the harness camera. The heavy session is `node tools/worst-case.mjs heavy`: #17, #16 and #24 blasted 12 s apart, then the worst case, 61 s. `UNCAPPED=1` turns vsync and the frame-rate limit off.

| Run | Frames | Median ms | 95th | 99th | Worst | Over 20 ms | Script ms (median / 95th) | Peak bodies | Peak loose |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Worst case, vsync on, run 1 | 1,433 | 16.7 | 16.8 | 16.8 | 50.1 | 0.21% | 8.4 / 10.7 | 29,996 | 3,752 |
| Worst case, vsync on, run 2 | 1,430 | 16.7 | 16.8 | 16.9 | 50.0 | 0.49% | 9.5 / 11.5 | 30,336 | 4,168 |
| Worst case, vsync off, run 1 | 2,351 | 9.6 | 14.7 | 26.4 | 64.6 | 1.53% | 9.2 / 13.8 | 30,150 | 3,898 |
| Worst case, vsync off, run 2 | 2,517 | 9.3 | 13.6 | 17.6 | 61.2 | 0.91% | 8.9 / 12.1 | 30,409 | 4,112 |
| Heavy session, run 1 | 3,458 | 16.7 | 33.3 | 33.4 | 50.2 | 5.61% | 10.8 / 23.9 | 37,189 | 10,330 |
| Heavy session, run 2 | 3,530 | 16.7 | 16.8 | 33.4 | 66.6 | 3.57% | 10.4 / 21.0 | 38,247 | 11,742 |

- **What a collapse really costs.** With vsync off the worst case runs at 9.3 to 9.6 ms at the median and 13.6 to 14.7 ms at the 95th percentile: a 60 Hz frame (physics steps on a fixed 60 Hz clock) has room to spare most of the time, and the vsync-locked 16.8 ms is not hiding a 30 ms frame. It does hide a tail: 0.9 to 1.5% of frames take over 20 ms with vsync off (to 65 ms, at the moments pieces are spawned), against 0.2 to 0.5% locked. Seen from close (the people prototype's scene: #17 blasted at its core, the camera 50 m off, fly.html's own loop, vsync off), the same kind of collapse measured a 95th percentile of 29.7 and 31.8 ms in two runs while the laptop was busy, and 17.1 and 17.2 ms in two runs fifteen minutes later; so the prototype's 30.6 ms is real, and it is mostly the machine's other load, not the collapse alone.
- **The heavy session fails the budget rule on this build** (60 fps at the median and the 95th percentile): one run of two has a 95th percentile of 33.3 ms, and both have 3.6 to 5.6% of frames over 20 ms. The cause is measured: the landing-break fix in this PR (a piece past the 24-a-readback cap now breaks at the next readback instead of staying whole) raises the session's ground breaks from about 1,500 to 2,100 to 2,300, and with them peak bodies by about 3,700 and peak loose by about 2,000. The same build with that fix backed out passed the session in the same hour (3,645 frames, 16.7 / 16.8 / 16.8 / 50.0 ms, 0.25% over 20 ms, 34,557 bodies and 8,640 loose at the peak), as did `shapes-polish` on its own, twice (16.8 ms at the 95th, 0.3 and 0.8% over 20 ms). Peak bodies stay under the cap less the 2,500 ground-break headroom (38,460).
- **The cap on bodies is 40,960** (`DISTRICT_V2_MAX_BODIES`); 26,317 stand before anything is hit, which leaves 14,643 for fracture chunks, fragments and debris bodies.
- **Load is slow.** In the `fly:time` run the district was ready 5.2 s after the page was asked for, and frames were flowing at 33.5 s (the GPU builds every pipeline in the first frames). No table here includes this.

The legacy world's budgets (`npm run time`, the 3,000-body loose cap, hull colliders) were measured on 2026-11-27 and are in this file's history; they are not repeated here because the legacy harness no longer starts and they describe a world the game no longer runs.

## The test flight

`fly.html` puts the pilot in the district, on her feet. Click the page to take the mouse (Esc gives it back).

On foot:

| Input | What it does |
| --- | --- |
| Mouse | Looks. The crosshair is the middle of the view. |
| `W` `A` `S` `D` | Runs her, 6.5 m/s, the way the camera faces; she turns to face the way she goes. |
| `Alt`, held | Walks, 1.6 m/s. |
| `Shift`, held | Sprints: 28 m/s (101 km/h), a second to wind up. At the sprint a pane or a wall in her way is gone through, as a ram in flight; at a run they stop her. |
| `Space` | Jumps when it is let go. A tap (under 0.15 s) is a hop of 1.5 m. Held, it charges (the bar turns orange and she crouches): 80 m at a full second, enough to clear the tallest tower. |
| `Space`, in the air | Lights the thrusters: from there on she flies (below). It is the only way into flight. |

- **What she stands on.** The ground, roofs, floors, and rubble that has come to rest. She steps up anything 0.7 m high or less (a kerb, a lump of rubble, a roof's parapet) and follows the floor down as far; anything higher is a wall. Off an edge she falls, keeping her speed. A heap of rubble she climbs lump by lump where the lumps are low, and is stopped where one is over 0.7 m: jump it.
- **The jump.** Gravity without thrust is 30 m/s2, three times real, so a leap is quick: a full one leaves the ground at 69 m/s, tops out in 2.3 s and is down in 4.6. She keeps the speed she ran or sprinted off with, and the keys push her sideways a little in the air. Coming down onto the ground at 35 m/s or more is a slam, as in flight; slower, or onto a roof at any speed, she lands on her feet.
- **Her feet keep step.** Standing, walking, running and sprinting are four clips mixed by her speed, and the cycle of steps turns at the rate that speed needs, up to 1.6 times as made. Past that (the sprint) her feet slide, and her boot jets light to carry her.
- **Alt.** Alt with a letter is a browser shortcut and Alt alone opens the browser's menu, so the page takes every key pressed with Alt. `node tools/fly.mjs alt` is the check, with real key presses, pointer locked and not; it needs the test window in front and presses nothing otherwise. It has not yet had a run in which Windows let the window come to the front, so Alt is unproven with real keys.

In the air:

| Input | What it does |
| --- | --- |
| `W` | Thrust along the line of sight: up to cruise, 90 m/s. Her heading swings round to where you look: an easy turn costs no speed, and a hard one sheds it (see Turning). |
| `A` `S` `D`, `Space`, `C` or `Ctrl` | Sideways, back, up, down at hover speed, 15 m/s. Use `C`: the browser keeps `Ctrl+W` (close the tab) for itself, and the page can only ask before it goes. |
| `Shift` | Boost: a 0.2 s wind-up, then a dash of 400 m in 1.5 s (294 m/s at its top) that sends the glass-only pressure wave along its path. 3.5 s to charge again (the bar under the speed). |
| Click | A blast (radius 8 m) 3 m into whatever the crosshair is on. |
| `F` or the right button, held | The beams from her eyes, to whatever the crosshair is on: they cut what they strike (0.7 m wide, 2.2 m deep, twelve cuts a second), set off cars, and leave a glowing scar. They reach 600 m. |
| `X` | Cuts the thrust: she drops. `Space` relights it. |
| `R`, `H` | Reset the district; hide the readout. |

- **Ram.** Into a building or a street thing at 30 m/s or more (the speed into the surface, so a glancing touch slides): a tube of radius 1.3 m is punched along her path, a few metres at a time, and each punch costs her speed. Slower than that she slides along the wall. A ram, once begun, goes on to the far side.
- **Dive slam.** Onto the ground at 35 m/s downwards or more: the ground shock where she lands (radius 8 to 16 m by speed), and she lands hard. She turns feet first a third of a second before.
- **Landing.** Hold descend onto a floor at low speed and she sets down, and is on foot again.
- **Turning.** With `W` held the thrusters push across her motion at up to 252 m/s2, which at cruise swings her heading at 2.8 rad/s. With the line of sight more than 15 degrees off her heading she asks for less speed (down to 15% of it from 70 degrees on) and sheds what she has at up to 400 m/s2; slower, the same push swings her faster. So a slow sweep of the mouse is a wide turn at speed (a half turn in 0.9 s: 55 m across, never under 73 m/s), and a quick one brings her round almost on the spot (a half turn in 0.45 s: 10 m across and 19 m on, down to 12 m/s, back at cruise 2.2 s after it began). The streets are 14 m wide and the facades across a crossroads 36 m apart: a unit test turns her round inside one at cruise, both ways, touching nothing.
- **Rubble.** Every step she asks the world (`shove`) about the stretch she covered. Loose pieces in the air that she touches are knocked aside (a whole piece hit at 30 m/s or more breaks), and a falling block she is inside loses the pieces she touches. What they take slows her, to no less than 36 m/s the way she was going (she must still be able to ram her way out of a building), and knocks her the way they were going: a slab coming down on her takes her with it. It is a rule on the CPU, not the solver: loose pieces are taken to be where the solver last reported them, moved on as they were moving.
- She is not a physics body: she is moved on the CPU and swept through `world.sweep` every step (`src/flight/controller.ts`, which has no three.js in it and is what the unit tests cover).
- The camera (`src/flight/chase.ts`) is an arm behind and above her along the line of sight (on foot 4 m behind her, 5.4 m and wider at the sprint), sprung against her changes of speed, wider with speed, and pulled in along the arm whenever something is in the way. In a dash it stays 6.5 m behind her and opens to 92 degrees; the pressure wave is sent 28 m ahead of her, so the glass breaks in front of the camera on both sides of the street. After a slam it backs off to 8 m, and the line of sight, which was down the dive, is brought up to 36 degrees below level, so the landing, the crater and the shock are seen from behind and above. Dust within 9 m of any camera thins, to nothing at 1.5 m.
- The model (`src/flight/pilot.ts`, `MODEL`) is one file, `public/character/pilot.glb`, nine clip names, how fast each cycle of steps walks, and a few bone names. The file is not in the repository, because its clips are Mixamo's: the published game gets it at deploy time from a private repository, and to run `fly.html` locally you need your own copy at that path. `Floating` and `Flying` are mixed by speed; `Hard Landing` plays for a slam; `Falling` is the air without thrust; `Idle`, `Walking`, `Running` and `Sprint` are her feet, and the crouch is a frame of `Jump`. A file without the on-foot clips still loads (`Floating` stands in). Her thrusters are a jet of flame out of each boot, in line with the calf (white at the nozzle, orange at the tip, 0.9 m long hovering, 1.7 m at cruise, 3.6 m in a dash), and two small lights on the spine. Under 9 m up the jets raise dust from the ground.

Parameters: `seed=7`, `dust=0`, `hud=0`, `zoom=0.5` (the camera nearer), `sens=0.0022` (radians of look per pixel), `lock=0` (no pointer lock: the mouse always looks and every click fires), `hand=marked` (with `lock=0`: only mouse events carrying Alt and Meta count).

**Proving it.** `node tools/fly.mjs film` plays a fixed route (`tools/fly-route.mjs`: a hop and Space again to take off, boost down the west street, a wide turn in the desert, a turn round inside a crossroads, climb, dive slam among the cars of the parking lot, the beams across building 27, blast it, fly through what that threw and through the tower, turn round, back through its top as it comes down) into a real Edge window with real key, mouse-move and click events, stepping the game a fixed sixtieth of a second and grabbing every other step: `captures/fly.mp4`, `fly.sheet.jpg` (a frame a second) and a closer sheet of each thing the route shows (`fly.boost.sheet.jpg`, `fly.turn.sheet.jpg`, `fly.slam.sheet.jpg`, `fly.beam.sheet.jpg`, `fly.ram.sheet.jpg`, `fly.rubble.sheet.jpg`). `node tools/fly.mjs time` plays the same route free-running with nothing captured, into `captures/fly-timings.json`. `node tools/fly.mjs plan` works out where the route goes against a stand-in for the district with no browser, which is how the route is changed. The tools play with `lock=0`, the mouse three times as quick, and `hand=marked`: a window that does not have the keyboard focus is refused pointer lock, the tools do not take the focus from whoever is at the machine, and without the lock the mouse has only the window's width to move in. Their mouse events carry Alt and Meta and the page counts no others, because a real mouse passing over the window in the middle of a run otherwise turns her view (it happened once). A run in which her view did not end where the mouse sent it fails, and leaves the last good clip and sheets alone. `node tools/fly.mjs lock` checks the locked pointer itself, as a player has it: it takes the keyboard focus and the real mouse pointer for about three seconds, clicks, and turns her view further than the window is wide. The tools wait while any other Edge with a debugging port is running, and use ports 5350 to 5353.

Measured on the laptop (RTX 5070 Laptop GPU, Edge in a real window 1256 by 671, 60 Hz), 2026-11-30, on the folded build (PR #15), the 24 s route (`npm run fly:time`): 1,430 frames, median 16.7 ms, 95th percentile 16.8 ms, 99th 16.9 ms, worst 66.7 ms (the start-up hitch at 0.5 s; five more frames of about 33 ms later in the route), 0.4% over 20 ms; the page's own work in a frame 9.3 ms at the median and 43.8 ms at worst; 443 pieces loose at the peak and 26,785 solver bodies at the end. Building 27 does not come down on this route any more. Source: `captures/fly-timings.json`, set `windowed`. The film of the same route is `npm run fly:film -- --name reference-fly`, attached to the draft release `browser-reference-proof`.

**On foot.** `--route foot` on any of those commands (`npm run foot:film`, `foot:time`, `foot:plan`) plays the second route in that file: walk, run, sprint through building 21 and out of its back, a full charged leap, Space at the top, down onto the roof of building 37, a sprint off its edge, and a fall into the parking lot that ends in a slam among the cars. It writes `captures/foot.mp4`, `foot.sheet.jpg` and closer sheets (`foot.gaits`, `foot.sprint`, `foot.jump`, `foot.roof`, `foot.edge`, `foot.slam`). Measured the same way (`npm run foot:time`, 2026-11-30, the folded build), the 20 s route: 1,192 frames, median 16.7 ms, 95th percentile 16.8 ms, worst 116.8 ms (the start-up hitch at 0.4 s, the only frame over 25 ms), 0.1% over 20 ms; the page's own work 10.2 ms at the median and 32.4 ms at worst; 294 pieces loose at the peak. Source: set `foot-windowed`.

## Layout

| Path | What |
| --- | --- |
| `src/world/api.ts` | The interface. Player code imports this and nothing else from `src/world` or `src/render` |
| `src/world/generate.ts`, `building.ts`, `welds.ts`, `rng.ts`, `types.ts` | The district as data: pure, seeded |
| `src/world/structure.ts` | The connection and overload rules: pure |
| `src/world/collapse.ts` | A falling block as one rigid body: pure |
| `src/world/grid.ts` | The coarse grid and the swept capsule test: pure |
| `src/world/shove.ts` | What a body flying through rubble does to a piece it touches: pure |
| `src/world/chunks.ts` | The shape of a broken piece, shared by the CPU (hulls) and the shader (drawing) |
| `src/world/bodies.ts` | The pieces in the GPU solver: fixed, loose, frozen, carried, gone |
| `src/world/district.ts` | The world at run time: the five damage calls and the shove, the cars, the rules on the clock, the cap, events |
| `src/render/` | The renderer, sky, ground and streets; pieces, glass and cars; dust and fire, shards, fragments and sparks |
| `src/debug/main.ts`, `debug.html` | The harness |
| `src/flight/controller.ts`, `chase.ts`, `input.ts` | The pilot's motion on foot and in the air, the chase camera and the key mapping: pure |
| `src/flight/pilot.ts`, `beams.ts`, `main.ts`, `fly.html` | The character model, its clips and its jets; the beams from her eyes; the test flight page |
| `public/character/pilot.glb` | The character: one skinned mesh, ten clips (not in the repository) |
| `tests/` | Unit tests (Vitest) for everything marked pure |
| `tools/` | Edge driven over the DevTools protocol: `film.mjs`, `time.mjs`, `play.mjs`, `stills.mjs`; and for the test flight `fly.mjs` and its route `fly-route.mjs` |
| `captures/` | Contact sheets and `timings.json` (clips, stills and logs stay local) |

Licences and what was learned from where: `THIRD-PARTY-NOTICES.md`.
