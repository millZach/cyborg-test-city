# Cyborg Test City

A browser game. You fly a cyborg through a purpose-built test city and break it, and the buildings fail the way buildings fail. It runs on GPU physics and is played from a link. "Cyborg Test City" is a working title; the game's name is undecided.

## What is expensive to get wrong

- **Desktop WebGPU showcase.** The physics v2 engine targets Zach's laptop (NVIDIA GeForce RTX 5070 Laptop GPU) in a WebGPU browser at a locked 60 fps, with no mobile body cap. The physics needs WebGPU and has no fallback. Judge every feature by realistic destruction fidelity and holding 60 fps on desktop WebGPU.
- **The collapse.** A building stands for a beat after it is hit, then goes: glass first, floors landing on floors, dust. This is the product. A collapse that is cheaper to compute and less believable is a regression.
- **Honest numbers.** Any figure quoted in the game, the README or a post (piece counts, frame rates, "runs on phones") comes from a measured run of the current build.
- **Original work.** The character, name, city and art are ours. Study existing games; build our own. Free CC0 surface scans (photographed textures of real materials such as concrete) are allowed. Like reused MIT library code, each one keeps its credit in `THIRD-PARTY-NOTICES.md`.
- **People, but nothing real.** The city has people in it. Pedestrians, office workers and drivers panic and flee; police, then SWAT, then the army fight back. Hits on people are graphic, with blood and wounds but no dismemberment, and a setting turns the gore off for clips. Nothing is real: no real places, people or brands. Nothing is taller than 20 storeys.

## Decisions so far

- Browser, played from a link: three.js on WebGPU with the `three-avbd` GPU rigid-body solver. The city is generated in code.
- Setting: a mid-rise test city in the desert, 6 to 20 storeys, every structure a numbered test article.
- Camera: third person, the cyborg always in frame.
- She starts on foot (run, sprint, a charged jump); Space in the air lights the thrusters, and that is the only way into flight.
- Lead with the body: flight, a ram through a building, a dive slam, a supersonic boost that blows out windows. Ranged powers come after.
- She can be hurt. The more she wrecks, the harder they come: police, then SWAT, then soldiers, armoured trucks and helicopters. Their fire takes her health; at zero she explodes and restarts at the edge of town, with the wreckage kept. An invincible mode turns damage off.
- First playable: keyboard and mouse. Touch comes next.

## Read first

- `CONTEXT.md` for the game's vocabulary, once it exists.
- `src/world/api.ts` before writing code that touches the world. It is the whole interface between the district (buildings, damage, collapse) and everything else, with a comment on every call. `README.md` says what behind it is a rule and what is physics.
- The tower prototype, on the tag `prototype/tower-collapse`, before touching how buildings stand, fail or are drawn. It proved a 20-storey, 3,419-piece collapse at 60 fps on a laptop and a phone, and its `README.md` and code record what worked: fixed pieces that cost nothing while standing, a support rule on the CPU, a falling section carried as one body, welds that take over once it comes apart. `git worktree add ../tower-proto prototype/tower-collapse` checks it out. On Zach's laptop a copy also sits in `prototypes/`, which git ignores.
- On Zach's laptop, `D:\.zstack\cyborg-brainstorm\`, before a design-level change: `concepts.result.md` (the powers and how they combine, the taste rules), `tech-scout.result.md` (budgets, the realism ladder), `tower-spike.result.md` (what looks wrong in a collapse and the fixes, in order), `viral-teardown.result.md` (how the game will be shown).

## Prove a change

- Prove it in a real browser on the real GPU. `tools/` holds the scripts that launch Edge with the flags that give the NVIDIA adapter, play with real key presses, film a run and time its frames. Film and timing are separate runs, because capturing slows the page.
- Launch Edge for tests with `--disable-extensions`. On the laptop an installed extension otherwise opens its own tab about 9 seconds in and freezes the test page's frames, which looks exactly like a GPU hang.
- One GPU job at a time on a machine: one browser, one film or timing run.
- Full test suites run on GitHub. On the laptop, run only the tests for the code you changed.

The commands, from the repo root (`README.md` says what each writes and how to read it):

| Command | What it proves |
| --- | --- |
| `npm run dev`, then http://127.0.0.1:5340/debug.html | The district on its own, by hand: keys 1 to 4 fire each damage call at what the camera looks at, R resets. `debug.html?scene=midblast` (or `tube`, `shock`, `wave`, `worst`, `stress`) runs a scripted scene with no input. |
| `npm run play` | The harness played by real key presses in a real window: standing with the solver idle, each of the four damage keys, reset back to within a millimetre. `-- --headless` for no window. |
| `npm run film` | The four clips (12 s, 1280 by 720, fixed steps) and a contact sheet each, in `captures/`. `-- --only midblast` for one. Look at the sheets. |
| `npm run time` | The worst case (a 20-storey tower brought down at mid-height onto the rubble of an earlier collapse), free-running, into `captures/timings.json`. `-- --windowed` for a real window. It refuses any adapter but the NVIDIA one, and a run in which the solver stopped itself. |
| `node tools/stills.mjs --name x --query "scene=midblast&dust=0" --at 2,6,12` | Stills at chosen times from any view, for looking at one thing closely. |
| `npx vitest run tests/structure.test.ts` | One test file: the pure logic needs no GPU. |
| `npm run dev`, then http://127.0.0.1:5340/fly.html | The test flight, by hand: click to take the mouse. On foot W A S D, Shift sprints, Alt walks, Space jumps (hold to charge); Space in the air lights the thrusters, then W A S D, Space, C, Shift to boost. Click to blast, hold F for the eye beams, R resets. |
| `npm run fly:film` | The test flight along a fixed route (`tools/fly-route.mjs`) by real key, mouse and click events in a real window, fixed steps: `captures/fly.mp4`, `fly.sheet.jpg` and a closer sheet each of the boost, the turn, the slam, the beams, the ram and the rubble. Look at the sheets. |
| `npm run fly:time` | The same route free-running, nothing captured, into `captures/fly-timings.json`. |
| `npm run fly:plan` | Where the route goes, with no browser and no GPU. Run it after changing the route or the flight's numbers, before filming. |
| `npm run foot:film`, `foot:time`, `foot:plan` | The same three for the route on foot (walk, run, sprint through a building, a charged leap, a roof, a fall): `captures/foot.mp4` and its sheets; timings in the `foot-windowed` set. |
| `node tools/fly.mjs alt` | The walk key with real key presses, pointer locked and not. It takes the keyboard focus for about six seconds and presses nothing unless the test page is the window in front. |

The tools serve the page themselves on ports 5341 to 5344 (the flight tools on 5350 to 5353) and write every process ID they start to `captures/pids.log`. The flight tools wait while another Edge with a debugging port is running.

## Merge bar

CI runs on GitHub, on pushes to `main` and on pull requests. Its runners have no GPU, so CI covers the typecheck, the unit tests of the pure logic (the support rules, the city generator) and the build. The GPU proof is the film and the timings from `tools/`, attached to the pull request. The jobs, in `.github/workflows/ci.yml`, are `typecheck`, `unit-tests` and `build`; all three must pass.

## Agent skills

### Issue tracker

Issues and specs live as GitHub issues on this repo, through the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

The five default labels: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `CONTEXT.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.
