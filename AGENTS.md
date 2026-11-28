# Cyborg Test City

A browser game. You fly a cyborg through a purpose-built test city and break it, and the buildings fail the way buildings fail. It runs on GPU physics and is played from a link. "Cyborg Test City" is a working title; the game's name is undecided.

## What is expensive to get wrong

- **The play link.** The game loads and runs in a browser tab on a mid-range laptop and a recent phone, including inside the X app's built-in browser, because that is where a shared clip sends people. The physics needs WebGPU and has no fallback. Judge every dependency and feature by whether the link still opens fast and holds 60 fps.
- **The collapse.** A building stands for a beat after it is hit, then goes: glass first, floors landing on floors, dust. This is the product. A collapse that is cheaper to compute and less believable is a regression.
- **Honest numbers.** Any figure quoted in the game, the README or a post (piece counts, frame rates, "runs on phones") comes from a measured run of the current build.
- **Original work.** The character, name, city and art are ours. Study existing games; build our own. Reused MIT library code keeps its notice in `THIRD-PARTY-NOTICES.md`.
- **Population 0.** The city is a test range. It has no people, bodies or figures, no real places or brands, and nothing taller than 20 storeys. The tone is a test, never an attack.

## Decisions so far

- Browser, played from a link: three.js on WebGPU with the `three-avbd` GPU rigid-body solver. The city is generated in code.
- Setting: a mid-rise test city in the desert, 6 to 20 storeys, every structure a numbered test article.
- Camera: third person, the cyborg always in frame.
- Lead with the body: flight, a ram through a building, a dive slam, a supersonic boost that blows out windows. Ranged powers come after.
- First playable: keyboard and mouse. Touch comes next.

## Read first

- `CONTEXT.md` for the game's vocabulary, once it exists.
- The tower prototype, on the tag `prototype/tower-collapse`, before touching how buildings stand, fail or are drawn. It proved a 20-storey, 3,419-piece collapse at 60 fps on a laptop and a phone, and its `README.md` and code record what worked: fixed pieces that cost nothing while standing, a support rule on the CPU, a falling section carried as one body, welds that take over once it comes apart. `git worktree add ../tower-proto prototype/tower-collapse` checks it out. On Zach's laptop a copy also sits in `prototypes/`, which git ignores.
- On Zach's laptop, `D:\.zstack\cyborg-brainstorm\`, before a design-level change: `concepts.result.md` (the powers and how they combine, the taste rules), `tech-scout.result.md` (budgets, the realism ladder), `tower-spike.result.md` (what looks wrong in a collapse and the fixes, in order), `viral-teardown.result.md` (how the game will be shown).

## Prove a change

- Prove it in a real browser on the real GPU. `tools/` holds the scripts that launch Edge with the flags that give the NVIDIA adapter, play with real key presses, film a run and time its frames. Film and timing are separate runs, because capturing slows the page.
- Launch Edge for tests with `--disable-extensions`. On the laptop an installed extension otherwise opens its own tab about 9 seconds in and freezes the test page's frames, which looks exactly like a GPU hang.
- One GPU job at a time on a machine: one browser, one film or timing run.
- Full test suites run on GitHub. On the laptop, run only the tests for the code you changed.

## Merge bar

CI runs on GitHub, on pushes to `main` and on pull requests. Its runners have no GPU, so CI covers the typecheck, the unit tests of the pure logic (the support rules, the city generator) and the build. The GPU proof is the film and the timings from `tools/`, attached to the pull request. Name the CI jobs here when the workflow lands.

## Agent skills

### Issue tracker

Issues and specs live as GitHub issues on this repo, through the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

The five default labels: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `CONTEXT.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.
