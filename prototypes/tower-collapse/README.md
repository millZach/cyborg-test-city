PROTOTYPE - throwaway

# Tower collapse: Test Article 07

## The question

Can a 20-storey tower made of architectural pieces collapse in a browser tab on this laptop, and does it look like
a building coming down or like toy blocks?

1. Does it run? Frame time and physics cost during the collapse.
2. Does it read as a building falling? Judged with dust on and with dust off.
3. How many pieces, and how small, before it stops looking like blocks, and what does that cost?

The answers, with the timings, are in `D:\.zstack\cyborg-brainstorm\tower-spike.result.md`.

## Run it

```
npm install
npm run dev
```

Then open http://127.0.0.1:5330/ in Edge or Chrome (it needs WebGPU). The first frames come about 4.5 s after the page
opens, while the GPU pipelines are built.

## Controls

| Key or button | What it does |
| --- | --- |
| `1` | Cut every ground-floor column: the straight-down collapse |
| `2` | Cut the ground-floor columns along the east side (the two eastern lines, 9 of the 18): lean, hold, topple |
| `R` | Reset: the tower stands again at once |
| `D` | Dust on or off |
| `C` | Camera: the fixed long-lens range camera, or a free orbit (drag to turn, wheel to zoom, right-drag to pan) |
| `H` | Hide the readout and buttons |

## URL parameters

`?trigger=1&dust=1&auto=1` runs it with no input. All of them:

| Parameter | Values | Meaning |
| --- | --- | --- |
| `trigger` | `1`, `2` | Which cut `auto` fires |
| `auto` | `1` | Fire the trigger by itself, 1.5 s after the page starts |
| `dust` | `1` (default), `0` | Dust on or off |
| `cam` | `range` (default), `orbit` | Which camera |
| `detail` | `0`, `1` (default), `2` | Piece size: about 1,600, 3,400 or 8,400 pieces |
| `hud` | `0` | No readout |
| `eye`, `look` | `x,y,z` each | Put the free camera at `eye` looking at `look` (metres, z up; the tower's base is at the origin) |
| `margin`, `tie`, `facade`, `wave`, `iterations`, `beat` | numbers | Tuning (see `src/sim.js` `TUNING`, `src/main.js` `BEAT`) |
| `film=1`, `timing=1`, `seconds` | | Used by the tools below |

## Film and measure

```
npm run film     four clips (each trigger, dust on and off) and a contact sheet each, into captures/
npm run time     the same four runs free-running with nothing captured, into captures/timings.json
```

Also:

```
node tools/time.mjs --windowed                          the same timing in a real window (on screen for under a minute)
node tools/time.mjs --uncapped --runs "1:1"             with the display's frame limit off: what a frame really costs
node tools/time.mjs --set detail2 --detail 2            another piece count, kept in timings.json under that name
node tools/film.mjs --only "1:0" --detail 2 --suffix -detail2
node tools/stills.mjs                                   close stills from the free camera, into captures/stills/
node tools/devcheck.mjs                                 against a running `npm run dev`: both triggers by key press, reset after each
node tools/loads.mjs                                    why the tower is not held up by live welds (see src/sim.js)
```

Every tool starts its own server (ports 5331 to 5334) and its own Edge (headless unless `--windowed`), with extensions and
sync off, logs every process ID to `captures/pids.log`, and stops what it started. Run one at a time: one GPU job on this
laptop.

## What is in here

| Path | What |
| --- | --- |
| `src/tower.js` | The tower as pieces: columns, slab panels, core walls, spandrels, panes; the welds between touching faces; cars and lamp posts |
| `src/sim.js` | The solver wrapper and the rules that bring the tower down (read its header) |
| `src/scene.js` | Sky, ground, light, and the pieces and glass drawn straight from the solver's buffer |
| `src/effects.js` | Dust, glass shards, chips of concrete |
| `src/main.js` | Triggers, cameras, readout, URL parameters |
| `tools/` | `film.mjs`, `time.mjs`, `stills.mjs`, `devcheck.mjs`, and `probe.mjs` and `loads.mjs` used while building it |
| `THIRD-PARTY-NOTICES.md` | What it stands on, and which methods came from which reference |

No tests, no saved state, no abstractions meant to last.

## Review link (2026-11-27)

- Laptop: http://localhost:8076/ (review page with the four clips, two stills and a playable static build under `live/`).
- Phone: opened over a private link during the test.
- Serves the `review/` folder (not in git). Rebuild the playable copy with `node node_modules/vite/bin/vite.js build . --base ./ --outDir review/live --emptyOutDir`.
- Bring it back: `preview.ps1 up tower-collapse "<this folder>\review" -Phone` from the checkpoint skill's scripts. Stop it: `preview.ps1 down tower-collapse`.
- `node tools/leadcheck.mjs [--url ...]` drives the page in a real window: keys 2, R, D, 1, C, frame timing and stills.
