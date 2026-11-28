# Third-party notices

The tower, the scene, the look and the rules in `src/` are original to this prototype. It stands on the following.

| What | Where | Licence |
| --- | --- | --- |
| three.js 0.187.0 | npm (`node_modules/three`) | MIT, (c) 2010-2026 three.js authors |
| three-avbd 0.3.0 | npm (`node_modules/three-avbd`) | MIT, (c) 2026 Steven Bobyn. Its own third parties (avbd-demo2d/3d ports, MIT (c) Chris Giles; box2d-lite, MIT (c) Erin Catto) are listed in its `THIRD_PARTY_NOTICES.md`. |
| Vite 8.4.0 | npm, development only | MIT |

## Methods taken from the two references (no code copied except as said)

| Method | From | Licence | How it is used here |
| --- | --- | --- | --- |
| Draw every body as an instance straight from the solver's body buffer, a storage attribute three.js creates and the solver owns | Voxel City, `src/render.ts` `attachVoxels` (github.com/sbobyn/three-voxel-destruction) | MIT, (c) 2026 Steven Bobyn | `src/scene.js` `makeBodies`, `attachPieces`: the same few lines of setup, rewritten; the materials are this prototype's own |
| Bodies fixed until released; rubble frozen where it rests; a falling section carried as one body with its pieces drawn on it (links) | Voxel City, `src/physics.ts` (`loosen`, `freeze`, `proxy`, parked bodies) | MIT | `src/sim.js` `loosen`, the freeze in `read`, `makeBlock`, `parked`: same design, written for boxes of any size |
| A storey fails when what carries it is asked for more than a margin over its design load | Voxel City, `src/structure.ts` `overloaded` | MIT | `src/sim.js` `supportWave`: a different rule (a rigid block on discrete supports, with the overturning moment), same idea |
| One weld per pair of touching faces; a weld's strength set from what it was built to carry; a note that a slow body must be nudged to start falling | Small Magic, `src/physics/builder.ts`, `structure.ts` (Patch's destruction block) | MIT | `src/tower.js` `findWelds`, `src/sim.js` `designStrengths`, the `-0.12` m/s on release: written afresh; strengths come from the design, not from settling |
| Shading a dust cloud against a coarse grid of its own density | Voxel City, `src/particles.ts` | MIT | `src/effects.js` `Dust`: a small CPU version, not its code |
| Launching Edge headless with flags that give the real GPU, and driving the page over the DevTools protocol | `cdp-probe.mjs` (the tech scout's), and Small Magic's `tools/shots.mjs`, `gaps.mjs` | MIT (Small Magic) | `tools/browser.mjs` |

No art, model, texture, sound, name or level from either reference is used. The stencilled "07" is drawn to a canvas
with a system font.
