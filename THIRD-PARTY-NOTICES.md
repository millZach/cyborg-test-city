# Third-party notices

The district, its buildings, the rules that bring them down, the look and every shader in `src/` are original to this project. It stands on the following.

| What | Where | Licence |
| --- | --- | --- |
| three.js 0.187.0 | npm (`node_modules/three`) | MIT, (c) 2010-2026 three.js authors |
| three-avbd 0.3.0 | npm (`node_modules/three-avbd`) | MIT, (c) 2026 Steven Bobyn. Its own third parties (avbd-demo2d/3d ports, MIT (c) Chris Giles; box2d-lite, MIT (c) Erin Catto) are listed in its `THIRD_PARTY_NOTICES.md`. |
| Vite 8.4.0, Vitest 5.1.2, TypeScript 5.9.3 | npm, development only | MIT (Vite, Vitest), Apache-2.0 (TypeScript) |
| The meshoptimizer decoder, as three.js ships it (`examples/jsm/libs/meshopt_decoder.module.js`) | npm (`node_modules/three`), bundled into `fly.html` to read the character file | MIT, (c) 2016-2026 Arseny Kapoulkine |
| The ten animation clips in `public/character/pilot.glb` (`Flying`, `Floating`, `Hard Landing`, `Falling To Landing`, `Idle`, `Walking`, `Running`, `Sprint`, `Jump`, `Falling`) | Mixamo, fitted to our model | Adobe's Mixamo terms. The file is kept out of this repository and ships only inside the built game. |

## Textures (the buildings)

Scanned PBR textures from Poly Haven, downloaded at 1K through its public API (diffuse and OpenGL normal maps) into `public/assets/building-kit/textures/`. Poly Haven publishes every asset under CC0 (public domain, https://polyhaven.com/license); no attribution is required, and it is given here anyway.

| Texture | Used for | Source | Licence |
| --- | --- | --- | --- |
| Concrete Wall 009 (`concrete_wall_009`), by Charlotte Baglioni | pale precast concrete panels, slabs, cores | https://polyhaven.com/a/concrete_wall_009 | CC0 |
| Gravel Embedded Concrete (`gravel_embedded_concrete`), by Charlotte Baglioni | broken concrete faces with aggregate | https://polyhaven.com/a/gravel_embedded_concrete | CC0 |
| Green Metal Rust (`green_metal_rust`), by Rob Tuytel | painted structural steel (its hue is dropped in the shader) | https://polyhaven.com/a/green_metal_rust | CC0 |
| Beige Wall 001 (`beige_wall_001`), by Dimitrios Savva and Rico Cilliers | drywall partitions | https://polyhaven.com/a/beige_wall_001 | CC0 |

## Methods taken from references (no code copied)

| Method | From | Licence | How it is used here |
| --- | --- | --- | --- |
| Draw every body as an instance straight from the solver's body buffer, a storage attribute three.js creates and the solver owns | Voxel City, `src/render.ts` `attachVoxels` (github.com/sbobyn/three-voxel-destruction) | MIT, (c) 2026 Steven Bobyn | `src/render/pieces.ts` `PieceMeshes`: the same few lines of setup, rewritten; the materials are ours |
| Bodies fixed until released; rubble frozen where it rests; a falling section carried as one body with its pieces drawn on it; bodies parked out of play | Voxel City, `src/physics.ts` | MIT | `src/world/bodies.ts`: same design, written for boxes and hulls of any size. The falling section itself is our own rigid-body model on the CPU (`src/world/collapse.ts`), not a solver body |
| Decide what still stands from a graph of touching parts, and fail a storey whose carriers are asked for more than a margin over their design load | Voxel City, `src/structure.ts` (`unsupported`, `overloaded`) | MIT | `src/world/structure.ts`: a different rule (supports under a rigid load, with the overturning moment; facade carries nothing), same idea |
| A blast breaks out what is inside its radius, throws it, and breaks glass out to a wider radius; then whatever no longer stands falls | Voxel City, `src/destruction.ts` | MIT | `src/world/district.ts` `blast`: written for architectural pieces |
| One pair per two pieces whose faces touch, found from the boxes | Small Magic, `src/physics/builder.ts` (Patch's destruction block) | MIT | `src/world/welds.ts`: the pairs are graph edges only; no joints go to the solver |
| Shading a dust cloud against a coarse grid of its own density | Voxel City, `src/particles.ts` | MIT | `src/render/effects.ts` `Dust`: a small CPU version, not its code |
| Launching Edge headless with flags that give the real GPU, and driving the page over the DevTools protocol | Small Magic's `tools/` | MIT | `tools/browser.mjs` |
| Crush-down then crush-up, and the momentum a falling block loses to each storey it takes with it | Bazant and Verdure, "Mechanics of Progressive Collapse" (J. Eng. Mech. 2007): a published model, not code | | `src/world/collapse.ts`: the order and the momentum rule; the numbers are tuned for the look |

No art, model, sound, name or level from any reference is used, and no texture but the CC0 scans listed above. The character model in `public/character/pilot.glb` is ours (generated for this project, and not stored in this repository); its animation clips are the Mixamo ones listed above. The stencilled building numbers are drawn to a canvas with a system font.
