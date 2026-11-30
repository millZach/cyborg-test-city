// Write the authored fragment layouts (src/destruction/fragment-layout.ts) as JSON for the forge
// Blender script (building-kit/build_fragments.py): per kit node, its nominal box, its cuts and each
// fragment's path of (cut, side), with the planar cell's centre of mass and half extents.
//   node tools/fragment-layout-json.mjs > fragment-layout.json      (--shares prints a summary)
import { FRAGMENT_LAYOUTS, FRAGMENT_NODES, cutList, layoutLeaves } from '../src/destruction/fragment-layout.ts';
import { buildKitHullLibrary } from '../src/destruction/kit-fragments.ts';

const lib = buildKitHullLibrary();
const out = {};
for (const node of FRAGMENT_NODES) {
  const layout = FRAGMENT_LAYOUTS[node];
  const shapes = lib.sets[node][0];
  out[node] = {
    nominal: layout.nominal,
    cuts: cutList(layout),
    fragments: layoutLeaves(layout).map((leaf, i) => ({ path: leaf.path, com: shapes[i].com, half: shapes[i].half, share: shapes[i].share })),
  };
}
if (process.argv.includes('--shares')) {
  for (const [node, v] of Object.entries(out)) {
    console.log(node);
    for (const f of v.fragments) console.log(`  ${(f.share * 100).toFixed(1).padStart(5)}%  com ${f.com.map((x) => x.toFixed(2)).join(' ')}  half ${f.half.map((x) => x.toFixed(2)).join(' ')}`);
  }
} else {
  process.stdout.write(JSON.stringify(out, null, 1) + '\n');
}
