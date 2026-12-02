// The body budget of the seed-7 city, step by step through the Downtown trims (shapes-build.md):
// standing bodies, headroom under DISTRICT_V2_MAX_BODIES, floor plates and the shapes kept, for
// today's boxes, the untrimmed prototype B, each massing trim in turn, then the piece trims; then
// the steps shapes-polish took to win height back, in their order of value.
// No browser, no GPU.   node tools/body-budget.ts [--stable]
//
// Standing bodies are not the budget on their own. The rule (shapes-polish.result.md) is measured on
// the GPU: `node tools/worst-case.mjs heavy` (several buildings demolished in turn, then the worst
// case) must hold 60 fps at the median and p95, and its peak bodies must stay under the cap less
// the ground-break headroom, so fragments never stop. What a step adds to the rubble of a session
// counts as much as what it adds standing: wider cake tops added fewer standing bodies than the
// outer L and U blocks, but failed the session, because the session brings the cakes down.
import { DISTRICT_V2_MAX_BODIES, DISTRICT_V2_MAX_BONDS, DISTRICT_V2_OPTIONS, generateDistrictV2, type DistrictV2Options } from '../src/destruction/district-v2.ts';
import { MASSED_PIECES_DEFAULT } from '../src/destruction/massed-building.ts';
import { MASSING_UNTRIMMED, type MassingTrims } from '../src/destruction/massing.ts';

const stable = process.argv.includes('--stable');
const PR10: Partial<MassingTrims> = { outerMaxStoreys: 7, uMaxBays: 5, lMaxBays: 4, podiumMaxBays: 5, podiumMaxStoreys: 2, outerLuMax: 4 };
const PR10_PIECES = { interiorGirders: false, partitionEvery: 8 };

const steps: Array<{ label: string; trims?: Partial<MassingTrims>; pieces?: Partial<typeof MASSED_PIECES_DEFAULT>; box?: boolean }> = [
  { label: "today's boxes", box: true },
  { label: 'B untrimmed (the prototype)' },
  { label: 'outer ring at most 9 storeys', trims: { outerMaxStoreys: 9 } },
  { label: '+ U-plans at most 5 x 5 bays (smaller courtyards)', trims: { outerMaxStoreys: 9, uMaxBays: 5 } },
  { label: '+ L arms at most 4 bays', trims: { outerMaxStoreys: 9, uMaxBays: 5, lMaxBays: 4 } },
  { label: '+ podiums at most 5 x 5 bays, 2 storeys', trims: { outerMaxStoreys: 9, uMaxBays: 5, lMaxBays: 4, podiumMaxBays: 5, podiumMaxStoreys: 2 } },
  { label: '+ outer ring at most 7 storeys', trims: { outerMaxStoreys: 7, uMaxBays: 5, lMaxBays: 4, podiumMaxBays: 5, podiumMaxStoreys: 2 } },
  { label: '+ 4 of the 9 outer full blocks L or U, 5 boxes', trims: { outerMaxStoreys: 7, uMaxBays: 5, lMaxBays: 4, podiumMaxBays: 5, podiumMaxStoreys: 2, outerLuMax: 4 } },
  { label: '(massing alone, every outer full block a box)', trims: { outerMaxStoreys: 7, uMaxBays: 5, lMaxBays: 4, podiumMaxBays: 5, podiumMaxStoreys: 2, outerLuMax: 0 } },
  { label: 'pieces: flat-plate interior (no interior beams)', trims: { outerMaxStoreys: 7, uMaxBays: 5, lMaxBays: 4, podiumMaxBays: 5, podiumMaxStoreys: 2, outerLuMax: 4 }, pieces: { interiorGirders: false } },
  { label: '+ a partition in 1 bay of 8 (was 3)', trims: { outerMaxStoreys: 7, uMaxBays: 5, lMaxBays: 4, podiumMaxBays: 5, podiumMaxStoreys: 2, outerLuMax: 4 }, pieces: { interiorGirders: false, partitionEvery: 8 } },
  { label: 'PR #10 shipped', trims: PR10, pieces: PR10_PIECES },
  { label: 'polish: L- and U-plans at most 9 storeys', trims: { ...PR10, outerMaxStoreys: 9 }, pieces: PR10_PIECES },
  { label: '+ cake tops 3 bays wide (failed the session)', trims: { ...PR10, outerMaxStoreys: 9, cakeTopBays: 3 }, pieces: PR10_PIECES },
  { label: '+ all 9 outer full blocks L or U, podiums 2 or 3 storeys', trims: { ...PR10, outerMaxStoreys: 9, outerLuMax: Infinity, podiumMaxStoreys: 3 }, pieces: PR10_PIECES },
  { label: '+ cake tops 3 bays wide (failed the session)', trims: { ...PR10, outerMaxStoreys: 9, outerLuMax: Infinity, podiumMaxStoreys: 3, cakeTopBays: 3 }, pieces: PR10_PIECES },
  { label: '+ interior beams (failed the session)', trims: { ...PR10, outerMaxStoreys: 9, outerLuMax: Infinity, podiumMaxStoreys: 3, cakeTopBays: 3 }, pieces: { ...PR10_PIECES, interiorGirders: true } },
  { label: 'shipped (DISTRICT_V2_OPTIONS)' },
];

const today = generateDistrictV2(7, { ...DISTRICT_V2_OPTIONS, massing: 'box' }).bodies.length;
const rows: string[] = [];
for (const st of steps) {
  const last = st.label.startsWith('shipped');
  const opts: DistrictV2Options = last
    ? DISTRICT_V2_OPTIONS
    : { massing: st.box ? 'box' : 'downtown', trims: { ...MASSING_UNTRIMMED, ...(st.trims ?? {}) }, pieces: { ...MASSED_PIECES_DEFAULT, ...(st.pieces ?? {}) } };
  const d = generateDistrictV2(7, opts);
  let plates = 0, podium = 0, setback = 0, lu = 0, plant = 0, unstable = 0;
  for (const b of d.buildings) {
    const h = b.spec.heights ?? new Array(b.spec.bays[0] * b.spec.bays[1]).fill(b.spec.storeys);
    plates += h.reduce((a, c) => a + c, 0);
    const levels = new Set(h.filter((v) => v > 0)).size;
    if (h.includes(0)) lu++;
    else if (levels >= 2 && b.id < d.coreBuildingCount) podium++;
    if (levels >= 3 && !h.includes(0)) setback++;
    if (b.spec.plant?.length) plant++;
    if (stable && !b.sim.standingStable) unstable++;
  }
  const standing = d.bodies.length;
  rows.push(
    `| ${st.label} | ${standing.toLocaleString('en-US')} | ${d.bonds.length.toLocaleString('en-US')} | ${(DISTRICT_V2_MAX_BODIES - standing).toLocaleString('en-US')} | ${standing <= today ? 'yes' : 'no'} | ${plates.toLocaleString('en-US')} | ${podium} / ${setback} / ${lu} / ${plant} |${stable ? ` ${unstable} |` : ''}`,
  );
}
console.log(`| Step | Standing bodies | Bonds (cap ${DISTRICT_V2_MAX_BONDS.toLocaleString('en-US')}) | Headroom (cap ${DISTRICT_V2_MAX_BODIES.toLocaleString('en-US')}) | Keeps today's headroom | Bay-storeys | Podium / setback / L-U / plant |${stable ? ' Unstable |' : ''}`);
console.log(`| --- | --- | --- | --- | --- | --- | --- |${stable ? ' --- |' : ''}`);
for (const r of rows) console.log(r);
