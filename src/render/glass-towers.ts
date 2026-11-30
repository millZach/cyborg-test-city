// Which buildings the city draws as glass towers. The city reads as pale precast with a few glass
// towers: a handful of the steel-frame (curtain-wall) buildings keep their glass look, chosen by
// height and spread across the city. A drawing choice only: archetypes, structure and physics are
// the same for every building.

export interface GlassTowerCandidate {
  id: number;
  archetype: string;
  storeys: number;
  center: readonly [number, number];
}

/** How many glass towers, and how far apart (m, centre to centre) they must stand. */
export const GLASS_TOWER_RULE = { min: 5, max: 7, share: 0.4, spacing: 85 } as const;

/** A stable 0..1 hash of (seed, id), to break ties between buildings of equal height. */
function tieBreak(seed: number, id: number): number {
  let h = Math.imul(seed ^ 0x9e3779b9, 0x85ebca6b) ^ Math.imul(id + 1, 0xc2b2ae35);
  h ^= h >>> 16;
  h = Math.imul(h, 0x7feb352d);
  h ^= h >>> 15;
  return (h >>> 0) / 4294967296;
}

/**
 * The ids of the glass towers among `buildings`: steel-frame buildings taken tallest first (ties
 * broken by a hash of the seed), skipping any within `spacing` of one already taken, until there
 * are `share` of the steel-frame buildings, at least `min` and at most `max`. If the spacing leaves
 * too few, the tallest skipped ones fill up to `min`. The same seed always gives the same towers.
 */
export function pickGlassTowers(buildings: readonly GlassTowerCandidate[], seed: number, rule = GLASS_TOWER_RULE): Set<number> {
  const steel = buildings.filter((b) => b.archetype === 'steel-frame');
  const want = Math.min(steel.length, Math.max(rule.min, Math.min(rule.max, Math.round(steel.length * rule.share))));
  const order = [...steel].sort((a, b) => b.storeys - a.storeys || tieBreak(seed, a.id) - tieBreak(seed, b.id));
  const chosen: GlassTowerCandidate[] = [];
  const skipped: GlassTowerCandidate[] = [];
  for (const b of order) {
    if (chosen.length >= want) break;
    const near = chosen.some((c) => Math.hypot(c.center[0] - b.center[0], c.center[1] - b.center[1]) < rule.spacing);
    (near ? skipped : chosen).push(b);
  }
  for (const b of skipped) {
    if (chosen.length >= want) break;
    chosen.push(b);
  }
  return new Set(chosen.map((b) => b.id));
}
