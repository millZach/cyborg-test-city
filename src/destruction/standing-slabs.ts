import type { DebrisObstacleBox } from '../physics/types.ts';
import type { HeroBuildingSim } from './hero-building.ts';

const PANEL_SEAM = 0.05;
const MAX_DEBRIS_LEDGE_BOXES = 64;

function buildSlabLedges(sim: HeroBuildingSim): DebrisObstacleBox[] {
  const slabs: DebrisObstacleBox[] = [];
  for (const piece of sim.data.pieces) {
    if (piece.kind !== 'slab' || sim.standing[piece.bodyId] !== 1) continue;
    const [x, y, z] = piece.pos;
    const [hx, hy, hz] = piece.halfExtents;
    slabs.push({ minX: x - hx, maxX: x + hx, minY: y - hy, maxY: y + hy, minZ: z - hz, maxZ: z + hz });
  }
  // Join panels that share a full edge with only the normal construction seam between them.
  slabs.sort((a, b) => b.maxZ - a.maxZ || a.minY - b.minY || a.minX - b.minX);
  const rows: DebrisObstacleBox[] = [];
  for (const slab of slabs) {
    const last = rows.at(-1);
    if (last && last.minY === slab.minY && last.maxY === slab.maxY &&
      last.minZ === slab.minZ && last.maxZ === slab.maxZ && Math.abs(last.maxX - slab.minX) <= PANEL_SEAM) {
      last.maxX = slab.maxX;
    } else {
      rows.push(slab);
    }
  }

  rows.sort((a, b) => b.maxZ - a.maxZ || a.minX - b.minX || a.maxX - b.maxX || a.minY - b.minY);
  const ledges: DebrisObstacleBox[] = [];
  for (const row of rows) {
    const last = ledges.at(-1);
    if (last && last.minX === row.minX && last.maxX === row.maxX &&
      last.minZ === row.minZ && last.maxZ === row.maxZ && Math.abs(last.maxY - row.minY) <= PANEL_SEAM) {
      last.maxY = row.maxY;
    } else {
      ledges.push(row);
    }
  }
  return ledges;
}

/** Bounded secondary collision ledges, highest surviving slabs first in each building. */
export function buildStandingSlabLedges(buildings: readonly HeroBuildingSim[]): DebrisObstacleBox[] {
  const byBuilding = buildings.map(buildSlabLedges).filter((ledges) => ledges.length > 0);
  const ledges: DebrisObstacleBox[] = [];
  for (let layer = 0; ledges.length < MAX_DEBRIS_LEDGE_BOXES; layer++) {
    const before = ledges.length;
    for (const building of byBuilding) {
      if (layer < building.length) ledges.push(building[layer]);
      if (ledges.length === MAX_DEBRIS_LEDGE_BOXES) break;
    }
    if (ledges.length === before) break;
  }
  return ledges;
}
