// Small hand-built structures for the rule tests.

import { addPiece } from '../src/world/building.ts';
import { type Building, type Carrier, CLEAR, H, Kind, Material, type Piece, type Vec3 } from '../src/world/types.ts';
import { findWelds } from '../src/world/welds.ts';

/**
 * A tower of tables: each storey is four columns at (+-3, +-3) carrying one slab 7 m square,
 * with one facade panel hung on the slab's +x edge. Returns the pieces, the building record
 * and the welds, and the ids by storey.
 */
export function tableTower(storeys: number) {
  const pieces: Piece[] = [];
  const carriers: Carrier[][] = [];
  const columns: number[][] = [];
  const slabs: number[] = [];
  const panels: number[] = [];
  for (let s = 0; s < storeys; s++) {
    const z0 = s * H;
    carriers.push([]);
    columns.push([]);
    for (const [x, y] of [[-3, -3], [3, -3], [-3, 3], [3, 3]]) {
      const lo: Vec3 = [x - 0.35, y - 0.35, z0];
      const hi: Vec3 = [x + 0.35, y + 0.35, z0 + CLEAR];
      const p = addPiece(pieces, Kind.Column, Material.Concrete, 0, s, lo, hi, 0.5, { carrier: carriers[s].length });
      carriers[s].push({ area: 0.49, x, y, pieces: [p.id] });
      columns[s].push(p.id);
    }
    slabs.push(addPiece(pieces, Kind.Slab, Material.Concrete, 0, s, [-3.5, -3.5, z0 + CLEAR], [3.5, 3.5, z0 + H], 0.5).id);
    panels.push(addPiece(pieces, Kind.Panel, Material.Concrete, 0, s, [3.52, -3.5, z0 + 2], [3.72, 3.5, z0 + H], 0.5).id);
  }
  const storeyMass = new Array<number>(storeys).fill(0);
  let mass = 0;
  for (const p of pieces) {
    storeyMass[p.storey] += p.mass;
    mass += p.mass;
  }
  const building: Building = {
    id: 0, number: '01', x: 0, y: 0, storeys, bays: [1, 1], core: [0, 0], facade: 0, tone: 0, first: 0, end: pieces.length, paneFirst: 0, paneEnd: 0,
    lo: [-3.5, -3.5, 0], hi: [3.72, 3.5, storeys * H], carriers, mass, storeyMass, value: 0, stencil: { axis: 0, a0: 0, a1: 1, z0: 0, z1: 1 },
  };
  return { pieces, building, welds: findWelds(pieces), columns, slabs, panels };
}
