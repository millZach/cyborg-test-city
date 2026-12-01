// The building look's pure logic: which kit node a piece wears, how it is turned to face out of its
// building, how a kit vertex lands on the piece's box, the window piers, the distance fallback,
// which buildings stay glass towers, and the code-made stand-ins' budgets. No GPU.
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { FRAGMENT_LAYOUTS, FRAGMENT_NODES, layoutLeaves } from '../src/destruction/fragment-layout.ts';
import { DISTRICT_V2_OPTIONS, generateDistrictV2 } from '../src/destruction/district-v2.ts';
import {
  classifyKitPiece,
  cornerQuarter,
  detailDrawn,
  drawnBy,
  reentrantQuarter,
  risesOutOfRoof,
  ROOF_UPSTAND_OFFSET,
  KIT_DISTANCE,
  KIT_NODE_NAMES,
  KIT_NODES,
  kitToPiece,
  listKitInstances,
  punchedPierHeight,
  punchedPierSpans,
  turnQuarter,
  WINDOW_PIER,
  type KitBuildingInfo,
  type KitMeshName,
  type Vec3,
} from '../src/render/building-kit.ts';
import { buildStubKit, stubTriangles } from '../src/render/building-kit-stub.ts';
import { GLASS_TOWER_RULE, pickGlassTowers } from '../src/render/glass-towers.ts';

const precast: KitBuildingInfo = { center: [100, 200], storeys: 10, glassTower: false, punched: false };
const tower: KitBuildingInfo = { ...precast, glassTower: true };

describe('classifyKitPiece', () => {
  it('turns a facade panel so its outward face points away from the building centre', () => {
    const along = (pos: Vec3, h: Vec3) => classifyKitPiece({ kind: 'facade', storey: 3, halfExtents: h, pos }, precast);
    // South face, long along X: authored outward -Y, no turn.
    expect(along([100, 180, 5], [2.75, 0.09, 0.47])).toMatchObject({ node: 'facade_sill', quarter: 0 });
    // North face: a half turn.
    expect(along([100, 220, 5], [2.75, 0.09, 0.47])).toMatchObject({ node: 'facade_sill', quarter: 2 });
    // East face, long along Y: outward +X.
    expect(along([120, 200, 5], [0.09, 2.75, 0.3])).toMatchObject({ node: 'facade_head', quarter: 1 });
    // West face: outward -X.
    expect(along([80, 200, 5], [0.09, 2.75, 0.3])).toMatchObject({ node: 'facade_head', quarter: 3 });
  });

  it('puts the ground-storey sill on storey 0 only, and tells pilasters by their size', () => {
    const f = (storey: number, h: Vec3) => classifyKitPiece({ kind: 'facade', storey, halfExtents: h, pos: [100, 180, 1] }, precast).node;
    expect(f(0, [2.75, 0.09, 0.47])).toBe('facade_sill_ground');
    expect(f(1, [2.75, 0.09, 0.47])).toBe('facade_sill');
    expect(f(0, [0.16, 0.16, 1.78])).toBe('facade_pilaster');
  });

  it('gives a glass tower the curtain-wall head bands and corner mullions, turned like the precast ones', () => {
    const f = (b: KitBuildingInfo, h: Vec3, pos: Vec3) => classifyKitPiece({ kind: 'facade', storey: 4, halfExtents: h, pos }, b);
    expect(f(tower, [2.75, 0.07, 0.3], [100, 220, 5])).toMatchObject({ node: 'cw_head', quarter: 2 });
    expect(f(tower, [0.07, 2.75, 0.3], [120, 200, 5])).toMatchObject({ node: 'cw_head', quarter: 1 });
    expect(f(tower, [0.16, 0.16, 1.78], [109, 191, 5]).node).toBe('cw_pilaster');
    expect(f(precast, [2.75, 0.07, 0.3], [100, 220, 5]).node).toBe('facade_head');
  });

  it('dresses slabs with a ceiling, and desks only below the roof on slabs wide enough', () => {
    const s = (storey: number, h: Vec3) => classifyKitPiece({ kind: 'slab', storey, halfExtents: h, pos: [100, 200, 3] }, precast);
    expect(s(2, [3, 1.5, 0.12])).toMatchObject({ node: 'slab', ceiling: true, desks: true });
    expect(s(9, [3, 1.5, 0.12])).toMatchObject({ node: 'slab', ceiling: true, desks: false });
    expect(s(2, [3, 0.6, 0.12])).toMatchObject({ desks: false });
  });

  it('widens standing facade panels to a 90 mm reveal and stretches the short parapet runs to the corner', () => {
    const f = (h: Vec3, b = precast) => classifyKitPiece({ kind: 'facade', storey: 2, halfExtents: h, pos: [100, 180, 5] }, b).extend;
    // A 5.5 m panel in a 6 m bay: each end grows 0.205 m, leaving 2 x 0.045 m at the grid line.
    expect(f([2.75, 0.09, 0.47])).toBeCloseTo(0.205);
    expect(f([2.75, 0.07, 0.3], tower)).toBeCloseTo(0.205);
    expect(f([0.16, 0.16, 1.78])).toBe(0);
    const p = (h: Vec3) => classifyKitPiece({ kind: 'roof-unit', storey: 9, halfExtents: h, pos: [100, 190, 40] }, precast).extend;
    expect(p([0.12, 8.88, 0.46])).toBeCloseTo(0.36);
    expect(p([9, 0.12, 0.46])).toBe(0);
  });

  it('puts window piers on the sills of punched-window buildings only', () => {
    const sill = { kind: 'facade' as const, storey: 3, halfExtents: [2.75, 0.09, 0.47] as Vec3, pos: [100, 180, 5] as Vec3 };
    expect(classifyKitPiece(sill, { ...precast, punched: true }).piers).toBe(true);
    expect(classifyKitPiece({ ...sill, storey: 0 }, { ...precast, punched: true }).piers).toBe(true);
    expect(classifyKitPiece(sill, precast).piers).toBe(false);
    expect(classifyKitPiece({ ...sill, halfExtents: [2.75, 0.09, 0.3] }, { ...precast, punched: true }).piers).toBe(false);
  });

  it('closes the parapet corner on a box building: the east-west run, stretched, meets the north-south run', () => {
    const d = generateDistrictV2(7, { ...DISTRICT_V2_OPTIONS, massing: 'box' });
    const b = d.buildings[0].data;
    const parapets = b.pieces.filter((p) => p.kind === 'roof-unit' && p.halfExtents[2] > 0.4 && p.halfExtents[2] < 0.5 && Math.min(p.halfExtents[0], p.halfExtents[1]) < 0.2);
    expect(parapets.length).toBe(4);
    const ns = parapets.find((p) => p.halfExtents[0] > p.halfExtents[1] && p.pos[1] > b.center[1])!;
    const ew = parapets.find((p) => p.halfExtents[1] > p.halfExtents[0] && p.pos[0] > b.center[0])!;
    const a = classifyKitPiece(ew, { ...precast, center: b.center, storeys: b.storeys });
    expect(ew.pos[1] + ew.halfExtents[1] + a.extend).toBeCloseTo(ns.pos[1] + ns.halfExtents[1], 3);
    expect(ns.pos[0] + ns.halfExtents[0]).toBeCloseTo(ew.pos[0] - ew.halfExtents[0], 3);
  });

  it('faces every wall of the Downtown shapes out of its building: tier edges, courtyard faces, re-entrant corners', () => {
    const d = generateDistrictV2(7);
    let walls = 0;
    for (const e of d.buildings) {
      const b = e.data;
      const bays = b.bayHeights!;
      const info: KitBuildingInfo = { ...precast, center: b.center, storeys: b.storeys, bays };
      const hAt = (x: number, y: number) => {
        const bx = Math.floor((x - b.center[0]) / 6 + bays.nx / 2);
        const by = Math.floor((y - b.center[1]) / 6 + bays.ny / 2);
        return bx < 0 || by < 0 || bx >= bays.nx || by >= bays.ny ? 0 : bays.h[bx * bays.ny + by];
      };
      for (const p of b.pieces) {
        if (p.kind !== 'facade' && !(p.kind === 'roof-unit' && p.face !== undefined && p.halfExtents[2] < 0.5)) continue;
        const a = classifyKitPiece(p, info);
        if (!a.node || a.node.includes('pilaster')) continue;
        walls++;
        // the kit's outward direction for this quarter turn: 0 -Y, 1 +X, 2 +Y, 3 -X
        const out = [[0, -1], [1, 0], [0, 1], [-1, 0]][a.quarter];
        const [ox, oy] = [p.pos[0] + out[0] * 1.5, p.pos[1] + out[1] * 1.5];
        const [ix, iy] = [p.pos[0] - out[0] * 1.5, p.pos[1] - out[1] * 1.5];
        // open on the outside at this storey, standing on the inside
        const level = p.kind === 'facade' ? p.storey : p.storey + 1;
        expect(hAt(ox, oy), `wall at ${p.pos.map((v) => v.toFixed(1))}`).toBeLessThanOrEqual(level);
        expect(hAt(ix, iy), `wall at ${p.pos.map((v) => v.toFixed(1))}`).toBeGreaterThan(p.storey);
      }
    }
    expect(walls).toBeGreaterThan(5000);
  });

  it('closes every outside parapet corner of the Downtown roofs, at every level', () => {
    const d = generateDistrictV2(7);
    let corners = 0;
    for (const e of d.buildings) {
      const b = e.data;
      const runs = b.pieces.filter((p) => p.kind === 'roof-unit' && p.face !== undefined && p.halfExtents[2] < 0.5);
      const xRuns = runs.filter((p) => p.halfExtents[0] > p.halfExtents[1]);
      const yRuns = runs.filter((p) => p.halfExtents[1] > p.halfExtents[0]);
      for (const x of xRuns) {
        for (const end of [-1, 1]) {
          const ex = x.pos[0] + end * x.halfExtents[0];
          // a Y run on the same roof, flush with this end, on the same side as this run: an outside corner
          for (const y of yRuns) {
            if (Math.abs(y.pos[2] - x.pos[2]) > 0.01) continue;
            if (Math.abs(y.pos[0] + end * y.halfExtents[0] - ex) > 0.01) continue;
            const yNear = Math.abs(y.pos[1] - x.pos[1]) - y.halfExtents[1];
            if (yNear > 0.3 || Math.abs(y.pos[1] - x.pos[1]) < y.halfExtents[1] - 0.3) continue;
            corners++;
            // the x run's end covers the y run's thickness, and the y run reaches the x run: no notch, no overlap
            expect(yNear).toBeCloseTo(x.halfExtents[1], 2);
          }
        }
      }
    }
    expect(corners).toBeGreaterThan(80);
  });

  it('maps every roof unit district-v2.ts makes', () => {
    const r = (h: Vec3) => classifyKitPiece({ kind: 'roof-unit', storey: 9, halfExtents: h, pos: [100, 190, 40] }, precast).node;
    expect(r([3.1, 0.18, 1.34])).toBe('plant_wall');
    expect(r([3.2, 2.0, 0.12])).toBe('slab');
    expect(r([0.18, 0.18, 2.0])).toBe('mast');
    expect(r([1.1, 0.8, 0.84])).toBe('hvac');
    expect(r([14, 0.12, 0.46])).toBe('parapet');
  });

  it('gives every building piece of the real district a kit node, glass tower or not', () => {
    const d = generateDistrictV2(7);
    let pieces = 0;
    const missing = new Map<string, number>();
    for (const b of d.buildings) {
      for (const glassTower of [false, true]) {
        for (const p of b.data.pieces) {
          pieces++;
          if (!classifyKitPiece(p, { center: b.data.center, storeys: b.data.storeys, glassTower, punched: false }).node) {
            missing.set(p.kind, (missing.get(p.kind) ?? 0) + 1);
          }
        }
      }
    }
    expect(pieces).toBeGreaterThan(1000);
    expect([...missing.entries()]).toEqual([]);
  });
});

describe('the kit-corner parts', () => {
  // A 2 x 2 bay L: bays (0,0), (1,0), (0,1) stand 4 storeys, (1,1) is open; its re-entrant corner is
  // the grid node (1,1), at the building's centre (100, 200). massed-building.ts stands each corner
  // pilaster 0.34 m off its node toward the open diagonal.
  const L: KitBuildingInfo = { ...precast, storeys: 4, bays: { nx: 2, ny: 2, h: [4, 4, 4, 0] } };
  const pilaster = (x: number, y: number, storey = 1) => ({ kind: 'facade' as const, storey, halfExtents: [0.16, 0.16, 1.78] as Vec3, pos: [x, y, 5] as Vec3 });

  it('draws the inside pilaster at a re-entrant corner, its open quadrant turned to the missing bay', () => {
    expect(classifyKitPiece(pilaster(100.34, 200.34), L)).toMatchObject({ node: 'facade_pilaster_inner', quarter: 2 });
    // the outside corners keep the square pilaster
    expect(classifyKitPiece(pilaster(93.66, 193.66), L).node).toBe('facade_pilaster');
    expect(classifyKitPiece(pilaster(106.34, 193.66), L).node).toBe('facade_pilaster');
    // and so does a box building, which has no re-entrant corners
    expect(classifyKitPiece(pilaster(100.34, 200.34), precast).node).toBe('facade_pilaster');
    // each missing bay gets its own turn: the kit's (-1, -1) diagonal pointed at it
    const at = (h: number[], x: number, y: number) => reentrantQuarter(pilaster(x, y), { ...L, bays: { nx: 2, ny: 2, h } });
    expect(at([0, 4, 4, 4], 99.66, 199.66)).toBe(0);
    expect(at([4, 4, 0, 4], 100.34, 199.66)).toBe(1);
    expect(at([4, 0, 4, 4], 99.66, 200.34)).toBe(3);
    // above the L's roof nothing stands: no corner
    expect(reentrantQuarter(pilaster(100.34, 200.34, 4), L)).toBeNull();
  });

  it('finds an inside pilaster at every re-entrant corner of the Downtown city, and nowhere else', () => {
    const d = generateDistrictV2(7);
    let inner = 0, outer = 0;
    for (const e of d.buildings) {
      const b = e.data;
      const info: KitBuildingInfo = { ...precast, center: b.center, storeys: b.storeys, bays: b.bayHeights };
      for (const p of b.pieces) {
        if (p.kind !== 'facade' || Math.max(p.halfExtents[0], p.halfExtents[1]) >= 0.3) continue;
        const a = classifyKitPiece(p, info);
        if (a.node === 'facade_pilaster_inner') inner++;
        else if (a.node === 'facade_pilaster') outer++;
      }
    }
    expect(inner).toBeGreaterThan(50);
    expect(outer).toBeGreaterThan(inner);
  });

  it('rides the roof upstand on a tier wall\'s lowest panel where it rises out of a lower roof, nowhere else', () => {
    // A podium of 2 storeys on bay row y = 0, a 6-storey tier on row y = 1 (bays h[bx * ny + by]).
    const P: KitBuildingInfo = { ...precast, storeys: 6, bays: { nx: 1, ny: 2, h: [2, 6] } };
    const sill = (storey: number, y: number, face: number) => ({ kind: 'facade' as const, storey, halfExtents: [2.5, 0.09, 0.47] as Vec3, pos: [100, y, storey * 3.6 + 0.49] as Vec3, face });
    // the tier's south wall, facing the podium roof (face 0, -Y), at the podium's roof storey
    expect(classifyKitPiece(sill(2, 199.66, 0), P)).toMatchObject({ node: 'facade_sill', upstand: true });
    expect(risesOutOfRoof(sill(3, 199.66, 0), P)).toBe(false);
    // the outer walls stand on the ground, and the ground storey is never a roof
    expect(classifyKitPiece(sill(2, 206.34, 2), P).upstand).toBe(false);
    expect(classifyKitPiece(sill(0, 193.66, 0), P).upstand).toBe(false);
    // a box building has no lower roofs
    expect(classifyKitPiece(sill(2, 190, 0), precast).upstand).toBe(false);
  });

  it('puts upstands on the Downtown city\'s podium and tier walls', () => {
    const d = generateDistrictV2(7);
    let upstands = 0;
    for (const e of d.buildings) {
      const b = e.data;
      const info: KitBuildingInfo = { ...precast, center: b.center, storeys: b.storeys, bays: b.bayHeights };
      for (const p of b.pieces) if (p.kind === 'facade' && classifyKitPiece(p, info).upstand) upstands++;
    }
    expect(upstands).toBeGreaterThan(20);
  });

  it('stretches the upstand along its panel as drawn and keeps its section in metres, under the panel', () => {
    const spec = KIT_NODES.roof_upstand;
    // a 6 m bay's panel, drawn 2.955 m half long: the upstand's ends reach the panel's
    const [x, y, z] = kitToPiece([3.0, -0.125, -0.15], spec, 0, [2.955, 0.09, 0.47]);
    expect(x).toBeCloseTo(2.955);
    expect(y).toBeCloseTo(-0.125 + ROOF_UPSTAND_OFFSET[1]);
    // its foot on the lower roof's top: 0.50 m under the sill's centre
    expect(z).toBeCloseTo(-0.5);
    // turned with its panel, the long axis follows
    const t = kitToPiece([3.0, 0.125, 0.15], spec, 1, [0.09, 2.0, 0.47]);
    expect(t[1]).toBeCloseTo(2.0);
    expect(t[0]).toBeCloseTo(-(0.125 + ROOF_UPSTAND_OFFSET[1]));
  });

  it('centres the window piers on their bay, not on a panel set back at a re-entrant corner', () => {
    // a 6 m bay from x 94 to 100; the panel's east end set back at the corner moves its centre west
    const B: KitBuildingInfo = { ...precast, punched: true, bays: { nx: 2, ny: 2, h: [4, 4, 4, 0] } };
    const sill = { kind: 'facade' as const, storey: 1, halfExtents: [2.5225, 0.09, 0.47] as Vec3, pos: [96.7725, 193.66, 4] as Vec3, face: 0 };
    expect(classifyKitPiece(sill, B).pierShift).toBeCloseTo(0.2275);
    // turned a half, kit +X is world -X
    expect(classifyKitPiece({ ...sill, pos: [96.7725, 206.34, 4], face: 2 }, B).pierShift).toBeCloseTo(-0.2275);
    // a centred panel needs none
    expect(classifyKitPiece({ ...sill, pos: [97, 193.66, 4] }, B).pierShift).toBeCloseTo(0);
  });

  it('turns every curtain-wall corner mullion so its fin points along its corner\'s outside diagonal', () => {
    const at = (x: number, y: number) => classifyKitPiece({ kind: 'facade', storey: 4, halfExtents: [0.16, 0.16, 1.78], pos: [x, y, 5] }, tower).quarter;
    // the fin is authored on (-X, -Y): one turn takes it to (+X, -Y), two to (+X, +Y), three to (-X, +Y)
    expect(at(91, 191)).toBe(0);
    expect(at(109, 191)).toBe(1);
    expect(at(109, 209)).toBe(2);
    expect(at(91, 209)).toBe(3);
    // a height-map tower: from the pilaster's own grid node
    expect(cornerQuarter(pilaster(106.34, 193.66), L)).toBe(1);
  });
});

describe('kitToPiece', () => {
  it('stretches a kit mesh from its nominal box to the piece box', () => {
    expect(kitToPiece([2.75, -0.09, 0.47], KIT_NODES.facade_sill, 0, [3, 0.09, 0.47])).toEqual([3, -0.09, 0.47]);
    expect(kitToPiece([2.75, -0.07, -0.3], KIT_NODES.cw_head, 0, [2.75, 0.07, 0.3])).toEqual([2.75, -0.07, -0.3]);
  });

  it('turns the outward face (-Y) to +Y, +X and -X with the quarter, long axis following', () => {
    const spec = KIT_NODES.facade_head;
    const outward: Vec3 = [0, -0.09, 0];
    expect(kitToPiece(outward, spec, 2, [2.75, 0.09, 0.3])[1]).toBeCloseTo(0.09);
    expect(kitToPiece(outward, spec, 1, [0.09, 2.75, 0.3])[0]).toBeCloseTo(0.09);
    expect(kitToPiece(outward, spec, 3, [0.09, 2.75, 0.3])[0]).toBeCloseTo(-0.09);
    expect(kitToPiece([2.75, 0, 0], spec, 1, [0.09, 4, 0.3])[1]).toBeCloseTo(4);
  });

  it('keeps a slab’s Z in metres, a desk cluster and the window pier unscaled', () => {
    expect(kitToPiece([1.5, 1.5, 0.12], KIT_NODES.slab, 0, [3, 2, 0.12])).toEqual([3, 2, 0.12]);
    expect(kitToPiece([-1.5, 0, -0.7], KIT_NODES.slab_ceiling, 0, [3, 2, 0.12])).toEqual([-3, 0, -0.7]);
    expect(kitToPiece([0.5, 0.25, 0.75], KIT_NODES.desk_cluster, 0, [3, 2, 0.12])).toEqual([0.5, 0.25, 0.75]);
    expect(kitToPiece([2.5, -0.09, 1.2], KIT_NODES[WINDOW_PIER], 2, [2.75, 0.09, 0.47])).toEqual([-2.5, 0.09, 1.2]);
  });

  it('turnQuarter is a rotation', () => {
    expect(turnQuarter(1, 0, 1)).toEqual([-0, 1]);
    expect(turnQuarter(1, 0, 2)).toEqual([-1, -0]);
    expect(turnQuarter(1, 0, 3)).toEqual([0, -1]);
    expect(turnQuarter(1, 2, 4)).toEqual([1, 2]);
  });
});

describe('window piers', () => {
  it('fill exactly the strips the punched windows of the real district leave open', () => {
    const d = generateDistrictV2(7);
    const b = d.buildings.find((e) => e.spec.archetype === 'rc-concrete' && e.spec.facadeTone >= 3)!;
    const sill = b.data.pieces.find((p) => p.kind === 'facade' && p.storey === 2 && p.halfExtents[2] > 0.4 && p.halfExtents[0] > 2)!;
    const head = b.data.pieces.find((p) => p.kind === 'facade' && p.storey === 2 && p.halfExtents[2] < 0.4 && p.pos[0] === sill.pos[0] && p.pos[1] === sill.pos[1])!;
    // The panes in front of this sill's bay, along X, measured from the sill's centre.
    const panes = (b.glass as unknown as { panes: { pos: Vec3; halfWidth: number; halfHeight: number }[] }).panes
      .filter((p) => Math.abs(p.pos[1] - sill.pos[1]) < 0.2 && Math.abs(p.pos[0] - sill.pos[0]) < 3 && p.pos[2] > sill.pos[2] && p.pos[2] < head.pos[2]);
    expect(panes.length).toBe(2);
    const glass = panes.map((p) => [p.pos[0] - sill.pos[0] - p.halfWidth, p.pos[0] - sill.pos[0] + p.halfWidth]).sort((x, y) => x[0] - y[0]);
    const extend = classifyKitPiece(sill, { center: b.data.center, storeys: b.data.storeys, glassTower: false, punched: true }).extend;
    const [[c0, c1], [e0, e1]] = punchedPierSpans(sill.halfExtents[0], extend);
    // The centre pier spans the gap between the two panes, the end piers from each pane to the panel's drawn end.
    expect(-c1).toBeCloseTo(glass[0][1], 3);
    expect(c1).toBeCloseTo(glass[1][0], 3);
    expect(c0).toBe(0);
    expect(e0).toBeCloseTo(glass[1][1], 3);
    expect(e1).toBeCloseTo(sill.halfExtents[0] + extend, 3);
    // And they rise from the sill's top to the head band's foot.
    const gap = head.pos[2] - head.halfExtents[2] - (sill.pos[2] + sill.halfExtents[2]);
    expect(punchedPierHeight(b.data.storeyHeight, sill.halfExtents[2], head.halfExtents[2])).toBeCloseTo(gap, 2);
  });
});

describe('the distance fallback', () => {
  it('draws a piece with its kit mesh only while listed, intact and within the kit distance', () => {
    expect(drawnBy({ listed: true, fractured: false, distance: 40 })).toBe('kit');
    expect(drawnBy({ listed: true, fractured: false, distance: KIT_DISTANCE })).toBe('kit');
    expect(drawnBy({ listed: true, fractured: false, distance: KIT_DISTANCE + 0.01 })).toBe('box');
    expect(drawnBy({ listed: true, fractured: true, distance: 10 })).toBe('box');
    expect(drawnBy({ listed: false, fractured: false, distance: 10 })).toBe('box');
  });

  it('shares one rule between a list and its shaders, so a body the list missed keeps its coarse drawing', () => {
    // the fragments: a near row draws while listed and within the cut, the far row exactly otherwise
    for (const listed of [true, false]) {
      for (const distance of [5, 59.9, 60, 60.1, 200]) {
        const near = listed && detailDrawn({ listed, intact: true, distance }, 60);
        const far = !detailDrawn({ listed, intact: true, distance }, 60);
        expect(Number(near) + Number(far), `listed ${listed} at ${distance} m`).toBe(1);
      }
    }
    // a fragment spawned outside the near list that has flown within the cut stays drawn (planar)
    expect(detailDrawn({ listed: false, intact: true, distance: 10 }, 60)).toBe(false);
  });

  it('lists the bodies whose rest place is within reach of the eye', () => {
    const rest = new Float32Array([0, 0, 0, 100, 0, 0, 0, 151, 0, 0, 0, 149]);
    expect(listKitInstances(Int32Array.from([0, 1, 2, 3]), rest, [0, 0, 0], 150)).toEqual([0, 1, 3]);
    expect(listKitInstances(Int32Array.from([2]), rest, [0, 1, 0], 150)).toEqual([0]);
  });
});

describe('pickGlassTowers', () => {
  const d = generateDistrictV2(7);
  const candidates = d.buildings.map((b) => ({ id: b.spec.id, archetype: b.spec.archetype, storeys: b.spec.storeys, center: b.data.center }));
  const steel = candidates.filter((c) => c.archetype === 'steel-frame');

  it('keeps 5 to 7 of the steel-frame buildings, favouring the tallest, spread across the city', () => {
    const towers = pickGlassTowers(candidates, 7);
    expect(towers.size).toBeGreaterThanOrEqual(GLASS_TOWER_RULE.min);
    expect(towers.size).toBeLessThanOrEqual(GLASS_TOWER_RULE.max);
    const chosen = steel.filter((c) => towers.has(c.id));
    expect(chosen.length).toBe(towers.size);
    // The tallest steel-frame building is always one.
    const tallest = Math.max(...steel.map((c) => c.storeys));
    expect(chosen.some((c) => c.storeys === tallest)).toBe(true);
    // Taller on average than the steel-frame buildings left as precast.
    const mean = (xs: number[]) => xs.reduce((a, x) => a + x, 0) / xs.length;
    expect(mean(chosen.map((c) => c.storeys))).toBeGreaterThan(mean(steel.filter((c) => !towers.has(c.id)).map((c) => c.storeys)));
    // No two closer than the spacing.
    for (const a of chosen) for (const b of chosen) {
      if (a !== b) expect(Math.hypot(a.center[0] - b.center[0], a.center[1] - b.center[1])).toBeGreaterThanOrEqual(GLASS_TOWER_RULE.spacing);
    }
  });

  it('is stable for a seed and never picks a building of another archetype', () => {
    const sorted = (t: Set<number>) => [...t].sort((x, y) => x - y);
    expect(sorted(pickGlassTowers([...candidates].reverse(), 7))).toEqual(sorted(pickGlassTowers(candidates, 7)));
    for (const seed of [1, 2, 3, 99]) {
      const other = generateDistrictV2(seed).buildings.map((b) => ({ id: b.spec.id, archetype: b.spec.archetype, storeys: b.spec.storeys, center: b.data.center }));
      const towers = pickGlassTowers(other, seed);
      for (const id of towers) expect(other.find((c) => c.id === id)!.archetype).toBe('steel-frame');
      expect(towers.size).toBeGreaterThanOrEqual(Math.min(GLASS_TOWER_RULE.min, other.filter((c) => c.archetype === 'steel-frame').length));
    }
  });
});

describe('the code-made stand-ins', () => {
  it('cover every kit node and the window pier, inside the contracts’ triangle budgets, filling their nominal boxes', () => {
    const kit = buildStubKit();
    const triangles = stubTriangles();
    for (const name of [...KIT_NODE_NAMES, WINDOW_PIER] as KitMeshName[]) {
      const d = kit[name];
      expect(d, name).toBeDefined();
      expect(triangles[name]!, name).toBeLessThanOrEqual(KIT_NODES[name].budget);
      if (KIT_NODES[name].xy === 'metres' || name === 'slab_ceiling') continue;
      // Detail may cross the nominal box by at most 0.06 m (the contract's rule).
      const n = KIT_NODES[name].nominal;
      for (let i = 0; i < d.positions.length; i += 3) {
        for (let k = 0; k < 3; k++) expect(Math.abs(d.positions[i + k]), `${name} axis ${k}`).toBeLessThanOrEqual(n[k] + 0.06 + 1e-6);
      }
    }
  });
});

describe('the kit GLBs in public/', () => {
  const nodeNames = (file: string): string[] => {
    const buf = readFileSync(new URL(`../public/assets/building-kit/${file}`, import.meta.url));
    const len = buf.readUInt32LE(12);
    return (JSON.parse(buf.subarray(20, 20 + len).toString('utf8')).nodes as { name: string }[]).map((n) => n.name);
  };

  it('hold every kit node, the corner parts included', () => {
    expect(nodeNames('precast-kit.glb').sort()).toEqual([...KIT_NODE_NAMES].sort());
  });

  it('hold every authored fragment of every fragment layout', () => {
    const names = new Set(nodeNames('precast-fragments.glb'));
    for (const node of FRAGMENT_NODES) {
      layoutLeaves(FRAGMENT_LAYOUTS[node]).forEach((_, i) => expect(names.has(`${node}__${i}`), `${node}__${i}`).toBe(true));
    }
  });
});
