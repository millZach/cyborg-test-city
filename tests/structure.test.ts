import { describe, expect, it } from 'vitest';
import { generateDistrict } from '../src/world/generate.ts';
import { checkSupports, Structure } from '../src/world/structure.ts';
import { tableTower } from './helpers.ts';

describe('the connection rule', () => {
  it('finds nothing unsupported in a sound structure', () => {
    const t = tableTower(3);
    const s = new Structure(t.building, t.pieces, t.welds);
    expect(s.unsupported()).toEqual([]);
  });

  it('keeps a slab up on the columns that are left', () => {
    const t = tableTower(3);
    const s = new Structure(t.building, t.pieces, t.welds);
    s.remove(t.columns[1].slice(0, 2));
    expect(s.unsupported()).toEqual([]);
  });

  it('drops everything above a storey whose columns are all gone, as one part', () => {
    const t = tableTower(3);
    const s = new Structure(t.building, t.pieces, t.welds);
    s.remove(t.columns[1]);
    const parts = s.unsupported();
    expect(parts).toHaveLength(1);
    // storey 1's slab and panel, and all of storey 2: nothing of storey 0, none of the removed columns
    const expected = [t.slabs[1], t.panels[1], ...t.columns[2], t.slabs[2], t.panels[2]].sort((a, b) => a - b);
    expect([...parts[0].pieces].sort((a, b) => a - b)).toEqual(expected);
    expect(parts[0].storey).toBe(1);
    expect(parts[0].structural).toBe(6);
  });

  it('drops a facade panel whose slab is gone, and nothing else', () => {
    const t = tableTower(2);
    const s = new Structure(t.building, t.pieces, t.welds);
    s.remove([t.slabs[1]]);
    const parts = s.unsupported();
    // the top storey's columns still stand on the slab below; its panel hung on the slab that went
    expect(parts.map((p) => p.pieces)).toEqual([[t.panels[1]]]);
    expect(parts[0].structural).toBe(0);
  });

  it('does not let facade hold structure up', () => {
    const t = tableTower(3);
    const s = new Structure(t.building, t.pieces, t.welds);
    // the panels of neighbouring storeys do not touch here, but even where facade is continuous
    // it must not count: remove the columns and only structure may bridge the gap
    s.remove(t.columns[2]);
    const parts = s.unsupported();
    expect(parts).toHaveLength(1);
    expect(parts[0].pieces).toContain(t.slabs[2]);
    expect(parts[0].pieces).toContain(t.panels[2]);
  });

  it('stands again after restore', () => {
    const t = tableTower(3);
    const s = new Structure(t.building, t.pieces, t.welds);
    s.remove(t.columns[0]);
    expect(s.unsupported()).toHaveLength(1);
    s.restore();
    expect(s.unsupported()).toEqual([]);
  });
});

describe('the overload rule on supports', () => {
  const four = [{ area: 1, x: -3, y: -3 }, { area: 1, x: 3, y: -3 }, { area: 1, x: -3, y: 3 }, { area: 1, x: 3, y: 3 }];

  it('is stable when the load is central and within what the supports hold', () => {
    const r = checkSupports(four, 400, [0, 0], 170);
    expect(r.status).toBe('stable');
    expect(r.worst).toBeCloseTo(100 / 170, 5);
  });

  it('crushes every support at once under a central load that is too great', () => {
    const r = checkSupports(four, 800, [0, 0], 170);
    expect(r.status).toBe('gone');
    expect(r.crush).toEqual([0, 1, 2, 3]);
  });

  it('crushes the line nearest an off-centre load first', () => {
    // 600 kN, 2 m towards +x: the +x pair carry 250 each, the -x pair 50 each
    const r = checkSupports(four, 600, [2, 0], 170);
    expect(r.status).toBe('failing');
    expect(r.crush).toEqual([1, 3]);
  });

  it('makes a hinge of one line of supports left under a load beside them', () => {
    const r = checkSupports([four[0], four[2]], 400, [0, 0], 170);
    expect(r.status).toBe('hinge');
    expect(r.crush).toEqual([]);
  });

  it('reports nothing left', () => {
    expect(checkSupports([], 400, [0, 0], 170).status).toBe('gone');
  });
});

describe('the overload rule on a structure', () => {
  it('holds as built, at every storey, with room to spare', () => {
    const t = tableTower(4);
    const s = new Structure(t.building, t.pieces, t.welds);
    expect(s.overloaded()).toBeNull();
    // (each storey is sized for its own worst carrier, so as built that one is at 1/margin of what fails it, or under)
    for (let k = 0; k < 4; k++) {
      expect(s.check(k).status).toBe('stable');
      expect(s.check(k).worst).toBeLessThanOrEqual(1 / s.rules.margin + 1e-9);
    }
  });

  it('fails a storey that has lost half its columns on one side, as a hinge', () => {
    const t = tableTower(4);
    const s = new Structure(t.building, t.pieces, t.welds);
    // the two columns at x = +3 of the ground storey
    s.remove([t.columns[0][1], t.columns[0][3]]);
    const c = s.overloaded();
    expect(c).not.toBeNull();
    expect(c!.storey).toBe(0);
    expect(c!.status).toBe('hinge');
    expect(c!.standing).toEqual([0, 2]);
  });

  it('holds with one column of four gone where there is little above', () => {
    const t = tableTower(4);
    const s = new Structure(t.building, t.pieces, t.welds);
    // top storey: it carries one slab, and columns have a least size
    s.remove([t.columns[3][0]]);
    expect(s.overloaded()).toBeNull();
    expect(s.unsupported()).toEqual([]);
  });

  it('no longer counts load that has gone', () => {
    const t = tableTower(4);
    const s = new Structure(t.building, t.pieces, t.welds);
    const before = s.loadOn(0).mass;
    s.remove(s.partAbove(2));
    expect(s.loadOn(0).mass).toBeLessThan(before);
    expect(s.loadOn(2).mass).toBe(0);
  });
});

describe('the rules on a generated building', () => {
  const district = generateDistrict(7);
  const tall = [...district.buildings].sort((a, b) => b.storeys - a.storeys)[0];

  it('stands as built: nothing unsupported, nothing overloaded', () => {
    for (const seed of [7, 1, 21, 2026]) {
      const d = seed === 7 ? district : generateDistrict(seed);
      for (const b of d.buildings) {
        const s = new Structure(b, d.pieces, d.welds);
        expect(s.unsupported(), `seed ${seed} building ${b.number}`).toEqual([]);
        expect(s.overloaded(), `seed ${seed} building ${b.number}`).toBeNull();
        // every storey has the margin to spare as built, or one lost column would bring it down
        for (let k = 0; k < b.storeys; k++) expect(s.check(k).worst, `seed ${seed} building ${b.number} storey ${k}`).toBeLessThanOrEqual(1 / s.rules.margin + 1e-9);
      }
    }
  });

  it('stands with one bay cut out of it at mid-height (a hole, not a collapse)', () => {
    const s = new Structure(tall, district.pieces, district.welds);
    const storey = Math.floor(tall.storeys / 2);
    const z = storey * 3.3 + 1.6;
    // everything within 3.2 m of a line through the outermost bay, front to back
    const y = tall.hi[1] - 3;
    const gone = [];
    for (let id = tall.first; id < tall.end; id++) {
      const p = district.pieces[id];
      const dy = Math.max(0, Math.abs(p.pos[1] - y) - p.size[1] / 2);
      const dz = Math.max(0, Math.abs(p.pos[2] - z) - p.size[2] / 2);
      if (Math.hypot(dy, dz) < 3.2) gone.push(id);
    }
    expect(gone.length).toBeGreaterThan(10);
    s.remove(gone);
    expect(s.overloaded()).toBeNull();
    const fallen = s.unsupported().reduce((a, p) => a + p.structural, 0);
    expect(fallen).toBeLessThan(s.rules.smallPart);
  });

  it('fails a storey that has lost most of its carriers', () => {
    const s = new Structure(tall, district.pieces, district.welds);
    const storey = Math.floor(tall.storeys / 2);
    const carriers = tall.carriers[storey];
    // all the carriers in the half of the building towards -x
    s.remove(carriers.filter((c) => c.x < tall.x + 1).flatMap((c) => c.pieces));
    const c = s.overloaded();
    expect(c).not.toBeNull();
    expect(c!.storey).toBe(storey);
    expect(['failing', 'hinge', 'gone']).toContain(c!.status);
  });
});
