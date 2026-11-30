import { describe, expect, it } from 'vitest';
import {
  DEFAULT_MATERIALS,
  StructuralStressSolver,
  computeCantileverTipVelocity,
} from '../src/physics/stress.ts';
import {
  GRAVITY_Z,
  StructuralMaterialId,
  type HeroElementKind,
  type StructuralElement,
  type StructuralNode,
  type Vec3,
} from '../src/physics/types.ts';

// The 25 ms budget is for a desktop CPU. GitHub's shared runners measured 38 ms for the same
// solve, so CI checks a looser ceiling that still catches an order-of-magnitude regression.
const SOLVE_BUDGET_MS = process.env.CI ? 75 : 25;

function rectSection(width: number, depth: number) {
  const area = width * depth;
  // Local z points up (depth along z), local y horizontal (width along y):
  // Bending about local y (vertical deflection under gravity) uses Iy = b * h^3 / 12, Wy = b * h^2 / 6.
  const Iy = (width * depth ** 3) / 12;
  const Iz = (depth * width ** 3) / 12;
  const Wy = (width * depth ** 2) / 6;
  const Wz = (depth * width ** 2) / 6;
  const a = Math.max(width, depth);
  const b = Math.min(width, depth);
  const J = a * b ** 3 * (1 / 3 - 0.21 * (b / a) * (1 - (b / a) ** 4 / 12));
  return { area, Iy, Iz, J, Wy, Wz };
}

function makeNode(
  id: number,
  pos: Vec3,
  fixed: boolean,
  mass = 0,
  bodies: number[] = [],
): StructuralNode {
  return { id, pos, fixed, mass, bodies };
}

function makeElement(
  id: number,
  nodeA: number,
  nodeB: number,
  material: StructuralMaterialId,
  sec: ReturnType<typeof rectSection>,
  kind: HeroElementKind = 'steel-girder',
  storey = 0,
): StructuralElement {
  return {
    id,
    nodeA,
    nodeB,
    material,
    area: sec.area,
    Iy: sec.Iy,
    Iz: sec.Iz,
    J: sec.J,
    Wy: sec.Wy,
    Wz: sec.Wz,
    bodyId: id,
    bondIds: [],
    kind,
    storey,
    alive: true,
  };
}

describe('StructuralStressSolver (6-DOF 3D Frame FEM)', () => {
  it('1. matches exact axial displacement u_z = -F*L/(E*A) and stress sigma = F/A for a vertical column within 1%', () => {
    const L = 4.0;
    const sec = rectSection(0.4, 0.4); // A = 0.16 m^2
    const mass = 50; // tonnes -> F = 50 * 9.81 = 490.5 kN downward
    const F = mass * Math.abs(GRAVITY_Z);
    const mat = DEFAULT_MATERIALS[StructuralMaterialId.Concrete];

    const nodes: StructuralNode[] = [
      makeNode(0, [0, 0, 0], true, 0),
      makeNode(1, [0, 0, L], false, mass),
    ];
    const elements: StructuralElement[] = [
      makeElement(0, 0, 1, StructuralMaterialId.Concrete, sec, 'steel-column', 0),
    ];

    const solver = new StructuralStressSolver(nodes, elements);
    const res = solver.solve({ tol: 1e-9 });

    expect(res.converged).toBe(true);
    expect(res.detachedIslands).toHaveLength(0);
    expect(res.failedElements).toHaveLength(0);

    const expectedUz = -(F * L) / (mat.E * sec.area);
    const expectedSigma = F / sec.area;
    const expectedUtil = expectedSigma / mat.compressiveLimit;

    const dispTop = solver.getNodeDisplacement(1);
    expect(Math.abs(dispTop[2] - expectedUz) / Math.abs(expectedUz)).toBeLessThan(0.01);
    expect(Math.abs(dispTop[0])).toBeLessThan(1e-12);
    expect(Math.abs(dispTop[1])).toBeLessThan(1e-12);

    const stress = res.stresses[0];
    expect(stress.axial).toBeCloseTo(-F, 3); // negative = compression
    const actualSigma = Math.abs(stress.axial) / sec.area;
    expect(Math.abs(actualSigma - expectedSigma) / expectedSigma).toBeLessThan(0.01);
    expect(Math.abs(stress.utilization - expectedUtil) / expectedUtil).toBeLessThan(0.01);
    expect(stress.mode).toBe('none');
  });

  it('2. matches exact Euler-Bernoulli cantilever tip deflection u_z = -F*L^3/(3*E*I) and root moment M = F*L within 1%', () => {
    const L = 6.0;
    const sec = rectSection(0.25, 0.45);
    const mat = DEFAULT_MATERIALS[StructuralMaterialId.Steel];
    const F = 40; // kN downward at tip

    // Test both single-element along +X and 4-segment subdivided cantilever along +Y
    const testCases: { dir: Vec3; segments: number }[] = [
      { dir: [1, 0, 0], segments: 1 },
      { dir: [0, 1, 0], segments: 4 },
      { dir: [Math.SQRT1_2, Math.SQRT1_2, 0], segments: 3 },
    ];

    for (const { dir, segments } of testCases) {
      const nodes: StructuralNode[] = [];
      const elements: StructuralElement[] = [];
      for (let i = 0; i <= segments; i++) {
        const s = (L * i) / segments;
        nodes.push(makeNode(i, [dir[0] * s, dir[1] * s, 3.0], i === 0, 0));
      }
      for (let i = 0; i < segments; i++) {
        elements.push(makeElement(i, i, i + 1, StructuralMaterialId.Steel, sec, 'steel-girder', 0));
      }

      const solver = new StructuralStressSolver(nodes, elements);
      const loads = new Map<number, Vec3>([[segments, [0, 0, -F]]]);
      const res = solver.solve({ tol: 1e-9, extraNodalLoads: loads });

      expect(res.converged).toBe(true);

      const expectedUz = -(F * L ** 3) / (3 * mat.E * sec.Iy);
      const expectedRootM = F * L;

      const tipDisp = solver.getNodeDisplacement(segments);
      const dispErr = Math.abs(tipDisp[2] - expectedUz) / Math.abs(expectedUz);
      expect(dispErr).toBeLessThan(0.01);

      const rootStress = res.stresses[0];
      const momentErr = Math.abs(rootStress.moment - expectedRootM) / expectedRootM;
      expect(momentErr).toBeLessThan(0.01);
      expect(Math.abs(rootStress.shear - F) / F).toBeLessThan(0.01);
    }
  });

  it('3. fails an overloaded cantilever in bending while a properly supported portal frame remains stable (utilization < 0.5)', () => {
    const L = 6.0;
    const H = 3.6;
    const beamSec = rectSection(0.25, 0.35);
    const colSec = rectSection(0.35, 0.35);

    // Overloaded reinforced-concrete cantilever (tensileLimit = 4500 kPa, Wy = 0.005104 m^3 -> M_cap ~ 22.97 kN*m)
    // 10 tonnes at tip -> F = 98.1 kN -> M = 588.6 kN*m -> util ~ 25.6 >> 1.0
    const cantNodes: StructuralNode[] = [
      makeNode(0, [0, 0, H], true, 0),
      makeNode(1, [L, 0, H], false, 10),
    ];
    const cantElems: StructuralElement[] = [
      makeElement(0, 0, 1, StructuralMaterialId.Concrete, beamSec, 'slab', 0),
    ];
    const cantSolver = new StructuralStressSolver(cantNodes, cantElems);
    const cantRes = cantSolver.solve();

    expect(cantRes.converged).toBe(true);
    expect(cantRes.failedElements).toContain(0);
    expect(cantRes.stresses[0].utilization).toBeGreaterThanOrEqual(1.0);
    expect(cantRes.stresses[0].mode).toBe('bending');

    // Properly supported steel portal frame carrying realistic storey load
    // Two columns at x = 0 and x = 6, girder spanning between them with a midspan node carrying 6 tonnes
    const portalNodes: StructuralNode[] = [
      makeNode(0, [0, 0, 0], true, 0),
      makeNode(1, [L, 0, 0], true, 0),
      makeNode(2, [0, 0, H], false, 4),
      makeNode(3, [L * 0.5, 0, H], false, 6),
      makeNode(4, [L, 0, H], false, 4),
    ];
    const portalElems: StructuralElement[] = [
      makeElement(0, 0, 2, StructuralMaterialId.Steel, colSec, 'steel-column', 0),
      makeElement(1, 1, 4, StructuralMaterialId.Steel, colSec, 'steel-column', 0),
      makeElement(2, 2, 3, StructuralMaterialId.Steel, beamSec, 'steel-girder', 0),
      makeElement(3, 3, 4, StructuralMaterialId.Steel, beamSec, 'steel-girder', 0),
    ];
    const portalSolver = new StructuralStressSolver(portalNodes, portalElems);
    const portalRes = portalSolver.solve();

    expect(portalRes.converged).toBe(true);
    expect(portalRes.failedElements).toHaveLength(0);
    expect(portalRes.detachedIslands).toHaveLength(0);
    const maxUtil = Math.max(...portalRes.stresses.map((s) => s.utilization));
    expect(maxUtil).toBeGreaterThan(0);
    expect(maxUtil).toBeLessThan(0.5);
  });

  it('4. ductile steel beam enters yielding (yieldRatio <= util < 1.0) before fracturing at util >= 1.0', () => {
    const L = 5.0;
    const sec = rectSection(0.2, 0.3); // Wy = 0.2 * 0.09 / 6 = 0.003 m^3
    const steel = DEFAULT_MATERIALS[StructuralMaterialId.Steel];
    // Bending capacity M_ult = Wy * tensileLimit = 0.003 * 350000 = 1050 kN*m -> F_ult = 210 kN
    const Fult = (sec.Wy * steel.tensileLimit) / L;

    const nodes: StructuralNode[] = [
      makeNode(0, [0, 0, 3], true, 0),
      makeNode(1, [L, 0, 3], false, 0),
    ];
    const elements: StructuralElement[] = [
      makeElement(0, 0, 1, StructuralMaterialId.Steel, sec, 'steel-girder', 0),
    ];
    const solver = new StructuralStressSolver(nodes, elements);

    // 80% of ultimate load -> between yieldRatio (0.65) and 1.0 -> yielding, NOT failed
    const yieldRes = solver.solve({
      extraNodalLoads: new Map([[1, [0, 0, -0.8 * Fult]]]),
    });
    expect(yieldRes.converged).toBe(true);
    expect(yieldRes.stresses[0].utilization).toBeGreaterThanOrEqual(steel.yieldRatio);
    expect(yieldRes.stresses[0].utilization).toBeLessThan(1.0);
    expect(yieldRes.stresses[0].yielding).toBe(true);
    expect(yieldRes.yieldingElements).toEqual([0]);
    expect(yieldRes.failedElements).toHaveLength(0);

    // 115% of ultimate load -> fractures in bending, no longer merely yielding
    const fracRes = solver.solve({
      extraNodalLoads: new Map([[1, [0, 0, -1.15 * Fult]]]),
    });
    expect(fracRes.converged).toBe(true);
    expect(fracRes.stresses[0].utilization).toBeGreaterThanOrEqual(1.0);
    expect(fracRes.stresses[0].yielding).toBe(false);
    expect(fracRes.stresses[0].mode).toBe('bending');
    expect(fracRes.failedElements).toEqual([0]);
    expect(fracRes.yieldingElements).toHaveLength(0);
  });

  it('5. reports detached wing cleanly in detachedIslands with zero NaNs when supports are removed, and computes cantilever tip motion', () => {
    const H = 3.6;
    const L = 6.0;
    const sec = rectSection(0.35, 0.4);

    // Two-bay frame: left bay grounded at nodes 0 & 1, right wing supported by column (2->5) and beam (4->5)
    // Nodes:
    //   0(0,0,0) fixed, 1(6,0,0) fixed, 2(12,0,0) fixed
    //   3(0,0,H),       4(6,0,H),       5(12,0,H),     6(18,0,H)
    const nodes: StructuralNode[] = [
      makeNode(0, [0, 0, 0], true, 0, [0]),
      makeNode(1, [L, 0, 0], true, 0, [1]),
      makeNode(2, [2 * L, 0, 0], true, 0, [2]),
      makeNode(3, [0, 0, H], false, 8, [3]),
      makeNode(4, [L, 0, H], false, 10, [4]),
      makeNode(5, [2 * L, 0, H], false, 10, [5]),
      makeNode(6, [3 * L, 0, H], false, 8, [6]),
    ];
    const elements: StructuralElement[] = [
      makeElement(0, 0, 3, StructuralMaterialId.Steel, sec, 'steel-column', 0),
      makeElement(1, 1, 4, StructuralMaterialId.Steel, sec, 'steel-column', 0),
      makeElement(2, 2, 5, StructuralMaterialId.Steel, sec, 'steel-column', 0),
      makeElement(3, 3, 4, StructuralMaterialId.Steel, sec, 'steel-girder', 0),
      makeElement(4, 4, 5, StructuralMaterialId.Steel, sec, 'steel-girder', 0),
      makeElement(5, 5, 6, StructuralMaterialId.Steel, sec, 'steel-girder', 0),
    ];

    const solver = new StructuralStressSolver(nodes, elements);

    // First remove column 2->5 only: wing (nodes 5, 6) becomes a grounded cantilever -> get pre-snap deflection
    solver.removeElements([2]);
    const cantRes = solver.solve();
    expect(cantRes.detachedIslands).toHaveLength(0);
    expect(cantRes.converged).toBe(true);
    const preSnapDisp = new Float64Array(solver.lastDisp);

    // Compute tipping velocity for wing [5, 6] from pre-snap elastic sag
    const motion = computeCantileverTipVelocity(nodes, preSnapDisp, [5, 6]);
    expect(motion.vel[2]).toBeLessThan(0); // downward initial drop
    expect(motion.angVel[1]).toBeGreaterThan(0); // pitching nose-down around +Y toward +X
    expect(Number.isFinite(motion.vel[0])).toBe(true);

    // Now also sever tie girder 4->5: nodes [5, 6] (connected by alive girder 5) detach completely!
    solver.removeElements([4]);
    const detachRes = solver.solve();

    expect(detachRes.converged).toBe(true);
    expect(Number.isFinite(detachRes.maxDisp)).toBe(true);
    expect(detachRes.detachedIslands).toHaveLength(1);
    expect([...detachRes.detachedIslands[0]].sort((a, b) => a - b)).toEqual([5, 6]);

    // Verify zero NaNs anywhere in displacements or element stresses
    for (let i = 0; i < solver.lastDisp.length; i++) {
      expect(Number.isFinite(solver.lastDisp[i])).toBe(true);
    }
    for (const s of detachRes.stresses) {
      expect(Number.isFinite(s.utilization)).toBe(true);
      expect(Number.isFinite(s.axial)).toBe(true);
      expect(Number.isFinite(s.moment)).toBe(true);
      expect(Number.isFinite(s.shear)).toBe(true);
    }
    // Detached girder 5 has zero stress in standing solve
    expect(detachRes.stresses[5].utilization).toBe(0);

    // Restoring all elements re-grounds the entire structure
    solver.restoreAll();
    const restoredRes = solver.solve();
    expect(restoredRes.detachedIslands).toHaveLength(0);
    expect(restoredRes.converged).toBe(true);
  });

  it('6. solves a 15-storey 3D structural frame (~400 nodes, ~1,100+ elements) in < 25 ms in Node', () => {
    const nx = 5;
    const ny = 5;
    const storeys = 15; // 5 * 5 * 16 = 400 nodes!
    const bay = 6.0;
    const storeyH = 3.6;

    const nodes: StructuralNode[] = [];
    const nodeIdx = (ix: number, iy: number, s: number) => s * nx * ny + iy * nx + ix;

    for (let s = 0; s <= storeys; s++) {
      for (let iy = 0; iy < ny; iy++) {
        for (let ix = 0; ix < nx; ix++) {
          const id = nodeIdx(ix, iy, s);
          const fixed = s === 0;
          const mass = fixed ? 0 : 14; // 14 tonnes dead load per floor grid junction
          nodes.push(makeNode(id, [(ix - 2) * bay, (iy - 2) * bay, s * storeyH], fixed, mass, [id]));
        }
      }
    }

    // Realistic 15-storey sections: hollow steel H-columns vs heavy RC core columns
    const steelColSec = {
      area: 0.036,
      Iy: 0.0012,
      Iz: 0.0009,
      J: 0.00012,
      Wy: 0.0053,
      Wz: 0.004,
    };
    const coreColSec = rectSection(0.65, 0.65);
    const girderSec = rectSection(0.3, 0.45);
    const braceSec = rectSection(0.25, 0.25);

    const elements: StructuralElement[] = [];
    let eid = 0;
    for (let s = 1; s <= storeys; s++) {
      // Vertical columns (25 * 15 = 375)
      for (let iy = 0; iy < ny; iy++) {
        for (let ix = 0; ix < nx; ix++) {
          const a = nodeIdx(ix, iy, s - 1);
          const b = nodeIdx(ix, iy, s);
          const isCore = ix >= 1 && ix <= 3 && iy >= 1 && iy <= 3;
          elements.push(
            makeElement(
              eid++,
              a,
              b,
              isCore ? StructuralMaterialId.Concrete : StructuralMaterialId.Steel,
              isCore ? coreColSec : steelColSec,
              isCore ? 'core-wall' : 'steel-column',
              s - 1,
            ),
          );
        }
      }
      // X-girders (4 * 5 * 15 = 300)
      for (let iy = 0; iy < ny; iy++) {
        for (let ix = 0; ix < nx - 1; ix++) {
          elements.push(
            makeElement(
              eid++,
              nodeIdx(ix, iy, s),
              nodeIdx(ix + 1, iy, s),
              StructuralMaterialId.Steel,
              girderSec,
              'steel-girder',
              s - 1,
            ),
          );
        }
      }
      // Y-girders (5 * 4 * 15 = 300)
      for (let iy = 0; iy < ny - 1; iy++) {
        for (let ix = 0; ix < nx; ix++) {
          elements.push(
            makeElement(
              eid++,
              nodeIdx(ix, iy, s),
              nodeIdx(ix, iy + 1, s),
              StructuralMaterialId.Steel,
              girderSec,
              'steel-girder',
              s - 1,
            ),
          );
        }
      }
      // Diaphragm diagonals (4 * 4 * 15 = 240 -> total 1,215 elements)
      for (let iy = 0; iy < ny - 1; iy++) {
        for (let ix = 0; ix < nx - 1; ix++) {
          elements.push(
            makeElement(
              eid++,
              nodeIdx(ix, iy, s),
              nodeIdx(ix + 1, iy + 1, s),
              StructuralMaterialId.Concrete,
              braceSec,
              'slab',
              s - 1,
            ),
          );
        }
      }
    }

    expect(nodes.length).toBe(400);
    expect(elements.length).toBe(1215);

    const solver = new StructuralStressSolver(nodes, elements);

    // Warm up JIT tier-up, then take best of 3 runs (immune to OS preemption during parallel npm test)
    const warmup = solver.solve();
    expect(warmup.converged).toBe(true);
    expect(warmup.detachedIslands).toHaveLength(0);
    expect(warmup.failedElements).toHaveLength(0);

    let bestIntact = solver.solve();
    for (let k = 0; k < 2; k++) {
      const r = solver.solve();
      if (r.solveMs < bestIntact.solveMs) bestIntact = r;
    }
    const res = bestIntact;
    expect(res.converged).toBe(true);
    expect(res.solveMs).toBeLessThan(SOLVE_BUDGET_MS);
    expect(res.maxDisp).toBeGreaterThan(0);
    expect(res.maxDisp).toBeLessThan(0.1);

    // Also verify damaged corner solve (asymmetric cantilever redistribution) stays fast & NaN-free
    const cornerCols = elements
      .filter((el) => {
        const nB = nodes[el.nodeB];
        return el.storey <= 1 && nB.pos[0] >= bay && nB.pos[1] >= bay && el.kind === 'steel-column';
      })
      .map((el) => el.id);
    solver.removeElements(cornerCols);
    let bestDmg = solver.solve();
    for (let k = 0; k < 2; k++) {
      const r = solver.solve();
      if (r.solveMs < bestDmg.solveMs) bestDmg = r;
    }
    const dmgRes = bestDmg;
    expect(dmgRes.converged).toBe(true);
    expect(dmgRes.solveMs).toBeLessThan(SOLVE_BUDGET_MS);
    expect(Number.isFinite(dmgRes.maxDisp)).toBe(true);

    // eslint-disable-next-line no-console
    console.info(
      `[stress-solver bench] 15-storey 400-node / 1215-elem: intact=${res.solveMs.toFixed(2)}ms (${res.iterations} iters, maxDisp=${(res.maxDisp * 1000).toFixed(2)}mm), corner-damaged=${dmgRes.solveMs.toFixed(2)}ms (${dmgRes.iterations} iters)`,
    );
  });
});
