import { describe, expect, it } from 'vitest';
import {
  BOND_STRIDE_BYTES,
  BOND_STRIDE_FLOATS,
  BondFlag,
  GRAVITY_Z,
  MAX_BODY_BONDS,
  StructuralMaterialId,
  type BondSpawn,
} from '../src/physics/types.ts';
import {
  BONDS_WGSL_SOURCE,
  BOND_ANCHOR_A_X,
  BOND_ANCHOR_A_Y,
  BOND_ANCHOR_A_Z,
  BOND_ANCHOR_B_X,
  BOND_ANCHOR_B_Y,
  BOND_ANCHOR_B_Z,
  BOND_AXIS_X,
  BOND_AXIS_Y,
  BOND_AXIS_Z,
  BOND_COMPLIANCE,
  BOND_K_ANG,
  BOND_K_POS,
  BOND_LAM_ANG_X,
  BOND_LAM_ANG_Y,
  BOND_LAM_ANG_Z,
  BOND_LAM_POS_X,
  BOND_LAM_POS_Y,
  BOND_LAM_POS_Z,
  BOND_MAX_FORCE,
  BOND_MAX_MOMENT,
  BOND_MAX_PLASTIC_ANGLE,
  BOND_PLASTIC_ANGLE,
  BOND_REL_QUAT_W,
  BOND_REL_QUAT_X,
  BOND_REL_QUAT_Y,
  BOND_REL_QUAT_Z,
  BOND_UTILIZATION,
  BOND_YIELD_RATIO,
  STATS_BUFFER_BYTES,
  WGSL_SOURCES,
  buildBondIncidence,
  packBond,
  unpackBondInfo,
} from '../src/physics/gpu/avbd-solver.ts';

describe('AVBD 6-DOF Bond Buffer Layout & Packing', () => {
  it('matches the 128-byte (32-float, 8x vec4) bond contract and 128-byte stats buffer', () => {
    expect(BOND_STRIDE_FLOATS).toBe(32);
    expect(BOND_STRIDE_BYTES).toBe(128);
    expect(MAX_BODY_BONDS).toBe(12);
    expect(STATS_BUFFER_BYTES).toBe(128);
  });

  it('packs a ductile steel BondSpawn with normalized relQuat/axis, bitcast header, and defaults', () => {
    const buf = new Float32Array(BOND_STRIDE_FLOATS * 2);
    const spawn: BondSpawn = {
      bodyA: 42,
      bodyB: 109,
      anchorA: [0.22, -0.15, 1.6],
      anchorB: [-1.5, 0.0, -0.2],
      relQuat: [0, 0, 3, 3], // unnormalized 90-deg Z
      axisLocal: [0, 4, 0], // unnormalized +Y
      material: StructuralMaterialId.Steel,
      maxForce: 1200,
      maxMoment: 450,
      ductile: true,
      yieldRatio: 0.65,
      maxPlasticAngle: 0.38,
      stiffnessPos: 95000,
      stiffnessAng: 60000,
      compliance: 1e-6,
    };

    packBond(spawn, buf, BOND_STRIDE_FLOATS);
    const off = BOND_STRIDE_FLOATS;

    const info = unpackBondInfo(buf, off);
    expect(info.bodyA).toBe(42);
    expect(info.bodyB).toBe(109);
    expect(info.flags).toBe(BondFlag.Active | BondFlag.Ductile);
    expect(info.material).toBe(StructuralMaterialId.Steel);

    expect(buf[off + BOND_ANCHOR_A_X]).toBeCloseTo(0.22);
    expect(buf[off + BOND_ANCHOR_A_Y]).toBeCloseTo(-0.15);
    expect(buf[off + BOND_ANCHOR_A_Z]).toBeCloseTo(1.6);
    expect(buf[off + BOND_K_POS]).toBeCloseTo(95000);

    expect(buf[off + BOND_ANCHOR_B_X]).toBeCloseTo(-1.5);
    expect(buf[off + BOND_ANCHOR_B_Y]).toBeCloseTo(0.0);
    expect(buf[off + BOND_ANCHOR_B_Z]).toBeCloseTo(-0.2);
    expect(buf[off + BOND_K_ANG]).toBeCloseTo(60000);

    expect(buf[off + BOND_REL_QUAT_X]).toBeCloseTo(0);
    expect(buf[off + BOND_REL_QUAT_Y]).toBeCloseTo(0);
    expect(buf[off + BOND_REL_QUAT_Z]).toBeCloseTo(Math.SQRT1_2);
    expect(buf[off + BOND_REL_QUAT_W]).toBeCloseTo(Math.SQRT1_2);

    expect(buf[off + BOND_LAM_POS_X]).toBe(0);
    expect(buf[off + BOND_LAM_POS_Y]).toBe(0);
    expect(buf[off + BOND_LAM_POS_Z]).toBe(0);
    expect(buf[off + BOND_MAX_FORCE]).toBeCloseTo(1200);

    expect(buf[off + BOND_LAM_ANG_X]).toBe(0);
    expect(buf[off + BOND_LAM_ANG_Y]).toBe(0);
    expect(buf[off + BOND_LAM_ANG_Z]).toBe(0);
    expect(buf[off + BOND_MAX_MOMENT]).toBeCloseTo(450);

    expect(buf[off + BOND_YIELD_RATIO]).toBeCloseTo(0.65);
    expect(buf[off + BOND_MAX_PLASTIC_ANGLE]).toBeCloseTo(0.38);
    expect(buf[off + BOND_PLASTIC_ANGLE]).toBe(0);
    expect(buf[off + BOND_UTILIZATION]).toBe(0);

    expect(buf[off + BOND_AXIS_X]).toBeCloseTo(0);
    expect(buf[off + BOND_AXIS_Y]).toBeCloseTo(1);
    expect(buf[off + BOND_AXIS_Z]).toBeCloseTo(0);
    expect(buf[off + BOND_COMPLIANCE]).toBeCloseTo(1e-6);
  });

  it('roundtrips all StructuralMaterialId values and marks degenerate self-bonds Broken', () => {
    const buf = new Float32Array(BOND_STRIDE_FLOATS);
    const materials = [
      StructuralMaterialId.Concrete,
      StructuralMaterialId.Steel,
      StructuralMaterialId.Brick,
      StructuralMaterialId.Drywall,
    ];

    for (const mat of materials) {
      packBond(
        {
          bodyA: 10,
          bodyB: 20,
          anchorA: [0, 0, 0],
          anchorB: [0, 0, 0],
          material: mat,
          maxForce: 500,
          maxMoment: 200,
          ductile: mat === StructuralMaterialId.Steel,
        },
        buf,
        0,
      );
      const info = unpackBondInfo(buf, 0);
      expect(info.material).toBe(mat);
      expect(info.flags & BondFlag.Active).toBe(BondFlag.Active);
      expect(Boolean(info.flags & BondFlag.Ductile)).toBe(mat === StructuralMaterialId.Steel);
      expect(buf[BOND_REL_QUAT_W]).toBeCloseTo(1);
      expect(buf[BOND_AXIS_X]).toBeCloseTo(1);
      expect(buf[BOND_K_POS]).toBeGreaterThanOrEqual(25000);
      expect(buf[BOND_K_ANG]).toBeGreaterThanOrEqual(20000);
    }

    // Degenerate self-bond should be packed inactive/Broken
    packBond(
      {
        bodyA: 7,
        bodyB: 7,
        anchorA: [0, 0, 0],
        anchorB: [0, 0, 0],
        material: StructuralMaterialId.Concrete,
        maxForce: 100,
        maxMoment: 50,
      },
      buf,
      0,
    );
    const selfInfo = unpackBondInfo(buf, 0);
    expect(selfInfo.flags & BondFlag.Active).toBe(0);
    expect(selfInfo.flags & BondFlag.Broken).toBe(BondFlag.Broken);
  });

  it('packs incident bodyBondList with exact isB bit encoding and clamps cleanly at MAX_BODY_BONDS', () => {
    const maxBodies = 24;
    const bonds: { bodyA: number; bodyB: number }[] = [];

    // Connect hub body 0 to 16 distinct partners (4 over MAX_BODY_BONDS = 12)
    for (let k = 1; k <= 16; k++) {
      bonds.push({ bodyA: 0, bodyB: k });
    }
    // Also add invalid self-bond and OOB bond which must be skipped cleanly
    bonds.push({ bodyA: 3, bodyB: 3 });
    bonds.push({ bodyA: 2, bodyB: 99 });

    const inc = buildBondIncidence(bonds, maxBodies);
    expect(inc.counts[0]).toBe(MAX_BODY_BONDS);
    expect(inc.overflowCount).toBe(4);

    // Verify hub body 0 entries: bIdx = 0..11, isB = 0
    for (let slot = 0; slot < MAX_BODY_BONDS; slot++) {
      const entry = inc.data[maxBodies + 0 * MAX_BODY_BONDS + slot];
      expect(entry >> 1).toBe(slot);
      expect(entry & 1).toBe(0);
    }

    // Verify partner bodies 1..16 each recorded their bond with isB = 1
    for (let k = 1; k <= 16; k++) {
      expect(inc.counts[k]).toBe(1);
      const entry = inc.data[maxBodies + k * MAX_BODY_BONDS + 0];
      expect(entry >> 1).toBe(k - 1);
      expect(entry & 1).toBe(1);
    }

    // Body 2 and 3 had no valid extra bonds added beyond the hub links
    expect(inc.counts[2]).toBe(1);
    expect(inc.counts[3]).toBe(1);
  });
});

describe('AVBD Physical Unit Scaling (kN & kN*m)', () => {
  it('reproduces exact hanging tension (kN) with zero oscillation and fractures cleanly above maxForce', () => {
    // 1D vertical hanging body from a static ceiling under GRAVITY_Z = -9.81 m/s^2
    // Mirrors prepare_bond_substep + solve_primal + update_bond_dual in bonds.wgsl & solve_avbd.wgsl.
    // In tonnes-metres-seconds AVBD: M / h^2 has units kN/m, so lamPos is directly in kN.
    const simulateHanging = (massTonnes: number, maxForceKN: number) => {
      const subDt = 1 / 240;
      const invH2 = 1 / (subDt * subDt);
      const kPosMin = 4.0 * massTonnes * invH2;
      const kPosMax = 40.0 * massTonnes * invH2;
      let kPos = Math.max(25000, maxForceKN * 50);
      let z = 0;
      let vz = 0;
      let lamPos = 0;
      let broken = false;

      for (let step = 0; step < 30; step++) {
        const zPrev = z;
        const zTilde = z + (vz + GRAVITY_Z * subDt) * subDt;
        z = zTilde;

        // prepare_bond_substep
        if (!broken) {
          kPos = Math.max(kPosMin, Math.min(kPosMax, kPos * 0.85));
          lamPos *= 0.55;
        }

        for (let it = 0; it < 4; it++) {
          if (broken) break;
          // Static partner A at z=0, dynamic body B at z => ePos = 0 - z = -z, sgnPos = -1
          const ePos = -z;
          const fPos = lamPos + kPos * ePos;
          const g = (z - zTilde) * (massTonnes * invH2) - fPos;
          const H = massTonnes * invH2 + kPos;
          z -= g / H;

          // update_bond_dual
          const ePosAfter = -z;
          lamPos = lamPos + kPos * ePosAfter;
          if (Math.abs(lamPos) > maxForceKN) {
            broken = true;
            lamPos = 0;
          }
        }
        vz = (z - zPrev) / subDt;
      }
      return { lamPos, broken, z };
    };

    // 10-tonne load => exact weight = 98.1 kN < 500 kN: holds rock-solid with lamPos ≈ 98.1 kN
    const intact = simulateHanging(10, 500);
    expect(intact.broken).toBe(false);
    expect(intact.lamPos).toBeCloseTo(98.1, 0);
    expect(Math.abs(intact.z)).toBeLessThan(0.002);

    // 60-tonne load => weight = 588.6 kN > 500 kN: fractures cleanly!
    const snapped = simulateHanging(60, 500);
    expect(snapped.broken).toBe(true);
  });

  it('reproduces ductile steel plastic bending yield (kN*m) before ultimate rupture', () => {
    // 1-DOF rotational hinge on a 10-tonne cantilever beam with applied torque M_ext = 196.2 kN*m
    // Steel bond: maxMoment = 250 kN*m, yieldRatio = 0.65 (yieldMoment = 162.5 kN*m), maxPlasticAngle = 0.38 rad
    const subDt = 1 / 240;
    const invH2 = 1 / (subDt * subDt);
    const I = 13.33; // tonne*m^2
    const extMoment = 196.2; // kN*m
    const maxMoment = 250.0;
    const yieldRatio = 0.65;
    const yieldMoment = yieldRatio * maxMoment;
    const maxPlasticAngle = 0.38;

    let kAng = 4.0 * I * invH2;
    let theta = 0;
    let omega = 0;
    let restAngle = 0; // represents relQuat bend angle
    let plasticAngle = 0;
    let lamAng = 0;
    let yielded = false;
    let broken = false;

    // Run 60 substeps (= 0.25 s) — under excess torque (196.2 - 162.5 = 33.7 kN*m) with I = 13.33,
    // exact plastic bend after 0.25 s is ~ 0.5 * (33.7 / 13.33) * 0.25^2 ≈ 0.079 rad (well below 0.38 rad rupture!)
    for (let step = 0; step < 60; step++) {
      const prevTheta = theta;
      // External cantilever gravity torque accelerates +theta
      const thetaTilde = theta + (omega + (extMoment / I) * subDt) * subDt;
      theta = thetaTilde;

      if (!broken) {
        kAng = Math.max(4.0 * I * invH2, Math.min(40.0 * I * invH2, kAng * 0.85));
        lamAng *= 0.55;
      }

      for (let it = 0; it < 4; it++) {
        if (broken) break;
        const eAng = theta - restAngle;
        let fAng = lamAng + kAng * eAng;
        const hardFracP = Math.min(1, plasticAngle / maxPlasticAngle);
        const plateauMP = yieldMoment + hardFracP * (maxMoment - yieldMoment);
        let angScale = 1.0;
        if (Math.abs(fAng) > plateauMP) {
          angScale = plateauMP / Math.abs(fAng);
          fAng *= angScale;
        }
        const g = (theta - thetaTilde) * (I * invH2) + fAng;
        const H = I * invH2 + kAng * angScale;
        theta -= g / H;

        // update_bond_dual (elasto-plastic return mapping: shift restAngle -> theta, clamp lamAng -> plateauMoment)
        const eAngAfter = theta - restAngle;
        lamAng = lamAng + kAng * eAngAfter;
        const trialMoment = Math.abs(lamAng);
        if (trialMoment > yieldMoment) {
          const hardFrac = Math.min(1, plasticAngle / maxPlasticAngle);
          const plateauMoment = yieldMoment + hardFrac * (maxMoment - yieldMoment);
          if (trialMoment > plateauMoment) {
            const twist = Math.abs(eAngAfter);
            if (twist > 1e-6) {
              const dPlastic = Math.min(0.08, twist);
              restAngle += Math.sign(eAngAfter) * dPlastic;
              plasticAngle += dPlastic;
              yielded = true;
            }
            lamAng = Math.sign(lamAng) * plateauMoment;
          }
        }
        if (plasticAngle >= maxPlasticAngle) {
          broken = true;
        }
      }
      omega = (theta - prevTheta) / subDt;
    }

    expect(yielded).toBe(true);
    expect(broken).toBe(false);
    expect(plasticAngle).toBeGreaterThan(0.04);
    expect(plasticAngle).toBeLessThan(maxPlasticAngle);
    expect(restAngle).toBeCloseTo(plasticAngle, 4);
    // Resisting moment stays cleanly on the yield hardening plateau
    expect(Math.abs(lamAng)).toBeGreaterThanOrEqual(yieldMoment - 1);
    expect(Math.abs(lamAng)).toBeLessThanOrEqual(maxMoment);

    // Continue bending until ductile rupture occurs cleanly at maxPlasticAngle
    for (let step = 0; step < 300 && !broken; step++) {
      const prevTheta = theta;
      const thetaTilde = theta + (omega + (extMoment / I) * subDt) * subDt;
      theta = thetaTilde;
      kAng = Math.max(4.0 * I * invH2, Math.min(40.0 * I * invH2, kAng * 0.85));
      lamAng *= 0.55;
      for (let it = 0; it < 4 && !broken; it++) {
        const eAng = theta - restAngle;
        let fAng = lamAng + kAng * eAng;
        const hardFracP = Math.min(1, plasticAngle / maxPlasticAngle);
        const plateauMP = yieldMoment + hardFracP * (maxMoment - yieldMoment);
        let angScale = 1.0;
        if (Math.abs(fAng) > plateauMP) {
          angScale = plateauMP / Math.abs(fAng);
          fAng *= angScale;
        }
        const g = (theta - thetaTilde) * (I * invH2) + fAng;
        theta -= g / (I * invH2 + kAng * angScale);
        const eAngAfter = theta - restAngle;
        lamAng = lamAng + kAng * eAngAfter;
        const trialMoment = Math.abs(lamAng);
        if (trialMoment > yieldMoment) {
          const hardFrac = Math.min(1, plasticAngle / maxPlasticAngle);
          const plateauMoment = yieldMoment + hardFrac * (maxMoment - yieldMoment);
          if (trialMoment > plateauMoment) {
            const twist = Math.abs(eAngAfter);
            if (twist > 1e-6) {
              const dPlastic = Math.min(0.08, twist);
              restAngle += Math.sign(eAngAfter) * dPlastic;
              plasticAngle += dPlastic;
            }
            lamAng = Math.sign(lamAng) * plateauMoment;
          }
        }
        if (plasticAngle >= maxPlasticAngle) {
          broken = true;
        }
      }
      omega = (theta - prevTheta) / subDt;
    }
    expect(broken).toBe(true);
    expect(plasticAngle).toBeGreaterThanOrEqual(maxPlasticAngle);
  });
});

describe('Milestone 2 Bond WGSL Structural & Binding Contracts', () => {
  const wgslReserved = [/\bmeta\b/, /\byield\b/, /\bself\b/, /\bstatic\b/];

  it('advances continuous sleep time until compaction can read it', () => {
    const sleepUpdate = WGSL_SOURCES.sleep.split('fn update_sleep(')[1].split('fn propagate_bond_wake(')[0];
    const sleepingBranch = sleepUpdate.split('if (sleeping) {')[1].split('// Currently AWAKE')[0];
    expect(sleepingBranch).toMatch(/\bbodies\[i\]\.vel_sleep\.w = sleepTimer \+ params\.dt;/);
  });

  it('bonds.wgsl passes entry-point, struct-alignment, <= 8 storage binding, keyword, and syntax checks', () => {
    const src = BONDS_WGSL_SOURCE;
    expect(src.length).toBeGreaterThan(500);

    // Both entry points exist
    expect(src).toMatch(/@compute\s+@workgroup_size\([^)]+\)\s+fn\s+prepare_bond_substep\b/);
    expect(src).toMatch(/@compute\s+@workgroup_size\([^)]+\)\s+fn\s+update_bond_dual\b/);

    // struct Body has 8 vec4<f32>
    const bodyMatch = src.match(/struct\s+Body\s*\{([^}]+)\}/);
    expect(bodyMatch).not.toBeNull();
    expect((bodyMatch![1].match(/vec4<f32>/g) ?? []).length).toBe(8);

    // struct Bond has 1 vec4<u32> + 7 vec4<f32> = 8 vec4 (128 bytes)
    const bondMatch = src.match(/struct\s+Bond\s*\{([^}]+)\}/);
    expect(bondMatch).not.toBeNull();
    expect((bondMatch![1].match(/vec4<u32>/g) ?? []).length).toBe(1);
    expect((bondMatch![1].match(/vec4<f32>/g) ?? []).length).toBe(7);

    // struct SimParams has 32 scalar fields (128 bytes)
    const paramsMatch = src.match(/struct\s+SimParams\s*\{([^}]+)\}/);
    expect(paramsMatch).not.toBeNull();
    expect((paramsMatch![1].match(/:\s*(u32|f32)\s*,/g) ?? []).length).toBe(32);

    // <= 8 storage bindings
    const storageBindings = src.match(/var<storage\b/g) ?? [];
    expect(storageBindings.length).toBeLessThanOrEqual(8);

    // No WGSL reserved words in code (strip line comments first)
    const codeOnly = src.replace(/\/\/[^\n]*/g, '');
    for (const kw of wgslReserved) {
      expect(codeOnly).not.toMatch(kw);
    }

    // Balanced braces & parens
    let braces = 0;
    let parens = 0;
    for (const ch of src) {
      if (ch === '{') braces++;
      else if (ch === '}') braces--;
      else if (ch === '(') parens++;
      else if (ch === ')') parens--;
      expect(braces).toBeGreaterThanOrEqual(0);
      expect(parens).toBeGreaterThanOrEqual(0);
    }
    expect(braces).toBe(0);
    expect(parens).toBe(0);
  });

  it('solve_avbd.wgsl and sleep.wgsl declare identical 128-byte struct Bond, propagate_bond_wake, and <= 8 storage bindings', () => {
    for (const key of ['solveAvbd', 'sleep'] as const) {
      const src = WGSL_SOURCES[key];
      const bondMatch = src.match(/struct\s+Bond\s*\{([^}]+)\}/);
      expect(bondMatch).not.toBeNull();
      expect((bondMatch![1].match(/vec4<u32>/g) ?? []).length).toBe(1);
      expect((bondMatch![1].match(/vec4<f32>/g) ?? []).length).toBe(7);

      const storageBindings = src.match(/var<storage\b/g) ?? [];
      expect(storageBindings.length).toBeLessThanOrEqual(8);

      const codeOnly = src.replace(/\/\/[^\n]*/g, '');
      for (const kw of wgslReserved) {
        expect(codeOnly).not.toMatch(kw);
      }
    }

    expect(WGSL_SOURCES.sleep).toMatch(
      /@compute\s+@workgroup_size\([^)]+\)\s+fn\s+propagate_bond_wake\b/,
    );
    expect(WGSL_SOURCES.solveAvbd).toMatch(/fn\s+hasActiveBondBetween\b/);
    expect(WGSL_SOURCES.solveAvbd).toMatch(/posScale\s*=\s*maxF\s*\/\s*fPosMag/);
  });
});
