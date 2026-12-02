import { describe, expect, it } from 'vitest';
import {
  BODY_STRIDE_FLOATS,
  B_FLAGS,
  B_HALF_X,
  B_HALF_Y,
  B_HALF_Z,
  B_INV_MASS,
  B_POS_X,
  B_POS_Y,
  B_POS_Z,
  B_SHAPE_ID,
  B_SLEEP_TIMER,
  BodyFlag,
  FluidPuffKind,
  SHAPE_OBB,
  type DebrisObstacleBox,
  type Vec3,
} from '../src/physics/types.ts';
import { DeformableHeightfield } from '../src/physics/heightfield.ts';
import {
  BLAST_WAVE_MAX_RADIUS_MULT,
  DEFAULT_BLAST_WAVE_SPEED,
  MAX_EXPLOSION_LIGHTS,
  OccludedBlastManager,
  WALL_OCCLUSION_FACTOR,
  computeWallOcclusion,
} from '../src/destruction/blast-wave.ts';
import {
  compactBuriedRubble,
  compactionDirtyToWakeVolume,
} from '../src/destruction/compaction.ts';

function writeBodyRecord(
  buf: Float32Array,
  u32: Uint32Array,
  index: number,
  opts: {
    pos: Vec3;
    halfExtents?: Vec3;
    invMass?: number;
    sleepTimer?: number;
    flags?: number;
    shapeId?: number;
  },
): void {
  const off = index * BODY_STRIDE_FLOATS;
  buf[off + B_POS_X] = opts.pos[0];
  buf[off + B_POS_Y] = opts.pos[1];
  buf[off + B_POS_Z] = opts.pos[2];
  buf[off + B_INV_MASS] = opts.invMass ?? 1.0;
  buf[off + B_SLEEP_TIMER] = opts.sleepTimer ?? 0;
  u32[off + B_FLAGS] = (opts.flags ?? BodyFlag.None) >>> 0;
  const h = opts.halfExtents ?? [0.45, 0.45, 0.35];
  buf[off + B_HALF_X] = h[0];
  buf[off + B_HALF_Y] = h[1];
  buf[off + B_HALF_Z] = h[2];
  u32[off + B_SHAPE_ID] = (opts.shapeId ?? SHAPE_OBB) >>> 0;
}

describe('computeWallOcclusion', () => {
  const wall1: DebrisObstacleBox = {
    minX: 4.0,
    maxX: 4.6,
    minY: -6.0,
    maxY: 6.0,
    minZ: 0.0,
    maxZ: 12.0,
  };
  const wall2: DebrisObstacleBox = {
    minX: 9.0,
    maxX: 9.6,
    minY: -6.0,
    maxY: 6.0,
    minZ: 0.0,
    maxZ: 12.0,
  };
  const sideWall: DebrisObstacleBox = {
    minX: 4.0,
    maxX: 4.6,
    minY: 12.0,
    maxY: 20.0,
    minZ: 0.0,
    maxZ: 12.0,
  };

  it('returns 1.0 when line of sight is unobstructed', () => {
    expect(computeWallOcclusion([0, 0, 2], [12, 0, 2], [])).toBe(1.0);
    expect(computeWallOcclusion([0, 0, 2], [12, 0, 2], [sideWall])).toBe(1.0);
    // Wall is behind the target (at x=9..9.6, target at x=3)
    expect(computeWallOcclusion([0, 0, 2], [3, 0, 2], [wall1, wall2])).toBe(1.0);
  });

  it('attenuates by ~0.38 behind 1 solid concrete wall', () => {
    const t = computeWallOcclusion([0, 0, 2], [7, 0, 2], [wall1, wall2]);
    expect(t).toBeCloseTo(WALL_OCCLUSION_FACTOR, 4);
    expect(t).toBeCloseTo(0.38, 2);
  });

  it('attenuates by ~0.14 behind 2 solid concrete walls', () => {
    const t = computeWallOcclusion([0, 0, 2], [14, 0, 2], [wall1, wall2]);
    expect(t).toBeCloseTo(WALL_OCCLUSION_FACTOR * WALL_OCCLUSION_FACTOR, 4);
    expect(t).toBeCloseTo(0.1444, 2);
  });

  it('handles diagonal 3D rays and skips boxes containing origin or target (no self-occlusion)', () => {
    // Diagonal ray piercing wall1 only
    const diag = computeWallOcclusion([0, -2, 1], [8, 2, 5], [wall1, sideWall]);
    expect(diag).toBeCloseTo(0.38, 4);

    // Blast origin sitting inside/on wall1 does not self-occlude wall1
    expect(computeWallOcclusion([4.3, 0, 2], [7, 0, 2], [wall1])).toBe(1.0);
    expect(computeWallOcclusion([4.0, 0, 2], [7, 0, 2], [wall1])).toBe(1.0);

    // Blast origin inside wall1 still gets occluded by wall2 further along
    expect(computeWallOcclusion([4.3, 0, 2], [14, 0, 2], [wall1, wall2])).toBeCloseTo(0.38, 4);

    // Target mounted flush on wall1 does not self-occlude wall1
    expect(computeWallOcclusion([0, 0, 2], [4.0, 0, 2], [wall1])).toBe(1.0);
  });
});

describe('OccludedBlastManager', () => {
  it('steps expanding pressure rings cleanly across multiple frames with wall occlusion', () => {
    const mgr = new OccludedBlastManager();
    const wall: DebrisObstacleBox = {
      minX: 5.0,
      maxX: 5.5,
      minY: -5.0,
      maxY: 5.0,
      minZ: 0.0,
      maxZ: 10.0,
    };

    const res = mgr.triggerWave({
      center: [0, 0, 2],
      radius: 10,
      strength: 40,
      occluders: [wall],
      kind: 'blast',
    });

    expect(mgr.totalBlasts).toBe(1);
    expect(res.occludedCount).toBe(1);
    expect(res.fluidEmitters.length).toBeGreaterThanOrEqual(2);
    expect(res.fluidPuffs.length).toBeGreaterThanOrEqual(12);
    expect(res.fluidPuffs.some((p) => p.kind === FluidPuffKind.Fire)).toBe(true);
    expect(res.fluidPuffs.some((p) => p.kind === FluidPuffKind.Soot)).toBe(true);
    expect(res.fluidPuffs.some((p) => p.kind === FluidPuffKind.Dust)).toBe(true);
    expect(res.light.intensity).toBeGreaterThan(20);
    expect(res.light.duration).toBeGreaterThanOrEqual(0.8);
    expect(res.light.duration).toBeLessThanOrEqual(1.4);

    const maxR = 10 * BLAST_WAVE_MAX_RADIUS_MULT;
    const rings: Array<{ innerR: number; outerR: number; strength: number; openOcc: number; wallOcc: number }> = [];
    const dt = 1 / 60;

    let stepOut = { activeWaves: 1, activeLights: mgr.getActiveLights() };
    for (let f = 0; f < 40 && stepOut.activeWaves > 0; f++) {
      stepOut = mgr.step(dt, {
        onShockRing: (_center, innerR, outerR, strength, occlusionFn) => {
          rings.push({
            innerR,
            outerR,
            strength,
            openOcc: occlusionFn([0, 8, 2]),
            wallOcc: occlusionFn([10, 0, 2]),
          });
        },
      });
    }

    expect(stepOut.activeWaves).toBe(0);
    expect(rings.length).toBeGreaterThan(5);
    expect(rings[0].innerR).toBe(0);
    expect(rings[0].outerR).toBeCloseTo(DEFAULT_BLAST_WAVE_SPEED * dt, 4);
    expect(rings[rings.length - 1].outerR).toBeCloseTo(maxR, 4);

    // Rings are contiguous, strength decays monotonically, occlusion is accurate on every ring
    for (let i = 0; i < rings.length; i++) {
      expect(rings[i].openOcc).toBe(1.0);
      expect(rings[i].wallOcc).toBeCloseTo(0.38, 4);
      expect(rings[i].strength).toBeGreaterThan(0);
      if (i > 0) {
        expect(rings[i].innerR).toBeCloseTo(rings[i - 1].outerR, 5);
        expect(rings[i].strength).toBeLessThan(rings[i - 1].strength);
      }
    }
  });

  it('decays flickering dynamic explosion lights to 0 and caps active lights at 6', () => {
    const mgr = new OccludedBlastManager();

    const first = mgr.triggerWave({
      center: [2, -3, 1],
      radius: 8,
      strength: 35,
      occluders: [],
      kind: 'car',
    });

    expect(first.occludedCount).toBe(0);
    expect(first.fluidEmitters.some((e) => e.fire > 0.8 && e.soot > 0.8)).toBe(true);
    expect(mgr.getActiveLights().length).toBe(1);

    const initialIntensity = mgr.getActiveLights()[0].intensity;
    const intensities: number[] = [initialIntensity];

    // Step across 1.6 seconds (exceeds max 1.4 s duration)
    for (let i = 0; i < 96; i++) {
      const out = mgr.step(1 / 60);
      intensities.push(out.activeLights[0]?.intensity ?? 0);
    }

    // Light decayed all the way out
    expect(mgr.getActiveLights().length).toBe(0);
    expect(intensities[intensities.length - 1]).toBe(0);
    // Mid-life intensity is strictly between 0 and initial
    expect(intensities[30]).toBeGreaterThan(0);
    expect(intensities[30]).toBeLessThan(initialIntensity);

    // Cap active explosion lights at MAX_EXPLOSION_LIGHTS (6)
    for (let i = 0; i < 10; i++) {
      mgr.triggerWave({
        center: [i * 3, 0, 1],
        radius: 6,
        strength: 30,
        occluders: [],
      });
    }
    expect(mgr.getActiveLights().length).toBe(MAX_EXPLOSION_LIGHTS);
    expect(mgr.totalBlasts).toBe(11);

    mgr.reset();
    expect(mgr.totalBlasts).toBe(0);
    expect(mgr.getActiveLights().length).toBe(0);
  });
});

describe('compactBuriedRubble', () => {
  it('ignores awake, static, parked, car, prop, kinematic, freshly sleeping, isolated, and upper-floor bodies', () => {
    const hf = new DeformableHeightfield({ width: 128, height: 128, extent: 64 });
    const count = 12;
    const buf = new Float32Array(count * BODY_STRIDE_FLOATS);
    const u32 = new Uint32Array(buf.buffer, buf.byteOffset, buf.length);

    // Cluster of ineligible bodies all packed tightly around (0, 0, 0.4)
    // 0: awake dynamic concrete
    writeBodyRecord(buf, u32, 0, {
      pos: [0.0, 0.0, 0.4],
      sleepTimer: 10.0,
      flags: BodyFlag.Concrete,
    });
    // 1: static concrete (even with Sleeping flag set)
    writeBodyRecord(buf, u32, 1, {
      pos: [0.5, 0.0, 0.4],
      invMass: 0,
      sleepTimer: 10.0,
      flags: BodyFlag.Static | BodyFlag.Sleeping | BodyFlag.Concrete,
    });
    // 2: parked body
    writeBodyRecord(buf, u32, 2, {
      pos: [-0.5, 0.0, 0.4],
      sleepTimer: 10.0,
      flags: BodyFlag.Parked | BodyFlag.Sleeping | BodyFlag.Concrete,
    });
    // 3: car body
    writeBodyRecord(buf, u32, 3, {
      pos: [0.0, 0.5, 0.4],
      sleepTimer: 10.0,
      flags: BodyFlag.Car | BodyFlag.Sleeping,
    });
    // 4: street prop
    writeBodyRecord(buf, u32, 4, {
      pos: [0.0, -0.5, 0.4],
      sleepTimer: 10.0,
      flags: BodyFlag.Prop | BodyFlag.Sleeping,
    });
    // 5: kinematic body
    writeBodyRecord(buf, u32, 5, {
      pos: [0.5, 0.5, 0.4],
      sleepTimer: 10.0,
      flags: BodyFlag.Kinematic | BodyFlag.Sleeping,
    });
    // 6, 7, 8: freshly sleeping concrete cluster (sleepTimer < 4.5s)
    writeBodyRecord(buf, u32, 6, {
      pos: [10.0, 0.0, 0.4],
      sleepTimer: 2.0,
      flags: BodyFlag.Sleeping | BodyFlag.Concrete,
    });
    writeBodyRecord(buf, u32, 7, {
      pos: [10.6, 0.0, 0.4],
      sleepTimer: 3.5,
      flags: BodyFlag.Sleeping | BodyFlag.Concrete,
    });
    writeBodyRecord(buf, u32, 8, {
      pos: [10.3, 0.5, 0.9],
      sleepTimer: 4.4,
      flags: BodyFlag.Sleeping | BodyFlag.Concrete,
    });
    // 9: isolated lone sleeping concrete chunk on empty road (0 neighbors)
    writeBodyRecord(buf, u32, 9, {
      pos: [-25.0, -25.0, 0.4],
      sleepTimer: 8.0,
      flags: BodyFlag.Sleeping | BodyFlag.Concrete,
    });
    // 10, 11: sleeping rubble resting high on an upper storey slab (z = 12 m >> 3.5 m)
    writeBodyRecord(buf, u32, 10, {
      pos: [25.0, 25.0, 12.0],
      sleepTimer: 8.0,
      flags: BodyFlag.Sleeping | BodyFlag.Concrete,
    });
    writeBodyRecord(buf, u32, 11, {
      pos: [25.5, 25.0, 12.0],
      sleepTimer: 8.0,
      flags: BodyFlag.Sleeping | BodyFlag.Concrete,
    });

    const res = compactBuriedRubble(buf, count, hf);
    expect(res.compactedCount).toBe(0);
    expect(res.compactedBodyIds).toEqual([]);
    expect(res.dirtyBounds).toBeNull();
    expect(res.maxMoundZ).toBe(0);
    expect(res.volumeAddedM3).toBe(0);
    expect(hf.version).toBe(0);
  });

  it('compacts deeply buried sleeping concrete chunks into a raised heightfield mound', () => {
    const hf = new DeformableHeightfield({ width: 128, height: 128, extent: 64 });
    const count = 20;
    const buf = new Float32Array(count * BODY_STRIDE_FLOATS);
    const u32 = new Uint32Array(buf.buffer, buf.byteOffset, buf.length);

    // Build a dense 2-layer pile of 16 sleeping concrete/fractured chunks around (6, -4)
    let id = 0;
    for (let layer = 0; layer < 2; layer++) {
      for (let gx = 0; gx < 4; gx++) {
        for (let gy = 0; gy < 2; gy++) {
          const isVoronoi = (id & 1) === 1;
          writeBodyRecord(buf, u32, id, {
            pos: [5.0 + gx * 0.75, -4.5 + gy * 0.85, 0.35 + layer * 0.75],
            halfExtents: isVoronoi ? [0.48, 0.48, 0.48] : [0.55, 0.45, 0.32],
            invMass: 0.5,
            sleepTimer: 6.2 + layer * 0.5,
            flags:
              BodyFlag.Sleeping |
              BodyFlag.Concrete |
              (isVoronoi ? BodyFlag.FracturedChunk : BodyFlag.None),
            shapeId: isVoronoi ? 3 : SHAPE_OBB,
          });
          id++;
        }
      }
    }

    // Add 4 excluded/non-rubble bodies nearby to ensure they are untouched
    writeBodyRecord(buf, u32, 16, {
      pos: [6.0, -4.0, 0.4],
      sleepTimer: 10,
      flags: BodyFlag.Sleeping | BodyFlag.Car,
    });
    writeBodyRecord(buf, u32, 17, {
      pos: [6.0, -4.0, 0.4],
      sleepTimer: 10,
      flags: BodyFlag.Sleeping | BodyFlag.Prop,
    });
    writeBodyRecord(buf, u32, 18, {
      pos: [6.0, -4.0, 0.4],
      sleepTimer: 10,
      flags: BodyFlag.Sleeping | BodyFlag.Concrete,
    });
    writeBodyRecord(buf, u32, 19, {
      pos: [6.0, -4.0, 0.4],
      sleepTimer: 2.0, // too fresh
      flags: BodyFlag.Sleeping | BodyFlag.Concrete,
    });

    const res = compactBuriedRubble(buf, count, hf, {
      excludeBodyIds: new Set([18]),
    });

    // The exposed upper layer must stay in the solver and remain visible.
    expect([...res.compactedBodyIds].sort((a, b) => a - b)).toEqual([0, 1, 2, 3, 4, 5, 6, 7]);
    expect(res.compactedBodyIds).not.toContain(16);
    expect(res.compactedBodyIds).not.toContain(17);
    expect(res.compactedBodyIds).not.toContain(18);
    expect(res.compactedBodyIds).not.toContain(19);

    expect(res.maxMoundZ).toBeGreaterThan(0.15);
    expect(res.volumeAddedM3).toBeGreaterThan(0);
    expect(res.dirtyBounds).not.toBeNull();
    expect(hf.version).toBeGreaterThan(0);

    const [minX, minY, maxX, maxY] = res.dirtyBounds!;
    expect(minX).toBeLessThan(5.0);
    expect(maxX).toBeGreaterThan(7.25);
    expect(minY).toBeLessThan(-4.5);
    expect(maxY).toBeGreaterThan(-3.65);

    // Heightfield actually rose into a climbable mound at the pile center
    expect(hf.sampleHeight(6.1, -4.1)).toBeGreaterThan(0.15);
    // Distant street remains completely flat
    expect(hf.sampleHeight(-30, 30)).toBe(0);

    // Wake volume helper wraps dirtyBounds cleanly
    const wake = compactionDirtyToWakeVolume(res.dirtyBounds!, res.maxMoundZ);
    expect(wake.minX).toBeLessThan(minX);
    expect(wake.maxX).toBeGreaterThan(maxX);
    expect(wake.maxZ).toBeGreaterThan(res.maxMoundZ);
  });

  it('caps compacted chunks per pass and compacts deepest/lowest chunks first', () => {
    const hf = new DeformableHeightfield({ width: 128, height: 128, extent: 64 });
    const count = 12;
    const buf = new Float32Array(count * BODY_STRIDE_FLOATS);
    const u32 = new Uint32Array(buf.buffer, buf.byteOffset, buf.length);

    // 6 bottom chunks (ids 0..5 at z = 0.3) and 6 upper chunks (ids 6..11 at z = 1.6)
    for (let i = 0; i < 6; i++) {
      writeBodyRecord(buf, u32, i, {
        pos: [(i % 3) * 0.7, Math.floor(i / 3) * 0.7, 0.3],
        sleepTimer: 6.0,
        flags: BodyFlag.Sleeping | BodyFlag.Concrete,
      });
    }
    for (let i = 6; i < 12; i++) {
      const k = i - 6;
      writeBodyRecord(buf, u32, i, {
        pos: [(k % 3) * 0.7, Math.floor(k / 3) * 0.7, 1.6],
        sleepTimer: 6.0,
        flags: BodyFlag.Sleeping | BodyFlag.Concrete,
      });
    }

    const res = compactBuriedRubble(buf, count, hf, { maxCompactedPerPass: 6 });
    expect(res.compactedCount).toBe(6);
    // All 6 bottom-layer chunks should be selected before the upper-layer chunks
    expect([...res.compactedBodyIds].sort((a, b) => a - b)).toEqual([0, 1, 2, 3, 4, 5]);
  });
});
