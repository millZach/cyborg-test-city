import { expect, it, vi } from 'vitest';
import { OccludedBlastManager } from '../src/destruction/blast-wave.ts';
import { generateDistrictV2 } from '../src/destruction/district-v2.ts';
import { DeformableHeightfield } from '../src/physics/heightfield.ts';
import {
  BODY_STRIDE_FLOATS, B_POS_X, B_POS_Z, B_INV_MASS, B_SLEEP_TIMER,
  B_HALF_X, B_HALF_Z, B_FLAGS, BodyFlag,
} from '../src/physics/types.ts';
import { WorldV2 } from '../src/world/world-v2.ts';

it('discards rubble read back from the previous city after a reset', async () => {
  const district = generateDistrictV2(7);
  const terrain = new DeformableHeightfield();
  const bodies = new Float32Array(4 * BODY_STRIDE_FLOATS);
  const flags = new Uint32Array(bodies.buffer);
  for (let id = 0; id < 4; id++) {
    const offset = id * BODY_STRIDE_FLOATS;
    bodies[offset + B_POS_X] = id < 2 ? 0 : 0.2;
    bodies[offset + B_POS_Z] = id % 2 ? 1.3 : 0.4;
    bodies[offset + B_INV_MASS] = 1;
    bodies[offset + B_SLEEP_TIMER] = 9;
    bodies.fill(0.45, offset + B_HALF_X, offset + B_HALF_Z + 1);
    flags[offset + B_FLAGS] = BodyFlag.Sleeping | BodyFlag.Concrete;
  }

  let finishRead!: (data: Float32Array) => void;
  const read = new Promise<Float32Array>((resolve) => { finishRead = resolve; });
  const solver = {
    bodyCount: district.bodies.length + 500, bondCount: 0,
    readBodies: vi.fn(() => read), parkBodies: vi.fn(), reset: vi.fn(),
    uploadHeightfield: vi.fn(), addBonds: vi.fn(), wakeBox: vi.fn(),
  };
  const renderer = {
    sun: { clone: vi.fn() }, setBodyCount: vi.fn(), setDebrisCount: vi.fn(), syncHeightfield: vi.fn(),
    syncGlass: vi.fn(), syncRebar: vi.fn(), syncScars: vi.fn(), syncExplosionLights: vi.fn(),
    reflectionBuildings: { setBounds: vi.fn() }, clearKitFragments: vi.fn(), setChunkParents: vi.fn(),
    clearCutHalves: vi.fn(), syncMelt: vi.fn(), addCutHalves: vi.fn(), updateCutHalves: vi.fn(),
  };
  const debris = { reset: vi.fn(), setObstacles: vi.fn() };
  const fluid = { reset: vi.fn(), setObstacleBoxes: vi.fn() };
  const world = Reflect.construct(WorldV2 as unknown as new (...args: unknown[]) => WorldV2,
    [district, terrain, {}, renderer, solver, debris, fluid, new OccludedBlastManager(), true]);
  Reflect.set(world, 'autoCompactionCounter', 419);
  Reflect.get(world, 'scheduleAutoCompaction').call(world);
  expect(solver.readBodies).toHaveBeenCalledOnce();

  world.reset();
  finishRead(bodies);
  await new Promise(resolve => setTimeout(resolve, 0));
  expect(solver.parkBodies).not.toHaveBeenCalled();
  expect(terrain.sampleHeight(0, 0)).toBe(0);
});
