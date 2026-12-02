import { describe, expect, it } from 'vitest';
import {
  DISTRICT_V2_HEIGHTFIELD_RES,
  DISTRICT_V2_MAX_BODIES,
  DISTRICT_V2_MAX_BONDS,
  generateDistrictV2,
} from '../src/destruction/district-v2.ts';
import {
  BODY_STRIDE_BYTES,
  BODY_STRIDE_FLOATS,
  BOND_STRIDE_BYTES,
  B_ANG_X,
  B_ANG_Y,
  B_ANG_Z,
  B_FRICTION,
  B_HALF_X,
  B_HALF_Y,
  B_HALF_Z,
  B_INV_I_X,
  B_INV_I_Y,
  B_INV_I_Z,
  B_INV_MASS,
  B_POS_X,
  B_POS_Y,
  B_POS_Z,
  B_PREV_POS_X,
  B_PREV_POS_Y,
  B_PREV_POS_Z,
  B_PREV_QUAT_W,
  B_PREV_QUAT_X,
  B_PREV_QUAT_Y,
  B_PREV_QUAT_Z,
  B_QUAT_W,
  B_QUAT_X,
  B_QUAT_Y,
  B_QUAT_Z,
  B_RESTITUTION,
  B_SLEEP_TIMER,
  B_VEL_X,
  B_VEL_Y,
  B_VEL_Z,
  BodyFlag,
  MAX_BODY_BONDS,
  SHAPE_OBB,
} from '../src/physics/types.ts';
import {
  CONTACT_STRIDE_BYTES,
  GpuAvbdSolver,
  HASH_TABLE_SIZE,
  KINEMATIC_PARKED_POS,
  MAX_CELL_BODIES,
  MAX_CONTACTS_CAP,
  MAX_STORAGE_BUFFER_BINDING_SIZE,
  WGSL_SOURCES,
  computeSolverBufferLayout,
  f32ToU32Bits,
  packKinematicProxy,
  unpackBodyFlags,
  unpackBodyShapeId,
} from '../src/physics/gpu/avbd-solver.ts';
import { buildHullLibrary } from '../src/physics/shapes.ts';
import { DeformableHeightfield } from '../src/physics/heightfield.ts';

function ensureWebGpuGlobals(): void {
  const g = globalThis as Record<string, unknown>;
  if (!g.GPUBufferUsage) {
    g.GPUBufferUsage = {
      MAP_READ: 1,
      MAP_WRITE: 2,
      COPY_SRC: 4,
      COPY_DST: 8,
      INDEX: 16,
      VERTEX: 32,
      UNIFORM: 64,
      STORAGE: 128,
      INDIRECT: 256,
      QUERY_RESOLVE: 512,
    };
  } else {
    const u = g.GPUBufferUsage as Record<string, number>;
    if (u.INDIRECT === undefined) u.INDIRECT = 256;
    if (u.QUERY_RESOLVE === undefined) u.QUERY_RESOLVE = 512;
  }
  if (!g.GPUShaderStage) {
    g.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
  }
  if (!g.GPUMapMode) {
    g.GPUMapMode = { READ: 1, WRITE: 2 };
  }
}

describe('Zero-Lag Kinematic Player Proxy Packing (packKinematicProxy)', () => {
  it('packs an active kinematic proxy into an exact 128-byte Body record with prevPos = pos - vel * dt', () => {
    const buf = new Float32Array(BODY_STRIDE_FLOATS * 2);
    const off = BODY_STRIDE_FLOATS;
    const dt = 1 / 60;

    packKinematicProxy([12.5, -18.25, 4.75], [30.0, -12.0, 6.0], 0.65, true, buf, off, dt);

    expect(buf[off + B_POS_X]).toBeCloseTo(12.5, 5);
    expect(buf[off + B_POS_Y]).toBeCloseTo(-18.25, 5);
    expect(buf[off + B_POS_Z]).toBeCloseTo(4.75, 5);
    expect(buf[off + B_INV_MASS]).toBe(0);

    expect(buf[off + B_QUAT_X]).toBe(0);
    expect(buf[off + B_QUAT_Y]).toBe(0);
    expect(buf[off + B_QUAT_Z]).toBe(0);
    expect(buf[off + B_QUAT_W]).toBe(1);

    expect(buf[off + B_VEL_X]).toBeCloseTo(30.0, 5);
    expect(buf[off + B_VEL_Y]).toBeCloseTo(-12.0, 5);
    expect(buf[off + B_VEL_Z]).toBeCloseTo(6.0, 5);
    expect(buf[off + B_SLEEP_TIMER]).toBe(0);

    expect(buf[off + B_ANG_X]).toBe(0);
    expect(buf[off + B_ANG_Y]).toBe(0);
    expect(buf[off + B_ANG_Z]).toBe(0);

    const flags = unpackBodyFlags(buf, off);
    expect(flags).toBe(BodyFlag.Kinematic);
    expect(flags & BodyFlag.Kinematic).toBe(BodyFlag.Kinematic);
    expect(flags & BodyFlag.Parked).toBe(0);
    expect(flags & BodyFlag.Sleeping).toBe(0);
    expect(flags & BodyFlag.Static).toBe(0);

    expect(buf[off + B_INV_I_X]).toBe(0);
    expect(buf[off + B_INV_I_Y]).toBe(0);
    expect(buf[off + B_INV_I_Z]).toBe(0);
    expect(buf[off + B_FRICTION]).toBeGreaterThan(0);

    expect(buf[off + B_HALF_X]).toBeCloseTo(0.65, 5);
    expect(buf[off + B_HALF_Y]).toBeCloseTo(0.65, 5);
    expect(buf[off + B_HALF_Z]).toBeCloseTo(0.65, 5);
    expect(unpackBodyShapeId(buf, off)).toBe(SHAPE_OBB);

    expect(buf[off + B_PREV_POS_X]).toBeCloseTo(12.5 - 30.0 * dt, 5);
    expect(buf[off + B_PREV_POS_Y]).toBeCloseTo(-18.25 - -12.0 * dt, 5);
    expect(buf[off + B_PREV_POS_Z]).toBeCloseTo(4.75 - 6.0 * dt, 5);
    expect(buf[off + B_RESTITUTION]).toBeGreaterThanOrEqual(0);

    expect(buf[off + B_PREV_QUAT_X]).toBe(0);
    expect(buf[off + B_PREV_QUAT_Y]).toBe(0);
    expect(buf[off + B_PREV_QUAT_Z]).toBe(0);
    expect(buf[off + B_PREV_QUAT_W]).toBe(1);
  });

  it('parks an inactive kinematic proxy out-of-bounds with Kinematic | Static | Parked and tiny half-extents', () => {
    const buf = new Float32Array(BODY_STRIDE_FLOATS);
    packKinematicProxy([10, 20, 30], [50, 0, 0], 1.2, false, buf, 0);

    expect(buf[B_POS_X]).toBe(KINEMATIC_PARKED_POS[0]);
    expect(buf[B_POS_Y]).toBe(KINEMATIC_PARKED_POS[1]);
    expect(buf[B_POS_Z]).toBe(KINEMATIC_PARKED_POS[2]);
    expect(buf[B_INV_MASS]).toBe(0);

    expect(buf[B_VEL_X]).toBe(0);
    expect(buf[B_VEL_Y]).toBe(0);
    expect(buf[B_VEL_Z]).toBe(0);

    const flags = unpackBodyFlags(buf, 0);
    expect(flags).toBe((BodyFlag.Kinematic | BodyFlag.Static | BodyFlag.Parked) >>> 0);
    expect(flags & BodyFlag.Kinematic).toBe(BodyFlag.Kinematic);
    expect(flags & BodyFlag.Static).toBe(BodyFlag.Static);
    expect(flags & BodyFlag.Parked).toBe(BodyFlag.Parked);
    expect(flags & BodyFlag.Sleeping).toBe(0);

    expect(buf[B_HALF_X]).toBeCloseTo(0.01, 5);
    expect(buf[B_HALF_Y]).toBeCloseTo(0.01, 5);
    expect(buf[B_HALF_Z]).toBeCloseTo(0.01, 5);
    expect(unpackBodyShapeId(buf, 0)).toBe(SHAPE_OBB);

    expect(buf[B_PREV_POS_X]).toBe(KINEMATIC_PARKED_POS[0]);
    expect(buf[B_PREV_POS_Y]).toBe(KINEMATIC_PARKED_POS[1]);
    expect(buf[B_PREV_POS_Z]).toBe(KINEMATIC_PARKED_POS[2]);
  });
});

describe('Full-City Scale Buffer Sizing (the 5x5 city: maxBodies = 40960, maxBonds = 65536)', () => {
  const CITY_MAX_BODIES = DISTRICT_V2_MAX_BODIES;
  const CITY_MAX_BONDS = DISTRICT_V2_MAX_BONDS;
  const SIXTY_FOUR_MIB = 64 * 1024 * 1024;

  it('keeps every GPU buffer well below WebGPU 128 MiB maxStorageBufferBindingSize and total VRAM < 64 MiB', () => {
    const layout = computeSolverBufferLayout({
      maxBodies: CITY_MAX_BODIES,
      maxBonds: CITY_MAX_BONDS,
      substeps: 4,
      heightfieldBytes: DISTRICT_V2_HEIGHTFIELD_RES * DISTRICT_V2_HEIGHTFIELD_RES * 4,
    });

    expect(layout.maxContacts).toBe(MAX_CONTACTS_CAP);
    expect(layout.buffers['avbd-bodies']).toBe(CITY_MAX_BODIES * BODY_STRIDE_BYTES);
    expect(layout.buffers['avbd-bonds']).toBe(CITY_MAX_BONDS * BOND_STRIDE_BYTES);
    expect(layout.buffers['avbd-contacts']).toBe(MAX_CONTACTS_CAP * CONTACT_STRIDE_BYTES);
    expect(layout.buffers['avbd-bond-incidence']).toBe(CITY_MAX_BODIES * (1 + MAX_BODY_BONDS) * 4);
    expect(layout.buffers['avbd-hash-grid']).toBe(HASH_TABLE_SIZE * (1 + MAX_CELL_BODIES) * 4);

    for (const [, byteSize] of Object.entries(layout.buffers)) {
      expect(byteSize).toBeGreaterThan(0);
      expect(byteSize).toBeLessThan(MAX_STORAGE_BUFFER_BINDING_SIZE);
    }

    expect(layout.maxSingleBufferBytes).toBe(MAX_CONTACTS_CAP * CONTACT_STRIDE_BYTES);
    expect(layout.maxSingleBufferBytes).toBeLessThan(MAX_STORAGE_BUFFER_BINDING_SIZE);
    expect(layout.totalBytes).toBeLessThan(SIXTY_FOUR_MIB);
  });

  it('holds the whole standing 5x5 city with room for its destruction', () => {
    expect(CITY_MAX_BODIES).toBe(40960);
    expect(CITY_MAX_BONDS).toBe(81920);
    const city = generateDistrictV2(7);
    // bonds are only uploaded at load and reset: the standing set must fit with margin (the
    // Downtown shapes with their height back: 57,714 bonds, 70%; nothing adds to them at run time)
    expect(city.bonds.length).toBeLessThan(CITY_MAX_BONDS * 0.8);
    // bodies grow with every chunk and fragment: room for the measured in-turn heavy session's
    // growth (up to 7,700 in two runs, tools/worst-case.mjs heavy) and the ground breaks' 2,500 headroom
    expect(CITY_MAX_BODIES - city.bodies.length).toBeGreaterThan(7700 + 2500);
    // the broadphase table's load per bucket, against the 3x3 core's (9,436 bodies in 65,536 buckets):
    // at 1.4 times it, the in-turn heavy session on this city held 60 fps (shapes-polish.result.md)
    expect(city.bodies.length / HASH_TABLE_SIZE).toBeLessThan((9436 / 65536) * 1.45);
  });

  it('constructs GpuAvbdSolver at full-city scale, tracks VRAM accurately, writes 128B kinematic proxy, and reuses readBodies staging buffer', async () => {
    ensureWebGpuGlobals();

    const createdBuffers: Array<{ label: string; size: number; destroyed: boolean }> = [];
    const bodyWrites: Array<{ byteOffset: number; byteLength: number }> = [];
    const bodyShadow = new Uint8Array(16 * BODY_STRIDE_BYTES);
    let blastDispatches = 0;

    const device = {
      features: new Set<string>(),
      createBuffer: (desc: GPUBufferDescriptor) => {
        const rec = { label: desc.label ?? '', size: desc.size, destroyed: false };
        createdBuffers.push(rec);
        const backing = desc.label === 'avbd-read-bodies-staging' ? new ArrayBuffer(desc.size) : null;
        return {
          label: rec.label,
          size: rec.size,
          _backing: backing,
          mapAsync: async () => {},
          getMappedRange: (offset = 0, size?: number) => {
            if (!backing) return new ArrayBuffer(0);
            return size !== undefined ? backing.slice(offset, offset + size) : backing;
          },
          unmap: () => {},
          destroy: () => {
            rec.destroyed = true;
          },
        };
      },
      createShaderModule: () => ({}),
      createBindGroupLayout: () => ({}),
      createPipelineLayout: () => ({}),
      createComputePipeline: (desc: GPUComputePipelineDescriptor) => ({ label: desc.label ?? '' }),
      createBindGroup: () => ({}),
      createCommandEncoder: () => ({
        beginComputePass: () => {
          let currentPipe = '';
          return {
            setPipeline: (p: { label?: string }) => {
              currentPipe = p.label ?? '';
            },
            setBindGroup: () => {},
            dispatchWorkgroups: () => {
              if (currentPipe === 'apply_blast') blastDispatches++;
            },
            end: () => {},
          };
        },
        copyBufferToBuffer: (
          _src: unknown,
          srcOffset: number,
          dst: { _backing?: ArrayBuffer | null },
          dstOffset: number,
          size: number,
        ) => {
          if (dst._backing && srcOffset + size <= bodyShadow.byteLength) {
            new Uint8Array(dst._backing, dstOffset, size).set(
              bodyShadow.subarray(srcOffset, srcOffset + size),
            );
          }
        },
        finish: () => ({}),
      }),
      queue: {
        writeBuffer: (buf: { label?: string }, byteOffset: number, data: ArrayBufferView | ArrayBuffer) => {
          if (buf.label === 'avbd-bodies') {
            bodyWrites.push({ byteOffset, byteLength: data.byteLength });
            const src = ArrayBuffer.isView(data)
              ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
              : new Uint8Array(data);
            if (byteOffset + src.byteLength <= bodyShadow.byteLength) {
              bodyShadow.set(src, byteOffset);
            }
          }
        },
        submit: () => {},
      },
    } as unknown as GPUDevice;

    const hulls = buildHullLibrary(12, 42);
    const hf = new DeformableHeightfield({ width: 256, height: 256, extent: 112 });
    const solver = new GpuAvbdSolver({
      device,
      hulls,
      heightfield: hf,
      config: { maxBodies: CITY_MAX_BODIES, maxBonds: CITY_MAX_BONDS },
    });

    // Every created buffer strictly below 128 MiB
    expect(createdBuffers.length).toBeGreaterThanOrEqual(15);
    let actualAllocatedSum = 0;
    for (const b of createdBuffers) {
      expect(b.size).toBeLessThan(MAX_STORAGE_BUFFER_BINDING_SIZE);
      actualAllocatedSum += b.size;
    }

    expect(solver.getMemoryUsageBytes()).toBe(actualAllocatedSum);
    expect(solver.getMemoryUsageBytes()).toBeLessThan(SIXTY_FOUR_MIB);

    // Reserve body 0 as kinematic proxy + body 1 as dynamic rubble
    solver.addBodies([
      {
        pos: [0, 0, -5000],
        halfExtents: [0.01, 0.01, 0.01],
        mass: 0,
        flags: BodyFlag.Kinematic | BodyFlag.Parked,
      },
      {
        pos: [4, 2, 1],
        halfExtents: [0.4, 0.4, 0.4],
        mass: 2.0,
        flags: BodyFlag.Concrete | BodyFlag.Sleeping,
      },
    ]);

    // Update kinematic proxy active -> single 128-byte write at offset 0
    bodyWrites.length = 0;
    solver.updateKinematicProxy(0, [3.5, 2.0, 1.0], [18.0, 0.0, 0.0], 0.6, true);
    expect(bodyWrites).toEqual([{ byteOffset: 0, byteLength: BODY_STRIDE_BYTES }]);

    const f32 = new Float32Array(bodyShadow.buffer);
    expect(f32[B_POS_X]).toBeCloseTo(3.5, 5);
    expect(f32[B_VEL_X]).toBeCloseTo(18.0, 5);
    expect(f32[B_INV_MASS]).toBe(0);
    expect(f32[B_HALF_X]).toBeCloseTo(0.6, 5);
    expect(f32[B_PREV_POS_X]).toBeCloseTo(3.5 - 18.0 / 60, 5);
    expect(f32ToU32Bits(f32[15])).toBe(BodyFlag.Kinematic);

    // Out-of-bounds proxy indices are ignored safely
    bodyWrites.length = 0;
    solver.updateKinematicProxy(-1, [0, 0, 0], [0, 0, 0], 0.5, true);
    solver.updateKinematicProxy(999, [0, 0, 0], [0, 0, 0], 0.5, true);
    expect(bodyWrites.length).toBe(0);

    // Repeated readBodies / readBodyVelocitiesAndPositions reuses a single staging buffer
    const read1 = await solver.readBodies(2);
    const read2 = await solver.readBodyVelocitiesAndPositions(2);
    expect(read1.length).toBe(2 * BODY_STRIDE_FLOATS);
    expect(read2.length).toBe(2 * BODY_STRIDE_FLOATS);
    expect(read2[B_POS_X]).toBeCloseTo(3.5, 5);
    expect(read2[BODY_STRIDE_FLOATS + B_POS_X]).toBeCloseTo(4.0, 5);
    const stagingBuffers = createdBuffers.filter((b) => b.label === 'avbd-read-bodies-staging');
    expect(stagingBuffers.length).toBe(1);

    // Deactivate kinematic proxy -> single 128-byte parked write
    bodyWrites.length = 0;
    solver.updateKinematicProxy(0, [3.5, 2.0, 1.0], [18.0, 0.0, 0.0], 0.6, false);
    expect(bodyWrites).toEqual([{ byteOffset: 0, byteLength: BODY_STRIDE_BYTES }]);
    expect(f32[B_POS_X]).toBe(KINEMATIC_PARKED_POS[0]);
    expect(f32ToU32Bits(f32[15])).toBe((BodyFlag.Kinematic | BodyFlag.Static | BodyFlag.Parked) >>> 0);

    // applyKinematicScatter skips slow movement and dispatches blast when fast
    solver.applyKinematicScatter([0, 0, 1], [0.1, 0, 0], 1.5);
    expect(blastDispatches).toBe(0);
    solver.applyKinematicScatter([0, 0, 1], [20, 0, 0], 1.5);
    expect(blastDispatches).toBe(1);

    // Destroy releases staging buffer too
    solver.destroy();
    expect(stagingBuffers[0].destroyed).toBe(true);
  });
});

describe('narrowphase.wgsl Kinematic Collision, Wake Propagation & WGSL Safety', () => {
  const wgslReserved = [
    /\bmeta\b/,
    /\byield\b/,
    /\bself\b/,
    /\bstatic\b/,
    /\btarget\b/,
    /\bfilter\b/,
    /\busing\b/,
    /\bref\b/,
    /\bbox\b/,
  ];

  it('handles FLAG_KINEMATIC without skipping kinematic-vs-sleeping dynamic pairs and wakes dynamic bodies on hit', () => {
    const src = WGSL_SOURCES.narrowphase;

    // Defines Kinematic & Parked flag constants and helpers
    expect(src).toMatch(/const\s+FLAG_KINEMATIC\s*:\s*u32\s*=\s*16u\s*;/);
    expect(src).toMatch(/const\s+FLAG_PARKED\s*:\s*u32\s*=\s*2048u\s*;/);
    expect(src).toMatch(/fn\s+isBodyKinematic\b/);
    expect(src).toMatch(/fn\s+isBodyParked\b/);

    // Active kinematic vs dynamic pair bypasses static/sleeping pair skip while still skipping static-static
    expect(src).toMatch(/let\s+kinDynPair\s*=\s*\(kinI\s*&&\s*!staticJ\)\s*\|\|\s*\(kinJ\s*&&\s*!staticI\)\s*;/);
    expect(src).toMatch(/if\s*\(asleepOrStaticI\s*&&\s*asleepOrStaticJ\s*&&\s*!kinDynPair\)/);

    // Ensures dynamic body is bodyA when paired with kinematic B (normal points B -> A)
    expect(src).toMatch(/if\s*\(!staticI\s*&&\s*\(!isBodySleeping\(bI\)\s*\|\|\s*kinJ\)\)/);

    // Transfers kinematic approach velocity into positional depenetration
    expect(src).toMatch(/if\s*\(isBodyKinematic\(bB\)\)/);
    expect(src).toMatch(/dot\(bB\.vel_sleep\.xyz,\s*normal\)/);

    // Sets wake flag in contactAux on kinematic hit (sleeping or moving kinematic body)
    expect(src).toMatch(/atomicOr\(&contactAux\[AUX_HEADER_SIZE\s*\+\s*params\.maxBodies\s*\+\s*j\],\s*1u\)/);
    expect(src).toMatch(/atomicOr\(&contactAux\[AUX_HEADER_SIZE\s*\+\s*params\.maxBodies\s*\+\s*i\],\s*1u\)/);
  });

  it('has zero WGSL reserved keywords, zero struct select(), <= 8 storage bindings, and compatible broadphase/solve shaders', () => {
    const src = WGSL_SOURCES.narrowphase;

    const storageBindings = src.match(/var<storage\b/g) ?? [];
    expect(storageBindings.length).toBeLessThanOrEqual(8);

    const codeOnly = src.replace(/\/\/[^\n]*/g, '');
    for (const kw of wgslReserved) {
      expect(codeOnly).not.toMatch(kw);
    }

    const selectCalls = codeOnly.match(/\bselect\s*\([^;]+/g) ?? [];
    for (const call of selectCalls) {
      expect(call).not.toMatch(/\b(Body|BodyAabb|Contact|Poly8|SimParams)\b/);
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

    // Confirm broadphase inserts non-parked kinematic bodies and solve_avbd copies static/kinematic poses into poseState
    expect(WGSL_SOURCES.broadphase).toMatch(/FLAG_PARKED\s*:\s*u32\s*=\s*2048u/);
    expect(WGSL_SOURCES.solveAvbd).toMatch(/poseState\[i\]\s*=\s*staticPose/);
  });
});
