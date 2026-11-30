import {
  BodyFlag,
  SHAPE_OBB,
  type BodySpawn,
  type DynamicBodyPatch,
  type FracturePieceResult,
  type RebarSegment,
  type ThermalScar,
  type Vec3,
} from '../physics/types.ts';
import type { HeroBuildingSim } from './hero-building.ts';
import type { RebarCageStore } from './rebar.ts';

// Fracture hulls are irregular. Allow clearance for chipped edges at the original joint.
const JOINT_GAP = 0.18;
const EXPOSED_DOWEL_LENGTH = 0.85;

interface AttachedChunk {
  index: number;
  body: BodySpawn;
  anchors: number[];
}

function touches(a: BodySpawn, b: BodySpawn): boolean {
  for (let axis = 0; axis < 3; axis++) {
    if (Math.abs(a.pos[axis] - b.pos[axis]) > a.halfExtents[axis] + b.halfExtents[axis] + JOINT_GAP) {
      return false;
    }
  }
  return true;
}

function intersectsChunk(a: Vec3, b: Vec3, chunk: BodySpawn): boolean {
  let start = 0;
  let end = 1;
  for (let axis = 0; axis < 3; axis++) {
    const lo = chunk.pos[axis] - chunk.halfExtents[axis];
    const hi = chunk.pos[axis] + chunk.halfExtents[axis];
    const delta = b[axis] - a[axis];
    if (Math.abs(delta) < 1e-6) {
      if (a[axis] < lo || a[axis] > hi) return false;
      continue;
    }
    const t0 = (lo - a[axis]) / delta;
    const t1 = (hi - a[axis]) / delta;
    start = Math.max(start, Math.min(t0, t1));
    end = Math.min(end, Math.max(t0, t1));
    if (start > end) return false;
  }
  return true;
}

function rodTouchesChunk(rod: RebarSegment, body: BodySpawn): boolean {
  const mid: Vec3 = [
    0.5 * (rod.a[0] + rod.b[0]) + rod.bendOffset[0],
    0.5 * (rod.a[1] + rod.b[1]) + rod.bendOffset[1],
    0.5 * (rod.a[2] + rod.b[2]) + rod.bendOffset[2],
  ];
  return intersectsChunk(rod.a, mid, body) || intersectsChunk(mid, rod.b, body);
}

/** A torn rod can stay embedded across its original joint to neighboring reinforcement. */
function rebarAtJoint(rod: RebarSegment, tip: Vec3, other: Vec3, concrete: BodySpawn): RebarSegment | undefined {
  const axis = tip.findIndex((v, i) => v !== other[i]);
  if (axis < 0) return;
  for (let i = 0; i < 3; i++) {
    if (i !== axis && Math.abs(tip[i] - concrete.pos[i]) > concrete.halfExtents[i]) return;
  }
  const sign = Math.sign(tip[axis] - other[axis]);
  const centerAlongRod = sign * (concrete.pos[axis] - tip[axis]);
  const near = Math.max(0, centerAlongRod - concrete.halfExtents[axis]);
  const far = centerAlongRod + concrete.halfExtents[axis];
  if (near > JOINT_GAP || far <= near) return;

  const embedded: Vec3 = [...tip];
  embedded[axis] += sign * Math.min(near + 0.04, (near + far) * 0.5);
  const torn: Vec3 = [...tip];
  torn[axis] -= sign * Math.min(EXPOSED_DOWEL_LENGTH, Math.abs(tip[axis] - other[axis]));
  const [bx, by, bz] = rod.bendOffset;
  return { ...rod, a: embedded, b: torn, bendOffset: [bx * 0.35, by * 0.35, bz * 0.35] };
}

/**
 * One half of a member the beams have cut (destruction/melt-cut.ts): a body of its own, Static while
 * it is held. `body` is the spawn, kept current by the cutter (its pose sags, its size shrinks as the
 * kerf opens). `released` is set once it has been let go, with `vel` and `angVel`.
 */
export interface CutHalfHold {
  index: number;
  body: BodySpawn;
  anchors: number[];
  released: boolean;
  vel: Vec3;
  angVel: Vec3;
}

/** The two halves of one cut member. Until it has melted through they hold each other up. */
export interface CutHold {
  halves: CutHalfHold[];
  joined: boolean;
}

/** Static beam fragments inherit the actual nearby joints of their replaced host. */
export class FractureAttachments {
  private readonly byBuilding = new Map<HeroBuildingSim, Map<number, AttachedChunk[]>>();
  private readonly cutsByBuilding = new Map<HeroBuildingSim, Map<number, CutHold>>();

  supportsScar(sim: HeroBuildingSim, scar: ThermalScar): boolean {
    if (scar.piece === undefined || sim.standing[scar.piece] === 1) return true;
    if (this.cutsByBuilding.get(sim)?.get(scar.piece)?.halves.some((h) => !h.released)) return true;
    return this.byBuilding.get(sim)?.get(scar.piece)?.some(({ body }) =>
      scar.pos.every((value, axis) => Math.abs(value - body.pos[axis]) <= body.halfExtents[axis] + scar.radius),
    ) ?? false;
  }
  version = 0;

  /**
   * The beams have split `host` into two bodies (`halves`, in the solver at `indices`): each is held
   * by the standing pieces its host was joined to and that it touches, and, while `joined`, by the
   * other half. releaseUnsupported lets a half go once nothing holds it.
   */
  trackCut(sim: HeroBuildingSim, host: number, halves: readonly { index: number; body: BodySpawn }[]): CutHold {
    const { bodies, bonds, bodyToBonds } = sim.data;
    const neighbors = bodyToBonds[host].map((id) => {
      const bond = bonds[id];
      return bond.bodyA === host ? bond.bodyB : bond.bodyA;
    });
    const hold: CutHold = {
      joined: true,
      halves: halves.map(({ index, body }) => ({
        index,
        body,
        anchors: neighbors.filter((id) => sim.standing[id] === 1 && touches(body, bodies[id])),
        released: false,
        vel: [0, 0, -0.3],
        angVel: [0, 0, 0],
      })),
    };
    let cuts = this.cutsByBuilding.get(sim);
    if (!cuts) this.cutsByBuilding.set(sim, (cuts = new Map()));
    cuts.set(host, hold);
    this.version++;
    return hold;
  }

  track(sim: HeroBuildingSim, fracture: FracturePieceResult, firstIndex: number, added: number): void {
    const host = fracture.originalBodyId;
    const { bodies, bonds, bodyToBonds } = sim.data;
    const neighbors = bodyToBonds[host].map((id) => {
      const bond = bonds[id];
      return bond.bodyA === host ? bond.bodyB : bond.bodyA;
    });
    const attached: AttachedChunk[] = [];
    for (const localIndex of fracture.clingingLocalIndices) {
      if (localIndex >= added) continue;
      const body = fracture.chunks[localIndex];
      const anchors = neighbors.filter((id) => sim.standing[id] === 1 && touches(body, bodies[id]));
      attached.push({ index: firstIndex + localIndex, body, anchors });
    }
    if (attached.length === 0) return;
    let hosts = this.byBuilding.get(sim);
    if (!hosts) {
      hosts = new Map();
      this.byBuilding.set(sim, hosts);
    }
    hosts.set(host, attached);
    this.version++;
  }

  releaseUnsupported(sim: HeroBuildingSim): DynamicBodyPatch[] {
    // Damage can remove a rebar anchor even without releasing a static fragment.
    this.version++;
    const hosts = this.byBuilding.get(sim);
    const patches: DynamicBodyPatch[] = [];
    this.releaseCutHalves(sim, patches);
    if (!hosts) return patches;
    for (const [host, chunks] of hosts) {
      const grounded = new Set(chunks.filter((chunk) => chunk.anchors.some((id) => sim.standing[id] === 1)));
      // A clinging chunk can reach an anchor through another fragment of the same host.
      for (const supported of grounded) {
        for (const chunk of chunks) {
          if (!grounded.has(chunk) && touches(chunk.body, supported.body)) grounded.add(chunk);
        }
      }
      if (grounded.size === chunks.length) continue;
      for (const chunk of chunks) {
        if (grounded.has(chunk)) continue;
        const { index, body } = chunk;
        patches.push({
          index,
          mass: body.mass,
          halfExtents: body.halfExtents,
          shapeId: body.shapeId ?? SHAPE_OBB,
          vel: [0, 0, -1.6],
          angVel: [0.4, -0.3, 0.2],
          flags: (body.flags ?? 0) & ~(BodyFlag.Static | BodyFlag.Sleeping),
        });
      }
      if (grounded.size === 0) hosts.delete(host);
      else if (grounded.size < chunks.length) hosts.set(host, chunks.filter((chunk) => grounded.has(chunk)));
    }
    if (hosts.size === 0) this.byBuilding.delete(sim);
    return patches;
  }

  /** Let go the cut halves nothing holds any more: they drop (the cutter set how), never thrown. */
  private releaseCutHalves(sim: HeroBuildingSim, patches: DynamicBodyPatch[]): void {
    const cuts = this.cutsByBuilding.get(sim);
    if (!cuts) return;
    for (const [host, hold] of cuts) {
      const held = hold.halves.map((h) => !h.released && h.anchors.some((id) => sim.standing[id] === 1));
      const either = held.some(Boolean);
      for (let k = 0; k < hold.halves.length; k++) {
        const h = hold.halves[k];
        if (h.released || held[k] || (hold.joined && either)) continue;
        h.released = true;
        patches.push({
          index: h.index,
          mass: h.body.mass,
          halfExtents: h.body.halfExtents,
          shapeId: h.body.shapeId ?? SHAPE_OBB,
          vel: h.vel,
          angVel: h.angVel,
          flags: (h.body.flags ?? 0) & ~(BodyFlag.Static | BodyFlag.Sleeping),
        });
      }
      if (hold.halves.every((h) => h.released)) cuts.delete(host);
    }
    if (cuts.size === 0) this.cutsByBuilding.delete(sim);
  }

  getVisibleRebar(sim: HeroBuildingSim, rebar: RebarCageStore): RebarSegment[] {
    const visible: RebarSegment[] = [];
    const hosts = this.byBuilding.get(sim);
    const { bodies, bonds, bodyToBonds, pieces } = sim.data;
    let host = -1;
    let anchors: BodySpawn[] = [];
    for (const rod of rebar.getExposedSegments()) {
      if (host !== rod.hostBodyId) {
        host = rod.hostBodyId;
        anchors = [];
        for (const id of bodyToBonds[host]) {
          const bond = bonds[id];
          const neighbor = bond.bodyA === host ? bond.bodyB : bond.bodyA;
          if (sim.standing[neighbor] === 1 && pieces[neighbor].hasRebar) anchors.push(bodies[neighbor]);
        }
      }
      if (hosts?.get(host)?.some(({ body }) => rodTouchesChunk(rod, body))) {
        visible.push(rod);
        continue;
      }
      for (const anchor of anchors) {
        const segment = rebarAtJoint(rod, rod.a, rod.b, anchor) ?? rebarAtJoint(rod, rod.b, rod.a, anchor);
        if (!segment) continue;
        visible.push(segment);
        break;
      }
    }
    return visible;
  }

  clear(): void {
    this.byBuilding.clear();
    this.cutsByBuilding.clear();
    this.version++;
  }
}
