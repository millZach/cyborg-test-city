// The kit surface on the halves of a kit piece the beams have cut (destruction/melt-cut.ts).
//
// A half is a body of its own, a box: part of its parent piece's box, cut by a plane normal to one
// of the piece's axes. It wears its parent's kit mesh drawn at the parent's full size (so the panel,
// its reveals, wear, staining and painted number stay exactly where they were) and shifted onto the
// half, with every vertex beyond the half's cut face pressed onto that face: the outer faces of both
// halves keep the kit surface, and the cut face, flattened, lies under the half's molten cap
// (melt-marks.ts). The vertex stage reads the half's live pose and size from the solver, so the
// drawing sags, parts and falls with it, and follows the kerf as it opens.
//
// One instanced mesh per kit node (the node's own triangles), every one sharing one material, warmed
// while the city loads. Past the kit's distance the box pass draws the half, as it draws any piece.

import {
  abs,
  attribute,
  bitAnd,
  clamp,
  dot,
  float,
  floatBitsToUint,
  floor,
  length,
  max,
  mod,
  normalize,
  normalGeometry,
  positionGeometry,
  select,
  uint,
  uniformArray,
  vec3,
} from 'three/tsl';
import * as THREE from 'three/webgpu';
import { BODY_VEC4_COUNT, BodyFlag, SHAPE_OBB, type Vec3 } from '../physics/types.ts';
import { classifyKitPiece, KIT_NODE_NAMES, KIT_NODES, type KitMeshName } from './building-kit.ts';
import { PUNCHED_TONE_START, shadeKit, type KitBuildingSource, type KitMeshes, type KitMeshesOptions } from './kit-meshes.ts';
import { rotateByQuat, type N } from './tsl-helpers.ts';

/** A half to draw: its body, the piece it was cut from, the cut axis (piece frame), its centre along that axis in the piece's frame, and the piece's half extents. */
export interface CutHalfDraw {
  body: number;
  parent: number;
  axis: 0 | 1 | 2;
  offset: number;
  parentHalf: Vec3;
}

const NODES: readonly KitMeshName[] = KIT_NODE_NAMES;

interface NodeDraw {
  geometry: THREE.InstancedBufferGeometry;
  mesh: THREE.Mesh;
  attrs: THREE.InstancedBufferAttribute[];
  /** Per instance, 16 floats: aCutA (body, quarter + 4 node, axis + 4 extend mm, parent), aCutB (parent half extents, offset), ink A, ink B. */
  rows: number[];
}

const ATTR_NAMES = ['aCutA', 'aCutB', 'aInkA', 'aInkB'] as const;

export class KitCutMeshes {
  private readonly draws = new Map<KitMeshName, NodeDraw>();
  private material: THREE.MeshStandardNodeMaterial | null = null;
  private buildings: readonly KitBuildingSource[] = [];
  private towers: ReadonlySet<number> = new Set();
  /** Which draw and row each half's body is in. */
  private readonly where = new Map<number, { name: KitMeshName; row: number }>();
  private warmFrames = 8;

  constructor(
    private readonly opts: KitMeshesOptions,
    private readonly kit: KitMeshes,
  ) {
    for (const name of NODES) {
      const d = this.draw(name);
      if (!d) continue;
      // (one hidden instance: body 0, the kinematic proxy, never drawn)
      d.rows.push(0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0);
      this.upload(d, true);
    }
  }

  /** The city's buildings, as KitMeshes.build has them: the halves are drawn with their parent's node. */
  build(buildings: readonly KitBuildingSource[], glassTowers: ReadonlySet<number>): void {
    this.buildings = buildings;
    this.towers = glassTowers;
    this.clear();
  }

  /** Halves that have just been cut from kit pieces (a half of a piece the kit does not draw is left to the box pass). */
  add(halves: readonly CutHalfDraw[]): void {
    const ink = this.kit.inkArrays();
    const touched = new Set<NodeDraw>();
    const pinned: number[] = [];
    for (const h of halves) {
      const a = this.classify(h.parent);
      if (!a) continue;
      const d = this.draws.get(a.name);
      if (!d) continue;
      const row = d.rows.length / 16;
      const r = [
        h.body, a.quarter + 4 * NODES.indexOf(a.name), h.axis + 4 * Math.round(a.extend * 1000), h.parent,
        h.parentHalf[0], h.parentHalf[1], h.parentHalf[2], h.offset,
        0, 0, 0, 0, 0, 0, 0, 0,
      ];
      if (ink) {
        for (let c = 0; c < 4; c++) {
          r[8 + c] = ink.a[h.parent * 4 + c];
          r[12 + c] = ink.b[h.parent * 4 + c];
        }
      }
      d.rows.push(...r);
      this.where.set(h.body, { name: a.name, row });
      touched.add(d);
      pinned.push(h.body);
    }
    for (const d of touched) this.upload(d, this.warmFrames > 0);
    if (pinned.length > 0) this.kit.pin(pinned);
  }

  /** Halves whose centre along the cut axis has moved in the piece's frame (the kerf opened). */
  update(halves: readonly { body: number; offset: number }[]): void {
    const touched = new Set<NodeDraw>();
    for (const h of halves) {
      const w = this.where.get(h.body);
      if (!w) continue;
      const d = this.draws.get(w.name)!;
      d.rows[w.row * 16 + 7] = h.offset;
      touched.add(d);
    }
    for (const d of touched) this.upload(d, this.warmFrames > 0);
  }

  /** Count down the warm-up (call once a frame). */
  tick(): void {
    if (this.warmFrames > 0 && --this.warmFrames === 0) {
      for (const d of this.draws.values()) d.mesh.visible = d.rows.length > 16;
    }
  }

  /** Forget every half (the world was reset). */
  clear(): void {
    for (const d of this.draws.values()) {
      d.rows.length = 16;
      this.upload(d, this.warmFrames > 0);
    }
    this.where.clear();
    this.kit.unpinAll();
  }

  report(): { halves: number } {
    return { halves: this.where.size };
  }

  dispose(): void {
    for (const d of this.draws.values()) {
      this.opts.scene.remove(d.mesh);
      d.geometry.dispose();
    }
    this.draws.clear();
    this.material?.dispose();
  }

  private classify(parent: number): { name: KitMeshName; quarter: number; extend: number } | null {
    for (const entry of this.buildings) {
      const local = parent - entry.bodyOffset;
      if (local < 0 || local >= entry.bodyCount || local >= entry.data.pieces.length) continue;
      const glassTower = this.towers.has(entry.spec.id);
      const a = classifyKitPiece(entry.data.pieces[local], {
        center: entry.data.center,
        storeys: entry.data.storeys,
        glassTower,
        punched: entry.spec.archetype === 'rc-concrete' && entry.spec.facadeTone >= PUNCHED_TONE_START,
        bays: entry.data.bayHeights,
      });
      return a.node ? { name: a.node, quarter: a.quarter, extend: a.extend ?? 0 } : null;
    }
    return null;
  }

  private upload(d: NodeDraw, warm: boolean): void {
    const n = d.rows.length / 16;
    while (d.attrs[0].count < n) this.grow(d);
    const arrs = d.attrs.map((a) => a.array as Float32Array);
    for (let i = 0; i < n; i++) {
      for (let k = 0; k < 4; k++) arrs[k].set(d.rows.slice(i * 16 + k * 4, i * 16 + k * 4 + 4), i * 4);
    }
    for (const a of d.attrs) {
      a.clearUpdateRanges();
      a.addUpdateRange(0, n * 4);
      a.needsUpdate = true;
    }
    d.geometry.instanceCount = n;
    d.mesh.visible = n > 1 || warm;
  }

  private grow(d: NodeDraw): void {
    d.attrs = d.attrs.map((old, i) => {
      const arr = new Float32Array(Math.max(16, old.count * 2) * 4);
      arr.set(old.array as Float32Array);
      const next = new THREE.InstancedBufferAttribute(arr, 4);
      next.setUsage(THREE.DynamicDrawUsage);
      d.geometry.setAttribute(ATTR_NAMES[i], next);
      return next;
    });
  }

  private draw(name: KitMeshName): NodeDraw | null {
    const data = this.opts.kit.nodes[name];
    if (!data) return null;
    const geometry = new THREE.InstancedBufferGeometry();
    // (WebGPU allows 8 vertex buffers: these 4 per vertex, 4 per instance; the kit's uv is not read)
    geometry.setAttribute('position', new THREE.BufferAttribute(data.positions, 3));
    geometry.setAttribute('normal', new THREE.BufferAttribute(data.normals, 3));
    geometry.setAttribute('aKitCol', new THREE.BufferAttribute(data.colors, 3));
    geometry.setAttribute('aKitMat', new THREE.BufferAttribute(data.materials, 1));
    if (data.index) geometry.setIndex(new THREE.BufferAttribute(data.index, 1));
    const attrs = ATTR_NAMES.map((n) => {
      const x = new THREE.InstancedBufferAttribute(new Float32Array(16 * 4), 4);
      x.setUsage(THREE.DynamicDrawUsage);
      geometry.setAttribute(n, x);
      return x;
    });
    geometry.instanceCount = 0;
    const mesh = new THREE.Mesh(geometry, this.sharedMaterial());
    mesh.frustumCulled = false;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    mesh.visible = false;
    this.opts.scene.add(mesh);
    const d: NodeDraw = { geometry, mesh, attrs, rows: [] };
    this.draws.set(name, d);
    return d;
  }

  private sharedMaterial(): THREE.MeshStandardNodeMaterial {
    if (this.material) return this.material;
    const { bodyNode } = this.opts;
    // Per node: its nominal half extents and how it fits (1: scaled across, 2: scaled up).
    const table = NODES.map((name) => {
      const spec = KIT_NODES[name];
      return new THREE.Vector4(spec.nominal[0], spec.nominal[1], spec.nominal[2], (spec.xy === 'scale' ? 1 : 0) + (spec.z === 'scale' ? 2 : 0));
    });
    const ca: N = attribute('aCutA', 'vec4');
    const cb: N = attribute('aCutB', 'vec4');
    const bodyId: N = uint(ca.x);
    const quarter: N = mod(ca.y, 4);
    const node: N = (uniformArray(table, 'vec4').element(uint(floor(ca.y.div(4)))) as N);
    const nominal: N = node.xyz;
    const scaleXY: N = mod(node.w, 2).greaterThan(0.5);
    const scaleZ: N = node.w.greaterThan(1.5);
    const at = bodyId.mul(BODY_VEC4_COUNT);
    const pos: N = bodyNode.element(at).xyz;
    const quat: N = bodyNode.element(at.add(1));
    const flagsU: N = floatBitsToUint(bodyNode.element(at.add(3)).w);
    const halfAndShape: N = bodyNode.element(at.add(5));
    const live: N = halfAndShape.xyz;
    const shapeU: N = floatBitsToUint(halfAndShape.w);
    const standing: N = bitAnd(flagsU, uint(BodyFlag.Static)).notEqual(uint(0));
    const hidden: N = bitAnd(flagsU, uint(BodyFlag.Parked | BodyFlag.Kinematic | BodyFlag.FracturedChunk)).notEqual(uint(0));
    const show: N = shapeU.equal(uint(SHAPE_OBB)).and(live.x.greaterThan(1e-5)).and(hidden.not())
      .and(length(pos.sub(this.kit.uEye)).lessThanEqual(this.kit.kitDistance));

    // The parent's size, a facade run drawn longer along its long axis while it stands (as KitMeshes).
    const axis: N = mod(ca.z, 4);
    const extend: N = select(standing, floor(ca.z.div(4)).div(1000), float(0));
    const longIsX: N = abs(quarter.sub(1)).greaterThan(0.5).and(abs(quarter.sub(3)).greaterThan(0.5));
    const parent: N = cb.xyz;
    const H: N = parent.add(select(longIsX, vec3(extend, 0, 0), vec3(0, extend, 0)));

    const turn = (v: N): N => {
      const q1: N = abs(quarter.sub(1)).lessThan(0.5);
      const q2: N = abs(quarter.sub(2)).lessThan(0.5);
      const q3: N = abs(quarter.sub(3)).lessThan(0.5);
      return select(q1, vec3(v.y.negate(), v.x, v.z), select(q2, vec3(v.x.negate(), v.y.negate(), v.z), select(q3, vec3(v.y, v.x.negate(), v.z), v)));
    };
    const g: N = positionGeometry;
    const unit: N = vec3(select(scaleXY, g.x.div(nominal.x), g.x), select(scaleXY, g.y.div(nominal.y), g.y), select(scaleZ, g.z.div(nominal.z), g.z));
    const turned: N = turn(unit);
    const full: N = vec3(select(scaleXY, turned.x.mul(H.x), turned.x), select(scaleXY, turned.y.mul(H.y), turned.y), select(scaleZ, turned.z.mul(H.z), turned.z));

    // Press everything beyond the half onto its faces along the cut axis (the outer end keeps the parent's extended end).
    const e: N = vec3(select(axis.lessThan(0.5), float(1), float(0)), select(abs(axis.sub(1)).lessThan(0.5), float(1), float(0)), select(axis.greaterThan(1.5), float(1), float(0)));
    const off: N = cb.w;
    const hHalf: N = dot(live, e);
    const hParent: N = dot(parent, e);
    const hDrawn: N = dot(H, e);
    const lo0: N = off.sub(hHalf);
    const hi0: N = off.add(hHalf);
    const lo: N = select(lo0.lessThanEqual(hParent.negate().add(0.01)), hDrawn.negate(), lo0);
    const hi: N = select(hi0.greaterThanEqual(hParent.sub(0.01)), hDrawn, hi0);
    const along: N = dot(full, e);
    const pressed: N = full.add(e.mul(clamp(along, lo, hi).sub(along)));
    const local: N = pressed.sub(e.mul(off));
    const worldPos: N = rotateByQuat(quat, local).add(pos);

    const ng: N = normalGeometry;
    const nUnit: N = vec3(select(scaleXY, ng.x.mul(nominal.x), ng.x), select(scaleXY, ng.y.mul(nominal.y), ng.y), select(scaleZ, ng.z.mul(nominal.z), ng.z));
    const nTurned: N = turn(nUnit);
    const nLocal: N = normalize(vec3(
      select(scaleXY, nTurned.x.div(max(H.x, 1e-4)), nTurned.x),
      select(scaleXY, nTurned.y.div(max(H.y, 1e-4)), nTurned.y),
      select(scaleZ, nTurned.z.div(max(H.z, 1e-4)), nTurned.z),
    ));

    const material = new THREE.MeshStandardNodeMaterial();
    material.positionNode = select(show, worldPos, vec3(0, 0, -5000));
    // (shaded in the parent's frame and seeded by the parent body: the same surface in the same place)
    shadeKit(material, this.opts, 'facade_sill', { local: pressed, nLocal, quat, flagsU, hashId: uint(ca.w) });
    this.material = material;
    return material;
  }
}
