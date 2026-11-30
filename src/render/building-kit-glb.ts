// Read precast-kit.glb into the kit's per-node geometry (building-kit.ts). File coordinates are game
// coordinates (Z up, metres, export_yup=False). A node the file lacks, and the window pier, which
// is never modelled, come from the stand-ins in building-kit-stub.ts, so the city never has holes.

import * as THREE from 'three/webgpu';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { KIT_MATERIALS, KIT_NODE_NAMES, triangleCount, WINDOW_PIER, type KitGeometryData, type KitMeshName, type KitSet } from './building-kit.ts';
import { FRAGMENT_LAYOUTS, FRAGMENT_NODES, layoutLeaves } from '../destruction/fragment-layout.ts';
import { buildStubKit } from './building-kit-stub.ts';

export interface LoadedKit extends KitSet {
  /** One line for the console: what came from where. */
  summary: string;
}

/** The kit at `url`, with stand-ins for whatever it lacks (all of it, if the file is missing). */
export async function loadKit(url: string): Promise<LoadedKit> {
  const stub = buildStubKit();
  const kit: KitSet = { nodes: {}, triangles: {}, from: {} };
  const use = (name: KitMeshName, data: KitGeometryData, from: 'glb' | 'stub') => {
    kit.nodes[name] = data;
    kit.triangles[name] = triangleCount(data);
    kit.from[name] = from;
  };
  const read = await readGlb(url, KIT_NODE_NAMES);
  for (const name of KIT_NODE_NAMES) {
    const data = read?.nodes.get(name);
    use(name, data ?? stub[name], data ? 'glb' : 'stub');
  }
  use(WINDOW_PIER, stub[WINDOW_PIER], 'stub');
  const stubbed = KIT_NODE_NAMES.filter((n) => kit.from[n] === 'stub');
  const notes = [
    read ? `GLB ${url}` : `no GLB at ${url}`,
    stubbed.length ? `stand-ins for ${stubbed.length === KIT_NODE_NAMES.length ? 'every node' : stubbed.join(', ')}` : '',
    read?.unknown.size ? `unknown materials ${[...read.unknown].join(', ')} drawn as precast` : '',
  ].filter(Boolean);
  return { ...kit, summary: notes.join('; ') };
}

/** Each named node's meshes, flattened into one triangle soup in the node's own frame. */
async function readGlb<K extends string>(url: string, names: readonly K[]): Promise<{ nodes: Map<K, KitGeometryData>; unknown: Set<string> } | null> {
  let buffer: ArrayBuffer | null = null;
  try {
    const res = await fetch(url);
    if (res.ok) buffer = await res.arrayBuffer();
  } catch {
    buffer = null;
  }
  // (a dev server answers a missing file with its index page: only the glTF magic counts)
  const magic = buffer && buffer.byteLength > 12 ? new TextDecoder().decode(new Uint8Array(buffer, 0, 4)) : '';
  if (!buffer || magic !== 'glTF') return null;
  const gltf = await new GLTFLoader().parseAsync(buffer, '');
  gltf.scene.updateMatrixWorld(true);
  const nodes = new Map<K, KitGeometryData>();
  const unknown = new Set<string>();
  for (const name of names) {
    const node = gltf.scene.getObjectByName(name);
    if (!node) continue;
    const toNode = new THREE.Matrix4().copy(node.matrixWorld).invert();
    const p: number[] = [], n: number[] = [], uv: number[] = [], c: number[] = [], m: number[] = [];
    const v = new THREE.Vector3();
    node.traverse((o) => {
      const mesh = o as THREE.Mesh;
      if (!mesh.isMesh) return;
      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      const local = new THREE.Matrix4().multiplyMatrices(toNode, mesh.matrixWorld);
      const normalM = new THREE.Matrix3().getNormalMatrix(local);
      const g = mesh.geometry.index ? mesh.geometry.toNonIndexed() : mesh.geometry;
      const pos = g.getAttribute('position');
      const nor = g.getAttribute('normal');
      const tex = g.getAttribute('uv');
      const col = g.getAttribute('color');
      const groups = g.groups.length ? g.groups : [{ start: 0, count: pos.count, materialIndex: 0 }];
      for (const group of groups) {
        const matName = (mats[group.materialIndex ?? 0]?.name ?? '').toLowerCase();
        let slot = KIT_MATERIALS.findIndex((k) => matName === k || matName.startsWith(k + '.'));
        if (slot < 0) {
          unknown.add(matName);
          slot = 0;
        }
        for (let i = group.start; i < group.start + group.count && i < pos.count; i++) {
          v.fromBufferAttribute(pos, i).applyMatrix4(local);
          p.push(v.x, v.y, v.z);
          if (nor) v.fromBufferAttribute(nor, i).applyMatrix3(normalM).normalize();
          else v.set(0, 0, 1);
          n.push(v.x, v.y, v.z);
          uv.push(tex ? tex.getX(i) : 0, tex ? tex.getY(i) : 0);
          c.push(col ? col.getX(i) : 1, col ? col.getY(i) : 0, col ? col.getZ(i) : 0);
          m.push(slot);
        }
      }
    });
    if (!p.length) continue;
    nodes.set(name, {
      positions: new Float32Array(p),
      normals: new Float32Array(n),
      uvs: new Float32Array(uv),
      colors: new Float32Array(c),
      materials: new Float32Array(m),
      index: null,
    });
  }
  return { nodes, unknown };
}

/** The node name of fragment `i` of kit node `node` in precast-fragments.glb. */
export function fragmentNodeName(node: string, i: number): string {
  return `${node}__${i}`;
}

/**
 * The pre-broken fragments (building-kit/build_fragments.py) at `url`: per node, per fragment, its
 * mesh in the node's nominal frame. A fragment the file lacks is left out (the renderer then draws
 * its planar physics cell in precast).
 */
export async function loadFragments(url: string): Promise<{ meshes: Map<string, KitGeometryData>; summary: string }> {
  const names: string[] = [];
  for (const node of FRAGMENT_NODES) layoutLeaves(FRAGMENT_LAYOUTS[node]).forEach((_, i) => names.push(fragmentNodeName(node, i)));
  const read = await readGlb(url, names);
  const meshes = read?.nodes ?? new Map<string, KitGeometryData>();
  const missing = names.length - meshes.size;
  const summary = read ? `fragments GLB ${url}: ${meshes.size} of ${names.length}${missing ? `, ${missing} as planar cells` : ''}` : `no fragments GLB at ${url}: planar cells`;
  return { meshes, summary };
}
