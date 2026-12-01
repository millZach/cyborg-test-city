// The beams' melted trenches and the molten caps of their cuts (destruction/melt-cut.ts MeltMark).
// Each mark is a quad fixed to a body: the vertex stage reads the body's pose from the solver's
// storage buffer (zero copy), so a trench rides its piece, and each half of a cut member carries its
// side of the groove and its cap as it sags, parts and falls. A parked body (broken up, compacted)
// hides its marks.
//
// A groove: a dark slot down its middle that glows from its molten bottom, ragged glowing rims, and
// a scorched halo, all cooling with the time since its cell was last heated: white-hot, orange, dull
// red, scorched dark (MELT.cool). Transparent over the face it is cut into.
// A cap: the cut face itself, opaque: molten and flowing, then glowing cracks, then scorched glassy
// concrete (or blued steel), lit by the sun.
// Both draw with one material each, warmed while the city loads so the first cut compiles nothing.

import {
  abs,
  attribute,
  bitAnd,
  clamp,
  cross,
  dot,
  float,
  floatBitsToUint,
  floor,
  length,
  max,
  min,
  mix,
  mod,
  mx_fractal_noise_float,
  mx_noise_float,
  normalize,
  positionGeometry,
  pow,
  select,
  smoothstep,
  uint,
  uniform,
  varying,
  vec2,
  vec3,
} from 'three/tsl';
import * as THREE from 'three/webgpu';
import { MELT, type MeltMark } from '../destruction/melt-cut.ts';
import { BODY_VEC4_COUNT, BodyFlag } from '../physics/types.ts';
import { rotateByQuat, type N } from './tsl-helpers.ts';

export interface MeltMarksOptions {
  scene: THREE.Scene;
  /** The solver's body storage buffer, as a read-only vec4 node. */
  bodyNode: N;
  sunDir: N;
}

interface Draw {
  geometry: THREE.InstancedBufferGeometry;
  mesh: THREE.Mesh;
  attrs: THREE.InstancedBufferAttribute[];
  count: number;
}

const ATTR_NAMES = ['aMA', 'aMB', 'aMC', 'aMD'] as const;

/** The blackbody ramp of a melted edge, by heat 0 to 1 (HDR: the hottest blooms). */
function meltRamp(h: N): N {
  const ember = mix(vec3(0.16, 0.012, 0.0), vec3(1.3, 0.11, 0.012), smoothstep(0.04, 0.3, h));
  const orange = mix(ember, vec3(4.2, 1.25, 0.12), smoothstep(0.3, 0.66, h));
  // (and dark once cold: scorched, not glowing)
  return mix(orange, vec3(7.5, 5.6, 3.2), smoothstep(0.72, 0.96, h)).mul(smoothstep(0.0, 0.05, h));
}

export class MeltMarks {
  /** Seconds on the world's clock, as the marks' heatAt. */
  readonly uTime = uniform(0);
  private readonly grooves: Draw;
  private readonly caps: Draw;
  private lastVersion = -1;
  /** Frames left in which both draws keep one hidden instance, so their pipelines set up while the city loads. */
  private warmFrames = 8;

  constructor(private readonly opts: MeltMarksOptions) {
    this.grooves = this.draw(false);
    this.caps = this.draw(true);
    for (const d of [this.grooves, this.caps]) {
      // (slot 0: body 0, the kinematic player proxy, never drawn)
      d.count = 1;
      d.geometry.instanceCount = 1;
      d.mesh.visible = true;
    }
  }

  /** The marks there are now (rewritten when `version` moves on) and the world's clock. */
  sync(marks: readonly MeltMark[], version: number, now: number): void {
    this.uTime.value = now;
    if (this.warmFrames > 0 && --this.warmFrames === 0) this.lastVersion = -1;
    if (version === this.lastVersion) return;
    this.lastVersion = version;
    const warm = this.warmFrames > 0 ? 1 : 0;
    const grooves = marks.filter((m) => m.kind === 0);
    const caps = marks.filter((m) => m.kind === 1);
    this.write(this.grooves, grooves, warm);
    this.write(this.caps, caps, warm);
  }

  /** Forget every mark (the world was reset). */
  clear(): void {
    this.lastVersion = -1;
    this.write(this.grooves, [], this.warmFrames > 0 ? 1 : 0);
    this.write(this.caps, [], this.warmFrames > 0 ? 1 : 0);
  }

  report(): { grooves: number; caps: number } {
    return { grooves: this.grooves.count, caps: this.caps.count };
  }

  dispose(): void {
    for (const d of [this.grooves, this.caps]) {
      this.opts.scene.remove(d.mesh);
      d.geometry.dispose();
      (d.mesh.material as THREE.Material).dispose();
    }
  }

  private write(d: Draw, marks: readonly MeltMark[], from: number): void {
    const n = marks.length + from;
    while (d.attrs[0].count < n) this.grow(d);
    const [a, b, c, e] = d.attrs.map((x) => x.array as Float32Array);
    if (from > 0) {
      a.set([0, 0, 0, 0], 0);
    }
    for (let i = 0; i < marks.length; i++) {
      const m = marks[i];
      const o = (i + from) * 4;
      a[o] = m.body;
      a[o + 1] = m.kind * 10 + (m.side + 1);
      a[o + 2] = m.heatAt;
      a[o + 3] = 0;
      b.set([m.center[0], m.center[1], m.center[2], m.depth], o);
      c.set([m.u[0], m.u[1], m.u[2], 0], o);
      e.set([m.v[0], m.v[1], m.v[2], 0], o);
    }
    for (const attr of d.attrs) {
      attr.clearUpdateRanges();
      attr.addUpdateRange(0, n * 4);
      attr.needsUpdate = true;
    }
    d.count = n;
    d.geometry.instanceCount = n;
    d.mesh.visible = n > 0;
  }

  private grow(d: Draw): void {
    d.attrs = d.attrs.map((old, i) => {
      const arr = new Float32Array(Math.max(64, old.count * 2) * 4);
      arr.set(old.array as Float32Array);
      const next = new THREE.InstancedBufferAttribute(arr, 4);
      next.setUsage(THREE.DynamicDrawUsage);
      d.geometry.setAttribute(ATTR_NAMES[i], next);
      return next;
    });
  }

  private draw(cap: boolean): Draw {
    const quad = new THREE.PlaneGeometry(2, 2);
    const geometry = new THREE.InstancedBufferGeometry();
    geometry.index = quad.index;
    geometry.setAttribute('position', quad.getAttribute('position'));
    const attrs = ATTR_NAMES.map((name) => {
      const x = new THREE.InstancedBufferAttribute(new Float32Array(256 * 4), 4);
      x.setUsage(THREE.DynamicDrawUsage);
      geometry.setAttribute(name, x);
      return x;
    });
    geometry.instanceCount = 0;
    const mesh = new THREE.Mesh(geometry, cap ? this.capMaterial() : this.grooveMaterial());
    mesh.frustumCulled = false;
    mesh.visible = false;
    mesh.renderOrder = cap ? 0 : 5;
    this.opts.scene.add(mesh);
    return { geometry, mesh, attrs, count: 0 };
  }

  /** The vertex stage both share: the quad on its body, and what the fragment stage reads. */
  private stage(lift: number): { position: N; uv: N; heat: N; depth: N; side: N; nWorld: N; size: N; seed: N } {
    const { bodyNode } = this.opts;
    const a: N = attribute('aMA', 'vec4');
    const b: N = attribute('aMB', 'vec4');
    const c: N = attribute('aMC', 'vec4');
    const d: N = attribute('aMD', 'vec4');
    const bodyId: N = uint(a.x);
    const at = bodyId.mul(BODY_VEC4_COUNT);
    const pos: N = bodyNode.element(at).xyz;
    const quat: N = bodyNode.element(at.add(1));
    const flagsU: N = floatBitsToUint(bodyNode.element(at.add(3)).w);
    const hs: N = bodyNode.element(at.add(5));
    const hidden: N = bitAnd(flagsU, uint(BodyFlag.Parked | BodyFlag.Kinematic)).notEqual(uint(0)).or(hs.x.lessThanEqual(1e-5));
    const n: N = normalize(cross(c.xyz, d.xyz));
    const g: N = positionGeometry;
    const local: N = b.xyz.add(c.xyz.mul(g.x)).add(d.xyz.mul(g.y)).add(n.mul(lift));
    const world: N = rotateByQuat(quat, local).add(pos);
    const age: N = this.uTime.sub(a.z);
    const heat: N = pow(clamp(float(1).sub(age.div(MELT.cool)), 0, 1), 1.6);
    return {
      position: select(hidden, vec3(0, 0, -5000), world),
      uv: varying(g.xy),
      heat: varying(heat),
      depth: varying(b.w),
      side: varying(mod(a.y, 10).sub(1)),
      nWorld: varying(rotateByQuat(quat, n)),
      size: varying(vec2(length(c.xyz), length(d.xyz))),
      seed: varying(a.x.mul(0.37).add(floor(b.x.mul(7)))),
    };
  }

  private grooveMaterial(): THREE.MeshBasicNodeMaterial {
    const s = this.stage(0.007);
    const uv: N = s.uv;
    const p2: N = uv.mul(s.size);
    const ragged: N = mx_noise_float(vec3(p2.x.mul(9.0), p2.y.mul(4.0), s.seed)).mul(0.07);
    const ay: N = abs(uv.y).add(ragged);
    const k: N = float(0.15).add(s.depth.mul(0.2));
    const slot: N = smoothstep(k.add(0.05), k.sub(0.03), ay);
    const rim: N = smoothstep(k.add(0.36), k.add(0.03), ay.add(ragged)).mul(float(1).sub(slot));
    const halo: N = smoothstep(1.0, k.add(0.08), ay.add(ragged.mul(2))).mul(float(1).sub(slot).sub(rim).max(0));
    const ends: N = smoothstep(1.0, 0.7, abs(uv.x));
    // A half of a split member keeps only its own side of the groove.
    const keep: N = select(abs(s.side).lessThan(0.5), float(1), smoothstep(-0.02, 0.02, uv.y.mul(s.side)));
    const heat: N = s.heat;
    const beads: N = mx_noise_float(vec3(p2.x.mul(14.0), p2.y.mul(14.0), s.seed.add(3.0))).mul(0.5).add(0.5);
    const glow: N = meltRamp(heat).mul(slot.mul(float(1.1).add(s.depth.mul(0.9))))
      .add(meltRamp(heat.mul(float(0.6).add(beads.mul(0.2)))).mul(rim.mul(0.8)))
      .add(meltRamp(heat.mul(0.38)).mul(halo.mul(0.22)));
    const base: N = vec3(0.018, 0.016, 0.014).mul(slot)
      .add(mix(vec3(0.05, 0.045, 0.04), vec3(0.1, 0.085, 0.07), beads).mul(rim))
      .add(vec3(0.075, 0.062, 0.05).mul(halo));
    const alpha: N = clamp(slot.mul(0.97).add(rim.mul(0.9)).add(halo.mul(0.62)), 0, 1).mul(ends).mul(keep);
    const material = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, side: THREE.FrontSide });
    material.positionNode = s.position;
    material.colorNode = base.add(glow);
    material.opacityNode = alpha;
    material.polygonOffset = true;
    material.polygonOffsetFactor = -2;
    material.polygonOffsetUnits = -2;
    return material;
  }

  private capMaterial(): THREE.MeshBasicNodeMaterial {
    const s = this.stage(0.0);
    const p2: N = s.uv.mul(s.size);
    const flow: N = mx_fractal_noise_float(vec3(p2.mul(5.0), s.seed), 3, 2, 0.5, 1).mul(0.5).add(0.5);
    const ridge: N = float(1).sub(smoothstep(0.0, 0.07, abs(mx_noise_float(vec3(p2.mul(6.5), s.seed.add(9.0))))));
    const heat: N = s.heat;
    const steel: N = s.depth.greaterThan(0.5);
    const concreteCold: N = mix(mix(vec3(0.12, 0.11, 0.1), vec3(0.21, 0.195, 0.175), flow), vec3(0.05, 0.045, 0.04), smoothstep(0.58, 0.78, flow));
    const steelCold: N = mix(vec3(0.17, 0.16, 0.16), vec3(0.11, 0.115, 0.17), smoothstep(0.35, 0.8, flow));
    const cold: N = select(steel, steelCold, concreteCold);
    const lit: N = float(0.32).add(max(dot(normalize(s.nWorld), this.opts.sunDir), 0).mul(0.78));
    const glow: N = meltRamp(heat.mul(float(0.8).add(flow.mul(0.3)))).add(meltRamp(min(heat.mul(1.3), 1)).mul(ridge.mul(0.8)));
    const material = new THREE.MeshBasicNodeMaterial({ side: THREE.FrontSide });
    material.positionNode = s.position;
    material.colorNode = cold.mul(lit).mul(float(1).sub(smoothstep(0.35, 0.9, heat).mul(0.85))).add(glow);
    material.polygonOffset = true;
    material.polygonOffsetFactor = -1;
    material.polygonOffsetUnits = -1;
    return material;
  }
}
