// The beams from her eyes, as they are drawn: two thin white-hot lines in a wider blue glow, from
// her eyes to where the line of sight ends, a flare at each eye and a bigger one where they strike.
// What the beam does to the world is the world's (`beam` in src/world/api.ts): this is the light.

import { abs, dot, normalView, positionGeometry, positionViewDirection, pow, sin, uniform, vec3 } from 'three/tsl';
import * as THREE from 'three/webgpu';
import type { Vec3 } from '../world/api.ts';

/** Metres across: the white line, the glow about it, the flare where it strikes, the flare at an eye. */
const SIZE = { core: 0.11, glow: 0.75, strike: 2.2, eye: 0.34 };
/** The flare where they strike is this much bigger for every metre the strike is from her, so it shows across a street as it does across a room. */
const STRIKE_FAR = 0.05;
/** A beam going away from the camera thins to a hair: it is drawn this much wider for every metre of its length, so the far end can still be seen. */
const WIDEN = 1 / 40;
const Y = new THREE.Vector3(0, 1, 0);

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type N = any;

export class Beams {
  private readonly group = new THREE.Group();
  private readonly lines: { core: THREE.Mesh; glow: THREE.Mesh }[] = [];
  private readonly eyes: THREE.Sprite[] = [];
  private readonly strike: THREE.Sprite;
  private readonly time = uniform(0);
  private readonly power = uniform(0);
  private readonly far = uniform(1);
  /** 0 to 1: the beams come on and go off over a few frames. */
  private on = 0;
  private t = 0;

  constructor(scene: THREE.Scene, glow: THREE.Texture) {
    // a unit tube along +y from 0 to 1
    const tube = new THREE.CylinderGeometry(0.5, 0.5, 1, 10, 1, true).translate(0, 0.5, 0);
    const line = (colour: THREE.Color, soft: number) => {
      const m = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, fog: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide });
      // (bright where the tube is seen square on, nothing at its edge: a soft line, not a pipe)
      const facing: N = pow(abs(dot(normalView, positionViewDirection)), soft);
      const at: N = positionGeometry;
      const shimmer: N = sin(at.y.mul(140).sub(this.time.mul(90))).mul(0.12).add(0.88);
      const wide: N = at.y.mul(this.far.sub(1)).add(1);
      m.positionNode = vec3(at.x.mul(wide), at.y, at.z.mul(wide));
      m.colorNode = uniform(colour).mul(this.power).mul(shimmer);
      m.opacityNode = facing;
      return m;
    };
    const core = line(new THREE.Color(6, 7.5, 8), 0.5);
    const glowLine = line(new THREE.Color(0.5, 1.7, 2.6), 1.3);
    for (let k = 0; k < 2; k++) {
      const pair = { core: new THREE.Mesh(tube, core), glow: new THREE.Mesh(tube, glowLine) };
      for (const m of [pair.core, pair.glow]) {
        m.frustumCulled = false;
        m.renderOrder = 6;
        this.group.add(m);
      }
      this.lines.push(pair);
      const eye = new THREE.Sprite(new THREE.SpriteMaterial({ map: glow, color: new THREE.Color(1.2, 2.6, 3.2), blending: THREE.AdditiveBlending, depthWrite: false, transparent: true, fog: false }));
      eye.renderOrder = 7;
      this.eyes.push(eye);
      this.group.add(eye);
    }
    this.strike = new THREE.Sprite(new THREE.SpriteMaterial({ map: glow, color: new THREE.Color(2.4, 3.6, 4.2), blending: THREE.AdditiveBlending, depthWrite: false, transparent: true, fog: false }));
    this.strike.renderOrder = 7;
    this.group.add(this.strike);
    // (drawn from the first frame at no strength, so the GPU builds what draws them at load and not at the first shot)
    this.place([[0, 0, 0], [0, 0, 0]], [0, 0, 1]);
    scene.add(this.group);
  }

  private place(eyes: [Vec3, Vec3], end: Vec3): void {
    const flicker = 1 + 0.1 * Math.sin(this.t * 83) + 0.06 * Math.sin(this.t * 137);
    const to = new THREE.Vector3(...end);
    eyes.forEach((e, k) => {
      const from = new THREE.Vector3(...e);
      const d = to.clone().sub(from);
      const l = Math.max(0.001, d.length());
      const q = new THREE.Quaternion().setFromUnitVectors(Y, d.divideScalar(l));
      const { core, glow } = this.lines[k];
      for (const [m, w] of [[core, SIZE.core], [glow, SIZE.glow * flicker]] as [THREE.Mesh, number][]) {
        m.position.copy(from);
        m.quaternion.copy(q);
        m.scale.set(w, l, w);
      }
      this.eyes[k].position.copy(from);
      this.eyes[k].scale.setScalar(Math.max(0.001, SIZE.eye * this.on * flicker));
    });
    // (the flare where they strike: a little back along the beam, so the face it is on does not cut it in half)
    const back = to.clone().sub(new THREE.Vector3(...eyes[0]));
    const reach = back.length();
    this.far.value = 1 + reach * WIDEN;
    this.strike.position.copy(to).addScaledVector(back, -Math.min(0.5, reach * 0.5) / Math.max(0.001, reach));
    this.strike.scale.setScalar(Math.max(0.001, (SIZE.strike + reach * STRIKE_FAR) * this.on * (0.8 + 0.4 * Math.random())));
  }

  /** Draw the beams from her `eyes` to `end` (null: they are off), `dt` seconds on. */
  update(dt: number, eyes: [Vec3, Vec3], end: Vec3 | null): void {
    this.t += dt;
    this.on = Math.max(0, Math.min(1, this.on + (end ? dt / 0.05 : -dt / 0.09)));
    this.time.value = this.t;
    this.power.value = this.on;
    for (const s of [...this.eyes, this.strike]) (s.material as THREE.SpriteMaterial).opacity = this.on;
    if (end) this.place(eyes, end);
    else if (this.on <= 0) this.place(eyes, [eyes[0][0], eyes[0][1], eyes[0][2] + 0.001]);
  }
}