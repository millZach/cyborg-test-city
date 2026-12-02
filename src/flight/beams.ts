// Each eye casts its own ray. A narrow luminous core and a softer cyan fringe
// occupy the same camera-facing ribbon, even when viewed nearly end-on in flight.
import { abs, exp, float, mix, uniform, uv, vec3 } from 'three/tsl';
import * as THREE from 'three/webgpu';
import type { Vec3, World } from '../world/api.ts';
import type { EyeRay } from './controller.ts';

export class Beams {
  private readonly power = uniform(0);
  private readonly ribbons: THREE.Mesh<THREE.BufferGeometry>[] = [];
  private readonly pupils: THREE.Sprite[] = [];
  private readonly strikes: THREE.Sprite[] = [];
  private readonly spill: THREE.PointLight[] = [];
  private readonly faceLight = new THREE.PointLight(0x85eaff, 0, 2.8);
  private readonly from = new THREE.Vector3();
  private readonly to = new THREE.Vector3();
  private readonly along = new THREE.Vector3();
  private readonly across = new THREE.Vector3();
  private readonly point = new THREE.Vector3();
  private saved: [EyeRay, EyeRay] | null = null;
  private time = 0;

  /**
   * The ribbons and flares go in the world's glow pass, drawn after the smoke, so a beam in front of
   * smoke draws over it; the lights stay in the scene.
   */
  constructor(world: Pick<World, 'scene' | 'glow'>, glow: THREE.Texture) {
    const scene = world.scene;
    const material = new THREE.MeshBasicNodeMaterial({
      transparent: true, fog: false, depthWrite: false, toneMapped: false,
      side: THREE.DoubleSide, blending: THREE.AdditiveBlending, forceSinglePass: true,
    });
    const dist = abs(uv().x.mul(2).sub(1));
    const fringe = exp(dist.mul(dist).mul(-5.5));
    const core = float(1).sub(dist.smoothstep(0.12, 0.31));
    material.colorNode = mix(vec3(0.10, 0.76, 1), vec3(1.6, 1.75, 1.8), core);
    material.opacityNode = fringe.mul(0.32).add(core.mul(0.75)).mul(this.power);

    world.glow.occlude(material);
    const flare = (tint: THREE.Color) => {
      const m = new THREE.SpriteNodeMaterial({
        map: glow, color: tint, blending: THREE.AdditiveBlending, depthWrite: false,
        transparent: true, opacity: 0, fog: false, toneMapped: false,
      });
      world.glow.occlude(m);
      return new THREE.Sprite(m);
    };
    for (let i = 0; i < 2; i++) {
      const geom = new THREE.BufferGeometry();
      geom.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(12), 3).setUsage(THREE.DynamicDrawUsage));
      geom.setAttribute('uv', new THREE.Float32BufferAttribute([0, 0, 1, 0, 0, 1, 1, 1], 2));
      geom.setIndex([0, 1, 2, 2, 1, 3]);
      const ribbon = new THREE.Mesh(geom, material);
      ribbon.frustumCulled = false;
      ribbon.renderOrder = 6;
      const pupil = flare(new THREE.Color(1.2, 2, 2.25));
      const strike = flare(new THREE.Color(1.1, 2.6, 3));
      pupil.renderOrder = strike.renderOrder = 7;
      const lamp = new THREE.PointLight(0x9cecff, 0, 7, 2);
      this.ribbons.push(ribbon);
      this.pupils.push(pupil);
      this.strikes.push(strike);
      this.spill.push(lamp);
      world.glow.scene.add(ribbon, pupil, strike);
      scene.add(lamp);
    }
    scene.add(this.faceLight);
  }

  update(dt: number, eyes: [Vec3, Vec3], rays: [EyeRay, EyeRay] | null, camera: Vec3): void {
    this.time += dt;
    const target = rays ? 1 : 0;
    const strength = target + (this.power.value - target) * Math.exp(-dt / (rays ? 0.021 : 0.027));
    this.power.value = strength < 0.004 ? 0 : strength;
    if (rays) this.saved = rays;
    const pulse = 1 + Math.sin(this.time * 73) * 0.025 + Math.sin(this.time * 121) * 0.018;
    const power = this.power.value * pulse;
    this.faceLight.intensity = power * 1.4;
    this.faceLight.position.fromArray(eyes[0]);
    if (!this.saved) return;
    for (let i = 0; i < 2; i++) {
      const ray = this.saved[i], ribbon = this.ribbons[i];
      const pupil = this.pupils[i], strike = this.strikes[i], lamp = this.spill[i];
      ribbon.visible = pupil.visible = power > 0;
      strike.visible = power > 0 && ray.hit !== null;
      lamp.intensity = strike.visible ? 16 * power : 0;
      if (power === 0) continue;

      this.from.fromArray(eyes[i]);
      this.to.fromArray(ray.end);
      this.along.subVectors(this.to, this.from);
      const length = this.along.length();
      this.along.divideScalar(Math.max(0.001, length));
      this.across.fromArray(camera).sub(this.from).cross(this.along);
      if (this.across.lengthSq() < 1e-8) this.across.set(1, 0, 0).cross(this.along);
      if (this.across.lengthSq() < 1e-8) this.across.set(0, 1, 0);
      this.across.normalize();

      const attr = ribbon.geometry.getAttribute('position') as THREE.BufferAttribute;
      const groundSpread = ray.hit?.kind === 'ground' ? Math.max(0, -ray.direction[2]) : 0;
      const farWidth = Math.min(1.8, 0.10 + length * (0.012 + 0.095 * groundSpread)) * pulse;
      for (let k = 0; k < 4; k++) {
        const width = k < 2 ? 0.067 : farWidth;
        this.point.copy(k < 2 ? this.from : this.to).addScaledVector(this.across, k % 2 === 0 ? -width : width);
        attr.setXYZ(k, this.point.x, this.point.y, this.point.z);
      }
      attr.needsUpdate = true;
      pupil.position.copy(this.from);
      pupil.scale.setScalar(0.22);
      pupil.material.opacity = power * 0.85;
      if (ray.hit) {
        strike.position.copy(this.to).addScaledVector(this.point.fromArray(ray.hit.normal), 0.07);
        lamp.position.copy(strike.position).addScaledVector(this.point, 0.36);
        strike.scale.setScalar(Math.min(2.2, 0.62 + length * 0.018) * pulse);
        strike.material.opacity = power;
      }
    }
    if (power === 0) this.saved = null;
  }
}
