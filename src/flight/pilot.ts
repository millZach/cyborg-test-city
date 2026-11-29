// The pilot as she is drawn: the character model, its four clips mixed by what the controller
// says she is doing, the body pitching and rolling with her velocity, and glows at her thrusters.
//
// The model will be replaced. Everything that depends on it is in MODEL: one file, four clip
// names, and the bone names the code reaches for. The file's axes are glTF's: y up, the
// character facing +z, her left hand towards +x.

import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import * as THREE from 'three/webgpu';
import type { Vec3 } from '../world/api.ts';
import { animationFor, type Clip, FLIGHT, type FlightState } from './controller.ts';

export const MODEL = {
  /** Under the site's base path (public/character/pilot.glb). It is meshopt-compressed with WebP textures. */
  file: 'character/pilot.glb',
  clips: ['Floating', 'Flying', 'Hard Landing', 'Falling To Landing'] as const satisfies readonly Clip[],
  bones: {
    hips: 'Hips',
    chest: 'Spine',
    /** Thrusters: down the spine, and in the back of each calf. */
    spine: 'Spine01',
    calves: ['LeftLeg', 'RightLeg'],
    /** What may touch the ground when she stands: the ankles and the toes. */
    ankles: ['LeftFoot', 'RightFoot'],
    toes: ['LeftToeBase', 'RightToeBase'],
  },
  /**
   * A share of her own colour that she gives off, so she reads in a street's shadow and inside a
   * building, where the world lights her only from the sky (it has no reflections for her metal).
   */
  fill: 0.2,
};

/** Thruster glows: [metres along the bone from its joint, metres out of her back, size in metres]. */
const NOZZLES = {
  calf: [[0.17, 0.085, 0.2]],
  spine: [[-0.1, 0.13, 0.12], [0.03, 0.14, 0.15], [0.17, 0.14, 0.12]],
};
const UP = new THREE.Vector3(0, 0, 1);
const ease = (rate: number, dt: number) => 1 - Math.exp(-rate * dt);

function glowTexture(): THREE.Texture {
  const c = document.createElement('canvas');
  c.width = c.height = 64;
  const g = c.getContext('2d')!;
  const fill = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  fill.addColorStop(0, 'rgba(255,255,255,1)');
  fill.addColorStop(0.16, 'rgba(255,255,255,0.85)');
  fill.addColorStop(0.4, 'rgba(255,255,255,0.22)');
  fill.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = fill;
  g.fillRect(0, 0, 64, 64);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

export class Pilot {
  /** At the middle of the controller's capsule, turned with her body. Model axes inside: y up, +z forward. */
  readonly rig = new THREE.Group();
  private readonly model: THREE.Object3D;
  private readonly mixer: THREE.AnimationMixer;
  private readonly actions = new Map<Clip, THREE.AnimationAction>();
  private readonly weights = new Map<Clip, number>();
  private readonly hips: THREE.Object3D;
  private readonly chestBone: THREE.Object3D;
  private readonly ankles: THREE.Object3D[];
  private readonly toes: THREE.Object3D[];
  /** How far above the sole an ankle and a toe joint are when she stands. */
  private readonly ankleHeight: number;
  private readonly toeHeight: number;
  private readonly glows: { sprite: THREE.Sprite; size: number; phase: number }[] = [];
  private readonly glowMaterial: THREE.SpriteMaterial;
  /** The dash: a glow about her and a streak down the way she came, so she can be found when the camera has dropped far behind. */
  private readonly halo: THREE.Sprite;
  private readonly trail: THREE.Mesh;
  private readonly dashMaterials: (THREE.SpriteMaterial | THREE.MeshBasicMaterial)[];
  private readonly offset = new THREE.Vector3();
  private readonly right = new THREE.Vector3(0, -1, 0);
  private readonly lastVel = new THREE.Vector3();
  private yaw = 0;
  private bank = 0;
  private glow = 0;
  private last = '';
  private started = false;
  private t = 0;

  static async load(scene: THREE.Scene, base: string): Promise<Pilot> {
    await MeshoptDecoder.ready;
    const loader = new GLTFLoader();
    loader.setMeshoptDecoder(MeshoptDecoder);
    const gltf = await loader.loadAsync(base + MODEL.file);
    return new Pilot(scene, gltf.scene, gltf.animations);
  }

  private constructor(scene: THREE.Scene, model: THREE.Object3D, clips: THREE.AnimationClip[]) {
    this.model = model;
    const bone = (name: string): THREE.Object3D => {
      const b = model.getObjectByName(name);
      if (!b) throw new Error(`the character model has no bone called ${name}`);
      return b;
    };
    model.traverse((o) => {
      const m = o as THREE.Mesh;
      if (!m.isMesh) return;
      m.castShadow = true;
      m.receiveShadow = true;
      const skin = m.material as THREE.MeshStandardMaterial;
      if (skin.isMeshStandardMaterial && skin.map) {
        skin.emissive.set(1, 1, 1);
        skin.emissiveMap = skin.map;
        skin.emissiveIntensity = MODEL.fill;
      }
      // (her bounds are the rest pose's: a pose far from it would have her culled while in view)
      m.frustumCulled = false;
    });
    model.updateMatrixWorld(true);
    const height = (b: THREE.Object3D) => b.getWorldPosition(new THREE.Vector3()).y;
    this.hips = bone(MODEL.bones.hips);
    this.chestBone = bone(MODEL.bones.chest);
    this.ankles = MODEL.bones.ankles.map(bone);
    this.toes = MODEL.bones.toes.map(bone);
    this.ankleHeight = Math.min(...this.ankles.map(height));
    this.toeHeight = Math.min(...this.toes.map(height));

    // --- the clips, all running, mixed by weight
    this.mixer = new THREE.AnimationMixer(model);
    for (const name of MODEL.clips) {
      const clip = clips.find((c) => c.name === name);
      if (!clip) throw new Error(`the character model has no clip called ${name}`);
      // (the file's first key is a frame in: start every clip at zero)
      const first = Math.min(...clip.tracks.map((t) => t.times[0]));
      if (first > 0) for (const t of clip.tracks) t.shift(-first);
      clip.resetDuration();
      const action = this.mixer.clipAction(clip);
      const landing = name === 'Hard Landing' || name === 'Falling To Landing';
      if (landing) {
        action.setLoop(THREE.LoopOnce, 1);
        action.clampWhenFinished = true;
      }
      action.play();
      action.weight = 0;
      this.actions.set(name, action);
      this.weights.set(name, 0);
    }

    // --- thruster glows, placed from the rest pose: along each bone, out of her back
    this.glowMaterial = new THREE.SpriteMaterial({ map: glowTexture(), color: new THREE.Color(0.5, 0.85, 1.0), blending: THREE.AdditiveBlending, depthWrite: false, transparent: true });
    const back = new THREE.Vector3(0, 0, -1);
    const nozzle = (b: THREE.Object3D, [along, out, size]: number[]) => {
      const child = b.children.find((c) => (c as THREE.Bone).isBone) ?? b.children[0];
      const unit = b.getWorldScale(new THREE.Vector3()).x || 1;
      const inverse = b.getWorldQuaternion(new THREE.Quaternion()).invert();
      const down = child ? child.position.clone().normalize() : new THREE.Vector3(0, 1, 0);
      const sprite = new THREE.Sprite(this.glowMaterial);
      sprite.position.copy(down.multiplyScalar(along / unit)).add(back.clone().applyQuaternion(inverse).multiplyScalar(out / unit));
      sprite.scale.setScalar(size / unit);
      sprite.renderOrder = 5;
      b.add(sprite);
      this.glows.push({ sprite, size: size / unit, phase: this.glows.length * 1.7 });
    };
    for (const name of MODEL.bones.calves) for (const n of NOZZLES.calf) nozzle(bone(name), n);
    for (const n of NOZZLES.spine) nozzle(bone(MODEL.bones.spine), n);

    const haloMaterial = new THREE.SpriteMaterial({ map: this.glowMaterial.map, color: new THREE.Color(0.9, 1.7, 2.4), blending: THREE.AdditiveBlending, depthWrite: false, transparent: true, fog: false });
    this.halo = new THREE.Sprite(haloMaterial);
    // (a cone along the rig's -z: wide at her, to a point behind)
    const cone = new THREE.CylinderGeometry(0.02, 1, 1, 10, 1, true).rotateX(-Math.PI / 2).translate(0, 0, -0.5);
    const trailMaterial = new THREE.MeshBasicMaterial({ color: new THREE.Color(0.3, 0.7, 1.2), blending: THREE.AdditiveBlending, depthWrite: false, transparent: true, side: THREE.DoubleSide, fog: false });
    this.trail = new THREE.Mesh(cone, trailMaterial);
    this.trail.frustumCulled = false;
    this.dashMaterials = [haloMaterial, trailMaterial];
    // (both are drawn from the first frame, at no size and no strength, so the GPU builds what draws them at load and not in the first dash)
    haloMaterial.opacity = trailMaterial.opacity = 0;
    this.halo.scale.setScalar(0.001);
    this.trail.scale.setScalar(0.001);

    this.rig.add(model, this.halo, this.trail);
    scene.add(this.rig);
  }

  /** Where the blast leaves her: her chest, in the world. */
  chest(): Vec3 {
    const p = this.chestBone.getWorldPosition(new THREE.Vector3());
    return [p.x, p.y, p.z];
  }

  /** Hide her when the camera has been pushed right up to her. */
  setVisible(on: boolean): void {
    this.rig.visible = on;
  }

  /**
   * Pose her for the controller's state `s`: `dt` seconds on, `lookYaw` where the camera faces,
   * `thrust` how hard the thrusters burn (0 dark, 1 cruise, more for the dash).
   */
  update(dt: number, s: FlightState, lookYaw: number, thrust: number): void {
    this.t += dt;
    const choice = animationFor(s);

    // --- the clips: weights ease to what is asked; a landing clip is held or started when asked
    const key = `${choice.set}:${choice.play}`;
    if (key !== this.last) {
      this.last = key;
      if (choice.set !== 'flight') {
        const a = this.actions.get(choice.set)!;
        a.reset();
        a.time = choice.play === 'end' ? a.getClip().duration : 0;
        a.paused = choice.play !== 'run';
      }
    }
    const k = this.started ? ease(14, dt) : 1;
    for (const name of MODEL.clips) {
      const want = choice.set === 'flight' ? (name === 'Flying' ? choice.fly : name === 'Floating' ? 1 - choice.fly : 0) : name === choice.set ? 1 : 0;
      const w = this.weights.get(name)! + (want - this.weights.get(name)!) * k;
      this.weights.set(name, w);
      this.actions.get(name)!.weight = w;
    }
    this.mixer.update(dt);

    // --- the body's attitude. Hovering: upright, facing where the camera looks, leaning the way
    // she moves. At speed: her length along her velocity, rolled into the turn. Mixed as the clips are.
    const vel = new THREE.Vector3(...s.vel);
    const speed = vel.length();
    const prone = s.mode === 'flying' && !s.brace ? choice.fly : 0;
    if (s.mode !== 'landed') {
      const turn = Math.atan2(Math.sin(lookYaw - this.yaw), Math.cos(lookYaw - this.yaw));
      this.yaw += Math.max(-10 * dt, Math.min(10 * dt, turn));
    }
    const facing = new THREE.Vector3(Math.cos(this.yaw), Math.sin(this.yaw), 0);
    const lean = s.mode === 'flying' ? new THREE.Vector3(vel.x, vel.y, 0).multiplyScalar(0.36 / FLIGHT.hoverSpeed).clampLength(0, 0.45) : new THREE.Vector3();
    const upright = frame(facing, UP.clone().add(lean));
    const forward = speed > 1 ? vel.clone().divideScalar(speed) : facing;
    const side = forward.clone().cross(UP);
    if (side.length() > 0.15) this.right.copy(side.normalize());
    else this.right.addScaledVector(forward, -this.right.dot(forward)).normalize();
    const accel = dt > 0 ? vel.clone().sub(this.lastVel).divideScalar(dt) : new THREE.Vector3();
    this.lastVel.copy(vel);
    const bank = Math.max(-1, Math.min(1, accel.dot(this.right) / 100)) * 0.9 * prone;
    this.bank += (bank - this.bank) * ease(7, dt);
    const level = this.right.clone().cross(forward);
    const flying = frame(forward, level.multiplyScalar(Math.cos(this.bank)).addScaledVector(this.right, Math.sin(this.bank)));
    const want = upright.slerp(flying, prone);
    if (this.started) this.rig.quaternion.slerp(want, ease(16, dt));
    else this.rig.quaternion.copy(want);
    this.rig.position.set(...s.pos);

    // --- where the model sits in the rig. In the air her hips are at the capsule's middle; on
    // the ground her lowest foot is on what the capsule rests on.
    this.rig.updateMatrixWorld(true);
    const local = (b: THREE.Object3D) => this.model.worldToLocal(b.getWorldPosition(new THREE.Vector3()));
    const target = new THREE.Vector3();
    if (s.mode === 'landed') {
      const sole = Math.min(...this.ankles.map((b) => local(b).y - this.ankleHeight), ...this.toes.map((b) => local(b).y - this.toeHeight));
      target.set(0, -(FLIGHT.radius + FLIGHT.skin) - sole, 0);
    } else target.copy(local(this.hips)).negate();
    if (this.started) this.offset.lerp(target, ease(12, dt));
    else this.offset.copy(target);
    this.model.position.copy(this.offset);

    // --- the thrusters
    this.glow += (thrust - this.glow) * (this.started ? ease(9, dt) : 1);
    for (const g of this.glows) {
      const flicker = 1 + 0.12 * Math.sin(this.t * 47 + g.phase) + 0.08 * Math.sin(this.t * 91 + g.phase * 2);
      g.sprite.scale.setScalar(g.size * (0.6 + 0.4 * Math.min(2, this.glow)) * flicker);
    }
    const bright = 0.3 + 1.5 * this.glow;
    this.glowMaterial.color.setRGB(0.45 * bright, 0.8 * bright, 1.0 * bright);
    this.glowMaterial.opacity = Math.min(1, 0.15 + this.glow);
    // (the thrust is over 1 only in a dash and its wind-up)
    const dash = Math.max(0, Math.min(1, this.glow - 1));
    this.halo.scale.setScalar(Math.max(0.001, 2.4 * dash));
    this.trail.scale.set(0.11, 0.11, Math.max(0.001, speed * 0.032 * dash));
    this.dashMaterials[0].opacity = 0.8 * dash;
    this.dashMaterials[1].opacity = 0.5 * dash;
    this.started = true;
  }
}

/** The turn that takes the model's axes (left +x, up +y, forward +z) to `forward` and, as nearly as it can, `up`. */
function frame(forward: THREE.Vector3, up: THREE.Vector3): THREE.Quaternion {
  const f = forward.clone().normalize();
  const left = up.clone().cross(f).normalize();
  const u = f.clone().cross(left);
  return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(left, u, f));
}
