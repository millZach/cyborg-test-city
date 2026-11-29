// The pilot as she is drawn: the character model, its clips mixed by what the controller
// says she is doing (in the air, and on foot: standing, walking, running, crouched for a jump), the body pitching and rolling with her velocity, and her thrusters: a jet
// of flame out of each boot, white at the nozzle and orange at the tip, longer the harder they
// burn, and two small lights on her back.
//
// The model will be replaced. Everything that depends on it is in MODEL: one file, the clip
// names, how fast each cycle of steps walks, and the bone names the code reaches for. The file's axes are glTF's: y up, the
// character facing +z, her left hand towards +x.

import { abs, dot, mix, normalView, positionGeometry, positionViewDirection, pow, sin, uniform, vec3 } from 'three/tsl';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import * as THREE from 'three/webgpu';
import type { Vec3 } from '../world/api.ts';
import { animationFor, type Clip, FLIGHT, type FlightState, FOOT } from './controller.ts';

export const MODEL = {
  /** Under the site's base path (public/character/pilot.glb). It is meshopt-compressed with WebP textures. */
  file: 'character/pilot.glb',
  clips: ['Floating', 'Flying', 'Hard Landing', 'Idle', 'Walking', 'Running', 'Sprint', 'Jump', 'Falling'] as const satisfies readonly Clip[],
  /** The clips an older file does not have: `Floating` stands in for them, so the game still starts. */
  optional: ['Idle', 'Walking', 'Running', 'Sprint', 'Jump', 'Falling'] as readonly Clip[],
  /**
   * The cycles of steps: the speed (m/s) each walks at when played as made, measured from how fast
   * a foot on the ground goes back under her. Each is one left step and one right, and all start
   * with the left foot furthest forward, so they can be mixed in step.
   */
  gaits: [['Walking', 1.54], ['Running', 5.13], ['Sprint', 5.09]] as const,
  /** Above this speed (m/s) `Running` gives way to `Sprint`, wholly by the second. */
  sprintFrom: [7, 13],
  /** A cycle is played no faster than this: past it (the sprint) her feet slide, and the jets carry her. */
  fastest: 1.6,
  /** Seconds into `Jump` at which she is lowest: the crouch she holds while a jump is charged. */
  crouchAt: 10 / 30,
  /** Metres the clips' floor is above the file's (her toe joints come that much lower in them than at rest). */
  floor: -0.03,
  bones: {
    hips: 'Hips',
    chest: 'Spine',
    /** Thrusters: two lights on the spine, and a jet out of the sole of each boot, in line with the calf. */
    spine: 'Spine01',
    calves: ['LeftLeg', 'RightLeg'],
    /** Her eyes are placed from the head joint (at the chin's height) and the top of the head. */
    head: 'Head',
    headTop: 'head_end',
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

/** The lights on her back: [metres along the bone from its joint, metres out of her back, size in metres]. */
const NOZZLES = {
  spine: [[-0.06, 0.13, 0.1], [0.12, 0.14, 0.1]],
};
/**
 * The boot jets. Each starts `past` metres beyond the ankle, in line with the calf. Its length
 * and width (metres) go with how hard the thrusters burn: [dark, hovering, cruise, dash].
 */
const JET = {
  past: 0.1,
  burn: [0, 0.3, 1, 2],
  length: [0, 0.9, 1.7, 3.6],
  width: [0.06, 0.14, 0.17, 0.2],
  /** The glow at the nozzle, seen when the jet points at the camera: its size against the jet's width. */
  glow: 3,
  /** Where her eyes are: this share of the way from the head joint to the top of the head, metres forward of the joint, metres to each side. */
  eyes: [0.5, 0.105, 0.033],
};
const along = (v: number[], burn: number): number => {
  const b = JET.burn;
  for (let k = 1; k < b.length; k++) if (burn <= b[k]) return v[k - 1] + ((v[k] - v[k - 1]) * (burn - b[k - 1])) / (b[k] - b[k - 1]);
  return v[v.length - 1];
};

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type N = any;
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
  /** The boot jets: a group at each sole whose +y runs down the leg, holding the flame and its glow; `unit` is metres per unit of its bone. */
  private readonly jets: { group: THREE.Group; glow: THREE.Sprite; unit: number; phase: number }[] = [];
  private readonly jetGlow: THREE.SpriteMaterial;
  private readonly jetTime = uniform(0);
  private readonly jetBurn = uniform(0);
  private readonly headBone: THREE.Object3D;
  private readonly faceAxis = new THREE.Vector3(0, 0, 1);
  private readonly aim = new THREE.Vector3();
  private readonly animatedHead = new THREE.Quaternion();
  private aimWeight = 0;
  private readonly eyesLocal: [THREE.Vector3, THREE.Vector3];
  /** The soft round glow the thrusters use, for whoever else wants one (the beams from her eyes). */
  readonly glowMap: THREE.Texture;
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
  /** Where she is in a cycle of steps, 0 to 1, shared by the gaits. */
  private phase = 0;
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
    // her eyes, in the head joint's own frame, from where they are as she stands in the file
    this.headBone = bone(MODEL.bones.head);
    this.faceAxis.applyQuaternion(this.headBone.getWorldQuaternion(new THREE.Quaternion()).invert());
    const chin = this.headBone.getWorldPosition(new THREE.Vector3());
    const top = bone(MODEL.bones.headTop).getWorldPosition(new THREE.Vector3());
    const eye = (side: number) => this.headBone.worldToLocal(new THREE.Vector3(chin.x + side * JET.eyes[2], chin.y + (top.y - chin.y) * JET.eyes[0], chin.z + JET.eyes[1]));
    this.eyesLocal = [eye(1), eye(-1)];

    // --- the clips, all running, mixed by weight
    this.mixer = new THREE.AnimationMixer(model);
    for (const name of MODEL.clips) {
      let clip = clips.find((c) => c.name === name);
      if (!clip && MODEL.optional.includes(name)) {
        console.warn(`the character model has no clip called ${name}: Floating stands in`);
        clip = clips.find((c) => c.name === 'Floating')?.clone();
      }
      if (!clip) throw new Error(`the character model has no clip called ${name}`);
      // (the file's first key is a frame in: start every clip at zero)
      const first = Math.min(...clip.tracks.map((t) => t.times[0]));
      if (first > 0) for (const t of clip.tracks) t.shift(-first);
      clip.resetDuration();
      const action = this.mixer.clipAction(clip);
      if (name === 'Hard Landing') {
        action.setLoop(THREE.LoopOnce, 1);
        action.clampWhenFinished = true;
      }
      // (the cycles of steps and the crouch are not run by the clock: their time is set, each frame)
      if (name === 'Jump' || MODEL.gaits.some((g) => g[0] === name)) action.timeScale = 0;
      if (name === 'Jump') action.time = MODEL.crouchAt;
      action.play();
      action.weight = 0;
      this.actions.set(name, action);
      this.weights.set(name, 0);
    }

    // --- the lights on her back, placed from the rest pose: along the bone, out of her back
    this.glowMap = glowTexture();
    this.glowMaterial = new THREE.SpriteMaterial({ map: this.glowMap, color: new THREE.Color(0.5, 0.85, 1.0), blending: THREE.AdditiveBlending, depthWrite: false, transparent: true });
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
    for (const n of NOZZLES.spine) nozzle(bone(MODEL.bones.spine), n);

    // --- the boot jets: a cone of flame down the line of each calf from just past the ankle, and
    // a glow at its nozzle for when it points at the camera and the cone is seen end on
    this.jetGlow = new THREE.SpriteMaterial({ map: this.glowMap, color: new THREE.Color(1, 0.7, 0.35), blending: THREE.AdditiveBlending, depthWrite: false, transparent: true, fog: false });
    // (a unit cone along +y: as wide as 1 at the nozzle, a point at the tip)
    const jetCone = new THREE.CylinderGeometry(0.06, 0.5, 1, 12, 10, true).translate(0, 0.5, 0);
    const flame = (hot: boolean, phase: number) => {
      const m = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, fog: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide });
      const at: N = positionGeometry;
      const t: N = at.y;
      // it swells a little past the nozzle and wavers more towards the tip
      const swell = sin(t.mul(3.1)).mul(0.3).add(1);
      const waver = (a: number, b: number): N => sin(t.mul(a).sub(this.jetTime.mul(b)).add(phase)).mul(0.1).mul(t);
      m.positionNode = vec3(at.x.mul(swell).add(waver(9, 41)), at.y, at.z.mul(swell).add(waver(7, 33)));
      // (bright where the cone is seen square on and nothing at its edge: a flame, not a funnel)
      const body: N = pow(abs(dot(normalView, positionViewDirection)), hot ? 0.8 : 1.7);
      const flicker = sin(t.mul(23).sub(this.jetTime.mul(67)).add(phase * 2)).mul(0.16).add(0.84);
      const near = pow(t.oneMinus(), 2);
      // white at the nozzle; the heart stays white-blue further down, the outside goes yellow and then orange
      const colour = hot ? mix(vec3(1.0, 0.72, 0.4), vec3(1.25, 1.3, 1.5), near).mul(3.2) : mix(vec3(1.0, 0.3, 0.05), vec3(1.0, 0.75, 0.4), near).mul(2.1);
      // (the harder she burns, the whiter)
      m.colorNode = mix(colour, vec3(1.3, 1.25, 1.2).mul(3), this.jetBurn.sub(1).clamp(0, 1).mul(0.6));
      m.opacityNode = body.mul(pow(t.oneMinus(), hot ? 0.9 : 1.3)).mul(flicker);
      return m;
    };
    MODEL.bones.calves.forEach((name, k) => {
      const b = bone(name);
      const child = b.children.find((c) => (c as THREE.Bone).isBone) ?? b.children[0];
      const unit = b.getWorldScale(new THREE.Vector3()).x || 1;
      const down = child.position.clone().normalize();
      const group = new THREE.Group();
      group.position.copy(child.position).addScaledVector(down, JET.past / unit);
      group.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), down);
      const outer = new THREE.Mesh(jetCone, flame(false, k * 2.3));
      const heart = new THREE.Mesh(jetCone, flame(true, k * 2.3 + 1));
      heart.scale.set(0.5, 0.62, 0.5);
      for (const m of [outer, heart]) {
        m.frustumCulled = false;
        m.renderOrder = 5;
        group.add(m);
      }
      const glow = new THREE.Sprite(this.jetGlow);
      glow.renderOrder = 5;
      group.add(glow);
      b.add(group);
      this.jets.push({ group, glow, unit, phase: k * 1.9 });
    });

    const haloMaterial = new THREE.SpriteMaterial({ map: this.glowMaterial.map, color: new THREE.Color(2.2, 1.6, 1.0), blending: THREE.AdditiveBlending, depthWrite: false, transparent: true, fog: false });
    this.halo = new THREE.Sprite(haloMaterial);
    // (a cone along the rig's -z: wide at her, to a point behind)
    const cone = new THREE.CylinderGeometry(0.02, 1, 1, 10, 1, true).rotateX(-Math.PI / 2).translate(0, 0, -0.5);
    const trailMaterial = new THREE.MeshBasicMaterial({ color: new THREE.Color(1.2, 0.75, 0.35), blending: THREE.AdditiveBlending, depthWrite: false, transparent: true, side: THREE.DoubleSide, fog: false });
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

  /** Where her eyes are, in the world: left and right. */
  eyes(): [Vec3, Vec3] {
    this.headBone.updateWorldMatrix(true, false);
    return this.eyesLocal.map((e) => {
      const p = this.headBone.localToWorld(e.clone());
      return [p.x, p.y, p.z] as Vec3;
    }) as [Vec3, Vec3];
  }

  /** Hide her when the camera has been pushed right up to her. */
  setVisible(on: boolean): void {
    this.rig.visible = on;
  }

  /**
   * Pose her for the controller's state `s`: `dt` seconds on, `lookYaw` where the camera faces,
   * `thrust` how hard the thrusters burn (0 dark, 1 cruise, more for the dash).
   */
  update(dt: number, s: FlightState, lookYaw: number, thrust: number, beamPitch?: number): void {
    this.t += dt;
    const choice = animationFor(s);

    // --- the clips: weights ease to what is asked; the landing clip is held or started when asked
    const key = `${choice.set}:${choice.play}`;
    if (key !== this.last) {
      this.last = key;
      if (choice.set === 'Hard Landing') {
        const a = this.actions.get(choice.set)!;
        a.reset();
        a.time = 0;
        a.paused = choice.play !== 'run';
      }
    }
    const share = new Map<Clip, number>(MODEL.clips.map((name) => [name, 0]));
    if (choice.set === 'flight') {
      share.set('Flying', choice.fly);
      share.set('Floating', 1 - choice.fly);
    } else if (choice.set === 'air') share.set('Falling', 1);
    else if (choice.set === 'Hard Landing') share.set('Hard Landing', 1);
    else {
      // on foot: standing, the gaits mixed by how fast she goes, and the crouch over them
      const gait = gaitMix(choice.speed);
      const up = 1 - 0.9 * choice.crouch;
      share.set('Idle', gait.idle * up);
      share.set('Walking', gait.walk * up);
      share.set('Running', gait.run * up);
      share.set('Sprint', gait.sprint * up);
      share.set('Jump', 0.9 * choice.crouch);
      // her feet keep step with the ground: the cycle turns as fast as her speed asks, up to a limit
      this.phase = (this.phase + gait.rate * dt) % 1;
    }
    for (const [name] of MODEL.gaits) {
      const a = this.actions.get(name)!;
      a.time = this.phase * a.getClip().duration;
    }
    this.actions.get('Jump')!.time = MODEL.crouchAt;
    // (a jump leaves the ground at once, and a landing is on its feet at once: the mix moves faster then)
    const k = this.started ? ease(choice.set === 'air' || choice.set === 'foot' ? 22 : 14, dt) : 1;
    for (const name of MODEL.clips) {
      const w = this.weights.get(name)! + (share.get(name)! - this.weights.get(name)!) * k;
      this.weights.set(name, w);
      this.actions.get(name)!.weight = w;
    }
    if (this.aimWeight > 0) this.headBone.quaternion.copy(this.animatedHead);
    this.mixer.update(dt);

    // --- the body's attitude. Hovering: upright, facing where the camera looks, leaning the way
    // she moves. At speed: her length along her velocity, rolled into the turn. Mixed as the clips are.
    const vel = new THREE.Vector3(...s.vel);
    const speed = vel.length();
    const prone = s.mode === 'flying' && !s.brace ? choice.fly : 0;
    // (in the air she faces where the camera looks; on foot, the way she is going)
    const toward = s.mode === 'landed' && beamPitch === undefined ? s.facing : lookYaw;
    const turn = Math.atan2(Math.sin(toward - this.yaw), Math.cos(toward - this.yaw));
    const most = (s.mode === 'landed' ? 30 : 10) * dt;
    this.yaw += this.started ? Math.max(-most, Math.min(most, turn)) : turn;
    const facing = new THREE.Vector3(Math.cos(this.yaw), Math.sin(this.yaw), 0);
    // (she leans the way she moves: hovering, and a little into the sprint)
    const lean =
      s.mode === 'flying' ? new THREE.Vector3(vel.x, vel.y, 0).multiplyScalar(0.36 / FLIGHT.hoverSpeed).clampLength(0, 0.45)
      : s.mode === 'landed' ? new THREE.Vector3(vel.x, vel.y, 0).multiplyScalar(0.3 / FOOT.sprintSpeed)
      : new THREE.Vector3();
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

    // Direct her gaze into the cut while preserving the neck motion in the flight and foot clips.
    if (beamPitch !== undefined) this.aim.set(Math.cos(lookYaw) * Math.cos(beamPitch),
      Math.sin(lookYaw) * Math.cos(beamPitch), Math.sin(beamPitch));
    this.aimWeight += ((beamPitch === undefined ? 0 : 1) - this.aimWeight) * ease(22, dt);
    if (this.aimWeight < 0.002) this.aimWeight = 0;
    if (this.aimWeight > 0) {
      this.animatedHead.copy(this.headBone.quaternion);
      const head = this.headBone.getWorldQuaternion(new THREE.Quaternion());
      const forward = this.faceAxis.clone().applyQuaternion(head);
      const turn = new THREE.Quaternion().setFromUnitVectors(forward, this.aim);
      const rotation = new THREE.Quaternion().rotateTowards(turn, 1.12 * this.aimWeight);
      const local = this.headBone.parent!.getWorldQuaternion(new THREE.Quaternion()).invert();
      this.headBone.quaternion.copy(local.multiply(rotation).multiply(head));
    }

    // --- where the model sits in the rig. In the air her hips are at the capsule's middle; on
    // the ground her lowest foot is on what the capsule rests on.
    this.rig.updateMatrixWorld(true);
    const local = (b: THREE.Object3D) => this.model.worldToLocal(b.getWorldPosition(new THREE.Vector3()));
    const target = new THREE.Vector3();
    if (choice.set === 'foot') target.set(0, -(FLIGHT.radius + FLIGHT.skin) - MODEL.floor, 0);
    else if (s.mode === 'landed') {
      const sole = Math.min(...this.ankles.map((b) => local(b).y - this.ankleHeight), ...this.toes.map((b) => local(b).y - this.toeHeight));
      target.set(0, -(FLIGHT.radius + FLIGHT.skin) - sole, 0);
    } else target.copy(local(this.hips)).negate();
    if (this.started) this.offset.lerp(target, ease(choice.set === 'foot' || choice.set === 'air' ? 20 : 12, dt));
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
    // the boot jets: longer, wider and whiter the harder they burn
    this.jetTime.value = this.t;
    this.jetBurn.value = this.glow;
    const length = along(JET.length, this.glow);
    const width = along(JET.width, this.glow);
    for (const j of this.jets) {
      const gust = 1 + 0.1 * Math.sin(this.t * 53 + j.phase) + 0.06 * Math.sin(this.t * 97 + j.phase * 3);
      j.group.scale.set(width / j.unit, Math.max(0.001, (length * gust) / j.unit), width / j.unit);
      // (the glow is a child of the stretched group: undo the stretch so it stays round)
      const g = width * JET.glow * (0.9 + 0.1 * gust);
      j.glow.scale.set(g / width, g / Math.max(0.001, length * gust), 1);
    }
    const warm = Math.min(1, this.glow);
    this.jetGlow.color.setRGB(1.2 + 1.3 * warm, 0.75 + 1.1 * warm, 0.35 + 1.0 * warm);
    this.jetGlow.opacity = Math.min(1, this.glow * 3);
    // (the thrust is over 1 only in a dash and its wind-up)
    const dash = Math.max(0, Math.min(1, this.glow - 1));
    this.halo.scale.setScalar(Math.max(0.001, 2.4 * dash));
    this.trail.scale.set(0.11, 0.11, Math.max(0.001, speed * 0.032 * dash));
    this.dashMaterials[0].opacity = 0.8 * dash;
    this.dashMaterials[1].opacity = 0.5 * dash;
    this.started = true;
  }
}

/**
 * On foot at `speed` m/s: the share of standing and of each gait in the mix, and how fast the
 * shared cycle of steps turns (cycles a second) for her feet to keep step with the ground.
 */
export function gaitMix(speed: number): { idle: number; walk: number; run: number; sprint: number; rate: number } {
  const [[, walkAt], [, runAt], [, sprintAt]] = MODEL.gaits;
  const share = (a: number, b: number) => Math.max(0, Math.min(1, (speed - a) / (b - a)));
  const sprint = share(MODEL.sprintFrom[0], MODEL.sprintFrom[1]);
  const moving = share(0, walkAt);
  const running = share(walkAt, runAt);
  const mix = { idle: 1 - moving, walk: moving * (1 - running), run: moving * running * (1 - sprint), sprint: moving * running * sprint };
  // each gait would turn at its own rate for this speed; the mix turns at their mean
  const rate = (name: 'Walking' | 'Running' | 'Sprint', at: number) => Math.min(MODEL.fastest, speed / at) / CYCLE[name];
  return { ...mix, rate: speed < 0.05 ? 0 : (mix.walk * rate('Walking', walkAt) + mix.run * rate('Running', runAt) + mix.sprint * rate('Sprint', sprintAt)) / Math.max(1e-6, mix.walk + mix.run + mix.sprint) };
}
/** Seconds one cycle of each gait lasts, as made. */
const CYCLE = { Walking: 31 / 30, Running: 19 / 30, Sprint: 16 / 30 };

/** The turn that takes the model's axes (left +x, up +y, forward +z) to `forward` and, as nearly as it can, `up`. */
function frame(forward: THREE.Vector3, up: THREE.Vector3): THREE.Quaternion {
  const f = forward.clone().normalize();
  const left = up.clone().cross(f).normalize();
  const u = f.clone().cross(left);
  return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(left, u, f));
}
