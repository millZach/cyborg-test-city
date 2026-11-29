import type { Vec3 } from '../world/api.ts';

type Impact = 'fuel-blast' | 'concrete-failure' | 'window-shatter';
type Loop = 'eye-beam' | 'flight-jets';
const clips = ['eye-beam', 'flight-jets', 'fuel-blast', 'concrete-failure', 'window-shatter'] as const;
type Clip = (typeof clips)[number];
const impactMix = {
  'fuel-blast': { volume: 0.84, near: 24, cooldown: 0.08 },
  'concrete-failure': { volume: 0.65, near: 26, cooldown: 0.4 },
  'window-shatter': { volume: 0.52, near: 12, cooldown: 0.14 },
};

// Crossfade the tail into the sustain before wrapping. The original onset plays once.
function prepareLoop(buffer: AudioBuffer): void {
  const start = Math.round(buffer.sampleRate * 0.46);
  const end = Math.round((buffer.duration - 0.35) * buffer.sampleRate);
  const fade = Math.round(buffer.sampleRate * 0.08);
  for (let c = 0; c < buffer.numberOfChannels; c++) {
    const data = buffer.getChannelData(c);
    for (let i = 0; i < fade; i++) {
      const weight = i / (fade - 1);
      data[end - fade + i] = data[end - fade + i] * (1 - weight) + data[start - fade + i] * weight;
    }
  }
}

/** Beam and jet loops, plus world impacts mixed relative to the active camera. */
export class CitySound {
  private ctx?: AudioContext;
  private output?: DynamicsCompressorNode;
  private enabled = false;
  private ear: Vec3 = [0, 0, 0];
  private yaw = 0;
  private readonly buffers = new Map<Clip, AudioBuffer>();
  private readonly loops = new Map<Loop, { source: AudioBufferSourceNode; gain: GainNode }>();
  private readonly shots = new Set<AudioBufferSourceNode>();
  private readonly pending = new Map<Impact, { level: number; pan: number; time: number }>();
  private readonly last = new Map<Impact, number>();

  constructor(private readonly base: string) {}

  unlock(): void {
    if (document.hidden) return;
    const returning = !this.enabled;
    this.enabled = true;
    if (!this.ctx) {
      const ctx = this.ctx = new AudioContext({ latencyHint: 'interactive' });
      this.output = ctx.createDynamicsCompressor();
      this.output.threshold.value = -9;
      this.output.ratio.value = 5;
      const master = ctx.createGain();
      master.gain.value = 0.72;
      this.output.connect(master).connect(ctx.destination);
      for (const clip of clips) {
        void fetch(this.base + 'sounds/' + clip + '.mp3')
          .then(response => {
            if (!response.ok) throw new Error(String(response.status));
            return response.arrayBuffer();
          })
          .then(bytes => ctx.decodeAudioData(bytes))
          .then(buffer => {
            if (clip === 'eye-beam' || clip === 'flight-jets') prepareLoop(buffer);
            this.buffers.set(clip, buffer);
          }).catch(error => console.warn('Could not load sound', clip, error));
      }
    }
    // Focus can return while a suspend from the old focus state is still queued.
    if (returning || this.ctx.state === 'suspended') void this.ctx.resume().catch(() => {});
  }

  listen(eye: Vec3, yaw: number): void {
    this.ear = eye;
    this.yaw = yaw;
  }

  impact(clip: Impact, at: Vec3, amount = 1): void {
    if (!this.enabled || !this.ctx) return;
    const dx = at[0] - this.ear[0], dy = at[1] - this.ear[1];
    const distance = Math.hypot(dx, dy, at[2] - this.ear[2]);
    const mix = impactMix[clip];
    const level = mix.volume * amount / (1 + (distance / mix.near) ** 1.4);
    const time = this.ctx.currentTime;
    if (level < 0.008 || time - (this.last.get(clip) ?? -10) < mix.cooldown) return;
    if (level <= (this.pending.get(clip)?.level ?? 0)) return;
    const pan = (dx * Math.sin(this.yaw) - dy * Math.cos(this.yaw)) / Math.max(mix.near, distance);
    this.pending.set(clip, { level, pan, time });
  }

  update(beam: boolean, thrust: number): void {
    const ctx = this.ctx;
    if (!this.enabled || !ctx || ctx.state !== 'running') return;
    this.loop('eye-beam', beam ? 0.34 : 0, 1);
    this.loop('flight-jets', thrust > 0.01 ? 0.075 + Math.min(thrust, 2) * 0.095 : 0, 0.84 + Math.min(thrust, 2) * 0.23);
    for (const [clip, hit] of this.pending) {
      const buffer = this.buffers.get(clip);
      if (!buffer && ctx.currentTime - hit.time < 0.25) continue;
      this.pending.delete(clip);
      if (!buffer || this.shots.size >= 10) continue;
      const source = ctx.createBufferSource();
      source.buffer = buffer;
      source.playbackRate.value = 0.94 + Math.random() * 0.12;
      const gain = ctx.createGain(), pan = ctx.createStereoPanner();
      gain.gain.value = hit.level;
      pan.pan.value = hit.pan;
      source.connect(gain).connect(pan).connect(this.output!);
      source.onended = () => { this.shots.delete(source); source.disconnect(); gain.disconnect(); pan.disconnect(); };
      this.shots.add(source);
      this.last.set(clip, ctx.currentTime);
      source.start();
    }
  }

  private loop(clip: Loop, level: number, rate: number): void {
    const ctx = this.ctx!, now = ctx.currentTime;
    let voice = this.loops.get(clip);
    if (!voice && level > 0) {
      const buffer = this.buffers.get(clip);
      if (!buffer) return;
      const source = ctx.createBufferSource(), gain = ctx.createGain();
      source.buffer = buffer;
      source.loop = true;
      source.loopStart = 0.46;
      source.loopEnd = buffer.duration - 0.35;
      gain.gain.value = 0;
      source.connect(gain).connect(this.output!);
      source.onended = () => { source.disconnect(); gain.disconnect(); };
      source.start();
      voice = { source, gain };
      this.loops.set(clip, voice);
    }
    if (!voice) return;
    voice.gain.gain.setTargetAtTime(level, now, level > 0 ? 0.025 : 0.016);
    voice.source.playbackRate.setTargetAtTime(rate, now, 0.09);
    if (level === 0) {
      voice.source.stop(now + 0.075);
      this.loops.delete(clip);
    }
  }

  reset(): void {
    for (const { source } of this.loops.values()) source.stop();
    for (const source of this.shots) source.stop();
    this.loops.clear();
    this.shots.clear();
    this.pending.clear();
    this.last.clear();
  }

  pause(): void {
    this.enabled = false;
    this.reset();
    const ctx = this.ctx;
    if (ctx?.state === 'running') {
      void ctx.suspend().then(() => { if (this.enabled) return ctx.resume(); }).catch(() => {});
    }
  }
}
