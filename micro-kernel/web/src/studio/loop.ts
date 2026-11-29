/**
 * Looping a part of the song with the mix as it is now.
 *
 * The transport plays renders, so a mute or a solo is not heard until the
 * mix is rendered again. A loop closes that gap for a few bars: it renders
 * just its bars (the kernel's plan renderer, with a pre-roll so reverbs are
 * running), loops them sample-exactly on the audio clock, and renders them
 * again whenever the session changes. The new take is swapped in at the
 * same point of the loop with a short crossfade, so a mute lands within
 * seconds without the loop restarting.
 */

import type { Player } from './player';
import type { Store } from './store';

export interface LoopRegion {
  /** 1-based, inclusive, as plans and the ruler count bars. */
  from: number;
  to: number;
  label: string;
}

export class Looper {
  region: LoopRegion | null = null;
  updating = false;
  private ctx: AudioContext | null = null;
  private src: AudioBufferSourceNode | null = null;
  private gain: GainNode | null = null;
  private t0 = 0;
  private dur = 0;
  private raf = 0;
  private timer = 0;
  private pending = false;
  private listeners = new Set<() => void>();

  constructor(private store: Store, private player: Player) {
    // any change to the mix while looping: hear it on the next take
    store.on('session', () => {
      if (!this.region) return;
      clearTimeout(this.timer);
      this.timer = window.setTimeout(() => void this.take(), 250);
    });
    // the transport starting takes over from the loop
    player.audio.addEventListener('play', () => this.stop());
  }

  onChange(fn: () => void): void {
    this.listeners.add(fn);
  }

  private changed() {
    this.listeners.forEach((f) => f());
  }

  get playing(): boolean {
    return this.region !== null;
  }

  /** Start (seconds of song time) and end of the loop. */
  get span(): [number, number] | null {
    const r = this.region;
    if (!r) return null;
    const bs = this.store.barSeconds;
    return [(r.from - 1) * bs, r.to * bs];
  }

  /** The bars a span of song time covers. */
  barsOf(start: number, end: number): [number, number] {
    const bs = this.store.barSeconds;
    const a = Math.floor(start / bs + 1e-6) + 1;
    const b = Math.max(a, Math.ceil(end / bs - 1e-6));
    return [a, b];
  }

  /** Loop these bars, or stop if they are already looping. */
  async toggle(region: LoopRegion): Promise<void> {
    if (this.region && this.region.from === region.from && this.region.to === region.to) return this.stop();
    await this.start(region);
  }

  async start(region: LoopRegion): Promise<void> {
    this.player.pause();
    const moving = this.src !== null;
    this.region = region;
    this.changed();
    // a new region starts from its top; the same region keeps its phase
    if (moving) this.stopSource();
    await this.take();
  }

  /** Render the loop's bars with the session as it is now, and swap them in. */
  private async take(): Promise<void> {
    const region = this.region;
    if (!region) return;
    if (this.updating) {
      this.pending = true;
      return;
    }
    this.updating = true;
    this.changed();
    try {
      this.ctx ??= new AudioContext();
      await this.ctx.resume();
      const src = `plan loop\nrange bars ${region.from}-${region.to}\npreroll 2s\npass loop\n  play loop\n`;
      const report = await this.store.api.renderPlan(src);
      const pass = report.passes[0];
      if (!pass) throw new Error('nothing rendered');
      const res = await fetch(this.store.api.media(pass.url));
      if (!res.ok) throw new Error(`the loop's audio: ${res.status}`);
      const buf = await this.ctx.decodeAudioData(await res.arrayBuffer());
      if (this.region !== region) return; // stopped or moved meanwhile
      this.swap(buf);
    } catch (e) {
      this.store.say(`loop: ${(e as Error).message}`, 'error');
      if (!this.src) this.stop();
    } finally {
      this.updating = false;
      this.changed();
      if (this.pending && this.region) {
        this.pending = false;
        void this.take();
      }
    }
  }

  private swap(buf: AudioBuffer) {
    const ctx = this.ctx!;
    const at = ctx.currentTime + 0.03;
    const fade = 0.025;
    const phase = this.src && this.dur ? (((at - this.t0) % this.dur) + this.dur) % this.dur : 0;
    const offset = phase % buf.duration;
    const g = ctx.createGain();
    g.gain.setValueAtTime(this.src ? 0 : 1, at);
    if (this.src) g.gain.linearRampToValueAtTime(1, at + fade);
    const s = ctx.createBufferSource();
    s.buffer = buf;
    s.loop = true;
    s.connect(g).connect(ctx.destination);
    s.start(at, offset);
    if (this.src && this.gain) {
      this.gain.gain.setValueAtTime(1, at);
      this.gain.gain.linearRampToValueAtTime(0, at + fade);
      this.src.stop(at + fade + 0.01);
    }
    this.src = s;
    this.gain = g;
    this.t0 = at - offset;
    this.dur = buf.duration;
    this.store.playing = true;
    cancelAnimationFrame(this.raf);
    const tick = () => {
      const span = this.span;
      if (!this.ctx || !span || !this.dur) return;
      const into = Math.max(0, this.ctx.currentTime - this.t0) % this.dur;
      this.store.playhead = span[0] + into;
      this.store.emit('playhead');
      this.raf = requestAnimationFrame(tick);
    };
    this.raf = requestAnimationFrame(tick);
  }

  private stopSource() {
    try {
      this.src?.stop();
    } catch {
      /* never started */
    }
    this.src = null;
    this.gain = null;
    this.dur = 0;
  }

  stop(): void {
    if (!this.region && !this.src) return;
    clearTimeout(this.timer);
    this.pending = false;
    this.stopSource();
    cancelAnimationFrame(this.raf);
    this.region = null;
    this.store.playing = false;
    this.store.emit('playhead');
    this.changed();
  }
}
