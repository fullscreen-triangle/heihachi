/**
 * Playing a plan: every pass rendered by the kernel, then played one after
 * another, each looped as many times as it asks, with no gap between loops.
 *
 * The passes are decoded into Web Audio buffers and scheduled ahead on the
 * audio clock, so a loop restarts on the exact sample. The arrangement's
 * playhead follows the loop inside the song.
 */

import type { Measurement } from './api';
import type { Player } from './player';
import type { Store } from './store';

export interface PlanPass {
  index: number;
  name: string;
  start: number;
  end: number;
  /** 0 means until stopped. */
  play: number;
  changes: string[];
  summary?: string;
  url: string;
  measurements: Measurement[];
}

export interface PlanReport {
  name: string;
  slug: string;
  passes: PlanPass[];
  notes: string[];
  seconds: number;
}

interface Slot {
  pass: number;
  loop: number;
  t0: number;
  dur: number;
}

export class PlanPlayer {
  report: PlanReport | null = null;
  /** What is playing now: pass index, loop number (from 1), loops in the pass. */
  now: { pass: number; loop: number; of: number } | null = null;
  rendering: string | null = null;
  private ctx: AudioContext | null = null;
  private nodes: AudioBufferSourceNode[] = [];
  private slots: Slot[] = [];
  private raf = 0;
  private listeners = new Set<() => void>();

  constructor(private store: Store, private player: Player) {}

  onChange(fn: () => void): void {
    this.listeners.add(fn);
  }

  private changed() {
    this.listeners.forEach((f) => f());
  }

  get playing(): boolean {
    return this.now !== null;
  }

  /** Render a plan's passes in the kernel, then play them. */
  async renderAndPlay(source: string, name: string): Promise<PlanReport> {
    this.stop();
    this.rendering = name;
    this.changed();
    try {
      const report = await this.store.api.renderPlan(source);
      this.store.say(`plan ${report.name}: ${report.passes.length} passes rendered in ${report.seconds.toFixed(1)} s`);
      await this.play(report);
      return report;
    } finally {
      this.rendering = null;
      this.changed();
    }
  }

  async play(report: PlanReport): Promise<void> {
    this.stop();
    this.player.pause();
    this.ctx ??= new AudioContext();
    await this.ctx.resume();
    const ctx = this.ctx;
    const buffers = await Promise.all(
      report.passes.map(async (p) => {
        // not from the cache: a plan rendered again within a second would come back as it was
        const res = await fetch(this.store.api.media(p.url), { cache: 'no-store' });
        if (!res.ok) throw new Error(`pass ${p.index + 1}: ${res.status}`);
        return ctx.decodeAudioData(await res.arrayBuffer());
      }),
    );
    this.report = report;
    this.slots = [];
    let t = ctx.currentTime + 0.12;
    report.passes.forEach((p, i) => {
      const buf = buffers[i];
      const forever = p.play === 0;
      const loops = forever ? 1 : p.play;
      for (let k = 0; k < loops; k++) {
        const src = ctx.createBufferSource();
        src.buffer = buf;
        src.loop = forever;
        src.connect(ctx.destination);
        src.start(t);
        this.nodes.push(src);
        this.slots.push({ pass: i, loop: k + 1, t0: t, dur: forever ? Infinity : buf.duration });
        t += buf.duration;
      }
    });
    const last = this.nodes[this.nodes.length - 1];
    if (last && !last.loop) last.onended = () => this.stop();
    this.store.playing = true;
    const tick = () => {
      if (!this.ctx || !this.report) return;
      const now = this.ctx.currentTime;
      const slot = [...this.slots].reverse().find((s) => now >= s.t0) ?? this.slots[0];
      if (slot) {
        const p = this.report.passes[slot.pass];
        const len = p.end - p.start;
        const into = Math.max(0, now - slot.t0);
        const loopsDone = slot.dur === Infinity ? Math.floor(into / len) : 0;
        const of = p.play === 0 ? 0 : p.play;
        const loop = slot.dur === Infinity ? loopsDone + 1 : slot.loop;
        if (!this.now || this.now.pass !== slot.pass || this.now.loop !== loop) {
          this.now = { pass: slot.pass, loop, of };
          this.changed();
        }
        this.store.playhead = p.start + (into % len);
        this.store.emit('playhead');
      }
      this.raf = requestAnimationFrame(tick);
    };
    this.now = { pass: 0, loop: 1, of: report.passes[0]?.play ?? 1 };
    this.changed();
    this.raf = requestAnimationFrame(tick);
  }

  stop(): void {
    for (const n of this.nodes) {
      n.onended = null;
      try {
        n.stop();
      } catch {
        /* never started */
      }
    }
    this.nodes = [];
    this.slots = [];
    cancelAnimationFrame(this.raf);
    if (this.now) {
      this.now = null;
      this.store.playing = false;
      this.store.emit('playhead');
      this.changed();
    }
  }
}
