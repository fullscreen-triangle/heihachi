/**
 * Playing the session.
 *
 * The session and its edit scripts are the state. Audio is only what they
 * sound like, so it is computed when something plays, for the bars that
 * play, held in memory, and never written to the project. Selecting,
 * moving or deleting a clip computes nothing unless something is playing.
 * (A render, F5, is different: a bounce you ask for, kept and measured.)
 *
 * Two ways, one engine:
 *
 * - a **loop**: a few bars (with a pre-roll so reverbs are running), looped
 *   sample-exactly on the audio clock;
 * - a **run**: the song from a moment on, a few bars at a time just ahead
 *   of the playhead, each stretch starting on the sample the one before
 *   ends.
 *
 * When the session changes while it plays, the bars under the playhead are
 * computed again and take over at the same point of the song with a short
 * crossfade, so a mute lands within about a second and nothing restarts.
 * Bars already computed for the session as it is are kept until it changes,
 * so moving the playhead back into them plays at once.
 *
 * The song's own loop (`loop = bars 1-16` in an edit, kept in the session)
 * is the loop Play starts. The audio clock the song plays on is also the
 * clock of what plays along with it: the sample player asks `songAt` where
 * the song is at a moment of that clock, and starts its samples there.
 */

import { same } from './mixdiff';
import type { Player } from './player';
import type { Store } from './store';

export interface LoopRegion {
  /** 1-based, inclusive, as plans and the ruler count bars. */
  from: number;
  to: number;
  label: string;
  /** The song's own loop (`loop = …` in the session), which Play goes round. */
  song?: boolean;
}

/** One stretch of a run, scheduled on the audio clock. */
interface Piece {
  src: AudioBufferSourceNode;
  gain: GainNode;
  /** Song seconds it covers. */
  from: number;
  to: number;
  /** The session it heard: `gen` at the time it was asked for. */
  gen: number;
  started: boolean;
}

/** Bars of the first stretch after a start or a change (short, so it comes
 * quickly), and of the ones that follow. */
const FIRST_BARS = 4;
const NEXT_BARS = 8;
const FADE = 0.025;
/** How much computed audio is kept for the session as it is, in seconds. */
const KEEP_SECONDS = 360;

export class Looper {
  region: LoopRegion | null = null;
  /** Playing on from a moment with the mix as it is (not a loop). */
  running = false;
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
  // a run
  private pieces: Piece[] = [];
  /** Counts the session's changes: a piece of an older count is stale. */
  private gen = 0;
  /** Once something sounds: frame `song` of the song is heard at frame
   * `clock` of the audio clock. Whole frames, so that every stretch starts
   * on a sample: a start between two samples makes the browser interpolate,
   * and what is heard is then no longer the render. */
  private anchor: { clock: number; song: number } | null = null;
  /** Where a run starts, until its first piece sounds. */
  private want = 0;
  private feeding = false;
  private first = FIRST_BARS;
  /** Stretches computed for the session as it is now, oldest first. A
   * change of the session empties it. */
  private kept: { buf: AudioBuffer; start: number }[] = [];
  /** The same for loops, by their bars. */
  private keptLoops = new Map<string, AudioBuffer>();
  /** The session the last change was heard from, and how many there were. */
  private heard: Store['session'] = null;
  private mix = 0;
  /** Where in a loop (seconds from its top) the next take comes in, once. */
  private enter: number | undefined;
  /** What plays along with the song on its clock (the sample player): true
   * while it sounds, so the clock is not replaced under it. */
  guest: (() => boolean) | null = null;
  private movedListeners = new Set<() => void>();

  constructor(private store: Store, private player: Player) {
    this.heard = store.session;
    // any change to the mix: hear it on the next take
    store.on('session', () => {
      // the session is announced more than once per change (by the control
      // that made it, then by the kernel): only a change of what it holds counts
      if (this.heard && store.session && same(this.heard, store.session)) return;
      this.heard = store.session;
      this.mix += 1;
      this.kept = [];
      this.keptLoops.clear();
      if (this.region) {
        clearTimeout(this.timer);
        this.timer = window.setTimeout(() => void this.take(), 250);
      } else if (this.running) {
        this.gen += 1;
        void this.feed();
      }
    });
    // the transport starting takes over from the loop or the run
    player.audio.addEventListener('play', () => {
      if (!this.handing) this.stop();
    });
  }

  onChange(fn: () => void): void {
    this.listeners.add(fn);
  }

  private changed() {
    this.listeners.forEach((f) => f());
  }

  /** Told when the song starts sounding or jumps: what plays along with it
   * finds its place again. */
  onMoved(fn: () => void): void {
    this.movedListeners.add(fn);
  }

  private moved() {
    this.movedListeners.forEach((f) => f());
  }

  /** The song position (seconds) heard at a moment of the audio clock, or
   * null while the song does not sound. */
  songAt(clock: number): number | null {
    if (!this.ctx) return null;
    if (this.region) {
      const span = this.span;
      if (!span || !this.src || !this.dur) return null;
      return span[0] + ((((clock - this.t0) % this.dur) + this.dur) % this.dur);
    }
    if (this.running && this.anchor) return this.positionAt(clock);
    return null;
  }

  /** A loop or a run is what is heard. */
  get playing(): boolean {
    return this.region !== null || this.running;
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

  /** The audio clock the song plays on. The sample player plays on the same
   * one, so a sample started at a moment of the song stays there. */
  audio(): AudioContext {
    // at the session's rate, so a take is played sample for sample and two
    // stretches of a run meet exactly
    const rate = this.store.session?.sample_rate;
    if (this.ctx && rate && this.ctx.sampleRate !== rate && !this.src && !this.pieces.length && !this.guest?.()) {
      void this.ctx.close();
      this.ctx = null;
    }
    if (!this.ctx) {
      try {
        this.ctx = new AudioContext(rate ? { sampleRate: rate } : undefined);
      } catch {
        this.ctx = new AudioContext();
      }
    }
    if (this.ctx.state === 'suspended') void this.ctx.resume();
    return this.ctx;
  }

  private async context(): Promise<AudioContext> {
    const ctx = this.audio();
    await ctx.resume();
    return ctx;
  }

  /** Bars `from`..`to` (1-based, inclusive) as the session sounds now, from
   * the kernel's memory to this one: no file is written. With the audio,
   * the frame of the song it starts on. */
  private async bars(from: number, to: number): Promise<{ buf: AudioBuffer; start: number }> {
    const ctx = await this.context();
    const got = await this.store.api.playBars(from, to);
    const buf = await ctx.decodeAudioData(got.bytes);
    // the kernel cuts at whole frames of the session
    const rate = this.store.session?.sample_rate ?? ctx.sampleRate;
    const start = ctx.sampleRate === rate ? got.start : Math.round((got.start / rate) * ctx.sampleRate);
    return { buf, start };
  }

  /** Keep a stretch for as long as the session stays as it is. */
  private keep(got: { buf: AudioBuffer; start: number }) {
    this.kept.push(got);
    let total = this.kept.reduce((n, k) => n + k.buf.duration, 0);
    while (total > KEEP_SECONDS && this.kept.length > 1) total -= this.kept.shift()!.buf.duration;
  }

  // ── a loop ──────────────────────────────────────────────────────────

  /** Loop these bars, or stop if they are already looping. */
  async toggle(region: LoopRegion): Promise<void> {
    if (this.region && this.region.from === region.from && this.region.to === region.to) return this.stop();
    await this.start(region);
  }

  /** Loop these bars: from their top, or from `from` (song seconds) when
   * that moment is inside them. */
  async start(region: LoopRegion, from?: number): Promise<void> {
    this.player.pause();
    this.endRun();
    const moving = this.src !== null;
    this.region = region;
    const span = this.span;
    this.enter = span && from !== undefined && from > span[0] && from < span[1] - 0.05 ? from - span[0] : undefined;
    this.changed();
    // a new region starts from its top; the same region keeps its phase
    if (moving) this.stopSource();
    await this.take();
  }

  /** Move a playing loop to a moment of the song inside it. False when
   * no loop plays or the moment is outside its bars. */
  jump(seconds: number): boolean {
    const span = this.span;
    const buf = this.src?.buffer;
    if (!span || !buf || seconds < span[0] || seconds >= span[1]) return false;
    this.enter = seconds - span[0];
    this.swap(buf);
    return true;
  }

  /** Render the loop's bars with the session as it is now, and swap them in. */
  private async take(): Promise<void> {
    const region = this.region;
    if (!region) return;
    if (this.updating) {
      this.pending = true;
      return;
    }
    const key = `${region.from}-${region.to}`;
    const have = this.keptLoops.get(key);
    if (have) {
      await this.context();
      if (this.region === region) this.swap(have);
      return;
    }
    this.updating = true;
    this.changed();
    try {
      // kept only if the session is still the one these bars were computed from
      const mix = this.mix;
      const { buf } = await this.bars(region.from, region.to);
      if (this.mix === mix) this.keptLoops.set(key, buf);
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
    const rate = ctx.sampleRate;
    // on whole frames, as a run is (see `anchor`)
    const at = Math.round((ctx.currentTime + 0.03) * rate) / rate;
    // where the loop is; or where it was asked to come in; or its top
    const enter = this.enter;
    this.enter = undefined;
    const jumped = enter !== undefined || !this.src;
    const phase = enter !== undefined ? enter : this.src && this.dur ? (((at - this.t0) % this.dur) + this.dur) % this.dur : 0;
    const offset = (Math.round(phase * rate) % buf.length) / rate;
    const g = ctx.createGain();
    g.gain.setValueAtTime(this.src ? 0 : 1, at);
    if (this.src) g.gain.linearRampToValueAtTime(1, at + FADE);
    const s = ctx.createBufferSource();
    s.buffer = buf;
    s.loop = true;
    s.connect(g).connect(ctx.destination);
    s.start(at, offset);
    if (this.src && this.gain) {
      this.gain.gain.setValueAtTime(1, at);
      this.gain.gain.linearRampToValueAtTime(0, at + FADE);
      this.src.stop(at + FADE + 0.01);
    }
    this.src = s;
    this.gain = g;
    this.t0 = at - offset;
    this.dur = buf.duration;
    this.store.playing = true;
    this.follow();
    if (jumped) this.moved();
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

  // ── a run ───────────────────────────────────────────────────────────

  /** Where the song ends: the last clip's end and the tail after it. */
  private songEnd(): number {
    return this.store.songLength() + (this.store.session?.tail_seconds ?? 0);
  }

  /** The song position (seconds) at a moment of the audio clock. */
  private positionAt(clock: number): number {
    if (this.anchor && this.ctx) return (this.anchor.song + (clock * this.ctx.sampleRate - this.anchor.clock)) / this.ctx.sampleRate;
    if (this.handing && this.ctx) return this.player.position() + (clock - this.ctx.currentTime);
    return this.want;
  }

  /** The transport's render is still sounding and hands over to the run
   * when its first piece is ready. */
  private handing = false;

  /** Play on from a song position with the session as it is now. Called
   * while the transport plays a render, it takes over where the song is. */
  async run(from: number): Promise<void> {
    if (!this.store.session) return;
    // the loop gives way
    if (this.region) {
      clearTimeout(this.timer);
      this.pending = false;
      this.stopSource();
      this.region = null;
    }
    this.handing = !this.player.audio.paused && this.player.source === 'render';
    if (!this.handing) this.player.pause();
    this.dropPieces(FADE);
    this.anchor = null;
    this.want = from >= this.songEnd() - 0.05 ? 0 : Math.max(0, from);
    this.first = FIRST_BARS;
    this.gen += 1;
    this.running = true;
    this.store.playhead = this.handing ? this.player.position() : this.want;
    this.changed();
    await this.context();
    this.follow();
    await this.feed();
  }

  /** The one worker of a run: keeps the bars under and ahead of the
   * playhead rendered with the session as it is. */
  private async feed(): Promise<void> {
    if (this.feeding) return; // the worker running sees `gen` move
    this.feeding = true;
    try {
      while (this.running) {
        const ctx = await this.context();
        const bs = this.store.barSeconds;
        const total = Math.max(1, Math.ceil(this.songEnd() / bs - 1e-6));
        const gen = this.gen;
        const last = this.pieces[this.pieces.length - 1];
        const fresh = !last || last.gen !== gen;
        let bar: number; // 0-based
        let n: number;
        if (fresh) {
          // nothing sounding has heard the session as it is: the bars under the playhead, now
          bar = Math.floor(this.positionAt(ctx.currentTime) / bs + 1e-6);
          n = this.first;
        } else {
          if (last.to >= total * bs - 1e-3 || !last.started) {
            // the end of the song is rendered, or the next stretch is waiting its turn
            await new Promise((r) => setTimeout(r, 120));
            continue;
          }
          bar = Math.round(last.to / bs);
          n = NEXT_BARS;
        }
        n = Math.min(n, total - bar);
        if (n <= 0) {
          if (fresh) this.endOfSong();
          else await new Promise((r) => setTimeout(r, 120));
          continue;
        }
        // already computed for the session as it is: play it, compute nothing
        const rate = ctx.sampleRate;
        const have = fresh
          ? this.kept.find((k) => {
              const pos = Math.round(this.positionAt(ctx.currentTime + 0.03) * rate);
              return pos >= k.start && pos < k.start + k.buf.length - rate;
            })
          : this.kept.find((k) => k.start === Math.round(last.to * rate));
        if (have) {
          if (this.place(have.buf, have.start, gen, fresh)) continue;
          if (!fresh) {
            await new Promise((r) => setTimeout(r, 120));
            continue;
          }
          // the song is nearly past it: compute from where the song is
        }
        if (fresh) {
          this.updating = true;
          this.changed();
        }
        let got: { buf: AudioBuffer; start: number };
        try {
          const mix = this.mix;
          got = await this.bars(bar + 1, bar + n);
          if (this.mix === mix) this.keep(got);
        } catch (e) {
          this.store.say(`playback: ${(e as Error).message}`, 'error');
          this.stop();
          break;
        } finally {
          if (this.updating) {
            this.updating = false;
            this.changed();
          }
          // a loop asked for while these bars were being computed
          if (this.pending && this.region) {
            this.pending = false;
            void this.take();
          }
        }
        if (!this.running) break;
        if (this.gen !== gen) continue; // the session changed meanwhile: these bars again
        if (!this.place(got.buf, got.start, gen, fresh) && fresh) {
          // computing took longer than the bars last: a longer stretch next time
          this.first = Math.min(32, this.first * 2);
        }
      }
    } finally {
      this.feeding = false;
    }
  }

  /** Schedule a rendered stretch that starts on frame `start` of the song.
   * A fresh one takes over at once, where the song is; the others start on
   * the sample the one before ends. False when the song is already past it. */
  private place(buf: AudioBuffer, start: number, gen: number, fresh: boolean): boolean {
    const ctx = this.ctx!;
    const rate = ctx.sampleRate;
    const now = ctx.currentTime;
    const g = ctx.createGain();
    const s = ctx.createBufferSource();
    s.buffer = buf;
    s.connect(g).connect(ctx.destination);
    const piece: Piece = { src: s, gain: g, from: start / rate, to: (start + buf.length) / rate, gen, started: false };
    if (fresh) {
      const at = Math.round((now + 0.03) * rate); // a frame of the audio clock
      const pos = this.anchor ? this.anchor.song + (at - this.anchor.clock) : Math.round(this.positionAt(at / rate) * rate);
      const offset = Math.max(0, pos - start);
      if (offset >= buf.length - 0.05 * rate) return false;
      const sounding = this.pieces.length > 0 || this.handing;
      g.gain.setValueAtTime(sounding ? 0 : 1, at / rate);
      if (sounding) g.gain.linearRampToValueAtTime(1, at / rate + FADE);
      s.start(at / rate, offset / rate);
      const began = !this.anchor;
      this.anchor ??= { clock: at, song: start + offset };
      if (began) queueMicrotask(() => this.moved());
      // what was sounding, and what was waiting, heard an older session
      for (const p of this.pieces) {
        p.gain.gain.cancelScheduledValues(at / rate);
        p.gain.gain.setValueAtTime(p.started ? 1 : 0, at / rate);
        p.gain.gain.linearRampToValueAtTime(0, at / rate + FADE);
        try {
          p.src.stop(at / rate + FADE + 0.01);
        } catch {
          /* already stopped */
        }
      }
      this.pieces = [];
      if (this.handing) this.handOver();
      piece.started = true;
      this.first = FIRST_BARS;
    } else {
      const at = this.anchor!.clock + (start - this.anchor!.song);
      const soon = Math.round((now + 0.01) * rate);
      if (at < soon) {
        // late: the stretch before ran out; come in where the song is
        const offset = soon - at;
        if (offset >= buf.length - 0.05 * rate) return false;
        s.start(soon / rate, offset / rate);
      } else s.start(at / rate);
    }
    s.onended = () => {
      this.pieces = this.pieces.filter((p) => p !== piece);
    };
    this.pieces.push(piece);
    this.store.playing = true;
    return true;
  }

  /** The render the transport was playing fades out under the run's first piece. */
  private handOver() {
    const a = this.player.audio;
    const was = a.volume;
    this.handing = false;
    let k = 0;
    const step = () => {
      k += 1;
      a.volume = Math.max(0, was * (1 - k / 4));
      if (k < 4) return void setTimeout(step, 8);
      a.pause();
      a.volume = was;
    };
    step();
  }

  private dropPieces(fade: number) {
    const ctx = this.ctx;
    for (const p of this.pieces) {
      try {
        if (ctx && fade > 0) {
          p.gain.gain.cancelScheduledValues(ctx.currentTime);
          p.gain.gain.setValueAtTime(p.started ? 1 : 0, ctx.currentTime);
          p.gain.gain.linearRampToValueAtTime(0, ctx.currentTime + fade);
          p.src.stop(ctx.currentTime + fade + 0.01);
        } else p.src.stop();
      } catch {
        /* never started */
      }
      p.src.onended = null;
    }
    this.pieces = [];
  }

  private endRun() {
    if (!this.running && !this.pieces.length) return;
    this.running = false;
    this.handing = false;
    this.dropPieces(FADE);
    this.anchor = null;
  }

  private endOfSong() {
    const end = this.songEnd();
    this.stop();
    this.store.playhead = end;
    this.store.emit('playhead');
  }

  // ── both ────────────────────────────────────────────────────────────

  /** Move the playhead with what sounds. */
  private follow() {
    cancelAnimationFrame(this.raf);
    const tick = () => {
      if (!this.ctx) return;
      if (this.region) {
        const span = this.span;
        if (!span || !this.dur) return;
        const into = Math.max(0, this.ctx.currentTime - this.t0) % this.dur;
        this.store.playhead = span[0] + into;
      } else if (this.running) {
        const now = this.ctx.currentTime;
        for (const p of this.pieces) {
          if (!p.started && this.positionAt(now) >= p.from) p.started = true;
        }
        const pos = this.positionAt(now);
        if (this.anchor && pos >= this.songEnd()) return this.endOfSong();
        this.store.playhead = pos;
        this.store.playing = true;
      } else return;
      this.store.emit('playhead');
      this.raf = requestAnimationFrame(tick);
    };
    this.raf = requestAnimationFrame(tick);
  }

  stop(): void {
    if (!this.region && !this.src && !this.running && !this.pieces.length) return;
    clearTimeout(this.timer);
    this.pending = false;
    if (this.running && this.ctx) this.store.playhead = this.positionAt(this.ctx.currentTime);
    this.stopSource();
    this.endRun();
    cancelAnimationFrame(this.raf);
    this.region = null;
    this.store.playing = false;
    this.store.emit('playhead');
    this.changed();
  }
}
