/**
 * The transport. What plays is a render (the master bounce of a revision)
 * or the reference (the released master), streamed from the kernel. A/B
 * switches between them at the same point in the song.
 *
 * A render is played only while it is still the session. Once the session
 * has moved on (a mute, a solo, a fader, an edit), `live` takes the play:
 * the studio then plays the session as it is, a few bars at a time
 * (loop.ts). Rendering stays the way to measure a mix and keep a revision.
 */

import type { Store } from './store';

export type Source = 'render' | 'reference' | 'stem';

export class Player {
  readonly audio = new Audio();
  /** The revision loaded when `source` is render. */
  revision: string | null = null;
  source: Source = 'render';
  /** Where the loaded file starts in the song, in seconds. */
  private offset = 0;
  private raf = 0;
  private listeners = new Set<() => void>();
  /** Set by the studio: plays the session as it is from a song position
   * when no render has it. True when it took the play. */
  live: ((seconds: number) => boolean) | null = null;
  /** Set by the studio: told when the playhead is moved by hand. */
  onSeek: ((seconds: number) => void) | null = null;

  constructor(private store: Store) {
    this.audio.preload = 'auto';
    const tick = () => {
      this.store.playhead = this.position();
      this.store.emit('playhead');
      if (!this.audio.paused) this.raf = requestAnimationFrame(tick);
    };
    this.audio.addEventListener('play', () => {
      this.store.playing = true;
      this.raf = requestAnimationFrame(tick);
    });
    const stop = () => {
      this.store.playing = false;
      cancelAnimationFrame(this.raf);
      tick();
    };
    this.audio.addEventListener('pause', stop);
    this.audio.addEventListener('ended', stop);
    this.audio.addEventListener('error', () => {
      if (this.audio.src) this.store.say(`playback: could not load the ${this.source}`, 'warn');
    });
  }

  onChange(fn: () => void): void {
    this.listeners.add(fn);
  }

  private changed() {
    this.listeners.forEach((f) => f());
    this.store.emit('playhead');
  }

  /** Song position in seconds. */
  position(): number {
    return this.offset + (this.audio.currentTime || 0);
  }

  private swap(src: string, offset: number, source: Source, keepPlaying: boolean) {
    const at = this.position();
    const was = !this.audio.paused;
    this.audio.src = src;
    this.offset = offset;
    this.source = source;
    const seek = () => {
      this.audio.currentTime = Math.max(0, at - this.offset);
      if (was && keepPlaying) void this.play();
      this.audio.removeEventListener('loadedmetadata', seek);
    };
    this.audio.addEventListener('loadedmetadata', seek);
    this.changed();
  }

  /** Load a render's master, keeping the song position. */
  load(revision: string): void {
    if (this.source === 'render' && this.revision === revision && this.audio.src) return;
    this.revision = revision;
    this.swap(this.store.api.media(`/media/bounce/${revision}/master.wav`), 0, 'render', true);
  }

  /** Load the reference master, keeping the song position. */
  loadReference(): boolean {
    const r = this.store.session?.reference;
    if (!r) {
      this.store.say('this project has no reference master', 'warn');
      return false;
    }
    if (this.source !== 'reference' || !this.audio.src) {
      this.swap(this.store.api.media('/media/reference'), r.offset / (this.store.session?.sample_rate ?? 48000), 'reference', true);
    }
    return true;
  }

  /** Switch between the latest render and the reference at the same moment. */
  ab(): void {
    if (this.source === 'reference') {
      const r = this.revision ?? this.store.latest()?.revision;
      if (!r) {
        this.store.say('nothing rendered yet: render first (F5)', 'warn');
        return;
      }
      this.revision = null;
      this.load(r);
    } else this.loadReference();
  }

  async play(): Promise<void> {
    // the playhead is where the song is, whatever played last (a loop, a
    // run of the live mix); a render that is not the session is not played
    const at = this.store.playhead;
    if (this.source === 'render' && this.live?.(at)) return;
    if (this.audio.src && this.audio.readyState >= 1 && Math.abs(this.position() - at) > 0.05) {
      this.audio.currentTime = Math.max(0, at - this.offset);
    }
    if (!this.audio.src) {
      const latest = this.store.latest();
      if (latest) this.load(latest.revision);
      else if (!this.loadReference()) {
        this.store.say('nothing to play yet: render first (F5)', 'warn');
        return;
      }
    }
    try {
      await this.audio.play();
    } catch (e) {
      this.store.say(`playback: ${(e as Error).message}`, 'warn');
    }
  }

  pause(): void {
    this.audio.pause();
  }

  toggle(): void {
    if (this.audio.paused) void this.play();
    else this.pause();
  }

  stop(): void {
    this.audio.pause();
    this.seek(0);
  }

  seek(seconds: number): void {
    const s = Math.max(0, seconds);
    const set = () => {
      this.audio.currentTime = Math.max(0, s - this.offset);
    };
    if (this.audio.readyState >= 1) set();
    else this.audio.addEventListener('loadedmetadata', set, { once: true });
    this.store.playhead = s;
    this.store.emit('playhead');
    this.onSeek?.(s);
  }

  /** Play from a song position: the given source, or what is loaded. */
  async playAt(seconds: number, source?: 'render' | 'reference'): Promise<void> {
    if (source === 'reference') this.loadReference();
    else if (source === 'render' || !this.audio.src) {
      const r = this.revision ?? this.store.latest()?.revision;
      if (r) {
        this.revision = null;
        this.load(r);
      } else this.loadReference();
    }
    this.seek(seconds);
    await this.play();
  }

  /** Play one stem on its own, from where it sits in the song. */
  previewStem(id: string, offsetSeconds: number): void {
    this.revision = null;
    this.swap(this.store.api.media(`/media/stem/${encodeURIComponent(id)}`), offsetSeconds, 'stem', false);
    this.seek(Math.max(offsetSeconds, this.store.playhead));
    void this.audio.play();
  }

  /** Play one track alone from a song position, as it sits in the song:
   * its clips, read from whatever file they point into. */
  previewTrack(id: string, fromSeconds: number, toSeconds: number): void {
    const rate = this.store.session?.sample_rate ?? 48000;
    const a = Math.max(0, Math.round(fromSeconds * rate));
    const b = Math.max(a + 1, Math.round(toSeconds * rate));
    this.revision = null;
    this.swap(this.store.api.media(`/api/app/pad/source?track=${encodeURIComponent(id)}&from=${a}&to=${b}`), a / rate, 'stem', false);
    this.seek(a / rate);
    void this.audio.play();
  }
}
