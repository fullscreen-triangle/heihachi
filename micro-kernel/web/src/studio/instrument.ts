/**
 * An instrument: one sample played at any note, live in the page.
 *
 * The sampler and the Sangoma stages after it are sangoma-dsp
 * (../../../sangoma-dsp: sampler.rs, chain.rs) compiled to WebAssembly and
 * run in an AudioWorklet, the same code the kernel's render runs for an
 * `instrument` sample line. Notes, from the keyboard, MIDI or a pattern,
 * act at the start of the 128-frame block they fall in, as in the render.
 *
 * A pattern is a sketch's `notes` line (daw/sketch.rs): per 16th, a chord
 * starts ([[note, velocity], ...]), `.` lets go or `-` holds; it loops at
 * its own length from the frame `t0`.
 */

import { WASM_BYTES } from './kaoss';

export type Step = '.' | '-' | [number, number][];

export interface Pattern {
  /** The context frame of the pattern's first step (a multiple of 128). */
  t0: number;
  /** Frames per 16th. */
  step: number;
  steps: Step[];
}

const WORKLET = `
class Instrument extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const o = options.processorOptions || {};
    if (!globalThis.sangomaModule) globalThis.sangomaModule = new WebAssembly.Module(o.wasm);
    this.w = new WebAssembly.Instance(globalThis.sangomaModule, {}).exports;
    this.max = this.w.sg_max_block();
    const data = o.data;
    this.node = this.w.sg_sampler_new(sampleRate, data.length / 2, o.root, o.attack / 1000, o.release / 1000);
    new Float32Array(this.w.memory.buffer, this.w.sg_sampler_data(this.node), data.length).set(data);
    this.chain = 0;
    if (o.specs && o.stages) {
      new Float64Array(this.w.memory.buffer, this.w.sg_chain_specs(), 1024).set(o.specs);
      this.chain = this.w.sg_chain_new(sampleRate, o.bpm, o.stages);
    }
    this.live = [];
    this.pattern = null;
    this.k = 0;
    this.held = [];
    this.port.onmessage = (e) => {
      const m = e.data || {};
      if (typeof m.note === 'number') this.live.push(m);
      if (m.pattern !== undefined) {
        this.pattern = m.pattern;
        this.letGo();
        this.k = 0;
        // joining a pattern under way: from the step now due
        if (this.pattern && currentFrame > this.pattern.t0) this.k = Math.ceil((currentFrame - this.pattern.t0) / this.pattern.step - 1e-9);
      }
      if (m.allOff) { this.w.sg_sampler_all_off(this.node); this.held = []; }
      if (m.free) this.done = true;
    };
  }

  letGo() {
    for (const n of this.held) this.w.sg_sampler_note(this.node, n, 0, 0);
    this.held = [];
  }

  /** The pattern's steps due on or before frame f (as daw/sketch.rs events). */
  steps(f) {
    const p = this.pattern;
    if (!p || !p.steps.length) return;
    for (;;) {
      const at = p.t0 + Math.round(this.k * p.step);
      if (at > f) return;
      const st = p.steps[this.k % p.steps.length];
      if (st === '.') this.letGo();
      else if (st !== '-') {
        this.letGo();
        for (const [n, v] of st) { this.w.sg_sampler_note(this.node, n, v, 1); this.held.push(n); }
      }
      this.k++;
    }
  }

  process(inputs, outputs) {
    if (this.done) {
      this.w.sg_sampler_free(this.node);
      if (this.chain) this.w.sg_chain_free(this.chain);
      return false;
    }
    const out = outputs[0];
    const L = out[0], R = out[1] || out[0];
    const max = this.max;
    for (let s = 0; s < L.length; s += max) {
      const n = Math.min(max, L.length - s);
      // live notes before the pattern's: offs before ons
      for (const m of this.live) this.w.sg_sampler_note(this.node, m.note, m.vel || 0, m.on ? 1 : 0);
      this.live = [];
      this.steps(currentFrame + s);
      this.w.sg_sampler_process(this.node, n);
      let o = new Float32Array(this.w.memory.buffer, this.w.sg_sampler_out(this.node), 2 * max);
      if (this.chain) {
        const b = new Float32Array(this.w.memory.buffer, this.w.sg_chain_buffer(this.chain), 4 * max);
        b.set(o.subarray(0, n), 0);
        b.set(o.subarray(max, max + n), max);
        this.w.sg_chain_process(this.chain, n);
        const c = new Float32Array(this.w.memory.buffer, this.w.sg_chain_buffer(this.chain), 4 * max);
        L.set(c.subarray(2 * max, 2 * max + n), s);
        if (R !== L) R.set(c.subarray(3 * max, 3 * max + n), s);
      } else {
        L.set(o.subarray(0, n), s);
        if (R !== L) R.set(o.subarray(max, max + n), s);
      }
    }
    return true;
  }
}

registerProcessor('heihachi-instrument', Instrument);
`;

let moduleUrl: string | null = null;
const added = new WeakMap<BaseAudioContext, Promise<void>>();

export function addInstrument(ctx: BaseAudioContext): Promise<void> {
  let p = added.get(ctx);
  if (!p) {
    if (!moduleUrl) moduleUrl = URL.createObjectURL(new Blob([WORKLET], { type: 'text/javascript' }));
    p = ctx.audioWorklet.addModule(moduleUrl);
    added.set(ctx, p);
  }
  return p;
}

export interface InstrumentOptions {
  /** The sample at the context's rate. */
  buffer: AudioBuffer;
  root: number;
  attack_ms: number;
  release_ms: number;
  bpm: number;
  /** From /api/app/sangoma/stages, when it plays through a construct. */
  stages?: { stages: number; specs: number[] } | null;
}

export class InstrumentVoice {
  readonly node: AudioWorkletNode;

  private constructor(node: AudioWorkletNode) {
    this.node = node;
  }

  static async make(ctx: BaseAudioContext, o: InstrumentOptions): Promise<InstrumentVoice> {
    await addInstrument(ctx);
    const b = o.buffer;
    const L = b.getChannelData(0);
    const R = b.numberOfChannels > 1 ? b.getChannelData(1) : L;
    const data = new Float32Array(2 * b.length);
    for (let i = 0; i < b.length; i++) {
      data[2 * i] = L[i];
      data[2 * i + 1] = R[i];
    }
    const node = new AudioWorkletNode(ctx, 'heihachi-instrument', {
      numberOfInputs: 0,
      numberOfOutputs: 1,
      outputChannelCount: [2],
      processorOptions: {
        wasm: WASM_BYTES,
        data,
        root: o.root,
        attack: o.attack_ms,
        release: o.release_ms,
        bpm: o.bpm,
        specs: o.stages?.specs ?? null,
        stages: o.stages?.stages ?? 0,
      },
    });
    return new InstrumentVoice(node);
  }

  note(note: number, vel: number, on: boolean): void {
    this.node.port.postMessage({ note, vel, on });
  }

  pattern(p: Pattern | null): void {
    this.node.port.postMessage({ pattern: p });
  }

  allOff(): void {
    this.node.port.postMessage({ allOff: true });
  }

  free(): void {
    this.node.port.postMessage({ free: true });
    this.node.disconnect();
  }
}

// ── notes as words (as daw/sketch.rs writes them) ──────────────────────

const NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];

export function noteName(n: number): string {
  return `${NAMES[n % 12]}${Math.floor(n / 12) - 1}`;
}

/** Steps as a `notes` line's tokens, 16 to a bar. */
export function patternText(steps: Step[]): string {
  const out: string[] = [];
  steps.forEach((st, i) => {
    if (i > 0 && i % 16 === 0) out.push('|');
    out.push(typeof st === 'string' ? st : st.map(([n, v]) => (v >= 1 ? noteName(n) : `${noteName(n)}:${Math.round(v * 100) / 100}`)).join('+'));
  });
  return out.join(' ');
}

/**
 * The computer keyboard as a piano, as in most DAWs: A W S E D F T G Y H U
 * J K O L P ; from C, Z and X an octave down and up.
 */
export const PIANO: Record<string, number> = { a: 0, w: 1, s: 2, e: 3, d: 4, f: 5, t: 6, g: 7, y: 8, h: 9, u: 10, j: 11, k: 12, o: 13, l: 14, p: 15, ';': 16 };

/**
 * Played notes (context seconds) as a pattern of `length` 16ths from t0,
 * over `base` (an overdub: a played chord takes its step, holds fill rests).
 */
export function quantise(played: { note: number; vel: number; on: number; off: number }[], t0: number, stepSec: number, length: number, base: Step[] = []): Step[] {
  const steps: Step[] = Array.from({ length }, (_, k) => (base.length === length ? (Array.isArray(base[k]) ? [...(base[k] as [number, number][])] : base[k]) : '.') as Step);
  const fresh = new Set<number>();
  const ends = new Array<number>(length).fill(-1);
  for (const p of played) {
    const a = Math.round((p.on - t0) / stepSec);
    const b = Math.max(a + 1, Math.round((p.off - t0) / stepSec));
    const s = ((a % length) + length) % length;
    const cur = steps[s];
    // the first played note on a step replaces what the base had there
    const chord: [number, number][] = Array.isArray(cur) && fresh.has(s) ? cur : [];
    fresh.add(s);
    if (!chord.some(([n]) => n === p.note)) chord.push([p.note, Math.round(Math.min(1, Math.max(0.05, p.vel)) * 100) / 100]);
    steps[s] = chord;
    ends[s] = Math.max(ends[s], b - a);
  }
  // holds: each chord rings until its longest note ends or the next chord
  for (const s of fresh) {
    for (let k = 1; k < ends[s] && s + k < length && !Array.isArray(steps[s + k]); k++) steps[s + k] = '-';
    // and lets go after, unless the base holds on into a chord of its own
    const after = s + Math.max(1, ends[s]);
    if (after < length && steps[after] === '-') steps[after] = '.';
  }
  return steps;
}
