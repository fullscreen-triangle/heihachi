/**
 * The effect pad's programs, in the manner of a Kaoss pad: one effect at a
 * time, X and Y on a touch surface, the effect engaged while you touch it.
 *
 * The DSP is Sangoma's operators (../../../sangoma-dsp, Rust) compiled to
 * WebAssembly and run in one AudioWorklet: live while you play the pad and,
 * unchanged, in an OfflineAudioContext when a take is printed into the
 * track, so the print is what you heard. The kernel links the same crate
 * natively, so its renders give the same samples bit for bit. Tempo-synced
 * programs (delay, repeat, slicer) follow the song's beat grid, not the
 * loop's, so a repeat caught on beat 3 of bar 50 is on beat 3 of bar 50 in
 * the print too.
 *
 * Two kinds of program:
 * - inserts (filters, flanger, repeat, slicer, crush, ring) crossfade from
 *   dry to wet as you touch, and back when you let go;
 * - sends (delay, reverb) are fed only while you touch; their tails ring on
 *   after you let go, over the dry signal, as on the hardware.
 */

import SANGOMA_WASM from 'virtual:sangoma-dsp';

export interface Program {
  id: string;
  name: string;
  x: string;
  y: string;
  send: boolean;
}

/** The programs in sangoma-dsp's order (src/pad.rs, PROGRAMS). */
export const PROGRAMS: Program[] = [
  { id: 'lpf', name: 'Low-pass', x: 'cutoff', y: 'resonance', send: false },
  { id: 'hpf', name: 'High-pass', x: 'cutoff', y: 'resonance', send: false },
  { id: 'bpf', name: 'Band-pass', x: 'centre', y: 'narrow', send: false },
  { id: 'delay', name: 'Delay', x: 'time', y: 'feedback', send: true },
  { id: 'reverb', name: 'Reverb', x: 'size', y: 'wet', send: true },
  { id: 'flanger', name: 'Flanger', x: 'rate', y: 'depth', send: false },
  { id: 'repeat', name: 'Repeat', x: 'length', y: 'gate', send: false },
  { id: 'slicer', name: 'Slicer', x: 'rate', y: 'depth', send: false },
  { id: 'crush', name: 'Crush', x: 'rate down', y: 'bits down', send: false },
  { id: 'ring', name: 'Ring mod', x: 'frequency', y: 'wet', send: false },
];

export const WASM_BYTES = Uint8Array.from(atob(SANGOMA_WASM), (c) => c.charCodeAt(0));

interface SangomaExports {
  sg_params(program: number, x: number, y: number, beat: number, which: number): number;
}

// one instance on the page for the readout; each worklet node has its own
const sangoma = (await WebAssembly.instantiate(WASM_BYTES, {})).instance.exports as unknown as SangomaExports;

/**
 * Program parameters from the pad position, computed by the same code the
 * worklet runs: the readout and the sound use the same numbers.
 *   p: program index, x/y: 0..1 (y up), beat: frames per beat.
 */
export function paramsOf(p: number, x: number, y: number, beat: number): { a: number; b: number; c: number } {
  return {
    a: sangoma.sg_params(p, x, y, beat, 0),
    b: sangoma.sg_params(p, x, y, beat, 1),
    c: sangoma.sg_params(p, x, y, beat, 2),
  };
}

const note = (beats: number): string =>
  ({ 2: '1/2', 1.5: '3/8', 1: '1/4', 0.75: '3/16', 0.5: '1/8', 0.25: '1/16', 0.125: '1/32', 0.0625: '1/64' } as Record<number, string>)[beats] ?? `${beats} beats`;
const hz = (f: number) => (f >= 1000 ? `${(f / 1000).toFixed(f >= 10000 ? 1 : 2)} kHz` : `${f.toFixed(f < 10 ? 2 : 0)} Hz`);
const pct = (v: number) => `${Math.round(v * 100)}%`;

/** What X and Y mean right now, in words and units. */
export function readout(p: number, x: number, y: number, beat: number): [string, string] {
  const v = paramsOf(p, x, y, beat);
  switch (p) {
    case 0:
    case 1:
      return [hz(v.a), `Q ${v.b.toFixed(1)}`];
    case 2:
      return [hz(v.a), `Q ${v.b.toFixed(1)}`];
    case 3:
      return [note(v.a), pct(v.b)];
    case 4:
      return [pct((v.a - 0.7) / 0.28), pct(v.b)];
    case 5:
      return [hz(v.a), pct(v.b)];
    case 6:
      return [note(v.a), `${pct(v.b)} sounds`];
    case 7:
      return [note(v.a), pct(v.b)];
    case 8:
      return [`÷${v.a.toFixed(v.a < 10 ? 1 : 0)}`, `${v.b.toFixed(1)} bits`];
    case 9:
      return [hz(v.a), pct(v.b)];
  }
  return ['', ''];
}

/**
 * The worklet: a bridge to sangoma-dsp. It copies each block into the
 * module's memory, lets the pad process it there, and copies it back.
 */
const WORKLET = `
class Kaoss extends AudioWorkletProcessor {
  static get parameterDescriptors() {
    return [
      { name: 'x', defaultValue: 0.5, minValue: 0, maxValue: 1, automationRate: 'k-rate' },
      { name: 'y', defaultValue: 0.5, minValue: 0, maxValue: 1, automationRate: 'k-rate' },
      { name: 'touch', defaultValue: 0, minValue: 0, maxValue: 1, automationRate: 'k-rate' },
      { name: 'program', defaultValue: 0, minValue: 0, maxValue: 15, automationRate: 'k-rate' },
    ];
  }

  constructor(options) {
    super();
    const o = options.processorOptions || {};
    if (!globalThis.sangomaModule) globalThis.sangomaModule = new WebAssembly.Module(o.wasm);
    this.w = new WebAssembly.Instance(globalThis.sangomaModule, {}).exports;
    this.max = this.w.sg_max_block();
    this.node = this.w.sg_pad_new(sampleRate, o.bpm || 120, o.songFrame0 || 0, o.loopLen || 0, o.startFrame || 0);
    this.view = null;
    this.port.onmessage = (e) => {
      if (e.data && typeof e.data.start === 'number') this.w.sg_pad_set_start(this.node, e.data.start);
    };
  }

  buf() {
    // the view is lost if the module's memory ever grows
    if (!this.view || this.view.buffer !== this.w.memory.buffer) {
      this.view = new Float32Array(this.w.memory.buffer, this.w.sg_pad_buffer(this.node), 4 * this.max);
    }
    return this.view;
  }

  process(inputs, outputs, params) {
    const out = outputs[0];
    const L = out[0], R = out[1] || out[0];
    const inp = inputs[0] || [];
    const inL = inp[0] || null;
    const inR = inp[1] || inp[0] || null;
    const max = this.max;
    const N = L.length;
    for (let s = 0; s < N; s += max) {
      const n = Math.min(max, N - s);
      const b = this.buf();
      if (inL) b.set(inL.subarray(s, s + n), 0); else b.fill(0, 0, n);
      if (inR) b.set(inR.subarray(s, s + n), max); else b.fill(0, max, max + n);
      this.w.sg_pad_process(this.node, n, currentFrame + s, params.program[0], params.x[0], params.y[0], params.touch[0]);
      const o = this.buf();
      L.set(o.subarray(2 * max, 2 * max + n), s);
      if (R !== L) R.set(o.subarray(3 * max, 3 * max + n), s);
    }
    return true;
  }
}

registerProcessor('kaoss', Kaoss);
`;

let moduleUrl: string | null = null;

/** Add the pad's worklet to a context (live or offline). */
export async function addKaoss(ctx: BaseAudioContext): Promise<void> {
  if (!moduleUrl) moduleUrl = URL.createObjectURL(new Blob([WORKLET], { type: 'text/javascript' }));
  await ctx.audioWorklet.addModule(moduleUrl);
}

export interface KaossOptions {
  bpm: number;
  /** The song frame of the first sample the node processes. */
  songFrame0: number;
  /** Loop length in frames, when the source loops; 0 when it does not. */
  loopLen: number;
  /** The context frame at which the source starts. */
  startFrame: number;
}

export function kaossNode(ctx: BaseAudioContext, o: KaossOptions): AudioWorkletNode {
  return new AudioWorkletNode(ctx, 'kaoss', {
    numberOfInputs: 1,
    numberOfOutputs: 1,
    outputChannelCount: [2],
    processorOptions: { ...o, wasm: WASM_BYTES },
  });
}

/** Interleaved 32-bit float WAV of an AudioBuffer. */
export function wavOf(buf: AudioBuffer): Blob {
  const ch = buf.numberOfChannels;
  const n = buf.length;
  const data = new DataView(new ArrayBuffer(44 + n * ch * 4));
  const str = (o: number, s: string) => [...s].forEach((c, i) => data.setUint8(o + i, c.charCodeAt(0)));
  str(0, 'RIFF');
  data.setUint32(4, 36 + n * ch * 4, true);
  str(8, 'WAVE');
  str(12, 'fmt ');
  data.setUint32(16, 16, true);
  data.setUint16(20, 3, true); // IEEE float
  data.setUint16(22, ch, true);
  data.setUint32(24, buf.sampleRate, true);
  data.setUint32(28, buf.sampleRate * ch * 4, true);
  data.setUint16(32, ch * 4, true);
  data.setUint16(34, 32, true);
  str(36, 'data');
  data.setUint32(40, n * ch * 4, true);
  const chans = Array.from({ length: ch }, (_, c) => buf.getChannelData(c));
  let o = 44;
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < ch; c++) {
      data.setFloat32(o, chans[c][i], true);
      o += 4;
    }
  }
  return new Blob([data.buffer], { type: 'audio/wav' });
}
