/**
 * The effect pad's programs, in the manner of a Kaoss pad: one effect at a
 * time, X and Y on a touch surface, the effect engaged while you touch it.
 *
 * The DSP is one AudioWorklet. It runs live while you play the pad and,
 * unchanged, in an OfflineAudioContext when a take is printed into the
 * track, so the print is what you heard. Tempo-synced programs (delay,
 * repeat, slicer) follow the song's beat grid, not the loop's, so a repeat
 * caught on beat 3 of bar 50 is on beat 3 of bar 50 in the print too.
 *
 * Two kinds of program:
 * - inserts (filters, flanger, repeat, slicer, crush, ring) crossfade from
 *   dry to wet as you touch, and back when you let go;
 * - sends (delay, reverb) are fed only while you touch; their tails ring on
 *   after you let go, over the dry signal, as on the hardware.
 */

export interface Program {
  id: string;
  name: string;
  x: string;
  y: string;
  send: boolean;
}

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

/**
 * Program parameters from the pad position. Self-contained (no outer
 * names), because its source text is also compiled into the worklet:
 * the readout and the sound use the same numbers.
 *   p: program index, x/y: 0..1 (y up), beat: frames per beat.
 */
export const paramsOf = function (p: number, x: number, y: number, beat: number): { a: number; b: number; c: number } {
  const exp = (lo: number, hi: number, t: number) => lo * Math.pow(hi / lo, t);
  const pick = (list: number[], t: number) => list[Math.min(list.length - 1, Math.max(0, Math.floor(t * list.length)))];
  switch (p) {
    case 0: return { a: exp(40, 18000, x), b: exp(0.5, 14, y), c: 0 };
    case 1: return { a: exp(20, 10000, x), b: exp(0.5, 14, y), c: 0 };
    case 2: return { a: exp(80, 8000, x), b: exp(0.7, 16, y), c: 0 };
    // delay: a note value in beats (1/16 note .. half note), feedback
    case 3: { const n = pick([0.25, 0.5, 0.75, 1, 1.5, 2], x); return { a: n, b: 0.92 * y, c: n * beat }; }
    // reverb: comb feedback (room size), wet
    case 4: return { a: 0.7 + 0.28 * x, b: y, c: 0 };
    // flanger: LFO Hz, depth
    case 5: return { a: exp(0.05, 6, x), b: y, c: 0 };
    // repeat: slice in beats (half note .. 1/64), the part of each slice that sounds
    case 6: { const n = pick([2, 1, 0.5, 0.25, 0.125, 0.0625], x); return { a: n, b: 1 - 0.85 * y, c: n * beat }; }
    // slicer: gate period in beats, depth
    case 7: { const n = pick([1, 0.5, 0.25, 0.125, 0.0625], x); return { a: n, b: y, c: n * beat }; }
    // crush: hold each sample this many frames, bits
    case 8: return { a: exp(1, 64, x), b: 16 - 14 * y, c: 0 };
    case 9: return { a: exp(30, 3000, x), b: y, c: 0 };
  }
  return { a: 0, b: 0, c: 0 };
};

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

/** The worklet's source. Plain JS; `paramsOf` is compiled in from above. */
function workletSource(): string {
  return `
const paramsOf = ${paramsOf.toString()};
const TAU = Math.PI * 2;
const SENDS = [3, 4];

function Comb(n) { this.buf = new Float32Array(n); this.i = 0; this.store = 0; }
Comb.prototype.run = function (x, fb, damp) {
  const y = this.buf[this.i];
  this.store = y * (1 - damp) + this.store * damp;
  this.buf[this.i] = x + this.store * fb;
  if (++this.i >= this.buf.length) this.i = 0;
  return y;
};
function Allpass(n) { this.buf = new Float32Array(n); this.i = 0; }
Allpass.prototype.run = function (x) {
  const b = this.buf[this.i];
  this.buf[this.i] = x + b * 0.5;
  if (++this.i >= this.buf.length) this.i = 0;
  return b - x;
};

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
    const sr = sampleRate;
    this.beat = sr * 60 / (o.bpm || 120);
    this.song0 = o.songFrame0 || 0;
    this.loopLen = o.loopLen || 0;
    this.startFrame = o.startFrame || 0;
    this.port.onmessage = (e) => { if (e.data && typeof e.data.start === 'number') this.startFrame = e.data.start; };
    this.prog = -1;
    this.sx = 0.5; this.sy = 0.5; this.ts = 0;
    this.tA = Math.exp(-1 / (0.006 * sr));
    this.gA = Math.exp(-1 / (0.0015 * sr));
    this.n = 0;
    // filter
    this.f1 = [0, 0]; this.f2 = [0, 0]; this.g = 0;
    // delay
    this.dl = [new Float32Array(sr * 4), new Float32Array(sr * 4)]; this.dw = 0; this.dt = -1; this.dlp = [0, 0];
    // reverb
    const s = sr / 44100;
    const C = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617], A = [556, 441, 341, 225];
    this.combs = [C.map((c) => new Comb(Math.round(c * s))), C.map((c) => new Comb(Math.round((c + 23) * s)))];
    this.aps = [A.map((a) => new Allpass(Math.round(a * s))), A.map((a) => new Allpass(Math.round((a + 23) * s)))];
    // flanger
    this.fl = [new Float32Array(2048), new Float32Array(2048)]; this.fw = 0; this.lfo = 0;
    // repeat
    this.ringLen = Math.ceil(sr * 6);
    this.ring = [new Float32Array(this.ringLen), new Float32Array(this.ringLen)];
    this.slice = [new Float32Array(Math.ceil(this.beat * 2) + 8), new Float32Array(Math.ceil(this.beat * 2) + 8)];
    this.engaged = false; this.hs = 0; this.rec = 0; this.recMax = 0;
    // slicer, repeat gate
    this.gs = 1;
    // crush
    this.hold = 0; this.held = [0, 0];
    // ring mod
    this.ph = 0;
  }

  reset() {
    this.f1 = [0, 0]; this.f2 = [0, 0];
    this.dl[0].fill(0); this.dl[1].fill(0); this.dt = -1; this.dlp = [0, 0];
    for (const side of this.combs) for (const c of side) { c.buf.fill(0); c.store = 0; }
    for (const side of this.aps) for (const a of side) a.buf.fill(0);
    this.fl[0].fill(0); this.fl[1].fill(0);
    this.engaged = false; this.gs = 1; this.hold = 0;
  }

  songFrame(i) {
    let k = currentFrame + i - this.startFrame;
    if (this.loopLen > 0) k = ((k % this.loopLen) + this.loopLen) % this.loopLen;
    return this.song0 + k;
  }

  process(inputs, outputs, params) {
    const out = outputs[0];
    const N = out[0].length;
    const inp = inputs[0] || [];
    const inL = inp[0] || null;
    const inR = inp[1] || inp[0] || null;
    const prog = Math.round(params.program[0]);
    if (prog !== this.prog) { this.reset(); this.prog = prog; }
    const sr = sampleRate;
    // pad position, smoothed per block (~20 ms)
    const bA = Math.exp(-N / (0.02 * sr));
    this.sx = params.x[0] + (this.sx - params.x[0]) * bA;
    this.sy = params.y[0] + (this.sy - params.y[0]) * bA;
    const touch = params.touch[0];
    const P = paramsOf(prog, this.sx, this.sy, this.beat);
    const send = SENDS.indexOf(prog) >= 0;
    const L = out[0], R = out[1] || out[0];
    // filter coefficients, interpolated across the block
    let g0 = this.g, g1 = this.g, k = 1;
    if (prog <= 2) {
      g1 = Math.tan(Math.PI * Math.min(P.a, sr * 0.45) / sr);
      if (g0 === 0) g0 = g1;
      k = 1 / P.b;
      this.g = g1;
    }
    for (let i = 0; i < N; i++) {
      const dl = inL ? inL[i] : 0;
      const dr = inR ? inR[i] : 0;
      this.ts = touch + (this.ts - touch) * this.tA;
      const ts = this.ts;
      let wl = dl, wr = dr;
      if (prog <= 2) {
        const g = g0 + (g1 - g0) * (i / N);
        const a1 = 1 / (1 + g * (g + k)), a2 = g * a1, a3 = g * a2;
        const xs = [dl, dr], ys = [0, 0];
        for (let c = 0; c < 2; c++) {
          const v0 = xs[c];
          const v3 = v0 - this.f2[c];
          const v1 = a1 * this.f1[c] + a2 * v3;
          const v2 = this.f2[c] + a2 * this.f1[c] + a3 * v3;
          this.f1[c] = 2 * v1 - this.f1[c];
          this.f2[c] = 2 * v2 - this.f2[c];
          ys[c] = prog === 0 ? v2 : prog === 1 ? v0 - k * v1 - v2 : v1 * k;
        }
        wl = ys[0]; wr = ys[1];
      } else if (prog === 3) {
        const target = Math.min(P.c, this.dl[0].length - 4);
        this.dt = this.dt < 0 ? target : this.dt + (target - this.dt) * 0.0008;
        const len = this.dl[0].length;
        let r = this.dw - this.dt;
        while (r < 0) r += len;
        const r0 = Math.floor(r), fr = r - r0, r1 = (r0 + 1) % len;
        const yl = this.dl[0][r0] * (1 - fr) + this.dl[0][r1] * fr;
        const yr = this.dl[1][r0] * (1 - fr) + this.dl[1][r1] * fr;
        // damped, ping-ponged feedback
        this.dlp[0] += (yl - this.dlp[0]) * 0.35;
        this.dlp[1] += (yr - this.dlp[1]) * 0.35;
        this.dl[0][this.dw] = dl * ts + this.dlp[1] * P.b;
        this.dl[1][this.dw] = dr * ts + this.dlp[0] * P.b;
        if (++this.dw >= len) this.dw = 0;
        wl = yl * 0.8; wr = yr * 0.8;
      } else if (prog === 4) {
        const x = (dl + dr) * 0.015 * ts;
        let ol = 0, orr = 0;
        for (let c = 0; c < 8; c++) { ol += this.combs[0][c].run(x, P.a, 0.3); orr += this.combs[1][c].run(x, P.a, 0.3); }
        for (let c = 0; c < 4; c++) { ol = this.aps[0][c].run(ol); orr = this.aps[1][c].run(orr); }
        wl = ol * 3 * P.b; wr = orr * 3 * P.b;
      } else if (prog === 5) {
        this.lfo += TAU * P.a / sr;
        if (this.lfo > TAU) this.lfo -= TAU;
        const fb = 0.75 * P.b;
        const xs = [dl, dr], ys = [0, 0];
        for (let c = 0; c < 2; c++) {
          const ph = this.lfo + (c ? 0.5 : 0);
          const d = (0.0003 + (0.5 + 0.5 * Math.sin(ph)) * (0.001 + 0.006 * P.b)) * sr;
          let r = this.fw - d;
          if (r < 0) r += 2048;
          const r0 = Math.floor(r), fr = r - r0;
          const y = this.fl[c][r0 & 2047] * (1 - fr) + this.fl[c][(r0 + 1) & 2047] * fr;
          this.fl[c][this.fw] = xs[c] + y * fb;
          ys[c] = 0.5 * (xs[c] + y);
        }
        this.fw = (this.fw + 1) & 2047;
        wl = ys[0] * 1.4; wr = ys[1] * 1.4;
      } else if (prog === 6) {
        const n = this.n;
        this.ring[0][n % this.ringLen] = dl;
        this.ring[1][n % this.ringLen] = dr;
        if (touch > 0.5 && !this.engaged) {
          // catch the slice from the last grid line of the song
          const f = this.songFrame(i);
          const D = Math.max(1, Math.round(P.c));
          const back = Math.min(Math.round(f - Math.floor(f / D) * D), this.ringLen - 1, this.slice[0].length - 1);
          this.hs = n - back;
          for (let j = 0; j < back; j++) {
            this.slice[0][j] = this.ring[0][(this.hs + j) % this.ringLen];
            this.slice[1][j] = this.ring[1][(this.hs + j) % this.ringLen];
          }
          this.rec = back;
          this.recMax = Math.min(D, this.slice[0].length);
          this.engaged = true;
        } else if (touch <= 0.5 && this.engaged && ts < 0.01) {
          this.engaged = false;
        }
        if (this.engaged) {
          if (this.rec < this.recMax) {
            this.slice[0][this.rec] = dl;
            this.slice[1][this.rec] = dr;
            this.rec++;
          }
          const D = Math.max(1, Math.min(Math.round(P.c), this.rec));
          const kk = (n - this.hs) % D;
          const on = kk / D < P.b ? 1 : 0;
          this.gs = on + (this.gs - on) * this.gA;
          wl = this.slice[0][kk] * this.gs;
          wr = this.slice[1][kk] * this.gs;
        }
      } else if (prog === 7) {
        const f = this.songFrame(i);
        const D = Math.max(1, P.c);
        const on = (f % D) / D < 0.5 ? 1 : 1 - P.b;
        this.gs = on + (this.gs - on) * this.gA;
        wl = dl * this.gs; wr = dr * this.gs;
      } else if (prog === 8) {
        this.hold += 1;
        if (this.hold >= P.a) {
          this.hold -= P.a;
          const steps = Math.pow(2, P.b - 1);
          this.held[0] = Math.round(dl * steps) / steps;
          this.held[1] = Math.round(dr * steps) / steps;
        }
        wl = this.held[0]; wr = this.held[1];
      } else if (prog === 9) {
        this.ph += TAU * P.a / sr;
        if (this.ph > TAU) this.ph -= TAU;
        const m = Math.sin(this.ph);
        wl = dl * (1 - P.b) + dl * m * P.b;
        wr = dr * (1 - P.b) + dr * m * P.b;
      }
      let ol, orr;
      if (send) { ol = dl + wl; orr = dr + wr; }
      else { ol = dl * (1 - ts) + wl * ts; orr = dr * (1 - ts) + wr * ts; }
      L[i] = Number.isFinite(ol) ? ol : 0;
      R[i] = Number.isFinite(orr) ? orr : 0;
      this.n++;
    }
    return true;
  }
}

registerProcessor('kaoss', Kaoss);
`;
}

let moduleUrl: string | null = null;

/** Add the pad's worklet to a context (live or offline). */
export async function addKaoss(ctx: BaseAudioContext): Promise<void> {
  if (!moduleUrl) moduleUrl = URL.createObjectURL(new Blob([workletSource()], { type: 'text/javascript' }));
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
    processorOptions: o,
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
