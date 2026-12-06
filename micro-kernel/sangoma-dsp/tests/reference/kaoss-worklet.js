// The pad's DSP as it was in JavaScript (web/src/studio/kaoss.ts, workletSource()),
// frozen on 2026-12-06 when sangoma-dsp replaced it. tests/parity.mjs runs it
// beside the Rust port to show the port sounds as the original did.

const paramsOf = function(p, x, y, beat) {
  const exp = (lo, hi, t) => lo * Math.pow(hi / lo, t);
  const pick = (list, t) => list[Math.min(list.length - 1, Math.max(0, Math.floor(t * list.length)))];
  switch (p) {
    case 0:
      return { a: exp(40, 18e3, x), b: exp(0.5, 14, y), c: 0 };
    case 1:
      return { a: exp(20, 1e4, x), b: exp(0.5, 14, y), c: 0 };
    case 2:
      return { a: exp(80, 8e3, x), b: exp(0.7, 16, y), c: 0 };
    case 3: {
      const n = pick([0.25, 0.5, 0.75, 1, 1.5, 2], x);
      return { a: n, b: 0.92 * y, c: n * beat };
    }
    case 4:
      return { a: 0.7 + 0.28 * x, b: y, c: 0 };
    case 5:
      return { a: exp(0.05, 6, x), b: y, c: 0 };
    case 6: {
      const n = pick([2, 1, 0.5, 0.25, 0.125, 0.0625], x);
      return { a: n, b: 1 - 0.85 * y, c: n * beat };
    }
    case 7: {
      const n = pick([1, 0.5, 0.25, 0.125, 0.0625], x);
      return { a: n, b: y, c: n * beat };
    }
    case 8:
      return { a: exp(1, 64, x), b: 16 - 14 * y, c: 0 };
    case 9:
      return { a: exp(30, 3e3, x), b: y, c: 0 };
  }
  return { a: 0, b: 0, c: 0 };
};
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
