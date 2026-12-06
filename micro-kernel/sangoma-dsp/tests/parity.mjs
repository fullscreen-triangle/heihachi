// Parity of the pad's three implementations over the same scenarios:
//
//   native   sangoma-dsp compiled for this machine (examples/scenario.rs)
//   wasm     sangoma-dsp compiled to WebAssembly, driven as the worklet drives it
//   js       the original JavaScript worklet (tests/reference/kaoss-worklet.js)
//
// native and wasm must agree bit for bit: that is what lets a kernel render
// stand in for the pad. js may differ by rounding (Math.sin and libm's sin
// differ in the last bit, and feedback carries that along); it must stay
// within TOLERANCE, which shows the port sounds as the original did.
//
//   node tests/parity.mjs            (from sangoma-dsp/; builds both first)
//
// Exit 0: all agree. Exit 1: a difference, printed per scenario.

import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

const HERE = dirname(fileURLToPath(import.meta.url));
const CRATE = join(HERE, '..');
const SR = 48000;
const BPM = 174;
const LEN = 128;
// largest |js - native| allowed, relative to the scenario's peak output
const TOLERANCE = 1e-4;

const cargo = (args) => execFileSync('cargo', args, { cwd: CRATE, stdio: ['ignore', 'ignore', 'inherit'] });
cargo(['build', '--release', '--example', 'scenario']);
cargo(['rustc', '--release', '--lib', '--target', 'wasm32-unknown-unknown', '--crate-type', 'cdylib']);
const exe = join(CRATE, 'target', 'release', 'examples', process.platform === 'win32' ? 'scenario.exe' : 'scenario');
const wasmBytes = readFileSync(join(CRATE, 'target', 'wasm32-unknown-unknown', 'release', 'sangoma_dsp.wasm'));
const wasmModule = new WebAssembly.Module(wasmBytes);

// deterministic input: a saw, noise from an LCG, a click every half second
function input(frames) {
  const L = new Float32Array(frames), R = new Float32Array(frames);
  let seed = 12345;
  const rnd = () => ((seed = (seed * 1103515245 + 12345) >>> 0) / 4294967296) * 2 - 1;
  for (let i = 0; i < frames; i++) {
    const saw = ((i * 110 / SR) % 1) * 2 - 1;
    const click = i % (SR / 2) < 24 ? 0.9 : 0;
    L[i] = 0.4 * saw + 0.1 * rnd() + click;
    R[i] = 0.4 * (((i * 110.7 / SR) % 1) * 2 - 1) + 0.1 * rnd() + click * 0.7;
  }
  return [L, R];
}

// a scenario: per block [context frame, program, x, y, touch], all f32-exact
function scenario(name, blocks, at) {
  const rows = [];
  for (let b = 0; b < blocks; b++) {
    const [program, x, y, touch] = at(b);
    rows.push([b * LEN, program, Math.fround(x), Math.fround(y), touch]);
  }
  return { name, blocks, rows, song0: 1234567, loopLen: 0, start: 0 };
}

const sweep = (b, period) => 0.5 + 0.45 * Math.sin((b / period) * Math.PI * 2);
// touch: off for the first 2 s (the repeat needs a past to catch), then
// on and off at uneven lengths
const touchAt = (b) => (b < 750 ? 0 : b % 420 < 260 ? 1 : 0);

const SCENARIOS = [];
for (let p = 0; p < 10; p++) {
  SCENARIOS.push(scenario(`program ${p}`, 2600, (b) => [p, sweep(b, 900), sweep(b + 200, 1300), touchAt(b)]));
}
// switching programs mid-gesture resets their state
SCENARIOS.push(scenario('switching', 4000, (b) => [Math.floor(b / 333) % 10, sweep(b, 700), sweep(b, 1100), touchAt(b)]));
// a looped source: the grid follows the song, not the loop
SCENARIOS.push({ ...scenario('looped repeat', 3000, (b) => [6, sweep(b, 500), 0.4, touchAt(b)]), loopLen: 96000, start: 3000 });

function runNative(sc, L, R, dir) {
  const head = [SR, BPM, sc.song0, sc.loopLen, sc.start, sc.blocks, LEN];
  const p = new Float64Array(head.length + sc.rows.length * 5);
  p.set(head);
  sc.rows.forEach((r, i) => p.set(r, head.length + i * 5));
  const inp = new Float32Array(L.length * 2);
  inp.set(L);
  inp.set(R, L.length);
  const pf = join(dir, 'p.f64'), inf = join(dir, 'in.f32'), outf = join(dir, 'out.f32');
  writeFileSync(pf, Buffer.from(p.buffer));
  writeFileSync(inf, Buffer.from(inp.buffer));
  execFileSync(exe, [pf, inf, outf]);
  const b = readFileSync(outf);
  const out = new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
  return [out.subarray(0, L.length), out.subarray(L.length)];
}

function runWasm(sc, L, R) {
  const { exports: w } = new WebAssembly.Instance(wasmModule, {});
  const max = w.sg_max_block();
  const node = w.sg_pad_new(SR, BPM, sc.song0, sc.loopLen, sc.start);
  const OL = new Float32Array(L.length), OR = new Float32Array(L.length);
  for (let b = 0; b < sc.blocks; b++) {
    const [frame, program, x, y, touch] = sc.rows[b];
    // memory may grow, so take the view each block
    const buf = new Float32Array(w.memory.buffer, w.sg_pad_buffer(node), 4 * max);
    buf.set(L.subarray(b * LEN, (b + 1) * LEN), 0);
    buf.set(R.subarray(b * LEN, (b + 1) * LEN), max);
    w.sg_pad_process(node, LEN, frame, program, x, y, touch);
    const out = new Float32Array(w.memory.buffer, w.sg_pad_buffer(node), 4 * max);
    OL.set(out.subarray(2 * max, 2 * max + LEN), b * LEN);
    OR.set(out.subarray(3 * max, 3 * max + LEN), b * LEN);
  }
  w.sg_pad_free(node);
  return [OL, OR];
}

const REFERENCE = readFileSync(join(HERE, 'reference', 'kaoss-worklet.js'), 'utf8');

function runJs(sc, L, R) {
  let Proc = null;
  const ctx = {
    sampleRate: SR,
    currentFrame: 0,
    AudioWorkletProcessor: class { constructor() { this.port = {}; } },
    registerProcessor: (_name, cls) => { Proc = cls; },
    Float32Array, Math, Number,
  };
  vm.createContext(ctx);
  vm.runInContext(REFERENCE, ctx);
  const proc = new Proc({ processorOptions: { bpm: BPM, songFrame0: sc.song0, loopLen: sc.loopLen, startFrame: sc.start } });
  const OL = new Float32Array(L.length), OR = new Float32Array(L.length);
  for (let b = 0; b < sc.blocks; b++) {
    const [frame, program, x, y, touch] = sc.rows[b];
    ctx.currentFrame = frame;
    const s = b * LEN, e = s + LEN;
    const out = [[OL.subarray(s, e), OR.subarray(s, e)]];
    const params = { x: [x], y: [y], touch: [touch], program: [program] };
    proc.process([[L.subarray(s, e), R.subarray(s, e)]], out, params);
  }
  return [OL, OR];
}

let failed = false;
const dir = mkdtempSync(join(tmpdir(), 'sangoma-parity-'));
try {
  for (const sc of SCENARIOS) {
    const [L, R] = input(sc.blocks * LEN);
    const n = runNative(sc, L, R, dir);
    const w = runWasm(sc, L, R);
    const j = runJs(sc, L, R);
    let bitDiff = 0, peak = 0, maxJs = 0, wet = 0;
    const dry = [L, R];
    for (let c = 0; c < 2; c++) {
      for (let i = 0; i < L.length; i++) {
        if (Object.is(n[c][i], w[c][i]) === false) bitDiff++;
        peak = Math.max(peak, Math.abs(n[c][i]));
        maxJs = Math.max(maxJs, Math.abs(n[c][i] - j[c][i]));
        wet = Math.max(wet, Math.abs(n[c][i] - dry[c][i]));
      }
    }
    const rel = maxJs / (peak || 1);
    // a scenario whose effect never engaged would agree trivially
    const ok = bitDiff === 0 && rel <= TOLERANCE && wet > 0.05;
    if (!ok) failed = true;
    console.log(
      `${ok ? 'ok  ' : 'FAIL'}  ${sc.name.padEnd(14)}  native=wasm: ${bitDiff === 0 ? 'bit-identical' : `${bitDiff} samples differ`}` +
        `   |js-native| ${maxJs.toExponential(2)} (${rel.toExponential(2)} of peak ${peak.toFixed(2)})   effect ${wet.toFixed(2)}`,
    );
  }
} finally {
  rmSync(dir, { recursive: true, force: true });
}
console.log(failed ? 'FAIL' : 'PASS');
process.exit(failed ? 1 : 0);
