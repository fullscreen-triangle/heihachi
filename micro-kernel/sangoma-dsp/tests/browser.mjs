// The pad's worklet in a real browser: web/src/studio/kaoss.ts bundled as the
// studio bundles it, run in Chromium's OfflineAudioContext, against the native
// build of sangoma-dsp. They must agree bit for bit for every program: that is
// the browser's AudioWorklet, the WebAssembly bridge and the native kernel
// giving the same samples.
//
//   node tests/browser.mjs   (from sangoma-dsp/; needs web/node_modules and
//                             Playwright's Chromium; PLAYWRIGHT_FROM=<dir> names
//                             a package that has playwright installed)

import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

const HERE = dirname(fileURLToPath(import.meta.url));
const CRATE = join(HERE, '..');
const WEB = resolve(CRATE, '../web');
const webRequire = createRequire(join(WEB, 'package.json'));
const { build } = webRequire('esbuild');
const { chromium } = createRequire(join(process.env.PLAYWRIGHT_FROM ?? WEB, 'package.json'))('playwright');

const SR = 48000, BPM = 174, LEN = 128, BLOCKS = 1500, SONG0 = 1234567;
const X = 0.3, Y = 0.6;

const cargo = (args) => execFileSync('cargo', args, { cwd: CRATE, stdio: ['ignore', 'ignore', 'inherit'] });
cargo(['build', '--release', '--example', 'scenario']);
cargo(['rustc', '--release', '--lib', '--target', 'wasm32-unknown-unknown', '--crate-type', 'cdylib']);
const exe = join(CRATE, 'target', 'release', 'examples', process.platform === 'win32' ? 'scenario.exe' : 'scenario');
const wasm = readFileSync(join(CRATE, 'target', 'wasm32-unknown-unknown', 'release', 'sangoma_dsp.wasm'));

// the same input as the parity test's
function input(frames) {
  const L = new Float32Array(frames), R = new Float32Array(frames);
  let seed = 12345;
  const rnd = () => ((seed = (seed * 1103515245 + 12345) >>> 0) / 4294967296) * 2 - 1;
  for (let i = 0; i < frames; i++) {
    const click = i % (SR / 2) < 24 ? 0.9 : 0;
    L[i] = 0.4 * (((i * 110 / SR) % 1) * 2 - 1) + 0.1 * rnd() + click;
    R[i] = 0.4 * (((i * 110.7 / SR) % 1) * 2 - 1) + 0.1 * rnd() + click * 0.7;
  }
  return [L, R];
}

const dir = mkdtempSync(join(tmpdir(), 'sangoma-browser-'));
const [L, R] = input(BLOCKS * LEN);

function native(program) {
  const head = [SR, BPM, SONG0, 0, 0, BLOCKS, LEN];
  const p = new Float64Array(head.length + BLOCKS * 5);
  p.set(head);
  for (let b = 0; b < BLOCKS; b++) p.set([b * LEN, program, Math.fround(X), Math.fround(Y), 1], head.length + b * 5);
  const inp = new Float32Array(L.length * 2);
  inp.set(L);
  inp.set(R, L.length);
  writeFileSync(join(dir, 'p'), Buffer.from(p.buffer));
  writeFileSync(join(dir, 'i'), Buffer.from(inp.buffer));
  execFileSync(exe, [join(dir, 'p'), join(dir, 'i'), join(dir, 'o')]);
  const b = readFileSync(join(dir, 'o'));
  return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
}

// the page: kaoss.ts as the studio bundles it, virtual:sangoma-dsp inlined
const entry = join(dir, 'entry.ts');
writeFileSync(
  entry,
  `import { addKaoss, kaossNode, paramsOf } from ${JSON.stringify(join(WEB, 'src/studio/kaoss.ts').replace(/\\/g, '/'))};
(globalThis as any).render = async (program: number, L: number[], R: number[], o: any) => {
  const ctx = new OfflineAudioContext({ numberOfChannels: 2, length: L.length, sampleRate: o.sr });
  await addKaoss(ctx);
  const node = kaossNode(ctx, { bpm: o.bpm, songFrame0: o.song0, loopLen: 0, startFrame: 0 });
  node.parameters.get('program')!.value = program;
  node.parameters.get('x')!.value = o.x;
  node.parameters.get('y')!.value = o.y;
  node.parameters.get('touch')!.value = 1;
  const buf = ctx.createBuffer(2, L.length, o.sr);
  buf.copyToChannel(Float32Array.from(L), 0);
  buf.copyToChannel(Float32Array.from(R), 1);
  const src = ctx.createBufferSource();
  src.buffer = buf;
  src.connect(node);
  node.connect(ctx.destination);
  src.start(0);
  const out = await ctx.startRendering();
  return [...out.getChannelData(0), ...out.getChannelData(1)];
};
(globalThis as any).params = (p: number) => paramsOf(p, ${X}, ${Y}, ${(SR * 60) / BPM});
`,
);
const bundle = await build({
  entryPoints: [entry],
  bundle: true,
  write: false,
  format: 'esm',
  target: 'es2022',
  plugins: [{
    name: 'sangoma-dsp',
    setup(b) {
      b.onResolve({ filter: /^virtual:sangoma-dsp$/ }, () => ({ path: 'sangoma', namespace: 'sangoma' }));
      b.onLoad({ filter: /.*/, namespace: 'sangoma' }, () => ({ contents: `export default ${JSON.stringify(wasm.toString('base64'))};`, loader: 'js' }));
    },
  }],
});

let failed = false;
const browser = await chromium.launch();
try {
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  // AudioWorklet exists only in a secure context: serve the page as localhost
  await page.route('http://localhost/**', (route) =>
    route.request().url().endsWith('/t.js')
      ? route.fulfill({ contentType: 'text/javascript', body: bundle.outputFiles[0].text })
      : route.fulfill({ contentType: 'text/html', body: '<!doctype html><script type="module" src="/t.js"></script>' }),
  );
  await page.goto('http://localhost/');
  await page.waitForFunction(() => typeof globalThis.render === 'function', null, { timeout: 15000 });
  for (let p = 0; p < 10; p++) {
    const got = await page.evaluate(([p, L, R, o]) => globalThis.render(p, L, R, o), [p, [...L], [...R], { sr: SR, bpm: BPM, song0: SONG0, x: Math.fround(X), y: Math.fround(Y) }]);
    const want = native(p);
    let diff = 0, wet = 0;
    for (let i = 0; i < want.length; i++) {
      if (!Object.is(Math.fround(got[i]), want[i])) diff++;
      wet = Math.max(wet, Math.abs(want[i] - (i < L.length ? L[i] : R[i - L.length])));
    }
    const ok = diff === 0 && wet > 0.05;
    if (!ok) failed = true;
    console.log(`${ok ? 'ok  ' : 'FAIL'}  program ${p}  browser=native: ${diff === 0 ? 'bit-identical' : `${diff} samples differ`}   effect ${wet.toFixed(2)}`);
  }
  const readout = await page.evaluate(() => globalThis.params(3));
  const rok = readout.a === 0.5 && Math.abs(readout.c - 0.5 * (SR * 60) / BPM) < 1e-9;
  if (!rok) failed = true;
  console.log(`${rok ? 'ok  ' : 'FAIL'}  readout from the same module: delay ${JSON.stringify(readout)}`);
  if (errors.length) { failed = true; console.log('page errors:', errors); }
} finally {
  await browser.close();
  rmSync(dir, { recursive: true, force: true });
}
console.log(failed ? 'FAIL' : 'PASS');
process.exit(failed ? 1 : 0);
