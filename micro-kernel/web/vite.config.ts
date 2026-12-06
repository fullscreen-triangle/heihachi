import { defineConfig, type Plugin } from 'vite';
import { resolve } from 'node:path';
import { spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';

// Sangoma's operators (../sangoma-dsp, Rust) compiled to WebAssembly and
// inlined as `virtual:sangoma-dsp` (base64). The pad's worklet runs them; the
// kernel links the same crate natively, so a render is the pad, bit for bit.
// Needs Rust with `rustup target add wasm32-unknown-unknown`.
function sangomaDsp(): Plugin {
  const crate = resolve(__dirname, '../sangoma-dsp');
  const wasm = resolve(crate, 'target/wasm32-unknown-unknown/release/sangoma_dsp.wasm');
  const ID = '\0virtual:sangoma-dsp';
  return {
    name: 'sangoma-dsp',
    buildStart() {
      const args = ['rustc', '--release', '--lib', '--target', 'wasm32-unknown-unknown', '--crate-type', 'cdylib'];
      const r = spawnSync('cargo', args, { cwd: crate, stdio: 'inherit' });
      if (r.status !== 0) {
        throw new Error('sangoma-dsp: the WebAssembly build failed (it needs Rust and `rustup target add wasm32-unknown-unknown`)');
      }
    },
    resolveId: (id) => (id === 'virtual:sangoma-dsp' ? ID : null),
    load: (id) => (id === ID ? `export default ${JSON.stringify(readFileSync(wasm).toString('base64'))};` : null),
  };
}

// The studio is served by the daemon itself (it is embedded in the binary),
// so the built page and the API share one origin. In `npm run dev` the API
// is proxied to a studio started with `heihachi studio --no-browser`.
//
// Spectacular is not published to npm: it is bundled from its checkout's
// TypeScript source, worker and WebAssembly included. Point SPECTACULAR at
// another checkout of branch `rebuild` if it lives elsewhere.
const SPECTACULAR =
  process.env.SPECTACULAR ?? resolve(__dirname, '../../../../vision/spectacular');

export default defineConfig({
  plugins: [sangomaDsp()],
  resolve: {
    alias: {
      '@spectacular/viz': resolve(SPECTACULAR, 'packages/viz/src/index.ts'),
    },
  },
  worker: { format: 'es' },
  optimizeDeps: { exclude: ['chigutiro-wasm'] },
  server: {
    port: 5273,
    strictPort: false,
    fs: { allow: [resolve(__dirname), SPECTACULAR] },
    proxy: {
      '/api': 'http://127.0.0.1:7749',
      '/media': 'http://127.0.0.1:7749',
      '/ws': { target: 'ws://127.0.0.1:7749', ws: true },
    },
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    sourcemap: false,
    target: 'es2022',
    chunkSizeWarningLimit: 6000,
  },
});
