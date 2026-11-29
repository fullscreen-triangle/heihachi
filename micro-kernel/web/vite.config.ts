import { defineConfig } from 'vite';
import { resolve } from 'node:path';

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
