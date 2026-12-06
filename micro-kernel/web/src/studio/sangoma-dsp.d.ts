// Sangoma's operators as WebAssembly, base64 (vite.config.ts, plugin sangomaDsp).
declare module 'virtual:sangoma-dsp' {
  const wasm: string;
  export default wasm;
}
