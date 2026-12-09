// Put the techno-jungle session into the user's running studio and render it.
//   node apply_live.mjs <session.json>
// Backs up the live session first (session.before-jungle.json in the project). Never prints the token.
import { copyFileSync, existsSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const HOME = 'C:/Users/kunda/Documents/Heihachi Studio';
const PROJ = join(HOME, 'projects', 'sprechfunk-remix');
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const mask = (x) => String(x).replace(/#t=\S+/g, '#t=***').replace(/[0-9a-f]{32,}/g, '***');

const inst = JSON.parse(readFileSync(join(HOME, '.heihachi', 'studio.json'), 'utf8'));
const base = `http://127.0.0.1:${inst.port}`;
const H = { Authorization: `Bearer ${inst.token}`, 'Content-Type': 'application/json' };
const call = async (method, p, b) => {
  const r = await fetch(base + p, { method, headers: H, body: b === undefined ? undefined : JSON.stringify(b) });
  const t = await r.text();
  if (!r.ok) throw new Error(`${method} ${p}: ${r.status} ${t.slice(0, 300)}`);
  try { return JSON.parse(t); } catch { return t; }
};
try {
  const live = await call('GET', '/api/app/session');
  if (live.name !== 'sprechfunk-remix' && !String(live.name).toLowerCase().includes('sprech')) throw new Error(`the open project is ${live.name}`);
  const backup = join(PROJ, 'session.before-jungle.json');
  if (!existsSync(backup)) writeFileSync(backup, JSON.stringify(live, null, 1));
  console.log(`live session: ${live.tracks.length} tracks, ${live.tracks.filter((t) => t.mute).length} muted, ${live.tracks.filter((t) => t.solo).length} soloed -> backed up`);
  const next = JSON.parse(readFileSync(process.argv[2], 'utf8'));
  await call('PUT', '/api/app/session', next);
  const check = await call('GET', '/api/app/session');
  console.log(`now: ${check.tracks.length} tracks; master: ${check.master.inserts.map((i) => i.type).join(' -> ')}`);
  const { revision } = await call('POST', '/api/app/render', { keep: 'master' });
  const t0 = Date.now();
  for (;;) {
    await sleep(3000);
    const st = await call('GET', '/api/app/render/status');
    if (!st.rendering) { if (st.error) throw new Error(st.error); break; }
  }
  console.log(`rendered ${revision} in ${((Date.now() - t0) / 1000).toFixed(0)} s`);
} catch (e) {
  console.log('failed:', mask(e.message ?? e));
  process.exitCode = 1;
}
