// Render a session through the kernel on a scratch studio (never the user's).
//   node render.mjs <session.json>   -> prints the master.wav path. Never prints the token.
import { spawn } from 'node:child_process';
import { copyFileSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

const S = 'C:/Users/kunda/AppData/Local/Temp/claude/db50f2dfaefa3e3f/b8157326-158b-45ae-bb91-fc9f1aa3018b/scratchpad';
const HOME = join(S, 'studio-layers-home');
const PROJ = join(HOME, 'projects', 'sprechfunk-remix');
const EXE = 'C:/Users/kunda/Documents/audio/heihachi/micro-kernel/daemon/target/release/heihachi.exe';
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const mask = (x) => String(x).replace(/#t=\S+/g, '#t=***').replace(/[0-9a-f]{32,}/g, '***');

copyFileSync(process.argv[2], join(PROJ, 'session.json'));
const proc = spawn(EXE, ['studio', '--home', HOME, '--port', '7765', '--no-browser'], { stdio: ['ignore', 'pipe', 'pipe'] });
let log = '';
proc.stdout.on('data', (d) => (log += d));
proc.stderr.on('data', (d) => (log += d));
let inst = null;
for (let i = 0; i < 300 && !inst; i++) {
  await sleep(200);
  try {
    const j = JSON.parse(readFileSync(join(HOME, '.heihachi', 'studio.json'), 'utf8'));
    const r = await fetch(`http://127.0.0.1:${j.port}/api/app/info`, { headers: { Authorization: `Bearer ${j.token}` } });
    if (r.ok) inst = j;
  } catch {}
}
if (!inst) { console.log(mask(log)); proc.kill(); process.exit(1); }
const base = `http://127.0.0.1:${inst.port}`;
const H = { Authorization: `Bearer ${inst.token}`, 'Content-Type': 'application/json' };
try {
  const o = await fetch(`${base}/api/app/projects/open`, { method: 'POST', headers: H, body: JSON.stringify({ name: 'sprechfunk-remix' }) });
  if (!o.ok) throw new Error(`open: ${o.status} ${(await o.text()).slice(0, 200)}`);
  const r = await fetch(`${base}/api/app/render`, { method: 'POST', headers: H, body: JSON.stringify({ keep: process.argv[3] ?? 'master' }) });
  const t = await r.text();
  if (!r.ok) throw new Error(`render: ${r.status} ${t.slice(0, 300)}`);
  const { revision } = JSON.parse(t);
  const t0 = Date.now();
  for (;;) {
    await sleep(2000);
    const st = await (await fetch(`${base}/api/app/render/status`, { headers: H })).json();
    if (!st.rendering) { if (st.error) throw new Error(st.error); break; }
  }
  console.error(`render ${revision}: ${((Date.now() - t0) / 1000).toFixed(0)} s`);
  console.log(join(PROJ, 'bounces', revision, 'master.wav'));
} catch (e) {
  console.error('failed:', mask(e.message ?? e));
  process.exitCode = 1;
} finally {
  proc.kill();
}
