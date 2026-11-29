/**
 * What a render did not hear: the differences between the session a render
 * was made from and the session now, in words ("muted Bass", "Snare +2 dB").
 *
 * The transport plays renders, so a mute, a solo or a fader move is heard
 * only once the mix is rendered again (F5) or a loop re-renders it (L). This
 * is how the page says so instead of playing the old mix silently.
 */

import type { Bus, Session, Strip, Track } from './api';

const db = (x: number) => `${x > 0 ? '+' : ''}${x.toFixed(1)} dB`;

function strip(name: string, a: Strip, b: Strip, out: string[]) {
  if (a.mute !== b.mute) out.push(`${b.mute ? 'muted' : 'unmuted'} ${name}`);
  if (a.solo !== b.solo) out.push(`${b.solo ? 'soloed' : 'unsoloed'} ${name}`);
  if (Math.abs(a.gain_db - b.gain_db) > 0.05) out.push(`${name} ${db(b.gain_db - a.gain_db)}`);
  if (Math.abs(a.pan - b.pan) > 0.005) out.push(`${name} pan ${b.pan.toFixed(2)}`);
  if (JSON.stringify(a.inserts) !== JSON.stringify(b.inserts)) out.push(`${name} effects`);
}

/** Changes from `was` (what a render heard) to `now`, in words. */
export function mixChanges(was: Session, now: Session): string[] {
  const out: string[] = [];
  const old = new Map<string, Track>(was.tracks.map((t) => [t.id, t]));
  for (const t of now.tracks) {
    const o = old.get(t.id);
    if (!o) {
      out.push(`added ${t.name}`);
      continue;
    }
    old.delete(t.id);
    strip(t.name, o, t, out);
    if (o.bus !== t.bus) out.push(`${t.name} → bus ${t.bus}`);
    if (o.file !== t.file || JSON.stringify(o.clips ?? []) !== JSON.stringify(t.clips ?? []) || o.offset !== t.offset) out.push(`${t.name} clips`);
  }
  for (const t of old.values()) out.push(`removed ${t.name}`);
  const buses = new Map<string, Bus>(was.buses.map((b) => [b.id, b]));
  for (const b of now.buses) {
    const o = buses.get(b.id);
    if (o) strip(`bus ${b.name || b.id}`, o, b, out);
    else out.push(`added bus ${b.id}`);
  }
  strip('master', was.master, now.master, out);
  if (was.tempo !== now.tempo) out.push(`tempo ${now.tempo}`);
  return out;
}
