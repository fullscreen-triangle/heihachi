/**
 * Moments and names as edit scripts write them. A gesture in the studio
 * becomes one edit line (see daemon/src/daw/edit.rs), so the words must
 * read back to exactly the frame the gesture meant.
 */

/** Where bar `b` (counted from 1, decimals allowed) starts, as the kernel computes it. */
const frameOfBar = (b: number, barFrames: number) => Math.round((b - 1) * barFrames);

/** A frame as `bar N[.dd]` when a short decimal reads back to it exactly, else `frame N`. */
export function posWord(frame: number, barFrames: number): string {
  const f = Math.max(0, Math.round(frame));
  const b = 1 + f / barFrames;
  for (const d of [0, 1, 2, 3]) {
    const str = String(Number(b.toFixed(d)));
    if (frameOfBar(Number(str), barFrames) === f) return `bar ${str}`;
  }
  return `frame ${f}`;
}

/** A word naming a moment inside [start, end): its start on a bar line, else something short inside it. */
export function insideWord(start: number, end: number, barFrames: number): string {
  // its start, when that reads short: `clip bass at bar 13: move to bar 15`
  const first = posWord(start, barFrames);
  if (first.startsWith('bar ') && !first.includes('.')) return first;
  const mid = start + Math.floor((end - start) / 2);
  for (const d of [0, 1, 2, 3]) {
    const str = String(Number((1 + mid / barFrames).toFixed(d)));
    const f = frameOfBar(Number(str), barFrames);
    if (f >= start && f < end) return `bar ${str}`;
  }
  return `frame ${mid}`;
}

/** Snap a frame to the nearest beat (a quarter bar). */
export function snapBeat(frame: number, barFrames: number): number {
  const beat = barFrames / 4;
  return frameOfBar(1 + Math.round(frame / beat) / 4, barFrames);
}

/** Seconds as the script writes them: `12.345s`. */
export const secWord = (s: number) => `${Number(s.toFixed(4))}s`;

/** A name a script accepts: letters, digits, - and _. */
export function slugName(s: string): string {
  return (
    s
      .toLowerCase()
      .replace(/[^a-z0-9_-]+/g, '-')
      .replace(/-+/g, '-')
      .replace(/^-|-$/g, '')
      .slice(0, 48) || 'sample'
  );
}

/** A track id not yet in use. */
export function freeId(base: string, taken: string[]): string {
  if (!taken.includes(base)) return base;
  for (let n = 2; ; n++) if (!taken.includes(`${base}-${n}`)) return `${base}-${n}`;
}
