/**
 * The arrangement: the whole song on one timeline, as the record plays it.
 *
 * At the top, the ruler and the song's sections; then the reference (the
 * released master) and the latest rendered master, each with its short-term
 * loudness; below, every track with its clips where they sound. Clips that
 * repeat earlier stem bars carry a ↻; clips the record could not confirm are
 * outlined dashed.
 *
 * Pointing: click a clip or a section to point at it, or drag across the
 * tracks (from an empty spot, or with Alt held) to point at a span of bars
 * on those lanes. The chat sees what you
 * point at, so "this" means it. Esc lets go.
 *
 * Looping: double-click a section (or press L), or drag across the bar
 * numbers, to loop those bars as the session sounds now; the loop is shaded
 * on the ruler and a change is heard on its next round.
 *
 * Editing: drag a clip to move it (snapped to the beat; Shift: free; Ctrl:
 * copy), drag its edges to trim it; S splits the selected clip at the
 * playhead, Delete deletes it, Ctrl+C / Ctrl+X / Ctrl+V copy, cut and paste
 * it at the playhead, Ctrl+D repeats it after itself, Ctrl+Z takes back the
 * last edit and Ctrl+Y (or Ctrl+Shift+Z) runs it again. A right-click on a
 * clip, a lane, a track's name or the ruler opens a menu of the same (split
 * and paste then happen where the mouse is). Drag across the reference lane
 * to cut a sample from it. Each gesture is one line of the
 * edits/NNNN-by-hand.edit script, which the kernel runs: the session never
 * changes any other way, and nothing is rendered for it.
 */

import { el, clear } from '../dom';
import { freeId, insideWord, posWord, slugName, snapBeat } from '../editwords';
import type { Clip, Section, Track } from '../api';
import type { Looper } from '../loop';
import { showMenu, type MenuEntry } from '../menu';
import type { Player } from '../player';
import type { AnchorRect } from '../ribbons';
import type { Store } from '../store';
import { button, type Tab } from '../workbench';

const ROW = 36;
const RULER = 22;
const SECT = 22;
const LANE = 56;
const TOP = RULER + SECT;
const TRACKS = TOP + 2 * LANE;

const KIND_COLOUR: Record<string, string> = {
  intro: '#6b7280',
  build: '#3b82c4',
  drop: '#d9534f',
  break: '#3f9d6b',
  outro: '#8b6bb8',
  end: '#3a3a3a',
};

type Peaks = [number, number][];
interface Overview {
  peaks: Peaks | null;
  loud: number[] | null;
  rate: number;
  offset: number;
}

interface Hit {
  id: string;
  kind: 'clip' | 'section';
  label: string;
  start: number;
  end: number;
  track?: Track;
  clip?: Clip;
}

export class ArrangeTab implements Tab {
  readonly id = 'arrange';
  readonly title = 'Arrange';
  readonly icon = 'arrange';
  readonly pinned = true;
  readonly el = el('div', { class: 'arrange' });
  private heads = el('div', { class: 'arr-heads' });
  private canvas = el('canvas', { class: 'arr-canvas' }) as HTMLCanvasElement;
  private scroller = el('div', { class: 'arr-scroll' });
  private zoomLabel = el('span', { class: 'muted' });
  private status = el('span', { class: 'muted arr-status' });
  private pointerChip = el('span', { class: 'arr-pointer' });
  private tip = el('div', { class: 'arr-tip' });
  private peaks = new Map<string, Peaks | 'loading' | 'failed'>();
  private master: (Overview & { rev: string }) | null = null;
  private ref: (Overview & { file: string }) | null = null;
  private pxPerSec = 0;
  private left = 0;
  private drag: { x0: number; y0: number; x1: number; y1: number } | null = null;
  /** A clip being moved, copied or trimmed by the mouse. */
  private gesture: { kind: 'move' | 'start' | 'end'; track: Track; clip: Clip; x0: number; dx: number; copy: boolean; free: boolean } | null = null;
  /** The selected clip: its track and a frame inside it. */
  private sel: { track: string; frame: number } | null = null;
  private clipboard: { track: string; clip: Clip } | null = null;
  /** A span of the reference to cut a sample from, in seconds. */
  private refSpan: [number, number] | null = null;
  private refDrag: { x0: number; x1: number } | null = null;
  /** A drag across the bar numbers: the bars to loop. */
  private loopDrag: { x0: number; x1: number } | null = null;
  private sampleBtn = button('Make sample', () => void this.makeSample(), { cls: 'btn small primary', icon: 'cut', title: 'Cut the selected span of the reference into samples/ and place it on a new track' });
  private unsubs: (() => void)[] = [];

  constructor(private store: Store, private player: Player, private openPad?: () => void, private looper?: Looper) {
    const view = el('div', { class: 'arr-view' }, [this.canvas, this.tip]);
    this.scroller.append(el('div', { class: 'arr-body' }, [this.heads, view]));
    const arrangeBtn = button('Arrange as the record', () => void this.arrange(), {
      cls: 'btn small',
      icon: 'arrange',
      title: 'Read where each stem sounds, the song form, and what the record repeats past the stems; then rebuild the tags',
    });
    const bar = el('div', { class: 'arr-toolbar' }, [
      button('−', () => this.zoom(1 / 1.5), { cls: 'btn small', title: 'Zoom out (Ctrl+wheel)' }),
      button('+', () => this.zoom(1.5), { cls: 'btn small', title: 'Zoom in (Ctrl+wheel)' }),
      button('Whole song', () => this.fit(), { cls: 'btn small' }),
      this.zoomLabel,
      button('Undo', () => void this.undo(), { cls: 'btn small', title: 'Take back the last edit (Ctrl+Z): its lines are kept in edits/, marked undone' }),
      button('Redo', () => void this.redo(), { cls: 'btn small', title: 'Run again the edit Undo took back (Ctrl+Y or Ctrl+Shift+Z). A new edit after an undo ends what can be redone.' }),
      this.pointerChip,
      this.sampleBtn,
      ...(this.openPad
        ? [button('Pad', () => this.openPad?.(), { cls: 'btn small', icon: 'pad', title: 'Play effects on what you point at with the touchpad, and print them into the track' })]
        : []),
      el('span', { class: 'grow' }),
      this.status,
      arrangeBtn,
    ]);
    this.el.append(bar, this.scroller);

    this.canvas.addEventListener('wheel', (e) => {
      if (e.ctrlKey) {
        e.preventDefault();
        const at = this.left + e.offsetX / this.pxPerSec;
        this.pxPerSec = Math.min(400, Math.max(0.5, this.pxPerSec * (e.deltaY < 0 ? 1.2 : 1 / 1.2)));
        this.left = Math.max(0, at - e.offsetX / this.pxPerSec);
        this.draw();
      } else if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
        e.preventDefault();
        this.left = Math.max(0, this.left + (e.deltaX || e.deltaY) / this.pxPerSec);
        this.draw();
      }
    }, { passive: false });
    this.canvas.addEventListener('mousedown', (e) => {
      // focus for Esc, without the browser scrolling the view under the pointer
      // (that moved a double-click on a section onto the ruler)
      e.preventDefault();
      this.el.focus({ preventScroll: true });
      if (e.button !== 0) return;
      if (e.offsetY >= TOP && e.offsetY < TOP + LANE && this.store.session?.reference) {
        this.refDrag = { x0: e.offsetX, x1: e.offsetX };
        return;
      }
      if (e.offsetY < RULER && this.looper) {
        this.loopDrag = { x0: e.offsetX, x1: e.offsetX };
        return;
      }
      if (e.offsetY < TRACKS) return;
      const hit = this.hitAt(e.offsetX, e.offsetY);
      if (hit?.kind === 'clip' && hit.track && hit.clip && !e.altKey) {
        this.gesture = { kind: this.edgeAt(e.offsetX, hit) ?? 'move', track: hit.track, clip: hit.clip, x0: e.offsetX, dx: 0, copy: false, free: false };
        return;
      }
      this.drag = { x0: e.offsetX, y0: e.offsetY, x1: e.offsetX, y1: e.offsetY };
    });
    this.canvas.addEventListener('mousemove', (e) => {
      if (this.gesture && (e.buttons & 1)) {
        Object.assign(this.gesture, { dx: e.offsetX - this.gesture.x0, copy: e.ctrlKey || e.metaKey, free: e.shiftKey });
        this.draw();
        return;
      }
      if (this.refDrag && (e.buttons & 1)) {
        this.refDrag.x1 = e.offsetX;
        this.draw();
        return;
      }
      if (this.loopDrag && (e.buttons & 1)) {
        this.loopDrag.x1 = e.offsetX;
        this.draw();
        return;
      }
      if (this.drag && (e.buttons & 1)) {
        this.drag.x1 = e.offsetX;
        this.drag.y1 = e.offsetY;
        this.draw();
        return;
      }
      this.hover(e);
    });
    this.canvas.addEventListener('mouseleave', () => (this.tip.style.display = 'none'));
    this.canvas.addEventListener('mouseup', (e) => {
      // only the left button clicks and drags; the right one opens the menu
      if (e.button !== 0) return;
      const g = this.gesture;
      this.gesture = null;
      if (g) {
        Object.assign(g, { copy: e.ctrlKey || e.metaKey, free: e.shiftKey });
        if (Math.abs(g.dx) > 3) return void this.commitGesture(g);
        this.draw();
        return this.click(e);
      }
      const r = this.refDrag;
      this.refDrag = null;
      if (r) {
        if (Math.abs(r.x1 - r.x0) > 6) return this.pickRefSpan(r, e.shiftKey);
        this.refSpan = null;
        this.drawSampleBtn();
        this.draw();
        return this.click(e);
      }
      const ld = this.loopDrag;
      this.loopDrag = null;
      if (ld) {
        const bars = Math.abs(ld.x1 - ld.x0) > 6 ? this.loopBars(ld) : null;
        if (bars && this.looper) {
          void this.looper.start({ from: bars[0], to: bars[1], label: bars[0] === bars[1] ? `bar ${bars[0]}` : `bars ${bars[0]}–${bars[1]}` });
          this.draw();
          return;
        }
        this.draw();
        return this.click(e);
      }
      const d = this.drag;
      this.drag = null;
      if (d && Math.abs(d.x1 - d.x0) > 6) {
        this.pointSpan(d);
        return;
      }
      this.click(e);
    });
    this.canvas.addEventListener('contextmenu', (e) => {
      e.preventDefault();
      this.tip.style.display = 'none';
      this.openMenu(e);
    });
    this.canvas.addEventListener('dblclick', (e) => {
      const t = this.left + e.offsetX / this.pxPerSec;
      const sec = e.offsetY >= RULER && e.offsetY < TOP ? this.hitAt(e.offsetX, e.offsetY) : null;
      if (sec && this.looper) {
        const s = this.store.session?.sections?.find((x) => `section:${x.id}` === sec.id);
        if (s) return void this.looper.toggle({ from: s.start_bar + 1, to: s.end_bar, label: s.name });
      }
      void this.player.playAt(t, e.offsetY < TOP + LANE && e.offsetY >= TOP ? 'reference' : 'render');
    });
    this.el.tabIndex = 0;
    this.el.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && (this.store.pointer || this.refSpan)) {
        this.store.setPointer(null);
        this.sel = null;
        this.refSpan = null;
        this.drawSampleBtn();
        this.draw();
        e.stopPropagation();
        return;
      }
      if (this.editKey(e)) {
        e.preventDefault();
        e.stopPropagation();
      }
    });

    this.unsubs.push(
      store.on('session', () => {
        this.rebuild();
        void this.loadRef();
      }),
      store.on('renders', () => {
        void this.loadMaster();
        this.rebuild();
      }),
      store.on('playhead', () => this.drawPlayhead()),
      store.on('pointer', () => {
        this.drawPointerChip();
        this.draw();
      }),
      store.on('tags', () => this.draw()),
      store.on('arrangement', () => this.drawStatus()),
    );
    this.looper?.onChange(() => this.draw());
    new ResizeObserver(() => (this.pxPerSec ? this.draw() : this.fit())).observe(this.scroller);
    this.rebuild();
    this.drawPointerChip();
    this.drawStatus();
    this.drawSampleBtn();
    void this.loadMaster();
    void this.loadRef();
  }

  /**
   * Where a section, or the bars a slot is about, lie on the ruler: for the
   * ribbons, which cannot find them as elements (the lanes are one canvas).
   */
  anchors(ent: string): AnchorRect[] {
    const s = this.store.session;
    if (!s || !this.pxPerSec || !this.canvas.isConnected) return [];
    let span: [number, number] | null = null;
    const bs = this.store.barSeconds;
    if (ent.startsWith('section:')) {
      const sec = (s.sections ?? []).find((x) => `section:${x.id}` === ent);
      if (sec) span = [sec.start_bar * bs, sec.end_bar * bs];
    } else if (ent.startsWith('slot:')) {
      const w = this.store.profile?.slots.find((x) => `slot:${x.name}` === ent)?.where;
      if (w) span = [w.from, w.to];
    }
    if (!span) return [];
    const c = this.canvas.getBoundingClientRect();
    if (!c.width) return [];
    const x0 = c.left + (span[0] - this.left) * this.pxPerSec;
    const x1 = c.left + (span[1] - this.left) * this.pxPerSec;
    const clipped = x1 < c.left || x0 > c.right;
    const left = Math.min(Math.max(x0, c.left), c.right - 4);
    const right = Math.max(Math.min(x1, c.right), left + 4);
    return [{ left, right, top: c.top + RULER, bottom: c.top + TOP, col: 2, clipped }];
  }

  // ── geometry ────────────────────────────────────────────────────────

  private get barFrames(): number {
    const s = this.store.session!;
    return ((4 * 60) / s.tempo) * s.sample_rate;
  }

  /** The bar a clip starts in, as the kernel computes it (a start a sample
   * before a bar line belongs to that bar). */
  private barOf(frame: number): number {
    return Math.floor(frame / this.barFrames + 1e-3);
  }

  /** A clip's tag id, as the kernel writes it: clip:<track>@<bar>, with a
   * suffix when two clips of a track start in one bar. */
  private clipId(t: Track, c: Clip): string {
    if (!t.clips?.length) return `track:${t.id}`;
    const seen = new Map<number, number>();
    for (const x of [...t.clips].sort((a, b) => a.start - b.start)) {
      const bar = this.barOf(x.start);
      const n = (seen.get(bar) ?? 0) + 1;
      seen.set(bar, n);
      if (x.start === c.start && x.source === c.source) return n === 1 ? `clip:${t.id}@${bar}` : `clip:${t.id}@${bar}.${n}`;
    }
    return `track:${t.id}`;
  }

  private hitAt(px: number, py: number): Hit | null {
    const s = this.store.session;
    if (!s || !this.pxPerSec) return null;
    const t = this.left + px / this.pxPerSec;
    const rate = s.sample_rate;
    if (py >= RULER && py < TOP) {
      const bs = this.store.barSeconds;
      const sec = (s.sections ?? []).find((x) => t >= x.start_bar * bs && t < x.end_bar * bs);
      return sec ? { id: `section:${sec.id}`, kind: 'section', label: sec.name, start: sec.start_bar * bs, end: sec.end_bar * bs } : null;
    }
    if (py < TRACKS) return null;
    const tr = s.tracks[Math.floor((py - TRACKS) / ROW)];
    if (!tr) return null;
    for (const c of this.clipsOf(tr)) {
      const a = c.start / rate;
      const b = (c.start + c.length) / rate;
      if (t >= a && t < b) {
        const bar = this.barOf(c.start);
        return {
          id: this.clipId(tr, c),
          kind: 'clip',
          label: (() => {
            const end = Math.max(bar + 1, Math.ceil((c.start + c.length) / this.barFrames));
            return end <= bar + 1 ? `${tr.name} · bar ${bar + 1}` : `${tr.name} · bars ${bar + 1}–${end}`;
          })(),
          start: a,
          end: b,
          track: tr,
          clip: c,
        };
      }
    }
    return null;
  }

  private clipsOf(t: Track): Clip[] {
    return t.clips?.length ? t.clips : [{ start: t.offset, source: 0, length: t.frames }];
  }

  // ── pointing ────────────────────────────────────────────────────────

  private click(e: MouseEvent) {
    const t = this.left + e.offsetX / this.pxPerSec;
    const y = e.offsetY;
    if (y < RULER) return void this.player.seek(t);
    const hit = this.hitAt(e.offsetX, y);
    if (y >= TOP && y < TOP + LANE) return void this.player.playAt(t, 'reference');
    if (y >= TOP + LANE && y < TRACKS) return void this.player.playAt(t, 'render');
    if (hit?.kind === 'clip' && e.altKey && hit.track && hit.clip) {
      // hear the track alone from the clicked point, as it sits in the song
      // (its clips, whatever file they read from)
      return void this.player.previewTrack(hit.track.id, t, Math.min(this.store.songLength(), t + 60));
    }
    if (hit) {
      // while the song plays, selecting a clip leaves it playing where it is
      this.pick(hit, !this.store.playing);
    } else {
      this.store.setPointer(null);
      this.sel = null;
      this.player.seek(t);
    }
    this.el.focus({ preventScroll: true });
  }

  /** Point at a clip or a section and select it; with `seek`, the playhead
   * goes to its start. */
  private pick(hit: Hit, seek: boolean) {
    this.store.setPointer({ entities: [hit.id], start: hit.start, end: hit.end, tracks: hit.track ? [hit.track.id] : [], label: hit.label });
    this.sel = hit.track && hit.clip ? { track: hit.track.id, frame: hit.clip.start } : null;
    // the thing pointed at is the thing selected: ribbons run from it, and the Shape tab draws it
    this.store.select(hit.track ? `track:${hit.track.id}` : hit.id, 2);
    if (seek) this.player.seek(hit.start);
  }

  // ── the menu under the right button ─────────────────────────────────

  /** The keys go on working after a menu: Ctrl+Z straight after a Delete. */
  private refocus = () => this.el.focus({ preventScroll: true });

  private historyItems(): MenuEntry[] {
    return [
      'sep',
      { label: 'Undo', keys: 'Ctrl+Z', run: () => void this.undo() },
      { label: 'Redo', keys: 'Ctrl+Y', run: () => void this.redo() },
    ];
  }

  private trackItems(t: Track, remove: boolean): MenuEntry[] {
    return [
      { label: t.mute ? `Unmute ${t.name}` : `Mute ${t.name}`, run: () => this.patchStrip(t, 'mute') },
      { label: t.solo ? `Unsolo ${t.name}` : `Solo ${t.name}`, run: () => this.patchStrip(t, 'solo') },
      remove && { label: `Remove the track ${t.name}`, danger: true, run: () => void this.edit([`track ${t.id}: remove`], () => this.letGo(t.id)) },
    ];
  }

  /** Stop pointing at a track that is gone. */
  private letGo(track: string) {
    if (this.sel?.track === track) this.sel = null;
    if (this.store.pointer?.tracks?.includes(track)) this.store.setPointer(null);
  }

  /** What can be done with what is under the mouse. */
  private openMenu(e: MouseEvent) {
    const s = this.store.session;
    if (!s || !this.pxPerSec) return;
    const bf = this.barFrames;
    const t = Math.max(0, this.left + e.offsetX / this.pxPerSec);
    const raw = Math.round(t * s.sample_rate);
    const snapped = this.snap(raw, e.shiftKey);
    const hit = this.hitAt(e.offsetX, e.offsetY);
    const row = e.offsetY >= TRACKS ? s.tracks[Math.floor((e.offsetY - TRACKS) / ROW)] : undefined;
    const from = this.clipboard && s.tracks.find((x) => x.id === this.clipboard!.track);
    const paste: MenuEntry = from
      ? { label: `Paste ${from.name}'s clip at ${posWord(snapped, bf)}`, keys: 'Ctrl+V: at the playhead', run: () => this.pasteAt(snapped) }
      : { label: 'Paste', keys: 'Ctrl+V', disabled: true, run: () => {} };
    const looper = this.looper;
    const loopItem = (a: number, b: number, label: string): MenuEntry => {
      if (!looper) return null;
      const [x, y] = looper.barsOf(a, b);
      return { label: x === y ? `Loop bar ${x}` : `Loop bars ${x}–${y}`, keys: 'L', run: () => void looper.start({ from: x, to: y, label }) };
    };
    const stopLoop: MenuEntry = looper?.region ? { label: 'Stop the loop', keys: 'L', run: () => looper.stop() } : null;
    // the song's own loop, which Play goes round: an edit line, kept with the song
    const songLoop = (a: number, b: number): MenuEntry => {
      if (s.loop?.[0] === a && s.loop?.[1] === b) return null;
      const bars = a === b ? `bar ${a}` : `bars ${a}-${b}`;
      return { label: `Make ${a === b ? `bar ${a}` : `bars ${a}–${b}`} the song's loop`, keys: 'Play goes round it', run: () => void this.edit([`loop = ${bars}`]) };
    };
    const noSongLoop: MenuEntry = s.loop ? { label: "Take the song's loop off", keys: 'Play runs on', run: () => void this.edit(['loop = none']) } : null;
    const entries: MenuEntry[] = [];
    if (hit?.kind === 'clip' && hit.track && hit.clip) {
      const { track, clip } = hit;
      // the menu acts on the clip under the mouse, so that clip is the selection
      this.pick(hit, false);
      const end = clip.start + clip.length;
      // on the beat when the beat is inside the clip, else exactly where the mouse is
      const cut = raw > clip.start && raw < end ? (snapped > clip.start && snapped < end ? snapped : raw) : null;
      entries.push(
        { title: hit.label },
        { label: 'Copy', keys: 'Ctrl+C', run: () => this.copyClip(track, clip) },
        { label: 'Cut', keys: 'Ctrl+X', run: () => this.cutClip(track, clip) },
        paste,
        { label: 'Duplicate after itself', keys: 'Ctrl+D', run: () => this.duplicateClip(track, clip) },
        { label: cut === null ? 'Split here' : `Split at ${posWord(cut, bf)}`, keys: 'S: at the playhead', disabled: cut === null, run: () => cut !== null && this.splitClip(track, clip, cut) },
        { label: 'Delete', keys: 'Del', danger: true, run: () => this.deleteClip(track, clip) },
        'sep',
        loopItem(hit.start, hit.end, hit.label),
        stopLoop,
        { label: `Hear ${track.name} alone from here`, keys: 'Alt+click', run: () => void this.player.previewTrack(track.id, t, Math.min(this.store.songLength(), t + 60)) },
        'sep',
        ...this.trackItems(track, false),
      );
    } else if (hit?.kind === 'section') {
      this.pick(hit, false);
      entries.push({ title: hit.label }, loopItem(hit.start, hit.end, hit.label), stopLoop, { label: 'Play from its start', run: () => void this.player.playAt(hit.start, 'render') });
    } else if (row) {
      entries.push({ title: row.name }, paste, 'sep', loopItem(t, t, `bar ${Math.floor(raw / bf + 1e-6) + 1}`), stopLoop, 'sep', ...this.trackItems(row, true));
    } else if (e.offsetY < RULER) {
      const bar = Math.floor(raw / bf + 1e-6) + 1;
      const bs = this.store.barSeconds;
      entries.push(
        { title: `bar ${bar}` },
        { label: 'Play from here', keys: 'double-click', run: () => void this.player.playAt(t, 'render') },
        loopItem(t, t, `bar ${bar}`),
        loopItem(t, (bar + 3) * bs, `bars ${bar}–${bar + 3}`),
        stopLoop,
        'sep',
        looper?.region && !looper.region.song ? songLoop(looper.region.from, looper.region.to) : null,
        songLoop(1, Math.max(1, Math.ceil(this.store.songLength() / bs - 1e-6))),
        noSongLoop,
      );
    } else entries.push(stopLoop);
    showMenu(e.clientX, e.clientY, [...entries, ...this.historyItems()], this.refocus);
  }

  /** The whole bars a drag across the ruler covers (1-based, inclusive):
   * every bar the drag touches, within the song. */
  private loopBars(d: { x0: number; x1: number }): [number, number] | null {
    const bs = this.store.barSeconds;
    if (!this.looper || !(bs > 0)) return null;
    const a = Math.max(0, this.left + Math.min(d.x0, d.x1) / this.pxPerSec);
    const b = Math.max(a, this.left + Math.max(d.x0, d.x1) / this.pxPerSec);
    const [from, to] = this.looper.barsOf(a, b);
    const last = Math.max(1, Math.ceil(this.store.songLength() / bs - 1e-6));
    if (from > last) return null;
    return [from, Math.min(to, last)];
  }

  private pointSpan(d: { x0: number; y0: number; x1: number; y1: number }) {
    const s = this.store.session!;
    const a = this.left + Math.min(d.x0, d.x1) / this.pxPerSec;
    const b = this.left + Math.max(d.x0, d.x1) / this.pxPerSec;
    const r0 = Math.max(0, Math.floor((Math.min(d.y0, d.y1) - TRACKS) / ROW));
    const r1 = Math.min(s.tracks.length - 1, Math.floor((Math.max(d.y0, d.y1) - TRACKS) / ROW));
    const tracks = s.tracks.slice(r0, r1 + 1);
    const bs = this.store.barSeconds;
    const ba = Math.floor(a / bs) + 1;
    const bb = Math.ceil(b / bs);
    const who = tracks.length === 1 ? tracks[0].name : `${tracks.length} tracks`;
    this.store.setPointer({ start: a, end: b, tracks: tracks.map((t) => t.id), label: `${who} · bars ${ba}–${bb}` });
    this.el.focus({ preventScroll: true });
  }

  private drawPointerChip() {
    clear(this.pointerChip);
    const p = this.store.pointer;
    if (!p) return;
    const x = el('button', { class: 'chip-x', title: 'Stop pointing (Esc)' }, ['×']);
    x.addEventListener('click', () => this.store.setPointer(null));
    this.pointerChip.append(el('span', { class: 'chip' }, ['☞ ', p.label, x]));
  }

  private hover(e: MouseEvent) {
    const hit = this.hitAt(e.offsetX, e.offsetY);
    if (!hit) {
      this.tip.style.display = 'none';
      this.canvas.style.cursor = e.offsetY >= TRACKS ? 'crosshair' : e.offsetY < RULER && this.looper ? 'ew-resize' : 'text';
      this.canvas.title = e.offsetY < RULER && this.looper ? 'Drag across the bars to loop them · click to move the playhead' : '';
      return;
    }
    this.canvas.title = '';
    this.canvas.style.cursor = hit.kind === 'clip' ? (this.edgeAt(e.offsetX, hit) ? 'ew-resize' : 'grab') : 'pointer';
    const tags = this.store.tagsOf(hit.id);
    const ent = this.store.entity(hit.id);
    clear(this.tip);
    this.tip.append(el('div', { class: 'tip-title' }, [hit.label]));
    if (hit.kind === 'section') {
      const sec = this.store.session?.sections?.find((x) => `section:${x.id}` === hit.id);
      if (sec) this.tip.append(el('div', { class: 'muted small' }, [this.sectionNote(sec)]));
    }
    if (tags.length) this.tip.append(el('div', { class: 'tip-tags' }, tags.slice(0, 14).map((t) => el('span', { class: 'tag' }, [t]))));
    else if (ent) this.tip.append(el('div', { class: 'tip-tags' }, ent.words.slice(0, 10).map((t) => el('span', { class: 'tag dim' }, [t]))));
    if (ent?.deposits.length) this.tip.append(el('div', { class: 'small' }, [`you call it: ${ent.deposits.join(', ')}`]));
    this.tip.append(el('div', { class: 'muted small' }, [hit.kind === 'section' ? 'click to point at it · double-click to loop it' : 'click to select · right-click for the menu · drag to move (Shift: free, Ctrl: copy) · drag an edge to trim · S split, Del delete, Ctrl+C/X/V · Alt+click to hear the track alone, Alt+drag to point at a span']));
    this.tip.style.display = 'block';
    const vw = this.canvas.clientWidth;
    this.tip.style.left = `${Math.min(e.offsetX + 14, vw - 260)}px`;
    this.tip.style.top = `${e.offsetY + 14}px`;
  }

  private sectionNote(s: Section): string {
    const a = this.store.arrangement;
    if (s.source === 'reference') return 'Only the reference holds these bars: no stem plays them.';
    if (s.source === 'repeat') {
      const r = a?.repeats.find((x) => s.start_bar >= x.record_bars[0] && s.start_bar < x.record_bars[1]);
      return r
        ? `Repeats stem bars ${r.source_bars[0] + 1}–${r.source_bars[1]} (fit ${r.fit.toFixed(2)}; the stems fit their own bars at ${a?.own_fit_median.toFixed(2)}).`
        : 'Repeats earlier stem bars.';
    }
    return `bars ${s.start_bar + 1}–${s.end_bar}`;
  }

  private drawStatus() {
    const a = this.store.arrangement;
    const busy = this.store.arranging;
    if (busy) {
      this.status.textContent = `${busy.what} ${Math.round(busy.fraction * 100)}%`;
      return;
    }
    if (!a) {
      this.status.textContent = 'not arranged yet';
      return;
    }
    const un = a.unexplained.map(([x, y]) => `${x + 1}–${y}`).join(', ');
    this.status.textContent = `${a.song_bars} bars · stems ${a.stem_bars} · ${a.repeats.length} repeat${a.repeats.length === 1 ? '' : 's'}${un ? ` · reference only: ${un}` : ''}`;
  }

  private async arrange() {
    try {
      await this.store.api.arrange();
      this.store.arranging = { fraction: 0, what: 'starting' };
      this.drawStatus();
    } catch (e) {
      this.store.say(`arrange: ${(e as Error).message}`, 'error');
    }
  }

  /** Progress and results arrive as events; main.ts forwards them here. */
  arrangeEvent(ev: { state: string; fraction?: number; what?: string; error?: string }) {
    if (ev.state === 'progress' || ev.state === 'started') {
      this.store.arranging = { fraction: ev.fraction ?? 0, what: ev.what ?? 'arranging' };
    } else {
      this.store.arranging = null;
      if (ev.state === 'failed') this.store.say(`arrange failed: ${ev.error}`, 'error');
    }
    this.drawStatus();
  }

  // ── view ────────────────────────────────────────────────────────────

  private zoom(f: number) {
    this.pxPerSec = Math.min(400, Math.max(0.5, this.pxPerSec * f));
    this.draw();
  }

  private fit() {
    const len = Math.max(1, this.store.songLength());
    const w = this.canvas.parentElement!.clientWidth;
    if (!w) return;
    this.pxPerSec = Math.max(0.5, (w - 12) / len);
    this.left = 0;
    this.draw();
  }

  private patchStrip(t: Track, field: 'mute' | 'solo') {
    void this.edit([`track ${t.id}: ${t[field] ? 'un' : ''}${field}`]);
  }

  // ── editing: every gesture is an edit line ──────────────────────────

  /** Run lines in the "by hand" script; the kernel refuses what cannot be done. */
  private async edit(lines: string[], then?: (s: import('../api').Session) => void): Promise<boolean> {
    try {
      const run = await this.store.api.hand(lines);
      this.store.session = run.session;
      then?.(run.session);
      this.store.emit('session');
      this.store.say(`edit (${run.file}): ${run.done.join('; ')}`);
      return true;
    } catch (e) {
      this.store.say(`edit refused: ${(e as Error).message}`, 'error');
      this.draw();
      return false;
    }
  }

  private async undo() {
    try {
      const r = await this.store.api.undoEdit();
      this.store.session = r.session;
      this.store.emit('session');
      const u = r.undone;
      this.store.say(`undone: ${u.file.endsWith('.json') ? `${u.file} (a change the kernel made)` : `${u.file} lines ${u.from}–${u.to}`} · Ctrl+Y runs it again`);
    } catch (e) {
      this.store.say(`undo: ${(e as Error).message}`, 'error');
    }
  }

  /** Run again what the last undo took back. */
  private async redo() {
    try {
      const r = await this.store.api.redoEdit();
      this.store.session = r.session;
      this.store.emit('session');
      const u = r.redone;
      this.store.say(`redone: ${u.file.endsWith('.json') ? `${u.file} (a change the kernel made)` : `${u.file} lines ${u.from}–${u.to}`}`);
    } catch (e) {
      this.store.say(`redo: ${(e as Error).message}`, 'error');
    }
  }

  // ── what the keys and the menu do to a clip ─────────────────────────

  private clipWord(track: Track, clip: Clip): string {
    return `clip ${track.id} at ${insideWord(clip.start, clip.start + clip.length, this.barFrames)}`;
  }

  private copyClip(track: Track, clip: Clip) {
    this.clipboard = { track: track.id, clip: { ...clip } };
    this.store.say(`copied ${track.name}'s clip: Ctrl+V pastes it on ${track.name} at the playhead, a right-click pastes it where the mouse is`);
  }

  private deleteClip(track: Track, clip: Clip) {
    void this.edit([`${this.clipWord(track, clip)}: delete`], () => {
      this.sel = null;
      this.store.setPointer(null);
    });
  }

  private cutClip(track: Track, clip: Clip) {
    this.copyClip(track, clip);
    this.deleteClip(track, clip);
  }

  /** Put the copied clip on its own track at a frame of the song. */
  private pasteAt(frame: number) {
    const cb = this.clipboard;
    if (!cb) return;
    if (!this.store.session?.tracks.some((t) => t.id === cb.track)) {
      this.store.say('paste: the track the copied clip was on is gone', 'error');
      return;
    }
    void this.edit([`clips ${cb.track}: add source frame ${cb.clip.source} length ${cb.clip.length} frames at ${posWord(frame, this.barFrames)}`], () => this.select(cb.track, frame));
  }

  private duplicateClip(track: Track, clip: Clip) {
    const to = clip.start + clip.length;
    void this.edit([`${this.clipWord(track, clip)}: copy to ${posWord(to, this.barFrames)}`], () => this.select(track.id, to));
  }

  private splitClip(track: Track, clip: Clip, frame: number) {
    void this.edit([`${this.clipWord(track, clip)}: split at ${posWord(frame, this.barFrames)}`], () => this.select(track.id, frame));
  }

  /** Which edge of a clip the mouse is on, within 6 px. */
  private edgeAt(px: number, hit: Hit): 'start' | 'end' | null {
    const a = (hit.start - this.left) * this.pxPerSec;
    const b = (hit.end - this.left) * this.pxPerSec;
    if (b - a < 18) return null;
    if (px - a <= 6) return 'start';
    if (b - px <= 6) return 'end';
    return null;
  }

  private snap(frame: number, free: boolean): number {
    return Math.max(0, free ? Math.round(frame) : snapBeat(frame, this.barFrames));
  }

  /** Where a gesture would put the clip, kept inside its file. */
  private ghost(g: NonNullable<ArrangeTab['gesture']>): Clip {
    const rate = this.store.session!.sample_rate;
    const d = (g.dx / this.pxPerSec) * rate;
    const c = g.clip;
    const end = c.start + c.length;
    if (g.kind === 'move') return { ...c, start: this.snap(c.start + d, g.free) };
    if (g.kind === 'start') {
      const s = Math.min(end - 1, Math.max(c.start - c.source, this.snap(c.start + d, g.free)));
      return { start: s, source: c.source + (s - c.start), length: end - s };
    }
    const e = Math.max(c.start + 1, Math.min(c.start + g.track.frames - c.source, this.snap(end + d, g.free)));
    return { ...c, length: e - c.start };
  }

  private commitGesture(g: NonNullable<ArrangeTab['gesture']>) {
    const bf = this.barFrames;
    const c = g.clip;
    const n = this.ghost(g);
    const at = `clip ${g.track.id} at ${insideWord(c.start, c.start + c.length, bf)}`;
    const line =
      g.kind === 'move'
        ? `${at}: ${g.copy ? 'copy' : 'move'} to ${posWord(n.start, bf)}`
        : g.kind === 'start'
          ? `${at}: start at ${posWord(n.start, bf)}`
          : `${at}: end at ${posWord(n.start + n.length, bf)}`;
    if (n.start === c.start && n.length === c.length) return this.draw();
    void this.edit([line], () => this.select(g.track.id, n.start));
  }

  /** Select the clip of a track playing at a frame, and point at it for the chat. */
  private select(track: string, frame: number) {
    this.sel = { track, frame };
    const s = this.store.session;
    const t = s?.tracks.find((x) => x.id === track);
    const c = t && this.clipsOf(t).find((x) => frame >= x.start && frame < x.start + x.length);
    if (!s || !t || !c) return;
    const bar = this.barOf(c.start);
    const end = Math.max(bar + 1, Math.ceil((c.start + c.length) / this.barFrames));
    this.store.setPointer({
      entities: [this.clipId(t, c)],
      start: c.start / s.sample_rate,
      end: (c.start + c.length) / s.sample_rate,
      tracks: [t.id],
      label: end <= bar + 1 ? `${t.name} · bar ${bar + 1}` : `${t.name} · bars ${bar + 1}–${end}`,
    });
  }

  private selected(): { track: Track; clip: Clip } | null {
    const s = this.store.session;
    if (!s || !this.sel) return null;
    const track = s.tracks.find((t) => t.id === this.sel!.track);
    const clip = track && this.clipsOf(track).find((c) => c.length > 0 && this.sel!.frame >= c.start && this.sel!.frame < c.start + c.length);
    return track && clip ? { track, clip } : null;
  }

  /** The editing keys; true when the key was used. */
  private editKey(e: KeyboardEvent): boolean {
    const ctrl = e.ctrlKey || e.metaKey;
    const k = e.key.toLowerCase();
    if (ctrl && k === 'z') {
      void (e.shiftKey ? this.redo() : this.undo());
      return true;
    }
    if (ctrl && k === 'y') {
      void this.redo();
      return true;
    }
    const s = this.store.session;
    if (!s) return false;
    const playhead = Math.round(this.store.playhead * s.sample_rate);
    if (ctrl && k === 'v' && this.clipboard) {
      this.pasteAt(this.snap(playhead, e.shiftKey));
      return true;
    }
    const sel = this.selected();
    if (!sel) return false;
    const { track, clip } = sel;
    if (ctrl && k === 'c') {
      this.copyClip(track, clip);
      return true;
    }
    if (ctrl && k === 'x') {
      this.cutClip(track, clip);
      return true;
    }
    if (ctrl && k === 'd') {
      this.duplicateClip(track, clip);
      return true;
    }
    if (ctrl) return false;
    if (k === 'delete' || k === 'backspace') {
      this.deleteClip(track, clip);
      return true;
    }
    if (k === 's') {
      if (playhead <= clip.start || playhead >= clip.start + clip.length) {
        this.store.say('split: put the playhead inside the selected clip (click the ruler), or right-click the clip where it should be cut', 'error');
        return true;
      }
      this.splitClip(track, clip, playhead);
      return true;
    }
    return false;
  }

  // ── samples from the reference ──────────────────────────────────────

  private pickRefSpan(r: { x0: number; x1: number }, free: boolean) {
    const s = this.store.session!;
    const rate = s.sample_rate;
    const toFrame = (px: number) => this.snap((this.left + px / this.pxPerSec) * rate, free);
    const a = toFrame(Math.min(r.x0, r.x1));
    const b = toFrame(Math.max(r.x0, r.x1));
    this.refSpan = b > a ? [a / rate, b / rate] : null;
    this.drawSampleBtn();
    this.draw();
  }

  private drawSampleBtn() {
    const span = this.refSpan;
    this.sampleBtn.style.display = span ? '' : 'none';
    if (span) {
      const bs = this.store.barSeconds;
      this.sampleBtn.lastChild!.textContent = `Make sample (bars ${Number((span[0] / bs + 1).toFixed(2))}–${Number((span[1] / bs + 1).toFixed(2))})`;
    }
  }

  private async makeSample() {
    const s = this.store.session;
    const span = this.refSpan;
    if (!s || !span) return;
    const bf = this.barFrames;
    const a = Math.round(span[0] * s.sample_rate);
    const b = Math.round(span[1] * s.sample_rate);
    const suggested = `ref-${posWord(a, bf).replace(/^bar |^frame /, '')}`.replace(/\./g, '_');
    const asked = prompt('Name the sample (it is written to samples/<name>.wav and placed on a new track where it came from; drag it anywhere)', suggested);
    if (asked === null) return;
    const name = slugName(asked);
    const id = freeId(name, s.tracks.map((t) => t.id));
    const ok = await this.edit(
      [`sample ${name} = reference ${posWord(a, bf)} to ${posWord(b, bf)}`, `track ${id} = sample ${name} at ${posWord(a, bf)}`],
      () => this.select(id, a),
    );
    if (ok) {
      this.refSpan = null;
      this.drawSampleBtn();
      void this.store.loadTree();
    }
  }

  private rebuild() {
    clear(this.heads);
    const s = this.store.session;
    if (!s) return;
    const len = this.store.songLength();
    this.heads.append(
      el('div', { class: 'arr-ruler-head', style: `height:${RULER}px` }, [
        `${s.tempo} BPM · ${Math.floor(len / 60)}:${String(Math.round(len % 60)).padStart(2, '0')}`,
      ]),
      el('div', { class: 'arr-ruler-head', style: `height:${SECT}px` }, [`${s.sections?.length ?? 0} sections`]),
    );
    const ref = s.reference;
    this.heads.append(
      el('div', { class: 'arr-head lane ref', style: `height:${LANE}px`, title: ref?.file ?? 'No reference: set one from the Explorer' }, [
        el('div', { class: 'arr-name' }, ['★ Reference']),
        el('div', { class: 'muted small' }, [ref ? ref.name : 'none set']),
      ]),
      this.masterHead(),
    );
    let bus = '';
    for (const t of s.tracks) {
      const m = el('button', { class: `ms${t.mute ? ' on mute' : ''}`, title: 'Mute' }, ['M']);
      const so = el('button', { class: `ms${t.solo ? ' on solo' : ''}`, title: 'Solo' }, ['S']);
      m.addEventListener('click', () => this.patchStrip(t, 'mute'));
      so.addEventListener('click', () => this.patchStrip(t, 'solo'));
      const first = t.bus !== bus;
      bus = t.bus;
      const head = el('div', { class: `arr-head${first ? ' bus-first' : ''}`, style: `height:${ROW}px;border-left-color:${t.colour}`, title: t.file, 'data-ent': `track:${t.id}` }, [
        el('div', { class: 'arr-name' }, [t.name]),
        el('div', { class: 'arr-meta' }, [
          el('span', { class: 'muted' }, [`${t.bus} · ${t.clips?.length ?? 1} clip${t.clips?.length === 1 ? '' : 's'} · ${t.gain_db >= 0 ? '+' : ''}${t.gain_db.toFixed(1)} dB`]),
          el('span', { class: 'grow' }),
          m,
          so,
        ]),
      ]);
      head.addEventListener('contextmenu', (e) => {
        e.preventDefault();
        showMenu(e.clientX, e.clientY, [{ title: t.name }, ...this.trackItems(t, true), ...this.historyItems()], this.refocus);
      });
      this.heads.append(head);
    }
    if (!this.pxPerSec) this.fit();
    else this.draw();
  }

  /** The master lane's head: the render, and what it did not hear. */
  private masterHead(): HTMLElement {
    const rev = this.master?.rev;
    const u = rev ? this.store.unheard(rev) : null;
    const changes = Array.isArray(u) ? u : [];
    const note = !rev
      ? el('div', { class: 'muted small' }, ['no bounce yet (F5 makes one)'])
      : changes.length
        ? el('div', { class: 'muted small', title: `This lane draws ${rev}, a bounce made on request. The session is the state and Play plays it; nothing needs rendering to go on working. Since ${rev}:\n· ${changes.slice(0, 30).join('\n· ')}${changes.length > 30 ? '\n…' : ''}\n\nF5 makes a new bounce when you want one measured.` }, [
            `${rev} · ${changes.length} change${changes.length === 1 ? '' : 's'} behind the session`,
          ])
        : el('div', { class: 'muted small' }, [u === 'untracked' ? `${rev} · made before renders kept their mix` : rev]);
    return el('div', { class: `arr-head lane master${changes.length ? ' stale' : ''}`, style: `height:${LANE}px`, 'data-ent': 'master' }, [
      el('div', { class: 'arr-name' }, ['Master (render)']),
      note,
    ]);
  }

  private async loadMaster() {
    const r = this.store.latest();
    if (!r || this.master?.rev === r.revision) return;
    const master = r.bounces.find((b) => b.kind === 'master');
    this.master = { rev: r.revision, peaks: null, loud: null, rate: r.sample_rate, offset: 0 };
    if (master?.file) {
      this.store.api.peaks(`rev=${r.revision}&file=master.wav`).then((p) => {
        if (this.master?.rev === r.revision) {
          this.master.peaks = p.peaks;
          this.draw();
        }
      }).catch(() => {});
    }
    this.store.api.frames(r.revision).then((f) => {
      if (this.master?.rev === r.revision) {
        this.master.loud = (f.short_term as number[]) ?? null;
        this.draw();
      }
    }).catch(() => {});
    this.rebuild();
  }

  private async loadRef() {
    const s = this.store.session;
    const r = s?.reference;
    if (!s || !r) {
      this.ref = null;
      return;
    }
    if (this.ref?.file === r.file) return;
    this.ref = { file: r.file, peaks: null, loud: null, rate: r.sample_rate, offset: r.offset / s.sample_rate };
    this.store.api.peaks('reference=true').then((p) => {
      if (this.ref?.file === r.file) {
        this.ref.peaks = p.peaks;
        this.draw();
      }
    }).catch(() => {});
    this.store.api.referenceFrames().then((f) => {
      if (this.ref?.file === r.file) {
        this.ref.loud = (f.short_term as number[]) ?? null;
        this.draw();
      }
    }).catch(() => {});
    this.fit();
  }

  /** Peaks belong to a file: a track whose file changed (a swing, a pad
   * print) is drawn from its new file, not from what was cached for its id. */
  private peakKey(t: Track): string {
    return `${t.id}|${t.file}`;
  }

  private ensurePeaks(t: Track) {
    const k = this.peakKey(t);
    if (this.peaks.has(k)) return;
    this.peaks.set(k, 'loading');
    this.store.api.peaks(`track=${encodeURIComponent(t.id)}`)
      .then((p) => {
        this.peaks.set(k, p.peaks);
        this.draw();
      })
      .catch(() => this.peaks.set(k, 'failed'));
  }

  /** A waveform from 1024-frame (min, max) buckets, between x0 and x1;
   * `start` is where the file's frame 0 sits on the song timeline. */
  private wave(g: CanvasRenderingContext2D, p: Peaks, rate: number, start: number, top: number, h: number, x0: number, x1: number, colour: string) {
    const per = 1024 / rate;
    const mid = top + h / 2;
    const amp = h / 2 - 3;
    g.fillStyle = colour;
    for (let px = Math.floor(x0); px < x1; px++) {
      const sec = this.left + px / this.pxPerSec - start;
      const i0 = Math.floor(sec / per);
      const i1 = Math.max(i0 + 1, Math.floor((sec + 1 / this.pxPerSec) / per));
      let lo = 0;
      let hi = 0;
      for (let k = Math.max(0, i0); k < i1 && k < p.length; k++) {
        lo = Math.min(lo, p[k][0]);
        hi = Math.max(hi, p[k][1]);
      }
      g.fillRect(px, mid - hi * amp, 1, Math.max(1, (hi - lo) * amp));
    }
  }

  private overview(g: CanvasRenderingContext2D, o: Overview | null, top: number, w: number, label: string, colour: string, loudColour: string) {
    g.fillStyle = '#181818';
    g.fillRect(0, top, w, LANE);
    g.strokeStyle = '#2c2c2c';
    g.beginPath();
    g.moveTo(0, top + LANE - 0.5);
    g.lineTo(w, top + LANE - 0.5);
    g.stroke();
    if (!o) return;
    const x = (sec: number) => (sec - this.left) * this.pxPerSec;
    if (o.peaks) this.wave(g, o.peaks, o.rate, o.offset, top + 2, LANE - 4, Math.max(0, x(o.offset)), w, colour);
    if (o.loud) {
      // −40 … 0 LUFS across the lane height
      g.strokeStyle = loudColour;
      g.lineWidth = 1.5;
      g.beginPath();
      let started = false;
      const right = this.left + w / this.pxPerSec;
      for (let k = 0; k < o.loud.length; k++) {
        const sec = o.offset + (k + 1) * 0.1;
        if (sec < this.left || sec > right) continue;
        const y = top + LANE - 3 - ((Math.max(-40, o.loud[k]) + 40) / 40) * (LANE - 6);
        if (!started) {
          g.moveTo(x(sec), y);
          started = true;
        } else g.lineTo(x(sec), y);
      }
      g.stroke();
      g.lineWidth = 1;
    }
    g.fillStyle = loudColour;
    g.fillText(label, 6, top + 12);
  }

  private draw() {
    const s = this.store.session;
    const view = this.canvas.parentElement!;
    const w = view.clientWidth || 800;
    const rows = s?.tracks.length ?? 0;
    const h = TRACKS + rows * ROW;
    const dpr = window.devicePixelRatio || 1;
    this.canvas.width = w * dpr;
    this.canvas.height = h * dpr;
    this.canvas.style.width = `${w}px`;
    this.canvas.style.height = `${h}px`;
    const g = this.canvas.getContext('2d')!;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.fillStyle = '#1e1e1e';
    g.fillRect(0, 0, w, h);
    this.zoomLabel.textContent = `${this.pxPerSec.toFixed(1)} px/s`;
    if (!s || !this.pxPerSec) return;
    const rate = s.sample_rate;
    const x = (sec: number) => (sec - this.left) * this.pxPerSec;
    const right = this.left + w / this.pxPerSec;
    g.font = '11px system-ui, sans-serif';
    const bs = this.store.barSeconds;

    // bars, with a label every few
    let every = 1;
    while (bs * every * this.pxPerSec < 44) every *= 2;
    for (let b = Math.floor(this.left / bs / every) * every; b * bs < right; b += every) {
      const px = x(b * bs);
      g.strokeStyle = b % (every * 4) === 0 ? '#3a3a3a' : '#2a2a2a';
      g.beginPath();
      g.moveTo(px + 0.5, RULER);
      g.lineTo(px + 0.5, h);
      g.stroke();
      g.fillStyle = '#9d9d9d';
      g.fillText(String(b + 1), px + 3, 15);
    }

    // sections
    const ptr = this.store.pointer;
    for (const sec of s.sections ?? []) {
      const a = x(sec.start_bar * bs);
      const b = x(sec.end_bar * bs);
      if (b < 0 || a > w) continue;
      const col = KIND_COLOUR[sec.kind] ?? '#555';
      g.fillStyle = col + (sec.source === 'reference' ? '30' : '90');
      g.fillRect(a + 1, RULER + 2, Math.max(1, b - a - 2), SECT - 4);
      if (sec.source === 'reference') {
        g.setLineDash([3, 3]);
        g.strokeStyle = col;
        g.strokeRect(a + 1.5, RULER + 2.5, Math.max(1, b - a - 3), SECT - 5);
        g.setLineDash([]);
      }
      const selected = ptr?.entities?.includes(`section:${sec.id}`);
      if (selected) {
        g.strokeStyle = '#ffffff';
        g.lineWidth = 2;
        g.strokeRect(a + 1, RULER + 1, Math.max(1, b - a - 2), SECT - 2);
        g.lineWidth = 1;
      }
      g.save();
      g.beginPath();
      g.rect(a, RULER, b - a, SECT);
      g.clip();
      g.fillStyle = '#f0f0f0';
      g.fillText(`${sec.source === 'repeat' ? '↻ ' : ''}${sec.name}`, a + 5, RULER + 15);
      g.restore();
      // a faint wash of the section's colour behind the tracks
      g.fillStyle = col + '0c';
      g.fillRect(a, TRACKS, b - a, h - TRACKS);
    }

    // the bars a drag across the ruler would loop
    const lb = this.loopDrag && Math.abs(this.loopDrag.x1 - this.loopDrag.x0) > 6 ? this.loopBars(this.loopDrag) : null;
    if (lb) {
      const bs = this.store.barSeconds;
      const a = x((lb[0] - 1) * bs);
      const b = x(lb[1] * bs);
      g.fillStyle = '#3fb3a833';
      g.fillRect(a, 0, b - a, h);
      g.strokeStyle = '#3fb3a8';
      g.strokeRect(a + 0.5, 0.5, b - a - 1, RULER - 1);
      g.fillStyle = '#bff3ee';
      g.fillText(lb[0] === lb[1] ? `⟳ bar ${lb[0]}` : `⟳ bars ${lb[0]}–${lb[1]}`, a + 4, 15);
    }
    const loop = lb ? null : this.looper?.span;
    if (loop) {
      const a = x(loop[0]);
      const b = x(loop[1]);
      g.fillStyle = '#3fb3a855';
      g.fillRect(a, 0, b - a, RULER);
      g.fillStyle = '#3fb3a812';
      g.fillRect(a, TOP, b - a, h - TOP);
      g.strokeStyle = '#3fb3a8';
      g.beginPath();
      g.moveTo(a + 0.5, 0);
      g.lineTo(a + 0.5, h);
      g.moveTo(b - 0.5, 0);
      g.lineTo(b - 0.5, h);
      g.stroke();
      g.fillStyle = '#bff3ee';
      g.fillText(`⟳ ${this.looper?.updating ? 'loop · catching up…' : 'loop'}`, a + 4, 15);
    } else if (!lb && s.loop) {
      // the song's loop at rest: the bars Play will go round
      const a = x((s.loop[0] - 1) * bs);
      const b = x(s.loop[1] * bs);
      g.fillStyle = '#3fb3a826';
      g.fillRect(a, 0, b - a, RULER);
      g.strokeStyle = '#3fb3a8aa';
      g.beginPath();
      g.moveTo(a + 0.5, 0);
      g.lineTo(a + 0.5, RULER);
      g.moveTo(b - 0.5, 0);
      g.lineTo(b - 0.5, RULER);
      g.moveTo(a, RULER - 0.5);
      g.lineTo(b, RULER - 0.5);
      g.stroke();
    }

    this.overview(g, this.ref, TOP, w, 'reference · short-term LUFS', '#6f6448', '#e2b53e');
    this.overview(g, this.master, TOP + LANE, w, this.master ? `render ${this.master.rev} · short-term LUFS` : 'render (F5)', '#5a5a5a', '#e05a3c');

    const arr = this.store.arrangement;
    const undetermined = (t: Track, c: Clip) => {
      const bar = this.barOf(c.start);
      return arr?.repeats.some((r) => bar >= r.record_bars[0] && bar < r.record_bars[1] && r.undetermined.includes(t.id)) ?? false;
    };
    const repeated = (c: Clip) => {
      const bar = this.barOf(c.start);
      return arr?.repeats.some((r) => bar >= r.record_bars[0] && bar < r.record_bars[1]) ?? false;
    };
    const busOf = new Map(s.buses.map((b) => [b.id, b]));
    const anySolo = s.tracks.some((u) => u.solo) || s.buses.some((b) => b.solo);
    s.tracks.forEach((t, i) => {
      const top = TRACKS + i * ROW;
      g.fillStyle = i % 2 ? '#202020a0' : '#232323a0';
      g.fillRect(0, top, w, ROW);
      const bus = busOf.get(t.bus);
      const dim = t.mute || !!bus?.mute || (anySolo && !t.solo && !bus?.solo);
      const p = this.peaks.get(this.peakKey(t));
      for (const c of this.clipsOf(t)) {
        const a = c.start / rate;
        const b = (c.start + c.length) / rate;
        if (b < this.left || a > right) continue;
        const x0 = Math.max(0, x(a));
        const x1 = Math.min(w, x(b));
        const id = this.clipId(t, c);
        const sel = ptr?.entities?.includes(id) || ptr?.entities?.includes(`track:${t.id}`);
        g.globalAlpha = dim ? 0.35 : 1;
        g.fillStyle = t.colour + (sel ? '70' : '38');
        g.fillRect(x0, top + 2, Math.max(1, x1 - x0), ROW - 4);
        const unsure = repeated(c) && undetermined(t, c);
        if (unsure) g.setLineDash([4, 3]);
        g.strokeStyle = sel ? '#ffffff' : t.colour;
        g.lineWidth = sel ? 2 : 1;
        g.strokeRect(x0 + 0.5, top + 2.5, Math.max(1, x1 - x0 - 1), ROW - 5);
        g.lineWidth = 1;
        g.setLineDash([]);
        if (p === undefined) this.ensurePeaks(t);
        if (Array.isArray(p)) this.wave(g, p, rate, (c.start - c.source) / rate, top + 4, ROW - 8, x0, x1, t.colour);
        g.globalAlpha = 1;
        if (x1 - x0 > 40) {
          g.save();
          g.beginPath();
          g.rect(x0, top, x1 - x0, ROW);
          g.clip();
          g.fillStyle = '#e6e6e6';
          g.fillText(`${repeated(c) ? '↻ ' : ''}${t.name}`, x0 + 5, top + 13);
          g.restore();
        }
      }
    });

    // a clip being moved, copied or trimmed
    const gs = this.gesture;
    if (gs && Math.abs(gs.dx) > 3) {
      const row = s.tracks.findIndex((t) => t.id === gs.track.id);
      const n = this.ghost(gs);
      const a = x(n.start / rate);
      const b = x((n.start + n.length) / rate);
      g.fillStyle = gs.track.colour + '55';
      g.fillRect(a, TRACKS + row * ROW + 2, b - a, ROW - 4);
      g.setLineDash([4, 3]);
      g.strokeStyle = '#ffffff';
      g.strokeRect(a + 0.5, TRACKS + row * ROW + 2.5, b - a - 1, ROW - 5);
      g.setLineDash([]);
      g.fillStyle = '#ffffff';
      const edge = gs.kind === 'end' ? n.start + n.length : n.start;
      const label = `${gs.kind === 'move' ? (gs.copy ? 'copy to ' : 'to ') : gs.kind === 'start' ? 'start ' : 'end '}${posWord(edge, this.barFrames)}`;
      g.fillText(label, Math.max(2, gs.kind === 'end' ? b - g.measureText(label).width - 4 : a + 4), TRACKS + row * ROW + ROW - 7);
    }
    // a span of the reference to cut a sample from
    const rs = this.refDrag ? [this.left + Math.min(this.refDrag.x0, this.refDrag.x1) / this.pxPerSec, this.left + Math.max(this.refDrag.x0, this.refDrag.x1) / this.pxPerSec] : this.refSpan;
    if (rs) {
      g.fillStyle = 'rgba(226,181,62,0.22)';
      g.fillRect(x(rs[0]), TOP, x(rs[1]) - x(rs[0]), LANE);
      g.strokeStyle = '#e2b53e';
      g.strokeRect(x(rs[0]) + 0.5, TOP + 0.5, x(rs[1]) - x(rs[0]) - 1, LANE - 1);
    }

    // what the user points at: a span across lanes
    if (ptr && ptr.start !== undefined && !ptr.entities?.length) {
      const a = x(ptr.start);
      const b = x(ptr.end ?? ptr.start);
      const rowsOf = (ptr.tracks ?? []).map((id) => s.tracks.findIndex((t) => t.id === id)).filter((r) => r >= 0);
      const r0 = rowsOf.length ? Math.min(...rowsOf) : 0;
      const r1 = rowsOf.length ? Math.max(...rowsOf) : s.tracks.length - 1;
      g.fillStyle = 'rgba(120,180,255,0.14)';
      g.fillRect(a, TRACKS + r0 * ROW, b - a, (r1 - r0 + 1) * ROW);
      g.strokeStyle = 'rgba(120,180,255,0.9)';
      g.strokeRect(a + 0.5, TRACKS + r0 * ROW + 0.5, b - a - 1, (r1 - r0 + 1) * ROW - 1);
    }
    if (this.drag) {
      const d = this.drag;
      g.fillStyle = 'rgba(120,180,255,0.12)';
      g.fillRect(Math.min(d.x0, d.x1), Math.min(d.y0, d.y1), Math.abs(d.x1 - d.x0), Math.abs(d.y1 - d.y0));
    }
    this.drawPlayhead();
  }

  /** The bar that is lit (0-based), or -1. */
  private litBar = -1;
  /** Where the playhead was when it was last drawn. */
  private lastHead = 0;

  /** Where the song is. While it stands, a line at the playhead. While it
   * plays, the bar it is in is lit, one bar after another: a clock to see,
   * where a metronome would click. */
  private drawPlayhead() {
    const view = this.canvas.parentElement!;
    let line = view.querySelector('.playhead') as HTMLElement | null;
    if (!line) {
      line = el('div', { class: 'playhead' });
      view.append(line);
    }
    let light = view.querySelector('.barlight') as HTMLElement | null;
    if (!light) {
      light = el('div', { class: 'barlight' });
      view.append(light);
    }
    const w = view.clientWidth;
    const px = (this.store.playhead - this.left) * this.pxPerSec;
    const playing = this.store.playing;
    line.style.transform = `translateX(${px}px)`;
    line.style.display = playing || px < 0 || px > w ? 'none' : 'block';
    const bs = this.store.barSeconds;
    const bar = playing && bs > 0 && this.pxPerSec ? Math.floor(this.store.playhead / bs + 1e-6) : -1;
    const a = Math.max(0, (bar * bs - this.left) * this.pxPerSec);
    const b = Math.min(w, ((bar + 1) * bs - this.left) * this.pxPerSec);
    if (bar < 0 || b <= a) {
      light.style.display = 'none';
      this.litBar = -1;
    } else {
      light.style.display = 'block';
      light.style.transform = `translateX(${a}px)`;
      light.style.width = `${Math.max(2, b - a)}px`;
      light.dataset.bar = String(bar + 1);
      if (bar !== this.litBar) {
        // the tick: the bar comes on brighter than it stays
        this.litBar = bar;
        light.classList.remove('tick');
        void light.offsetWidth;
        light.classList.add('tick');
      }
    }
    // the view goes with the song: on when it nears the right edge, back
    // when the song goes back (a loop comes round) to bars left of it. Not
    // while the tab is hidden (no width), which used to drag the view to
    // wherever the song was.
    const back = this.store.playhead < this.lastHead - 0.05;
    this.lastHead = this.store.playhead;
    if (playing && w > 0 && this.pxPerSec && (px > w * 0.92 || (back && px < 0))) {
      this.left = Math.max(0, this.store.playhead - (w * 0.1) / this.pxPerSec);
      this.draw();
    }
  }

  onShow(): void {
    if (!this.pxPerSec) this.fit();
    else this.draw();
  }

  dispose(): void {
    this.unsubs.forEach((u) => u());
  }
}
