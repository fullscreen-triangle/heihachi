/**
 * Shape: the selected thing as a solid, and its chain as cuts on it.
 *
 * Whatever is selected (a track, a bus, the master, a slot's bars, a sample
 * that is not in the song yet) is drawn in three dimensions on one level
 * scale: time runs left to right, frequency runs back (low) to front (high),
 * level is height. The surface is each band's peak in each slice of time;
 * the back wall holds the envelope (peak and RMS over time), the side wall
 * the spectrum (each band's highest level). The kernel measures all of it
 * (daw/shape.rs).
 *
 * The inserts of the strip are handles on the solid: a clipper or limiter is
 * a level plane the envelope cannot pass, a compressor's threshold a plane
 * it is pushed back to, an EQ's high-pass and low-pass are walls across
 * frequency and its bands are knobs on the spectrum, and a sample's start
 * and end are walls across time. Dragging one changes the chain wanted; the
 * kernel answers with the edit lines that make it so and with the shape
 * measured through it, which is what is drawn. Nothing changes in the
 * session until the lines are run as an edit script, or kept as a plan under
 * a slot of the profile and filled there.
 */

import { el, clear } from '../dom';
import type { Insert, ShapeData, ShapeReport } from '../api';
import type { Store } from '../store';
import { entLabel } from '../ribbons';
import { button, type Tab } from '../workbench';
import { EFFECTS } from './mixer';
import { namesIn } from './profile';

export interface ShapeHost {
  /** A library sample, named by its file, as the lines that would make it a track. */
  libraryMake(ent: string, bars: [number, number] | null, taken: string[]): Promise<{ name: string; lines: string[]; label: string; seconds: number } | null>;
  openProfile(): void;
}

type Wanted = Insert & { was?: number };

/** What is drawn: the thing, and how the kernel is asked for it. */
interface Target {
  ent: string;
  /** track:<id>, bus:<id> or master. */
  kernel: string;
  label: string;
  /** Lines that make it, for a sample not in the song. */
  make?: string[];
  made?: { name: string; seconds: number };
  span?: [number, number];
  /** Why it is drawn over these bars. */
  over?: string;
}

interface Handle {
  key: string;
  x: number;
  y: number;
  label: string;
  colour: string;
  /** Which screen axes the drag reads: level, frequency, time. */
  axes: ('level' | 'freq' | 'time')[];
  get(): number[];
  set(v: number[]): void;
}

const SX = 1.75;
const SY = 0.85;
const SZ = 1.05;
const SPAN_DB = 72;
/** Magma, dark to bright: level reads as heat. */
const HEAT: [number, number, number][] = [
  [14, 14, 30],
  [59, 15, 112],
  [140, 41, 129],
  [222, 73, 104],
  [254, 159, 109],
  [252, 253, 191],
];
const PLANE: Record<string, string> = { clip: '#ff6b6b', limiter: '#ff9f43', compressor: '#e2b53e', eq: '#4fc1ff', trim: '#6fcf97' };

const round1 = (x: number) => Math.round(x * 10) / 10;
const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x));
const hzWord = (f: number) => (f >= 1000 ? `${+(f / 1000).toFixed(f >= 10000 ? 0 : 1)}k` : `${Math.round(f)}`);
const dbWord = (d: number) => `${d > 0 ? '+' : ''}${d.toFixed(1)}`;

function heat(t: number, shade: number, cold: number): string {
  const x = clamp(t, 0, 1) * (HEAT.length - 1);
  const i = Math.min(HEAT.length - 2, Math.floor(x));
  const f = x - i;
  let [r, g, b] = [0, 1, 2].map((k) => HEAT[i][k] + (HEAT[i + 1][k] - HEAT[i][k]) * f);
  // what a cut took away turns cold
  r += (79 - r) * cold;
  g += (193 - g) * cold;
  b += (255 - b) * cold;
  return `rgb(${Math.round(r * shade)},${Math.round(g * shade)},${Math.round(b * shade)})`;
}

/** An RBJ biquad's gain in dB at `f`, for the EQ curve drawn on the spectrum. */
function eqGain(ins: Insert, f: number, fs: number): number {
  const num = (k: string, d: number) => (typeof ins[k] === 'number' ? (ins[k] as number) : d);
  const resp = (b0: number, b1: number, b2: number, a0: number, a1: number, a2: number) => {
    const w = (2 * Math.PI * f) / fs;
    const [c1, s1, c2, s2] = [Math.cos(w), Math.sin(w), Math.cos(2 * w), Math.sin(2 * w)];
    const nr = b0 + b1 * c1 + b2 * c2;
    const ni = -(b1 * s1 + b2 * s2);
    const dr = a0 + a1 * c1 + a2 * c2;
    const di = -(a1 * s1 + a2 * s2);
    return 10 * Math.log10((nr * nr + ni * ni) / (dr * dr + di * di));
  };
  const at = (hz: number) => {
    const w0 = 2 * Math.PI * clamp(hz / fs, 1e-5, 0.49);
    return [Math.cos(w0), Math.sin(w0)];
  };
  let db = 0;
  const q = Math.SQRT1_2;
  const hp = num('hp_hz', 0);
  if (hp > 0) {
    const [c, s] = at(hp);
    const a = s / (2 * q);
    db += resp((1 + c) / 2, -(1 + c), (1 + c) / 2, 1 + a, -2 * c, 1 - a);
  }
  const lp = num('lp_hz', 0);
  if (lp > 0) {
    const [c, s] = at(lp);
    const a = s / (2 * q);
    db += resp((1 - c) / 2, 1 - c, (1 - c) / 2, 1 + a, -2 * c, 1 - a);
  }
  const shelf = (hz: number, gain: number, high: boolean) => {
    const [c, s] = at(hz);
    const A = Math.pow(10, gain / 40);
    const sa = 2 * Math.sqrt(A) * ((s / 2) * Math.SQRT2);
    const k = high ? -1 : 1;
    return resp(
      A * (A + 1 - k * (A - 1) * c + sa),
      k * 2 * A * (A - 1 - k * (A + 1) * c),
      A * (A + 1 - k * (A - 1) * c - sa),
      A + 1 + k * (A - 1) * c + sa,
      -k * 2 * (A - 1 + k * (A + 1) * c),
      A + 1 + k * (A - 1) * c - sa,
    );
  };
  if (Math.abs(num('low_db', 0)) > 1e-6) db += shelf(num('low_hz', 100), num('low_db', 0), false);
  if (Math.abs(num('high_db', 0)) > 1e-6) db += shelf(num('high_hz', 8000), num('high_db', 0), true);
  const mid = num('mid_db', 0);
  if (Math.abs(mid) > 1e-6) {
    const [c, s] = at(num('mid_hz', 1000));
    const A = Math.pow(10, mid / 40);
    const al = s / (2 * Math.max(0.05, num('mid_q', 0.7)));
    db += resp(1 + al * A, -2 * c, 1 - al * A, 1 + al / A, -2 * c, 1 - al / A);
  }
  return db;
}

export class ShapeTab implements Tab {
  readonly id = 'shape';
  readonly title = 'Shape';
  readonly icon = 'shape';
  readonly el = el('div', { class: 'shape' });
  private head = el('div', { class: 'sh-head' });
  private canvas = el('canvas', { class: 'sh-canvas' }) as HTMLCanvasElement;
  private tip = el('div', { class: 'sh-tip' });
  private stats = el('div', { class: 'sh-stats' });
  private side = el('div', { class: 'sh-side' });
  /** Under the chain: the lines, and what to do with them. */
  private out = el('div', { class: 'sh-out' });
  private target: Target | null = null;
  private report: ShapeReport | null = null;
  private note = '';
  private chain: Wanted[] = [];
  private gain = 0;
  /** A made sample's start and end in its file, in seconds, and its fade out. */
  private trim: { a: number; b: number; fade: number; dur: number } | null = null;
  private yaw = 0.62;
  private pitch = 0.5;
  private showBefore = false;
  private handles: Handle[] = [];
  private drag: { h: Handle; x: number; y: number; start: number[]; ax: Record<string, [number, number]> } | { orbit: true; x: number; y: number; yaw: number; pitch: number } | null = null;
  private hot: string | null = null;
  private asking = false;
  private again = false;
  /** The strip's own chain has not been read yet for this target. */
  private unread = false;
  private seq = 0;
  private visible = false;
  private raf = 0;
  private ctx: AudioContext | null = null;
  private playing: { side: 'before' | 'after'; src: AudioBufferSourceNode; at: number; dur: number } | null = null;
  /** The slot last chosen for a plan (`=<name>`, or '' for a new one); null until one is. */
  private planChoice: string | null = null;
  private planName = el('input', { class: 'input sh-planname', placeholder: 'name the plan', title: 'A few words that name this cut' }) as HTMLInputElement;
  private planSlot = el('select', { class: 'input sh-planslot', title: 'The slot of the profile these lines are planned for' }) as HTMLSelectElement;
  private newSlot = el('input', { class: 'input sh-newslot', placeholder: 'new slot: its name' }) as HTMLInputElement;
  // projection of the frame last drawn
  private ox = 0;
  private oy = 0;
  private scale = 1;
  /** The height of the level axis in the box, set by the room there is. */
  private sy = SY;
  private top = 0;

  constructor(private store: Store, private host: ShapeHost) {
    this.el.tabIndex = 0;
    const view = el('div', { class: 'sh-view' }, [this.canvas, this.tip]);
    this.el.append(this.head, el('div', { class: 'sh-body' }, [el('div', { class: 'sh-main' }, [view, this.stats]), this.side]));
    store.on('selection', () => {
      if (this.visible) void this.follow();
    });
    store.on('profile', () => this.drawLines());
    store.on('session', () => this.sessionChanged());
    store.on('pointer', () => {
      // other bars pointed at for the same thing: draw those
      const t = this.target;
      if (!this.visible || !t || t.make || this.store.selection?.ent !== t.ent) return;
      void this.resolve().then((now) => {
        if (typeof now !== 'string' && this.target === t && String(now.span) !== String(t.span)) void this.load(now, true);
      });
    });
    new ResizeObserver(() => this.invalidate()).observe(view);
    this.canvas.addEventListener('pointerdown', (e) => this.down(e));
    this.canvas.addEventListener('pointermove', (e) => this.move(e));
    this.canvas.addEventListener('pointerup', (e) => this.up(e));
    this.canvas.addEventListener('pointerleave', () => {
      this.tip.style.display = 'none';
    });
    this.canvas.addEventListener('dblclick', () => {
      this.yaw = 0.62;
      this.pitch = 0.5;
      this.invalidate();
    });
    this.el.addEventListener('keydown', (e) => {
      if ((e.target as HTMLElement).closest('input, select, textarea')) return;
      const k = e.key.toLowerCase();
      if (k === 'b' && !e.ctrlKey && !e.metaKey) {
        this.showBefore = !this.showBefore;
        this.drawHead();
        this.invalidate();
      } else if (e.key === ' ') {
        if (this.playing) this.stop();
        else void this.play(this.report?.after && !this.showBefore ? 'after' : 'before');
      } else if (e.key === 'Escape' && this.playing) this.stop();
      else return;
      e.preventDefault();
      e.stopPropagation();
    });
    for (const i of [this.planName, this.newSlot])
      i.addEventListener('keydown', (e) => {
        e.stopPropagation();
        if (e.key === 'Enter') void this.plan();
      });
    this.planSlot.addEventListener('change', () => {
      this.planChoice = this.planSlot.value;
      this.drawLines();
    });
    this.drawHead();
    this.drawSide();
  }

  /** The session changed under the picture: a new chain is read afresh; anything else is measured again with the cuts kept. */
  private sessionChanged(): void {
    const t = this.target;
    const r = this.report;
    const s = this.store.session;
    if (!this.visible || !t || t.make || !s) return;
    const strip = t.kernel === 'master' ? s.master : t.kernel.startsWith('bus:') ? s.buses.find((b) => `bus:${b.id}` === t.kernel) : s.tracks.find((x) => `track:${x.id}` === t.kernel);
    if (!strip) {
      this.target = null;
      this.report = null;
      void this.follow();
      return;
    }
    if (!r || JSON.stringify(strip.inserts) !== JSON.stringify(r.before.chain) || strip.gain_db !== r.before.gain_db) void this.load(t, true);
    else void this.ask();
  }

  onShow(): void {
    this.visible = true;
    void this.follow();
    this.invalidate();
  }

  onHide(): void {
    this.visible = false;
    this.stop();
  }

  // ── what is drawn ───────────────────────────────────────────────────

  /** The selection as something with a shape, or why it has none. */
  private async resolve(): Promise<Target | string> {
    const sel = this.store.selection?.ent;
    const s = this.store.session;
    if (!s) return 'Open a project first.';
    if (!sel) return 'Select a track, a bus, the master, a slot with bars, or a sample in Samples: its shape is drawn here.';
    const ptr = this.store.pointer;
    const pointed = (id?: string): Pick<Target, 'span' | 'over'> =>
      ptr?.start !== undefined && ptr.end !== undefined && ptr.end > ptr.start && (!id || ptr.tracks?.includes(id)) ? { span: [ptr.start, ptr.end], over: ptr.label } : {};
    if (sel === 'master') return { ent: sel, kernel: 'master', label: 'master', ...pointed() };
    if (sel.startsWith('track:')) {
      const t = s.tracks.find((x) => `track:${x.id}` === sel);
      if (!t) return `${sel.slice(6)} is not a track of this session yet (a plan names it). Fill the plan, or select its sample in Samples.`;
      return { ent: sel, kernel: sel, label: t.name, ...pointed(t.id) };
    }
    if (sel.startsWith('bus:')) {
      const b = s.buses.find((x) => `bus:${x.id}` === sel);
      return b ? { ent: sel, kernel: sel, label: `bus ${b.name}`, ...pointed() } : `${sel} is not a bus of this session.`;
    }
    if (sel.startsWith('slot:')) {
      const slot = this.store.profile?.slots.find((x) => `slot:${x.name}` === sel);
      if (!slot?.where) return `The slot ${sel.slice(5)} has no bars: add \`where bars A-B\` under it, and the master is drawn over them.`;
      return { ent: sel, kernel: 'master', label: 'master', span: [slot.where.from, slot.where.to], over: `slot ${slot.name}` };
    }
    if (sel.startsWith('section:')) {
      const sec = s.sections?.find((x) => `section:${x.id}` === sel);
      const bs = this.store.barSeconds;
      return sec ? { ent: sel, kernel: 'master', label: 'master', span: [sec.start_bar * bs, sec.end_bar * bs], over: sec.name } : 'That section is gone.';
    }
    if (sel.startsWith('file:')) {
      const t = s.tracks.find((x) => x.file.replace(/\\/g, '/').toLowerCase().endsWith(`/${sel.slice(5).toLowerCase()}`));
      return t ? { ent: sel, kernel: `track:${t.id}`, label: t.name } : `${sel.slice(5)} plays on no track. Select a track, a bus, the master or a sample.`;
    }
    if (sel.startsWith('path:')) {
      const t = s.tracks.find((x) => x.file.replace(/\\/g, '/').toLowerCase() === sel.slice(5));
      if (t) return { ent: sel, kernel: `track:${t.id}`, label: t.name };
      const made = await this.host.libraryMake(sel, null, namesIn(this.store.profile?.source ?? ''));
      if (!made) return `${entLabel(this.store, sel)} is not in the sample library, so it cannot be made a track here.`;
      return { ent: sel, kernel: `track:${made.name}`, label: made.label, make: made.lines, made: { name: made.name, seconds: made.seconds } };
    }
    return `${entLabel(this.store, sel)} has no shape of its own. Select a track, a bus, the master, a slot with bars or a sample.`;
  }

  private async follow(): Promise<void> {
    const sel = this.store.selection?.ent;
    if (this.target && sel === this.target.ent) {
      if (!this.report && !this.asking) void this.load(this.target, true);
      return;
    }
    const t = await this.resolve();
    if (this.store.selection?.ent !== sel) return;
    if (typeof t === 'string') {
      // keep what is drawn when the new selection has no shape; say so when nothing is
      if (!this.target) {
        this.note = t;
        this.drawHead();
        this.drawSide();
        this.invalidate();
      }
      return;
    }
    await this.load(t, true);
  }

  /** The make lines as cut: the sample's range and fade rewritten. */
  private remake(lines: string[]): string[] | null {
    const t = this.trim;
    if (!t || (t.a <= 1e-4 && t.b >= t.dur - 1e-4 && t.fade <= 2)) return null;
    const out = lines.map((l) => {
      const m = l.match(/^(sample \S+ = file "[^"]+") \S+ to \S+(.*)$/);
      if (!m) return l;
      const rest = m[2].replace(/\s+fade \S+/, '');
      return `${m[1]} ${+t.a.toFixed(4)}s to ${+t.b.toFixed(4)}s${rest} fade ${Math.round(t.fade)}ms`;
    });
    return out;
  }

  private async load(t: Target, fresh: boolean): Promise<void> {
    if (fresh) {
      this.stop();
      this.target = t;
      this.report = null;
      this.note = '';
      this.chain = [];
      this.trim = null;
      this.showBefore = false;
      this.planName.value = '';
      this.drawHead();
      this.drawSide();
      this.drawStats();
      this.invalidate();
      // the next answer is read as the strip's own chain, whichever asking brings it
      this.unread = true;
    }
    await this.ask();
  }

  /** Ask the kernel for the shape under the chain wanted; the latest asking wins. */
  private async ask(): Promise<void> {
    const t = this.target;
    if (!t) return;
    if (this.asking) {
      this.again = true;
      return;
    }
    this.asking = true;
    const first = this.unread;
    this.unread = false;
    const seq = ++this.seq;
    this.drawHead();
    try {
      const remake = t.make ? this.remake(t.make) : null;
      const r = await this.store.api.shape({
        target: t.kernel,
        make: t.make,
        remake: remake ?? undefined,
        chain: first ? undefined : this.chain,
        gain_db: first ? undefined : this.gain,
        from: t.span?.[0],
        to: t.span?.[1],
      });
      if (seq !== this.seq || this.target !== t) return;
      if (first && this.unread) return;
      this.report = r;
      this.note = '';
      if (first) {
        this.chain = r.before.chain.map((ins, i) => ({ ...ins, was: i }));
        this.gain = r.before.gain_db;
        // a one-shot's own line can be cut shorter; a loop fitted to bars keeps its length
        const sample = t.make?.find((l) => /^sample \S+ = file "/.test(l));
        if (t.made && sample && !/\sfit\s/.test(sample)) this.trim = { a: 0, b: t.made.seconds, fade: 2, dur: t.made.seconds };
      }
    } catch (e) {
      if (seq !== this.seq) return;
      this.note = (e as Error).message;
      if (first) this.report = null;
    } finally {
      this.asking = false;
      if (this.again) {
        this.again = false;
        void this.ask();
      }
      this.drawHead();
      if (first || !this.report) this.drawSide();
      else this.drawLines();
      this.drawStats();
      this.invalidate();
    }
  }

  // ── the chain ───────────────────────────────────────────────────────

  private setParam(i: number, key: string, v: number | boolean): void {
    const ins = this.chain[i];
    if (!ins) return;
    ins[key] = v;
    void this.ask();
    this.invalidate();
  }

  private add(type: string): void {
    const peak = this.report ? (this.report.after ?? this.report.before).shape.peak_db : -6;
    const ins: Wanted = { type };
    // a new cut starts just inside the shape, so it already cuts something
    if (type === 'clip') Object.assign(ins, { ceiling_db: Math.min(0, round1(peak - 3)), knee_db: 2 });
    if (type === 'limiter') Object.assign(ins, { ceiling_db: Math.min(0, round1(peak - 1)) });
    if (type === 'compressor') Object.assign(ins, { threshold_db: clamp(round1(peak - 12), -60, 0), ratio: 4, attack_ms: 10, release_ms: 120 });
    this.chain.push(ins);
    void this.ask();
    this.drawSide();
    this.invalidate();
  }

  private remove(i: number): void {
    this.chain.splice(i, 1);
    void this.ask();
    this.drawSide();
    this.invalidate();
  }

  private reset(): void {
    const r = this.report;
    if (!r) return;
    this.chain = r.before.chain.map((ins, i) => ({ ...ins, was: i }));
    this.gain = r.before.gain_db;
    if (this.trim) this.trim = { a: 0, b: this.trim.dur, fade: 2, dur: this.trim.dur };
    void this.ask();
    this.drawSide();
    this.invalidate();
  }

  // ── what the lines become ───────────────────────────────────────────

  /** Run the lines as one edit script: the session has the chain after. */
  private async run(): Promise<void> {
    const r = this.report;
    const t = this.target;
    if (!r || !t || !r.after || t.make) return;
    try {
      const out = await this.store.api.runEdit(r.chain_lines.join('\n'), `shape ${t.label}`);
      this.store.say(`${out.file}: ${r.chain_lines.join(' · ')}`);
      // the session's new chain is read when it arrives (sessionChanged)
      await this.store.loadAll();
    } catch (e) {
      this.store.say(`shape: ${(e as Error).message}`, 'error');
    }
  }

  /** Keep the lines as a plan under a slot of the profile: a task, not yet run. */
  private async plan(): Promise<void> {
    const r = this.report;
    const t = this.target;
    if (!r || !t) return;
    const fresh = this.planSlot.value === '';
    const slot = fresh ? this.newSlot.value.trim() : this.planSlot.value.slice(1);
    if (!slot) return void this.newSlot.focus();
    let lines = t.make ? r.lines : r.chain_lines;
    try {
      if (t.make && t.made) {
        // the sample placed over the slot's bars, not where it was drawn
        const bars = this.store.profile?.slots.find((s) => s.name === slot)?.where?.bars ?? null;
        const placed = await this.host.libraryMake(t.ent, bars, namesIn(this.store.profile?.source ?? ''));
        if (!placed) return void this.store.say('shape: the sample is no longer in the library', 'error');
        const made = this.remake(placed.lines) ?? placed.lines;
        lines = [...made, ...r.chain_lines.map((l) => l.replace(`track ${t.made!.name}:`, `track ${placed.name}:`))];
      }
      if (!lines.length) return void this.store.say('shape: nothing is cut yet, so there is nothing to plan', 'warn');
      const name = this.planName.value.trim() || `shape ${t.label}`;
      const a = r.after?.shape;
      const b = r.before.shape;
      const note = a ? `peak ${b.peak_db.toFixed(1)} to ${a.peak_db.toFixed(1)} dBFS, crest ${b.crest_db.toFixed(1)} to ${a.crest_db.toFixed(1)} dB, measured over bars ${+r.bars[0].toFixed(2)}-${+r.bars[1].toFixed(2)}` : undefined;
      const out = await this.store.api.planSlot({ slot, plan: { name, note, lines } });
      this.store.say(`${slot}: planned ${out.plan} (${lines.length} lines in track.profile; Fill it in Profile)`);
      this.planName.value = '';
      this.newSlot.value = '';
      this.planChoice = `=${slot}`;
      await this.store.loadProfile();
    } catch (e) {
      this.store.say(`shape: ${(e as Error).message}`, 'error');
    }
  }

  // ── hearing the two sides ───────────────────────────────────────────

  private async play(side: 'before' | 'after'): Promise<void> {
    const r = this.report;
    if (!r || (side === 'after' && !r.after)) return;
    this.stop();
    try {
      this.ctx ??= new AudioContext();
      const bytes = await (await fetch(this.store.api.shapeAudio(r.heard, side))).arrayBuffer();
      const buf = await this.ctx.decodeAudioData(bytes);
      if (this.report !== r) return;
      const src = this.ctx.createBufferSource();
      src.buffer = buf;
      src.loop = true;
      src.connect(this.ctx.destination);
      src.start();
      this.playing = { side, src, at: this.ctx.currentTime, dur: buf.duration };
      this.drawHead();
      this.invalidate();
    } catch (e) {
      this.store.say(`shape: ${(e as Error).message}`, 'error');
    }
  }

  private stop(): void {
    try {
      this.playing?.src.stop();
    } catch {
      /* already stopped */
    }
    this.playing = null;
    this.drawHead();
    this.invalidate();
  }

  // ── the bars around the picture ─────────────────────────────────────

  private drawHead(): void {
    clear(this.head);
    const t = this.target;
    const r = this.report;
    if (!t) {
      this.head.append(el('span', { class: 'sh-title' }, ['Shape']), el('span', { class: 'muted' }, ['nothing selected']));
      return;
    }
    const where = r ? `bars ${+r.bars[0].toFixed(2)}–${+r.bars[1].toFixed(2)} · ${r.before.shape.seconds < 2 ? `${Math.round(r.before.shape.seconds * 1000)} ms` : `${r.before.shape.seconds.toFixed(2)} s`}` : '';
    this.head.append(
      el('span', { class: 'sh-title' }, [t.label]),
      el('span', { class: 'muted', title: t.over ? `drawn over ${t.over}` : t.make ? 'a sample from the library, as it would be on a track of its own' : 'the first four bars it sounds in; point at bars in Arrange to draw those' }, [
        [t.make ? 'not in the song yet' : t.kernel, t.over, where].filter(Boolean).join(' · '),
      ]),
      el('span', { class: 'grow' }),
      this.asking
        ? el('span', { class: 'muted small' }, ['measuring…'])
        : el('span', { class: 'muted small', title: 'How long the kernel took to render and read both sides' }, [r ? `${r.elapsed_ms} ms` : '']),
    );
    if (!r) return;
    const hear = (side: 'before' | 'after', label: string) => {
      const on = this.playing?.side === side;
      return button(on ? `■ ${label}` : label, () => (on ? this.stop() : void this.play(side)), { cls: `btn small${on ? ' on' : ''}`, icon: on ? undefined : 'play', title: `Play the stretch ${side === 'before' ? 'as it is' : 'through the cuts'}, looped (Space)` });
    };
    this.head.append(hear('before', 'As it is'));
    if (r.after) {
      this.head.append(
        hear('after', 'Cut'),
        button(this.showBefore ? 'Showing: as it is' : 'Showing: cut', () => {
          this.showBefore = !this.showBefore;
          this.drawHead();
          this.invalidate();
        }, { cls: 'btn small toggle', title: 'Which side the surface shows (B). The walls always show both: dashed as it is, solid cut.' }),
      );
    }
  }

  private drawStats(): void {
    clear(this.stats);
    const r = this.report;
    if (!r) {
      if (this.note) this.stats.append(el('span', { class: 'sh-note' }, [this.note]));
      return;
    }
    const b = r.before.shape;
    const a = r.after?.shape;
    const cell = (name: string, unit: string, x: number, y: number | undefined, digits = 1) => {
      const d = y === undefined ? null : y - x;
      return el('span', { class: 'sh-stat' }, [
        el('span', { class: 'muted' }, [name]),
        ` ${x.toFixed(digits)}`,
        y === undefined ? '' : ` → ${y.toFixed(digits)}`,
        el('span', { class: 'muted' }, [` ${unit}`]),
        d !== null && Math.abs(d) >= Math.pow(10, -digits) ? el('span', { class: d < 0 ? 'down' : 'up' }, [` ${d > 0 ? '+' : ''}${d.toFixed(digits)}`]) : null,
      ]);
    };
    this.stats.append(
      cell('peak', 'dBFS', b.peak_db, a?.peak_db),
      cell('rms', 'dBFS', b.rms_db, a?.rms_db),
      cell('crest', 'dB', b.crest_db, a?.crest_db),
      cell('within 20 dB of the peak', 'ms', b.decay_s * 1000, a ? a.decay_s * 1000 : undefined, 0),
    );
    if (this.note) this.stats.append(el('span', { class: 'sh-note' }, [this.note]));
  }

  private drawSide(): void {
    clear(this.side);
    const t = this.target;
    const r = this.report;
    if (!t) {
      this.side.append(el('div', { class: 'sh-empty muted' }, [this.note || 'Select something, then press D or open this tab: its shape is drawn here, and its chain becomes cuts you can drag.']));
      return;
    }
    if (!r) {
      this.side.append(el('div', { class: 'sh-empty muted' }, [this.note || 'measuring…']));
      return;
    }
    this.side.append(el('div', { class: 'sh-label', title: 'The inserts of this strip, in order. Each is a cut on the shape; drag its handle or type its numbers.' }, ['CHAIN']));
    this.chain.forEach((ins, i) => {
      const spec = EFFECTS[ins.type];
      const box = el('div', { class: `sh-ins${ins.was === undefined ? ' new' : ''}`, style: `border-left-color:${PLANE[ins.type] ?? '#888'}` });
      const x = el('button', { class: 'chip-x', title: 'Take this insert out' }, ['×']);
      x.addEventListener('click', () => this.remove(i));
      box.append(el('div', { class: 'sh-ins-head' }, [el('span', {}, [`${i} · ${spec?.label ?? ins.type}`]), ins.was === undefined ? el('span', { class: 'sh-new' }, ['new']) : null, el('span', { class: 'grow' }), x]));
      const grid = el('div', { class: 'sh-params' });
      for (const p of spec?.params ?? []) {
        const cur = ins[p.key] ?? p.def;
        if (typeof p.def === 'boolean') {
          const cb = el('input', { type: 'checkbox' }) as HTMLInputElement;
          cb.checked = Boolean(cur);
          cb.addEventListener('change', () => this.setParam(i, p.key, cb.checked));
          grid.append(el('label', {}, [p.label]), cb);
          continue;
        }
        const n = el('input', { type: 'number', class: 'num', step: String(p.step), 'data-param': `${i}.${p.key}`, title: p.unit ?? '' }) as HTMLInputElement;
        n.value = String(cur);
        n.addEventListener('keydown', (e) => e.stopPropagation());
        n.addEventListener('change', () => {
          const v = Number(n.value);
          if (Number.isFinite(v)) this.setParam(i, p.key, v);
        });
        grid.append(el('label', {}, [p.label]), n);
      }
      box.append(grid);
      this.side.append(box);
    });
    const adds = el('div', { class: 'sh-adds' });
    for (const [type, label, title] of [
      ['clip', 'Clip the top', 'A ceiling plane: the tips above it are bent under it (a soft clipper)'],
      ['compressor', 'Press it down', 'A threshold plane: what is above it is pushed back by the ratio'],
      ['eq', 'Carve frequency', 'Walls at the low and high ends, and three knobs on the spectrum'],
      ['limiter', 'Hold the peak', 'A ceiling no sample passes (look-ahead limiter)'],
    ] as const)
      adds.append(button(label, () => this.add(type), { cls: 'btn small', icon: 'plus', title }));
    const more = el('select', { class: 'input sh-more', title: 'Inserts with no handle on the shape: their numbers are set here' }) as HTMLSelectElement;
    more.append(el('option', { value: '' }, ['+ other…']));
    for (const k of ['saturate', 'width', 'delay', 'reverb']) more.append(el('option', { value: k }, [EFFECTS[k].label]));
    more.addEventListener('change', () => more.value && this.add(more.value));
    adds.append(more);
    this.side.append(adds);
    const g = el('input', { type: 'number', class: 'num', step: '0.1', title: 'The strip\'s fader, dB' }) as HTMLInputElement;
    g.value = String(this.gain);
    g.addEventListener('keydown', (e) => e.stopPropagation());
    g.addEventListener('change', () => {
      this.gain = Number(g.value) || 0;
      void this.ask();
    });
    const rows = el('div', { class: 'sh-params' }, [el('label', {}, ['fader']), g]);
    if (this.trim) {
      const tr = this.trim;
      const f = el('input', { type: 'number', class: 'num', step: '1', min: '0', title: 'Fade at both ends of the cut, ms' }) as HTMLInputElement;
      f.value = String(tr.fade);
      f.addEventListener('keydown', (e) => e.stopPropagation());
      f.addEventListener('change', () => {
        tr.fade = clamp(Number(f.value) || 0, 0, 5000);
        void this.ask();
      });
      rows.append(el('label', { title: 'Drag the two green handles on the floor to cut the start and the end' }, ['fade']), f);
    }
    this.side.append(rows, this.out);
    this.drawLines();
  }

  /** The lines the cuts are, and what can be done with them. */
  private drawLines(): void {
    clear(this.out);
    const t = this.target;
    const r = this.report;
    if (!t || !r) return;
    this.out.append(el('div', { class: 'sh-label', title: 'The edit script these cuts are. The kernel wrote it from the chain; it is what would run.' }, ['LINES']));
    const lines = t.make ? r.lines : r.chain_lines;
    this.out.append(el('pre', { class: 'sh-lines' }, [r.after ? lines.join('\n') : t.make ? `${r.lines.join('\n')}\n-- no cuts yet` : '-- no cuts yet: drag a handle or add one']));
    const has = !!r.after;
    const runBtn = button('Run as an edit', () => void this.run(), { cls: 'btn small primary', icon: 'run', title: t.make ? 'A sample needs bars to go to: plan it for a slot' : 'Run these lines as one edit script. It is recorded in the journal and can be undone.' });
    runBtn.toggleAttribute('disabled', !has || !!t.make);
    this.out.append(el('div', { class: 'sh-actions' }, [runBtn, button('Reset', () => this.reset(), { cls: 'btn small', title: 'Put every cut back as the strip has it' })]));
    // as a task: a plan under a slot
    const p = this.store.profile;
    clear(this.planSlot);
    for (const s of p?.slots ?? []) this.planSlot.append(el('option', { value: `=${s.name}` }, [s.name]));
    this.planSlot.append(el('option', { value: '' }, ['new slot…']));
    const options = [...this.planSlot.options].map((o) => o.value);
    // the slot chosen last if it is still there; else the first slot, and a new one only when there is none
    this.planSlot.value = this.planChoice !== null && options.includes(this.planChoice) ? this.planChoice : options[0];
    this.newSlot.style.display = this.planSlot.value === '' ? '' : 'none';
    const planBtn = button('Plan', () => void this.plan(), { cls: 'btn small', icon: 'profile', title: 'Keep these lines as a plan under the slot, in track.profile. Nothing changes in the song until the plan is filled.' });
    planBtn.toggleAttribute('disabled', !has && !t.make);
    this.out.append(
      el('div', { class: 'sh-label', title: 'Keep the cut as a task: a plan under a slot of the profile, to hear next to its other plans and fill later.' }, ['AS A PLAN']),
      el('div', { class: 'sh-plan' }, [this.planSlot, this.newSlot, this.planName, planBtn]),
    );
  }

  // ── the picture ─────────────────────────────────────────────────────

  private invalidate(): void {
    if (!this.raf)
      this.raf = requestAnimationFrame(() => {
        this.raf = 0;
        this.draw();
        if (this.playing && this.visible) this.invalidate();
      });
  }

  /** A point of the box (time, level, frequency-depth, each 0..1) on the screen. */
  private project(X: number, Y: number, Z: number): [number, number] {
    const x = (X - 0.5) * SX;
    const y = (Y - 0.5) * this.sy;
    const z = (Z - 0.5) * SZ;
    const xr = x * Math.cos(this.yaw) + z * Math.sin(this.yaw);
    const zr = -x * Math.sin(this.yaw) + z * Math.cos(this.yaw);
    const yr = y * Math.cos(this.pitch) + zr * Math.sin(this.pitch);
    return [this.ox + xr * this.scale, this.oy - yr * this.scale];
  }

  private level(db: number): number {
    return clamp((db - (this.top - SPAN_DB)) / SPAN_DB, 0, 1);
  }

  /** Depth of a frequency: low at the back (1), high at the front (0). */
  private depth(f: number, s: ShapeData): number {
    const lo = s.bands[0];
    const hi = s.bands[s.bands.length - 1];
    return 1 - clamp(Math.log(f / lo) / Math.log(hi / lo), 0, 1);
  }

  private freqAt(z: number, s: ShapeData): number {
    const lo = s.bands[0];
    const hi = s.bands[s.bands.length - 1];
    return lo * Math.pow(hi / lo, 1 - clamp(z, 0, 1));
  }

  private draw(): void {
    const c = this.canvas;
    const w = c.clientWidth;
    const h = c.clientHeight;
    if (!w || !h) return;
    const dpr = window.devicePixelRatio || 1;
    if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) {
      c.width = Math.round(w * dpr);
      c.height = Math.round(h * dpr);
    }
    const g = c.getContext('2d')!;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    this.handles = [];
    c.dataset.handles = '[]';
    const r = this.report;
    if (!r) {
      g.fillStyle = '#8a8a8a';
      g.font = '13px system-ui, sans-serif';
      g.textAlign = 'center';
      const words = (this.note || (this.target ? 'measuring…' : 'Select a track, a bus, the master, a slot with bars, or a sample.')).match(/.{1,70}(\s|$)/g) ?? [];
      words.forEach((line, i) => g.fillText(line.trim(), w / 2, h / 2 + (i - words.length / 2) * 18));
      return;
    }
    const before = r.before.shape;
    const after = r.after?.shape ?? null;
    const shown = after && !this.showBefore ? after : before;
    this.top = Math.max(0, Math.ceil((Math.max(before.peak_db, after?.peak_db ?? -99) + 1) / 3) * 3);
    // fit the box. Its width decides the scale; the level axis then takes the
    // height that is left, so a tall tab gives a tall solid and a finer drag
    const pad = { l: 46, r: 46, t: 26, b: 34 };
    const wide = SX * Math.abs(Math.cos(this.yaw)) + SZ * Math.abs(Math.sin(this.yaw));
    const deep = (SX * Math.abs(Math.sin(this.yaw)) + SZ * Math.abs(Math.cos(this.yaw))) * Math.sin(this.pitch);
    const byWidth = (w - pad.l - pad.r) / wide;
    this.sy = clamp(((h - pad.t - pad.b) / byWidth - deep) / Math.cos(this.pitch), SY, 2.4);
    this.scale = 1;
    this.ox = 0;
    this.oy = 0;
    const corners = [0, 1].flatMap((X) => [0, 1].flatMap((Y) => [0, 1].map((Z) => this.project(X, Y, Z))));
    const xs = corners.map((p) => p[0]);
    const ys = corners.map((p) => p[1]);
    this.scale = Math.min((w - pad.l - pad.r) / (Math.max(...xs) - Math.min(...xs)), (h - pad.t - pad.b) / (Math.max(...ys) - Math.min(...ys)));
    this.ox = pad.l + (w - pad.l - pad.r) / 2 - ((Math.max(...xs) + Math.min(...xs)) / 2) * this.scale;
    this.oy = pad.t + (h - pad.t - pad.b) / 2 - ((Math.max(...ys) + Math.min(...ys)) / 2) * this.scale;
    const P = (X: number, Y: number, Z: number) => this.project(X, Y, Z);
    // the side wall is the far one: time's start when seen from the right
    const sideX = this.yaw > 0 ? 0 : 1;
    const nearX = 1 - sideX;
    const path = (pts: [number, number][], close = false) => {
      g.beginPath();
      pts.forEach((p, i) => (i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1])));
      if (close) g.closePath();
    };
    const nb = shown.bands.length;
    const zOf = (b: number) => 1 - b / (nb - 1);
    const xOf = (i: number, s: ShapeData) => (i + 0.5) / s.cols;

    // floor and walls
    g.lineWidth = 1;
    g.fillStyle = 'rgba(255,255,255,0.025)';
    path([P(0, 0, 0), P(1, 0, 0), P(1, 0, 1), P(0, 0, 1)], true);
    g.fill();
    path([P(0, 0, 1), P(1, 0, 1), P(1, 1, 1), P(0, 1, 1)], true);
    g.fill();
    path([P(sideX, 0, 0), P(sideX, 0, 1), P(sideX, 1, 1), P(sideX, 1, 0)], true);
    g.fill();
    g.font = '10px system-ui, sans-serif';
    g.textBaseline = 'middle';
    // level lines every 12 dB on both walls
    for (let db = this.top; db >= this.top - SPAN_DB; db -= 12) {
      const y = this.level(db);
      g.strokeStyle = db === 0 ? 'rgba(255,255,255,0.28)' : 'rgba(255,255,255,0.09)';
      path([P(sideX, y, 0), P(sideX, y, 1), P(nearX, y, 1)]);
      g.stroke();
      const [lx, ly] = P(nearX, y, 1);
      g.fillStyle = '#8a8a8a';
      g.textAlign = sideX === 0 ? 'left' : 'right';
      g.fillText(`${db}`, lx + (sideX === 0 ? 5 : -5), ly);
    }
    // frequency lines on the floor and the side wall
    g.textAlign = sideX === 0 ? 'left' : 'right';
    for (const f of [50, 100, 200, 500, 1000, 2000, 5000, 10000]) {
      if (f < shown.bands[0] || f > shown.bands[nb - 1]) continue;
      const z = this.depth(f, shown);
      g.strokeStyle = 'rgba(255,255,255,0.07)';
      path([P(sideX, 1, z), P(sideX, 0, z), P(nearX, 0, z)]);
      g.stroke();
      const [lx, ly] = P(nearX, 0, z);
      g.fillStyle = '#8a8a8a';
      g.fillText(hzWord(f), lx + (sideX === 0 ? 5 : -5), ly + 2);
    }
    // time lines: beats, or milliseconds for something shorter than two beats
    const beat = 60 / r.tempo;
    const step = shown.seconds > 2 * beat ? beat * Math.max(1, Math.round(shown.seconds / beat / 16)) : [0.005, 0.01, 0.02, 0.05, 0.1, 0.2].find((s) => shown.seconds / s <= 10) ?? 0.2;
    g.textAlign = 'center';
    for (let t = 0; t <= shown.seconds + 1e-9; t += step) {
      const x = t / shown.seconds;
      g.strokeStyle = 'rgba(255,255,255,0.07)';
      path([P(x, 1, 1), P(x, 0, 1), P(x, 0, 0)]);
      g.stroke();
      const [lx, ly] = P(x, 0, 0);
      g.fillStyle = '#8a8a8a';
      const beats = t / beat;
      g.fillText(shown.seconds > 2 * beat ? (Math.abs(beats % 4) < 1e-6 ? `bar ${+(r.bars[0] + beats / 4).toFixed(2)}` : '') : `${Math.round(t * 1000)} ms`, lx, ly + 12);
    }

    // the walls: the envelope behind, the spectrum at the side; dashed as it is, solid cut
    const envelope = (s: ShapeData, key: 'peak' | 'rms') => s[key].map((v, i) => P(xOf(i, s), this.level(v), 1));
    const spectrum = (s: ShapeData) => s.spectrum.map((v, b) => P(sideX, this.level(v), zOf(b)));
    const wall = (pts: [number, number][], base: [[number, number], [number, number]], stroke: string, fill: string | null, dash: number[]) => {
      if (fill) {
        path([base[0], ...pts, base[1]], true);
        g.fillStyle = fill;
        g.fill();
      }
      g.setLineDash(dash);
      g.strokeStyle = stroke;
      g.lineWidth = dash.length ? 1 : 1.6;
      path(pts);
      g.stroke();
      g.setLineDash([]);
      g.lineWidth = 1;
    };
    const envBase: [[number, number], [number, number]] = [P(xOf(0, before), 0, 1), P(xOf(before.cols - 1, before), 0, 1)];
    const specBase: [[number, number], [number, number]] = [P(sideX, 0, 1), P(sideX, 0, 0)];
    if (after) {
      wall(envelope(before, 'peak'), envBase, 'rgba(255,255,255,0.55)', null, [4, 3]);
      wall(spectrum(before), specBase, 'rgba(255,255,255,0.55)', null, [4, 3]);
    }
    const front = after ?? before;
    wall(envelope(front, 'rms'), envBase, 'rgba(79,193,255,0.5)', 'rgba(79,193,255,0.10)', []);
    wall(envelope(front, 'peak'), envBase, '#ffd27a', 'rgba(255,210,122,0.10)', []);
    wall(spectrum(front), specBase, '#ffd27a', 'rgba(255,210,122,0.10)', []);

    // the surface, far to near
    const grid = shown.grid;
    const cols = shown.cols;
    const other = after && !this.showBefore ? before.grid : null;
    const lv = (i: number, b: number) => this.level(grid[i * nb + b]);
    const order = this.yaw > 0 ? [...Array(cols - 1).keys()] : [...Array(cols - 1).keys()].reverse();
    g.lineWidth = 0.6;
    for (let b = 0; b < nb - 1; b++) {
      for (const i of order) {
        const y00 = lv(i, b);
        const y10 = lv(i + 1, b);
        const y11 = lv(i + 1, b + 1);
        const y01 = lv(i, b + 1);
        const mean = (y00 + y10 + y11 + y01) / 4;
        if (mean <= 0.002) continue;
        // relief: a face that rises towards the viewer's side of time is lit
        const shade = clamp(0.86 + (y10 + y11 - y00 - y01) * (this.yaw > 0 ? -1.4 : 1.4), 0.55, 1);
        let cold = 0;
        if (other) {
          const was = (other[i * nb + b] + other[(i + 1) * nb + b] + other[(i + 1) * nb + b + 1] + other[i * nb + b + 1]) / 4;
          const now = (grid[i * nb + b] + grid[(i + 1) * nb + b] + grid[(i + 1) * nb + b + 1] + grid[i * nb + b + 1]) / 4;
          cold = clamp((was - now - 1) / 12, 0, 0.7);
        }
        const col = heat(mean, shade, cold);
        path([P(xOf(i, shown), y00, zOf(b)), P(xOf(i + 1, shown), y10, zOf(b)), P(xOf(i + 1, shown), y11, zOf(b + 1)), P(xOf(i, shown), y01, zOf(b + 1))], true);
        g.fillStyle = col;
        g.strokeStyle = col;
        g.fill();
        g.stroke();
      }
    }
    g.lineWidth = 1;

    // the cuts
    const handle = (h: Omit<Handle, 'x' | 'y'>, at: [number, number]) => this.handles.push({ ...h, x: at[0], y: at[1] });
    const planeAt = (db: number, colour: string) => {
      const y = this.level(db);
      path([P(0, y, 0), P(1, y, 0), P(1, y, 1), P(0, y, 1)], true);
      g.fillStyle = `${colour}22`;
      g.fill();
      g.strokeStyle = `${colour}cc`;
      g.stroke();
      return y;
    };
    let stack = 0;
    this.chain.forEach((ins, i) => {
      if (ins.bypass) return;
      const num = (k: string) => (typeof ins[k] === 'number' ? (ins[k] as number) : (EFFECTS[ins.type]?.params.find((p) => p.key === k)?.def as number));
      const colour = PLANE[ins.type] ?? '#888';
      if (ins.type === 'clip' || ins.type === 'limiter') {
        const y = planeAt(num('ceiling_db'), colour);
        if (ins.type === 'clip') {
          // where the bend starts, on the back wall
          const k = this.level(num('ceiling_db') - num('knee_db'));
          g.setLineDash([2, 3]);
          g.strokeStyle = `${colour}aa`;
          path([P(0, k, 1), P(1, k, 1)]);
          g.stroke();
          g.setLineDash([]);
        }
        handle(
          {
            key: `${i}.ceiling_db`,
            label: `${ins.type === 'clip' ? 'clip' : 'limit'} ${num('ceiling_db').toFixed(1)}`,
            colour,
            axes: ['level'],
            get: () => [num('ceiling_db')],
            set: ([v]) => (ins.ceiling_db = round1(clamp(v, this.top - SPAN_DB + 6, 0))),
          },
          P(nearX, y, 0.08 * stack++),
        );
      } else if (ins.type === 'compressor') {
        const y = planeAt(num('threshold_db'), colour);
        handle(
          {
            key: `${i}.threshold_db`,
            label: `press ${num('threshold_db').toFixed(1)} · ${num('ratio')}:1`,
            colour,
            axes: ['level'],
            get: () => [num('threshold_db')],
            set: ([v]) => (ins.threshold_db = round1(clamp(v, -60, 0))),
          },
          P(nearX, y, 0.08 * stack++),
        );
      } else if (ins.type === 'eq') {
        const wallAt = (f: number, lowSide: boolean) => {
          const z = this.depth(f, shown);
          // the part behind the wall is what is cut away
          path([P(0, 0, z), P(1, 0, z), P(1, 0, lowSide ? 1 : 0), P(0, 0, lowSide ? 1 : 0)], true);
          g.fillStyle = `${colour}26`;
          g.fill();
          path([P(0, 0, z), P(1, 0, z), P(1, 1, z), P(0, 1, z)], true);
          g.fillStyle = `${colour}14`;
          g.fill();
          g.strokeStyle = `${colour}bb`;
          g.stroke();
        };
        const [hp, lp] = [num('hp_hz'), num('lp_hz')];
        if (hp > 0) wallAt(hp, true);
        if (lp > 0) wallAt(lp, false);
        handle(
          {
            key: `${i}.hp_hz`,
            label: hp > 0 ? `low cut ${hzWord(hp)}` : 'low cut',
            colour,
            axes: ['freq'],
            get: () => [hp > 0 ? this.depth(hp, shown) : 1],
            set: ([z]) => (ins.hp_hz = z >= 0.992 ? 0 : Math.round(clamp(this.freqAt(z, shown), 20, 2000))),
          },
          P(nearX, 0, hp > 0 ? this.depth(hp, shown) : 1),
        );
        handle(
          {
            key: `${i}.lp_hz`,
            label: lp > 0 ? `high cut ${hzWord(lp)}` : 'high cut',
            colour,
            axes: ['freq'],
            get: () => [lp > 0 ? this.depth(lp, shown) : 0],
            set: ([z]) => (ins.lp_hz = z <= 0.008 ? 0 : Math.round(clamp(this.freqAt(z, shown), 200, 20000) / 10) * 10),
          },
          P(nearX, 0, lp > 0 ? this.depth(lp, shown) : 0),
        );
        // the EQ's own curve on the side wall, around the level its middle band sits at
        const ref = clamp(Math.max(...before.spectrum) - 18, this.top - SPAN_DB + 24, this.top - 24);
        g.strokeStyle = `${colour}dd`;
        g.lineWidth = 1.4;
        path(shown.bands.map((f, b) => P(sideX, this.level(ref + eqGain(ins, f, shown.rate)), zOf(b))));
        g.stroke();
        g.lineWidth = 1;
        for (const [name, hzKey, dbKey, lo, hi] of [
          ['low', 'low_hz', 'low_db', 20, 500],
          ['mid', 'mid_hz', 'mid_db', 100, 10000],
          ['high', 'high_hz', 'high_db', 1000, 18000],
        ] as const) {
          const f = num(hzKey);
          const dbv = num(dbKey);
          handle(
            {
              key: `${i}.${dbKey}`,
              label: `${name} ${hzWord(f)} ${dbWord(dbv)}`,
              colour,
              axes: ['level', 'freq'],
              get: () => [dbv, this.depth(f, shown)],
              set: ([v, z]) => {
                ins[dbKey] = round1(clamp(v, -18, 18));
                ins[hzKey] = Math.round(clamp(this.freqAt(z, shown), lo, hi));
              },
            },
            P(sideX, this.level(ref + dbv), this.depth(f, shown)),
          );
        }
      }
    });
    // a made sample: its start and end, walls across time
    const tr = this.trim;
    if (tr) {
      const colour = PLANE.trim;
      for (const [key, v] of [['a', tr.a], ['b', tr.b]] as const) {
        const x = v / tr.dur;
        if ((key === 'a' && tr.a > 1e-4) || (key === 'b' && tr.b < tr.dur - 1e-4)) {
          path([P(x, 0, 0), P(x, 0, 1), P(x, 1, 1), P(x, 1, 0)], true);
          g.fillStyle = `${colour}18`;
          g.fill();
          g.strokeStyle = `${colour}bb`;
          g.stroke();
        }
        handle(
          {
            key: `trim.${key}`,
            label: key === 'a' ? `start ${Math.round(tr.a * 1000)} ms` : `end ${Math.round(tr.b * 1000)} ms`,
            colour,
            axes: ['time'],
            get: () => [v / tr.dur],
            set: ([f]) => {
              const t = clamp(f, 0, 1) * tr.dur;
              if (key === 'a') tr.a = clamp(t, 0, tr.b - 0.005);
              else tr.b = clamp(t, tr.a + 0.005, tr.dur);
            },
          },
          P(x, 0, 0),
        );
      }
    }
    // where the loop is, while it plays
    if (this.playing && this.ctx) {
      const x = (((this.ctx.currentTime - this.playing.at) % this.playing.dur) / this.playing.dur) * Math.min(1, this.playing.dur / shown.seconds);
      g.strokeStyle = '#ffffff';
      path([P(x, 0, 0), P(x, 0, 1), P(x, 1, 1)]);
      g.stroke();
    }
    // the handles, on top
    g.font = '11px system-ui, sans-serif';
    g.textBaseline = 'middle';
    for (const hd of this.handles) {
      const hot = this.hot === hd.key || (this.drag && 'h' in this.drag && this.drag.h.key === hd.key);
      g.beginPath();
      g.arc(hd.x, hd.y, hot ? 7 : 5.5, 0, Math.PI * 2);
      g.fillStyle = hot ? '#ffffff' : hd.colour;
      g.fill();
      g.strokeStyle = '#111';
      g.lineWidth = 1.5;
      g.stroke();
      g.lineWidth = 1;
      const left = hd.x > w / 2;
      g.textAlign = left ? 'right' : 'left';
      const tx = hd.x + (left ? -10 : 10);
      g.strokeStyle = 'rgba(0,0,0,0.75)';
      g.lineWidth = 3;
      g.strokeText(hd.label, tx, hd.y - 9);
      g.lineWidth = 1;
      g.fillStyle = hd.colour;
      g.fillText(hd.label, tx, hd.y - 9);
    }
    // where the handles are, for anything that drives the page without eyes
    c.dataset.handles = JSON.stringify(this.handles.map((hd) => ({ key: hd.key, label: hd.label, x: Math.round(hd.x), y: Math.round(hd.y) })));
  }

  // ── the mouse ───────────────────────────────────────────────────────

  private at(e: PointerEvent): [number, number] {
    const r = this.canvas.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  }

  private near(x: number, y: number): Handle | null {
    let best: Handle | null = null;
    let d = 13 * 13;
    for (const h of this.handles) {
      const q = (h.x - x) ** 2 + (h.y - y) ** 2;
      if (q < d) {
        d = q;
        best = h;
      }
    }
    return best;
  }

  private down(e: PointerEvent): void {
    if (e.button !== 0) return;
    this.el.focus({ preventScroll: true });
    const [x, y] = this.at(e);
    this.canvas.setPointerCapture(e.pointerId);
    const h = this.near(x, y);
    if (h) {
      // what one unit of each axis is on the screen, as drawn now
      const o = this.project(0, 0, 0);
      const d = (p: [number, number]): [number, number] => [p[0] - o[0], p[1] - o[1]];
      this.drag = { h, x, y, start: h.get(), ax: { level: d(this.project(0, 1, 0)), freq: d(this.project(0, 0, 1)), time: d(this.project(1, 0, 0)) } };
    } else this.drag = { orbit: true, x, y, yaw: this.yaw, pitch: this.pitch };
    this.tip.style.display = 'none';
  }

  private move(e: PointerEvent): void {
    const [x, y] = this.at(e);
    const dg = this.drag;
    if (!dg) {
      const h = this.near(x, y);
      if ((h?.key ?? null) !== this.hot) {
        this.hot = h?.key ?? null;
        this.canvas.style.cursor = h ? 'grab' : '';
        this.invalidate();
      }
      this.hover(x, y, !!h);
      return;
    }
    if ('orbit' in dg) {
      this.yaw = clamp(dg.yaw - (x - dg.x) * 0.008, -1.25, 1.25);
      this.pitch = clamp(dg.pitch + (y - dg.y) * 0.006, 0.12, 1.2);
      this.invalidate();
      return;
    }
    const [dx, dy] = [x - dg.x, y - dg.y];
    const axes = dg.h.axes;
    const out = [...dg.start];
    if (axes.length === 1) {
      const a = dg.ax[axes[0]];
      const f = (dx * a[0] + dy * a[1]) / (a[0] * a[0] + a[1] * a[1]);
      out[0] = dg.start[0] + (axes[0] === 'level' ? f * SPAN_DB : f);
    } else {
      // two axes at once: the drag as so much level and so much frequency
      const [a, b] = [dg.ax[axes[0]], dg.ax[axes[1]]];
      const det = a[0] * b[1] - a[1] * b[0];
      if (Math.abs(det) > 1e-6) {
        out[0] = dg.start[0] + ((dx * b[1] - dy * b[0]) / det) * SPAN_DB;
        out[1] = dg.start[1] + (a[0] * dy - a[1] * dx) / det;
      }
    }
    dg.h.set(out);
    this.invalidate();
    void this.ask();
  }

  private up(e: PointerEvent): void {
    if (this.canvas.hasPointerCapture(e.pointerId)) this.canvas.releasePointerCapture(e.pointerId);
    const dg = this.drag;
    this.drag = null;
    if (dg && 'h' in dg) {
      this.drawSide();
      void this.ask();
    }
    this.invalidate();
  }

  /** The cell under the mouse: its time, band and level, on both sides. */
  private hover(x: number, y: number, onHandle: boolean): void {
    const r = this.report;
    if (!r || onHandle) {
      this.tip.style.display = 'none';
      return;
    }
    const s = r.after && !this.showBefore ? r.after.shape : r.before.shape;
    const nb = s.bands.length;
    let best = -1;
    let d = 14 * 14;
    for (let i = 0; i < s.cols; i++) {
      for (let b = 0; b < nb; b++) {
        const v = s.grid[i * nb + b];
        if (v <= this.top - SPAN_DB) continue;
        const [px, py] = this.project((i + 0.5) / s.cols, this.level(v), 1 - b / (nb - 1));
        const q = (px - x) ** 2 + (py - y) ** 2;
        if (q < d) {
          d = q;
          best = i * nb + b;
        }
      }
    }
    if (best < 0) {
      this.tip.style.display = 'none';
      return;
    }
    const [i, b] = [Math.floor(best / nb), best % nb];
    const t = ((i + 0.5) / s.cols) * s.seconds;
    const was = r.after ? r.before.shape.grid[best] : null;
    const now = r.after ? r.after.shape.grid[best] : s.grid[best];
    this.tip.textContent = `${t < 1 ? `${Math.round(t * 1000)} ms` : `${t.toFixed(2)} s`} · ${hzWord(s.bands[b])} Hz · ${now.toFixed(1)} dBFS${was !== null && Math.abs(was - now) >= 0.1 ? ` (was ${was.toFixed(1)})` : ''}`;
    this.tip.style.display = '';
    this.tip.style.left = `${Math.min(x + 14, this.canvas.clientWidth - 220)}px`;
    this.tip.style.top = `${Math.max(4, y - 26)}px`;
  }
}
