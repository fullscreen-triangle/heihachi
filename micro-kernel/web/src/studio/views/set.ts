/**
 * The Set (machtig): whole tracks played on decks, written as a `.mix`
 * program.
 *
 *   ┌ set ▾  New  │ track path… Add │ Render set · Render bars A–B · Play ─┐
 *   │ tracks: name · BPM · key · bars · waveform with its markers          │
 *   │ arrange: one lane per deck in set bars; what it plays, its holds,    │
 *   │          its controls and effects; click a marker or a bar to point  │
 *   │ set.mix (checked as you type; the arrange view follows the check)    │
 *   │ prompt at the pointed marker → mix lines → Accept appends them       │
 *   └──────────────────────────────────────────────────────────────────────┘
 *
 * The kernel checks and renders; nothing here decides what a program means.
 * The arrange view draws the timeline the checker built.
 */

import { el, clear } from '../dom';
import type { Diagnostic } from '../api';
import { monaco } from '../monaco';
import type { Store } from '../store';
import { button, type Tab } from '../workbench';
import { MidiPanel } from './midi';
import { LivePanel } from './live';

interface Marker {
  id: string;
  kind: string;
  group: string;
  start_bar: number;
  end_bar: number;
}

interface Analysis {
  seconds: number;
  tempo: number;
  first_beat: number;
  grid_strength: number;
  key: { name: string; camelot: string; confidence: number };
  markers: Marker[];
  bars: { rms_db: number; low: number }[];
  edited: boolean;
}

interface SetTrack {
  id: string;
  name: string;
  file: string;
  hash: string;
  frames: number;
  sample_rate: number;
  analysis: Analysis | null;
}

interface Segment {
  from: number;
  to: number;
  pos: number;
  rate: number;
  looped: [number, number] | null;
  seamless: boolean;
}

interface ControlEvent {
  control: string;
  from: number;
  to: number;
  /** null is -inf (JSON has no infinities) */
  start: number | null;
  end: number | null;
  order: number;
}

interface DeckPlan {
  id: string;
  track: number;
  track_id: string;
  segments: Segment[];
  controls: ControlEvent[];
  effects: { from: number; to: number; label: string }[];
}

interface Timeline {
  tempo: number;
  sample_rate: number;
  bar_frames: number;
  length: number;
  decks: DeckPlan[];
}

interface Check {
  accepted: boolean;
  diagnostics: Diagnostic[];
  declarations: { kind: string; name: string }[];
}

interface Bounce {
  file: string;
  from_bar: number;
  to_bar: number;
  seconds: number;
  peak_db: number;
  render_seconds: number;
}

interface SetState {
  name: string;
  sample_rate: number;
  tracks: SetTrack[];
  source: string;
  check: Check;
  timeline: Timeline | null;
  bounces: Bounce[];
}

const KIND_COLOUR: Record<string, string> = {
  intro: '#5a6270',
  build: '#b8952e',
  drop: '#c2453c',
  break: '#3d74b5',
  outro: '#5a6270',
};
const DECK_COLOUR = ['#4ec9b0', '#c586c0', '#dcdcaa', '#569cd6', '#ce9178', '#b5cea8'];
const CONTROL_COLOUR: Record<string, string> = { gain: '#e0e0e0', low: '#e06c5a', mid: '#7cc47c', high: '#6aa7e8', filter: '#e5c07b' };

/** A control's value at frame f (dB, or filter position), as the kernel computes it. */
function controlAt(events: ControlEvent[], control: string, f: number): number {
  let best: ControlEvent | null = null;
  for (const e of events) {
    if (e.control !== control || e.from > f) continue;
    if (!best || e.from > best.from || (e.from === best.from && e.order >= best.order)) best = e;
  }
  if (!best) return 0;
  const start = best.start ?? -Infinity;
  const end = best.end ?? -Infinity;
  if (f >= best.to || best.to <= best.from) return end;
  const t = (f - best.from) / (best.to - best.from);
  const a = start === -Infinity ? -60 : start;
  const b = end === -Infinity ? -60 : end;
  return a + (b - a) * t;
}

export class SetTab implements Tab {
  readonly id = 'set';
  readonly title = 'Set';
  readonly icon = 'set';
  readonly el = el('div', { class: 'set-tab' });

  private state: SetState | null = null;
  /** The timeline of the text being edited (it may be unsaved). */
  private live: Timeline | null = null;
  private liveCheck: Check | null = null;
  private sets: string[] = [];
  private pick = el('select', { class: 'set-pick', title: 'Open a set' }) as HTMLSelectElement;
  private pathIn = el('input', { class: 'set-path', placeholder: 'path of a track (wav, mp3, flac…) to add', spellcheck: 'false' }) as HTMLInputElement;
  private fromIn = el('input', { class: 'set-bar', type: 'number', min: '1', value: '1', title: 'first set bar' }) as HTMLInputElement;
  private toIn = el('input', { class: 'set-bar', type: 'number', min: '2', value: '17', title: 'set bar the loop ends at' }) as HTMLInputElement;
  private status = el('div', { class: 'set-status' });
  private library = el('div', { class: 'set-library' });
  private canvas = el('canvas', { class: 'set-arrange' }) as HTMLCanvasElement;
  private anchorEl = el('span', { class: 'set-anchor' });
  private promptIn = el('textarea', { class: 'set-prompt', rows: '2', placeholder: 'what should happen here, e.g. “bring b in over the end of the drop, bass swap at the break”' }) as HTMLTextAreaElement;
  private proposal = el('div', { class: 'set-proposal' });
  private problems = el('div', { class: 'set-problems' });
  private editor: monaco.editor.IStandaloneCodeEditor;
  private model: monaco.editor.ITextModel;
  private saved = '';
  private timer: number | undefined;
  private anchor: string | null = null;
  private peaks = new Map<string, number[]>();
  private ctx: AudioContext | null = null;
  private node: AudioBufferSourceNode | null = null;
  private playing: { bounce: Bounce; t0: number } | null = null;
  private raf = 0;
  private off: (() => void)[] = [];
  private busy = false;
  private livePanel: LivePanel;
  private midiPanel: MidiPanel;
  private liveTimer = 0;

  constructor(private store: Store) {
    this.livePanel = new LivePanel(store, () => this.liveChanged(), (t, bad) => this.say(t, bad));
    this.midiPanel = new MidiPanel(store, (t, bad) => this.say(t, bad));
    this.pick.addEventListener('change', () => void this.open(this.pick.value));
    this.pathIn.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') void this.addTrack();
    });
    const host = el('div', { class: 'set-editor' });
    this.model = monaco.editor.createModel('', 'mix', monaco.Uri.parse('file:///set/set.mix'));
    this.editor = monaco.editor.create(host, {
      model: this.model,
      theme: 'heihachi',
      automaticLayout: true,
      fontSize: 13,
      fontFamily: "'Cascadia Code', 'JetBrains Mono', Consolas, monospace",
      minimap: { enabled: false },
      scrollBeyondLastLine: false,
      tabSize: 2,
    });
    this.model.onDidChangeContent(() => this.schedule());
    this.editor.addCommand(monaco.KeyMod.CtrlCmd | monaco.KeyCode.KeyS, () => void this.save());

    this.canvas.addEventListener('click', (e) => this.clickArrange(e));
    this.canvas.addEventListener('mousemove', (e) => this.hover(e));
    this.promptIn.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
        e.preventDefault();
        void this.ask();
      }
    });

    this.el.append(
      el('div', { class: 'set-bar-row' }, [
        this.pick,
        button('New set', () => void this.create(), { cls: 'btn small', title: 'Start a new set' }),
        el('span', { class: 'sep' }),
        this.pathIn,
        button('Add track', () => void this.addTrack(), { cls: 'btn small', title: 'Read the file into the set: tempo and grid, key, markers (a few seconds)' }),
        el('span', { class: 'grow' }),
        button('Render set', () => void this.render(false), { icon: 'render', cls: 'btn small primary', title: 'Render the whole set and play it' }),
        el('span', { class: 'set-loop' }, ['bars ', this.fromIn, '–', this.toIn]),
        button('Render bars', () => void this.render(true), { icon: 'loop', cls: 'btn small', title: 'Render only these set bars (with the 4 s before them for tails) and play them' }),
        button('Stop', () => this.stop(), { icon: 'stop', cls: 'btn small' }),
      ]),
      this.status,
      this.livePanel.el,
      this.midiPanel.el,
      el('div', { class: 'set-section-title' }, ['Tracks']),
      this.library,
      el('div', { class: 'set-section-title' }, ['Arrangement ', el('span', { class: 'set-hint' }, ['click a marker or the ruler to point at it'])]),
      this.canvas,
      el('div', { class: 'set-split' }, [
        el('div', { class: 'set-left' }, [
          el('div', { class: 'set-section-title' }, [
            'set.mix ',
            button('Save', () => void this.save(), { cls: 'btn small', title: 'Save (Ctrl+S); in a live set, propose the lines added at the end' }),
          ]),
          host,
          this.problems,
        ]),
        el('div', { class: 'set-right' }, [
          el('div', { class: 'set-section-title' }, ['Prompt at ', this.anchorEl]),
          this.promptIn,
          el('div', { class: 'set-row' }, [
            button('Ask', () => void this.ask(), { icon: 'send', cls: 'btn small primary', title: 'The assistant writes mix lines; the checker judges them (Ctrl+Enter)' }),
          ]),
          this.proposal,
        ]),
      ]),
    );
    this.drawAnchor();
    this.off.push(
      store.on('set', () => {
        if (store.setActivity) this.say(store.setActivity);
        else void this.reload(false);
      }),
      store.on('live', () => {
        void this.livePanel.refresh();
        void this.midiPanel.refresh();
      }),
    );
    void this.init();
  }

  // ── loading ─────────────────────────────────────────────────────────

  private async init(): Promise<void> {
    const r = await this.store.api.get<{ sets: string[]; open: string | null }>('/api/app/sets').catch(() => null);
    this.sets = r?.sets ?? [];
    this.drawPick(r?.open ?? null);
    if (r?.open) await this.reload(true);
    else this.say(this.sets.length ? 'open a set, or start a new one' : 'start a set: New set, then add tracks');
  }

  private drawPick(open: string | null): void {
    clear(this.pick);
    this.pick.append(el('option', { value: '' }, [this.sets.length ? '— set —' : 'no sets yet']));
    for (const s of this.sets) {
      const o = el('option', { value: s }, [s]) as HTMLOptionElement;
      if (s === open) o.selected = true;
      this.pick.append(o);
    }
  }

  private async reload(replaceText: boolean): Promise<void> {
    const s = await this.store.api.get<SetState>('/api/app/set').catch(() => null);
    if (!s) return;
    const first = !this.state || this.state.name !== s.name;
    this.state = s;
    if (first || replaceText || this.model.getValue() === this.saved) {
      this.saved = s.source;
      if (this.model.getValue() !== s.source) this.model.setValue(s.source);
    } else {
      this.saved = s.source;
    }
    this.live = this.model.getValue() === s.source ? s.timeline : this.live;
    this.liveCheck = this.model.getValue() === s.source ? s.check : this.liveCheck;
    if (!this.sets.includes(s.name)) {
      this.sets.push(s.name);
      this.sets.sort();
    }
    this.drawPick(s.name);
    this.drawLibrary();
    this.drawProblems();
    this.draw();
    for (const t of s.tracks) if (!this.peaks.has(t.id)) void this.loadPeaks(t.id);
  }

  private async open(name: string): Promise<void> {
    if (!name) return;
    try {
      await this.store.api.post('/api/app/set/open', { name });
      this.stop();
      await this.reload(true);
      this.say(`opened ${name}`);
    } catch (e) {
      this.say((e as Error).message, true);
    }
  }

  private async create(): Promise<void> {
    const name = window.prompt('Name of the new set (letters, digits, - and _):', 'friday');
    if (!name) return;
    try {
      await this.store.api.post('/api/app/sets', { name: name.trim() });
      await this.reload(true);
      this.say(`started set ${name}; add tracks with their paths`);
    } catch (e) {
      this.say((e as Error).message, true);
    }
  }

  private async addTrack(): Promise<void> {
    const path = this.pathIn.value.trim().replace(/^"|"$/g, '');
    if (!path) {
      this.say('write the path of a track to add', true);
      return;
    }
    this.say(`reading ${path.split(/[\\/]/).pop()}: tempo, grid, key, markers…`);
    try {
      await this.store.api.post('/api/app/set/tracks', { path });
      this.pathIn.value = '';
      await this.reload(false);
      const t = this.state?.tracks[this.state.tracks.length - 1];
      const a = t?.analysis;
      this.say(a ? `added ${t!.name}: ${a.tempo.toFixed(2)} BPM, ${a.key.camelot} ${a.key.name}, ${a.markers.length} markers. Put it on a deck: deck x = "${t!.file.split(/[\\/]/).pop()}"` : 'added');
    } catch (e) {
      this.say((e as Error).message, true);
    }
  }

  private async loadPeaks(id: string): Promise<void> {
    const r = await this.store.api.get<{ peaks: number[] }>(`/api/app/set/peaks?track=${encodeURIComponent(id)}&n=1000`).catch(() => null);
    if (!r) return;
    this.peaks.set(id, r.peaks);
    this.drawLibrary();
  }

  // ── the program ─────────────────────────────────────────────────────

  private schedule(): void {
    window.clearTimeout(this.timer);
    this.timer = window.setTimeout(() => void this.check(), 350);
  }

  private async check(): Promise<void> {
    if (!this.state) return;
    const r = await this.store.api.post<{ check: Check; timeline: Timeline | null }>('/api/app/set/check', { source: this.model.getValue() }).catch(() => null);
    if (!r) return;
    this.liveCheck = r.check;
    if (r.timeline) this.live = r.timeline;
    this.drawProblems();
    this.draw();
  }

  async save(): Promise<void> {
    if (!this.state) return;
    if (this.livePanel.active) {
      // the record is the set: what was added at the end is proposed
      const text = this.model.getValue();
      if (!text.startsWith(this.saved.replace(/\s*$/, ''))) {
        this.say('in a live set the lines above are the record: add new lines at the end, then Propose', true);
        return;
      }
      const added = text.slice(this.saved.replace(/\s*$/, '').length).trim();
      if (!added) {
        this.say('nothing added to propose');
        return;
      }
      await this.proposeText(added);
      return;
    }
    try {
      await this.store.api.put('/api/app/set/source', { source: this.model.getValue() });
      await this.reload(false);
      this.say(this.state?.check.accepted ? 'saved; the set checks' : 'saved; the set does not check yet (see the problems)', !this.state?.check.accepted);
    } catch (e) {
      this.say((e as Error).message, true);
    }
  }

  private drawProblems(): void {
    clear(this.problems);
    const c = this.liveCheck;
    const ds = c?.diagnostics ?? [];
    monaco.editor.setModelMarkers(
      this.model,
      'kernel',
      ds.map((d) => ({
        severity: d.severity === 'error' ? monaco.MarkerSeverity.Error : monaco.MarkerSeverity.Warning,
        message: `${d.message}\n→ ${d.remedy}`,
        startLineNumber: Math.max(1, d.line),
        endLineNumber: Math.max(1, d.line),
        startColumn: 1,
        endColumn: 1000,
        source: d.rule,
      })),
    );
    if (!c) return;
    if (!ds.length) {
      this.problems.append(el('div', { class: 'ok' }, [c.declarations.length ? `checks: ${c.declarations.map((d) => d.name).join('; ')}` : 'checks']));
      return;
    }
    for (const d of ds) {
      const row = el('div', { class: `problem ${d.severity}` }, [
        el('span', { class: 'where' }, [`${d.line}`]),
        el('span', {}, [d.message]),
        el('span', { class: 'remedy' }, [`→ ${d.remedy}`]),
      ]);
      row.addEventListener('click', () => {
        this.editor.revealLineInCenter(d.line);
        this.editor.setPosition({ lineNumber: d.line, column: 1 });
        this.editor.focus();
      });
      this.problems.append(row);
    }
  }

  // ── the library ─────────────────────────────────────────────────────

  private drawLibrary(): void {
    clear(this.library);
    const s = this.state;
    if (!s) return;
    if (!s.tracks.length) {
      this.library.append(el('div', { class: 'set-empty' }, ['no tracks yet: write a path above and Add track']));
      return;
    }
    for (const t of s.tracks) {
      const a = t.analysis;
      const file = t.file.split(/[\\/]/).pop() ?? t.name;
      const decks = (this.live ?? s.timeline)?.decks.filter((d) => d.track_id === t.id).map((d) => d.id) ?? [];
      const wave = el('canvas', { class: 'set-wave' }) as HTMLCanvasElement;
      const head = el('div', { class: 'set-track-head' }, [
        el('span', { class: 'set-track-name', title: t.file }, [file]),
        decks.length ? el('span', { class: 'set-deck-tag' }, [`deck ${decks.join(', ')}`]) : el('span', { class: 'set-hint' }, ['not on a deck']),
        a
          ? el('span', { class: 'set-track-facts' }, [
              `${a.tempo.toFixed(2)} BPM · ${a.key.camelot} ${a.key.name}${a.key.confidence < 0.05 ? ' (unsure)' : ''} · ${a.markers.length ? a.markers[a.markers.length - 1].end_bar - 1 : 0} bars · grid ${a.grid_strength.toFixed(2)}${a.edited ? ' · edited' : ''}`,
            ])
          : el('span', {}, ['not analysed']),
        el('span', { class: 'grow' }),
        ...(this.livePanel.session?.role === 'guest'
          ? [el('span', { class: 'set-hint' }, ['from the master'])]
          : [
              button('Markers…', () => void this.editMarkers(t), { cls: 'btn small', title: 'Correct the markers, the tempo or the first downbeat by hand' }),
              button('Remove', () => void this.remove(t), { cls: 'btn small', title: 'Take the track out of the set (the file stays where it is)' }),
            ]),
      ]);
      this.library.append(el('div', { class: 'set-track' }, [head, wave]));
      requestAnimationFrame(() => this.drawWave(wave, t));
    }
  }

  private drawWave(c: HTMLCanvasElement, t: SetTrack): void {
    const w = c.clientWidth || 600;
    const h = 46;
    const dpr = window.devicePixelRatio || 1;
    c.width = w * dpr;
    c.height = h * dpr;
    const g = c.getContext('2d')!;
    g.scale(dpr, dpr);
    g.fillStyle = '#181818';
    g.fillRect(0, 0, w, h);
    const a = t.analysis;
    const secs = a?.seconds ?? t.frames / t.sample_rate;
    const x = (s: number) => (s / secs) * w;
    if (a) {
      const bar = (4 * 60) / a.tempo;
      for (const m of a.markers) {
        const x0 = x(a.first_beat + (m.start_bar - 1) * bar);
        const x1 = x(a.first_beat + (m.end_bar - 1) * bar);
        g.fillStyle = (KIND_COLOUR[m.kind] ?? '#555') + '55';
        g.fillRect(x0, 0, x1 - x0, h);
        g.fillStyle = '#ddd';
        g.font = '10px sans-serif';
        if (x1 - x0 > 24) g.fillText(m.id, x0 + 3, 11);
        g.fillStyle = '#ffffff40';
        g.fillRect(x0, 0, 1, h);
      }
    }
    const p = this.peaks.get(t.id);
    if (p) {
      const n = p.length / 2;
      g.fillStyle = '#9cdcfe';
      for (let i = 0; i < n; i++) {
        const lo = p[i * 2];
        const hi = p[i * 2 + 1];
        const px = (i / n) * w;
        g.fillRect(px, h / 2 - hi * (h / 2 - 2), Math.max(1, w / n), (hi - lo) * (h / 2 - 2));
      }
    }
  }

  private async editMarkers(t: SetTrack): Promise<void> {
    const a = t.analysis;
    if (!a) return;
    const text = window.prompt(
      `Markers of ${t.name}: name and first bar, comma separated (each runs to the next). Tempo and first downbeat may be given as tempo=… first=… (seconds).`,
      `tempo=${a.tempo.toFixed(3)} first=${a.first_beat.toFixed(3)}, ` + a.markers.map((m) => `${m.id} ${m.start_bar}`).join(', '),
    );
    if (text === null) return;
    const body: { tempo?: number; first_beat?: number; markers?: Marker[] } = {};
    const markers: Marker[] = [];
    for (const part of text.split(',').map((p) => p.trim()).filter(Boolean)) {
      for (const kv of part.match(/(tempo|first)=([\d.]+)/g) ?? []) {
        const [k, v] = kv.split('=');
        if (k === 'tempo') body.tempo = Number(v);
        else body.first_beat = Number(v);
      }
      const m = part.replace(/(tempo|first)=[\d.]+/g, '').trim().match(/^([A-Za-z]\w*)\s+(\d+)$/);
      if (m) {
        const kind = m[1].replace(/\d.*$/, '').replace(/[a-z]$/, (c) => c);
        const known = ['intro', 'build', 'drop', 'break', 'outro'].find((k) => m[1].startsWith(k)) ?? kind;
        const group = /\d[a-z]$/.test(m[1]) ? m[1].slice(0, -1) : m[1];
        markers.push({ id: m[1], kind: known, group, start_bar: Number(m[2]), end_bar: 0 });
      }
    }
    if (markers.length) body.markers = markers;
    try {
      await this.store.api.put(`/api/app/set/tracks/${encodeURIComponent(t.id)}`, body);
      await this.reload(false);
      this.say(`${t.name}: markers saved (marked as edited by hand)`);
    } catch (e) {
      this.say((e as Error).message, true);
    }
  }

  private async remove(t: SetTrack): Promise<void> {
    if (!window.confirm(`Take ${t.name} out of the set? The file stays where it is.`)) return;
    try {
      await this.store.api.post(`/api/app/set/tracks/${encodeURIComponent(t.id)}/remove`, {});
      await this.reload(false);
    } catch (e) {
      this.say((e as Error).message, true);
    }
  }

  // ── the arrangement ─────────────────────────────────────────────────

  private geometry(): { w: number; bars: number; x: (frame: number) => number; lane: number; top: number } | null {
    const tl = this.live;
    if (!tl) return null;
    const w = this.canvas.clientWidth || 800;
    const bars = Math.max(8, tl.length / tl.bar_frames);
    return { w, bars, x: (f: number) => 40 + (f / tl.bar_frames / bars) * (w - 50), lane: 58, top: 22 };
  }

  /** Clickable things drawn on the arrangement: marker labels and the ruler. */
  private hits: { x0: number; x1: number; y0: number; y1: number; anchor: string }[] = [];

  draw(): void {
    const c = this.canvas;
    const tl = this.live;
    const geo = this.geometry();
    const decks = tl?.decks ?? [];
    const h = 22 + Math.max(1, decks.length) * 58 + 8;
    const w = c.clientWidth || 800;
    const dpr = window.devicePixelRatio || 1;
    c.style.height = `${h}px`;
    c.width = w * dpr;
    c.height = h * dpr;
    const g = c.getContext('2d')!;
    g.scale(dpr, dpr);
    g.fillStyle = '#1b1b1b';
    g.fillRect(0, 0, w, h);
    this.hits = [];
    if (!tl || !geo || !this.state) {
      g.fillStyle = '#888';
      g.font = '12px sans-serif';
      g.fillText(this.state ? 'the set plays nothing yet: declare a deck and start it (at bar 1 { a: start at a.intro, sync })' : 'no set open', 12, 30);
      return;
    }
    const { x, bars } = geo;
    const sr = tl.sample_rate;
    // ruler
    g.font = '10px sans-serif';
    const every = bars > 256 ? 32 : bars > 96 ? 16 : 8;
    for (let b = 1; b <= bars + 1; b += every) {
      const px = x((b - 1) * tl.bar_frames);
      g.fillStyle = '#ffffff18';
      g.fillRect(px, 18, 1, h - 18);
      g.fillStyle = '#999';
      g.fillText(String(b), px + 2, 12);
    }
    for (let b = 1; b <= bars; b += 1) {
      const x0 = x((b - 1) * tl.bar_frames);
      this.hits.push({ x0, x1: x(b * tl.bar_frames), y0: 0, y1: 18, anchor: `bar ${b}` });
    }
    decks.forEach((d, i) => {
      const y = 22 + i * 58;
      const colour = DECK_COLOUR[i % DECK_COLOUR.length];
      const t = this.state!.tracks[d.track];
      const a = t?.analysis;
      g.fillStyle = colour;
      g.font = 'bold 12px sans-serif';
      g.fillText(d.id, 6, y + 16);
      for (const s of d.segments) {
        const x0 = x(s.from);
        const x1 = x(s.to);
        g.fillStyle = colour + (s.looped ? '55' : '33');
        g.fillRect(x0, y, Math.max(1, x1 - x0), 34);
        if (s.looped) {
          g.strokeStyle = colour;
          g.setLineDash([3, 3]);
          g.strokeRect(x0 + 0.5, y + 0.5, x1 - x0 - 1, 33);
          g.setLineDash([]);
        }
        if (!a) continue;
        // the track's markers where this segment plays them
        const bar = (4 * 60) / a.tempo;
        for (const m of a.markers) {
          const ts = a.first_beat + (m.start_bar - 1) * bar;
          let f: number | null = null;
          if (s.looped) {
            const [ls, len] = s.looped;
            if (ts >= ls && ts < ls + len) f = s.from + ((((ts - s.pos) % len) + len) % len) / s.rate * sr;
          } else if (ts >= s.pos) {
            f = s.from + ((ts - s.pos) / s.rate) * sr;
          }
          if (f === null || f < s.from || f >= s.to) continue;
          const px = x(f);
          g.fillStyle = KIND_COLOUR[m.kind] ?? '#888';
          g.fillRect(px, y, 2, 34);
          g.fillStyle = '#ddd';
          g.font = '10px sans-serif';
          const label = m.id;
          const lw = g.measureText(label).width;
          g.fillText(label, px + 3, y + 12);
          this.hits.push({ x0: px - 2, x1: px + 4 + lw, y0: y, y1: y + 16, anchor: `${d.id}.${m.id}` });
        }
        if (s.looped) {
          g.fillStyle = '#eee';
          g.fillText(`hold ${(s.looped[1] / bar).toFixed(0)} bars`, x0 + 3, y + 30);
        }
      }
      // effects
      for (const e of d.effects) {
        const x0 = x(e.from);
        const x1 = x(e.to);
        g.fillStyle = '#e5c07b44';
        g.fillRect(x0, y + 22, Math.max(2, x1 - x0), 12);
        g.fillStyle = '#e5c07b';
        g.font = '9px sans-serif';
        g.fillText(e.label, x0 + 2, y + 31);
      }
      // controls: dB lines (+6 top … -60 / -inf bottom), the filter around the middle
      const cy = y + 36;
      const ch = 18;
      for (const name of ['gain', 'low', 'mid', 'high', 'filter']) {
        if (!d.controls.some((e) => e.control === name)) continue;
        g.strokeStyle = CONTROL_COLOUR[name];
        g.lineWidth = 1;
        g.beginPath();
        const n = 400;
        for (let k = 0; k <= n; k++) {
          const f = (k / n) * tl.length;
          const v = controlAt(d.controls, name, f);
          const yy = name === 'filter' ? cy + ch / 2 - v * (ch / 2) : cy + ch - ((Math.max(-60, v) + 60) / 66) * ch;
          if (k === 0) g.moveTo(x(f), yy);
          else g.lineTo(x(f), yy);
        }
        g.stroke();
      }
    });
    // what is pointed at
    if (this.anchor) {
      const hit = this.hits.find((h) => h.anchor === this.anchor);
      if (hit) {
        g.strokeStyle = '#ffcc00';
        g.lineWidth = 2;
        g.strokeRect(hit.x0, hit.y0, hit.x1 - hit.x0, hit.y1 - hit.y0);
        g.lineWidth = 1;
      }
    }
    // the live set's present
    const lb = this.livePanel.session?.clock.state === 'playing' ? this.livePanel.player.barAt(Date.now()) : null;
    if (lb != null && lb >= 1) {
      g.fillStyle = '#e05a3c';
      g.fillRect(x((lb - 1) * tl.bar_frames), 18, 2, h - 18);
    }
    // the playhead
    if (this.playing && this.ctx) {
      const secs = this.ctx.currentTime - this.playing.t0;
      const f = (this.playing.bounce.from_bar - 1) * tl.bar_frames + secs * sr;
      g.fillStyle = '#ffffff';
      g.fillRect(x(f), 18, 1.5, h - 18);
    }
  }

  private clickArrange(e: MouseEvent): void {
    const r = this.canvas.getBoundingClientRect();
    const px = e.clientX - r.left;
    const py = e.clientY - r.top;
    const hit = [...this.hits].reverse().find((h) => px >= h.x0 && px <= h.x1 && py >= h.y0 && py <= h.y1);
    if (!hit) return;
    this.anchor = hit.anchor;
    this.drawAnchor();
    this.draw();
    // a bar on the ruler also sets the loop
    const m = hit.anchor.match(/^bar (\d+)$/);
    if (m) {
      this.fromIn.value = m[1];
      this.toIn.value = String(Number(m[1]) + 16);
    }
  }

  private hover(e: MouseEvent): void {
    const r = this.canvas.getBoundingClientRect();
    const px = e.clientX - r.left;
    const py = e.clientY - r.top;
    const hit = this.hits.find((h) => px >= h.x0 && px <= h.x1 && py >= h.y0 && py <= h.y1);
    this.canvas.style.cursor = hit ? 'pointer' : 'default';
    this.canvas.title = hit ? `point at ${hit.anchor}` : '';
  }

  private drawAnchor(): void {
    clear(this.anchorEl);
    this.anchorEl.append(this.anchor ? el('code', {}, [this.anchor]) : el('span', { class: 'set-hint' }, ['(nothing: click a marker or a bar above)']));
  }

  // ── prompt ──────────────────────────────────────────────────────────

  private async ask(): Promise<void> {
    const request = this.promptIn.value.trim();
    if (!request || !this.state || this.busy) return;
    if (this.model.getValue() !== this.saved) await this.save();
    this.busy = true;
    clear(this.proposal);
    this.proposal.append(el('div', { class: 'set-hint' }, ['asking…']));
    try {
      const r = await this.store.api.post<{ text: string; check: Check; model: string; attempts: number; timeline: Timeline | null }>('/api/app/set/prompt', { request, at: this.anchor });
      clear(this.proposal);
      const errors = r.check.diagnostics.filter((d) => d.severity === 'error');
      const pre = el('pre', { class: 'set-proposal-text' }, [r.text]);
      const verdict = el('div', { class: errors.length ? 'bad' : 'ok' }, [
        errors.length ? `the checker refuses it (${r.model}, ${r.attempts} tries):` : `checks (${r.model}${r.attempts > 1 ? `, ${r.attempts} tries` : ''})`,
      ]);
      const list = el('div', {}, errors.map((d) => el('div', { class: 'problem error' }, [`${d.message} → ${d.remedy}`])));
      const accept = button('Accept', () => void this.accept(r.text), { cls: 'btn small primary', title: 'Append these lines to set.mix and save' });
      if (errors.length) accept.disabled = true;
      this.proposal.append(verdict, pre, list, el('div', { class: 'set-row' }, [accept, button('Discard', () => clear(this.proposal), { cls: 'btn small' })]));
      if (r.timeline && !errors.length) {
        this.live = r.timeline;
        this.draw();
      }
    } catch (e) {
      clear(this.proposal);
      this.proposal.append(el('div', { class: 'bad' }, [(e as Error).message]));
    } finally {
      this.busy = false;
    }
  }

  private async proposeText(text: string): Promise<boolean> {
    this.say('proposing…');
    const r = await this.livePanel.propose(text);
    if (r.accepted) {
      this.say(`accepted as entry #${r.seq}${r.at_bar != null ? `, acting at bar ${r.at_bar.toFixed(2)}` : ''}`);
      await this.reload(true);
      return true;
    }
    const first = r.refusals?.[0];
    this.say(first ? `refused: ${first.message} → ${first.remedy}` : `refused: ${r.error ?? 'no answer'}`, true);
    return false;
  }

  private liveChanged(): void {
    void this.reload(true);
    const playing = this.livePanel.session?.clock.state === 'playing';
    if (playing && !this.liveTimer) this.liveTimer = window.setInterval(() => this.draw(), 100);
    if (!playing && this.liveTimer) {
      window.clearInterval(this.liveTimer);
      this.liveTimer = 0;
      this.draw();
    }
  }

  private async accept(text: string): Promise<void> {
    if (this.livePanel.active) {
      if (await this.proposeText(text.trim())) {
        clear(this.proposal);
        this.promptIn.value = '';
      }
      return;
    }
    const src = this.model.getValue().replace(/\s*$/, '\n') + text.trim() + '\n';
    this.model.setValue(src);
    await this.save();
    clear(this.proposal);
    this.promptIn.value = '';
  }

  // ── render and play ─────────────────────────────────────────────────

  private async render(loop: boolean): Promise<void> {
    if (!this.state || this.busy) return;
    if (this.model.getValue() !== this.saved) await this.save();
    this.busy = true;
    this.stop();
    const body = loop ? { from_bar: Number(this.fromIn.value), to_bar: Number(this.toIn.value) } : {};
    this.say(loop ? `rendering bars ${body.from_bar}–${body.to_bar}…` : 'rendering the set…');
    try {
      const b = await this.store.api.post<Bounce>('/api/app/set/render', body);
      this.say(`rendered ${b.file}: ${b.seconds.toFixed(1)} s in ${b.render_seconds.toFixed(1)} s, peak ${b.peak_db.toFixed(1)} dBFS; playing`);
      await this.play(b);
    } catch (e) {
      this.say((e as Error).message, true);
    } finally {
      this.busy = false;
    }
  }

  private async play(b: Bounce): Promise<void> {
    const res = await fetch(`/api/app/set/bounce?file=${encodeURIComponent(b.file)}`, { headers: { Authorization: `Bearer ${this.store.api.token}` } });
    if (!res.ok) throw new Error(`could not load ${b.file}`);
    this.ctx ??= new AudioContext();
    const buf = await this.ctx.decodeAudioData(await res.arrayBuffer());
    this.stop(false); // the new transport replaces the old one
    const node = this.ctx.createBufferSource();
    node.buffer = buf;
    node.connect(this.ctx.destination);
    const t0 = this.ctx.currentTime + 0.05;
    node.start(t0);
    node.onended = () => {
      if (this.node === node) this.stop();
    };
    this.node = node;
    this.playing = { bounce: b, t0 };
    // MIDI follows the render: its first bar sounds at t0 on this machine's clock
    void this.midiPanel.transport({ bar: b.from_bar, atMs: Date.now() + (t0 - this.ctx.currentTime) * 1000 });
    const tick = () => {
      this.draw();
      if (this.playing) this.raf = requestAnimationFrame(tick);
    };
    this.raf = requestAnimationFrame(tick);
  }

  private stop(midi = true): void {
    if (midi && this.playing) void this.midiPanel.transport(null);
    try {
      this.node?.stop();
    } catch {
      /* not started */
    }
    this.node = null;
    this.playing = null;
    cancelAnimationFrame(this.raf);
    this.draw();
  }

  private say(text: string, bad = false): void {
    this.status.textContent = text;
    this.status.classList.toggle('bad', bad);
  }

  onShow(): void {
    requestAnimationFrame(() => {
      this.drawLibrary();
      this.draw();
    });
  }

  dispose(): void {
    this.stop();
    this.livePanel.dispose();
    this.midiPanel.dispose();
    window.clearInterval(this.liveTimer);
    this.off.forEach((f) => f());
    this.editor.dispose();
    this.model.dispose();
    void this.ctx?.close();
  }
}
