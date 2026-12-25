/**
 * The sketch: library samples looping together, outside the arrangement.
 *
 * A sketch is a file, `sketches/<name>.sketch` (daw/sketch.rs), so what you
 * put together is kept, readable and editable as text. Every part is heard
 * tuned to the song (the Samples tab's tuning), all parts start together
 * and each loops at its own length; a one-shot comes round on every bar
 * (every second bar if it is longer than one, and so on). While the sketch
 * plays, a loop you audition in the list starts in phase with it, so you
 * hear the bass you are choosing against the drums you chose.
 *
 * With the song or its loop playing (loop.ts), the sketch's bar 1 is the
 * song's: its parts come in where the song is, and find their place again
 * when the song jumps. So the parts you keep here are heard in time with
 * the arrangement.
 *
 * An instrument part plays one sample at any note (instrument.ts: the
 * sangoma-dsp sampler, and the stages of a Sangoma construct after it, in
 * an AudioWorklet). Its `notes` line is a pattern of 16ths that loops with
 * the sketch; armed, it plays from the computer keyboard or MIDI, and
 * recording writes what you play into that line.
 *
 * "To arrangement" writes the parts as samples and tracks at the playhead,
 * as one edit script: loops as tuned samples, instruments as `instrument`
 * samples the kernel renders with the same sampler and stages.
 */

import { el, clear } from '../dom';
import type { LibItem } from '../api';
import type { Store } from '../store';
import { button } from '../workbench';
import { freeId, posWord, slugName } from '../editwords';
import { InstrumentVoice, noteName, patternText, PIANO, quantise, type Step } from '../instrument';

export interface InstrumentSpec {
  root: number | null;
  attack_ms: number;
  release_ms: number;
  through: string | null;
  notes: Step[];
  notes_line: number | null;
}

export interface SketchPart {
  name: string;
  sample: string;
  gain_db: number;
  pitch: number;
  tuned: boolean;
  mute: boolean;
  solo: boolean;
  line: number;
  instrument?: InstrumentSpec;
}

interface Checked {
  accepted: boolean;
  sketch: { bars: number | null; parts: SketchPart[] };
  diagnostics: { line: number; message: string; remedy: string }[];
}

interface Plan {
  plan: { mode: string; semitones: number; stretch: number; bars: number | null };
  identity: boolean;
  seconds: number;
}

export interface SketchHost {
  ctx(): AudioContext;
  item(id: string): LibItem | undefined;
  /** The part's audio as heard: tuned (with extra semitones) or as it is. */
  url(id: string, pitch: number, tuned: boolean): string;
  fileOf(it: LibItem): string;
  /** The song position (seconds) heard at a moment of the audio clock, or
   * null while the song does not sound. */
  songAt(clock: number): number | null;
}

const stem = (name: string) => name.replace(/\.[^.]+$/, '');

/** A part's line, as daw/sketch.rs `part_line` writes it. */
export function partLine(p: SketchPart): string {
  const i = p.instrument;
  let s = i ? `${p.name} = instrument "${p.sample}"` : `${p.name} = "${p.sample}"`;
  if (i) {
    if (i.root != null) s += ` root ${noteName(i.root)}`;
    if (i.attack_ms !== 2) s += ` attack ${i.attack_ms}ms`;
    if (i.release_ms !== 150) s += ` release ${i.release_ms}ms`;
    if (i.through) s += ` through "${i.through}"`;
  }
  if (p.gain_db) s += ` gain ${p.gain_db}`;
  // an instrument is played by its notes: no shift, no tuning of its own
  if (p.pitch && !i) s += ` pitch ${p.pitch > 0 ? '+' : ''}${p.pitch}`;
  if (!p.tuned && !i) s += ' as-is';
  if (p.mute) s += ' mute';
  if (p.solo) s += ' solo';
  return s;
}

interface Voice {
  key: string;
  src: AudioBufferSourceNode;
  gain: GainNode;
}

interface Inst {
  key: string;
  voice: InstrumentVoice;
  gain: GainNode;
  /** The pattern it was last given, as text, to send only changes. */
  pattern: string;
}

interface Played {
  note: number;
  vel: number;
  on: number;
  off: number;
}

export class SketchRack {
  readonly el = el('div', { class: 'sk' });
  private head = el('div', { class: 'sk-head' });
  private rows = el('div', { class: 'sk-rows' });
  private note = el('div', { class: 'sk-note small' });
  private files: string[] = [];
  file = '';
  private source = '';
  private parts: SketchPart[] = [];
  private bars: number | null = null;
  private buffers = new Map<string, Promise<{ buf: AudioBuffer; plan: Plan | null }>>();
  private voices = new Map<string, Voice>();
  private t0 = 0;
  playing = false;
  private out: GainNode | null = null;
  private insts = new Map<string, Promise<Inst | null>>();
  /** The instrument the keyboard and MIDI play, if any. */
  armed: string | null = null;
  private octave = 4;
  private vel = 0.8;
  private down = new Map<string, number>();
  private recording = false;
  private played: Played[] = [];
  private midi: MIDIAccess | null = null;

  constructor(
    private store: Store,
    private host: SketchHost,
  ) {
    this.el.append(this.head, this.rows, this.note);
  }

  // ── files ───────────────────────────────────────────────────────────

  async load(): Promise<void> {
    if (!this.store.session) {
      clear(this.head);
      this.head.append(el('span', { class: 'muted small' }, ['Open a project to sketch with samples.']));
      return;
    }
    try {
      this.files = (await this.store.api.get<{ files: string[] }>('/api/app/sketches')).files;
    } catch (e) {
      this.note.textContent = (e as Error).message;
      return;
    }
    if (!this.file || !this.files.includes(this.file)) this.file = this.files[0] ?? '';
    if (this.file) await this.open(this.file);
    else this.draw();
  }

  private async open(file: string): Promise<void> {
    this.stop();
    this.freeInstruments();
    this.armed = null;
    this.file = file;
    try {
      this.source = (await this.store.api.readFile(file)).source;
    } catch {
      this.source = '';
    }
    await this.parse();
  }

  private async parse(): Promise<boolean> {
    const r = await this.store.api.post<Checked>('/api/app/sketch/check', { source: this.source });
    this.parts = r.sketch.parts;
    this.bars = r.sketch.bars;
    this.note.textContent = r.diagnostics.map((d) => `line ${d.line}: ${d.message} (${d.remedy})`).join(' · ');
    this.draw();
    return r.accepted;
  }

  private async create(): Promise<void> {
    const name = window.prompt('Name the sketch:', `sketch-${this.files.length + 1}`);
    if (!name) return;
    const file = `sketches/${slugName(name)}.sketch`;
    if (this.files.includes(file)) return void this.open(file);
    this.source = `-- ${name}: samples played together, tuned to the song\n`;
    await this.store.api.writeFile(file, this.source);
    this.files = [...this.files, file].sort();
    this.file = file;
    await this.parse();
  }

  /** Write the source and read it back; the sketch plays on with the change. */
  private async write(lines: string[]): Promise<void> {
    this.source = lines.join('\n').replace(/\n*$/, '\n');
    await this.store.api.writeFile(this.file, this.source);
    await this.parse();
    if (this.playing) this.sync();
  }

  private lines(): string[] {
    return this.source.replace(/\n$/, '').split('\n');
  }

  private async change(p: SketchPart, patch: Partial<SketchPart>): Promise<void> {
    const lines = this.lines();
    lines[p.line - 1] = partLine({ ...p, ...patch });
    await this.write(lines);
  }

  /** Add a library sample as a part (A in the list). Its name, if it was added. */
  async add(it: LibItem): Promise<string | null> {
    if (!this.store.session) {
      this.store.say('open a project first: a sketch belongs to one', 'warn');
      return null;
    }
    if (!this.file) {
      this.file = 'sketches/sketch-1.sketch';
      this.source = '-- samples played together, tuned to the song\n';
      if (!this.files.includes(this.file)) this.files.push(this.file);
    }
    const base = slugName(it.part && it.part !== 'full' ? it.part : it.family === 'other' ? stem(it.name) : it.family);
    const name = freeId(base, this.parts.map((p) => p.name));
    const lines = this.lines();
    lines.push(partLine({ name, sample: it.id, gain_db: 0, pitch: 0, tuned: true, mute: false, solo: false, line: 0 }));
    await this.write(lines);
    this.store.say(`${this.file}: ${name} = ${stem(it.name)}`);
    return this.parts.some((p) => p.name === name) ? name : null;
  }

  /** Resolves once a part's audio is there (so, while the sketch plays, once it sounds). */
  async ready(name: string): Promise<void> {
    const p = this.parts.find((x) => x.name === name);
    if (p && !p.instrument) await this.audio(p).catch(() => null);
  }

  /** Add a library sample as an instrument (I in the list), at its root. */
  async addInstrument(it: LibItem): Promise<void> {
    if (!this.store.session) return void this.store.say('open a project first: a sketch belongs to one', 'warn');
    if (!this.file) {
      this.file = 'sketches/sketch-1.sketch';
      this.source = '-- samples played together, tuned to the song\n';
      if (!this.files.includes(this.file)) this.files.push(this.file);
    }
    let root: number | null = null;
    let from = '';
    try {
      const r = await this.store.api.get<{ root: number | null; cents: number | null; from: string | null }>(`/api/app/library/root?id=${encodeURIComponent(it.id)}`);
      root = r.root;
      from = r.from === 'audio' ? ` (heard${r.cents ? `, ${r.cents > 0 ? '+' : ''}${r.cents} cents` : ''})` : r.from === 'name' ? ' (from its name)' : '';
    } catch {
      /* said below */
    }
    const base = slugName(it.part && it.part !== 'full' ? it.part : stem(it.name)).slice(0, 16) || 'inst';
    const name = freeId(base, this.parts.map((p) => p.name));
    const lines = this.lines();
    lines.push(partLine({ name, sample: it.id, gain_db: 0, pitch: 0, tuned: false, mute: false, solo: false, line: 0, instrument: { root: root ?? 60, attack_ms: 2, release_ms: 150, through: null, notes: [], notes_line: null } }));
    await this.write(lines);
    // armed at once, its voice made now, so the first key sounds without waiting
    await this.arm(name);
    if (root == null) this.store.say(`${name}: no pitch heard in ${stem(it.name)}; played at root C4 (change \`root\` in ${this.file})`, 'warn');
    else this.store.say(`${this.file}: ${name} = ${stem(it.name)}, root ${noteName(root)}${from}; armed: play A W S E D F T G Y H U J K, Z/X octave`);
  }

  private async remove(p: SketchPart): Promise<void> {
    const lines = this.lines();
    const drop = [p.line, p.instrument?.notes_line ?? 0].filter((n) => n > 0).sort((a, b) => b - a);
    for (const n of drop) lines.splice(n - 1, 1);
    if (this.armed === p.name) this.armed = null;
    await this.write(lines);
  }

  /** Write an instrument's pattern as its `notes` line. */
  private async setNotes(p: SketchPart, text: string): Promise<void> {
    const lines = this.lines();
    const line = text.trim() ? `notes ${p.name}: ${text.trim()}` : null;
    const at = p.instrument?.notes_line;
    if (at) {
      if (line) lines[at - 1] = line;
      else lines.splice(at - 1, 1);
    } else if (line) lines.splice(p.line, 0, line);
    await this.write(lines);
  }

  private async setBars(b: string): Promise<void> {
    const lines = this.lines().filter((l) => !/^\s*bars\s/.test(l));
    if (b) {
      const at = lines.findIndex((l) => l.trim() && !l.trim().startsWith('--'));
      lines.splice(at < 0 ? lines.length : at, 0, `bars ${b}`);
    }
    await this.write(lines);
  }

  // ── drawing ─────────────────────────────────────────────────────────

  draw(): void {
    // a redraw takes away the focused control: the keys go back to the list
    const had = this.el.contains(document.activeElement);
    this.drawRack();
    if (had && !this.el.contains(document.activeElement)) (this.el.closest('[tabindex]') as HTMLElement | null)?.focus();
  }

  private drawRack(): void {
    clear(this.head);
    const pick = el('select', { class: 'input sk-file', title: 'Sketches in this project (sketches/)' }) as HTMLSelectElement;
    for (const f of this.files) pick.append(el('option', { value: f }, [f.replace(/^sketches\//, '').replace(/\.sketch$/, '')]));
    if (!this.files.length) pick.append(el('option', { value: '' }, ['no sketch yet']));
    pick.value = this.file;
    pick.addEventListener('change', () => void this.open(pick.value));
    const play = button(this.playing ? 'Stop' : 'Play', () => (this.playing ? this.stop() : void this.play()), {
      cls: `btn small${this.playing ? ' on' : ''}`,
      icon: this.playing ? 'stop' : 'play',
      title: 'Play every part together, looped (G)',
    });
    const bars = el('select', { class: 'input sk-bars', title: 'How long the sketch is (for To arrangement); each part loops at its own length' }) as HTMLSelectElement;
    bars.append(el('option', { value: '' }, ['longest part']));
    for (const b of [1, 2, 4, 8, 16, 32]) bars.append(el('option', { value: String(b) }, [`${b} bar${b === 1 ? '' : 's'}`]));
    bars.value = this.bars ? String(this.bars) : '';
    bars.addEventListener('change', () => void this.setBars(bars.value));
    this.head.append(
      el('span', { class: 'sk-label' }, ['SKETCH']),
      pick,
      button('', () => void this.create(), { cls: 'icon-btn', icon: 'plus', title: 'A new sketch' }),
      play,
      bars,
      el('span', { class: 'grow' }),
      button('To arrangement', () => void this.toArrangement(), { cls: 'btn small', icon: 'arrange', title: 'Put every part that sounds into the arrangement at the playhead, as an edit script' }),
    );
    clear(this.rows);
    if (!this.parts.length) {
      this.rows.append(el('div', { class: 'muted small sk-empty' }, ['A adds the loop selected above, I a one-shot as an instrument. Parts loop together, tuned to the song; G plays.']));
      return;
    }
    const soloing = this.parts.some((p) => p.solo);
    for (const p of this.parts) {
      const it = this.host.item(p.sample);
      const audible = !p.mute && (!soloing || p.solo);
      if (p.instrument) {
        this.rows.append(this.instrumentRow(p, it, audible));
        continue;
      }
      const row = el('div', { class: `sk-row${audible ? '' : ' quiet'}` });
      const tog = (label: string, on: boolean, title: string, patch: Partial<SketchPart>) => {
        const b = el('button', { class: `sk-tog${on ? ' on' : ''}`, title }, [label]);
        b.addEventListener('click', () => void this.change(p, patch));
        return b;
      };
      const gain = el('input', { type: 'range', min: '-30', max: '6', step: '0.5', value: String(p.gain_db), class: 'sk-gain', title: `${p.gain_db} dB` }) as HTMLInputElement;
      gain.addEventListener('input', () => {
        const v = this.voices.get(p.name);
        if (v) v.gain.gain.value = audible ? 10 ** (Number(gain.value) / 20) : 0;
        gain.title = `${gain.value} dB`;
      });
      gain.addEventListener('change', () => void this.change(p, { gain_db: Number(gain.value) }));
      const pitch = el('input', { type: 'number', min: '-24', max: '24', step: '1', value: String(p.pitch), class: 'input sk-pitch', title: 'Semitones on top of the tuning' }) as HTMLInputElement;
      pitch.addEventListener('change', () => void this.change(p, { pitch: Math.max(-24, Math.min(24, Math.round(Number(pitch.value) || 0))) }));
      pitch.addEventListener('keydown', (e) => e.stopPropagation());
      const x = button('', () => void this.remove(p), { cls: 'icon-btn', icon: 'close', title: 'Take the part out of the sketch' });
      row.append(
        el('span', { class: 'sk-name' }, [p.name]),
        el('span', { class: 'sk-sample muted', title: p.sample }, [it ? stem(it.name) : `${p.sample} (missing)`]),
        tog('M', p.mute, 'Mute', { mute: !p.mute }),
        tog('S', p.solo, 'Solo', { solo: !p.solo }),
        tog('T', p.tuned, 'Tuned to the song (off: as it is)', { tuned: !p.tuned }),
        gain,
        pitch,
        x,
      );
      this.rows.append(row);
    }
  }

  private instrumentRow(p: SketchPart, it: LibItem | undefined, audible: boolean): HTMLElement {
    const i = p.instrument!;
    const armed = this.armed === p.name;
    const row = el('div', { class: `sk-row inst${audible ? '' : ' quiet'}${armed ? ' armed' : ''}` });
    const tog = (label: string, on: boolean, title: string, act: () => void) => {
      const b = el('button', { class: `sk-tog${on ? ' on' : ''}`, title }, [label]);
      b.addEventListener('click', act);
      return b;
    };
    const notes = el('input', { class: 'input sk-notes', value: patternText(i.notes), placeholder: 'notes, one per 16th: F3 . - G#3+C4 (armed: play the keys, ● records)', title: `${it ? stem(it.name) : p.sample} at root ${i.root != null ? noteName(i.root) : '?'}${i.through ? `, through ${i.through}` : ''}` }) as HTMLInputElement;
    notes.addEventListener('keydown', (e) => {
      e.stopPropagation();
      // Enter writes the line and gives the keys back to the list (and the piano)
      if (e.key === 'Enter') {
        e.preventDefault();
        notes.blur();
        (this.el.closest('[tabindex]') as HTMLElement | null)?.focus();
      }
    });
    notes.addEventListener('change', () => void this.setNotes(p, notes.value));
    const gain = el('input', { type: 'range', min: '-30', max: '6', step: '0.5', value: String(p.gain_db), class: 'sk-gain', title: `${p.gain_db} dB` }) as HTMLInputElement;
    gain.addEventListener('input', () => {
      void this.insts.get(p.name)?.then((x) => x && (x.gain.gain.value = audible ? 10 ** (Number(gain.value) / 20) : 0));
      gain.title = `${gain.value} dB`;
    });
    gain.addEventListener('change', () => void this.change(p, { gain_db: Number(gain.value) }));
    row.append(
      el('span', { class: 'sk-name', title: `${p.sample}, root ${i.root != null ? noteName(i.root) : '?'}` }, [p.name, el('span', { class: 'sk-root muted' }, [` ${i.root != null ? noteName(i.root) : ''}`])]),
      notes,
      tog('M', p.mute, 'Mute', () => void this.change(p, { mute: !p.mute })),
      tog('S', p.solo, 'Solo', () => void this.change(p, { solo: !p.solo })),
      tog('♪', armed, 'Play it from the keyboard (A W S E D … Z/X octave) or MIDI; Esc lets go', () => void this.arm(armed ? null : p.name)),
      gain,
      tog('●', armed && this.recording, 'Record what you play into its notes, in time with the sketch (overdubs)', () => void this.record(p)),
      button('', () => void this.remove(p), { cls: 'icon-btn', icon: 'close', title: 'Take the part out of the sketch' }),
    );
    return row;
  }

  // ── instruments ─────────────────────────────────────────────────────

  private bus(): GainNode {
    // the audio clock was replaced (another project, another rate): what was made on the old one is gone
    if (this.out && this.out.context !== this.host.ctx()) {
      this.out = null;
      this.voices.clear();
      this.freeInstruments();
    }
    if (!this.out) {
      this.out = this.host.ctx().createGain();
      this.out.connect(this.host.ctx().destination);
    }
    return this.out;
  }

  private instKey(p: SketchPart): string {
    const i = p.instrument!;
    return `${p.sample}|${i.root}|${i.attack_ms}|${i.release_ms}|${i.through ?? ''}`;
  }

  /** The part's instrument voice, made (or remade) for what its line says. */
  private instrument(p: SketchPart): Promise<Inst | null> {
    const key = this.instKey(p);
    const have = this.insts.get(p.name);
    if (have) {
      return have.then((x) => {
        if (x && x.key === key) return x;
        if (this.insts.get(p.name) === have) {
          x?.voice.free();
          this.insts.delete(p.name);
        }
        return this.instrument(p);
      });
    }
    const i = p.instrument!;
    const ctx = this.host.ctx();
    const made = (async (): Promise<Inst | null> => {
      try {
        const r = await fetch(this.host.url(p.sample, 0, false));
        if (!r.ok) throw new Error((await r.json().catch(() => null))?.error ?? `${r.status}`);
        const buffer = await ctx.decodeAudioData(await r.arrayBuffer());
        const stages = i.through ? await this.store.api.get<{ stages: number; specs: number[] }>(`/api/app/sangoma/stages?file=${encodeURIComponent(i.through)}`) : null;
        const voice = await InstrumentVoice.make(ctx, { buffer, root: i.root ?? 60, attack_ms: i.attack_ms, release_ms: i.release_ms, bpm: this.store.session?.tempo ?? 120, stages });
        const gain = ctx.createGain();
        voice.node.connect(gain);
        gain.connect(this.bus());
        return { key, voice, gain, pattern: '' };
      } catch (e) {
        this.store.say(`${p.name}: ${(e as Error).message}`, 'error');
        this.insts.delete(p.name);
        return null;
      }
    })();
    this.insts.set(p.name, made);
    return made;
  }

  private freeInstruments(): void {
    for (const x of this.insts.values()) void x.then((y) => y?.voice.free());
    this.insts.clear();
  }

  private stepSec(): number {
    return 60 / (this.store.session?.tempo ?? 120) / 4;
  }

  private async arm(name: string | null): Promise<void> {
    if (this.recording) await this.finishRecording();
    this.armed = name;
    this.draw();
    const p = this.parts.find((x) => x.name === name);
    if (!p) return;
    await this.instrument(p);
    if (!this.midi && 'requestMIDIAccess' in navigator) {
      try {
        this.midi = await navigator.requestMIDIAccess();
        const listen = () => {
          for (const input of this.midi!.inputs.values()) input.onmidimessage = (m) => this.midiIn(m);
        };
        listen();
        this.midi.onstatechange = listen;
      } catch {
        /* no MIDI here: the computer keyboard still plays */
      }
    }
  }

  private midiIn(m: MIDIMessageEvent): void {
    const d = m.data;
    if (!d || d.length < 3) return;
    const kind = d[0] & 0xf0;
    if (kind === 0x90 && d[2] > 0) this.noteOn(d[1], d[2] / 127);
    else if (kind === 0x80 || kind === 0x90) this.noteOff(d[1]);
  }

  private noteOn(note: number, vel: number): void {
    const p = this.parts.find((x) => x.name === this.armed);
    if (!p) return;
    void this.instrument(p).then((x) => x?.voice.note(note, vel, true));
    if (this.recording) this.played.push({ note, vel, on: this.host.ctx().currentTime, off: NaN });
  }

  private noteOff(note: number): void {
    const p = this.parts.find((x) => x.name === this.armed);
    if (!p) return;
    void this.instrument(p).then((x) => x?.voice.note(note, 0, false));
    const now = this.host.ctx().currentTime;
    for (const x of this.played) if (x.note === note && Number.isNaN(x.off)) x.off = now;
  }

  /** The computer keyboard as a piano while an instrument is armed. */
  keyDown(e: KeyboardEvent): boolean {
    if (!this.armed || e.ctrlKey || e.metaKey || e.altKey) return false;
    const k = e.key.toLowerCase();
    if (k === 'escape') {
      void this.arm(null);
      return true;
    }
    if (k === 'enter') {
      if (this.playing) this.stop();
      else void this.play();
      return true;
    }
    if (k === 'z' || k === 'x') {
      this.octave = Math.max(0, Math.min(8, this.octave + (k === 'z' ? -1 : 1)));
      this.store.say(`${this.armed}: octave ${this.octave} (A plays C${this.octave})`);
      return true;
    }
    if (k === 'c' || k === 'v') {
      this.vel = Math.max(0.1, Math.min(1, Math.round((this.vel + (k === 'c' ? -0.1 : 0.1)) * 10) / 10));
      this.store.say(`${this.armed}: velocity ${this.vel}`);
      return true;
    }
    const off = PIANO[k];
    if (off === undefined) return false;
    if (!e.repeat && !this.down.has(k)) {
      const note = 12 * (this.octave + 1) + off;
      if (note <= 127) {
        this.down.set(k, note);
        this.noteOn(note, this.vel);
      }
    }
    return true;
  }

  keyUp(e: KeyboardEvent): boolean {
    const k = e.key.toLowerCase();
    const note = this.down.get(k);
    if (note === undefined) return false;
    this.down.delete(k);
    this.noteOff(note);
    return true;
  }

  private async record(p: SketchPart): Promise<void> {
    if (this.recording) return void (await this.finishRecording());
    if (this.armed !== p.name) await this.arm(p.name);
    this.played = [];
    this.recording = true;
    if (!this.playing) await this.play();
    this.draw();
    this.store.say(`${p.name}: recording, in time with the sketch; ● again (or stopping) writes the notes`);
  }

  /** What was played, quantised to 16ths over the pattern's length, overdubbed into the notes line. */
  private async finishRecording(): Promise<void> {
    if (!this.recording) return;
    this.recording = false;
    const p = this.parts.find((x) => x.name === this.armed);
    const now = this.host.ctx().currentTime;
    const played = this.played.map((x) => ({ ...x, off: Number.isNaN(x.off) ? now : x.off }));
    this.played = [];
    if (!p?.instrument || !played.length) return void this.draw();
    const have = p.instrument.notes;
    const length = have.length || 16 * (this.bars ?? 1);
    const steps = quantise(played, this.t0, this.stepSec(), length, have);
    await this.setNotes(p, patternText(steps));
    this.store.say(`${p.name}: ${played.length} note${played.length === 1 ? '' : 's'} written into its notes (${length / 16} bar${length === 16 ? '' : 's'})`);
  }

  // ── playing ─────────────────────────────────────────────────────────

  private key(p: SketchPart): string {
    return `${p.sample}|${p.pitch}|${p.tuned}|${this.host.url(p.sample, p.pitch, p.tuned)}`;
  }

  private audio(p: SketchPart): Promise<{ buf: AudioBuffer; plan: Plan | null }> {
    const k = this.key(p);
    let have = this.buffers.get(k);
    if (!have) {
      const ctx = this.host.ctx();
      have = fetch(this.host.url(p.sample, p.pitch, p.tuned)).then(async (r) => {
        if (!r.ok) throw new Error((await r.json().catch(() => null))?.error ?? `${r.status}`);
        const h = r.headers.get('x-heihachi-plan');
        const got = await ctx.decodeAudioData(await r.arrayBuffer());
        // a one-shot comes round on the bar, not at its own length
        const buf = this.host.item(p.sample)?.kind === 'one-shot' ? this.onTheBar(ctx, got) : got;
        return { buf, plan: h ? (JSON.parse(h) as Plan) : null };
      });
      have.catch(() => this.buffers.delete(k));
      this.buffers.set(k, have);
      while (this.buffers.size > 32) this.buffers.delete(this.buffers.keys().next().value!);
    }
    return have;
  }

  /** A one-shot with silence after it up to the next whole bar. */
  private onTheBar(ctx: AudioContext, buf: AudioBuffer): AudioBuffer {
    const bar = 240 / (this.store.session?.tempo ?? 120);
    const bars = Math.max(1, Math.ceil(buf.duration / bar - 1e-6));
    const frames = Math.round(bars * bar * buf.sampleRate);
    if (frames <= buf.length) return buf;
    const out = ctx.createBuffer(buf.numberOfChannels, frames, buf.sampleRate);
    for (let c = 0; c < buf.numberOfChannels; c++) out.getChannelData(c).set(buf.getChannelData(c));
    return out;
  }

  /** When the sketch's bar 1 is, on the audio clock: the song's, if the
   * song sounds at `soon`; else `soon`, on a 128-frame block, where the
   * worklet starts a pattern's notes, as the kernel's render does from frame 0. */
  private origin(ctx: AudioContext, soon: number): number {
    const song = this.host.songAt(soon);
    if (song !== null) return soon - song;
    const sr = ctx.sampleRate;
    return (Math.ceil((soon * sr) / 128) * 128) / sr;
  }

  /** The song started or jumped: the parts find their place in it again. */
  follow(): void {
    if (!this.playing) return;
    const ctx = this.host.ctx();
    const soon = ctx.currentTime + 0.05;
    if (this.host.songAt(soon) === null) return;
    this.t0 = this.origin(ctx, soon);
    for (const v of this.voices.values()) {
      v.gain.gain.setTargetAtTime(0, ctx.currentTime, 0.005);
      v.src.stop(ctx.currentTime + 0.05);
    }
    this.voices.clear();
    // their patterns are sent again, from the new bar 1
    for (const x of this.insts.values()) void x.then((y) => y && (y.pattern = ''));
    this.sync();
  }

  /** Where in its loop a buffer of `dur` seconds is now, if the sketch plays. */
  phase(dur: number): number | null {
    if (!this.playing) return null;
    const t = this.host.ctx().currentTime + 0.005 - this.t0;
    return ((t % dur) + dur) % dur;
  }

  async play(): Promise<void> {
    if (!this.parts.length) return;
    const ctx = this.host.ctx();
    await Promise.all(this.parts.filter((p) => !p.instrument).map((p) => this.audio(p).catch(() => null)));
    await Promise.all(this.parts.filter((p) => p.instrument).map((p) => this.instrument(p)));
    this.stop();
    this.bus();
    this.t0 = this.origin(ctx, ctx.currentTime + 0.05);
    this.playing = true;
    this.sync();
    this.draw();
  }

  /** Start, swap or stop voices so they match the parts, in phase. */
  private sync(): void {
    if (!this.playing || !this.out) return;
    const ctx = this.host.ctx();
    const soloing = this.parts.some((p) => p.solo);
    const want = new Map(this.parts.map((p) => [p.name, p]));
    for (const [name, x] of this.insts) {
      if (!want.get(name)?.instrument) {
        void x.then((y) => y?.voice.free());
        this.insts.delete(name);
      }
    }
    for (const [name, v] of this.voices) {
      const p = want.get(name);
      if (!p || this.key(p) !== v.key) {
        v.gain.gain.setTargetAtTime(0, ctx.currentTime, 0.005);
        v.src.stop(ctx.currentTime + 0.05);
        this.voices.delete(name);
      }
    }
    const sr = ctx.sampleRate;
    for (const p of this.parts.filter((x) => x.instrument)) {
      const level = !p.mute && (!soloing || p.solo) ? 10 ** (p.gain_db / 20) : 0;
      const steps = p.instrument!.notes;
      void this.instrument(p).then((x) => {
        if (!x || !this.playing) return;
        x.gain.gain.setTargetAtTime(level, ctx.currentTime, 0.005);
        const text = JSON.stringify(steps);
        if (x.pattern !== text) {
          x.pattern = text;
          x.voice.pattern({ t0: Math.round((this.t0 * sr) / 128) * 128, step: this.stepSec() * sr, steps });
        }
      });
    }
    for (const p of this.parts) {
      if (p.instrument) continue;
      const level = !p.mute && (!soloing || p.solo) ? 10 ** (p.gain_db / 20) : 0;
      const v = this.voices.get(p.name);
      if (v) {
        v.gain.gain.setTargetAtTime(level, ctx.currentTime, 0.005);
        continue;
      }
      const key = this.key(p);
      void this.audio(p)
        .then(({ buf }) => {
          if (!this.playing || this.voices.has(p.name) || this.key(p) !== key || !this.out) return;
          const gain = ctx.createGain();
          gain.gain.value = level;
          gain.connect(this.out);
          const src = ctx.createBufferSource();
          src.buffer = buf;
          src.loop = true;
          src.connect(gain);
          // on whole frames, as the song is played
          const at = Math.ceil(Math.max(ctx.currentTime + 0.01, this.t0) * sr) / sr;
          const off = Math.round(((((at - this.t0) % buf.duration) + buf.duration) % buf.duration) * sr) / sr;
          src.start(at, Math.min(off, buf.duration - 0.001));
          this.voices.set(p.name, { key, src, gain });
        })
        .catch((e) => this.store.say(`${p.name}: ${(e as Error).message}`, 'error'));
    }
  }

  stop(): void {
    if (!this.playing) return;
    if (this.recording) void this.finishRecording();
    const ctx = this.host.ctx();
    for (const v of this.voices.values()) {
      v.gain.gain.setTargetAtTime(0, ctx.currentTime, 0.005);
      v.src.stop(ctx.currentTime + 0.05);
    }
    this.voices.clear();
    // instruments stay, for the keyboard; their patterns stop
    for (const x of this.insts.values())
      void x.then((y) => {
        if (!y) return;
        y.pattern = '';
        y.voice.pattern(null);
        y.voice.allOff();
      });
    this.playing = false;
    this.draw();
  }

  // ── into the song ───────────────────────────────────────────────────

  async toArrangement(): Promise<void> {
    const s = this.store.session;
    if (!s || !this.parts.length) return;
    const soloing = this.parts.some((p) => p.solo);
    const parts = this.parts.filter((p) => !p.mute && (!soloing || p.solo));
    const bf = ((4 * 60) / s.tempo) * s.sample_rate;
    const beat = bf / 4;
    const start = Math.round(Math.round((this.store.playhead * s.sample_rate) / beat) * beat);
    const loops = parts.filter((p) => !p.instrument);
    const insts = parts.filter((p) => p.instrument && p.instrument.notes.length);
    const info = await Promise.all(loops.map((p) => this.audio(p).then((a) => ({ p, ...a }))));
    const partBars = (x: (typeof info)[number]) => x.plan?.plan.bars ?? (x.buf.duration * s.tempo) / 240;
    const total = this.bars ?? Math.max(1, ...info.map(partBars), ...insts.map((p) => p.instrument!.notes.length / 16));
    const taken = [...s.tracks.map((t) => t.id), ...s.tracks.map((t) => (t.file.match(/[\\/]samples[\\/]([^\\/]+)\.wav$/) ?? [])[1] ?? '')];
    const lines = [`-- ${this.file}, ${+total.toFixed(4)} bars from ${posWord(start, bf)}`];
    for (const x of info) {
      const it = this.host.item(x.p.sample);
      if (!it) continue;
      const name = freeId(slugName(`${stem(this.file.replace(/^sketches\//, ''))}-${x.p.name}`), taken);
      taken.push(name);
      const words = [`sample ${name} = file "${this.host.fileOf(it)}" 0s to ${Math.floor(it.seconds * 1e6) / 1e6}s`];
      const pl = x.plan?.plan;
      if (x.plan && !x.plan.identity && pl) {
        if (pl.mode !== 'repitch' && pl.bars) words.push(`fit ${+pl.bars.toFixed(6)} bars`);
        else if (pl.mode !== 'repitch' && Math.abs(pl.stretch - 1) > 1e-9) words.push(`fit ${+x.plan.seconds.toFixed(6)}s`);
        if (pl.semitones) words.push(`pitch ${pl.semitones}`);
        words.push(pl.mode);
      } else if (!x.p.tuned && x.p.pitch) {
        words.push(`pitch ${x.p.pitch} repitch`);
      }
      if (x.p.gain_db) words.push(`gain ${x.p.gain_db}`);
      lines.push(words.join(' '));
      // the part again every time its loop comes round, within the sketch's length
      const len = partBars(x);
      const at: string[] = [];
      for (let b = 0; b < total - 1e-6 && at.length < 64; b += len) at.push(posWord(Math.round(start + b * bf), bf));
      lines.push(`track ${name} = sample ${name} at ${at.join(', ')}`);
    }
    for (const p of insts) {
      const it = this.host.item(p.sample);
      const i = p.instrument!;
      if (!it) continue;
      const name = freeId(slugName(`${stem(this.file.replace(/^sketches\//, ''))}-${p.name}`), taken);
      taken.push(name);
      const words = [`sample ${name} = instrument file "${this.host.fileOf(it)}" root ${noteName(i.root ?? 60)} notes "${patternText(i.notes)}" length ${+total.toFixed(6)} bars`];
      if (i.attack_ms !== 2) words.push(`attack ${i.attack_ms}ms`);
      if (i.release_ms !== 150) words.push(`release ${i.release_ms}ms`);
      if (i.through) words.push(`through "${i.through}"`);
      if (p.gain_db) words.push(`gain ${p.gain_db}`);
      lines.push(words.join(' '));
      lines.push(`track ${name} = sample ${name} at ${posWord(start, bf)}`);
    }
    try {
      const r = await this.store.api.runEdit(lines.join('\n'), `${stem(this.file.replace(/^sketches\//, ''))} into the song`);
      this.store.say(`${r.file}: ${parts.length} parts of ${this.file} at ${posWord(start, bf)}`);
      await this.store.loadAll();
    } catch (e) {
      this.store.say(`to arrangement: ${(e as Error).message}`, 'error');
    }
  }
}

