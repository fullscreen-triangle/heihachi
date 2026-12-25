/**
 * Samples: the library of loops and one-shots, listened through quickly.
 *
 * Arrow down and up move through the list and play each sample at once
 * (loops loop, one-shots play once); the next ones are already decoded.
 * Keys 1–9 toggle the quick tags, T types a tag of your own, / searches,
 * Space plays or stops, Esc stops. Tags are kept in the library (the
 * studio's home, for every project) and the assistant finds samples by them.
 *
 * With Tune on, every sample is heard at the project's tempo and in its key:
 * the kernel stretches loops (drum loops by their hits, tonal loops by a
 * phase vocoder) and shifts tonal samples to the key (daw/tune.rs). P puts
 * the sample, tuned the same way, into the arrangement at the playhead, as
 * an edit script. N plans it instead: the same lines are written under a
 * slot of the profile (track.profile), over the slot's bars, and nothing is
 * placed in the song until that plan is filled (views/profile.ts).
 *
 * The samples play on the song's audio clock (loop.ts). While the song or
 * its loop plays, a loop you move onto comes in where the song is in it,
 * and a one-shot sounds on the next 16th, so each is heard in time with the
 * arrangement. One sample is auditioned at a time; A keeps it playing in
 * the sketch (views/sketch.ts), which plays along with the song, in time,
 * while you go on through the list.
 */

import { el, clear } from '../dom';
import type { LibItem, Library } from '../api';
import type { Store } from '../store';
import { button, icon, type Tab } from '../workbench';
import { freeId, posWord, slugName } from '../editwords';
import { SketchRack } from './sketch';
import { namesIn } from './profile';
import { pathEnt } from '../ribbons';
import type { Looper } from '../loop';

const ROW = 24;
const FAMILIES = ['drums', 'bass', 'synth', 'keys', 'guitar', 'vocal', 'fx', 'other'];
const NOTE = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];
/** Level matching aims every sample at this RMS (dBFS), never past -1 dBFS peak. */
const TARGET_RMS_DB = -18;

export const keyWord = (k: LibItem['key']): string =>
  k ? `${NOTE[k.root % 12]}${k.minor === true ? 'm' : k.minor === false ? '' : ''}` : '';
export const noteWord = (n: number | null): string => (n == null ? '' : `${NOTE[n % 12]}${Math.floor(n / 12) - 1}`);
const stem = (name: string) => name.replace(/\.[^.]+$/, '');

interface Stats {
  peak: number;
  rms: number;
}

/** How the kernel tuned a sample (daw/tune.rs `Plan`). */
interface TunePlan {
  plan: { mode: 'beats' | 'tones' | 'repitch'; semitones: number; stretch: number; bars: number | null; feel: number; why: string; tempo: number | null; tempo_from: string | null; key_from: string | null };
  key: string | null;
  seconds: number;
  identity: boolean;
}

const KEYS = NOTE.flatMap((n) => [`${n} minor`, `${n} major`]);

export class LibraryTab implements Tab {
  readonly id = 'samples';
  readonly title = 'Samples';
  readonly icon = 'samples';
  readonly el = el('div', { class: 'library' });
  private lib: Library | null = null;
  private shown: LibItem[] = [];
  private sel = -1;
  private search = el('input', { class: 'input lib-search', placeholder: 'search names, folders, tags  ( / )' }) as HTMLInputElement;
  private family = '';
  private kind = '';
  private tagFilter = el('select', { class: 'input lib-tagsel', title: 'Only samples with this tag' }) as HTMLSelectElement;
  private folder = '';
  private open = new Set<string>();
  private famBar = el('div', { class: 'lib-chips' });
  private tree = el('div', { class: 'lib-tree' });
  private list = el('div', { class: 'lib-list' });
  private spacer = el('div', { class: 'lib-spacer' });
  private rows = el('div', { class: 'lib-rows' });
  private count = el('span', { class: 'muted small' });
  private facts = el('div', { class: 'lib-detail' });
  private wave = el('canvas', { class: 'lib-wave' }) as HTMLCanvasElement;
  private quickBar = el('div', { class: 'lib-quick' });
  private tagIn = el('input', { class: 'input lib-tagin', placeholder: 'tag (Enter)' }) as HTMLInputElement;
  /** Plan the selected sample for a slot of the profile (N). */
  private planSlot = el('select', { class: 'input lib-planslot', title: 'The slot of the profile this sample is planned for' }) as HTMLSelectElement;
  /** The slot last chosen in the plan bar (`=<name>`, or '' for a new one); null until one is. */
  private planChoice: string | null = null;
  private planNew = el('input', { class: 'input lib-plannew', placeholder: 'new slot: its name', title: 'What the track needs, in a few words' }) as HTMLInputElement;
  private planBars = el('input', { class: 'input lib-planbars', placeholder: 'bars 41-48', title: 'The bars the new slot is about (optional)' }) as HTMLInputElement;
  private planNote = el('input', { class: 'input lib-plannote', placeholder: 'plan it for a slot: how you would use it  ( N )', title: 'Enter writes the plan under the slot in track.profile; nothing is placed in the song until the plan is filled' }) as HTMLInputElement;
  private autoplay = true;
  private levelMatch = true;
  private tune = true;
  private target: { tempo: number; key: string | null; suggested: string | null } | null = null;
  private targetBar = el('span', { class: 'lib-target' });
  private plans = new Map<string, TunePlan>();
  readonly sketch: SketchRack;
  private project: string | null = null;
  private buffers = new Map<string, Promise<AudioBuffer>>();
  private stats = new Map<string, Stats>();
  private playing: { id: string; src: AudioBufferSourceNode; gain: GainNode; at: number; dur: number; loop: boolean } | null = null;
  private raf = 0;
  private peaks: { id: string; w: number; lo: Float32Array; hi: Float32Array } | null = null;
  private loaded = false;

  constructor(private store: Store, private looper: Looper) {
    this.el.tabIndex = 0;
    this.sketch = new SketchRack(store, {
      ctx: () => this.audio(),
      item: (id) => this.lib?.items.find((i) => i.id === id),
      url: (id, pitch, tuned) => this.partUrl(id, pitch, tuned),
      fileOf: (it) => this.fileOf(it),
      songAt: (clock) => this.looper.songAt(clock),
    });
    // the song's clock is not replaced while a sample sounds on it
    looper.guest = () => this.playing !== null || this.sketch.playing;
    // the song started or jumped: what plays along finds its place in it
    looper.onMoved(() => {
      const p = this.playing;
      const it = this.current();
      if (p?.loop && it?.id === p.id) void this.play(it);
      this.sketch.follow();
    });
    store.on('session', () => {
      const s = store.session;
      if (s && this.target && (s.tempo !== this.target.tempo || (s.key ?? null) !== this.target.key)) void this.loadTarget();
    });
    const toggle = (label: string, title: string, get: () => boolean, set: (v: boolean) => void) => {
      const b = button(label, () => {
        set(!get());
        b.classList.toggle('on', get());
      }, { cls: 'btn small toggle', title });
      b.classList.toggle('on', get());
      return b;
    };
    const kinds = el('select', { class: 'input lib-kind', title: 'Loops or one-shots' }) as HTMLSelectElement;
    for (const [v, t] of [['', 'loops and one-shots'], ['loop', 'loops'], ['one-shot', 'one-shots']]) kinds.append(el('option', { value: v }, [t]));
    kinds.addEventListener('change', () => {
      this.kind = kinds.value;
      this.filter();
    });
    this.tagFilter.addEventListener('change', () => this.filter());
    this.search.addEventListener('input', () => this.filter());
    this.search.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowDown' || e.key === 'Enter') {
        e.preventDefault();
        this.el.focus();
        if (this.sel < 0) this.select(0);
      }
      if (e.key === 'Escape') {
        this.search.value = '';
        this.filter();
        this.el.focus();
      }
      e.stopPropagation();
    });
    this.tagIn.addEventListener('keydown', (e) => {
      e.stopPropagation();
      if (e.key === 'Enter') {
        const it = this.current();
        const words = this.tagIn.value.split(',').map((w) => w.trim()).filter(Boolean);
        this.tagIn.value = '';
        this.el.focus();
        if (it && words.length) void this.tag(it, words.map((w) => [w, true]));
      } else if (e.key === 'Escape') {
        this.tagIn.value = '';
        this.el.focus();
      }
    });
    const head = el('div', { class: 'lib-head' }, [
      this.search,
      kinds,
      this.tagFilter,
      el('span', { class: 'grow' }),
      this.count,
      toggle('Autoplay', 'Play each sample as you move onto it', () => this.autoplay, (v) => (this.autoplay = v)),
      toggle('Tune', "Hear every sample at the project's tempo and in its key", () => this.tune, (v) => {
        this.tune = v;
        this.retune();
      }),
      this.targetBar,
      toggle('Level', 'Play every sample at about the same loudness (never louder than -1 dBFS peak)', () => this.levelMatch, (v) => {
        this.levelMatch = v;
        if (this.playing) this.playing.gain.gain.value = this.gainOf(this.playing.id);
      }),
      button('', () => this.addFolder(), { cls: 'icon-btn', icon: 'folder', title: 'Add a folder of samples to the library' }),
      button('', () => void this.rescan(), { cls: 'icon-btn', icon: 'refresh', title: 'Read the folders again' }),
    ]);
    this.list.append(this.spacer, this.rows);
    this.list.addEventListener('scroll', () => this.drawRows());
    const body = el('div', { class: 'lib-body' }, [this.tree, this.list]);
    const planBar = el('div', { class: 'lib-planbar' }, [
      el('span', { class: 'sk-label', title: 'Plan the selected sample for a slot of the profile (N). Nothing is placed in the song until the plan is filled, in Profile.' }, ['PLAN']),
      this.planSlot,
      this.planNew,
      this.planBars,
      this.planNote,
      button('Plan', () => void this.planIt(), { cls: 'btn small', icon: 'profile', title: 'Write the selected sample as a plan under this slot (Enter in the line does the same)' }),
    ]);
    for (const i of [this.planNew, this.planBars, this.planNote])
      i.addEventListener('keydown', (e) => {
        e.stopPropagation();
        if (e.key === 'Enter') void this.planIt();
        else if (e.key === 'Escape') this.el.focus();
      });
    this.planSlot.addEventListener('change', () => {
      this.planChoice = this.planSlot.value;
      this.drawPlanBar();
    });
    this.planSlot.addEventListener('keydown', (e) => e.stopPropagation());
    store.on('profile', () => this.drawPlanBar());
    this.drawPlanBar();
    const foot = el('div', { class: 'lib-foot' }, [this.wave, el('div', { class: 'lib-side' }, [this.facts, this.quickBar, this.tagIn])]);
    this.el.append(head, this.famBar, body, this.sketch.el, planBar, foot);
    this.el.addEventListener('keydown', (e) => this.key(e));
    this.el.addEventListener('keyup', (e) => {
      if (this.sketch.keyUp(e)) e.preventDefault();
    });
    // a clicked button keeps no focus, so Space and Enter stay with the list
    // (and do not press the button again)
    this.el.addEventListener('mousedown', (e) => {
      if ((e.target as HTMLElement).closest('button, .btn, .chip')) e.preventDefault();
    });
    this.wave.addEventListener('pointerdown', (e) => {
      const it = this.current();
      if (!it) return;
      const r = this.wave.getBoundingClientRect();
      void this.play(it, ((e.clientX - r.left) / r.width) * it.seconds);
    });
    new ResizeObserver(() => {
      this.drawRows();
      this.drawWave();
    }).observe(this.el);
  }

  onShow(): void {
    if (!this.loaded) void this.load();
    void this.loadTarget();
    const project = this.store.info?.project ?? null;
    if (project !== this.project) {
      this.project = project;
      this.sketch.stop();
      void this.sketch.load();
    }
    this.el.focus();
  }

  onHide(): void {
    this.stop();
    this.sketch.stop();
  }

  // ── data ────────────────────────────────────────────────────────────

  private async load(): Promise<void> {
    this.loaded = true;
    this.count.textContent = 'reading the library…';
    try {
      this.set(await this.store.api.library());
    } catch (e) {
      this.count.textContent = (e as Error).message;
    }
  }

  private async rescan(): Promise<void> {
    this.count.textContent = 'reading the folders…';
    try {
      this.set(await this.store.api.libraryScan());
    } catch (e) {
      this.count.textContent = (e as Error).message;
    }
  }

  private set(lib: Library): void {
    const keep = this.current()?.id;
    this.lib = lib;
    if (!lib.roots.length) {
      clear(this.rows);
      clear(this.tree);
      this.rows.append(
        el('div', { class: 'lib-empty' }, [
          el('p', {}, ['No sample folders yet.']),
          button('Add a folder of samples', () => this.addFolder(), { cls: 'btn primary', icon: 'folder' }),
        ]),
      );
      this.count.textContent = '';
      return;
    }
    if (lib.unreadable.length) this.store.say(`library: ${lib.unreadable.length} files could not be read (${lib.unreadable[0][0]}: ${lib.unreadable[0][1]})`, 'warn');
    this.drawTagFilter();
    this.drawQuick();
    this.drawTree();
    this.filter(keep);
  }

  private async loadTarget(): Promise<void> {
    try {
      const t = await this.store.api.get<{ tempo: number; key: string | null; suggested: string | null }>('/api/app/library/target');
      const changed = !this.target || t.tempo !== this.target.tempo || t.key !== this.target.key;
      this.target = t;
      this.drawTarget();
      if (changed) this.retune();
    } catch (e) {
      this.store.say(`samples: ${(e as Error).message}`, 'warn');
    }
  }

  private drawTarget(): void {
    clear(this.targetBar);
    const t = this.target;
    if (!t) return;
    this.targetBar.classList.toggle('off', !this.tune);
    const pick = el('select', { class: 'input lib-keysel', title: "The song's key: samples are shifted to it. Changing it writes `key = …` as an edit." }) as HTMLSelectElement;
    pick.append(el('option', { value: 'none' }, ['no key']));
    for (const k of KEYS) pick.append(el('option', { value: k }, [k]));
    pick.value = t.key ?? 'none';
    pick.addEventListener('change', () => void this.setKey(pick.value));
    this.targetBar.append(el('span', { class: 'muted small' }, [`→ ${t.tempo} BPM`]), pick);
    if (!t.key && t.suggested) {
      const use = button(`${t.suggested}?`, () => void this.setKey(t.suggested!), { cls: 'btn small', title: 'The key heard in the reference. Click to make it the song\'s key.' });
      this.targetBar.append(use);
    }
  }

  private async setKey(key: string): Promise<void> {
    if (!this.store.session) return void this.store.say('open a project first: the key is the song\'s', 'warn');
    try {
      await this.store.api.hand([`key = ${key}`]);
      await this.store.loadAll();
      await this.loadTarget();
    } catch (e) {
      this.store.say(`key: ${(e as Error).message}`, 'error');
    }
  }

  /** The tuning that audio is fetched with: '' plays the file as it is. */
  private tuneKey(): string {
    return this.tune && this.target ? `${this.target.tempo}|${this.target.key ?? 'none'}` : '';
  }

  private url(it: LibItem): string {
    const k = this.tuneKey();
    if (!k) return this.store.api.media(`/media/library?id=${encodeURIComponent(it.id)}`);
    const t = this.target!;
    return this.store.api.media(`/media/library/tuned?id=${encodeURIComponent(it.id)}&tempo=${t.tempo}&key=${encodeURIComponent(t.key ?? 'none')}`);
  }

  /** A sketch part's audio: tuned with extra semitones, or as it is. */
  private partUrl(id: string, pitch: number, tuned: boolean): string {
    const t = this.target ?? { tempo: this.store.session?.tempo ?? 120, key: null };
    return this.store.api.media(
      `/media/library/tuned?id=${encodeURIComponent(id)}&tempo=${t.tempo}&key=${encodeURIComponent(t.key ?? 'none')}&pitch=${pitch}${tuned ? '' : '&asis=true'}`,
    );
  }

  private retune(): void {
    this.drawTarget();
    this.peaks = null;
    const it = this.current();
    this.drawDetail();
    if (it && this.playing) void this.play(it);
  }

  /** The sample's file on disk, for `file "..."` lines. */
  fileOf(it: LibItem): string {
    const root = (this.lib?.roots[it.root] ?? '').replace(/\\/g, '/').replace(/\/$/, '');
    return `${root}/${it.id.slice(it.id.indexOf('/') + 1)}`;
  }

  planOf(it: LibItem): TunePlan | null {
    return this.plans.get(`${it.id}|${this.tuneKey()}`) ?? null;
  }

  /**
   * The edit lines that put the sample, tuned as heard, into the song: at
   * the playhead, or over `bars` (first and last bar) when given, where a
   * loop comes round again until the bars end and a one-shot sounds once at
   * their start. `taken` holds names that are not free.
   */
  private async placeLines(it: LibItem, bars: [number, number] | null, taken: string[] = []): Promise<{ name: string; lines: string[]; at: string } | null> {
    const s = this.store.session;
    if (!s) {
      this.store.say('open a project first', 'warn');
      return null;
    }
    let plan = this.planOf(it);
    if (this.tune && this.target && !plan) {
      try {
        const t = this.target;
        plan = await this.store.api.get<TunePlan>(`/api/app/library/plan?id=${encodeURIComponent(it.id)}&tempo=${t.tempo}&key=${encodeURIComponent(t.key ?? 'none')}`);
      } catch (e) {
        this.store.say(`${it.name}: ${(e as Error).message}`, 'error');
        return null;
      }
    }
    const used = [...taken, ...s.tracks.map((t) => t.id), ...s.tracks.map((t) => (t.file.match(/[\\/]samples[\\/]([^\\/]+)\.wav$/) ?? [])[1] ?? '')];
    const name = freeId(slugName(stem(it.name)), used);
    const words = [`sample ${name} = file "${this.fileOf(it)}" 0s to ${(Math.floor(it.seconds * 1e6) / 1e6).toString()}s`];
    let seconds = it.seconds;
    if (this.tune && plan && !plan.identity) {
      const p = plan.plan;
      if (p.mode !== 'repitch' && p.bars) words.push(`fit ${+p.bars.toFixed(6)} bars`);
      else if (p.mode !== 'repitch' && Math.abs(p.stretch - 1) > 1e-9) words.push(`fit ${+(plan.seconds).toFixed(6)}s`);
      if (p.semitones) words.push(`pitch ${p.semitones}`);
      words.push(p.mode);
      seconds = plan.seconds;
    }
    const bf = ((4 * 60) / s.tempo) * s.sample_rate;
    const beat = bf / 4;
    let at: string[];
    if (bars) {
      const start = Math.round((bars[0] - 1) * bf);
      const total = bars[1] - bars[0] + 1;
      const len = Math.max(1 / 16, (seconds * s.tempo) / 240);
      at = [];
      // a loop again every time it comes round, to the end of the bars; a one-shot once
      for (let b = 0; b < total - 1e-6 && at.length < 64; b += len) {
        at.push(posWord(Math.round(start + b * bf), bf));
        if (it.kind !== 'loop') break;
      }
    } else {
      at = [posWord(Math.round(Math.round((this.store.playhead * s.sample_rate) / beat) * beat), bf)];
    }
    return { name, lines: [words.join(' '), `track ${name} = sample ${name} at ${at.join(', ')}`], at: at[0] };
  }

  /**
   * A sample of the library, named by its file, as the lines that would
   * make it a track: over `bars`, or once from bar 1 when there are none
   * (the Shape tab asks, to draw a sample that is not in the song yet).
   */
  async makeFor(ent: string, bars: [number, number] | null, taken: string[]): Promise<{ name: string; lines: string[]; label: string; seconds: number } | null> {
    if (!this.lib) await this.load();
    const it = this.lib?.items.find((x) => pathEnt(this.fileOf(x)) === ent);
    if (!it) return null;
    const placed = await this.placeLines(it, bars ?? [1, 1], taken);
    return placed ? { name: placed.name, lines: placed.lines, label: stem(it.name), seconds: it.seconds } : null;
  }

  /** The selected sample as a plan for a slot's bars (the profile asks). */
  async planFor(bars: [number, number] | null, taken: string[]): Promise<{ name: string; note: string; lines: string[] } | null> {
    const it = this.current();
    if (!it) return null;
    const placed = await this.placeLines(it, bars, taken);
    if (!placed) return null;
    const tags = this.tagsOf(it.id);
    return { name: stem(it.name), note: [it.kind, it.family, it.part, ...tags].filter(Boolean).join(', '), lines: placed.lines };
  }

  private drawPlanBar(): void {
    const p = this.store.profile;
    clear(this.planSlot);
    for (const s of p?.slots ?? []) this.planSlot.append(el('option', { value: `=${s.name}` }, [`${s.name}${s.where ? ` · bars ${+s.where.bars[0].toFixed(2)}–${+s.where.bars[1].toFixed(2)}` : ''}`]));
    this.planSlot.append(el('option', { value: '' }, ['new slot…']));
    // the slot chosen last if it is still there; else the first slot, and a new one only when there is none
    const options = [...this.planSlot.options].map((o) => o.value);
    this.planSlot.value = this.planChoice !== null && options.includes(this.planChoice) ? this.planChoice : options[0];
    const fresh = this.planSlot.value === '';
    this.planNew.style.display = fresh ? '' : 'none';
    this.planBars.style.display = fresh ? '' : 'none';
  }

  /** Write the selected sample as a plan under a slot of the profile. */
  private async planIt(): Promise<void> {
    const it = this.current();
    const p = this.store.profile;
    if (!it || !this.store.session) return void this.store.say('open a project and select a sample first', 'warn');
    const fresh = this.planSlot.value === '';
    const slot = fresh ? this.planNew.value.trim() : this.planSlot.value.slice(1);
    if (!slot) return void this.planNew.focus();
    let bars: [number, number] | null = p?.slots.find((s) => s.name === slot)?.where?.bars ?? null;
    let where: string | undefined;
    if (fresh && this.planBars.value.trim()) {
      const m = this.planBars.value.trim().match(/^(?:bars?\s+)?(\d+(?:\.\d+)?)\s*(?:-|–|to)\s*(?:bar\s+)?(\d+(?:\.\d+)?)$/i);
      if (!m || Number(m[2]) < Number(m[1])) return void this.store.say('bars: write them as `41-48`', 'warn');
      bars = [Number(m[1]), Number(m[2])];
      where = `bars ${m[1]}-${m[2]}`;
    }
    try {
      const placed = await this.placeLines(it, bars, namesIn(p?.source ?? ''));
      if (!placed) return;
      const tags = this.tagsOf(it.id);
      const words = this.planNote.value.trim();
      const r = await this.store.api.planSlot({
        slot,
        where,
        wants: fresh ? [it.family, it.part].filter((w) => w && w !== 'other') : undefined,
        plan: { name: stem(it.name), note: words || [it.kind, it.family, it.part, ...tags].filter(Boolean).join(', '), lines: placed.lines },
      });
      this.store.say(`${slot}: planned ${r.plan} (${placed.lines.length} lines in track.profile; Hear or Fill it in Profile)`);
      this.planNote.value = '';
      this.planNew.value = '';
      this.planBars.value = '';
      this.planChoice = `=${slot}`;
      await this.store.loadProfile();
      this.drawPlanBar();
      this.el.focus();
    } catch (e) {
      this.store.say(`plan: ${(e as Error).message}`, 'error');
    }
  }

  /** Keep the sample in the sketch (A). While the song plays, the sketch
   * plays with it, so the sample goes on sounding, in time, as the list
   * moves on to others. */
  private async keep(it: LibItem): Promise<void> {
    const name = await this.sketch.add(it);
    if (!name || this.looper.songAt(this.audio().currentTime) === null) return;
    if (!this.sketch.playing) await this.sketch.play();
    await this.sketch.ready(name);
    // it sounds from the sketch now, not twice
    if (this.playing?.id === it.id && this.sketch.playing) this.stop();
  }

  /** Put the sample, tuned as heard, into the arrangement at the playhead. */
  async toArrangement(it: LibItem): Promise<void> {
    const placed = await this.placeLines(it, null);
    if (!placed) return;
    const { name, lines } = placed;
    try {
      const r = await this.store.api.runEdit(lines.join('\n'), `${name} from the library`);
      this.store.say(`${r.file}: ${lines.join(' · ')}`);
      await this.store.loadAll();
    } catch (e) {
      this.store.say(`to arrangement: ${(e as Error).message}`, 'error');
    }
  }

  /** The samples the assistant or another view should see as "this". */
  current(): LibItem | null {
    return this.shown[this.sel] ?? null;
  }

  tagsOf(id: string): string[] {
    return this.lib?.tags[id] ?? [];
  }

  private filter(keep?: string): void {
    if (!this.lib) return;
    const words = this.search.value.toLowerCase().split(/\s+/).filter(Boolean);
    const tag = this.tagFilter.value;
    const prev = keep ?? this.current()?.id;
    this.shown = this.lib.items.filter((it) => {
      const tags = this.tagsOf(it.id);
      if (this.family && it.family !== this.family) return false;
      if (this.kind && it.kind !== this.kind) return false;
      if (tag === '-' ? tags.length > 0 : tag && !tags.includes(tag)) return false;
      if (this.folder && !`${it.id}/`.startsWith(`${this.folder}/`)) return false;
      if (!words.length) return true;
      const hay = `${it.id} ${it.family} ${it.part} ${keyWord(it.key)} ${noteWord(it.note)} ${it.tempo ?? ''} ${tags.join(' ')}`.toLowerCase();
      return words.every((w) => hay.includes(w));
    });
    const i = prev ? this.shown.findIndex((it) => it.id === prev) : -1;
    this.sel = i;
    this.count.textContent = `${this.shown.length} of ${this.lib.items.length}`;
    this.drawFamilies();
    this.spacer.style.height = `${this.shown.length * ROW}px`;
    this.drawRows();
    this.drawDetail();
  }

  // ── drawing ─────────────────────────────────────────────────────────

  private drawFamilies(): void {
    clear(this.famBar);
    const counts = new Map<string, number>();
    for (const it of this.lib?.items ?? []) counts.set(it.family, (counts.get(it.family) ?? 0) + 1);
    const chip = (f: string, label: string, n?: number) => {
      const b = el('button', { class: `chip${this.family === f ? ' on' : ''}` }, [label, n ? el('span', { class: 'muted' }, [` ${n}`]) : '']);
      b.addEventListener('click', () => {
        this.family = f;
        this.filter();
        this.el.focus();
      });
      return b;
    };
    this.famBar.append(chip('', 'all'));
    for (const f of FAMILIES) if (counts.get(f)) this.famBar.append(chip(f, f, counts.get(f)));
  }

  private drawTagFilter(): void {
    const v = this.tagFilter.value;
    clear(this.tagFilter);
    const all = new Map<string, number>();
    for (const ts of Object.values(this.lib?.tags ?? {})) for (const t of ts) all.set(t, (all.get(t) ?? 0) + 1);
    this.tagFilter.append(el('option', { value: '' }, ['any tags']), el('option', { value: '-' }, ['untagged']));
    for (const [t, n] of [...all].sort()) this.tagFilter.append(el('option', { value: t }, [`${t} (${n})`]));
    this.tagFilter.value = [...this.tagFilter.options].some((o) => o.value === v) ? v : '';
  }

  private drawQuick(): void {
    clear(this.quickBar);
    const it = this.current();
    const tags = it ? this.tagsOf(it.id) : [];
    (this.lib?.quick ?? []).forEach((q, i) => {
      const b = el('button', { class: `chip${tags.includes(q) ? ' on' : ''}`, title: `Key ${i + 1} toggles "${q}". Double-click to rename.` }, [
        el('kbd', {}, [String(i + 1)]),
        ` ${q}`,
      ]);
      b.addEventListener('click', () => it && void this.toggleQuick(i));
      b.addEventListener('dblclick', () => void this.renameQuick(i));
      this.quickBar.append(b);
    });
  }

  private drawTree(): void {
    clear(this.tree);
    if (!this.lib) return;
    interface Node {
      name: string;
      path: string;
      n: number;
      kids: Map<string, Node>;
    }
    const root: Node = { name: '', path: '', n: 0, kids: new Map() };
    for (const it of this.lib.items) {
      const parts = [it.id.split('/')[0], ...it.folder.split('/').filter(Boolean)];
      let node = root;
      node.n++;
      let path = '';
      for (const p of parts) {
        path = path ? `${path}/${p}` : p;
        let k = node.kids.get(p);
        if (!k) node.kids.set(p, (k = { name: p, path, n: 0, kids: new Map() }));
        k.n++;
        node = k;
      }
    }
    const draw = (node: Node, depth: number, into: HTMLElement) => {
      for (const k of node.kids.values()) {
        const has = k.kids.size > 0;
        const isOpen = this.open.has(k.path) || depth === 0;
        const row = el('div', { class: `lib-node${this.folder === k.path ? ' on' : ''}`, style: `padding-left:${4 + depth * 12}px` });
        const tw = el('span', { class: 'twist' });
        if (has) tw.append(icon(isOpen ? 'chevronDown' : 'chevronRight', 12));
        row.append(tw, el('span', { class: 'grow' }, [k.name]), el('span', { class: 'muted small' }, [String(k.n)]));
        tw.addEventListener('click', (e) => {
          e.stopPropagation();
          if (this.open.has(k.path)) this.open.delete(k.path);
          else this.open.add(k.path);
          this.drawTree();
        });
        row.addEventListener('click', () => {
          this.folder = this.folder === k.path ? '' : k.path;
          if (has) this.open.add(k.path);
          this.drawTree();
          this.filter();
          this.el.focus();
        });
        into.append(row);
        if (has && isOpen) draw(k, depth + 1, into);
      }
    };
    draw(root, 0, this.tree);
    const roots = el('div', { class: 'lib-roots muted small' });
    this.lib.roots.forEach((r, i) => {
      const line = el('div', { class: 'lib-rootline', title: r }, [this.lib!.root_names[i]]);
      const x = button('', () => void this.removeRoot(r), { cls: 'icon-btn', icon: 'close', title: `Take ${r} out of the library (the files stay)` });
      line.append(x);
      roots.append(line);
    });
    this.tree.append(roots);
  }

  private drawRows(): void {
    clear(this.rows);
    if (!this.lib?.roots.length) return;
    const top = this.list.scrollTop;
    const h = this.list.clientHeight || 400;
    const a = Math.max(0, Math.floor(top / ROW) - 4);
    const b = Math.min(this.shown.length, Math.ceil((top + h) / ROW) + 4);
    this.rows.style.transform = `translateY(${a * ROW}px)`;
    for (let i = a; i < b; i++) {
      const it = this.shown[i];
      const tags = this.tagsOf(it.id);
      const playing = this.playing?.id === it.id;
      const row = el('div', { class: `lib-row${i === this.sel ? ' sel' : ''}${playing ? ' playing' : ''}`, title: it.id, 'data-ent': pathEnt(this.fileOf(it)) }, [
        el('span', { class: 'lib-play' }, [playing ? icon('play', 10) : '']),
        el('span', { class: 'lib-name' }, [stem(it.name)]),
        el('span', { class: 'lib-part muted' }, [it.part || it.family]),
        el('span', { class: 'lib-tempo' }, [it.tempo ? String(it.tempo) : '']),
        el('span', { class: 'lib-key' }, [it.note != null ? noteWord(it.note) : keyWord(it.key)]),
        el('span', { class: 'lib-len muted' }, [it.bars ? `${it.bars} bar${it.bars === 1 ? '' : 's'}` : `${it.seconds.toFixed(it.seconds < 10 ? 2 : 1)} s`]),
        el('span', { class: 'lib-tags' }, tags.map((t) => el('span', { class: 'tagchip' }, [t]))),
      ]);
      row.addEventListener('pointerdown', () => {
        this.select(i);
        this.el.focus();
      });
      this.rows.append(row);
    }
  }

  private drawDetail(): void {
    clear(this.facts);
    const it = this.current();
    this.drawQuick();
    if (!it) {
      this.facts.append(el('span', { class: 'muted' }, ['↑↓ move and play · Space play/stop · 1–9 quick tags · T tag · A keep it playing (the sketch) · G play the sketch · P to the arrangement · / search']));
      this.drawWave();
      return;
    }
    const facts = [
      it.kind,
      it.part ? `${it.family} · ${it.part}` : it.family,
      it.tempo ? `${it.tempo} BPM${it.bars ? `, ${it.bars} bars` : ''}` : '',
      it.note != null ? `note ${noteWord(it.note)}` : it.key ? `key ${keyWord(it.key)}${it.key.minor == null ? ' (mode not named)' : ''}` : '',
      `${it.seconds.toFixed(2)} s`,
      `${(it.rate / 1000).toFixed(1)} kHz`,
    ].filter(Boolean);
    this.facts.append(el('div', { class: 'lib-title' }, [stem(it.name)]), el('div', { class: 'muted small' }, [facts.join(' · ')]));
    const plan = this.tuneKey() ? this.planOf(it) : null;
    if (plan) {
      const p = plan.plan;
      const how = plan.identity ? 'as it is' : `${p.mode}${p.semitones ? `, ${p.semitones > 0 ? '+' : ''}${p.semitones} st` : ''}${Math.abs(p.stretch - 1) > 1e-6 ? `, ×${(1 / p.stretch).toFixed(3)} speed` : ''}`;
      this.facts.append(el('div', { class: 'lib-plan small', title: [p.tempo_from ? `tempo from the ${p.tempo_from}` : '', p.key_from ? `key from the ${p.key_from}` : ''].filter(Boolean).join('; ') }, [`tuned: ${p.why} (${how})`]));
    }
    const tags = this.tagsOf(it.id);
    if (tags.length) {
      const line = el('div', { class: 'lib-tagline' });
      for (const t of tags) {
        const c = el('span', { class: 'tagchip', title: 'Click to remove' }, [t, ' ×']);
        c.addEventListener('click', () => void this.tag(it, [[t, false]]));
        line.append(c);
      }
      this.facts.append(line);
    }
    this.drawWave();
  }

  private drawWave(): void {
    const c = this.wave;
    const w = (c.width = Math.max(1, c.clientWidth * devicePixelRatio));
    const h = (c.height = Math.max(1, c.clientHeight * devicePixelRatio));
    const g = c.getContext('2d')!;
    g.clearRect(0, 0, w, h);
    const it = this.current();
    if (!it) return;
    const p = this.buffers.get(`${it.id}|${this.tuneKey()}`);
    if (!p) return;
    void p.then((buf) => {
      if (this.current()?.id !== it.id) return;
      if (!this.peaks || this.peaks.id !== it.id || this.peaks.w !== w) {
        const d = buf.getChannelData(0);
        const per = Math.max(1, Math.floor(d.length / w));
        const lo = new Float32Array(w);
        const hi = new Float32Array(w);
        for (let x = 0; x < w; x++) {
          for (let i = x * per; i < Math.min(d.length, (x + 1) * per); i++) {
            if (d[i] < lo[x]) lo[x] = d[i];
            if (d[i] > hi[x]) hi[x] = d[i];
          }
        }
        this.peaks = { id: it.id, w, lo, hi };
      }
      const { lo, hi } = this.peaks;
      g.clearRect(0, 0, w, h);
      g.fillStyle = '#4fc1ff';
      for (let x = 0; x < w; x++) g.fillRect(x, h / 2 - hi[x] * h * 0.48, 1, Math.max(1, (hi[x] - lo[x]) * h * 0.48));
      if (this.playing?.id === it.id) {
        // a one-shot waiting for its 16th has not begun
        const t = Math.max(0, this.playing.src.context.currentTime - this.playing.at);
        const pos = this.playing.loop ? t % this.playing.dur : Math.min(t, this.playing.dur);
        g.fillStyle = '#ffffff';
        g.fillRect((pos / this.playing.dur) * w, 0, Math.max(1, devicePixelRatio), h);
      }
    });
  }

  // ── keys ────────────────────────────────────────────────────────────

  private key(e: KeyboardEvent): void {
    if ((e.target as HTMLElement).closest('input, select, textarea')) return;
    // an armed instrument plays from the letters (A W S E D …); arrows still move
    if (this.sketch.keyDown(e)) {
      e.preventDefault();
      e.stopPropagation();
      return;
    }
    const n = this.shown.length;
    const page = Math.max(1, Math.floor((this.list.clientHeight || 400) / ROW) - 1);
    let handled = true;
    if (e.key === 'ArrowDown' || e.key === 'j') this.select(Math.min(n - 1, this.sel + 1));
    else if (e.key === 'ArrowUp' || e.key === 'k') this.select(Math.max(0, this.sel - 1));
    else if (e.key === 'PageDown') this.select(Math.min(n - 1, this.sel + page));
    else if (e.key === 'PageUp') this.select(Math.max(0, this.sel - page));
    else if (e.key === 'Home') this.select(0);
    else if (e.key === 'End') this.select(n - 1);
    else if (e.key === ' ') {
      const it = this.current();
      if (this.playing) this.stop();
      else if (it) void this.play(it);
    } else if (e.key === 'Enter') {
      const it = this.current();
      if (it) void this.play(it);
    } else if (e.key === 'Escape') this.stop();
    else if (/^[1-9]$/.test(e.key) && !e.ctrlKey && !e.metaKey && !e.altKey) void this.toggleQuick(Number(e.key) - 1);
    else if (e.key.toLowerCase() === 'a' && !e.ctrlKey && !e.metaKey) {
      const it = this.current();
      if (it) void this.keep(it);
    } else if (e.key.toLowerCase() === 'i' && !e.ctrlKey && !e.metaKey) {
      const it = this.current();
      if (it) void this.sketch.addInstrument(it);
    } else if (e.key.toLowerCase() === 'g' && !e.ctrlKey && !e.metaKey) {
      if (this.sketch.playing) this.sketch.stop();
      else void this.sketch.play();
    } else if (e.key.toLowerCase() === 'p' && !e.ctrlKey && !e.metaKey) {
      const it = this.current();
      if (it) void this.toArrangement(it);
    } else if (e.key.toLowerCase() === 'n' && !e.ctrlKey && !e.metaKey) {
      e.preventDefault();
      (this.planSlot.value === '' ? this.planNew : this.planNote).focus();
    } else if (e.key.toLowerCase() === 't' && !e.ctrlKey && !e.metaKey) {
      e.preventDefault();
      this.tagIn.focus();
    } else if (e.key === '/') {
      e.preventDefault();
      this.search.focus();
      this.search.select();
    } else handled = false;
    if (handled) {
      e.preventDefault();
      e.stopPropagation();
    }
  }

  private select(i: number): void {
    if (i < 0 || i >= this.shown.length) return;
    this.sel = i;
    const top = i * ROW;
    if (top < this.list.scrollTop) this.list.scrollTop = top;
    else if (top + ROW > this.list.scrollTop + this.list.clientHeight) this.list.scrollTop = top + ROW - this.list.clientHeight;
    this.drawRows();
    this.drawDetail();
    const it = this.shown[i];
    // the sample is the thing selected: ribbons run to the plans and tracks made from it
    this.store.select(pathEnt(this.fileOf(it)), 2);
    if (this.autoplay) void this.play(it);
    else void this.buffer(it).then(() => this.drawWave());
    for (const k of [1, 2, 3]) {
      const next = this.shown[i + k];
      if (next) void this.buffer(next).catch(() => undefined);
    }
  }

  // ── tags ────────────────────────────────────────────────────────────

  private async toggleQuick(i: number): Promise<void> {
    const it = this.current();
    const q = this.lib?.quick[i];
    if (!it || !q) return;
    await this.tag(it, [[q, !this.tagsOf(it.id).includes(q)]]);
  }

  private async tag(it: LibItem, changes: [string, boolean][]): Promise<void> {
    try {
      const r = await this.store.api.libraryTag(changes.map(([tag, on]) => ({ id: it.id, tag, on })));
      if (this.lib) {
        for (const [id, ts] of Object.entries(r.tags)) {
          if (ts.length) this.lib.tags[id] = ts;
          else delete this.lib.tags[id];
        }
      }
      this.drawTagFilter();
      this.drawRows();
      this.drawDetail();
    } catch (e) {
      this.store.say(`tag: ${(e as Error).message}`, 'error');
    }
  }

  private async renameQuick(i: number): Promise<void> {
    if (!this.lib) return;
    const now = this.lib.quick[i];
    const name = window.prompt(`Key ${i + 1} tags samples as:`, now);
    if (!name || name === now) return;
    const quick = [...this.lib.quick];
    quick[i] = name;
    try {
      this.lib.quick = (await this.store.api.libraryQuick(quick)).quick;
      this.drawQuick();
    } catch (e) {
      this.store.say(`quick tags: ${(e as Error).message}`, 'error');
    }
  }

  // ── folders ─────────────────────────────────────────────────────────

  private async removeRoot(r: string): Promise<void> {
    try {
      this.set(await this.store.api.libraryRoots({ remove: r }));
    } catch (e) {
      this.store.say(`library: ${(e as Error).message}`, 'error');
    }
  }

  addFolder(): void {
    const shade = el('div', { class: 'modal-shade' });
    const box = el('div', { class: 'modal' });
    const pathIn = el('input', { class: 'input', placeholder: 'a folder of samples (its subfolders are read too)' }) as HTMLInputElement;
    const list = el('div', { class: 'browse-list' });
    const note = el('div', { class: 'hint' });
    const close = () => shade.remove();
    const browse = async (path: string) => {
      try {
        const r = await this.store.api.browse(path);
        pathIn.value = r.path;
        note.textContent = '';
        clear(list);
        if (r.parent) {
          const up = el('div', { class: 'browse-row' }, ['..']);
          up.addEventListener('click', () => void browse(r.parent!));
          list.append(up);
        }
        for (const d of r.dirs) {
          const row = el('div', { class: 'browse-row' });
          row.append(icon('folder', 14), el('span', {}, [d]));
          row.addEventListener('click', () => void browse(`${r.path.replace(/[\\/]$/, '')}/${d}`));
          list.append(row);
        }
      } catch (e) {
        note.textContent = (e as Error).message;
      }
    };
    pathIn.addEventListener('keydown', (e) => {
      e.stopPropagation();
      if (e.key === 'Enter') void browse(pathIn.value);
      if (e.key === 'Escape') close();
    });
    const go = button('Add', async () => {
      go.disabled = true;
      note.textContent = 'reading the folder…';
      try {
        this.set(await this.store.api.libraryRoots({ add: pathIn.value }));
        close();
        this.el.focus();
      } catch (e) {
        note.textContent = (e as Error).message;
        go.disabled = false;
      }
    }, { cls: 'btn primary' });
    box.append(
      el('h2', {}, ['Add a folder of samples']),
      el('p', { class: 'hint' }, [
        'Every audio file in it and its subfolders becomes a sample. Tempo and key are read from the names (LOA_125_F_Bass, KICK_A#0); folders like Kick, Hi Hat, Bass or Loops tell what each one is. Files are never copied or changed.',
      ]),
      el('label', {}, ['Folder']),
      pathIn,
      list,
      note,
      el('div', { class: 'row end' }, [button('Cancel', close), go]),
    );
    shade.append(box);
    shade.addEventListener('click', (e) => e.target === shade && close());
    document.body.append(shade);
    void browse('');
    pathIn.focus();
  }

  // ── listening ───────────────────────────────────────────────────────

  /** The song's audio clock (loop.ts): a sample started at a moment of the
   * song stays there. */
  private audio(): AudioContext {
    return this.looper.audio();
  }

  /** The decoded sample, fetched once; the 48 most recent are kept. */
  private buffer(it: LibItem): Promise<AudioBuffer> {
    const key = `${it.id}|${this.tuneKey()}`;
    const have = this.buffers.get(key);
    if (have) {
      this.buffers.delete(key);
      this.buffers.set(key, have);
      return have;
    }
    const ctx = this.audio();
    const p = fetch(this.url(it))
      .then(async (r) => {
        if (!r.ok) throw new Error((await r.json().catch(() => null))?.error ?? `${r.status} ${r.statusText}`);
        const plan = r.headers.get('x-heihachi-plan');
        if (plan) {
          this.plans.set(key, JSON.parse(plan) as TunePlan);
          if (this.current()?.id === it.id) this.drawDetail();
        }
        return r.arrayBuffer();
      })
      .then((b) => ctx.decodeAudioData(b))
      .then((buf) => {
        this.stats.set(it.id, measure(buf));
        return buf;
      });
    p.catch(() => this.buffers.delete(key));
    this.buffers.set(key, p);
    while (this.buffers.size > 48) this.buffers.delete(this.buffers.keys().next().value!);
    return p;
  }

  private gainOf(id: string): number {
    const s = this.stats.get(id);
    if (!this.levelMatch || !s || s.rms <= 0) return 1;
    const want = 10 ** (TARGET_RMS_DB / 20) / s.rms;
    return Math.min(want, 10 ** (-1 / 20) / Math.max(s.peak, 1e-6), 16);
  }

  async play(it: LibItem, from = 0): Promise<void> {
    let buf: AudioBuffer;
    try {
      buf = await this.buffer(it);
    } catch (e) {
      this.store.say(`${it.name}: ${(e as Error).message}`, 'error');
      return;
    }
    if (this.current()?.id !== it.id) return; // moved on while it loaded
    const ctx = this.audio();
    this.stop();
    const gain = ctx.createGain();
    gain.gain.value = this.gainOf(it.id);
    gain.connect(ctx.destination);
    const src = ctx.createBufferSource();
    src.buffer = buf;
    const loop = it.kind === 'loop';
    src.loop = loop;
    src.connect(gain);
    // on whole frames, as the song is played
    const rate = ctx.sampleRate;
    let at = Math.ceil((ctx.currentTime + 0.005) * rate) / rate;
    const song = from === 0 ? this.looper.songAt(at) : null;
    if (song !== null) {
      // the song is playing: a loop comes in where the song is in it, a
      // one-shot sounds on the next 16th
      if (loop) from = Math.round((song % buf.duration) * rate) / rate;
      else {
        const step = 60 / (this.store.session?.tempo ?? 120) / 4;
        at = Math.round((at + Math.max(0, Math.ceil(song / step - 1e-3) * step - song)) * rate) / rate;
      }
    } else if (loop && from === 0) {
      // with only the sketch playing, a loop starts where the sketch is in it
      from = this.sketch.phase(buf.duration) ?? 0;
    }
    src.start(at, Math.max(0, Math.min(from, buf.duration - 0.001)));
    this.playing = { id: it.id, src, gain, at: at - from, dur: buf.duration, loop };
    src.onended = () => {
      if (this.playing?.src === src) {
        this.playing = null;
        this.drawRows();
      }
    };
    this.drawRows();
    const tick = () => {
      if (!this.playing) return void this.drawWave();
      this.drawWave();
      this.raf = requestAnimationFrame(tick);
    };
    cancelAnimationFrame(this.raf);
    this.raf = requestAnimationFrame(tick);
  }

  stop(): void {
    const p = this.playing;
    if (!p) return;
    this.playing = null;
    const t = p.src.context.currentTime;
    try {
      p.gain.gain.cancelScheduledValues(t);
      p.gain.gain.setTargetAtTime(0, t, 0.004);
      p.src.stop(t + 0.03);
    } catch {
      /* its clock is gone */
    }
    this.drawRows();
  }
}

function measure(buf: AudioBuffer): Stats {
  let peak = 0;
  let sum = 0;
  let n = 0;
  for (let c = 0; c < buf.numberOfChannels; c++) {
    const d = buf.getChannelData(c);
    for (let i = 0; i < d.length; i++) {
      const a = Math.abs(d[i]);
      if (a > peak) peak = a;
      sum += d[i] * d[i];
    }
    n += d.length;
  }
  return { peak, rms: Math.sqrt(sum / Math.max(1, n)) };
}
