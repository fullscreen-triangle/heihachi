/**
 * Examples: reference audio you drop in, mark up, and match your mix to.
 *
 * Drop audio files anywhere on the studio (or Add files). Pick one, drag
 * across its waveform to mark a region and name it ("drums", "kick", "the
 * drums alone"). While it plays, tap K, S, H, C or P to mark a kick, snare,
 * hat, clap or other hit where you hear it; Find hits suggests them for a
 * region, and you keep or delete the suggestions. Match compares a region,
 * or its hits, with a part of your mix and proposes EQ, compression and
 * width, measured before and after; you hear it and decide.
 */

import { el, clear } from '../dom';
import type { Example, ExRegion, MatchReport, Profile } from '../api';
import type { PlanPlayer } from '../plan';
import type { Player } from '../player';
import type { Store } from '../store';
import { button, type Tab } from '../workbench';
import { freeId, posWord, secWord, slugName } from '../editwords';

const RULER = 18;
const WAVE = 130;
const REGIONS = 24;
const HITS = 20;
const HEIGHT = RULER + WAVE + REGIONS + HITS;
const LABELS = ['drums', 'drums alone', 'kick', 'snare', 'hats', 'percussion', 'bass', 'vocal', 'pad', 'lead', 'fx', 'full mix'];
const HIT_KEYS: Record<string, string> = { k: 'kick', s: 'snare', h: 'hat', c: 'clap', p: 'perc' };
const HIT_COLOUR: Record<string, string> = { kick: '#e05a3c', snare: '#e2b53e', hat: '#4fc1ff', clap: '#c586c0', perc: '#89d185' };
const REGION_COLOURS = ['#3b82c4', '#3f9d6b', '#8b6bb8', '#c4823b', '#b84a6b', '#5aa3a3'];

const clock = (t: number) => `${Math.floor(t / 60)}:${(t % 60).toFixed(1).padStart(4, '0')}`;
function parseClock(s: string): number | null {
  const m = s.trim().match(/^(\d+):(\d+(?:\.\d+)?)$/);
  if (m) return Number(m[1]) * 60 + Number(m[2]);
  const n = Number(s.trim().replace(/s$/, ''));
  return Number.isFinite(n) ? n : null;
}

export class ExamplesTab implements Tab {
  readonly id = 'examples';
  readonly title = 'Examples';
  readonly icon = 'reference';
  readonly el = el('div', { class: 'examples' });
  private picker = el('select', { title: 'Example' }) as HTMLSelectElement;
  private info = el('span', { class: 'muted small' });
  private canvas = el('canvas', { class: 'ex-canvas' }) as HTMLCanvasElement;
  private view = el('div', { class: 'ex-view' });
  private details = el('div', { class: 'ex-details' });
  private result = el('div', { class: 'ex-result' });
  private ex: Example | null = null;
  private peaks: { per: number; peaks: [number, number][] } | null = null;
  private buffer: AudioBuffer | null = null;
  private ctx: AudioContext | null = null;
  private src: AudioBufferSourceNode | null = null;
  private playFrom = 0;
  private playAt = 0;
  private loop: [number, number] | null = null;
  private cursor = 0;
  private pxPerSec = 0;
  private left = 0;
  private drag: { x0: number; x1: number } | null = null;
  private sel: { region?: string; hit?: number } = {};
  private saveTimer: number | undefined;
  private raf = 0;
  private unsubs: (() => void)[] = [];

  constructor(private store: Store, private plans: PlanPlayer, private player: Player) {
    const file = el('input', { type: 'file', multiple: 'multiple', accept: 'audio/*,.wav,.mp3,.flac,.ogg,.m4a,.aif,.aiff', style: 'display:none' }) as HTMLInputElement;
    file.addEventListener('change', () => void this.add([...(file.files ?? [])]));
    this.picker.addEventListener('change', () => void this.open(this.picker.value));
    const bar = el('div', { class: 'arr-toolbar' }, [
      button('Add files…', () => file.click(), { cls: 'btn small', icon: 'import', title: 'Add reference audio (or drop files anywhere on the studio)' }),
      file,
      this.picker,
      this.info,
      el('span', { class: 'grow' }),
      button('−', () => this.zoom(1 / 1.5), { cls: 'btn small' }),
      button('+', () => this.zoom(1.5), { cls: 'btn small' }),
      button('Whole file', () => this.fit(), { cls: 'btn small' }),
      button('', () => void this.remove(), { cls: 'icon-btn', icon: 'close', title: 'Remove this example' }),
    ]);
    this.view.append(this.canvas);
    this.el.append(bar, this.view, el('div', { class: 'ex-help muted small' }, [
      'Drag across the waveform to mark a region · click to play from there · while it plays, tap K S H C P to mark a kick, snare, hat, clap or other hit · Space plays or stops · Del removes what is selected',
    ]), this.details, this.result);
    this.el.tabIndex = 0;
    this.el.addEventListener('keydown', (e) => this.key(e));
    this.canvas.addEventListener('mousedown', (e) => {
      if (e.button === 0 && e.offsetY >= RULER && e.offsetY < RULER + WAVE + REGIONS) this.drag = { x0: e.offsetX, x1: e.offsetX };
    });
    this.canvas.addEventListener('mousemove', (e) => {
      if (this.drag && e.buttons & 1) {
        this.drag.x1 = e.offsetX;
        this.draw();
      }
    });
    this.canvas.addEventListener('mouseup', (e) => this.mouseUp(e));
    this.canvas.addEventListener('wheel', (e) => {
      if (!this.pxPerSec) return;
      if (e.ctrlKey) {
        e.preventDefault();
        const at = this.left + e.offsetX / this.pxPerSec;
        this.pxPerSec = Math.min(2000, Math.max(1, this.pxPerSec * (e.deltaY < 0 ? 1.25 : 0.8)));
        this.left = Math.max(0, at - e.offsetX / this.pxPerSec);
        this.draw();
      } else if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
        e.preventDefault();
        this.left = Math.max(0, this.left + (e.deltaX || e.deltaY) / this.pxPerSec);
        this.draw();
      }
    }, { passive: false });
    new ResizeObserver(() => (this.pxPerSec ? this.draw() : this.fit())).observe(this.view);
    this.unsubs.push(store.on('examples', () => this.drawPicker()), store.on('session', () => this.drawDetails()));
    this.drawPicker();
    this.drawDetails();
  }

  // ── files ───────────────────────────────────────────────────────────

  /** Add dropped or chosen files, then open the last one. */
  async add(files: File[]): Promise<void> {
    let last: Example | null = null;
    for (const f of files) {
      this.info.textContent = `adding ${f.name}…`;
      try {
        last = await this.store.api.addExample(f);
        this.store.say(`example added: ${f.name} (${last.seconds.toFixed(1)} s)`);
      } catch (e) {
        this.store.say(`could not add ${f.name}: ${(e as Error).message}`, 'error');
      }
    }
    await this.store.loadExamples();
    if (last) await this.open(last.slug);
    else this.info.textContent = '';
  }

  private drawPicker() {
    const cur = this.ex?.slug;
    clear(this.picker);
    if (!this.store.examples.length) this.picker.append(el('option', { value: '' }, ['no examples yet: drop audio files here']));
    for (const e of this.store.examples) {
      const o = el('option', { value: e.slug }, [`${e.name} · ${e.regions.length} region${e.regions.length === 1 ? '' : 's'} · ${e.hits.filter((h) => !h.suggested).length} hits`]) as HTMLOptionElement;
      o.selected = e.slug === cur;
      this.picker.append(o);
    }
    if (!this.ex && this.store.examples.length) void this.open(this.store.examples[0].slug);
  }

  async open(slug: string): Promise<void> {
    const ex = this.store.examples.find((e) => e.slug === slug);
    if (!ex) return;
    this.stop();
    this.ex = structuredClone(ex);
    this.sel = {};
    this.peaks = null;
    this.buffer = null;
    this.cursor = 0;
    this.result.replaceChildren();
    this.store.exampleSel = { slug };
    this.info.textContent = `${ex.seconds.toFixed(1)} s · ${(ex.sample_rate / 1000).toFixed(1)} kHz`;
    this.fit();
    this.drawDetails();
    this.peaks = await this.store.api.examplePeaks(slug).catch(() => null);
    this.draw();
    try {
      const res = await fetch(this.store.api.media(`/media/example/${slug}`));
      this.ctx ??= new AudioContext();
      this.buffer = await this.ctx.decodeAudioData(await res.arrayBuffer());
    } catch (e) {
      this.store.say(`example audio: ${(e as Error).message}`, 'warn');
    }
  }

  private async remove() {
    if (!this.ex || !confirm(`Remove ${this.ex.name} and its marks from the project?`)) return;
    await this.store.api.deleteExample(this.ex.slug);
    this.ex = null;
    this.stop();
    await this.store.loadExamples();
    this.drawDetails();
    this.draw();
  }

  /** Save the marks now (before anything reads them from the kernel). */
  private async flush(): Promise<void> {
    clearTimeout(this.saveTimer);
    const ex = this.ex;
    if (!ex) return;
    const saved = await this.store.api.saveExampleNotes(ex.slug, ex.regions, ex.hits);
    const i = this.store.examples.findIndex((e) => e.slug === saved.slug);
    if (i >= 0) this.store.examples[i] = saved;
  }

  /** Save the marks a moment after the last change. */
  private changed() {
    this.draw();
    this.drawDetails();
    clearTimeout(this.saveTimer);
    const ex = this.ex;
    if (!ex) return;
    this.saveTimer = window.setTimeout(() => {
      void this.store.api.saveExampleNotes(ex.slug, ex.regions, ex.hits).then((saved) => {
        const i = this.store.examples.findIndex((e) => e.slug === saved.slug);
        if (i >= 0) this.store.examples[i] = saved;
        this.drawPicker();
      });
    }, 400);
  }

  // ── playing ─────────────────────────────────────────────────────────

  private position(): number {
    if (!this.src || !this.ctx) return this.cursor;
    const t = this.playFrom + (this.ctx.currentTime - this.playAt);
    if (this.loop) {
      const [a, b] = this.loop;
      return a + ((t - a) % (b - a));
    }
    return t;
  }

  private play(from: number, loop: [number, number] | null = null) {
    if (!this.buffer || !this.ctx) {
      this.store.say('the example is still loading', 'warn');
      return;
    }
    this.stop();
    this.plans.stop();
    this.player.pause();
    void this.ctx.resume();
    const src = this.ctx.createBufferSource();
    src.buffer = this.buffer;
    src.connect(this.ctx.destination);
    if (loop) {
      src.loop = true;
      src.loopStart = loop[0];
      src.loopEnd = loop[1];
    }
    src.start(0, Math.max(0, from));
    src.onended = () => {
      if (this.src === src) this.stop();
    };
    this.src = src;
    this.loop = loop;
    this.playFrom = from;
    this.playAt = this.ctx.currentTime;
    const tick = () => {
      this.cursor = this.position();
      this.draw();
      if (this.src) this.raf = requestAnimationFrame(tick);
    };
    this.raf = requestAnimationFrame(tick);
  }

  stop(): void {
    if (this.src) {
      this.cursor = this.position();
      this.src.onended = null;
      try {
        this.src.stop();
      } catch {
        /* not started */
      }
      this.src = null;
    }
    cancelAnimationFrame(this.raf);
    this.draw();
  }

  // ── marking ─────────────────────────────────────────────────────────

  private secAt(x: number) {
    return this.left + x / this.pxPerSec;
  }

  private mouseUp(e: MouseEvent) {
    const d = this.drag;
    this.drag = null;
    this.el.focus();
    if (!this.ex || !this.pxPerSec) return;
    if (d && Math.abs(d.x1 - d.x0) > 6) {
      const a = Math.max(0, this.secAt(Math.min(d.x0, d.x1)));
      const b = Math.min(this.ex.seconds, this.secAt(Math.max(d.x0, d.x1)));
      const r: ExRegion = { id: `r${Date.now().toString(36)}`, start: a, end: b, label: 'drums', alone: false, note: '' };
      this.ex.regions.push(r);
      this.sel = { region: r.id };
      this.changed();
      setTimeout(() => (this.details.querySelector('.ex-label') as HTMLInputElement | null)?.select(), 0);
      return;
    }
    const t = this.secAt(e.offsetX);
    if (e.offsetY >= RULER + WAVE + REGIONS) {
      // a hit marker near the click
      const i = this.ex.hits.findIndex((h) => Math.abs((h.t - this.left) * this.pxPerSec - e.offsetX) < 5);
      this.sel = i >= 0 ? { hit: i } : {};
      this.drawDetails();
      this.draw();
      return;
    }
    if (e.offsetY >= RULER + WAVE) {
      const r = [...this.ex.regions].reverse().find((x) => t >= x.start && t < x.end);
      this.sel = r ? { region: r.id } : {};
      this.store.exampleSel = { slug: this.ex.slug, region: r?.id };
      this.drawDetails();
      this.draw();
      return;
    }
    this.cursor = t;
    this.play(t);
  }

  private key(e: KeyboardEvent) {
    if ((e.target as HTMLElement).closest('input, textarea, select')) return;
    if (!this.ex) return;
    const k = e.key.toLowerCase();
    if (e.key === ' ') {
      e.preventDefault();
      e.stopPropagation();
      if (this.src) this.stop();
      else this.play(this.cursor);
    } else if (HIT_KEYS[k] && !e.ctrlKey && !e.metaKey) {
      e.preventDefault();
      e.stopPropagation();
      const t = this.position();
      this.ex.hits.push({ t, label: HIT_KEYS[k], suggested: false });
      this.ex.hits.sort((a, b) => a.t - b.t);
      this.changed();
    } else if (e.key === 'Delete' || e.key === 'Backspace') {
      e.preventDefault();
      if (this.sel.hit !== undefined) this.ex.hits.splice(this.sel.hit, 1);
      else if (this.sel.region) this.ex.regions = this.ex.regions.filter((r) => r.id !== this.sel.region);
      this.sel = {};
      this.changed();
    } else if (e.key === 'Escape') {
      this.sel = {};
      this.drawDetails();
      this.draw();
    }
  }

  private region(): ExRegion | undefined {
    return this.ex?.regions.find((r) => r.id === this.sel.region);
  }

  private async findHits(r: ExRegion) {
    if (!this.ex) return;
    await this.flush();
    const found = await this.store.api.exampleHits(this.ex.slug, r.start, r.end);
    // suggestions replace earlier suggestions in the region; kept hits stay
    this.ex.hits = this.ex.hits.filter((h) => !(h.suggested && h.t >= r.start && h.t < r.end)).concat(found);
    this.ex.hits.sort((a, b) => a.t - b.t);
    this.store.say(`suggested ${found.length} hits in "${r.label}": ${['kick', 'snare', 'hat'].map((l) => `${found.filter((h) => h.label === l).length} ${l}`).join(', ')}`);
    this.changed();
  }

  // ── the panel under the waveform ────────────────────────────────────

  private drawDetails() {
    clear(this.details);
    const ex = this.ex;
    if (!ex) {
      this.details.append(el('div', { class: 'hint pad' }, ['Drop a reference track (WAV, MP3, FLAC, OGG, M4A) anywhere on the studio, then mark its regions and hits here.']));
      return;
    }
    const counts = new Map<string, number>();
    for (const h of ex.hits.filter((x) => !x.suggested)) counts.set(h.label, (counts.get(h.label) ?? 0) + 1);
    const suggested = ex.hits.filter((h) => h.suggested).length;
    this.details.append(
      el('div', { class: 'ex-row' }, [
        el('span', { class: 'muted' }, ['hits:']),
        ...(counts.size ? [...counts].map(([l, n]) => el('span', { class: 'tag', style: `border-left:3px solid ${HIT_COLOUR[l] ?? '#999'}` }, [`${n} ${l}`])) : [el('span', { class: 'muted' }, ['none marked'])]),
        ...(suggested
          ? [
              el('span', { class: 'tag dim' }, [`${suggested} suggested`]),
              button('Keep suggestions', () => {
                ex.hits.forEach((h) => (h.suggested = false));
                this.changed();
              }, { cls: 'btn tiny' }),
              button('Drop suggestions', () => {
                ex.hits = ex.hits.filter((h) => !h.suggested);
                this.changed();
              }, { cls: 'btn tiny' }),
            ]
          : []),
      ]),
    );
    if (this.sel.hit !== undefined && ex.hits[this.sel.hit]) {
      const h = ex.hits[this.sel.hit];
      const lab = el('select', {}) as HTMLSelectElement;
      for (const l of new Set([...Object.values(HIT_KEYS), h.label])) lab.append(el('option', { value: l }, [l]));
      lab.value = h.label;
      lab.addEventListener('change', () => {
        h.label = lab.value;
        h.suggested = false;
        this.changed();
      });
      this.details.append(el('div', { class: 'ex-row' }, [`hit at ${clock(h.t)}`, lab, button('Remove', () => {
        ex.hits.splice(this.sel.hit!, 1);
        this.sel = {};
        this.changed();
      }, { cls: 'btn tiny' }), button('Sample this hit', () => void this.sampleHit(h), { cls: 'btn tiny', icon: 'cut', title: 'Cut this hit (up to the next one) into samples/ and place it on a new track at the playhead' })]));
    }
    const r = this.region();
    if (!r) {
      if (ex.regions.length) this.details.append(el('div', { class: 'muted small' }, ['Click a region (the coloured band under the waveform) to name it, play it, find its hits or match it.']));
      return;
    }
    const label = el('input', { class: 'input ex-label', value: r.label, list: 'ex-labels', title: 'What this is' }) as HTMLInputElement;
    const list = el('datalist', { id: 'ex-labels' }, LABELS.map((l) => el('option', { value: l })));
    label.addEventListener('input', () => {
      r.label = label.value;
      if (/alone/.test(r.label)) r.alone = true;
      this.changed();
    });
    const alone = el('input', { type: 'checkbox' }) as HTMLInputElement;
    alone.checked = !!r.alone;
    alone.addEventListener('change', () => {
      r.alone = alone.checked;
      this.changed();
    });
    const note = el('input', { class: 'input', value: r.note ?? '', placeholder: 'a note: what you like about it' }) as HTMLInputElement;
    note.addEventListener('input', () => {
      r.note = note.value;
      this.changed();
    });
    this.details.append(
      el('div', { class: 'ex-row' }, [
        el('span', { class: 'muted' }, [`${clock(r.start)}–${clock(r.end)}`]),
        label,
        list,
        el('label', { class: 'as-allow', title: 'The part plays on its own here, so its sound can be measured cleanly' }, [alone, 'plays alone here']),
      ]),
      el('div', { class: 'ex-row' }, [note]),
      el('div', { class: 'ex-row' }, [
        button('Play loop', () => this.play(r.start, [r.start, r.end]), { cls: 'btn small', icon: 'play' }),
        button('Find hits', () => void this.findHits(r), { cls: 'btn small', title: 'Suggest kick, snare and hat hits in this region' }),
        button('Match my mix to this…', () => this.matchForm(r), { cls: 'btn small primary' }),
        button('Make samples…', () => this.sampleForm(r), { cls: 'btn small', icon: 'cut', title: 'Cut this region into a sample, or slice it by its hits or by beats' }),
        el('span', { class: 'grow' }),
        button('Delete region', () => {
          ex.regions = ex.regions.filter((x) => x.id !== r.id);
          this.sel = {};
          this.changed();
        }, { cls: 'btn tiny' }),
      ]),
    );
  }

  // ── samples: edit-script lines the kernel runs ──────────────────────

  /** Run sample lines as a script of their own, then say what they made. */
  private async runSamples(lines: string[], title: string): Promise<boolean> {
    try {
      await this.flush();
      const run = await this.store.api.runEdit(lines.join('\n'), title);
      this.store.session = run.session;
      this.store.emit('session');
      void this.store.loadTree();
      this.store.say(`${run.file}: ${run.done.join('; ')}`);
      return true;
    } catch (e) {
      this.store.say(`samples: ${(e as Error).message}`, 'error');
      return false;
    }
  }

  /** Where new sample tracks start: the playhead, on the beat. */
  private placeWord(): string {
    const s = this.store.session!;
    const bf = ((4 * 60) / s.tempo) * s.sample_rate;
    const beat = bf / 4;
    return posWord(Math.round(Math.round((this.store.playhead * s.sample_rate) / beat) * beat), bf);
  }

  private async sampleHit(h: Example['hits'][number]) {
    const ex = this.ex;
    const s = this.store.session;
    if (!ex || !s) return;
    // the kernel counts marked hits of the label in time order (all of them when none is marked)
    const marked = ex.hits.filter((x) => x.label === h.label && !x.suggested);
    const pool = (marked.length ? marked : ex.hits.filter((x) => x.label === h.label)).sort((a, b) => a.t - b.t);
    const n = pool.indexOf(h) + 1;
    if (n < 1) return void this.store.say('keep the suggested hits first (Keep suggestions), then sample one', 'warn');
    const name = slugName(`${ex.slug}-${h.label}-${n}`);
    const id = freeId(name, s.tracks.map((t) => t.id));
    await this.runSamples([`sample ${name} = example ${ex.slug} hit ${h.label} ${n}`, `track ${id} = sample ${name} at ${this.placeWord()}`], `sample ${h.label} from ${ex.slug}`);
  }

  private sampleForm(r: ExRegion) {
    const s = this.store.session;
    const ex = this.ex;
    if (!s || !ex) return;
    clear(this.result);
    const name = el('input', { class: 'input narrow', value: slugName(`${ex.slug}-${r.label}`) }) as HTMLInputElement;
    const how = el('select', {}) as HTMLSelectElement;
    how.append(el('option', { value: 'one' }, ['one sample, the whole region']));
    const inRegion = ex.hits.filter((h) => h.t >= r.start && h.t < r.end);
    const labels = [...new Set(inRegion.map((h) => h.label))];
    how.append(el('option', { value: 'hits' }, [inRegion.length ? `slices at its ${inRegion.length} hits` : 'slices at the onsets the kernel finds']));
    for (const l of labels) how.append(el('option', { value: `hits ${l}` }, [`slices at its ${l} hits`]));
    how.append(el('option', { value: 'every 1 beat' }, ['slices every beat (session tempo)']), el('option', { value: 'every 1 bar' }, ['slices every bar']));
    const place = el('input', { type: 'checkbox' }) as HTMLInputElement;
    place.checked = true;
    const script = el('pre', { class: 'ex-script' });
    const lines = () => {
      const n = slugName(name.value);
      const range = `example ${ex.slug} ${secWord(r.start)} to ${secWord(r.end)}`;
      if (how.value === 'one') {
        const out = [`sample ${n} = ${range}`];
        if (place.checked) out.push(`track ${freeId(n, s.tracks.map((t) => t.id))} = sample ${n} at ${this.placeWord()}`);
        return out;
      }
      const by = how.value.startsWith('hits') ? `by ${how.value}` : how.value;
      return [`slice ${n} = ${range} ${by}`];
    };
    const show = () => {
      place.disabled = how.value !== 'one';
      script.textContent = lines().join('\n');
    };
    for (const x of [name, how, place]) x.addEventListener('input', show);
    how.addEventListener('change', show);
    show();
    const go = button('Cut', async () => {
      go.setAttribute('disabled', '');
      const ok = await this.runSamples(lines(), `samples from ${ex.slug} ${r.label}`);
      go.removeAttribute('disabled');
      if (ok && how.value !== 'one') this.store.say('the slices are in samples/: place one with `track <id> = sample <name>-1 at bar N` (or ask the assistant)');
    }, { cls: 'btn small primary', icon: 'cut' });
    this.result.append(
      el('div', { class: 'ex-match' }, [
        el('div', { class: 'ex-row' }, [el('b', {}, ['Samples']), 'name', name, how, el('label', { class: 'as-allow', title: 'Place the sample on a new track at the playhead' }, [place, 'place at the playhead']), go]),
        el('div', { class: 'muted small' }, ['This edit script runs; it is kept in edits/ so the same samples can be cut again, byte for byte:']),
        script,
      ]),
    );
  }

  // ── matching ────────────────────────────────────────────────────────

  private matchForm(r: ExRegion) {
    const s = this.store.session;
    const ex = this.ex;
    if (!s || !ex) return;
    clear(this.result);
    const target = el('select', {}) as HTMLSelectElement;
    target.append(el('option', { value: 'master' }, ['the whole mix (master)']));
    for (const b of s.buses) target.append(el('option', { value: `bus:${b.id}` }, [`bus ${b.name}`]));
    for (const t of s.tracks) target.append(el('option', { value: `track:${t.id}` }, [t.name]));
    const p = this.store.pointer;
    const guess = p?.tracks?.length === 1 ? `track:${p.tracks[0]}` : /drum|kick|snare|hat|perc/.test(r.label) ? 'bus:drums' : /bass/.test(r.label) ? 'bus:bass' : 'master';
    target.value = [...target.options].some((o) => o.value === guess) ? guess : 'master';
    const from = el('input', { class: 'input narrow', value: clock(p?.start ?? 0) }) as HTMLInputElement;
    const to = el('input', { class: 'input narrow', value: clock(p?.end ?? 8) }) as HTMLInputElement;
    const where = () => {
      // where the target sounds first, when nothing is pointed at
      if (p?.start !== undefined) return;
      const rate = s.sample_rate;
      const tracks = target.value.startsWith('track:') ? s.tracks.filter((t) => `track:${t.id}` === target.value) : target.value.startsWith('bus:') ? s.tracks.filter((t) => `bus:${t.bus}` === target.value) : s.tracks;
      const starts = tracks.flatMap((t) => (t.clips?.length ? t.clips : [{ start: t.offset, source: 0, length: t.frames }]).map((c) => c.start / rate));
      const a = starts.length ? Math.min(...starts) + 4 : 0;
      from.value = clock(a);
      to.value = clock(a + Math.min(8, r.end - r.start || 8));
    };
    target.addEventListener('change', where);
    where();
    const by = el('select', {}) as HTMLSelectElement;
    by.append(el('option', { value: '*' }, [`the whole region "${r.label}"`]));
    const labels = [...new Set(ex.hits.filter((h) => !h.suggested && h.t >= r.start && h.t < r.end).map((h) => h.label))];
    for (const l of labels) by.append(el('option', { value: l }, [`its ${l} hits`]));
    const go = button('Measure and propose', () => void run(), { cls: 'btn small primary' });
    const run = async () => {
      const a = parseClock(from.value);
      const b = parseClock(to.value);
      if (a === null || b === null || b <= a) {
        this.store.say('match: write the part of your mix as m:ss to m:ss', 'warn');
        return;
      }
      go.setAttribute('disabled', '');
      go.textContent = 'rendering and measuring…';
      try {
        await this.flush();
        const rep = await this.store.api.match({ example: ex.slug, region: r.id, hits: by.value === '*' ? undefined : by.value, target: target.value, from: a, to: b });
        this.showResult(rep);
      } catch (e) {
        this.result.append(el('div', { class: 'hint pad bad' }, [(e as Error).message]));
      } finally {
        go.removeAttribute('disabled');
        go.textContent = 'Measure and propose';
      }
    };
    this.result.append(
      el('div', { class: 'ex-match' }, [
        el('div', { class: 'ex-row' }, [el('b', {}, ['Match']), target, 'from', from, 'to', to, 'by', by, go]),
        el('div', { class: 'muted small' }, [
          r.alone
            ? 'This region has the part on its own, so its sound is measured cleanly.'
            : labels.length
              ? 'In a full mix, comparing by hits reads the moments the drums dominate.'
              : 'This region is a full mix: its shape is the whole mix’s. Mark hits (tap K S H while it plays, or Find hits) to compare the drums more closely.',
        ]),
      ]),
    );
  }

  private showResult(rep: MatchReport) {
    const box = el('div', { class: 'ex-match' });
    const chart = el('canvas', { class: 'ex-chart' }) as HTMLCanvasElement;
    const f1 = (x: number) => x.toFixed(1);
    const effect = (op: { effect?: { type: string; [k: string]: unknown } }) => {
      const e = op.effect;
      if (!e) return '';
      if (e.type === 'eq') {
        const parts: string[] = [];
        if (Number(e.hp_hz) > 0) parts.push(`high-pass ${e.hp_hz} Hz`);
        if (Number(e.low_db)) parts.push(`low ${Number(e.low_db) > 0 ? '+' : ''}${e.low_db} dB @ ${e.low_hz} Hz`);
        if (Number(e.mid_db)) parts.push(`${Number(e.mid_db) > 0 ? '+' : ''}${e.mid_db} dB @ ${e.mid_hz} Hz (Q ${e.mid_q})`);
        if (Number(e.high_db)) parts.push(`high ${Number(e.high_db) > 0 ? '+' : ''}${e.high_db} dB @ ${e.high_hz} Hz`);
        return `EQ: ${parts.join(', ')}`;
      }
      if (e.type === 'compressor') return `compressor: ${e.ratio}:1 from ${e.threshold_db} dB, attack ${e.attack_ms} ms, release ${e.release_ms} ms, makeup ${e.makeup_db} dB`;
      if (e.type === 'width') return `width ×${e.width}${Number(e.mono_below_hz) > 0 ? `, mono below ${e.mono_below_hz} Hz` : ''}`;
      return e.type;
    };
    const row = (name: string, f: (p: Profile) => string) =>
      el('tr', {}, [el('td', { class: 'muted' }, [name]), el('td', {}, [f(rep.reference)]), el('td', {}, [f(rep.before)]), el('td', {}, [f(rep.after)])]);
    const apply = button('Apply to the mix', () => void this.apply(rep), { cls: 'btn small primary', title: 'Add these inserts to the session' });
    if (!rep.ops.length) apply.setAttribute('disabled', '');
    box.append(
      el('div', { class: 'ex-row' }, [
        el('b', {}, [`${rep.target} against ${rep.what}`]),
        el('span', { class: 'grow' }),
        el('span', {}, [`shape distance ${f1(rep.distance_before)} dB → ${f1(rep.distance_after)} dB`]),
      ]),
      chart,
      el('div', { class: 'ex-legend small' }, [
        el('span', { style: 'color:#e2b53e' }, ['━ reference']),
        el('span', { style: 'color:#9a9a9a' }, ['━ yours']),
        el('span', { style: 'color:#89d185' }, ['━ yours with the proposal']),
      ]),
      el('table', { class: 'grid as-table' }, [
        el('tr', {}, [el('th', {}, ['']), el('th', {}, ['reference']), el('th', {}, ['yours']), el('th', {}, ['proposal'])]),
        row('crest', (p) => `${f1(p.crest_db)} dB`),
        row('width', (p) => p.width.toFixed(3)),
        row('centroid', (p) => `${Math.round(p.centroid_hz)} Hz`),
      ]),
      el('ul', { class: 'small' }, [
        ...rep.ops.map((o) => el('li', {}, [effect(o as unknown as { effect: { type: string } })])),
        ...rep.notes.map((n) => el('li', { class: 'muted' }, [n])),
      ]),
      el('div', { class: 'ex-row' }, [
        button('Hear it: reference → yours → proposal → whole mix', () => void this.plans.play(rep.audition), { cls: 'btn small', icon: 'play' }),
        apply,
      ]),
    );
    this.result.replaceChildren(box);
    requestAnimationFrame(() => this.chart(chart, rep));
  }

  private chart(c: HTMLCanvasElement, rep: MatchReport) {
    const w = c.clientWidth || 600;
    const h = 150;
    const dpr = window.devicePixelRatio || 1;
    c.width = w * dpr;
    c.height = h * dpr;
    c.style.height = `${h}px`;
    const g = c.getContext('2d')!;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.fillStyle = '#1a1a1a';
    g.fillRect(0, 0, w, h);
    const lo = -45;
    const hi = 0;
    const x = (i: number) => 30 + (i / (rep.bands.length - 1)) * (w - 40);
    const y = (db: number) => 8 + ((hi - Math.max(lo, Math.min(hi, db))) / (hi - lo)) * (h - 26);
    g.font = '10px system-ui';
    g.fillStyle = '#777';
    for (const db of [0, -15, -30, -45]) g.fillText(String(db), 2, y(db) + 3);
    rep.bands.forEach((f, i) => {
      if ([50, 100, 250, 500, 1000, 2500, 5000, 10000].includes(f)) g.fillText(f >= 1000 ? `${f / 1000}k` : String(f), x(i) - 8, h - 4);
    });
    const line = (p: Profile, col: string) => {
      g.strokeStyle = col;
      g.lineWidth = 2;
      g.beginPath();
      p.bands.forEach((v, i) => (i ? g.lineTo(x(i), y(v)) : g.moveTo(x(i), y(v))));
      g.stroke();
    };
    line(rep.before, '#9a9a9a');
    line(rep.after, '#89d185');
    line(rep.reference, '#e2b53e');
  }

  private async apply(rep: MatchReport) {
    const script = rep.edit.join('\n');
    if (!confirm(`Run this edit?\n\n${script}`)) return;
    try {
      const run = await this.store.api.runEdit(script, `match ${rep.target.replace(':', ' ')} to ${rep.example}`);
      this.store.session = run.session;
      this.store.emit('session');
      this.store.say(`ran ${run.file}: ${run.done.join('; ')}; render (F5) to hear the whole song`);
    } catch (e) {
      this.store.say(`apply: ${(e as Error).message}`, 'error');
    }
  }

  // ── drawing ─────────────────────────────────────────────────────────

  private zoom(f: number) {
    if (!this.pxPerSec) return;
    this.pxPerSec = Math.min(2000, Math.max(1, this.pxPerSec * f));
    this.draw();
  }

  private fit() {
    const w = this.view.clientWidth;
    if (!w || !this.ex) return;
    this.pxPerSec = Math.max(1, (w - 8) / Math.max(1, this.ex.seconds));
    this.left = 0;
    this.draw();
  }

  private draw() {
    const w = this.view.clientWidth || 600;
    const dpr = window.devicePixelRatio || 1;
    this.canvas.width = w * dpr;
    this.canvas.height = HEIGHT * dpr;
    this.canvas.style.width = `${w}px`;
    this.canvas.style.height = `${HEIGHT}px`;
    const g = this.canvas.getContext('2d')!;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.fillStyle = '#1e1e1e';
    g.fillRect(0, 0, w, HEIGHT);
    const ex = this.ex;
    if (!ex || !this.pxPerSec) return;
    const x = (t: number) => (t - this.left) * this.pxPerSec;
    g.font = '10px system-ui';
    // seconds
    let step = 1;
    while (step * this.pxPerSec < 50) step *= 2;
    for (let t = Math.floor(this.left / step) * step; x(t) < w; t += step) {
      g.fillStyle = '#9d9d9d';
      g.fillText(clock(t).replace(/\.0$/, ''), x(t) + 2, 12);
      g.fillStyle = '#2a2a2a';
      g.fillRect(x(t), RULER, 1, HEIGHT - RULER);
    }
    // waveform
    g.fillStyle = '#181818';
    g.fillRect(0, RULER, w, WAVE);
    if (this.peaks) {
      const per = this.peaks.per / ex.sample_rate;
      const mid = RULER + WAVE / 2;
      g.fillStyle = '#6f9fd1';
      for (let px = 0; px < w; px++) {
        const t0 = this.left + px / this.pxPerSec;
        const i0 = Math.floor(t0 / per);
        const i1 = Math.max(i0 + 1, Math.floor((t0 + 1 / this.pxPerSec) / per));
        let lo = 0;
        let hi = 0;
        for (let k = Math.max(0, i0); k < i1 && k < this.peaks.peaks.length; k++) {
          lo = Math.min(lo, this.peaks.peaks[k][0]);
          hi = Math.max(hi, this.peaks.peaks[k][1]);
        }
        g.fillRect(px, mid - hi * (WAVE / 2 - 4), 1, Math.max(1, (hi - lo) * (WAVE / 2 - 4)));
      }
    }
    // regions
    ex.regions.forEach((r, i) => {
      const a = x(r.start);
      const b = x(r.end);
      const col = REGION_COLOURS[i % REGION_COLOURS.length];
      g.fillStyle = col + '22';
      g.fillRect(a, RULER, b - a, WAVE);
      g.fillStyle = col + (this.sel.region === r.id ? 'ff' : 'aa');
      g.fillRect(a, RULER + WAVE + 2, b - a, REGIONS - 4);
      if (this.sel.region === r.id) {
        g.strokeStyle = '#fff';
        g.strokeRect(a + 0.5, RULER + WAVE + 2.5, b - a - 1, REGIONS - 5);
      }
      g.save();
      g.beginPath();
      g.rect(a, RULER + WAVE, b - a, REGIONS);
      g.clip();
      g.fillStyle = '#fff';
      g.fillText(`${r.label}${r.alone ? ' (alone)' : ''}`, a + 4, RULER + WAVE + 15);
      g.restore();
    });
    // hits
    const top = RULER + WAVE + REGIONS;
    ex.hits.forEach((h, i) => {
      const px = x(h.t);
      if (px < -4 || px > w + 4) return;
      const col = HIT_COLOUR[h.label] ?? '#cccccc';
      g.globalAlpha = h.suggested ? 0.45 : 1;
      g.fillStyle = col;
      g.fillRect(px - 1, top + 2, 2, HITS - 4);
      g.fillRect(px - 1, RULER, 1, WAVE);
      if (this.sel.hit === i) {
        g.strokeStyle = '#fff';
        g.strokeRect(px - 3.5, top + 1.5, 7, HITS - 3);
      }
      g.globalAlpha = 1;
    });
    // a drag in progress
    if (this.drag) {
      g.fillStyle = 'rgba(120,180,255,0.18)';
      g.fillRect(Math.min(this.drag.x0, this.drag.x1), RULER, Math.abs(this.drag.x1 - this.drag.x0), WAVE + REGIONS);
    }
    // the cursor
    g.fillStyle = '#ffffff';
    g.fillRect(x(this.cursor), RULER, 1, HEIGHT - RULER);
  }

  onShow(): void {
    if (!this.pxPerSec) this.fit();
    else this.draw();
  }

  dispose(): void {
    this.stop();
    this.unsubs.forEach((u) => u());
  }
}
