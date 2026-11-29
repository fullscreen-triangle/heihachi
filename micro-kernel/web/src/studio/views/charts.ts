/**
 * Charts: spectacular's linked views over a render.
 *
 * Every render writes a frame table: one row per 100 ms of the master, with
 * its loudness, level, spectrum, stereo correlation, each bus's level, and
 * which bus dominated. Brushing any view filters all the others; brushing
 * time also moves the transport there, so what is selected can be heard.
 * A second view lays out the render history, one row per revision.
 */

import { mount, type Handle } from '@spectacular/viz';
import { el, clear } from '../dom';
import type { Player } from '../player';
import type { Store } from '../store';
import { button, type Tab } from '../workbench';

type Columns = Record<string, number[] | string[]>;

export class ChartsTab implements Tab {
  readonly id = 'charts';
  readonly title = 'Charts';
  readonly icon = 'charts';
  readonly el = el('div', { class: 'charts' });
  private host = el('div', { class: 'charts-host' });
  private bar = el('div', { class: 'charts-bar' });
  private status = el('span', { class: 'muted' });
  private handle: Handle | null = null;
  private mode: 'frames' | 'history' = 'frames';
  private revision: string | null = null;
  private columns: Columns | null = null;
  private unsubs: (() => void)[] = [];

  constructor(private store: Store, private player: Player) {
    this.el.append(this.bar, this.host);
    this.unsubs.push(store.on('renders', () => {
      if (!this.revision || this.mode === 'history') void this.show();
      this.drawBar();
    }));
    this.drawBar();
    void this.show();
  }

  private drawBar() {
    clear(this.bar);
    const sel = el('select', { title: 'Revision' }) as HTMLSelectElement;
    for (const r of this.store.renders) {
      const o = el('option', { value: r.revision }, [r.revision]) as HTMLOptionElement;
      o.selected = r.revision === this.revision;
      sel.append(o);
    }
    sel.addEventListener('change', () => {
      this.revision = sel.value;
      this.mode = 'frames';
      void this.show();
    });
    const tab = (m: 'frames' | 'history', label: string) =>
      button(label, () => {
        this.mode = m;
        void this.show();
        this.drawBar();
      }, { cls: `btn small${this.mode === m ? ' primary' : ''}` });
    this.bar.append(
      tab('frames', 'One render, every 100 ms'),
      tab('history', 'Every render'),
      this.mode === 'frames' ? sel : el('span'),
      el('span', { class: 'grow' }),
      this.status,
      button('Play selection', () => this.playSelection(), { cls: 'btn small', icon: 'play', title: 'Play from the start of the selected rows' }),
      button('Export SVG', () => this.exportSvg(), { cls: 'btn small' }),
    );
  }

  private async show() {
    this.handle?.destroy();
    this.handle = null;
    clear(this.host);
    if (!this.store.renders.length) {
      this.host.append(el('div', { class: 'hint pad' }, ['Nothing rendered yet. Render (F5) and the charts appear here.']));
      return;
    }
    try {
      if (this.mode === 'history') await this.showHistory();
      else await this.showFrames();
    } catch (e) {
      const problems = (e as { problems?: { path: string; message: string }[] }).problems;
      this.host.append(
        el('div', { class: 'hint pad bad' }, [
          `spectacular could not draw this: ${(e as Error).message}`,
          ...(problems ?? []).map((p) => el('div', {}, [`${p.path}: ${p.message}`])),
        ]),
      );
    }
  }

  private async showFrames() {
    this.revision ??= this.store.renders[0].revision;
    const raw = await this.store.api.frames(this.revision);
    const ref = this.store.session?.reference ? await this.store.api.referenceFrames().catch(() => null) : null;
    const base = ['t', 'bar', 'momentary', 'short_term', 'rms_db', 'peak_db', 'centroid', 'correlation'] as const;
    const fields: Record<string, { type: 'quantitative' | 'nominal'; title: string }> = {
      t: { type: 'quantitative', title: 'time in the song (s)' },
      bar: { type: 'quantitative', title: 'bar' },
      momentary: { type: 'quantitative', title: 'momentary loudness (LUFS, floored at the −70 gate)' },
      short_term: { type: 'quantitative', title: 'short-term loudness (LUFS)' },
      rms_db: { type: 'quantitative', title: 'RMS (dBFS)' },
      peak_db: { type: 'quantitative', title: 'sample peak (dBFS)' },
      centroid: { type: 'quantitative', title: 'spectral centroid (Hz)' },
      correlation: { type: 'quantitative', title: 'stereo correlation' },
      source: { type: 'nominal', title: 'source' },
      dominant: { type: 'nominal', title: 'loudest bus (render) or reference' },
    };
    const cols: Columns = { source: [], dominant: [] };
    for (const k of base) cols[k] = [];
    const add = (f: Record<string, unknown>, source: string, offset: number) => {
      const t = f.t as number[];
      const rms = f.rms_db as number[];
      const dom = (f.dominant as string[] | undefined) ?? [];
      for (let i = 0; i < t.length; i++) {
        if (rms[i] <= -90) continue; // silence would dominate every view
        for (const k of base) (cols[k] as number[]).push(k === 't' ? t[i] + offset : (f[k] as number[])[i]);
        (cols.source as string[]).push(source);
        (cols.dominant as string[]).push(dom[i] ?? 'reference');
      }
    };
    add(raw, `render ${this.revision}`, 0);
    const r = this.store.session?.reference;
    if (ref && r) add(ref, 'reference', r.offset / this.store.rate);
    this.columns = cols;

    const spec = {
      version: 'spectacular/v0',
      title: `${this.store.session?.name ?? 'render'} · ${this.revision}${ref ? ' against the reference' : ''}`,
      data: { columns: 'external' },
      fields,
      layout: { columns: 3 },
      views: [
        { id: 'time', type: 'scatter', title: 'short-term loudness over the song', x: 't', y: 'short_term', color: 'source', span: 2, height: 260, pointSize: 2 },
        { id: 'source', type: 'bars', field: 'source' },
        { id: 'loudness', type: 'histogram', field: 'momentary', bins: 70 },
        { id: 'tone', type: 'scatter', title: 'brightness against level', x: 'centroid', y: 'rms_db', color: 'source', pointSize: 3 },
        { id: 'dominant', type: 'bars', field: 'dominant' },
        { id: 'stereo', type: 'histogram', field: 'correlation', bins: 50 },
        { id: 'peaks', type: 'histogram', field: 'peak_db', bins: 60 },
        { id: 'space', type: 'scatter3d', title: 'time × brightness × loudness', x: 't', y: 'centroid', z: 'short_term', color: 'source' },
      ],
    };
    await this.mount(spec, cols);
  }

  private async showHistory() {
    const rs = [...this.store.renders].reverse();
    const get = (r: (typeof rs)[number], ch: string) =>
      r.bounces.find((b) => b.kind === 'master')?.measurements.find((m) => m.channel === ch)?.value ?? NaN;
    const rows = rs.filter((r) => Number.isFinite(get(r, 'loudness.integrated')));
    const cols: Columns = {
      n: rows.map((r) => Number(r.revision.replace(/\D/g, ''))),
      integrated: rows.map((r) => get(r, 'loudness.integrated')),
      true_peak: rows.map((r) => get(r, 'loudness.true_peak')),
      lra: rows.map((r) => get(r, 'loudness.range')),
      crest: rows.map((r) => get(r, 'level.crest')),
      centroid: rows.map((r) => get(r, 'spectrum.centroid')),
      correlation: rows.map((r) => get(r, 'stereo.correlation')),
      outside: rows.map((r) => r.margins.filter((m) => m.state === 'outside').length),
    };
    this.columns = cols;
    const q = (title: string) => ({ type: 'quantitative', title });
    const spec = {
      version: 'spectacular/v0',
      title: 'Render history (master)',
      data: { columns: 'external' },
      fields: {
        n: q('revision'),
        integrated: q('integrated loudness (LUFS)'),
        true_peak: q('true peak (dBTP, ±0.688)'),
        lra: q('loudness range (LU)'),
        crest: q('crest (dB)'),
        centroid: q('centroid (Hz)'),
        correlation: q('stereo correlation'),
        outside: q('targets outside'),
      },
      layout: { columns: 3 },
      views: [
        { id: 'loud', type: 'scatter', x: 'n', y: 'integrated', color: 'outside', pointSize: 7 },
        { id: 'tp', type: 'scatter', x: 'n', y: 'true_peak', color: 'outside', pointSize: 7 },
        { id: 'dyn', type: 'scatter', x: 'crest', y: 'lra', color: 'n', pointSize: 7 },
        { id: 'tone', type: 'scatter', x: 'centroid', y: 'correlation', color: 'n', pointSize: 7 },
        { id: 'out', type: 'histogram', field: 'outside', bins: 10 },
      ],
    };
    if (rows.length < 2) {
      this.host.append(el('div', { class: 'hint pad' }, ['Render at least twice to compare revisions.']));
      return;
    }
    await this.mount(spec, cols);
  }

  private async mount(spec: unknown, cols: Columns) {
    const target = el('div', { class: 'spectacular' });
    this.host.append(target);
    this.handle = await mount(target, spec, { columns: cols });
    const n = (Object.values(cols)[0] ?? []).length;
    this.status.textContent = `${n} rows`;
    this.handle.onUpdate((s) => {
      this.status.textContent = `${s.selectedCount} of ${s.rows} rows selected`;
    });
  }

  private playSelection() {
    if (!this.handle || !this.columns?.t) {
      void this.player.play();
      return;
    }
    const rows = this.handle.selectedRows();
    const t = this.columns.t as number[];
    let first = Infinity;
    for (const i of rows) first = Math.min(first, t[i]);
    if (!Number.isFinite(first)) return;
    if (this.revision) this.player.load(this.revision);
    this.player.seek(Math.max(0, first - 0.1));
    void this.player.play();
  }

  private exportSvg() {
    if (!this.handle) return;
    const blob = new Blob([this.handle.toSVG()], { type: 'image/svg+xml' });
    const a = el('a', { href: URL.createObjectURL(blob), download: `${this.revision ?? 'history'}.svg` }) as HTMLAnchorElement;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  dispose(): void {
    this.handle?.destroy();
    this.unsubs.forEach((u) => u());
  }
}
