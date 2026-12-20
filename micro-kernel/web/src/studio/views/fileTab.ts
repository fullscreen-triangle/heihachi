/** A text file in the editor: Monaco, checked by the kernel as you type. */

import { el } from '../dom';
import type { Diagnostic } from '../api';
import { languageOf, monaco } from '../monaco';
import type { AnchorRect } from '../ribbons';
import type { Store } from '../store';
import { button, type Tab, type Workbench } from '../workbench';

export class FileTab implements Tab {
  /** Set by the page: how a plan is played. */
  static playPlan: ((path: string, source: string) => Promise<void>) | null = null;
  readonly id: string;
  readonly title: string;
  readonly detail: string;
  readonly icon: string;
  readonly el = el('div', { class: 'file-tab' });
  dirty = false;
  private editor: monaco.editor.IStandaloneCodeEditor;
  private model: monaco.editor.ITextModel;
  private saved: string;
  private timer: number | undefined;
  private toolbar = el('div', { class: 'file-toolbar' });
  private status = el('span', { class: 'file-status' });
  readonly language: string;

  constructor(
    private wb: Workbench,
    private store: Store,
    readonly path: string,
    source: string,
  ) {
    this.id = `file:${path}`;
    this.title = path.split('/').pop() ?? path;
    this.detail = path;
    this.language = languageOf(path);
    this.icon = this.language === 'sangoma' || this.language === 'mishima' ? 'sgn' : 'file';
    this.saved = source;
    const uri = monaco.Uri.parse(`file:///project/${path}`);
    this.model = monaco.editor.getModel(uri) ?? monaco.editor.createModel(source, this.language, uri);
    this.model.setValue(source);

    const host = el('div', { class: 'monaco-host' });
    this.toolbar.append(el('span', { class: 'crumbs' }, [path.replace(/\//g, '  ›  ')]), el('span', { class: 'grow' }), this.status);
    if (this.language === 'plan') {
      this.toolbar.append(
        button('Play plan', () => void FileTab.playPlan?.(this.path, this.source), { icon: 'play', cls: 'btn small primary', title: 'Render every pass and play them in order (Ctrl+Enter)' }),
      );
    }
    if (this.language === 'edit') {
      this.toolbar.append(
        button('Run edit', () => void this.runEdit(), { icon: 'run', cls: 'btn small primary', title: 'Save and run this script on the session (Ctrl+Enter); it is recorded in the journal and cannot change after' }),
      );
      // a script that has run is part of the journal: it stays as it ran
      void store.api.edits().then((j) => {
        if (j.entries.some((e) => e.file === path)) this.markRan();
      }).catch(() => undefined);
    }
    if (this.language === 'sangoma' || this.language === 'mishima') {
      this.toolbar.append(
        button('Run', () => void this.run(), { icon: 'run', cls: 'btn small', title: 'Run on the kernel: commit the program to the graph' }),
      );
    }
    if (this.language === 'sangoma') {
      this.toolbar.append(
        button('Print', () => void this.print(), { icon: 'play', cls: 'btn small', title: 'Render the construct that reads a track (from track(…) bars A to B) and print it into its track; undo it on the Pad' }),
      );
    }
    this.toolbar.append(button('Save', () => void this.save(), { cls: 'btn small', title: 'Save (Ctrl+S)' }));
    this.el.append(this.toolbar, host);

    this.el.addEventListener('keydown', (e) => {
      if (this.language === 'plan' && (e.ctrlKey || e.metaKey) && e.key === 'Enter') {
        e.preventDefault();
        void FileTab.playPlan?.(this.path, this.source);
      }
      if (this.language === 'edit' && (e.ctrlKey || e.metaKey) && e.key === 'Enter') {
        e.preventDefault();
        void this.runEdit();
      }
    });
    this.editor = monaco.editor.create(host, {
      model: this.model,
      theme: 'heihachi',
      automaticLayout: true,
      fontSize: 13,
      fontFamily: "'Cascadia Code', 'JetBrains Mono', Consolas, monospace",
      minimap: { enabled: true },
      scrollBeyondLastLine: false,
      renderWhitespace: 'selection',
      tabSize: 2,
    });
    this.model.onDidChangeContent(() => {
      this.setDirty(this.model.getValue() !== this.saved);
      this.schedule();
    });
    // a click on a line that names something selects it (ribbons.ts)
    this.editor.onMouseUp((e) => {
      const line = e.target.position?.lineNumber;
      const ent = line ? this.entAt(line) : null;
      if (ent) this.store.select(ent, 1);
    });
    this.schedule(0);
  }

  /** The thing a line names: the strip a statement changes, a slot, a plan. */
  private entAt(line: number): string | null {
    const text = this.model.getLineContent(line).replace(/--.*$/, '');
    let m: RegExpMatchArray | null;
    if (this.language === 'profile') {
      if ((m = text.match(/^\s*slot\s+(.+?)\s*$/))) return `slot:${m[1]}`;
      if ((m = text.match(/^\s*plan\s+(.+?)\s*$/))) {
        for (let k = line - 1; k >= 1; k--) {
          const s = this.model.getLineContent(k).replace(/--.*$/, '').match(/^\s*slot\s+(.+?)\s*$/);
          if (s) return `plan:${s[1]}/${m[1]}`;
        }
        return null;
      }
    }
    if (this.language === 'edit' || this.language === 'profile') {
      if ((m = text.match(/^\s*(?:track|clip|clips)\s+([A-Za-z0-9_-]+)/))) return `track:${m[1]}`;
      if ((m = text.match(/^\s*bus\s+([A-Za-z0-9_-]+)\s*:/))) return `bus:${m[1]}`;
      if (/^\s*master\s*:/.test(text)) return 'master';
    }
    if (this.language === 'plan' && (m = text.match(/^\s*(?:bus\s+)?([A-Za-z0-9_-]+)\s*(?:,|:)/))) {
      const s = this.store.session;
      if (m[1] === 'master') return 'master';
      if (s?.tracks.some((t) => t.id === m![1])) return `track:${m[1]}`;
      if (s?.buses.some((b) => b.id === m![1])) return `bus:${m[1]}`;
    }
    return null;
  }

  /** The lines that name a thing, where they show now: the ribbons' ends in the text. */
  anchors(ent: string): AnchorRect[] {
    if (!this.el.isConnected) return [];
    const i = ent.indexOf(':');
    const [kind, id] = i < 0 ? [ent, ''] : [ent.slice(0, i), ent.slice(i + 1)];
    const esc = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    let re: RegExp;
    if (kind === 'file' && id === this.path) return [];
    if (kind === 'master') re = /(^|[^A-Za-z0-9_-])master([^A-Za-z0-9_-]|$)/;
    else if (kind === 'track' || kind === 'bus') re = new RegExp(`(^|[^A-Za-z0-9_-])${esc(id)}([^A-Za-z0-9_-]|$)`);
    else if (kind === 'slot') re = new RegExp(`^\\s*slot\\s+${esc(id)}\\s*(--.*)?$`);
    else if (kind === 'plan') re = new RegExp(`^\\s*plan\\s+${esc(id.slice(id.indexOf('/') + 1))}\\s*(--.*)?$`);
    else if (kind === 'file') re = new RegExp(esc(id.startsWith('samples/') ? id.slice(8).replace(/\.wav$/, '') : id), 'i');
    else if (kind === 'path') re = new RegExp(esc(id), 'i');
    else return [];
    const host = this.editor.getDomNode()?.getBoundingClientRect();
    if (!host || !host.width) return [];
    const info = this.editor.getLayoutInfo();
    const lh = this.editor.getOption(monaco.editor.EditorOption.lineHeight);
    const scroll = this.editor.getScrollTop();
    const left = host.left + info.contentLeft;
    const right = host.left + (info.minimap.minimapWidth ? info.minimap.minimapLeft : info.width - info.verticalScrollbarWidth);
    const out: AnchorRect[] = [];
    let above = false;
    let below = false;
    const n = Math.min(this.model.getLineCount(), 4000);
    for (let line = 1; line <= n && out.length < 12; line++) {
      const text = this.model.getLineContent(line);
      if (!re.test(kind === 'path' || kind === 'file' ? text.replace(/\\/g, '/') : text.replace(/--.*$/, ''))) continue;
      const top = host.top + this.editor.getTopForLineNumber(line) - scroll;
      if (top + lh <= host.top) above = true;
      else if (top >= host.bottom) below = true;
      else out.push({ left, right, top: Math.max(top, host.top), bottom: Math.min(top + lh, host.bottom), col: 1 });
    }
    // named only out of sight: a stub at the edge it is past
    if (!out.length && above) out.push({ left, right, top: host.top, bottom: host.top + 4, col: 1, clipped: true });
    if (!out.length && below) out.push({ left, right, top: host.bottom - 4, bottom: host.bottom, col: 1, clipped: true });
    return out;
  }

  get source(): string {
    return this.model.getValue();
  }

  /** Replace the content (e.g. from the assistant), leaving it unsaved. */
  replace(source: string): void {
    this.editor.pushUndoStop();
    this.editor.executeEdits('assistant', [{ range: this.model.getFullModelRange(), text: source }]);
    this.editor.pushUndoStop();
    this.editor.focus();
  }

  /** The file was written elsewhere (by the assistant): show it as saved. */
  setSaved(source: string): void {
    this.saved = source;
    if (this.model.getValue() !== source) this.model.setValue(source);
    this.setDirty(false);
  }

  diagnostics(): Diagnostic[] {
    return this.store.diagnostics.get(this.path) ?? [];
  }

  reveal(line: number): void {
    this.editor.revealLineInCenter(line);
    this.editor.setPosition({ lineNumber: line, column: 1 });
    this.editor.focus();
  }

  private setDirty(d: boolean) {
    if (d !== this.dirty) {
      this.dirty = d;
      this.wb.refreshTab(this);
    }
  }

  private schedule(ms = 350) {
    if (this.language !== 'sangoma' && this.language !== 'mishima' && this.language !== 'plan' && this.language !== 'edit' && this.language !== 'profile') return;
    if (this.ran) return;
    clearTimeout(this.timer);
    this.timer = window.setTimeout(() => void this.check(), ms);
  }

  private async check() {
    const lang = this.language as 'sangoma' | 'mishima' | 'plan' | 'edit' | 'profile';
    try {
      const r =
        lang === 'plan'
          ? await this.store.api.checkPlan(this.source)
          : lang === 'edit'
            ? await this.store.api.checkEdit(this.source)
            : lang === 'profile'
              ? await this.store.api.checkProfile(this.source)
              : await this.store.api.check(lang, this.source);
      const markers = r.diagnostics.map((d) => ({
        severity: d.severity === 'error' ? monaco.MarkerSeverity.Error : monaco.MarkerSeverity.Warning,
        message: `${d.message}\nremedy: ${d.remedy}`,
        code: d.rule,
        source: lang,
        startLineNumber: Math.max(1, d.line),
        endLineNumber: Math.max(1, d.line),
        startColumn: 1,
        endColumn: this.model.getLineMaxColumn(Math.min(Math.max(1, d.line), this.model.getLineCount())),
      }));
      monaco.editor.setModelMarkers(this.model, 'kernel', markers);
      this.store.setDiagnostics(this.path, r.diagnostics);
      const errors = r.diagnostics.filter((d) => d.severity === 'error').length;
      const warnings = r.diagnostics.length - errors;
      const plan = lang === 'plan' && 'summary' in r ? (r as unknown as { summary: string[]; seconds: number }) : null;
      const edit = lang === 'edit' && 'summary' in r ? (r as unknown as { summary: string[] }) : null;
      const slots = lang === 'profile' && 'summary' in r ? (r as unknown as { summary: string[] }) : null;
      this.status.title = (plan ?? edit ?? slots)?.summary.join('\n') ?? '';
      this.status.textContent = r.accepted
        ? `${plan ? `${plan.summary.length} pass${plan.summary.length === 1 ? '' : 'es'}, ${Math.round(plan.seconds)} s of listening · ` : ''}${edit ? `would make ${edit.summary.length} change${edit.summary.length === 1 ? '' : 's'} · ` : ''}${slots ? `${slots.summary.length} slot${slots.summary.length === 1 ? '' : 's'} · ` : ''}${
            warnings ? `accepted · ${warnings} warning${warnings > 1 ? 's' : ''}` : 'accepted'
          }`
        : `refused · ${errors} error${errors !== 1 ? 's' : ''}`;
      this.status.className = `file-status ${r.accepted ? 'ok' : 'bad'}`;
    } catch (e) {
      this.status.textContent = `checker unreachable: ${(e as Error).message}`;
      this.status.className = 'file-status bad';
    }
  }

  /** Whether this script has run: then it is read-only. */
  private ran = false;

  private markRan() {
    this.ran = true;
    this.editor.updateOptions({ readOnly: true });
    monaco.editor.setModelMarkers(this.model, 'kernel', []);
    this.status.textContent = 'ran · in the journal, read-only (write a new script to change more)';
    this.status.className = 'file-status ok';
  }

  /** Save the script, then run it on the session. */
  private async runEdit() {
    if (this.ran) return void this.store.say(`${this.path} has already run; write a new script (Explorer: New edit script)`, 'warn');
    await this.save();
    if (this.dirty) return;
    try {
      const run = await this.store.api.runEditFile(this.path);
      this.store.session = run.session;
      this.store.emit('session');
      this.markRan();
      this.store.say(`ran ${run.file}: ${run.done.join('; ')}`);
    } catch (e) {
      this.store.say(`${this.path}: ${(e as Error).message}`, 'error');
      void this.check();
    }
  }

  async save(): Promise<void> {
    const text = this.source;
    try {
      await this.store.api.writeFile(this.path, text);
      this.saved = text;
      this.setDirty(false);
      this.store.say(`saved ${this.path}`);
      if (this.path.startsWith('sangoma/')) void this.store.loadMargins();
      if (this.path === 'session.json') void this.store.loadSession();
    } catch (e) {
      this.store.say(`could not save ${this.path}: ${(e as Error).message}`, 'error');
      alert(`Could not save ${this.path}:\n${(e as Error).message}`);
    }
  }

  private async run() {
    const lang = this.language as 'sangoma' | 'mishima';
    try {
      const r = (await this.store.api.run(lang, this.source)) as { report?: { record: number; emissions: number; anomalies: number } };
      const rep = r.report;
      this.store.say(
        rep
          ? `ran ${this.path}: record ${rep.record}, ${rep.emissions} emissions, ${rep.anomalies} anomalies`
          : `ran ${this.path}`,
      );
      this.wb.showPanel('output');
    } catch (e) {
      this.store.say(`${this.path} did not run: ${(e as Error).message}`, 'error');
      this.wb.showPanel('problems');
    }
  }

  /** Render the file's construct and print it (saving first). */
  private async print() {
    if (this.source !== this.saved) await this.save();
    try {
      const r = await this.store.api.post<{ print: { track: string; span: [number, number] }; session: NonNullable<Store['session']>; construct: string }>('/api/app/sangoma/print', { path: this.path });
      this.store.session = r.session;
      this.store.emit('session');
      const name = r.session.tracks.find((t) => t.id === r.print.track)?.name ?? r.print.track;
      this.store.say(`printed ${r.construct} into ${name}. Render (F5) to hear it in the song; undo it on the Pad.`);
    } catch (e) {
      this.store.say(`${this.path} did not print: ${(e as Error).message}`, 'error');
    }
  }

  onShow(): void {
    this.editor.layout();
  }

  dispose(): void {
    clearTimeout(this.timer);
    this.editor.dispose();
    this.model.dispose();
    this.store.diagnostics.delete(this.path);
    this.store.emit('diagnostics');
  }
}
