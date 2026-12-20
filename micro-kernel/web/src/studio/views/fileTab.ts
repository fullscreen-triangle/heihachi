/** A text file in the editor: Monaco, checked by the kernel as you type. */

import { el } from '../dom';
import type { Diagnostic } from '../api';
import { languageOf, monaco } from '../monaco';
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
    this.schedule(0);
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
