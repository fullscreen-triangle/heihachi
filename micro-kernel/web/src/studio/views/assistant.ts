/**
 * The chat: the middle column's main tab. OpenAI and DeepSeek models,
 * reached through the kernel, working beside you.
 *
 * The model can look (the session, measurements, margins, the song over
 * time, any project file) and act (write a target file, change the mix,
 * render, play a moment for you). Every step shows in the conversation, and
 * anything that changes the project waits for Approve unless you have
 * allowed changes.
 */

import { el, clear } from '../dom';
import type { ChatMessage, PatchOp, Provider, ToolCall } from '../api';
import type { Player } from '../player';
import type { Store } from '../store';
import { CHANGES, runTool, type ToolHost } from '../tools';
import { button, type Tab } from '../workbench';

export interface AssistantHooks {
  /** What the editor shows now: the open file, its text and diagnostics. */
  context(): unknown;
  /** Put source into a file tab (opening it), unsaved. */
  propose(path: string, source: string): Promise<void>;
  /** A file the assistant wrote: refresh its open tab. */
  fileWritten(path: string, content: string): void;
  /** Render and play a plan. */
  playPlan(source: string, name: string): Promise<import('../plan').PlanReport>;
  /** Play a rendered sequence. */
  playReport(report: import('../plan').PlanReport): Promise<void>;
}

const PREF = 'heihachi.assistant';
const MAX_STEPS = 20;

interface Prefs {
  provider?: string;
  model?: Record<string, string>;
  allowChanges?: boolean;
}

function prefs(): Prefs {
  try {
    return JSON.parse(localStorage.getItem(PREF) ?? '{}');
  } catch {
    return {};
  }
}

function savePrefs(p: Prefs) {
  try {
    localStorage.setItem(PREF, JSON.stringify(p));
  } catch {
    /* per-viewer convenience */
  }
}

const TOOL_LABEL: Record<string, (a: Record<string, unknown>) => string> = {
  get_session: () => 'reading the session',
  list_files: () => 'listing the project files',
  read_file: (a) => `reading ${a.path}`,
  check_program: (a) => `checking a ${a.language} program`,
  write_file: (a) => `writing ${a.path}`,
  write_edit: (a) => `writing the edit "${a.title}"`,
  undo_edit: () => 'undoing the last edit',
  render: () => 'rendering and measuring the mix',
  get_measurements: (a) => `reading the measurements${a.revision ? ` of ${a.revision}` : ''}`,
  get_margins: () => 'reading the margins',
  get_timeline: (a) => `reading the ${a.source ?? 'render'} over time`,
  play: (a) => `playing the ${a.source ?? 'render'} from ${Number(a.at_seconds ?? 0).toFixed(1)} s`,
  resolve: (a) => `finding "${a.words}" in the arrangement`,
  get_tags: (a) => (a.entity ? `reading the tags of ${a.entity}` : a.query ? `searching the tags for "${a.query}"` : 'reading the tag graph'),
  tag: (a) => `tagging ${a.entity} as "${a.words}"`,
  play_plan: (a) => `playing the plan ${a.path ?? ''}`,
  get_profile: () => 'reading the profile',
  plan_slot: (a) => (a.plan ? `planning ${a.plan} for the slot ${a.slot}` : `adding the slot ${a.slot}`),
  get_shape: (a) => `measuring the shape of ${a.target}`,
  hear_slot: (a) => `playing the slot ${a.slot} under its plans`,
  fill_slot: (a) => `running ${a.slot}: ${a.plan}`,
  list_examples: () => 'reading the examples and their marks',
  find_samples: (a) => `looking in the sample library${a.words ? ` for "${a.words}"` : ''}${Array.isArray(a.tags) && a.tags.length ? ` tagged ${a.tags.join(', ')}` : ''}`,
  tag_samples: (a) => `tagging ${Array.isArray(a.ids) ? a.ids.length : 0} samples`,
  match_example: (a) => `matching ${a.target} to ${a.example}${a.hits ? ` (${a.hits} hits)` : ''}`,
};

export class ChatTab implements Tab {
  readonly id = 'chat';
  readonly title = 'Chat';
  readonly icon = 'assistant';
  readonly pinned = true;
  readonly el = el('div', { class: 'assistant' });
  private head = el('div', { class: 'as-head' });
  private log = el('div', { class: 'as-log' });
  private input = el('textarea', {
    class: 'as-input',
    rows: '3',
    placeholder: 'Ask anything about the song or the mix, or ask for a change…   Enter sends · Shift+Enter new line',
  }) as HTMLTextAreaElement;
  private providerSel = el('select', { title: 'Provider' }) as HTMLSelectElement;
  private modelSel = el('select', { class: 'model', title: 'Model' }) as HTMLSelectElement;
  private allow = el('input', { type: 'checkbox' }) as HTMLInputElement;
  private pointing = el('div', { class: 'as-pointing' });
  private messages: ChatMessage[] = [];
  private busy: AbortController | null = null;
  private providers: Provider[] = [];
  private tools: ToolHost;

  constructor(private store: Store, player: Player, private hooks: AssistantHooks) {
    const send = button('', () => void this.send(), { cls: 'icon-btn send', icon: 'send', title: 'Send (Enter)' });
    this.input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        void this.send();
      }
    });
    this.allow.checked = !!prefs().allowChanges;
    this.allow.addEventListener('change', () => savePrefs({ ...prefs(), allowChanges: this.allow.checked }));
    this.head.append(
      this.providerSel,
      this.modelSel,
      el('label', { class: 'as-allow', title: 'When off, every file write and mix change waits for your Approve' }, [this.allow, 'apply changes without asking']),
      el('span', { class: 'grow' }),
      button('New chat', () => this.clearChat(), { cls: 'btn tiny', icon: 'refresh' }),
    );
    this.el.append(this.head, this.log, this.pointing, el('div', { class: 'as-compose' }, [this.input, send]));
    store.on('pointer', () => this.drawPointing());
    store.on('tags', () => this.drawPointing());
    this.drawPointing();
    this.providerSel.addEventListener('change', () => void this.loadModels());
    this.modelSel.addEventListener('change', () => {
      const p = prefs();
      p.model = { ...(p.model ?? {}), [this.providerSel.value]: this.modelSel.value };
      savePrefs(p);
    });
    this.tools = {
      store,
      player,
      approve: (title, detail) => this.approve(title, detail),
      playPlan: (source, name) => hooks.playPlan(source, name),
      playReport: (report) => hooks.playReport(report),
      fileWritten: (path, content) => hooks.fileWritten(path, content),
    };
    this.intro();
    void this.loadProviders();
  }

  /** What the user points at in the arrangement, shown above the input. */
  private drawPointing() {
    clear(this.pointing);
    const p = this.store.pointer;
    this.pointing.style.display = p ? 'flex' : 'none';
    if (!p) return;
    const tags = (p.entities ?? []).flatMap((id) => this.store.tagsOf(id)).slice(0, 8);
    const x = el('button', { class: 'chip-x', title: 'Stop pointing' }, ['×']);
    x.addEventListener('click', () => this.store.setPointer(null));
    this.pointing.append(
      el('span', { class: 'muted' }, ['pointing at']),
      el('span', { class: 'chip' }, ['☞ ', p.label, x]),
      ...tags.map((t) => el('span', { class: 'tag' }, [t])),
      el('span', { class: 'grow' }),
      el('span', { class: 'muted small' }, ['"this" means it']),
    );
  }

  private intro() {
    clear(this.log);
    const s = this.store.session;
    const ref = s?.reference;
    this.log.append(
      el('div', { class: 'as-intro' }, [
        el('h3', {}, ['Work on the song together']),
        el('p', {}, [
          s
            ? `${s.name}: ${s.tracks.length} stems arranged on the right${ref ? `, with the released master as the reference` : ''}. Point at a clip or a section there (click it, or drag across bars) and ask about "this". I find what you mean through the tag graph, read the measurements and targets, change the mix, render, and play you a moment. Changes wait for your Approve.`
            : 'No project is open. Import stems from the Explorer.',
        ]),
        ...[
          'Walk me through the song: where are the sections, and how loud is each in the reference?',
          'Which sections repeat earlier stem bars, and which stems did the record leave out there?',
          'Render the mix as it is and compare it with the reference master.',
          'Write master.sgn targets that hold the render within 1 LU of the reference loudness.',
          'The bass feels buried. Look at the bass and drum buses and propose a change.',
        ].map((q) => {
          const b = el('button', { class: 'as-suggest' }, [q]);
          b.addEventListener('click', () => void this.send(q));
          return b;
        }),
      ]),
    );
  }

  private clearChat() {
    this.busy?.abort();
    this.messages = [];
    this.intro();
  }

  async loadProviders() {
    try {
      this.providers = await this.store.api.providers();
    } catch {
      this.providers = [];
    }
    clear(this.providerSel);
    const avail = this.providers.filter((p) => p.available);
    for (const p of this.providers) {
      const o = el('option', { value: p.id }, [p.available ? p.label : `${p.label} (no key)`]) as HTMLOptionElement;
      o.disabled = !p.available;
      this.providerSel.append(o);
    }
    const want = prefs().provider;
    this.providerSel.value = avail.some((p) => p.id === want) ? want! : avail[0]?.id ?? '';
    if (!avail.length) {
      this.log.append(
        el('div', { class: 'as-msg error' }, [
          'No assistant key yet. Add an OpenAI or DeepSeek key under Settings (the key icon at the right of the title bar).',
        ]),
      );
      return;
    }
    await this.loadModels();
  }

  private async loadModels() {
    const provider = this.providerSel.value;
    savePrefs({ ...prefs(), provider });
    clear(this.modelSel);
    this.modelSel.append(el('option', { value: '' }, ['loading…']));
    try {
      const r = await this.store.api.models(provider);
      clear(this.modelSel);
      for (const m of r.models) this.modelSel.append(el('option', { value: m }, [m]));
      const want = prefs().model?.[provider];
      this.modelSel.value = want && r.models.includes(want) ? want : r.default ?? r.models[0] ?? '';
    } catch (e) {
      clear(this.modelSel);
      this.modelSel.append(el('option', { value: '' }, ['(default)']));
      this.store.say(`assistant: ${(e as Error).message}`, 'warn');
    }
  }

  focus(text?: string): void {
    if (text) this.input.value = text;
    this.input.focus();
  }

  onShow(): void {
    this.scroll();
  }

  /** Ask the user to approve a change; resolves with their answer. */
  private approve(title: string, detail: HTMLElement | string): Promise<boolean> {
    if (this.allow.checked) return Promise.resolve(true);
    return new Promise((resolve) => {
      const body = typeof detail === 'string' ? el('pre', {}, [detail]) : detail;
      const card = el('div', { class: 'as-approve' }, [el('div', { class: 'as-approve-title' }, [title]), body]);
      const done = (yes: boolean) => {
        card.classList.add(yes ? 'approved' : 'declined');
        actions.replaceWith(el('div', { class: `as-check ${yes ? 'ok' : 'bad'}` }, [yes ? 'approved' : 'declined']));
        resolve(yes);
      };
      const actions = el('div', { class: 'row end' }, [
        button('Decline', () => done(false), { cls: 'btn small' }),
        button('Approve', () => done(true), { cls: 'btn small primary' }),
      ]);
      card.append(actions);
      this.log.append(card);
      this.scroll();
    });
  }

  async send(text?: string): Promise<void> {
    const content = (text ?? this.input.value).trim();
    if (!content || this.busy) return;
    if (!this.messages.length) clear(this.log);
    this.input.value = '';
    this.messages.push({ role: 'user', content });
    this.log.append(el('div', { class: 'as-msg user' }, [content]));
    this.scroll();
    this.busy = new AbortController();
    try {
      for (let step = 0; step < MAX_STEPS; step++) {
        const turn = await this.turn(this.busy.signal);
        if (!turn) break;
        const assistant: ChatMessage = { role: 'assistant', content: turn.text || null };
        if (turn.calls.length) {
          assistant.tool_calls = turn.calls.map((c) => ({ id: c.id, type: 'function', function: { name: c.name, arguments: c.arguments || '{}' } }));
          // DeepSeek's thinking mode wants its reasoning back while it is calling tools
          if (this.providerSel.value === 'deepseek' && turn.reasoning) assistant.reasoning_content = turn.reasoning;
        }
        this.messages.push(assistant);
        if (!turn.calls.length) break;
        for (const call of turn.calls) {
          if (this.busy.signal.aborted) return;
          this.messages.push({ role: 'tool', tool_call_id: call.id, content: await this.runCall(call) });
        }
        if (step === MAX_STEPS - 1) this.log.append(el('div', { class: 'as-msg muted' }, ['(stopped after 20 steps; say "go on" to continue)']));
      }
    } finally {
      this.busy = null;
      this.scroll();
    }
  }

  /** Run one tool call, showing it in the conversation. Returns its result as text. */
  private async runCall(call: ToolCall): Promise<string> {
    let args: Record<string, unknown> = {};
    try {
      args = call.arguments ? JSON.parse(call.arguments) : {};
    } catch {
      return JSON.stringify({ error: 'the arguments were not valid JSON' });
    }
    const label = TOOL_LABEL[call.name]?.(args) ?? call.name;
    const row = el('details', { class: `as-tool${CHANGES.has(call.name) ? ' change' : ''}` });
    const sum = el('summary', {}, [el('span', { class: 'spin' }), label]);
    row.append(sum);
    this.log.append(row);
    this.scroll();
    let result: unknown;
    try {
      result = await runTool(this.tools, call.name, args);
    } catch (e) {
      result = { error: (e as Error).message };
    }
    const text = typeof result === 'string' ? result : JSON.stringify(result, null, 1);
    sum.querySelector('.spin')?.replaceWith(el('span', { class: 'tick' }, [(result as { error?: string })?.error ? '✕' : '✓']));
    row.append(el('pre', {}, [text.length > 6000 ? `${text.slice(0, 6000)}\n…` : text]));
    return text.length > 60000 ? `${text.slice(0, 60000)}\n…(truncated)` : text;
  }

  /** One model reply, streamed into the conversation. */
  private async turn(signal: AbortSignal): Promise<{ text: string; calls: ToolCall[]; reasoning: string } | null> {
    const reply = el('div', { class: 'as-msg assistant' });
    const meta = el('div', { class: 'as-meta' }, ['…']);
    const thinkingText = el('div', { class: 'muted pre' });
    const thinking = el('details', { class: 'as-thinking' }, [el('summary', {}, ['reasoning']), thinkingText]);
    const body = el('div', { class: 'as-body' });
    reply.append(meta, body);
    this.log.append(reply);
    this.scroll();

    let text = '';
    let reasoning = '';
    let calls: ToolCall[] = [];
    let failed = false;
    let raf = 0;
    const paint = () => {
      raf = 0;
      clear(body);
      body.append(...this.renderMarkdown(text, false));
      this.scroll();
    };
    const stop = button('Stop', () => this.busy?.abort(), { cls: 'btn tiny' });
    meta.append(stop);
    try {
      await this.store.api.chat(
        { provider: this.providerSel.value, model: this.modelSel.value || null, messages: this.messages, context: this.hooks.context(), tools: true },
        (e) => {
          if (e.type === 'model') meta.firstChild!.textContent = `${this.providerSel.selectedOptions[0]?.textContent ?? ''} · ${e.model} `;
          else if (e.type === 'text') {
            text += e.text;
            raf ||= requestAnimationFrame(paint);
          } else if (e.type === 'thinking') {
            reasoning += e.text;
            if (!thinking.isConnected) reply.insertBefore(thinking, body);
            thinkingText.textContent = reasoning;
          } else if (e.type === 'tool_calls') {
            calls = e.calls;
            reasoning = e.reasoning || reasoning;
          } else if (e.type === 'error') {
            failed = true;
            reply.classList.add('error');
            body.append(el('div', {}, [e.message]));
          }
        },
        signal,
      );
    } catch (e) {
      if ((e as Error).name !== 'AbortError') body.append(el('div', { class: 'bad' }, [(e as Error).message]));
      failed = true;
    } finally {
      stop.remove();
      cancelAnimationFrame(raf);
      if (!failed) {
        clear(body);
        body.append(...this.renderMarkdown(text, true));
      }
      if (!text && !failed) reply.classList.add('quiet');
      this.scroll();
    }
    return failed ? null : { text, calls, reasoning };
  }

  private scroll() {
    this.log.scrollTop = this.log.scrollHeight;
  }

  /** Paragraphs, inline code, bold, lists and fenced blocks, with actions on the blocks. */
  private renderMarkdown(src: string, final: boolean): Node[] {
    const out: Node[] = [];
    const fence = /```([^\n]*)\n([\s\S]*?)(```|$)/g;
    let last = 0;
    let m: RegExpExecArray | null;
    while ((m = fence.exec(src))) {
      if (m.index > last) out.push(...this.prose(src.slice(last, m.index)));
      out.push(this.codeBlock(m[1].trim(), m[2], final && m[3] === '```'));
      last = m.index + m[0].length;
    }
    if (last < src.length) out.push(...this.prose(src.slice(last)));
    return out;
  }

  private prose(text: string): Node[] {
    const nodes: Node[] = [];
    for (const para of text.split(/\n{2,}/)) {
      const lines = para.split('\n').filter((l) => l.trim());
      if (!lines.length) continue;
      if (lines.every((l) => /^\s*\|.*\|\s*$/.test(l))) {
        nodes.push(this.table(lines));
      } else if (lines.every((l) => /^\s*([-*]|\d+\.)\s/.test(l))) {
        const ul = el('ul');
        for (const l of lines) ul.append(this.inline(l.replace(/^\s*([-*]|\d+\.)\s/, ''), 'li'));
        nodes.push(ul);
      } else if (/^#{1,4}\s/.test(lines[0])) {
        nodes.push(this.inline(lines[0].replace(/^#+\s/, ''), 'h4'));
        if (lines.length > 1) nodes.push(this.inline(lines.slice(1).join(' '), 'p'));
      } else nodes.push(this.inline(lines.join(' '), 'p'));
    }
    return nodes;
  }

  private table(lines: string[]): HTMLElement {
    const rows = lines.filter((l) => !/^\s*\|[\s:|-]+\|\s*$/.test(l)).map((l) => l.trim().replace(/^\||\|$/g, '').split('|').map((c) => c.trim()));
    const t = el('table', { class: 'grid as-table' });
    rows.forEach((r, i) => t.append(el('tr', {}, r.map((c) => this.inline(c, i === 0 ? 'th' : 'td')))));
    return t;
  }

  private inline(text: string, tag: string): HTMLElement {
    const node = el(tag);
    const re = /(`[^`]+`|\*\*[^*]+\*\*)/g;
    let last = 0;
    let m: RegExpExecArray | null;
    while ((m = re.exec(text))) {
      if (m.index > last) node.append(text.slice(last, m.index));
      const t = m[0];
      node.append(t.startsWith('`') ? el('code', {}, [t.slice(1, -1)]) : el('strong', {}, [t.slice(2, -2)]));
      last = m.index + t.length;
    }
    if (last < text.length) node.append(text.slice(last));
    return node;
  }

  private codeBlock(info: string, code: string, complete: boolean): HTMLElement {
    const [lang, ...rest] = info.split(/\s+/);
    const path = rest.find((r) => r.startsWith('path='))?.slice(5);
    const block = el('div', { class: 'as-code' });
    const head = el('div', { class: 'as-code-head' }, [el('span', {}, [path ?? lang ?? 'code'])]);
    block.append(head, el('pre', {}, [code]));
    if (!complete) return block;
    head.append(el('span', { class: 'grow' }));
    head.append(button('Copy', () => void navigator.clipboard.writeText(code), { cls: 'btn tiny' }));

    if (lang === 'sgn' || lang === 'mma' || lang === 'sangoma' || lang === 'mishima') {
      const language = lang === 'sgn' || lang === 'sangoma' ? 'sangoma' : 'mishima';
      const state = el('span', { class: 'as-check muted' }, ['checking…']);
      head.append(state);
      void this.store.api.check(language, code).then((r) => {
        state.textContent = r.accepted ? 'compiler: accepted' : `compiler: refused (${r.diagnostics.filter((d) => d.severity === 'error').map((d) => d.rule).join(', ')})`;
        state.className = `as-check ${r.accepted ? 'ok' : 'bad'}`;
        const target = path ?? `${language}/assistant.${language === 'sangoma' ? 'sgn' : 'mma'}`;
        head.append(
          button(r.accepted ? `Open as ${target}` : 'Open anyway', () => void this.hooks.propose(target, code), {
            cls: `btn tiny${r.accepted ? ' primary' : ''}`,
            title: 'Opens the file with this content, unsaved. Save to keep it.',
          }),
        );
      });
    } else if (lang === 'edit') {
      // an edit script: checked here, run with one click (it becomes edits/NNNN-<title>.edit)
      const title = (info.match(/title=("([^"]*)"|\S+)/)?.[2] ?? info.match(/title=(\S+)/)?.[1] ?? 'assistant edit').replace(/-/g, ' ');
      const state = el('span', { class: 'as-check muted' }, ['checking…']);
      head.append(state);
      void this.store.api.checkEdit(code).then((r) => {
        if (!r.accepted) {
          const e = r.diagnostics.find((d) => d.severity === 'error');
          state.textContent = `refused: line ${e?.line}: ${e?.message}`;
          state.className = 'as-check bad';
          return;
        }
        state.textContent = r.summary.join(' · ');
        state.className = 'as-check ok';
        const run = button('Run this edit', async () => {
          try {
            const out = await this.store.api.runEdit(code, title, 'assistant');
            this.store.session = out.session;
            this.store.emit('session');
            void this.store.loadTree();
            run.replaceWith(el('span', { class: 'as-check ok', 'data-ent': `file:${out.file}` }, [`ran as ${out.file}: render (F5) to hear and measure it`]));
          } catch (e) {
            run.replaceWith(el('span', { class: 'as-check bad' }, [`refused: ${(e as Error).message}`]));
          }
        }, { cls: 'btn tiny primary' });
        head.append(run);
      });
    } else if (lang === 'session-patch') {
      // older answers: the kernel turns the ops into an edit script of their own
      let ops: PatchOp[] | null = null;
      try {
        ops = JSON.parse(code);
      } catch {
        head.append(el('span', { class: 'as-check bad' }, ['not valid JSON']));
      }
      if (ops) {
        const apply = button(`Run ${ops.length} change${ops.length === 1 ? '' : 's'} as an edit`, async () => {
          try {
            this.store.session = await this.store.api.patch(ops!, 'assistant proposal', 'assistant');
            this.store.emit('session');
            apply.replaceWith(el('span', { class: 'as-check ok' }, ['ran as an edit script: render (F5) to hear and measure it']));
          } catch (e) {
            apply.replaceWith(el('span', { class: 'as-check bad' }, [`refused: ${(e as Error).message}`]));
          }
        }, { cls: 'btn tiny primary' });
        head.append(apply);
      }
    }
    return block;
  }
}
