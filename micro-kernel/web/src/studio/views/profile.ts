/**
 * The profile: the track as slots to fill (`track.profile`, daw/profile.rs).
 *
 * A slot is something the track needs, said in words, with the bars it is
 * about. A plan under it is a use of samples written as lines of an edit
 * script and not yet run: a sample heard in Samples (N plans it), or lines
 * the assistant wrote. Hear plays the slot's bars as they are and then once
 * under each plan; Fill runs one plan as an edit script.
 *
 * Nothing here marks a slot as filled. The kernel reads it off the project:
 * a plan ran when the edit journal holds its lines, and a slot is filled
 * when the tracks that plan names sound in the slot's bars.
 */

import { el, clear } from '../dom';
import type { Measurement, ProfilePlan, ProfileSlot } from '../api';
import type { PlanReport } from '../plan';
import type { Store } from '../store';
import { button, type Tab } from '../workbench';

export interface ProfileHost {
  /** Render and play a plan (`.plan` source). */
  playPlan(source: string, name: string): Promise<PlanReport>;
  openFile(path: string, line?: number): void;
  /** The sample selected in Samples as a plan for these bars; null when none is selected. */
  samplePlan(bars: [number, number] | null, taken: string[]): Promise<{ name: string; note: string; lines: string[] } | null>;
}

const SLOT_WORDS: Record<ProfileSlot['state'], string> = {
  open: 'open',
  planned: 'planned',
  filled: 'filled',
  outside: 'ran, silent there',
};

const SLOT_TITLES: Record<ProfileSlot['state'], string> = {
  open: 'No plan yet.',
  planned: 'It has plans; none has run.',
  filled: 'A plan of it ran, and what that plan names sounds in the slot\'s bars.',
  outside: 'A plan of it ran, but nothing it names sounds in the slot\'s bars.',
};

const PLAN_TITLES: Record<ProfilePlan['state'], string> = {
  words: 'Words so far: it has no edit lines to hear or run.',
  written: 'Its lines read as an edit script. Not heard or run yet.',
  refused: 'Its lines cannot run as they are.',
  heard: 'The last audition of the slot rendered exactly these lines; its meters are below.',
  ran: 'The edit journal holds a script with exactly these lines.',
};

const METERS: [string, string, number][] = [
  ['loudness.integrated', 'LUFS', 1],
  ['level.crest', 'dB crest', 1],
  ['loudness.true_peak', 'dBTP', 1],
  ['spectrum.centroid', 'Hz centroid', 0],
  ['spectrum.low_ratio', 'low', 2],
];

function meters(ms: Measurement[]): string {
  return METERS.map(([ch, unit, d]) => {
    const m = ms.find((x) => x.channel === ch);
    return m ? `${m.value.toFixed(d)} ${unit}` : null;
  })
    .filter(Boolean)
    .join(' · ');
}

const barsWord = (b: [number, number]): string => `bars ${+b[0].toFixed(3)}–${+b[1].toFixed(3)}`;

/** Names the profile's plans already give to samples and tracks. */
export function namesIn(source: string): string[] {
  return [...source.matchAll(/^\s*(?:sample|track|slice)\s+([A-Za-z0-9_-]+)\s*=/gm)].map((m) => m[1]);
}

export class ProfileTab implements Tab {
  readonly id = 'profile';
  readonly title = 'Profile';
  readonly icon = 'profile';
  readonly pinned = true;
  readonly el = el('div', { class: 'profile' });
  private head = el('div', { class: 'pf-head' });
  private body = el('div', { class: 'pf-body' });
  /** The slot whose form is open: a new slot (''), or a plan in words for a slot. */
  private form: { kind: 'slot' } | { kind: 'plan'; slot: string } | null = null;
  private busy: string | null = null;

  constructor(private store: Store, private host: ProfileHost) {
    this.el.append(this.head, this.body);
    store.on('profile', () => this.draw());
    this.draw();
  }

  onShow(): void {
    void this.store.loadProfile();
  }

  private say(e: unknown, what: string): void {
    this.store.say(`${what}: ${(e as Error).message}`, 'error');
  }

  private draw(): void {
    const p = this.store.profile;
    clear(this.head);
    clear(this.body);
    if (!this.store.session || !p) {
      this.body.append(el('div', { class: 'pf-empty muted' }, ['Open a project: its profile is the track as slots to fill.']));
      return;
    }
    const title = el('span', { class: 'pf-title' }, [p.exists && p.name ? p.name : 'Profile']);
    const count = el('span', { class: 'pf-count', title: 'Slots filled: a plan of the slot ran, and what it names sounds in the slot\'s bars. Read off the session and the edit journal.' }, [
      p.of ? `${p.filled} of ${p.of} slots filled` : 'no slots yet',
    ]);
    this.head.append(title, count, el('span', { class: 'grow' }), button('Slot', () => this.openForm({ kind: 'slot' }), { cls: 'btn small', icon: 'plus', title: 'Add a slot: something the track needs' }));
    if (p.exists) this.head.append(button(p.path, () => this.host.openFile(p.path), { cls: 'btn small', icon: 'file', title: 'Open the profile as text' }));
    const errors = p.diagnostics.filter((d) => d.severity === 'error');
    const warnings = p.diagnostics.filter((d) => d.severity !== 'error');
    for (const d of [...errors, ...warnings].slice(0, 6)) {
      const row = el('div', { class: `pf-diag ${d.severity}`, title: d.remedy }, [`line ${d.line}: ${d.message}`]);
      row.addEventListener('click', () => this.host.openFile(p.path, d.line));
      this.body.append(row);
    }
    if (this.form?.kind === 'slot') this.body.append(this.slotForm());
    if (!p.slots.length && !this.form) {
      this.body.append(
        el('div', { class: 'pf-empty' }, [
          el('p', {}, ['The track as slots to fill. A slot is something the track needs, in your words, with the bars it is about.']),
          el('p', { class: 'muted' }, ['Listen in Samples and press N on a sample to plan it for a slot; Hear plays the slot under each plan; Fill runs one as an edit script.']),
          button('First slot', () => this.openForm({ kind: 'slot' }), { cls: 'btn primary', icon: 'plus' }),
        ]),
      );
    }
    for (const s of p.slots) this.body.append(this.slot(s));
  }

  private openForm(f: ProfileTab['form']): void {
    this.form = f;
    this.draw();
    (this.body.querySelector('.pf-form input') as HTMLInputElement | null)?.focus();
  }

  private input(placeholder: string, title: string, cls = ''): HTMLInputElement {
    return el('input', { class: `input ${cls}`, placeholder, title }) as HTMLInputElement;
  }

  /** A row of inputs; Enter in any of them submits, Escape closes. */
  private formRow(inputs: HTMLInputElement[], label: string, submit: () => Promise<void>): HTMLElement {
    const go = () => void submit().catch((e) => this.say(e, 'profile'));
    for (const i of inputs)
      i.addEventListener('keydown', (e) => {
        e.stopPropagation();
        if (e.key === 'Enter') go();
        else if (e.key === 'Escape') this.openForm(null);
      });
    return el('div', { class: 'pf-form' }, [...inputs, button(label, go, { cls: 'btn small primary' }), button('', () => this.openForm(null), { cls: 'icon-btn', icon: 'close', title: 'Cancel (Esc)' })]);
  }

  private slotForm(): HTMLElement {
    const name = this.input('what the track needs: kick, the answer to the snare…', 'The slot\'s name: a few words');
    const where = this.input('bars 41-48', 'The bars it is about (optional): bars 41-48, or bar 41 to bar 48', 'narrow');
    const wants = this.input('drums kick', 'Family and part, in the words samples are described in (optional)', 'narrow');
    const note = this.input('a note (optional)', 'Anything else, in your words');
    return this.formRow([name, where, wants, note], 'Add slot', async () => {
      if (!name.value.trim()) return void name.focus();
      await this.store.api.planSlot({ slot: name.value.trim(), where: where.value.trim() || undefined, wants: wants.value.split(/[\s,]+/).filter(Boolean), note: note.value.trim() || undefined });
      this.form = null;
      await this.store.loadProfile();
    });
  }

  private planForm(slot: ProfileSlot): HTMLElement {
    const name = this.input('the plan\'s name', 'A few words that name this use');
    const note = this.input('how it would be used, in words', 'Words only: the lines can be written later, by you or the assistant');
    return this.formRow([name, note], 'Add plan', async () => {
      if (!name.value.trim()) return void name.focus();
      await this.store.api.planSlot({ slot: slot.name, plan: { name: name.value.trim(), note: note.value.trim() || undefined, lines: [] } });
      this.form = null;
      await this.store.loadProfile();
    });
  }

  private slot(s: ProfileSlot): HTMLElement {
    const path = this.store.profile?.path ?? 'track.profile';
    const card = el('section', { class: `pf-slot ${s.state}`, 'data-ent': `slot:${s.name}` });
    const name = el('span', { class: 'pf-name', title: 'Open the slot in the profile\'s text' }, [s.name]);
    name.addEventListener('click', () => this.host.openFile(path, s.line));
    const hearing = this.busy === `hear:${s.name}`;
    const head = el('div', { class: 'pf-slot-head' }, [
      el('span', { class: `pf-state ${s.state}`, title: SLOT_TITLES[s.state] }, [SLOT_WORDS[s.state]]),
      name,
      s.where ? el('span', { class: 'pf-where', title: s.where.text }, [barsWord(s.where.bars)]) : el('span', { class: 'pf-where muted', title: 'Add `where bars A-B` under the slot to hear it and to say where it must sound' }, ['no bars']),
      ...s.wants.map((w) => el('span', { class: 'tagchip' }, [w])),
      el('span', { class: 'grow' }),
      s.audition
        ? button(hearing ? 'Rendering…' : 'Hear', () => void this.hear(s), {
            cls: 'btn small',
            icon: 'play',
            title: 'Play these bars as they are, then once under each plan that has lines and has not run',
          })
        : null,
      button('From Samples', () => void this.fromSamples(s), { cls: 'btn small', icon: 'samples', title: 'Plan the sample selected in Samples for this slot (N in Samples does the same)' }),
      button('Plan', () => this.openForm({ kind: 'plan', slot: s.name }), { cls: 'btn small', icon: 'plus', title: 'A plan in words; its lines can be written later' }),
    ]);
    card.append(head);
    for (const n of s.notes) card.append(el('div', { class: 'pf-note' }, [n]));
    if (this.form?.kind === 'plan' && this.form.slot === s.name) card.append(this.planForm(s));
    for (const p of s.plans) card.append(this.plan(s, p));
    return card;
  }

  private plan(s: ProfileSlot, p: ProfilePlan): HTMLElement {
    const path = this.store.profile?.path ?? 'track.profile';
    const name = el('span', { class: 'pf-plan-name', title: 'Open the plan in the profile\'s text' }, [p.name]);
    name.addEventListener('click', () => this.host.openFile(path, p.line));
    const filling = this.busy === `fill:${s.name}/${p.name}`;
    const row = el('div', { class: `pf-plan ${p.state}`, 'data-ent': `plan:${s.name}/${p.name}` }, [
      el('div', { class: 'pf-plan-head' }, [
        el('span', { class: `pf-state plan ${p.state}`, title: PLAN_TITLES[p.state] }, [p.state]),
        name,
        p.ran ? el('span', { class: 'pf-ran muted', title: `ran ${p.ran.at} by ${p.ran.by}`, 'data-ent': `file:${p.ran.file}` }, [p.ran.file]) : null,
        p.ran && p.sounds === false ? el('span', { class: 'pf-silent', title: 'Its tracks do not sound in the slot\'s bars, so it does not fill the slot.' }, ['silent in the slot\'s bars']) : null,
        el('span', { class: 'grow' }),
        p.state === 'written' || p.state === 'heard'
          ? button(filling ? 'Running…' : 'Fill', () => void this.fill(s, p), {
              cls: 'btn small primary',
              icon: 'run',
              title: 'Run these lines as one edit script. It is recorded in the journal and can be undone.',
            })
          : null,
      ]),
    ]);
    for (const n of p.notes) row.append(el('div', { class: 'pf-note' }, [n]));
    if (p.problem) row.append(el('div', { class: 'pf-problem' }, [p.problem]));
    if (p.lines.length) row.append(el('pre', { class: 'pf-lines' }, [p.lines.join('\n')]));
    if (p.heard?.length) row.append(el('div', { class: 'pf-heard', title: 'Measured on the audition that rendered exactly these lines' }, [`heard: ${meters(p.heard)}`]));
    return row;
  }

  private async hear(s: ProfileSlot): Promise<void> {
    if (!s.audition || this.busy) return;
    this.busy = `hear:${s.name}`;
    this.draw();
    try {
      await this.host.playPlan(s.audition, `slot ${s.name}`);
    } catch {
      /* the plan player said why */
    } finally {
      this.busy = null;
      await this.store.loadProfile();
    }
  }

  private async fill(s: ProfileSlot, p: ProfilePlan): Promise<void> {
    if (this.busy) return;
    this.busy = `fill:${s.name}/${p.name}`;
    this.draw();
    try {
      const r = await this.store.api.fillSlot(s.name, p.name);
      const now = r.profile.slots.find((x) => x.name === s.name);
      this.store.say(`${r.file}: ${s.name}: ${p.name} ran; the slot is ${now ? SLOT_WORDS[now.state] : 'gone'}`, now?.state === 'outside' ? 'warn' : 'info');
      await this.store.loadAll();
    } catch (e) {
      this.say(e, `${s.name}: ${p.name}`);
    } finally {
      this.busy = null;
      this.draw();
    }
  }

  private async fromSamples(s: ProfileSlot): Promise<void> {
    try {
      const plan = await this.host.samplePlan(s.where ? s.where.bars : null, namesIn(this.store.profile?.source ?? ''));
      if (!plan) return void this.store.say('select a sample in Samples first', 'warn');
      const r = await this.store.api.planSlot({ slot: s.name, plan });
      this.store.say(`${s.name}: planned ${r.plan}`);
      await this.store.loadProfile();
    } catch (e) {
      this.say(e, s.name);
    }
  }
}
