/**
 * MIDI out (machtig): the set's values sent to a MIDI port as it plays. A
 * deck is a channel; gain and EQ are control changes, sections are notes,
 * and the MIDI clock follows the set's tempo. The kernel sends it, on the
 * same clock as the audio: the live set's, or the render the page plays.
 */

import { el, clear } from '../dom';
import type { Store } from '../store';

export interface MidiMap {
  gain: number;
  high: number;
  mid: number;
  low: number;
  filter: number;
  playing_note: number;
  hold_note: number;
  section_notes: number[];
  controls: boolean;
  notes: boolean;
  clock: boolean;
  first_channel: number;
}

export interface MidiState {
  ports: string[];
  ports_error: string | null;
  port: string | null;
  open: string | null;
  map: MidiMap;
  sent: number;
  error: string | null;
  playing: boolean;
}

export class MidiPanel {
  readonly el = el('div', { class: 'midi-row' });
  private state: MidiState | null = null;
  private portSel = el('select', { title: 'The MIDI output the set is sent to' }) as HTMLSelectElement;
  private info = el('span', { class: 'midi-info' });
  private boxes: Record<'controls' | 'notes' | 'clock', HTMLInputElement> = {
    controls: el('input', { type: 'checkbox' }) as HTMLInputElement,
    notes: el('input', { type: 'checkbox' }) as HTMLInputElement,
    clock: el('input', { type: 'checkbox' }) as HTMLInputElement,
  };
  private timer = 0;

  constructor(
    private store: Store,
    private say: (text: string, bad?: boolean) => void,
  ) {
    this.portSel.addEventListener('change', () => void this.put());
    for (const b of Object.values(this.boxes)) b.addEventListener('change', () => void this.put());
    const label = (b: HTMLInputElement, text: string, title: string) => el('label', { class: 'midi-box', title }, [b, ` ${text}`]);
    this.el.append(
      el('span', { class: 'midi-title' }, ['MIDI out']),
      this.portSel,
      label(this.boxes.controls, 'controls', 'Gain and EQ as control changes, one channel per deck'),
      label(this.boxes.notes, 'notes', 'A note held while a deck plays or holds a loop; a note at each section'),
      label(this.boxes.clock, 'clock', 'MIDI clock at the set tempo, with start, stop and song position'),
      this.info,
    );
    void this.refresh();
    // the sent count moves while the set plays
    this.timer = window.setInterval(() => {
      if (this.state?.playing || this.state?.open) void this.refresh();
    }, 2000);
  }

  async refresh(): Promise<void> {
    const s = await this.store.api.get<MidiState>('/api/app/midi').catch(() => null);
    if (!s) return;
    this.state = s;
    this.draw();
  }

  private draw(): void {
    const s = this.state;
    if (!s) return;
    const want = s.port ?? '';
    const names = [...s.ports];
    if (s.port && !names.includes(s.port)) names.push(s.port);
    const current = [...this.portSel.options].map((o) => o.value).join('\n');
    if (current !== ['', ...names].join('\n')) {
      clear(this.portSel);
      this.portSel.append(el('option', { value: '' }, ['off']));
      for (const n of names) this.portSel.append(el('option', { value: n }, [n]));
    }
    this.portSel.value = want;
    for (const k of ['controls', 'notes', 'clock'] as const) {
      this.boxes[k].checked = s.map[k];
      this.boxes[k].disabled = !s.port;
    }
    const bits: string[] = [];
    if (s.ports_error) bits.push(`no MIDI here: ${s.ports_error}`);
    else if (!s.ports.length) bits.push('no MIDI outputs on this machine');
    if (s.port) {
      bits.push(s.open === s.port ? 'open' : 'not open');
      if (s.playing) bits.push('playing');
      bits.push(`${s.sent} sent`);
    }
    if (s.error) bits.push(s.error);
    this.info.textContent = bits.join(' · ');
    this.info.classList.toggle('bad', !!s.error || (!!s.port && s.open !== s.port));
  }

  private async put(): Promise<void> {
    if (!this.state) return;
    const map = { ...this.state.map };
    for (const k of ['controls', 'notes', 'clock'] as const) map[k] = this.boxes[k].checked;
    const port = this.portSel.value || null;
    try {
      this.state = await this.store.api.put<MidiState>('/api/app/midi', { port, map });
      this.draw();
    } catch (e) {
      this.say(`MIDI: ${(e as Error).message}`, true);
      void this.refresh();
    }
  }

  /** The page plays a render: bar `bar` sounds at local time `atMs`; null when it stops. */
  async transport(t: { bar: number; atMs: number } | null): Promise<void> {
    if (!this.state?.port) return;
    const body = t ? { playing: true, bar: t.bar, at_ms: Math.round(t.atMs) } : { playing: false };
    this.state = await this.store.api.post<MidiState>('/api/app/midi/transport', body).catch(() => this.state);
    this.draw();
  }

  dispose(): void {
    clearInterval(this.timer);
  }
}
