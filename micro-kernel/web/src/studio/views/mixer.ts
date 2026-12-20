/**
 * The mixer: a strip per track, grouped by the bus it feeds, then the bus
 * strips and the master. Every control writes a patch to the session; the
 * kernel applies it whole or not at all. What the strips show under the
 * fader is measured, not metered live: the last render's values, each with
 * the resolution it was measured at.
 */

import { el, clear } from '../dom';
import { targetOf, type Insert, type Margin, type Measurement, type PatchOp, type Strip } from '../api';
import type { Store } from '../store';
import { button, type Tab } from '../workbench';

interface Param {
  key: string;
  label: string;
  min: number;
  max: number;
  step: number;
  def: number | boolean;
  unit?: string;
}

/** The inserts, their parameters and defaults; mirrors daw/session.rs. */
export const EFFECTS: Record<string, { label: string; params: Param[] }> = {
  eq: {
    label: 'EQ',
    params: [
      { key: 'hp_hz', label: 'high-pass', min: 0, max: 1000, step: 1, def: 0, unit: 'Hz' },
      { key: 'low_hz', label: 'low freq', min: 20, max: 500, step: 1, def: 100, unit: 'Hz' },
      { key: 'low_db', label: 'low gain', min: -18, max: 18, step: 0.1, def: 0, unit: 'dB' },
      { key: 'mid_hz', label: 'mid freq', min: 100, max: 10000, step: 1, def: 1000, unit: 'Hz' },
      { key: 'mid_db', label: 'mid gain', min: -18, max: 18, step: 0.1, def: 0, unit: 'dB' },
      { key: 'mid_q', label: 'mid Q', min: 0.1, max: 10, step: 0.05, def: 0.7 },
      { key: 'high_hz', label: 'high freq', min: 1000, max: 18000, step: 10, def: 8000, unit: 'Hz' },
      { key: 'high_db', label: 'high gain', min: -18, max: 18, step: 0.1, def: 0, unit: 'dB' },
      { key: 'lp_hz', label: 'low-pass', min: 0, max: 20000, step: 10, def: 0, unit: 'Hz' },
    ],
  },
  compressor: {
    label: 'Compressor',
    params: [
      { key: 'threshold_db', label: 'threshold', min: -60, max: 0, step: 0.1, def: -18, unit: 'dB' },
      { key: 'ratio', label: 'ratio', min: 1, max: 20, step: 0.1, def: 4 },
      { key: 'attack_ms', label: 'attack', min: 0, max: 200, step: 0.1, def: 10, unit: 'ms' },
      { key: 'release_ms', label: 'release', min: 1, max: 2000, step: 1, def: 120, unit: 'ms' },
      { key: 'knee_db', label: 'knee', min: 0, max: 24, step: 0.5, def: 6, unit: 'dB' },
      { key: 'makeup_db', label: 'makeup', min: -12, max: 24, step: 0.1, def: 0, unit: 'dB' },
      { key: 'mix', label: 'mix', min: 0, max: 1, step: 0.01, def: 1 },
    ],
  },
  saturate: {
    label: 'Saturate',
    params: [
      { key: 'drive_db', label: 'drive', min: 0, max: 36, step: 0.1, def: 6, unit: 'dB' },
      { key: 'output_db', label: 'output', min: -24, max: 12, step: 0.1, def: 0, unit: 'dB' },
      { key: 'mix', label: 'mix', min: 0, max: 1, step: 0.01, def: 1 },
    ],
  },
  delay: {
    label: 'Delay',
    params: [
      { key: 'beats', label: 'time', min: 0, max: 4, step: 0.125, def: 0.75, unit: 'beats' },
      { key: 'time_ms', label: 'or ms', min: 0, max: 2000, step: 1, def: 0, unit: 'ms' },
      { key: 'feedback', label: 'feedback', min: 0, max: 0.98, step: 0.01, def: 0.35 },
      { key: 'damp_hz', label: 'damping', min: 200, max: 18000, step: 10, def: 6000, unit: 'Hz' },
      { key: 'mix', label: 'mix', min: 0, max: 1, step: 0.01, def: 0.2 },
      { key: 'ping_pong', label: 'ping-pong', min: 0, max: 1, step: 1, def: true },
    ],
  },
  reverb: {
    label: 'Reverb',
    params: [
      { key: 'size', label: 'size', min: 0, max: 1, step: 0.01, def: 0.7 },
      { key: 'damping', label: 'damping', min: 0, max: 1, step: 0.01, def: 0.4 },
      { key: 'predelay_ms', label: 'pre-delay', min: 0, max: 200, step: 1, def: 15, unit: 'ms' },
      { key: 'width', label: 'width', min: 0, max: 1, step: 0.01, def: 1 },
      { key: 'mix', label: 'mix', min: 0, max: 1, step: 0.01, def: 0.2 },
    ],
  },
  width: {
    label: 'Width',
    params: [
      { key: 'width', label: 'width', min: 0, max: 2, step: 0.01, def: 1 },
      { key: 'mono_below_hz', label: 'mono below', min: 0, max: 500, step: 1, def: 0, unit: 'Hz' },
    ],
  },
  limiter: {
    label: 'Limiter',
    params: [
      { key: 'input_db', label: 'input', min: -12, max: 24, step: 0.1, def: 0, unit: 'dB' },
      { key: 'ceiling_db', label: 'ceiling', min: -12, max: 0, step: 0.1, def: -1, unit: 'dBFS' },
      { key: 'release_ms', label: 'release', min: 1, max: 1000, step: 1, def: 80, unit: 'ms' },
      { key: 'lookahead_ms', label: 'look-ahead', min: 0.5, max: 20, step: 0.1, def: 5, unit: 'ms' },
    ],
  },
  clip: {
    label: 'Clipper',
    params: [
      { key: 'input_db', label: 'input', min: -12, max: 24, step: 0.1, def: 0, unit: 'dB' },
      { key: 'ceiling_db', label: 'ceiling', min: -12, max: 0, step: 0.1, def: -1, unit: 'dBFS' },
      { key: 'knee_db', label: 'knee', min: 0.1, max: 12, step: 0.1, def: 3, unit: 'dB' },
    ],
  },
};

function value(ms: Measurement[] | undefined, ch: string): Measurement | undefined {
  return ms?.find((m) => m.channel === ch);
}

export class MixerTab implements Tab {
  readonly id = 'mixer';
  readonly title = 'Mixer';
  readonly icon = 'mixer';
  readonly el = el('div', { class: 'mixer' });
  private strips = el('div', { class: 'strips' });
  private popover: HTMLElement | null = null;
  private unsubs: (() => void)[] = [];

  constructor(private store: Store) {
    this.el.append(this.strips);
    this.unsubs.push(
      store.on('session', () => this.draw()),
      store.on('renders', () => this.draw()),
      store.on('margins', () => this.draw()),
      store.on('reference', () => this.draw()),
    );
    this.draw();
  }

  private async send(ops: PatchOp[]) {
    try {
      this.store.session = await this.store.api.patch(ops);
      this.store.emit('session');
    } catch (e) {
      this.store.say(`mixer: ${(e as Error).message}`, 'error');
    }
  }

  private draw() {
    const s = this.store.session;
    const scroll = this.strips.scrollLeft;
    clear(this.strips);
    if (!s) {
      this.strips.append(el('div', { class: 'hint pad' }, ['No session.']));
      return;
    }
    const latest = this.store.latest();
    const measured = (kind: string, id: string) => latest?.bounces.find((b) => b.kind === kind && b.id === id)?.measurements;
    const margins = (kind: string, id: string) => this.store.margins.filter((m) => m.bound_to === `${kind}:${id}`);
    for (const bus of s.buses) {
      const group = el('div', { class: 'strip-group' });
      for (const t of s.tracks.filter((t) => t.bus === bus.id)) {
        group.append(this.strip('track', t.id, t.name, t.colour, t, measured('track', t.id), []));
      }
      group.append(this.strip('bus', bus.id, bus.name, bus.colour, bus, measured('bus', bus.id), margins('bus', bus.id)));
      this.strips.append(group);
    }
    const orphans = s.tracks.filter((t) => !s.buses.some((b) => b.id === t.bus));
    if (orphans.length) {
      const group = el('div', { class: 'strip-group' });
      for (const t of orphans) group.append(this.strip('track', t.id, t.name, t.colour, t, undefined, []));
      this.strips.append(group);
    }
    const tail = el('div', { class: 'strip-group master' }, [
      this.strip('master', 'master', 'Master', '#e0e0e0', s.master, measured('master', 'master'), margins('master', 'master')),
    ]);
    if (this.store.reference) tail.append(this.referenceStrip(measured('master', 'master')));
    this.strips.append(tail);
    this.strips.scrollLeft = scroll;
  }

  private strip(
    kind: 'track' | 'bus' | 'master',
    id: string,
    name: string,
    colour: string,
    st: Strip,
    ms: Measurement[] | undefined,
    mg: Margin[],
  ): HTMLElement {
    const target = targetOf(kind, id);
    const node = el('div', { class: `strip ${kind}`, 'data-ent': target });
    node.append(el('div', { class: 'strip-colour', style: `background:${colour}` }));
    node.append(el('div', { class: 'strip-name', title: name }, [name]));

    // inserts
    const slots = el('div', { class: 'slots' });
    st.inserts.forEach((ins, i) => {
      const slot = el('div', { class: `slot${ins.bypass ? ' bypassed' : ''}`, title: 'Click to edit' });
      const by = el('span', { class: 'slot-by', title: ins.bypass ? 'Bypassed: click to enable' : 'Click to bypass' }, ['●']);
      by.addEventListener('click', (e) => {
        e.stopPropagation();
        void this.send([{ op: 'update_insert', target, index: i, effect: { ...ins, bypass: !ins.bypass } }]);
      });
      const x = el('span', { class: 'slot-x', title: 'Remove' }, ['×']);
      x.addEventListener('click', (e) => {
        e.stopPropagation();
        void this.send([{ op: 'remove_insert', target, index: i }]);
      });
      const keyed = ins.type === 'compressor' && Array.isArray(ins.sidechain) && ins.sidechain.length > 0;
      if (keyed) slot.title = `Sidechain: ducks under ${(ins.sidechain as string[]).join(', ')}. Click to edit`;
      slot.append(by, el('span', { class: 'grow' }, [`${EFFECTS[ins.type]?.label ?? ins.type}${keyed ? ' ⇠' : ''}`]), x);
      slot.addEventListener('click', () => this.editInsert(slot, target, i, ins));
      slots.append(slot);
    });
    const add = el('select', { class: 'slot-add', title: 'Add an insert' }) as HTMLSelectElement;
    add.append(el('option', { value: '' }, ['+ insert']));
    for (const [k, v] of Object.entries(EFFECTS)) add.append(el('option', { value: k }, [v.label]));
    add.addEventListener('change', () => {
      if (add.value) void this.send([{ op: 'insert', target, effect: { type: add.value } }]);
    });
    slots.append(add);
    node.append(slots);

    // pan
    const pan = el('input', { type: 'range', min: '-1', max: '1', step: '0.01', class: 'pan', title: 'Pan (double-click: centre)' }) as HTMLInputElement;
    pan.value = String(st.pan);
    const panLabel = el('div', { class: 'strip-small' }, [panText(st.pan)]);
    pan.addEventListener('input', () => (panLabel.textContent = panText(Number(pan.value))));
    pan.addEventListener('change', () => void this.send([{ op: 'set', target, field: 'pan', value: Number(pan.value) }]));
    pan.addEventListener('dblclick', () => void this.send([{ op: 'set', target, field: 'pan', value: 0 }]));
    node.append(pan, panLabel);

    // fader
    const fader = el('input', { type: 'range', min: '-60', max: '12', step: '0.1', class: 'fader', title: 'Gain (double-click: 0 dB)' }) as HTMLInputElement;
    fader.value = String(st.gain_db);
    const gainLabel = el('div', { class: 'strip-gain' }, [dbText(st.gain_db)]);
    fader.addEventListener('input', () => (gainLabel.textContent = dbText(Number(fader.value))));
    fader.addEventListener('change', () => void this.send([{ op: 'set', target, field: 'gain_db', value: Number(fader.value) }]));
    fader.addEventListener('dblclick', () => void this.send([{ op: 'set', target, field: 'gain_db', value: 0 }]));
    node.append(el('div', { class: 'fader-wrap' }, [fader]), gainLabel);

    // mute / solo
    if (kind !== 'master') {
      const m = el('button', { class: `ms${st.mute ? ' on mute' : ''}` }, ['M']);
      const so = el('button', { class: `ms${st.solo ? ' on solo' : ''}` }, ['S']);
      m.addEventListener('click', () => void this.send([{ op: 'set', target, field: 'mute', value: !st.mute }]));
      so.addEventListener('click', () => void this.send([{ op: 'set', target, field: 'solo', value: !st.solo }]));
      node.append(el('div', { class: 'ms-row' }, [m, so]));
    } else {
      node.append(el('div', { class: 'ms-row' }, [el('button', { class: `ms${st.mute ? ' on mute' : ''}` }, ['M'])]));
      (node.lastChild!.firstChild as HTMLElement).addEventListener('click', () =>
        void this.send([{ op: 'set', target, field: 'mute', value: !st.mute }]),
      );
    }

    // measured
    if (ms) {
      const lines: [string, string, Measurement | undefined][] = [
        ['LUFS', 'I', value(ms, 'loudness.integrated')],
        ['dBTP', 'TP', value(ms, 'loudness.true_peak')],
        ['LU', 'LRA', value(ms, 'loudness.range')],
        ['dB', 'crest', value(ms, 'level.crest')],
      ];
      const box = el('div', { class: 'measured', title: 'From the last render, each value ± the resolution it was measured at' });
      for (const [unit, label, m] of lines) {
        if (!m) continue;
        box.append(el('div', { class: 'mrow' }, [el('span', { class: 'muted' }, [label]), el('span', {}, [`${m.value.toFixed(1)}`]), el('span', { class: 'muted' }, [unit])]));
      }
      node.append(box);
    }
    if (mg.length) {
      const counts = { inside: 0, outside: 0, unresolved: 0 } as Record<string, number>;
      for (const m of mg) counts[m.state] = (counts[m.state] ?? 0) + 1;
      node.append(
        el('div', { class: 'margins-mini', title: mg.map((m) => `${m.construct}.${m.target}: ${m.state}${m.margin !== null ? ` (${m.margin >= 0 ? '+' : ''}${m.margin.toFixed(3)} ± ${m.floor})` : ''}`).join('\n') }, [
          counts.inside ? el('span', { class: 'st inside' }, [`${counts.inside} in`]) : null,
          counts.outside ? el('span', { class: 'st outside' }, [`${counts.outside} out`]) : null,
          counts.unresolved ? el('span', { class: 'st unresolved' }, [`${counts.unresolved} ?`]) : null,
        ]),
      );
    }
    return node;
  }

  /** The released master: what the mix is measured against. Read-only. */
  private referenceStrip(master: Measurement[] | undefined): HTMLElement {
    const ref = this.store.referenceMeasurements;
    const node = el('div', { class: 'strip reference', title: this.store.reference?.file ?? '' });
    node.append(el('div', { class: 'strip-colour', style: 'background:#e2b53e' }), el('div', { class: 'strip-name' }, ['★ Reference']));
    node.append(el('div', { class: 'muted small center' }, [this.store.reference?.name ?? '']));
    const rows: [string, string, string][] = [
      ['I', 'loudness.integrated', 'LUFS'],
      ['TP', 'loudness.true_peak', 'dBTP'],
      ['LRA', 'loudness.range', 'LU'],
      ['crest', 'level.crest', 'dB'],
      ['corr', 'stereo.correlation', ''],
      ['centr', 'spectrum.centroid', 'Hz'],
    ];
    const box = el('div', { class: 'measured', title: 'Reference, and the latest render\'s difference from it' });
    box.append(el('div', { class: 'mrow3 head' }, [el('span', {}, ['']), el('span', {}, ['ref']), el('span', {}, ['Δ render'])]));
    for (const [label, ch, unit] of rows) {
      const r = value(ref, ch);
      if (!r) continue;
      const m = value(master, ch);
      const d = m ? m.value - r.value : null;
      const digits = ch.includes('centroid') ? 0 : ch.includes('correlation') ? 2 : 1;
      box.append(
        el('div', { class: 'mrow3', title: `${ch}: reference ${r.value.toFixed(3)} ${unit} ± ${r.floor.toPrecision(2)}` }, [
          el('span', { class: 'muted' }, [label]),
          el('span', {}, [r.value.toFixed(digits)]),
          el('span', { class: d === null ? 'muted' : Math.abs(d) <= r.floor ? 'muted' : d > 0 ? 'up' : 'down' }, [d === null ? '—' : `${d > 0 ? '+' : ''}${d.toFixed(digits)}`]),
        ]),
      );
    }
    node.append(box);
    if (!ref.length) node.append(el('div', { class: 'muted small center' }, ['measuring…']));
    return node;
  }

  private editInsert(anchor: HTMLElement, target: string, index: number, ins: Insert) {
    this.popover?.remove();
    const spec = EFFECTS[ins.type];
    if (!spec) return;
    const pop = el('div', { class: 'popover' });
    pop.append(el('div', { class: 'pop-title' }, [`${spec.label} · ${target}`]));
    const draft: Insert = { ...ins };
    for (const p of spec.params) {
      const cur = (ins[p.key] ?? p.def) as number | boolean;
      const row = el('div', { class: 'pop-row' });
      row.append(el('label', {}, [p.label]));
      if (typeof p.def === 'boolean') {
        const cb = el('input', { type: 'checkbox' }) as HTMLInputElement;
        cb.checked = Boolean(cur);
        cb.addEventListener('change', () => (draft[p.key] = cb.checked));
        row.append(cb);
      } else {
        const r = el('input', { type: 'range', min: String(p.min), max: String(p.max), step: String(p.step) }) as HTMLInputElement;
        const n = el('input', { type: 'number', class: 'num', min: String(p.min), max: String(p.max), step: String(p.step) }) as HTMLInputElement;
        r.value = n.value = String(cur);
        r.addEventListener('input', () => {
          n.value = r.value;
          draft[p.key] = Number(r.value);
        });
        n.addEventListener('change', () => {
          r.value = n.value;
          draft[p.key] = Number(n.value);
        });
        row.append(r, n, el('span', { class: 'muted unit' }, [p.unit ?? '']));
      }
      pop.append(row);
    }
    if (ins.type === 'compressor') {
      // the sidechain: the detector listens to these tracks/buses instead
      const row = el('div', { class: 'pop-row', title: 'Track or bus ids, comma-separated. The compressor then ducks this strip under them (heard on a bus or the master).' });
      const ids = el('input', { type: 'text', class: 'num', placeholder: 'own signal', style: 'grid-column: span 3; width: auto' }) as HTMLInputElement;
      ids.value = ((ins.sidechain as string[] | undefined) ?? []).join(', ');
      ids.addEventListener('change', () => {
        const list = ids.value.split(',').map((s) => s.trim()).filter(Boolean);
        if (list.length) draft.sidechain = list;
        else delete draft.sidechain;
      });
      row.append(el('label', {}, ['key']), ids);
      pop.append(row);
    }
    const close = () => {
      pop.remove();
      this.popover = null;
    };
    pop.append(
      el('div', { class: 'row end' }, [
        button('Cancel', close, { cls: 'btn small' }),
        button('Apply', () => {
          void this.send([{ op: 'update_insert', target, index, effect: draft }]);
          close();
        }, { cls: 'btn small primary' }),
      ]),
    );
    const r = anchor.getBoundingClientRect();
    pop.style.left = `${Math.min(r.left, window.innerWidth - 340)}px`;
    pop.style.top = `${Math.min(r.bottom + 4, window.innerHeight - 40 - spec.params.length * 30 - 80)}px`;
    document.body.append(pop);
    this.popover = pop;
    setTimeout(() => {
      const away = (e: MouseEvent) => {
        if (!pop.contains(e.target as Node)) {
          close();
          window.removeEventListener('mousedown', away);
        }
      };
      window.addEventListener('mousedown', away);
    });
  }

  dispose(): void {
    this.unsubs.forEach((u) => u());
    this.popover?.remove();
  }
}

function dbText(db: number): string {
  return `${db > 0 ? '+' : ''}${db.toFixed(1)} dB`;
}

function panText(p: number): string {
  if (Math.abs(p) < 0.005) return 'C';
  return `${Math.round(Math.abs(p) * 100)}${p < 0 ? 'L' : 'R'}`;
}
