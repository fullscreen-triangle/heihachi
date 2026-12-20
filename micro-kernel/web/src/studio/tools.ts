/**
 * The assistant's tools, run here in the page through the same API the
 * rest of the studio uses. Reading is immediate; anything that changes the
 * project (a file, the mix) waits for the user's approval in the chat
 * unless they have allowed changes.
 */

import type { Insert, Measurement, RenderReport, ShapeData, TreeNode } from './api';
import type { Player } from './player';
import type { Store } from './store';

export interface ToolHost {
  store: Store;
  player: Player;
  /** Play a rendered sequence (a match's audition). */
  playReport?: (report: import('./plan').PlanReport) => Promise<void>;
  /** Render and play a plan; resolves when it starts playing. */
  playPlan?: (source: string, name: string) => Promise<import('./plan').PlanReport>;
  /** Ask the user. Resolves true when they approve. */
  approve(title: string, detail: HTMLElement | string): Promise<boolean>;
  /** A file the assistant wrote: refresh its tab if it is open. */
  fileWritten(path: string, content: string): void;
}

/** Whether a tool changes the project, and so needs approval. */
export const CHANGES = new Set(['write_file', 'write_edit', 'undo_edit', 'tag', 'tag_samples', 'plan_slot', 'fill_slot']);

const r3 = (x: number) => Math.round(x * 1000) / 1000;

function compact(ms: Measurement[]) {
  const keep = ['loudness.integrated', 'loudness.true_peak', 'loudness.range', 'loudness.short_term_max', 'level.peak', 'level.rms', 'level.crest', 'spectrum.centroid', 'spectrum.low_ratio', 'stereo.correlation'];
  const out: Record<string, string> = {};
  for (const m of ms) if (keep.includes(m.channel)) out[m.channel] = `${r3(m.value)} ${m.unit} ±${m.floor.toPrecision(2)}`.trim();
  return out;
}

function flatten(nodes: TreeNode[], out: string[] = []): string[] {
  for (const n of nodes) {
    if (n.dir) flatten(n.children ?? [], out);
    else out.push(n.path);
  }
  return out;
}

function renderSummary(r: RenderReport) {
  return {
    revision: r.revision,
    seconds_to_render: r.elapsed_ms / 1000,
    master: compact(r.bounces.find((b) => b.kind === 'master')?.measurements ?? []),
    buses: Object.fromEntries(r.bounces.filter((b) => b.kind === 'bus').map((b) => [b.id, compact(b.measurements)])),
    margins: r.margins
      .filter((m) => m.state !== 'unbound')
      .map((m) => `${m.file}:${m.construct}.${m.target} ${m.relation} ${m.bound} → ${m.value === null ? '—' : r3(m.value)}, margin ${m.margin === null ? '—' : r3(m.margin)} ±${m.floor}, ${m.state}`),
    notes: r.notes,
  };
}

async function waitForRender(store: Store, revision: string): Promise<RenderReport> {
  const t0 = Date.now();
  for (;;) {
    await new Promise((r) => setTimeout(r, 1000));
    const s = await store.api.renderStatus();
    if (!s.rendering) break;
    if (Date.now() - t0 > 600_000) throw new Error('render took more than ten minutes');
  }
  await store.loadRenders();
  await store.loadMargins();
  const r = store.renders.find((x) => x.revision === revision);
  if (!r) throw new Error(`render ${revision} failed; see the Output panel`);
  return r;
}

type Frames = Record<string, unknown>;

function timeline(f: Frames, from: number, to: number, win: number, offset: number) {
  const t = f.t as number[];
  const st = f.short_term as number[];
  const rms = f.rms_db as number[];
  const pk = f.peak_db as number[];
  const cen = f.centroid as number[];
  const dom = f.dominant as string[] | undefined;
  const rows: Record<string, unknown>[] = [];
  for (let a = from; a < to; a += win) {
    const idx: number[] = [];
    for (let i = 0; i < t.length; i++) {
      const s = t[i] + offset;
      if (s > a && s <= a + win) idx.push(i);
    }
    if (!idx.length) continue;
    const loud = idx.map((i) => st[i]).filter((x) => x > -70);
    const counts = new Map<string, number>();
    if (dom) for (const i of idx) counts.set(dom[i], (counts.get(dom[i]) ?? 0) + 1);
    const top = [...counts.entries()].sort((x, y) => y[1] - x[1])[0]?.[0];
    const powerMean = (xs: number[]) => (xs.length ? 10 * Math.log10(xs.reduce((s, x) => s + 10 ** (x / 10), 0) / xs.length) : null);
    rows.push({
      at: `${Math.floor(a / 60)}:${String(Math.floor(a % 60)).padStart(2, '0')}`,
      from_s: r3(a),
      short_term_lufs: loud.length ? r3(powerMean(loud)!) : 'silent',
      rms_dbfs: r3(powerMean(idx.map((i) => rms[i]).filter((x) => x > -119)) ?? -120),
      peak_dbfs: r3(Math.max(...idx.map((i) => pk[i]))),
      centroid_hz: Math.round(idx.reduce((s, i) => s + cen[i], 0) / idx.length),
      ...(top ? { loudest_bus: top } : {}),
    });
  }
  return rows;
}

export async function runTool(host: ToolHost, name: string, args: Record<string, unknown>): Promise<unknown> {
  const { store, player } = host;
  const api = store.api;
  switch (name) {
    case 'get_session': {
      const s = await api.session();
      const barFrames = ((4 * 60) / s.tempo) * s.sample_rate;
      const sec = (n: number) => r3(n / s.sample_rate);
      const strip = (x: { gain_db: number; pan: number; mute: boolean; solo: boolean; inserts: unknown[] }) => ({
        gain_db: x.gain_db,
        pan: x.pan,
        ...(x.mute ? { mute: true } : {}),
        ...(x.solo ? { solo: true } : {}),
        ...(x.inserts.length ? { inserts: x.inserts } : {}),
      });
      return {
        name: s.name,
        sample_rate: s.sample_rate,
        tempo: s.tempo,
        song_seconds: r3(store.songLength()),
        reference: s.reference ? { name: s.reference.name, starts_s: sec(s.reference.offset), length_s: r3(s.reference.frames / s.reference.sample_rate) } : null,
        master: strip(s.master),
        buses: s.buses.map((b) => ({ id: b.id, ...strip(b) })),
        tracks: s.tracks.map((t) => ({
          id: t.id,
          bus: t.bus,
          // where it plays, in bars counted from 1
          bars: (t.clips?.length ? t.clips : [{ start: t.offset, source: 0, length: t.frames }]).map(
            (c) => `${Math.floor(c.start / barFrames) + 1}-${Math.ceil((c.start + c.length) / barFrames)}`,
          ),
          ...strip(t),
        })),
        sections: (s.sections ?? []).map((x) => ({ id: x.id, name: x.name, kind: x.kind, bars: `${x.start_bar + 1}-${x.end_bar}`, source: x.source })),
      };
    }
    case 'resolve': {
      const usePointer = args.use_pointer !== false;
      const p = usePointer ? store.pointer : null;
      const r = await api.resolve(String(args.words ?? ''), p ? { start: p.start, end: p.end, tracks: p.tracks, entities: p.entities } : null, (args.guess as string[]) ?? []);
      const d = r.determination;
      if (d.deposited.length) void store.loadTags();
      return {
        state: d.state,
        pointing_at: p ? p.label : null,
        ...(d.state === 'convergent' ? { found: r.class } : {}),
        ...(d.state === 'contested' ? { classes: r.classes, note: 'the probes disagree: ask the user which they mean' } : {}),
        ...(d.state === 'empty' ? { note: 'nothing matched; ask the user to point at it in the arrangement' } : {}),
        probes: d.probes.filter((x) => x.invoked).map((x) => ({ probe: x.name, reached: x.reached.slice(0, 6) })),
        ...(d.deposited.length ? { recorded_words: d.deposited, record: d.record } : {}),
      };
    }
    case 'get_tags': {
      const g = store.tags ?? (await api.tags().catch(() => null));
      if (!g) return { error: 'no tags yet: the project has not been arranged' };
      const brief = (e: (typeof g.entities)[number]) => ({
        id: e.id,
        label: e.label,
        bars: `${e.start_bar + 1}-${e.end_bar}`,
        tags: store.tagsOf(e.id).slice(0, 10),
        ...(e.deposits.length ? { called: e.deposits } : {}),
      });
      if (args.entity) {
        const e = g.entities.find((x) => x.id === args.entity);
        if (!e) return { error: `no entity ${args.entity}` };
        return {
          ...brief(e),
          kind: e.kind,
          words: e.words,
          values: e.values.map((v) => g.values.find((x) => x.vid === v)).filter(Boolean).map((v) => ({ facet: v!.facet, value: v!.name, cues: v!.cues.slice(0, 5) })),
          concepts: g.concepts.filter((c) => c.extension.includes(e.id)).map((c) => c.names.join(' / ')).slice(0, 8),
        };
      }
      if (args.query) {
        const q = String(args.query).toLowerCase().split(/\W+/).filter((w) => w.length > 2);
        const hits = g.entities.filter((e) => q.some((w) => e.label.toLowerCase().includes(w) || e.words.some((x) => x.startsWith(w)) || e.deposits.some((x) => x.startsWith(w))));
        return { matches: hits.slice(0, 30).map(brief), total: hits.length };
      }
      return {
        stats: g.stats,
        sections: g.entities.filter((e) => e.kind === 'section').map(brief),
        buses: g.entities.filter((e) => e.kind === 'bus').map(brief),
        concepts: g.concepts.length,
        ...(g.note ? { note: g.note } : {}),
      };
    }
    case 'tag': {
      const entity = String(args.entity ?? '');
      const words = String(args.words ?? '');
      const e = store.entity(entity);
      if (!(await host.approve(`Tag ${e?.label ?? entity}`, `Record "${words}" as words for ${e?.label ?? entity}.`))) {
        return { tagged: false, reason: 'the user declined' };
      }
      const d = await api.deposit(entity, words);
      setTimeout(() => void store.loadTags(), 3000);
      return { tagged: true, record: d.record };
    }
    case 'list_files':
      return flatten(await api.tree()).filter((p) => !p.endsWith('.wav'));
    case 'read_file':
      return (await api.readFile(String(args.path))).source;
    case 'check_program':
      if (args.language === 'plan') return api.checkPlan(String(args.source));
      if (args.language === 'edit') return api.checkEdit(String(args.source));
      if (args.language === 'sketch') return api.post('/api/app/sketch/check', { source: String(args.source) });
      if (args.language === 'profile') return api.checkProfile(String(args.source));
      return api.check(args.language as 'sangoma' | 'mishima', String(args.source));
    case 'find_samples': {
      const q: Record<string, unknown> = {};
      for (const k of ['words', 'family', 'part', 'kind']) if (args[k]) q[k] = String(args[k]);
      if (Array.isArray(args.tags)) q.tags = args.tags.map(String);
      if (args.tempo) q.tempo = Number(args.tempo);
      q.limit = Math.min(100, Number(args.limit ?? 30));
      const r = await api.libraryFind(q);
      if (!r.roots) return { items: [], note: 'the library has no folders yet: the user adds them in Samples (the activity bar)' };
      return r;
    }
    case 'tag_samples': {
      const ids = Array.isArray(args.ids) ? args.ids.map(String) : [];
      const add = Array.isArray(args.add) ? args.add.map(String) : [];
      const remove = Array.isArray(args.remove) ? args.remove.map(String) : [];
      if (!ids.length || !(add.length || remove.length)) return { error: 'give ids and tags to add or remove' };
      const what = [add.length ? `add ${add.join(', ')}` : '', remove.length ? `remove ${remove.join(', ')}` : ''].filter(Boolean).join('; ');
      if (!(await host.approve(`Tag ${ids.length} sample${ids.length === 1 ? '' : 's'}`, `${what}:\n${ids.join('\n')}`))) {
        return { tagged: false, reason: 'the user declined' };
      }
      const changes = ids.flatMap((id) => [...add.map((tag) => ({ id, tag, on: true })), ...remove.map((tag) => ({ id, tag, on: false }))]);
      return await api.libraryTag(changes, 'assistant');
    }
    case 'list_examples': {
      const exs = await api.examples();
      return exs.map((e) => {
        const counts: Record<string, number> = {};
        for (const h of e.hits.filter((x) => !x.suggested)) counts[h.label] = (counts[h.label] ?? 0) + 1;
        return {
          example: e.slug,
          name: e.name,
          seconds: r3(e.seconds),
          regions: e.regions.map((r) => ({ id: r.id, label: r.label, alone: !!r.alone, from: r3(r.start), to: r3(r.end), ...(r.note ? { note: r.note } : {}) })),
          hits: counts,
        };
      });
    }
    case 'match_example': {
      const rep = await api.match({
        example: String(args.example),
        region: args.region ? String(args.region) : undefined,
        hits: args.hits ? String(args.hits) : undefined,
        target: String(args.target),
        from: Number(args.from_seconds),
        to: Number(args.to_seconds),
      });
      if (args.audition !== false && host.playReport) void host.playReport(rep.audition);
      const p = (x: { crest_db: number; width: number; centroid_hz: number }) => ({ crest_db: r3(x.crest_db), width: r3(x.width), centroid_hz: Math.round(x.centroid_hz) });
      return {
        compared: `${rep.target} ${r3(rep.from)}–${r3(rep.to)} s against ${rep.what}`,
        shape_distance_db: { before: r3(rep.distance_before), with_proposal: r3(rep.distance_after) },
        reference: p(rep.reference),
        yours: p(rep.before),
        with_proposal: p(rep.after),
        // the largest differences by band, before the proposal (positive: the reference has more)
        band_differences_db: rep.bands
          .map((f, i) => ({ hz: f, db: r3(rep.reference.bands[i] - rep.before.bands[i]) }))
          .filter((b) => b.hz >= 40 && b.hz <= 12500)
          .sort((a, b) => Math.abs(b.db) - Math.abs(a.db))
          .slice(0, 6),
        proposal_edit: rep.edit.join('\n'),
        notes: rep.notes,
        audition: args.audition === false ? 'not played' : 'playing: the reference, yours, yours with the proposal, the whole mix with it',
      };
    }
    case 'get_profile': {
      const p = await api.profile();
      if (!p.exists) return { exists: false, note: 'this project has no track.profile yet: plan_slot with a slot name starts one' };
      return {
        name: p.name,
        filled: `${p.filled} of ${p.of} slots`,
        slots: p.slots.map((s) => ({
          slot: s.name,
          state: s.state,
          filled_by: s.filled_by,
          where: s.where?.text,
          wants: s.wants,
          notes: s.notes,
          can_be_heard: !!s.audition,
          plans: s.plans.map((x) => ({
            plan: x.name,
            state: x.state,
            problem: x.problem,
            notes: x.notes,
            lines: x.lines,
            ran_as: x.ran?.file,
            sounds_in_the_slots_bars: x.sounds,
            heard: x.heard ? compact(x.heard) : undefined,
          })),
        })),
        diagnostics: p.diagnostics.map((d) => `line ${d.line}: ${d.message} (${d.remedy})`),
      };
    }
    case 'plan_slot': {
      const slot = String(args.slot ?? '').trim();
      if (!slot) return { error: 'give the slot\'s name' };
      const lines = Array.isArray(args.lines) ? args.lines.map(String).flatMap((l) => l.split('\n')).filter((l) => l.trim()) : [];
      const plan = args.plan ? { name: String(args.plan), note: args.plan_note ? String(args.plan_note) : undefined, lines } : undefined;
      if (!plan && lines.length) return { error: 'lines belong to a plan: give the plan a name' };
      const detail = [
        `slot ${slot}${args.where ? ` (${args.where})` : ''}`,
        plan ? `plan ${plan.name}${plan.note ? `: ${plan.note}` : ''}` : '',
        ...lines.map((l) => `  ${l}`),
      ]
        .filter(Boolean)
        .join('\n');
      if (!(await host.approve(plan ? `Plan for ${slot}` : `Add the slot ${slot}`, detail))) return { written: false, reason: 'the user declined' };
      const r = await api.planSlot({
        slot,
        where: args.where ? String(args.where) : undefined,
        wants: Array.isArray(args.wants) ? args.wants.map(String) : undefined,
        note: args.note ? String(args.note) : undefined,
        plan,
      });
      host.fileWritten('track.profile', r.profile.source);
      await store.loadProfile();
      const s = r.profile.slots.find((x) => x.name === slot);
      const x = s?.plans.find((q) => q.name === r.plan);
      return { written: true, slot, slot_state: s?.state, plan: r.plan, plan_state: x?.state, problem: x?.problem, can_be_heard: !!s?.audition };
    }
    case 'get_shape': {
      const bars = Array.isArray(args.bars) && args.bars.length === 2 ? (args.bars as number[]) : null;
      const bs = store.barSeconds;
      const r = await api.shape({
        target: String(args.target),
        ...(Array.isArray(args.add) && args.add.length ? { add: args.add as Insert[] } : {}),
        ...(bars ? { from: (bars[0] - 1) * bs, to: bars[1] * bs } : {}),
      });
      const side = (s: ShapeData) => ({
        peak_dbfs: s.peak_db,
        rms_dbfs: s.rms_db,
        crest_db: s.crest_db,
        within_20_db_of_peak_ms: Math.round(s.decay_s * 1000),
        // each octave's highest band
        octaves_dbfs: Object.fromEntries(
          Array.from({ length: Math.ceil(s.bands.length / 6) }, (_, o) => [`${Math.round(s.bands[o * 6])} Hz`, Math.max(...s.spectrum.slice(o * 6, o * 6 + 6))]),
        ),
      });
      return {
        target: r.target,
        bars: r.bars,
        seconds: r.before.shape.seconds,
        chain_now: r.before.chain.map((i) => i.type),
        as_it_is: side(r.before.shape),
        ...(r.after ? { through_the_inserts: side(r.after.shape), lines: r.lines } : {}),
        note: 'measured on a copy: nothing in the session changed',
      };
    }
    case 'hear_slot': {
      const p = await api.profile();
      const s = p.slots.find((x) => x.name === String(args.slot));
      if (!s) return { played: false, error: `no slot ${args.slot}`, slots: p.slots.map((x) => x.name) };
      if (!s.audition) return { played: false, error: 'the slot has no bars: add `where bars A-B` under it' };
      if (!host.playPlan) return { played: false, error: 'plans cannot be played here' };
      const report = await host.playPlan(s.audition, `slot ${s.name}`);
      await store.loadProfile();
      return {
        played: true,
        passes: report.passes.map((x) => ({ pass: x.name, loops: x.play, ...compact(x.measurements) })),
        not_heard: s.plans.filter((x) => x.state === 'words' || x.state === 'refused').map((x) => ({ plan: x.name, state: x.state, problem: x.problem })),
      };
    }
    case 'fill_slot': {
      const slot = String(args.slot ?? '');
      const plan = String(args.plan ?? '');
      const p = await api.profile();
      const x = p.slots.find((s) => s.name === slot)?.plans.find((q) => q.name === plan);
      if (!x) return { filled: false, error: `no plan ${plan} under slot ${slot}` };
      if (!x.lines.length) return { filled: false, error: 'the plan is words so far: write its lines with plan_slot first' };
      if (!(await host.approve(`Run ${slot}: ${plan}`, x.lines.join('\n')))) return { filled: false, reason: 'the user declined' };
      const r = await api.fillSlot(slot, plan, 'assistant');
      await store.loadAll();
      const s = r.profile.slots.find((q) => q.name === slot);
      return { ran_as: r.file, slot_state: s?.state, filled: s?.state === 'filled', note: s?.state === 'outside' ? 'it ran, but nothing it names sounds in the slot\'s bars: the slot is not filled' : undefined };
    }
    case 'play_plan': {
      const source = args.source ? String(args.source) : args.path ? (await api.readFile(String(args.path))).source : '';
      if (!source) return { error: 'give a path to a .plan file or its source' };
      const check = await api.checkPlan(source);
      if (!check.accepted) return { played: false, diagnostics: check.diagnostics };
      if (!host.playPlan) return { played: false, error: 'plans cannot be played here' };
      const report = await host.playPlan(source, String(args.path ?? 'plan'));
      const pick = (ms: { channel: string; value: number }[], c: string) => ms.find((m) => m.channel === c)?.value;
      return {
        played: true,
        passes: report.passes.map((p) => ({
          pass: p.name,
          summary: p.summary,
          loops: p.play === 0 ? 'until stopped' : p.play,
          integrated_lufs: r3(pick(p.measurements, 'loudness.integrated') ?? NaN),
          true_peak_dbtp: r3(pick(p.measurements, 'loudness.true_peak') ?? NaN),
          centroid_hz: Math.round(pick(p.measurements, 'spectrum.centroid') ?? NaN),
          low_ratio: r3(pick(p.measurements, 'spectrum.low_ratio') ?? NaN),
          correlation: r3(pick(p.measurements, 'stereo.correlation') ?? NaN),
        })),
        warnings: check.diagnostics.filter((d) => d.severity === 'warning').map((d) => `line ${d.line}: ${d.message}`),
      };
    }
    case 'write_file': {
      const path = String(args.path);
      const content = String(args.content ?? '');
      const lang = path.endsWith('.sgn') ? 'sangoma' : path.endsWith('.mma') ? 'mishima' : null;
      const check = lang ? await api.check(lang, content) : null;
      const verdict = check ? (check.accepted ? 'the compiler accepts it' : `the compiler refuses it: ${check.diagnostics.map((d) => d.rule).join(', ')}`) : '';
      const pre = document.createElement('pre');
      pre.textContent = content;
      const box = document.createElement('div');
      box.append(Object.assign(document.createElement('div'), { textContent: verdict, className: check && !check.accepted ? 'bad' : 'muted' }), pre);
      if (!(await host.approve(`Write ${path}`, box))) return { written: false, reason: 'the user declined' };
      await api.writeFile(path, content);
      host.fileWritten(path, content);
      await store.loadTree();
      if (path.startsWith('sangoma/')) await store.loadMargins();
      return { written: true, check };
    }
    case 'write_edit': {
      const title = String(args.title ?? 'edit').trim() || 'edit';
      const source = String(args.source ?? '');
      // the kernel checks it first: a refused script never reaches the user
      const check = await api.checkEdit(source);
      if (!check.accepted) {
        return { ran: false, refused: check.diagnostics.filter((d) => d.severity === 'error').map((d) => `line ${d.line}: ${d.message} (${d.remedy})`) };
      }
      const box = document.createElement('div');
      const pre = document.createElement('pre');
      pre.textContent = source;
      const what = document.createElement('div');
      what.className = 'muted';
      what.textContent = check.summary.join(' · ');
      box.append(pre, what);
      if (!(await host.approve(`Run edit: ${title}`, box))) return { ran: false, reason: 'the user declined' };
      const run = await api.runEdit(source, title, 'assistant');
      store.session = run.session;
      store.emit('session');
      await store.loadTree();
      return { ran: true, file: run.file, done: run.done, samples: run.samples.map(([n, f]) => `samples/${n}.wav (${r3(f / run.session.sample_rate)} s)`), note: 'render to hear and measure the change' };
    }
    case 'undo_edit': {
      const { entries } = await api.edits();
      const last = entries[entries.length - 1];
      if (!last) return { undone: false, reason: 'nothing to undo' };
      const said = last.file.endsWith('.json') ? `${last.file} (a change the kernel made)` : `${last.file} lines ${last.from}–${last.to}`;
      if (!(await host.approve('Undo the last edit', `Take back ${said}.`))) return { undone: false, reason: 'the user declined' };
      const r = await api.undoEdit();
      store.session = r.session;
      store.emit('session');
      return { undone: true, entry: r.undone };
    }
    case 'render': {
      const keep = (args.keep as 'master' | 'buses' | 'all') ?? 'buses';
      const { revision } = await api.render(keep);
      store.say(`assistant: rendering ${revision}`);
      return renderSummary(await waitForRender(store, revision));
    }
    case 'get_measurements': {
      const r = args.revision ? store.renders.find((x) => x.revision === args.revision) : store.latest();
      if (store.referenceMeasurements.length === 0) await store.loadReference();
      return {
        render: r ? renderSummary(r) : 'nothing rendered yet',
        reference: store.reference ? { name: store.reference.name, measurements: compact(store.referenceMeasurements) } : 'no reference set',
      };
    }
    case 'get_margins': {
      await store.loadMargins();
      return {
        revision: store.marginsRevision,
        margins: store.margins.map((m) => ({ file: m.file, construct: m.construct, bound_to: m.bound_to, target: `${m.target} ${m.relation} ${m.bound}`, value: m.value, margin: m.margin, floor: m.floor, state: m.state })),
      };
    }
    case 'get_timeline': {
      const source = (args.source as string) ?? 'render';
      const win = Math.max(0.5, Number(args.window_seconds ?? 4));
      const from = Math.max(0, Number(args.from_seconds ?? 0));
      const to = Number(args.to_seconds ?? store.songLength() + 1);
      if (source === 'reference') {
        const r = store.session?.reference;
        if (!r) return 'no reference set';
        return { source: 'reference', window_s: win, rows: timeline(await api.referenceFrames(), from, to, win, r.offset / store.rate) };
      }
      const rev = (args.revision as string) ?? store.latest()?.revision;
      if (!rev) return 'nothing rendered yet: render first';
      return { source: `render ${rev}`, window_s: win, rows: timeline(await api.frames(rev), from, to, win, 0) };
    }
    case 'play': {
      const at = Number(args.at_seconds ?? 0);
      const source = (args.source as 'render' | 'reference') ?? 'render';
      await player.playAt(at, source);
      return { playing: source, from_seconds: at };
    }
    default:
      return { error: `no tool named ${name}` };
  }
}
