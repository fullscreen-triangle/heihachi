/**
 * The studio's connection to its kernel.
 *
 * The page is served by the kernel it talks to, so there is one origin and
 * nothing to configure. The launcher opens the page with the token in the
 * URL fragment (`#t=...`); the fragment is never sent to a server. It is
 * moved into session storage and removed from the address bar at once.
 */

import type { CheckResult, Delta, Diagnostic } from './protocol';
import type { PlanReport } from './plan';

export type { CheckResult, Delta, Diagnostic };

export interface Measurement {
  channel: string;
  value: number;
  floor: number;
  unit: string;
}

export interface Insert {
  type: string;
  bypass?: boolean;
  [param: string]: unknown;
}

export interface Strip {
  gain_db: number;
  pan: number;
  mute: boolean;
  solo: boolean;
  inserts: Insert[];
}

export interface Track extends Strip {
  id: string;
  name: string;
  file: string;
  role: string;
  colour: string;
  offset: number;
  frames: number;
  channels: number;
  bus: string;
  /** Where parts of the stem play; empty means the whole stem from offset. */
  clips?: Clip[];
}

/** Part of a stem: `length` frames from `source` in the file, played from `start`. */
export interface Clip {
  start: number;
  source: number;
  length: number;
}

export interface Section {
  id: string;
  name: string;
  kind: string;
  start_bar: number;
  end_bar: number;
  /** stems | repeat | reference */
  source: string;
}

export interface Repeat {
  record_bars: [number, number];
  source_bars: [number, number];
  fit: number;
  present: string[];
  absent: string[];
  undetermined: string[];
}

export interface Arrangement {
  bar_frames: number;
  song_bars: number;
  stem_bars: number;
  sections: Section[];
  repeats: Repeat[];
  unexplained: [number, number][];
  own_fit_median: number;
  explained_threshold: number;
  clips: number;
  seconds: number;
}

export interface TagEntity {
  id: string;
  kind: 'bus' | 'track' | 'clip' | 'section';
  label: string;
  track?: string;
  bus?: string;
  start_bar: number;
  end_bar: number;
  words: string[];
  values: string[];
  deposits: string[];
}

export interface TagValue {
  vid: string;
  facet: string;
  name: string;
  cues: string[];
  carriers: number;
}

export interface TagConcept {
  id: string;
  names: string[];
  extension: string[];
  broader: string[];
}

export interface TagGraph {
  entities: TagEntity[];
  values: TagValue[];
  concepts: TagConcept[];
  cells: string[][];
  stats: {
    entities: number;
    pairs: number;
    value: number;
    certified: number;
    open: number;
    indiscernible: number;
    cells: number;
    facets: number;
    triples: number;
    generator: string;
    seconds: number;
    record: number;
  };
  note?: string;
}

/** A region of an example the user marked. */
export interface ExRegion {
  id: string;
  start: number;
  end: number;
  label: string;
  /** The labelled part plays alone here. */
  alone?: boolean;
  note?: string;
}

/** A hit the user marked (or one suggested and not yet kept). */
export interface ExHit {
  t: number;
  label: string;
  suggested?: boolean;
}

export interface Example {
  slug: string;
  name: string;
  original: string;
  seconds: number;
  sample_rate: number;
  channels: number;
  regions: ExRegion[];
  hits: ExHit[];
}

export interface Profile {
  bands: number[];
  rms_db: number;
  peak_db: number;
  crest_db: number;
  width: number;
  centroid_hz: number;
  seconds: number;
}

export interface MatchReport {
  example: string;
  what: string;
  target: string;
  from: number;
  to: number;
  bands: number[];
  reference: Profile;
  before: Profile;
  after: Profile;
  distance_before: number;
  distance_after: number;
  ops: PatchOp[];
  /** The proposal as edit-script lines. */
  edit: string[];
  notes: string[];
  audition: import('./plan').PlanReport;
  seconds: number;
}

export interface MatchRequest {
  example: string;
  region?: string;
  hits?: string;
  target: string;
  from: number;
  to: number;
}

/** What the user points at in the DAW. */
export interface Pointer {
  start?: number;
  end?: number;
  tracks?: string[];
  entities?: string[];
}

export interface Determination {
  state: 'convergent' | 'contested' | 'empty';
  class: string[];
  classes: string[][];
  probes: { name: string; invoked: boolean; reached: string[] }[];
  deposited: string[];
  record: number;
}

export interface Bus extends Strip {
  id: string;
  name: string;
  colour: string;
}

export interface Reference {
  name: string;
  file: string;
  offset: number;
  frames: number;
  channels: number;
  sample_rate: number;
}

export interface Session {
  reference?: Reference | null;
  name: string;
  sample_rate: number;
  tempo: number;
  tracks: Track[];
  buses: Bus[];
  master: Strip;
  tail_seconds: number;
  sections?: Section[];
  /** The song's key (`F minor`), set by `key = …` in an edit script. */
  key?: string;
  /** The bars Play goes round (first and last, from 1), set by `loop = bars 1-16`. */
  loop?: [number, number];
}

export interface Bounce {
  kind: 'master' | 'bus' | 'track';
  id: string;
  name: string;
  file: string;
  measurements: Measurement[];
}

export interface Margin {
  file: string;
  construct: string;
  bound_to: string;
  target: string;
  channel: string;
  relation: string;
  bound: number;
  value: number | null;
  margin: number | null;
  floor: number;
  state: 'inside' | 'outside' | 'unresolved' | 'unmeasured' | 'unbound';
  line: number;
}

export interface RenderReport {
  revision: string;
  session: string;
  created_unix: number;
  elapsed_ms: number;
  sample_rate: number;
  frames: number;
  bounces: Bounce[];
  margins: Margin[];
  notes: string[];
}

export interface TreeNode {
  name: string;
  path: string;
  dir: boolean;
  children?: TreeNode[];
}

export interface Provider {
  id: string;
  label: string;
  available: boolean;
  key_source: string | null;
}

export interface Info {
  version: string;
  home: string;
  project: string | null;
  projects: string[];
  providers: Provider[];
  rendering: boolean;
}

/** One run of an edit script: which file, what each line did. */
/** A plan under a slot of the profile (daw/profile.rs). */
export interface ProfilePlan {
  name: string;
  line: number;
  notes: string[];
  /** Lines of an edit script. */
  lines: string[];
  state: 'words' | 'written' | 'refused' | 'heard' | 'ran';
  problem?: string;
  ran?: { file: string; at: string; by: string };
  tracks: string[];
  sounds?: boolean;
  /** The meters of the last audition that rendered exactly these lines. */
  heard?: Measurement[];
}

export interface ProfileSlot {
  name: string;
  line: number;
  where?: { from: number; to: number; bars: [number, number]; text: string };
  wants: string[];
  notes: string[];
  state: 'open' | 'planned' | 'filled' | 'outside';
  filled_by?: string;
  plans: ProfilePlan[];
  /** A .plan that plays the slot's bars as they are, then under each plan not yet run. */
  audition?: string;
}

/** The track as slots to fill: `track.profile`, with what the project says about it. */
export interface TrackProfile {
  exists: boolean;
  path: string;
  name: string;
  slots: ProfileSlot[];
  filled: number;
  of: number;
  diagnostics: Diagnostic[];
  source: string;
}

/** One link between two things of the project, and why it holds (daw/links.rs). */
export interface Link {
  a: string;
  b: string;
  why: string;
}

/** The shape of a sound over a stretch (daw/shape.rs): all levels in dBFS. */
export interface ShapeData {
  seconds: number;
  rate: number;
  cols: number;
  /** Band centres in Hz, low to high. */
  bands: number[];
  /** The surface: grid[col * bands.length + band]. */
  grid: number[];
  /** The envelope: each slice's sample peak, and its RMS. */
  peak: number[];
  rms: number[];
  /** Each band's highest level. */
  spectrum: number[];
  peak_db: number;
  rms_db: number;
  crest_db: number;
  decay_s: number;
}

export interface ShapeSide {
  shape: ShapeData;
  chain: Insert[];
  gain_db: number;
}

export interface ShapeReport {
  target: string;
  from: number;
  to: number;
  bars: [number, number];
  tempo: number;
  before: ShapeSide;
  /** With the lines run; absent when nothing changes. */
  after?: ShapeSide | null;
  /** The whole script of the change. */
  lines: string[];
  chain_lines: string[];
  done: string[];
  /** The id the two sides' audio is served under. */
  heard: number;
  elapsed_ms: number;
}

export interface ShapeRequest {
  target: string;
  make?: string[];
  remake?: string[];
  /** The chain wanted: inserts, each with `was` (its number in the strip's chain) unless new. */
  chain?: (Insert & { was?: number })[];
  /** Inserts to put after the strip's own, when `chain` is left out. */
  add?: Insert[];
  gain_db?: number;
  from?: number;
  to?: number;
}

export interface EditRun {
  file: string;
  done: string[];
  samples: [string, number][];
  session: Session;
}

export interface JournalEntry {
  file: string;
  from: number;
  to: number;
  sha: string;
  by: string;
  at: string;
  after: string;
}

export type PatchOp =
  | { op: 'set'; target: string; field: 'gain_db' | 'pan' | 'mute' | 'solo'; value: number | boolean }
  | { op: 'insert'; target: string; effect: Insert; index?: number }
  | { op: 'update_insert'; target: string; index: number; effect: Insert }
  | { op: 'remove_insert'; target: string; index: number };

export interface ToolCall {
  id: string;
  name: string;
  arguments: string;
}

export type StreamEvent =
  | { type: 'text'; text: string }
  | { type: 'thinking'; text: string }
  | { type: 'tool_calls'; calls: ToolCall[]; reasoning: string }
  | { type: 'error'; message: string }
  | { type: 'done' };

/** A message as the provider sees it, tool calls and results included. */
export interface ChatMessage {
  role: 'user' | 'assistant' | 'tool';
  content: string | null;
  tool_calls?: { id: string; type: 'function'; function: { name: string; arguments: string } }[];
  tool_call_id?: string;
  reasoning_content?: string;
}

const KEY = 'heihachi.token';

function takeToken(): string | null {
  const m = location.hash.match(/[#&]t=([^&]+)/);
  if (m) {
    try {
      sessionStorage.setItem(KEY, m[1]);
    } catch {
      /* storage may be blocked; the token still lives in this page */
    }
    history.replaceState(null, '', location.pathname + location.search);
    return m[1];
  }
  try {
    return sessionStorage.getItem(KEY);
  } catch {
    return null;
  }
}

/** A sample in the library (daw/library.rs). */
export interface LibItem {
  id: string;
  root: number;
  name: string;
  folder: string;
  kind: 'loop' | 'one-shot';
  family: string;
  part: string;
  tempo: number | null;
  bars: number | null;
  key: { root: number; minor: boolean | null } | null;
  note: number | null;
  seconds: number;
  rate: number;
  channels: number;
}

export interface Library {
  roots: string[];
  root_names: string[];
  quick: string[];
  items: LibItem[];
  unreadable: [string, string][];
  tags: Record<string, string[]>;
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

type Listener = (msg: { type: string; [k: string]: unknown }) => void;

export class Api {
  readonly token: string;
  private listeners = new Set<Listener>();
  connected = false;

  constructor() {
    const t = takeToken();
    if (!t) throw new ApiError(401, 'no token');
    this.token = t;
  }

  private async req<T>(method: string, path: string, body?: unknown): Promise<T> {
    const res = await fetch(path, {
      method,
      headers: {
        Authorization: `Bearer ${this.token}`,
        ...(body === undefined ? {} : { 'Content-Type': 'application/json' }),
      },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    const text = await res.text();
    const data = text ? JSON.parse(text) : null;
    if (!res.ok) throw new ApiError(res.status, data?.error ?? res.statusText);
    return data as T;
  }

  get<T>(path: string): Promise<T> {
    return this.req<T>('GET', path);
  }
  post<T>(path: string, body: unknown): Promise<T> {
    return this.req<T>('POST', path, body);
  }
  put<T>(path: string, body: unknown): Promise<T> {
    return this.req<T>('PUT', path, body);
  }

  /** A URL an <audio> element can load: media routes take the token in the query. */
  media(path: string): string {
    return `${path}${path.includes('?') ? '&' : '?'}t=${encodeURIComponent(this.token)}`;
  }

  // ── typed calls ─────────────────────────────────────────────────────

  info = () => this.get<Info>('/api/app/info');
  tree = () => this.get<TreeNode[]>('/api/app/tree');
  readFile = (path: string) => this.get<{ source: string }>(`/api/app/file?path=${encodeURIComponent(path)}`);
  writeFile = (path: string, source: string) => this.put('/api/app/file', { path, source });
  session = () => this.get<Session>('/api/app/session');
  /** Mix changes as patch ops: the kernel writes them as edit lines and runs them. */
  patch = (ops: PatchOp[], title?: string, by?: 'you' | 'assistant') => this.post<Session>('/api/app/session/patch', { ops, title, by });
  /** Run a new edit script (edits/NNNN-<title>.edit). */
  runEdit = (source: string, title: string, by: 'you' | 'assistant' = 'you') => this.post<EditRun>('/api/app/edits/run', { source, title, by });
  /** Run a script already written in edits/. */
  runEditFile = (file: string) => this.post<EditRun>('/api/app/edits/run', { file });
  /** Lines for the running "by hand" script: one per gesture. */
  hand = (lines: string[]) => this.post<EditRun>('/api/app/edits/hand', { lines });
  checkEdit = (source: string) => this.post<CheckResult & { summary: string[]; samples: [string, number][] }>('/api/app/edits/check', { source });
  edits = () => this.get<{ entries: JournalEntry[]; files: string[]; not_run: string[] }>('/api/app/edits');
  undoEdit = () => this.post<{ undone: JournalEntry; session: Session }>('/api/app/edits/undo', {});
  redoEdit = () => this.post<{ redone: JournalEntry; session: Session }>('/api/app/edits/redo', {});
  /**
   * Bars `from`..`to` of the song (1-based, inclusive) as the session sounds
   * now: the bytes of a WAV, and the frame of the song it starts on. The
   * kernel computes them in memory and keeps nothing.
   */
  async playBars(from: number, to: number): Promise<{ bytes: ArrayBuffer; start: number }> {
    const res = await fetch('/api/app/play/bars', {
      method: 'POST',
      cache: 'no-store',
      headers: { Authorization: `Bearer ${this.token}`, 'Content-Type': 'application/json' },
      body: JSON.stringify({ from, to, preroll: 2 }),
    });
    if (!res.ok) {
      let message = res.statusText;
      try {
        message = (await res.json()).error ?? message;
      } catch {
        /* not JSON */
      }
      throw new ApiError(res.status, message);
    }
    return { bytes: await res.arrayBuffer(), start: Number(res.headers.get('x-start-frame') ?? 0) };
  }
  replayEdits = () => this.post<{ reproduced: boolean; entries?: number; differs_at?: number | null; error?: string }>('/api/app/edits/replay', {});
  render = (keep: 'master' | 'buses' | 'all') => this.post<{ revision: string }>('/api/app/render', { keep });
  renders = () => this.get<RenderReport[]>('/api/app/renders');
  margins = () => this.get<{ revision: string; margins: Margin[] } | Margin[]>('/api/app/margins');
  frames = (rev: string) => this.get<Record<string, unknown>>(`/api/app/frames?rev=${encodeURIComponent(rev)}`);
  peaks = (q: string) => this.get<{ per: number; peaks: [number, number][] }>(`/api/app/peaks?${q}`);
  openProject = (name: string) => this.post('/api/app/projects/open', { name });
  importProject = (folder: string, name: string, tempo: number, exclude: string[]) =>
    this.post<{ name: string; report: { imported: number; skipped: [string, string][]; positioned_by_bext: number } }>(
      '/api/app/projects/import',
      { folder, name, tempo, exclude },
    );
  browse = (path: string) =>
    this.get<{ path: string; parent: string | null; dirs: string[]; wavs: number }>(
      `/api/app/browse?path=${encodeURIComponent(path)}`,
    );
  check = (language: 'mishima' | 'sangoma', source: string) => this.post<CheckResult>('/api/check', { language, source });
  run = (language: 'mishima' | 'sangoma', source: string) => this.post<unknown>('/api/run', { language, source });
  graph = () => this.get<{ nodes: GraphNode[]; edges: [string, string][]; report: { record: number } }>('/api/graph');
  providers = () => this.get<Provider[]>('/api/assist/providers');
  /** Set a provider's key (an empty key removes it). The key goes to the
   * kernel once and is never sent back. */
  setKey = (provider: string, key: string) =>
    this.post<{ providers: Provider[]; check: { ok: boolean; models?: number; error?: string } | null }>('/api/app/keys', { provider, key });
  quit = () => this.post<{ ok: boolean }>('/api/app/quit', {});
  reference = () => this.get<{ reference: Reference | null; measurements: Measurement[] }>('/api/app/reference');
  referenceFrames = () => this.get<Record<string, unknown>>('/api/app/reference/frames');
  setReference = (file: string, offset_seconds = 0) => this.post('/api/app/reference', { file, offset_seconds });
  renderStatus = () =>
    this.get<{ rendering: boolean; progress?: { revision?: string; fraction?: number } | null }>('/api/app/render/status');
  models = (provider: string) => this.get<{ models: string[]; default: string | null }>(`/api/assist/models?provider=${provider}`);
  arrange = () => this.post<{ started: boolean }>('/api/app/arrange', {});
  examples = () => this.get<Example[]>('/api/app/examples');
  library = () => this.get<Library>('/api/app/library');
  libraryRoots = (body: { add?: string; remove?: string }) => this.post<Library>('/api/app/library/roots', body);
  libraryScan = () => this.post<Library>('/api/app/library/scan', {});
  libraryQuick = (quick: string[]) => this.post<{ quick: string[] }>('/api/app/library/quick', { quick });
  libraryTag = (changes: { id: string; tag: string; on: boolean }[], by: 'you' | 'assistant' = 'you') =>
    this.post<{ tags: Record<string, string[]> }>('/api/app/library/tag', { changes, by });
  libraryFind = (q: Record<string, unknown>) => this.post<{ items: unknown[]; library: number; tagged: number; roots: number }>('/api/app/library/find', q);
  async addExample(file: File): Promise<Example> {
    const res = await fetch(`/api/app/examples?name=${encodeURIComponent(file.name)}`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${this.token}`, 'Content-Type': 'application/octet-stream' },
      body: file,
    });
    const data = await res.json().catch(() => null);
    if (!res.ok) throw new ApiError(res.status, data?.error ?? res.statusText);
    return data as Example;
  }
  saveExampleNotes = (slug: string, regions: ExRegion[], hits: ExHit[]) => this.put<Example>(`/api/app/examples/${slug}/notes`, { regions, hits });
  deleteExample = (slug: string) => this.post(`/api/app/examples/${slug}/delete`, {});
  examplePeaks = (slug: string) => this.get<{ per: number; peaks: [number, number][] }>(`/api/app/examples/${slug}/peaks`);
  exampleHits = (slug: string, start: number, end: number) => this.post<ExHit[]>(`/api/app/examples/${slug}/hits`, { start, end });
  exampleProfile = (slug: string, pick: { region?: string; hits?: string; start?: number; end?: number }) =>
    this.post<{ what: string; bands: number[]; profile: Profile }>(`/api/app/examples/${slug}/profile`, pick);
  match = (req: MatchRequest) => this.post<MatchReport>('/api/app/match', req);
  profile = () => this.get<TrackProfile>('/api/app/profile');
  checkProfile = (source: string) => this.post<CheckResult & { summary: string[] }>('/api/app/profile/check', { source });
  /** Add a slot (when the profile has none of that name) and a plan under it. */
  planSlot = (body: { slot: string; where?: string; wants?: string[]; note?: string; plan?: { name: string; note?: string; lines: string[] } }) =>
    this.post<{ plan: string | null; profile: TrackProfile }>('/api/app/profile/plan', body);
  /** Run a plan's lines as one edit script. */
  fillSlot = (slot: string, plan: string, by: 'you' | 'assistant' = 'you') => this.post<{ file: string; profile: TrackProfile }>('/api/app/profile/fill', { slot, plan, by });
  /** The shape of a strip, as it is and under the chain wanted. Reads only. */
  shape = (req: ShapeRequest) => this.post<ShapeReport>('/api/app/shape', req);
  /** One side of the last shape, to play. */
  shapeAudio = (id: number, side: 'before' | 'after') => this.media(`/api/app/shape/audio?id=${id}&side=${side}`);
  links = () => this.get<{ links: Link[] }>('/api/app/links');
  checkPlan = (source: string) => this.post<CheckResult & { summary: string[]; seconds: number }>('/api/app/plan/check', { source });
  renderPlan = (source: string) => this.post<PlanReport>('/api/app/plan/render', { source });
  /** The session a render heard; null for renders made before they kept one. */
  async renderSession(revision: string): Promise<Session | null> {
    const res = await fetch(this.media(`/media/bounce/${encodeURIComponent(revision)}/session.json`));
    return res.ok ? ((await res.json()) as Session) : null;
  }
  arrangement = () => this.get<Arrangement | { arranging: boolean; sections: [] }>('/api/app/arrangement');
  tags = () => this.get<TagGraph>('/api/app/tags');
  buildTags = () => this.post<{ stats: TagGraph['stats']; note?: string }>('/api/app/tags/build', {});
  resolve = (words: string, pointer: Pointer | null, guess: string[] = [], deposit = true) =>
    this.post<{ determination: Determination; class: unknown[]; classes: unknown[][] }>('/api/app/tags/resolve', {
      words,
      pointer: pointer ?? {},
      guess,
      deposit,
    });
  deposit = (entity: string, words: string, retract = false) =>
    this.post<{ record: number }>('/api/app/tags/deposit', { entity, words, retract });

  /** Stream an assistant reply. Resolves when the reply ends. */
  async chat(
    body: { provider: string; model: string | null; messages: ChatMessage[]; context: unknown; tools?: boolean },
    onEvent: (e: StreamEvent | { type: 'model'; model: string }) => void,
    signal?: AbortSignal,
  ): Promise<void> {
    const res = await fetch('/api/assist/chat', {
      method: 'POST',
      headers: { Authorization: `Bearer ${this.token}`, 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal,
    });
    if (!res.ok || !res.body) {
      const t = await res.text();
      let msg = t;
      try {
        msg = JSON.parse(t).error ?? t;
      } catch {
        /* plain text */
      }
      onEvent({ type: 'error', message: msg || res.statusText });
      return;
    }
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let cut: number;
      while ((cut = buf.indexOf('\n\n')) >= 0) {
        const block = buf.slice(0, cut);
        buf = buf.slice(cut + 2);
        let event = 'message';
        const data: string[] = [];
        for (const line of block.split('\n')) {
          if (line.startsWith('event:')) event = line.slice(6).trim();
          else if (line.startsWith('data:')) data.push(line.slice(5).replace(/^ /, ''));
        }
        if (!data.length) continue;
        if (event === 'model') onEvent({ type: 'model', model: data.join('\n') });
        else onEvent(JSON.parse(data.join('\n')) as StreamEvent);
      }
    }
  }

  // ── live events ─────────────────────────────────────────────────────

  onMessage(l: Listener): () => void {
    this.listeners.add(l);
    return () => this.listeners.delete(l);
  }

  connect(onState: (connected: boolean) => void): void {
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    const open = (delay: number) => {
      const ws = new WebSocket(`${proto}://${location.host}/ws?token=${encodeURIComponent(this.token)}`);
      ws.onopen = () => {
        this.connected = true;
        onState(true);
        delay = 500;
      };
      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data);
          this.listeners.forEach((l) => l(msg));
        } catch {
          /* ignore malformed frames */
        }
      };
      ws.onclose = () => {
        this.connected = false;
        onState(false);
        setTimeout(() => open(Math.min(delay * 2, 8000)), delay);
      };
    };
    open(500);
  }
}

export interface GraphValue {
  channel: string;
  magnitude: unknown;
  floor: number;
  unit: string;
  kind: 'reading' | 'anomaly' | 'finding' | 'decline';
  record: number;
  origin: string;
}

export interface GraphNode {
  tau: string;
  chunks: string[];
  values: GraphValue[];
}

/** Session target strings, as the patch API spells them. */
export const targetOf = (kind: 'track' | 'bus' | 'master', id?: string) =>
  kind === 'master' ? 'master' : `${kind}:${id}`;
