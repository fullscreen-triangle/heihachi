/**
 * The page's copy of the studio: the open project, its session, its render
 * history, and the diagnostics of open files. Views subscribe to the parts
 * they draw; the kernel's live events keep it current.
 */

import { mixChanges } from './mixdiff';
import type { Api, Arrangement, Example, Diagnostic, Info, Link, Margin, Measurement, Pointer, Reference, RenderReport, Session, TagEntity, TagGraph, TrackProfile, TreeNode } from './api';

export type Topic =
  | 'info'
  | 'session'
  | 'renders'
  | 'margins'
  | 'tree'
  | 'diagnostics'
  | 'render-progress'
  | 'log'
  | 'record'
  | 'playhead'
  | 'reference'
  | 'arrangement'
  | 'tags'
  | 'pointer'
  | 'examples'
  | 'set'
  | 'live'
  | 'profile'
  | 'selection'
  | 'links';

/** The column of the workbench a thing was selected in: files, chat and text, or the DAW. */
export type Column = 0 | 1 | 2;

export interface LogLine {
  at: Date;
  level: 'info' | 'warn' | 'error';
  text: string;
}

export class Store {
  info: Info | null = null;
  session: Session | null = null;
  renders: RenderReport[] = [];
  margins: Margin[] = [];
  marginsRevision: string | null = null;
  tree: TreeNode[] = [];
  reference: Reference | null = null;
  referenceMeasurements: Measurement[] = [];
  diagnostics = new Map<string, Diagnostic[]>();
  progress: { revision: string; fraction: number } | null = null;
  log: LogLine[] = [];
  record = 0;
  arrangement: Arrangement | null = null;
  arranging: { fraction: number; what: string } | null = null;
  tags: TagGraph | null = null;
  tagsBuilding = false;
  examples: Example[] = [];
  /** The track as slots to fill (track.profile); null with no project. */
  profile: TrackProfile | null = null;
  /** The example open in the Examples tab, and the region selected in it. */
  exampleSel: { slug: string; region?: string } | null = null;
  /** What the user is pointing at in the arrangement. */
  pointer: (Pointer & { label: string }) | null = null;
  /**
   * The one thing selected, whichever column it was picked in: `track:<id>`,
   * `bus:<id>`, `master`, `file:<path>`, `path:<a file outside the project>`,
   * `slot:<name>`, `plan:<slot>/<plan>`, `section:<id>`. The ribbons join it
   * to what it is linked to in the other columns, and the Shape tab draws it.
   */
  selection: { ent: string; col: Column } | null = null;
  /** Every link of the project (daw/links.rs), read again when it changes. */
  links: Link[] = [];
  private linksTimer: number | undefined;
  /** Playback position in seconds, published by the transport. */
  playhead = 0;
  playing = false;
  /** What the open set is doing (reading a track, ...), from the kernel. */
  setActivity: string | null = null;

  private subs = new Map<Topic, Set<() => void>>();
  /** The session each render heard, fetched once per revision. */
  private heard = new Map<string, Session | null | 'loading'>();

  constructor(readonly api: Api) {}

  on(topic: Topic, fn: () => void): () => void {
    if (!this.subs.has(topic)) this.subs.set(topic, new Set());
    this.subs.get(topic)!.add(fn);
    return () => this.subs.get(topic)?.delete(fn);
  }

  emit(topic: Topic): void {
    this.subs.get(topic)?.forEach((fn) => fn());
  }

  say(text: string, level: LogLine['level'] = 'info'): void {
    this.log.push({ at: new Date(), level, text });
    if (this.log.length > 500) this.log.shift();
    this.emit('log');
  }

  async loadInfo(): Promise<void> {
    this.info = await this.api.info();
    this.emit('info');
  }

  async loadSession(): Promise<void> {
    try {
      this.session = await this.api.session();
    } catch {
      this.session = null;
    }
    this.emit('session');
  }

  async loadRenders(): Promise<void> {
    this.renders = await this.api.renders().catch(() => []);
    this.emit('renders');
  }

  async loadMargins(): Promise<void> {
    const r = await this.api.margins().catch(() => null);
    if (r && !Array.isArray(r)) {
      this.margins = r.margins;
      this.marginsRevision = r.revision;
    } else {
      this.margins = [];
      this.marginsRevision = null;
    }
    this.emit('margins');
  }

  async loadProfile(): Promise<void> {
    this.profile = await this.api.profile().catch(() => null);
    this.emit('profile');
  }

  /** Select a thing (null clears). Selecting it again where it is leaves it. */
  select(ent: string | null, col: Column = 2): void {
    const now = this.selection;
    if ((ent === null && now === null) || (now && ent === now.ent && col === now.col)) return;
    this.selection = ent === null ? null : { ent, col };
    this.emit('selection');
  }

  /** Read the links again, shortly (several events arrive for one change). */
  loadLinks(): void {
    window.clearTimeout(this.linksTimer);
    this.linksTimer = window.setTimeout(() => {
      void this.api
        .links()
        .then((g) => {
          this.links = g.links;
          this.emit('links');
        })
        .catch(() => undefined);
    }, 150);
  }

  /** What a thing is linked to, and why. */
  linked(ent: string): { ent: string; why: string }[] {
    const out: { ent: string; why: string }[] = [];
    for (const l of this.links) {
      if (l.a === ent) out.push({ ent: l.b, why: l.why });
      else if (l.b === ent) out.push({ ent: l.a, why: l.why });
    }
    return out;
  }

  async loadTree(): Promise<void> {
    this.tree = await this.api.tree().catch(() => []);
    this.emit('tree');
  }

  async loadReference(): Promise<void> {
    const r = await this.api.reference().catch(() => null);
    this.reference = r?.reference ?? null;
    this.referenceMeasurements = r?.measurements ?? [];
    this.emit('reference');
  }

  async loadArrangement(): Promise<void> {
    const a = await this.api.arrangement().catch(() => null);
    this.arrangement = a && 'bar_frames' in a ? a : null;
    this.emit('arrangement');
  }

  async loadExamples(): Promise<void> {
    this.examples = await this.api.examples().catch(() => []);
    this.emit('examples');
  }

  async loadTags(): Promise<void> {
    this.tags = await this.api.tags().catch(() => null);
    this.emit('tags');
  }

  async loadAll(): Promise<void> {
    await this.loadInfo();
    await Promise.all([this.loadSession(), this.loadRenders(), this.loadMargins(), this.loadTree()]);
    void this.loadReference();
    void this.loadArrangement();
    void this.loadTags();
    void this.loadExamples();
    void this.loadProfile();
    this.loadLinks();
  }

  setPointer(p: (Pointer & { label: string }) | null): void {
    this.pointer = p;
    this.emit('pointer');
  }

  entity(id: string): TagEntity | undefined {
    return this.tags?.entities.find((e) => e.id === id);
  }

  /** The tags on an entity: the witnessed value names and the user's words. */
  tagsOf(id: string): string[] {
    const e = this.entity(id);
    if (!e || !this.tags) return [];
    const names = e.values
      .map((v) => this.tags!.values.find((x) => x.vid === v)?.name)
      .filter((n): n is string => !!n);
    return [...new Set([...e.deposits, ...names])];
  }

  /** Seconds per bar, for the open session. */
  get barSeconds(): number {
    const s = this.session;
    return s ? (4 * 60) / s.tempo : 2;
  }

  /** The song's length in seconds: the longer of the clips and the reference. */
  songLength(): number {
    const s = this.session;
    if (!s) return 0;
    const end = (t: Session['tracks'][number]) =>
      t.clips?.length ? Math.max(...t.clips.map((c) => c.start + c.length)) : t.offset + t.frames;
    const stems = s.tracks.reduce((m, t) => Math.max(m, end(t)), 0) / s.sample_rate;
    const r = s.reference;
    const ref = r ? r.offset / s.sample_rate + r.frames / r.sample_rate : 0;
    return Math.max(stems, ref);
  }

  /** What a render did not hear of the session now, in words; 'untracked'
   * for a render that kept no copy of its session; null while it loads. */
  unheard(revision: string): string[] | 'untracked' | null {
    const was = this.heard.get(revision);
    if (was === undefined) {
      this.heard.set(revision, 'loading');
      this.api
        .renderSession(revision)
        .catch(() => null)
        .then((s) => {
          this.heard.set(revision, s);
          this.emit('renders');
        });
      return null;
    }
    if (was === 'loading' || !this.session) return null;
    if (was === null) return 'untracked';
    return mixChanges(was, this.session);
  }

  latest(): RenderReport | null {
    return this.renders[0] ?? null;
  }

  setDiagnostics(path: string, d: Diagnostic[]): void {
    this.diagnostics.set(path, d);
    this.emit('diagnostics');
  }

  /** Seconds per sample frame, for the open session. */
  get rate(): number {
    return this.session?.sample_rate ?? 48000;
  }
}
