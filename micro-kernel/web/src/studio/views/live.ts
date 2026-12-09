/**
 * Live sets across studios (machtig): host the open set over the internet,
 * invite friends, or join a friend's set with their invite. What travels is
 * mix text; every studio renders the same mix locally from the same record,
 * a few bars at a time, on the master's clock.
 */

import { el, clear } from '../dom';
import type { Store } from '../store';
import { button } from '../workbench';

export interface LiveEntry {
  seq: number;
  by: string;
  at_ms: number;
  kind: 'tracks' | 'mix' | 'file' | 'play' | 'stop';
  text: string;
  at_bar: number | null;
}

export type LiveClock = { state: 'stopped'; bar: number } | { state: 'playing'; bar: number; at_ms: number };

export interface LiveSession {
  role: 'host' | 'guest' | null;
  set: string;
  master_set: string;
  me: string;
  addr: string | null;
  master: string | null;
  peers: { name: string; joined: boolean; revoked: boolean }[];
  length: number;
  entries: LiveEntry[];
  clock: LiveClock;
  tempo: number;
  bar_ms: number;
  master_now: number;
  local_now: number;
  bar_now: number;
  offset_ms: number;
  rtt_ms: number;
  lookahead_bars: number;
  status: string;
}

export interface Refusal {
  rule: string;
  message: string;
  remedy: string;
  line: number;
  next_bar: number | null;
}

export interface ProposalResult {
  accepted: boolean;
  seq?: number;
  at_bar?: number | null;
  refusals?: Refusal[];
  error?: string;
}

/** Chunk length in bars, and how far ahead of the set's present to render. */
const CHUNK_BARS = 2;
const AHEAD_BARS = 6;

interface Scheduled {
  from: number;
  to: number;
  node: AudioBufferSourceNode;
}

/**
 * Plays the live set: renders a few bars at a time from the kernel and
 * schedules them on the master's clock. A change accepted into the record
 * re-renders from the bar it acts at.
 */
export class LivePlayer {
  private ctx: AudioContext | null = null;
  private chunks: Scheduled[] = [];
  private timer = 0;
  private gen = 0;
  private rendering = false;
  /** Local (Date.now) minus master time, from the kernel's last answer. */
  private skew = 0;
  enabled = true;
  /** Render times of the last chunks (s), to report. */
  readonly renderTimes: number[] = [];

  constructor(
    private store: Store,
    private session: () => LiveSession | null,
    private say: (s: string) => void,
  ) {}

  sync(s: LiveSession): void {
    this.skew = s.local_now - s.master_now;
    if (s.clock.state !== 'playing' || !this.enabled) {
      this.stopAll();
      return;
    }
    if (!this.timer) this.timer = window.setInterval(() => void this.tick(), 250);
    void this.tick();
  }

  /** The set bar at local time `ms`. */
  barAt(ms: number): number | null {
    const s = this.session();
    if (!s || s.clock.state !== 'playing') return s ? s.clock.bar : null;
    return s.clock.bar + (ms - this.skew - s.clock.at_ms) / s.bar_ms;
  }

  private localOfBar(bar: number): number {
    const s = this.session()!;
    const c = s.clock as { bar: number; at_ms: number };
    return c.at_ms + (bar - c.bar) * s.bar_ms + this.skew;
  }

  private ctxTime(localMs: number): number {
    return this.ctx!.currentTime + (localMs - Date.now()) / 1000;
  }

  /** Drop what is scheduled from `bar` on; it is rendered again. */
  invalidate(bar: number): void {
    const b = Math.max(1, Math.floor(bar));
    this.gen++;
    const keep: Scheduled[] = [];
    for (const c of this.chunks) {
      if (c.to <= b) keep.push(c);
      else if (c.from >= b) {
        try {
          c.node.stop();
        } catch {
          /* not started */
        }
      } else {
        try {
          c.node.stop(this.ctxTime(this.localOfBar(b)));
        } catch {
          /* ended */
        }
        c.to = b;
        keep.push(c);
      }
    }
    this.chunks = keep;
    void this.tick();
  }

  private async tick(): Promise<void> {
    const s = this.session();
    if (!s || s.clock.state !== 'playing' || !this.enabled || this.rendering) return;
    const now = this.barAt(Date.now())!;
    this.chunks = this.chunks.filter((c) => c.to > now - 1);
    const last = this.chunks.reduce((m, c) => Math.max(m, c.to), -Infinity);
    // go on from what is scheduled; with nothing ahead, from the clock's
    // first bar (before it starts) or the bar after the present
    const from = last > now ? last : Math.max(s.clock.bar, Math.floor(now) + 1);
    if (from >= now + AHEAD_BARS) return;
    const to = Math.floor(from) + CHUNK_BARS;
    this.rendering = true;
    const gen = this.gen;
    const t0 = performance.now();
    try {
      const res = await fetch('/api/app/set/chunk', {
        method: 'POST',
        headers: { Authorization: `Bearer ${this.store.api.token}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({ from_bar: from, to_bar: to }),
      });
      if (!res.ok) {
        const j = await res.json().catch(() => ({}));
        this.say(`live play: ${j.error ?? res.status}`);
        return;
      }
      this.ctx ??= new AudioContext();
      if (this.ctx.state === 'suspended') await this.ctx.resume().catch(() => {});
      const buf = await this.ctx.decodeAudioData(await res.arrayBuffer());
      this.renderTimes.push((performance.now() - t0) / 1000);
      if (this.renderTimes.length > 20) this.renderTimes.shift();
      if (gen !== this.gen || this.session()?.clock.state !== 'playing') return;
      const node = this.ctx.createBufferSource();
      node.buffer = buf;
      node.connect(this.ctx.destination);
      const at = this.ctxTime(this.localOfBar(from));
      const late = this.ctx.currentTime - at;
      if (late > 0) {
        if (late >= buf.duration) return;
        node.start(this.ctx.currentTime, late);
      } else {
        node.start(at);
      }
      this.chunks.push({ from, to, node });
    } catch (e) {
      this.say(`live play: ${(e as Error).message}`);
    } finally {
      this.rendering = false;
    }
    void this.tick();
  }

  stopAll(): void {
    window.clearInterval(this.timer);
    this.timer = 0;
    this.gen++;
    for (const c of this.chunks) {
      try {
        c.node.stop();
      } catch {
        /* not started */
      }
    }
    this.chunks = [];
  }

  /** Bars scheduled (for the page and tests). */
  scheduled(): [number, number][] {
    return this.chunks.map((c) => [c.from, c.to]);
  }

  dispose(): void {
    this.stopAll();
    void this.ctx?.close();
  }
}

export class LivePanel {
  readonly el = el('div', { class: 'live-panel' });
  session: LiveSession | null = null;
  readonly player: LivePlayer;
  private lastSeq = 0;
  private clockEl = el('span', { class: 'live-clock' });
  private raf = 0;
  private inviteOut = el('div', { class: 'live-invite' });

  constructor(
    private store: Store,
    private changed: () => void,
    private say: (s: string, bad?: boolean) => void,
  ) {
    this.player = new LivePlayer(store, () => this.session, (s) => this.say(s, true));
    const tick = () => {
      this.drawClock();
      this.raf = requestAnimationFrame(tick);
    };
    this.raf = requestAnimationFrame(tick);
    void this.refresh();
  }

  get active(): boolean {
    return !!this.session?.role;
  }

  async refresh(): Promise<void> {
    const s = await this.store.api.get<LiveSession>('/api/app/live').catch(() => null);
    const before = this.session;
    this.session = s?.role ? s : null;
    if (this.session) {
      // a change accepted while playing is rendered again from its bar
      const fresh = this.session.entries.filter((e) => e.seq > this.lastSeq);
      if (before && this.lastSeq > 0) {
        const at = fresh.filter((e) => e.kind === 'mix' && e.at_bar != null).map((e) => e.at_bar as number);
        if (at.length) this.player.invalidate(Math.min(...at));
      }
      this.lastSeq = this.session.length;
      this.player.sync(this.session);
    } else {
      this.lastSeq = 0;
      this.player.stopAll();
    }
    this.draw();
    if ((before?.role ?? null) !== (this.session?.role ?? null) || (before?.length ?? 0) !== (this.session?.length ?? 0)) this.changed();
  }

  /** Send mix text (and the .sgn files it plays) to the master. */
  async propose(text: string, files: [string, string][] = []): Promise<ProposalResult> {
    const res = await fetch('/api/app/live/propose', {
      method: 'POST',
      headers: { Authorization: `Bearer ${this.store.api.token}`, 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, files }),
    });
    const j = (await res.json().catch(() => ({}))) as ProposalResult;
    if (!res.ok && !j.refusals) return { accepted: false, error: j.error ?? `${res.status}` };
    void this.refresh();
    return j;
  }

  private async call(path: string, body: unknown): Promise<unknown> {
    try {
      const r = await this.store.api.post(path, body);
      await this.refresh();
      return r;
    } catch (e) {
      this.say((e as Error).message, true);
      return null;
    }
  }

  private drawClock(): void {
    const s = this.session;
    if (!s) return;
    const bar = this.player.barAt(Date.now());
    const playing = s.clock.state === 'playing';
    const txt = bar == null ? '' : playing ? (bar < s.clock.bar ? `starts in ${((s.clock.bar - bar) * s.bar_ms / 1000).toFixed(1)} s` : `bar ${bar.toFixed(2)}`) : `stopped at bar ${bar.toFixed(2)}`;
    if (this.clockEl.textContent !== txt) this.clockEl.textContent = txt;
  }

  private draw(): void {
    clear(this.el);
    const s = this.session;
    if (!s) {
      const name = el('input', { class: 'live-in short', placeholder: 'your name', spellcheck: 'false', value: localStorage.getItem('heihachi.live.name') ?? '' }) as HTMLInputElement;
      name.addEventListener('change', () => localStorage.setItem('heihachi.live.name', name.value.trim()));
      const invite = el('input', { class: 'live-in', placeholder: 'paste the invite a friend sent you: machtig://…', spellcheck: 'false' }) as HTMLInputElement;
      this.el.append(
        el('span', { class: 'live-title' }, ['Live']),
        name,
        button('Host this set', () => void this.call('/api/app/live/host', { name: name.value.trim() || null }), { cls: 'btn small', title: 'Mix this set together with friends over the internet: invite them, they join from their own studio and propose changes; you accept them in one order' }),
        el('span', { class: 'sep' }),
        invite,
        button('Join', () => void this.call('/api/app/live/join', { invite: invite.value.trim(), name: name.value.trim() || null }), { cls: 'btn small', title: "Join a friend's set: their tracks are fetched, and the set plays here on their clock" }),
      );
      return;
    }
    const playing = s.clock.state === 'playing';
    const row = el('div', { class: 'live-row' });
    if (s.role === 'host') {
      const fromBar = el('input', { class: 'set-bar', type: 'number', min: '1', value: String(Math.max(1, Math.floor(s.clock.bar))) }) as HTMLInputElement;
      row.append(
        el('span', { class: 'live-title on' }, ['● Live']),
        el('span', { title: s.addr ?? '' }, [`hosting ${s.master_set}${s.addr && /[.:]/.test(s.addr) ? ` on ${s.addr}` : ' over the internet'}`]),
        button('Invite…', () => void this.invite(), { cls: 'btn small', title: 'Make an invite for one friend (revocable)' }),
        ...s.peers.map((p) =>
          el('span', { class: `live-peer${p.revoked ? ' revoked' : p.joined ? ' joined' : ''}`, title: p.revoked ? 'revoked' : p.joined ? 'joined' : 'invited, not joined yet' }, [
            p.name,
            p.revoked ? '' : button('×', () => void this.call('/api/app/live/revoke', { name: p.name }), { cls: 'btn tiny', title: `Revoke ${p.name}'s invite` }),
          ]),
        ),
        el('span', { class: 'grow' }),
        playing
          ? button('Stop', () => void this.call('/api/app/live/stop', {}), { icon: 'stop', cls: 'btn small' })
          : el('span', { class: 'live-play' }, ['from bar ', fromBar, button('Play', () => void this.call('/api/app/live/play', { bar: Number(fromBar.value) || 1 }), { icon: 'play', cls: 'btn small primary', title: 'Start the set clock for everyone (in 3 s)' })]),
        this.clockEl,
        button('End', () => void this.call('/api/app/live/end', {}), { cls: 'btn small', title: 'Stop hosting: friends are disconnected' }),
      );
    } else {
      row.append(
        el('span', { class: 'live-title on' }, ['● Live']),
        el('span', { title: s.master ?? '' }, [`following ${s.master_set}${s.master && /[.:]/.test(s.master) ? ` at ${s.master}` : ` from a friend's studio`}`]),
        el('span', { class: 'set-hint', title: 'clock offset to the master, and the round trip it was measured over' }, [`clock ±${Math.ceil(s.rtt_ms / 2)} ms`]),
        el('span', { class: 'set-hint' }, [s.status]),
        el('span', { class: 'grow' }),
        this.clockEl,
        button('Leave', () => void this.call('/api/app/live/end', {}), { cls: 'btn small' }),
      );
    }
    const listen = el('input', { type: 'checkbox' }) as HTMLInputElement;
    listen.checked = this.player.enabled;
    listen.addEventListener('change', () => {
      this.player.enabled = listen.checked;
      if (this.session) this.player.sync(this.session);
    });
    row.append(el('label', { class: 'live-listen', title: 'Play the set here as it runs' }, [listen, ' listen']));
    const record = el(
      'div',
      { class: 'live-record' },
      s.entries
        .slice(-8)
        .reverse()
        .map((e) =>
          el('div', { class: `live-entry ${e.kind}` }, [
            el('span', { class: 'seq' }, [`#${e.seq}`]),
            el('span', { class: 'by' }, [e.by]),
            el('span', { class: 'kind' }, [e.kind + (e.at_bar != null ? ` @${e.at_bar.toFixed(1)}` : '')]),
            el('span', { class: 'text' }, [e.text.split('\n').filter((l) => l.trim() && !l.trim().startsWith('--')).slice(0, 2).join(' ⏎ ').slice(0, 140)]),
          ]),
        ),
    );
    this.el.append(row, this.inviteOut, el('div', { class: 'set-hint' }, ['In a live set, add lines at the end of set.mix and Propose; the master accepts them in order. A change acts at least ', String(s.lookahead_bars), ' bars after the set’s present.']), record);
  }

  private async invite(): Promise<void> {
    const name = window.prompt("Friend's name:");
    if (!name) return;
    const r = (await this.call('/api/app/live/invite', { name })) as { invite: string } | null;
    if (!r) return;
    clear(this.inviteOut);
    const box = el('input', { class: 'live-in wide', readonly: 'true', value: r.invite }) as HTMLInputElement;
    this.inviteOut.append(
      el('span', {}, [`Invite for ${name}. Send it to them privately (a chat message is fine); they paste it into Join in their studio. It lets in only them, until you revoke it: `]),
      box,
      button('Copy', () => {
        box.select();
        void navigator.clipboard?.writeText(r.invite);
      }, { cls: 'btn small' }),
      button('Hide', () => clear(this.inviteOut), { cls: 'btn small' }),
    );
  }

  dispose(): void {
    cancelAnimationFrame(this.raf);
    this.player.dispose();
  }
}
