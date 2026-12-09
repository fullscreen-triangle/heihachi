/**
 * The effect pad: a Kaoss-style XY surface for one track, played with the
 * laptop's touchpad.
 *
 * Pick a track and a span of bars (or point at a clip in the arrangement
 * first). The pad loops that span of the track, with the rest of the song
 * under it, and the touch surface drives one effect program: touch to engage
 * it, move to change X and Y, let go to release it (Hold latches it).
 * "Grab touchpad" takes the whole touchpad as the surface (pointer lock, so
 * the finger no longer moves the cursor or clicks the page; Esc lets go).
 * With a precision touchpad the kernel reads where the finger is (absolute:
 * the touchpad's corners are the pad's corners); a finger down engages the
 * effect, lifting releases it, and when the playing finger lifts while
 * another is down, that one takes over. Without one (a mouse, or no reader
 * for this system) the point follows the pointer's movement instead.
 *
 * Rec records one pass of the loop: every move, touch and program change,
 * where in the loop it happened. The take then plays itself back. Print
 * sends the take to the kernel, which writes it as Sangoma code
 * (sangoma/takes/<track>-<n>.sgn: one stage per program, one `set` line per
 * change), renders that file with the same operators the pad runs, and
 * writes the result into the track for that span (a new file under
 * derived/pad; the stem is never written). Undo puts the track back as it
 * was before the last print.
 */

import { el, clear } from '../dom';
import type { Track } from '../api';
import type { Store } from '../store';
import { button, type Tab } from '../workbench';
import { PROGRAMS, addKaoss, kaossNode, readout } from '../kaoss';

interface State {
  x: number;
  y: number;
  touch: number;
  program: number;
}

interface Move extends State {
  /** Frames from the top of the loop. */
  p: number;
}

interface Take {
  moves: Move[];
  key: string;
}


export class PadTab implements Tab {
  readonly id = 'pad';
  readonly title = 'Pad';
  readonly icon = 'pad';
  readonly el = el('div', { class: 'pad', tabindex: '0' });

  private trackSel = el('select', { class: 'pad-track', title: 'The track the pad plays and prints into' }) as HTMLSelectElement;
  private fromIn = el('input', { type: 'number', min: '1', class: 'pad-bar', title: 'First bar' }) as HTMLInputElement;
  private toIn = el('input', { type: 'number', min: '1', class: 'pad-bar', title: 'Last bar (included)' }) as HTMLInputElement;
  private bedBox = el('input', { type: 'checkbox' }) as HTMLInputElement;
  private status = el('span', { class: 'muted pad-status' });
  private surface = el('canvas', { class: 'pad-surface' }) as HTMLCanvasElement;
  private progs = el('div', { class: 'pad-programs' });
  private readX = el('div', { class: 'pad-read' });
  private readY = el('div', { class: 'pad-read' });
  private playBtn!: HTMLButtonElement;
  private holdBtn!: HTMLButtonElement;
  private grabBtn!: HTMLButtonElement;
  private recBtn!: HTMLButtonElement;
  private takeBtn!: HTMLButtonElement;
  private printBtn!: HTMLButtonElement;
  private takeInfo = el('span', { class: 'muted small' });

  private live: State = { x: 0.5, y: 0.5, touch: 0, program: 0 };
  private hold = false;
  private pressed = false;
  private grabbed = false;
  private idle = 0;
  /** The kernel's touchpad stream while grabbed, when it has one. */
  private touchpad: EventSource | null = null;
  /** Grabbed with absolute contacts from the kernel (else relative). */
  private absolute = false;
  private touchpadName = '';
  /** The contact that is playing the pad. */
  private finger: number | null = null;
  private trail: { x: number; y: number; at: number }[] = [];

  private ctx: AudioContext | null = null;
  private node: AudioWorkletNode | null = null;
  private srcNode: AudioBufferSourceNode | null = null;
  private bedNode: AudioBufferSourceNode | null = null;
  private source: { key: string; buf: AudioBuffer } | null = null;
  private bed: { key: string; buf: AudioBuffer } | null = null;
  private t0 = 0;
  private loopLen = 0;
  private raf = 0;

  private rec: { startAbs: number; p0: number; moves: (Move & { r: number })[] } | null = null;
  private take: Take | null = null;
  private takePlaying = false;
  private scheduledThrough = -1;
  private adopted = '';
  private busy = false;
  private unsubs: (() => void)[] = [];

  constructor(private store: Store) {
    this.playBtn = button('Play loop', () => void this.togglePlay(), { cls: 'btn small', icon: 'play', title: 'Loop the span with the pad (Space while the pad has focus)' });
    this.holdBtn = button('Hold', () => this.setHold(!this.hold), { cls: 'btn small', title: 'Keep the effect engaged when you let go (H)' });
    this.grabBtn = button('Grab touchpad', () => this.grab(), {
      cls: 'btn small',
      title: 'Use the whole touchpad as the surface: move a finger to play, Esc to let go',
    });
    this.recBtn = button('Rec a pass', () => void this.record(), { cls: 'btn small', title: 'Record one pass of the loop: moves, touches and program changes (R)' });
    this.takeBtn = button('Play take', () => this.setTakePlaying(!this.takePlaying), { cls: 'btn small', title: 'Let the recorded take play the pad' });
    this.printBtn = button('Print into track', () => void this.print(), {
      cls: 'btn small primary',
      title: 'Render the take through the effect and write it into the track over this span',
    });

    const toolbar = el('div', { class: 'arr-toolbar pad-toolbar' }, [
      this.trackSel,
      el('span', { class: 'muted' }, ['bars']),
      this.fromIn,
      el('span', { class: 'muted' }, ['–']),
      this.toIn,
      button('☞', () => this.adopt(true), { cls: 'btn small', title: 'Take the track and bars you point at in the arrangement' }),
      el('label', { class: 'pad-check', title: 'Play the rest of the song under the track (rendered by the kernel)' }, [this.bedBox, ' song under it']),
      el('span', { class: 'grow' }),
      this.status,
    ]);

    PROGRAMS.forEach((p, i) => {
      const b = button('', () => this.setProgram(i), { cls: 'pad-prog', title: `${p.name}: X ${p.x}, Y ${p.y}${p.send ? '; rings on after you let go' : ''} (key ${(i + 1) % 10})` });
      b.append(el('span', { class: 'pad-key' }, [String((i + 1) % 10)]), el('span', {}, [p.name]));
      b.dataset.i = String(i);
      this.progs.append(b);
    });

    const side = el('div', { class: 'pad-side' }, [
      this.progs,
      el('div', { class: 'pad-reads' }, [this.readX, this.readY]),
      el('div', { class: 'pad-row' }, [this.playBtn, this.holdBtn, this.grabBtn]),
      el('div', { class: 'pad-row' }, [this.recBtn, this.takeBtn, button('Clear', () => this.clearTake(), { cls: 'btn small', title: 'Forget the take' })]),
      this.takeInfo,
      el('div', { class: 'pad-row' }, [this.printBtn, button('Undo last print', () => void this.undo(), { cls: 'btn small', title: 'Put the track back as it was before the last print' })]),
      el('div', { class: 'muted small pad-help' }, [
        'Touch and drag on the pad, or Grab the touchpad: then the touchpad is the pad, corner for corner, and a finger plays it. ',
        'Keys while the pad has focus: 1–0 programs, Space loop, H hold, R rec. ',
        'The pad plays the track before its inserts and fader; a print replaces that audio, and the inserts still apply.',
      ]),
    ]);
    this.el.append(toolbar, el('div', { class: 'pad-main' }, [el('div', { class: 'pad-surface-wrap' }, [this.surface]), side]));

    this.bedBox.checked = true;
    this.trackSel.addEventListener('change', () => this.selectionChanged());
    this.fromIn.addEventListener('change', () => this.selectionChanged());
    this.toIn.addEventListener('change', () => this.selectionChanged());
    this.bedBox.addEventListener('change', () => {
      if (this.ctx && this.srcNode) void this.start();
    });
    this.wireSurface();
    this.el.addEventListener('keydown', (e) => this.onKey(e));
    this.unsubs.push(
      store.on('session', () => {
        this.fillTracks();
        // a print or a swing changes the track's file: fetch its audio again
        if (this.source && this.source.key !== this.key()) this.stop();
      }),
    );
    new ResizeObserver(() => this.draw()).observe(this.surface.parentElement ?? this.el);
    this.fillTracks();
    this.adopt(false);
    this.setProgram(0);
    this.drawButtons();
  }

  // ── selection ───────────────────────────────────────────────────────

  private get track(): Track | undefined {
    return this.store.session?.tracks.find((t) => t.id === this.trackSel.value);
  }

  private get barFrames(): number {
    const s = this.store.session;
    return s ? (4 * 60 * s.sample_rate) / s.tempo : 1;
  }

  private span(): [number, number] {
    const a = Math.max(1, Math.floor(Number(this.fromIn.value) || 1));
    const b = Math.max(a, Math.floor(Number(this.toIn.value) || a));
    return [Math.round((a - 1) * this.barFrames), Math.round(b * this.barFrames)];
  }

  /** What the loaded audio depends on: the track, its file, the span. */
  private key(): string {
    const t = this.track;
    const [a, b] = this.span();
    return `${t?.id}|${t?.file}|${t?.clips?.length}|${a}|${b}`;
  }

  private fillTracks() {
    const s = this.store.session;
    const cur = this.trackSel.value;
    clear(this.trackSel);
    if (!s) return;
    let group: HTMLElement | null = null;
    let bus = '';
    for (const t of s.tracks) {
      if (t.bus !== bus) {
        bus = t.bus;
        group = el('optgroup', { label: bus });
        this.trackSel.append(group);
      }
      group!.append(el('option', { value: t.id }, [t.name]));
    }
    if (cur && s.tracks.some((t) => t.id === cur)) this.trackSel.value = cur;
  }

  /** Take the track and bars the user points at in the arrangement. */
  private adopt(force: boolean) {
    const p = this.store.pointer;
    const s = this.store.session;
    if (!s) return;
    const sig = p ? `${p.label}|${p.start}|${p.end}` : '';
    if (!force && sig === this.adopted && this.fromIn.value) return;
    this.adopted = sig;
    const bs = this.store.barSeconds;
    const id = p?.tracks?.[0] ?? (p?.entities?.[0]?.startsWith('track:') ? p.entities[0].slice(6) : undefined);
    if (id && s.tracks.some((t) => t.id === id)) this.trackSel.value = id;
    else if (force) {
      this.store.say('point at a clip, or drag across a track, in the arrangement first', 'warn');
      return;
    }
    if (p?.start !== undefined) {
      const a = Math.floor(p.start / bs + 1e-3) + 1;
      const b = Math.max(a, Math.ceil((p.end ?? p.start) / bs - 1e-3));
      // the pad works on at most 120 s
      const most = Math.max(1, Math.floor(120 / bs));
      this.fromIn.value = String(a);
      this.toIn.value = String(Math.min(b, a + most - 1));
    } else if (!this.fromIn.value) {
      const t = this.track;
      const c = t?.clips?.[0];
      const a = c ? Math.floor(c.start / this.barFrames + 1e-3) + 1 : 1;
      this.fromIn.value = String(a);
      this.toIn.value = String(a + 3);
    }
    this.selectionChanged();
  }

  private selectionChanged() {
    if (this.source && this.source.key !== this.key()) this.stop();
    if (this.take && this.take.key !== this.key()) this.clearTake();
    const t = this.track;
    const [a, b] = this.span();
    const secs = (b - a) / (this.store.session?.sample_rate ?? 48000);
    this.status.textContent = t ? `${t.name} · ${secs.toFixed(1)} s` : '';
    this.draw();
  }

  // ── audio ───────────────────────────────────────────────────────────

  private async audioOf(kind: 'source' | 'bed', a: number, b: number): Promise<ArrayBuffer> {
    const t = this.track!;
    const res = await fetch(`/api/app/pad/${kind}?track=${encodeURIComponent(t.id)}&from=${a}&to=${b}`, {
      headers: { Authorization: `Bearer ${this.store.api.token}` },
    });
    if (!res.ok) {
      const j = await res.json().catch(() => null);
      throw new Error(j?.error ?? res.statusText);
    }
    return res.arrayBuffer();
  }

  private async ensureContext(): Promise<AudioContext> {
    const rate = this.store.session?.sample_rate ?? 48000;
    if (!this.ctx || this.ctx.sampleRate !== rate) {
      await this.ctx?.close().catch(() => {});
      this.ctx = new AudioContext({ sampleRate: rate, latencyHint: 'interactive' });
      await addKaoss(this.ctx);
    }
    if (this.ctx.state === 'suspended') await this.ctx.resume();
    return this.ctx;
  }

  private async load(ctx: AudioContext) {
    const key = this.key();
    const [a, b] = this.span();
    if (this.source?.key !== key) {
      this.say('reading the track…');
      this.source = { key, buf: await ctx.decodeAudioData(await this.audioOf('source', a, b)) };
    }
    if (this.bedBox.checked && this.bed?.key !== key) {
      this.say('rendering the song under it…');
      this.bed = { key, buf: await ctx.decodeAudioData(await this.audioOf('bed', a, b)) };
    }
  }

  private async togglePlay() {
    if (this.srcNode) this.stop();
    else await this.start();
  }

  private async start() {
    if (!this.track || this.busy) return;
    this.busy = true;
    try {
      const ctx = await this.ensureContext();
      await this.load(ctx);
      this.stopNodes();
      const s = this.store.session!;
      const [a] = this.span();
      const buf = this.source!.buf;
      this.loopLen = buf.length;
      this.t0 = ctx.currentTime + 0.08;
      this.node = kaossNode(ctx, { bpm: s.tempo, songFrame0: a, loopLen: buf.length, startFrame: Math.round(this.t0 * ctx.sampleRate) });
      this.node.connect(ctx.destination);
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.loop = true;
      src.connect(this.node);
      src.start(this.t0);
      this.srcNode = src;
      if (this.bedBox.checked && this.bed) {
        const g = ctx.createGain();
        g.gain.value = 0.8;
        g.connect(ctx.destination);
        const bed = ctx.createBufferSource();
        bed.buffer = this.bed.buf;
        bed.loop = true;
        bed.connect(g);
        bed.start(this.t0);
        this.bedNode = bed;
      }
      this.scheduledThrough = -1;
      this.push(this.live);
      if (this.takePlaying) this.scheduleTake();
      this.say(`looping ${(buf.length / ctx.sampleRate).toFixed(1)} s`);
      this.tick();
      this.el.focus();
    } catch (e) {
      this.say(`could not play: ${(e as Error).message}`, true);
    } finally {
      this.busy = false;
      this.drawButtons();
    }
  }

  private stopNodes() {
    try {
      this.srcNode?.stop();
      this.bedNode?.stop();
    } catch {
      /* not started */
    }
    this.srcNode?.disconnect();
    this.bedNode?.disconnect();
    this.node?.disconnect();
    this.srcNode = this.bedNode = null;
    this.node = null;
    cancelAnimationFrame(this.raf);
  }

  private stop() {
    this.stopNodes();
    if (this.rec) {
      this.rec = null;
      this.say('recording stopped before the pass ended; nothing kept');
    }
    this.drawButtons();
    this.draw();
  }

  /** Frames since the loop started (absolute, not wrapped). */
  private nowAbs(): number {
    if (!this.ctx) return 0;
    return (this.ctx.currentTime - this.t0) * this.ctx.sampleRate;
  }

  /** Send a pad state to the worklet now. */
  private push(st: State) {
    const n = this.node;
    if (!n || !this.ctx) return;
    const t = this.ctx.currentTime;
    const set = (name: string, v: number) => {
      const p = n.parameters.get(name)!;
      p.cancelScheduledValues(t);
      p.setValueAtTime(v, t);
    };
    set('x', st.x);
    set('y', st.y);
    set('touch', st.touch);
    set('program', st.program);
  }

  // ── the surface ─────────────────────────────────────────────────────

  private wireSurface() {
    const c = this.surface;
    const at = (e: PointerEvent | MouseEvent) => {
      const r = c.getBoundingClientRect();
      return { x: Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), y: Math.min(1, Math.max(0, 1 - (e.clientY - r.top) / r.height)) };
    };
    c.addEventListener('pointerdown', (e) => {
      if (this.grabbed || e.button !== 0) return;
      c.setPointerCapture(e.pointerId);
      this.pressed = true;
      this.move({ ...at(e), touch: 1 });
      this.el.focus();
      e.preventDefault();
    });
    c.addEventListener('pointermove', (e) => {
      if (this.grabbed || !this.pressed) return;
      this.move({ ...at(e), touch: 1 });
    });
    const up = () => {
      if (this.grabbed || !this.pressed) return;
      this.pressed = false;
      if (!this.hold) this.move({ touch: 0 });
    };
    c.addEventListener('pointerup', up);
    c.addEventListener('pointercancel', up);
    // grabbed: the touchpad's relative motion moves the point
    document.addEventListener('pointerlockchange', () => {
      this.grabbed = document.pointerLockElement === c;
      if (this.grabbed) this.openTouchpad();
      else this.closeTouchpad();
      if (!this.grabbed && !this.hold) this.move({ touch: 0 });
      this.drawButtons();
      this.draw();
    });
    c.addEventListener('mousemove', (e) => {
      if (!this.grabbed || this.absolute) return;
      const span = Math.max(240, c.clientWidth * 1.4);
      this.move({
        x: Math.min(1, Math.max(0, this.live.x + e.movementX / span)),
        y: Math.min(1, Math.max(0, this.live.y - e.movementY / span)),
        touch: 1,
      });
      clearTimeout(this.idle);
      this.idle = window.setTimeout(() => {
        if (this.grabbed && !this.hold && !this.pressed) this.move({ touch: 0 });
      }, 220);
    });
    // two fingers on a grabbed touchpad scroll nothing
    c.addEventListener('wheel', (e) => this.grabbed && e.preventDefault(), { passive: false });
    c.addEventListener('mousedown', () => {
      if (this.grabbed && !this.absolute) {
        this.pressed = true;
        this.move({ touch: 1 });
      }
    });
    c.addEventListener('mouseup', () => {
      if (this.grabbed && !this.absolute) {
        this.pressed = false;
        if (!this.hold) this.move({ touch: 0 });
      }
    });
  }

  /** Listen to the kernel's touchpad; fall back to relative if it has none. */
  private openTouchpad() {
    this.closeTouchpad();
    const es = new EventSource(`/api/app/touchpad?t=${encodeURIComponent(this.store.api.token)}`);
    this.touchpad = es;
    es.addEventListener('info', (e) => {
      const info = JSON.parse((e as MessageEvent).data) as { device?: string; size_mm?: [number, number] };
      this.absolute = true;
      this.touchpadName = info.device ?? 'touchpad';
      const size = info.size_mm ? ` (${info.size_mm[0].toFixed(0)} × ${info.size_mm[1].toFixed(0)} mm)` : '';
      this.say(`${this.touchpadName}${size} is the pad: a finger down plays, lifting releases. Esc lets go.`);
      this.draw();
    });
    es.addEventListener('frame', (e) => {
      const f = JSON.parse((e as MessageEvent).data) as { contacts: { id: number; x: number; y: number }[] };
      this.onContacts(f.contacts);
    });
    es.onerror = () => {
      // no reader (no precision touchpad, or not this system): relative
      if (!this.absolute) {
        es.close();
        if (this.touchpad === es) this.touchpad = null;
        this.say('no precision touchpad to read: the pad follows the pointer (move to play, Esc lets go)');
        this.draw();
      }
    };
  }

  private closeTouchpad() {
    this.touchpad?.close();
    this.touchpad = null;
    this.absolute = false;
    this.finger = null;
  }

  /** A touchpad frame: the playing finger moves the pad; none lifts it. */
  private onContacts(contacts: { id: number; x: number; y: number }[]) {
    if (!this.grabbed || !this.absolute) return;
    let c = contacts.find((k) => k.id === this.finger);
    if (!c && contacts.length) {
      // a new gesture: the first finger down, or the one still down
      c = contacts[0];
      this.finger = c.id;
    }
    if (c) {
      this.move({ x: Math.min(1, Math.max(0, c.x)), y: Math.min(1, Math.max(0, 1 - c.y)), touch: 1 });
    } else {
      this.finger = null;
      if (!this.hold) this.move({ touch: 0 });
    }
  }

  private grab() {
    if (this.grabbed) return void document.exitPointerLock();
    try {
      const r = this.surface.requestPointerLock() as unknown as Promise<void> | undefined;
      r?.catch?.(() => this.say('the browser would not hand over the pointer', true));
    } catch {
      this.say('the browser would not hand over the pointer', true);
    }
    if (!this.srcNode) void this.start();
  }

  private setHold(on: boolean) {
    this.hold = on;
    if (!on && !this.pressed && !this.grabbed) this.move({ touch: 0 });
    else if (on && this.live.touch === 0) this.move({ touch: 1 });
    this.drawButtons();
  }

  private setProgram(i: number) {
    this.move({ program: i });
    this.progs.querySelectorAll<HTMLElement>('.pad-prog').forEach((b) => b.classList.toggle('on', b.dataset.i === String(i)));
  }

  /** A change of the live state: to the worklet, to the take, to the screen. */
  private move(ch: Partial<State>) {
    const next = { ...this.live, ...ch };
    this.live = next;
    // playing the pad by hand takes it back from the take
    if (this.takePlaying) this.setTakePlaying(false);
    this.push(next);
    if (this.rec && this.ctx) {
      const r = this.nowAbs() - this.rec.startAbs;
      if (r >= 0 && r < this.loopLen) this.rec.moves.push({ ...next, r, p: (this.rec.p0 + r) % this.loopLen });
    }
    if (next.touch) this.trail.push({ x: next.x, y: next.y, at: performance.now() });
    if (this.trail.length > 60) this.trail.shift();
    this.drawReadout();
    this.draw();
  }

  // ── takes ───────────────────────────────────────────────────────────

  private async record() {
    if (this.rec) return;
    if (!this.srcNode) await this.start();
    if (!this.srcNode || !this.ctx) return;
    this.setTakePlaying(false);
    const abs = this.nowAbs();
    const p0 = ((Math.floor(abs) % this.loopLen) + this.loopLen) % this.loopLen;
    this.rec = { startAbs: abs, p0, moves: [{ ...this.live, r: 0, p: p0 }] };
    this.say('recording one pass of the loop…');
    this.drawButtons();
  }

  /** Called every frame while recording: end the take after one pass. */
  private finishRecording() {
    const rec = this.rec!;
    this.rec = null;
    const L = this.loopLen;
    // the state at the top of the loop is the last move made before the wrap
    const beforeWrap = rec.moves.filter((m) => rec.p0 + m.r < L);
    const atTop = beforeWrap[beforeWrap.length - 1] ?? rec.moves[0];
    const moves: Move[] = [{ x: atTop.x, y: atTop.y, touch: atTop.touch, program: atTop.program, p: 0 }, ...rec.moves.map((m) => ({ x: m.x, y: m.y, touch: m.touch, program: m.program, p: m.p }))].sort((a, b) => a.p - b.p);
    this.take = { moves, key: this.key() };
    this.say(`take recorded: ${rec.moves.length - 1} move${rec.moves.length === 2 ? '' : 's'}; it plays the pad now`);
    this.setTakePlaying(true);
  }

  private clearTake() {
    this.setTakePlaying(false);
    this.take = null;
    this.drawButtons();
  }

  private setTakePlaying(on: boolean) {
    if (on && !this.take) return;
    this.takePlaying = on;
    this.scheduledThrough = -1;
    if (on) this.scheduleTake();
    else this.push(this.live);
    this.drawButtons();
  }

  /** Schedule the take's moves on the worklet for this pass and the next. */
  private scheduleTake() {
    const ctx = this.ctx;
    const n = this.node;
    if (!ctx || !n || !this.take || !this.takePlaying) return;
    const sr = ctx.sampleRate;
    const pass = Math.floor(Math.max(0, this.nowAbs()) / this.loopLen);
    const now = ctx.currentTime;
    if (this.scheduledThrough < 0) {
      for (const name of ['x', 'y', 'touch', 'program']) n.parameters.get(name)!.cancelScheduledValues(now);
      // the state at this moment of the take, then the rest of this pass
      const pos = ((this.nowAbs() % this.loopLen) + this.loopLen) % this.loopLen;
      const cur = this.stateAt(pos);
      for (const [name, v] of Object.entries({ x: cur.x, y: cur.y, touch: cur.touch, program: cur.program })) n.parameters.get(name)!.setValueAtTime(v, now);
      this.scheduledThrough = pass - 1;
    }
    while (this.scheduledThrough < pass + 1) {
      const k = this.scheduledThrough + 1;
      const base = this.t0 + (k * this.loopLen) / sr;
      for (const m of this.take.moves) {
        const t = base + m.p / sr;
        if (t <= now) continue;
        n.parameters.get('x')!.setValueAtTime(m.x, t);
        n.parameters.get('y')!.setValueAtTime(m.y, t);
        n.parameters.get('touch')!.setValueAtTime(m.touch, t);
        n.parameters.get('program')!.setValueAtTime(m.program, t);
      }
      this.scheduledThrough = k;
    }
  }

  private stateAt(pos: number): State {
    const ms = this.take?.moves ?? [];
    let s: State = ms[0] ?? this.live;
    for (const m of ms) {
      if (m.p > pos) break;
      s = m;
    }
    return s;
  }

  private tick() {
    const loop = () => {
      if (!this.srcNode) return;
      if (this.rec && this.nowAbs() - this.rec.startAbs >= this.loopLen) this.finishRecording();
      if (this.takePlaying) this.scheduleTake();
      this.draw();
      this.raf = requestAnimationFrame(loop);
    };
    cancelAnimationFrame(this.raf);
    this.raf = requestAnimationFrame(loop);
  }

  // ── print ───────────────────────────────────────────────────────────

  private async print() {
    const t = this.track;
    const s = this.store.session;
    if (!t || !s || this.busy) return;
    const moves: Move[] | null = this.take?.key === this.key() ? this.take.moves : this.live.touch ? [{ ...this.live, p: 0 }] : null;
    if (!moves) {
      this.say('record a pass first (Rec), or hold a setting on the pad, then print', true);
      return;
    }
    this.busy = true;
    this.drawButtons();
    try {
      // the take becomes code (sangoma/takes/), and the print is the kernel's
      // render of that file: what is kept is what the track holds
      this.say('writing the take and printing it…');
      const from = Math.max(1, Math.floor(Number(this.fromIn.value) || 1));
      const to = Math.max(from, Math.floor(Number(this.toIn.value) || from));
      const j = await this.store.api.post<{ print: { file: string; peak: number }; session: NonNullable<Store['session']>; file: string }>('/api/app/pad/take', {
        track: t.id,
        from_bar: from,
        to_bar: to,
        moves: moves.map((m) => ({ p: m.p, x: m.x, y: m.y, touch: m.touch, program: m.program })),
      });
      const used = [...new Set(moves.filter((m) => m.touch).map((m) => PROGRAMS[m.program]?.name))].join(', ') || PROGRAMS[moves[0].program]?.name;
      const peak = j.print?.peak ?? 0;
      this.stop();
      this.clearTake();
      this.store.session = j.session;
      this.store.emit('session');
      this.say(`printed ${used} into ${t.name}, bars ${from}–${to}, from ${j.file}${peak > 1 ? ` (peaks at ${(20 * Math.log10(peak)).toFixed(1)} dBFS: the track's fader and the master take it from here)` : ''}. Render (F5) to hear it in the song.`);
      this.store.say(`pad: the take is ${j.file}; printed into ${t.name}, bars ${from}–${to}`);
    } catch (e) {
      this.say(`print failed: ${(e as Error).message}`, true);
    } finally {
      this.busy = false;
      this.drawButtons();
    }
  }

  private async undo() {
    try {
      const r = await this.store.api.post<{ undone: { track: string; span: [number, number]; note: string }; session: NonNullable<Store['session']> }>('/api/app/pad/undo', {});
      this.stop();
      this.store.session = r.session;
      this.store.emit('session');
      const name = r.session.tracks.find((t) => t.id === r.undone.track)?.name ?? r.undone.track;
      this.say(`undid the ${r.undone.note || 'last'} print on ${name}`);
      this.store.say(`pad: undid the last print on ${name}`);
    } catch (e) {
      this.say((e as Error).message, true);
    }
  }

  // ── keys and drawing ────────────────────────────────────────────────

  private onKey(e: KeyboardEvent) {
    if ((e.target as HTMLElement).closest('input, select, textarea')) return;
    if (/^[0-9]$/.test(e.key)) {
      const i = (Number(e.key) + 9) % 10;
      if (i < PROGRAMS.length) this.setProgram(i);
    } else if (e.key === ' ') void this.togglePlay();
    else if (e.key.toLowerCase() === 'h') this.setHold(!this.hold);
    else if (e.key.toLowerCase() === 'r') void this.record();
    else if (e.key === 'Escape' && this.hold) this.setHold(false);
    else return;
    e.preventDefault();
    e.stopPropagation();
  }

  private say(text: string, bad = false) {
    this.status.textContent = text;
    this.status.classList.toggle('bad', bad);
  }

  private drawButtons() {
    const playing = !!this.srcNode;
    this.playBtn.querySelector('span')!.textContent = playing ? 'Stop' : 'Play loop';
    this.playBtn.classList.toggle('on', playing);
    this.holdBtn.classList.toggle('on', this.hold);
    this.grabBtn.classList.toggle('on', this.grabbed);
    this.grabBtn.querySelector('span')!.textContent = this.grabbed ? 'Touchpad grabbed (Esc)' : 'Grab touchpad';
    this.recBtn.classList.toggle('rec', !!this.rec);
    this.recBtn.querySelector('span')!.textContent = this.rec ? 'Recording…' : 'Rec a pass';
    this.takeBtn.disabled = !this.take;
    this.takeBtn.classList.toggle('on', this.takePlaying);
    this.printBtn.disabled = this.busy;
    const m = this.take?.moves.length ?? 0;
    this.takeInfo.textContent = this.take
      ? `take: ${m - 1} move${m === 2 ? '' : 's'} over one pass${this.takePlaying ? ', playing' : ''}`
      : 'no take yet';
  }

  private drawReadout() {
    const p = PROGRAMS[this.live.program];
    const s = this.store.session;
    const beat = s ? (60 * s.sample_rate) / s.tempo : 1;
    const [rx, ry] = readout(this.live.program, this.live.x, this.live.y, beat);
    clear(this.readX);
    clear(this.readY);
    this.readX.append(el('span', { class: 'muted' }, [`X ${p.x}`]), el('b', {}, [rx]));
    this.readY.append(el('span', { class: 'muted' }, [`Y ${p.y}`]), el('b', {}, [ry]));
  }

  private draw() {
    const c = this.surface;
    const wrap = c.parentElement;
    if (!wrap) return;
    const size = Math.max(160, Math.min(wrap.clientWidth - 16, wrap.clientHeight - 16, 640));
    const dpr = window.devicePixelRatio || 1;
    if (c.width !== Math.round(size * dpr)) {
      c.width = Math.round(size * dpr);
      c.height = Math.round(size * dpr);
      c.style.width = `${size}px`;
      c.style.height = `${size}px`;
    }
    const g = c.getContext('2d')!;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.fillStyle = '#111214';
    g.fillRect(0, 0, size, size);
    // the LED grid
    const cells = 16;
    const cell = size / cells;
    const live = this.takePlaying && this.take && this.srcNode ? this.stateAt(((this.nowAbs() % this.loopLen) + this.loopLen) % this.loopLen) : this.live;
    const px = live.x * size;
    const py = (1 - live.y) * size;
    const now = performance.now();
    for (let i = 0; i < cells; i++) {
      for (let j = 0; j < cells; j++) {
        const cx = (i + 0.5) * cell;
        const cy = (j + 0.5) * cell;
        let glow = 0;
        if (live.touch) glow = Math.max(0, 1 - Math.hypot(cx - px, cy - py) / (cell * 2.2));
        for (const t of this.trail) {
          const age = (now - t.at) / 600;
          if (age > 1) continue;
          glow = Math.max(glow, (1 - age) * 0.5 * Math.max(0, 1 - Math.hypot(cx - t.x * size, cy - (1 - t.y) * size) / (cell * 1.2)));
        }
        const base = 0.08;
        const v = base + glow * 0.92;
        const take = this.takePlaying;
        g.fillStyle = take ? `rgba(226,181,62,${v})` : `rgba(224,90,60,${v})`;
        g.fillRect(i * cell + 1.5, j * cell + 1.5, cell - 3, cell - 3);
      }
    }
    // the point
    g.strokeStyle = live.touch ? '#ffffff' : '#6b6b6b';
    g.lineWidth = 1;
    g.beginPath();
    g.moveTo(px, 0);
    g.lineTo(px, size);
    g.moveTo(0, py);
    g.lineTo(size, py);
    g.globalAlpha = 0.25;
    g.stroke();
    g.globalAlpha = 1;
    g.beginPath();
    g.arc(px, py, live.touch ? 9 : 6, 0, Math.PI * 2);
    g.stroke();
    // program and loop position
    g.font = '600 13px system-ui, sans-serif';
    g.fillStyle = '#f0f0f0';
    g.fillText(PROGRAMS[live.program]?.name ?? '', 10, 20);
    g.font = '11px system-ui, sans-serif';
    g.fillStyle = '#9d9d9d';
    const p = PROGRAMS[live.program];
    g.fillText(`↔ ${p?.x}   ↕ ${p?.y}`, 10, 36);
    if (this.grabbed) {
      g.fillStyle = '#8fd0ff';
      g.fillText(this.absolute ? `${this.touchpadName}: absolute · Esc lets go` : 'pointer (relative) · Esc lets go', 10, size - 26);
    }
    if (this.srcNode && this.loopLen) {
      const f = (((this.nowAbs() % this.loopLen) + this.loopLen) % this.loopLen) / this.loopLen;
      g.fillStyle = '#333';
      g.fillRect(0, size - 5, size, 5);
      g.fillStyle = this.rec ? '#f14c4c' : '#e2b53e';
      g.fillRect(0, size - 5, f * size, 5);
      // bar ticks
      const bars = Math.max(1, Math.round(this.loopLen / this.barFrames));
      g.fillStyle = '#111214';
      for (let k = 1; k < bars; k++) g.fillRect((k / bars) * size - 0.5, size - 5, 1, 5);
    }
    if (this.rec) {
      g.fillStyle = '#f14c4c';
      g.beginPath();
      g.arc(size - 16, 16, 6, 0, Math.PI * 2);
      g.fill();
    }
  }

  onShow(): void {
    this.fillTracks();
    this.adopt(false);
    this.draw();
    this.drawReadout();
  }

  onHide(): void {
    if (this.grabbed) document.exitPointerLock();
  }

  dispose(): void {
    this.closeTouchpad();
    this.stop();
    void this.ctx?.close();
    this.unsubs.forEach((u) => u());
  }
}
