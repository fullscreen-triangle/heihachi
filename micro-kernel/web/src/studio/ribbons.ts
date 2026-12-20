/**
 * Ribbons: the selected thing, joined to what it has to do with in the
 * other columns.
 *
 * The studio shows one project in three columns (files, chat and text, the
 * DAW), and one thing has a face in several of them: a track is a lane and
 * a strip, the file it plays, the scripts that changed it, the plan that put
 * it there. Click any face and ribbons run from it to the others, each
 * saying why the two belong together. The links are read by the kernel off
 * the project (daw/links.rs); the page only finds where each thing is drawn.
 *
 * A view marks what it draws with `data-ent="<thing>"`; a view that draws
 * on a canvas or in the editor gives rectangles through `provide`. Ribbons
 * only cross columns: what shares a column with the selection is marked,
 * not joined.
 */

import type { Column, Store } from './store';

export interface AnchorRect {
  left: number;
  top: number;
  right: number;
  bottom: number;
  col: Column;
  /** Out of sight in its own view (scrolled away, or inside a closed folder). */
  clipped?: boolean;
}

export type AnchorProvider = (ent: string) => AnchorRect[];

/** A file outside the project, as the kernel names it. */
export const pathEnt = (file: string): string => `path:${file.replace(/\\/g, '/').toLowerCase()}`;

const NS = 'http://www.w3.org/2000/svg';
const THICK = 20;

export function columnOf(node: Element): Column | null {
  if (node.closest('.sidebar')) return 0;
  if (node.closest('.center')) return 1;
  if (node.closest('.daw-col')) return 2;
  return null;
}

/** The thing's name for a person. */
export function entLabel(store: Store, ent: string): string {
  const i = ent.indexOf(':');
  const [kind, id] = i < 0 ? [ent, ''] : [ent.slice(0, i), ent.slice(i + 1)];
  const s = store.session;
  switch (kind) {
    case 'master':
      return 'master';
    case 'track':
      return s?.tracks.find((t) => t.id === id)?.name ?? id;
    case 'bus':
      return `bus ${s?.buses.find((b) => b.id === id)?.name ?? id}`;
    case 'file':
    case 'path':
      return id.split('/').pop() ?? id;
    case 'slot':
      return `slot ${id}`;
    case 'plan':
      return `plan ${id.replace('/', ': ')}`;
    case 'section':
      return s?.sections?.find((x) => x.id === id)?.name ?? id;
    default:
      return ent;
  }
}

function colourOf(store: Store, ent: string): string {
  const s = store.session;
  if (ent.startsWith('track:')) return s?.tracks.find((t) => t.id === ent.slice(6))?.colour ?? '#9cdcfe';
  if (ent.startsWith('bus:')) return s?.buses.find((b) => b.id === ent.slice(4))?.colour ?? '#c586c0';
  if (ent === 'master') return '#e0e0e0';
  if (ent.startsWith('slot:') || ent.startsWith('plan:')) return '#e2b53e';
  if (ent.startsWith('path:')) return '#6fcf97';
  if (ent.startsWith('section:')) return '#c586c0';
  return '#4fc1ff';
}

export class Ribbons {
  /** A chip for the status bar: what is selected and how many links it has. */
  readonly chip = document.createElement('span');
  private svg = document.createElementNS(NS, 'svg');
  private providers: AnchorProvider[] = [];
  private paths: SVGPathElement[] = [];
  private labels: SVGTextElement[] = [];
  private marked = new Map<Element, string>();
  private clips = new WeakMap<Element, boolean>();
  private raf = 0;
  private on = true;
  private last = '';

  constructor(private store: Store, root: HTMLElement) {
    this.svg.setAttribute('class', 'ribbons');
    root.append(this.svg);
    try {
      this.on = localStorage.getItem('wb.ribbons') !== 'off';
    } catch {
      /* per-viewer convenience only */
    }
    this.chip.className = 'sb-item clickable sb-links';
    this.chip.addEventListener('click', (e) => {
      if ((e.target as HTMLElement).classList.contains('chip-x')) return store.select(null);
      this.on = !this.on;
      try {
        localStorage.setItem('wb.ribbons', this.on ? 'on' : 'off');
      } catch {
        /* as above */
      }
      this.wake();
    });
    // a click on anything a view marked selects it, in the column it was clicked in
    document.addEventListener(
      'click',
      (e) => {
        const node = (e.target as Element | null)?.closest?.('[data-ent]') as HTMLElement | null;
        const ent = node?.dataset.ent;
        if (!node || !ent || ent.startsWith('dir:')) return;
        const col = columnOf(node);
        if (col !== null) store.select(ent, col);
      },
      true,
    );
    window.addEventListener('keydown', (e) => {
      if (e.key !== 'Escape' || !store.selection) return;
      if ((e.target as HTMLElement).closest('input, textarea, select, .monaco-editor')) return;
      store.select(null);
    });
    store.on('selection', () => this.wake());
    store.on('links', () => this.wake());
    this.wake();
  }

  /** Rectangles for things a view draws without elements (a canvas, the editor). */
  provide(p: AnchorProvider): void {
    this.providers.push(p);
  }

  private wake(): void {
    if (!this.raf) this.raf = requestAnimationFrame(this.tick);
  }

  private tick = (): void => {
    this.raf = 0;
    this.draw();
    if (this.store.selection && this.on) this.raf = requestAnimationFrame(this.tick);
  };

  /** Whether an ancestor cuts off what scrolls out of it. */
  private clipper(p: Element): boolean {
    let c = this.clips.get(p);
    if (c === undefined) {
      const cs = getComputedStyle(p);
      c = /(auto|scroll|hidden|clip)/.test(`${cs.overflowX} ${cs.overflowY}`);
      this.clips.set(p, c);
    }
    return c;
  }

  /** Where an element shows, cut to what its scrolling ancestors let through. */
  private visible(node: Element, col: Column): AnchorRect | null {
    const r = node.getBoundingClientRect();
    if (r.width === 0 && r.height === 0) return null;
    let { left, top, right, bottom } = r;
    let clipped = false;
    for (let p = node.parentElement; p && p !== document.body; p = p.parentElement) {
      if (!this.clipper(p)) continue;
      const c = p.getBoundingClientRect();
      if (bottom <= c.top) {
        top = c.top;
        bottom = c.top + 4;
        clipped = true;
      } else if (top >= c.bottom) {
        top = c.bottom - 4;
        bottom = c.bottom;
        clipped = true;
      } else {
        top = Math.max(top, c.top);
        bottom = Math.min(bottom, c.bottom);
      }
      if (right <= c.left) {
        left = c.left;
        right = c.left + 4;
        clipped = true;
      } else if (left >= c.right) {
        left = c.right - 4;
        right = c.right;
        clipped = true;
      } else {
        left = Math.max(left, c.left);
        right = Math.min(right, c.right);
      }
    }
    return { left, top, right, bottom, col, clipped };
  }

  /** Every place a thing is drawn now, with the elements that draw it. */
  private anchors(ent: string, byEnt: Map<string, HTMLElement[]>): { rects: AnchorRect[]; nodes: HTMLElement[] } {
    const rects: AnchorRect[] = [];
    const nodes: HTMLElement[] = [];
    for (const n of byEnt.get(ent) ?? []) {
      const col = columnOf(n);
      const r = col === null ? null : this.visible(n, col);
      if (r) {
        rects.push(r);
        nodes.push(n);
      }
    }
    for (const p of this.providers) rects.push(...p(ent));
    if (ent.startsWith('file:') && !rects.some((r) => r.col === 0)) {
      // a file the explorer does not show (its folder is closed): the nearest folder that shows
      const parts = ent.slice(5).split('/');
      for (let k = parts.length - 1, found = false; k > 0 && !found; k--) {
        for (const n of byEnt.get(`dir:${parts.slice(0, k).join('/')}`) ?? []) {
          const r = this.visible(n, 0);
          if (r) {
            rects.push({ ...r, clipped: true });
            found = true;
          }
        }
      }
    }
    return { rects, nodes };
  }

  private draw(): void {
    const sel = this.store.selection;
    const marks = new Map<Element, string>();
    const shapes: { d: string; colour: string; faint: boolean; label: string; lx: number; ly: number; anchor: string }[] = [];
    let unseen: string[] = [];
    let linked: { ent: string; why: string }[] = [];
    if (sel) {
      const byEnt = new Map<string, HTMLElement[]>();
      document.querySelectorAll<HTMLElement>('[data-ent]').forEach((n) => {
        const e = n.dataset.ent!;
        const list = byEnt.get(e);
        if (list) list.push(n);
        else byEnt.set(e, [n]);
      });
      const own = this.anchors(sel.ent, byEnt);
      own.nodes.forEach((n) => marks.set(n, 'ent-sel'));
      // the face that was clicked, else any face that shows
      const source = own.rects.find((r) => r.col === sel.col && !r.clipped) ?? own.rects.find((r) => r.col === sel.col) ?? own.rects[0];
      linked = this.store.linked(sel.ent);
      const targets: { ent: string; why: string; rects: AnchorRect[] }[] = [{ ent: sel.ent, why: '', rects: own.rects.filter((r) => r !== source) }];
      const seen = new Set<string>([sel.ent]);
      for (const l of linked) {
        const a = this.anchors(l.ent, byEnt);
        a.nodes.forEach((n) => {
          if (!marks.has(n)) marks.set(n, 'ent-linked');
        });
        if (!a.rects.length && !seen.has(l.ent)) unseen.push(`${entLabel(this.store, l.ent)} (${l.why})`);
        seen.add(l.ent);
        targets.push({ ent: l.ent, why: l.why, rects: a.rects });
      }
      unseen = [...new Set(unseen)];
      if (source && this.on) {
        for (const t of targets) {
          for (const r of t.rects) {
            if (r.col === source.col) continue;
            shapes.push(this.ribbon(source, r, colourOf(this.store, t.ent === sel.ent ? sel.ent : t.ent), t.why));
          }
        }
      }
    }
    // marks on the elements
    for (const [n, cls] of this.marked) {
      if (marks.get(n) !== cls) n.classList.remove(cls);
    }
    for (const [n, cls] of marks) n.classList.add(cls);
    this.marked = marks;
    // the ribbons
    while (this.paths.length < shapes.length) {
      const p = document.createElementNS(NS, 'path');
      const t = document.createElementNS(NS, 'text');
      this.svg.append(p, t);
      this.paths.push(p);
      this.labels.push(t);
    }
    this.paths.forEach((p, i) => {
      const s = shapes[i];
      const t = this.labels[i];
      if (!s) {
        p.style.display = 'none';
        t.style.display = 'none';
        return;
      }
      p.style.display = '';
      p.setAttribute('d', s.d);
      p.setAttribute('fill', s.colour);
      p.setAttribute('stroke', s.colour);
      p.setAttribute('class', s.faint ? 'faint' : '');
      t.style.display = s.label ? '' : 'none';
      t.textContent = s.label;
      t.setAttribute('x', String(s.lx));
      t.setAttribute('y', String(s.ly));
      t.setAttribute('text-anchor', s.anchor);
      t.setAttribute('fill', s.colour);
    });
    this.svg.dataset.count = String(shapes.length);
    // the chip
    const key = `${sel?.ent}|${linked.length}|${unseen.length}|${this.on}|${shapes.length}`;
    if (key !== this.last) {
      this.last = key;
      this.chip.replaceChildren();
      if (sel) {
        const n = new Set(linked.map((l) => l.ent)).size;
        const text = document.createElement('span');
        text.textContent = `⇄ ${entLabel(this.store, sel.ent)} · ${n} link${n === 1 ? '' : 's'}${unseen.length ? ` · ${unseen.length} not in view` : ''}${this.on ? '' : ' · ribbons off'}`;
        const x = document.createElement('button');
        x.className = 'chip-x';
        x.textContent = '×';
        x.title = 'Clear the selection (Esc)';
        this.chip.append(text, x);
        this.chip.title = `${sel.ent}\n${linked.map((l) => `· ${l.why}: ${entLabel(this.store, l.ent)}`).join('\n') || 'no links'}${unseen.length ? `\n\nnot in view now:\n· ${unseen.join('\n· ')}` : ''}\n\nClick to turn the ribbons ${this.on ? 'off' : 'on'}.`;
      } else this.chip.title = '';
    }
  }

  /** A band from one rectangle's facing edge to another's. */
  private ribbon(a: AnchorRect, b: AnchorRect, colour: string, why: string) {
    const right = b.col > a.col;
    const edge = (r: AnchorRect, facingRight: boolean) => {
      const h = Math.min(r.bottom - r.top, THICK);
      // a tall thing (a mixer strip) is met at its top, a row at its middle
      const y0 = r.bottom - r.top > 60 ? r.top + 2 : (r.top + r.bottom) / 2 - h / 2;
      return { x: facingRight ? r.right : r.left, y0, y1: y0 + h };
    };
    const s = edge(a, right);
    const t = edge(b, !right);
    const m = (s.x + t.x) / 2;
    const d = `M${s.x},${s.y0} C${m},${s.y0} ${m},${t.y0} ${t.x},${t.y0} L${t.x},${t.y1} C${m},${t.y1} ${m},${s.y1} ${s.x},${s.y1} Z`;
    return { d, colour, faint: !!b.clipped, label: why, lx: t.x + (right ? -8 : 8), ly: t.y0 - 3, anchor: right ? 'end' : 'start' };
  }
}
