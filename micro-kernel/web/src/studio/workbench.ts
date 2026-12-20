/**
 * The workbench: VS Code's layout, with the DAW as its third column.
 *
 *   ┌──────────── title bar: project, transport, A/B, render ───────────────┐
 *   │act│ explorer │ chat · files (tabs)          │ DAW: arrange · mixer ·   │
 *   │ivi│ renders  │                              │      charts (tabs)       │
 *   │ty │ graph    ├──────────────────────────────┤                          │
 *   │   │          │ problems · margins · output  │                          │
 *   └──────────────────────────── status bar ───────────────────────────────┘
 */

import { el, clear } from './dom';

export interface Tab {
  id: string;
  title: string;
  icon?: string;
  el: HTMLElement;
  dirty?: boolean;
  /** Tooltip, e.g. the file path. */
  detail?: string;
  /** A pinned tab has no close button. */
  pinned?: boolean;
  onShow?(): void;
  onHide?(): void;
  save?(): Promise<void>;
  dispose?(): void;
}

export interface SideView {
  id: string;
  title: string;
  icon: string;
  el: HTMLElement;
  actions?: HTMLElement[];
  onShow?(): void;
}

export interface PanelView {
  id: string;
  title: string;
  el: HTMLElement;
  badge?: () => string;
  onShow?(): void;
}

// Icons in the style of VS Code's codicons: 16×16, one stroke colour.
const P: Record<string, string> = {
  files: 'M3 1.5h6l4 4v9H3z M9 1.5v4h4',
  history: 'M8 2.5a5.5 5.5 0 1 1-5.2 3.7 M2.5 2.5v3.5H6 M8 5v3.3l2.2 1.4',
  graph: 'M4 4.5a1.5 1.5 0 1 0 0-.01 M12 4.5a1.5 1.5 0 1 0 0-.01 M8 12a1.5 1.5 0 1 0 0-.01 M5.3 5.2l2 5.3 M10.7 5.2l-2 5.3 M5.5 4.5h5',
  arrange: 'M1.5 3.5h13 M1.5 8h13 M1.5 12.5h13 M3 2.5h5v2H3z M6 7h6v2H6z M2.5 11.5h4v2h-4z',
  mixer: 'M4 2v12 M8 2v12 M12 2v12 M2.5 10h3 M6.5 5h3 M10.5 8h3',
  charts: 'M2 14V2 M2 14h12 M5 11V8 M8 11V5 M11 11V7',
  pad: 'M2.5 2.5h11v11h-11z M2.5 6.2h11 M2.5 9.8h11 M6.2 2.5v11 M9.8 2.5v11 M11.7 4.3a.01.01 0 1 0 .01 0',
  assistant: 'M2.5 3.5h11v7h-6l-3 3v-3h-2z M5.5 7h.01 M8 7h.01 M10.5 7h.01',
  play: 'M5 3l8 5-8 5z',
  pause: 'M5 3v10 M11 3v10',
  stop: 'M4 4h8v8H4z',
  loop: 'M2.5 8V6.5a3 3 0 0 1 3-3h7 M10.5 1.5l2 2-2 2 M13.5 8v1.5a3 3 0 0 1-3 3h-7 M5.5 14.5l-2-2 2-2',
  render: 'M8 2v8 M5 7l3 3 3-3 M3 12.5h10',
  close: 'M4 4l8 8 M12 4l-8 8',
  file: 'M4 1.5h5l3 3v10H4z',
  folder: 'M1.5 4.5v8h13v-7H7.5l-1.5-1.5h-4.5z',
  chevronRight: 'M6 3.5l4.5 4.5L6 12.5',
  chevronDown: 'M3.5 6l4.5 4.5L12.5 6',
  plus: 'M8 3v10 M3 8h10',
  refresh: 'M13 8a5 5 0 1 1-1.5-3.5 M13 2.5v3h-3',
  run: 'M5 3l8 5-8 5z',
  send: 'M2 8l12-5.5-4.5 12-2-4.5z',
  import: 'M8 2v8 M5 7l3 3 3-3 M2.5 11v2.5h11V11',
  sgn: 'M3 13l3-10 M8 13l3-10 M2 6h11 M2 10h11',
  daw: 'M1.5 2.5h13v11h-13z M10 2.5v11 M1.5 6h8.5',
  reference: 'M8 1.5l1.9 4 4.4.5-3.3 3 .9 4.3L8 11.1l-3.9 2.2.9-4.3-3.3-3 4.4-.5z',
  tag: 'M2 2.5h5.5l6 6-5 5-6-6z M5 5h.01',
  cut: 'M4.5 12a2 2 0 1 0 0 .01 M11.5 12a2 2 0 1 0 0 .01 M5.9 10.6L12 2 M10.1 10.6L4 2',
  key: 'M5.5 7.5a3 3 0 1 0 0 .01 M8.3 8.6l6 0 M12.3 8.6v2.2 M14.3 8.6v1.6',
  power: 'M8 1.5v6 M4.6 3.8a5 5 0 1 0 6.8 0',
  shape: 'M1.5 12.5l4-2 4 2 5-2.5 M1.5 12.5V8l4-5.5 4 6.5 5-4v5 M5.5 10.5V2.5 M9.5 12.5V9',
  profile: 'M2.5 2.5h3v3h-3z M2.5 10.5h3v3h-3z M8 4h5.5 M8 12h5.5 M3.2 7.9l.9.9 1.6-1.9 M8 8h5.5',
  samples: 'M2 13.5V9 M4.5 13.5V5 M7 13.5V2.5 M9.5 13.5V7 M12 13.5V4 M14.5 13.5V9.5',
  set: 'M4.5 8a3 3 0 1 0 0 .01 M11.5 8a3 3 0 1 0 0 .01 M4.5 8h.01 M11.5 8h.01 M1.5 3.5h13 M1.5 12.5h13',
};

export function icon(name: string, size = 16): SVGSVGElement {
  const NS = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('viewBox', '0 0 16 16');
  svg.setAttribute('width', String(size));
  svg.setAttribute('height', String(size));
  svg.setAttribute('class', `icon icon-${name}`);
  const path = document.createElementNS(NS, 'path');
  path.setAttribute('d', P[name] ?? P.file);
  svg.append(path);
  return svg;
}

export function button(
  label: string | Node,
  onClick: () => void,
  opts: { title?: string; cls?: string; icon?: string } = {},
): HTMLButtonElement {
  const b = el('button', { class: opts.cls ?? 'btn', title: opts.title ?? '' }) as HTMLButtonElement;
  if (opts.icon) b.append(icon(opts.icon));
  if (label) b.append(typeof label === 'string' ? el('span', {}, [label]) : label);
  b.addEventListener('click', (e) => {
    e.stopPropagation();
    onClick();
  });
  return b;
}

/** A tab strip and the body it switches. */
export class TabGroup {
  readonly strip = el('div', { class: 'tabs' });
  readonly body = el('div', { class: 'tab-body' });
  readonly root: HTMLElement;
  private tabs: Tab[] = [];
  active: Tab | null = null;
  private empty = el('div', { class: 'welcome' });
  onFocus: () => void = () => {};

  constructor(cls: string, private extra: HTMLElement[] = []) {
    this.root = el('div', { class: `editor ${cls}` }, [this.strip, this.body]);
    this.body.append(this.empty);
    this.root.addEventListener('pointerdown', () => this.onFocus(), true);
  }

  setEmpty(content: HTMLElement): void {
    clear(this.empty);
    this.empty.append(content);
  }

  find(id: string): Tab | undefined {
    return this.tabs.find((t) => t.id === id);
  }

  open(tab: Tab): Tab {
    const existing = this.find(tab.id);
    if (existing) {
      this.activate(existing);
      return existing;
    }
    this.tabs.push(tab);
    this.activate(tab);
    return tab;
  }

  activate(tab: Tab): void {
    if (this.active && this.active !== tab) this.active.onHide?.();
    this.active = tab;
    this.draw();
    clear(this.body);
    this.body.append(tab.el);
    tab.onShow?.();
  }

  close(id: string): void {
    const i = this.tabs.findIndex((t) => t.id === id);
    if (i < 0) return;
    const tab = this.tabs[i];
    if (tab.pinned) return;
    if (tab.dirty && !confirm(`${tab.title} has unsaved changes. Close it anyway?`)) return;
    tab.onHide?.();
    tab.dispose?.();
    this.tabs.splice(i, 1);
    if (this.active === tab) {
      this.active = null;
      const next = this.tabs[i] ?? this.tabs[i - 1];
      if (next) this.activate(next);
      else {
        clear(this.body);
        this.body.append(this.empty);
        this.draw();
      }
    } else this.draw();
  }

  refresh(tab: Tab): void {
    if (this.tabs.includes(tab)) this.draw();
  }

  draw(): void {
    clear(this.strip);
    for (const t of this.tabs) {
      const node = el('div', {
        class: `tab${t === this.active ? ' active' : ''}${t.dirty ? ' dirty' : ''}${t.pinned ? ' pinned' : ''}`,
        title: t.detail ?? t.title,
      });
      // a file's tab is one of the file's faces (ribbons.ts)
      if (t.id.startsWith('file:')) node.dataset.ent = t.id;
      if (t.icon) node.append(icon(t.icon, 14));
      node.append(el('span', { class: 'tab-title' }, [t.title]));
      if (!t.pinned) {
        const x = el('span', { class: 'tab-close', title: 'Close (Ctrl+W)' });
        x.append(icon('close', 12));
        x.addEventListener('click', (e) => {
          e.stopPropagation();
          this.close(t.id);
        });
        node.append(x);
      }
      node.addEventListener('click', () => this.activate(t));
      node.addEventListener('auxclick', (e) => {
        if (e.button === 1) this.close(t.id);
      });
      this.strip.append(node);
    }
    if (this.extra.length) this.strip.append(el('span', { class: 'grow' }), ...this.extra);
  }
}

export class Workbench {
  readonly root: HTMLElement;
  readonly titlebar = el('header', { class: 'titlebar' });
  readonly statusbar = el('footer', { class: 'statusbar' });
  /** The middle column: the chat and the files. */
  readonly center: TabGroup;
  /** The third column: the DAW. */
  readonly daw: TabGroup;
  private activity = el('nav', { class: 'activity' });
  private activityBottom = el('div', { class: 'activity-bottom' });
  private sidebar = el('aside', { class: 'sidebar' });
  private sideHead = el('div', { class: 'side-head' });
  private sideBody = el('div', { class: 'side-body' });
  private panel = el('section', { class: 'panel' });
  private panelTabs = el('div', { class: 'panel-tabs' });
  private panelBody = el('div', { class: 'panel-body' });
  private views = new Map<string, SideView>();
  private activeView: string | null = null;
  private panels = new Map<string, PanelView>();
  private activePanel: string | null = null;
  private focused: TabGroup;

  constructor(host: HTMLElement, dawExtra: HTMLElement[] = []) {
    this.center = new TabGroup('center-group');
    this.daw = new TabGroup('daw-group', dawExtra);
    this.focused = this.center;
    this.center.onFocus = () => (this.focused = this.center);
    this.daw.onFocus = () => (this.focused = this.daw);

    const sashSide = el('div', { class: 'sash sash-v' });
    const sashDaw = el('div', { class: 'sash sash-v' });
    const sashPanel = el('div', { class: 'sash sash-h' });
    this.sidebar.append(this.sideHead, this.sideBody);
    this.panel.append(this.panelTabs, this.panelBody);
    const middle = el('section', { class: 'center' }, [this.center.root, sashPanel, this.panel]);
    const third = el('section', { class: 'daw-col' }, [this.daw.root]);
    this.activity.append(this.activityBottom);
    this.root = el('div', { class: 'wb' }, [
      this.titlebar,
      el('div', { class: 'main' }, [this.activity, this.sidebar, sashSide, middle, sashDaw, third]),
      this.statusbar,
    ]);
    clear(host);
    host.append(this.root);

    const css = (name: string, px: number) => this.root.style.setProperty(name, `${Math.round(px)}px`);
    const saved = (k: string, d: number) => {
      try {
        return Number(localStorage.getItem(`wb.${k}`)) || d;
      } catch {
        return d;
      }
    };
    css('--side-w', saved('side', 240));
    css('--daw-w', saved('daw', Math.round(window.innerWidth * 0.47)));
    css('--panel-h', saved('panel', 180));
    this.sash(sashSide, 'x', '--side-w', 'side', 160, 600, 1);
    this.sash(sashDaw, 'x', '--daw-w', 'daw', 360, 2400, -1);
    this.sash(sashPanel, 'y', '--panel-h', 'panel', 60, 700, -1);

    window.addEventListener('keydown', (e) => {
      const active = this.focused.active;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') {
        e.preventDefault();
        void active?.save?.();
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'w' && active) {
        e.preventDefault();
        this.focused.close(active.id);
      }
    });
  }

  private sash(node: HTMLElement, axis: 'x' | 'y', prop: string, key: string, min: number, max: number, sign: 1 | -1) {
    node.addEventListener('pointerdown', (down) => {
      down.preventDefault();
      node.setPointerCapture(down.pointerId);
      const start = axis === 'x' ? down.clientX : down.clientY;
      const from = parseFloat(getComputedStyle(this.root).getPropertyValue(prop)) || 0;
      node.classList.add('dragging');
      const move = (e: PointerEvent) => {
        const d = ((axis === 'x' ? e.clientX : e.clientY) - start) * sign;
        const v = Math.max(min, Math.min(max, from + d));
        this.root.style.setProperty(prop, `${v}px`);
        try {
          localStorage.setItem(`wb.${key}`, String(v));
        } catch {
          /* per-viewer convenience only */
        }
        window.dispatchEvent(new Event('resize'));
      };
      const up = () => {
        node.classList.remove('dragging');
        node.removeEventListener('pointermove', move);
        node.removeEventListener('pointerup', up);
      };
      node.addEventListener('pointermove', move);
      node.addEventListener('pointerup', up);
    });
  }

  // ── activity bar and side bar ───────────────────────────────────────

  addView(view: SideView): void {
    this.views.set(view.id, view);
    const item = el('button', { class: 'act', title: view.title, 'data-view': view.id });
    item.append(icon(view.icon, 24));
    item.addEventListener('click', () => this.showView(this.activeView === view.id ? null : view.id));
    this.activity.insertBefore(item, this.activityBottom);
  }

  /** An activity-bar button that runs an action instead of showing a view. */
  addAction(id: string, title: string, iconName: string, run: () => void, bottom = false): HTMLElement {
    const item = el('button', { class: 'act', title, 'data-action': id });
    item.append(icon(iconName, 24));
    item.addEventListener('click', run);
    if (bottom) this.activityBottom.append(item);
    else this.activity.insertBefore(item, this.activityBottom);
    return item;
  }

  showView(id: string | null): void {
    this.activeView = id;
    this.root.classList.toggle('no-side', id === null);
    this.activity.querySelectorAll('.act[data-view]').forEach((n) =>
      n.classList.toggle('active', (n as HTMLElement).dataset.view === id),
    );
    if (!id) return;
    const v = this.views.get(id)!;
    clear(this.sideHead);
    this.sideHead.append(el('span', {}, [v.title.toUpperCase()]), el('span', { class: 'grow' }), ...(v.actions ?? []));
    clear(this.sideBody);
    this.sideBody.append(v.el);
    v.onShow?.();
    window.dispatchEvent(new Event('resize'));
  }

  // ── bottom panel ────────────────────────────────────────────────────

  addPanel(view: PanelView): void {
    this.panels.set(view.id, view);
    this.drawPanelTabs();
    if (!this.activePanel) this.showPanel(view.id);
  }

  showPanel(id: string): void {
    this.activePanel = id;
    this.root.classList.remove('no-panel');
    this.drawPanelTabs();
    const v = this.panels.get(id)!;
    clear(this.panelBody);
    this.panelBody.append(v.el);
    v.onShow?.();
  }

  togglePanel(): void {
    this.root.classList.toggle('no-panel');
    window.dispatchEvent(new Event('resize'));
  }

  drawPanelTabs(): void {
    clear(this.panelTabs);
    for (const v of this.panels.values()) {
      const t = el('button', { class: `ptab${v.id === this.activePanel ? ' active' : ''}` }, [v.title.toUpperCase()]);
      const badge = v.badge?.();
      if (badge) t.append(el('span', { class: 'badge' }, [badge]));
      t.addEventListener('click', () => this.showPanel(v.id));
      this.panelTabs.append(t);
    }
    this.panelTabs.append(el('span', { class: 'grow' }));
    this.panelTabs.append(button('', () => this.togglePanel(), { cls: 'icon-btn', icon: 'close', title: 'Hide panel (Ctrl+J)' }));
  }

  refreshTab(tab: Tab): void {
    this.center.refresh(tab);
    this.daw.refresh(tab);
  }

  toggleDaw(show?: boolean): void {
    const hidden = this.root.classList.contains('no-daw');
    this.root.classList.toggle('no-daw', !(show ?? hidden));
    window.dispatchEvent(new Event('resize'));
  }
}
