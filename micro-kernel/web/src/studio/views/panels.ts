/** The bottom panel's views and the render and graph side views. */

import { el, clear, fmt } from '../dom';
import type { GraphNode, Margin, RenderReport } from '../api';
import type { Player } from '../player';
import type { Store } from '../store';
import { button, icon, type PanelView, type SideView } from '../workbench';

/** Compiler diagnostics of every open file. */
export function problemsPanel(store: Store, reveal: (path: string, line: number) => void): PanelView {
  const root = el('div', { class: 'list' });
  const draw = () => {
    clear(root);
    let n = 0;
    for (const [path, ds] of store.diagnostics) {
      if (!ds.length) continue;
      root.append(el('div', { class: 'list-group' }, [path]));
      for (const d of ds) {
        n++;
        const row = el('div', { class: `list-row ${d.severity}` }, [
          el('span', { class: `sev ${d.severity}` }, [d.severity === 'error' ? '✕' : '!']),
          el('span', {}, [d.message]),
          el('span', { class: 'muted' }, [`${d.rule}  ·  line ${d.line}`]),
        ]);
        row.title = `remedy: ${d.remedy}`;
        row.addEventListener('click', () => reveal(path, d.line));
        root.append(row, el('div', { class: 'list-sub muted' }, [`remedy: ${d.remedy}`]));
      }
    }
    if (!n) root.append(el('div', { class: 'hint pad' }, ['No problems in the open files. Programs are checked by the kernel as you type.']));
  };
  store.on('diagnostics', draw);
  draw();
  return {
    id: 'problems',
    title: 'Problems',
    el: root,
    badge: () => {
      let n = 0;
      store.diagnostics.forEach((d) => (n += d.length));
      return n ? String(n) : '';
    },
  };
}

const STATE_HELP: Record<Margin['state'], string> = {
  inside: 'inside the bound by more than the floor',
  outside: 'outside the bound by more than the floor',
  unresolved: 'within the floor of the bound: the instrument cannot tell which side',
  unmeasured: 'no instrument measures this target name',
  unbound: 'the construct names no bounce (name it master, a bus id or a track id)',
};

/** Distances from the declared targets, for the latest render. */
export function marginsPanel(store: Store, reveal: (path: string, line: number) => void): PanelView {
  const root = el('div', { class: 'list' });
  const draw = () => {
    clear(root);
    if (!store.marginsRevision) {
      root.append(el('div', { class: 'hint pad' }, ['No render yet. Targets in sangoma/*.sgn are measured against each render.']));
      return;
    }
    root.append(
      el('div', { class: 'hint pad-s' }, [
        `Render ${store.marginsRevision} against the targets as written now. Margin is a signed distance (positive = inside), ± the floor it was resolved to. There is no pass or fail.`,
      ]),
    );
    const table = el('table', { class: 'grid' });
    table.append(
      el('tr', {}, ['file', 'construct', 'bound to', 'target', 'value', 'margin', 'floor', 'state'].map((h) => el('th', {}, [h]))),
    );
    const order: Margin['state'][] = ['outside', 'unresolved', 'inside', 'unmeasured', 'unbound'];
    const rows = [...store.margins].sort((a, b) => order.indexOf(a.state) - order.indexOf(b.state));
    for (const m of rows) {
      const tr = el('tr', { class: `m-${m.state}`, title: STATE_HELP[m.state] }, [
        el('td', {}, [m.file]),
        el('td', {}, [m.construct]),
        el('td', { class: 'muted' }, [m.bound_to || '—']),
        el('td', {}, [`${m.target} ${m.relation} ${m.bound}`]),
        el('td', { class: 'num' }, [m.value === null ? '—' : fmt(m.value)]),
        el('td', { class: 'num' }, [m.margin === null ? '—' : `${m.margin >= 0 ? '+' : ''}${fmt(m.margin)}`]),
        el('td', { class: 'num muted' }, [`± ${fmt(m.floor)}`]),
        el('td', {}, [el('span', { class: `st ${m.state}` }, [m.state])]),
      ]);
      tr.addEventListener('click', () => reveal(`sangoma/${m.file}`, m.line));
      table.append(tr);
    }
    root.append(table);
  };
  store.on('margins', draw);
  draw();
  return {
    id: 'margins',
    title: 'Margins',
    el: root,
    badge: () => {
      const o = store.margins.filter((m) => m.state === 'outside').length;
      return o ? `${o} out` : '';
    },
  };
}

export function outputPanel(store: Store): PanelView {
  const root = el('div', { class: 'list mono' });
  const draw = () => {
    clear(root);
    for (const l of store.log) {
      root.append(el('div', { class: `log ${l.level}` }, [el('span', { class: 'muted' }, [l.at.toLocaleTimeString()]), ' ', l.text]));
    }
    root.scrollTop = root.scrollHeight;
  };
  store.on('log', draw);
  draw();
  return { id: 'output', title: 'Output', el: root };
}

function mv(r: RenderReport, ch: string): number | undefined {
  return r.bounces.find((b) => b.kind === 'master')?.measurements.find((m) => m.channel === ch)?.value;
}

/** Every render of the project, newest first, each playable. */
export function rendersView(store: Store, player: Player, openCharts: (rev: string) => void): SideView {
  const root = el('div', { class: 'renders' });
  const draw = () => {
    clear(root);
    if (!store.renders.length) {
      root.append(el('div', { class: 'hint pad' }, ['No renders yet. Press Render (F5).']));
      return;
    }
    for (const r of store.renders) {
      const outside = r.margins.filter((m) => m.state === 'outside').length;
      const unresolved = r.margins.filter((m) => m.state === 'unresolved').length;
      const hasAudio = r.bounces.some((b) => b.kind === 'master' && b.file);
      const card = el('div', { class: `render-card${player.revision === r.revision ? ' current' : ''}` });
      const i = mv(r, 'loudness.integrated');
      const tp = mv(r, 'loudness.true_peak');
      const lra = mv(r, 'loudness.range');
      card.append(
        el('div', { class: 'rc-head' }, [
          el('strong', {}, [r.revision]),
          el('span', { class: 'muted' }, [new Date(r.created_unix * 1000).toLocaleString()]),
        ]),
        el('div', { class: 'rc-vals' }, [
          el('span', {}, [i === undefined ? '' : `${i.toFixed(1)} LUFS`]),
          el('span', {}, [tp === undefined ? '' : `${tp.toFixed(1)} dBTP`]),
          el('span', {}, [lra === undefined ? '' : `${lra.toFixed(1)} LU`]),
        ]),
        el('div', { class: 'rc-foot' }, [
          r.margins.length
            ? el('span', {}, [
                outside ? el('span', { class: 'st outside' }, [`${outside} out`]) : null,
                unresolved ? el('span', { class: 'st unresolved' }, [`${unresolved} ?`]) : null,
                !outside && !unresolved ? el('span', { class: 'st inside' }, ['all inside']) : null,
              ])
            : el('span', { class: 'muted' }, ['no targets bound']),
          el('span', { class: 'grow' }),
          el('span', { class: 'muted' }, [`${(r.elapsed_ms / 1000).toFixed(1)} s`]),
        ]),
      );
      const actions = el('div', { class: 'rc-actions' });
      if (hasAudio)
        actions.append(
          button('Play', () => {
            player.load(r.revision);
            void player.play();
            draw();
          }, { cls: 'btn tiny', icon: 'play' }),
        );
      else actions.append(el('span', { class: 'muted' }, ['audio pruned; record kept']));
      actions.append(button('Charts', () => openCharts(r.revision), { cls: 'btn tiny', icon: 'charts' }));
      card.append(actions);
      for (const n of r.notes) card.append(el('div', { class: 'warn small' }, [n]));
      root.append(card);
    }
  };
  store.on('renders', draw);
  store.on('playhead', () => {
    const cur = root.querySelector('.render-card.current');
    if (!cur && player.revision) draw();
  });
  draw();
  return { id: 'renders', title: 'Renders', icon: 'history', el: root };
}

/** The kernel's runtime graph: nodes, their chunks, and the values they accreted. */
export function graphView(store: Store): SideView {
  const root = el('div', { class: 'graph-view' });
  const filter = el('input', { class: 'input', placeholder: 'filter nodes' }) as HTMLInputElement;
  const list = el('div', { class: 'graph-list' });
  const summary = el('div', { class: 'hint pad-s' });
  root.append(filter, summary, list);
  let nodes: GraphNode[] = [];
  const open = new Set<string>();

  const draw = () => {
    clear(list);
    const q = filter.value.toLowerCase();
    for (const n of nodes.filter((n) => n.tau.toLowerCase().includes(q))) {
      const head = el('div', { class: 'tree-row' });
      head.append(icon(open.has(n.tau) ? 'chevronDown' : 'chevronRight', 14), el('span', {}, [n.tau]), el('span', { class: 'grow' }), el('span', { class: 'muted' }, [String(n.values.length)]));
      head.addEventListener('click', () => {
        if (open.has(n.tau)) open.delete(n.tau);
        else open.add(n.tau);
        draw();
      });
      list.append(head);
      if (open.has(n.tau)) {
        list.append(el('div', { class: 'muted small pad-l' }, [`chunks: ${n.chunks.join(', ')}`]));
        const latest = new Map<string, (typeof n.values)[number]>();
        for (const v of n.values) latest.set(v.channel, v);
        for (const v of [...latest.values()].slice(-60)) {
          list.append(
            el('div', { class: `gv ${v.kind}` }, [
              el('span', { class: 'gv-ch' }, [v.channel]),
              el('span', { class: 'gv-val' }, [`${fmt(v.magnitude)} ${v.unit}`]),
              el('span', { class: 'muted' }, [v.kind === 'reading' ? `± ${fmt(v.floor)}` : v.kind]),
            ]),
          );
        }
      }
    }
  };
  const load = async () => {
    try {
      const g = await store.api.graph();
      nodes = g.nodes.sort((a, b) => a.tau.localeCompare(b.tau));
      store.record = g.report.record;
      summary.textContent = `record ${g.report.record} · ${g.nodes.length} nodes · ${g.edges.length} edges · no verdicts are stored`;
      draw();
    } catch (e) {
      summary.textContent = (e as Error).message;
    }
  };
  filter.addEventListener('input', draw);
  let timer = 0;
  store.on('record', () => {
    if (root.isConnected) {
      clearTimeout(timer);
      timer = window.setTimeout(() => void load(), 400);
    }
  });
  return {
    id: 'graph',
    title: 'Runtime graph',
    icon: 'graph',
    el: root,
    onShow: () => void load(),
    actions: [button('', () => void load(), { cls: 'icon-btn', icon: 'refresh', title: 'Refresh' })],
  };
}
