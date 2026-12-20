/**
 * Tags: the session's parts as the knowledge graph sees them.
 *
 * At the top, a search that resolves words the way the chat does (without
 * recording them, and from the words alone: the pointer is the chat's). Below, the song's sections, then the concepts the graph
 * induced: each concept is the set of parts that carry one distinction, and
 * opening it lists them. Clicking a part points at it in the arrangement.
 */

import { el, clear } from '../dom';
import type { TagEntity } from '../api';
import type { Store } from '../store';
import { button, icon, type SideView } from '../workbench';

export function tagsView(store: Store, reveal: () => void): SideView {
  const root = el('div', { class: 'tags-view' });
  const search = el('input', { class: 'input', placeholder: 'find: "the bass in the second drop"' }) as HTMLInputElement;
  const result = el('div', { class: 'tags-result' });
  const summary = el('div', { class: 'hint pad-s' });
  const list = el('div', { class: 'tags-list' });
  root.append(el('div', { class: 'pad-s' }, [search]), result, summary, list);
  const open = new Set<string>();

  const point = (e: TagEntity) => {
    const bs = store.barSeconds;
    store.setPointer({
      entities: [e.id],
      start: e.start_bar * bs,
      end: e.end_bar * bs,
      tracks: e.track ? [e.track] : [],
      label: e.label,
    });
    reveal();
  };

  const row = (e: TagEntity, indent = false) => {
    const r = el('div', { class: `tree-row${indent ? ' pad-l' : ''}`, title: e.words.join(' '), ...(/^(track|bus|section):/.test(e.id) ? { 'data-ent': e.id } : {}) }, [
      el('span', { class: `kind-dot k-${e.kind}` }),
      el('span', { class: 'ellipsis' }, [e.label]),
      el('span', { class: 'grow' }),
      el('span', { class: 'muted small' }, [store.tagsOf(e.id).slice(0, 3).join(' · ')]),
    ]);
    r.addEventListener('click', () => point(e));
    return r;
  };

  const draw = () => {
    clear(list);
    const g = store.tags;
    if (!g) {
      summary.textContent = store.session?.sections?.length ? 'Building the tags…' : 'The project has not been arranged yet: Arrange as the record, in the DAW.';
      return;
    }
    summary.textContent = `${g.stats.entities} parts · ${g.values.length} witnessed values · ${g.concepts.length} concepts · ${Math.round(g.stats.value * 100)}% of pairs told apart · record ${g.stats.record}${g.note ? ` · ${g.note}` : ''}`;
    const by = new Map(g.entities.map((e) => [e.id, e]));
    list.append(el('div', { class: 'list-group' }, ['Sections']));
    for (const e of g.entities.filter((x) => x.kind === 'section')) list.append(row(e, true));
    list.append(el('div', { class: 'list-group' }, ['Concepts']));
    const concepts = [...g.concepts].filter((c) => c.extension.length > 1).sort((a, b) => b.extension.length - a.extension.length);
    for (const c of concepts) {
      const name = c.names.join(' / ') || c.id;
      const head = el('div', { class: 'tree-row' }, [
        icon(open.has(c.id) ? 'chevronDown' : 'chevronRight', 14),
        el('span', { class: 'ellipsis' }, [name]),
        el('span', { class: 'grow' }),
        el('span', { class: 'muted' }, [String(c.extension.length)]),
      ]);
      head.addEventListener('click', () => {
        if (open.has(c.id)) open.delete(c.id);
        else open.add(c.id);
        draw();
      });
      list.append(head);
      if (open.has(c.id)) {
        for (const id of c.extension.slice(0, 80)) {
          const e = by.get(id);
          if (e) list.append(row(e, true));
        }
      }
    }
  };

  let timer: number | undefined;
  const find = async () => {
    clear(result);
    const q = search.value.trim();
    if (!q) return;
    try {
      const r = await store.api.resolve(q, null, [], false);
      const d = r.determination;
      const by = new Map((store.tags?.entities ?? []).map((e) => [e.id, e]));
      if (d.state === 'convergent') {
        result.append(el('div', { class: 'small pad-s' }, [`found (${d.probes.filter((p) => p.reached.length).map((p) => p.name).join(' + ')} agree)`]));
        for (const id of d.class.slice(0, 20)) {
          const e = by.get(id);
          if (e) result.append(row(e, true));
        }
      } else if (d.state === 'contested') {
        result.append(el('div', { class: 'small pad-s warn' }, ['the probes disagree; these are the classes they reached:']));
        d.classes.forEach((c, i) => {
          result.append(el('div', { class: 'small pad-s muted' }, [d.probes.filter((p) => p.reached.length)[i]?.name ?? `class ${i + 1}`]));
          for (const id of c.slice(0, 6)) {
            const e = by.get(id);
            if (e) result.append(row(e, true));
          }
        });
      } else {
        result.append(el('div', { class: 'small pad-s muted' }, ['nothing matches']));
      }
    } catch (e) {
      result.append(el('div', { class: 'small pad-s bad' }, [(e as Error).message]));
    }
  };
  search.addEventListener('input', () => {
    clearTimeout(timer);
    timer = window.setTimeout(() => void find(), 300);
  });

  store.on('tags', draw);
  store.on('session', draw);
  draw();
  return {
    id: 'tags',
    title: 'Tags',
    icon: 'tag',
    el: root,
    actions: [
      button('', () => void store.api.buildTags().then(() => store.loadTags()), { cls: 'icon-btn', icon: 'refresh', title: 'Rebuild the knowledge graph' }),
    ],
  };
}
