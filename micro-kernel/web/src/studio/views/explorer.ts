/** The explorer: the open project's files, a project switcher, and import. */

import { el, clear } from '../dom';
import type { TreeNode } from '../api';
import type { Store } from '../store';
import { button, icon, type SideView } from '../workbench';

export interface ExplorerHooks {
  openFile(path: string): void;
  openBounce(rev: string, file: string): void;
}

export function explorer(store: Store, hooks: ExplorerHooks): SideView {
  const root = el('div', { class: 'explorer' });
  const projectRow = el('div', { class: 'project-row' });
  const treeEl = el('div', { class: 'tree' });
  root.append(projectRow, treeEl);
  const open = new Set<string>(['sangoma', 'mishima']);

  const drawProject = () => {
    clear(projectRow);
    const info = store.info;
    const select = el('select', { class: 'project-select', title: 'Switch project' }) as HTMLSelectElement;
    for (const p of info?.projects ?? []) {
      const o = el('option', { value: p }, [p]) as HTMLOptionElement;
      o.selected = p === info?.project;
      select.append(o);
    }
    select.addEventListener('change', async () => {
      await store.api.openProject(select.value);
      store.say(`opened project ${select.value}`);
      await store.loadAll();
    });
    projectRow.append(select, button('', () => importDialog(store), { cls: 'icon-btn', icon: 'import', title: 'Import a folder of stems as a new project' }));
  };

  const node = (n: TreeNode, depth: number): HTMLElement => {
    const row = el('div', { class: 'tree-row', style: `padding-left:${8 + depth * 12}px`, title: n.path, 'data-ent': `${n.dir ? 'dir' : 'file'}:${n.path}` });
    if (n.dir) {
      const expanded = open.has(n.path);
      row.append(icon(expanded ? 'chevronDown' : 'chevronRight', 14), icon('folder', 14), el('span', {}, [n.name]));
      row.addEventListener('click', () => {
        if (expanded) open.delete(n.path);
        else open.add(n.path);
        draw();
      });
      const wrap = el('div', {}, [row]);
      if (expanded) for (const c of n.children ?? []) wrap.append(node(c, depth + 1));
      return wrap;
    }
    const ext = n.name.split('.').pop() ?? '';
    row.append(el('span', { class: 'twist' }), el('span', { class: `file-ico ext-${ext}` }, [ext.slice(0, 3)]), el('span', {}, [n.name]));
    row.addEventListener('click', () => {
      const m = n.path.match(/^bounces\/([^/]+)\/(.+\.wav)$/);
      if (m) hooks.openBounce(m[1], m[2]);
      else if (/\.(sgn|mma|plan|edit|sketch|profile|json|md|txt|toml)$/.test(n.name)) hooks.openFile(n.path);
    });
    return row;
  };

  const draw = () => {
    clear(treeEl);
    if (!store.info?.project) {
      treeEl.append(el('div', { class: 'hint' }, ['No project. Import a folder of stems to start.']));
      return;
    }
    for (const n of store.tree) treeEl.append(node(n, 0));
  };

  store.on('info', drawProject);
  store.on('tree', draw);
  // the store may have loaded before this view subscribed
  drawProject();
  draw();

  /** A new plan: from what the user points at in the arrangement, if anything. */
  const newPlan = () => {
    const name = prompt('New plan (in plans/):', 'loop.plan');
    if (!name) return;
    const path = `plans/${name.endsWith('.plan') ? name : `${name}.plan`}`;
    const p = store.pointer;
    const clock = (t: number) => `${Math.floor(t / 60)}:${(t % 60).toFixed(1).padStart(4, '0')}`;
    const range = p && p.start !== undefined ? `range ${clock(p.start)} to ${clock(p.end ?? p.start + 4)}` : 'range 0:15 to 0:20';
    const targets = (p?.tracks ?? []).slice(0, 6);
    const lines = targets.length ? targets.map((t) => `  ${t}: reverb mix 0.3`).join('\n') : '  "the hats": delay beats 0.75 mix 0.3';
    const body = `-- ${p ? `from what you pointed at: ${p.label}` : 'a plan: a loop, heard pass after pass'}\nplan ${name.replace(/\.plan$/, '')}\n${range}\n\npass as it is\n  play 2\n\npass with changes\n${lines}\n  play 4\n`;
    void store.api.writeFile(path, body).then(async () => {
      open.add('plans');
      await store.loadTree();
      hooks.openFile(path);
    });
  };

  /** A new edit script: written here, run from the editor (Ctrl+Enter). */
  const newEdit = () => {
    const title = prompt('New edit script: what will it do?', 'bass louder in the drop');
    if (!title) return;
    const slug = title.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 40) || 'edit';
    const path = `edits/draft-${slug}.edit`;
    const p = store.pointer;
    const hint = p?.tracks?.length ? `-- you pointed at: ${p.label}\n-- track ${p.tracks[0]}: gain +1\n` : '-- track <id>: gain = -2\n-- clip <track> at bar 33: move to bar 49\n-- sample stab = reference bar 33 to bar 33.5\n';
    const body = `edit ${title}\n-- the session changes only through scripts like this one: Run edit (Ctrl+Enter) runs it whole or not at all\n${hint}`;
    void store.api.writeFile(path, body).then(async () => {
      open.add('edits');
      await store.loadTree();
      hooks.openFile(path);
    });
  };

  const newFile = (dir: 'sangoma' | 'mishima') => {
    const ext = dir === 'sangoma' ? 'sgn' : 'mma';
    const name = prompt(`New ${dir} file (in ${dir}/):`, `untitled.${ext}`);
    if (!name) return;
    const path = `${dir}/${name.endsWith(`.${ext}`) ? name : `${name}.${ext}`}`;
    const body =
      dir === 'sangoma'
        ? '-- A construct named master, a bus id or a track id is bound to that bounce.\nfloor 0.01\n\nconstruct master {\n  stage mix\n\n  target {\n    integrated >= -16.0#0.01\n    true_peak  <= -1.0#0.7\n  }\n}\n'
        : 'floor 0.01\n\nseek subject\n  not    { excluded }\n  toward { region(target) }\n  via    { rung spectral at 0.45\n        >> rung model at 0.55 }\n  until  closure\n  otherwise decline\n  yield  found\n';
    void store.api.writeFile(path, body).then(async () => {
      open.add(dir);
      await store.loadTree();
      hooks.openFile(path);
    });
  };

  return {
    id: 'explorer',
    title: 'Explorer',
    icon: 'files',
    el: root,
    actions: [
      button('', () => newFile('sangoma'), { cls: 'icon-btn', icon: 'plus', title: 'New .sgn (targets)' }),
      button('', () => newFile('mishima'), { cls: 'icon-btn', icon: 'sgn', title: 'New .mma (search)' }),
      button('', () => newPlan(), { cls: 'icon-btn', icon: 'play', title: 'New plan: a loop with changes, pass after pass (from what you point at in the arrangement)' }),
      button('', () => newEdit(), { cls: 'icon-btn', icon: 'cut', title: 'New edit script: a change to the session, written down and run (every change is one)' }),
      button('', () => void store.loadTree(), { cls: 'icon-btn', icon: 'refresh', title: 'Refresh' }),
    ],
  };
}

/** A modal: browse to a folder of stems, name the project, import it. */
export function importDialog(store: Store): void {
  const shade = el('div', { class: 'modal-shade' });
  const box = el('div', { class: 'modal' });
  const pathIn = el('input', { class: 'input', placeholder: 'folder of WAV stems' }) as HTMLInputElement;
  const nameIn = el('input', { class: 'input', placeholder: 'project name' }) as HTMLInputElement;
  const tempoIn = el('input', { class: 'input narrow', type: 'number', value: '120', step: '0.01' }) as HTMLInputElement;
  const exclIn = el('input', { class: 'input', placeholder: 'skip files whose names contain… (comma separated)' }) as HTMLInputElement;
  const list = el('div', { class: 'browse-list' });
  const note = el('div', { class: 'hint' });
  const close = () => shade.remove();

  const browse = async (path: string) => {
    try {
      const r = await store.api.browse(path);
      pathIn.value = r.path;
      if (!nameIn.value || nameIn.dataset.auto) {
        nameIn.value = r.path.split(/[\\/]/).filter(Boolean).pop() ?? '';
        nameIn.dataset.auto = '1';
      }
      note.textContent = `${r.wavs} WAV file${r.wavs === 1 ? '' : 's'} here`;
      clear(list);
      if (r.parent) {
        const up = el('div', { class: 'browse-row' }, ['..']);
        up.addEventListener('click', () => void browse(r.parent!));
        list.append(up);
      }
      for (const d of r.dirs) {
        const row = el('div', { class: 'browse-row' });
        row.append(icon('folder', 14), el('span', {}, [d]));
        row.addEventListener('click', () => void browse(`${r.path.replace(/[\\/]$/, '')}/${d}`));
        list.append(row);
      }
    } catch (e) {
      note.textContent = (e as Error).message;
    }
  };
  nameIn.addEventListener('input', () => delete nameIn.dataset.auto);
  pathIn.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') void browse(pathIn.value);
  });

  const go = button('Import', async () => {
    go.disabled = true;
    note.textContent = 'reading stems…';
    try {
      const excl = exclIn.value.split(',').map((s) => s.trim()).filter(Boolean);
      const r = await store.api.importProject(pathIn.value, nameIn.value || 'project', Number(tempoIn.value) || 120, excl);
      store.say(
        `imported ${r.report.imported} stems as ${r.name}; ${r.report.positioned_by_bext} placed by their BWF time reference` +
          (r.report.skipped.length ? `; skipped ${r.report.skipped.length}` : ''),
      );
      for (const [f, why] of r.report.skipped) store.say(`skipped ${f}: ${why}`, 'warn');
      close();
      await store.loadAll();
    } catch (e) {
      note.textContent = (e as Error).message;
      go.disabled = false;
    }
  }, { cls: 'btn primary' });

  box.append(
    el('h2', {}, ['Import stems as a project']),
    el('p', { class: 'hint' }, [
      'Every WAV becomes a track. Stems that carry a Broadcast Wave time reference are placed where their DAW exported them; others start at zero. Stems are referenced, never copied.',
    ]),
    el('label', {}, ['Folder']),
    pathIn,
    list,
    note,
    el('div', { class: 'row' }, [
      el('div', { class: 'grow' }, [el('label', {}, ['Name']), nameIn]),
      el('div', {}, [el('label', {}, ['Tempo (BPM)']), tempoIn]),
    ]),
    el('label', {}, ['Skip']),
    exclIn,
    el('div', { class: 'row end' }, [button('Cancel', close), go]),
  );
  shade.append(box);
  shade.addEventListener('click', (e) => {
    if (e.target === shade) close();
  });
  document.body.append(shade);
  void browse('');
}
