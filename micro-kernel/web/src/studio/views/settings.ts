/**
 * Settings and the first-run welcome.
 *
 * Keys: each assistant's API key is typed here once, sent to the kernel, and
 * written to keys.env in the studio folder. The page never gets a key back;
 * it is told only whether one is set and where it is kept.
 */

import { el, clear } from '../dom';
import type { Store } from '../store';
import { button, icon } from '../workbench';
import { importDialog } from './explorer';

const SIGNUP: Record<string, string> = {
  openai: 'https://platform.openai.com/api-keys',
  deepseek: 'https://platform.deepseek.com/api_keys',
};

function modal(title: string): { box: HTMLElement; close: () => void } {
  const shade = el('div', { class: 'modal-shade' });
  const box = el('div', { class: 'modal' });
  const close = () => {
    shade.remove();
    window.removeEventListener('keydown', esc);
  };
  const esc = (e: KeyboardEvent) => {
    if (e.key === 'Escape') close();
  };
  window.addEventListener('keydown', esc);
  shade.addEventListener('mousedown', (e) => {
    if (e.target === shade) close();
  });
  box.append(el('h2', {}, [title]));
  shade.append(box);
  document.body.append(shade);
  return { box, close };
}

/** The keys dialog. `changed` runs after a key is set or removed. */
export function settingsDialog(store: Store, changed: () => void): void {
  const { box, close } = modal('Settings');
  const rows = el('div', { class: 'keys' });
  const draw = () => {
    clear(rows);
    for (const p of store.info?.providers ?? []) {
      const input = el('input', {
        class: 'input',
        type: 'password',
        autocomplete: 'off',
        spellcheck: 'false',
        placeholder: p.available ? 'a key is set; paste a new one to replace it' : `paste your ${p.label} API key`,
      }) as HTMLInputElement;
      const note = el('div', { class: 'hint' }, [p.available ? `✓ key set (kept in ${p.key_source ?? 'keys.env'})` : 'no key']);
      const save = button('Save', async () => {
        if (!input.value.trim()) return;
        save.disabled = true;
        note.textContent = 'checking the key…';
        try {
          const r = await store.api.setKey(p.id, input.value);
          input.value = '';
          if (store.info) store.info.providers = r.providers;
          note.textContent = r.check?.ok
            ? `✓ works: ${r.check.models} chat model${r.check.models === 1 ? '' : 's'} available`
            : `saved, but ${p.label} refused it: ${r.check?.error ?? 'unknown error'}`;
          note.className = `hint ${r.check?.ok ? 'ok' : 'warn'}`;
          store.emit('info');
          changed();
        } catch (e) {
          note.textContent = (e as Error).message;
          note.className = 'hint warn';
        } finally {
          save.disabled = false;
        }
      }, { cls: 'btn primary' });
      const remove = button('Remove', async () => {
        if (!confirm(`Remove the ${p.label} key from this computer?`)) return;
        const r = await store.api.setKey(p.id, '');
        if (store.info) store.info.providers = r.providers;
        store.emit('info');
        changed();
        draw();
      }, { cls: 'btn' });
      remove.disabled = !p.available;
      input.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') save.click();
      });
      const link = el('a', { href: SIGNUP[p.id] ?? '#', target: '_blank', rel: 'noopener' }, ['get a key']);
      rows.append(
        el('div', { class: 'key-row' }, [
          el('div', { class: 'key-head' }, [icon('key', 14), el('b', {}, [p.label]), link]),
          el('div', { class: 'row' }, [input, save, remove]),
          note,
        ]),
      );
    }
  };
  draw();
  box.append(
    el('p', { class: 'hint' }, [
      'The assistant needs a key from OpenAI or DeepSeek (either is enough). Keys stay on this computer: the studio keeps them in keys.env in its folder and sends them only to that provider.',
    ]),
    rows,
    el('p', { class: 'hint' }, [`Studio folder: ${store.info?.home ?? ''}`]),
    el('div', { class: 'row end' }, [button('Close', close, { cls: 'btn' })]),
  );
}

/** First run: nothing imported and no keys. Two steps, both optional. */
export function welcomeDialog(store: Store, openSettings: () => void): void {
  const { box, close } = modal('Welcome to Heihachi Studio');
  const hasKey = (store.info?.providers ?? []).some((p) => p.available);
  box.append(
    el('p', {}, ['Two things get you started:']),
    el('ol', { class: 'welcome-steps' }, [
      el('li', {}, [
        el('b', {}, ['Bring your stems. ']),
        'Point the studio at a folder of WAV stems; every file becomes a track, and the song is arranged from them.',
        el('div', { class: 'row' }, [button('Import a folder of stems…', () => {
          close();
          importDialog(store);
        }, { cls: 'btn primary', icon: 'import' })]),
      ]),
      el('li', {}, [
        el('b', {}, ['Add an assistant key. ']),
        hasKey ? 'A key is already set.' : 'The chat writes plans and programs for you; it needs an OpenAI or DeepSeek key.',
        el('div', { class: 'row' }, [button(hasKey ? 'Settings…' : 'Add a key…', () => {
          close();
          openSettings();
        }, { cls: 'btn', icon: 'key' })]),
      ]),
    ]),
    el('p', { class: 'hint' }, ['To keep the studio at hand: on Windows open the Start menu, right-click Heihachi Studio → Pin to taskbar; on a Mac drag Heihachi Studio from Applications onto the Dock. Quit it with the power button at the top right.']),
    el('div', { class: 'row end' }, [button('Later', close, { cls: 'btn' })]),
  );
}

/** The page after Quit: the kernel is gone, so nothing here works. */
export function quitPage(): void {
  const app = document.getElementById('app')!;
  clear(app);
  app.append(
    el('div', { class: 'fatal' }, [
      el('h1', {}, ['Heihachi Studio has stopped']),
      el('p', { class: 'muted' }, ['Start it again from its icon. You can close this tab.']),
    ]),
  );
}
