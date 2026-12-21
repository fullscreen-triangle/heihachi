/**
 * A menu that opens where the mouse is: what can be done with the thing
 * under it. One at a time; a click elsewhere, Esc, a scroll or a resize
 * closes it. Up and Down move through it, Enter runs the item.
 */

import { el } from './dom';

export interface MenuItem {
  label: string;
  /** The keys that do the same, shown at the right. */
  keys?: string;
  run: () => void;
  disabled?: boolean;
  danger?: boolean;
}

/** An item, a line between groups, or a heading naming what the menu is about. */
export type MenuEntry = MenuItem | 'sep' | { title: string } | null | false | undefined;

let open: { node: HTMLElement; off: () => void } | null = null;

export function closeMenu(): void {
  if (!open) return;
  open.off();
  open.node.remove();
  open = null;
}

export function menuOpen(): boolean {
  return open !== null;
}

/** `after` runs when an item was chosen or Esc closed the menu: the place
 * to give the keyboard back to the view the menu belongs to. */
export function showMenu(x: number, y: number, entries: MenuEntry[], after?: () => void): void {
  closeMenu();
  const node = el('div', { class: 'ctx-menu', role: 'menu' });
  let last: 'sep' | 'item' | 'none' = 'none';
  for (const e of entries) {
    if (!e) continue;
    if (e === 'sep') {
      if (last === 'item') node.append(el('div', { class: 'ctx-sep' }));
      last = 'sep';
      continue;
    }
    if ('title' in e) {
      node.append(el('div', { class: 'ctx-title' }, [e.title]));
      continue;
    }
    const b = el('button', { class: `ctx-item${e.danger ? ' danger' : ''}`, role: 'menuitem' }, [
      el('span', { class: 'ctx-label' }, [e.label]),
      e.keys ? el('span', { class: 'ctx-keys' }, [e.keys]) : null,
    ]) as HTMLButtonElement;
    b.disabled = !!e.disabled;
    b.addEventListener('click', () => {
      closeMenu();
      after?.();
      e.run();
    });
    node.append(b);
    last = 'item';
  }
  if (node.lastElementChild?.classList.contains('ctx-sep')) node.lastElementChild.remove();
  if (!node.querySelector('.ctx-item')) return;
  document.body.append(node);
  // inside the window, whichever corner the mouse is near
  const r = node.getBoundingClientRect();
  node.style.left = `${Math.max(4, Math.min(x, window.innerWidth - r.width - 4))}px`;
  node.style.top = `${Math.max(4, Math.min(y, window.innerHeight - r.height - 4))}px`;

  const items = () => [...node.querySelectorAll<HTMLButtonElement>('.ctx-item:not(:disabled)')];
  const outside = (ev: Event) => {
    if (!node.contains(ev.target as Node)) closeMenu();
  };
  const key = (ev: KeyboardEvent) => {
    if (ev.key === 'Escape') {
      ev.preventDefault();
      ev.stopPropagation();
      closeMenu();
      return after?.();
    }
    if (ev.key === 'ArrowDown' || ev.key === 'ArrowUp') {
      ev.preventDefault();
      ev.stopPropagation();
      const all = items();
      const at = all.indexOf(document.activeElement as HTMLButtonElement);
      const next = ev.key === 'ArrowDown' ? (at + 1) % all.length : (at - 1 + all.length) % all.length;
      all[next]?.focus();
    }
  };
  const shut = () => closeMenu();
  // after this event has finished, so the click that opened it does not close it
  const timer = window.setTimeout(() => {
    window.addEventListener('mousedown', outside, true);
    window.addEventListener('wheel', shut, true);
    window.addEventListener('resize', shut);
    window.addEventListener('blur', shut);
  }, 0);
  window.addEventListener('keydown', key, true);
  open = {
    node,
    off: () => {
      clearTimeout(timer);
      window.removeEventListener('mousedown', outside, true);
      window.removeEventListener('wheel', shut, true);
      window.removeEventListener('resize', shut);
      window.removeEventListener('blur', shut);
      window.removeEventListener('keydown', key, true);
    },
  };
}
