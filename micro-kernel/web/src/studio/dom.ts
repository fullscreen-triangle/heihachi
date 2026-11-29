/**
 * A minimal element helper.
 *
 * The IDE has no framework and no runtime dependencies. This is the whole
 * rendering layer: build a node, set attributes, append children. It fits
 * because every view is small and redrawn wholesale rather than diffed.
 */

type Child = Node | string | null | undefined | false;

export function el(
  tag: string,
  attrs: Record<string, string> = {},
  children: Child[] = [],
): HTMLElement {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    // an empty attribute is left out, except `value`: an option whose value
    // is "" must not fall back to its text
    if (value !== '' || key === 'value') node.setAttribute(key, value);
  }
  for (const child of children) {
    if (child === null || child === undefined || child === false) continue;
    node.append(typeof child === 'string' ? document.createTextNode(child) : child);
  }
  return node;
}

export function clear(node: HTMLElement): void {
  while (node.firstChild) node.removeChild(node.firstChild);
}

/** Format a value for a table cell without inventing precision. */
export function fmt(value: unknown): string {
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) return String(value);
    const magnitude = Math.abs(value);
    if (magnitude !== 0 && (magnitude < 1e-4 || magnitude >= 1e6)) {
      return value.toExponential(3);
    }
    return String(Math.round(value * 1e5) / 1e5);
  }
  if (Array.isArray(value)) return value.join(', ');
  if (value === null || value === undefined) return '';
  if (typeof value === 'object') return JSON.stringify(value);
  return String(value);
}

export function on<K extends keyof HTMLElementEventMap>(
  node: HTMLElement,
  event: K,
  handler: (ev: HTMLElementEventMap[K]) => void,
): void {
  node.addEventListener(event, handler);
}
