// The part of spectacular's API the studio uses. The package is bundled from
// its checkout's TypeScript source (see vite.config.ts) and is typechecked
// there, under its own compiler; this declaration keeps the two builds apart.
declare module '@spectacular/viz' {
  export type ExternalColumn = Float64Array | number[] | string[] | { codes: Int32Array | number[]; labels: string[] };
  export interface Selection {
    selected: number;
    rows: number;
    filters: Record<string, unknown>;
  }
  export interface Handle {
    onUpdate(listener: (state: { selectedCount: number; rows: number }) => void): void;
    selection(): Selection;
    selectedRows(): Uint32Array;
    toSVG(): string;
    destroy(): void;
  }
  export interface Problem {
    path: string;
    message: string;
  }
  export class SpecError extends Error {
    problems: Problem[];
  }
  export function validate(spec: unknown): Problem[];
  export function mount(
    element: HTMLElement,
    spec: unknown,
    options?: { columns?: Record<string, ExternalColumn> },
  ): Promise<Handle>;
}
