/**
 * The wire protocol between the IDE and the local daemon.
 *
 * Every type here mirrors a Rust type in `daemon/src`. The IDE never
 * computes anything the daemon could compute: it renders what the graph
 * says and sends source to be checked and run. That division is the reason
 * the browser can be anywhere while the compute stays on the machine.
 */

/** A datum on a node. `floor` is never zero -- see the runtime paper. */
export interface Value {
  channel: string;
  magnitude: unknown;
  floor: number;
  unit: string;
  kind: 'reading' | 'anomaly' | 'finding' | 'decline';
  record: number;
  origin: string;
  reads: string[];
}

export interface Node {
  tau: string;
  chunks: string[];
  values: Value[];
}

/**
 * The runtime's output. Note what is absent: no field carries a verdict,
 * because the graph stores no expectation against which one could be
 * computed. The IDE must not synthesise one either.
 */
export interface Report {
  record: number;
  nodes_executed: number;
  emissions: number;
  anomalies: number;
  induced_edges: number;
}

export type Delta =
  | { kind: 'node_raised'; tau: string }
  | { kind: 'chunk_attached'; tau: string; chunk: string }
  | { kind: 'value_emitted'; tau: string; value: Value }
  | { kind: 'edge_induced'; from: string; to: string };

/** A refusal or a warning. `remedy` is never empty. */
export interface Diagnostic {
  severity: 'error' | 'warning';
  rule: string;
  message: string;
  remedy: string;
  line: number;
  column: number;
}

export interface Declaration {
  kind: string;
  name: string;
  defaulted: string[];
}

export interface CheckResult {
  accepted: boolean;
  diagnostics: Diagnostic[];
  declarations: Declaration[];
}

/**
 * The result of running a program. There is no failure case: a run that
 * hit an anomaly still returns, carrying what it emitted before it and the
 * anomalies themselves.
 */
export interface RunResult {
  report: Report;
  emissions: Value[];
  /** Present when a seek terminated contested. */
  decline?: DeclineOutcome;
}

/**
 * Contested closure. Not an error: the search reached several
 * irreconcilable regions and none is licensed over the others. The
 * discriminating probe, where one exists, is the useful part.
 */
export interface DeclineOutcome {
  classes: string[];
  probes_invoked: string[];
  discriminating_probe?: string;
}

export interface GraphSnapshot {
  nodes: Node[];
  edges: [string, string][];
  report: Report;
  trajectory: string[];
}

export interface Measurement {
  channel: string;
  value: number;
  floor: number;
  unit: string;
}

export interface AudioSummary {
  sample_rate: number;
  channels: number;
  frames: number;
  duration_seconds: number;
  measurements: Measurement[];
  note?: string | null;
}

export interface ProjectChain {
  title?: string | null;
  tempo?: number | null;
  devices: string[];
  channels: string[];
  note?: string | null;
}

/** A render the daemon noticed, with whatever it could recover about it. */
export interface ExportEvent {
  path: string;
  stem: string;
  bytes: number;
  audio: AudioSummary;
  project?: ProjectChain | null;
  distinctions: string[];
  /** Set when a rung could not run. A rung that did not run drew nothing. */
  notes: string[];
}

export interface StudioStatus {
  fl_watching: string | null;
  fl_exports_seen: number;
  ollama_endpoint: string;
  ollama_model: string;
  ollama_models: string[];
  ollama_reachable: boolean;
}

export interface FileEntry {
  name: string;
  path: string;
  language: 'mishima' | 'sangoma' | 'other';
}

/** Messages the daemon pushes over the socket. */
export type ServerMessage =
  | { type: 'hello'; version: string; record: number }
  | { type: 'delta'; deltas: Delta[] }
  | { type: 'export'; event: ExportEvent }
  | { type: 'status'; status: StudioStatus }
  | { type: 'error'; message: string };
