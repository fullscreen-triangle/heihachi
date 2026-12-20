/**
 * Monaco, the editor VS Code is built on, taught the studio's languages:
 * sangoma (.sgn), mishima (.mma), plans (.plan) and sets (.mix).
 *
 * Highlighting and completion are defined here; checking is not. Every edit
 * is sent to the kernel's own checker (`/api/check`), and its diagnostics
 * come back as markers, so the squiggles are exactly the compiler's verdict
 * and never a second opinion.
 */

import * as monaco from 'monaco-editor';
import EditorWorker from 'monaco-editor/esm/vs/editor/editor.worker?worker';
import JsonWorker from 'monaco-editor/esm/vs/language/json/json.worker?worker';

(self as unknown as { MonacoEnvironment: monaco.Environment }).MonacoEnvironment = {
  getWorker(_id: string, label: string) {
    return label === 'json' ? new JsonWorker() : new EditorWorker();
  },
};

export { monaco };

const SANGOMA = [
  'floor', 'medium', 'species', 'source', 'motion', 'construct', 'stage', 'chain', 'assemble',
  'from', 'target', 'via', 'rung', 'at', 'observe', 'assert', 'emit', 'let', 'as', 'ceiling',
  'gain', 'latency', 'clap', 'into', 'pad', 'set', 'to', 'bar', 'exp',
];
const MISHIMA = [
  'floor', 'module', 'probe', 'commit', 'seek', 'not', 'toward', 'via', 'until', 'closure',
  'converge', 'otherwise', 'decline', 'yield', 'ladder', 'rung', 'at', 'observe', 'assert',
  'emit', 'let', 'as', 'when', 'region',
];
const MIX = [
  'set', 'tempo', 'deck', 'at', 'bar', 'bars', 'beat', 'beats', 'start', 'stop', 'sync', 'hold', 'for',
  'release', 'sangoma', 'pad', 'off', 'to', 'over', 'swap', 'with', 'inf', 'dB',
];
const TARGETS: [string, string][] = [
  ['integrated', 'loudness.integrated — LUFS, BS.1770 gated; floor ~0.0001'],
  ['true_peak', 'loudness.true_peak — dBTP, 4x oversampled; floor 0.688 dB'],
  ['lra', 'loudness.range — LU, EBU Tech 3342'],
  ['short_term_max', 'loudness.short_term_max — LUFS, highest 3 s'],
  ['momentary_max', 'loudness.momentary_max — LUFS, highest 400 ms'],
  ['peak', 'level.peak — dBFS, sample peak'],
  ['rms', 'level.rms — dBFS over the sounding part'],
  ['crest', 'level.crest — dB, peak minus rms'],
  ['sounding', 'level.sounding — fraction of the file above the gate'],
  ['correlation', 'stereo.correlation — -1..1; floor 1/sqrt(samples)'],
  ['centroid', 'spectrum.centroid — Hz; floor is the FFT bin width (10.77 Hz at 44.1 kHz)'],
  ['low_ratio', 'spectrum.low_ratio — share of energy below 200 Hz'],
];

/** Plans: the effects and their parameters, as the kernel takes them. */
const PLAN_KEYWORDS = ['plan', 'range', 'preroll', 'pass', 'play', 'keep', 'edit', 'loop', 'to', 'from', 'bar', 'bars', 'bus', 'master', 'mute', 'drop', 'solo', 'gain', 'pan'];
export const PLAN_EFFECTS: Record<string, [string, string][]> = {
  eq: [['hp_hz', 'high-pass corner, Hz (0 is off)'], ['low_hz', 'low shelf, Hz'], ['low_db', 'low shelf gain, dB'], ['mid_hz', 'bell, Hz'], ['mid_db', 'bell gain, dB'], ['mid_q', 'bell Q'], ['high_hz', 'high shelf, Hz'], ['high_db', 'high shelf gain, dB'], ['lp_hz', 'low-pass corner, Hz (0 is off)']],
  compressor: [['threshold_db', 'dB'], ['ratio', 'e.g. 4'], ['attack_ms', 'ms'], ['release_ms', 'ms'], ['knee_db', 'dB'], ['makeup_db', 'dB'], ['mix', '0..1; below 1 is parallel']],
  saturate: [['drive_db', 'dB'], ['output_db', 'dB'], ['mix', '0..1']],
  delay: [['beats', 'delay in beats at the session tempo'], ['time_ms', 'ms; overrides beats when > 0'], ['feedback', '0..1'], ['damp_hz', 'low-pass in the feedback, Hz'], ['mix', '0..1'], ['ping_pong', 'true/false']],
  reverb: [['size', '0..1 room size'], ['damping', '0..1 high absorption'], ['predelay_ms', 'ms'], ['width', '0..1'], ['mix', '0..1']],
  width: [['width', 'side gain: 0 mono, 1 unchanged, 2 twice as wide'], ['mono_below_hz', 'Hz; 0 is off']],
  limiter: [['ceiling_db', 'dBFS'], ['release_ms', 'ms'], ['lookahead_ms', 'ms'], ['input_db', 'gain into the limiter, dB']],
  clip: [['input_db', 'gain into the clipper, dB'], ['ceiling_db', 'dBFS the shoulder approaches'], ['knee_db', 'dB under the ceiling where it starts to bend']],
};
/** Track and bus ids for completion, set by the page when the session loads. */
const planContext = { tracks: [] as { id: string; name: string }[], buses: [] as string[] };
export function setPlanContext(tracks: { id: string; name: string }[], buses: string[]): void {
  planContext.tracks = tracks;
  planContext.buses = buses;
}

/** Edit scripts: the only way the session changes (daemon/src/daw/edit.rs). */
const EDIT_KEYWORDS = ['edit', 'track', 'bus', 'master', 'clip', 'clips', 'sample', 'slice', 'at', 'to', 'by', 'gain', 'pan', 'mute', 'unmute', 'solo', 'unsolo', 'insert', 'replace', 'with', 'set', 'remove', 'move', 'start', 'end', 'length', 'copy', 'times', 'split', 'delete', 'add', 'source', 'every', 'until', 'reference', 'example', 'file', 'hit', 'hits', 'fade', 'bar', 'bars', 'beat', 'beats', 'frame', 'frames'];
const EDIT_SNIPPETS: [string, string, string][] = [
  ['track gain', 'track ${1:id}: gain = ${2:-2}', 'set a track\'s gain (or `gain +1.5` to nudge)'],
  ['clip move', 'clip ${1:track} at bar ${2:33}: move to bar ${3:49}', 'move the clip playing at a moment'],
  ['clip trim', 'clip ${1:track} at bar ${2:33}: end at bar ${3:35}', 'trim a clip (`start at` trims its head)'],
  ['clip copy', 'clip ${1:track} at bar ${2:33}: copy to bar ${3:49} times ${4:2}', 'copy a clip, once or several times'],
  ['clip split', 'clip ${1:track} at bar ${2:33}: split at bar ${3:34}', 'split a clip in two'],
  ['clips add', 'clips ${1:track}: add length ${2:1 beat} at bar ${3:9} every ${4:1 beat} until bar ${5:10}', 'place clips of the track\'s file'],
  ['sample reference', 'sample ${1:name} = reference bar ${2:33} to bar ${3:34}', 'cut a sample from the project\'s reference (song time)'],
  ['sample example', 'sample ${1:name} = example ${2:slug} ${3:0:12} to ${4:0:16}', 'cut a sample from an example'],
  ['sample file', 'sample ${1:name} = file "${2:C:/path/to/audio.wav}" ${3:0s} to ${4:2s}', 'cut a sample from any audio file'],
  ['sample hit', 'sample ${1:name} = example ${2:slug} hit ${3:kick} ${4:1}', 'cut a marked hit'],
  ['slice', 'slice ${1:name} = example ${2:slug} ${3:0:12} to ${4:0:16} by hits', 'slice at hits (or `every 1 beat`)'],
  ['track = sample', 'track ${1:id} = sample ${2:name} at bar ${3:41}, bar ${4:45}', 'a new track playing a sample'],
];

function setupEdit(): void {
  const id = 'edit';
  monaco.languages.register({ id, extensions: ['.edit'], aliases: ['edit script'] });
  monaco.languages.setMonarchTokensProvider(id, {
    keywords: EDIT_KEYWORDS,
    effects: Object.keys(PLAN_EFFECTS),
    tokenizer: {
      root: [
        [/--.*$/, 'comment'],
        [/"[^"]*"/, 'string'],
        [/\d+:\d+(\.\d+)?/, 'number.floor'],
        [/[+-]?\d+(\.\d+)?(s|ms|dB|db)?\b/, 'number'],
        [/[:;,=]/, 'operator'],
        [/[A-Za-z_][\w-]*/, { cases: { '@keywords': 'keyword', '@effects': 'type.identifier', '@default': 'identifier' } }],
      ],
    },
  } as monaco.languages.IMonarchLanguage);
  monaco.languages.setLanguageConfiguration(id, { comments: { lineComment: '--' }, autoClosingPairs: [{ open: '"', close: '"' }, { open: '[', close: ']' }] });
  monaco.languages.registerCompletionItemProvider(id, {
    provideCompletionItems(model, position) {
      const word = model.getWordUntilPosition(position);
      const range = new monaco.Range(position.lineNumber, word.startColumn, position.lineNumber, word.endColumn);
      const before = model.getLineContent(position.lineNumber).slice(0, position.column - 1);
      const K = monaco.languages.CompletionItemKind;
      const items: monaco.languages.CompletionItem[] = [];
      const fx = Object.keys(PLAN_EFFECTS).find((e) => new RegExp(`insert\\s+${e}\\b|with\\s+${e}\\b`).test(before));
      if (fx) {
        for (const [p, doc] of PLAN_EFFECTS[fx]) items.push({ label: p, kind: K.Property, insertText: `${p} \${1:0}`, insertTextRules: monaco.languages.CompletionItemInsertTextRule.InsertAsSnippet, detail: fx, documentation: doc, range });
        return { suggestions: items };
      }
      if (/\binsert\s+\w*$/.test(before) || /\bwith\s+\w*$/.test(before)) {
        for (const e of Object.keys(PLAN_EFFECTS)) items.push({ label: e, kind: K.Function, insertText: e, detail: 'effect', documentation: PLAN_EFFECTS[e].map((x) => x[0]).join(', '), range });
        return { suggestions: items };
      }
      if (/^\s*(track|clip|clips)\s+\w*$/.test(before)) {
        for (const t of planContext.tracks) items.push({ label: t.id, kind: K.Variable, insertText: t.id, detail: t.name, range });
        return { suggestions: items };
      }
      if (/^\s*bus\s+\w*$/.test(before)) {
        for (const b of planContext.buses) items.push({ label: b, kind: K.Variable, insertText: b, range });
        return { suggestions: items };
      }
      if (/^\s*\w*$/.test(before)) {
        for (const [label, text, doc] of EDIT_SNIPPETS) items.push({ label, kind: K.Snippet, insertText: text, documentation: doc, insertTextRules: monaco.languages.CompletionItemInsertTextRule.InsertAsSnippet, range });
      }
      return { suggestions: items };
    },
  });
}

/** The profile: slots, their bars and wants, and plans whose lines are edit lines. */
function setupProfile(): void {
  const id = 'profile';
  monaco.languages.register({ id, extensions: ['.profile'], aliases: ['profile'] });
  monaco.languages.setMonarchTokensProvider(id, {
    heads: ['profile', 'slot', 'plan', 'where', 'wants', 'note'],
    keywords: EDIT_KEYWORDS,
    effects: Object.keys(PLAN_EFFECTS),
    tokenizer: {
      root: [
        [/--.*$/, 'comment'],
        [/^\s*(slot|plan|profile)\b.*$/, 'type.identifier'],
        [/^\s*note\b.*$/, 'string'],
        [/"[^"]*"/, 'string'],
        [/\d+:\d+(\.\d+)?/, 'number.floor'],
        [/[+-]?\d+(\.\d+)?(s|ms|dB|db)?\b/, 'number'],
        [/[:;,=]/, 'operator'],
        [/[A-Za-z_][\w-]*/, { cases: { '@heads': 'keyword', '@keywords': 'keyword', '@effects': 'type.identifier', '@default': 'identifier' } }],
      ],
    },
  } as monaco.languages.IMonarchLanguage);
  monaco.languages.setLanguageConfiguration(id, { comments: { lineComment: '--' }, autoClosingPairs: [{ open: '"', close: '"' }] });
  monaco.languages.registerCompletionItemProvider(id, {
    provideCompletionItems(model, position) {
      const word = model.getWordUntilPosition(position);
      const range = { startLineNumber: position.lineNumber, endLineNumber: position.lineNumber, startColumn: word.startColumn, endColumn: word.endColumn };
      const K = monaco.languages.CompletionItemKind;
      const snippet = monaco.languages.CompletionItemInsertTextRule.InsertAsSnippet;
      const items: monaco.languages.CompletionItem[] = [
        { label: 'slot', kind: K.Snippet, insertText: 'slot ${1:name}\n  where bars ${2:41}-${3:48}\n  wants ${4:drums kick}\n  note ${5:what it needs, in your words}\n', documentation: 'something the track needs, and the bars it is about', insertTextRules: snippet, range },
        { label: 'plan', kind: K.Snippet, insertText: 'plan ${1:name}\n    note ${2:how it is used}\n    sample ${3:name} = file "${4:path}" 0s to ${5:0.4}s\n    track ${3:name} = sample ${3:name} at bar ${6:41}\n', documentation: 'a use of samples under a slot: lines of an edit script, not yet run', insertTextRules: snippet, range },
        { label: 'where', kind: K.Keyword, insertText: 'where bars ${1:41}-${2:48}', insertTextRules: snippet, range },
        { label: 'wants', kind: K.Keyword, insertText: 'wants ${1:drums} ${2:kick}', insertTextRules: snippet, range },
        { label: 'note', kind: K.Keyword, insertText: 'note ', range },
      ];
      for (const [label, text, doc] of EDIT_SNIPPETS) items.push({ label, kind: K.Snippet, insertText: text, documentation: doc, insertTextRules: snippet, range });
      return { suggestions: items };
    },
  });
}

function setupPlan(): void {
  const id = 'plan';
  monaco.languages.register({ id, extensions: ['.plan'], aliases: ['plan'] });
  monaco.languages.setMonarchTokensProvider(id, {
    keywords: PLAN_KEYWORDS,
    effects: Object.keys(PLAN_EFFECTS),
    tokenizer: {
      root: [
        [/--.*$/, 'comment'],
        [/"[^"]*"/, 'string'],
        [/\d+:\d+(\.\d+)?/, 'number.floor'],
        [/-?\d+(\.\d+)?(s|ms|dB|db|x)?\b/, 'number'],
        [/[:;,]/, 'operator'],
        [/[A-Za-z_][\w-]*/, { cases: { '@keywords': 'keyword', '@effects': 'type.identifier', '@default': 'identifier' } }],
      ],
    },
  } as monaco.languages.IMonarchLanguage);
  monaco.languages.setLanguageConfiguration(id, { comments: { lineComment: '--' }, autoClosingPairs: [{ open: '"', close: '"' }] });
  monaco.languages.registerCompletionItemProvider(id, {
    triggerCharacters: [' '],
    provideCompletionItems(model, position) {
      const word = model.getWordUntilPosition(position);
      const range = new monaco.Range(position.lineNumber, word.startColumn, position.lineNumber, word.endColumn);
      const before = model.getLineContent(position.lineNumber).slice(0, position.column - 1);
      const K = monaco.languages.CompletionItemKind;
      const items: monaco.languages.CompletionItem[] = [];
      const snippet = (label: string, insertText: string, documentation: string) =>
        items.push({ label, kind: K.Snippet, insertText, documentation, insertTextRules: monaco.languages.CompletionItemInsertTextRule.InsertAsSnippet, range });
      // after an effect name: its parameters
      const fx = Object.keys(PLAN_EFFECTS).find((e) => new RegExp(`:\\s*(?:.*;\\s*)?${e}\\b`).test(before));
      if (fx && before.includes(':')) {
        for (const [p, doc] of PLAN_EFFECTS[fx]) items.push({ label: p, kind: K.Property, insertText: `${p} \${1:0}`, insertTextRules: monaco.languages.CompletionItemInsertTextRule.InsertAsSnippet, detail: fx, documentation: doc, range });
        items.push({ label: 'from', kind: K.Keyword, insertText: 'from ${1:0:17}', insertTextRules: monaco.languages.CompletionItemInsertTextRule.InsertAsSnippet, range });
        items.push({ label: 'to', kind: K.Keyword, insertText: 'to ${1:0:19}', insertTextRules: monaco.languages.CompletionItemInsertTextRule.InsertAsSnippet, range });
        return { suggestions: items };
      }
      // after a target's colon: the changes
      if (before.includes(':') && !/^\s*(range|preroll)/.test(before)) {
        for (const e of Object.keys(PLAN_EFFECTS)) items.push({ label: e, kind: K.Function, insertText: e, detail: 'effect', documentation: PLAN_EFFECTS[e].map((x) => x[0]).join(', '), range });
        for (const c of ['mute', 'drop', 'solo']) items.push({ label: c, kind: K.Keyword, insertText: c, range });
        snippet('gain', 'gain ${1:-3}', 'change the gain by this many dB');
        snippet('pan', 'pan ${1:0}', '-1 left .. 1 right');
        return { suggestions: items };
      }
      // at the start of a line: structure, and targets
      for (const k of PLAN_KEYWORDS) items.push({ label: k, kind: K.Keyword, insertText: k, range });
      snippet('pass', 'pass ${1:name}\n  ${2:target}: ${3:reverb mix 0.3}\n  play ${4:4}\n', 'a pass: one variation, looped');
      snippet('range', 'range ${1:0:15} to ${2:0:20}', 'the loop');
      for (const t of planContext.tracks) items.push({ label: t.id, kind: K.Variable, detail: t.name, insertText: `${t.id}: `, range });
      for (const b of planContext.buses) items.push({ label: `bus ${b}`, kind: K.Module, insertText: `bus ${b}: `, range });
      items.push({ label: 'master', kind: K.Module, insertText: 'master: ', range });
      snippet('"phrase"', '"${1:the hats}": ', 'parts the tag graph finds by these words, within the pass');
      return { suggestions: items };
    },
  });
}

function monarch(keywords: string[]): monaco.languages.IMonarchLanguage {
  return {
    keywords,
    targets: TARGETS.map((t) => t[0]),
    tokenizer: {
      root: [
        [/--.*$/, 'comment'],
        [/"[^"]*"/, 'string'],
        [/-?\d+(\.\d+)?([eE][+-]?\d+)?#\d+(\.\d+)?([eE][+-]?\d+)?/, 'number.floor'],
        [/-?\d+(\.\d+)?([eE][+-]?\d+)?/, 'number'],
        [/>>|:=|<=|>=|==|!=|[<>+=]/, 'operator'],
        [/[{}()[\]]/, '@brackets'],
        [
          /[A-Za-z_][\w]*/,
          { cases: { '@keywords': 'keyword', '@targets': 'type.identifier', '@default': 'identifier' } },
        ],
      ],
    },
  };
}

let registered = false;

export function setupLanguages(): void {
  if (registered) return;
  registered = true;
  setupPlan();
  setupEdit();
  setupProfile();
  for (const [id, ext, kw] of [
    ['sangoma', '.sgn', SANGOMA],
    ['mishima', '.mma', MISHIMA],
    ['mix', '.mix', MIX],
  ] as const) {
    monaco.languages.register({ id, extensions: [ext], aliases: [id] });
    monaco.languages.setMonarchTokensProvider(id, monarch([...kw]));
    monaco.languages.setLanguageConfiguration(id, {
      comments: { lineComment: '--' },
      brackets: [
        ['{', '}'],
        ['(', ')'],
      ],
      autoClosingPairs: [
        { open: '{', close: '}' },
        { open: '(', close: ')' },
        { open: '"', close: '"' },
      ],
    });
    monaco.languages.registerCompletionItemProvider(id, {
      provideCompletionItems(model, position) {
        const word = model.getWordUntilPosition(position);
        const range = new monaco.Range(position.lineNumber, word.startColumn, position.lineNumber, word.endColumn);
        const items: monaco.languages.CompletionItem[] = kw.map((k) => ({
          label: k,
          kind: monaco.languages.CompletionItemKind.Keyword,
          insertText: k,
          range,
        }));
        if (id === 'mix') {
          items.push({
            label: 'at',
            kind: monaco.languages.CompletionItemKind.Snippet,
            detail: 'a block at a set time',
            insertText: 'at ${1:a.drop1} {\n  ${2:a}: ${3:hold a.drop1 for 4 bars}\n}\n',
            insertTextRules: monaco.languages.CompletionItemInsertTextRule.InsertAsSnippet,
            range,
          });
          for (const c of ['gain', 'low', 'mid', 'high', 'filter']) items.push({ label: c, kind: monaco.languages.CompletionItemKind.Field, detail: 'deck control', insertText: c, range });
        } else if (id === 'sangoma') {
          for (const [t, doc] of TARGETS) {
            items.push({
              label: t,
              kind: monaco.languages.CompletionItemKind.Field,
              detail: 'target',
              documentation: doc,
              insertText: `${t} >= \${1:0.0}#\${2:0.01}`,
              insertTextRules: monaco.languages.CompletionItemInsertTextRule.InsertAsSnippet,
              range,
            });
          }
          items.push({
            label: 'construct',
            kind: monaco.languages.CompletionItemKind.Snippet,
            detail: 'construct bound to a bounce',
            documentation: 'Name it master, a bus id (or <id>_bus), or a track id to bind it to that bounce.',
            insertText: 'construct ${1:master} {\n  stage ${2:mix}\n\n  target {\n    ${3:integrated} >= ${4:-16.0}#${5:0.01}\n  }\n}\n',
            insertTextRules: monaco.languages.CompletionItemInsertTextRule.InsertAsSnippet,
            range,
          });
        } else {
          items.push({
            label: 'seek',
            kind: monaco.languages.CompletionItemKind.Snippet,
            insertText:
              'seek ${1:subject}\n  not    { ${2:excluded} }\n  toward { region(${3:target}) }\n  via    { rung spectral at 0.45\n        >> rung model at 0.55 }\n  until  closure\n  otherwise decline\n  yield  found\n',
            insertTextRules: monaco.languages.CompletionItemInsertTextRule.InsertAsSnippet,
            range,
          });
        }
        return { suggestions: items };
      },
    });
    monaco.languages.registerHoverProvider(id, {
      provideHover(model, position) {
        const w = model.getWordAtPosition(position);
        const t = w && TARGETS.find((x) => x[0] === w.word);
        return t ? { contents: [{ value: `**${t[0]}**` }, { value: t[1] }] } : null;
      },
    });
  }

  monaco.editor.defineTheme('heihachi', {
    base: 'vs-dark',
    inherit: true,
    rules: [
      { token: 'comment', foreground: '6a9955', fontStyle: 'italic' },
      { token: 'keyword', foreground: 'c586c0' },
      { token: 'type.identifier', foreground: '4ec9b0' },
      { token: 'number', foreground: 'b5cea8' },
      { token: 'number.floor', foreground: 'dcdcaa' },
      { token: 'operator', foreground: 'd4d4d4' },
    ],
    colors: { 'editor.background': '#1e1e1e' },
  });
}

export function languageOf(path: string): string {
  if (path.endsWith('.sgn')) return 'sangoma';
  if (path.endsWith('.mma')) return 'mishima';
  if (path.endsWith('.mix')) return 'mix';
  if (path.endsWith('.plan')) return 'plan';
  if (path.endsWith('.edit')) return 'edit';
  if (path.endsWith('.profile')) return 'profile';
  if (path.endsWith('.json')) return 'json';
  if (path.endsWith('.md')) return 'markdown';
  return 'plaintext';
}
