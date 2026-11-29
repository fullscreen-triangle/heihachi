# micro-kernel

A runtime and two languages for making records, organised as an accumulating
record of authored decisions rather than as a pipeline of processing steps.

The runtime is `heihachi`; `mishima` computes over the record it accumulates,
and `sangoma` constructs new material against declared targets.

---

## Heihachi Studio: the one-click application

```powershell
.\install-studio.ps1        # build, install, and put "Heihachi Studio" on the Desktop
```

Double-click **Heihachi Studio** and everything starts. The kernel binds loopback,
generates a token and opens the browser with it, so there is nothing to pair. A
second click finds the running studio and opens it again. Closing its window stops it.

- **A DAW built on the kernel** (`daemon/src/daw/`). It imports stems at the
  positions their DAW stamped on them (Broadcast Wave `TimeReference`). It has a
  mixer with gain, pan, mute, solo and insert chains (EQ, compressor, saturation,
  delay, reverb, width, limiter), buses by role, and a master. Renders are offline.
  Every bounce is measured (levels, spectrum, stereo, BS.1770 loudness), checked
  against the `.sgn` targets bound to it, and recorded in the runtime graph.
- **A reference master.** A project can name a finished record to compare against.
  It is measured once and cached, drawn as its own lane above the render, shown in
  the mixer beside the master, and played with A/B at the same moment as the render.
  The Sprech Funk project uses the released 2020 remaster. Its 50 stems cover the
  first 2:57 of the record's 4:33.
- **Arranged as the record.** On first open, a project is cut into clips where each
  stem sounds, and the song's sections are read from which stems play together. Past
  the stems' end, the record's bars are matched to the stem bars they repeat, and
  clips are placed there. For Sprech Funk this rebuilds the song to bar 176 (4:03).
  The last 21 bars, a pad outro, are in no stem, and the arrangement marks them as
  reference only. `heihachi arrange <project> --dry-run` prints the arrangement.
- **Tags: a knowledge graph of the DAW.** Every bus, track, clip and section becomes
  a short document. [okgg](https://git.uni-greifswald.de/sachikonyk/conspirator/src/branch/main/okgg)
  individuates the documents into witnessed values and concepts. Point at a clip or
  section, or drag across bars, and the chat resolves what "this", "the hats in the
  intro" or "the bass at bar 85" means. It names one class of parts, or declines with
  the candidates when the pointer and the words disagree. The words you use are
  recorded on what they resolved to. `heihachi tags <project> --resolve "words"`
  prints a determination.
- **Examples: show it what you mean.** Drop reference tracks (WAV, MP3, FLAC, OGG,
  M4A) anywhere on the studio. In the Examples tab, drag across a waveform to mark a
  region and name it ("drums alone", "kick"), tap K S H C P while it plays to mark
  hits, or let Find hits suggest them. **Match my mix to this** compares the region,
  or its hits, with a track, bus or the master over part of your song. It proposes
  an EQ, a compressor and a width change, renders before and after, and plays you
  the reference, yours, yours with the proposal and the whole mix with it. You
  apply it, or ask the chat to. `heihachi hits <file>` lists suggested hits.
- **Plans: loops with changes, pass after pass.** A `.plan` file in `plans/` names a
  stretch of the song and a sequence of passes. Each pass renders that stretch with
  its changes and loops it as many times as it asks. The changes are effects on
  tracks, buses or the master, mutes, and gain or pan changes, for the whole pass or
  `from` one moment `to` another. The passes play one after another without gaps.
  Plans never change the mix. Open one and press **Play plan** (Ctrl+Enter), or ask
  the chat to write and play one. `heihachi plan <project> <file> [--check]` does
  the same from a terminal.

  ```text
  range 0:15 to 0:20
  pass a delay on the hats
    "the hats": delay beats 0.75 feedback 0.35 mix 0.3
    play 4
  pass the drum loop drops out
    keep
    old-funk-drum-loop-drums: mute from 0:17
    play 4
  ```
- **Three columns, like VS Code with a chat.** On the left are the activity bar and
  the explorer. In the middle is the chat, with any opened file as a tab beside it
  (Monaco for `.sgn` and `.mma`, with the kernel's diagnostics as you type) and the
  problems, margins and output panels below. On the right is the DAW: Arrange,
  Mixer and Charts.
- **An assistant that works in the project** (OpenAI or DeepSeek, through the kernel,
  which holds the keys). It calls tools to read the session, files, measurements,
  margins and the loudness timeline, to check programs, to render, and to play a
  passage. A file write or mix patch shows an Approve card first, unless
  "apply changes without asking" is ticked.
- **Charts from [spectacular](https://github.com/fullscreen-triangle/spectacular/tree/rebuild)**:
  linked, brushable views over a render's 100 ms frame table laid over the
  reference's, and over the render history.

Projects live in `Documents\Heihachi Studio\projects`. On first run, the Sprech Funk
stems in `samples/` become a project. Keys are read from the environment, then
`keys.env` in that folder, beside the exe, in `%USERPROFILE%\.heihachi\`, and
finally `web/.env.local` in this checkout. Details are in
[IMPLEMENTATION.md](IMPLEMENTATION.md#heihachi-studio).

---

## The idea in one paragraph

A conventional production tool stores state (which devices, what parameters) and
output (what they produced), and stores nothing about the relation between them
— which is what a later question is about. Worse, the relation cannot be
recovered: a bounce is regenerable from a session, a session is not regenerable
from a bounce. So the relation has to be recorded while it is being made. The
runtime does that recording, and it does so without a scheduler, an orchestrator,
or an exit code: nodes are individuated by *subtask*, so two analyses reaching the
same question converge on one node and there is no ordering decision to make;
relevance is constituted by *being read*, so an emission nothing consumes needs no
rejecting; and the graph holds no expectation, so the runtime cannot compare an
achieved value to an intended one and therefore cannot fail in the sense an exit
code encodes. Anomalies are recorded as values and every run reaches completion —
which is the right discipline for a domain where the unexpected reading is
frequently the point.

---

## The three papers

| Paper | Directory | Subject |
|---|---|---|
| I | [`docs/heihachi-runtime-graph/`](docs/heihachi-runtime-graph/) | the runtime: nodes, execution, the record, trajectories, accountability, resolution |
| II | [`docs/mishima-propagator/`](docs/mishima-propagator/) | the computing language (`.mma`): negation, ladders, closure or honest decline |
| III | [`docs/sangoma-instrument-synthesizer/`](docs/sangoma-instrument-synthesizer/) | the constructor language (`.sgn`): stages, targets, reachability |

Each is self-contained: every notion it uses is defined in it, and no other paper
is required to read it. Citations are to external literature only.

### Some results worth knowing about

- **No exit code** (I, Thm 4.2). A verdict presupposes a comparison against an
  expectation; the graph provides no vocabulary in which one can be written, so
  no quantity the runtime computes can carry that meaning.
- **Run to completion** (I, Cor. 4.4). Nothing branches on emission content. Over
  48 chain-length × anomaly-density cells the runtime completes every node while
  a halt-on-error runtime falls to 9.4% and abandons up to 29 nodes.
- **The trajectory is not a schedule** (I, Thm 6.3). Over one fixed six-node
  catalogue, 36 runs induce 6 distinct causal edge relations.
- **A search must say what it excludes** (II, Prop. 3.2). A region individuated
  against nothing is not a region, so a `seek` without a `not` clause is a parse
  error — not a type error.
- **Nesting is forced** (II, Thm 4.2; III, Thm 4.2). Refinement cost diverges
  while return is bounded, so fine resolution is reached by composing ordinary
  distinctions, never by sharpening one.
- **Closure beats confidence** (II, Thm 6.3). Over five registries a fixed
  threshold was met after a *single* probe in every case while closure required
  the whole registry — and every registry terminated contested.
- **Unreachability is a diagnostic** (III, Prop. 5.2). A target that cannot be
  reached is refused before rendering, and the refusal names the depth required.
- **Two claims withdrawn** (II, Rem. 4.9; III, Rem. 10.1). The natural strong form
  of the diversification result is false — repeating the *strongest* rung beats a
  mixed ladder — and the ladder-versus-sharpening comparison is exactly a tie at
  a target of 0.95 under a reciprocal cost law. Both counterexamples are recorded
  by the experiments rather than suppressed.

---

A step-by-step walkthrough for a first project — bringing in one-shots,
comparing versions, writing targets — is in [TUTORIAL.md](TUTORIAL.md).

---

## Validation

```bash
cd validation
python run_all.py       # 40 experiments; writes results/*.json
python check_claims.py  # every figure quoted in a paper, against results/
python check_tex.py     # LaTeX pre-flight: citations, labels, environments
```

No third-party dependencies; standard library only. Every seed is fixed, and
re-running reproduces each experiment record bit-identically.

**Current status: 40 run, 40 passed, 0 failed. 39 quoted figures, 39 confirmed.**

| Suite | Experiments | Covers |
|---|---|---|
| `kernel` | 11 | floor positivity, min-cut against brute force, run to completion, no exit code, monotone record, convergence, total chunk execution, trajectory emergence, non-propagation, blast radius, floor-as-scale |
| `mishima` | 16 | lexer, parser, mandatory `not`, composition law, diversification, saturation, depth, refinement divergence, triangle, coherence, closure vs threshold, decline, water-filling, knapsack, rung-kind invisibility, floor negotiation |
| `sangoma` | 13 | parser, target resolution, over-claim, reachability and depth, detectability, thickness additivity, headroom, latency, floor negotiation, nesting crossover, diagnostics |

Notable checks:

- `kernel_mincut_brute_force` verifies max-flow against a **brute-force** minimum
  over all source–sink bipartitions across 300 random graphs, so the
  accountability theorem is checked against an independent computation rather
  than against itself.
- `kernel_floor_is_scale` sweeps the floor over a sixteen-fold range and finds
  ϱ/β constant to 0 in double precision — the operational test that an
  implementation treats the floor as a scale, not a clamp.
- `kernel_monotone_record` re-runs an identical measurement three times and
  obtains records 401, 402, 403: no memoisation.
- `check_claims.py` cross-checks each figure quoted in a manuscript against the
  JSON record of the experiment it is attributed to, which catches a number
  edited in prose but never re-derived.

---

## Layout

```
micro-kernel/
├── docs/
│   ├── heihachi-runtime-graph/            Paper I   + references.bib
│   ├── mishima-propagator/                Paper II  + references.bib
│   └── sangoma-instrument-synthesizer/    Paper III + references.bib
└── validation/
    ├── hkcore.py          contact graphs, max-flow/min-cut, the runtime,
    │                      ladders and closure, separators, both front ends
    ├── exp_kernel.py      11 experiments
    ├── exp_mishima.py     16 experiments
    ├── exp_sangoma.py     13 experiments
    ├── run_all.py         runner; writes results/ and _summary.json
    ├── check_claims.py    manuscript figures against results/
    ├── check_tex.py       LaTeX structural pre-flight
    └── results/           one JSON per experiment, plus _summary.json
```

## Building the papers

```bash
cd docs/heihachi-runtime-graph
pdflatex heihachi-runtime-graph && bibtex heihachi-runtime-graph \
  && pdflatex heihachi-runtime-graph && pdflatex heihachi-runtime-graph
```

The same three-pass sequence applies to the other two.

## Status

The prototype is a **reference implementation of the specifications**, not a
production runtime. It establishes that the definitions are coherent and
implementable and that an implementation behaves as the theorems predict. It does
not establish that the model is adequate for any particular studio, that the
floors chosen for audio measurements are right, or that the runtime performs at
session scale. There is no audio processing here: the runtime carries values, not
samples, and hosting real plugins is not attempted. Paper I §13, Paper II §15 and
Paper III §12 each state where the design must not be used.
