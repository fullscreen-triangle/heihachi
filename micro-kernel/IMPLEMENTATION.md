# Implementation

Two halves, and the split is the point.

**`daemon/`** — Rust. The runtime graph, both language front ends, the
analysis rungs, and the integrations. It holds the compute and it holds
your files, and it binds to loopback.

**`web/`** — TypeScript. The bench: three collapsable columns, an editor,
and the views over a run. It computes nothing. It sends source to be
checked and renders what the graph says.

That division is why the page can be served from anywhere while everything
that touches your work stays on your machine.

---

## Heihachi Studio

`heihachi` with no arguments is the studio (`app.rs`). `install-studio.ps1` builds the
web app, then the kernel (which embeds the web app's `dist/` with `rust-embed`). It
copies the binary to `%LOCALAPPDATA%\Programs\Heihachi Studio\Heihachi Studio.exe`
and makes Desktop and Start-menu shortcuts.

The icon is 八 (*hachi*), drawn as two brush strokes with a bolt of thunder between
them. Its source is `assets/icon/heihachi.svg`. `render.mjs` and `make_ico.py` there turn it
into `heihachi.ico`, which `daemon/build.rs` embeds in the binary through `heihachi.rc`,
together with the version names Explorer and Task Manager show. The page uses the same
SVG as its favicon and title-bar mark.

**What a launch does**

1. Finds the home: `--home`, else `$HEIHACHI_HOME`, else `Documents\Heihachi Studio`.
2. If `.heihachi/studio.json` names a running instance that answers with its token,
   it opens the browser on that instance and exits.
3. On first run, it imports `samples/NEONLIGHT-SPRECH FUNK_Remix Stems` from this
   checkout as `projects/sprechfunk-remix`, with the targets and searches from
   `projects/sprechfunk-remix/workspace`. The released remaster in that folder
   (`DSCOPE004_4_…_2020Remaster.wav`) becomes the session's reference, not a track.
4. It restores the runtime graph from `<home>/.heihachi/runtime.json`. One record
   spans every project; node names are prefixed with the project's name.
5. It reads the assistant keys (environment, then `keys.env` files, then this
   checkout's `web/.env.local`). The keys stay in the process: no route returns one,
   and the page never sees one.
6. It binds `127.0.0.1:7749`, or any free port, and opens
   `http://127.0.0.1:<port>/#t=<token>`. The fragment is never sent to a server; the
   page moves it into session storage and clears it from the address bar.

**The DAW** (`daemon/src/daw/`)

```
session.rs   the mix as data: tracks (stem, offset, bus), buses, master; strips with inserts
import.rs    stems -> session; positions from the BWF bext TimeReference (read past `data`)
dsp.rs       RBJ biquad EQ, compressor, tanh saturation, tempo-synced delay,
             Freeverb reverb, M/S width, look-ahead sample-peak limiter, pan law
render.rs    offline render: 16 384-frame blocks, tracks split across threads,
             buses -> master; writes master/bus/track WAVs (f32) and frames.json
targets.rs   margins: each .sgn construct bound to master, a bus or a track by name
```

The 50-stem Sprech Funk session (177 s plus a 4 s tail) renders, writes master and
buses, and measures all eight files in 28 s on this machine. Each render is a
revision folder `bounces/rNNNN/` holding `render.json` (measurements and margins),
`frames.json` (one row per 100 ms: momentary and short-term LUFS, RMS, peak,
centroid, correlation, each bus's level, the loudest bus) and the WAVs. Audio is kept
for the newest 8 revisions; reports are kept for every revision.

**The reference** (`Session.reference`). A finished record the mix is compared
with: file, offset in samples, length, channels and rate. It is never mixed. It is
measured with the same instruments as a bounce, once, and cached in
`.cache/reference-measurements.json` and `.cache/reference-frames.json`, so the
first launch measures it in the background and later launches read the cache. It is
served at `/media/reference` (range requests) and `/api/app/peaks?reference=true`.
`POST /api/app/reference {file, offset_seconds}` sets or clears it. For Sprech Funk
the stems line up with the remaster at lag 0. Cross-correlating the summed stems
with the remaster gives a peak at 0 within 0.25 ms. The stems end at 176.7 s. The
record runs 273 s, so the arrangement is drawn to the reference's length and shaded
where the stems end.

**Arranging as the record** (`daw/arrange.rs`, `heihachi arrange`). Stems exported
from a DAW run the whole song and are silent where they do not play. Arranging reads
each stem once. Per bar it measures RMS, peak and crest, the shares of spectral energy
below 150 Hz, from 150 Hz to 4 kHz and above, the centroid and the stereo width. It
also keeps a boxcar-decimated mono signal (factor 16). Clips are the runs of sounding
bars: a bar sounds above −60 dBFS and within 50 dB of the stem's loudest bar, and a
gap of two silent bars ends a clip. Sections start where the set of sounding stems
changes, and novelty boundaries are at least 8 bars apart. A section is a drop
(bass, and within 3 dB of the loud quarter of the song), a break (no drums, no bass),
an intro or build (before the first drop), or an outro (after the last).

Past the stems' end, each record bar is fitted, by non-negative least squares, on the
stems sounding in each candidate source bar. The candidates are the 10 bars whose
stem sum correlates best, plus the continuations of the previous bar's candidates. A
Viterbi path picks one source bar, or "unexplained", per record bar. It adds 0.05 for
continuing the previous source bar. A bar is explained when its fit is at least half
the median fit of the record on the stems at their own positions. For Sprech Funk,
that median is 0.504. Each run of record bars repeating consecutive stem bars is
fitted again as a whole, and so is the same run in place. A stem is present when the
fit detects it in place (dropping it costs at least 0.001 of fit) and its gain in the
repeat is at least a quarter of its gain in place. It is absent when detectable and
below that, and undetermined when not detectable even in place. An undetermined stem
is placed only when its bus has a present stem and no absent one in that run. Sprech
Funk's record bars 129–176 repeat stem material and are rebuilt with clips. That
includes the kick-only bars 169–175, where both hi-hat loops and the radio voice are
certified absent. Bars 177–198 are unexplained, with fits of 0.05–0.16 against a
threshold of 0.25. Arranging takes 8–10 s and writes `.cache/arrangement.json`. The
session it replaced is kept as `session.before-arrange.json`.

**Clips in the renderer.** A track with clips plays each one from `source` frames
into its stem, placed at `start`. The reader seeks only when a clip does not continue
the last. A clip edge that cuts into the stem gets a 3 ms fade; a stem's own start or
end, or two clips that continue each other, do not.

**Tags** (`daw/tags.rs`, `heihachi tags`). The parts of the session are entities:
`bus:<id>`, `track:<id>`, `clip:<track>@<bar>` (with `.n` when two clips of a track
start in one bar) and `section:<id>`. Each is written to
`.heihachi/tags/corpus/<kind>/<id>.md`. The head holds its name and kind, the
headings the sections it plays in, and the body its words. The words are its name,
its bus and role, and its section kinds and ordinals. They also include words read
off its bars (`sub`, `low`, `midrange`, `bright`, `dark`, `percussive`, `punchy`,
`sustained`, `wide`, `stereo`, `mono`, `loud`, `quiet`), `repeat` and `unconfirmed`
for repeated clips, and the words the user deposited. Bar numbers are left out: a
position is an identifier, not an observation. `okgg run --generator lexical`
individuates the corpus. The graph keeps its witnessed values, the concepts with
their extensions and subsumption, and the cells it could not split. On Sprech Funk:
411 parts, 31 values, 31 concepts, V = 0.89, 1.9 s.

**Resolution** follows the directional pair (`directional-model-ckg-catalogue`):
determination is computed fresh against the graph, by probes of distinct kind:
- *pointer*: the parts under what the user clicked or dragged;
- *words*: the parts whose name, deposited words, witnessed values or words match.
  Matches are scored 3, 3, 2 and 1. A name the words cover completely is preferred,
  a section kind restricts the match to its bars, an ordinal restricts it to one group
  of those sections, and a container is dropped when parts inside it were reached;
- *time*: the sections and clips at `bar N`, `bars N-M` or `m:ss`;
- *model*: the parts the language model proposes, as one probe among the others.

The class is the set of parts that meet something every reaching probe reached. Two
parts meet when they are the same, or their spans overlap and their lanes agree. The
class is narrowed to its most specific kind. It is *convergent* when non-empty. It is
*contested* when the probes reach parts that do not meet, and then the determination
declines with each probe's class rather than choosing between them. A convergent
determination of at most three parts deposits the user's new words onto them in
`.heihachi/tags/deposits.jsonl`. That record only advances: a retraction is another
deposit. Two seconds after a deposit the graph is rebuilt, so the words become
observations.

**Examples** (`daw/examples.rs`, `views/examples.ts`). A dropped file is stored as is
in `examples/`. It is decoded once with symphonia (WAV, MP3, FLAC, Vorbis, AAC/M4A,
ALAC) to `examples/.decoded/<slug>.wav`, and its marks are kept in
`examples/<slug>.notes.json`: regions (`start`, `end`, `label`, `alone`, `note`) and
hits (`t`, `label`, `suggested`). A **profile** of audio over some windows has three
parts. The spectral shape is the power in 29 third-octave bands from 25 Hz to
16 kHz, relative to the total from 50 Hz to 12.5 kHz, so loudness does not enter.
The crest is the peak over the RMS of the 50 ms blocks that sound. The width is side
energy over total. A profile of hits reads the 120 ms after each hit.

**Hit suggestions** use 1024-point frames hopped by 256. Each frame gets an onset
value: the rectified rise of log energy in three bands, below 150 Hz, 200 Hz–3.5 kHz
and above 7 kHz, each divided by its own mean plus one standard deviation, and summed
over the bands that sound. Peaks 1.5 standard deviations above the mean, at least
50 ms apart, are onsets. An onset is named by how close each band comes to its
loudest in the next 5 frames: a kick if the lows reach within 12 dB, else a snare if
the mids reach within 9 dB, else a hat. A rise in dB from near silence says nothing,
and level does. On two drum-and-bass loops this placed the kicks and the snares on 2
and 4 where they are, with a few quieter snares that are likely ghost notes.

**Matching** renders the target alone (solo, or the whole mix for `master`) over the
chosen range with 1 s of pre-roll, and profiles it with the same windows. With
`hits`, it reads the hits found in the user's render. It then proposes three things:
- *EQ*: fitted by coordinate descent over high-pass {0, 30, 45, 70 Hz}, a low shelf
  {60, 100, 150 Hz} from −12 to +12 dB, a bell at third-octave centres from 160 Hz to
  6.3 kHz from −10 to +10 dB with Q {0.7, 1.4, 2.5}, and a high shelf
  {3.5, 6, 9 kHz} from −12 to +12 dB. Each candidate is scored by the shape after the
  EQ, from the EQ's response measured with an impulse and renormalised. The score is
  the shape distance (RMS of band differences from 40 Hz to 12.5 kHz) plus a small
  penalty on gain.
- *compressor*: 4:1, attack 15 ms, release 120 ms, proposed when the reference's crest
  is more than 2 dB lower. Its threshold is set so the peaks lose about the crest
  difference.
- *width*: the square root of the ratio of widths, unless either side is mono.

The part is rendered again with the proposal, and the distance is reported before and
after. In the test, the drums bus at 0:15–0:20 against a mono DnB loop went from 9.5
to 4.6 dB. Four audition files go to `bounces/plans/match-<slug>/` and play like a
plan's passes. Nothing is applied until the user applies the patch ops.

**Plans** (`daw/plan.rs`, `.plan`, `heihachi plan`). A plan is parsed line by line
(`--` comments). `plan <title>` and `preroll <time>` are optional; `range <start> to
<end>` is required, on the plan or on a pass. Times are `m:ss(.s)`, seconds or
`bar N`; `range bars A-B` runs from the start of bar A to the end of bar B. Each
`pass <name>` takes `play <n>` (or `play loop`), `keep` (start from the previous
pass's changes), its own `range`, and change lines `<targets>: <change>[; ...] [from
<time>] [to <time>]`. The targets are track ids, `bus <id>`, `master`, or a quoted
phrase. A phrase is resolved by the tags with the pass's range as the pointer, so
"the hats" names the hats sounding in that range, and a contested phrase is an error.
The changes are `mute`/`drop`, `solo`, `gain <dB>` (relative), `pan <x>`, or an effect
with `name value` parameters. Parameter names are read from the effect's defaults,
so an unknown one is refused with the list of known ones. The checker's diagnostics
carry remedies like sangoma's. A target that does not sound in its range is a
warning, because the change will not be heard.

A pass is applied to a copy of the session. Whole-pass changes set the strip; windowed
ones become `Strip.automation` (`Timed::Mute`, `Timed::Gain`, or `Timed::Insert` for an
added insert). The renderer runs a windowed insert throughout, so its tail is warm,
and crossfades dry to wet at the window's edges. Mutes and gain changes are envelopes.
Every window ramps over 10 ms. `render_range` renders only `[start − preroll, end)`
and keeps `[start, end)`; clips are read by seeking, so a range in the middle of the
song costs what its length costs. `/api/app/plan/render` writes
`bounces/plans/<plan>/pass-N.wav` with a `plan.json` and measures each pass. The page
decodes the passes into Web Audio buffers and schedules every loop on the audio
clock, so loops and passes join without gaps. The example plan's drop-out pass
matches the pass before it bit for bit up to 0:17, and differs by exactly the muted
drum loop after.

A pass also takes lines of an edit script, each written `edit <statement>`. Their
grammar is checked when the plan is read. When the pass is rendered, `plan::realise`
runs them on a copy of the session with `edit::dry_run`, writes the samples they cut
to a scratch folder beside the passes and points the new tracks there. Nothing is
written to the session or to the project's samples folder, and the scratch folder is
removed after the render. A track a pass made can be the target of that pass's
changes, and `keep` carries the edit lines with the changes.

**The profile** (`daw/profile.rs`, `app/profile.rs`, `track.profile`,
`heihachi profile`; the guide is [docs/profile.md](docs/profile.md)). The profile
is the track as slots to fill. A slot has a name and any of `where` (its bars, read
with the plan's `span`), `wants` (the library's families and parts) and `note`.
Under it sit plans: a name, notes, and statements of an edit script that have not
run. The file holds no state. `profile::view` computes it from the session and the
edit journal:

- A plan ran when the journal holds an entry whose hash is that of the script
  `run_new` would write for the title `<slot>: <plan>` and the plan's lines
  (`edit::new_script_sha`). Undo removes the entry, so the plan has not run again.
- A slot is filled when a plan of it ran and a track that plan names
  (`edit::tracks_named`) has a clip inside the slot's bars. A plan that ran with no
  clip there leaves the slot `outside`.
- A plan that has not run is `words` (no lines), `refused` (a statement does not
  parse, a file it names is missing, or a track it makes exists), `heard`, or
  `written`. It is `heard` when `bounces/plans/slot-<name>/plan.json` holds a pass
  of its name whose edit lines equal the plan's lines; that pass's meters are
  returned with the plan.

`view` also writes each slot's audition: a `.plan` with a pass as it is and a pass
per plan that has lines and has not run, its lines as `edit` lines. The page plays
it with the plan player. `/api/app/profile/plan` adds a slot or a plan to the file
by inserting lines after the slot's last line; no other line moves.
`/api/app/profile/fill` runs a plan through `run_edit`, like any edit script. In
Samples, `N` writes the lines `P` would run as a plan under a slot, placed over the
slot's bars.

**The shape** (`daw/shape.rs`, `app/shape.rs`, `views/shape.ts`, `heihachi shape`;
the guide is [docs/shape.md](docs/shape.md)). The Shape tab draws the selected
strip as a solid and its inserts as cuts on it. `shape::analyse` reads three
things off a stretch of audio, all in dBFS. The surface is each band's peak in each
slice of time: six bands to the octave from 25 Hz to 16 kHz, at most 128 slices.
The envelope is each slice's sample peak and RMS. The spectrum is each band's
highest level. A band is read through two band-pass biquads with unity gain at the
centre, so a tone stands at its own level on all three.

`render::render_tap` gives the audio: what one strip puts out over a range. The
master is the mix as heard. A bus is what feeds it, through its own chain. A track
is its clips through its own chain. For a bus or a track, the mutes and solos of
other strips are left out.

The page sends the chain it wants, each insert carrying `was` (its number in the
strip's chain) unless it is new. `shape::chain_lines` writes the edit lines that
turn one chain into the other. `set insert` lines come first, then `remove insert`
from the highest number down, then `insert`, then the fader. `shape::shape` runs
those lines on a copy of the session with `plan::realise_edits`, renders the tap
again and reads it again. What the page draws after a cut is therefore measured,
not drawn from the gesture. A sample that is not in the session is drawn through
the lines that would make it (`make`), and cut by rewriting its `sample` line
(`remake`). Nothing is written. The audio of the last shape is kept in memory so
the page can play both sides. The lines reach the session only as an edit script,
or as a plan under a slot that is filled later.

**Links** (`daw/links.rs`, `web/src/studio/ribbons.ts`, `heihachi links`). One
thing shows in several columns: a track is a lane, a strip, the file it plays, the
scripts that changed it and the plan that made it. `links::build` reads those
relations off the session, the project's edit scripts with the journal, the profile,
the plan, sketch and Sangoma files, and the two newest render reports. Each link
names two things and why they belong together. None is stored. Things are named
`track:<id>`, `bus:<id>`, `master`, `file:<path in the project>`,
`path:<a file outside it>`, `slot:<name>`, `plan:<slot>/<plan>` and `section:<id>`.

The page keeps one selection (`store.selection`). A view marks what it draws with
`data-ent`, and a click on a marked element selects it. The arrangement and the
editor draw without elements, so they give rectangles instead (`provide`). The
ribbons join the selection to each place a linked thing shows in another column. A
file in a closed folder is reached at the folder, and a line scrolled away at the
editor's edge. What shows nowhere is counted in the status bar.

**Margins.** A construct named `master`, a bus id (also `<id>_bus`, singular or
plural) or a track id is bound to that bounce. Target names are mapped to measurement
channels (`integrated` → `loudness.integrated`, `true_peak`, `lra`, `crest`,
`centroid`, `correlation`, `low_ratio`, ...). Each target gives a signed margin and
`floor = max(target resolution, measurement floor)`, with the state `inside`,
`outside`, `unresolved` (within the floor), `unmeasured` (no instrument for that
name) or `unbound`. There is no pass or fail; margins are values in the graph like
everything else.

**The page** (`web/src/studio/`). Three columns. The left has the activity bar and
the side view (explorer, renders, runtime graph). The middle is a tab group whose
first tab, pinned, is the chat; files open beside it, and the problems, margins and
output panels sit underneath. The right is a second tab group holding the DAW:
Arrange (pinned), Mixer and Charts. Both column widths and the panel height are
dragged with sashes and remembered. The title bar holds the transport, the A/B
button and Render. A/B swaps between the render and the reference at the same
position. Keys: F5 render, Space play, L loop, A toggles A/B, D opens the Shape tab on the
selection, Ctrl+L chat, Ctrl+J panel, Ctrl+B side bar.

**What Play plays** (`player.ts`, `loop.ts`). The session and its edit scripts are the
saved state. Audio is what they sound like, so it is computed for the bars that play and
kept in memory. `POST /api/app/play/bars` renders the bars asked for, with a pre-roll,
and answers with the bytes of a WAV and the frame of the song it starts on (the
`x-start-frame` header). Nothing is written to the project, and nothing is computed
while the song is stopped. The page plays the stretches end to end on the audio clock,
at the session's sample rate. The first stretch is four bars, so it comes quickly; the
following ones are eight. When the session changes while this plays, the bars under the
playhead are computed again and take over at the same place in the song with a short
crossfade. The stretches computed for the session as it is are kept until it changes,
up to six minutes of audio, so moving the playhead back into them plays at once. A
click on a clip while the song plays selects it and does not move the playhead. A loop
is the same thing over fixed bars: drag across the bar numbers in Arrange, press L, or
double-click a section.

**The song's loop** (`daw/edit.rs`, `loop.ts`). The edit line `loop = bars 1-16` sets
the bars Play goes round, and `loop = none` takes them off. The session keeps them as
`loop`, so they are in the journal with every other edit. A render is the whole song
either way. With a loop set, Play starts it from the playhead when the playhead is
inside its bars, and from its top otherwise. A click on the bar numbers moves the
playing loop to that moment. The bars are drawn on the ruler while the song is stopped.

**The bar lights** (`views/arrange.ts`). While the song plays, the bar it is in is lit:
bright over the bar numbers and faintly down the lanes. Each bar comes on brighter than
it stays, so the change of bar is seen as a tick. The line at the playhead is shown only
while the song is stopped, where split and paste need the exact moment.

**Samples in time with the song** (`views/library.ts`, `views/sketch.ts`, `loop.ts`).
The sample player and the sketch play on the audio clock the song plays on, and ask
the player where the song is at a moment of that clock (`songAt`). While the song or a
loop plays, a loop selected in Samples starts at the song's position in it, and a
one-shot sounds on the next 16th. One sample is auditioned at a time. **A** keeps the
selected one in the sketch, whose first bar is then the song's, so kept samples and the one
being auditioned are heard together and in time. A one-shot kept in the sketch comes
round on every bar. When the song starts again or jumps, the kept samples and the
auditioned loop start again at the song's position.

A render (F5) is a bounce made on request: measured, and kept in the project's bounces
folder as a revision. While the latest one is still the session, Play plays it; a change while it
plays hands over to the session at the same place in the song. The master lane draws
the latest render and says how many changes it is behind the session.

Three things make what is heard the kernel's output itself. Every stretch is scheduled
on a whole frame of the audio clock, because a start between two samples makes the
browser interpolate. The bars are fetched past the browser's cache. The page compares
sessions by value, not text, since the kernel writes a session's keys in different
orders in different answers. The same comparison lets the player ignore a session that
is announced twice for one change.

**Undo and redo** (`daw/edit.rs`). `undo` takes the last entry out of the journal, marks
its lines `-- undone:` and rebuilds the session by replay. The entry goes onto the
journal's `undone` list. `redo` takes the last entry of that list, removes the mark from
its lines, checks that they hash to what the entry recorded, and runs them on the
session as it is. A kernel change (a snapshot) is redone by taking its snapshot as the
session again. Anything new that is recorded empties the list.

**The menu under the right button** (`menu.ts`, `views/arrange.ts`). One menu at a time,
placed inside the window; Esc, a click elsewhere, a scroll or a resize closes it. Its
items call the same methods as the keys, so each is one line of the by-hand script.

**The assistants** (`assist.rs`, `views/assistant.ts`, `tools.ts`). The page keeps
the conversation in chat-completions form. DeepSeek (`api.deepseek.com`) takes it
as it is. OpenAI (`api.openai.com/v1`) is called through its Responses API with
`store: false`. Its reasoning models refuse function tools on chat-completions, so
the kernel turns tool calls into `function_call` items and tool results into
`function_call_output` items. Model lists come from each provider's
`/models`; the default is the newest full-size model. Each conversation is prefixed
with a system prompt describing the languages and the session, plus the studio's
state: the session summary, the latest measurements, the reference's measurements
and the margins as the targets read now. Replies stream to the page over SSE,
including streamed tool calls, which the kernel assembles by index.

The tools run in the page, against the same API the page uses: `get_session`,
`list_files`, `read_file`, `check_program`, `get_measurements` (a render or the
reference), `get_margins`, `get_timeline` (loudness and the loudest bus over windows
of the song), `render` (waits for it), `play`, `list_examples`, `match_example`,
`resolve` (the determination above,
with what the user points at), `get_tags`, `play_plan` (renders and plays a plan and
returns each pass's measurements), and the three changes, `write_file`,
`patch_session` and `tag`. A change shows an Approve/Decline card, unless the user has ticked
"apply changes without asking". A loop runs at most 20 model turns per message. For
DeepSeek, the turn's `reasoning_content` is sent back with its tool calls, as its
thinking mode asks. The profile adds four tools. `get_profile` reads the slots and
plans with their states, and `hear_slot` plays a slot under its plans and returns each
pass's measurements. `plan_slot` and `fill_slot` are changes, and wait for approval
like the others. `get_shape` measures a strip as it is and through inserts given to
it, and returns the numbers with the edit lines; it changes nothing. After every
render, one model is also asked for the distinctions the
master draws (the constructor rung that Ollama filled before), with quality words
filtered at the boundary.

**What it does not do**

- **No live mixing in the browser.** You hear a change by rendering it, which takes
  seconds and leaves a measured revision behind. Alt+click a clip to hear a stem on
  its own.
- **No resampling.** A session runs at the rate most of its stems share; stems at
  another rate are skipped at import, with the reason.
- **The limiter limits sample peaks.** The true peak can sit above its ceiling.
  `loudness.true_peak` says by how much, to ±0.688 dB.
- **No third-party plugins in the DAW yet.** `clap_host.rs` can render a CLAP chain
  for a `sangoma` construct, but session inserts are the built-in set only.

---

## Running it

```bash
# once
cd daemon && cargo build --release
cd ../web && npm install

# every session
cd daemon
cargo run --release -- serve --watch "D:\FL Renders" --workspace ../workspace

# in another terminal
cd web && npm run dev
```

The daemon prints a pairing token. Paste it into the page and press Pair.

```
  heihachi daemon
  ───────────────────────────────────────────────
  listening   http://127.0.0.1:7749
  token       hk_9f3a2b7c4e1d8a6b5c3f2e19
  workspace   ../workspace
  watching    D:\FL Renders
  ollama      http://127.0.0.1:11434 [llama3.2] reachable
  ───────────────────────────────────────────────
```

### CLI, without the browser

```bash
heihachi check workspace/mishima/recall.mma   # diagnostics; exits 1 if refused
heihachi observe "D:\FL Renders\bounce_v17.wav"
heihachi plan <project folder> plans/example.plan   # render a plan's passes and measure them
heihachi profile <project folder>             # the slots and plans, with their states
heihachi shape <project folder> track:kick --insert "clip ceiling_db -6"   # measured as it is and through the insert
heihachi links <project folder> track:kick    # what it is linked to, and why
```

---

## What FL Studio integration actually is

FL exposes no general remote-control API. Anything claiming to "connect to
FL" is either a MIDI controller script (narrow, needs installing into FL,
reads transport and mixer only) or it is watching the filesystem. This
build watches the filesystem, and that is a deliberate choice rather than a
shortfall: nothing is installed into FL, nothing is controlled remotely,
and the integration cannot break when FL updates.

You render as normal. The daemon notices the file, measures it, reads the
`.flp` beside it for the device chain, asks the model for distinctions, and
commits a node to the runtime graph. Watching is debounced by two seconds
because a DAW writes a render in bursts.

Measured on a synthesised bass, the floors are derived from the instrument
rather than asserted:

```
level.peak                 -3.075 dBFS  floor 0.00038   (quantisation step)
level.crest                 6.874 dB    floor 0.00076   (two levels differenced)
spectrum.centroid         221.006 Hz    floor 10.76660  (44100/4096, the bin width)
spectrum.low_ratio          0.806       floor 0.00049   (one bin of the band)
stereo.correlation          1.000       floor 0.00389   (1/sqrt(n))
```

**Programme loudness** is measured to ITU-R BS.1770-4, because picture is
delivered in those units and no others (`integrations/loudness.rs`):

```
loudness.integrated        LUFS   gated (absolute -70, relative -10)
loudness.momentary_max     LUFS   highest 400 ms block
loudness.short_term_max    LUFS   highest 3 s window
loudness.range             LU     EBU Tech 3342 (P95 - P10, gate -20)
loudness.true_peak         dBTP   4x oversampled below 96 kHz
```

The level floors are the quantisation step evaluated near each level. The
true-peak floor is the oversampler's worst-case under-read, `-20 log10
cos(pi/2L)` -- 0.688 dB at 4x -- which is what an honest dBTP figure is
resolved to. Verified against EBU Tech 3341 cases 1-3 and Tech 3342 case 1,
and against ffmpeg's `ebur128` on the Sprech Funk master (-6.5 LUFS, 5.3 LU,
+2.1 dBTP from both).

Mono is metered as BS.1770 specifies, one channel at weight 1.0, so a mono
narration file reads 3 LU below the same read placed dual-mono in a stereo
mix.

Analysis streams the file in two passes rather than loading it, so an
hour-long episode mix is measured in constant memory.

**Writing `.flp`.** `fl-script/flp_project.py` builds a project from a folder of
time-stamped stems: one audio clip, playlist track and named mixer insert per stem, at the
position its `time_reference` tag gives. The format is undocumented, so nothing is
invented. The project is FL's own Empty template, and every structure added is copied
from a demo **saved by the same FL build** (24.2.99). A clip channel copied from a 25.2
project loads in 24.2 as a stub a fraction of a bar long. Field meanings were established
by comparing many instances in FL's demos, then checked by opening the result in FL.
Audio-clip offsets are milliseconds into the sample (−1/−1 means the whole sample);
automation-clip offsets are beats.

**What is parsed from `.flp`**: the outer event stream — plugin names,
channel names, tempo. The format is undocumented; anything unrecognised is
skipped rather than guessed at, and an unreadable project yields a note
rather than a failure.

**Only WAV is decoded.** Other formats yield a summary carrying a note,
which is a legal value: the rung ran and drew no measurements.

---

## What Ollama is allowed to do

Two jobs, both narrow.

**A constructor rung.** Given the measurements of a render it returns the
distinctions the material draws — `sub_heavy`, `short_decay`,
`wide_stereo` — and nothing else. It does not rank, score, or decide, and
there is no path by which its output overrides another rung. Quality words
are filtered at the boundary rather than argued with: a reply containing
`good`, `muddy`, `professional` has those terms dropped.

**A composer.** It turns "find the dark rolling bass from last winter" into
`.mma` source, which lands in the editor **for review and is not run**. The
composed source is checked before it is returned, so a model that produced
something ill-formed is caught here rather than at the point you press Run.
In testing, llama3.2 wrote `toward model(transient)` without braces and the
checker refused it — which is the boundary working.

Why this confinement is safe rather than merely cautious: a hallucinated
distinction adds a contact to the graph, so the cut computed over it is
still correct and the cell merely comes out coarser. Extraction error
coarsens; it does not corrupt. During testing the model called a signal
with correlation `1.000` "wide_stereo", which is wrong — and it cost
resolution, not validity.

---

## The IDE

```
┌──────────┬────────────────────────┬─────────────────────┐
│ files    │ editor                 │ output              │
│          │                        │                     │
│ mishima/ │  floor 0.02            │ [mishima] [sangoma] │
│  recall  │                        │ [graph] [studio]    │
│ sangoma/ │  seek reese_growl      │                     │
│  reese   │    not { thin, mono }  │  record   20        │
│          │    ...                 │  emissions 20       │
│          │                        │  anomalies  2       │
│          ├────────────────────────┤                     │
│          │ describe what you want │                     │
└──────────┴────────────────────────┴─────────────────────┘
```

Both side columns collapse. The gutter marks lines carrying diagnostics.

**The output tabs are four views over one run**, not four tools: mishima
output, sangoma output, the runtime graph, and the studio. The graph is
laid out on a fixed circle rather than force-directed, deliberately — a
layout that moves while you read it makes it impossible to tell whether a
node appeared or merely drifted, and watching nodes appear is the point.

**There is no pass/fail anywhere in the output.** The stats row shows
record, emissions, anomalies, edges. That absence is load-bearing: the
runtime holds no expectation, so it has nothing to compare an achieved
value against, and an interface that synthesised a verdict would be adding
a claim the system cannot support.

A contested closure renders as a `decline` box carrying the classes reached
and, where one exists, the probe that would separate them. It is styled as
information, not as an error.

---

## Security

- The daemon binds `127.0.0.1` by default. **Leave it there.** The bind
  address is the actual boundary; the token is what lets a page served from
  elsewhere reach a machine that is already only reachable locally.
- Tokens are compared in constant time.
- File paths are resolved against the workspace and refused if they escape
  it — `../`, absolute paths, and directories other than `mishima/` and
  `sangoma/` are all rejected.
- CORS is open because the token authorises and the bind confines. If you
  move the bind off loopback, that reasoning no longer holds.

---

## Layout

```
daemon/
├── src/
│   ├── graph/
│   │   ├── mod.rs        the kernel: nodes, chunks, values, the record
│   │   └── cut.rs        contact graphs, max-flow, accountability
│   ├── lang/
│   │   ├── lexer.rs      one lexer; no zero-resolution literal is writable
│   │   ├── mishima.rs    .mma: the mandatory `not`, ladders, closure
│   │   └── sangoma.rs    .sgn: targets, reachability, headroom, latency
│   ├── integrations/
│   │   ├── analysis.rs   WAV decoding and measurement with derived floors
│   │   ├── fl.rs         export watching and .flp parsing
│   │   └── ollama.rs     the constructor rung
│   ├── studio.rs         render → node
│   ├── compose.rs        English → source, checked before it is returned
│   ├── server.rs         HTTP + WebSocket on loopback
│   └── main.rs           the CLI
└── examples/             the worked programs from the papers

web/
├── src/
│   ├── lib/
│   │   ├── protocol.ts   mirrors the Rust types
│   │   ├── daemon.ts     pairing, HTTP, socket with backoff
│   │   └── dom.ts        the whole rendering layer
│   ├── panels/output.ts  the four views
│   ├── main.ts           the bench
│   └── styles.css
└── index.html
```

## Status

**48 Rust tests pass; the web IDE typechecks under `strict` and builds to
17.5 KB of JavaScript with no runtime dependencies.**

Verified end to end on this machine: a render dropped into a watched folder
was measured, described by llama3.2, and committed to the graph; both
worked examples check clean and run; every refusal fires with a remedy.

**Not built yet**, and each is a real gap rather than a detail:

- **No audio is processed.** `sangoma` checks a chain and reports whether a
  target is reachable; it does not render one. Plugin hosting (CLAP or
  VST3) is the wall this eventually meets.
- **Stage and rung powers are declared, not calibrated.** The reachability
  check is only as good as those numbers, and establishing what a
  particular saturator actually closes on particular material is a
  measurement problem nothing here solves.
- **`seek` reaches classes by name matching**, not by the full
  reachability-then-necessity computation the papers specify. Contested
  closure is detected; the `nec ∘ seek` ordering is not implemented.
- **The graph is in memory.** It does not survive a daemon restart, which
  makes the accumulating record — the entire point — not yet accumulating.
  Persistence is the next thing that matters.
