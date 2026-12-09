# Sangoma as the synthesizer, and machtig (live mixes): design

Status: accepted 2026-12-06 (proposed 2026-12-02), with two additions from the review:
the pad is the computer's trackpad, played with a finger, and machtig is distributed
(one master, each friend's own local instance). Nothing here is built yet. The installer
is phase 1; this file is phases 2 (Sangoma synth + pad) and 3 (machtig).

## The rule both phases follow

The assistant never changes audio, a session or a mix directly. A prompt becomes
**DSL text**, the checker accepts or refuses it (with a remedy), and only an accepted
program changes values in the runtime graph. The engines read those values and project
them onto audio and MIDI. Every change is therefore readable, editable, diffable and
refusable, and no plugin (VST/CLAP) is needed: the operators are in the language.

```
prompt ──AI──▶ .sgn / .mix text ──check──▶ graph values (channel, value#floor, from, to)
                                   │                  │
                               refusal +          engines: DAW render, machtig decks,
                               remedy             pad worklet, MIDI out
```

## Phase 2: Sangoma makes sound

Today a `.sgn` stage is a name: the checker proves headroom, latency, resolution and
reachability, but nothing renders. The paper's grammar already allows
`stage ident := expr`; that expression becomes a real operator.

```sgn
floor 0.01
medium air { ceiling: -1.0 }

species reese {
  source { operators: 2, ratio: 1.0#0.01, index: 3.5#0.1 }
  motion { rate: 0.35#0.01, depth: 0.8#0.01 }
}

-- a construct takes its input from a track (audio) or a MIDI clip
construct lead from track(top-synth) into new {
  stage follow := follow(pitch, envelope)          -- audio -> pitch + level
  stage voice  := species(reese)                    -- resynthesised by the species
  stage cut    := filter(low, cutoff: 1800#10, q: 2.0#0.01)
  stage dirt   := drive(amount: 0.3#0.01) gain -2.0
  stage space  := delay(beats: 0.75, feedback: 0.35#0.01, mix: 0.2#0.01)

  set cut.cutoff 1200#10 at bar 50.25             -- a pad take, as code

  target {                                          -- measured after the render
    centroid    <= 2500.0#10.77
    correlation >= 0.70#0.01
  }
}

-- the pad: X and Y are parameters of the program, nothing else
pad lead {
  x -> cut.cutoff     from 200 to 8000 exp
  y -> dirt.amount    from 0 to 0.9
  touch -> space.mix  from 0 to 0.35
}
```

- **Operators** (one Rust crate, `sangoma-dsp`): `follow`, `species` (FM/saw/sine/noise
  voices driven by MIDI or by `follow`), `filter`, `drive`, `crush`, `ring`, `flanger`,
  `formant`, `delay`, `reverb`, `repeat`, `slice`, `width`, `pitch`. The ten pad programs
  of `kaoss.ts` become ten of these operators.
- **One implementation, two places.** The crate compiles to WebAssembly for the pad's
  AudioWorklet (live) and natively into the kernel (render), so a print is still what
  you heard, and a render of the `.sgn` sounds like the pad.
- **Pad input is Sangoma code.** A recorded take is written back as statements
  (`set cut.cutoff 1200#10 at bar 50.25 …`), visible in the file, editable, and
  replayable by the render. The pad stops having its own hidden programs.
- **Targets keep their meaning**: after the render the kernel measures them and reports
  met / missed per target, beside the source line.
- Single-track DAW: the construct's output replaces or joins its input track (`into`
  the track, or a new track), printed like a pad take today.

### The pad is the trackpad

Sangoma is played with a finger, not through the assistant. The whole trackpad surface
is the pad: where the finger rests is X and Y, finger down is `touch`, lifting it lets
go. The AI writes and edits programs; the hand plays them.

- **Absolute position, read by the kernel.** A browser only sees relative pointer
  movement, so it cannot tell where on the trackpad the finger is. The kernel reads the
  touchpad's contacts natively and streams them to the page over the existing local
  socket; the page feeds them to the pad worklet. On Windows that is Raw Input from the
  Precision Touchpad (HID digitizer: contact id, tip switch, X, Y); on macOS the
  multitouch framework. Both stay on the machine.
- **Pad mode.** Entering it (a key, or a click on the pad) takes pointer lock, so the
  finger stops moving the cursor or clicking the UI; Esc leaves. The pad view shows the
  finger, the two parameters being driven and their values.
- **Two fingers.** The second contact is a second gesture the `pad` block may bind, for
  example `second.y -> space.feedback`, or hold (the section hold in machtig).
- **Without a precision touchpad** (a mouse, or the macOS reader unavailable), pad mode
  falls back to relative movement under pointer lock, with the button held as `touch`.
  The pad view says which mode it is in.
- **Takes** are written back as code exactly as above: the finger's path becomes
  `set` statements at the resolution the `pad` block declares.

## Phase 3: machtig, live mixes

Same studio, a second kind of project: a **set**. Where a song project has stems, a set
has **whole tracks** (finished masters), each analysed on import into what a master
track carries: tempo and beat grid, key, and **markers** (intro, build, drop 1a, drop 1b,
break, outro…), found by novelty on the full mix and editable by hand.

```mix
set "friday"
tempo 174

deck a = "Sprech Funk (remix).wav"        -- markers: intro, build, drop1a, drop1b, ...
deck b = "Next Track.wav"

-- what the AI writes for: "bring B in over the end of A's first drop, bass swap at the break"
at a.drop1b.end - 16 bars {
  b: start at b.intro, sync a
  b.low: -inf to 0 dB over 16 bars, swap with a.low at a.break
  a.high: 0 to -6 dB over 8 bars
}

-- the pad on deck a, at a marker: hold the section, then Sangoma, then the effect
at a.drop2 {
  a: hold a.drop2 for 4 bars                 -- 1. stay inside the marked section
  a: sangoma "pads/stab.sgn"                 -- 2. the synthesizer
  a: pad repeat x 0.6 y 0.3 while touched    -- 3. the effect
}
```

- **Prompt at a marker**: you point at a marker (or a span between two), type what you
  want; the AI gets the set, the markers around it and the language reference, and
  answers with `.mix` text only. The checker refuses what is impossible (a swap after
  the deck has ended, a hold longer than the section, a tempo sync beyond ±8 %…) with a
  remedy, as the other languages do.
- **Graph**: each deck's controls (gain, low/mid/high, filter, tempo, position, hold,
  pad, sangoma parameters) are channels on runtime-graph nodes; an accepted program
  emits values with a time span; the mixer reads them. The record stays monotone.
- **Audio and MIDI**: the render plays the decks through the mixer offline (a whole set,
  or a loop around the marker you are working on); MIDI out sends the same values to a
  controller or another program.
- **Pad in machtig**: section hold → Sangoma → effect, as you described.

### One master, local instances

machtig is played by several people at once, each on their own computer with their own
installed studio. One instance is the **master** of a set; the others **join** it and
contribute changes to the live set from where they are.

- **What travels is code, not audio.** A contribution is `.mix` text (from a prompt or
  from a pad take). The joining instance checks it locally first, then proposes it to
  the master. The master checks it again against the set as it stands, and either
  accepts it, giving it the next position in the set's record, or refuses it with a
  remedy that goes back to whoever proposed it.
- **One record, one order.** The master's record is the set: append-only, each entry
  carrying who proposed it, the text and the set time it acts at. Every instance
  replays the same accepted entries in the same order onto its own runtime graph and
  renders the same mix locally. Two friends who change the same control resolve by the
  record's order; nothing is merged by hand.
- **Network delay is absorbed by the bar grid.** A change acts at a marker or a bar
  boundary in set time, never "now". Instances keep their set clock aligned to the
  master's (round-trip offset estimate, as NTP does). A proposal that would reach the
  others after its own start is refused with "next possible: bar N" as its remedy.
- **Pad from afar.** The player hears their own gesture at once; the master and the
  others apply it at its set time plus one beat of lookahead. The take enters the
  record like any other contribution.
- **Tracks are on every machine.** Each deck names its file by content hash. When a
  friend joins, the master offers the files their instance lacks; until a file is
  there, that friend's instance still follows the record and shows the deck as
  missing.
- **Reaching the master.** The studio API stays loopback-only. The master opens a
  separate peer endpoint that carries only proposals, the record and track files, and
  admits a friend by an invite code the master hands out (one per friend, revocable).
  Friends reach that endpoint over a private Tailscale network (decided 2026-12-06):
  no open port, encrypted, and the endpoint listens only on the master's Tailscale
  address. The same network works without it; a forwarded port is not supported.
- **The master is the room.** If the master leaves, the set stops for everyone; the
  record is on every machine, so any instance can be made the new master from it.

## Order of work

1. `sangoma-dsp` crate with the ten pad operators ported from `kaoss.ts` (wasm + native,
   tests that both give the same samples). **Done 2026-12-06**: the pad's worklet runs
   it; `tests/parity.mjs` (native = wasm bit for bit, and within 1e-9 of the original
   JavaScript, frozen in `tests/reference/`) and `tests/browser.mjs` (Chromium's
   AudioWorklet = native bit for bit) pass.
2. Grammar: `stage x := op(...)`, `construct … from track(…)/midi(…)`, `pad` block,
   `set … at …` lines. Checker rules for parameter ranges and resolutions. **Done
   2026-12-08**: the operators' parameters, units, ranges, defaults and resolutions are
   one table, `sangoma-dsp/src/catalogue.rs`; the checker reads it (`rule:param-range`,
   `rule:param-resolution`, `rule:param-known`, `rule:operator-known`,
   `rule:signal-kind` for audio vs pitch-and-level, `rule:stage-ref`, `rule:pad-*`,
   `rule:set-bar`), and so do the assistant's prompts. A filter's resonance is written
   as `q` (0.5..16), the unit the operator uses. The ten pad programs, written as ten
   constructs with pads over the ranges the pad sweeps, are accepted (a test).
   `follow`, `species`, `drive`, `width`, `pitch` and `formant` are checked but warn
   that they do not sound yet.
3. Render a construct in the kernel; pad worklet runs the wasm; takes saved as code.
   **Done 2026-12-09**: `sangoma-dsp/src/chain.rs` renders a construct's stages in
   series; `set` lines take effect at the next 128-frame block, as the worklet takes a
   change, and glide as the pad glides (in each parameter's own scale, from the
   catalogue: linear, log, or a jump for note values). Every operator has `on`
   (0..1), what touch drives. A construct `from track(id) bars A to B` prints into its
   track, `into track(…)`, or `into new`; Undo on the pad takes any of them back. The
   pad's Print now sends the take to the kernel, which writes it as
   `sangoma/takes/<track>-<n>.sgn` (one stage per program, one `set` line per change,
   values to six significant figures) and prints by rendering that file; a `.sgn`
   tab has Print. Measured against the live pad engine on the same take
   (`take.rs` tests): unrounded, all ten programs within 1e-6 of peak; as written,
   within -60 dB (-77 dB or identical) except crush (-34.5 dB: a crusher snaps to
   quantisation steps, so any change of depth moves some samples by a whole step).
   Targets are not measured after a render yet.
4. Trackpad: the kernel's touchpad reader (Windows first, then macOS), pad mode with
   pointer lock, the relative fallback.
   **Windows done 2026-12-09**: `daemon/src/touchpad/` registers for the Precision
   Touchpad (digitizer page 0x0D, usage 0x05) with Raw Input on a message-only window,
   in background mode so it reads while the studio window does not have focus. It
   parses reports with the device's own HID descriptor (`HidP_*`). A contact is a link
   collection with X, Y and tip. Frames are assembled across hybrid-mode reports, and
   contacts the device marks as not confident (a palm) are dropped. The reader runs
   only while someone listens: one second after the last subscriber leaves, it
   unregisters and its thread ends. The page gets the contacts from
   `/api/app/touchpad` (SSE, token-paired, loopback). Grab touchpad takes pointer
   lock and opens the stream. The playing finger is the pad; when it lifts, the next
   finger takes over, and only when the last one lifts is `touch` 0. With no reader
   (other platforms, or no precision touchpad) the pad stays relative and says so.
   `heihachi touchpad [--watch N]` shows the device and its frames. Measured on
   this machine: Synaptics, 5 contacts, X 0..1936, Y 0..1057, 96.8 × 52.8 mm; 210
   frames in 3 s. In a browser test with scripted contacts, X and Y
   land in the take as cutoff and q exactly (e.g. x 0.2 → 135.738 Hz). Not yet: the
   macOS reader; the second finger as its own gesture (it only takes over); Windows
   still takes three- and four-finger gestures for itself.
5. machtig: set project, track analysis (beats, key, markers), the `.mix` language and
   checker, the deck mixer render, the arrange view for a set, prompt → `.mix`.
6. Distributed sets: the peer endpoint and invites, the master's record, set clock,
   proposals and refusals, track transfer by hash.
7. MIDI out.
