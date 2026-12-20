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
  b.low: -inf, swap with a.low at a.break1   -- b's bass killed; the two swap at the break
  a.high: 0 to -6 over 8 bars
}

-- the pad on deck a, at a marker: hold the section, then Sangoma, then the effect
at a.drop2 {
  a: hold a.drop2 for 4 bars                 -- 1. stay inside the marked section
  a: sangoma "pads/stab.sgn"                 -- 2. the synthesizer
  a: pad repeat x 0.6 y 0.3 for 4 bars       -- 3. the effect
}
at a.drop2 + 4 bars {
  a: release                                 -- play on from where the loop is
}
```

(As first sketched, the bass line was a ramp *and* a swap; a swap exchanges the two
values as they stand just before it, so after a ramp to 0 dB both are 0 dB and the
swap does nothing. The classic move is the kill-and-swap above.)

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
  Friends reach that endpoint over the internet by the master studio's id (decided
  2026-12-09, replacing Tailscale, which asked every friend for an extra app and an
  account): each studio has an iroh endpoint, so the connection is QUIC, end-to-end
  encrypted and keyed by the studios' own keys. Studios connect directly when their
  routers allow it, and otherwise through n0's public relays, which pass the
  encrypted stream on without being able to read it. A tailnet or loopback address
  still works; a forwarded port is not supported.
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
   **Done 2026-12-09** (single machine; step 6 makes it shared).
   - *Set project* (`daemon/src/machtig/mod.rs`): `<home>/sets/<name>/` holds
     `set.json` (tracks by path, SHA-256, frames, rate, analysis), `set.mix` and
     `bounces/rNNNN.wav` with a `.json` beside each. Tracks are decoded once per open
     set and kept in memory; the set runs at 44.1 kHz. `.sgn` files a deck plays must
     lie inside the set's folder.
   - *Analysis* (`analysis.rs`, `heihachi analyse FILE… [--json]`): a log spectral-flux
     onset envelope; coarse tempo by autocorrelation over four beat multiples, folded
     into 100–200 BPM; fine tempo and beat phase from the envelope's Fourier
     components at the beat, its eighths and sixteenths (a ±1 % scan at 0.01 BPM, then
     golden section). Bar 1 is the downbeat where linear bar-to-bar change is largest
     inside the sounding span. Markers are peaks of novelty (4- and 8-bar windows)
     inside the sounding span, snapped to a 4-bar phrase grid, at least 8 bars apart,
     labelled intro/build/drop/break/outro by level and bass share and named as DJs
     do (`drop1`, its parts `drop1a`, `drop1b`; a group name means the whole span).
     Key by Krumhansl–Kessler chroma correlation, with its Camelot code. On real
     tracks: Sprech Funk 173.998 BPM (truth 174), Konflict 174.000, PHACE 171.999,
     Noisia 148.002, Benga 140.006; 2.6–3.7 s per track. Sprech Funk's sections land
     on the bars its levels change (drop 50, break 98, drop 114, outro 178). Markers,
     tempo and bar 1 can be corrected by hand; the track is then marked edited.
   - *The `.mix` language* (`daemon/src/lang/mix.rs`, reference given to the
     assistant verbatim): `set`, `tempo`, `deck x = "file"`, `at TIME { … }` with TIME
     `bar N` or `deck.marker[.end]` ± bars/beats, resolved against the decks as the
     blocks above have them playing. Statements: `start at m[, sync [deck]]` (at most
     ±8 % pitch), `stop`, `hold m for N bars` (N at most the section), `release`
     (seamless, from where the loop is), `sangoma "f.sgn" | off`,
     `pad PROGRAM x X y Y [for N bars] | off`, and
     `d.control: V [to W over N bars] [, swap with e.control at TIME]` for gain, low,
     mid, high (dB; `-inf` kills; at most +6) and filter (−1..1). 28 rules (3 of them
     warnings), each with a
     remedy (a swap after the other deck ended, a hold longer than its section, a
     marker the deck never reaches, a sync beyond 8 %…).
   - *Mixer* (`mixer.rs`): streams in 32768-frame chunks; 4-point Hermite reading
     (pitch and rate conversion in one); 3 ms fades at jumps and at the loop seam;
     a zero-phase 3-band isolator (Butterworth forward–backward at 250 Hz / 2.5 kHz,
     exactly transparent at 0 dB); a one-knob SVF filter; the pad's operators and
     Sangoma chains from `sangoma-dsp`; 5 ms control smoothing; a −1 dBFS limiter.
     A loop render takes 4 s of pre-roll so tails and effects are already running.
   - *Studio*: a Set tab (activity bar) with the track library (waveform, markers,
     tempo, key; Markers… to correct), the arrangement drawn from the checker's
     timeline (deck lanes, the track's markers where each deck plays them, holds,
     control curves, effects; click a marker or a bar to point at it), `set.mix` in
     Monaco checked as you type, Render set / Render bars A–B and play, and the
     prompt at the pointed marker: the assistant writes mix lines, the checker judges
     the set with them added (one retry with the refusals), Accept appends them.
   - Measured end to end (two real tracks, 174 and 172 BPM; the program above with
     a hold, a pad effect, a bass swap and a fade): the set checks; b is pitched by
     174/172 exactly; an 8-bar loop renders in 1.8 s and is the right length to the
     frame; the whole 6.5-minute set renders in 49 s (8× real time), peak −1.00 dBFS;
     the fade leaves −108 dB. Adding a track takes 10–15 s in the studio (decode,
     SHA-256, analysis), against 3–4 s for `heihachi analyse` on its own.
   - Not yet: runtime-graph channels (the mixer reads the checker's timeline
     directly; the record is the saved program); a section's targets measured after
     a render; tempo changes inside a set (`tempo` is one value).
6. Distributed sets: the peer endpoint and invites, the master's record, set clock,
   proposals and refusals, track transfer by hash.
   **Done 2026-12-09** (`daemon/src/machtig/live.rs`, the rules; `daemon/src/app/live.rs`,
   the endpoints; `web/src/studio/views/live.ts`, the panel and the live player).
   - *Record*: entries `tracks` (every track by hash, with the master's analysis, so
     nobody re-analyses), `file` (a `.sgn` a deck plays), `mix` (text appended to the
     program, with the bar it first acts at when the set was playing), `play` / `stop`
     (the set clock: bar B at master time T). The program is every `mix` text in order.
     A replica takes an entry only as the next one, and refuses a different entry at a
     position it holds. Kept as `live/record.json` in the set's folder on every machine.
   - *Hosting*: "Host this set" starts a record from the set as it stands and opens the
     peer endpoint on the machine's Tailscale address (found with `tailscale ip -4`),
     port 7790. An address outside 100.64.0.0/10 / fd7a:115c:a1e0::/48 (or loopback, for
     two studios on one machine) is refused. The endpoint carries only `/peer/join`,
     `/peer/clock`, `/peer/record` (long poll), `/peer/propose` and
     `/peer/track/<hash>`; the studio API stays on loopback. While hosted, set.mix is
     changed only by proposals, and a track's markers or tempo only while the set is
     stopped (they would move what already played); added tracks enter the record.
   - *Invites*: one per friend (`machtig://<address>/<set>/<code>`, 26 letters, about
     128 bits). The master keeps only hashes of codes and tokens. Joining trades the
     code for a token (joining again replaces it); revoking ends both.
   - *Joining*: the guest's studio fetches the record and the tracks it lacks (checked
     against their SHA-256), writes the set into `sets/<set>-from-<address>/`, keeps
     following by long poll, and re-measures its clock offset every 15 s (five round
     trips, the quickest counts, as NTP does). A restarted guest rejoins with its token.
     When the master ends the set, the guest's folder is an ordinary set (it can host
     it from the record).
   - *Proposals*: from the editor (lines added at the end of set.mix; Save proposes
     them) or from the prompt's Accept. The guest checks first against its copy, then
     the master judges against the set as it stands: it must check; it may not change
     the set's name or tempo; and while the clock runs it must act at least two bars
     after the present (2.8 s at 174 BPM: the time to travel and to render), or it is
     refused with "next possible: bar N". Refusals give the line in the proposal.
   - *Live play*: each studio renders two bars at a time (`/api/app/set/chunk`, with the
     4 s pre-roll), six bars ahead, and schedules them on the master's clock; an
     accepted change re-renders from the bar it acts at.
   - Measured with two studios on this machine (A hosting on its Tailscale address, B
     joined by invite; 44 checks): B fetched both tracks (74 MB) in 2.1 s; the clock
     offset came out 0 ms; the same bars render to the same bytes on A and B; A and B
     put the set's present within 0.001 bar of each other; a change for bar 3 at bar
     2.47 was refused with "next possible: bar 5", and at bar 5 accepted, after which
     B's page re-rendered from bar 5; a revoked invite shut B out (401) and could not
     join again. Not measured yet: two machines over a real tailnet.
   - Not yet: pad takes from afar (the pad plays song projects; in a set, `pad` is
     code); a guest sees a deck as missing while its track is still arriving (it waits
     for all tracks before writing the set); Windows asks once whether the studio may
     listen on the network (allow it, or friends cannot connect).
7. MIDI out: the set's values as MIDI, on the audio's clock.
   **Done 2026-12-09** (`daemon/src/machtig/midi.rs`, what is sent; `daemon/src/app/midi.rs`,
   the port and the timing; `web/src/studio/views/midi.ts`, the row in the Set tab).
   - *What*: a deck is a channel (the first deck on channel 1 by default, the next ones
     after it). Its controls are control changes: gain 7, high 16, mid 17, low 18,
     filter 19. dB runs linearly from -60 (value 0) to +6 (127), so 0 dB is 115 and
     -inf is 0; the filter runs from -1 (0) through open (64) to 1 (127). A ramp is
     sampled every 10 ms and sent only when the value changes. Note 60 is held while a
     deck plays and note 61 while it holds a loop. A section the deck reaches sends a
     note one beat long: intro 36, build 37, drop 38, break 39, outro 40, so lights can
     follow the drops; a held loop sends its section on each pass. The MIDI clock runs at
     the set's tempo (24 per beat), with song position, start or continue, and stop.
     Every number is in the map (`.heihachi/midi.json`), with switches for controls,
     notes and clock.
   - *When*: a thread owns the port and sends a planned queue on this machine's clock.
     The plan comes from the same timeline the mixer reads, so MIDI and audio cannot
     disagree. It plays from the live set's clock (hosting or following; a guest uses
     its measured offset), or, outside a live set, from the render the page plays (the
     page posts the bar and the time its first sample sounds). An accepted proposal or
     an edit re-plans from the present without a gap in the clock. Stop sends 0xFC and
     all notes off on the decks' channels.
   - *Preview*: `/api/app/midi/preview?from_bar&to_bar` lists what would be sent, by bar,
     without sending it.
   - Measured on the e2e set (two real tracks, 278 bars; 41 checks), sent to the
     Microsoft GS Wavetable Synth with notes off:
     - the preview gave 96 clocks per bar (26,688);
     - a's drop1 note fell on its marker bar;
     - the 8-bar hold was note 61 from bar 102 to 110;
     - the fade ended at value 0, and a.high 0 → -6 dB fell monotonically to 104;
     - b's low went to 0 at its start (bar 82) and back to 115 at the swap.
     - Played from the page, 222 messages went out in 3.0 s, against 210 clocks
       expected. After the stop only the stop itself went out.
     - Hosted live, a change at bar 7 was in the plan 0.6 s after it was accepted, and
       the clock went on through the re-plan.
   - Not yet: MIDI in (a controller moving the set's values would be a proposal, so it
     must act two bars ahead: fine for a fader that starts a ramp, not for scratching);
     a MIDI clock *from* another program; notes and CCs from Sangoma constructs.
     Timing is measured only as a count over seconds, not against a second device.
8. Friends: an installer for people who are not developers, and live sets over the
   internet.
   **Done 2026-12-09** (`daemon/src/app/p2p.rs`; the Live panel; the release workflow).
   - *Reaching each other*: every studio has an iroh endpoint (iroh 1.6, n0's address
     lookup and public relays). Its key is kept in `.heihachi/p2p.key`, so its id, and so
     its invites, survive restarts. "Host this set" now shares the set by that id with
     no address to fill in. An invite is `machtig://<studio id>/<set>/<code>`. The peer
     protocol is unchanged: HTTP/1.1, one request per QUIC stream. The host closes
     connections at once while it hosts nothing. An address (tailnet or loopback) still
     goes over TCP; a LAN or public IP is still refused.
   - *Tracks* now stream to a `.part` file and are hashed as they arrive. The guest's
     status shows "12.3 of 72.6 MB, 0.12 MB/s". A transfer that gets no data for 60 s is
     retried.
   - *Downloads*: the release workflow (`.github/workflows/studio-release.yml`, on a
     `studio-v*` tag) builds the Windows installer and the macOS disk image. It also
     adds copies without the version in their names, so these links always fetch the
     newest release:
     `https://github.com/fullscreen-triangle/heihachi/releases/latest/download/HeihachiStudio-windows-setup.exe`
     and `.../HeihachiStudio-macos.dmg`. A release starts as a draft; it is public only
     once published by hand.
   - Measured with two studios on this machine over iroh (41 checks; the TCP run still
     passes 44):
     - hosting took 1–9 s, the time to reach a relay;
     - over a direct path, B had both tracks (74 MB) in 6.1 s, with a clock offset of
       1 ms, and the bars rendered identically on A and B;
     - proposals, refusals ("next possible: bar 5"), re-rendering from the change's bar
       and revoking all behaved as over TCP;
     - with B forced through the relays (`HEIHACHI_P2P_RELAY_ONLY=1`), the round trip
       was 62–71 ms, the clock offset −2 to 5 ms, and tracks arrived at **0.12 MB/s**,
       about 10 minutes for a 72 MB WAV. n0's public relays are rate-limited, so homes
       whose routers refuse a direct path wait that long for WAVs (MP3s are about 10×
       smaller).
   - Not yet:
     - two real homes (the test ran on one machine);
     - our own relay (`iroh-relay` on a server we run) for faster relayed transfers;
     - guests bringing their own tracks (only the master adds tracks);
     - a click-to-join link (the invite is pasted);
     - telling friends when a new version is out.
9. Every change to a session is a script; clips are edited by hand; samples come from
   any reference.
   **Done 2026-12-19** (`daemon/src/daw/edit.rs`; the language is in `docs/edits.md`).
   - *Edit scripts*: `edits/*.edit` are the only way `session.json` changes. The
     assistant's `patch_session` is gone; its `write_edit` writes a script, which the
     kernel checks against a copy of the session, the user approves, and the kernel runs
     whole or not at all. The mixer's and the arrangement's gestures become one line
     each in `edits/NNNN-by-hand.edit`. `session.json` cannot be written as a file or
     with `PUT`, and a script that has run cannot be rewritten. `edits/journal.json`
     records each run (file, lines, their hash, the session's hash after). The kernel's
     own whole-session changes (import, arrange, a printed take, the reference) and a
     `session.json` edited on disk are kept as snapshots in the journal. Replaying from
     `edits/base.json` rebuilds the session byte for byte; undo comments the last run's
     lines out (`-- undone:`) and replays.
   - *Clips*: move, trim either edge, copy (`times n`), split, delete and add. A clip
     placed over others replaces them where they overlap. In the arrangement: drag
     (beat snap; Shift free; Ctrl copy), edges trim, S, Delete, Ctrl+C/V/D, Ctrl+Z.
   - *Samples*: from the project's reference (song time), an example, or any audio
     file; one range, a marked hit, or slices by hits (or onsets) or by steps. Written
     to `samples/<name>.wav` at the session's rate (windowed-sinc resampling), placed
     with `track <id> = sample <name> at …`. In the studio: a span of the reference lane,
     Make samples… on an example's region, Sample this hit.
   - Measured end to end (synthetic stems, a reference and a 44.1 kHz example; 40
     checks, real mouse and keys in Chromium): the mixer's patch and the arrangement's
     M became by-hand lines; a drag wrote `clip bass at bar 13: move to bar 15`, Ctrl+Z
     put it back, Delete, an edge drag (to 3 bars) and Ctrl+C/Ctrl+V at the playhead
     each became one line; a span of the reference lane became a 1-bar sample on its
     own track; a 1 s cut of the 44.1 kHz file is 48000 frames; a 4-per-second break
     sliced by onsets over 2 s gave 8 slices; after every gesture and an undo, replay
     reproduced the session. Unit tests check that a sample script writes the same bytes
     twice and that a tone keeps its level (within 1 %) through resampling.
   - Clips move only along their own track, by design: a clip is a part of its track's
     file.
   - Not yet: redo; placing slices from the studio (they are placed by a line or the assistant);
     a history view of the journal (the scripts are in the Explorer under `edits/`).
10. A sampler: listen through the sample folders quickly and tag them; hear them tuned to
    the project; play several loops together outside the arrangement; make an instrument of
    a one-shot and put Sangoma on it. Asked 2026-12-19. Built in four parts.
    **Part 1, the library, done 2026-12-19** (`daemon/src/daw/library.rs`,
    `daemon/src/app/library.rs`, `web/src/studio/views/library.ts`).
    - *Where*: one library for every project, in the studio's home (`library/`):
      the folders (`library.json`), one item per audio file (`index.json`), and the tags as
      append-only deposits (`tags.jsonl`: at, id, tag, on, by). Files are never copied; an
      item's id is `<folder name>/<path inside it>`, and audio is served only from inside a
      folder of the library.
    - *What a sample is*, from the least that suffices: tempo and key from the name
      (`LOA_125_F_Bass`, `L46_75_Gm_…`, `ZA2_110_A_min_…`), a one-shot's note with its
      octave (`VINTAGE_BASS_06_A#0` is MIDI 22); loop or one-shot, family (drums, bass,
      synth, keys, guitar, vocal, fx) and part (kick, snare, hat, clap, top, full, perc,
      lead, pad, chord…) from the folders, then the name's words. A loop's bars are kept
      only when its length agrees with the named tempo within 4 %. Capitals such as `BM_`
      or `FM8` are labels, not keys.
    - *Listening*: the Samples tab (activity bar). Arrow keys move through the list and
      play each sample at once (loops loop, one-shots play once), the next three already
      decoded; Space plays or stops, a click on the waveform plays from there. Level
      matching plays each at about -18 dBFS RMS, never past -1 dBFS peak. Filters: words,
      family, loops or one-shots, a tag (or untagged), a folder of the tree.
    - *Tags*: keys 1–9 toggle nine quick tags (double-click one to rename it); T types
      tags of your own. The assistant's `find_samples` searches by words, tags, family,
      part, kind and tempo (half and double count), tagged samples first, and returns each
      file's path for `sample n = file "…"` lines; `tag_samples` tags with the user's
      approval. The chat's context names the sample selected in Samples.
    - Measured on the user's folder (792 files: 351 loops, 441 one-shots): read in 1.4 s
      (2.7 s in a debug build); 350 of 351 loops have a tempo from the name, 338 with bars
      that agree, 342 files a key; nothing unreadable. In Chromium with real keys (19
      checks): a sample starts 19–30 ms after the arrow key (median 24 ms), loops keep
      playing past their end, keys 1, 3, 3 and T left exactly `keep` and `boom-bap` in four
      deposits, and the tag filter, folder tree and `find_samples` agree.

    **Part 2, tuned listening, done 2026-12-20** (`daemon/src/daw/tune.rs`).
    - *What a sample is tuned to*: the song's tempo, and its key: `key = F minor` (an edit
      line; the session keeps it), or until one is set, the key heard in the reference,
      offered in the Samples tab. A key is heard from a chroma (55 Hz–2 kHz) matched to the
      Krumhansl–Kessler profiles, and its mode is named only when its third is heard. Sprech
      Funk's master is heard as "F": the record is F minor, but its A♭ is only in the sub
      bass, under the kick, and in the full mix the two thirds are within 0.16 of the
      chroma's mean (named loops with a clear third: 0.5–3.4).
    - *The plan*, from the name first: tempo half, as is or double, whichever is nearest
      (a 120 BPM loop goes at 87, half of 174); the key's root moved at most six semitones,
      by way of the relative major or minor when both modes are known. Drum loops are cut
      at their hits and each hit placed again (`beats`), tonal loops go through a phase
      vocoder with locked phases (`tones`), one-shots are read faster or slower like a
      sampler (`repitch`, which changes their length).
    - *Edit lines say the same*: `sample n = file "<path>" 0s to 4s fit 4 bars pitch -4
      tones`. P in Samples writes that line and a track for it at the playhead.
    - Measured (release build, 33 checks in Chromium): a 120 BPM tone fills 4 bars at 174 to
      the frame and comes out at F (349.23 Hz); clicks at 150 land on the 8ths at 174
      within 0.42 ms at their own level; an A♯2 one-shot plays at F2 (87.31 Hz) and is longer
      by 2^(5/12). The first tuning of a loop takes 4–5 s for `beats` and 11–32 s for
      `tones` on 11–22 s loops; after that it is served from the cache in about 10 ms.
    **Part 3, the sketch, done 2026-12-20** (`daemon/src/daw/sketch.rs`,
    `web/src/studio/views/sketch.ts`).
    - A sketch is a file, `sketches/<name>.sketch`: `bars N`, and a part per line,
      `<name> = "<library id>" [gain dB] [pitch ±N] [as-is] [mute] [solo]`. A in Samples
      adds the selected loop; G plays every part together, tuned, each looping at its own
      length from one moment; the rows' M, S, T, gain and pitch write the line. A loop you
      audition while the sketch plays starts where the sketch is in it, so the bass is heard
      against the drums already chosen. To arrangement writes the parts that sound as
      samples and tracks at the playhead, as one edit script, each loop repeated over the
      sketch's length.
    - Measured: both parts start on the same clock tick; an audition and a re-tuned part
      come in within 1 ms of the sketch's phase.
    **Part 4, instruments, done 2026-12-20** (`sangoma-dsp/src/sampler.rs`,
    `web/src/studio/instrument.ts`).
    - A one-shot played at any note: a sampler (4-point Hermite, linear attack and release,
      16 voices, the oldest taken when all are busy), then, if the part says
      `through "sangoma/x.sgn"`, the stages of that file's first construct. The same Rust
      runs in an AudioWorklet (WebAssembly) while you play and in the kernel when it
      renders; notes act at the start of the 128-frame block they fall in, in both, and the
      sketch starts on such a block.
    - The root: from the name (`Keys_A3`), else heard (YIN after the attack; a noise hit
      has none). I in Samples adds the selected one-shot as an instrument and arms it.
    - In a sketch, `<name> = instrument "<id>" root C3 [attack ms] [release ms]
      [through "x.sgn"]` and `notes <name>: C4 - - . G4+C5:0.6 …`, one token per 16th (a
      note or chord starts, `.` lets go, `-` holds), looping at its own length. Armed, the
      letters play it (A W S E D F T G Y H U J K O L P from C; Z and X move the octave, C and
      V the velocity), as does a MIDI keyboard; Enter plays the sketch, Esc lets go. ●
      records what you play, quantised to 16ths, into the `notes` line, over what it had.
    - In an edit, `sample n = instrument file "<path>" [<range>] root C3 notes "C4 - - ."
      length 2 bars [attack 2ms] [release 150ms] [through "sangoma/x.sgn"] [gain -3]`; To
      arrangement writes that line for each instrument.
    - Measured (23 checks in Chromium): a 116.54 Hz tone with no note in its name is heard
      at A♯2 within a cent; key A at octave 4 sounds 261.6 Hz and H an octave up 880.0 Hz
      (the analyser on the worklet's output); a pattern starts on a 128-frame block; C5
      played on the third 16th while recording was written there, at its velocity, over the
      pattern it had. The kernel's print of `C4 - - . G4 - - .` measures 261.64 and 391.82
      Hz, one bar at 174 to the frame; through a 150 Hz low-pass construct the G4 is 16.7 dB
      down; replaying every script reproduces the session.
11. The profile: the track as slots to fill, and plans under them. Asked 2026-12-20. A
    track cannot be cut into units that are ticked off. The work is written as slots
    (what the track needs, in the user's words), and progress is the slots filled.
    Samples are heard off the track and planned for a place further down.
    **Done 2026-12-20** (`daemon/src/daw/profile.rs`, `daemon/src/app/profile.rs`,
    `web/src/studio/views/profile.ts`; the guide is `docs/profile.md`).
    - *The file*: `track.profile` in the project. A slot is `slot <name>` with any of
      `where bars A-B`, `wants <family> <part>` and `note <words>`. Under it,
      `plan <name>` holds notes and statements of an edit script that have not run.
    - *No state is written.* A plan ran when the edit journal holds a script with
      exactly its lines. A slot is filled when a plan of it ran and a track that plan
      names has a clip in the slot's bars. It is `outside` when the plan ran with no
      clip there. Before it runs, a plan is words (no lines), written, refused (with
      the reason) or heard. Heard means the last audition rendered exactly these
      lines; its meters stay with the plan. Undo takes a slot back to planned without
      touching the file.
    - *Plans take edit lines* (`daw/plan.rs`). A pass of a `.plan` holds
      `edit <statement>` lines, run on a copy of the session for that pass only. The
      samples they cut go to a scratch folder that is removed after the render. A
      slot's audition is such a plan: the bars as they are, then once under each plan
      not yet run.
    - *In the studio*: N in Samples writes the selected sample as a plan under a slot.
      Its lines are the lines P would run, placed over the slot's bars; a loop comes
      round until they end. The Profile tab shows slots and plans with their states.
      Hear plays the audition, and Fill runs one plan as an edit script. A project
      with a profile opens on it.
    - *What is checked*: two slots with the same bars and the same wants are one slot
      under two names. `wants` takes the library's families and parts. A line under a
      plan is one edit statement. The assistant has `get_profile`, `plan_slot`,
      `hear_slot` and `fill_slot`; `heihachi profile <project>` prints the same states.
    - Measured: 186 kernel tests, 6 of them new. The API was checked against a scratch
      home (debug build, 28 checks): an empty project at 172 BPM and three synthetic
      one-shots. It takes 19 ms to read the profile with 4 slots and 5 plans. An
      audition of 4 bars renders its 2 passes in 10.9 s: silent as they are (peak
      -144 dBFS), and at -1.2 dBFS under the plan. Nothing is in the project's samples folder or in
      the session until Fill, which writes one script under the title `kick: punch`.
      A plan placed outside its slot's bars leaves the slot `outside`. Undo takes a
      filled slot back to planned, and replaying every script gives the same profile.
      In Chromium (21 checks), a plan is in the file 23 to 72 ms after Enter in
      Samples and heard 4.5 to 6.1 s after Hear. After Fill the tab reads 1 of 2 slots
      filled.
12. Ribbons and the shape. Asked 2026-12-20. Ribbons join a selected item in one
    column with the other columns. A panel draws the selected item in three
    dimensions, so that a chain of inserts is worked on as geometry. The cuts become
    code and tasks.
    **Done 2026-12-20** (`daemon/src/daw/shape.rs`, `daemon/src/daw/links.rs`,
    `daemon/src/app/shape.rs`, `web/src/studio/views/shape.ts`,
    `web/src/studio/ribbons.ts`; the guide is `docs/shape.md`).
    - *One selection.* A click on anything a view draws selects it: a track, a bus,
      the master, a file, a library sample, a slot, a plan, a section. The same thing
      has one name in every column.
    - *Links are read, not stored* (`links::build`). They come from the session, the
      edit scripts with the journal, the profile, the plan, sketch and Sangoma files,
      and the two newest render reports. Each link says why it holds.
    - *Ribbons* run from the selection to each place a linked thing shows in another
      column. A file in a closed folder is reached at its folder and a line scrolled
      away at the editor's edge, both dashed. What shows nowhere is counted in the
      status bar.
    - *The shape* (`shape::analyse`). Three readings of a stretch on one level scale:
      a surface of time by frequency, the envelope, and the spectrum. A band is read
      through a band-pass with unity gain at its centre, so a tone stands at its own
      level on all three. The filters are warmed on the quarter second before the
      stretch. Without that, a stretch that starts inside a sound begins with a click
      in every band.
    - *Cuts.* A clipper, a limiter and a compressor are level planes. An equaliser's
      low cut and high cut are walls across frequency, and its bands are knobs on the
      spectrum. A library sample's start and end are walls across time. The page
      sends the chain it wants; `shape::chain_lines` writes the edit lines.
    - *What is drawn is measured.* The kernel runs the lines on a copy of the session,
      renders the strip (`render::render_tap`) and reads it again. The side as it is
      is kept between askings, so a drag renders only the cut side.
    - *Code and tasks.* Run as an edit runs the lines as one script. Plan keeps them
      as a plan under a slot of the profile, with the measured peak and crest as its
      note. A library sample can only be planned: it has no bars of its own.
    - `heihachi shape` and `heihachi links` print the same from a terminal. The
      assistant has `get_shape`, which measures and changes nothing.
    - Measured: 195 kernel tests pass, 9 of them new. The times below are the
      release build's, against a scratch home that holds a kick loop and a hat.

      | Asked | Time |
      |---|---|
      | 67 links | 67 ms |
      | A loop of 4.49 s as it is, 128 slices of 56 bands | 302 ms |
      | The same loop with a clipper, each asking | 503 to 588 ms |
      | A one-shot of 180 ms | 19 ms |
      | That one-shot cut to half and clipped | 24 ms |
      | Four bars of the master through an added limiter | 1036 ms |

    - Through the API (32 checks), a clipper plane at -7.2 dBFS takes the loop's peak
      from -1.22 dBFS to the plane. Its crest goes from 11.31 dB to 6.83 dB. The
      session holds no insert until the line runs. Undo takes it back, and replaying
      every script reproduces the session.
    - In Chromium (40 checks), dragging the plane 45 pixels down moves the ceiling
      from -4.2 dBFS to -12.2 dBFS, and the peak measured after sits at the plane.
    - A debug build is not a measure of speed: its clipper needs about 20 s for the
      same loop. Not exercised: `get_shape` through a live model.
