# Edit scripts (`.edit`)

A song project's `session.json` changes only by running an edit script, whichever
source the change comes from:

- the assistant writes a script (`write_edit`), and the user approves it;
- the mixer, the arrangement and the examples write one line per gesture into the
  current `edits/NNNN-by-hand.edit`;
- a script written in the editor runs with **Run edit** (Ctrl+Enter).

The kernel runs a script on a copy of the session. It keeps the result only if every
line ran, then records the run in `edits/journal.json`. The session as it was before the
first edit is kept in `edits/base.json`. Running the journal again from that base
rebuilds the session byte for byte (`POST /api/app/edits/replay` checks this). Undo
(Ctrl+Z in the arrangement) takes back the last run. Its lines stay in the script,
marked `-- undone:`, and the session is rebuilt by replay. Redo (Ctrl+Y or
Ctrl+Shift+Z) runs again what the last undo took back: the mark is removed and the
lines run on the session as it is. Several undos are redone in the reverse order. A
new edit after an undo ends what can be redone, and the undone lines stay in the
script as comments.

The scripts are the saved state. Audio is what they sound like: the studio computes
it for the bars that play and keeps it in memory. No audio file is written when a clip
is selected, moved or deleted, or when the song or a loop plays. A render (F5) is a
bounce made on request, measured and kept in the project's bounces folder.

The kernel also changes the session as a whole when it imports stems, arranges the
song, prints a take or sets the reference. Each such change is kept in the journal
as a snapshot (`edits/NNNN-<what>.json`), and replay goes on from there. The same
happens when `session.json` was edited on disk. A script that has run cannot be
rewritten; write a new one.

## Lines

`--` starts a comment, and `;` separates several changes on one line.

```text
edit bass up in the second drop

track bass: gain = -2; insert eq low_hz 80 low_db 3
bus drums: gain +1.5; set insert 0 ratio 4
master: insert limiter ceiling_db -1

clip bass at bar 33: move to bar 49
clip bass at bar 49: end at bar 57; copy to bar 65 times 2
clip drums at 1:02.5: split at bar 37; delete
clips hats: add length 1 beat at bar 9 every 2 beats until bar 17

sample stab = reference bar 33 to bar 33.5 fade 4ms
sample kick = example drum-break hit kick 1
sample pad = file "C:/audio/pad.flac" 0:04 to 0:12 gain -3
slice break = example drum-break 0:12 to 0:16 by hits
track stabs = sample stab bus fx at bar 41, bar 45
```

### Strips: `track <id>:`, `bus <id>:`, `master:`

| Change | Meaning |
|---|---|
| `gain = -2` / `gain +1.5` | set the gain, or change it by that much (dB) |
| `pan = 0.3` / `pan -0.1` | set the pan, or move it (-1 left .. 1 right) |
| `mute`, `unmute`, `solo`, `unsolo` | |
| `insert <effect> <param> <value>... [at <slot>]` | add an insert (at the end, or at a slot counted from 0) |
| `replace insert <n> with <effect> ...` | |
| `set insert <n> <param> <value>...` | change some parameters of an insert |
| `remove insert <n>` | |
| `bus <id>` | route a track to a bus |
| `remove` | remove a track |

The effects and their parameters are those of the mixer: eq, compressor (with
`sidechain [kick, snare]`), saturate, delay, reverb, width, limiter, clip. A
parameter that is not written takes its default.

### Clips: `clip <track> at <moment>:`

A clip is named by its track and any moment at which it plays. A track with no
clips plays its whole stem once. It is cut into clips at its first clip edit.

| Change | Meaning |
|---|---|
| `move to <moment>` / `move by <±length>` | |
| `start at <moment>` / `end at <moment>` / `length <length>` | trim, within the stem |
| `copy to <moment> [times <n>]` | copies placed end to end |
| `split at <moment>` | |
| `delete` | |

`clips <track>: add [source <time or frame N>] [length <length>] at <moment>[, ...] [every <length> until <moment>]`
places new clips that read the track's own file.

A clip placed over others replaces them where they overlap, as in a digital audio workstation.

### Samples

| Line | Cuts from |
|---|---|
| `sample <name> = reference <from> to <to>` | the project's reference, in song time (bars work) |
| `sample <name> = example <slug> <from> to <to>` | an example in `examples/`, in its own time |
| `sample <name> = file "<path>" <from> to <to>` | any audio file (WAV, MP3, FLAC, OGG, M4A) |
| `sample <name> = example <slug> hit <label> <n> [length <length>]` | the n-th marked hit, up to the next hit |
| `slice <name> = <source> <from> to <to> by hits [<label>]` | at the marked hits, or at the onsets found when none are marked |
| `slice <name> = <source> <from> to <to> every <length>` | at even steps |

A sample line may end with `fade <ms>` (default 2 ms in and out) and `gain <dB>`.
Samples are written to `samples/<name>.wav` as 32-bit float stereo at the session's
rate. A source at another rate is resampled with a windowed sinc. The same line
always writes the same bytes. Slices are named `<name>-1`, `<name>-2`, and so on.

`track <id> = sample <name> [bus <id>] at <moment>[, <moment>...]` makes a track that
plays the sample. Its bus is `samples` (made when missing) unless another is given.

### The song

| Line | Sets |
|---|---|
| `key = F minor` | the song's key, which samples are tuned to; `key = none` takes it off |
| `loop = bars 1-16` | the bars Play goes round; `loop = bar 5` is one bar, `loop = none` takes it off |

The loop says how the song is played while it is worked on. A render is the whole
song either way.

### Moments and lengths

- **Moments**: `bar N` is where bar N starts, counted from 1. Decimals are allowed:
  `bar 33.5` is halfway through bar 33, and `bar 33 to bar 34` is one bar. A moment
  can also be written as `m:ss.s`, `<n>s` or `frame N`.
- **Lengths**: `2 bars`, `1 beat`, `0.5s`, `20ms`, `<n> frames`.
- In an example or a file, times are the file's own (seconds or `m:ss.s`), not bars.

## In the studio

- **Arrangement**:
  - with a `loop` line in the song, **Space** goes round those bars, from the playhead
    when it is inside them. The menu on the bar numbers sets the loop or takes it off;
  - while the song plays, the bar it is in is lit, one bar after another. The line at
    the playhead is shown while the song is stopped;
  - drag across the bar numbers to loop those bars, with the session as it is (**L** stops it);
  - a right-click opens a menu for what is under the mouse. On a clip: copy, cut,
    paste, duplicate, split, delete, loop its bars, hear its track alone, mute or solo
    its track. On an empty part of a lane: paste there. On a track's name: mute, solo,
    remove the track. On the bar numbers: play or loop from there. Every menu ends with
    Undo and Redo;
  - **M** and **S** on a track write `mute` and `solo` lines, and are heard at once
    while the song or a loop plays;
  - drag a clip to move it (snapped to the beat, Shift: free, Ctrl: copy);
  - drag its edges to trim it;
  - **S** splits the selected clip at the playhead, **Delete** deletes it. The menu's
    Split cuts where the mouse is, on the beat when the beat is inside the clip;
  - **Ctrl+C / Ctrl+X / Ctrl+V** copy or cut it and paste it at the playhead on the
    same track. The menu's Paste puts it where the mouse is;
  - **Ctrl+D** repeats it after itself;
  - **Ctrl+Z** undoes the last edit, **Ctrl+Y** (or **Ctrl+Shift+Z**) redoes it. Undo
    and Redo are also buttons above the lanes;
  - a click on a clip while the song plays selects it and leaves the song playing;
  - drag across the reference lane, then **Make sample**, to cut that span into a
    sample on a new track.
- **Samples**:
  - while the song or its loop plays, a sample you move onto is heard in time with it:
    a loop from where the song is in it, a one-shot on the next 16th;
  - **A** keeps it playing in the sketch, in time with the song, while you go on
    through the list;
  - **P** writes it into the arrangement at the playhead, as a `sample` line and a
    `track` line.
- **Examples**:
  - **Make samples…** on a region cuts it whole, or slices it by its hits or by
    beats;
  - **Sample this hit** on a selected hit cuts that hit.
- **Explorer**: the scissors button starts a new edit script.
