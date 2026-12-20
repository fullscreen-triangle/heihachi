# The profile: a track as slots to fill

A track is not cut into parts that get ticked off. It has a profile: a list of
slots, each something the track needs, said in your words. Work on the track is
filling slots.

The profile is one text file in the project, `track.profile`. The studio shows it
in the Profile tab, which a project with a profile opens on.

## The file

```text
-- comments start with two dashes
profile dry drums

slot kick
  where bars 41-48
  wants drums kick
  note the punch at 100-160 Hz, gone in 20 ms

  plan sub layer
    note longer tail than the first one
    sample k2 = file "C:/samples/Kick_07.wav" 0s to 0.4s
    track k2 = sample k2 bus drums at bar 41, bar 41.5625

slot the answer to the snare
  note something low a sixteenth after it; not decided what
```

A slot has a name and any of these lines:

| Line | Meaning |
|---|---|
| `where bars 41-48` | The bars the slot is about. Also `where bar 41 to bar 48` or `where 0:57 to 1:08`. |
| `wants drums kick` | Family and part, in the words that describe samples in the library. |
| `note <words>` | Anything else. A slot can be only a note. |

A plan sits under a slot. It is a use of samples that is not in the session yet:
a name, notes, and lines of an edit script ([edits.md](edits.md)). A plan with no
lines is a plan in words, to be written out later.

Indentation is for the eye. Names are a few words, at most 60 characters, without
quotes or colons.

## States are read, never written

Nothing in the file says that a slot is filled. The kernel reads it off the
project each time the profile is shown.

A plan is in one of five states:

| State | When |
|---|---|
| `words` | It has no edit lines. |
| `written` | Its lines read as an edit script. |
| `refused` | They do not, or a file they name is missing, or a track they make already exists. The reason is shown. |
| `heard` | The last audition of the slot rendered exactly these lines. Its meters are kept with the plan. |
| `ran` | The edit journal holds a script with exactly these lines. |

A slot is in one of four states:

| State | When |
|---|---|
| `open` | It has no plan. |
| `planned` | It has plans, and none has run. |
| `filled` | A plan of it ran, and the tracks that plan names sound in the slot's bars. |
| `outside` | A plan of it ran, but nothing it names sounds in the slot's bars. |

Undo the script and the slot is `planned` again. Change a plan's lines after it
ran and they are another plan, which has not run.

## From a sample to a filled slot

1. **Listen off the track.** In Samples, move through the loops and one-shots.
   Each is heard at the song's tempo and in its key.
2. **Plan it.** Press `N` on a sample. Choose a slot, or name a new one and give
   its bars, type how you would use it, and press Enter. The studio writes a plan
   under that slot. Nothing is placed in the song.
3. **Hear it.** In Profile, `Hear` plays the slot's bars as they are, then once
   under each plan that has lines and has not run. Each pass is measured.
4. **Fill it.** `Fill` runs one plan as an edit script. The script is recorded in
   the journal like every other change, and the last one can be undone.

The lines `N` writes are the lines `P` would run. A loop comes round again until
the slot's bars end. A one-shot sounds once, at their start. Edit the lines in
`track.profile` to move its hits, or ask the assistant for another plan next to
it.

A plan can also come from the Shape tab ([shape.md](shape.md)). There you cut a
sample or a strip as a solid, and `Plan` keeps the lines of the cut under a slot,
with the peak and crest measured before and after as its note.

## What is checked

The file is checked as it is read, and each problem has a remedy.

- Two slots with the same `where` and the same `wants` are one slot under two
  names. The checker warns about the second.
- A word after `wants` that does not describe samples is a warning. The words are
  `drums`, `bass`, `synth`, `keys`, `guitar`, `vocal`, `fx`; `kick`, `snare`,
  `hat`, `clap`, `top`, `full`, `perc`, `cymbal`, `lead`, `pad`, `chord`,
  `pluck`; `loop` and `one-shot`.
- A line under a plan must be one statement of an edit script.
- Two plans that may both run must not use the same sample or track name.

## Edit lines in a plan's pass

A slot's audition is an ordinary `.plan`. A pass can hold lines of an edit
script, each written `edit <statement>`:

```text
plan slot kick
range bars 41-48

pass as it is
  play 2

pass sub layer
  edit sample k2 = file "C:/samples/Kick_07.wav" 0s to 0.4s
  edit track k2 = sample k2 bus drums at bar 41, bar 41.5625
  k2: gain -3
  play 2
```

The statements run on a copy of the session, for that pass only. The samples they
cut go to a scratch folder and are removed after the render. A track the pass
made can be the target of its changes. `keep` carries the edit lines to the next
pass with the changes.

## The assistant

The assistant reads the profile with `get_profile`. It proposes work with
`plan_slot`, which writes a plan under a slot and changes nothing else.
`hear_slot` plays a slot under its plans and returns each pass's meters.
`fill_slot` runs one plan. `plan_slot` and `fill_slot` wait for your approval.

## Without the studio

```text
heihachi profile <project folder>
heihachi profile <project folder> --json
heihachi plan <project folder> <file.plan>
```

The first two print the slots and plans with their states, and change nothing.
The third renders a plan's passes, edit lines included.
