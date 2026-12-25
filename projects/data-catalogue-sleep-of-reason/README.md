# data catalogue : sleep of reason

An extended play (EP) of two tracks, made in Heihachi Studio to show what the studio does.
Every change to a track is a line of an edit script that the kernel runs. The scripts are
the saved state of a track, and audio is only what they sound like. This folder keeps the
scripts and the measurements. It keeps no audio.

| Track | What it is | State |
|---|---|---|
| 1 | Dry, loud drums and their bass at 172 BPM, in F minor | The first drop as a 16-bar loop |
| 2 | Techno: the same idea, slower and dark | Not started |

## Track 1

The loop has two drums, a kick and a low kick, and nothing else. Their pattern is the
reference's own: the heavy hits of bars 41 to 56 of the record, as measured in
`reference/culprate-ligo.md`. Each drum is three samples layered (a body, a punch or a sub,
and a knock) and cut short so that it stays dry.

| Path | What it holds |
|---|---|
| `reference/culprate-ligo.md` | What the reference measures: tempo, form, the drum pattern bar by bar, loudness |
| `reference/*.py` | The scripts that print those numbers |
| `track1/drop1.py` | The loop as grids, one character per sixteenth. It prints the studio's `track.profile` |
| `track1/grids.txt` | The same grids, bar by bar |
| `track1/edits/` | A copy of the edit journal of the studio project `ep-dry-drums` |

`track1/edits/journal.json` lists the scripts in the order they ran, and `base.json` is the
empty session they started from. Lines that begin with `-- undone:` were taken back and do
not run. Scripts 0002 to 0009 are a first attempt with a pattern of its own; script 0012
removes it, and 0013 and 0014 build the loop from the reference. Script 0015 makes the
loop what the studio plays: `loop = bars 1-16`, so Play goes round those bars.

The scripts name their samples by absolute path, in the samples folder at the top of the
heihachi repository. The samples come from sample packs and are not in the repository, and neither is the
reference recording.
