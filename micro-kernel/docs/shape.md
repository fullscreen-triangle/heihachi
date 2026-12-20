# Shape and ribbons

Two things for working on one selected item. The Shape tab draws the item as a
solid and lets you work its chain of inserts as cuts on that solid. The ribbons
join the item to everything it has to do with in the other columns.

Both start from the same act. Click something and it is the selection.

## The selection

Any of these can be selected, in whichever column it shows:

| Thing | Where you click it |
|---|---|
| A track | Its lane or head in Arrange, its strip in Mixer, a line that names it in an open script |
| A bus, the master | Its strip in Mixer, the master head in Arrange |
| A file of the project | Its row in the Explorer, its tab |
| A sample of the library | Its row in Samples |
| A slot, a plan | Its card in Profile, its line in `track.profile` |
| A section | Its span on the ruler in Arrange |

The status bar shows what is selected and how many links it has. Esc clears it.

## Ribbons

A ribbon runs from the selected item to each place, in another column, where
something linked to it is drawn. Each carries a few words that say why the two
belong together.

The kernel reads the links off the project each time; none are stored:

| Link | Read from |
|---|---|
| A track feeds its bus, a bus feeds the master | The session |
| A track plays a file | The session |
| A script changes, makes or moves a strip; writes a sample; cuts it from a file | The project's edit scripts, marked `ran` or `not run` by the journal |
| A sample was cut from a file | A script that holds one of each |
| The profile declares a slot; a slot has a plan; a plan names tracks, buses and files | `track.profile` |
| A plan ran as a script; a slot is filled by a track | The profile's states ([profile.md](profile.md)) |
| A slot lies in a section | The slot's bars and the song's sections |
| A plan file, a sketch or a Sangoma file names a strip or reads a file | Their text |
| A bounce is a render of a strip | The two newest render reports |

What a ribbon cannot reach is not hidden from you:

- An item in the same column as the selection gets a dashed outline and no ribbon.
- A file inside a closed folder is reached at the folder, with a dashed ribbon.
- A line scrolled out of the editor is reached at the edge it is past.
- Anything linked that shows nowhere is counted in the status bar as
  `not in view`, and the tooltip there lists every link with its reason.

Click the status-bar item to turn the ribbons off and on. The outlines stay.

From a terminal, `heihachi links <project> [thing]` prints the same links.

## The Shape tab

Press **D**, or the Shape button in the activity bar. The tab draws the selection
and follows it while it is open.

| Selected | Drawn |
|---|---|
| A track | The track after its own inserts and fader |
| A bus | What feeds the bus, after the bus's inserts and fader |
| The master | The mix as it is heard now |
| A slot with `where`, a section | The master over those bars |
| A library sample | The sample as it would sound on a track of its own |

A track or a bus is drawn whatever is muted or soloed elsewhere. Without bars it is
drawn over the first four bars it sounds in. Point at bars in Arrange to draw those
instead. A stretch is at most 32 seconds.

### What the solid shows

Three measurements of the stretch, on one level scale in dBFS:

- **The surface.** Time runs left to right, frequency from low at the back to high
  at the front, level is height. Each cell is the peak of one band in one slice of
  time. There are six bands to the octave from 25 Hz to 16 kHz.
- **The back wall.** The envelope: each slice's sample peak, and under it the
  slice's RMS (root mean square) level.
- **The side wall.** The spectrum: each band's highest level over the stretch.

A band is read through a filter with unity gain at its centre. A tone at -6 dBFS
therefore stands at -6 on the surface, on the envelope and on the spectrum.

Under the picture are the peak, the RMS, the crest, and how long the sound stays
within 20 dB of its peak. For a single hit the last one is its length.

Drag the empty space to turn the solid; double-click to turn it back. Hover the
surface to read a cell.

### Cuts

Each insert of the strip is a handle on the solid.

| Insert | On the solid | Drag |
|---|---|---|
| Clipper | A level plane the envelope bends under; a dotted line on the back wall where the bend starts | Up and down: `ceiling_db` |
| Limiter | A level plane no sample passes | Up and down: `ceiling_db` |
| Compressor | A level plane the sound is pushed back to | Up and down: `threshold_db` |
| EQ, low cut and high cut | Walls across frequency; the floor behind them is shaded | Along frequency: `hp_hz`, `lp_hz`. Dragged to the end, the cut is off |
| EQ, low, mid and high | Knobs on the EQ's curve, on the side wall | Up and down for gain, along frequency for where |
| A library sample's start and end | Walls across time | Along time. A loop fitted to bars keeps its length and has none |

Saturate, width, delay and reverb have no handle. Add them from `+ other…` and set
their numbers in the chain list. Every insert's other numbers are there too.

The buttons under the chain add a cut that already cuts: a new clipper starts
3 dB under the peak, a new compressor 12 dB under it.

### What is drawn after a cut

Each time a cut moves, the kernel does three things:

1. It writes the edit lines that turn the strip's chain into the one you made.
2. It runs them on a copy of the session and renders the strip through the result.
3. It measures that and sends back both shapes.

So the solid after a cut is the kernel's own rendering, measured. It is never a
picture of the gesture. The walls show both sides, dashed as it is and solid as
cut. The surface shows the cut side, with what the cut took away turned cold.
**B** switches the surface to the other side.

**As it is** and **Cut** play the two sides, looped. Space plays the side shown.

### What the lines become

The lines are shown under the chain, as the kernel wrote them:

```text
track kick: set insert 0 hp_hz 45
track kick: insert clip ceiling_db -6 knee_db 2
```

Nothing has changed in the session at this point. There are two ways on:

- **Run as an edit** runs them as one edit script ([edits.md](edits.md)), recorded
  in the journal and undone like any other.
- **Plan** keeps them as a plan under a slot of the profile, with the measured
  peak and crest as its note. It is a task: hear it next to the slot's other
  plans, and fill it when you choose.

A library sample has no bars of its own, so it can only be planned. Its plan holds
the lines that place it over the slot's bars, cut as you cut it, then its chain.

Kept inserts stay in their order and new ones go after them. To move an insert,
take it out and add it again.

## From a terminal

```text
heihachi shape <project> track:kick
heihachi shape <project> track:kick --insert "clip ceiling_db -6 knee_db 2"
heihachi shape <project> master --from 12.5 --to 18 --json
```

It prints the numbers as they are and through the inserts, and the lines. It
changes nothing.

## What it does not do

- It works on the built-in inserts. A CLAP (CLever Audio Plug-in) plugin is not
  a session insert, so it has no handle here.
- A cut holds for the whole strip, wherever the strip sounds. A change that holds
  only in some bars is a windowed change in a `.plan` file, not a cut here.
- A note pattern has no shape of its own. An instrument track is drawn as the
  audio it renders to.
