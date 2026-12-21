# Culprate, "Ligo": what the reference measures

The reference for track 1 (dry drums) of the extended play (EP) *data catalogue : sleep of reason*. Everything here is measured from the file
`micro-kernel/web/public/Culprate - Ligo.mp3` (a lossy encode, 48 kHz stereo, 4:50), decoded once
by the studio. Nothing here was judged by ear. The scripts beside this file print every
number, and the last section says how to run them.

Loudness is given in loudness units relative to full scale (LUFS).

Hit names used below: **K** is the kick, **k** the low kick, **S** the snare. Sixteenths
are counted 1 to 16 in a bar.

## At a glance

| | |
|---|---|
| Tempo | 172 BPM (171.999 measured), steady to the end. A sixteenth is 87.2 ms, a bar 1395 ms |
| Grid | The kernel puts bar 1 at 0.648 s. The heavy drum hits start 17 ms before that grid |
| Form | 207 bars: intro 32, build 8, drop 64, build 36, drop 52, outro 15 |
| Drop loudness | −5.3 LUFS integrated over the first drop, loudness range 2.1 LU |
| Drop crest | 6.2 dB (sample peak over RMS) |
| Drop true peak | +2.1 dBTP, resolved to ±0.69 dB |
| Whole file | −6.9 LUFS integrated, 10.7 LU range |
| Sub | One partial near 44 Hz (F1 is 43.7 Hz). The key is not resolved |
| Low end | Mono: below 120 Hz the side signal is 30 dB under the mid |
| Drum timing | Both kicks sit on the grid within 1 ms. There is no swing |

## Form

Sections are the kernel's (`heihachi analyse`). Loudness is integrated over each section.

| Section | Bars | Starts | LUFS | Crest (dB) |
|---|---|---|---|---|
| intro a | 1–16 | 0:00.65 | −14.7 | 17.1 |
| intro b | 17–32 | 0:22.97 | −10.7 | 12.6 |
| build 1 | 33–40 | 0:45.30 | −15.2 | 17.1 |
| drop 1a | 41–84 | 0:56.46 | −5.4 | 5.9 |
| drop 1b | 85–104 | 1:57.86 | −5.3 | 6.3 |
| build 2 | 105–140 | 2:25.77 | −11.6 | 13.7 |
| drop 2 | 141–192 | 3:16.00 | −5.2 | 6.8 |
| outro | 193–207 | 4:28.56 | −14.2 | 17.0 |

The build thins to about −21 LUFS in bars 37–38, so the drop arrives 15 dB above its
quietest bars. Bar 141 is still quiet (−13.2 LUFS); the second drop's
weight starts at bar 145.

## The first drop, in blocks of eight bars

The drop does not play a two-step. It is written in four-bar phrases, and the kit is
brought in one drum at a time.

**Bars 41–48: kicks only.** There is no snare for eight bars.

```text
16th        1 . . . 5 . . . 9 . . . 13. . .
bars 1, 2   K . . . . . . . . K . . . k . .
bar 3       K . . . k . . k . . k . . k . .
bar 4       K . . . . . . . . . . . . . . .
```

- The three hits of a main bar are 9, 4 and 3 sixteenths apart (785, 349 and 262 ms).
- Bar 3 runs the low kick every 3 sixteenths (262 ms), four times, and the run lands on
  the next downbeat.
- Bar 4 is one kick and then silence. Bar 48 adds a light pickup on sixteenths 13 to 15.
- The block has 24 heavy hits in 8 bars: 3, 3, 5, 1, twice.

**Bars 49–56: more hits, same frame.** A bright heavy hit enters on sixteenth 7, a second
hit doubles the kick on sixteenth 9, and light hits fill sixteenths 2 to 4 and 13. Bar 52
is a fill of nine heavy hits; bar 56 thins out.

**Bars 57–72: variations and two thin spots.** Bars 57–58 and 71–72 drop almost
everything. Between them the hits move around from bar to bar.

**Bars 73–84: the full pattern.** The snare takes beats 2 and 4.

```text
16th        1 . . . 5 . . . 9 . . . 13. . .
bars 1, 2   K . . . S . . . . K . . S k . .
bar 3       K . . . k . . . . . K . . k . .
bar 4       K . . . S . . . . . K . S . . .
```

- The kick is on 1 and 10, not on 1 and 11. The low kick answers the second snare one
  sixteenth later, on 14.
- Bars 73 and 78 also have a bright heavy hit on beat 3, one sixteenth before the kick
  on 10.
- Bar 3 swaps the snares for low kicks, and bar 4 stops after the snare on 13 (bar 76).
- Light bright hits sit about 130 ms after each kick, and on sixteenths 6, 7 and 15.

The appendix has every bar of the drop as measured, on a 32nd grid.

## The kit

Levels are dB relative to full scale. "Over the bed" is the rise above the 40 ms before
the hit. Decay is the time from a band's peak down to −10, −20 and −30 dB.

### Kick (K)

One sample, used unchanged. Its third-octave spectrum is the same within 1 dB on the
downbeat, on sixteenth 10, and in bars 41–48 against bars 73–84.

| Band | Peak | Peak at | Over the bed | Decay to −10 / −20 / −30 dB |
|---|---|---|---|---|
| 120–300 Hz | −1.4 dB | +14 ms | +22 to +27 dB | 16 / 22–26 / 46 ms or more |
| 300 Hz–1 kHz | −8 dB | +4 ms | +18 to +34 dB | 8–13 / 56–111 / 83 ms or more |
| 1–5 kHz | −6.6 dB | +2 ms | +35 to +46 dB | 11–12 / 20–42 / 83 ms or more |
| 5–16 kHz | −15.7 dB | +2 ms | +33 to +53 dB | 7–12 / 14–39 / 39 ms (longer on the downbeats of bars 73–84, where light hits follow) |

- **The punch is at 100–160 Hz and lasts about 20 ms.** The strongest third-octave band
  of the first 50 ms is 125 Hz.
- **The body's pitch falls** from about 250 Hz at 5 ms through 185, 147, 117, 93, 75, 63
  and 55 Hz to 46 Hz at 90 ms, and stays there.
- **The sub makes room.** Below 60 Hz the level in the kick's first 50 ms is about 20 dB
  under the level just before it. The 40–120 Hz band reaches its peak 40 to 46 ms after
  the hit.
- The kick is mono below 300 Hz. Its side signal is strongest from 400 to 800 Hz.

### Low kick (k)

A different sample. Its first 50 ms are strongest from 63 to 100 Hz, with a second
bump at 250 Hz and a flat band from 800 Hz to 2 kHz.

| Band | Peak | Peak at | Decay to −10 / −20 dB |
|---|---|---|---|
| 40–120 Hz | −2.5 dB | +30 to +44 ms | 18–195 / 234 ms or more |
| 120–300 Hz | −8.5 dB | +11 ms | 48–50 / 53 ms or more |
| 300 Hz–1 kHz | −6.2 dB | +6 ms | 6–9 / 29–135 ms |
| 1–5 kHz | −7.5 dB | +5 to +11 ms | 2–14 / 15–28 ms |

Its body starts near 145 Hz and falls to 46 Hz in about 130 ms. The sub ducks under it
by 9 to 15 dB, less than under the kick.

### Snare (S)

Measured on beats 2 and 4 of bars 73–84 (18 hits).

| Band | Peak | Peak at | Over the bed | Decay to −10 / −20 / −30 dB |
|---|---|---|---|---|
| 300 Hz–1 kHz | −4.6 dB | +5 ms | +22 dB | 13 / 48 / 60 ms |
| 1–5 kHz | −9.6 dB | +2.5 ms | +24 dB | 12 / 55 / 63 ms |
| 5–16 kHz | −10.9 dB | +2.8 ms | +30 dB | 13 / 55 / 61 ms |

- **It is high and thin.** The body is at 630–800 Hz. From 160 to 250 Hz, where a snare
  usually has its weight, the level during the hit is at or below the bed.
- **It is over in 60 ms.** Every band above 300 Hz is 30 dB down within 63 ms.
- From 2 to 12.5 kHz its spectrum is flat within 4 dB.
- **Its top is wide.** Above 4 kHz the side signal is as strong as the mid. Below 1 kHz it
  is mono.
- The sub ducks under it by about 5 dB.

### Light bright hits

They rise only 5 to 7 dB over the bed. Their 5–16 kHz peak is −17 dB, 6 dB under the
snare's. They are measured to within about 10 ms, so their timing against the grid is
not resolved.

## What makes it dry

- **Between hits, the top is empty.** Just before the kick on sixteenth 10 in bars 73–84,
  every third-octave band from 2 to 16 kHz sits between −60 and −73 dB. During the snare
  the same bands are at −21 to −25 dB. That is 40 to 50 dB of space.
- **Nothing rings.** Above 1 kHz the snare is 20 dB down within 55 ms and the kick within
  42 ms. No tail is measured after either.
- **There is no steady hat line in the first drop.** The second drop has one: a bright
  onset on most eighths from bar 145.

## What makes it loud

- The median bar of the drop reads −5.1 LUFS with a crest of 5.5 dB. The loudest bar reads
  −3.6 LUFS, and the stop bars (44, 48, 56) fall to about −10 LUFS.
- **Every heavy hit reaches full scale.** Of the drop's samples, 3.3% are within 0.1 dB
  of full scale. The longest run at full scale is 2.6 ms. The file cannot say whether the
  master or the decode of the lossy file flattened them.
- **Most of the energy is sub.** Below 60 Hz holds half to 60% of a full bar's energy, and
  60–150 Hz another 17 to 28%. Loudness meters weight the sub down, so the −5 LUFS is
  reached with it, not because of it.
- The file's top octave is rolled off: the level falls 15 dB from 16 to 20 kHz.

## Stereo

| Band | Side against mid |
|---|---|
| below 120 Hz | −30 dB |
| 120–300 Hz | −13.5 dB |
| 300 Hz–1 kHz | −3.8 dB |
| 1–5 kHz | −3.5 dB |
| above 5 kHz | −4.7 dB |

Correlation over the drop is 0.88. It is 0.94 in the kicks-only block.

## The kernel's meters on three blocks

The table gives the channels a `.sgn` target binds to, read with `heihachi observe`.

| Channel | Drop 1a, bars 41–84 | Kicks only, 41–48 | Full pattern, 73–84 |
|---|---|---|---|
| `loudness.integrated` (LUFS) | −5.32 | −5.84 | −4.93 |
| `loudness.short_term_max` (LUFS) | −4.04 | −5.09 | −4.03 |
| `loudness.momentary_max` (LUFS) | −2.79 | −3.77 | −2.94 |
| `loudness.range` (LU) | 2.13 | 2.06 | 1.63 |
| `loudness.true_peak` (dBTP) | +2.06 | +0.70 | +2.06 |
| `level.crest` (dB) | 6.17 | 6.28 | 5.83 |
| `spectrum.centroid` (Hz) | 3680 | 3028 | 4269 |
| `spectrum.low_ratio` | 0.254 | 0.338 | 0.239 |
| `stereo.correlation` | 0.882 | 0.937 | 0.898 |

## What is not settled

- **The names are inferences.** "Kick", "low kick" and "snare" are read from each hit's
  spectrum and from where it falls in bars 73–84. The measurements stand without the names.
- **Ligo is not a drums track.** The kick is never heard without the sub that follows it,
  so the kick's own tail below 80 Hz cannot be separated from the bass.
- **Drop 1b and drop 2 are not decoded.** The hit sorter was set on the first drop's
  levels. On the second drop it labels most hits as bright onsets, so those grids are
  not given here.
- **The old kick marks are wrong.** The example `culprate-ligo` in the `sprechfunk-remix`
  project carries 232 hits marked "kick". In the first drop, 30 of its 34 marks are more
  than 20 ms from any heavy hit. Do not cut samples by those marks.
- The source is a lossy encode. Levels above 16 kHz and the exact peaks belong to the encode.

## Running the measurements

The scripts need Python with NumPy and SciPy. Each takes the decoded waveform audio file (WAV) as its
first argument; `-` means the studio's copy at
`Documents/Heihachi Studio/projects/sprechfunk-remix/examples/.decoded/culprate-ligo.wav`.

| Script | Prints | Kept output |
|---|---|---|
| `ligo_bars.py` | one row per bar, then one per section | `ligo_bars.txt`, `ligo_bars.json` |
| `ligo_pattern.py - 41 84` | the hits of those bars on a 32nd grid | `ligo_pattern_41_84.txt`, `ligo_onsets_41_84.json` |
| `ligo_kit.py` | each drum where it sits in the pattern (run `ligo_pattern.py` first) | `ligo_kit.txt`, `ligo_kit.json` |
| `ligo_hits.py - 41 84` | the pitch fall and decay of each hit kind, from averaged waveforms | none |
| `ligo_master.py - <folder>` | clipping, sub, bandwidth, stereo; writes the three blocks as WAV into the folder | none |

`ligo_common.py` holds the grid and the filters, and `ligo_onsets.py` finds the onsets.
Tempo, grid and sections come from `heihachi analyse`.

## Appendix: the first drop, bar by bar

A 32nd grid starting 17 ms before the kernel's grid, with `|` at each beat. `A` is the
kick, `B` the low kick, `C` the snare kind and `D` a heavy hit with highs only. Lighter
onsets: `b` is the sub returning, `h` is bright, `x` is anything else.

```text
 41 Ab.h....|........|..Ab.h..|..Bb.h..
 42 Ab.hx...|........|..Ab.h..|..Bb.hx.
 43 Ab.x....|B.hh..B.|bh..Bb.h|..Bb.h..
 44 Ab.h....|........|........|.....x..
 45 Ab.h....|........|..Ab.h..|..Bb.hx.
 46 Ab.h....|........|..Abhx..|..Bb.h..
 47 Abhx....|B.hh..B.|hh..Bb.h|..Bb.h..
 48 Ab.x....|........|........|x.x.h...
 49 Ab.hh.x.|....D...|A.Ab.hx.|x.Bb.hx.
 50 Ab.hh.x.|....C...|C.Ab.hx.|x.Bb..x.
 51 Ab.xh.x.|B.hhx.B.|bh..B.h.|x.B.h.x.
 52 Ab.hh.x.|....C...|D.C.C.D.|C.C.Dh..
 53 A.b.h.x.|....D...|..A.bhh.|x.B.xhh.
 54 Ab.hh.x.|....D...|D.A.bhx.|x.B.xhx.
 55 Abh.h.x.|B.xhx.B.|xhx.B.xh|x.B.xh.x
 56 A.b.hx..|x.x.....|x.x.....|x.x.h.x.
 57 Ax.h....|........|..Ab.h..|..x.h...
 58 xb.x....|b.....x.|..xb.x..|........
 59 Ab.h..C.|h...x.B.|b.x.h.hh|h.h.h.x.
 60 Ab.h..C.|C...C...|C..D..D.|C.D.Dx..
 61 Ah.x..x.|h...x...|x.hh..x.|C.Bbx...
 62 hb....x.|C...x...|x.hb....|C.Bb....
 63 Ab.x....|C.....B.|b...hh.h|h.B..h..
 64 Ab.hx...|h...h.x.|x...x...|h.D.....
 65 Ahhhh.x.|h.x.D.x.|D.A.....|C.B.b.h.
 66 xb.x..x.|C.x.h...|x.Abh...|h..bh...
 67 Ab.h....|B.hhh.h.|b...Bb..|h.Bbh...
 68 Ab.hh...|C.......|.D......|Cx.xxxxx
 69 Ab.x....|Ch....xb|h.....h.|hh....x.
 70 hb.x....|Ch...h.b|x.....x.|h.....x.
 71 x.b.....|x...h..h|..h...h.|h...h...
 72 h......h|........|h...x.x.|h.x.xxx.
 73 Ab.h..x.|C.h.h..x|D.Abh.x.|C.Bbh...
 74 Ab.h....|C.h.h...|h.Abh...|C.Bbh...
 75 Abhx....|B.h.h.h.|bhh.Ab.h|h.Bbh...
 76 Ab.h....|C.x.....|....A...|C.......
 77 Ab.hx...|C.h.h...|h.Abh...|C.Bbh...
 78 Ab.x....|C.h.D...|D.Abh.x.|C.Bbh...
 79 A..hh.h.|B..hh.B.|..h.A..h|h.h..h..
 80 Ab.h..x.|C.x.x...|....x.x.|C.D.....
 81 Ab......|C.......|..Abh.x.|C.Bbh.h.
 82 Ab.h..C.|C...D...|C.Abh.x.|C.Bbh.h.
 83 Abhx..x.|B.h.h.h.|b.h.A.h.|h.Bbh.x.
 84 Ab.hh.x.|C.h.D..x|A.h.A...|C.......
```

Offsets from that grid in bars 73–84 follow. No kick is more than 0.7 ms away. The low
kick on sixteenth 14 has a median of −0.7 ms. The snare's onsets read 0 to 10 ms after
the grid (median +5 ms). A noise burst has a softer start than a kick, so the
measurement cannot say whether the snare is placed late.
