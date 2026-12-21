"""Track 1, the first drop as a 16-bar loop: writes `track.profile`.

The pattern is the reference's own (Culprate, Ligo, bars 41-56 of the record,
as measured in ../reference/culprate-ligo.md): a kick and a low kick, nothing
else. Bars 1-8 are the record's bars 41-48, bars 9-16 its bars 49-56, heavy
hits only. Each drum is three samples layered.

The loop is written here as grids, one character per sixteenth. This script
turns them into the lines of an edit script, grouped as plans under the slots
of a profile. Nothing here touches the session: the studio runs a plan when
it is filled.

    python drop1.py            print the profile
    python drop1.py --grids    print the loop bar by bar
    python drop1.py --clear    print the edit lines that take the first attempt out
"""
import sys

SAMPLES = "C:/Users/kunda/Documents/audio/heihachi/samples/One Shots"
FIRST, BARS = 1, 16

# Kick (K in the reference sheet) and low kick (k), as the record plays them.
#           1...5...9...13..      record bar
K = {
    1:  "x........x......",   # 41
    2:  "x........x......",   # 42
    3:  "x...............",   # 43: the low kick runs every third sixteenth
    4:  "x...............",   # 44: one kick, then nothing
    5:  "x........x......",   # 45
    6:  "x........x......",   # 46
    7:  "x...............",   # 47
    8:  "x...............",   # 48
    9:  "x.......xx......",   # 49: a second kick doubles the one on 10
    10: "x........x......",   # 50
    11: "x...............",   # 51
    12: "x...............",   # 52
    13: "x........x......",   # 53
    14: "x........x......",   # 54
    15: "x...............",   # 55
    16: "x...............",   # 56
}
LOW = {
    1:  ".............x..",
    2:  ".............x..",
    3:  "....x..x..x..x..",
    5:  ".............x..",
    6:  ".............x..",
    7:  "....x..x..x..x..",
    9:  ".............x..",
    10: ".............x..",
    11: "....x..x..x..x..",
    13: ".............x..",
    14: ".............x..",
    15: "....x..x..x..x..",
}

# The first attempt at this loop was a pattern of my own, with snares, hats
# and bass shots the reference does not have. These lines take it out.
CLEAR = [f"track {t}: remove" for t in ("kick", "kick-top", "low-kick", "snare", "snare-ring", "ghost", "hat", "tick", "rim", "bass-stab", "bass-hit")]

# Loudness: every track feeds the bus `samples`, which is clipped once (6 dB
# in); the master clips again (3 dB in) and holds the peak. Both chains were
# put on the strips by edits/0010 and are kept as they are. Measured on this
# loop: -6.7 LUFS, crest 8.4 dB, peak -0.3 dBFS. Per hit, the kick's crest
# over its first 60 ms is 2.6 dB (the reference's: 2.7) and the low kick's
# over 150 ms is 4.5 dB (the reference's: 4.4).
LOUDNESS = "the bus clip (6 dB in) and the master clip (3 dB in) and limiter are kept: -6.7 LUFS, crest 8.4 dB; per hit the kick's crest is 2.6 dB over 60 ms (reference 2.7), the low kick's 4.5 dB over 150 ms (reference 4.4)"


def moments(grid):
    """Every hit of a grid as a bar position, in order."""
    out = []
    for bar in sorted(grid):
        row = grid[bar]
        for i, c in enumerate(row):
            if c != ".":
                out.append(bar + i / len(row))
    return out


def say(m):
    return "bar " + f"{m:.5f}".rstrip("0").rstrip(".")


def placed(track, sample, grid, length=None):
    """A track playing `sample` at the grid's hits, one line of clips per bar."""
    ms = moments(grid)
    lines = [f"track {track} = sample {sample} at {say(ms[0])}"]
    if length:
        lines.append(f"clip {track} at {say(ms[0])}: length {length}")
    cut = f"length {length} " if length else ""
    for bar in sorted(grid):
        here = [m for m in ms[1:] if bar <= m < bar + 1]
        if here:
            lines.append(f"clips {track}: add {cut}at " + ", ".join(say(m) for m in here))
    return lines


def one(name, rel, seconds, extra=""):
    # fade 0: these files start on their transient, and the cut keeps it whole.
    # The cut ends just inside the file: a range past its end is refused.
    return f'sample {name} = file "{SAMPLES}/{rel}" 0s to {seconds}s fade 0{extra}'


def slots():
    return [
        dict(
            name="kick", wants="drums kick",
            note="the reference's kick: the punch at 100-160 Hz, gone in about 20 ms; on 1 and 10, with one more on 9 in bar 9",
            plan="body punch and knock",
            plan_note="three layers. DR1_Kick_20 is the body (60-300 Hz, 20 dB down in 22 ms). RW1_Maybe_Kick adds 7.8 dB at 100-160 Hz on top of it, in phase. DAA_BangHai_Kick_3 has nothing under 160 Hz: the knock and the click, 70 ms",
            lines=[
                one("kick", "Drum and Bass/Drum/Kick/DR1_Kick_20.wav", 0.163),
                one("kick-punch", "Drum and Bass/Drum/Kick/RW1_Maybe_Kick.wav", 0.153),
                one("kick-top", "Drum and Bass/Drum/Kick/DAA_BangHai_Kick_3.wav", 0.342),
            ]
            + placed("kick-body", "kick", K, "150ms") + placed("kick-punch", "kick-punch", K, "140ms") + placed("kick-knock", "kick-top", K, "70ms")
            + ["track kick-punch: gain = -3", "track kick-knock: gain = -5; insert eq hp_hz 150"],
        ),
        dict(
            name="low kick", wants="drums kick one-shot",
            note="the reference's low kick: strongest at 63-100 Hz, a bump at 250 Hz, longer than the kick; on 14, and every third sixteenth from 5 in bars 3, 7, 11 and 15",
            plan="body sub and knock",
            plan_note="three layers. DWB_Kick_19 is the body (60-160 Hz). SDAM_Kick_01 under it adds 17 dB at 30-60 Hz and cancels nothing. UGE_Kick_11 adds 4 dB from 160 Hz to 1 kHz, 90 ms",
            lines=[
                one("low-kick", "Lofi Hip Hop/Drum/Kick/DWB_Kick_19.wav", 0.386),
                one("low-sub", "Techno/Drum/Kick/SDAM_Kick_01.wav", 0.494),
                one("low-top", "Bass Music/Drum/Kick/UGE_Kick_11.wav", 0.607),
            ]
            + placed("low-body", "low-kick", LOW, "200ms") + placed("low-sub", "low-sub", LOW, "250ms") + placed("low-knock", "low-top", LOW, "90ms")
            + ["track low-body: gain = -1", "track low-sub: gain = -5; insert eq lp_hz 200", "track low-knock: gain = -9; insert eq hp_hz 150"],
        ),
    ]


def profile():
    out = [
        "-- Track 1 of the EP \"data catalogue : sleep of reason\": the first drop, as a 16-bar loop.",
        "-- The pattern is the reference's (Culprate, Ligo, the record's bars 41-56): kick and low kick only.",
        "-- Written by projects/data-catalogue-sleep-of-reason/track1/drop1.py in the heihachi repository,",
        "-- where the loop is kept as grids.",
        f"-- Loudness: {LOUDNESS}.",
        "profile dry drums",
        "",
    ]
    for s in slots():
        out += [f"slot {s['name']}", f"  where bars {FIRST}-{FIRST + BARS - 1}"]
        if s["wants"]:
            out.append(f"  wants {s['wants']}")
        if s["note"]:
            out.append(f"  note {s['note']}")
        out += ["", f"  plan {s['plan']}", f"    note {s['plan_note']}"]
        out += [f"    {l}" for l in s["lines"]]
        out.append("")
    return "\n".join(out)


def grids():
    out = []
    for bar in range(FIRST, FIRST + BARS):
        out.append(f"bar {bar:<3} (record bar {bar + 40})   1...5...9...13..")
        out.append(f"  {'kick':<24} {K.get(bar, '.' * 16)}")
        out.append(f"  {'low kick':<24} {LOW.get(bar, '.' * 16)}")
        out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    if "--grids" in sys.argv:
        print(grids())
    elif "--clear" in sys.argv:
        print("\n".join(CLEAR))
    else:
        print(profile())
