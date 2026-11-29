"""Build an FL Studio project from a folder of time-stamped stems.

    python flp_project.py STEMS_DIR OUT.flp [--tempo 174] [--title "..."] [--exclude GLOB ...]

Every WAV in STEMS_DIR becomes one audio-clip channel, placed on its own playlist track at
the position its BWF/ID3 `time_reference` gives (the sample offset a DAW such as Cubase
stamps on an export), and routed to its own named mixer insert so effects can be applied
per stem. A manifest of the layout is written beside the project as OUT.stems.json.

FL's project format is undocumented. Nothing here guesses at it: the project is FL's own
Empty template with events appended, and every structure added is copied from a project
FL itself saved (the audio-clip channel and the playlist item from a shipped demo song),
changing only the fields whose meaning was established by comparing many instances:

    channel   64 index · 21 type (4 = audio clip) · 203 name · 196 sample path
              104 mixer insert · 128 colour
    playlist  233: 80-byte items -- u32 position (ticks), u16 pattern base (20480),
              u16 channel index, u32 length (ticks), u16 track (499 - index), ...,
              f32 start / f32 end offsets at +24 / +28 -- for an audio clip these are
              milliseconds into the sample (a 3.5-beat clip at 124 BPM in a shipped demo
              spans exactly 1693.5 ms); for an automation clip they are beats
    track     238 data (u32 number, u32 colour, ...) · 43 · 239 name
    insert    42 · [204 name] · 236 flags · 98 x 10 slots · 235 · 165 166 49 154 · 147
    params    225: 12-byte records; insert i's records carry 0x7000 + 64 i + slot

Requires FL Studio 2026 installed at the default path (it reads the template and the
demo from there; nothing of FL's is copied into this repository).
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import math
import struct
import subprocess
from pathlib import Path

FL = Path(r"C:\Program Files\Image-Line\FL Studio 2026")
TEMPLATE = FL / "Data" / "Templates" / "Empty" / "Empty.flp"
# A demo saved by the same FL build as the template (24.2.99). Structures copied from a
# project saved by a newer build load wrongly: a clip channel taken from a 25.2 project
# came up as a stub a fraction of a bar long, whatever its sample or item said.
DEMO = FL / "Data" / "Demo projects" / "Demo songs" / "DEDZII - NIGHT TERROR.flp"
# Its channel playing "MA FrightNight Kick" is a plain audio clip: no stretch.
DEMO_CLIP_SAMPLE = "MA FrightNight Kick"
PPQ = 96
PATTERN_BASE = 20480
TRACKS = 500

# Colours by role, as 0xBBGGRR the way FL stores them.
ROLES = [
    ("send", ["SEND FX STEM", "REVerence"], 0x707070),
    ("drums", ["DRUMS", "Drums", "Kick", "Snare", "Hi Hat", "Ride", "Crash", "Shaker",
               "Djembe", "Drum"], 0x3C5AE0),
    ("fx", ["SFX", "Swoooooosh", "Impact", "sweep", "Noise"], 0x30A0D0),
    ("bass", ["Bass", "HOOK"], 0xD06030),
    ("voice", ["voice", "Radiovoice", "ahhh", "Duuh", "breath"], 0x9050C0),
    ("pad", ["PAD", "Pad", "Atmo", "Drone"], 0x50B070),
    ("synth", ["Synth", "Lead", "Stab", "saw", "Flute"], 0xC0A040),
]
ROLE_ORDER = ["drums", "bass", "synth", "pad", "voice", "fx", "send", "other"]


# ---------------------------------------------------------------- the event stream

def read_flp(path: Path) -> tuple[bytes, list[tuple[int, bytes]]]:
    b = path.read_bytes()
    if b[:4] != b"FLhd":
        raise ValueError(f"{path} is not an FL project")
    hlen = struct.unpack_from("<I", b, 4)[0]
    header = b[8:8 + hlen]
    off = 8 + hlen
    if b[off:off + 4] != b"FLdt":
        raise ValueError(f"{path}: no data chunk")
    dlen = struct.unpack_from("<I", b, off + 4)[0]
    i, end = off + 8, off + 8 + dlen
    out = []
    while i < end:
        eid = b[i]
        i += 1
        if eid < 64:
            n = 1
        elif eid < 128:
            n = 2
        elif eid < 192:
            n = 4
        else:
            n, shift = 0, 0
            while True:
                c = b[i]
                i += 1
                n |= (c & 0x7F) << shift
                shift += 7
                if not c & 0x80:
                    break
        out.append((eid, b[i:i + n]))
        i += n
    return header, out


def write_flp(path: Path, header: bytes, ev: list[tuple[int, bytes]]) -> None:
    body = bytearray()
    for eid, v in ev:
        body.append(eid)
        if eid >= 192:
            n = len(v)
            while True:
                c = n & 0x7F
                n >>= 7
                body.append(c | (0x80 if n else 0))
                if not n:
                    break
        else:
            assert len(v) == (1 if eid < 64 else 2 if eid < 128 else 4), (eid, len(v))
        body += v
    path.write_bytes(b"FLhd" + struct.pack("<I", len(header)) + header
                     + b"FLdt" + struct.pack("<I", len(body)) + bytes(body))


def num(eid: int, value: int) -> tuple[int, bytes]:
    size = 1 if eid < 64 else 2 if eid < 128 else 4
    return eid, (value & ((1 << (8 * size)) - 1)).to_bytes(size, "little")


def text(eid: int, s: str) -> tuple[int, bytes]:
    return eid, (s + "\0").encode("utf-16-le")


def as_int(v: bytes) -> int:
    return int.from_bytes(v, "little")


def as_text(v: bytes) -> str:
    return v.decode("utf-16-le", errors="replace").rstrip("\0")


# ---------------------------------------------------------------- stems

def probe(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=sample_rate,channels,duration_ts:format_tags=time_reference",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True)
    d = json.loads(out.stdout)
    s = d["streams"][0]
    tags = d.get("format", {}).get("tags", {})
    return {
        "rate": int(s["sample_rate"]),
        "channels": int(s["channels"]),
        "frames": int(s["duration_ts"]),
        "time_reference": int(tags["time_reference"]) if "time_reference" in tags else None,
    }


def role_of(name: str) -> tuple[str, int]:
    for role, keys, colour in ROLES:
        if any(k in name for k in keys):
            return role, colour
    return "other", 0x808080


def clean_name(stem: str) -> str:
    for prefix in ("NL_SF_Remix_Stems_", "NL_SF_Remix_"):
        if stem.startswith(prefix):
            stem = stem[len(prefix):]
    return stem.strip()


def layout(stems_dir: Path, tempo: float, exclude: list[str]) -> list[dict]:
    files = sorted(p for p in stems_dir.glob("*.wav")
                   if not any(fnmatch.fnmatch(p.name, g) for g in exclude))
    infos = [(p, probe(p)) for p in files]
    refs = [i["time_reference"] for _, i in infos if i["time_reference"] is not None]
    t0 = min(refs) if refs else 0
    ticks_per_sample = lambda rate: tempo / 60.0 * PPQ / rate
    stems = []
    for p, i in infos:
        name = clean_name(p.stem)
        role, colour = role_of(name)
        offset = (i["time_reference"] - t0) if i["time_reference"] is not None else 0
        stems.append({
            "name": name,
            "file": str(p.resolve()),
            "role": role,
            "colour": colour,
            "rate": i["rate"],
            "frames": i["frames"],
            "offset_samples": offset,
            "position_ticks": round(offset * ticks_per_sample(i["rate"])),
            "length_ticks": math.ceil(i["frames"] * ticks_per_sample(i["rate"])),
            "time_reference": i["time_reference"],
        })
    stems.sort(key=lambda s: (ROLE_ORDER.index(s["role"]), s["position_ticks"], s["name"].lower()))
    for n, s in enumerate(stems):
        s["channel"] = n          # channel rack index, 0-based
        s["track"] = n + 1        # playlist track, 1-based as FL shows it
        s["insert"] = n + 1       # mixer insert; 0 is the master
    return stems


# ---------------------------------------------------------------- building

def demo_parts() -> tuple[list[tuple[int, bytes]], bytes]:
    """The demo's plain audio-clip channel block, and one of its plain audio-clip items."""
    _, ev = read_flp(DEMO)
    starts = [k for k, (e, _) in enumerate(ev) if e == 64]
    block = None
    for n, s in enumerate(starts):
        e2 = starts[n + 1] if n + 1 < len(starts) else len(ev)
        seg = ev[s:e2]
        if any(e == 196 and DEMO_CLIP_SAMPLE in as_text(v) for e, v in seg):
            block = seg
            break
    if block is None:
        raise RuntimeError(f"demo channel playing {DEMO_CLIP_SAMPLE!r} not found")
    # A channel's block runs until the next channel; the demo's next channel follows
    # directly, so the block holds only channel events.
    types = {}
    for n, s in enumerate(starts):
        seg = ev[s:starts[n + 1] if n + 1 < len(starts) else len(ev)]
        types[as_int(seg[0][1])] = next((v[0] for e, v in seg if e == 21), None)
    items = [v for e, v in ev if e == 233][0]
    item = None
    for i in range(0, len(items), 80):
        it = items[i:i + 80]
        _, base, idx, _ = struct.unpack_from("<IHHI", it, 0)
        if base == PATTERN_BASE and idx < base and types.get(idx) == 4:
            item = bytearray(it)
            break
    if item is None:
        raise RuntimeError("no audio-clip playlist item found in the demo")
    # Plain playback: unit gain/pitch factor at +52, no fades or slip at +36..+52.
    item[36:52] = bytes(16)
    struct.pack_into("<f", item, 52, 1.0)
    item = bytes(item)
    return block, item


def clip_channel(block, s: dict) -> list[tuple[int, bytes]]:
    out, seen = [], set()
    for eid, v in block:
        if eid == 64:
            out.append(num(64, s["channel"]))
        elif eid == 203 and 203 not in seen:
            out.append(text(203, s["name"]))
        elif eid == 196:
            out.append(text(196, s["file"]))
        elif eid == 104:
            out.append(num(104, s["insert"]))
        elif eid == 128 and 128 not in seen:
            out.append(num(128, s["colour"]))
        else:
            out.append((eid, v))
        seen.add(eid)
    return out


def playlist_items(template: bytes, stems: list[dict]) -> bytes:
    out = bytearray()
    for n, s in enumerate(sorted(stems, key=lambda s: (s["position_ticks"], s["track"]))):
        it = bytearray(template)
        struct.pack_into("<IHHIHH", it, 0, s["position_ticks"], PATTERN_BASE, s["channel"],
                         s["length_ticks"], TRACKS - s["track"], 0)
        struct.pack_into("<ff", it, 24, 0.0, s["frames"] / s["rate"] * 1000.0)
        struct.pack_into("<I", it, 32, 0x1000 + n)
        out += it
    return bytes(out)


def build(stems: list[dict], out: Path, tempo: float, title: str) -> None:
    header, ev = read_flp(TEMPLATE)
    block, item = demo_parts()

    # 1. Channels: replace the template's one Sampler with the audio clips.
    first = next(k for k, (e, _) in enumerate(ev) if e == 64)
    arrangement = next(k for k, (e, _) in enumerate(ev) if e == 99)
    channels = [x for s in stems for x in clip_channel(block, s)]
    ev = ev[:first] + channels + ev[arrangement:]

    # 2. Playlist: the items, then track names and colours.
    k233 = next(k for k, (e, _) in enumerate(ev) if e == 233)
    ev[k233] = (233, playlist_items(item, stems))
    by_track = {s["track"]: s for s in stems}
    rebuilt, k = [], 0
    while k < len(ev):
        e, v = ev[k]
        rebuilt.append((e, v))
        if e == 238:
            t = as_int(v[:4])
            s = by_track.get(t)
            if s:
                d = bytearray(v)
                struct.pack_into("<I", d, 4, s["colour"])
                rebuilt[-1] = (238, bytes(d))
                # 43 is 1 on every track that holds content in FL's own demo songs
                # and 0 on the empty ones
                if k + 1 < len(ev) and ev[k + 1][0] == 43:
                    rebuilt.append(num(43, 1))
                    k += 1
                rebuilt.append(text(239, s["name"]))
        k += 1
    ev = rebuilt

    # 3. Mixer: enough inserts, each named after its stem.
    flags = [k for k, (e, _) in enumerate(ev) if e == 236]
    # inserts are [42 .. 147]; the template stores the master, inserts 1..n-2 and the
    # "current" insert last. A block begins at the 42 just before its 236.
    def span(i):
        a = flags[i] - 1
        assert ev[a][0] == 42, ev[a]
        b = flags[i + 1] - 1 if i + 1 < len(flags) else next(
            k for k in range(flags[i], len(ev)) if ev[k][0] == 147) + 1
        return a, b
    stored = len(flags) - 2           # numbered inserts the template carries
    need = len(stems)
    last_a, last_b = span(len(flags) - 2)  # the last numbered insert, cloned for new ones
    model = ev[last_a:last_b]
    extra = [x for _ in range(max(0, need - stored)) for x in model]
    current_a, _ = span(len(flags) - 1)
    ev = ev[:current_a] + extra + ev[current_a:]
    flags = [k for k, (e, _) in enumerate(ev) if e == 236]
    named = []
    for k, (e, v) in enumerate(ev):
        if e == 236:
            i = flags.index(k)
            s = next((s for s in stems if s["insert"] == i), None)
            if s:
                # a name sits directly before its insert's flags (demo order: 42 95 204 236)
                named.append(text(204, s["name"]))
        named.append((e, v))
    ev = named

    # 4. Mixer parameters: one 32-record block per insert, before the current insert's.
    k225 = next(k for k, (e, _) in enumerate(ev) if e == 225)
    p = ev[k225][1]
    recs = [p[i:i + 12] for i in range(0, len(p), 12)]
    head, blocks = recs[0], [recs[i:i + 32] for i in range(1, len(recs), 32)]
    assert len(blocks) == stored + 2, (len(blocks), stored)
    model = blocks[-2]
    model_insert = stored
    added = []
    for i in range(stored + 1, need + 1):
        blk = []
        for r in model:
            r = bytearray(r)
            cd = struct.unpack_from("<H", r, 6)[0]
            slot = cd & 0x3F
            struct.pack_into("<H", r, 6, 0x7000 + 64 * i + slot)
            blk.append(bytes(r))
        added.append(blk)
    assert struct.unpack_from("<H", model[0], 6)[0] == 0x7000 + 64 * model_insert
    blocks = blocks[:-1] + added + blocks[-1:]
    ev[k225] = (225, head + b"".join(r for blk in blocks for r in blk))

    # 5. Project: tempo, title, channel count.
    ev = [num(156, round(tempo * 1000)) if e == 156 else (e, v) for e, v in ev]
    ev = [text(194, title) if e == 194 else (e, v) for e, v in ev]
    h = bytearray(header)
    struct.pack_into("<H", h, 2, len(stems))
    write_flp(out, bytes(h), ev)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stems", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--tempo", type=float, default=174.0)
    ap.add_argument("--title", default="")
    ap.add_argument("--exclude", action="append", default=[])
    a = ap.parse_args()
    stems = layout(a.stems, a.tempo, a.exclude)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    build(stems, a.out, a.tempo, a.title or a.out.stem)
    manifest = a.out.with_suffix(".stems.json")
    manifest.write_text(json.dumps({"tempo": a.tempo, "ppq": PPQ, "stems": stems},
                                   indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{a.out}: {len(stems)} stems, tempo {a.tempo}")
    for s in stems:
        print(f"  ch {s['channel']:2d}  insert {s['insert']:2d}  {s['role']:6s} "
              f"@{s['offset_samples']:6d} smp  {s['frames'] / s['rate']:7.2f} s  {s['name']}")
    print(f"manifest {manifest}")


if __name__ == "__main__":
    main()
