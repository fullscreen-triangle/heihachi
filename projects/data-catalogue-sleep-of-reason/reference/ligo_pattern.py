"""The hits of a span of bars, by kind, on a 32nd grid that starts at DRUMS.

A, B, C, D are the heavy hits (see ligo_hits.kind). Lighter onsets:
b = the sub note starts, h = bright (5 kHz+), x = other.
"""
import sys, json
import numpy as np
from ligo_common import *
from ligo_hits import kind
from ligo_onsets import onsets, NAMES

def small(o):
    l = dict(zip(NAMES, o["lvl"])); r = dict(zip(NAMES, o["rise"]))
    if o["flux"] < 60:
        return None
    if r["30"] >= 12 and l["30"] > -8:
        return "b"
    if l["5k"] > -20 or l["10k"] > -26:
        return "h"
    return "x"

def rows(on):
    out, offs = {}, {}
    for o in on:
        pos = (o["t"] - DRUMS) / BAR
        bar = int(np.floor(pos + 1 / 64)) + 1
        s = (pos - (bar - 1)) * 32
        q = int(round(s))
        k = kind(o) or small(o)
        if not k:
            continue
        offs.setdefault(k, []).append((s - q) * BAR / 32 * 1000)
        row = out.setdefault(bar, ["."] * 32)
        if row[q % 32] == "." or k in "ABCD":
            row[q % 32] = k
        o["bar"], o["q"], o["kind"] = bar, q, k
    return out, offs

if __name__ == "__main__":
    A, E = int(sys.argv[2]), int(sys.argv[3])
    sr, x = load()
    on = onsets(x.mean(axis=1), sr, A, E)
    r, offs = rows(on)
    json.dump(on, open(f"ligo_onsets_{A}_{E}.json", "w"))
    for b in range(A, E + 1):
        row = r.get(b, ["."] * 32)
        print(f"{b:3} " + "|".join("".join(row[i:i + 8]) for i in range(0, 32, 8)))
    for k, v in sorted(offs.items()):
        print(f"{k} {len(v):4} hits, offset from the grid: median {np.median(v):+.1f} ms, quartiles {np.percentile(v,25):+.1f}..{np.percentile(v,75):+.1f}")
