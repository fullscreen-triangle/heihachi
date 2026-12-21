"""Per-bar table of the reference: loudness, peak, crest, band shares, stereo."""
import json
import numpy as np
from ligo_common import *

sr, x = load()
k = kweight(x, sr)
mono = x.mean(axis=1)
side = (x[:, 0] - x[:, 1]) / 2
bands = [("sub", 0, 60), ("bass", 60, 150), ("lowmid", 150, 500), ("mid", 500, 2000),
         ("pres", 2000, 6000), ("air", 6000, None)]
bx = {n: band(mono, sr, lo, hi) for n, lo, hi in bands}
rows = []
nbars = int((len(x) / sr - BAR1) / BAR)
for b in range(1, nbars + 1):
    a, e = int(bar_t(b) * sr), int(bar_t(b + 1) * sr)
    seg = x[a:e]
    tot = sum(float(np.mean(bx[n][a:e] ** 2)) for n, _, _ in bands) + 1e-20
    r = {"bar": b, "t": round(bar_t(b), 2), "lufs": round(lufs(k[a:e]), 1),
         "peak": round(float(db(np.max(np.abs(seg)))), 2),
         "rms": round(float(db(np.sqrt(np.mean(seg ** 2)))), 1)}
    r["crest"] = round(r["peak"] - r["rms"], 1)
    for n, _, _ in bands:
        r[n] = round(10 * np.log10(float(np.mean(bx[n][a:e] ** 2)) / tot + 1e-12), 1)
    l, rr = seg[:, 0], seg[:, 1]
    r["corr"] = round(float(np.sum(l * rr) / (np.sqrt(np.sum(l * l) * np.sum(rr * rr)) + 1e-20)), 2)
    r["side"] = round(10 * np.log10(float(np.mean(side[a:e] ** 2)) / (float(np.mean(mono[a:e] ** 2)) + 1e-20) + 1e-12), 1)
    rows.append(r)
json.dump(rows, open("ligo_bars.json", "w"), indent=0)
cols = ["bar", "t", "lufs", "peak", "crest", "sub", "bass", "lowmid", "mid", "pres", "air", "corr", "side"]
print(" ".join(f"{c:>6}" for c in cols))
for r in rows:
    print(" ".join(f"{r[c]:>6}" for c in cols))
print()
for name, a, e in SECTIONS:
    sa, se = int(bar_t(a) * sr), int(bar_t(e + 1) * sr)
    seg = x[sa:se]
    pk = float(db(np.max(np.abs(seg)))); rm = float(db(np.sqrt(np.mean(seg ** 2))))
    print(f"{name:8} bars {a:3}-{e:3}  {lufs(k[sa:se]):6.1f} LUFS  peak {pk:5.2f}  crest {pk-rm:4.1f}")
