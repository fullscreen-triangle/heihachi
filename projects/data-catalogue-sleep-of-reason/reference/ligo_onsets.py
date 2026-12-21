"""Onsets in a span of bars, each with its rise per band and its place on the grid.

An onset is a peak of the summed positive rise (dB) of ten band envelopes
(3 ms RMS, 1 ms hop), compared with 20 ms earlier; peaks at least 35 ms apart.
"""
import sys, json
import numpy as np
from scipy.signal import find_peaks
from ligo_common import *

EDGES = [30, 60, 100, 150, 250, 400, 800, 2000, 5000, 10000, None]
NAMES = ["30", "60", "100", "150", "250", "400", "800", "2k", "5k", "10k"]

def onsets(mono, sr, A, E, thresh=30.0):
    a0, e0 = int((bar_t(A) - 0.3) * sr), int((bar_t(E + 1) + 0.3) * sr)
    t0 = a0 / sr
    hop = sr // 1000
    w = int(0.003 * sr)
    envs = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        y = band(mono[a0:e0], sr, lo, hi)
        p = np.convolve(y * y, np.ones(w) / w, "same")[::hop]
        envs.append(10 * np.log10(p + 1e-10))
    envs = np.array(envs)                       # bands x ms
    lag = 20
    rise = np.maximum(envs[:, lag:] - envs[:, :-lag], 0)
    # a band counts only when it is within 30 dB of its own loudest
    loud = envs[:, lag:] > (envs.max(axis=1, keepdims=True) - 30)
    flux = (rise * loud).sum(axis=0)
    pk, _ = find_peaks(flux, height=thresh, distance=35)
    out = []
    for i in pk:
        j = i + lag                              # envelope index of the peak
        # the onset is where the flux first reaches half its peak
        s = i
        while s > 0 and flux[s - 1] > 0.5 * flux[i] and i - s < 25:
            s -= 1
        t = t0 + (s + lag) / 1000.0
        post = envs[:, j - 2:j + 25].max(axis=1)
        pre = envs[:, s + lag - 30:s + lag - 5].mean(axis=1)
        out.append({"t": t, "flux": float(flux[i]), "rise": (post - pre).round(1).tolist(), "lvl": post.round(1).tolist()})
    return out

if __name__ == "__main__":
    A = int(sys.argv[2]) if len(sys.argv) > 2 else 41
    E = int(sys.argv[3]) if len(sys.argv) > 3 else 84
    sr, x = load()
    on = onsets(x.mean(axis=1), sr, A, E)
    json.dump(on, open(f"ligo_onsets_{A}_{E}.json", "w"))
    print("   t      bar  16th    ms-off flux | rise per band: " + " ".join(f"{n:>4}" for n in NAMES) + " | level: " + " ".join(f"{n:>4}" for n in NAMES))
    for o in on:
        pos = (o["t"] - BAR1) / BAR
        bar = int(np.floor(pos)) + 1
        s16 = (pos - np.floor(pos)) * 16
        near = round(s16 * 2) / 2
        off = (s16 - near) * STEP * 1000
        if len(sys.argv) > 4 or bar <= A + 3:
            print(f"{o['t']:8.3f} {bar:4} {near+1:5.1f} {off:+7.1f} {o['flux']:5.0f} | " + " ".join(f"{v:4.0f}" for v in o["rise"]) + " | " + " ".join(f"{v:4.0f}" for v in o["lvl"]))
