"""Each drum of the main pattern (bars 73-84), measured where it sits on the grid.

Power is averaged over the hits of a position, so noise survives (a waveform
average would cancel it). "pre" is the 40 ms before the hit: what was already
sounding. Levels are dB relative to full scale in third-octave bands.
"""
import sys, json
import numpy as np
from ligo_common import *

CS = [31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500, 16000]
def lab(c):
    return str(int(c)) if c < 1000 else (str(round(c / 1000, 1)).rstrip("0").rstrip(".") + "k")

def third(seg, sr):
    n = 1 << 14
    f = np.fft.rfftfreq(n, 1 / sr)
    S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n)) ** 2 / (np.sum(np.hanning(len(seg)) ** 2) * n / 2)
    return np.array([S[(f >= c / 2 ** (1 / 6)) & (f < c * 2 ** (1 / 6))].sum() for c in CS])

def measure(x, sr, times, name):
    mono = x.mean(axis=1); side = (x[:, 0] - x[:, 1]) / 2
    w = int(0.05 * sr); p = int(0.04 * sr); g = int(0.005 * sr)
    post = np.mean([third(mono[int(t * sr):int(t * sr) + w], sr) for t in times], axis=0)
    pre = np.mean([third(mono[int(t * sr) - p - g:int(t * sr) - g], sr) for t in times], axis=0)
    spost = np.mean([third(side[int(t * sr):int(t * sr) + w], sr) for t in times], axis=0)
    print(f"\n== {name}: {len(times)} hits")
    print("   Hz      " + " ".join(f"{lab(c):>4}" for c in CS))
    print("   0-50 ms " + " ".join(f"{10*np.log10(v+1e-14):4.0f}" for v in post))
    print("   pre     " + " ".join(f"{10*np.log10(v+1e-14):4.0f}" for v in pre))
    print("   side    " + " ".join(f"{10*np.log10(v+1e-14):4.0f}" for v in spost))
    peaks = [float(np.max(np.abs(x[int(t * sr) - g:int(t * sr) + w]))) for t in times]
    print(f"   sample peak in the hit: median {db(np.median(peaks)):.2f} dBFS; hits at full scale: {np.mean(np.array(peaks) > 0.999)*100:.0f}%")
    out = {}
    for lbl, lo, hi in (("40-120", 40, 120), ("120-300", 120, 300), ("300-1k", 300, 1000), ("1k-5k", 1000, 5000), ("5k-16k", 5000, 16000)):
        yb = band(mono, sr, lo, hi)
        k = int(0.003 * sr)
        segs = np.array([yb[int(t * sr) - int(0.06 * sr):int(t * sr) + int(0.35 * sr)] ** 2 for t in times])
        e = 10 * np.log10(np.convolve(segs.mean(axis=0), np.ones(k) / k, "same") + 1e-14)
        n0 = int(0.06 * sr)
        i = int(np.argmax(e[n0 - k:n0 + int(0.05 * sr)])) + n0 - k
        bed = float(np.mean(e[n0 - int(0.045 * sr):n0 - int(0.008 * sr)]))
        d = []
        for drop in (10, 20, 30):
            below = np.where(e[i:] < e[i] - drop)[0]
            d.append(f"{below[0]/sr*1000:.0f}" if len(below) else ">350")
        print(f"   {lbl:8} peak {e[i]:6.1f} dB at {(i-n0)/sr*1000:+5.1f} ms, {e[i]-bed:+5.1f} dB over what came before; to -10/-20/-30 dB: {'/'.join(d)} ms")
        out[lbl] = {"peak_db": round(float(e[i]), 1), "over_bed_db": round(float(e[i] - bed), 1), "decay_ms": d}
    return out

if __name__ == "__main__":
    A, E = 73, 84
    sr, x = load()
    on = json.load(open("ligo_onsets_41_84.json"))
    from ligo_pattern import rows
    rows(on)
    def at(qs, kinds, bars=range(A, E + 1)):
        return [o["t"] for o in on if (o.get("kind") or "?") in kinds and o["bar"] in bars and o["q"] % 32 in qs]
    res = {}
    res["kick A on 1"] = measure(x, sr, at({0}, "A"), "kick A on the downbeat (16th 1)")
    res["kick A on 10"] = measure(x, sr, at({18}, "A"), "kick A on 16th 10")
    res["kick B on 14"] = measure(x, sr, at({26}, "B"), "low kick B on 16th 14")
    res["snare C"] = measure(x, sr, at({8, 24}, "CD"), "snare C on beats 2 and 4 (16ths 5 and 13)")
    res["bright after kick"] = measure(x, sr, at({3, 4, 20, 21, 28, 29}, "hx"), "bright hit a 16th after a kick")
    res["kick A bars 41-48"] = measure(x, sr, at({0, 18}, "A", range(41, 49)), "kick A, bars 41-48 (before the snare enters)")
    res["B run"] = measure(x, sr, at({8, 14, 20, 26}, "B", (43, 47, 51, 55)), "low kick B, the dotted run in bars 43, 47, 51, 55")
    json.dump(res, open("ligo_kit.json", "w"), indent=1)
