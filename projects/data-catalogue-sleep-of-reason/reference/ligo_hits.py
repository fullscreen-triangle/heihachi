"""The heavy hits of a span, sorted into kinds, then measured as averages.

Kinds come from each onset's band levels (see `kind`). Hits of a kind are
aligned on their 1-8 kHz attack and averaged, which keeps what repeats with
the hit and averages away what does not.
"""
import sys, json
import numpy as np
from scipy import signal
from ligo_common import *
from ligo_onsets import onsets, NAMES

def kind(o):
    l = dict(zip(NAMES, o["lvl"]))
    if o["flux"] < 200:
        return None
    if max(l["100"], l["150"]) > -6:
        return "A"                      # body at 100-250 Hz
    if l["60"] > -10 and l["100"] < -6:
        return "B"                      # body at 60-100 Hz
    if l["400"] > -14 and l["60"] < -15:
        return "C"                      # no lows, 400-800 Hz
    return "D"

def average(x, sr, times, pre=0.02, post=0.40):
    a, b = int(pre * sr), int(post * sr)
    hp = band(x.mean(axis=1), sr, 1000, 8000)
    segs, tpl = [], None
    for t in times:
        i = int(t * sr)
        if tpl is None:
            tpl = hp[i - a:i + int(0.03 * sr)]
        else:                           # align within +-8 ms on the attack
            w = int(0.008 * sr)
            best, bj = -1e9, 0
            for j in range(-w, w + 1, 4):
                c = float(np.dot(np.abs(hp[i - a + j:i + int(0.03 * sr) + j]), np.abs(tpl)))
                if c > best:
                    best, bj = c, j
            i += bj
        segs.append(x[i - a:i + b])
    segs = np.array(segs)
    return segs, segs.mean(axis=0)

def describe(name, segs, avg, sr, pre=0.02):
    m = avg.mean(axis=1)
    s = (avg[:, 0] - avg[:, 1]) / 2
    n0 = int(pre * sr)
    single = np.sqrt(np.mean(segs.mean(axis=2)[:, n0:n0 + int(0.1 * sr)] ** 2))
    print(f"\n== {name}: {len(segs)} hits; average keeps {db(np.sqrt(np.mean(m[n0:n0+int(0.1*sr)]**2)))-db(single):+.1f} dB of a single hit's first 100 ms")
    print(f"   peak of average {db(np.max(np.abs(m))):.1f} dBFS; median peak of single hits {np.median(db(np.max(np.abs(segs.mean(axis=2)), axis=1))):.1f} dBFS")
    # spectrum of the first 100 ms, third-octave
    for label, t1, t2 in (("0-30 ms", 0, 0.03), ("0-100 ms", 0, 0.1), ("100-300 ms", 0.1, 0.3)):
        seg = m[n0 + int(t1 * sr):n0 + int(t2 * sr)]
        f = np.fft.rfftfreq(1 << 16, 1 / sr)
        S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), 1 << 16)) ** 2
        cs = [31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500, 16000]
        p = np.array([S[(f >= c / 2 ** (1 / 6)) & (f < c * 2 ** (1 / 6))].sum() for c in cs])
        p = 10 * np.log10(p / p.max() + 1e-12)
        print(f"   {label:10} " + " ".join(f"{v:4.0f}" for v in p))
        if t1 == 0 and t2 == 0.1:
            print("   " + " " * 10 + " " + " ".join(f"{(str(int(c)) if c < 1000 else str(round(c/1000,1)).rstrip('0').rstrip('.')+'k'):>4}" for c in cs))
    # low partials: peaks of the 0-150 ms spectrum below 500 Hz
    seg = m[n0:n0 + int(0.15 * sr)]
    f = np.fft.rfftfreq(1 << 17, 1 / sr)
    S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), 1 << 17))
    lo = f < 500
    pk, _ = signal.find_peaks(S[lo], height=S[lo].max() * 0.25, distance=int(12 / (f[1] - f[0])))
    print("   low peaks (Hz, dB re strongest): " + ", ".join(f"{f[i]:.0f} ({db(S[i]/S[lo].max()):.0f})" for i in pk))
    # pitch of the low body over time: zero crossings of the 40-300 Hz band of the average
    y = band(m, sr, 40, 300)
    zc = np.where((y[:-1] < 0) & (y[1:] >= 0))[0]
    zc = zc[zc >= n0]
    per = np.diff(zc) / sr
    tt = (zc[:-1] - n0) / sr * 1000
    print("   body pitch (ms: Hz): " + ", ".join(f"{t:.0f}: {1/p:.0f}" for t, p in zip(tt[:14], per[:14])))
    # decay per band of the average: time from the peak to -10 / -20 / -30 dB (5 ms RMS)
    for lbl, lo_, hi_ in (("40-120", 40, 120), ("120-300", 120, 300), ("300-1k", 300, 1000), ("1k-5k", 1000, 5000), ("5k+", 5000, None)):
        yb = band(m, sr, lo_, hi_)
        w = int(0.005 * sr)
        e = 10 * np.log10(np.convolve(yb * yb, np.ones(w) / w, "same") + 1e-14)
        i = int(np.argmax(e[n0 - w:n0 + int(0.06 * sr)])) + n0 - w
        out = []
        for d_ in (10, 20, 30):
            below = np.where(e[i:] < e[i] - d_)[0]
            out.append(f"{below[0]/sr*1000:.0f}" if len(below) else ">380")
        ys = band(s, sr, lo_, hi_)
        side = db(np.sqrt(np.mean(ys[n0:n0 + int(0.1 * sr)] ** 2))) - db(np.sqrt(np.mean(yb[n0:n0 + int(0.1 * sr)] ** 2)))
        print(f"   {lbl:8} peak {e[i]:6.1f} dB at {(i-n0)/sr*1000:+5.1f} ms; to -10/-20/-30 dB: {'/'.join(out)} ms; side-mid {side:+.0f} dB")

if __name__ == "__main__":
    A = int(sys.argv[2]) if len(sys.argv) > 2 else 41
    E = int(sys.argv[3]) if len(sys.argv) > 3 else 84
    sr, x = load()
    on = onsets(x.mean(axis=1), sr, A, E)
    kinds = {}
    for o in on:
        k = kind(o)
        if k:
            kinds.setdefault(k, []).append(o["t"])
    for k in sorted(kinds):
        segs, avg = average(x, sr, kinds[k])
        describe(k, segs, avg, sr)
        from scipy.io import wavfile
        wavfile.write(f"ligo_hit_{k}_{A}_{E}.wav", sr, avg.astype(np.float32))
