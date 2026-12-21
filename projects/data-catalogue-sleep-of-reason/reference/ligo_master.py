"""Master-level facts of the drop: clipping, the sub note, bandwidth; and cuts of
blocks (to a folder given as argv[2]) for `heihachi observe`."""
import sys, os
import numpy as np
from scipy.io import wavfile
from ligo_common import *

sr, x = load()
out = sys.argv[2] if len(sys.argv) > 2 else None
for name, a, e in (("drop1a-41-84", 41, 84), ("kicks-only-41-48", 41, 48), ("full-pattern-73-84", 73, 84)):
    seg = x[int((DRUMS + (a - 1) * BAR) * sr):int((DRUMS + e * BAR) * sr)]
    m = np.max(np.abs(seg), axis=1)
    hot = m >= 0.989                      # within 0.1 dB of full scale
    runs, n = [], 0
    for h in hot:
        if h: n += 1
        elif n: runs.append(n); n = 0
    runs = np.array(runs or [0])
    print(f"{name}: {100*hot.mean():.2f}% of samples within 0.1 dB of full scale; {len(runs)} runs, longest {runs.max()} samples ({runs.max()/sr*1000:.2f} ms), runs of 4+ samples: {(runs>=4).sum()}")
    if out:
        wavfile.write(os.path.join(out, name + ".wav"), sr, seg.astype(np.float32))
# the sub: strongest partial below 120 Hz over bars 41-48, between hits
seg = x[int(bar_t(41) * sr):int(bar_t(49) * sr)].mean(axis=1)
f = np.fft.rfftfreq(len(seg), 1 / sr)
S = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
lo = (f > 25) & (f < 120)
order = np.argsort(S[lo])[::-1]
print("sub: strongest partial %.1f Hz" % f[lo][order[0]])
for lo_, hi_ in ((25, 60), (60, 120)):
    mk = (f > lo_) & (f < hi_)
    print("  centroid of %d-%d Hz: %.1f Hz" % (lo_, hi_, (f[mk] * S[mk] ** 2).sum() / (S[mk] ** 2).sum()))
# bandwidth: level of 1 kHz-wide bands at the top, whole drop
seg = x[int(bar_t(41) * sr):int(bar_t(85) * sr)].mean(axis=1)
f, P = __import__("scipy.signal", fromlist=["welch"]).welch(seg, sr, nperseg=8192)
for c in (12000, 14000, 16000, 17000, 18000, 19000, 20000, 21000):
    mk = (f >= c - 500) & (f < c + 500)
    print(f"  {c/1000:.0f} kHz band: {10*np.log10(P[mk].mean()+1e-20):.0f} dB")
# low-end stereo: side vs mid below 120 Hz and 120-300
side = (x[:, 0] - x[:, 1]) / 2; mid = x.mean(axis=1)
a, e = int(bar_t(41) * sr), int(bar_t(85) * sr)
for lo_, hi_ in ((0, 120), (120, 300), (300, 1000), (1000, 5000), (5000, None)):
    s_ = band(side[a:e], sr, lo_, hi_); m_ = band(mid[a:e], sr, lo_, hi_)
    print(f"  side-mid {lo_}-{hi_}: {db(np.sqrt(np.mean(s_**2)))-db(np.sqrt(np.mean(m_**2))):.1f} dB")
