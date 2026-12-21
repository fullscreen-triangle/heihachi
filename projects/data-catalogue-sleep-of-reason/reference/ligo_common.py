"""Shared loading and filters for the Ligo reference measurements.

The grid comes from `heihachi analyse`: 171.999 BPM, bar 1 at 0.648 s.
"""
import os, sys
import numpy as np
from scipy.io import wavfile
from scipy import signal

BPM = 171.999
BAR1 = 0.648              # the kernel's grid
DRUMS = BAR1 - 0.017      # where the heavy hits of the drops start: 17 ms earlier
BAR = 240.0 / BPM          # seconds per bar
STEP = BAR / 16.0          # a sixteenth
SECTIONS = [               # from `heihachi analyse` (bars are 1-based, inclusive)
    ("intro a", 1, 16), ("intro b", 17, 32), ("build 1", 33, 40),
    ("drop 1a", 41, 84), ("drop 1b", 85, 104), ("build 2", 105, 140),
    ("drop 2", 141, 192), ("outro", 193, 207),
]

def default_wav():
    home = os.path.expanduser("~")
    return os.path.join(home, "Documents", "Heihachi Studio", "projects", "sprechfunk-remix",
                        "examples", ".decoded", "culprate-ligo.wav")

def load(path=None):
    path = path or (sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] != "-" else default_wav())
    sr, x = wavfile.read(path)
    if x.dtype != np.float32:
        x = x.astype(np.float32) / np.iinfo(x.dtype).max
    return sr, x

def bar_t(bar):            # start of 1-based bar (decimals allowed), seconds
    return BAR1 + (bar - 1) * BAR

def band(x, sr, lo, hi, order=4):
    if lo <= 0:
        sos = signal.butter(order, hi, "low", fs=sr, output="sos")
    elif hi is None or hi >= sr / 2:
        sos = signal.butter(order, lo, "high", fs=sr, output="sos")
    else:
        sos = signal.butter(order, [lo, hi], "band", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, x, axis=0)

def kweight(x, sr):
    """BS.1770 K-weighting (coefficients for 48 kHz)."""
    assert sr == 48000
    b1 = [1.53512485958697, -2.69169618940638, 1.19839281085285]
    a1 = [1.0, -1.69065929318241, 0.73248077421585]
    b2 = [1.0, -2.0, 1.0]
    a2 = [1.0, -1.99004745483398, 0.99007225036621]
    return signal.lfilter(b2, a2, signal.lfilter(b1, a1, x, axis=0), axis=0)

def lufs(k):               # k: K-weighted stereo block
    ms = float(np.mean(k[:, 0] ** 2) + np.mean(k[:, 1] ** 2))
    return -0.691 + 10 * np.log10(ms + 1e-20)

def db(v):
    return 20 * np.log10(np.maximum(np.abs(v), 1e-10))
