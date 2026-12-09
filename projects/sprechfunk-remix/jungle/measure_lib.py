"""Loudness of a render, per section, against the reference record.

  python measure.py <master.wav> <session.json> [pre-limiter.wav]

BS.1770-4: K-weighting, 400 ms blocks (integrated, gated) and 3 s short-term.
True peak by 4x oversampling. With a second render made with the limiter
bypassed, also how far the limiter had to reach (peak over its ceiling).
"""
import json
import sys

import numpy as np
import soundfile as sf
from scipy.signal import lfilter, resample_poly



def kfilter(x, fs):
    # RBJ shelf (+4 dB at 1681.97 Hz, Q 0.7072) and RLB high-pass (38.13 Hz, Q 0.5003), as in BS.1770
    f0, G, Q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    K = np.tan(np.pi * f0 / fs)
    Vh = 10 ** (G / 20)
    Vb = Vh ** 0.4996667741545416
    a0 = 1 + K / Q + K * K
    b = [(Vh + Vb * K / Q + K * K) / a0, 2 * (K * K - Vh) / a0, (Vh - Vb * K / Q + K * K) / a0]
    a = [1, 2 * (K * K - 1) / a0, (1 - K / Q + K * K) / a0]
    y = lfilter(b, a, x, axis=0)
    f0, Q = 38.13547087602444, 0.5003270373238773
    K = np.tan(np.pi * f0 / fs)
    a = [1, 2 * (K * K - 1) / (1 + K / Q + K * K), (1 - K / Q + K * K) / (1 + K / Q + K * K)]
    return lfilter([1, -2, 1], a, y, axis=0)


def blocks(x, fs, win, hop):
    y = kfilter(x, fs)
    n, h = int(win * fs), int(hop * fs)
    out = []
    for s in range(0, len(y) - n + 1, h):
        out.append(np.sum(np.mean(y[s:s + n] ** 2, axis=0)))
    return np.array(out)


def lufs(z):
    return -0.691 + 10 * np.log10(z + 1e-20)


def integrated(x, fs):
    z = blocks(x, fs, 0.4, 0.1)
    z = z[lufs(z) > -70]
    rel = lufs(z.mean()) - 10
    z = z[lufs(z) > rel]
    return lufs(z.mean())


def true_peak(x):
    return 20 * np.log10(np.abs(resample_poly(x, 4, 1, axis=0)).max() + 1e-12)


