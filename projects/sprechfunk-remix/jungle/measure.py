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

M, SESSION = sys.argv[1], sys.argv[2]
PRE = sys.argv[3] if len(sys.argv) > 3 else None
S = json.load(open(SESSION, encoding='utf-8'))
fs = S['sample_rate']
bar = fs * 240 / S['tempo']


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


x, sr = sf.read(M, always_2d=True)
assert sr == fs
print(f'master: integrated {integrated(x, fs):.1f} LUFS, true peak {true_peak(x):+.2f} dBTP, length {len(x) / fs:.1f} s')
ref = S.get('reference')
r = None
if ref:
    r, rsr = sf.read(ref['file'], always_2d=True)
    if rsr != fs:
        r = resample_poly(r, fs, rsr, axis=0)
    off = int(ref.get('offset', 0))
    r = np.concatenate([np.zeros((max(off, 0), 2)), r[max(-off, 0):]])
    print(f'reference: integrated {integrated(r, fs):.1f} LUFS, true peak {true_peak(r):+.2f} dBTP')
pre = sf.read(PRE, always_2d=True)[0] if PRE else None
print(f'{"section":10s} {"bars":>8s}  {"ST max":>7s} {"ST mean":>7s}  {"ref ST max":>10s}  {"crest":>5s}' + ('  over ceiling' if PRE else ''))
for sec in S['sections']:
    a, z = int(sec['start_bar'] * bar), int(sec['end_bar'] * bar)
    seg = x[a:z]
    st = lufs(blocks(seg, fs, 3.0, 0.5)) if len(seg) > 3 * fs else np.array([-99])
    crest = 20 * np.log10(np.abs(seg).max() / (np.sqrt(np.mean(seg ** 2)) + 1e-12) + 1e-12)
    row = f'{sec["name"]:10s} {sec["start_bar"] + 1:3d}-{sec["end_bar"]:3d}  {st.max():7.1f} {st.mean():7.1f}'
    if r is not None and z <= len(r):
        rs = lufs(blocks(r[a:z], fs, 3.0, 0.5))
        row += f'  {rs.max():10.1f}'
    else:
        row += f'  {"-":>10s}'
    row += f'  {crest:5.1f}'
    if pre is not None:
        row += f'  {20 * np.log10(np.abs(pre[a:z]).max() + 1e-12) - (-1.0):+6.1f} dB'
    print(row)
