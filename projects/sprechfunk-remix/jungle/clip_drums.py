"""Take the transient spikes off the drum-hit tracks, cleanly, so the master limiter can rest.

  python clip_drums.py <report.json>

A 4x-oversampled soft-knee clipper: linear up to 3 dB under the new ceiling,
then a tanh shoulder that never passes it. Only the first milliseconds of each
hit ever reach the shoulder. Rewrites the files in place (originals kept as
<id>.unclipped.wav the first time) and updates peak_db in the report.
"""
import json
import os
import shutil
import sys

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

REDUCE = {'kick': 3.0, 'snare': 5.0, 'djembe': 6.0, 'congas': 4.0, 'crash': 3.0}
R = json.load(open(sys.argv[1], encoding='utf-8'))


def soft_clip(x, ceiling):
    k = ceiling * 10 ** (-3 / 20)                 # knee: 3 dB under the ceiling
    a = np.abs(x)
    over = a > k
    y = x.copy()
    y[over] = np.sign(x[over]) * (k + (ceiling - k) * np.tanh((a[over] - k) / (ceiling - k)))
    return y


for r in R:
    if r['id'] not in REDUCE:
        continue
    src = r['file'].replace('.wav', '.unclipped.wav')
    if not os.path.exists(src):
        shutil.copyfile(r['file'], src)
    x, fs = sf.read(src, always_2d=True)
    peak = np.abs(x).max()
    ceiling = peak * 10 ** (-REDUCE[r['id']] / 20)
    up = resample_poly(x, 4, 1, axis=0)
    y = resample_poly(soft_clip(up, ceiling), 1, 4, axis=0)[: len(x)]
    # loudness kept: the clip took peaks, not body
    rms_in, rms_out = np.sqrt(np.mean(x ** 2)), np.sqrt(np.mean(y ** 2))
    sf.write(r['file'], y.astype(np.float32), fs, subtype='PCM_24')
    r['peak_db'] = float(20 * np.log10(np.abs(y).max()))
    print(f'{r["id"]:8s} peak {20 * np.log10(peak):+5.1f} -> {r["peak_db"]:+5.1f} dBFS, rms {20 * np.log10(rms_out / rms_in):+.2f} dB')
json.dump(R, open(sys.argv[1], 'w', encoding='utf-8'), indent=1)
