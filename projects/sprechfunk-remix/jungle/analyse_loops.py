"""The original drum loops on a 174-BPM sixteenth grid.

Per loop: tempo estimate, the first strong onset, and per-step hit strength
(low band = kick, mid = snare/body, high = hats) folded over 1-bar cycles,
so the pattern each loop plays is readable as 16 numbers.
"""
import glob
import os

import librosa
import numpy as np
from scipy.signal import butter, sosfilt

STEMS = r'C:\Users\kunda\Documents\audio\heihachi\samples\NEONLIGHT-SPRECH FUNK_Remix Stems'
SR = 44100
STEP = 60 / 174 / 4


def band(y, lo, hi):
    if lo and hi:
        sos = butter(4, [lo, hi], btype='band', fs=SR, output='sos')
    elif lo:
        sos = butter(4, lo, btype='high', fs=SR, output='sos')
    else:
        sos = butter(4, hi, btype='low', fs=SR, output='sos')
    return sosfilt(sos, y)


def env(y):
    hop = 128
    e = np.sqrt(np.convolve(y ** 2, np.ones(hop) / hop, mode='same'))[::hop]
    d = np.maximum(np.diff(e, prepend=e[0]), 0)
    return d, SR / hop


for f in sorted(glob.glob(os.path.join(STEMS, '*DRUMS*.wav')) + glob.glob(os.path.join(STEMS, '*Drums.wav'))):
    name = os.path.basename(f).replace('NL_SF_Remix_', '')
    y, _ = librosa.load(f, sr=SR, mono=True)
    dur = len(y) / SR
    nz = np.flatnonzero(np.abs(y) > 0.01 * np.abs(y).max())
    first = nz[0] / SR if len(nz) else 0
    last = nz[-1] / SR if len(nz) else 0
    tempo = librosa.feature.tempo(y=y, sr=SR, start_bpm=174)[0] if dur > 4 else 0
    print(f'\n{name}: {dur:.2f}s, sound {first:.3f}-{last:.3f}s ({(last - first) / (16 * STEP):.2f} bars at 174), tempo~{tempo:.1f}')
    if dur < 4:
        continue
    for lab, lo, hi in (('low <150', 0, 150), ('mid 150-2k', 150, 2000), ('high >6k', 6000, 0)):
        d, fr = env(band(y, lo, hi))
        nbars = int((last - first) / (16 * STEP))
        grid = np.zeros(16)
        for b in range(max(nbars, 1)):
            for s in range(16):
                t = first + (b * 16 + s) * STEP
                a, z = int((t - 0.012) * fr), int((t + 0.012) * fr)
                if z < len(d):
                    grid[s] += d[max(a, 0):z].max()
        grid /= grid.max() + 1e-12
        print(f'  {lab:11s}', ' '.join(f'{int(round(g * 9))}' for g in grid))
