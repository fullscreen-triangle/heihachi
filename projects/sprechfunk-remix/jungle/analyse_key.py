"""Key and chords of the Sprech Funk stems, from chroma (CQT), per bar at 174 BPM.

Stems are aligned to the song from frame 0 (the arranger placed them there).
Prints the summed chroma per stem, a Krumhansl key estimate over pads+bass,
and the strongest triad per 2-bar block for the pads and the bass.
"""
import glob
import os
import sys

import librosa
import numpy as np

STEMS = r'C:\Users\kunda\Documents\audio\heihachi\samples\NEONLIGHT-SPRECH FUNK_Remix Stems'
NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
BAR = 240 / 174
SR = 22050


def stem(part):
    m = [f for f in glob.glob(os.path.join(STEMS, '*.wav')) if part.lower() in os.path.basename(f).lower()]
    return m[0]


def chroma(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    c = librosa.feature.chroma_cqt(y=y, sr=SR, hop_length=512, bins_per_octave=36)
    rms = librosa.feature.rms(y=y, hop_length=512)[0][: c.shape[1]]
    return c[:, : len(rms)] * rms, len(y) / SR


MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def key_of(v):
    best = []
    for i in range(12):
        best.append((np.corrcoef(v, np.roll(MAJ, i))[0, 1], f'{NAMES[i]} major'))
        best.append((np.corrcoef(v, np.roll(MIN, i))[0, 1], f'{NAMES[i]} minor'))
    best.sort(reverse=True)
    return best[:3]


def triads():
    out = []
    for r in range(12):
        for q, iv in (('', (0, 4, 7)), ('m', (0, 3, 7)), ('sus2', (0, 2, 7)), ('5', (0, 7))):
            t = np.zeros(12)
            for i in iv:
                t[(r + i) % 12] = 1
            out.append((f'{NAMES[r]}{q}', t / np.linalg.norm(t)))
    return out


TRI = triads()


def chord_of(v):
    if v.sum() <= 1e-9:
        return '-'
    v = v / np.linalg.norm(v)
    s = sorted(((float(v @ t), n) for n, t in TRI), reverse=True)
    return f'{s[0][1]}({s[0][0]:.2f})'


parts = sys.argv[1:] or ['FM8 Flute Pad_dry', 'Killer Atmo', 'Metal Drone', 'low Bass', 'Sub Bass.wav', 'Surge Lead Synth_dry',
                         'Mid + Top Synth Bass ALL', 'chopped Radiovoice', 'ahhh_katha', 'Stab Duuh', 'Duuh+ahhh']
total = np.zeros(12)
per = {}
for p in parts:
    c, dur = chroma(stem(p))
    v = c.sum(axis=1)
    per[p] = (c, dur)
    top = np.argsort(v)[::-1][:5]
    print(f'{p[:28]:28s} {dur:6.1f}s  top: {" ".join(NAMES[i] + f"{v[i] / v.max():.2f}" for i in top)}  key: {key_of(v)[0][1]}')
    if any(k in p for k in ('Flute', 'Atmo', 'low Bass', 'Sub Bass')):
        total += v / v.sum()
print('pads+bass key:', key_of(total))

fps = SR / 512
for p in ('FM8 Flute Pad_dry', 'Killer Atmo', 'low Bass', 'Surge Lead Synth_dry', 'Mid + Top Synth Bass ALL'):
    c, dur = per[p]
    nb = int(dur / BAR)
    row = []
    for b in range(0, nb, 2):
        a, z = int(b * BAR * fps), int((b + 2) * BAR * fps)
        row.append(f'{b + 1}:{chord_of(c[:, a:z].sum(axis=1))}')
    print(f'\n{p}:', ' '.join(row))
