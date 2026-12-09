"""Check the generated tracks: where their hits land on the grid, and the chant's pitches."""
import json
import sys

import librosa
import numpy as np

from common import BAR, N, NOTE, SR, STEP, bar_step, fr, load, pitch_track

R = {r['id']: r for r in json.load(open(sys.argv[1], encoding='utf-8'))}


def song(tid):
    r = R[tid]
    x = load(r['file'])
    y = np.zeros((N, 2), np.float32)
    for c in r['clips']:
        y[c['start']:c['start'] + c['length']] += x[c['source']:c['source'] + c['length']]
    return y


def grid(tid, b0, nb, lag=0.0):
    y = song(tid).mean(1)[fr(bar_step(b0)): fr(bar_step(b0 + nb))]
    o = librosa.onset.onset_detect(y=y, sr=SR, hop_length=128, units='samples', backtrack=True, delta=0.05)
    hist = np.zeros(16)
    off = []
    for s in o:
        st = s / STEP - lag
        k = int(round(st))
        off.append(st - k)
        hist[k % 16] += 1
    return ' '.join(f'{int(h)}' if h else '.' for h in hist), (np.mean(np.abs(off)) * STEP / SR * 1000 if off else 0)


for tid, b0 in (('kick', 50), ('snare', 50), ('djembe', 18), ('congas', 26), ('sub-bass-rhythm', 50), ('low-bass-rhythm', 50),
                ('mid-top-synth-bass-all-rhythm', 50), ('mid-top-synth-bass-all-rhythm', 34), ('surge-lead-synth-dry-rhythm', 38),
                ('jungle-hats', 50), ('funk-break', 82)):
    h, ms = grid(tid, b0, 8)
    print(f'{tid:32s} bars {b0}-{b0 + 7}: {h}   mean |offset| {ms:4.1f} ms')

# chant and choir pitches against the chord of their bar
names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
for tid, bars in (('chant', (3, 19, 21, 99)), ('choir', (5, 20, 46, 47, 48, 49))):
    y = song(tid).mean(1)
    for b in bars:
        seg = y[fr(bar_step(b)): fr(bar_step(b + 1))].astype(np.float64)
        if np.abs(seg).max() < 1e-3:
            print(f'{tid} bar {b}: silent')
            continue
        f0, _ = pitch_track(seg)
        v = f0[~np.isnan(f0)]
        if not len(v):
            print(f'{tid} bar {b}: no pitch found')
            continue
        pcs = np.round(librosa.hz_to_midi(v)) % 12
        cents = (librosa.hz_to_midi(v) - np.round(librosa.hz_to_midi(v))) * 100
        top = np.bincount(pcs.astype(int), minlength=12)
        print(f'{tid} bar {b}: voiced {len(v)} frames, pitch classes ' +
              ' '.join(f'{names[i]}:{top[i]}' for i in np.argsort(top)[::-1][:4] if top[i]) +
              f', median |cents off| {np.median(np.abs(cents)):.0f}')
