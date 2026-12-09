"""Clean dynamics for the bass group, offline: duck under the kick, then a smooth group limiter.

  python bass_dyn.py <report.json> [plr_db]

The bass notes start on the kicks (that is the rhythm), so their attacks stack
with the kick. Here, one gain curve for all eight bass tracks:
  - under each kick the bass dips 12 dB (6 dB under the ghost kick) and blooms
    back over 90 ms; under each snare it dips 3 dB;
  - a lookahead limiter on the summed group (3 ms attack ramp, 120 ms release)
    holds its peak-to-loudness ratio to plr_db (default 9).
The same curve on every track keeps their balance. Originals kept as <id>.raw.wav.
"""
import json
import os
import shutil
import sys

import numpy as np
import soundfile as sf
from scipy.ndimage import minimum_filter1d, uniform_filter1d

from common import N, SR, STEP, bar_step, fr
from measure_lib import blocks, lufs

R = json.load(open(sys.argv[1], encoding='utf-8'))
PLR = float(sys.argv[2]) if len(sys.argv) > 2 else 9.0
DROPS = list(range(50, 98)) + list(range(114, 170))
KICK = [(0, 0.25), (10, 0.25), (16, 0.25), (23, 0.5), (26, 0.25)]      # (step in 2 bars, gain at the dip)
SNARE = [4, 12, 20, 28]
bass = [r for r in R if r['bus'] == 'bass']


def raw(r):
    p = r['file'].replace('.wav', '.raw.wav')
    if not os.path.exists(p):
        shutil.copyfile(r['file'], p)
    return p


def song(r):
    x, _ = sf.read(raw(r), always_2d=True, dtype='float32')
    y = np.zeros((N, 2), np.float32)
    for c in r['clips']:
        y[c['start']:c['start'] + c['length']] += x[c['source']:c['source'] + c['length']]
    return y, x


# the duck curve
duck = np.ones(N, np.float32)


def dip(at, depth_gain, hold_ms, rec_ms):
    a = at - int(0.001 * SR)
    down = int(0.002 * SR)
    hold = int(hold_ms / 1000 * SR)
    rec = int(rec_ms / 1000 * SR)
    shape = np.concatenate([np.linspace(1, depth_gain, down), np.full(hold, depth_gain),
                            depth_gain + (1 - depth_gain) * (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, rec)))])
    seg = duck[a:a + len(shape)]
    np.minimum(seg, shape[:len(seg)], out=seg)


for b in DROPS:
    two = (b - 50) % 2 if b < 114 else (b - 114) % 2
    s0 = bar_step(b) - 16 * two
    for st, g in KICK:
        if 16 * two <= st < 16 * (two + 1):
            dip(fr(s0 + st), g, 25, 90)
    for st in SNARE:
        if 16 * two <= st < 16 * (two + 1):
            dip(fr(s0 + st), 10 ** (-3 / 20), 10, 60)

total = np.zeros((N, 2), np.float32)
songs = {}
for r in bass:
    y, _ = song(r)
    songs[r['id']] = y
    total += y * 10 ** (r['trim_db'] / 20)          # the stems' own balance
total *= duck[:, None]

# the group limiter: ceiling = loudness of the drop + PLR
bar = SR * 240 / 174
seg = total[int(49 * bar): int(65 * bar)]
L = lufs(blocks(seg, SR, 3.0, 0.5)).max()
ceiling = 10 ** ((L + PLR) / 20)
peak = np.abs(total).max(1)
need = np.minimum(1.0, ceiling / np.maximum(peak, 1e-9))
look = int(0.004 * SR)
g = minimum_filter1d(need, size=2 * look + 1, origin=0)          # reach the minimum before the peak arrives
g = uniform_filter1d(g, size=int(0.003 * SR))                    # 3 ms ramps, no steps
rel = np.exp(-1 / (0.12 * SR))
out = g.copy()
for i in range(1, len(out)):                                    # release: slow way back up
    if out[i] > out[i - 1]:
        out[i] = out[i - 1] * rel + out[i] * (1 - rel)
gain = np.minimum(out, g) * duck
print(f'bass group: drop loudness {L:.1f} LUFS, peak {20 * np.log10(np.abs(seg).max()):+.1f} -> ceiling {L + PLR:+.1f} dBFS; '
      f'limiter reaches {20 * np.log10(g.min()):.1f} dB at most, works {np.mean(g < 0.999) * 100:.1f}% of the time')

for r in bass:
    y = songs[r['id']] * gain[:, None]
    _, x = song(r)
    data = np.zeros_like(x)
    for c in r['clips']:
        data[c['source']:c['source'] + c['length']] = y[c['start']:c['start'] + c['length']]
    sf.write(r['file'], data, SR, subtype='PCM_24')
print(f'wrote {len(bass)} bass tracks')
