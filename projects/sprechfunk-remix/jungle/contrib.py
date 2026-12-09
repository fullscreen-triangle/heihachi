"""Each track's own loudness per section (fader gain applied, inserts not), to find who is loud where.

  python contrib.py <session.json> [section names...]
"""
import json
import sys

import numpy as np

from common import N, load
from measure_lib import blocks, lufs

S = json.load(open(sys.argv[1], encoding='utf-8'))
want = sys.argv[2:] or ['intro 1', 'intro 2', 'build 1', 'drop 1a', 'drop 1b', 'break 1a', 'outro 1', 'outro 2']
fs = S['sample_rate']
bar = fs * 240 / S['tempo']
secs = [s for s in S['sections'] if s['name'] in want]
print(f'{"track":40s}' + ''.join(f'{s["name"]:>10s}' for s in secs))
for t in S['tracks']:
    x = load(t['file'])
    y = np.zeros((N, 2), np.float32)
    for c in t['clips']:
        y[c['start']:c['start'] + c['length']] += x[c['source']:c['source'] + c['length']]
    y *= 10 ** (t['gain_db'] / 20)
    row = f'{t["id"][:40]:40s}'
    for s in secs:
        seg = y[int(s['start_bar'] * bar): int(s['end_bar'] * bar)]
        if np.abs(seg).max() < 1e-5:
            row += f'{"":>10s}'
            continue
        row += f'{lufs(blocks(seg, fs, 3.0, 0.5)).max():10.1f}'
    print(row)
