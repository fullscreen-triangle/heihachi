"""Set bus gains (and the master input) from a render that kept its buses.

  python tune.py <session.json> <render dir> <out session.json> [master target LUFS]

Each bus is brought to a target loudness (loudest 3 s) in the section where it
matters; the master input then moves the drop to the master target.
"""
import json, os, sys
import numpy as np, soundfile as sf
from measure_lib import blocks, lufs

S = json.load(open(sys.argv[1], encoding='utf-8'))
D, OUT = sys.argv[2], sys.argv[3]
MASTER = float(sys.argv[4]) if len(sys.argv) > 4 else None
bar = S['sample_rate'] * 240 / S['tempo']
SEC = {x['name']: x for x in S['sections']}
TARGET = {   # bus: (section, LUFS short-term max, before the master)
    'drums': ('drop 1a', -12.0), 'bass': ('drop 1a', -11.5), 'synth': ('drop 1a', -17.5),
    'pad': ('intro 1', -16.5), 'fx': ('intro 1', -19.5), 'voice': ('intro 1', -17.0),
}


def st(path, sec):
    x, fs = sf.read(path, always_2d=True)
    s = SEC[sec]
    seg = x[int(s['start_bar'] * bar): int(s['end_bar'] * bar)]
    return lufs(blocks(seg, fs, 3.0, 0.5)).max()


for b in (S["buses"] if MASTER is None else []):
    if b['id'] in TARGET:
        sec, t = TARGET[b['id']]
        m = st(os.path.join(D, f'bus-{b["id"]}.wav'), sec)
        b['gain_db'] = round(b['gain_db'] + (t - m), 1)
        print(f'bus {b["id"]:6s} {sec:8s} {m:6.1f} -> {t:6.1f}: gain {b["gain_db"]:+.1f} dB')
if MASTER is not None:
    lim = next((i for i in S['master']['inserts'] if i['type'] == 'clip'), None) or next(i for i in S['master']['inserts'] if i['type'] == 'limiter')
    m = st(os.path.join(D, 'master.wav'), 'drop 1a')
    lim['input_db'] = round(lim['input_db'] + (MASTER - m), 1)
    print(f'master drop 1a {m:6.1f} -> {MASTER}: {lim["type"]} input {lim["input_db"]:+.1f} dB')
json.dump(S, open(OUT, 'w', encoding='utf-8'), indent=1)
