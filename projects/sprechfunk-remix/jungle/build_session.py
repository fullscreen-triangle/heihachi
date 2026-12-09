"""The techno-jungle session: the generated tracks, their levels, inserts and the master.

  python build_session.py <live session.json> <report.json> <out session.json> [master_input_db]

Levels by measurement: each track's active RMS (or peak, for one-shot drums) is
brought to a target; stem groups (bass, lead, pads) keep their original balance
among themselves and move together. Keeps name, tempo, sections and reference
of the live session; replaces its tracks.
"""
import json
import sys

import numpy as np

from common import N, SR, bar_step, fr, load

LIVE, REPORT, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
MASTER_IN = float(sys.argv[4]) if len(sys.argv) > 4 else 4.0
S = json.load(open(LIVE, encoding='utf-8'))
R = json.load(open(REPORT, encoding='utf-8'))

COLOUR = {'drums': '#e05a3c', 'bass': '#3c7be0', 'synth': '#b05ae0', 'pad': '#3fb3a8', 'voice': '#e0b03c', 'fx': '#8aa04a'}


from plan_rules import B, D, I1, I2, PLAN, comp, delay, eq, lim, pcomp, sat, verb  # noqa: F401


def song(r):
    x = load(r['file'])
    y = np.zeros((N, 2), np.float32)
    for c in r['clips']:
        y[c['start']:c['start'] + c['length']] += x[c['source']:c['source'] + c['length']]
    return y


def active_rms(y):
    w = int(0.05 * SR)
    m = y.mean(1)
    k = len(m) // w
    blocks = np.sqrt(np.mean(m[:k * w].reshape(k, w) ** 2, axis=1))
    act = blocks > 10 ** (-60 / 20)
    return 20 * np.log10(np.sqrt(np.mean(blocks[act] ** 2)) + 1e-12) if act.any() else -120


from measure_lib import blocks, lufs

fs = S['sample_rate']
barf = fs * 240 / S['tempo']
SEC = {x['name']: x for x in S['sections']}


def sec_lufs(y, name):
    x = SEC[name]
    seg = y[int(x['start_bar'] * barf): int(x['end_bar'] * barf)]
    return lufs(blocks(seg, fs, 3.0, 0.5)).max()


sig, gain = {}, {}
for r in R:
    sig[r['id']] = song(r)
groups = {}
for r in R:
    rule = PLAN[r['id']][0]
    if rule[0] == 'lufs':
        gain[r['id']] = rule[2] - sec_lufs(sig[r['id']], rule[1])
    else:
        groups.setdefault(rule[1], (rule[2], rule[3], []))[2].append(r)
# a group keeps its stems' balance: the original level is the file level + its trim
for name, (sec, target, members) in groups.items():
    tot = sum(sig[r['id']] * 10 ** (r['trim_db'] / 20) for r in members)
    g = target - sec_lufs(tot, sec)
    for r in members:
        gain[r['id']] = r['trim_db'] + g

file_peak = {r['id']: 20 * np.log10(np.abs(load(r['file'])).max() + 1e-12) for r in R}
for r in R:
    for i in PLAN[r['id']][1]:
        if i['type'] == 'limiter' and 'shave_db' in i:
            i['ceiling_db'] = round(float(file_peak[r['id']] - i.pop('shave_db')), 1)
        if i['type'] == 'compressor' and 'below_peak_db' in i:
            i['threshold_db'] = round(float(file_peak[r['id']] - i.pop('below_peak_db')), 1)

tracks = []
for r in R:
    tracks.append({
        'id': r['id'], 'name': r['name'], 'file': r['file'], 'role': r['role'], 'colour': COLOUR[r['bus']],
        'offset': 0, 'frames': r['frames'], 'channels': 2, 'bus': r['bus'], 'clips': r['clips'],
        'gain_db': round(float(gain[r['id']]), 1), 'pan': 0.0, 'mute': False, 'solo': False,
        'inserts': PLAN[r['id']][1],
    })

KEYS = ['kick', 'snare']
buses = [
    {'id': 'drums', 'name': 'drums', 'gain_db': 0.0, 'pan': 0.0, 'mute': False, 'solo': False,
     'inserts': [comp(threshold_db=-12, ratio=2.5, attack_ms=12, release_ms=90, knee_db=6, makeup_db=1.5, mix=0.45)]},
    {'id': 'bass', 'name': 'bass', 'gain_db': 0.0, 'pan': 0.0, 'mute': False, 'solo': False,
     'inserts': []},   # ducking and peak control are in the files (bass_dyn.py)
    {'id': 'synth', 'name': 'synth', 'gain_db': 0.0, 'pan': 0.0, 'mute': False, 'solo': False,
     'inserts': [comp(threshold_db=-7, ratio=2, attack_ms=1, release_ms=70, knee_db=6, makeup_db=0, mix=1.0, sidechain=KEYS)]},
    {'id': 'pad', 'name': 'pad', 'gain_db': 0.0, 'pan': 0.0, 'mute': False, 'solo': False, 'inserts': []},
    {'id': 'voice', 'name': 'voice', 'gain_db': 0.0, 'pan': 0.0, 'mute': False, 'solo': False, 'inserts': []},
    {'id': 'fx', 'name': 'fx', 'gain_db': 0.0, 'pan': 0.0, 'mute': False, 'solo': False, 'inserts': []},
]
master = {'gain_db': 0.0, 'pan': 0.0, 'mute': False, 'solo': False, 'inserts': [
    eq(hp_hz=22),
    {'type': 'clip', 'input_db': MASTER_IN, 'ceiling_db': -1.0, 'knee_db': 3.0, 'bypass': False},
    {'type': 'limiter', 'ceiling_db': -1.0, 'release_ms': 80.0, 'lookahead_ms': 5.0, 'input_db': 0.0, 'bypass': False},
]}
old_bus = {b['id']: b for b in S['buses']}
for b in buses:
    b['colour'] = old_bus.get(b['id'], {}).get('colour', COLOUR.get(b['id'], '#888888'))
if 'send' in old_bus:   # kept (empty) so nothing that names it breaks
    buses.append({**old_bus['send'], 'gain_db': 0.0, 'mute': False, 'solo': False, 'inserts': []})
new = dict(S)
new['tracks'] = tracks
new['buses'] = buses
new['master'] = master
json.dump(new, open(OUT, 'w', encoding='utf-8'), indent=1)
for t in tracks:
    print(f'{t["id"]:40s} {t["bus"]:6s} {t["gain_db"]:+6.1f} dB')
print(f'{len(tracks)} tracks -> {OUT}')
