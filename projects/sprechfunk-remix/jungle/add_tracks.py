"""Add tracks from a report to the live studio session, leave everything else as it is, render, measure.

  python add_tracks.py <report.json> <id> [<id> ...]

Levels and inserts come from build_session.PLAN (the same rules a full rebuild
uses). The live session is backed up once as session.before-transitions.json.
Mutes and solos of other tracks are kept. Never prints the studio token.
"""
import json
import os
import sys
import time
import urllib.request

import numpy as np

from common import N, PROJ, load
from measure_lib import blocks, lufs
from plan_rules import PLAN

REPORT, IDS = sys.argv[1], sys.argv[2:]
HOME = os.path.dirname(os.path.dirname(PROJ))
inst = json.load(open(os.path.join(HOME, '.heihachi', 'studio.json'), encoding='utf-8'))
BASE = f'http://127.0.0.1:{inst["port"]}'


def call(method, path, body=None):
    req = urllib.request.Request(BASE + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={'Authorization': f'Bearer {inst["token"]}', 'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            t = r.read().decode()
    except urllib.error.HTTPError as e:
        raise SystemExit(f'{method} {path}: {e.code} {e.read().decode()[:300]}')
    return json.loads(t) if t else None


def song(r):
    x = load(r['file'])
    y = np.zeros((N, 2), np.float32)
    for c in r['clips']:
        y[c['start']:c['start'] + c['length']] += x[c['source']:c['source'] + c['length']]
    return y


live = call('GET', '/api/app/session')
if 'sprech' not in str(live['name']).lower():
    raise SystemExit(f'the open project is {live["name"]}')
backup = os.path.join(PROJ, 'session.before-transitions.json')
if not os.path.exists(backup):
    json.dump(live, open(backup, 'w', encoding='utf-8'), indent=1)

R = {r['id']: r for r in json.load(open(REPORT, encoding='utf-8'))}
fs = live['sample_rate']
barf = fs * 240 / live['tempo']
SEC = {x['name']: x for x in live['sections']}
colour = {b['id']: b.get('colour', '#888888') for b in live['buses']}
tracks = [t for t in live['tracks'] if t['id'] not in IDS]
for tid in IDS:
    r = R[tid]
    rule, inserts = PLAN[tid]
    y = song(r)
    sec = SEC[rule[1]]
    seg = y[int(sec['start_bar'] * barf): int(sec['end_bar'] * barf)]
    gain = rule[2] - lufs(blocks(seg, fs, 3.0, 0.5)).max()
    peak = 20 * np.log10(np.abs(load(r['file'])).max() + 1e-12)
    inserts = json.loads(json.dumps(inserts))
    for i in inserts:
        if i['type'] == 'compressor' and 'below_peak_db' in i:
            i['threshold_db'] = round(float(peak - i.pop('below_peak_db')), 1)
    tracks.append({'id': tid, 'name': r['name'], 'file': r['file'], 'role': r['role'], 'colour': colour.get(r['bus'], '#888888'),
                   'offset': 0, 'frames': r['frames'], 'channels': 2, 'bus': r['bus'], 'clips': r['clips'],
                   'gain_db': round(float(gain), 1), 'pan': 0.0, 'mute': False, 'solo': False, 'inserts': inserts})
    print(f'{tid:16s} {r["bus"]:6s} {gain:+6.1f} dB  ({rule[1]} alone at {rule[2]} LUFS)')
live['tracks'] = tracks
call('PUT', '/api/app/session', live)
print(f'now {len(call("GET", "/api/app/session")["tracks"])} tracks')

while call('GET', '/api/app/render/status')['rendering']:
    time.sleep(5)
rev = call('POST', '/api/app/render', {'keep': 'master'})['revision']
t0 = time.time()
while True:
    time.sleep(5)
    st = call('GET', '/api/app/render/status')
    if not st['rendering']:
        break
print(f'rendered {rev} in {time.time() - t0:.0f} s')
print(os.path.join(PROJ, 'bounces', rev, 'master.wav'))
