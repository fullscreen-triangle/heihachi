#!/bin/bash
# build -> bus tuning -> master tuning -> final render + measurement (scratch studio only)
set -e
cd "$(dirname "$0")"
P="/c/Users/kunda/AppData/Local/Python/pythoncore-3.14-64/python.exe"
TARGET=${1:--7.5}
B=../studio-layers-home/projects/sprechfunk-remix/bounces
clean() { find $B -mindepth 1 -maxdepth 1 -type d -exec rm -rf {} + 2>/dev/null || true; }
lim() { "$P" -c "
import json,sys; s=json.load(open(sys.argv[1],encoding='utf-8'))
for i in s['master']['inserts']:
    if i['type'] in ('limiter','clip'):
        i['bypass']=sys.argv[3]=='off'
        if sys.argv[3]=='off' and i['type']=='clip': s['master']['gain_db']=i['input_db']
json.dump(s,open(sys.argv[2],'w',encoding='utf-8'),indent=1)" "$1" "$2" "$3"; }
clean
"$P" build_session.py "/c/Users/kunda/Documents/Heihachi Studio/projects/sprechfunk-remix/session.json" report.json session.jungle.json 0.0 | tail -1
lim session.jungle.json session.nolim.json off
M=$(node render.mjs session.nolim.json buses); "$P" tune.py session.nolim.json "$(dirname "$M")" session.tuned.json
lim session.tuned.json session.tuned.json on
clean; M=$(node render.mjs session.tuned.json); "$P" tune.py session.tuned.json "$(dirname "$M")" session.final.json $TARGET | tail -1
clean; M=$(node render.mjs session.final.json); "$P" measure.py "$M" session.final.json
cp "$M" ../final-master.wav
lim session.final.json session.prelim.json off
clean; M2=$(node render.mjs session.prelim.json); cp "$M2" ../prelim-master.wav
"$P" -c "
import json,numpy as np,soundfile as sf,sys
x,fs=sf.read(sys.argv[1],always_2d=True); S=json.load(open('session.final.json',encoding='utf-8')); bar=fs*240/174
print('master limiter work per section (pre-limiter peak over the -1 dB ceiling; share of 10 ms windows over it):')
for s in S['sections']:
    seg=x[int(s['start_bar']*bar):int(s['end_bar']*bar)]; pk=20*np.log10(np.abs(seg).max())
    m=np.abs(seg).max(1); w=441; k=len(m)//w; busy=(m[:k*w].reshape(k,w).max(1)>10**(-1/20)).mean()
    print(f'  {s[\"name\"]:10s} up to {max(pk+1,0):4.1f} dB, busy {busy*100:4.1f}%')" "$M2"
clean
