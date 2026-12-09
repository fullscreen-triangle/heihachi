"""Techno-jungle rework of sprechfunk-remix: every track, rendered into song time.

  python jungle.py <base session.json> <report.json>

Reads the base session only for where the original stems play (the arrangement
as the record, before any swing). Writes compact files to <project>/derived/jungle
and a report: per track its clips, bus, role and what it is made of.

Sources: the original stems (pads, bass, lead, voices, drum loops, djembe, kick,
snare) and the sample collection (one-shots and a conga loop). Nothing is
synthesised; hits are cut from recordings and placed on the grid.

Form (1-based bars):
  intro 1   1-17   atmosphere only: pads, rain, birds, kalimba on the chords, chant
  intro 2  18-33   the rhythm enters on djembe (18), congas (26); chant on the rhythm
  build    34-49   hats (34), shaker + jungle hats (42), lead and bass on the rhythm, roll 46-49
  drop 1   50-97   kick + snare + bass on the rhythm; djembe back at 66, funk break 82
  break    98-113  atmosphere (98), rhythm returns (106), roll in 113
  drop 2  114-169  as drop 1, funk break 130, djembe + congas 146
  outro   170-198  kick/snare/bass out (170), djembe only (178), atmosphere (186-198)
"""
import sys

import numpy as np

from common import (BAR, N, NOTE, SR, STEP, add, bar_step, fade, fr, heard_pitch, highpass, load, lowpass, nearest_tone,
                    pitch_track, psola, resample_pitch, sample, save_json, song_signal, stem, write_track)
import json
import librosa

BASE, REPORT = sys.argv[1], sys.argv[2]
S = json.load(open(BASE, encoding='utf-8'))
TR = {t['id']: t for t in S['tracks']}
rng = np.random.default_rng(174)
out = []


def bars(a, b):
    return list(range(a, b + 1))


def emit(tid, y, **meta):
    r = write_track(tid, y)
    r.update(meta)
    out.append(r)
    print(f'{tid:22s} {len(r["clips"]):3d} clips, peak {r["peak_db"]:6.1f} dBFS')


# ------------------------------------------------------------------ the rhythm
# Two bars, sixteenth steps. The kick is the original kick loop (stem), so its
# hits are the rhythm: K 0, 10 | 0, (7), 10; the snare answers on 4 and 12.
KICK = [0, 10, 16, 23, 26]
SNARE = [4, 12, 20, 28]
BASS_PAT = [(0, 3.5), (7, 2.75), (10, 1.75), (14, 1.75)]           # per bar
LEAD_PAT = [(0, 1.75), (4, 1.75), (7, 1.75), (10, 1.75), (12, 1.75), (14, 1.75)]

DROPS = bars(50, 97) + bars(114, 169)
PHRASE_END = [b for b in DROPS if (b - (50 if b < 114 else 114)) % 8 == 7]


# ------------------------------------------------------------------ hits from recordings
def onsets_of(x, lo_s=0.0, hi_s=None, delta=0.07):
    m = x.mean(1)
    a, z = int(lo_s * SR), int((hi_s or len(m) / SR) * SR)
    o = librosa.onset.onset_detect(y=m[a:z], sr=SR, hop_length=256, units='samples', backtrack=True, delta=delta)
    return [a + int(i) for i in o]


def cut(x, at, length_s, a_ms=0.5, r_ms=25):
    return fade(x[max(at - int(0.002 * SR), 0): at + int(length_s * SR)], a_ms, r_ms)


def band_ratio(seg, lo, hi):
    sp = np.abs(np.fft.rfft(seg.mean(1), 8192)) ** 2
    f = np.fft.rfftfreq(8192, 1 / SR)
    return sp[(f >= lo) & (f < hi)].sum() / (sp.sum() + 1e-12)


def normalise(seg, peak=0.9):
    return seg * (peak / (np.abs(seg).max() + 1e-12))


# djembe: the original stem plays 89.8-108.7 s; bass tones and slaps from there
dj = load(stem('Djembe DRUMS'))
dj_hits = []
for o in onsets_of(dj, 89.5, 108.8):
    seg = cut(dj, o, 0.32)
    if np.abs(seg).max() < 0.15 * np.abs(dj).max():
        continue
    dj_hits.append((band_ratio(seg, 40, 180), band_ratio(seg, 2500, 12000), seg))
dj_hits.sort(key=lambda h: -h[0])
DJ_BASS = [normalise(h[2]) for h in dj_hits[:3]]
DJ_SLAP = [normalise(h[2]) for h in sorted(dj_hits, key=lambda h: -h[1])[:3]]
DJ_TONE = [normalise(h[2], 0.6) for h in dj_hits[len(dj_hits) // 2: len(dj_hits) // 2 + 2]]
print(f'djembe: {len(dj_hits)} hits; bass/slap/tone chosen')

# congas: a recorded conga loop from the collection, cut into hits
cg = load(sample(r'Loops\Disco and Funk\Percussion\BRO_127_Congas_Shock_1.wav'))
cg_hits = []
for o in onsets_of(cg):
    seg = cut(cg, o, 0.22)
    if np.abs(seg).max() < 0.25 * np.abs(cg).max():
        continue
    sp = np.abs(np.fft.rfft(seg.mean(1), 8192))
    cen = (sp * np.fft.rfftfreq(8192, 1 / SR)).sum() / (sp.sum() + 1e-12)
    cg_hits.append((cen, seg))
cg_hits.sort(key=lambda h: h[0])
CG_LOW = [normalise(h[1], 0.75) for h in cg_hits[:2]]
CG_HIGH = [normalise(h[1], 0.75) for h in cg_hits[-3:]]
print(f'congas: {len(cg_hits)} hits')

# snares: the stem snare's main hit, layered with a drum-and-bass snare
sn = load(stem('Snare Drum DRUMS'))
SN_MAIN = normalise(cut(sn, int(0.726 * SR) - int(0.004 * SR), 0.42, r_ms=60))
boom = normalise(cut(load(sample(r'One Shots\Drum and Bass\Drum\Snare\FAI_BoomSnare_01.wav')), 0, 0.32, r_ms=40))
n = max(len(SN_MAIN), len(boom))
SNARE_HIT = np.zeros((n, 2), np.float32)
SNARE_HIT[:len(SN_MAIN)] += 0.75 * SN_MAIN
SNARE_HIT[:len(boom)] += 0.55 * boom
SNARE_HIT = normalise(SNARE_HIT, 0.9)
RING = normalise(cut(load(sample(r'One Shots\Drum and Bass\Drum\Snare\RW1_Ring_Snare.wav')), 0, 0.16, r_ms=20), 0.8)
CRASH = normalise(load(stem('Impact Crash DRUMS')), 0.85)


# ------------------------------------------------------------------ drums
def kick():
    loop = load(stem('Kick Drum (clipped)'))[: fr(32)] * 0.62        # the stem peaks at +2.7 dBFS
    y = np.zeros((N, 2), np.float32)
    for b in DROPS:
        if (b - 50) % 2 == 0 or b == 114:
            two = 1 if b + 1 in DROPS else 0
            seg = loop[: fr(32 if two else 16)]
            add(y, fade(seg, 0.3, 4), fr(bar_step(b)))
    return y


def snare():
    y = np.zeros((N, 2), np.float32)
    for b in DROPS:
        s0 = bar_step(b)
        for st in (4, 12):
            add(y, SNARE_HIT, fr(s0 + st))
        if b in PHRASE_END:
            big = b in (97, 169)
            for st, g in ((13, .45), (14, .62), (15, .8)) if not big else [(8 + i, .35 + .06 * i) for i in range(8) if i != 4]:
                add(y, RING, fr(s0 + st), g, pan=0.15 if st % 2 else -0.15)
    # the build: quarters, eighths, sixteenths, opening up; last beat empty
    roll = np.zeros((N, 2), np.float32)
    for b, div, g0, g1 in ((46, 4, .35, .45), (47, 2, .45, .6), (48, 1, .55, .75), (49, 1, .7, .95)):
        s0 = bar_step(b)
        steps = [s for s in range(0, 16, div) if not (b == 49 and s >= 12)]
        for i, st in enumerate(steps):
            add(roll, RING if div == 1 else SNARE_HIT * 0.8, fr(s0 + st), g0 + (g1 - g0) * i / max(len(steps) - 1, 1))
    for b, hz in ((46, 1800), (47, 3500), (48, 7000)):
        a, z = fr(bar_step(b)), fr(bar_step(b + 1))
        roll[a:z] = lowpass(roll[a - 2000:z], hz)[2000:] if a > 2000 else roll[a:z]
    y += roll
    # the break's way back in: one bar of sixteenths
    s0 = bar_step(113)
    for i in range(8, 16):
        add(y, RING, fr(s0 + i), .35 + .07 * (i - 8))
    return y


def crash():
    y = np.zeros((N, 2), np.float32)
    for b in (50, 66, 114, 130, 146, 162):
        add(y, CRASH, fr(bar_step(b)))
    return y


def djembe_bars():
    return bars(18, 49) + bars(66, 81) + bars(106, 113) + bars(146, 161) + bars(170, 185)


def djembe():
    y = np.zeros((N, 2), np.float32)
    for b in djembe_bars():
        s0 = bar_step(b)
        two = (b - 18) % 2
        for st in [k - 16 * two for k in KICK if 16 * two <= k < 16 * (two + 1)]:
            add(y, DJ_BASS[(b + st) % 3], fr(s0 + st), 0.95 if st != 7 else 0.6)
        for st in (4, 12):
            add(y, DJ_SLAP[(b + st) % 3], fr(s0 + st), 0.85)
        add(y, DJ_TONE[b % 2], fr(s0 + 14), 0.45, pan=0.2)
    # the way in, at the end of intro 1: two slaps on the last beat
    for st, g in ((12, .5), (14, .7)):
        add(y, DJ_SLAP[st % 3], fr(bar_step(17) + st), g)
    return y


def conga_bars():
    return bars(26, 49) + bars(82, 97) + bars(106, 113) + bars(146, 161) + bars(170, 177)


def congas():
    y = np.zeros((N, 2), np.float32)
    for b in conga_bars():
        s0 = bar_step(b)
        for st, hit, g, p in ((2, 'h', .55, .35), (6, 'h', .7, .35), (8, 'l', .6, -.3), (11, 'l', .75, -.3),
                              (14, 'h', .6, .35), (15, 'h', .4, .35)):
            pool = CG_HIGH if hit == 'h' else CG_LOW
            add(y, pool[(b + st) % len(pool)], fr(s0 + st), g, p)
    # the way in: a sixteenth run on the last beat of bar 25
    for i, st in enumerate((12, 13, 14, 15)):
        add(y, CG_HIGH[i % len(CG_HIGH)], fr(bar_step(25) + st), .35 + .1 * i, .35)
    return y


def loop_track(part, src_bar, loop_bars, where, shift_ms=0.0, fade_in=None):
    """An original drum loop, laid bar by bar from its own bar grid."""
    x = load(stem(part))
    s0 = int(round(src_bar * BAR + shift_ms / 1000 * SR))
    y = np.zeros((N, 2), np.float32)
    runs, run = [], []
    for b in sorted(where):
        if run and b != run[-1] + 1:
            runs.append(run)
            run = []
        run.append(b)
    if run:
        runs.append(run)
    for run in runs:
        for i, b in enumerate(run):
            k = i % loop_bars
            a = s0 + int(round(k * BAR))
            seg = x[a: a + int(round(BAR))].copy()
            if i == 0:
                seg = fade(seg, 3, 0)
            if i == len(run) - 1:
                seg = fade(seg, 0, 30)
            add(y, seg, fr(bar_step(b)))
    return y


# ------------------------------------------------------------------ bass and lead on the rhythm
def note_starts(y, lag=0.0):
    m = librosa.resample(y.mean(1), orig_sr=SR, target_sr=22050)
    o = librosa.onset.onset_detect(y=m, sr=22050, hop_length=256, units='time', delta=0.04)
    return sorted({int(round(t * SR / STEP - lag)) for t in o})


def reslice(y, starts, pattern, where, rel=8.0):
    """Notes of y re-placed on the pattern: each new note copies the note that was
    sounding at that moment from its own attack, cut before the next attack."""
    st = np.array(starts)
    o_ = np.zeros_like(y)
    for b in where:
        for p, d in pattern:
            P = bar_step(b) + p
            win = y[fr(P): fr(P + d)]
            if not len(win) or np.sqrt(np.mean(win ** 2)) < 10 ** (-58 / 20):
                continue
            prev = st[st <= P + 0.25]
            o = int(prev[-1]) if len(prev) and P - prev[-1] <= 4 else P
            nxt = st[st > o]
            avail = (nxt[0] - o) if len(nxt) else 8
            dd = min(d, max(avail - 0.08, 0.6))
            seg = fade(y[fr(o): fr(o + dd)], 1.5 if o != P else 4, rel)
            add(o_, seg, fr(P))
    return o_


def active_bars(y, thr_db=-55):
    res = []
    for b in range(1, 199):
        w = y[fr(bar_step(b)): fr(bar_step(b + 1))]
        if len(w) and np.sqrt(np.mean(w ** 2)) > 10 ** (thr_db / 20):
            res.append(b)
    return res


BASS = ['mid-top-synth-bass-all', 'top-synth-bass-layer-filtered', 'high-voltage-bass', 'low-bass',
        'low-synth-bass-layer-modulatio', 'mid-top-fat-hook', 'sub-bass', 'sub-bass-fat-hook']


def bass_tracks():
    ref = None
    for tid in BASS:
        t = TR.get(tid) or next(v for k, v in TR.items() if k.startswith(tid))
        y = song_signal(t)
        y[fr(bar_step(170)):] = 0                                    # the outro has no bass
        if ref is None:
            ref = note_starts(y)                                      # mid+top ALL: the clearest attacks
        starts = sorted(set(note_starts(y)) | set(ref))
        where = [b for b in active_bars(y) if b >= 34]
        emit(f'{t["id"]}-rhythm', reslice(y, starts, BASS_PAT, where, rel=12 if 'sub' in tid else 8),
             bus='bass', role='bass', name=f'{t["name"]} (on the rhythm)', source=t['file'])


def lead_tracks():
    for tid, keep in (('surge-lead-synth-dry', lambda b: 34 <= b <= 65), ('filtered-saw-synth', lambda b: 50 <= b <= 97)):
        t = TR[tid]
        y = song_signal(t)
        where = [b for b in active_bars(y) if keep(b)]
        emit(f'{tid}-rhythm', reslice(y, note_starts(y, lag=0.6), LEAD_PAT, where, rel=14),
             bus='synth', role='synth', name=f'{t["name"]} (on the rhythm)', source=t['file'])


# ------------------------------------------------------------------ pads (the original chords)
def pad(part, places, fade_bars=1.0):
    x = load(stem(part))
    y = np.zeros((N, 2), np.float32)
    for at, length, fin, fout in places:
        seg = x[: int(round(length * BAR))].copy()
        nin, nout = int(fin * BAR), int(fout * BAR)
        if nin:
            seg[:nin] *= np.linspace(0, 1, nin)[:, None]
        if nout:
            seg[-nout:] *= np.linspace(1, 0, nout)[:, None] ** 1.5
        add(y, seg, fr(bar_step(at)))
    return y


# the flute pad's chords per bar (bars 1-17 of the stem), for kalimba and voices
fl = load(stem('FM8 Flute Pad_dry')).mean(1)
CHORD = {}
TEMPL = {'F5': [5, 0], 'Fm': [5, 8, 0], 'D#5': [3, 10], 'D#': [3, 7, 10], 'Cm': [0, 3, 7], 'A#sus2': [10, 0, 5],
         'A#5': [10, 5], 'D#sus2': [3, 5, 10], 'G#': [8, 0, 3]}
c = librosa.feature.chroma_cqt(y=librosa.resample(fl, orig_sr=SR, target_sr=22050), sr=22050, hop_length=512)
for k in range(17):
    a, z = int(k * BAR / SR * 22050 / 512), int((k + 1) * BAR / SR * 22050 / 512)
    v = c[:, a:z].sum(1)
    v = v / (np.linalg.norm(v) + 1e-12)
    best = max(TEMPL, key=lambda n_: sum(v[i] for i in TEMPL[n_]) / np.sqrt(len(TEMPL[n_])))
    CHORD[k] = TEMPL[best]
print('flute chords per bar:', ' '.join(str(CHORD[k]) for k in range(17)))
FMIN_PENT = [5, 8, 10, 0, 3]
FLUTE_AT = (1, 98, 178)


def tones_at(bar1):
    for at in FLUTE_AT:
        k = bar1 - at
        if 0 <= k < 17:
            return CHORD[k]
    return FMIN_PENT


# ------------------------------------------------------------------ the jungle around it
def rain():
    x = load(sample(r'One Shots\Ambient and Chillout\Effects\CEL_Crackle_Noise_2.wav'))
    x = highpass(x, 1200)
    y = np.zeros((N, 2), np.float32)
    L = len(x) - SR
    for a_bar, b_bar in ((1, 17), (98, 105), (178, 198)):
        a, z = fr(bar_step(a_bar)), fr(bar_step(b_bar + 1))
        bed = np.zeros((z - a, 2), np.float32)
        p = 0
        while p < len(bed):
            seg = fade(x[:L], 400, 400)
            add(bed, seg, p)
            p += L - int(0.4 * SR)
        ramp = np.ones(len(bed), np.float32)
        k = int(2 * BAR)
        ramp[:k] = np.linspace(0, 1, k)
        ramp[-k:] = np.linspace(1, 0, k)
        y[a:z] += bed * ramp[:, None]
    return y * 0.5


def birds():
    bird = load(sample(r'One Shots\Ambient and Chillout\Effects\VPP_Fx_Birds2.wav'))
    parrot = load(sample(r'One Shots\Techno\Effects\AOD_MonoTron_Parrot_FX.wav'))
    clay = load(sample(r'One Shots\Ambient and Chillout\Effects\LIQ_Clay_Fx.wav'))
    curl = load(sample(r'One Shots\Ambient and Chillout\Effects\FRS_Curlers_04.wav'))
    y = np.zeros((N, 2), np.float32)
    for b in (1, 5, 9, 13, 18, 26, 34, 98, 102, 106, 178, 182, 186, 190):
        add(y, resample_pitch(bird, rng.choice([-2, 0, 2, 3])), fr(bar_step(b) + rng.integers(0, 6)),
            0.8, pan=rng.choice([-.55, .55]))
    for b in (3, 7, 11, 15, 22, 30, 100, 104, 180, 184, 188):
        for k in range(rng.integers(1, 3)):
            add(y, parrot, fr(bar_step(b) + 6 + 4 * k), 0.55, pan=rng.uniform(-.7, .7))
    for b in (2, 8, 12, 16, 99, 103, 181, 187, 192):
        src = clay if b % 2 else curl
        add(y, resample_pitch(src, rng.choice([-5, -3, 0])), fr(bar_step(b) + 8 + rng.integers(0, 4)), 0.45,
            pan=rng.uniform(-.8, .8))
    return y


def kalimba():
    k = normalise(load(sample(r'One Shots\Ambient and Chillout\Percussion\AMT_Kalimba_D4_5.wav')), 0.8)
    y = np.zeros((N, 2), np.float32)
    D4 = 62
    for a_bar, b_bar in ((5, 17), (99, 105), (179, 193)):
        for b in range(a_bar, b_bar + 1):
            tones = tones_at(b)
            seq = sorted({(57 + ((t - 57) % 12)) for t in tones})          # one octave from A3
            seq = seq + [s + 12 for s in seq[:2]]
            for i, st in enumerate((0, 6, 12)):
                note = seq[(b + i * 2) % len(seq)]
                g = 0.55 if st == 0 else 0.38
                add(y, resample_pitch(k, note - D4), fr(bar_step(b) + st), g, pan=(-.3, .3, 0)[i])
    return y


# ------------------------------------------------------------------ voices: the Sprech Funk, as a chant
def syllables(part, lo_s=0, hi_s=None, min_voiced=0.5, max_len=0.42):
    x = load(stem(part))
    m = x.mean(1).astype(np.float64)
    pk = np.abs(m).max()
    on = onsets_of(x, lo_s, hi_s, delta=0.05)
    res = []
    for i, o in enumerate(on):
        end = on[i + 1] if i + 1 < len(on) else o + int(max_len * SR)
        end = min(end, o + int(max_len * SR))
        if end - o < int(0.09 * SR):
            continue
        seg = m[o:end]
        if np.sqrt(np.mean(seg ** 2)) < 0.06 * pk:
            continue
        f0, hop = pitch_track(seg)
        voiced = np.mean(~np.isnan(f0))
        if voiced < min_voiced:
            continue
        res.append((seg, f0, hop, float(np.nanmedian(f0))))
    return res


def sing(syl, tones, register, stretch=1.0, detune=0.0):
    """One syllable sung on the chord tone nearest the register, formants kept."""
    seg, f0, hop, med = syl
    if stretch != 1.0:
        # longer vowels: lay the syllable's middle twice, crossfaded
        k = len(seg)
        mid = seg[k // 4: 3 * k // 4]
        seg = np.concatenate([seg[: 3 * k // 4], mid * np.hanning(len(mid)) ** 0.25, seg[k // 4:]])
        f0 = np.concatenate([f0[: 3 * len(f0) // 4], f0[len(f0) // 4: 3 * len(f0) // 4], f0[len(f0) // 4:]])
    hz, midi = nearest_tone(register, tones)
    hz *= 2 ** (detune / 1200)
    y, ok = psola(seg, f0, hop, hz)
    y = fade(np.stack([y, y], 1), 4, 35)
    return y, midi


def chant():
    """Radio voice syllables, scrambled and sung as a group on the chord tones."""
    pool = []
    for syl in syllables('chopped Radiovoice', min_voiced=0.45):
        test, midi = sing(syl, [NOTE['F']], 196.0)        # keep only syllables that come out in tune
        d = (librosa.hz_to_midi(heard_pitch(test[:, 0])) - midi + 6) % 12 - 6
        if abs(d) < 0.5:
            pool.append(syl)
    print(f'chant: {len(pool)} syllables of the radio voice sing in tune')
    y = np.zeros((N, 2), np.float32)

    def group(b, step, length_steps, tones, register=196.0):
        syl = pool[rng.integers(len(pool))]
        lead_v, midi = sing(syl, tones, register, detune=rng.uniform(-8, 8))
        under = [t for t in tones if (t - midi) % 12 in (3, 4, 5, 7, 8, 9)] or tones
        low_v, _ = sing(syl, under, librosa.midi_to_hz(midi - 4), detune=rng.uniform(-10, 10))
        oct_v, _ = sing(syl, [midi % 12], librosa.midi_to_hz(midi - 12), detune=rng.uniform(-6, 6))
        n_ = int(length_steps * STEP)
        at = fr(bar_step(b) + step)
        add(y, fade(lead_v[:n_], 2, 30), at, 1.0, -0.3)
        add(y, fade(low_v[:n_], 2, 30), at + int(0.014 * SR), 0.75, 0.35)
        add(y, fade(oct_v[:n_], 2, 30), at + int(0.026 * SR), 0.5, 0.0)

    def free_phrase(b):   # atmosphere: a call of 4-6 syllables over a bar and a half
        k = rng.integers(4, 7)
        steps = sorted(rng.choice(np.arange(0, 24, 2), k, replace=False))
        for st in steps:
            group(b + st // 16, st % 16, 2.5, tones_at(b + st // 16))

    def on_rhythm(b, steps=(0, 3, 7, 10)):
        for st in steps:
            group(b, st, 1.6, tones_at(b))

    for b in (3, 7, 11, 15, 99, 103, 179, 183, 187):
        free_phrase(b)
    for b in list(range(19, 34, 2)) + list(range(107, 114, 2)) + [171, 175]:
        on_rhythm(b)
    for b in (41, 57, 89, 121, 153):
        on_rhythm(b, (10, 12, 14))
    return highpass(lowpass(y, 6500), 120) * 0.9


def choir():
    """The sung 'ahhh', held on the chords: the answer to the chant."""
    pool = syllables('ahhh_katha', min_voiced=0.8, max_len=0.9)
    print(f'choir: {len(pool)} sung notes')
    y = np.zeros((N, 2), np.float32)

    def hold(b, bars_long, tones, rising=None):
        n_ = int(bars_long * BAR)
        for v, (reg, pan, g) in enumerate(((523.0, -.45, .8), (392.0, .45, .7), (262.0, 0, .55))):
            seg = np.zeros((n_ + SR, 2), np.float32)
            p = 0
            while p < n_:
                syl = pool[rng.integers(len(pool))]
                s, _ = sing(syl, tones if rising is None else [rising], reg, stretch=1.0, detune=rng.uniform(-9, 9))
                add(seg, fade(s, 40, 120), p)
                p += len(s) - int(0.12 * SR)
            seg = seg[:n_]
            k = min(int(0.5 * BAR), n_ // 3)
            seg[:k] *= np.linspace(0, 1, k)[:, None]
            seg[-k:] *= np.linspace(1, 0, k)[:, None]
            add(y, seg, fr(bar_step(b)), g, pan)

    for b in (5, 9, 13, 17, 20, 24, 28, 32, 100, 104, 108, 112, 180, 184, 188):
        hold(b, 2 if b != 188 else 4, tones_at(b))
    for b, pc in ((46, NOTE['F']), (47, NOTE['G#']), (48, NOTE['A#']), (49, NOTE['C'])):
        hold(b, 1, None, rising=pc)
    return highpass(y, 180) * 0.8


# ------------------------------------------------------------------ run
# (importable: transitions.py reuses the hits, chords and voices above)
if __name__ == '__main__':
    emit('kick', kick(), bus='drums', role='drums', name='Kick (original loop)')
    emit('snare', snare(), bus='drums', role='drums', name='Snare (stem + DnB one-shot, ring chops)')
    emit('crash', crash(), bus='drums', role='drums', name='Crash (original impact)')
    emit('djembe', djembe(), bus='drums', role='drums', name='Djembe on the rhythm (original hits)')
    emit('congas', congas(), bus='drums', role='drums', name='Congas (cut from a conga loop)')
    emit('sticky-hats', loop_track('sticky Hi Hat 2 DRUMS', 0, 8, bars(34, 97) + bars(106, 177)),
         bus='drums', role='drums', name='Sticky hats 2 (original loop)')
    emit('shaker', loop_track('fast Shaker Loop DRUMS', 17, 16, bars(42, 97) + bars(114, 177)),
         bus='drums', role='drums', name='Fast shaker (original loop)')
    emit('jungle-hats', loop_track('jungle Hi Hat loop DRUMS.wav', 1, 16, bars(42, 97) + bars(114, 169)),
         bus='drums', role='drums', name='Jungle hats (original loop)')
    emit('funk-break', loop_track('old funk Drum loop', 0, 14, bars(82, 97) + bars(130, 169), shift_ms=19),
         bus='drums', role='drums', name='Old funk break (original loop, on the grid)')
    bass_tracks()
    lead_tracks()
    emit('atmo-pad', pad('Killer Atmo', [(1, 30, 0.5, 2), (98, 16, 2, 1), (178, 21, 2, 6)]),
         bus='pad', role='pad', name='Killer atmo pad')
    emit('flute-pad', pad('FM8 Flute Pad_dry', [(1, 17, 1, 1), (98, 16, 2, 1), (178, 17, 2, 4)]),
         bus='pad', role='pad', name='FM8 flute pad')
    emit('flute-pad-air', pad('FM8 Flute Pad + Send', [(1, 18, 1, 2), (98, 16, 2, 1), (178, 18, 2, 4)]),
         bus='pad', role='pad', name='FM8 flute pad (its reverb)')
    emit('metal-drone', pad('Metal Drone', [(1, 11, 2, 3)]), bus='pad', role='pad', name='Metal drone')
    emit('rain', rain(), bus='fx', role='fx', name='Rain (crackle)')
    emit('birds', birds(), bus='fx', role='fx', name='Birds, parrot, insects')
    emit('kalimba', kalimba(), bus='fx', role='fx', name='Kalimba on the chords')
    emit('chant', chant(), bus='voice', role='voice', name='Sprech Funk chant (radio voice, sung)')
    emit('choir', choir(), bus='voice', role='voice', name='Choir (the ahhh, on the chords)')
    save_json(REPORT, out)
    print('report:', REPORT)
