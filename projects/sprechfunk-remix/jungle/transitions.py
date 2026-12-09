"""Drop transitions: the Sprech Funk chant on an old recorder, and bright white noise.

  python transitions.py <base session.json> <report.json>

Adds two tracks to the report (replacing earlier copies of them):

  recorder-voice  the last 4 bars before each new drop phrase (62-65, 94-97,
                  126-129, 142-145, 158-161, 166-169). Radio-voice syllables,
                  scrambled, sung by a 3-voice group on the chord of the bass in
                  that bar (the drops hold F, with Bb and Db in places, not the
                  pad's cycle). They play through an old recorder that clears up
                  over the 4 bars: narrow band, saturated, wow and flutter, hiss,
                  crackle, dropouts, nearly mono -> full band, steady, clean, wide.
                  The phrase's first syllable comes back clean on the next downbeat.
  white-noise     the collection's white noise (PT_127_Intro_Noise_Pump with its
                  pump taken out), very bright: 8-bar risers into both drops,
                  2-bar lifts in each transition, washes on the downbeats after.

Every rise stops where the snare chops start (the last beat of a phrase; from
step 8 in bars 97, 113 and 169), so the chops and the vocal are heard alone.
"""
import sys

import librosa
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfiltfilt

import jungle as J            # its hits, chords and voices; generates nothing on import
from common import BAR, N, NOTE, SR, STEP, add, bar_step, fade, fr, heard_pitch, load, sample, save_json, write_track

REPORT = sys.argv[2]
rng = np.random.default_rng(2026)

TRANSITIONS = [62, 94, 126, 142, 158, 166]      # 4 bars each; the next phrase starts 4 bars later
BIG = (97, 169)                                 # the ring-snare roll starts at step 8 there


def chop_step(bar1):
    """Where the snare chops of a phrase's last bar begin."""
    return 8 if bar1 in BIG or bar1 == 113 else 13


# ------------------------------------------------------------------ the chord under each bar: from the bass
R = J.json.load(open(REPORT, encoding='utf-8'))
F_MINOR = [5, 7, 8, 10, 0, 1, 3]
TRIAD = {5: [5, 8, 0], 10: [10, 1, 5], 1: [1, 5, 8], 3: [3, 7, 10], 0: [0, 3, 7], 8: [8, 0, 3], 7: [5, 8, 0]}


def song(r):
    x = load(r['file'])
    y = np.zeros((N, 2), np.float32)
    for c in r['clips']:
        y[c['start']:c['start'] + c['length']] += x[c['source']:c['source'] + c['length']]
    return y


bass = np.zeros(N, np.float32)
for r in R:
    if r['bus'] == 'bass':
        bass += song(r).mean(1) * 10 ** (r['trim_db'] / 20)
ROOT = {}
for t in TRANSITIONS:
    for b in range(t, t + 5):
        a, z = fr(bar_step(b)), fr(bar_step(b + 1))
        c = librosa.feature.chroma_cqt(y=librosa.resample(bass[a:z], orig_sr=SR, target_sr=22050), sr=22050,
                                       hop_length=1024, fmin=librosa.note_to_hz('C1'), n_octaves=5).sum(1)
        ROOT[b] = max(F_MINOR, key=lambda pc: c[pc])
del bass
NAMES = list(NOTE)
print('bass root per transition bar:', '  '.join(f'{b}:{NAMES[ROOT[b]]}' for b in sorted(ROOT)))

# ------------------------------------------------------------------ the voice
pool = []
for syl in J.syllables('chopped Radiovoice', min_voiced=0.45):
    test, midi = J.sing(syl, [NOTE['F']], 196.0)        # only syllables that come out in tune
    d = (librosa.hz_to_midi(heard_pitch(test[:, 0])) - midi + 6) % 12 - 6
    if abs(d) < 0.5:
        pool.append(syl)
print(f'recorder voice: {len(pool)} in-tune syllables')


def in_tune(v, midi):
    hz = heard_pitch(v[:, 0])
    return bool(hz) and np.isfinite(hz) and abs((librosa.hz_to_midi(hz) - midi + 6) % 12 - 6) < 0.4


TUNING = {'syllables swapped': 0, 'voices dropped': 0, 'voices': 0}


def group(y, at, n_, syl, tones):
    """One syllable, three voices: lead left, a third/sixth under it right, the octave in the middle.
    Every voice is heard for its pitch: a syllable whose lead misses is swapped, a harmony voice that
    misses is left out."""
    for attempt in range(8):
        lead, midi = J.sing(syl, tones, 196.0, detune=rng.uniform(-8, 8))
        if in_tune(lead, midi):
            break
        TUNING['syllables swapped'] += 1
        syl = pool[rng.integers(len(pool))]
    add(y, fade(lead[:n_], 2, 30), at, 1.0, -0.6)
    under = [t for t in tones if (t - midi) % 12 in (3, 4, 5, 7, 8, 9)] or tones
    low, low_midi = J.sing(syl, under, librosa.midi_to_hz(midi - 4), detune=rng.uniform(-10, 10))
    octv, oct_midi = J.sing(syl, [midi % 12], librosa.midi_to_hz(midi - 12), detune=rng.uniform(-6, 6))
    for v, m, delay, g, pan in ((low, low_midi, 0.014, 0.75, 0.6), (octv, oct_midi, 0.026, 0.5, 0.0)):
        TUNING['voices'] += 1
        if in_tune(v, m):
            add(y, fade(v[:n_], 2, 30), at + int(delay * SR), g, pan)
        else:
            TUNING['voices dropped'] += 1


def bp(x, lo, hi, order=2):
    return sosfiltfilt(butter(order, [lo, hi], btype='band', fs=SR, output='sos'), x, axis=0)


def hp(x, hz, order=2):
    return sosfiltfilt(butter(order, hz, btype='high', fs=SR, output='sos'), x, axis=0)


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)) + 1e-12)


def drive(x, k):
    p = np.abs(x).max() + 1e-12
    return np.tanh(k * x / p) / np.tanh(k) * p


# ------------------------------------------------------------------ white noise from the collection
def white_noise_source():
    """PT_127_Intro_Noise_Pump is white noise pumped at 127 BPM: divide out its envelope."""
    x = load(sample(r'Loops\Techno\Effects\PT_127_Intro_Noise_Pump.wav')).astype(np.float64)
    env = np.sqrt(uniform_filter1d(x ** 2, int(0.02 * SR), axis=0)) + 1e-5
    flat = x / env
    flat = flat[int(0.05 * SR): -int(0.05 * SR)]
    return (flat / np.sqrt(np.mean(flat ** 2)) * 0.2).astype(np.float32)


WN = white_noise_source()


def noise(n):
    """n frames of the white noise: random pieces, equal-power crossfades (the pieces are uncorrelated)."""
    piece, xf = int(1.2 * SR), int(0.03 * SR)
    out = np.zeros((n + 2 * piece, 2), np.float32)
    w_in = np.sin(np.linspace(0, np.pi / 2, xf)) ** 1
    p = 0
    while p < n:
        a = rng.integers(0, len(WN) - piece)
        seg = WN[a:a + piece].copy()
        seg[:xf] *= w_in[:, None]
        seg[-xf:] *= w_in[::-1, None]
        out[p:p + piece] += seg
        p += piece - xf
    return out[:n]


def bright(x, hp_from, hp_to, curve, shelf_db=9.0):
    """High-pass sweeping from hp_from to hp_to along curve (0..1 over the segment), a high shelf above
    7 kHz and a small bump at the cut-off: the noise made very bright."""
    n_fft, hop = 2048, 512
    out = np.zeros_like(x)
    f = librosa.fft_frequencies(sr=SR, n_fft=n_fft)[:, None] + 1.0
    for ch in range(2):
        X = librosa.stft(x[:, ch], n_fft=n_fft, hop_length=hop)
        t = np.clip(np.arange(X.shape[1]) * hop / max(len(x) - 1, 1), 0, 1)
        cut = hp_from * (hp_to / hp_from) ** curve(t)[None, :]
        m = 1 / np.sqrt(1 + (cut / f) ** 8)                                  # 4th-order high-pass
        m *= 1 + (10 ** (shelf_db / 20) - 1) / (1 + (7000 / f) ** 2)       # high shelf
        m *= 1 + 0.5 * np.exp(-0.5 * (np.log2(f / cut) / 0.3) ** 2)         # a little resonance at the cut
        out[:, ch] = librosa.istft(X * m, hop_length=hop, length=len(x))
    return out


def recorder_voice():
    y = np.zeros((N, 2), np.float32)
    for t in TRANSITIONS:
        a = fr(bar_step(t))
        down = fr(bar_step(t + 4))                       # the next phrase's downbeat
        n = down - a + int(1.2 * BAR)
        dry = np.zeros((n, 2), np.float32)
        word = [pool[rng.integers(len(pool))] for _ in range(3)]
        other = [pool[rng.integers(len(pool))] for _ in range(4)]
        last = t + 3
        patterns = [((0, 7, 10), word), ((0, 7, 10, 14), other), ((0, 7, 10), word),
                    ((0, 3, 7) if last in BIG else (0, 7, 10), word)]
        for i, (steps, syls) in enumerate(patterns):
            b = t + i
            end = chop_step(b) if i == 3 else 16
            for k, st in enumerate(steps):
                nxt = steps[k + 1] if k + 1 < len(steps) else end
                length = min(2.5, nxt - st - 0.25)
                group(dry, fr(bar_step(b) + st) - a, int(length * STEP), syls[k % len(syls)], TRIAD[ROOT[b]])
        # the call comes back, clean, on the downbeat
        group(dry, down - a, int(4 * STEP), word[0], TRIAD[ROOT[t + 4]])

        # clarity: 0 = old recorder, 1 = clean, reached at the downbeat
        s = np.clip(np.arange(n) / (down - a), 0, 1)
        c = (s ** 1.4)[:, None]
        clean = hp(dry, 150)
        clean = clean + 0.6 * hp(clean, 4500)                 # air: about +4 dB above 4.5 kHz
        lofi = drive(bp(dry, 520, 2300, 3), 2.6)
        lofi *= rms(clean) / rms(lofi) * 10 ** (-3 / 20)
        mid = drive(bp(dry, 230, 5500, 2), 1.4)
        mid *= rms(clean) / rms(mid) * 10 ** (-1.5 / 20)
        x = (1 - c) ** 2 * lofi + 2 * c * (1 - c) * mid + c ** 2 * clean

        # tape: wow and flutter, a little different on each side, gone when clear
        depth = (1 - c[:, 0]) * SR / 1000
        tt = np.arange(n) / SR
        for ch, ph in ((0, 0.0), (1, 1.9)):
            d = depth * (2.0 * np.sin(2 * np.pi * 0.55 * tt + ph) + 0.12 * np.sin(2 * np.pi * 6.3 * tt + 2 * ph))
            x[:, ch] = np.interp(np.arange(n) - d, np.arange(n), x[:, ch])
        # dropouts in the first half
        for _ in range(3):
            at = int(rng.uniform(0.05, 0.5) * (down - a))
            k = int(rng.uniform(0.03, 0.06) * SR)
            dip = np.ones(k)
            r8 = int(0.008 * SR)
            dip[:r8], dip[-r8:] = np.linspace(1, 0.3, r8), np.linspace(0.3, 1, r8)
            dip[r8:-r8] = 0.3
            x[at:at + k] *= dip[:, None]
        # hiss and crackle, stereo, fading out as it clears
        level = rms(clean)
        hiss = bp(noise(n), 1800, 11000, 2)
        hiss *= level / rms(hiss) * 10 ** (-17 / 20) * ((1 - c) ** 1.5)
        crack = J.highpass(load(sample(r'One Shots\Ambient and Chillout\Effects\CEL_Crackle_Noise_2.wav')), 900)
        crack = np.resize(crack, (n, 2)).astype(np.float64)
        crack *= level / rms(crack) * 10 ** (-22 / 20) * ((1 - c) ** 2)
        x = x + hiss + crack
        # width: nearly mono on the old recorder, wide when clean
        m, sd = (x[:, 0] + x[:, 1]) / 2, (x[:, 0] - x[:, 1]) / 2
        w = 0.3 + 0.7 * c[:, 0]
        x = np.stack([m + w * sd, m - w * sd], 1)
        # the recorder starts: 40 ms in
        x[:int(0.04 * SR)] *= np.linspace(0, 1, int(0.04 * SR))[:, None]
        x[-int(0.2 * SR):] *= np.linspace(1, 0, int(0.2 * SR))[:, None]
        add(y, x.astype(np.float32), a)
    print('recorder voice tuning:', TUNING)
    return y


def white_noise():
    y = np.zeros((N, 2), np.float32)

    def rise(b0, b_end, end_step, hp_from, hp_to, db_from, db_to, shape=1.8):
        a, z = fr(bar_step(b0)), fr(bar_step(b_end) + end_step)
        n = z - a
        x = bright(noise(n), hp_from, hp_to, lambda t: t ** 1.2)
        s = np.linspace(0, 1, n)
        g = 10 ** ((db_from + (db_to - db_from) * s ** shape) / 20)
        x *= g[:, None]
        add(y, fade(x, 20, 4), a)                              # cut dead where the chops start

    def wash(b0, bars_long, hp_from, hp_to, db):
        a = fr(bar_step(b0))
        n = int(bars_long * BAR)
        x = bright(noise(n), hp_from, hp_to, lambda t: t ** 0.7)
        env = np.exp(-np.arange(n) / (0.3 * n)) * np.linspace(1, 0, n) ** 0.5
        x *= (10 ** (db / 20) * env)[:, None]
        add(y, fade(x, 1, 30), a)

    rise(42, 49, 12, 900, 6000, -36, 0)          # into drop 1 (the build's last beat stays empty)
    rise(106, 113, 8, 900, 6000, -36, 0)         # into drop 2 (the ring snares take over at step 8)
    for t in TRANSITIONS:
        last = t + 3
        rise(t + 2, last, chop_step(last), 2500, 9000, -30, -1, 2.2)
    for b in (50, 114):
        wash(b, 2, 7000, 2500, -2)
    for t in TRANSITIONS:
        wash(t + 4, 1, 6000, 3000, -5)
    return y


out = [r for r in R if r['id'] not in ('recorder-voice', 'white-noise')]
for tid, y, bus, name in (('recorder-voice', recorder_voice(), 'voice', 'Sprech Funk on an old recorder (drop transitions)'),
                          ('white-noise', white_noise(), 'fx', 'White noise, bright (risers, lifts, washes)')):
    r = write_track(tid, y)
    r.update(bus=bus, role=bus, name=name)
    out.append(r)
    print(f'{tid:16s} {len(r["clips"]):3d} clips, peak {r["peak_db"]:6.1f} dBFS')
save_json(REPORT, out)
print('report:', REPORT)
