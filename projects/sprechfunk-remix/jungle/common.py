"""Shared helpers for the techno-jungle rework of sprechfunk-remix.

Song grid: 174 BPM, 16 steps a bar, bar b (0-based) starts at b * BAR frames.
Everything here works in song time (frames from the session origin).
"""
import glob
import json
import os

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

SR = 44100
TEMPO = 174.0
STEP = SR * 60 / TEMPO / 4          # frames per sixteenth
BAR = 16 * STEP
NBARS = 198
N = int(round(NBARS * BAR)) + 6 * SR

PROJ = r'C:\Users\kunda\Documents\Heihachi Studio\projects\sprechfunk-remix'
STEMS = r'C:\Users\kunda\Documents\audio\heihachi\samples\NEONLIGHT-SPRECH FUNK_Remix Stems'
SAMPLES = r'C:\Users\kunda\Documents\audio\heihachi\samples'
OUT = os.path.join(PROJ, 'derived', 'jungle')

NOTE = {n: i for i, n in enumerate(['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'])}


def fr(step):
    """Song frame of an absolute sixteenth step (0 = song start)."""
    return int(round(step * STEP))


def bar_step(bar1):
    """Absolute step of a 1-based bar's downbeat."""
    return (bar1 - 1) * 16


def stem(part):
    m = [f for f in glob.glob(os.path.join(STEMS, '*.wav')) if part.lower() in os.path.basename(f).lower()]
    if not m:
        raise SystemExit(f'no stem matching {part!r}')
    return m[0]


def sample(rel):
    p = os.path.join(SAMPLES, rel)
    if not os.path.exists(p):
        raise SystemExit(f'no sample {rel}')
    return p


_cache = {}


def load(path):
    """(n, 2) float32 at SR."""
    if path in _cache:
        return _cache[path]
    x, sr = sf.read(path, always_2d=True, dtype='float32')
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    x = x[:, :2]
    if sr != SR:
        x = librosa.resample(x.T, orig_sr=sr, target_sr=SR).T.astype(np.float32)
    _cache[path] = x
    return x


def placed(track):
    if track.get('clips'):
        return sorted(track['clips'], key=lambda c: c['start'])
    return [{'start': track['offset'], 'source': 0, 'length': track['frames']}]


def song_signal(track):
    """A session track rendered dry into song time (clips only, no strip)."""
    src = load(track['file'])
    y = np.zeros((N, 2), np.float32)
    for c in placed(track):
        a, s, n = c['start'], c['source'], c['length']
        n = min(n, len(src) - s, N - a)
        if n > 0:
            y[a:a + n] += src[s:s + n]
    return y


def fade(seg, a_ms=2.0, r_ms=10.0):
    seg = seg.copy()
    na, nr = int(SR * a_ms / 1000), int(SR * r_ms / 1000)
    na, nr = min(na, len(seg) // 2), min(nr, len(seg) // 2)
    if na > 0:
        seg[:na] *= np.linspace(0, 1, na, dtype=np.float32)[:, None]
    if nr > 0:
        seg[-nr:] *= np.linspace(1, 0, nr, dtype=np.float32)[:, None]
    return seg


def pan_gain(pan):
    a = (pan + 1) * np.pi / 4
    return np.array([np.cos(a), np.sin(a)], np.float32) * np.sqrt(2)


def add(y, seg, frame, gain=1.0, pan=0.0):
    if frame < 0:
        seg = seg[-frame:]
        frame = 0
    n = min(len(seg), len(y) - frame)
    if n > 0:
        y[frame:frame + n] += seg[:n] * (gain * pan_gain(pan))


def lowpass(x, hz, order=2):
    return sosfilt(butter(order, hz, btype='low', fs=SR, output='sos'), x, axis=0).astype(np.float32)


def highpass(x, hz, order=2):
    return sosfilt(butter(order, hz, btype='high', fs=SR, output='sos'), x, axis=0).astype(np.float32)


def resample_pitch(x, semitones):
    """Pitch by playback speed (shorter when higher): natural for plucks and hits."""
    if abs(semitones) < 1e-6:
        return x
    r = 2 ** (semitones / 12)
    n = int(len(x) / r)
    t = np.arange(n) * r
    return np.stack([np.interp(t, np.arange(len(x)), x[:, c]) for c in range(2)], 1).astype(np.float32)


def write_track(tid, y, gain_note=''):
    """Write the active bars of a song-time signal as one compact file + clips.

    Active = any bar whose peak is above -80 dBFS; consecutive bars join.
    Returns the session-ready fields: file, frames, clips, peak.
    """
    os.makedirs(OUT, exist_ok=True)
    nb = int(np.ceil(len(y) / BAR))
    act = []
    for b in range(nb):
        a, z = int(round(b * BAR)), int(round((b + 1) * BAR))
        act.append(np.abs(y[a:z]).max() > 1e-4 if a < len(y) else False)
    spans, b = [], 0
    while b < nb:
        if act[b]:
            e = b
            while e + 1 < nb and act[e + 1]:
                e += 1
            spans.append((b, e + 1))
            b = e + 1
        else:
            b += 1
    parts, clips, pos = [], [], 0
    for b0, b1 in spans:
        a, z = int(round(b0 * BAR)), min(int(round(b1 * BAR)), len(y))
        seg = y[a:z]
        parts.append(seg)
        clips.append({'start': a, 'source': pos, 'length': len(seg)})
        pos += len(seg)
    data = np.concatenate(parts) if parts else np.zeros((SR, 2), np.float32)
    peak = float(np.abs(data).max())
    # a 24-bit file holds +-1: scale a hot track down and say by how much, so the
    # session can give it back as fader gain (trim_db)
    scale = min(1.0, 0.95 / (peak + 1e-12))
    data = data * scale
    path = os.path.join(OUT, f'{tid}.wav')
    sf.write(path, data, SR, subtype='PCM_24')
    return {'id': tid, 'file': path, 'frames': len(data), 'clips': clips,
            'peak_db': 20 * np.log10(peak * scale + 1e-12), 'trim_db': -20 * np.log10(scale)}


# ---------------------------------------------------------------- voices


def pitch_track(x_mono, sr=SR):
    """f0 (Hz, nan unvoiced) per 256-frame hop, from pyin at 22.05 kHz."""
    y = librosa.resample(x_mono, orig_sr=sr, target_sr=22050)
    f0, vf, _ = librosa.pyin(y, fmin=70, fmax=900, sr=22050, frame_length=1024, hop_length=128)
    f0 = np.where(vf, f0, np.nan)
    return f0, 128 * sr / 22050      # hop in source frames


def psola(x, f0, hop, target_hz, vibrato=(5.2, 0.12)):
    """Pitch-synchronous overlap-add of mono x to a steady target pitch.

    Formants stay (grains are not resampled), duration stays. Where pyin found
    no pitch the nearest voiced period is used, so consonants pass as noise.
    vibrato = (rate Hz, depth semitones).
    """
    n = len(x)
    t_f = np.arange(len(f0)) * hop
    ok = ~np.isnan(f0)
    if ok.sum() < 3:
        return x.copy(), False
    f_int = np.interp(np.arange(n), t_f[ok], f0[ok])
    per = SR / f_int
    # analysis marks on waveform peaks, one per period
    marks = []
    m = int(np.argmax(np.abs(x[: int(per[0]) + 1])))
    while m < n:
        marks.append(m)
        p = per[m]
        lo, hi = int(m + 0.85 * p), int(m + 1.15 * p)
        if lo >= n:
            break
        seg = np.abs(x[lo:min(hi, n)])
        m = lo + int(np.argmax(seg)) if len(seg) else n
    marks = np.array(marks)
    y = np.zeros(n + 4096)
    t = float(marks[0])
    while t < n:
        k = int(np.argmin(np.abs(marks - t)))
        mk = marks[k]
        pa = int(per[mk])
        a, z = max(mk - pa, 0), min(mk + pa, n)
        vib = 2 ** (vibrato[1] * np.sin(2 * np.pi * vibrato[0] * t / SR) / 12)
        pt = SR / (target_hz * vib)
        g = x[a:z] * np.hanning(z - a) * min(pt / pa, 1.5)   # denser grains add up: scale by Pt/Pa
        o = int(t) - (mk - a)
        if o >= 0:
            y[o:o + len(g)] += g
        t += pt
    return y[:n].astype(np.float32), True


def nearest_tone(hz, tones, lo_midi=36, hi_midi=84):
    """The chord tone (pitch classes) nearest to hz, as Hz."""
    m = librosa.hz_to_midi(hz)
    best = None
    for pc in tones:
        for octv in range(lo_midi // 12, hi_midi // 12 + 1):
            cand = octv * 12 + pc
            if lo_midi <= cand <= hi_midi and (best is None or abs(cand - m) < abs(best - m)):
                best = cand
    return float(librosa.midi_to_hz(best)), best


def save_json(path, obj):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=1)


def heard_pitch(y):
    """Pitch as heard from harmonics 2-11 (works when the fundamental is missing)."""
    sp = np.abs(np.fft.rfft(y * np.hanning(len(y)), 1 << 16))
    f = np.fft.rfftfreq(1 << 16, 1 / SR)
    cands = librosa.midi_to_hz(np.arange(40, 76, 0.25))
    sc = [sum(np.interp(c * h, f, sp) / h ** 0.3 for h in range(2, 12)) for c in cands]
    return float(cands[int(np.argmax(sc))])
