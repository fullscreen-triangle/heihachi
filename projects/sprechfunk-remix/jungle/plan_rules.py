"""Level rules and inserts per track, shared by build_session.py and add_tracks.py."""


def eq(**k):
    return {'type': 'eq', 'bypass': False, **k}


def comp(**k):
    return {'type': 'compressor', 'bypass': False, **k}


def delay(**k):
    return {'type': 'delay', 'bypass': False, **k}


def verb(**k):
    return {'type': 'reverb', 'bypass': False, **k}


def lim(shave_db, release_ms=40.0, look_ms=3.0):
    """A track limiter that takes shave_db off the file's peaks (inserts run before the fader)."""
    return {'type': 'limiter', 'shave_db': shave_db, 'release_ms': release_ms, 'lookahead_ms': look_ms, 'input_db': 0.0,
            'bypass': False}


def pcomp(below_peak_db, ratio=4.0, attack_ms=1.0, release_ms=60.0):
    """A fast compressor whose threshold sits below_peak_db under the file's peak."""
    return {'type': 'compressor', 'below_peak_db': below_peak_db, 'ratio': ratio, 'attack_ms': attack_ms,
            'release_ms': release_ms, 'knee_db': 6.0, 'makeup_db': 0.0, 'mix': 1.0, 'bypass': False}


def sat(**k):
    return {'type': 'saturate', 'bypass': False, **k}


# id -> (level rule, inserts). Rules: ('lufs', section, LUFS) = the track alone, loudest 3 s of that
# section, before the master; ('group', name, section, LUFS) = stems that keep their own balance and move
# together so their sum hits the target.
D, I1, I2, B = 'drop 1a', 'intro 1', 'intro 2', 'build 1'
PLAN = {
    'kick': (('lufs', D, -13.5), [eq(hp_hz=28)]),
    'snare': (('lufs', D, -13.5), [eq(hp_hz=140, low_hz=200, low_db=1.5, high_hz=9000, high_db=1.0)]),
    'crash': (('lufs', D, -20.0), [eq(hp_hz=350)]),
    'djembe': (('lufs', I2, -17.0), [eq(hp_hz=65)]),
    'congas': (('lufs', I2, -20.0), [eq(hp_hz=160)]),
    'sticky-hats': (('lufs', B, -21.0), [eq(hp_hz=450)]),
    'shaker': (('lufs', D, -21.0), [eq(hp_hz=600)]),
    'jungle-hats': (('lufs', D, -19.5), [eq(hp_hz=350)]),
    'funk-break': (('lufs', 'drop 1b', -20.0), [eq(hp_hz=220)]),
    'sub-bass-rhythm': (('group', 'bass', D, -10.5), [eq(lp_hz=220)]),
    'sub-bass-fat-hook-rhythm': (('group', 'bass', D, -10.5), [eq(lp_hz=220)]),
    'low-bass-rhythm': (('group', 'bass', D, -10.5), [eq(hp_hz=40)]),
    'low-synth-bass-layer-modulation-rhythm': (('group', 'bass', D, -10.5), [eq(hp_hz=110)]),
    'mid-top-synth-bass-all-rhythm': (('group', 'bass', D, -10.5), [eq(hp_hz=110), pcomp(10)]),
    'top-synth-bass-layer-filtered-rhythm': (('group', 'bass', D, -10.5), [eq(hp_hz=150)]),
    'mid-top-fat-hook-rhythm': (('group', 'bass', D, -10.5), [eq(hp_hz=110)]),
    'high-voltage-bass-rhythm': (('group', 'bass', D, -10.5), [eq(hp_hz=110), pcomp(10)]),
    'surge-lead-synth-dry-rhythm': (('lufs', D, -17.5), [
        eq(hp_hz=220), delay(beats=0.75, feedback=0.3, damp_hz=5000, mix=0.16, ping_pong=True),
        verb(size=0.5, damping=0.5, predelay_ms=20, width=1, mix=0.12)]),
    'filtered-saw-synth-rhythm': (('lufs', 'drop 1b', -21.0), [eq(hp_hz=220)]),
    'atmo-pad': (('lufs', I1, -20.0), [eq(hp_hz=140)]),
    'flute-pad': (('lufs', I1, -17.0), [eq(hp_hz=160)]),
    'flute-pad-air': (('lufs', I1, -22.0), [eq(hp_hz=200)]),
    'metal-drone': (('lufs', I1, -25.0), [eq(hp_hz=300)]),
    'rain': (('lufs', I1, -28.0), [eq(hp_hz=1500)]),
    'birds': (('lufs', I1, -20.0), [eq(hp_hz=350), verb(size=0.6, damping=0.4, predelay_ms=25, width=1, mix=0.18)]),
    'kalimba': (('lufs', I1, -20.0), [eq(hp_hz=220), delay(beats=0.75, feedback=0.35, damp_hz=4500, mix=0.2, ping_pong=True),
                                    verb(size=0.55, damping=0.5, predelay_ms=15, width=1, mix=0.18)]),
    'chant': (('lufs', I2, -18.0), [eq(hp_hz=140, low_hz=260, low_db=2.0, high_hz=7000, high_db=-2.0), pcomp(12, 4, 2, 80),
                                   sat(drive_db=3, output_db=-1, mix=0.3),
                                   verb(size=0.45, damping=0.55, predelay_ms=18, width=1, mix=0.2)]),
    'choir': (('lufs', I1, -18.0), [eq(hp_hz=180), pcomp(8, 3, 5, 120), verb(size=0.7, damping=0.45, predelay_ms=30, width=1, mix=0.3)]),
    # transitions.py: the recorder vocal at the drops' last 4 bars; bright white noise (risers, lifts, washes)
    'recorder-voice': (('lufs', D, -14.0), [eq(hp_hz=120), pcomp(10, 3, 2, 80),
                                            delay(beats=0.75, feedback=0.35, damp_hz=4000, mix=0.18, ping_pong=True),
                                            verb(size=0.4, damping=0.5, predelay_ms=15, width=1, mix=0.12)]),
    'white-noise': (('lufs', B, -14.0), [eq(hp_hz=700)]),
}
