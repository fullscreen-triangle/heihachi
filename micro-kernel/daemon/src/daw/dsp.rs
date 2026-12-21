//! The processors behind the inserts. All state is f64; buffers are f32
//! stereo pairs processed in place, one block at a time.

use std::collections::VecDeque;
use std::f64::consts::PI;

use super::session::{
    ClipParams, CompressorParams, DelayParams, Effect, EqParams, LimiterParams, ReverbParams,
    SaturateParams, WidthParams,
};

pub trait Processor: Send {
    fn process(&mut self, l: &mut [f32], r: &mut [f32]);
    /// Process with a detector key (a sidechain). Processors without a
    /// detector ignore it.
    fn process_keyed(&mut self, l: &mut [f32], r: &mut [f32], _kl: &[f32], _kr: &[f32]) {
        self.process(l, r);
    }
}

pub fn db_to_gain(db: f64) -> f64 {
    10f64.powf(db / 20.0)
}

/// Build a processor for an insert. `tempo` is used by tempo-synced inserts.
pub fn build(effect: &Effect, rate: u32, tempo: f64) -> Box<dyn Processor> {
    let fs = rate as f64;
    match effect {
        Effect::Eq(p) => Box::new(Eq::new(p, fs)),
        Effect::Compressor(p) => Box::new(Compressor::new(p, fs)),
        Effect::Saturate(p) => Box::new(Saturate::new(p)),
        Effect::Delay(p) => Box::new(Delay::new(p, fs, tempo)),
        Effect::Reverb(p) => Box::new(Reverb::new(p, fs)),
        Effect::Width(p) => Box::new(Width::new(p, fs)),
        Effect::Limiter(p) => Box::new(Limiter::new(p, fs)),
        Effect::Clip(p) => Box::new(Clip::new(p)),
    }
}

// ── biquad ─────────────────────────────────────────────────────────────

/// RBJ cookbook biquad, transposed direct form II.
#[derive(Clone, Copy)]
pub struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    fn norm(b0: f64, b1: f64, b2: f64, a0: f64, a1: f64, a2: f64) -> Self {
        Self { b0: b0 / a0, b1: b1 / a0, b2: b2 / a0, a1: a1 / a0, a2: a2 / a0, z1: 0.0, z2: 0.0 }
    }

    fn w(f: f64, fs: f64) -> (f64, f64) {
        let w0 = 2.0 * PI * (f / fs).clamp(1e-5, 0.49);
        (w0.cos(), w0.sin())
    }

    pub fn highpass(f: f64, q: f64, fs: f64) -> Self {
        let (c, s) = Self::w(f, fs);
        let a = s / (2.0 * q);
        Self::norm((1.0 + c) / 2.0, -(1.0 + c), (1.0 + c) / 2.0, 1.0 + a, -2.0 * c, 1.0 - a)
    }

    pub fn lowpass(f: f64, q: f64, fs: f64) -> Self {
        let (c, s) = Self::w(f, fs);
        let a = s / (2.0 * q);
        Self::norm((1.0 - c) / 2.0, 1.0 - c, (1.0 - c) / 2.0, 1.0 + a, -2.0 * c, 1.0 - a)
    }

    /// Band-pass with unity gain at its centre, so a tone at `f` passes at
    /// its own level (the shape's bands are read through two of these).
    pub fn bandpass(f: f64, q: f64, fs: f64) -> Self {
        let (c, s) = Self::w(f, fs);
        let a = s / (2.0 * q.max(0.05));
        Self::norm(a, 0.0, -a, 1.0 + a, -2.0 * c, 1.0 - a)
    }

    pub fn peak(f: f64, q: f64, db: f64, fs: f64) -> Self {
        let (c, s) = Self::w(f, fs);
        let a = 10f64.powf(db / 40.0);
        let al = s / (2.0 * q.max(0.05));
        Self::norm(1.0 + al * a, -2.0 * c, 1.0 - al * a, 1.0 + al / a, -2.0 * c, 1.0 - al / a)
    }

    pub fn low_shelf(f: f64, db: f64, fs: f64) -> Self {
        let (c, s) = Self::w(f, fs);
        let a = 10f64.powf(db / 40.0);
        let al = s / 2.0 * 2f64.sqrt(); // slope 1
        let sa = 2.0 * a.sqrt() * al;
        Self::norm(
            a * ((a + 1.0) - (a - 1.0) * c + sa),
            2.0 * a * ((a - 1.0) - (a + 1.0) * c),
            a * ((a + 1.0) - (a - 1.0) * c - sa),
            (a + 1.0) + (a - 1.0) * c + sa,
            -2.0 * ((a - 1.0) + (a + 1.0) * c),
            (a + 1.0) + (a - 1.0) * c - sa,
        )
    }

    pub fn high_shelf(f: f64, db: f64, fs: f64) -> Self {
        let (c, s) = Self::w(f, fs);
        let a = 10f64.powf(db / 40.0);
        let al = s / 2.0 * 2f64.sqrt();
        let sa = 2.0 * a.sqrt() * al;
        Self::norm(
            a * ((a + 1.0) + (a - 1.0) * c + sa),
            -2.0 * a * ((a - 1.0) + (a + 1.0) * c),
            a * ((a + 1.0) + (a - 1.0) * c - sa),
            (a + 1.0) - (a - 1.0) * c + sa,
            2.0 * ((a - 1.0) - (a + 1.0) * c),
            (a + 1.0) - (a - 1.0) * c - sa,
        )
    }

    #[inline]
    pub fn tick(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    /// Magnitude response in dB at `f`.
    pub fn response_db(&self, f: f64, fs: f64) -> f64 {
        let w = 2.0 * PI * f / fs;
        let (c1, s1, c2, s2) = (w.cos(), w.sin(), (2.0 * w).cos(), (2.0 * w).sin());
        let nr = self.b0 + self.b1 * c1 + self.b2 * c2;
        let ni = -(self.b1 * s1 + self.b2 * s2);
        let dr = 1.0 + self.a1 * c1 + self.a2 * c2;
        let di = -(self.a1 * s1 + self.a2 * s2);
        10.0 * ((nr * nr + ni * ni) / (dr * dr + di * di)).log10()
    }
}

// ── eq ─────────────────────────────────────────────────────────────────

pub struct Eq {
    stages: Vec<[Biquad; 2]>,
}

impl Eq {
    pub fn new(p: &EqParams, fs: f64) -> Self {
        let mut stages = Vec::new();
        let mut add = |b: Biquad| stages.push([b, b]);
        let q = std::f64::consts::FRAC_1_SQRT_2;
        if p.hp_hz > 0.0 {
            add(Biquad::highpass(p.hp_hz, q, fs));
        }
        if p.low_db.abs() > 1e-6 {
            add(Biquad::low_shelf(p.low_hz, p.low_db, fs));
        }
        if p.mid_db.abs() > 1e-6 {
            add(Biquad::peak(p.mid_hz, p.mid_q, p.mid_db, fs));
        }
        if p.high_db.abs() > 1e-6 {
            add(Biquad::high_shelf(p.high_hz, p.high_db, fs));
        }
        if p.lp_hz > 0.0 {
            add(Biquad::lowpass(p.lp_hz, q, fs));
        }
        Self { stages }
    }
}

impl Processor for Eq {
    fn process(&mut self, l: &mut [f32], r: &mut [f32]) {
        for [bl, br] in &mut self.stages {
            for x in l.iter_mut() {
                *x = bl.tick(*x as f64) as f32;
            }
            for x in r.iter_mut() {
                *x = br.tick(*x as f64) as f32;
            }
        }
    }
}

// ── compressor ─────────────────────────────────────────────────────────

pub struct Compressor {
    p: CompressorParams,
    attack: f64,
    release: f64,
    /// Current gain reduction in dB (≥ 0).
    gr: f64,
}

fn coeff(ms: f64, fs: f64) -> f64 {
    if ms <= 0.0 {
        0.0
    } else {
        (-1.0 / (ms * 0.001 * fs)).exp()
    }
}

impl Compressor {
    pub fn new(p: &CompressorParams, fs: f64) -> Self {
        Self { attack: coeff(p.attack_ms, fs), release: coeff(p.release_ms, fs), p: p.clone(), gr: 0.0 }
    }

    /// Static curve: gain reduction in dB for an input level in dB.
    fn curve(&self, x: f64) -> f64 {
        let (t, k, r) = (self.p.threshold_db, self.p.knee_db.max(0.0), self.p.ratio.max(1.0));
        let over = x - t;
        let slope = 1.0 - 1.0 / r;
        if 2.0 * over < -k {
            0.0
        } else if k > 0.0 && 2.0 * over.abs() <= k {
            slope * (over + k / 2.0).powi(2) / (2.0 * k)
        } else {
            slope * over
        }
    }
}

impl Compressor {
    /// Gain for one frame whose detector peak is `peak`.
    #[inline]
    fn gain(&mut self, peak: f64, makeup: f64, mix: f64) -> f64 {
        let level = if peak > 1e-9 { 20.0 * peak.log10() } else { -180.0 };
        let target = self.curve(level);
        let c = if target > self.gr { self.attack } else { self.release };
        self.gr = target + c * (self.gr - target);
        let g = db_to_gain(-self.gr) * makeup;
        mix * g + (1.0 - mix)
    }
}

impl Processor for Compressor {
    fn process(&mut self, l: &mut [f32], r: &mut [f32]) {
        let makeup = db_to_gain(self.p.makeup_db);
        let mix = self.p.mix.clamp(0.0, 1.0);
        for (a, b) in l.iter_mut().zip(r.iter_mut()) {
            let wet = self.gain((*a as f64).abs().max((*b as f64).abs()), makeup, mix);
            *a = (*a as f64 * wet) as f32;
            *b = (*b as f64 * wet) as f32;
        }
    }

    fn process_keyed(&mut self, l: &mut [f32], r: &mut [f32], kl: &[f32], kr: &[f32]) {
        let makeup = db_to_gain(self.p.makeup_db);
        let mix = self.p.mix.clamp(0.0, 1.0);
        for (i, (a, b)) in l.iter_mut().zip(r.iter_mut()).enumerate() {
            let key = (kl.get(i).copied().unwrap_or(0.0) as f64).abs().max((kr.get(i).copied().unwrap_or(0.0) as f64).abs());
            let wet = self.gain(key, makeup, mix);
            *a = (*a as f64 * wet) as f32;
            *b = (*b as f64 * wet) as f32;
        }
    }
}

// ── saturation ─────────────────────────────────────────────────────────

pub struct Saturate {
    drive: f64,
    out: f64,
    mix: f64,
}

impl Saturate {
    pub fn new(p: &SaturateParams) -> Self {
        Self { drive: db_to_gain(p.drive_db), out: db_to_gain(p.output_db), mix: p.mix.clamp(0.0, 1.0) }
    }
}

impl Processor for Saturate {
    fn process(&mut self, l: &mut [f32], r: &mut [f32]) {
        for x in l.iter_mut().chain(r.iter_mut()) {
            let d = *x as f64;
            let w = (d * self.drive).tanh();
            *x = ((self.mix * w + (1.0 - self.mix) * d) * self.out) as f32;
        }
    }
}

// ── delay ──────────────────────────────────────────────────────────────

pub struct Delay {
    bufs: [Vec<f64>; 2],
    pos: usize,
    feedback: f64,
    mix: f64,
    ping_pong: bool,
    damp: [Biquad; 2],
}

impl Delay {
    pub fn new(p: &DelayParams, fs: f64, tempo: f64) -> Self {
        let secs = if p.time_ms > 0.0 {
            p.time_ms / 1000.0
        } else {
            p.beats.max(0.0) * 60.0 / tempo.max(1.0)
        };
        let n = ((secs * fs) as usize).max(1);
        Self {
            bufs: [vec![0.0; n], vec![0.0; n]],
            pos: 0,
            feedback: p.feedback.clamp(0.0, 0.98),
            mix: p.mix.clamp(0.0, 1.0),
            ping_pong: p.ping_pong,
            damp: [Biquad::lowpass(p.damp_hz.max(200.0), 0.7071, fs); 2],
        }
    }
}

impl Processor for Delay {
    fn process(&mut self, l: &mut [f32], r: &mut [f32]) {
        let n = self.bufs[0].len();
        for (a, b) in l.iter_mut().zip(r.iter_mut()) {
            let (dl, dr) = (self.bufs[0][self.pos], self.bufs[1][self.pos]);
            let (xl, xr) = (*a as f64, *b as f64);
            let (fl, fr) = (self.damp[0].tick(dl), self.damp[1].tick(dr));
            if self.ping_pong {
                self.bufs[0][self.pos] = (xl + xr) * 0.5 + fr * self.feedback;
                self.bufs[1][self.pos] = fl * self.feedback;
            } else {
                self.bufs[0][self.pos] = xl + fl * self.feedback;
                self.bufs[1][self.pos] = xr + fr * self.feedback;
            }
            *a = (xl + self.mix * dl) as f32;
            *b = (xr + self.mix * dr) as f32;
            self.pos = (self.pos + 1) % n;
        }
    }
}

// ── reverb (Freeverb topology) ─────────────────────────────────────────

struct Comb {
    buf: Vec<f64>,
    pos: usize,
    store: f64,
}

impl Comb {
    fn tick(&mut self, x: f64, feedback: f64, damp: f64) -> f64 {
        let y = self.buf[self.pos];
        self.store = y * (1.0 - damp) + self.store * damp;
        self.buf[self.pos] = x + self.store * feedback;
        self.pos = (self.pos + 1) % self.buf.len();
        y
    }
}

struct Allpass {
    buf: Vec<f64>,
    pos: usize,
}

impl Allpass {
    fn tick(&mut self, x: f64) -> f64 {
        let b = self.buf[self.pos];
        let y = -x + b;
        self.buf[self.pos] = x + b * 0.5;
        self.pos = (self.pos + 1) % self.buf.len();
        y
    }
}

pub struct Reverb {
    combs: [Vec<Comb>; 2],
    allpasses: [Vec<Allpass>; 2],
    pre: VecDeque<(f64, f64)>,
    pre_len: usize,
    feedback: f64,
    damp: f64,
    mix: f64,
    width: f64,
}

impl Reverb {
    pub fn new(p: &ReverbParams, fs: f64) -> Self {
        const COMBS: [usize; 8] = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617];
        const ALLPASSES: [usize; 4] = [556, 441, 341, 225];
        const SPREAD: usize = 23;
        let scale = fs / 44100.0;
        let mk = |n: usize| ((n as f64 * scale) as usize).max(1);
        let combs = [0, SPREAD].map(|s| {
            COMBS.iter().map(|&n| Comb { buf: vec![0.0; mk(n + s)], pos: 0, store: 0.0 }).collect()
        });
        let allpasses = [0, SPREAD]
            .map(|s| ALLPASSES.iter().map(|&n| Allpass { buf: vec![0.0; mk(n + s)], pos: 0 }).collect());
        let pre_len = (p.predelay_ms.max(0.0) * 0.001 * fs) as usize;
        Self {
            combs,
            allpasses,
            pre: VecDeque::with_capacity(pre_len + 1),
            pre_len,
            feedback: p.size.clamp(0.0, 1.0) * 0.28 + 0.7,
            damp: p.damping.clamp(0.0, 1.0) * 0.4,
            mix: p.mix.clamp(0.0, 1.0),
            width: p.width.clamp(0.0, 1.0),
        }
    }
}

impl Processor for Reverb {
    fn process(&mut self, l: &mut [f32], r: &mut [f32]) {
        const FIXED_GAIN: f64 = 0.015;
        const WET_SCALE: f64 = 3.0;
        let w1 = self.mix * WET_SCALE * (self.width / 2.0 + 0.5);
        let w2 = self.mix * WET_SCALE * ((1.0 - self.width) / 2.0);
        for (a, b) in l.iter_mut().zip(r.iter_mut()) {
            let (xl, xr) = (*a as f64, *b as f64);
            self.pre.push_back((xl, xr));
            let (pl, pr) = if self.pre.len() > self.pre_len {
                self.pre.pop_front().unwrap()
            } else {
                (0.0, 0.0)
            };
            let input = (pl + pr) * FIXED_GAIN;
            let mut out = [0.0; 2];
            for ch in 0..2 {
                let mut acc = 0.0;
                for c in &mut self.combs[ch] {
                    acc += c.tick(input, self.feedback, self.damp);
                }
                for ap in &mut self.allpasses[ch] {
                    acc = ap.tick(acc);
                }
                out[ch] = acc;
            }
            *a = (xl + out[0] * w1 + out[1] * w2) as f32;
            *b = (xr + out[1] * w1 + out[0] * w2) as f32;
        }
    }
}

// ── stereo width ───────────────────────────────────────────────────────

pub struct Width {
    width: f64,
    hp: Option<Biquad>,
}

impl Width {
    pub fn new(p: &WidthParams, fs: f64) -> Self {
        Self {
            width: p.width.max(0.0),
            hp: (p.mono_below_hz > 0.0).then(|| Biquad::highpass(p.mono_below_hz, 0.7071, fs)),
        }
    }
}

impl Processor for Width {
    fn process(&mut self, l: &mut [f32], r: &mut [f32]) {
        for (a, b) in l.iter_mut().zip(r.iter_mut()) {
            let m = (*a as f64 + *b as f64) * 0.5;
            let mut s = (*a as f64 - *b as f64) * 0.5;
            if let Some(hp) = &mut self.hp {
                s = hp.tick(s);
            }
            s *= self.width;
            *a = (m + s) as f32;
            *b = (m - s) as f32;
        }
    }
}

// ── limiter ────────────────────────────────────────────────────────────

/// Look-ahead sample-peak limiter. The signal is delayed by the look-ahead;
/// the gain at each output sample is the smallest the coming window needs,
/// so no sample leaves above the ceiling. Release is exponential.
pub struct Limiter {
    ceiling: f64,
    input: f64,
    release: f64,
    delay: VecDeque<(f64, f64)>,
    look: usize,
    /// Monotonic deque of (index, required gain) for the sliding minimum.
    window: VecDeque<(u64, f64)>,
    index: u64,
    gain: f64,
}

impl Limiter {
    pub fn new(p: &LimiterParams, fs: f64) -> Self {
        let look = ((p.lookahead_ms.max(0.0) * 0.001 * fs) as usize).max(1);
        Self {
            ceiling: db_to_gain(p.ceiling_db.min(0.0)),
            input: db_to_gain(p.input_db),
            release: coeff(p.release_ms, fs),
            delay: VecDeque::with_capacity(look + 1),
            look,
            window: VecDeque::new(),
            index: 0,
            gain: 1.0,
        }
    }
}

impl Processor for Limiter {
    fn process(&mut self, l: &mut [f32], r: &mut [f32]) {
        for (a, b) in l.iter_mut().zip(r.iter_mut()) {
            let (xl, xr) = (*a as f64 * self.input, *b as f64 * self.input);
            let peak = xl.abs().max(xr.abs());
            let need = if peak > self.ceiling { self.ceiling / peak } else { 1.0 };
            while self.window.back().is_some_and(|&(_, g)| g >= need) {
                self.window.pop_back();
            }
            self.window.push_back((self.index, need));
            while self.window.front().is_some_and(|&(i, _)| i + (self.look as u64) < self.index) {
                self.window.pop_front();
            }
            let target = self.window.front().map(|&(_, g)| g).unwrap_or(1.0);
            self.gain = if target < self.gain {
                target
            } else {
                target + self.release * (self.gain - target)
            };
            self.delay.push_back((xl, xr));
            let (dl, dr) = if self.delay.len() > self.look {
                self.delay.pop_front().unwrap()
            } else {
                (0.0, 0.0)
            };
            *a = (dl * self.gain) as f32;
            *b = (dr * self.gain) as f32;
            self.index += 1;
        }
    }
}

// ── clipper ────────────────────────────────────────────────────────────

/// Taps of the 4x interpolation and decimation filter: a Blackman-windowed
/// sinc, symmetric, so each pass delays by 64 samples at 4x and the pair by
/// 32 samples at the strip's rate. Padded to a multiple of 4 for the phases.
const CLIP_TAPS: usize = 132;
const CLIP_UP: usize = 4;

fn clip_filter() -> Vec<f64> {
    let n = 129; // odd: a whole-sample delay
    let fc = 0.5 / CLIP_UP as f64 * 0.9; // cycles per oversampled sample: 90% of the base Nyquist
    let mid = (n - 1) as f64 / 2.0;
    let mut h: Vec<f64> = (0..n)
        .map(|i| {
            let t = i as f64 - mid;
            let sinc = if t == 0.0 { 2.0 * fc } else { (2.0 * PI * fc * t).sin() / (PI * t) };
            let x = i as f64 / (n - 1) as f64;
            let w = 0.42 - 0.5 * (2.0 * PI * x).cos() + 0.08 * (4.0 * PI * x).cos();
            sinc * w
        })
        .collect();
    let sum: f64 = h.iter().sum();
    for v in &mut h {
        *v /= sum;
    }
    h.resize(CLIP_TAPS, 0.0);
    h
}

pub struct Clip {
    input: f64,
    ceiling: f64,
    knee: f64,
    h: Vec<f64>,
    /// Per channel: the last inputs (for the polyphase interpolator) and the
    /// last clipped oversampled values (for the decimator). Each is a ring
    /// written twice, one length apart, so the values in order are always
    /// one unbroken slice: the sums below read straight through memory.
    hist: [Vec<f64>; 2],
    hist_at: [usize; 2],
    over: [Vec<f64>; 2],
    over_at: [usize; 2],
}

/// How many clipped values the decimator keeps: three more than the taps,
/// since it reads the group's first value (4n), not its newest (4n + 3), so
/// the delay is a whole 32 samples.
const CLIP_OVER: usize = CLIP_TAPS + CLIP_UP - 1;

impl Clip {
    pub fn new(p: &ClipParams) -> Self {
        let ceiling = db_to_gain(p.ceiling_db.min(0.0));
        let taps_per_phase = CLIP_TAPS / CLIP_UP;
        Self {
            input: db_to_gain(p.input_db),
            ceiling,
            knee: ceiling * db_to_gain(-p.knee_db.clamp(0.1, 24.0)),
            h: clip_filter(),
            hist: [vec![0.0; 2 * taps_per_phase], vec![0.0; 2 * taps_per_phase]],
            hist_at: [0; 2],
            over: [vec![0.0; 2 * CLIP_OVER], vec![0.0; 2 * CLIP_OVER]],
            over_at: [0; 2],
        }
    }

    fn shape(&self, x: f64) -> f64 {
        let a = x.abs();
        if a <= self.knee {
            return x;
        }
        let room = self.ceiling - self.knee;
        x.signum() * (self.knee + room * ((a - self.knee) / room).tanh())
    }

    fn sample(&mut self, ch: usize, x: f64) -> f64 {
        let tpp = CLIP_TAPS / CLIP_UP;
        // the newest input goes in; `recent` is then the last `tpp` inputs, oldest first
        let at = self.hist_at[ch];
        self.hist[ch][at] = x;
        self.hist[ch][at + tpp] = x;
        let at = (at + 1) % tpp;
        self.hist_at[ch] = at;
        let mut up = [0.0f64; CLIP_UP];
        {
            let recent = &self.hist[ch][at..at + tpp];
            for (phase, v) in up.iter_mut().enumerate() {
                // y[4n + phase] = 4 * sum_k h[4k + phase] * x[n - k]
                let mut acc = 0.0;
                for k in 0..tpp {
                    acc += self.h[CLIP_UP * k + phase] * recent[tpp - 1 - k];
                }
                *v = acc * CLIP_UP as f64;
            }
        }
        let mut at = self.over_at[ch];
        for v in up {
            let v = self.shape(v);
            self.over[ch][at] = v;
            self.over[ch][at + CLIP_OVER] = v;
            at = (at + 1) % CLIP_OVER;
        }
        self.over_at[ch] = at;
        // decimate: one output per four oversampled values
        let kept = &self.over[ch][at..at + CLIP_OVER];
        let mut acc = 0.0;
        for (j, hj) in self.h.iter().enumerate() {
            acc += hj * kept[CLIP_TAPS - 1 - j];
        }
        acc
    }
}

impl Processor for Clip {
    fn process(&mut self, l: &mut [f32], r: &mut [f32]) {
        for (a, b) in l.iter_mut().zip(r.iter_mut()) {
            let (xl, xr) = (*a as f64 * self.input, *b as f64 * self.input);
            *a = self.sample(0, xl) as f32;
            *b = self.sample(1, xr) as f32;
        }
    }
}

/// The constant-power pan law, normalised to unity at centre: centre
/// leaves both channels untouched, hard left is +3 dB left and silent right.
pub fn pan_gains(pan: f64) -> (f64, f64) {
    let theta = (pan.clamp(-1.0, 1.0) + 1.0) * PI / 4.0;
    (2f64.sqrt() * theta.cos(), 2f64.sqrt() * theta.sin())
}

#[cfg(test)]
mod tests {
    use super::*;

    const FS: f64 = 48_000.0;

    #[test]
    fn eq_bands_land_where_they_are_set() {
        let peak = Biquad::peak(1000.0, 1.0, 6.0, FS);
        assert!((peak.response_db(1000.0, FS) - 6.0).abs() < 0.01);
        assert!(peak.response_db(100.0, FS).abs() < 0.3);
        let hp = Biquad::highpass(100.0, 0.7071, FS);
        assert!((hp.response_db(100.0, FS) + 3.01).abs() < 0.05);
        let shelf = Biquad::low_shelf(100.0, -4.0, FS);
        assert!((shelf.response_db(20.0, FS) + 4.0).abs() < 0.2);
    }

    #[test]
    fn the_limiter_never_lets_a_sample_over_the_ceiling() {
        let mut lim = Limiter::new(&LimiterParams { ceiling_db: -1.0, input_db: 12.0, ..Default::default() }, FS);
        let n = 48_000;
        let mut l: Vec<f32> =
            (0..n).map(|i| (0.8 * (2.0 * PI * 220.0 * i as f64 / FS).sin()) as f32).collect();
        let mut r = l.clone();
        lim.process(&mut l, &mut r);
        let ceiling = db_to_gain(-1.0) as f32;
        let peak = l.iter().chain(&r).fold(0.0f32, |m, x| m.max(x.abs()));
        assert!(peak <= ceiling * 1.000_01, "peak {peak} over {ceiling}");
        assert!(peak > ceiling * 0.95, "limiter is not doing anything: {peak}");
    }

    #[test]
    fn the_clipper_leaves_quiet_signal_alone_and_holds_loud_peaks_near_its_ceiling() {
        let tone = |amp: f64| -> Vec<f32> {
            (0..48_000).map(|i| (amp * (2.0 * PI * 997.0 * i as f64 / FS).sin()) as f32).collect()
        };
        // under the knee: the same tone, 32 samples later
        let mut c = Clip::new(&ClipParams { ceiling_db: -1.0, knee_db: 3.0, input_db: 0.0 });
        let quiet = tone(0.3);
        let (mut l, mut r) = (quiet.clone(), quiet.clone());
        c.process(&mut l, &mut r);
        let worst = (1000..47_000).map(|i| (l[i] - quiet[i - 32]).abs()).fold(0.0f32, f32::max);
        assert!(worst < 2e-3, "quiet signal changed by {worst}");
        // 12 dB over the ceiling: held near it (a little overshoot from the filters is allowed)
        let mut c = Clip::new(&ClipParams { ceiling_db: -1.0, knee_db: 3.0, input_db: 12.0 });
        let (mut l, mut r) = (tone(0.89), tone(0.89));
        c.process(&mut l, &mut r);
        let peak = l[1000..].iter().fold(0.0f32, |m, x| m.max(x.abs())) as f64;
        let ceiling = db_to_gain(-1.0);
        assert!(peak < ceiling * db_to_gain(0.5), "peak {peak} far over {ceiling}");
        assert!(peak > ceiling * db_to_gain(-1.0), "clipper not reaching its ceiling: {peak}");
    }

    #[test]
    fn a_compressor_reduces_a_loud_steady_tone_by_its_ratio() {
        let mut c = Compressor::new(
            &CompressorParams { threshold_db: -20.0, ratio: 4.0, knee_db: 0.0, attack_ms: 1.0, release_ms: 50.0, ..Default::default() },
            FS,
        );
        // a square wave at -8 dBFS: 12 dB over, so 9 dB of reduction
        let a = db_to_gain(-8.0) as f32;
        let mut l: Vec<f32> = (0..48_000).map(|i| if (i / 50) % 2 == 0 { a } else { -a }).collect();
        let mut r = l.clone();
        c.process(&mut l, &mut r);
        let out = l[47_000].abs() as f64;
        let reduction = -8.0 - 20.0 * out.log10();
        assert!((reduction - 9.0).abs() < 0.1, "reduction {reduction}");
    }

    #[test]
    fn centre_pan_is_unity() {
        let (l, r) = pan_gains(0.0);
        assert!((l - 1.0).abs() < 1e-12 && (r - 1.0).abs() < 1e-12);
        let (l, r) = pan_gains(-1.0);
        assert!((l - 2f64.sqrt()).abs() < 1e-12 && r.abs() < 1e-12);
    }
}
