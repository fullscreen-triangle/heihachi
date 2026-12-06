//! The operators, each stereo and sample by sample, in its own units.
//!
//! Each is a line-for-line port of the pad's JavaScript worklet: state that
//! was a `Float32Array` is `f32` here, everything else `f64`, as JavaScript
//! numbers are; the order of operations is kept, so the port can be compared
//! with the original (`tests/reference/kaoss-worklet.js`).

use crate::m;

/// Which response the state-variable filter gives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Low,
    High,
    Band,
}

/// A two-pole state-variable filter (trapezoidal, after Simper). The
/// coefficient `g = tan(π·f/sr)` is computed by the caller, so it can be
/// interpolated across a block without a `tan` per sample.
#[derive(Clone, Debug, Default)]
pub struct Svf {
    f1: [f64; 2],
    f2: [f64; 2],
}

impl Svf {
    /// `g = tan(π·cutoff/sr)`, cutoff held under 0.45·sr.
    pub fn coefficient(cutoff: f64, sr: f64) -> f64 {
        m::tan(m::PI * cutoff.min(sr * 0.45) / sr)
    }

    /// One stereo sample; `k = 1/Q`.
    #[inline]
    pub fn run(&mut self, mode: Mode, g: f64, k: f64, x: [f64; 2]) -> [f64; 2] {
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let mut y = [0.0; 2];
        for c in 0..2 {
            let v0 = x[c];
            let v3 = v0 - self.f2[c];
            let v1 = a1 * self.f1[c] + a2 * v3;
            let v2 = self.f2[c] + a2 * self.f1[c] + a3 * v3;
            self.f1[c] = 2.0 * v1 - self.f1[c];
            self.f2[c] = 2.0 * v2 - self.f2[c];
            y[c] = match mode {
                Mode::Low => v2,
                Mode::High => v0 - k * v1 - v2,
                Mode::Band => v1 * k,
            };
        }
        y
    }

    pub fn reset(&mut self) {
        *self = Svf::default();
    }
}

/// A ping-pong delay with damped feedback. The delay time glides towards
/// its target, so changing the note value bends the echoes instead of
/// clicking. A send: the input is fed only as far as `feed` (the pad's
/// touch), and the echoes ring on after it closes.
#[derive(Clone, Debug)]
pub struct Delay {
    line: [Vec<f32>; 2],
    w: usize,
    /// The current delay in frames; negative until the first sample.
    t: f64,
    lp: [f64; 2],
}

impl Delay {
    /// Four seconds of line at `sr`.
    pub fn new(sr: f64) -> Self {
        let n = (sr * 4.0) as usize;
        Delay { line: [vec![0.0; n], vec![0.0; n]], w: 0, t: -1.0, lp: [0.0; 2] }
    }

    /// One stereo sample: `frames` the delay time, `feedback` 0..0.92.
    /// Returns the wet signal only.
    #[inline]
    pub fn run(&mut self, x: [f64; 2], feed: f64, frames: f64, feedback: f64) -> [f64; 2] {
        let len = self.line[0].len();
        let target = frames.min((len - 4) as f64);
        self.t = if self.t < 0.0 { target } else { self.t + (target - self.t) * 0.0008 };
        let mut r = self.w as f64 - self.t;
        while r < 0.0 {
            r += len as f64;
        }
        let r0f = m::floor(r);
        let fr = r - r0f;
        let r0 = r0f as usize % len;
        let r1 = (r0 + 1) % len;
        let yl = self.line[0][r0] as f64 * (1.0 - fr) + self.line[0][r1] as f64 * fr;
        let yr = self.line[1][r0] as f64 * (1.0 - fr) + self.line[1][r1] as f64 * fr;
        // damped, ping-ponged feedback
        self.lp[0] += (yl - self.lp[0]) * 0.35;
        self.lp[1] += (yr - self.lp[1]) * 0.35;
        self.line[0][self.w] = (x[0] * feed + self.lp[1] * feedback) as f32;
        self.line[1][self.w] = (x[1] * feed + self.lp[0] * feedback) as f32;
        self.w += 1;
        if self.w >= len {
            self.w = 0;
        }
        [yl * 0.8, yr * 0.8]
    }

    pub fn reset(&mut self) {
        self.line[0].fill(0.0);
        self.line[1].fill(0.0);
        self.t = -1.0;
        self.lp = [0.0; 2];
    }
}

#[derive(Clone, Debug)]
struct Comb {
    buf: Vec<f32>,
    i: usize,
    store: f64,
}

impl Comb {
    fn new(n: usize) -> Self {
        Comb { buf: vec![0.0; n.max(1)], i: 0, store: 0.0 }
    }

    #[inline]
    fn run(&mut self, x: f64, fb: f64, damp: f64) -> f64 {
        let y = self.buf[self.i] as f64;
        self.store = y * (1.0 - damp) + self.store * damp;
        self.buf[self.i] = (x + self.store * fb) as f32;
        self.i += 1;
        if self.i >= self.buf.len() {
            self.i = 0;
        }
        y
    }
}

#[derive(Clone, Debug)]
struct Allpass {
    buf: Vec<f32>,
    i: usize,
}

impl Allpass {
    fn new(n: usize) -> Self {
        Allpass { buf: vec![0.0; n.max(1)], i: 0 }
    }

    #[inline]
    fn run(&mut self, x: f64) -> f64 {
        let b = self.buf[self.i] as f64;
        self.buf[self.i] = (x + b * 0.5) as f32;
        self.i += 1;
        if self.i >= self.buf.len() {
            self.i = 0;
        }
        b - x
    }
}

/// A Schroeder–Moorer reverb (eight damped combs, four allpasses a side,
/// the right side's lengths spread by 23 samples). A send.
#[derive(Clone, Debug)]
pub struct Reverb {
    combs: [Vec<Comb>; 2],
    aps: [Vec<Allpass>; 2],
}

const COMBS: [f64; 8] = [1116.0, 1188.0, 1277.0, 1356.0, 1422.0, 1491.0, 1557.0, 1617.0];
const ALLPASSES: [f64; 4] = [556.0, 441.0, 341.0, 225.0];

impl Reverb {
    pub fn new(sr: f64) -> Self {
        let s = sr / 44100.0;
        let len = |n: f64| m::round(n * s) as usize;
        Reverb {
            combs: [
                COMBS.iter().map(|&c| Comb::new(len(c))).collect(),
                COMBS.iter().map(|&c| Comb::new(len(c + 23.0))).collect(),
            ],
            aps: [
                ALLPASSES.iter().map(|&a| Allpass::new(len(a))).collect(),
                ALLPASSES.iter().map(|&a| Allpass::new(len(a + 23.0))).collect(),
            ],
        }
    }

    /// One stereo sample: `size` the comb feedback (0.7..0.98), `wet` 0..1.
    /// Returns the wet signal only.
    #[inline]
    pub fn run(&mut self, x: [f64; 2], feed: f64, size: f64, wet: f64) -> [f64; 2] {
        let input = (x[0] + x[1]) * 0.015 * feed;
        let mut o = [0.0; 2];
        for (side, out) in o.iter_mut().enumerate() {
            let mut v = 0.0;
            for comb in self.combs[side].iter_mut() {
                v += comb.run(input, size, 0.3);
            }
            for ap in self.aps[side].iter_mut() {
                v = ap.run(v);
            }
            *out = v;
        }
        [o[0] * 3.0 * wet, o[1] * 3.0 * wet]
    }

    pub fn reset(&mut self) {
        for side in self.combs.iter_mut() {
            for c in side.iter_mut() {
                c.buf.fill(0.0);
                c.store = 0.0;
            }
        }
        for side in self.aps.iter_mut() {
            for a in side.iter_mut() {
                a.buf.fill(0.0);
            }
        }
    }
}

/// A flanger: a short delay swept by a sine, the right side a half radian
/// behind, fed back by up to 0.75·depth.
#[derive(Clone, Debug)]
pub struct Flanger {
    line: [Vec<f32>; 2],
    w: usize,
    lfo: f64,
}

const FLANGE: usize = 2048;

impl Default for Flanger {
    fn default() -> Self {
        Flanger { line: [vec![0.0; FLANGE], vec![0.0; FLANGE]], w: 0, lfo: 0.0 }
    }
}

impl Flanger {
    /// One stereo sample: `rate` in Hz, `depth` 0..1.
    #[inline]
    pub fn run(&mut self, x: [f64; 2], sr: f64, rate: f64, depth: f64) -> [f64; 2] {
        self.lfo += m::TAU * rate / sr;
        if self.lfo > m::TAU {
            self.lfo -= m::TAU;
        }
        let fb = 0.75 * depth;
        let mut y = [0.0; 2];
        for c in 0..2 {
            let ph = self.lfo + if c == 1 { 0.5 } else { 0.0 };
            let d = (0.0003 + (0.5 + 0.5 * m::sin(ph)) * (0.001 + 0.006 * depth)) * sr;
            let mut r = self.w as f64 - d;
            if r < 0.0 {
                r += FLANGE as f64;
            }
            let r0f = m::floor(r);
            let fr = r - r0f;
            let r0 = r0f as usize;
            let v = self.line[c][r0 & (FLANGE - 1)] as f64 * (1.0 - fr) + self.line[c][(r0 + 1) & (FLANGE - 1)] as f64 * fr;
            self.line[c][self.w] = (x[c] + v * fb) as f32;
            y[c] = 0.5 * (x[c] + v);
        }
        self.w = (self.w + 1) & (FLANGE - 1);
        [y[0] * 1.4, y[1] * 1.4]
    }

    pub fn reset(&mut self) {
        self.line[0].fill(0.0);
        self.line[1].fill(0.0);
    }
}

/// Beat repeat. While engaged it plays one slice of the song over and over;
/// the slice starts on the last grid line before the moment it engaged
/// (caught from a ring of the recent past) and is completed live. `gate` is
/// the part of each repeat that sounds.
#[derive(Clone, Debug)]
pub struct Repeat {
    ring: [Vec<f32>; 2],
    slice: [Vec<f32>; 2],
    engaged: bool,
    /// The sample count at the slice's first frame.
    start: i64,
    rec: usize,
    rec_max: usize,
    gate: f64,
}

impl Repeat {
    /// `beat` in frames: the slice holds up to two beats.
    pub fn new(sr: f64, beat: f64) -> Self {
        let ring = m::ceil(sr * 6.0) as usize;
        let slice = m::ceil(beat * 2.0) as usize + 8;
        Repeat {
            ring: [vec![0.0; ring], vec![0.0; ring]],
            slice: [vec![0.0; slice], vec![0.0; slice]],
            engaged: false,
            start: 0,
            rec: 0,
            rec_max: 0,
            gate: 1.0,
        }
    }

    /// One stereo sample. `n` counts every sample the operator has seen,
    /// `song` is this sample's song frame, `frames` the slice length,
    /// `sounds` the part of it that sounds (0..1), `held` whether the pad
    /// is held, `ts` the smoothed touch, `ga` the gate's smoothing.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn run(&mut self, x: [f64; 2], n: u64, song: f64, frames: f64, sounds: f64, held: bool, ts: f64, ga: f64) -> [f64; 2] {
        let rl = self.ring[0].len();
        self.ring[0][(n % rl as u64) as usize] = x[0] as f32;
        self.ring[1][(n % rl as u64) as usize] = x[1] as f32;
        if held && !self.engaged {
            // catch the slice from the last grid line of the song
            let d = m::round(frames).max(1.0);
            let back = m::round(song - m::floor(song / d) * d).min((rl - 1) as f64).min((self.slice[0].len() - 1) as f64);
            let back = back.max(0.0) as usize;
            self.start = n as i64 - back as i64;
            for j in 0..back {
                // before the first sample the ring holds silence
                let k = (self.start + j as i64).rem_euclid(rl as i64) as usize;
                self.slice[0][j] = self.ring[0][k];
                self.slice[1][j] = self.ring[1][k];
            }
            self.rec = back;
            self.rec_max = (d as usize).min(self.slice[0].len());
            self.engaged = true;
        } else if !held && self.engaged && ts < 0.01 {
            self.engaged = false;
        }
        if !self.engaged {
            return x;
        }
        if self.rec < self.rec_max {
            self.slice[0][self.rec] = x[0] as f32;
            self.slice[1][self.rec] = x[1] as f32;
            self.rec += 1;
        }
        let d = (m::round(frames).min(self.rec as f64)).max(1.0) as i64;
        let k = (n as i64 - self.start) % d;
        let on = if (k as f64) / (d as f64) < sounds { 1.0 } else { 0.0 };
        self.gate = on + (self.gate - on) * ga;
        let k = k as usize;
        [self.slice[0][k] as f64 * self.gate, self.slice[1][k] as f64 * self.gate]
    }

    pub fn reset(&mut self) {
        self.engaged = false;
        self.gate = 1.0;
    }
}

/// A tempo-synced gate: the second half of each period is lowered by `depth`.
#[derive(Clone, Debug)]
pub struct Slicer {
    gate: f64,
}

impl Default for Slicer {
    fn default() -> Self {
        Slicer { gate: 1.0 }
    }
}

impl Slicer {
    #[inline]
    pub fn run(&mut self, x: [f64; 2], song: f64, frames: f64, depth: f64, ga: f64) -> [f64; 2] {
        let d = frames.max(1.0);
        let on = if (song % d) / d < 0.5 { 1.0 } else { 1.0 - depth };
        self.gate = on + (self.gate - on) * ga;
        [x[0] * self.gate, x[1] * self.gate]
    }

    pub fn reset(&mut self) {
        self.gate = 1.0;
    }
}

/// Sample-rate and bit reduction: each kept sample is held `hold` frames
/// (fractional) and quantised to `bits`.
#[derive(Clone, Debug, Default)]
pub struct Crush {
    hold: f64,
    held: [f64; 2],
}

impl Crush {
    #[inline]
    pub fn run(&mut self, x: [f64; 2], hold: f64, bits: f64) -> [f64; 2] {
        self.hold += 1.0;
        if self.hold >= hold {
            self.hold -= hold;
            let steps = m::pow(2.0, bits - 1.0);
            self.held[0] = m::round(x[0] * steps) / steps;
            self.held[1] = m::round(x[1] * steps) / steps;
        }
        self.held
    }

    pub fn reset(&mut self) {
        self.hold = 0.0;
    }
}

/// Ring modulation by a sine, mixed in by `wet`.
#[derive(Clone, Debug, Default)]
pub struct Ring {
    ph: f64,
}

impl Ring {
    #[inline]
    pub fn run(&mut self, x: [f64; 2], sr: f64, freq: f64, wet: f64) -> [f64; 2] {
        self.ph += m::TAU * freq / sr;
        if self.ph > m::TAU {
            self.ph -= m::TAU;
        }
        let s = m::sin(self.ph);
        [x[0] * (1.0 - wet) + x[0] * s * wet, x[1] * (1.0 - wet) + x[1] * s * wet]
    }
}
