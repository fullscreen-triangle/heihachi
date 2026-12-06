//! The pad: one operator at a time, X and Y mapped onto its parameters, the
//! operator engaged while the pad is touched.
//!
//! Two kinds of program:
//! - inserts (filters, flanger, repeat, slicer, crush, ring) crossfade from
//!   dry to wet as you touch, and back when you let go;
//! - sends (delay, reverb) are fed only while you touch; their tails ring on
//!   after you let go, over the dry signal.
//!
//! Tempo-synced programs (delay, repeat, slicer) follow the song's beat grid,
//! not the loop's: a repeat caught on beat 3 of bar 50 is on beat 3 of bar 50
//! in the print too.

use crate::m;
use crate::ops::{Crush, Delay, Flanger, Mode, Repeat, Reverb, Ring, Slicer, Svf};

/// A program: its id, its name and what X and Y control.
#[derive(Clone, Copy, Debug)]
pub struct Program {
    pub id: &'static str,
    pub name: &'static str,
    pub x: &'static str,
    pub y: &'static str,
    pub send: bool,
}

pub const PROGRAMS: [Program; 10] = [
    Program { id: "lpf", name: "Low-pass", x: "cutoff", y: "resonance", send: false },
    Program { id: "hpf", name: "High-pass", x: "cutoff", y: "resonance", send: false },
    Program { id: "bpf", name: "Band-pass", x: "centre", y: "narrow", send: false },
    Program { id: "delay", name: "Delay", x: "time", y: "feedback", send: true },
    Program { id: "reverb", name: "Reverb", x: "size", y: "wet", send: true },
    Program { id: "flanger", name: "Flanger", x: "rate", y: "depth", send: false },
    Program { id: "repeat", name: "Repeat", x: "length", y: "gate", send: false },
    Program { id: "slicer", name: "Slicer", x: "rate", y: "depth", send: false },
    Program { id: "crush", name: "Crush", x: "rate down", y: "bits down", send: false },
    Program { id: "ring", name: "Ring mod", x: "frequency", y: "wet", send: false },
];

/// A program's parameters: `a` and `b` are what X and Y set, in the
/// operator's units; `c` is `a` in frames for the tempo-synced programs.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Params {
    pub a: f64,
    pub b: f64,
    pub c: f64,
}

/// The parameters of program `p` at pad position `x`, `y` (0..1, y up), with
/// `beat` frames per beat. The pad's readout calls this too (through the
/// WebAssembly module), so what it shows is what sounds.
pub fn params_of(p: i32, x: f64, y: f64, beat: f64) -> Params {
    let exp = |lo: f64, hi: f64, t: f64| lo * m::pow(hi / lo, t);
    let pick = |list: &[f64], t: f64| {
        let n = list.len() as f64;
        let i = m::floor(t * n).max(0.0).min(n - 1.0);
        list[i as usize]
    };
    let ab = |a: f64, b: f64| Params { a, b, c: 0.0 };
    match p {
        0 => ab(exp(40.0, 18000.0, x), exp(0.5, 14.0, y)),
        1 => ab(exp(20.0, 10000.0, x), exp(0.5, 14.0, y)),
        2 => ab(exp(80.0, 8000.0, x), exp(0.7, 16.0, y)),
        // delay: a note value in beats (1/16 note .. half note), feedback
        3 => {
            let n = pick(&[0.25, 0.5, 0.75, 1.0, 1.5, 2.0], x);
            Params { a: n, b: 0.92 * y, c: n * beat }
        }
        // reverb: comb feedback (room size), wet
        4 => ab(0.7 + 0.28 * x, y),
        // flanger: LFO Hz, depth
        5 => ab(exp(0.05, 6.0, x), y),
        // repeat: slice in beats (half note .. 1/64), the part of each slice that sounds
        6 => {
            let n = pick(&[2.0, 1.0, 0.5, 0.25, 0.125, 0.0625], x);
            Params { a: n, b: 1.0 - 0.85 * y, c: n * beat }
        }
        // slicer: gate period in beats, depth
        7 => {
            let n = pick(&[1.0, 0.5, 0.25, 0.125, 0.0625], x);
            Params { a: n, b: y, c: n * beat }
        }
        // crush: hold each sample this many frames, bits
        8 => ab(exp(1.0, 64.0, x), 16.0 - 14.0 * y),
        9 => ab(exp(30.0, 3000.0, x), y),
        _ => Params::default(),
    }
}

/// Where the processed audio sits in the song.
#[derive(Clone, Copy, Debug)]
pub struct Grid {
    pub sample_rate: f64,
    pub bpm: f64,
    /// The song frame of the first sample the pad processes.
    pub song_frame0: f64,
    /// Loop length in frames when the source loops, 0 when it does not.
    pub loop_len: f64,
    /// The context frame at which the source starts.
    pub start_frame: f64,
}

/// The pad's engine: every program's state, the smoothed position and touch.
pub struct Pad {
    sr: f64,
    beat: f64,
    song0: f64,
    loop_len: f64,
    start_frame: f64,
    prog: i32,
    sx: f64,
    sy: f64,
    ts: f64,
    ta: f64,
    ga: f64,
    n: u64,
    g: f64,
    svf: Svf,
    delay: Delay,
    reverb: Reverb,
    flanger: Flanger,
    repeat: Repeat,
    slicer: Slicer,
    crush: Crush,
    ring: Ring,
}

impl Pad {
    pub fn new(grid: Grid) -> Self {
        let sr = grid.sample_rate;
        let bpm = if grid.bpm > 0.0 { grid.bpm } else { 120.0 };
        let beat = sr * 60.0 / bpm;
        Pad {
            sr,
            beat,
            song0: grid.song_frame0,
            loop_len: grid.loop_len,
            start_frame: grid.start_frame,
            prog: -1,
            sx: 0.5,
            sy: 0.5,
            ts: 0.0,
            ta: m::exp(-1.0 / (0.006 * sr)),
            ga: m::exp(-1.0 / (0.0015 * sr)),
            n: 0,
            g: 0.0,
            svf: Svf::default(),
            delay: Delay::new(sr),
            reverb: Reverb::new(sr),
            flanger: Flanger::default(),
            repeat: Repeat::new(sr, beat),
            slicer: Slicer::default(),
            crush: Crush::default(),
            ring: Ring::default(),
        }
    }

    /// Frames per beat.
    pub fn beat(&self) -> f64 {
        self.beat
    }

    /// The context frame at which the source (re)starts.
    pub fn set_start(&mut self, frame: f64) {
        self.start_frame = frame;
    }

    fn reset(&mut self) {
        self.svf.reset();
        self.delay.reset();
        self.reverb.reset();
        self.flanger.reset();
        self.repeat.reset();
        self.slicer.reset();
        self.crush.reset();
    }

    fn song_frame(&self, current_frame: f64, i: usize) -> f64 {
        let mut k = current_frame + i as f64 - self.start_frame;
        if self.loop_len > 0.0 {
            k = ((k % self.loop_len) + self.loop_len) % self.loop_len;
        }
        self.song0 + k
    }

    /// One block. `input` and `output` are left and right; the block length
    /// is the output's. `current_frame` is the context frame of the block's
    /// first sample; `program`, `x`, `y` and `touch` hold for the block.
    #[allow(clippy::too_many_arguments)]
    pub fn process(
        &mut self,
        input: [&[f32]; 2],
        output: [&mut [f32]; 2],
        current_frame: f64,
        program: f64,
        x: f64,
        y: f64,
        touch: f64,
    ) {
        let [out_l, out_r] = output;
        let n = out_l.len().min(out_r.len());
        let prog = m::round(program) as i32;
        if prog != self.prog {
            self.reset();
            self.prog = prog;
        }
        let sr = self.sr;
        // pad position, smoothed per block (~20 ms)
        let ba = m::exp(-(n as f64) / (0.02 * sr));
        self.sx = x + (self.sx - x) * ba;
        self.sy = y + (self.sy - y) * ba;
        let p = params_of(prog, self.sx, self.sy, self.beat);
        let send = prog == 3 || prog == 4;
        // filter coefficients, interpolated across the block
        let (mut g0, mut g1, mut k) = (self.g, self.g, 1.0);
        let mode = match prog {
            1 => Mode::High,
            2 => Mode::Band,
            _ => Mode::Low,
        };
        if (0..=2).contains(&prog) {
            g1 = Svf::coefficient(p.a, sr);
            if g0 == 0.0 {
                g0 = g1;
            }
            k = 1.0 / p.b;
            self.g = g1;
        }
        let held = touch > 0.5;
        for i in 0..n {
            let dl = input[0].get(i).copied().unwrap_or(0.0) as f64;
            let dr = input[1].get(i).copied().unwrap_or(0.0) as f64;
            self.ts = touch + (self.ts - touch) * self.ta;
            let ts = self.ts;
            let dry = [dl, dr];
            let w = match prog {
                0..=2 => {
                    let g = g0 + (g1 - g0) * (i as f64 / n as f64);
                    self.svf.run(mode, g, k, dry)
                }
                3 => self.delay.run(dry, ts, p.c, p.b),
                4 => self.reverb.run(dry, ts, p.a, p.b),
                5 => self.flanger.run(dry, sr, p.a, p.b),
                6 => {
                    let song = self.song_frame(current_frame, i);
                    self.repeat.run(dry, self.n, song, p.c, p.b, held, ts, self.ga)
                }
                7 => {
                    let song = self.song_frame(current_frame, i);
                    self.slicer.run(dry, song, p.c, p.b, self.ga)
                }
                8 => self.crush.run(dry, p.a, p.b),
                9 => self.ring.run(dry, sr, p.a, p.b),
                _ => dry,
            };
            let (ol, or) = if send {
                (dl + w[0], dr + w[1])
            } else {
                (dl * (1.0 - ts) + w[0] * ts, dr * (1.0 - ts) + w[1] * ts)
            };
            out_l[i] = if ol.is_finite() { ol as f32 } else { 0.0 };
            out_r[i] = if or.is_finite() { or as f32 } else { 0.0 };
            self.n += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid() -> Grid {
        Grid { sample_rate: 48000.0, bpm: 120.0, song_frame0: 0.0, loop_len: 0.0, start_frame: 0.0 }
    }

    /// Runs `blocks` blocks of 128 frames of `signal`, the pad held at
    /// (`x`, `y`) with `touch`, and returns the left channel.
    fn run(program: f64, x: f64, y: f64, touch: f64, blocks: usize, signal: impl Fn(usize) -> f32) -> Vec<f32> {
        let mut pad = Pad::new(grid());
        let mut out = Vec::new();
        for b in 0..blocks {
            let inp: Vec<f32> = (0..128).map(|i| signal(b * 128 + i)).collect();
            let (mut l, mut r) = (vec![0.0f32; 128], vec![0.0f32; 128]);
            pad.process([&inp, &inp], [&mut l, &mut r], (b * 128) as f64, program, x, y, touch);
            out.extend_from_slice(&l);
        }
        out
    }

    fn rms(v: &[f32]) -> f64 {
        (v.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>() / v.len() as f64).sqrt()
    }

    fn sine(f: f64) -> impl Fn(usize) -> f32 {
        move |i| (m::sin(m::TAU * f * i as f64 / 48000.0) * 0.5) as f32
    }

    #[test]
    fn the_ten_programs_and_their_ranges() {
        assert_eq!(PROGRAMS.len(), 10);
        let beat = 24000.0;
        assert_eq!(params_of(0, 0.0, 0.0, beat), Params { a: 40.0, b: 0.5, c: 0.0 });
        assert!((params_of(0, 1.0, 1.0, beat).a - 18000.0).abs() < 1e-9);
        // delay at the far right: a half note, its length in frames
        assert_eq!(params_of(3, 1.0, 0.0, beat), Params { a: 2.0, b: 0.0, c: 48000.0 });
        // repeat at the far right: 1/64 note
        assert_eq!(params_of(6, 1.0, 1.0, beat).a, 0.0625);
        assert_eq!(params_of(42, 0.5, 0.5, beat), Params::default());
    }

    #[test]
    fn untouched_inserts_pass_the_signal() {
        for p in [0.0, 1.0, 2.0, 5.0, 6.0, 7.0, 8.0, 9.0] {
            let dry: Vec<f32> = (0..128 * 20).map(sine(440.0)).collect();
            let out = run(p, 0.3, 0.7, 0.0, 20, sine(440.0));
            assert_eq!(out, dry, "program {p}");
        }
    }

    #[test]
    fn low_pass_takes_out_the_highs_and_keeps_the_lows() {
        let tail = |v: Vec<f32>| v[128 * 40..].to_vec();
        let x = 0.25; // ~180 Hz
        let low = tail(run(0.0, x, 0.0, 1.0, 60, sine(60.0)));
        let high = tail(run(0.0, x, 0.0, 1.0, 60, sine(8000.0)));
        assert!(rms(&low) > 0.3, "60 Hz kept: {}", rms(&low));
        assert!(rms(&high) < 0.01, "8 kHz removed: {}", rms(&high));
    }

    #[test]
    fn delay_echoes_after_its_note_value() {
        // an impulse at frame 0, the pad on delay at a quarter note (x in the
        // fourth sixth), feedback 0; at 120 bpm a beat is 24000 frames
        let out = run(3.0, 0.55, 0.0, 1.0, 400, |i| if i == 0 { 1.0 } else { 0.0 });
        let echo = out[1..].iter().enumerate().max_by(|a, b| a.1.abs().total_cmp(&b.1.abs())).unwrap().0 + 1;
        assert!((echo as i64 - 24000).abs() <= 1, "echo at {echo}");
    }

    #[test]
    fn crush_quantises_to_its_bits() {
        // y = 1: 2 bits, steps of 1/2, once position and touch have glided
        // there (they approach their targets, so give them 300 blocks)
        let out = run(8.0, 0.0, 1.0, 1.0, 300, sine(100.0));
        for &s in &out[128 * 290..] {
            assert!((s * 2.0).fract().abs() < 1e-3, "{s}");
        }
    }

    #[test]
    fn javascript_rounding() {
        assert_eq!(m::round(-2.5), -2.0);
        assert_eq!(m::round(2.5), 3.0);
        assert_eq!(m::round(-0.4), 0.0);
    }

    #[test]
    fn non_finite_input_gives_silence_not_noise() {
        let out = run(0.0, 0.5, 0.5, 1.0, 4, |_| f32::NAN);
        assert!(out.iter().all(|&s| s == 0.0));
    }
}
