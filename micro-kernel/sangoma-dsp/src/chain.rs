//! A construct's stages in series: what the kernel renders from `.sgn`.
//!
//! Each stage is one operator of the catalogue with its parameters. A
//! parameter holds its written value (or the catalogue's default) until an
//! event (a `set` line) changes it. Events take effect at the first block of
//! [`BLOCK`] frames that starts on or after them, as the pad's AudioWorklet
//! takes a change at the next render quantum. Continuous parameters glide
//! to a new value as the pad's position does (about 20 ms, per block, even in
//! the parameter's own scale); `on` glides per sample as the pad's touch
//! does (about 6 ms); note values jump.
//!
//! A stage that is fully off passes its input through exactly, so a chain of
//! the pad's programs, one engaged at a time, sounds like the pad.

use crate::catalogue::{Operator, Scale, ON};
use crate::m;
use crate::ops::{Crush, Delay, Flanger, Mode, Reverb, Repeat, Ring, Slicer, Svf};

/// Frames per block: the Web Audio render quantum.
pub const BLOCK: usize = 128;

/// One stage: an operator, its mode word if it takes one, and the value of
/// each of its parameters (in the catalogue's order) before any event.
#[derive(Clone, Debug)]
pub struct StageSpec {
    pub op: &'static Operator,
    pub mode: Mode,
    pub values: Vec<f64>,
}

impl StageSpec {
    /// The operator with every parameter at its default.
    pub fn new(op: &'static Operator) -> Self {
        StageSpec { op, mode: Mode::Low, values: op.params.iter().map(|p| p.default).collect() }
    }
}

/// A change of one parameter of one stage, `frame` frames into the render.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Event {
    pub frame: u64,
    pub stage: usize,
    pub param: usize,
    pub value: f64,
}

/// Where the rendered audio sits in the song (for the beat grid).
#[derive(Clone, Copy, Debug)]
pub struct Grid {
    pub sample_rate: f64,
    pub bpm: f64,
    /// The song frame of the first rendered sample.
    pub song_frame0: f64,
}

#[derive(Debug)]
enum State {
    Filter { svf: Svf, g: f64 },
    Delay(Delay),
    Reverb(Reverb),
    Flanger(Flanger),
    Repeat(Repeat),
    Slice(Slicer),
    Crush(Crush),
    Ring(Ring),
}

struct Stage {
    spec: StageSpec,
    state: State,
    /// Targets, as the events leave them.
    target: Vec<f64>,
    /// What the operator runs with: targets after the glide.
    now: Vec<f64>,
    on: usize,
    on_s: f64,
}

/// Why a chain cannot be rendered.
#[derive(Debug, Clone, PartialEq)]
pub enum ChainError {
    /// The operator is in the catalogue but has no renderer yet.
    Unrendered(&'static str),
}

impl Stage {
    fn new(spec: StageSpec, grid: &Grid, beat: f64) -> Result<Self, ChainError> {
        let sr = grid.sample_rate;
        let state = match spec.op.name {
            "filter" => State::Filter { svf: Svf::default(), g: 0.0 },
            "delay" => State::Delay(Delay::new(sr)),
            "reverb" => State::Reverb(Reverb::new(sr)),
            "flanger" => State::Flanger(Flanger::default()),
            "repeat" => State::Repeat(Repeat::new(sr, beat)),
            "slice" => State::Slice(Slicer::default()),
            "crush" => State::Crush(Crush::default()),
            "ring" => State::Ring(Ring::default()),
            other => return Err(ChainError::Unrendered(other)),
        };
        let on = spec.op.index(ON).expect("every operator has `on`");
        let target = spec.values.clone();
        let on_s = target[on];
        Ok(Stage { now: target.clone(), target, on, on_s, spec, state })
    }

    fn is_send(&self) -> bool {
        matches!(self.state, State::Delay(_) | State::Reverb(_))
    }
}

/// A construct's stages, ready to render.
pub struct Chain {
    stages: Vec<Stage>,
    sr: f64,
    beat: f64,
    song0: f64,
    ta: f64,
    ga: f64,
    n: u64,
}

impl Chain {
    pub fn new(grid: Grid, specs: Vec<StageSpec>) -> Result<Self, ChainError> {
        let sr = grid.sample_rate;
        let bpm = if grid.bpm > 0.0 { grid.bpm } else { 120.0 };
        let beat = sr * 60.0 / bpm;
        let stages = specs.into_iter().map(|s| Stage::new(s, &grid, beat)).collect::<Result<_, _>>()?;
        Ok(Chain {
            stages,
            sr,
            beat,
            song0: grid.song_frame0,
            ta: m::exp(-1.0 / (0.006 * sr)),
            ga: m::exp(-1.0 / (0.0015 * sr)),
            n: 0,
        })
    }

    /// Set a parameter's target; it is heard from the next block.
    pub fn set(&mut self, stage: usize, param: usize, value: f64) {
        if let Some(s) = self.stages.get_mut(stage) {
            if let Some(t) = s.target.get_mut(param) {
                *t = value;
            }
        }
    }

    /// One block (at most [`BLOCK`] frames is what the glides assume).
    pub fn process(&mut self, input: [&[f32]; 2], output: [&mut [f32]; 2]) {
        let [out_l, out_r] = output;
        let n = out_l.len().min(out_r.len());
        let sr = self.sr;
        let ba = m::exp(-(n as f64) / (0.02 * sr));
        let mut buf: Vec<[f64; 2]> = (0..n)
            .map(|i| [input[0].get(i).copied().unwrap_or(0.0) as f64, input[1].get(i).copied().unwrap_or(0.0) as f64])
            .collect();
        for st in &mut self.stages {
            // glide each parameter towards its target, in its own scale
            for (k, q) in st.spec.op.params.iter().enumerate() {
                if k == st.on {
                    continue;
                }
                let (t, s) = (st.target[k], st.now[k]);
                st.now[k] = match q.scale {
                    Scale::Step => t,
                    Scale::Linear => t + (s - t) * ba,
                    Scale::Log if t > 0.0 && s > 0.0 => m::exp(m::ln(t) + (m::ln(s) - m::ln(t)) * ba),
                    Scale::Log => t,
                };
            }
            let p = st.now.clone();
            let on_t = st.target[st.on];
            let held = on_t > 0.5;
            let send = st.is_send();
            // filter coefficients, interpolated across the block
            let (mut g0, mut g1, mut k) = (0.0, 0.0, 1.0);
            if let State::Filter { g, .. } = &mut st.state {
                g1 = Svf::coefficient(p[0], sr);
                g0 = if *g == 0.0 { g1 } else { *g };
                k = 1.0 / p[1];
                *g = g1;
            }
            let mode = st.spec.mode;
            for (i, x) in buf.iter_mut().enumerate() {
                st.on_s = on_t + (st.on_s - on_t) * self.ta;
                let ts = st.on_s;
                let song = self.song0 + (self.n + i as u64) as f64;
                let w = match &mut st.state {
                    State::Filter { svf, .. } => {
                        let g = g0 + (g1 - g0) * (i as f64 / n as f64);
                        svf.run(mode, g, k, *x)
                    }
                    State::Delay(d) => {
                        let w = d.run(*x, ts, p[0] * self.beat, p[1]);
                        [w[0] * p[2], w[1] * p[2]]
                    }
                    State::Reverb(r) => r.run(*x, ts, p[0], p[1]),
                    State::Flanger(f) => f.run(*x, sr, p[0], p[1]),
                    State::Repeat(r) => r.run(*x, self.n + i as u64, song, p[0] * self.beat, p[1], held, ts, self.ga),
                    State::Slice(s) => s.run(*x, song, p[0] * self.beat, p[1], self.ga),
                    State::Crush(c) => c.run(*x, p[0], p[1]),
                    State::Ring(r) => r.run(*x, sr, p[0], p[1]),
                };
                *x = if send {
                    [x[0] + w[0], x[1] + w[1]]
                } else if ts == 0.0 {
                    *x
                } else {
                    [x[0] * (1.0 - ts) + w[0] * ts, x[1] * (1.0 - ts) + w[1] * ts]
                };
            }
        }
        for (i, x) in buf.iter().enumerate() {
            out_l[i] = if x[0].is_finite() { x[0] as f32 } else { 0.0 };
            out_r[i] = if x[1].is_finite() { x[1] as f32 } else { 0.0 };
        }
        self.n += n as u64;
    }
}

/// Render `input` (planar stereo) through the stages, applying `events`
/// (any order) at block boundaries. Returns planar stereo of the same length.
pub fn render(grid: Grid, specs: Vec<StageSpec>, events: &[Event], input: [&[f32]; 2]) -> Result<[Vec<f32>; 2], ChainError> {
    let mut chain = Chain::new(grid, specs)?;
    let len = input[0].len().min(input[1].len());
    let mut events = events.to_vec();
    events.sort_by_key(|e| e.frame);
    let mut next = 0;
    let (mut l, mut r) = (vec![0f32; len], vec![0f32; len]);
    let mut s = 0;
    while s < len {
        let e = (s + BLOCK).min(len);
        while next < events.len() && events[next].frame <= s as u64 {
            let ev = events[next];
            chain.set(ev.stage, ev.param, ev.value);
            next += 1;
        }
        chain.process([&input[0][s..e], &input[1][s..e]], [&mut l[s..e], &mut r[s..e]]);
        s = e;
    }
    Ok([l, r])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalogue::operator;

    const SR: f64 = 48000.0;

    fn grid() -> Grid {
        Grid { sample_rate: SR, bpm: 120.0, song_frame0: 0.0 }
    }

    fn sine(f: f64, n: usize) -> Vec<f32> {
        (0..n).map(|i| (m::sin(m::TAU * f * i as f64 / SR) * 0.5) as f32).collect()
    }

    fn rms(v: &[f32]) -> f64 {
        (v.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>() / v.len() as f64).sqrt()
    }

    fn spec(name: &str, set: &[(&str, f64)]) -> StageSpec {
        let op = operator(name).unwrap();
        let mut s = StageSpec::new(op);
        for (k, v) in set {
            s.values[op.index(k).unwrap()] = *v;
        }
        s
    }

    #[test]
    fn a_stage_that_is_off_passes_its_input_exactly() {
        let x = sine(440.0, 9600);
        let specs = vec![spec("filter", &[("cutoff", 200.0), ("on", 0.0)]), spec("crush", &[("bits", 3.0), ("on", 0.0)])];
        let [l, r] = render(grid(), specs, &[], [&x, &x]).unwrap();
        assert_eq!(l, x);
        assert_eq!(r, x);
    }

    #[test]
    fn a_low_pass_in_the_chain_takes_out_the_highs() {
        let hi = sine(8000.0, 9600);
        let lo = sine(60.0, 9600);
        let specs = || vec![spec("filter", &[("cutoff", 300.0)])];
        let [h, _] = render(grid(), specs(), &[], [&hi, &hi]).unwrap();
        let [l, _] = render(grid(), specs(), &[], [&lo, &lo]).unwrap();
        assert!(rms(&h[4800..]) < 0.01, "8 kHz through 300 Hz: {}", rms(&h[4800..]));
        assert!(rms(&l[4800..]) > 0.3, "60 Hz through 300 Hz: {}", rms(&l[4800..]));
    }

    #[test]
    fn an_event_takes_effect_on_the_next_block() {
        // the filter starts off and is switched on at frame 1000: blocks up
        // to 1024 are dry, and the next one is not
        let x = sine(8000.0, 4096);
        let specs = vec![spec("filter", &[("cutoff", 100.0), ("on", 0.0)])];
        let ev = [Event { frame: 1000, stage: 0, param: 2, value: 1.0 }];
        let [l, _] = render(grid(), specs, &ev, [&x, &x]).unwrap();
        assert_eq!(&l[..1024], &x[..1024]);
        assert_ne!(l[1024], x[1024]);
    }

    #[test]
    fn delay_echoes_after_its_note_value_and_rings_on_when_off() {
        // one click; a quarter note at 120 bpm is 24000 frames
        let mut x = vec![0f32; 60000];
        x[0] = 1.0;
        let specs = vec![spec("delay", &[("beats", 1.0), ("feedback", 0.5)])];
        // the send closes after the click has gone in
        let ev = [Event { frame: 256, stage: 0, param: 3, value: 0.0 }];
        let [l, r] = render(grid(), specs, &ev, [&x, &x]).unwrap();
        let near = |v: &[f32], at: usize| v[at - 200..at + 200].iter().fold(0f32, |m, s| m.max(s.abs()));
        assert!(near(&l, 24000).max(near(&r, 24000)) > 0.05, "first echo");
        assert!(near(&l, 48000).max(near(&r, 48000)) > 0.01, "second echo, after the send closed");
    }

    #[test]
    fn operators_without_a_renderer_are_refused() {
        let e = Chain::new(grid(), vec![StageSpec::new(operator("drive").unwrap())]).err();
        assert_eq!(e, Some(ChainError::Unrendered("drive")));
    }
}
