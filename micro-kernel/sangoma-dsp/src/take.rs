//! A pad take as parameter changes: what is written into `.sgn` as `set`
//! lines and rendered by [`crate::chain`].
//!
//! The pad records where the finger was (X, Y, touch) and which program was
//! chosen, at frames of the pass. Each program becomes a stage (its
//! operator, in the order the take first used it); each move becomes the
//! values the program's X and Y meant (the pad's own mapping,
//! [`params_of`]), and touch becomes the stage's `on`. A stage whose program
//! is not chosen is off, so it passes its input untouched.
//!
//! Written into code, a value keeps six significant figures ([`written`]).
//! Unrounded, the chain renders what the pad played (a test below holds them
//! to a millionth of the peak); written, within -60 dB, except the crusher.

use crate::catalogue::{operator, ON, PAD_PROGRAMS};
use crate::chain::{Event, StageSpec, BLOCK};
use crate::m;
use crate::ops::Mode;
use crate::pad::{params_of, PROGRAMS};

/// One recorded move: the pad's state from `frame` (frames into the pass).
#[derive(Clone, Copy, Debug)]
pub struct Move {
    pub frame: f64,
    pub x: f64,
    pub y: f64,
    pub touch: f64,
    pub program: i32,
}

/// A stage of the take: which program it is, and the stage it renders.
#[derive(Clone, Debug)]
pub struct TakeStage {
    pub program: usize,
    /// The program's id (`lpf`, `delay`, ...), used as the stage's name.
    pub name: &'static str,
    /// The mode word, for the filter programs.
    pub word: Option<&'static str>,
    pub spec: StageSpec,
}

#[derive(Clone, Debug)]
pub struct Take {
    pub stages: Vec<TakeStage>,
    /// Frames are where the pad heard the change: the start of a block.
    pub events: Vec<Event>,
}

/// `value` at a parameter's resolution, and how to write it: as many
/// decimals as the resolution has. The value returned is the one the
/// written text parses to, so code and render agree.
pub fn quantise(value: f64, resolution: f64) -> (f64, String) {
    let decimals = if resolution >= 1.0 { 0 } else { (-m::floor(libm::log10(resolution) + 1e-9)) as usize };
    let q = m::round(value / resolution) * resolution;
    let mut text = format!("{q:.decimals$}");
    if text.contains('.') {
        text = text.trim_end_matches('0').trim_end_matches('.').to_string();
    }
    if text == "-0" {
        text = "0".into();
    }
    (text.parse().unwrap_or(q), text)
}

/// `value` to `digits` significant figures, and how to write it.
pub fn significant(value: f64, digits: i32) -> (f64, String) {
    if value == 0.0 || !value.is_finite() {
        return (0.0, "0".into());
    }
    let mag = m::floor(libm::log10(value.abs()));
    let step = m::pow(10.0, mag - (digits - 1) as f64);
    quantise(value, step)
}

/// The frame a change made at `frame` is heard from: the next block start.
pub fn heard_at(frame: f64) -> u64 {
    let b = BLOCK as f64;
    (m::ceil(frame.max(0.0) / b) * b) as u64
}

/// How a take writes a value: to six significant figures, and never
/// coarser than the operator's resolution. A finger's position is not a
/// round number, and an oscillator's rate rounded to its resolution drifts
/// in phase over a pass; six figures keep the print what was played.
pub fn written(value: f64, resolution: f64) -> (f64, String) {
    let (q, text) = significant(value, 6);
    if (q - value).abs() <= resolution / 2.0 {
        (q, text)
    } else {
        quantise(value, resolution)
    }
}

/// The take as stages and events. `beat` is frames per beat; `round` writes
/// every value as `.sgn` will ([`written`]), so code and render agree.
pub fn from_moves(moves: &[Move], beat: f64, round: bool) -> Take {
    let mut moves = moves.to_vec();
    moves.sort_by(|a, b| a.frame.total_cmp(&b.frame));
    let valid = |p: i32| (0..PROGRAMS.len() as i32).contains(&p);

    // the programs the take engages, in the order it first engages them
    let mut stages: Vec<TakeStage> = Vec::new();
    for mv in &moves {
        if !valid(mv.program) || mv.touch <= 0.0 || stages.iter().any(|s| s.program == mv.program as usize) {
            continue;
        }
        let pi = mv.program as usize;
        let (op_name, word, _, _) = PAD_PROGRAMS[pi];
        let op = operator(op_name).expect("pad programs are operators");
        let mut spec = StageSpec::new(op);
        spec.mode = match word {
            Some("high") => Mode::High,
            Some("band") => Mode::Band,
            _ => Mode::Low,
        };
        // the stage starts where the finger first was on this program
        let first = moves.iter().find(|m| m.program == mv.program).unwrap_or(mv);
        let (xv, yv) = values(pi, first.x, first.y, beat, round);
        spec.values[xi(pi)] = xv;
        spec.values[yi(pi)] = yv;
        spec.values[op.index(ON).unwrap()] = 0.0;
        stages.push(TakeStage { program: pi, name: PROGRAMS[pi].id, word, spec });
    }

    let mut last: Vec<Vec<f64>> = stages.iter().map(|s| s.spec.values.clone()).collect();
    let mut events = Vec::new();
    for mv in &moves {
        let frame = heard_at(mv.frame);
        for (si, st) in stages.iter().enumerate() {
            let on = st.spec.op.index(ON).unwrap();
            let mut want: Vec<(usize, f64)> = Vec::new();
            if valid(mv.program) && st.program == mv.program as usize {
                let (xv, yv) = values(st.program, mv.x, mv.y, beat, round);
                want.push((xi(st.program), xv));
                want.push((yi(st.program), yv));
                let t = if round { written(mv.touch, 0.01).0 } else { mv.touch };
                want.push((on, t));
            } else {
                want.push((on, 0.0));
            }
            for (param, value) in want {
                if last[si][param] != value {
                    last[si][param] = value;
                    events.push(Event { frame, stage: si, param, value });
                }
            }
        }
    }
    Take { stages, events }
}

fn xi(program: usize) -> usize {
    let (op, _, x, _) = PAD_PROGRAMS[program];
    operator(op).unwrap().index(x).unwrap()
}

fn yi(program: usize) -> usize {
    let (op, _, _, y) = PAD_PROGRAMS[program];
    operator(op).unwrap().index(y).unwrap()
}

/// What X and Y mean for a program, in its operator's units.
fn values(program: usize, x: f64, y: f64, beat: f64, round: bool) -> (f64, f64) {
    let p = params_of(program as i32, x, y, beat);
    if !round {
        return (p.a, p.b);
    }
    let (op, _, xn, yn) = PAD_PROGRAMS[program];
    let o = operator(op).unwrap();
    let (qx, qy) = (o.param(xn).unwrap(), o.param(yn).unwrap());
    let clamp = |v: f64, q: &crate::catalogue::Param| v.max(q.min).min(q.max);
    (written(clamp(p.a, qx), qx.resolution).0, written(clamp(p.b, qy), qy.resolution).0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chain::{render, Grid};
    use crate::pad::{Grid as PadGrid, Pad};

    const SR: f64 = 48000.0;
    const BPM: f64 = 120.0;

    /// The pad as the print runs it: blocks of 128, each taking the last
    /// move made on or before its first frame.
    fn pad_render(moves: &[Move], input: &[f32], song0: f64) -> Vec<f32> {
        let mut pad = Pad::new(PadGrid { sample_rate: SR, bpm: BPM, song_frame0: song0, loop_len: 0.0, start_frame: 0.0 });
        let mut out = vec![0f32; input.len()];
        let mut s = 0;
        while s < input.len() {
            let e = (s + BLOCK).min(input.len());
            let cur = moves.iter().filter(|m| heard_at(m.frame) <= s as u64).last().copied().unwrap_or(moves[0]);
            let mut r = vec![0f32; e - s];
            pad.process([&input[s..e], &input[s..e]], [&mut out[s..e], &mut r], s as f64, cur.program as f64, cur.x, cur.y, cur.touch);
            s = e;
        }
        out
    }

    fn chain_render(moves: &[Move], input: &[f32], song0: f64, round: bool) -> Vec<f32> {
        let take = from_moves(moves, SR * 60.0 / BPM, round);
        let specs = take.stages.into_iter().map(|s| s.spec).collect();
        let [l, _] = render(Grid { sample_rate: SR, bpm: BPM, song_frame0: song0 }, specs, &take.events, [input, input]).unwrap();
        l
    }

    fn signal(n: usize) -> Vec<f32> {
        // a saw-ish chord with a pulse, so every program has something to do
        (0..n)
            .map(|i| {
                let t = i as f64 / SR;
                let v = 0.3 * m::sin(m::TAU * 110.0 * t) + 0.2 * m::sin(m::TAU * 1320.0 * t) + 0.1 * m::sin(m::TAU * 5000.0 * t);
                (v * if (i / 6000) % 2 == 0 { 1.0 } else { 0.4 }) as f32
            })
            .collect()
    }

    /// A take on one program: starts untouched at the pad's centre, touches,
    /// sweeps Y (and X, where X picks a note value it stays in one), lets go.
    fn moves(program: i32) -> Vec<Move> {
        let stepped = matches!(program, 3 | 6 | 7);
        let mut v = vec![Move { frame: 0.0, x: 0.5, y: 0.5, touch: 0.0, program }];
        for k in 1..40 {
            let t = k as f64 / 40.0;
            let x = if stepped { 0.5 } else { 0.1 + 0.8 * t };
            v.push(Move { frame: 3000.0 + k as f64 * 1777.3, x, y: 0.9 - 0.7 * t, touch: if k < 33 { 1.0 } else { 0.0 }, program });
        }
        v
    }

    fn peak(v: &[f32]) -> f64 {
        v.iter().fold(0f64, |m, s| m.max(s.abs() as f64))
    }

    fn worst(a: &[f32], b: &[f32]) -> f64 {
        a.iter().zip(b).fold(0f64, |m, (x, y)| m.max((*x as f64 - *y as f64).abs()))
    }

    /// Unrounded, the chain is the pad: every program, within a millionth
    /// of the peak.
    #[test]
    fn a_take_rendered_from_its_events_is_what_the_pad_played() {
        let input = signal(80000);
        for p in 0..10 {
            let mv = moves(p);
            let a = pad_render(&mv, &input, 96000.0);
            let b = chain_render(&mv, &input, 96000.0, false);
            let (w, pk) = (worst(&a, &b), peak(&a));
            assert!(w <= 1e-6 * pk, "program {p} ({}): worst {w:e} of peak {pk}", PROGRAMS[p as usize].id);
        }
    }

    /// Written as `.sgn` writes a take (six significant figures), the
    /// render stays within -60 dB of what the pad played.
    #[test]
    fn a_take_written_at_resolution_stays_close() {
        let input = signal(80000);
        for p in 0..10 {
            let mv = moves(p);
            let a = pad_render(&mv, &input, 96000.0);
            let b = chain_render(&mv, &input, 96000.0, true);
            let diff: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x - y).collect();
            let rel = rms_of(&diff) / rms_of(&a);
            // a crusher snaps to quantisation steps: any change of its depth
            // moves some samples by a whole step, a difference of the same
            // noise, not of the sound (measured -34.5 dB; the rest -77 dB or
            // identical)
            let bound = if p == 8 { 0.03 } else { 0.001 };
            assert!(rel < bound, "program {p} ({}): written at six figures costs {:.1} dB", PROGRAMS[p as usize].id, 20.0 * rel.log10());
        }
    }

    fn rms_of(v: &[f32]) -> f64 {
        (v.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>() / v.len() as f64).sqrt()
    }

    #[test]
    fn programs_switched_mid_take_become_stages_in_series() {
        let mv = vec![
            Move { frame: 0.0, x: 0.3, y: 0.4, touch: 1.0, program: 0 },
            Move { frame: 5000.0, x: 0.6, y: 0.4, touch: 1.0, program: 8 },
            Move { frame: 9000.0, x: 0.6, y: 0.4, touch: 0.0, program: 8 },
            Move { frame: 9500.0, x: 0.6, y: 0.4, touch: 0.0, program: 4 },
        ];
        let t = from_moves(&mv, 24000.0, true);
        let names: Vec<_> = t.stages.iter().map(|s| s.name).collect();
        // the reverb was chosen but never touched: no stage
        assert_eq!(names, ["lpf", "crush"]);
        // the low-pass is on from the start, off when crush takes over
        assert_eq!(t.stages[0].spec.values[2], 0.0);
        assert!(t.events.contains(&Event { frame: 0, stage: 0, param: 2, value: 1.0 }));
        assert!(t.events.contains(&Event { frame: 5120, stage: 0, param: 2, value: 0.0 }));
        assert!(t.events.contains(&Event { frame: 5120, stage: 1, param: 2, value: 1.0 }));
        assert!(t.events.contains(&Event { frame: 9088, stage: 1, param: 2, value: 0.0 }));
    }

    #[test]
    fn values_are_written_at_their_resolution() {
        assert_eq!(quantise(1234.56, 1.0), (1235.0, "1235".into()));
        assert_eq!(quantise(2.3456, 0.01), (2.35, "2.35".into()));
        assert_eq!(quantise(0.8400001, 0.001), (0.84, "0.84".into()));
        assert_eq!(quantise(301.04, 0.1), (301.0, "301".into()));
        assert_eq!(quantise(-0.001, 0.01), (0.0, "0".into()));
    }
}
