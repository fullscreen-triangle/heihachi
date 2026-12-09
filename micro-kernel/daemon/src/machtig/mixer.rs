//! The deck mixer: a checked set, played offline.
//!
//! Each deck reads its track where the timeline puts its playhead (pitched
//! with the tempo match, as a DJ deck without key lock: the 4-point Hermite
//! read also converts the track's sample rate to the set's), then runs its
//! effects (a `.sgn` chain, the pad), then its three-band isolator, its
//! filter and its fader. The decks are summed and limited at -1 dBFS.
//!
//! - Jumps (a start, a hold's entry) fade in over 3 ms; a loop crossfades
//!   into its start over its last 3 ms; a release continues without a jump.
//! - The isolator splits at 250 Hz and 2.5 kHz with zero-phase filters
//!   (2nd-order Butterworth run forward and backward, as the render is
//!   offline), the mid being what the other two leave: with every band at
//!   0 dB the deck is its input, and a killed band leaves about -32 dB of
//!   itself an octave from the crossover.
//! - The filter knob runs from a 60 Hz low-pass (-1) through open (0) to an
//!   8 kHz high-pass (1); within 0.05 of open it fades to dry, so 0 is exact.
//! - An effect starts at its span, lets go (`on` to 0) at its end, and keeps
//!   its tail for 4 s; a render that starts mid-set pre-rolls 4 s so tails
//!   and filters are in their state.
//!
//! The render streams in chunks of about 0.75 s, so a set of any length
//! holds only its tracks and a few chunks in memory.

use sangoma_dsp::catalogue::ON;
use sangoma_dsp::chain::{Chain, Event, Grid, BLOCK};

use super::plan::{control_at, DeckPlan, Segment, Timeline};
use crate::daw::dsp::{db_to_gain, Biquad, Limiter, Processor};
use crate::daw::session::LimiterParams;

const FADE: f64 = 0.003;
const TAIL: f64 = 4.0;
const PREROLL: f64 = 4.0;

/// A track's audio: interleaved stereo at its own rate.
pub struct Source<'a> {
    pub audio: &'a [f32],
    pub rate: u32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Stats {
    pub frames: u64,
    pub peak: f32,
}

const CHUNK: usize = 32 * 1024;
/// Context each side of a chunk for the zero-phase filters (their
/// transients die in a few milliseconds).
const PAD: usize = 4096;

/// Render set frames `from..to` (clamped to the set), handing interleaved
/// stereo to `sink` chunk by chunk.
pub fn render(tl: &Timeline, sources: &[Source], from: f64, to: f64, sink: &mut dyn FnMut(&[f32])) -> Stats {
    let sr = tl.sample_rate as f64;
    let from = from.max(0.0).floor();
    let to = to.min(tl.length + TAIL * sr).max(from + 1.0).ceil();
    let start = (from - PREROLL * sr).max(0.0).floor();
    let limiter_params = LimiterParams::default();
    let look = ((limiter_params.lookahead_ms * 0.001 * sr) as usize).max(1);
    let total = (to - start) as usize + look;
    let skip = (from - start) as usize + look;
    let len = (to - from) as usize;

    let mut decks: Vec<DeckState> = tl.decks.iter().filter_map(|d| sources.get(d.track).map(|s| DeckState::new(tl, d, s, start))).collect();
    let mut lim = Limiter::new(&limiter_params, sr);
    let mut stats = Stats::default();
    let mut done = 0usize; // frames rendered from `start`
    let mut out = Vec::with_capacity(CHUNK * 2);
    while done < total {
        let n = CHUNK.min(total - done);
        let mut l = vec![0f32; n];
        let mut r = vec![0f32; n];
        for d in decks.iter_mut() {
            let (dl, dr) = d.chunk(done, n);
            for i in 0..n {
                l[i] += dl[i];
                r[i] += dr[i];
            }
        }
        for (cl, cr) in l.chunks_mut(BLOCK).zip(r.chunks_mut(BLOCK)) {
            lim.process(cl, cr);
        }
        out.clear();
        for i in 0..n {
            let k = done + i;
            if k >= skip && k < skip + len {
                out.push(l[i]);
                out.push(r[i]);
                stats.peak = stats.peak.max(l[i].abs()).max(r[i].abs());
            }
        }
        if !out.is_empty() {
            stats.frames += (out.len() / 2) as u64;
            sink(&out);
        }
        done += n;
    }
    stats
}

/// Render into memory (tests, short loops).
pub fn render_vec(tl: &Timeline, sources: &[Source], from: f64, to: f64) -> (Vec<f32>, Stats) {
    let mut v = Vec::new();
    let stats = render(tl, sources, from, to, &mut |c| v.extend_from_slice(c));
    (v, stats)
}

/// 4-point Hermite read of channel `c` at fractional frame `x`.
fn read(src: &Source, c: usize, x: f64) -> f32 {
    let frames = (src.audio.len() / 2) as i64;
    let i = x.floor() as i64;
    let t = (x - i as f64) as f32;
    let at = |k: i64| if k < 0 || k >= frames { 0.0 } else { src.audio[k as usize * 2 + c] };
    let (y0, y1, y2, y3) = (at(i - 1), at(i), at(i + 1), at(i + 2));
    let c0 = y1;
    let c1 = 0.5 * (y2 - y0);
    let c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
    let c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
    ((c3 * t + c2) * t + c1) * t + c0
}

/// The deck's playhead output at set frame `f` (both channels), with the
/// fades at jumps and the crossfade round a loop.
fn playhead(seg: &Segment, next_seamless: bool, src: &Source, f: f64, sr: f64) -> [f32; 2] {
    let fade = FADE * sr;
    let srate = src.rate as f64;
    let mut g = 1.0f64;
    if !seg.seamless && f - seg.from < fade {
        g *= (f - seg.from) / fade;
    }
    if !next_seamless && seg.to - f < fade {
        g *= ((seg.to - f) / fade).max(0.0);
    }
    let p = seg.pos + (f - seg.from) / sr * seg.rate;
    let out = match seg.looped {
        Some((ls, len)) if len > 0.0 => {
            let q = ls + (p - ls).rem_euclid(len);
            let xf = (FADE * seg.rate).min(len / 4.0);
            let edge = ls + len - xf;
            if q > edge && p >= ls + len - xf {
                // the loop's end runs on into its start
                let w = ((q - edge) / xf) as f32;
                let a = [read(src, 0, q * srate), read(src, 1, q * srate)];
                let b = [read(src, 0, (q - len) * srate), read(src, 1, (q - len) * srate)];
                [a[0] * (1.0 - w) + b[0] * w, a[1] * (1.0 - w) + b[1] * w]
            } else {
                [read(src, 0, q * srate), read(src, 1, q * srate)]
            }
        }
        _ => [read(src, 0, p * srate), read(src, 1, p * srate)],
    };
    [out[0] * g as f32, out[1] * g as f32]
}

/// A topology-preserving state-variable filter (one channel).
#[derive(Default, Clone, Copy)]
struct Svf {
    ic1: f64,
    ic2: f64,
}

impl Svf {
    /// (low, high) outputs for cutoff `fc`, damping `k`.
    fn tick(&mut self, x: f64, fc: f64, k: f64, sr: f64) -> (f64, f64) {
        let g = (std::f64::consts::PI * (fc / sr).min(0.49)).tan();
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let v3 = x - self.ic2;
        let v1 = a1 * self.ic1 + a2 * v3;
        let v2 = self.ic2 + a2 * self.ic1 + a3 * v3;
        self.ic1 = 2.0 * v1 - self.ic1;
        self.ic2 = 2.0 * v2 - self.ic2;
        let low = v2;
        let high = x - k * v1 - v2;
        (low, high)
    }
}

/// The filter knob's cutoff and whether it is a high-pass.
fn knob(v: f64) -> (f64, bool) {
    if v < 0.0 {
        (20_000.0 * (60.0f64 / 20_000.0).powf(-v), false)
    } else {
        (20.0 * (8_000.0f64 / 20.0).powf(v), true)
    }
}

fn gain_of(db: f64) -> f64 {
    if db == f64::NEG_INFINITY {
        0.0
    } else {
        db_to_gain(db)
    }
}

struct Running {
    chain: Chain,
    /// Set frame the effect starts at.
    from: f64,
    /// Set frame after which it is dropped (its end plus the tail).
    until: f64,
    events: Vec<Event>,
    next: usize,
}

/// Forward-backward 2nd-order Butterworth over `x` (zero phase): the part
/// `pad..len-pad` is the filtered middle.
fn zero_phase(x: &[f64], lp: bool, fc: f64, sr: f64) -> Vec<f64> {
    let q = std::f64::consts::FRAC_1_SQRT_2;
    let mk = || if lp { Biquad::lowpass(fc, q, sr) } else { Biquad::highpass(fc, q, sr) };
    let mut f = mk();
    let mut y: Vec<f64> = x.iter().map(|v| f.tick(*v)).collect();
    let mut b = mk();
    for v in y.iter_mut().rev() {
        *v = b.tick(*v);
    }
    y
}

/// One deck, rendered chunk by chunk: the playhead and effects run one
/// chunk ahead of the isolator, which needs that much of the future.
struct DeckState<'a> {
    tl: &'a Timeline,
    d: &'a DeckPlan,
    src: &'a Source<'a>,
    sr: f64,
    start: f64,
    segs: Vec<Segment>,
    pending: Vec<usize>,
    effects: Vec<Running>,
    /// Pre-isolator signal from `buf_from` (frames from `start`).
    buf: [Vec<f32>; 2],
    buf_from: usize,
    /// How far the pre-isolator signal has been made.
    made: usize,
    svf: [Svf; 2],
    g: [f64; 4],
    fv: f64,
    smooth: f64,
}

impl<'a> DeckState<'a> {
    fn new(tl: &'a Timeline, d: &'a DeckPlan, src: &'a Source<'a>, start: f64) -> Self {
        let sr = tl.sample_rate as f64;
        let mut segs = d.segments.clone();
        segs.sort_by(|a, b| a.from.total_cmp(&b.from));
        let mut pending: Vec<usize> = (0..d.effects.len()).collect();
        pending.sort_by(|a, b| d.effects[*a].from.total_cmp(&d.effects[*b].from));
        let at = |c: &str| control_at(&d.controls, c, start);
        DeckState {
            tl,
            d,
            src,
            sr,
            start,
            segs,
            pending,
            effects: Vec::new(),
            buf: [Vec::new(), Vec::new()],
            buf_from: 0,
            made: 0,
            svf: [Svf::default(), Svf::default()],
            g: [gain_of(at("low")), gain_of(at("mid")), gain_of(at("high")), gain_of(at("gain"))],
            fv: at("filter"),
            smooth: (-1.0 / (0.005 * sr)).exp(),
        }
    }

    /// Make the pre-isolator signal up to frame `until` (from `start`).
    fn make(&mut self, until: usize) {
        while self.made < until {
            let n = BLOCK.min(until - self.made);
            let f0 = self.start + self.made as f64;
            let mut l = vec![0f32; n];
            let mut r = vec![0f32; n];
            for i in 0..n {
                let f = f0 + i as f64;
                if let Some(k) = self.segs.iter().rposition(|s| s.from <= f && f < s.to) {
                    let next_seamless = self.segs.get(k + 1).is_some_and(|s| s.seamless && (s.from - self.segs[k].to).abs() < 1.0);
                    let [a, b] = playhead(&self.segs[k], next_seamless, self.src, f, self.sr);
                    l[i] = a;
                    r[i] = b;
                }
            }
            self.effects_block(f0, &mut l, &mut r);
            self.buf[0].extend_from_slice(&l);
            self.buf[1].extend_from_slice(&r);
            self.made += n;
        }
    }

    fn effects_block(&mut self, f0: f64, l: &mut [f32], r: &mut [f32]) {
        let (sr, len, d, tempo) = (self.sr, l.len(), self.d, self.tl.tempo);
        let effects = &mut self.effects;
        self.pending.retain(|&k| {
            let e = &d.effects[k];
            if e.from >= f0 + len as f64 {
                return true;
            }
            if e.to + TAIL * sr > f0 {
                let grid = Grid { sample_rate: sr, bpm: tempo, song_frame0: e.from };
                if let Ok(chain) = Chain::new(grid, e.specs.clone()) {
                    let mut events = e.events.clone();
                    // let go at the span's end
                    let end = (e.to - e.from).max(0.0) as u64;
                    for (si, spec) in e.specs.iter().enumerate() {
                        if let Some(on) = spec.op.index(ON) {
                            events.push(Event { frame: end, stage: si, param: on, value: 0.0 });
                        }
                    }
                    events.sort_by_key(|e| e.frame);
                    effects.push(Running { chain, from: e.from, until: e.to + TAIL * sr, events, next: 0 });
                }
            }
            false
        });
        for run in effects.iter_mut() {
            let a = ((run.from - f0).max(0.0).ceil() as usize).min(len);
            let b = ((run.until - f0).max(0.0).ceil() as usize).min(len);
            if a >= b {
                continue;
            }
            let rel = (f0 + a as f64 - run.from).max(0.0) as u64;
            while run.next < run.events.len() && run.events[run.next].frame <= rel {
                let e = run.events[run.next];
                run.chain.set(e.stage, e.param, e.value);
                run.next += 1;
            }
            let inl: Vec<f32> = l[a..b].to_vec();
            let inr: Vec<f32> = r[a..b].to_vec();
            run.chain.process([&inl, &inr], [&mut l[a..b], &mut r[a..b]]);
        }
        effects.retain(|run| run.until > f0 + len as f64);
    }

    /// The deck's output for frames `at..at+n` (from `start`).
    fn chunk(&mut self, at: usize, n: usize) -> (Vec<f32>, Vec<f32>) {
        self.make(at + n + PAD);
        // drop what is no longer needed as left context
        let keep_from = at.saturating_sub(PAD);
        if keep_from > self.buf_from {
            let drop = keep_from - self.buf_from;
            for c in 0..2 {
                self.buf[c].drain(..drop);
            }
            self.buf_from = keep_from;
        }
        let lo_i = at - self.buf_from;
        let sr = self.sr;
        let mut split: Vec<[Vec<f64>; 3]> = Vec::new(); // per channel: x, low, high
        for c in 0..2 {
            let x: Vec<f64> = self.buf[c].iter().map(|v| *v as f64).collect();
            let low = zero_phase(&x, true, 250.0, sr);
            let high = zero_phase(&x, false, 2500.0, sr);
            split.push([x, low, high]);
        }
        let mut out = [vec![0f32; n], vec![0f32; n]];
        let at_c = |c: &str, f: f64| control_at(&self.d.controls, c, f);
        let mut j = 0;
        while j < n {
            let len = BLOCK.min(n - j);
            let f0 = self.start + (at + j) as f64;
            let f1 = f0 + len as f64;
            let t0 = [gain_of(at_c("low", f0)), gain_of(at_c("mid", f0)), gain_of(at_c("high", f0)), gain_of(at_c("gain", f0))];
            let t1 = [gain_of(at_c("low", f1)), gain_of(at_c("mid", f1)), gain_of(at_c("high", f1)), gain_of(at_c("gain", f1))];
            let (v0, v1) = (at_c("filter", f0), at_c("filter", f1));
            for k in 0..len {
                let u = k as f64 / len as f64;
                for b in 0..4 {
                    let target = t0[b] + (t1[b] - t0[b]) * u;
                    self.g[b] = target + (self.g[b] - target) * self.smooth;
                }
                let vt = v0 + (v1 - v0) * u;
                self.fv = vt + (self.fv - vt) * self.smooth;
                let (fc, hp) = knob(self.fv);
                let wet = (self.fv.abs() / 0.05).min(1.0);
                let i = lo_i + j + k;
                for c in 0..2 {
                    let [x, low, high] = &split[c];
                    let (x, lo, hi) = (x[i], low[i], high[i]);
                    let mid = x - lo - hi;
                    let mut y = lo * self.g[0] + mid * self.g[1] + hi * self.g[2];
                    let (fl, fh) = self.svf[c].tick(y, fc, 1.1, sr);
                    y = y * (1.0 - wet) + (if hp { fh } else { fl }) * wet;
                    out[c][j + k] = (y * self.g[3]) as f32;
                }
            }
            j += len;
        }
        let [l, r] = out;
        (l, r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machtig::plan::{ControlEvent, DeckPlan, Segment, Timeline};

    const SR: u32 = 44_100;

    fn tl(decks: Vec<DeckPlan>, length: f64) -> Timeline {
        Timeline { tempo: 174.0, sample_rate: SR, bar_frames: 240.0 / 174.0 * SR as f64, length, decks, blocks: Vec::new() }
    }

    fn deck_plan(segments: Vec<Segment>, controls: Vec<ControlEvent>) -> DeckPlan {
        DeckPlan { id: "a".into(), track: 0, track_id: "a".into(), segments, controls, effects: Vec::new() }
    }

    fn noise(n: usize) -> Vec<f32> {
        let mut s = 1u32;
        (0..n * 2)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s as f32 / u32::MAX as f32 - 0.5) * 0.5
            })
            .collect()
    }

    #[test]
    fn a_deck_at_rate_one_with_controls_open_plays_its_track_exactly() {
        let audio = noise(SR as usize * 3);
        let src = [Source { audio: &audio, rate: SR }];
        let seg = Segment { from: 0.0, to: 3.0 * SR as f64, pos: 0.0, rate: 1.0, looped: None, seamless: true };
        let t = tl(vec![deck_plan(vec![seg], Vec::new())], 3.0 * SR as f64);
        let (audio_out, _) = render_vec(&t, &src, SR as f64, 2.0 * SR as f64);
        // one second in, a second long: the track's own samples (the limiter
        // has nothing to do at -6 dBFS)
        for i in 0..SR as usize {
            for c in 0..2 {
                let want = audio[(SR as usize + i) * 2 + c];
                assert!((audio_out[i * 2 + c] - want).abs() < 1e-6, "frame {i}: {} vs {want}", audio_out[i * 2 + c]);
            }
        }
    }

    #[test]
    fn a_killed_band_takes_its_energy_and_the_kill_is_heard_where_the_program_says() {
        let n = SR as usize * 4;
        // 100 Hz under 5 kHz
        let audio: Vec<f32> = (0..n)
            .flat_map(|i| {
                let t = i as f64 / SR as f64;
                let v = (0.3 * (2.0 * std::f64::consts::PI * 100.0 * t).sin() + 0.1 * (2.0 * std::f64::consts::PI * 5000.0 * t).sin()) as f32;
                [v, v]
            })
            .collect();
        let src = [Source { audio: &audio, rate: SR }];
        let seg = Segment { from: 0.0, to: n as f64, pos: 0.0, rate: 1.0, looped: None, seamless: true };
        let kill = ControlEvent { control: "low".into(), from: 2.0 * SR as f64, to: 2.0 * SR as f64, start: f64::NEG_INFINITY, end: f64::NEG_INFINITY, order: 1, line: 1 };
        let t = tl(vec![deck_plan(vec![seg], vec![kill])], n as f64);
        let (audio_out, _) = render_vec(&t, &src, 0.0, n as f64);
        let rms = |a: usize, b: usize| (audio_out[a * 2..b * 2].iter().step_by(2).map(|x| (*x as f64).powi(2)).sum::<f64>() / (b - a) as f64).sqrt();
        let before = rms(SR as usize, 2 * SR as usize - 1000);
        let after = rms(2 * SR as usize + 2000, 3 * SR as usize);
        // before: 0.3 and 0.1 sines (rms ≈ 0.224); after: the 5 kHz alone (≈ 0.0707)
        assert!((before - 0.2236).abs() < 0.01, "before {before}");
        assert!((after - 0.0707).abs() < 0.01, "after {after}");
    }

    #[test]
    fn a_pitched_deck_plays_its_track_faster() {
        // a 441 Hz tone at 1.05x is 463 Hz
        let n = SR as usize * 2;
        let audio: Vec<f32> = (0..n).flat_map(|i| {
            let v = (0.5 * (2.0 * std::f64::consts::PI * 441.0 * i as f64 / SR as f64).sin()) as f32;
            [v, v]
        }).collect();
        let src = [Source { audio: &audio, rate: SR }];
        let seg = Segment { from: 0.0, to: SR as f64, pos: 0.0, rate: 1.05, looped: None, seamless: true };
        let t = tl(vec![deck_plan(vec![seg], Vec::new())], SR as f64);
        let (audio_out, _) = render_vec(&t, &src, 0.0, SR as f64);
        let crossings = audio_out.chunks(2).collect::<Vec<_>>().windows(2).filter(|w| w[0][0] <= 0.0 && w[1][0] > 0.0).count();
        assert!((crossings as f64 - 463.05).abs() <= 2.0, "{crossings}");
    }

    #[test]
    fn a_loop_comes_round_without_a_click() {
        let n = SR as usize * 2;
        let audio: Vec<f32> = (0..n).flat_map(|i| {
            let v = (0.5 * (2.0 * std::f64::consts::PI * 100.0 * i as f64 / SR as f64).sin()) as f32;
            [v, v]
        }).collect();
        let src = [Source { audio: &audio, rate: SR }];
        // a 0.1234 s loop (not a whole number of periods) for 1 s
        let seg = Segment { from: 0.0, to: SR as f64, pos: 0.2, rate: 1.0, looped: Some((0.2, 0.1234)), seamless: true };
        let t = tl(vec![deck_plan(vec![seg], Vec::new())], SR as f64);
        let (audio_out, _) = render_vec(&t, &src, 0.0, SR as f64);
        let step = audio_out.chunks(2).collect::<Vec<_>>().windows(2).map(|w| (w[1][0] - w[0][0]).abs()).fold(0f32, f32::max);
        // a 100 Hz sine at 0.5 moves at most 0.0071 a sample; a hard jump
        // would be up to 1.0
        assert!(step < 0.02, "largest step {step}");
    }
}
