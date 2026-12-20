//! What a whole track carries, read from the full mix on import.
//!
//! A set's decks play finished masters, so everything a deck is steered by
//! comes from the mix itself:
//!
//! - **Tempo and beat grid.** The onset envelope (log spectral flux) is
//!   autocorrelated for the beat period, and the period and phase are then
//!   refined together as the frequency whose Fourier component of the
//!   envelope is strongest. A finished electronic master keeps one tempo, so
//!   the grid is one line: `first_beat + k * 60 / tempo`. Tempi are read in
//!   100..200 BPM (a half-time reading of drum and bass is doubled).
//! - **Bars.** The downbeat is the beat phase on which the track changes:
//!   sections start on bar lines, so the beat novelty summed over every
//!   fourth beat is largest on the downbeats.
//! - **Key.** Chroma over the whole track, correlated with the
//!   Krumhansl-Kessler profiles; given with its Camelot code and how far the
//!   best key stands above the next.
//! - **Markers.** Bar novelty (how different the bars after a line are from
//!   the bars before it), peaks at least a phrase apart, snapped to the
//!   track's four-bar grid; each section labelled by its level and bass
//!   (intro, build, drop, break, outro) and named as DJs name them: `intro`,
//!   `build1`, `drop1a`, `drop1b`, `break1`, ... A multi-part group answers
//!   to its own name too (`drop1` is `drop1a` to the end of `drop1b`).
//!
//! Every number here is a measurement of this file, and every one of them is
//! editable by hand in the set (`edited` records that a person has).

use rustfft::num_complex::Complex;
use serde::{Deserialize, Serialize};

/// Bumped when the analysis changes, so stale analyses can be redone.
pub const VERSION: u32 = 1;
/// Tempi are read in this range (BPM, upper bound exclusive).
pub const TEMPO_RANGE: (f64, f64) = (100.0, 200.0);
const N: usize = 2048;
const HOP: usize = 512;
/// Fewest bars between two markers found by novelty: a phrase.
const MIN_SECTION: usize = 8;
/// Where in a frame (seconds from its start) an attack is when the log flux
/// peaks for it: measured on drum hits (the grid tests), not derived.
const ONSET_LAG: f64 = 0.0359;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Analysis {
    pub version: u32,
    pub seconds: f64,
    /// Beats per minute.
    pub tempo: f64,
    /// Seconds: the downbeat of bar 1 (bars count from 1; audio before it
    /// is the pickup, bar 0).
    pub first_beat: f64,
    /// How much of the onset envelope the grid accounts for, 0..1.
    pub grid_strength: f64,
    pub key: Key,
    pub markers: Vec<Marker>,
    /// Per bar from bar 1: level and bass share, for drawing the track.
    pub bars: Vec<BarLevel>,
    /// Whether a person has changed the tempo, grid or markers.
    #[serde(default)]
    pub edited: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Key {
    /// e.g. "F minor"
    pub name: String,
    /// e.g. "4A"
    pub camelot: String,
    /// Correlation of the best key minus the next best: below about 0.05
    /// the key is a guess.
    pub confidence: f64,
}

/// A named span of the track, in its own bars (from 1; `end_bar` exclusive).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Marker {
    pub id: String,
    /// intro, build, drop, break, outro
    pub kind: String,
    /// The group this part belongs to (`drop1` for `drop1a`); equal to `id`
    /// for a section of one part.
    pub group: String,
    pub start_bar: u32,
    pub end_bar: u32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct BarLevel {
    pub rms_db: f32,
    /// Share of the bar's spectral energy below 150 Hz.
    pub low: f32,
}

impl Analysis {
    pub fn beat_seconds(&self) -> f64 {
        60.0 / self.tempo
    }

    pub fn bar_seconds(&self) -> f64 {
        4.0 * 60.0 / self.tempo
    }

    /// Seconds into the file where bar `b` (fractional, from 1) starts.
    pub fn bar_time(&self, b: f64) -> f64 {
        self.first_beat + (b - 1.0) * self.bar_seconds()
    }

    /// The bars the track spans: from bar 1 to the bar holding its end.
    pub fn bar_count(&self) -> u32 {
        (((self.seconds - self.first_beat) / self.bar_seconds()).ceil().max(1.0)) as u32
    }

    /// A marker by its id, or a group of parts by the group's name, as one
    /// span of bars.
    pub fn span(&self, name: &str) -> Option<(u32, u32)> {
        if let Some(m) = self.markers.iter().find(|m| m.id == name) {
            return Some((m.start_bar, m.end_bar));
        }
        let parts: Vec<&Marker> = self.markers.iter().filter(|m| m.group == name).collect();
        Some((parts.first()?.start_bar, parts.iter().map(|m| m.end_bar).max()?))
    }

    /// The names a deck's markers answer to: every part, and every group of
    /// more than one part.
    pub fn names(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for m in &self.markers {
            if m.group != m.id && !out.contains(&m.group) {
                out.push(m.group.clone());
            }
            out.push(m.id.clone());
        }
        out
    }
}

/// Analyse interleaved stereo at `rate`.
pub fn analyse(stereo: &[f32], rate: u32) -> Analysis {
    let sr = rate as f64;
    let mono: Vec<f32> = stereo.chunks(2).map(|f| 0.5 * (f[0] + *f.get(1).unwrap_or(&f[0]))).collect();
    let seconds = mono.len() as f64 / sr;
    let fps = sr / HOP as f64;

    let frames = spectra(&mono);
    let flux = onset_envelope(&frames);
    let (tempo, grid0, grid_strength) = grid(&flux, fps);
    let beat = 60.0 / tempo;
    let bar = 4.0 * beat;
    // a beat within 50 ms before the file starts is the file's first beat
    let grid0 = if grid0 > beat - 0.05 { grid0 - beat } else { grid0 };

    // the downbeat, from per-beat measurements; bar 1 is the first downbeat
    // at or after the start (or within 50 ms before it)
    let phase = downbeat(&measure(&mono, &flux, sr, grid0, beat));
    let mut first_beat = grid0 + phase as f64 * beat;
    while first_beat - bar >= -0.05 {
        first_beat -= bar;
    }

    let bars: Vec<BeatStats> = measure(&mono, &flux, sr, first_beat, bar);
    let levels: Vec<BarLevel> = bars.iter().map(|b| BarLevel { rms_db: b.db(), low: b.low_share() }).collect();
    let markers = markers(&bars, &levels);
    let key = key(&mono, sr);

    Analysis { version: VERSION, seconds, tempo, first_beat, grid_strength, key, markers, bars: levels, edited: false }
}

/// Measure spans of `len` seconds from `origin` (beats or bars), sample by
/// sample: no window reaches across a line, so a quiet bar before a loud one
/// reads quiet. The onset envelope counts where its onsets are.
fn measure(mono: &[f32], flux: &[f64], sr: f64, origin: f64, len: f64) -> Vec<BeatStats> {
    use crate::daw::dsp::Biquad;
    let seconds = mono.len() as f64 / sr;
    let n = ((seconds - origin) / len).floor().max(0.0) as usize;
    let mut out = vec![BeatStats::default(); n];
    let mut lp = (Biquad::lowpass(150.0, 0.707, sr), Biquad::lowpass(150.0, 0.707, sr));
    let mut hp = (Biquad::highpass(4000.0, 0.707, sr), Biquad::highpass(4000.0, 0.707, sr));
    for (i, &x) in mono.iter().enumerate() {
        let x = x as f64;
        let l = lp.1.tick(lp.0.tick(x));
        let h = hp.1.tick(hp.0.tick(x));
        let k = ((i as f64 / sr - origin) / len).floor();
        if k < 0.0 || k as usize >= n {
            continue;
        }
        let b = &mut out[k as usize];
        b.energy += x * x;
        b.low += l * l;
        b.high += h * h;
        b.frames += 1;
    }
    for (t, v) in flux.iter().enumerate() {
        let k = (((t * HOP) as f64 / sr + ONSET_LAG - origin) / len).floor();
        if k >= 0.0 && (k as usize) < n {
            out[k as usize].flux += v;
        }
    }
    out
}

// ── spectra and the onset envelope ─────────────────────────────────────

#[derive(Debug, Clone, Default)]
struct Frame {
    /// log-compressed magnitudes, bins 1..N/2
    log: Vec<f32>,
}

fn hann(n: usize) -> Vec<f32> {
    (0..n).map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / n as f32).cos()).collect()
}

fn spectra(mono: &[f32]) -> Vec<Frame> {
    let mut planner = rustfft::FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(N);
    let w = hann(N);
    let count = if mono.len() >= N { (mono.len() - N) / HOP + 1 } else { 0 };
    let mut buf = vec![Complex::new(0f32, 0f32); N];
    let mut out = Vec::with_capacity(count);
    for t in 0..count {
        let s = &mono[t * HOP..t * HOP + N];
        for (j, c) in buf.iter_mut().enumerate() {
            *c = Complex::new(s[j] * w[j], 0.0);
        }
        fft.process(&mut buf);
        let mut f = Frame { log: Vec::with_capacity(N / 2), ..Default::default() };
        for c in buf.iter().take(N / 2).skip(1) {
            f.log.push((1.0 + 100.0 * c.norm()).ln());
        }
        out.push(f);
    }
    out
}

/// Spectral flux with the local mean taken off and only rises kept: where
/// something starts.
fn onset_envelope(frames: &[Frame]) -> Vec<f64> {
    let mut flux = vec![0f64; frames.len()];
    for t in 1..frames.len() {
        flux[t] = frames[t].log.iter().zip(&frames[t - 1].log).map(|(a, b)| (a - b).max(0.0) as f64).sum();
    }
    // less the centred mean over about a second
    let half = 21usize;
    let mut sum = vec![0f64; flux.len() + 1];
    for (t, v) in flux.iter().enumerate() {
        sum[t + 1] = sum[t] + v;
    }
    (0..flux.len())
        .map(|t| {
            let (a, b) = (t.saturating_sub(half), (t + half + 1).min(flux.len()));
            (flux[t] - (sum[b] - sum[a]) / (b - a) as f64).max(0.0)
        })
        .collect()
}

// ── the grid ───────────────────────────────────────────────────────────

/// Autocorrelation at a fractional lag.
fn acf_at(acf: &[f64], lag: f64) -> f64 {
    let i = lag.floor() as usize;
    if i + 1 >= acf.len() {
        return 0.0;
    }
    let f = lag - i as f64;
    acf[i] * (1.0 - f) + acf[i + 1] * f
}

/// The envelope's Fourier component at `f` Hz (frame times in seconds).
fn component(env: &[f64], fps: f64, f: f64) -> Complex<f64> {
    let step = Complex::from_polar(1.0, -2.0 * std::f64::consts::PI * f / fps);
    let mut z = Complex::new(1.0, 0.0);
    let mut acc = Complex::new(0.0, 0.0);
    for &v in env {
        acc += z * v;
        z *= step;
        // renormalise now and then against drift
        if z.norm_sqr() > 1.0001 || z.norm_sqr() < 0.9999 {
            z /= z.norm();
        }
    }
    acc
}

/// Tempo (BPM), the time of the first beat at or after 0 (seconds), and the
/// grid's strength.
fn grid(env: &[f64], fps: f64) -> (f64, f64, f64) {
    let total: f64 = env.iter().sum();
    if env.len() < 64 || total <= 0.0 {
        return (120.0, 0.0, 0.0);
    }
    // the beat period, coarsely: autocorrelation combed over four multiples
    let max_lag = (fps * 60.0 / 50.0) as usize * 4 + 2;
    let acf: Vec<f64> = (0..max_lag.min(env.len()))
        .map(|l| env[..env.len() - l].iter().zip(&env[l..]).map(|(a, b)| a * b).sum())
        .collect();
    let mut best = (0.0, 120.0);
    let mut bpm = 60.0;
    while bpm < 200.0 {
        let lag = fps * 60.0 / bpm;
        let s: f64 = (1..=4).map(|h| acf_at(&acf, lag * h as f64)).sum();
        if s > best.0 {
            best = (s, bpm);
        }
        bpm += 0.05;
    }
    let mut coarse = best.1;
    while coarse < TEMPO_RANGE.0 {
        coarse *= 2.0;
    }
    while coarse >= TEMPO_RANGE.1 {
        coarse /= 2.0;
    }

    // period and phase together: the strongest Fourier component near it
    // the beat and its eighths and sixteenths: their peaks are two and four
    // times narrower, which is what pins the tempo down
    let strength = |bpm: f64| [1.0, 2.0, 4.0].iter().map(|h| component(env, fps, h * bpm / 60.0).norm()).sum::<f64>();
    let mut fine = (0.0, coarse);
    let span = coarse * 0.01;
    let step = 0.01;
    let mut b = coarse - span;
    while b <= coarse + span {
        let s = strength(b);
        if s > fine.0 {
            fine = (s, b);
        }
        b += step;
    }
    // then golden-section on the peak, to a thousandth of a BPM
    let (mut lo, mut hi) = (fine.1 - step, fine.1 + step);
    let g = 0.618_033_988_75;
    let mut x1 = hi - g * (hi - lo);
    let mut x2 = lo + g * (hi - lo);
    let (mut f1, mut f2) = (strength(x1), strength(x2));
    while hi - lo > 1e-4 {
        if f1 > f2 {
            hi = x2;
            x2 = x1;
            f2 = f1;
            x1 = hi - g * (hi - lo);
            f1 = strength(x1);
        } else {
            lo = x1;
            x1 = x2;
            f1 = f2;
            x2 = lo + g * (hi - lo);
            f2 = strength(x2);
        }
    }
    let tempo = 0.5 * (lo + hi);
    let f = tempo / 60.0;
    let z = component(env, fps, f);
    // the envelope's beat component peaks where its phase says, in frame
    // starts; the log flux of a sharp attack peaks when the attack is
    // ONSET_LAG into the frame
    let offset = ONSET_LAG;
    let period = 1.0 / f;
    let peak = (-z.arg()).rem_euclid(2.0 * std::f64::consts::PI) / (2.0 * std::f64::consts::PI) * period;
    let first = (peak + offset).rem_euclid(period);
    let strength = (2.0 * z.norm() / total).min(1.0);
    (tempo, first, strength)
}

// ── beats, bars and the downbeat ───────────────────────────────────────

#[derive(Debug, Clone, Copy, Default)]
struct BeatStats {
    energy: f64,
    low: f64,
    high: f64,
    flux: f64,
    /// samples
    frames: u64,
}

impl BeatStats {
    fn add(&mut self, o: &BeatStats) {
        self.energy += o.energy;
        self.low += o.low;
        self.high += o.high;
        self.flux += o.flux;
        self.frames += o.frames;
    }

    /// Mean power in dBFS (a full-scale sine reads -3).
    fn db(&self) -> f32 {
        let p = self.energy / self.frames.max(1) as f64;
        (10.0 * p.max(1e-15).log10()) as f32
    }

    fn low_share(&self) -> f32 {
        (self.low / self.energy.max(1e-30)) as f32
    }

    fn high_share(&self) -> f32 {
        (self.high / self.energy.max(1e-30)) as f32
    }

    fn features(&self) -> [f64; 4] {
        let n = self.frames.max(1) as f64;
        [self.db() as f64 / 6.0, self.low_share() as f64 * 4.0, self.high_share() as f64 * 4.0, (self.flux / n).max(1e-12).ln()]
    }
}

/// Mean of z-normalised feature rows over `a..b`.
fn mean_rows(rows: &[[f64; 4]], a: usize, b: usize) -> [f64; 4] {
    let mut m = [0.0; 4];
    for r in &rows[a..b] {
        for k in 0..4 {
            m[k] += r[k];
        }
    }
    let n = (b - a).max(1) as f64;
    m.map(|v| v / n)
}

fn zscore(rows: &mut [[f64; 4]]) {
    for k in 0..4 {
        let n = rows.len().max(1) as f64;
        let mean = rows.iter().map(|r| r[k]).sum::<f64>() / n;
        let sd = (rows.iter().map(|r| (r[k] - mean).powi(2)).sum::<f64>() / n).sqrt().max(1e-9);
        for r in rows.iter_mut() {
            r[k] = (r[k] - mean) / sd;
        }
    }
}

/// How different the `w` rows after each line are from the `w` before it.
fn novelty(rows: &[[f64; 4]], w: usize) -> Vec<f64> {
    (0..rows.len())
        .map(|b| {
            if b < 1 || b + 1 > rows.len() {
                return 0.0;
            }
            let (a0, a1) = (b.saturating_sub(w), b);
            let (b0, b1) = (b, (b + w).min(rows.len()));
            let (x, y) = (mean_rows(rows, a0, a1), mean_rows(rows, b0, b1));
            x.iter().zip(&y).map(|(p, q)| (p - q).powi(2)).sum::<f64>().sqrt()
        })
        .collect()
}

/// Which of the four beat phases the bars start on. Cut on the downbeats,
/// a track's bars change in whole steps at its section lines; cut anywhere
/// else, each change is split across two bars. Squared bar-to-bar change is
/// largest for whole steps, so it picks the phase.
fn downbeat(beats: &[BeatStats]) -> usize {
    if beats.len() < 64 {
        return 0;
    }
    // whole bars inside the sounding span only: a bar running into the
    // silence after the music (or out of it before) is not a section line
    let mut e: Vec<f64> = beats.iter().map(|b| b.energy).collect();
    e.sort_by(f64::total_cmp);
    let floor = e[e.len() / 2] * 1e-6;
    let s0 = beats.iter().position(|b| b.energy > floor).unwrap_or(0);
    let s1 = beats.iter().rposition(|b| b.energy > floor).map_or(beats.len(), |i| i + 1);
    let mut best = (f64::MIN, 0);
    let mut per_phase: Vec<Vec<[f64; 4]>> = Vec::new();
    for p in 0..4 {
        let start = s0 + (p + 4 - s0 % 4) % 4;
        let rows: Vec<[f64; 4]> = beats[start.min(s1)..s1]
            .chunks_exact(4)
            .map(|c| {
                // linear measures: a bar that straddles a line is then a
                // true mixture of the two sides
                let mut b = BeatStats::default();
                for x in c {
                    b.add(x);
                }
                let n = b.frames.max(1) as f64;
                [b.energy / n, b.low / n, b.high / n, b.flux / n]
            })
            .collect();
        per_phase.push(rows);
    }
    // one scale for all phases, so their scores compare
    let all: Vec<[f64; 4]> = per_phase.concat();
    let n = all.len().max(1) as f64;
    let mut sd = [0f64; 4];
    for k in 0..4 {
        let mean = all.iter().map(|r| r[k]).sum::<f64>() / n;
        sd[k] = (all.iter().map(|r| (r[k] - mean).powi(2)).sum::<f64>() / n).sqrt().max(1e-9);
    }
    for (p, rows) in per_phase.iter().enumerate() {
        // and not the first or last bar, which hold the music's edges
        let rows = &rows[1.min(rows.len())..rows.len().saturating_sub(1).max(1.min(rows.len()))];
        // the section lines are the few largest changes (about one per
        // phrase); the many small ones inside sections are noise
        let mut changes: Vec<f64> = rows.windows(2).map(|w| (0..4).map(|k| ((w[1][k] - w[0][k]) / sd[k]).powi(2)).sum::<f64>()).collect();
        changes.sort_by(|a, b| b.total_cmp(a));
        let m = (rows.len() / 16).max(3);
        let score: f64 = changes.iter().take(m).sum();
        if score > best.0 {
            best = (score, p);
        }
    }
    best.1
}

// ── markers ────────────────────────────────────────────────────────────

fn markers(bars: &[BeatStats], levels: &[BarLevel]) -> Vec<Marker> {
    let n = bars.len();
    if n == 0 {
        return Vec::new();
    }
    let mut rows: Vec<[f64; 4]> = bars.iter().map(BeatStats::features).collect();
    zscore(&mut rows);
    let (n4, n8) = (novelty(&rows, 4), novelty(&rows, 8));
    // within four bars of either end of what sounds the windows are cut
    // short, or take in silence (a fade into digital silence would outweigh
    // every section line); a line there is the track's edge anyway
    let peak_db = levels.iter().map(|l| l.rms_db).fold(f32::MIN, f32::max);
    let sounds = |l: &BarLevel| l.rms_db > peak_db - 45.0;
    let first = levels.iter().position(sounds).unwrap_or(0);
    let last = levels.iter().rposition(sounds).map_or(n, |i| i + 1).min(n);
    let nov: Vec<f64> = n4.iter().zip(&n8).enumerate().map(|(b, (a, c))| if b < first + 4 || b + 4 > last { 0.0 } else { 0.5 * (a + c) }).collect();

    let top = nov.iter().cloned().fold(0.0, f64::max);
    let mut peaks: Vec<(f64, usize)> = (1..n)
        .filter(|&b| {
            let lo = b.saturating_sub(2);
            let hi = (b + 3).min(n);
            nov[lo..hi].iter().all(|v| *v <= nov[b])
        })
        .map(|b| (nov[b], b))
        .filter(|(v, _)| *v > 0.0 && *v >= 0.3 * top)
        .collect();
    peaks.sort_by(|a, b| b.0.total_cmp(&a.0));
    // the phrase grid: the bar offset (mod 4) the peaks fall on (summing
    // novelty itself cannot say: it spreads evenly on both sides of a line)
    // (peaks whose windows are whole only; bar 1's grid unless another
    // offset carries clearly more)
    let mut score = [0f64; 4];
    for (v, b) in &peaks {
        if *b >= 8 && b + 8 <= n {
            score[b % 4] += v;
        }
    }
    let best = (0..4).max_by(|a, b| score[*a].total_cmp(&score[*b])).unwrap_or(0);
    let phase = if score[best] > 1.5 * score[0] { best } else { 0 };
    let mut bounds: Vec<usize> = vec![0, n];
    for (_, b) in peaks {
        // onto the phrase grid when it is near
        let r = (b + 4 - phase) % 4;
        let snapped = if r == 0 {
            b
        } else if r <= 2 {
            b.saturating_sub(r)
        } else {
            b + (4 - r)
        };
        let b = if snapped > 0 && snapped < n { snapped } else { b };
        if bounds.iter().all(|&x| x.abs_diff(b) >= MIN_SECTION) {
            bounds.push(b);
        }
    }
    bounds.sort_unstable();
    bounds.dedup();

    // label each section by its level and its bass
    let sounding: Vec<f32> = levels.iter().map(|l| l.rms_db).filter(|d| *d > levels.iter().map(|l| l.rms_db).fold(f32::MIN, f32::max) - 40.0).collect();
    let pct = |v: &[f32], q: f64| {
        let mut s = v.to_vec();
        s.sort_by(f32::total_cmp);
        s.get(((s.len() as f64 - 1.0) * q).round() as usize).copied().unwrap_or(0.0)
    };
    let loud_cut = pct(&sounding, 0.75) - 3.0;
    let lows: Vec<f32> = levels.iter().map(|l| l.low).collect();
    let bass_cut = pct(&lows, 0.5) * 0.7;
    let quiet_cut = loud_cut - 9.0;

    let mut raw: Vec<(usize, usize, &'static str)> = Vec::new();
    for w in bounds.windows(2) {
        let (a, b) = (w[0], w[1]);
        let mut st = BeatStats::default();
        for x in &bars[a..b] {
            st.add(x);
        }
        let (lv, low) = (st.db(), st.low_share());
        let kind = if lv >= loud_cut && low >= bass_cut {
            "drop"
        } else if lv < quiet_cut || low < bass_cut * 0.5 {
            "break"
        } else {
            "groove"
        };
        raw.push((a, b, kind));
    }
    let first_drop = raw.iter().position(|r| r.2 == "drop");
    let last_drop = raw.iter().rposition(|r| r.2 == "drop");
    for idx in 0..raw.len() {
        let next_is_drop = raw.get(idx + 1).is_some_and(|r| r.2 == "drop");
        let r = &mut raw[idx];
        if first_drop.is_some_and(|f| idx < f) && r.2 != "drop" {
            r.2 = if next_is_drop && idx > 0 { "build" } else { "intro" };
        } else if last_drop.is_some_and(|l| idx > l) && r.2 != "drop" {
            r.2 = "outro";
        } else if r.2 == "groove" {
            r.2 = if next_is_drop { "build" } else { "break" };
        } else if first_drop.is_none() && idx == 0 {
            r.2 = "intro";
        }
    }
    name(&raw)
}

/// Name sections as DJs do: consecutive sections of one kind are a group,
/// numbered (except intro and outro), its parts lettered.
fn name(raw: &[(usize, usize, &'static str)]) -> Vec<Marker> {
    let mut out = Vec::new();
    let mut count: std::collections::HashMap<&str, usize> = Default::default();
    let mut idx = 0;
    while idx < raw.len() {
        let kind = raw[idx].2;
        let mut end = idx;
        while end + 1 < raw.len() && raw[end + 1].2 == kind {
            end += 1;
        }
        let c = count.entry(kind).or_insert(0);
        *c += 1;
        let group = if matches!(kind, "intro" | "outro") {
            if *c == 1 {
                kind.to_string()
            } else {
                format!("{kind}{c}")
            }
        } else {
            format!("{kind}{c}")
        };
        for (part, r) in raw[idx..=end].iter().enumerate() {
            let id = if end > idx { format!("{group}{}", (b'a' + part.min(25) as u8) as char) } else { group.clone() };
            out.push(Marker { id, kind: kind.into(), group: group.clone(), start_bar: r.0 as u32 + 1, end_bar: r.1 as u32 + 1 });
        }
        idx = end + 1;
    }
    out
}

// ── key ────────────────────────────────────────────────────────────────

const PITCH: [&str; 12] = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];
pub(crate) const MAJOR: [f64; 12] = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
pub(crate) const MINOR: [f64; 12] = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];

/// The Camelot code of a key: `pc` its tonic (C = 0).
pub fn camelot(pc: usize, minor: bool) -> String {
    if minor {
        format!("{}A", (7 + 7 * (pc + 12 - 9)) % 12 + 1)
    } else {
        format!("{}B", (7 + 7 * pc) % 12 + 1)
    }
}

pub(crate) fn pearson(a: &[f64; 12], b: &[f64; 12]) -> f64 {
    let ma = a.iter().sum::<f64>() / 12.0;
    let mb = b.iter().sum::<f64>() / 12.0;
    let (mut num, mut da, mut db) = (0.0, 0.0, 0.0);
    for i in 0..12 {
        num += (a[i] - ma) * (b[i] - mb);
        da += (a[i] - ma).powi(2);
        db += (b[i] - mb).powi(2);
    }
    num / (da * db).sqrt().max(1e-12)
}

/// The key a chroma vector best correlates with: (tonic, minor, r), and the
/// runner-up's r.
pub fn key_of(chroma: &[f64; 12]) -> ((usize, bool, f64), f64) {
    let mut all: Vec<(usize, bool, f64)> = Vec::new();
    for pc in 0..12 {
        for (minor, profile) in [(false, &MAJOR), (true, &MINOR)] {
            let mut rot = [0.0; 12];
            for i in 0..12 {
                rot[(i + pc) % 12] = profile[i];
            }
            all.push((pc, minor, pearson(chroma, &rot)));
        }
    }
    all.sort_by(|a, b| b.2.total_cmp(&a.2));
    (all[0], all[1].2)
}

fn key(mono: &[f32], sr: f64) -> Key {
    const K: usize = 8192;
    let mut planner = rustfft::FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(K);
    let w = hann(K);
    let hz = sr / K as f64;
    let class: Vec<Option<usize>> = (0..K / 2)
        .map(|j| {
            let f = j as f64 * hz;
            (55.0..2000.0).contains(&f).then(|| ((12.0 * (f / 440.0).log2()).round() as i64 + 9).rem_euclid(12) as usize)
        })
        .collect();
    let mut chroma = [0f64; 12];
    let mut buf = vec![Complex::new(0f32, 0f32); K];
    let mut t = 0;
    while t + K <= mono.len() {
        for (j, c) in buf.iter_mut().enumerate() {
            *c = Complex::new(mono[t + j] * w[j], 0.0);
        }
        fft.process(&mut buf);
        let mut frame = [0f64; 12];
        for (j, c) in buf.iter().enumerate().take(K / 2) {
            if let Some(pc) = class[j] {
                frame[pc] += c.norm() as f64;
            }
        }
        let s: f64 = frame.iter().sum();
        if s > 1e-3 {
            for i in 0..12 {
                chroma[i] += frame[i] / s;
            }
        }
        t += K / 2;
    }
    let ((pc, minor, r), second) = key_of(&chroma);
    Key {
        name: format!("{} {}", PITCH[pc], if minor { "minor" } else { "major" }),
        camelot: camelot(pc, minor),
        confidence: ((r - second) * 1000.0).round() / 1000.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: u32 = 44_100;

    /// A drum-and-bass-shaped test track: `bars` of kicks on 1 and the "and"
    /// of 2, snares on 2 and 4, hats on eighths, a bass note under the loud
    /// sections; the sections given as (bars, loud, bass).
    fn track(bpm: f64, lead_in: f64, sections: &[(usize, f32, bool)]) -> Vec<f32> {
        let sr = SR as f64;
        let beat = 60.0 / bpm;
        let bars: usize = sections.iter().map(|s| s.0).sum();
        let len = ((lead_in + bars as f64 * 4.0 * beat + 1.0) * sr) as usize;
        let mut out = vec![0f32; len * 2];
        let mut rng = 12345u32;
        let mut noise = move || {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            (rng as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        let hit = |out: &mut Vec<f32>, at: f64, kind: u8, gain: f32, noise: &mut dyn FnMut() -> f32| {
            let s0 = (at * sr) as usize;
            let dur = (0.25 * sr) as usize;
            for i in 0..dur {
                let t = i as f64 / sr;
                let v = match kind {
                    0 => (2.0 * std::f64::consts::PI * (50.0 + 100.0 * (-t * 30.0).exp()) * t).sin() as f32 * (-t * 12.0).exp() as f32,
                    1 => noise() * (-t * 25.0).exp() as f32 * 0.7,
                    _ => noise() * (-t * 80.0).exp() as f32 * 0.25,
                } * gain;
                if let Some(o) = out.get_mut((s0 + i) * 2..(s0 + i) * 2 + 2) {
                    o[0] += v;
                    o[1] += v;
                }
            }
        };
        let mut bar = 0usize;
        for &(n, gain, bass) in sections {
            for b in bar..bar + n {
                let t0 = lead_in + b as f64 * 4.0 * beat;
                for e in 0..8 {
                    hit(&mut out, t0 + e as f64 * beat / 2.0, 2, gain, &mut noise);
                }
                if gain > 0.3 {
                    hit(&mut out, t0, 0, gain, &mut noise);
                    hit(&mut out, t0 + 2.5 * beat, 0, gain, &mut noise);
                    hit(&mut out, t0 + beat, 1, gain, &mut noise);
                    hit(&mut out, t0 + 3.0 * beat, 1, gain, &mut noise);
                }
                if bass {
                    let s0 = (t0 * sr) as usize;
                    for i in 0..(4.0 * beat * sr) as usize {
                        let v = 0.3 * gain * (2.0 * std::f64::consts::PI * 55.0 * i as f64 / sr).sin() as f32;
                        if let Some(o) = out.get_mut((s0 + i) * 2..(s0 + i) * 2 + 2) {
                            o[0] += v;
                            o[1] += v;
                        }
                    }
                }
            }
            bar += n;
        }
        out
    }

    #[test]
    fn the_grid_is_read_to_a_hundredth_of_a_bpm_and_a_few_milliseconds() {
        for (bpm, lead) in [(174.0, 0.31), (140.0, 0.05), (124.0, 1.2)] {
            let a = analyse(&track(bpm, lead, &[(16, 0.2, false), (32, 1.0, true), (16, 0.5, false), (16, 1.0, true)]), SR);
            assert!((a.tempo - bpm).abs() < 0.01, "{bpm}: read {}", a.tempo);
            // the downbeat of bar 1 is the first bar line at or after 0
            let bar = 240.0 / bpm;
            let want = lead.rem_euclid(bar);
            let got = a.first_beat;
            eprintln!("{bpm}: tempo {:.4}, first downbeat {got:.4}, want {want:.4}, error {:+.1} ms", a.tempo, (got - want) * 1000.0);
            assert!((got - want).abs() < 0.005, "{bpm}: first downbeat {got:.4}, want {want:.4}");
        }
    }

    #[test]
    fn half_time_readings_are_doubled_into_range() {
        let a = analyse(&track(87.0, 0.0, &[(24, 1.0, true)]), SR);
        assert!((a.tempo - 174.0).abs() < 0.02, "{}", a.tempo);
    }

    #[test]
    fn sections_are_found_at_their_bars_and_named() {
        let a = analyse(&track(174.0, 0.0, &[(16, 0.2, false), (16, 1.0, true), (16, 1.0, true), (16, 0.2, false), (16, 1.0, true), (16, 0.2, false)]), SR);
        let starts: Vec<u32> = a.markers.iter().map(|m| m.start_bar).collect();
        for want in [1, 17, 49, 65, 81] {
            assert!(starts.contains(&want), "a marker at bar {want}: {:?} (tempo {}, first beat {})", a.markers, a.tempo, a.first_beat);
        }
        let kinds: Vec<&str> = a.markers.iter().map(|m| m.kind.as_str()).collect();
        assert_eq!(kinds.first(), Some(&"intro"), "{:?}", a.markers);
        assert!(kinds.contains(&"drop"), "{:?}", a.markers);
        assert_eq!(kinds.last(), Some(&"outro"), "{:?}", a.markers);
        assert!(a.span("drop1").is_some());
    }

    #[test]
    fn camelot_codes_follow_the_wheel() {
        assert_eq!(camelot(9, true), "8A"); // A minor
        assert_eq!(camelot(4, true), "9A"); // E minor
        assert_eq!(camelot(5, true), "4A"); // F minor
        assert_eq!(camelot(8, true), "1A"); // Ab minor
        assert_eq!(camelot(0, false), "8B"); // C major
        assert_eq!(camelot(7, false), "9B"); // G major
        assert_eq!(camelot(11, false), "1B"); // B major
    }

    #[test]
    fn a_triad_reads_as_its_key() {
        // A minor: A, C, E strong; the rest weak
        let mut c = [0.1; 12];
        c[9] = 1.0;
        c[0] = 0.7;
        c[4] = 0.8;
        let ((pc, minor, _), _) = key_of(&c);
        assert_eq!((pc, minor), (9, true));
    }
}
