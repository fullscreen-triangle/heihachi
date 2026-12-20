//! Tuning a sample to a project: its tempo by stretching, its key by
//! shifting, so what you audition already fits the track.
//!
//! Three ways, chosen by what the sample is:
//!
//! - **beats** (drum loops): cut at the hits, each hit placed at its new time
//!   and played as it was, so transients stay whole. A shift re-pitches each
//!   hit, as a sampler does.
//! - **tones** (tonal loops): a phase vocoder with identity phase locking
//!   (Laroche–Dolson); the inter-channel phase is kept, so stereo stays
//!   stereo. A shift is a stretch by the pitch ratio, then a resample.
//! - **repitch** (one-shots): a resample, as a sampler plays a note: the
//!   sound gets shorter as it goes up.
//!
//! Every way is deterministic: the same input gives the same frames.

use std::f64::consts::PI;

use rustfft::num_complex::Complex;
use serde::{Deserialize, Serialize};

use super::edit::resample;
use super::library::{bars_of, Item, KeyName, NOTE_NAMES};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Beats,
    Tones,
    Repitch,
}

impl Mode {
    pub fn word(self) -> &'static str {
        match self {
            Mode::Beats => "beats",
            Mode::Tones => "tones",
            Mode::Repitch => "repitch",
        }
    }

    pub fn from_word(w: &str) -> Option<Mode> {
        match w {
            "beats" => Some(Mode::Beats),
            "tones" => Some(Mode::Tones),
            "repitch" => Some(Mode::Repitch),
            _ => None,
        }
    }
}

/// What a sample is tuned to.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Target {
    pub tempo: f64,
    pub key: Option<KeyName>,
}

/// How a sample is tuned to a target.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    pub mode: Mode,
    pub semitones: i32,
    /// The length after, over the length before (time only; a repitch's own
    /// change of length is not in it).
    pub stretch: f64,
    /// The tempo the sample is taken to be at, and where that came from
    /// (`name`, `length`).
    pub tempo: Option<f64>,
    pub tempo_from: Option<String>,
    /// The key the sample is taken to be in, and where that came from
    /// (`name`, `audio`, `name+audio` when the audio gave the mode).
    pub key: Option<KeyName>,
    pub key_from: Option<String>,
    /// Bars of the target tempo the loop fills after tuning.
    pub bars: Option<f64>,
    /// Played at half (0.5) or double (2) the target's time.
    pub feel: f64,
    /// One line for the user: "175 → 174 BPM, F → F minor: none".
    pub why: String,
}

impl Plan {
    pub fn is_identity(&self) -> bool {
        self.semitones == 0 && (self.stretch - 1.0).abs() < 1e-9
    }
}

/// Semitones (−6..=5) that move a sample in `s` onto a target in `t`. With
/// both modes known and different, the sample goes to the target's relative
/// key (a major sample in F minor goes to A♭).
pub fn shift_between(s: KeyName, t: KeyName) -> i32 {
    let t_root = match (s.minor, t.minor) {
        (Some(false), Some(true)) => (t.root + 3) % 12,
        (Some(true), Some(false)) => (t.root + 9) % 12,
        _ => t.root,
    };
    let d = (t_root as i32 - s.root as i32).rem_euclid(12);
    if d >= 6 {
        d - 12
    } else {
        d
    }
}

/// A key word as the studio writes it: `F minor`, `A# major`, `F`, `Fm`,
/// `Bb minor`; `none` is no key.
pub fn parse_key(text: &str) -> Result<Option<KeyName>, String> {
    let t = text.trim();
    if t.is_empty() || t.eq_ignore_ascii_case("none") || t.eq_ignore_ascii_case("off") {
        return Ok(None);
    }
    let mut ws = t.split_whitespace();
    let root = ws.next().unwrap_or_default();
    let mut k = super::library::key_word(root).ok_or(format!("{root:?} is not a key: write e.g. `F minor`, `A# major`, `Ebm`"))?;
    match ws.next().map(|w| w.to_ascii_lowercase()).as_deref() {
        None => {}
        Some("minor" | "min" | "m") => k.minor = Some(true),
        Some("major" | "maj") => k.minor = Some(false),
        Some(w) => return Err(format!("{w:?} is not a mode: minor or major")),
    }
    if ws.next().is_some() {
        return Err("a key is a root and a mode, e.g. `F minor`".into());
    }
    Ok(Some(k))
}

fn tonal(it: &Item) -> bool {
    !matches!(it.family.as_str(), "drums" | "fx")
}

/// The tempo of a loop the name does not give: the whole number of bars
/// (1, 2, 4, 8, 16) whose tempo lies nearest the target's, folded by half
/// and double time, in 70–200 BPM.
pub fn tempo_from_length(seconds: f64, target: f64) -> Option<(f64, f64)> {
    let mut best: Option<(f64, f64, f64)> = None;
    for bars in [1.0, 2.0, 4.0, 8.0, 16.0] {
        let t = bars * 240.0 / seconds;
        if !(70.0..=200.0).contains(&t) {
            continue;
        }
        // folded distance first; on a tie, the tempo nearest the target unfolded
        let folded = [0.5, 1.0, 2.0].iter().map(|f| (t / (target * f)).ln().abs()).fold(f64::MAX, f64::min);
        let d = folded + 1e-6 * (t / target).ln().abs();
        if best.is_none_or(|(_, _, bd)| d < bd) {
            best = Some((t, bars, d));
        }
    }
    best.map(|(t, b, _)| (t, b))
}

/// How to tune `it` to `target`. `heard` is the key the audio says (when
/// the name gives none, or gives no mode).
pub fn plan(it: &Item, heard: Option<KeyName>, target: &Target) -> Plan {
    // the key: the name's, with the audio's mode when the name has none
    let (key, key_from) = match (it.key, heard) {
        (Some(k), Some(h)) if k.minor.is_none() && h.root == k.root => (Some(KeyName { minor: h.minor, ..k }), Some("name+audio")),
        (Some(k), _) => (Some(k), Some("name")),
        (None, Some(h)) if tonal(it) => (Some(h), Some("audio")),
        _ => (None, None),
    };
    let semitones = match (key, target.key) {
        (Some(s), Some(t)) => shift_between(s, t),
        _ => 0,
    };
    let key_part = match (key, target.key) {
        (Some(s), Some(t)) => format!("{} → {}: {}", s.word(), t.word(), if semitones == 0 { "no shift".into() } else { format!("{semitones:+} st") }),
        (None, Some(_)) => "no key: not shifted".into(),
        (_, None) => "the project has no key: not shifted".into(),
    };
    let key_from = key_from.map(str::to_string);
    if it.kind != "loop" {
        let mode = Mode::Repitch;
        return Plan {
            mode,
            semitones,
            stretch: 1.0,
            tempo: None,
            tempo_from: None,
            key,
            key_from,
            bars: None,
            feel: 1.0,
            why: format!("one-shot, {key_part}"),
        };
    }
    let (tempo, tempo_from, src_bars) = match (it.tempo, it.bars) {
        (Some(t), b) => (Some(t), Some("name"), b.or_else(|| bars_of(it.seconds, t))),
        (None, _) => match tempo_from_length(it.seconds, target.tempo) {
            Some((t, b)) => (Some(t), Some("length"), Some(b)),
            None => (None, None, None),
        },
    };
    let mode = if tonal(it) { Mode::Tones } else { Mode::Beats };
    let Some(src) = tempo else {
        return Plan {
            mode,
            semitones,
            stretch: 1.0,
            tempo: None,
            tempo_from: None,
            key,
            key_from,
            bars: None,
            feel: 1.0,
            why: format!("tempo unknown: not stretched; {key_part}"),
        };
    };
    let feel = [0.5, 1.0, 2.0]
        .into_iter()
        .min_by(|a, b| (src / (target.tempo * a)).ln().abs().total_cmp(&(src / (target.tempo * b)).ln().abs()))
        .unwrap();
    let eff = target.tempo * feel;
    let stretch = src / eff;
    let bars = src_bars.map(|b| b / feel);
    let feel_word = match feel {
        f if f < 1.0 => " (half time)",
        f if f > 1.0 => " (double time)",
        _ => "",
    };
    Plan {
        mode,
        semitones,
        stretch,
        tempo: Some(src),
        tempo_from: tempo_from.map(str::to_string),
        key,
        key_from,
        bars,
        feel,
        why: format!("{} → {} BPM{feel_word}, {key_part}", fmt_tempo(src), fmt_tempo(target.tempo)),
    }
}

fn fmt_tempo(t: f64) -> String {
    if (t - t.round()).abs() < 0.005 {
        format!("{}", t.round())
    } else {
        format!("{t:.2}")
    }
}

/// Frames the tuned sample has: a loop with bars fills them exactly at the
/// target tempo; otherwise the stretch of its length, and a repitch's
/// change of length.
pub fn out_frames(p: &Plan, in_frames: usize, rate: u32, target_tempo: f64) -> usize {
    if let (Some(b), Mode::Beats | Mode::Tones) = (p.bars, p.mode) {
        return (b * 240.0 / target_tempo * rate as f64).round() as usize;
    }
    let ratio = match p.mode {
        Mode::Repitch => 2f64.powf(-p.semitones as f64 / 12.0),
        _ => p.stretch,
    };
    (in_frames as f64 * ratio).round().max(1.0) as usize
}

/// Tune interleaved stereo at `rate` by `mode` to exactly `frames` frames.
pub fn apply(audio: &[f32], rate: u32, mode: Mode, semitones: f64, frames: usize) -> Vec<f32> {
    let n = audio.len() / 2;
    if n == 0 || frames == 0 {
        return vec![0.0; frames * 2];
    }
    let p = 2f64.powf(semitones / 12.0);
    let mut out = match mode {
        Mode::Repitch => repitch(audio, rate, p),
        Mode::Tones => {
            let time = frames as f64 / n as f64;
            let st = vocoder(audio, time * p);
            if (p - 1.0).abs() < 1e-12 {
                st
            } else {
                repitch(&st, rate, p)
            }
        }
        Mode::Beats => beats(audio, rate, frames, p),
    };
    out.resize(frames * 2, 0.0);
    out
}

/// Higher by `p` (a ratio of frequencies) and shorter by it.
fn repitch(audio: &[f32], rate: u32, p: f64) -> Vec<f32> {
    if (p - 1.0).abs() < 1e-12 {
        return audio.to_vec();
    }
    // read the audio as if it were at rate·p, write it at rate
    let from = (rate as f64 * p).round() as u32;
    resample(audio, from, rate)
}

// ── tones: a phase vocoder with identity phase locking ─────────────────

const N: usize = 4096;
const HS: usize = 1024;

fn hann(n: usize) -> Vec<f64> {
    (0..n).map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / n as f64).cos()).collect()
}

fn wrap(x: f64) -> f64 {
    x - 2.0 * PI * ((x + PI) / (2.0 * PI)).floor()
}

/// Stretch interleaved stereo in time by `factor` (> 1 longer), pitch kept.
pub fn vocoder(audio: &[f32], factor: f64) -> Vec<f32> {
    let n_in = audio.len() / 2;
    let n_out = (n_in as f64 * factor).round() as usize;
    if (factor - 1.0).abs() < 1e-12 {
        return audio.to_vec();
    }
    let w = hann(N);
    let mut planner = rustfft::FftPlanner::<f64>::new();
    let fwd = planner.plan_fft_forward(N);
    let inv = planner.plan_fft_inverse(N);
    let half = N / 2;
    // centred frames: the input read with N/2 of silence on either side
    let at = |c: usize, i: isize| -> f64 {
        if i < 0 || i as usize >= n_in {
            0.0
        } else {
            audio[2 * i as usize + c] as f64
        }
    };
    let frames = n_out / HS + 2;
    let ha = HS as f64 / factor;
    let len = (frames - 1) * HS + N;
    let mut acc = [vec![0.0f64; len], vec![0.0f64; len]];
    let mut wsum = vec![0.0f64; len];
    let bins = half + 1;
    let mut prev_m = vec![0.0f64; bins];
    let mut syn_m = vec![0.0f64; bins];
    let mut prev_pos: isize = 0;
    let mut spec = [vec![Complex::new(0.0, 0.0); N], vec![Complex::new(0.0, 0.0); N], vec![Complex::new(0.0, 0.0); N]];
    for m in 0..frames {
        let pos = (m as f64 * ha).round() as isize;
        let start = pos - half as isize;
        for j in 0..N {
            let l = at(0, start + j as isize);
            let r = at(1, start + j as isize);
            spec[0][j] = Complex::new(l * w[j], 0.0);
            spec[1][j] = Complex::new(r * w[j], 0.0);
            spec[2][j] = Complex::new((l + r) * w[j], 0.0);
        }
        for s in spec.iter_mut() {
            fwd.process(s);
        }
        let mag: Vec<f64> = (0..bins).map(|k| spec[2][k].norm()).collect();
        let ph_m: Vec<f64> = (0..bins).map(|k| spec[2][k].arg()).collect();
        if m == 0 {
            syn_m.copy_from_slice(&ph_m);
        } else {
            let hop = (pos - prev_pos) as f64;
            // peaks of the mid's magnitude, each ruling the bins nearer it than any other
            let mut peaks = Vec::new();
            for k in 0..bins {
                let lo = k.saturating_sub(2);
                let hi = (k + 2).min(bins - 1);
                if mag[k] > 0.0 && (lo..=hi).all(|j| j == k || mag[j] < mag[k] || (mag[j] == mag[k] && j > k)) {
                    peaks.push(k);
                }
            }
            if peaks.is_empty() {
                peaks.push(0);
            }
            let mut new_syn = vec![0.0f64; bins];
            for &p in &peaks {
                let omega = 2.0 * PI * p as f64 / N as f64;
                let dphi = wrap(ph_m[p] - prev_m[p] - omega * hop);
                let inst = omega + dphi / hop.max(1.0);
                new_syn[p] = syn_m[p] + inst * HS as f64;
            }
            let mut pi = 0;
            for k in 0..bins {
                while pi + 1 < peaks.len() && (peaks[pi + 1] as f64 - k as f64).abs() <= (k as f64 - peaks[pi] as f64).abs() {
                    pi += 1;
                }
                let p = peaks[pi];
                if k != p {
                    new_syn[k] = new_syn[p] + (ph_m[k] - ph_m[p]);
                }
            }
            syn_m = new_syn;
        }
        prev_m.copy_from_slice(&ph_m);
        prev_pos = pos;
        // each channel keeps its phase relative to the mid
        for c in 0..2 {
            let s = &mut spec[c];
            for k in 0..bins {
                let mag_c = s[k].norm();
                let rel = s[k].arg() - ph_m[k];
                let phase = syn_m[k] + rel;
                s[k] = Complex::from_polar(mag_c, phase);
                if k > 0 && k < half {
                    s[N - k] = s[k].conj();
                }
            }
            inv.process(s);
            let o = m * HS;
            for j in 0..N {
                acc[c][o + j] += s[j].re / N as f64 * w[j];
            }
        }
        let o = m * HS;
        for j in 0..N {
            wsum[o + j] += w[j] * w[j];
        }
    }
    let mut out = vec![0.0f32; n_out * 2];
    for i in 0..n_out {
        let j = i + half;
        let g = if wsum[j] > 1e-6 { 1.0 / wsum[j] } else { 0.0 };
        out[2 * i] = (acc[0][j] * g) as f32;
        out[2 * i + 1] = (acc[1][j] * g) as f32;
    }
    out
}

// ── beats: cut at the hits, place each at its new time ─────────────────

/// Where the hits start, in frames: spectral flux of the mid, peaks at
/// least 40 ms apart that stand out of their neighbourhood. The first is 0.
pub fn onsets(audio: &[f32], rate: u32) -> Vec<usize> {
    const W: usize = 1024;
    const H: usize = 256;
    let n = audio.len() / 2;
    let mut out = vec![0usize];
    if n < W {
        return out;
    }
    let win = hann(W);
    let mut planner = rustfft::FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(W);
    let mut prev = vec![0.0f64; W / 2];
    let mut flux = Vec::new();
    let mut buf = vec![Complex::new(0.0, 0.0); W];
    let mut t = 0;
    while t + W <= n {
        for j in 0..W {
            let x = (audio[2 * (t + j)] + audio[2 * (t + j) + 1]) as f64 * 0.5;
            buf[j] = Complex::new(x * win[j], 0.0);
        }
        fft.process(&mut buf);
        let mut f = 0.0;
        for k in 1..W / 2 {
            let m = (1.0 + 100.0 * buf[k].norm()).ln();
            f += (m - prev[k]).max(0.0);
            prev[k] = m;
        }
        flux.push(f);
        t += H;
    }
    let gap = ((0.04 * rate as f64) / H as f64).ceil() as usize;
    let span = ((0.1 * rate as f64) / H as f64).ceil() as usize;
    let mean = flux.iter().sum::<f64>() / flux.len().max(1) as f64;
    let mut last: Option<usize> = None;
    for i in 1..flux.len() {
        let lo = i.saturating_sub(span);
        let hi = (i + span).min(flux.len() - 1);
        let local = flux[lo..=hi].iter().sum::<f64>() / (hi - lo + 1) as f64;
        let is_peak = flux[i] >= flux[i - 1] && flux[i] > *flux.get(i + 1).unwrap_or(&0.0);
        if is_peak && flux[i] > 1.5 * local && flux[i] > 0.5 * mean && last.is_none_or(|l| i - l >= gap) {
            last = Some(i);
            // in the samples: the loudest point the frame saw, then back to
            // where the 1 ms envelope first rose past a tenth of it, less 2 ms
            let lo = (i * H).saturating_sub(H);
            let hi = (i * H + W).min(n);
            let sm = ((0.001 * rate as f64) as usize).max(1);
            let env = |j: usize| -> f64 {
                let a = j.saturating_sub(sm / 2);
                let b = (j + sm / 2 + 1).min(n);
                (a..b).map(|k| (audio[2 * k].abs() + audio[2 * k + 1].abs()) as f64).sum::<f64>() / (b - a) as f64
            };
            let mut jp = lo;
            let mut ep = 0.0;
            let mut j = lo;
            while j < hi {
                let e = env(j);
                if e > ep {
                    ep = e;
                    jp = j;
                }
                j += sm.max(4) / 4;
            }
            let mut on = jp;
            while on > lo && env(on) > 0.1 * ep {
                on = on.saturating_sub((sm / 4).max(1));
            }
            let at = on.saturating_sub((0.002 * rate as f64) as usize);
            if at > 0 && at < n && at > *out.last().unwrap() + (0.02 * rate as f64) as usize {
                out.push(at);
            }
        }
    }
    out
}

fn beats(audio: &[f32], rate: u32, frames: usize, p: f64) -> Vec<f32> {
    let n = audio.len() / 2;
    let ratio = frames as f64 / n as f64;
    let hits = onsets(audio, rate);
    let fade = ((0.003 * rate as f64) as usize).max(1);
    let mut out = vec![0.0f32; frames * 2];
    for (i, &a) in hits.iter().enumerate() {
        let b = hits.get(i + 1).copied().unwrap_or(n);
        let start = (a as f64 * ratio).round() as usize;
        let end = if i + 1 < hits.len() { (b as f64 * ratio).round() as usize } else { frames };
        let room = end.saturating_sub(start);
        if room == 0 || start >= frames {
            continue;
        }
        let slice = repitch(&audio[2 * a..2 * b], rate, p);
        let have = slice.len() / 2;
        // a cut-short slice rings 3 ms into the next one's pre-roll as it fades
        let take = have.min(room + fade);
        let fade_in = if i == 0 { 0 } else { (fade / 3).max(1) };
        for j in 0..take {
            let k = start + j;
            if k >= frames {
                break;
            }
            let g_out = if take < have { ((take - j) as f64 / fade as f64).min(1.0) } else { 1.0 };
            let g_in = if fade_in == 0 { 1.0 } else { ((j + 1) as f64 / fade_in as f64).min(1.0) };
            let g = g_out * g_in;
            out[2 * k] += (slice[2 * j] as f64 * g) as f32;
            out[2 * k + 1] += (slice[2 * j + 1] as f64 * g) as f32;
        }
    }
    out
}

// ── hearing a key ──────────────────────────────────────────────────────

/// The key the audio holds (chroma over 55 Hz–2 kHz, Krumhansl–Kessler),
/// or `None` when it is too unclear. With `root`, only the mode is asked:
/// minor or major at that root.
pub fn hear_key(audio: &[f32], rate: u32, root: Option<u8>) -> Option<KeyName> {
    const K: usize = 8192;
    let n = audio.len() / 2;
    let mut planner = rustfft::FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(K);
    let w = hann(K);
    let hz = rate as f64 / K as f64;
    let class: Vec<Option<usize>> = (0..K / 2)
        .map(|j| {
            let f = j as f64 * hz;
            (55.0..2000.0).contains(&f).then(|| ((12.0 * (f / 440.0).log2()).round() as i64 + 9).rem_euclid(12) as usize)
        })
        .collect();
    let mut chroma = [0f64; 12];
    let mut buf = vec![Complex::new(0.0, 0.0); K];
    let mut t = 0;
    loop {
        for (j, c) in buf.iter_mut().enumerate() {
            let i = t + j;
            let x = if i < n { (audio[2 * i] + audio[2 * i + 1]) as f64 * 0.5 } else { 0.0 };
            *c = Complex::new(x * w[j], 0.0);
        }
        fft.process(&mut buf);
        let mut frame = [0f64; 12];
        for (j, c) in buf.iter().enumerate().take(K / 2) {
            if let Some(pc) = class[j] {
                frame[pc] += c.norm();
            }
        }
        let s: f64 = frame.iter().sum();
        if s > 1e-6 {
            for i in 0..12 {
                chroma[i] += frame[i] / s;
            }
        }
        t += K / 2;
        if t >= n {
            break;
        }
    }
    if chroma.iter().sum::<f64>() <= 0.0 {
        return None;
    }
    use crate::machtig::analysis::{pearson, MAJOR, MINOR};
    let at = |pc: usize, profile: &[f64; 12]| {
        let mut rot = [0.0; 12];
        for i in 0..12 {
            rot[(i + pc) % 12] = profile[i];
        }
        pearson(&chroma, &rot)
    };
    // A mode is named only when its third is heard: a full mix whose third
    // lies under the drums (or a sus or power-chord part with none) gives
    // the root alone. Measured: named loops with a clear third score 0.5–3.4
    // (minor third minus major third, over the mean); Sprech Funk's master,
    // whose A♭ is only in the sub bass, 0.16.
    let mean = chroma.iter().sum::<f64>() / 12.0;
    let mode = |pc: usize, minor: bool| {
        let third = (chroma[(pc + 3) % 12] - chroma[(pc + 4) % 12]) / mean;
        (third.abs() >= 0.3 && (third > 0.0) == minor).then_some(minor)
    };
    match root {
        Some(r) => {
            let (maj, min) = (at(r as usize, &MAJOR), at(r as usize, &MINOR));
            // a weak difference leaves the mode unnamed
            let minor = ((maj - min).abs() >= 0.03).then(|| mode(r as usize % 12, min > maj)).flatten();
            minor.map(|m| KeyName { root: r, minor: Some(m) })
        }
        None => {
            let ((pc, minor, r), second) = crate::machtig::analysis::key_of(&chroma);
            (r >= 0.5 && r - second >= 0.02).then_some(KeyName { root: pc as u8, minor: mode(pc, minor) })
        }
    }
}

/// The pitch a one-shot sounds at, as a MIDI number with cents (A4 = 69),
/// or `None` when it has none (a drum hit, noise). YIN on three windows
/// after the attack; the median of those that hear a clear period.
pub fn hear_pitch(audio: &[f32], rate: u32) -> Option<f64> {
    let n = audio.len() / 2;
    let mono: Vec<f64> = (0..n).map(|i| (audio[2 * i] + audio[2 * i + 1]) as f64 * 0.5).collect();
    // the attack: where the sound first comes within 1 dB of its peak
    let peak = mono.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let peak_at = mono.iter().position(|v| v.abs() >= 0.89 * peak).filter(|_| peak > 0.0)?;
    let sr = rate as f64;
    let w = 4096usize;
    let (tmin, tmax) = ((sr / 2000.0) as usize, ((sr / 30.0) as usize).min(w / 2));
    let mut found = Vec::new();
    for after in [0.02, 0.08, 0.16] {
        let a = peak_at + (after * sr) as usize;
        if a + w + tmax > n {
            break;
        }
        let x = &mono[a..a + w + tmax];
        if x.iter().map(|v| v * v).sum::<f64>() / (x.len() as f64) < 1e-8 {
            continue;
        }
        // the cumulative mean normalised difference
        let mut d = vec![1.0; tmax + 1];
        let mut run = 0.0;
        for tau in 1..=tmax {
            let mut s = 0.0;
            for j in 0..w {
                let e = x[j] - x[j + tau];
                s += e * e;
            }
            run += s;
            d[tau] = if run > 0.0 { s * tau as f64 / run } else { 1.0 };
        }
        // the first dip under the threshold, down to its floor
        let Some(mut tau) = (tmin..tmax).find(|&t| d[t] < 0.15) else { continue };
        while tau + 1 < tmax && d[tau + 1] < d[tau] {
            tau += 1;
        }
        let (y0, y1, y2) = (d[tau - 1], d[tau], d[tau + 1]);
        let den = y0 - 2.0 * y1 + y2;
        let t = tau as f64 + if den.abs() > 1e-12 { 0.5 * (y0 - y2) / den } else { 0.0 };
        found.push(69.0 + 12.0 * (sr / t / 440.0).log2());
    }
    if found.is_empty() {
        return None;
    }
    found.sort_by(f64::total_cmp);
    Some(found[found.len() / 2])
}

/// `F minor` → the word the edit language and the page use.
pub fn key_text(k: Option<KeyName>) -> String {
    k.map(|k| k.word()).unwrap_or_else(|| "none".into())
}

pub fn note_text(n: u8) -> String {
    format!("{}{}", NOTE_NAMES[n as usize % 12], n as i32 / 12 - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn k(root: u8, minor: Option<bool>) -> KeyName {
        KeyName { root, minor }
    }

    #[test]
    fn a_one_shot_is_heard_at_its_pitch() {
        let rate = 44100;
        // a plucked A#2 (116.54 Hz) with harmonics, decaying
        let n = rate as usize;
        let tone: Vec<f32> = (0..n)
            .flat_map(|i| {
                let t = i as f64 / rate as f64;
                let e = (-t * 3.0).exp() * (t / 0.002).min(1.0);
                let x = e * ((2.0 * PI * 116.54 * t).sin() * 0.5 + (2.0 * PI * 233.08 * t).sin() * 0.3 + (2.0 * PI * 349.62 * t).sin() * 0.2);
                [x as f32 * 0.8; 2]
            })
            .collect();
        let p = hear_pitch(&tone, rate).unwrap();
        assert!((p - 46.0).abs() < 0.05, "{p}");
        // a low F1 (43.65 Hz) too
        let low = sine(43.654, rate, 1.0, 0.5);
        assert!((hear_pitch(&low, rate).unwrap() - 29.0).abs() < 0.05);
        // noise has no pitch
        let mut seed = 1u64;
        let noise: Vec<f32> = (0..2 * n)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((seed >> 33) as f64 / (1u64 << 31) as f64 - 1.0) as f32 * 0.5
            })
            .collect();
        assert_eq!(hear_pitch(&noise, rate), None);
    }

    fn sine(f: f64, rate: u32, secs: f64, amp: f64) -> Vec<f32> {
        let n = (secs * rate as f64) as usize;
        (0..n).flat_map(|i| {
            let x = (amp * (2.0 * PI * f * i as f64 / rate as f64).sin()) as f32;
            [x, x]
        })
        .collect()
    }

    /// Frequency by zero crossings over the middle half.
    fn freq(audio: &[f32], rate: u32) -> f64 {
        let n = audio.len() / 2;
        let (a, b) = (n / 4, 3 * n / 4);
        let mut first = None;
        let mut last = 0;
        let mut count = 0;
        for i in a + 1..b {
            if audio[2 * (i - 1)] < 0.0 && audio[2 * i] >= 0.0 {
                if first.is_none() {
                    first = Some(i);
                } else {
                    count += 1;
                }
                last = i;
            }
        }
        count as f64 * rate as f64 / (last - first.unwrap()) as f64
    }

    fn rms(audio: &[f32]) -> f64 {
        let n = audio.len() / 2;
        let (a, b) = (n / 4, 3 * n / 4);
        (audio[2 * a..2 * b].iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / (2 * (b - a)) as f64).sqrt()
    }

    #[test]
    fn keys_shift_by_the_nearest_way() {
        assert_eq!(shift_between(k(5, None), k(5, Some(true))), 0, "F → F minor");
        assert_eq!(shift_between(k(10, None), k(5, Some(true))), -5, "A# → F: down a fourth, not up a fifth");
        assert_eq!(shift_between(k(8, Some(false)), k(5, Some(true))), 0, "A♭ major is F minor's relative");
        assert_eq!(shift_between(k(9, Some(true)), k(0, Some(false))), 0, "A minor is C major's relative");
        assert_eq!(shift_between(k(7, Some(true)), k(5, Some(true))), -2);
        assert_eq!(shift_between(k(11, None), k(5, None)), -6, "a tritone goes down");
        assert_eq!(parse_key("F minor").unwrap(), Some(k(5, Some(true))));
        assert_eq!(parse_key("Ebm").unwrap(), Some(k(3, Some(true))));
        assert_eq!(parse_key("none").unwrap(), None);
        assert!(parse_key("H minor").is_err());
    }

    fn item(kind: &str, family: &str, tempo: Option<f64>, seconds: f64, key: Option<KeyName>) -> Item {
        Item {
            id: "x/y.wav".into(),
            root: 0,
            name: "y.wav".into(),
            folder: String::new(),
            kind: kind.into(),
            family: family.into(),
            part: String::new(),
            tempo,
            bars: tempo.and_then(|t| bars_of(seconds, t)),
            key,
            note: None,
            seconds,
            rate: 44_100,
            channels: 2,
            bytes: 0,
            modified: 0,
        }
    }

    #[test]
    fn plans_fit_the_project() {
        let t = Target { tempo: 174.0, key: Some(k(5, Some(true))) };
        // a drum loop at 175: beats, slightly longer, 2 bars
        let p = plan(&item("loop", "drums", Some(175.0), 240.0 / 175.0 * 2.0, None), None, &t);
        assert_eq!((p.mode, p.semitones, p.bars, p.feel), (Mode::Beats, 0, Some(2.0), 1.0));
        assert!((p.stretch - 175.0 / 174.0).abs() < 1e-12);
        // a bass loop at 87 in G minor: half time, not stretched, down 2
        let p = plan(&item("loop", "bass", Some(87.0), 240.0 / 87.0 * 2.0, Some(k(7, Some(true)))), None, &t);
        assert_eq!((p.mode, p.semitones, p.feel, p.bars), (Mode::Tones, -2, 0.5, Some(4.0)));
        assert!((p.stretch - 1.0).abs() < 1e-12);
        assert_eq!(out_frames(&p, 0, 48_000, 174.0), (4.0 * 240.0 / 174.0 * 48_000.0f64).round() as usize);
        // a one-shot at A#: repitched down 5, shorter by 2^(5/12)
        let p = plan(&item("one-shot", "bass", None, 1.0, Some(k(10, None))), None, &t);
        assert_eq!((p.mode, p.semitones), (Mode::Repitch, -5));
        assert_eq!(out_frames(&p, 1000, 48_000, 174.0), (1000.0 * 2f64.powf(5.0 / 12.0)).round() as usize);
        // the name's root with the audio's mode
        let p = plan(&item("loop", "synth", Some(174.0), 240.0 / 174.0 * 4.0, Some(k(8, None))), Some(k(8, Some(false))), &t);
        assert_eq!((p.key, p.semitones, p.key_from.as_deref()), (Some(k(8, Some(false))), 0, Some("name+audio")));
        // no tempo in the name: from the length, near the target
        let p = plan(&item("loop", "drums", None, 240.0 / 172.0 * 2.0, None), None, &t);
        assert_eq!((p.tempo_from.as_deref(), p.bars), (Some("length"), Some(2.0)));
        assert!((p.tempo.unwrap() - 172.0).abs() < 1e-9);
    }

    #[test]
    fn tones_keep_pitch_when_stretched_and_move_it_when_shifted() {
        let rate = 48_000;
        let a = sine(440.0, rate, 2.0, 0.5);
        let n = a.len() / 2;
        let s = apply(&a, rate, Mode::Tones, 0.0, (n as f64 * 1.25) as usize);
        assert_eq!(s.len() / 2, (n as f64 * 1.25) as usize);
        let f = freq(&s, rate);
        assert!((f / 440.0 - 1.0).abs() < 0.002, "stretched: {f} Hz");
        let level = 20.0 * (rms(&s) / rms(&a)).log10();
        assert!(level.abs() < 1.0, "level kept within 1 dB: {level}");
        let s = apply(&a, rate, Mode::Tones, 3.0, (n as f64 * 0.9) as usize);
        let f = freq(&s, rate);
        let want = 440.0 * 2f64.powf(3.0 / 12.0);
        assert!((f / want - 1.0).abs() < 0.003, "shifted: {f} Hz, want {want}");
        // stereo stays where it was: a right-only tone stays right
        let mut r = a.clone();
        for i in 0..n {
            r[2 * i] = 0.0;
        }
        let s = apply(&r, rate, Mode::Tones, 0.0, (n as f64 * 1.1) as usize);
        let (l_e, r_e): (f64, f64) = s.chunks(2).fold((0.0, 0.0), |(l, rr), x| (l + (x[0] as f64).powi(2), rr + (x[1] as f64).powi(2)));
        assert!(l_e < r_e * 1e-6, "left stays silent: {l_e} vs {r_e}");
        // the same input gives the same frames
        assert_eq!(apply(&a, rate, Mode::Tones, 3.0, n), apply(&a, rate, Mode::Tones, 3.0, n));
    }

    #[test]
    fn beats_move_the_hits_and_keep_them_whole() {
        let rate = 48_000;
        // a click (5 ms burst of decaying noise-free tone) every 1/8 s for 2 s
        let n = 2 * rate as usize;
        let mut a = vec![0.0f32; n * 2];
        let every = rate as usize / 8;
        for h in 0..16 {
            for j in 0..(0.03 * rate as f64) as usize {
                let x = (0.9 * (-(j as f64) / 200.0).exp() * (2.0 * PI * 1500.0 * j as f64 / rate as f64).sin()) as f32;
                a[2 * (h * every + j)] = x;
                a[2 * (h * every + j) + 1] = x;
            }
        }
        let hits = onsets(&a, rate);
        assert_eq!(hits.len(), 16, "one onset per hit: {hits:?}");
        for (h, &o) in hits.iter().enumerate().skip(1) {
            let want = h * every;
            assert!(o <= want && want - o < (0.012 * rate as f64) as usize, "hit {h} at {o}, sounds at {want}");
        }
        let frames = (n as f64 * 0.75) as usize;
        let s = apply(&a, rate, Mode::Beats, 0.0, frames);
        assert_eq!(s.len() / 2, frames);
        // each hit's peak is where its start moved, and as loud as before
        let peak_in = a.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let peak_out = s.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        assert!((peak_out / peak_in - 1.0).abs() < 1e-6, "hits keep their level");
        for h in [4usize, 9, 15] {
            let at = (hits[h] as f64 * 0.75).round() as usize;
            let win = &s[2 * at..2 * (at + (0.012 * rate as f64) as usize)];
            assert!(win.iter().any(|x| x.abs() > 0.5), "hit {h} sounds near {at}");
        }
    }

    #[test]
    fn repitch_is_a_sampler_note() {
        let rate = 48_000;
        let a = sine(220.0, rate, 1.0, 0.5);
        let s = apply(&a, rate, Mode::Repitch, 12.0, 24_000);
        let f = freq(&s, rate);
        assert!((f / 440.0 - 1.0).abs() < 0.002, "an octave up: {f} Hz");
    }

    #[test]
    fn a_key_is_heard() {
        let rate = 48_000;
        // an F minor triad, then the mode at a named root
        let mut a = sine(174.61, rate, 2.0, 0.3);
        for (f, amp) in [(207.65, 0.3), (261.63, 0.3), (349.23, 0.2)] {
            let b = sine(f, rate, 2.0, amp);
            for (x, y) in a.iter_mut().zip(&b) {
                *x += *y;
            }
        }
        assert_eq!(hear_key(&a, rate, Some(5)), Some(k(5, Some(true))));
        let heard = hear_key(&a, rate, None);
        assert!(heard.is_some_and(|h| h.minor == Some(true) || h.root == 8), "{heard:?}");
    }
}
