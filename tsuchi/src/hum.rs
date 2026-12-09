//! Mains hum: presence, nominal frequency, wander, and agreement between harmonics.
//!
//! Each harmonic `k f0` (f0 ∈ {50, 60} Hz) is demodulated to baseband and block-averaged
//! to about 20 Hz, whose nulls fall on every multiple of 20 Hz that would alias onto the
//! searched band. Hann-windowed frames are evaluated on a 0.005 Hz grid within
//! `k · max_deviation_hz` of `k f0`; the peak is refined by a parabola through the log
//! powers and divided by `k`. A frame is read when its peak stands `min_snr_db` above the
//! median power more than 0.5 Hz from it and `min_isolation_db` above the strongest
//! other component there (a loop's line spectrum fails this). A run of read frames is a *track* when most
//! consecutive frames differ by less than `max_step_hz`, which random noise peaks do not.
//! (The extraction follows `gdc-geocode::enf` in geodcat-ap-plus-consumer.)

use crate::dsp::{hann, median};
use crate::model::Band;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct HumConfig {
    pub frame_s: f64,
    pub hop_s: f64,
    pub harmonics: u32,
    /// Largest deviation of the fundamental from nominal that is searched, Hz.
    pub max_deviation_hz: f64,
    pub min_snr_db: f64,
    pub min_isolation_db: f64,
    pub min_frames: usize,
    /// Fraction of all frames that must be read for a track; hum is a standing imprint.
    pub min_read_fraction: f64,
    /// Largest frame-to-frame step of a track, referred to the fundamental, Hz.
    pub max_step_hz: f64,
    /// Fraction of time-adjacent read frame pairs within `max_step_hz` for a track.
    pub min_continuity: f64,
    /// Half-width of one frame's estimate, Hz.
    pub frame_halfwidth_hz: f64,
    /// A track at least `wander_min_s` long whose span is below this is not grid-like, Hz.
    pub min_wander_hz: f64,
    pub wander_min_s: f64,
    /// RMS disagreement between two harmonics' tracks above which they may move
    /// independently, Hz.
    pub max_harmonic_rms_hz: f64,
    /// Below this slope of the noisier track regressed on the steadier, two disagreeing
    /// tracks move independently. One grid gives a slope near 1 however noisy the weaker
    /// harmonic is (noise in the dependent track does not bias it); harmonics moving in
    /// opposite directions give −1, unrelated ones about 0.
    pub min_harmonic_slope: f64,
    /// The steadier track must vary at least this much (standard deviation, Hz) for the
    /// comparison to say anything; otherwise agreement is untested.
    pub min_shared_motion_hz: f64,
}

impl Default for HumConfig {
    fn default() -> Self {
        HumConfig {
            frame_s: 4.0,
            hop_s: 1.0,
            harmonics: 4,
            max_deviation_hz: 0.3,
            min_snr_db: 10.0,
            min_isolation_db: 6.0,
            min_frames: 4,
            min_read_fraction: 0.5,
            max_step_hz: 0.02,
            min_continuity: 0.6,
            frame_halfwidth_hz: 0.003,
            min_wander_hz: 0.001,
            wander_min_s: 30.0,
            max_harmonic_rms_hz: 0.01,
            min_harmonic_slope: 0.5,
            min_shared_motion_hz: 0.005,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
    /// Frame centre, s after the first sample.
    pub t: f64,
    /// Frequency referred to the fundamental, Hz.
    pub hz: f64,
    pub snr_db: f64,
    /// Peak power over the strongest other component more than 0.5 Hz away, dB. A
    /// periodic loop puts lines at every multiple of its repetition rate, so a line on a
    /// hum frequency has neighbours; hum stands alone.
    pub isolation_db: f64,
    pub power: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Track {
    pub nominal_hz: f64,
    pub harmonic: u32,
    pub frames: Vec<Frame>,
    pub continuity: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HumResult {
    /// The best track, if any harmonic of either nominal forms one.
    pub best: Option<Track>,
    /// Every other harmonic of the best nominal that also forms a track.
    pub others: Vec<Track>,
    /// Read frames of the best candidate, whether or not it forms a track.
    pub best_read: usize,
    pub frames_total: usize,
}

const BASEBAND_HZ: f64 = 20.0;
const GRID_HZ: f64 = 0.005;
const NOISE_MARGIN_HZ: f64 = 1.0;
const PEAK_EXCLUSION_HZ: f64 = 0.5;

fn baseband(x: &[f32], fs: f64, f: f64, m: usize) -> Vec<(f64, f64)> {
    let theta = 2.0 * PI * f / fs;
    let (cw, sw) = (theta.cos(), -theta.sin());
    x.chunks_exact(m)
        .enumerate()
        .map(|(j, block)| {
            let n0 = (j * m) as f64;
            let (mut c, mut s) = ((theta * n0).cos(), -(theta * n0).sin());
            let (mut re, mut im) = (0.0, 0.0);
            for &v in block {
                re += v as f64 * c;
                im += v as f64 * s;
                let nc = c * cw - s * sw;
                s = c * sw + s * cw;
                c = nc;
            }
            (re / m as f64, im / m as f64)
        })
        .collect()
}

fn frames_at(x: &[f32], fs: f64, nominal: f64, k: u32, cfg: &HumConfig) -> Vec<Frame> {
    let m = ((fs / BASEBAND_HZ).round() as usize).max(1);
    let fsd = fs / m as f64;
    let z = baseband(x, fs, k as f64 * nominal, m);
    let flen = ((cfg.frame_s * fsd).round() as usize).max(4);
    let hop = ((cfg.hop_s * fsd).round() as usize).max(1);
    if z.len() < flen {
        return Vec::new();
    }
    let w = hann(flen);
    let search = k as f64 * cfg.max_deviation_hz;
    let half = search + NOISE_MARGIN_HZ;
    let npts = (2.0 * half / GRID_HZ).round() as usize + 1;
    let deltas: Vec<f64> = (0..npts).map(|i| -half + i as f64 * GRID_HZ).collect();
    let mut out = Vec::new();
    let mut b = 0;
    while b + flen <= z.len() {
        let power: Vec<f64> = deltas
            .iter()
            .map(|&d| {
                let th = -2.0 * PI * d / fsd;
                let (cw, sw) = (th.cos(), th.sin());
                let (mut c, mut s) = (1.0, 0.0);
                let (mut re, mut im) = (0.0, 0.0);
                for (wm, &(zr, zi)) in w.iter().zip(&z[b..b + flen]) {
                    re += wm * (zr * c - zi * s);
                    im += wm * (zr * s + zi * c);
                    let nc = c * cw - s * sw;
                    s = c * sw + s * cw;
                    c = nc;
                }
                re * re + im * im
            })
            .collect();
        let Some((ip, &pp)) = power
            .iter()
            .enumerate()
            .filter(|(i, _)| deltas[*i].abs() <= search)
            .max_by(|a, b| a.1.total_cmp(b.1))
        else {
            break;
        };
        let mut d = deltas[ip];
        if ip > 0 && ip + 1 < npts && pp > 0.0 && power[ip - 1] > 0.0 && power[ip + 1] > 0.0 {
            let (a, c0, c) = (power[ip - 1].ln(), pp.ln(), power[ip + 1].ln());
            let den = a - 2.0 * c0 + c;
            if den < 0.0 {
                d += 0.5 * (a - c) / den * GRID_HZ;
            }
        }
        let noise = median(
            deltas
                .iter()
                .zip(&power)
                .filter(|(x, _)| (*x - d).abs() >= PEAK_EXCLUSION_HZ)
                .map(|(_, p)| *p)
                .collect(),
        );
        let rival = deltas
            .iter()
            .zip(&power)
            .filter(|(x, _)| (*x - d).abs() >= PEAK_EXCLUSION_HZ)
            .map(|(_, p)| *p)
            .fold(0.0, f64::max);
        let isolation_db = if rival > 0.0 {
            10.0 * (pp / rival).log10()
        } else {
            f64::INFINITY
        };
        let snr_db = if noise > 0.0 {
            10.0 * (pp / noise).log10()
        } else if pp > 0.0 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
        let t = ((b as f64 + (flen - 1) as f64 / 2.0) * m as f64 + (m as f64 - 1.0) / 2.0) / fs;
        out.push(Frame {
            t,
            hz: (k as f64 * nominal + d) / k as f64,
            snr_db,
            isolation_db,
            power: pp,
        });
        b += hop;
    }
    out
}

/// Over pairs of read frames one hop apart, the fraction within `max_step_hz`. Frames
/// overlap, so only time-adjacent pairs are compared, and a lone pair proves nothing.
fn continuity(read: &[Frame], cfg: &HumConfig) -> f64 {
    let adjacent: Vec<&[Frame]> = read
        .windows(2)
        .filter(|w| (w[1].t - w[0].t - cfg.hop_s).abs() < 0.5 * cfg.hop_s)
        .collect();
    if adjacent.len() < 2 {
        return 0.0;
    }
    let ok = adjacent
        .iter()
        .filter(|w| (w[1].hz - w[0].hz).abs() <= cfg.max_step_hz)
        .count();
    ok as f64 / adjacent.len() as f64
}

pub fn extract(x: &[f32], fs: f64, cfg: &HumConfig) -> HumResult {
    struct Cand {
        nominal: f64,
        k: u32,
        read: Vec<Frame>,
        total: usize,
        cont: f64,
        med: f64,
    }
    let mut cands: Vec<Cand> = Vec::new();
    for nominal in [50.0, 60.0] {
        for k in 1..=cfg.harmonics.max(1) {
            if k as f64 * (nominal + cfg.max_deviation_hz) + NOISE_MARGIN_HZ + 1.0 >= fs / 2.0 {
                continue;
            }
            let frames = frames_at(x, fs, nominal, k, cfg);
            let total = frames.len();
            let read: Vec<Frame> = frames
                .into_iter()
                .filter(|f| f.snr_db >= cfg.min_snr_db && f.isolation_db >= cfg.min_isolation_db)
                .collect();
            let cont = continuity(&read, cfg);
            let med = median(read.iter().map(|f| f.power.ln()).collect());
            cands.push(Cand {
                nominal,
                k,
                read,
                total,
                cont,
                med,
            });
        }
    }
    let is_track = |c: &Cand| {
        c.read.len() >= cfg.min_frames
            && c.read.len() as f64 >= cfg.min_read_fraction * c.total as f64
            && c.cont >= cfg.min_continuity
    };
    let frames_total = cands.iter().map(|c| c.total).max().unwrap_or(0);
    // Tracks first, then most read frames, then the stronger harmonic.
    let best_idx = (0..cands.len()).max_by(|&a, &b| {
        let (ca, cb) = (&cands[a], &cands[b]);
        is_track(ca)
            .cmp(&is_track(cb))
            .then(ca.read.len().cmp(&cb.read.len()))
            .then(ca.med.total_cmp(&cb.med))
    });
    let Some(bi) = best_idx else {
        return HumResult {
            best: None,
            others: Vec::new(),
            best_read: 0,
            frames_total,
        };
    };
    let best_read = cands[bi].read.len();
    if !is_track(&cands[bi]) {
        return HumResult {
            best: None,
            others: Vec::new(),
            best_read,
            frames_total,
        };
    }
    let nominal = cands[bi].nominal;
    let mk = |c: &Cand| Track {
        nominal_hz: c.nominal,
        harmonic: c.k,
        frames: c.read.clone(),
        continuity: c.cont,
    };
    let best = mk(&cands[bi]);
    let others = cands
        .iter()
        .enumerate()
        .filter(|(i, c)| *i != bi && c.nominal == nominal && is_track(c))
        .map(|(_, c)| mk(c))
        .collect();
    HumResult {
        best: Some(best),
        others,
        best_read,
        frames_total,
    }
}

impl Track {
    pub fn band(&self, half: f64) -> Band {
        let lo = self
            .frames
            .iter()
            .map(|f| f.hz)
            .fold(f64::INFINITY, f64::min);
        let hi = self
            .frames
            .iter()
            .map(|f| f.hz)
            .fold(f64::NEG_INFINITY, f64::max);
        Band::new(lo - half, hi + half)
    }
    pub fn span_s(&self) -> f64 {
        match (self.frames.first(), self.frames.last()) {
            (Some(a), Some(b)) => b.t - a.t,
            _ => 0.0,
        }
    }
    pub fn wander_hz(&self) -> f64 {
        let b = self.band(0.0);
        b.upper - b.lower
    }
}

/// Pearson correlation of two tracks at their common frame instants, and the standard
/// deviation of each there.
pub fn correlation(a: &Track, b: &Track) -> (f64, f64, f64) {
    let pairs: Vec<(f64, f64)> = a
        .frames
        .iter()
        .filter_map(|fa| {
            b.frames
                .iter()
                .find(|fb| (fb.t - fa.t).abs() < 1e-6)
                .map(|fb| (fa.hz, fb.hz))
        })
        .collect();
    let n = pairs.len() as f64;
    if n < 2.0 {
        return (f64::NAN, 0.0, 0.0);
    }
    let (ma, mb) = (
        pairs.iter().map(|p| p.0).sum::<f64>() / n,
        pairs.iter().map(|p| p.1).sum::<f64>() / n,
    );
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for (x, y) in &pairs {
        sab += (x - ma) * (y - mb);
        saa += (x - ma).powi(2);
        sbb += (y - mb).powi(2);
    }
    let r = if saa > 0.0 && sbb > 0.0 {
        sab / (saa * sbb).sqrt()
    } else {
        f64::NAN
    };
    (r, (saa / n).sqrt(), (sbb / n).sqrt())
}

/// RMS of the difference between two tracks at their common frame instants, and the
/// number of common frames.
pub fn disagreement(a: &Track, b: &Track) -> (f64, usize) {
    let mut d = Vec::new();
    for fa in &a.frames {
        if let Some(fb) = b.frames.iter().find(|fb| (fb.t - fa.t).abs() < 1e-6) {
            d.push(fa.hz - fb.hz);
        }
    }
    if d.is_empty() {
        return (f64::NAN, 0);
    }
    let rms = (d.iter().map(|x| x * x).sum::<f64>() / d.len() as f64).sqrt();
    (rms, d.len())
}
