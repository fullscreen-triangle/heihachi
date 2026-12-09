//! The systems: each reads one signature class from the decoded audio and returns a
//! finding. A system that cannot read its class says why, and never reads absence where
//! it could not have seen presence.

use crate::decode::Audio;
use crate::dsp::{median, quantile, welch};
use crate::hum::{self, HumConfig};
use crate::model::*;
use crate::signatures;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FloorConfig {
    pub block_s: f64,
    /// Quantile of block levels taken as the floor.
    pub quantile: f64,
    /// A floor below this lies under any converter's self-noise, dBFS.
    pub min_floor_dbfs: f64,
    /// Interior runs of exact digital silence at least this long count, s.
    pub min_zero_run_s: f64,
    /// Quietest blocks louder than this are programme, not floor: the floor is masked, dBFS.
    pub max_readable_floor_dbfs: f64,
}

impl Default for FloorConfig {
    fn default() -> Self {
        FloorConfig {
            block_s: 0.02,
            quantile: 0.1,
            min_floor_dbfs: -120.0,
            min_zero_run_s: 0.005,
            max_readable_floor_dbfs: -50.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BandwidthConfig {
    pub nfft: usize,
    /// Smoothing of the spectrum before the edge search, Hz.
    pub smooth_hz: f64,
    /// A drop at least this deep across `edge_span_hz` is a brick-wall edge, dB.
    pub min_edge_db: f64,
    pub edge_span_hz: f64,
    /// Relative tolerance for matching an edge to half a standard sample rate.
    pub rate_tolerance: f64,
}

impl Default for BandwidthConfig {
    fn default() -> Self {
        BandwidthConfig {
            nfft: 4096,
            smooth_hz: 150.0,
            min_edge_db: 30.0,
            edge_span_hz: 1000.0,
            rate_tolerance: 0.02,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StereoConfig {
    pub nfft: usize,
    /// Mean coherence above which every band is one source copied or panned.
    pub max_coherence: f64,
    /// Coherence below 500 Hz under which the channels share no sound.
    pub min_low_coherence: f64,
}

impl Default for StereoConfig {
    fn default() -> Self {
        StereoConfig {
            nfft: 2048,
            max_coherence: 0.995,
            min_low_coherence: 0.1,
        }
    }
}

fn finding(
    signature: &str,
    system: &str,
    outcome: Outcome,
    reading: Reading,
    detail: String,
) -> Finding {
    let also = if matches!(reading, Reading::Absent | Reading::Incoherent) {
        signatures::also_from(signature)
    } else {
        Vec::new()
    };
    Finding {
        signature: signature.into(),
        lineage: signatures::lineage(signature)
            .into_iter()
            .map(String::from)
            .collect(),
        system: system.into(),
        outcome,
        reading,
        measures: Vec::new(),
        chain: signatures::chain(signature),
        depth: if outcome == Outcome::Reading { 2 } else { 0 },
        detail,
        also_from: also,
    }
}

fn measure(name: &str, band: Band, unit: &str, basis: Basis) -> Measure {
    Measure {
        name: name.into(),
        band,
        unit: unit.into(),
        basis,
    }
}

// ── mains hum ────────────────────────────────────────────────────────────────────────

pub fn mains_hum(audio: &Audio, cfg: &HumConfig) -> (Finding, Option<f64>) {
    const SIG: &str = "mains_hum";
    const SYS: &str = "hum:demodulated-harmonics";
    let fs = audio.rate_hz;
    if audio.duration_s() < cfg.frame_s * 2.0 {
        let f = finding(
            SIG,
            SYS,
            Outcome::BelowResolution,
            Reading::Open,
            format!(
                "{:.1} s of audio; {:.0} s needed for two frames",
                audio.duration_s(),
                cfg.frame_s * 2.0
            ),
        );
        return (f, None);
    }
    if fs < 2.0 * (50.0 + cfg.max_deviation_hz) + 4.0 {
        let f = finding(
            SIG,
            SYS,
            Outcome::BelowResolution,
            Reading::Open,
            format!("{fs} Hz does not reach 50 Hz"),
        );
        return (f, None);
    }
    let r = hum::extract(&audio.mono(), fs, cfg);
    let Some(track) = r.best else {
        let f = finding(
            SIG,
            SYS,
            Outcome::NoSignal,
            Reading::Absent,
            format!(
                "no harmonic of 50 or 60 Hz forms a track ({} of {} frames read at the best harmonic)",
                r.best_read, r.frames_total
            ),
        );
        return (f, None);
    };
    let mut measures = vec![
        measure(
            "nominal frequency",
            Band::point(track.nominal_hz, 0.0),
            "Hz",
            Basis::Derived,
        ),
        measure(
            "grid frequency",
            track.band(cfg.frame_halfwidth_hz),
            "Hz",
            Basis::Derived,
        ),
        measure(
            "wander",
            Band::new(
                (track.wander_hz() - 2.0 * cfg.frame_halfwidth_hz).max(0.0),
                track.wander_hz() + 2.0 * cfg.frame_halfwidth_hz,
            ),
            "Hz",
            Basis::Derived,
        ),
    ];
    let mut notes = vec![format!(
        "{} Hz nominal, harmonic {} ({} Hz), {} of {} frames read, continuity {:.2}",
        track.nominal_hz,
        track.harmonic,
        track.nominal_hz * track.harmonic as f64,
        track.frames.len(),
        r.frames_total,
        track.continuity
    )];
    let mut reading = Reading::Present;
    // Harmonics of one grid move together.
    for o in &r.others {
        let (rms, n) = hum::disagreement(&track, o);
        if n >= cfg.min_frames {
            measures.push(measure(
                &format!(
                    "harmonic {} vs {} disagreement (RMS)",
                    track.harmonic, o.harmonic
                ),
                Band::point(rms, 0.0),
                "Hz",
                Basis::Derived,
            ));
            let (corr, sa, sb) = hum::correlation(&track, o);
            measures.push(measure(
                &format!("harmonic {} vs {} correlation", track.harmonic, o.harmonic),
                Band::point(corr, 0.0),
                "1",
                Basis::Derived,
            ));
            let motion = sa.min(sb);
            // The noisier track regressed on the steadier: cov / var(steadier).
            let slope = if sa <= sb {
                corr * sb / sa
            } else {
                corr * sa / sb
            };
            measures.push(measure(
                &format!("harmonic {} vs {} slope", track.harmonic, o.harmonic),
                Band::point(slope, 0.0),
                "1",
                Basis::Derived,
            ));
            if rms <= cfg.max_harmonic_rms_hz {
                notes.push(format!(
                    "harmonic {} agrees (RMS {:.1} mHz)",
                    o.harmonic,
                    rms * 1e3
                ));
            } else if motion < cfg.min_shared_motion_hz {
                notes.push(format!(
                    "harmonics {} and {} differ by RMS {:.1} mHz, but the steadier varies only {:.1} mHz: agreement untested",
                    track.harmonic,
                    o.harmonic,
                    rms * 1e3,
                    motion * 1e3
                ));
            } else if !(slope >= cfg.min_harmonic_slope) {
                reading = Reading::Incoherent;
                notes.push(format!(
                    "harmonics {} and {} move independently (RMS {:.1} mHz, slope {:.2} over {n} frames); one grid moves all harmonics together",
                    track.harmonic,
                    o.harmonic,
                    rms * 1e3,
                    slope
                ));
            } else {
                notes.push(format!(
                    "harmonic {} moves with it (slope {:.2}); the RMS {:.1} mHz difference is noise in the weaker track",
                    o.harmonic,
                    slope,
                    rms * 1e3
                ));
            }
        }
    }
    // A grid wanders.
    if track.span_s() >= cfg.wander_min_s {
        if track.wander_hz() < cfg.min_wander_hz {
            reading = Reading::Incoherent;
            notes.push(format!(
                "constant to {:.2} mHz over {:.0} s; a grid's frequency rarely holds that still for so long",
                track.wander_hz() * 1e3,
                track.span_s()
            ));
        } else {
            notes.push(format!(
                "wanders {:.1} mHz over {:.0} s",
                track.wander_hz() * 1e3,
                track.span_s()
            ));
        }
    } else {
        notes.push(format!(
            "track spans {:.0} s; wander is tested from {:.0} s",
            track.span_s(),
            cfg.wander_min_s
        ));
    }
    let mut f = finding(SIG, SYS, Outcome::Reading, reading, notes.join("; "));
    f.measures = measures;
    // samples (0) → frame frequencies (1) → track band (2)
    f.depth = 2;
    (f, Some(track.nominal_hz))
}

// ── noise floor ──────────────────────────────────────────────────────────────────────

pub fn noise_floor(audio: &Audio, cfg: &FloorConfig) -> Finding {
    const SIG: &str = "noise_floor";
    const SYS: &str = "floor:block-quantile";
    let fs = audio.rate_hz;
    let n = audio.len();
    let block = ((cfg.block_s * fs).round() as usize).max(1);
    if n < block * 10 {
        return finding(
            SIG,
            SYS,
            Outcome::BelowResolution,
            Reading::Open,
            "fewer than ten blocks of audio".into(),
        );
    }
    let levels: Vec<f64> = (0..n / block)
        .map(|j| {
            let mut p = 0.0;
            for c in &audio.channels {
                for &v in &c[j * block..(j + 1) * block] {
                    p += (v as f64) * (v as f64);
                }
            }
            let ms = p / (block * audio.channels.len()) as f64;
            if ms > 0.0 {
                10.0 * ms.log10()
            } else {
                -300.0
            }
        })
        .collect();
    let floor = quantile(levels.clone(), cfg.quantile);
    let median_level = median(levels);
    // Interior runs where every channel is exactly zero.
    let zero = |i: usize| audio.channels.iter().all(|c| c[i] == 0.0);
    let first = (0..n).find(|&i| !zero(i)).unwrap_or(n);
    let last = (0..n).rev().find(|&i| !zero(i)).unwrap_or(0);
    let min_run = ((cfg.min_zero_run_s * fs).round() as usize).max(1);
    let (mut runs, mut longest, mut total, mut cur) = (0usize, 0usize, 0usize, 0usize);
    for i in first..=last.max(first) {
        if i < n && zero(i) {
            cur += 1;
        } else {
            if cur >= min_run {
                runs += 1;
                total += cur;
            }
            longest = longest.max(cur);
            cur = 0;
        }
    }
    let mut measures = vec![
        measure(
            "floor level",
            Band::point(floor, 0.0),
            "dBFS",
            Basis::Derived,
        ),
        measure(
            "median level",
            Band::point(median_level, 0.0),
            "dBFS",
            Basis::Derived,
        ),
        measure(
            "interior digital silence",
            Band::point(total as f64 / fs, 0.5 / fs),
            "s",
            Basis::Derived,
        ),
    ];
    measures.push(measure(
        "longest interior zero run",
        Band::point(longest as f64 / fs, 0.5 / fs),
        "s",
        Basis::Derived,
    ));
    let (reading, detail) = if runs > 0 {
        (
            Reading::Absent,
            format!(
                "{runs} interior run(s) of exact digital silence, {:.3} s in all, longest {:.3} s",
                total as f64 / fs,
                longest as f64 / fs
            ),
        )
    } else if floor < cfg.min_floor_dbfs {
        (
            Reading::Absent,
            format!(
                "floor at {floor:.1} dBFS, below any converter's self-noise ({} dBFS)",
                cfg.min_floor_dbfs
            ),
        )
    } else if floor > cfg.max_readable_floor_dbfs {
        (
            Reading::Open,
            format!(
                "no quiet passage: the quietest blocks are at {floor:.1} dBFS, so the floor lies under the programme"
            ),
        )
    } else {
        (
            Reading::Present,
            format!("continuous floor at {floor:.1} dBFS (median level {median_level:.1} dBFS)"),
        )
    };
    let mut f = finding(SIG, SYS, Outcome::Reading, reading, detail);
    f.measures = measures;
    f.depth = 1;
    f
}

// ── bandwidth ────────────────────────────────────────────────────────────────────────

const LOWER_RATES: &[f64] = &[8000.0, 11025.0, 12000.0, 16000.0, 22050.0, 24000.0];

pub fn bandwidth(audio: &Audio, cfg: &BandwidthConfig) -> Finding {
    const SIG: &str = "bandwidth";
    const SYS: &str = "bandwidth:welch-edge";
    let fs = audio.rate_hz;
    let nyq = fs / 2.0;
    if audio.len() < cfg.nfft * 2 {
        return finding(
            SIG,
            SYS,
            Outcome::BelowResolution,
            Reading::Open,
            "shorter than two analysis segments".into(),
        );
    }
    let w = welch(&audio.mono(), None, fs, cfg.nfft);
    let db: Vec<f64> = w
        .paa
        .iter()
        .map(|p| 10.0 * (p.max(1e-30)).log10())
        .collect();
    let half = ((cfg.smooth_hz / w.bin_hz / 2.0).round() as usize).max(1);
    let s: Vec<f64> = (0..db.len())
        .map(|k| {
            let a = k.saturating_sub(half);
            let b = (k + half).min(db.len() - 1);
            db[a..=b].iter().sum::<f64>() / (b - a + 1) as f64
        })
        .collect();
    let at = |f: f64| s[((f / w.bin_hz).round() as usize).min(s.len() - 1)];
    let reference = median(
        (0..s.len())
            .filter(|&k| (500.0..=4000.0).contains(&(k as f64 * w.bin_hz)))
            .map(|k| s[k])
            .collect(),
    );
    if !reference.is_finite() {
        return finding(
            SIG,
            SYS,
            Outcome::BelowResolution,
            Reading::Open,
            "the rate does not reach 4 kHz".into(),
        );
    }
    let span = cfg.edge_span_hz / 2.0;
    let mut best = (0.0, f64::NEG_INFINITY);
    let mut f = 3000.0;
    while f + span < nyq - w.bin_hz {
        let drop = at(f - span) - at(f + span);
        if drop > best.1 {
            best = (f, drop);
        }
        f += w.bin_hz;
    }
    let (edge_guess, depth_db) = best;
    let mut measures = vec![measure(
        "reference level 0.5–4 kHz",
        Band::point(reference, 0.0),
        "dB",
        Basis::Derived,
    )];
    if depth_db >= cfg.min_edge_db {
        // Refine: where the smoothed spectrum crosses the midpoint of the drop.
        let mid = 0.5 * (at(edge_guess - span) + at(edge_guess + span));
        let mut fc = edge_guess;
        let mut g = edge_guess - span;
        while g <= edge_guess + span {
            if at(g) < mid {
                fc = g;
                break;
            }
            g += w.bin_hz;
        }
        measures.push(measure(
            "edge",
            Band::point(fc, cfg.smooth_hz / 2.0 + w.bin_hz),
            "Hz",
            Basis::Derived,
        ));
        measures.push(measure(
            "edge depth",
            Band::point(depth_db, 0.0),
            "dB",
            Basis::Derived,
        ));
        let matched = LOWER_RATES.iter().find(|&&r| {
            r / 2.0 < 0.9 * nyq && ((fc - r / 2.0) / (r / 2.0)).abs() <= cfg.rate_tolerance
        });
        let (reading, detail) = match matched {
            Some(r) => (
                Reading::Absent,
                format!(
                    "brick-wall edge at {fc:.0} Hz ({depth_db:.0} dB deep), at half of {r} Hz: nothing above it although the file runs at {fs} Hz"
                ),
            ),
            None if fc < 0.9 * nyq => (
                Reading::Open,
                format!("edge at {fc:.0} Hz ({depth_db:.0} dB deep), within the range of codec low-pass filters"),
            ),
            None => (Reading::Present, format!("the anti-alias edge at {fc:.0} Hz sits just below fs/2 = {nyq:.0} Hz")),
        };
        let mut out = finding(SIG, SYS, Outcome::Reading, reading, detail);
        out.measures = measures;
        return out;
    }
    let extent = (0..s.len())
        .rev()
        .map(|k| k as f64 * w.bin_hz)
        .find(|&f| at(f) >= reference - 60.0)
        .unwrap_or(0.0);
    measures.push(measure(
        "extent (60 dB below reference)",
        Band::point(extent, w.bin_hz),
        "Hz",
        Basis::Derived,
    ));
    let mut out = finding(
        SIG,
        SYS,
        Outcome::Reading,
        Reading::Present,
        format!("no brick-wall edge; content within 60 dB of the reference up to {extent:.0} Hz"),
    );
    out.measures = measures;
    out
}

// ── stereo field ─────────────────────────────────────────────────────────────────────

pub fn stereo_field(audio: &Audio, cfg: &StereoConfig) -> Finding {
    const SIG: &str = "spatial_field";
    const SYS: &str = "stereo:coherence";
    if audio.channels.len() < 2 {
        return finding(
            SIG,
            SYS,
            Outcome::PreconditionUnmet,
            Reading::Open,
            "one channel".into(),
        );
    }
    let (l, r) = (&audio.channels[0], &audio.channels[1]);
    if l.iter().zip(r).all(|(a, b)| a == b) {
        return finding(
            SIG,
            SYS,
            Outcome::Reading,
            Reading::Absent,
            "the two channels are sample-identical (dual mono)".into(),
        );
    }
    if audio.len() < cfg.nfft * 4 {
        return finding(
            SIG,
            SYS,
            Outcome::BelowResolution,
            Reading::Open,
            "shorter than four analysis segments".into(),
        );
    }
    let w = welch(l, Some(r), audio.rate_hz, cfg.nfft);
    let nyq = audio.rate_hz / 2.0;
    let band = |lo: f64, hi: f64| -> Option<f64> {
        let hi = hi.min(nyq * 0.95);
        if hi <= lo {
            return None;
        }
        let mut num = 0.0;
        let mut cnt = 0usize;
        for k in 0..w.paa.len() {
            let f = k as f64 * w.bin_hz;
            if f >= lo && f < hi && w.paa[k] > 0.0 && w.pbb[k] > 0.0 {
                num += w.pab[k].norm_sqr() / (w.paa[k] * w.pbb[k]);
                cnt += 1;
            }
        }
        (cnt > 0).then(|| num / cnt as f64)
    };
    let bands = [
        ("100–500 Hz", 100.0, 500.0),
        ("500–2000 Hz", 500.0, 2000.0),
        ("2–8 kHz", 2000.0, 8000.0),
    ];
    let mut measures = Vec::new();
    let mut values = Vec::new();
    for (name, lo, hi) in bands {
        if let Some(c) = band(lo, hi) {
            measures.push(measure(
                &format!("coherence {name}"),
                Band::point(c, 0.0),
                "1",
                Basis::Derived,
            ));
            values.push(c);
        }
    }
    let Some(&low) = values.first() else {
        return finding(
            SIG,
            SYS,
            Outcome::BelowResolution,
            Reading::Open,
            "no band below Nyquist".into(),
        );
    };
    let summary = values
        .iter()
        .map(|c| format!("{c:.3}"))
        .collect::<Vec<_>>()
        .join(" / ");
    let (reading, detail) = if values.iter().all(|&c| c >= cfg.max_coherence) {
        (Reading::Absent, format!("coherence {summary} in every band: one source copied or panned, no room between capsules"))
    } else if low < cfg.min_low_coherence {
        (
            Reading::Incoherent,
            format!("coherence {summary}: the channels share no sound below 500 Hz, which two microphones in one space do"),
        )
    } else {
        (
            Reading::Present,
            format!("coherence {summary} (low / mid / high)"),
        )
    };
    let mut f = finding(SIG, SYS, Outcome::Reading, reading, detail);
    f.measures = measures;
    f
}
