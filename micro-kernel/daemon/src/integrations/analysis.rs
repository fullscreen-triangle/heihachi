//! Measurement rungs over rendered audio.
//!
//! Each measurement carries the resolution at which it was obtained, and
//! that resolution is derived from the instrument rather than asserted: the
//! spectral floor is the bin width `sample_rate / window`, and the level
//! floor is the quantisation step of the source format. A measurement whose
//! floor could not be established is not emitted.

use std::path::Path;

use serde::{Deserialize, Serialize};

use super::loudness;

/// One measured quantity, with the resolution at which it was obtained.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Measurement {
    pub channel: String,
    pub value: f64,
    pub floor: f64,
    pub unit: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioSummary {
    pub sample_rate: u32,
    pub channels: u16,
    pub frames: usize,
    pub duration_seconds: f64,
    pub measurements: Vec<Measurement>,
    /// Set when the file could not be decoded.
    pub note: Option<String>,
}

const WINDOW: usize = 4096;
/// Most spectral windows examined, spread across the whole file. Bounds the
/// work on a long stem without measuring only its opening.
const MAX_WINDOWS: usize = 256;

/// Write interleaved samples to a scratch WAV and measure them through
/// [`analyse`], so a rendered construct is measured through the same code
/// path as an FL export -- one measurement rung, not two.
pub fn write_and_measure(samples: &[f32], sample_rate: u32, channels: u16) -> AudioSummary {
    let scratch = std::env::temp_dir().join(format!(
        "heihachi-render-{}.wav",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));

    let spec = hound::WavSpec {
        channels,
        sample_rate,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let write_result = (|| -> Result<(), hound::Error> {
        let mut writer = hound::WavWriter::create(&scratch, spec)?;
        for &s in samples {
            writer.write_sample(s)?;
        }
        writer.finalize()
    })();

    if let Err(e) = write_result {
        return AudioSummary {
            sample_rate,
            channels,
            frames: 0,
            duration_seconds: 0.0,
            measurements: Vec::new(),
            note: Some(format!("could not write render to a scratch WAV: {e}")),
        };
    }

    let summary = analyse(&scratch);
    std::fs::remove_file(&scratch).ok();
    summary
}

/// Decode a WAV render and measure it.
///
/// Only WAV is decoded here. Other formats yield a summary carrying a note,
/// which is a legal value: the rung ran and drew no measurements.
///
/// The file is streamed twice rather than held in memory. An episode mix
/// runs an hour, which is several gigabytes as `f64`; streaming keeps the
/// cost constant in the length of the render. The second pass exists only
/// because the sounding gate is set relative to a peak the first pass has
/// to find.
pub fn analyse(path: &Path) -> AudioSummary {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    if ext != "wav" {
        return AudioSummary {
            sample_rate: 0,
            channels: 0,
            frames: 0,
            duration_seconds: 0.0,
            measurements: Vec::new(),
            note: Some(format!(
                "{ext} is not decoded by this build; render WAV for measurement"
            )),
        };
    }

    let unreadable = |e: hound::Error| AudioSummary {
        sample_rate: 0,
        channels: 0,
        frames: 0,
        duration_seconds: 0.0,
        measurements: Vec::new(),
        note: Some(format!("render unreadable: {e}")),
    };

    let (spec, declared_frames) = match hound::WavReader::open(path) {
        Ok(r) => (r.spec(), r.duration() as usize),
        Err(e) => return unreadable(e),
    };
    let channels = spec.channels.max(1) as usize;
    let bits = spec.bits_per_sample.max(1);
    // the level floor is the quantisation step of the source format
    let level_floor = match spec.sample_format {
        hound::SampleFormat::Float => 1e-7,
        hound::SampleFormat::Int => 1.0 / (1i64 << (bits - 1)) as f64,
    };

    // Pass 1: everything that needs only one look at each frame.
    let mut frames = 0usize;
    let mut peak = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut stereo = StereoSums::default();
    let mut spectrum = SpectrumAcc::new(declared_frames);
    let mut meter = loudness::Meter::new(spec.sample_rate, channels);
    if let Err(e) = for_each_frame(path, channels, |frame| {
        let mono = frame.iter().sum::<f64>() / channels as f64;
        peak = peak.max(mono.abs());
        sum_sq += mono * mono;
        if channels == 2 {
            stereo.push(frame[0], frame[1]);
        }
        spectrum.push(frames, mono);
        meter.push(frame);
        frames += 1;
    }) {
        return unreadable(e);
    }

    if frames == 0 {
        return AudioSummary {
            sample_rate: spec.sample_rate,
            channels: spec.channels,
            frames: 0,
            duration_seconds: 0.0,
            measurements: Vec::new(),
            note: Some("render decoded to no samples".into()),
        };
    }

    // Pass 2: RMS over the sounding part of the file, not the whole of it.
    //
    // A stem is silent wherever it has not entered the arrangement, and
    // averaging that silence in reports a level the material never has --
    // which would make crest factor meaningless for exactly the files a
    // remix is built from. `level.sounding` records how much was measured.
    let gate = (peak * 1e-4).max(level_floor);
    let (mut sounding_sq, mut sounding) = (0.0_f64, 0usize);
    let _ = for_each_frame(path, channels, |frame| {
        let mono = frame.iter().sum::<f64>() / channels as f64;
        if mono.abs() > gate {
            sounding_sq += mono * mono;
            sounding += 1;
        }
    });
    let (measured_sq, measured) = if sounding == 0 {
        (sum_sq, frames)
    } else {
        (sounding_sq, sounding)
    };
    let rms = (measured_sq / measured as f64).sqrt();

    let db = |x: f64| if x > 0.0 { 20.0 * x.log10() } else { -144.0 };
    // a floor in dB at the quantisation step, evaluated near a level
    let floor_near = |linear: f64| {
        (20.0 * (1.0 + level_floor / linear.max(level_floor)).log10()).max(1e-4)
    };
    let level_floor_db = floor_near(peak);

    let mut measurements = Vec::new();
    measurements.push(Measurement {
        channel: "level.peak".into(),
        value: db(peak),
        floor: level_floor_db,
        unit: "dBFS".into(),
    });
    measurements.push(Measurement {
        channel: "level.rms".into(),
        value: db(rms),
        floor: level_floor_db,
        unit: "dBFS".into(),
    });
    if rms > 0.0 {
        measurements.push(Measurement {
            channel: "level.crest".into(),
            value: db(peak) - db(rms),
            floor: 2.0 * level_floor_db,
            unit: "dB".into(),
        });
    }
    // How much of the file was above the gate. A stem that plays in one
    // section reads low here, and that is a fact worth having when
    // comparing its level against a stem that plays throughout.
    measurements.push(Measurement {
        channel: "level.sounding".into(),
        value: measured as f64 / frames as f64,
        floor: 1.0 / frames as f64,
        unit: "".into(),
    });

    // spectral centroid, at the bin width of the analysis window
    if frames >= WINDOW {
        if let Some(spec_avg) = spectrum.finish() {
            let bin_width = spec.sample_rate as f64 / WINDOW as f64;
            if let Some(centroid) = spectral_centroid(&spec_avg, spec.sample_rate) {
                measurements.push(Measurement {
                    channel: "spectrum.centroid".into(),
                    value: centroid,
                    floor: bin_width,
                    unit: "Hz".into(),
                });
            }
            if let Some(ratio) = low_band_ratio(&spec_avg, spec.sample_rate) {
                measurements.push(Measurement {
                    channel: "spectrum.low_ratio".into(),
                    value: ratio,
                    // one bin out of the summed band, as a proportion
                    floor: 1.0 / (WINDOW as f64 / 2.0),
                    unit: "".into(),
                });
            }
        }
    }

    // stereo width, when there are two channels to compare
    if channels == 2 {
        if let Some(corr) = stereo.correlation() {
            measurements.push(Measurement {
                channel: "stereo.correlation".into(),
                value: corr,
                floor: 1.0 / (frames as f64).sqrt(),
                unit: "".into(),
            });
        }
    }

    // Programme loudness, the units picture is delivered in. Each level's
    // floor is the quantisation step evaluated near that level; the true
    // peak's floor is the larger of that and the oversampler's worst-case
    // under-read, which dominates by three orders of magnitude.
    let lr = meter.finish();
    let lu = |level: f64| floor_near(10f64.powf(level / 20.0));
    for (channel, level) in [
        ("loudness.integrated", lr.integrated),
        ("loudness.momentary_max", lr.momentary_max),
        ("loudness.short_term_max", lr.short_term_max),
    ] {
        if let Some(level) = level {
            measurements.push(Measurement {
                channel: channel.into(),
                value: level,
                floor: lu(level),
                unit: "LUFS".into(),
            });
        }
    }
    if let (Some(range), Some(low)) = (lr.range, lr.range_low) {
        measurements.push(Measurement {
            channel: "loudness.range".into(),
            value: range,
            // two levels differenced, at the quieter one's resolution
            floor: 2.0 * lu(low),
            unit: "LU".into(),
        });
    }
    if lr.true_peak > 0.0 {
        measurements.push(Measurement {
            channel: "loudness.true_peak".into(),
            value: db(lr.true_peak),
            floor: lr.true_peak_under_read_db().max(floor_near(lr.true_peak)),
            unit: "dBTP".into(),
        });
    }

    AudioSummary {
        sample_rate: spec.sample_rate,
        channels: spec.channels,
        frames,
        duration_seconds: frames as f64 / spec.sample_rate.max(1) as f64,
        measurements,
        note: None,
    }
}

/// Decode a WAV once, handing each complete interleaved frame to `f` as
/// `f64` in [-1, 1]. A trailing partial frame is dropped.
fn for_each_frame(
    path: &Path,
    channels: usize,
    mut f: impl FnMut(&[f64]),
) -> Result<(), hound::Error> {
    let reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    let mut frame = Vec::with_capacity(channels);
    let mut take = |s: f64| {
        frame.push(s);
        if frame.len() == channels {
            f(&frame);
            frame.clear();
        }
    };
    match spec.sample_format {
        hound::SampleFormat::Float => {
            for s in reader.into_samples::<f32>().filter_map(Result::ok) {
                take(f64::from(s));
            }
        }
        hound::SampleFormat::Int => {
            let scale = (1i64 << (spec.bits_per_sample.max(1) - 1)) as f64;
            for s in reader.into_samples::<i32>().filter_map(Result::ok) {
                take(f64::from(s) / scale);
            }
        }
    }
    Ok(())
}

fn hann(n: usize, len: usize) -> f64 {
    let x = std::f64::consts::PI * n as f64 / (len - 1) as f64;
    x.sin().powi(2)
}

/// Average magnitude spectrum over non-overlapping windows, gathered while
/// streaming.
///
/// Windows are sampled across the whole file rather than its head. A stem
/// commonly opens with silence -- the part that has not entered the
/// arrangement yet -- and measuring only the first seconds reports the
/// silence and drops the spectrum entirely. Work is still capped, by
/// striding.
struct SpectrumAcc {
    fft: std::sync::Arc<dyn rustfft::Fft<f64>>,
    stride: usize,
    available: usize,
    window: Vec<f64>,
    acc: Vec<f64>,
    windows: usize,
}

impl SpectrumAcc {
    fn new(frames: usize) -> Self {
        let available = frames / WINDOW;
        Self {
            fft: rustfft::FftPlanner::new().plan_fft_forward(WINDOW),
            stride: available.div_ceil(MAX_WINDOWS).max(1),
            available,
            window: Vec::with_capacity(WINDOW),
            acc: vec![0.0; WINDOW / 2],
            windows: 0,
        }
    }

    fn push(&mut self, index: usize, mono: f64) {
        let w = index / WINDOW;
        if w >= self.available || w % self.stride != 0 {
            return;
        }
        self.window.push(mono);
        if self.window.len() < WINDOW {
            return;
        }
        // Skip windows that carry nothing: an empty window contributes no
        // spectral information and biases the mean toward zero.
        let energy: f64 = self.window.iter().map(|s| s * s).sum();
        if energy > f64::EPSILON {
            use rustfft::num_complex::Complex;
            let mut buf: Vec<Complex<f64>> = self
                .window
                .iter()
                .enumerate()
                .map(|(n, s)| Complex::new(s * hann(n, WINDOW), 0.0))
                .collect();
            self.fft.process(&mut buf);
            for (i, slot) in self.acc.iter_mut().enumerate() {
                *slot += buf[i].norm();
            }
            self.windows += 1;
        }
        self.window.clear();
    }

    /// Every window was silent: the file has no spectrum to report, which
    /// is a fact about it rather than a failure to measure.
    fn finish(mut self) -> Option<Vec<f64>> {
        if self.windows == 0 {
            return None;
        }
        for slot in self.acc.iter_mut() {
            *slot /= self.windows as f64;
        }
        Some(self.acc)
    }
}

fn spectral_centroid(spec: &[f64], sample_rate: u32) -> Option<f64> {
    let bin_width = sample_rate as f64 / WINDOW as f64;
    let total: f64 = spec.iter().sum();
    if total <= 0.0 {
        return None;
    }
    let weighted: f64 = spec
        .iter()
        .enumerate()
        .map(|(i, m)| i as f64 * bin_width * m)
        .sum();
    Some(weighted / total)
}

/// Proportion of spectral energy below 200 Hz -- the band a bass lives in.
fn low_band_ratio(spec: &[f64], sample_rate: u32) -> Option<f64> {
    let bin_width = sample_rate as f64 / WINDOW as f64;
    let cutoff = (200.0 / bin_width).round() as usize;
    let total: f64 = spec.iter().sum();
    if total <= 0.0 {
        return None;
    }
    let low: f64 = spec.iter().take(cutoff.min(spec.len())).sum();
    Some(low / total)
}

/// Running sums for the Pearson correlation of two channels.
#[derive(Default)]
struct StereoSums {
    n: f64,
    l: f64,
    r: f64,
    ll: f64,
    rr: f64,
    lr: f64,
}

impl StereoSums {
    fn push(&mut self, l: f64, r: f64) {
        self.n += 1.0;
        self.l += l;
        self.r += r;
        self.ll += l * l;
        self.rr += r * r;
        self.lr += l * r;
    }

    fn correlation(&self) -> Option<f64> {
        if self.n == 0.0 {
            return None;
        }
        let (lm, rm) = (self.l / self.n, self.r / self.n);
        let cov = self.lr - self.n * lm * rm;
        let vl = self.ll - self.n * lm * lm;
        let vr = self.rr - self.n * rm * rm;
        let den = (vl * vr).sqrt();
        if !(den > 0.0) {
            return None;
        }
        Some((cov / den).clamp(-1.0, 1.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_sine(path: &Path, freq: f64, seconds: f64, rate: u32) {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut w = hound::WavWriter::create(path, spec).unwrap();
        let n = (seconds * rate as f64) as usize;
        for i in 0..n {
            let t = i as f64 / rate as f64;
            let s = (2.0 * std::f64::consts::PI * freq * t).sin() * 0.5;
            w.write_sample((s * f64::from(i16::MAX)) as i16).unwrap();
        }
        w.finalize().unwrap();
    }

    #[test]
    fn a_sine_is_measured_with_instrument_derived_floors() {
        let dir = std::env::temp_dir().join("hk_analysis_test");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("sine.wav");
        write_sine(&p, 100.0, 0.5, 44100);

        let s = analyse(&p);
        assert!(s.note.is_none(), "note was {:?}", s.note);
        assert_eq!(s.sample_rate, 44100);
        assert!(s.measurements.iter().all(|m| m.floor > 0.0));

        let centroid = s
            .measurements
            .iter()
            .find(|m| m.channel == "spectrum.centroid")
            .expect("centroid");
        // a 100 Hz sine should sit low; the floor is the bin width
        assert!(centroid.value < 2000.0, "centroid {}", centroid.value);
        assert!((centroid.floor - 44100.0 / WINDOW as f64).abs() < 1e-9);

        let low = s
            .measurements
            .iter()
            .find(|m| m.channel == "spectrum.low_ratio")
            .expect("low ratio");
        assert!(low.value > 0.5, "low ratio {}", low.value);

        let _ = std::fs::remove_file(&p);
    }

    // The delivery format for picture: stereo, 24-bit, 48 kHz. A 1 kHz tone
    // at -23 dBFS in both channels is EBU Tech 3341 case 1, and must come
    // back through the file path as -23 LUFS.
    #[test]
    fn a_picture_delivery_wav_carries_programme_loudness() {
        let dir = std::env::temp_dir().join("hk_analysis_test");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("tone_48k_24bit.wav");
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 48_000,
            bits_per_sample: 24,
            sample_format: hound::SampleFormat::Int,
        };
        let mut w = hound::WavWriter::create(&p, spec).unwrap();
        let amp = 10f64.powf(-23.0 / 20.0) * f64::from((1 << 23) - 1);
        for i in 0..(48_000 * 10) {
            let s = (2.0 * std::f64::consts::PI * 1000.0 * i as f64 / 48_000.0).sin();
            let v = (s * amp).round() as i32;
            w.write_sample(v).unwrap();
            w.write_sample(v).unwrap();
        }
        w.finalize().unwrap();

        let s = analyse(&p);
        let get = |c: &str| {
            s.measurements
                .iter()
                .find(|m| m.channel == c)
                .unwrap_or_else(|| panic!("{c} missing"))
                .clone()
        };
        let i = get("loudness.integrated");
        assert!((i.value + 23.0).abs() < 0.1, "integrated {}", i.value);
        assert!(i.floor > 0.0 && i.floor < 0.01, "integrated floor {}", i.floor);

        let tp = get("loudness.true_peak");
        assert!((tp.value + 23.0).abs() < 0.1, "true peak {}", tp.value);
        assert!((tp.floor - 0.688).abs() < 0.001, "true-peak floor {}", tp.floor);

        // a steady tone has no range to speak of
        assert!(get("loudness.range").value < 0.1);
        assert!((get("stereo.correlation").value - 1.0).abs() < 1e-6);

        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn an_undecodable_file_yields_a_note_not_a_panic() {
        let s = analyse(Path::new("nothing_here.wav"));
        assert!(s.note.is_some());
        assert!(s.measurements.is_empty());

        let s = analyse(Path::new("bounce.mp3"));
        assert!(s.note.unwrap().contains("not decoded"));
    }
}
