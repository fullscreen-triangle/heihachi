//! Synthetic recordings with known imprints.

use rustfft::num_complex::Complex;
use rustfft::FftPlanner;
use std::f64::consts::PI;
use tsuchi::decode::Audio;
use tsuchi::model::{ClaimStatus, Outcome, Reading, Report};
use tsuchi::{analyse, Config};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn gauss(&mut self) -> f64 {
        let (u, v) = (self.next().max(1e-300), self.next());
        (-2.0 * u.ln()).sqrt() * (2.0 * PI * v).cos()
    }
}

/// Hum whose k-th harmonic follows `fk(t)` (Hz, on the fundamental's scale), amplitudes `amps`.
fn hum(fs: f64, secs: f64, amps: &[f64], fk: &dyn Fn(usize, f64) -> f64) -> Vec<f64> {
    let n = (fs * secs) as usize;
    let mut phase = vec![0.0; amps.len()];
    (0..n)
        .map(|i| {
            let t = i as f64 / fs;
            let mut v = 0.0;
            for (j, a) in amps.iter().enumerate() {
                let k = (j + 1) as f64;
                phase[j] += 2.0 * PI * k * fk(j + 1, t) / fs;
                v += a * phase[j].sin();
            }
            v
        })
        .collect()
}

/// Two channels sharing `common` plus independent noise, each at `noise` RMS.
fn stereo(common: &[f64], noise: f64, shared: f64, seed: u64) -> Vec<Vec<f32>> {
    let mut r = Rng(seed);
    let n = common.len();
    let room: Vec<f64> = (0..n).map(|_| r.gauss() * noise * shared).collect();
    (0..2)
        .map(|_| {
            (0..n)
                .map(|i| (common[i] + room[i] + r.gauss() * noise) as f32)
                .collect()
        })
        .collect()
}

fn grid_wander(t: f64) -> f64 {
    0.010 * (2.0 * PI * t / 60.0).sin()
}

fn get<'a>(r: &'a Report, sig: &str) -> &'a tsuchi::model::Finding {
    r.findings.iter().find(|f| f.signature == sig).expect(sig)
}

fn run(a: &Audio, claim: Option<&str>) -> Report {
    analyse(a, "synthetic", None, &Config::default(), claim)
}

#[test]
fn a_room_recording_with_wandering_hum_carries_every_imprint() {
    let fs = 8000.0;
    // Room tone near -60 dBFS with hum 20 dB above it.
    let h = hum(fs, 40.0, &[0.002, 0.001, 0.0005], &|_, t| {
        50.0 + grid_wander(t)
    });
    let a = Audio::new(fs, stereo(&h, 0.0001, 1.0, 1));
    let r = run(&a, Some("Germany"));
    let hum = get(&r, "mains_hum");
    assert_eq!(hum.reading, Reading::Present, "{}", hum.detail);
    assert!(hum.detail.contains("50 Hz nominal"), "{}", hum.detail);
    let grid = hum
        .measures
        .iter()
        .find(|m| m.name == "grid frequency")
        .unwrap();
    assert!(
        grid.band.contains(50.0) && grid.band.width() < 0.04,
        "{:?}",
        grid.band
    );
    assert_eq!(get(&r, "noise_floor").reading, Reading::Present);
    assert_eq!(
        get(&r, "spatial_field").reading,
        Reading::Present,
        "{}",
        get(&r, "spatial_field").detail
    );
    assert_eq!(
        get(&r, "bandwidth").reading,
        Reading::Present,
        "{}",
        get(&r, "bandwidth").detail
    );
    assert_eq!(
        r.claim.as_ref().unwrap().claim_status,
        ClaimStatus::Consistent
    );
    assert!(r.areas.iter().any(|x| x.name == "Germany"));
    assert!(r.elements.is_empty(), "{:?}", r.elements);
}

#[test]
fn loud_programme_masks_the_floor() {
    let fs = 8000.0;
    let silence = vec![0.0; (fs * 10.0) as usize];
    let a = Audio::new(fs, stereo(&silence, 0.1, 1.0, 20));
    let f = get(&run(&a, None), "noise_floor").clone();
    assert_eq!(f.reading, Reading::Open, "{}", f.detail);
}

#[test]
fn a_loop_line_spectrum_is_not_hum() {
    // A 1 s pattern repeated: lines at every whole hertz, including 50, 100, 150 Hz.
    let fs = 8000.0;
    let mut r = Rng(21);
    let period: Vec<f64> = (0..fs as usize).map(|_| r.gauss() * 0.05).collect();
    let x: Vec<f64> = (0..(fs * 40.0) as usize)
        .map(|i| period[i % period.len()])
        .collect();
    let a = Audio::new(fs, stereo(&x, 0.0001, 1.0, 22));
    let hum = get(&run(&a, None), "mains_hum").clone();
    assert_eq!(hum.reading, Reading::Absent, "{}", hum.detail);
}

#[test]
fn a_hum_that_never_wanders_is_incoherent() {
    let fs = 8000.0;
    let h = hum(fs, 40.0, &[0.02, 0.01], &|_, _| 50.0);
    let a = Audio::new(fs, stereo(&h, 0.001, 1.0, 2));
    let r = run(&a, None);
    let hum = get(&r, "mains_hum");
    assert_eq!(hum.reading, Reading::Incoherent, "{}", hum.detail);
    assert!(hum.detail.contains("constant to"), "{}", hum.detail);
    assert!(!hum.also_from.is_empty());
    assert!(r.elements.iter().any(|e| e.signature == "mains_hum"));
}

#[test]
fn harmonics_that_move_independently_are_incoherent() {
    let fs = 8000.0;
    let h = hum(fs, 40.0, &[0.02, 0.02], &|k, t| {
        let w = 0.015 * (2.0 * PI * t / 20.0).sin();
        50.0 + if k == 1 { w } else { -w }
    });
    let a = Audio::new(fs, stereo(&h, 0.001, 1.0, 3));
    let hum = get(&run(&a, None), "mains_hum").clone();
    assert_eq!(hum.reading, Reading::Incoherent, "{}", hum.detail);
    assert!(hum.detail.contains("move independently"), "{}", hum.detail);
}

#[test]
fn a_weak_noisy_harmonic_of_one_grid_is_not_incoherent() {
    // Fundamental 6 dB below the second harmonic, both in broadband noise: the
    // fundamental's track is noisy and disagrees by more than 10 mHz RMS, but it follows
    // the same wander.
    let fs = 4000.0;
    let h = hum(fs, 60.0, &[0.01, 0.02], &|_, t| {
        50.0 + 0.020 * (2.0 * PI * t / 50.0).sin()
    });
    let mut r = Rng(9);
    let x: Vec<f32> = h.iter().map(|v| (v + 0.05 * r.gauss()) as f32).collect();
    let a = Audio::new(fs, vec![x]);
    let hum = get(&run(&a, None), "mains_hum").clone();
    assert_eq!(hum.reading, Reading::Present, "{}", hum.detail);
}

#[test]
fn noise_alone_has_no_hum_track() {
    let fs = 8000.0;
    let silence = vec![0.0; (fs * 40.0) as usize];
    for seed in 10..30 {
        let a = Audio::new(fs, stereo(&silence, 0.01, 1.0, seed));
        let hum = get(&run(&a, None), "mains_hum").clone();
        assert_eq!(
            hum.outcome,
            Outcome::NoSignal,
            "seed {seed}: {}",
            hum.detail
        );
        assert_eq!(hum.reading, Reading::Absent);
    }
}

#[test]
fn sixty_hertz_hum_contradicts_a_fifty_hertz_area() {
    let fs = 8000.0;
    let h = hum(fs, 40.0, &[0.02, 0.01], &|_, t| 60.0 + grid_wander(t));
    let a = Audio::new(fs, stereo(&h, 0.001, 1.0, 4));
    let r = run(&a, Some("Germany"));
    let c = r.claim.unwrap();
    assert_eq!(c.claim_status, ClaimStatus::Contradicted, "{}", c.detail);
    assert_eq!(
        run(&a, Some("United States")).claim.unwrap().claim_status,
        ClaimStatus::Consistent
    );
    assert_eq!(
        run(&a, Some("Japan")).claim.unwrap().claim_status,
        ClaimStatus::Consistent
    );
    assert_eq!(
        run(&a, Some("Atlantis")).claim.unwrap().claim_status,
        ClaimStatus::Undecided
    );
}

#[test]
fn digital_silence_inside_the_audio_is_an_absent_floor() {
    let fs = 8000.0;
    let silence = vec![0.0; (fs * 10.0) as usize];
    let mut a = Audio::new(fs, stereo(&silence, 0.001, 1.0, 5));
    for c in a.channels.iter_mut() {
        for v in &mut c[40000..44000] {
            *v = 0.0;
        }
    }
    let f = get(&run(&a, None), "noise_floor").clone();
    assert_eq!(f.reading, Reading::Absent, "{}", f.detail);
    assert!(f.detail.contains("0.500 s"), "{}", f.detail);
    // Leading and trailing silence (encoder padding, fades) does not count.
    let mut b = Audio::new(fs, stereo(&silence, 0.001, 1.0, 6));
    for c in b.channels.iter_mut() {
        c[..4000].iter_mut().for_each(|v| *v = 0.0);
        let n = c.len();
        c[n - 4000..].iter_mut().for_each(|v| *v = 0.0);
    }
    assert_eq!(get(&run(&b, None), "noise_floor").reading, Reading::Present);
}

fn lowpass(x: &[f64], fs: f64, fc: f64) -> Vec<f64> {
    let n = x.len();
    let mut p = FftPlanner::<f64>::new();
    let mut v: Vec<Complex<f64>> = x.iter().map(|&s| Complex::new(s, 0.0)).collect();
    p.plan_fft_forward(n).process(&mut v);
    for (k, c) in v.iter_mut().enumerate() {
        let f = k.min(n - k) as f64 * fs / n as f64;
        if f > fc {
            *c = Complex::new(0.0, 0.0);
        }
    }
    p.plan_fft_inverse(n).process(&mut v);
    v.iter().map(|c| c.re / n as f64).collect()
}

#[test]
fn audio_upsampled_from_24_khz_lacks_the_top_octave() {
    let fs = 48000.0;
    let mut r = Rng(7);
    let x: Vec<f64> = (0..(fs * 4.0) as usize).map(|_| r.gauss() * 0.05).collect();
    let y = lowpass(&x, fs, 12000.0);
    let a = Audio::new(fs, vec![y.iter().map(|&v| v as f32).collect()]);
    let f = get(&run(&a, None), "bandwidth").clone();
    assert_eq!(f.reading, Reading::Absent, "{}", f.detail);
    assert!(f.detail.contains("24000"), "{}", f.detail);
    let edge = f.measures.iter().find(|m| m.name == "edge").unwrap();
    assert!((edge.band.mid() - 12000.0).abs() < 300.0, "{:?}", edge.band);
    // Full-band noise at the same rate has no edge.
    let full = Audio::new(fs, vec![x.iter().map(|&v| v as f32).collect()]);
    assert_eq!(
        get(&run(&full, None), "bandwidth").reading,
        Reading::Present
    );
}

#[test]
fn identical_or_unrelated_channels_are_not_a_stereo_field() {
    let fs = 8000.0;
    let mut r = Rng(8);
    let x: Vec<f32> = (0..(fs * 5.0) as usize)
        .map(|_| (r.gauss() * 0.05) as f32)
        .collect();
    let dual = Audio::new(fs, vec![x.clone(), x.clone()]);
    assert_eq!(
        get(&run(&dual, None), "spatial_field").reading,
        Reading::Absent
    );
    let panned = Audio::new(
        fs,
        vec![
            x.iter().map(|v| v * 0.7).collect(),
            x.iter().map(|v| v * 0.3).collect(),
        ],
    );
    assert_eq!(
        get(&run(&panned, None), "spatial_field").reading,
        Reading::Absent
    );
    let y: Vec<f32> = (0..x.len()).map(|_| (r.gauss() * 0.05) as f32).collect();
    let unrelated = Audio::new(fs, vec![x.clone(), y]);
    assert_eq!(
        get(&run(&unrelated, None), "spatial_field").reading,
        Reading::Incoherent
    );
    let mono = Audio::new(fs, vec![x]);
    assert_eq!(
        get(&run(&mono, None), "spatial_field").outcome,
        Outcome::PreconditionUnmet
    );
}

#[test]
fn a_wav_file_decodes_and_the_report_serialises() {
    let dir = std::env::temp_dir().join(format!("tsuchi-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("hum.wav");
    let fs = 8000u32;
    let h = hum(fs as f64, 12.0, &[0.2], &|_, t| 50.0 + grid_wander(t));
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: fs,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(&path, spec).unwrap();
    let mut r = Rng(9);
    for v in &h {
        w.write_sample(((v + r.gauss() * 0.002) * 32767.0) as i16)
            .unwrap();
    }
    w.finalize().unwrap();
    let a = tsuchi::decode::decode(&path).unwrap();
    assert_eq!(a.rate_hz, 8000.0);
    assert_eq!(a.channels.len(), 1);
    assert!((a.duration_s() - 12.0).abs() < 1e-3);
    let rep = run(&a, None);
    let json = serde_json::to_value(&rep).unwrap();
    assert_eq!(json["findings"].as_array().unwrap().len(), 4);
    assert_eq!(json["findings"][2]["signature"], "mains_hum");
    std::fs::remove_dir_all(&dir).ok();
}
