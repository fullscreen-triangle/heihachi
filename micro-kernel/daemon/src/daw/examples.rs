//! Examples: reference audio the user drops in, annotates, and matches.
//!
//! A project's `examples/` folder holds the files as dropped (WAV, MP3, FLAC,
//! OGG, M4A), a decoded copy of each (`examples/.decoded/<slug>.wav`), and the
//! user's annotations (`examples/<slug>.notes.json`): named regions ("drums",
//! "kick", "the drums alone") and hits (a kick at 0:12.4, a snare at 0:12.9).
//!
//! **Profiles.** A stretch of audio is described by its spectral shape in
//! third-octave bands (relative to its own total, so loudness does not
//! enter), its crest (peak over RMS where it sounds), and its stereo width
//! (side energy over total). A profile of hits looks only at the 120 ms after
//! each hit, which in a full mix is dominated by that hit.
//!
//! **Matching.** Given a reference profile and a part of the session (a
//! track, a bus or the master, over a range of the song), the matcher renders
//! that part alone, profiles it, and proposes inserts: an EQ fitted to the
//! difference of shapes by coordinate descent over the EQ's measured response,
//! a compressor when the reference is less dynamic, and a width change. It
//! then renders the part again with the proposal and reports the distance
//! before and after. It proposes; applying is the user's decision.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::dsp;
use super::render;
use super::session::{CompressorParams, Effect, EqParams, Insert, Session, WidthParams};

/// Third-octave band centres, 25 Hz .. 16 kHz.
pub const BANDS: [f64; 29] = [
    25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0, 500.0, 630.0, 800.0, 1000.0, 1250.0, 1600.0, 2000.0, 2500.0,
    3150.0, 4000.0, 5000.0, 6300.0, 8000.0, 10000.0, 12500.0, 16000.0,
];
/// Seconds after a hit that its profile reads.
const HIT_WINDOW: f64 = 0.12;
const FFT: usize = 8192;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Region {
    pub id: String,
    pub start: f64,
    pub end: f64,
    pub label: String,
    /// The labelled part plays alone here.
    #[serde(default)]
    pub alone: bool,
    #[serde(default)]
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Hit {
    pub t: f64,
    /// kick, snare, hat, or anything the user calls it
    pub label: String,
    /// Suggested by onset detection and not yet kept by the user.
    #[serde(default)]
    pub suggested: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Notes {
    pub name: String,
    /// The file as dropped, in examples/.
    pub original: String,
    pub seconds: f64,
    pub sample_rate: u32,
    pub channels: u16,
    #[serde(default)]
    pub regions: Vec<Region>,
    #[serde(default)]
    pub hits: Vec<Hit>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Example {
    pub slug: String,
    #[serde(flatten)]
    pub notes: Notes,
}

pub fn dir(project: &Path) -> PathBuf {
    project.join("examples")
}

pub fn decoded(project: &Path, slug: &str) -> PathBuf {
    dir(project).join(".decoded").join(format!("{slug}.wav"))
}

fn notes_path(project: &Path, slug: &str) -> PathBuf {
    dir(project).join(format!("{slug}.notes.json"))
}

pub fn safe_slug(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

/// Decode any supported file to interleaved stereo f32 and its rate.
pub fn decode(path: &Path) -> Result<(Vec<f32>, u32, u16), String> {
    use symphonia::core::audio::SampleBuffer;
    use symphonia::core::codecs::{DecoderOptions, CODEC_TYPE_NULL};
    use symphonia::core::errors::Error as SErr;
    use symphonia::core::formats::FormatOptions;
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;
    use symphonia::core::probe::Hint;

    let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let probed = symphonia::default::get_probe()
        .format(&hint, mss, &FormatOptions::default(), &MetadataOptions::default())
        .map_err(|e| format!("not a readable audio file: {e}"))?;
    let mut format = probed.format;
    let track = format.tracks().iter().find(|t| t.codec_params.codec != CODEC_TYPE_NULL).ok_or("no audio track in the file")?;
    let id = track.id;
    let rate = track.codec_params.sample_rate.unwrap_or(44_100);
    let channels = track.codec_params.channels.map_or(2, |c| c.count() as u16);
    let mut decoder = symphonia::default::get_codecs().make(&track.codec_params, &DecoderOptions::default()).map_err(|e| format!("no decoder: {e}"))?;
    let mut out = Vec::new();
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SErr::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(SErr::ResetRequired) => break,
            Err(e) => return Err(format!("reading: {e}")),
        };
        if packet.track_id() != id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(buf) => {
                let spec = *buf.spec();
                let ch = spec.channels.count().max(1);
                let mut sb = SampleBuffer::<f32>::new(buf.capacity() as u64, spec);
                sb.copy_interleaved_ref(buf);
                for frame in sb.samples().chunks(ch) {
                    out.push(frame[0]);
                    out.push(*frame.get(1).unwrap_or(&frame[0]));
                }
            }
            Err(SErr::DecodeError(_)) => continue,
            Err(e) => return Err(format!("decoding: {e}")),
        }
    }
    if out.is_empty() {
        return Err("the file decoded to no audio".into());
    }
    Ok((out, rate, channels))
}

/// Read a decoded example (or any float/int WAV) as interleaved stereo.
pub fn read_stereo(path: &Path) -> Result<(Vec<f32>, u32), String> {
    let mut r = hound::WavReader::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let spec = r.spec();
    let ch = spec.channels.max(1) as usize;
    let raw: Vec<f32> = if spec.sample_format == hound::SampleFormat::Float {
        r.samples::<f32>().map(|s| s.unwrap_or(0.0)).collect()
    } else {
        let scale = 1.0 / (1i64 << (spec.bits_per_sample.max(1) - 1)) as f32;
        r.samples::<i32>().map(|s| s.unwrap_or(0) as f32 * scale).collect()
    };
    let mut out = Vec::with_capacity(raw.len() / ch * 2);
    for f in raw.chunks(ch) {
        out.push(f[0]);
        out.push(*f.get(1).unwrap_or(&f[0]));
    }
    Ok((out, spec.sample_rate))
}

/// Store a dropped file, decode it, and start its notes.
pub fn import(project: &Path, file_name: &str, bytes: &[u8]) -> Result<Example, String> {
    let d = dir(project);
    std::fs::create_dir_all(d.join(".decoded")).map_err(|e| e.to_string())?;
    let p = Path::new(file_name);
    let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("example");
    let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("wav").to_ascii_lowercase();
    let base = super::session::slug(stem);
    let mut slug = base.clone();
    let mut n = 2;
    while notes_path(project, &slug).exists() {
        slug = format!("{base}-{n}");
        n += 1;
    }
    let original = format!("{slug}.{ext}");
    let orig_path = d.join(&original);
    std::fs::write(&orig_path, bytes).map_err(|e| e.to_string())?;
    let (audio, rate, channels) = match decode(&orig_path) {
        Ok(x) => x,
        Err(e) => {
            let _ = std::fs::remove_file(&orig_path);
            return Err(e);
        }
    };
    render::write_wav(&decoded(project, &slug), rate, &audio)?;
    let notes = Notes {
        name: file_name.to_string(),
        original,
        seconds: audio.len() as f64 / 2.0 / rate as f64,
        sample_rate: rate,
        channels,
        regions: Vec::new(),
        hits: Vec::new(),
    };
    save_notes(project, &slug, &notes)?;
    Ok(Example { slug, notes })
}

pub fn save_notes(project: &Path, slug: &str, notes: &Notes) -> Result<(), String> {
    std::fs::write(notes_path(project, slug), serde_json::to_vec_pretty(notes).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
}

pub fn load(project: &Path, slug: &str) -> Option<Example> {
    let notes: Notes = serde_json::from_slice(&std::fs::read(notes_path(project, slug)).ok()?).ok()?;
    Some(Example { slug: slug.to_string(), notes })
}

pub fn list(project: &Path) -> Vec<Example> {
    let mut out: Vec<Example> = std::fs::read_dir(dir(project))
        .map(|rd| {
            rd.flatten()
                .filter_map(|e| e.file_name().to_str().and_then(|n| n.strip_suffix(".notes.json")).map(str::to_string))
                .filter_map(|slug| load(project, &slug))
                .collect()
        })
        .unwrap_or_default();
    out.sort_by(|a, b| a.slug.cmp(&b.slug));
    out
}

pub fn remove(project: &Path, slug: &str) -> Result<(), String> {
    let ex = load(project, slug).ok_or("no such example")?;
    let _ = std::fs::remove_file(dir(project).join(&ex.notes.original));
    let _ = std::fs::remove_file(decoded(project, slug));
    std::fs::remove_file(notes_path(project, slug)).map_err(|e| e.to_string())
}

// ── profiles ──────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Profile {
    /// dB per band relative to the total of 50 Hz .. 12.5 kHz.
    pub bands: Vec<f64>,
    pub rms_db: f64,
    pub peak_db: f64,
    /// Peak over RMS, where it sounds (within 60 dB of its loudest 50 ms).
    pub crest_db: f64,
    /// Side energy over total: 0 mono, 0.5 uncorrelated.
    pub width: f64,
    pub centroid_hz: f64,
    /// Seconds of audio read.
    pub seconds: f64,
}

fn hann(n: usize) -> Vec<f32> {
    (0..n).map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / n.max(2) as f32).cos()).collect()
}

/// Profile interleaved stereo over windows given in seconds.
pub fn profile(audio: &[f32], rate: u32, windows: &[(f64, f64)]) -> Profile {
    use rustfft::num_complex::Complex;
    let fs = rate as f64;
    let frames = audio.len() / 2;
    let mut planner = rustfft::FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(FFT);
    let mut power = vec![0f64; FFT / 2];
    let mut buf = vec![Complex::new(0f32, 0f32); FFT];
    let (mut sq, mut mid, mut side, mut peak, mut n) = (0f64, 0f64, 0f64, 0f32, 0usize);
    let mut blocks: Vec<f64> = Vec::new();
    for &(s, e) in windows {
        let a = ((s * fs).max(0.0) as usize).min(frames);
        let b = ((e * fs).max(0.0) as usize).min(frames);
        if b <= a {
            continue;
        }
        // levels
        let block = (fs * 0.05) as usize;
        let mut k = a;
        while k < b {
            let end = (k + block).min(b);
            let mut bs = 0f64;
            for i in k..end {
                let (l, r) = (audio[2 * i], audio[2 * i + 1]);
                bs += 0.5 * (l as f64 * l as f64 + r as f64 * r as f64);
                peak = peak.max(l.abs()).max(r.abs());
                let m = 0.5 * (l + r) as f64;
                let sd = 0.5 * (l - r) as f64;
                mid += m * m;
                side += sd * sd;
            }
            sq += bs;
            n += end - k;
            blocks.push(bs / (end - k).max(1) as f64);
            k = end;
        }
        // spectrum: Hann frames, half overlapping; a short window is one frame
        let len = b - a;
        let (flen, hop) = if len >= FFT { (FFT, FFT / 2) } else { (len, len) };
        let w = hann(flen);
        let mut f0 = a;
        while f0 + flen <= b {
            for (j, c) in buf.iter_mut().enumerate() {
                let v = if j < flen { 0.5 * (audio[2 * (f0 + j)] + audio[2 * (f0 + j) + 1]) * w[j] } else { 0.0 };
                *c = Complex::new(v, 0.0);
            }
            fft.process(&mut buf);
            for (p, c) in power.iter_mut().zip(&buf) {
                *p += c.norm_sqr() as f64;
            }
            f0 += hop;
        }
    }
    let hz = fs / FFT as f64;
    let mut band = vec![0f64; BANDS.len()];
    let (mut cen, mut tot) = (0f64, 0f64);
    for (i, p) in power.iter().enumerate().skip(1) {
        let f = i as f64 * hz;
        cen += p * f;
        tot += p;
        for (b, c) in BANDS.iter().enumerate() {
            if f >= c * 2f64.powf(-1.0 / 6.0) && f < c * 2f64.powf(1.0 / 6.0) {
                band[b] += p;
            }
        }
    }
    let reference: f64 = BANDS.iter().zip(&band).filter(|(c, _)| **c >= 50.0 && **c <= 12_500.0).map(|(_, p)| p).sum::<f64>().max(1e-30);
    let bands = band.iter().map(|p| 10.0 * (p.max(1e-30) / reference).log10()).collect();
    // crest over the blocks that sound
    let loudest = blocks.iter().cloned().fold(0f64, f64::max);
    let sounding: Vec<f64> = blocks.iter().cloned().filter(|b| *b > loudest * 1e-6).collect();
    let rms_s = (sounding.iter().sum::<f64>() / sounding.len().max(1) as f64).sqrt();
    let peak_db = 20.0 * (peak.max(1e-9) as f64).log10();
    Profile {
        bands,
        rms_db: 10.0 * (sq / n.max(1) as f64).max(1e-30).log10(),
        peak_db,
        crest_db: peak_db - 20.0 * rms_s.max(1e-9).log10(),
        width: side / (mid + side).max(1e-30),
        centroid_hz: cen / tot.max(1e-30),
        seconds: n as f64 / fs,
    }
}

// ── hits ──────────────────────────────────────────────────────────────

/// Onsets between `start` and `end`, each named by the band that rises most
/// against its own usual rise: kick (below 150 Hz), snare (200 Hz .. 3.5 kHz),
/// hat (above 7 kHz). These are suggestions for the user to keep or delete.
pub fn suggest_hits(audio: &[f32], rate: u32, start: f64, end: f64) -> Vec<Hit> {
    use rustfft::num_complex::Complex;
    const N: usize = 1024;
    const HOP: usize = 256;
    let fs = rate as f64;
    let frames = audio.len() / 2;
    let a = ((start * fs).max(0.0) as usize).min(frames);
    let b = ((end * fs).max(0.0) as usize).min(frames);
    if b < a + N * 2 {
        return Vec::new();
    }
    let mut planner = rustfft::FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(N);
    let w = hann(N);
    let hz = fs / N as f64;
    let edges = [(30.0, 150.0), (200.0, 3500.0), (7000.0, 16000.0)];
    let mut energy: Vec<[f64; 3]> = Vec::new();
    let mut buf = vec![Complex::new(0f32, 0f32); N];
    let mut f0 = a;
    while f0 + N <= b {
        for (j, c) in buf.iter_mut().enumerate() {
            *c = Complex::new(0.5 * (audio[2 * (f0 + j)] + audio[2 * (f0 + j) + 1]) * w[j], 0.0);
        }
        fft.process(&mut buf);
        let mut e = [0f64; 3];
        for (i, c) in buf.iter().enumerate().take(N / 2).skip(1) {
            let f = i as f64 * hz;
            for (k, (lo, hi)) in edges.iter().enumerate() {
                if f >= *lo && f < *hi {
                    e[k] += c.norm_sqr() as f64;
                }
            }
        }
        energy.push(e);
        f0 += HOP;
    }
    // rectified rise of log energy, per band, each in units of its own spread
    let m = energy.len();
    let mut flux = vec![[0f64; 3]; m];
    for t in 1..m {
        for k in 0..3 {
            let d = (energy[t][k] + 1e-12).log10() - (energy[t - 1][k] + 1e-12).log10();
            flux[t][k] = d.max(0.0);
        }
    }
    let mut scale = [1f64; 3];
    for (k, sc) in scale.iter_mut().enumerate() {
        let mean = flux.iter().map(|f| f[k]).sum::<f64>() / m as f64;
        let sd = (flux.iter().map(|f| (f[k] - mean).powi(2)).sum::<f64>() / m as f64).sqrt();
        *sc = (mean + sd).max(1e-6);
    }
    // one onset curve: the bands' rises together, each band counted only
    // where it sounds (within 40 dB of its loudest frame)
    let peak: Vec<f64> = (0..3).map(|k| energy.iter().map(|e| e[k]).fold(1e-30f64, f64::max)).collect();
    let loud: Vec<f64> = peak.iter().map(|p| p * 1e-4).collect();
    let norm = |t: usize, k: usize| if energy[t][k] >= loud[k] { flux[t][k] / scale[k] } else { 0.0 };
    let novelty: Vec<f64> = (0..m).map(|t| (0..3).map(|k| norm(t, k)).sum()).collect();
    let mean = novelty.iter().sum::<f64>() / m as f64;
    let sd = (novelty.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / m as f64).sqrt();
    let names = ["kick", "snare", "hat"];
    let spacing = (0.05 * fs / HOP as f64).max(1.0) as usize;
    let mut out = Vec::new();
    let mut last: Option<usize> = None;
    for t in 2..m.saturating_sub(2) {
        let v = novelty[t];
        if v <= mean + 1.5 * sd || !(t - 2..=t + 2).all(|u| novelty[u] <= v) {
            continue;
        }
        if last.is_some_and(|l| t - l < spacing) {
            continue;
        }
        last = Some(t);
        // named by how close each band comes to its loudest just after the
        // onset: a kick brings the lows near their peak, a snare the mids;
        // anything else that rises is a hat (or, failing that, the band
        // that rose most)
        let near = |k: usize| {
            let lvl = (t..(t + 5).min(m)).map(|u| energy[u][k]).fold(0f64, f64::max);
            10.0 * (lvl / peak[k]).max(1e-30).log10()
        };
        let k = if near(0) >= -12.0 && flux[t][0] > 0.1 {
            0
        } else if near(1) >= -9.0 {
            1
        } else if near(2) >= -20.0 {
            2
        } else {
            (0..3).max_by(|&x, &y| norm(t, x).total_cmp(&norm(t, y))).unwrap_or(1)
        };
        out.push(Hit { t: (a + t * HOP) as f64 / fs, label: names[k].into(), suggested: true });
    }
    out.sort_by(|x, y| x.t.total_cmp(&y.t));
    out
}

/// The windows a profile of `label` hits reads.
pub fn hit_windows(hits: &[Hit], label: &str, within: Option<(f64, f64)>) -> Vec<(f64, f64)> {
    hits.iter()
        .filter(|h| h.label == label && within.map_or(true, |(a, b)| h.t >= a && h.t < b))
        .map(|h| (h.t, h.t + HIT_WINDOW))
        .collect()
}

// ── matching ──────────────────────────────────────────────────────────

/// Distance between two shapes: RMS of the band differences, over the bands
/// either one sounds in (40 Hz .. 12.5 kHz, within 50 dB of its total).
pub fn distance(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0;
    let mut n = 0.0;
    for (i, c) in BANDS.iter().enumerate() {
        if *c < 40.0 || *c > 12_500.0 || (a[i] < -50.0 && b[i] < -50.0) {
            continue;
        }
        s += (a[i] - b[i]).powi(2);
        n += 1.0;
    }
    (s / f64::max(n, 1.0)).sqrt()
}

/// The EQ's magnitude per band, in dB, measured with an impulse.
fn eq_response(p: &EqParams, rate: u32) -> Vec<f64> {
    use rustfft::num_complex::Complex;
    const N: usize = 16384;
    let mut proc = dsp::build(&Effect::Eq(p.clone()), rate, 120.0);
    let mut l = vec![0f32; N];
    let mut r = vec![0f32; N];
    l[0] = 1.0;
    r[0] = 1.0;
    proc.process(&mut l, &mut r);
    let mut buf: Vec<Complex<f32>> = l.iter().map(|v| Complex::new(*v, 0.0)).collect();
    rustfft::FftPlanner::<f32>::new().plan_fft_forward(N).process(&mut buf);
    let hz = rate as f64 / N as f64;
    BANDS
        .iter()
        .map(|c| {
            let (lo, hi) = (c * 2f64.powf(-1.0 / 6.0), c * 2f64.powf(1.0 / 6.0));
            let (mut s, mut n) = (0f64, 0f64);
            for (i, x) in buf.iter().enumerate().take(N / 2).skip(1) {
                let f = i as f64 * hz;
                if f >= lo && f < hi {
                    s += x.norm_sqr() as f64;
                    n += 1.0;
                }
            }
            10.0 * (s / n.max(1.0)).max(1e-30).log10()
        })
        .collect()
}

/// How the EQ would leave `ours` against `reference`: the cost and the shape.
fn eq_cost(ours: &[f64], reference: &[f64], p: &EqParams, rate: u32) -> (f64, Vec<f64>) {
    let h = eq_response(p, rate);
    // the shape after the EQ, renormalised to its own total
    let lin: Vec<f64> = ours.iter().zip(&h).map(|(o, g)| 10f64.powf((o + g) / 10.0)).collect();
    let total: f64 = BANDS.iter().zip(&lin).filter(|(c, _)| **c >= 50.0 && **c <= 12_500.0).map(|(_, v)| v).sum::<f64>().max(1e-30);
    let after: Vec<f64> = lin.iter().map(|v| 10.0 * (v / total).max(1e-30).log10()).collect();
    let d = distance(reference, &after);
    let penalty = 0.002 * (p.low_db.powi(2) + p.mid_db.powi(2) + p.high_db.powi(2));
    (d * d + penalty, after)
}

/// Fit an EQ that moves `ours` toward `reference`.
pub fn fit_eq(ours: &[f64], reference: &[f64], rate: u32) -> EqParams {
    let mut p = EqParams { low_hz: 100.0, mid_hz: 1000.0, mid_q: 1.0, high_hz: 6000.0, ..Default::default() };
    let mut best = eq_cost(ours, reference, &p, rate).0;
    let try_set = |p: &mut EqParams, best: &mut f64, f: &dyn Fn(&mut EqParams)| {
        let mut q = p.clone();
        f(&mut q);
        let c = eq_cost(ours, reference, &q, rate).0;
        if c + 1e-9 < *best {
            *best = c;
            *p = q;
        }
    };
    for _ in 0..4 {
        for hp in [0.0, 30.0, 45.0, 70.0] {
            try_set(&mut p, &mut best, &move |q: &mut EqParams| q.hp_hz = hp);
        }
        for hz in [60.0, 100.0, 150.0] {
            try_set(&mut p, &mut best, &move |q: &mut EqParams| q.low_hz = hz);
        }
        for db in -12..=12 {
            try_set(&mut p, &mut best, &move |q: &mut EqParams| q.low_db = db as f64);
        }
        for hz in [3500.0, 6000.0, 9000.0] {
            try_set(&mut p, &mut best, &move |q: &mut EqParams| q.high_hz = hz);
        }
        for db in -12..=12 {
            try_set(&mut p, &mut best, &move |q: &mut EqParams| q.high_db = db as f64);
        }
        for hz in BANDS.iter().copied().filter(|c| (160.0..=6300.0).contains(c)) {
            try_set(&mut p, &mut best, &move |q: &mut EqParams| q.mid_hz = hz);
        }
        for db in -10..=10 {
            try_set(&mut p, &mut best, &move |q: &mut EqParams| q.mid_db = db as f64);
        }
        for qv in [0.7, 1.4, 2.5] {
            try_set(&mut p, &mut best, &move |q: &mut EqParams| q.mid_q = qv);
        }
    }
    p
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Proposal {
    /// Patch operations, as /api/app/session/patch takes them.
    pub ops: Vec<serde_json::Value>,
    pub inserts: Vec<Insert>,
    pub notes: Vec<String>,
}

/// Propose inserts for `target` from the two profiles.
pub fn propose(target: &str, ours: &Profile, reference: &Profile, rate: u32) -> Proposal {
    let mut inserts = Vec::new();
    let mut notes = Vec::new();
    let eq = fit_eq(&ours.bands, &reference.bands, rate);
    let moved = eq.hp_hz > 0.0 || eq.low_db.abs() >= 1.0 || eq.mid_db.abs() >= 1.0 || eq.high_db.abs() >= 1.0;
    if moved {
        inserts.push(Insert { effect: Effect::Eq(eq), bypass: false });
    } else {
        notes.push("the spectral shapes already agree to within the EQ's 1 dB steps".into());
    }
    let crest = ours.crest_db - reference.crest_db;
    if crest > 2.0 {
        let ratio: f64 = 4.0;
        let reduction = crest;
        let threshold = ours.peak_db - reduction / (1.0 - 1.0 / ratio);
        inserts.push(Insert {
            effect: Effect::Compressor(CompressorParams {
                threshold_db: (threshold * 10.0).round() / 10.0,
                ratio,
                attack_ms: 15.0,
                release_ms: 120.0,
                makeup_db: ((reduction * 0.5) * 10.0).round() / 10.0,
                ..Default::default()
            }),
            bypass: false,
        });
        notes.push(format!("the reference is {crest:.1} dB less dynamic (crest {:.1} vs {:.1} dB): a compressor takes about that off the peaks", reference.crest_db, ours.crest_db));
    } else if crest < -2.0 {
        notes.push(format!(
            "the reference is {:.1} dB more dynamic (crest {:.1} vs {:.1} dB); this studio has no transient shaper, so loosen any compression on the target instead",
            -crest, reference.crest_db, ours.crest_db
        ));
    }
    if reference.width < 0.01 {
        notes.push("the reference is mono, so its width says nothing about stereo placement; width is left as it is".into());
    } else if ours.width < 0.01 {
        if reference.width > 0.05 {
            notes.push(format!("the target is mono, so a width change cannot widen it; the reference's width is {:.2}", reference.width));
        }
    } else {
        let w = (reference.width / ours.width).sqrt().clamp(0.0, 2.0);
        if (w - 1.0).abs() > 0.15 {
            inserts.push(Insert { effect: Effect::Width(WidthParams { width: (w * 100.0).round() / 100.0, mono_below_hz: if reference.width < ours.width { 120.0 } else { 0.0 } }), bypass: false });
        }
    }
    let ops = inserts.iter().map(|i| serde_json::json!({ "op": "insert", "target": target, "effect": i })).collect();
    Proposal { ops, inserts, notes }
}

/// The session with `target` alone (solo), or the whole mix for the master.
pub fn alone(session: &Session, target: &str) -> Result<Session, String> {
    let mut s = session.clone();
    if let Some(id) = target.strip_prefix("track:") {
        s.tracks.iter_mut().find(|t| t.id == id).ok_or(format!("no track {id}"))?.strip.solo = true;
    } else if let Some(id) = target.strip_prefix("bus:") {
        s.buses.iter_mut().find(|b| b.id == id).ok_or(format!("no bus {id}"))?.strip.solo = true;
    } else if target != "master" {
        return Err(format!("{target}: a target is track:<id>, bus:<id> or master"));
    }
    Ok(s)
}

/// The session with the proposal's inserts added to `target`.
pub fn with_inserts(session: &Session, target: &str, inserts: &[Insert]) -> Session {
    let mut s = session.clone();
    let strip = if let Some(id) = target.strip_prefix("track:") {
        s.tracks.iter_mut().find(|t| t.id == id).map(|t| &mut t.strip)
    } else if let Some(id) = target.strip_prefix("bus:") {
        s.buses.iter_mut().find(|b| b.id == id).map(|b| &mut b.strip)
    } else {
        Some(&mut s.master)
    };
    if let Some(st) = strip {
        st.inserts.extend(inserts.iter().cloned());
    }
    s
}

/// Render part of the session from `start` to `end` seconds, with a 1 s
/// pre-roll, as interleaved stereo.
pub fn render_part(session: &Session, start: f64, end: f64) -> Result<Vec<f32>, String> {
    let fs = session.sample_rate as f64;
    render::render_range(session, (start * fs) as u64, (end * fs) as u64, fs as u64).map(|(a, _)| a)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(seed: &mut u64) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed % 20_000) as f32 / 10_000.0 - 1.0
    }

    #[test]
    fn an_eq_fit_undoes_a_known_eq() {
        // white noise, and the same noise through a +6 dB low shelf and a -6 dB high shelf
        let rate = 44_100;
        let mut seed = 0x2545F4914F6CDD1Du64;
        let n = rate as usize * 4;
        let mut l: Vec<f32> = (0..n).map(|_| 0.2 * noise(&mut seed)).collect();
        let mut r = l.clone();
        let dry: Vec<f32> = l.iter().flat_map(|v| [*v, *v]).collect();
        let shaped = EqParams { low_hz: 100.0, low_db: 6.0, high_hz: 6000.0, high_db: -6.0, ..Default::default() };
        dsp::build(&Effect::Eq(shaped), rate, 120.0).process(&mut l, &mut r);
        let wet: Vec<f32> = l.iter().zip(&r).flat_map(|(a, b)| [*a, *b]).collect();
        let reference = profile(&wet, rate, &[(0.5, 4.0)]);
        let ours = profile(&dry, rate, &[(0.5, 4.0)]);
        let before = distance(&ours.bands, &reference.bands);
        let fit = fit_eq(&ours.bands, &reference.bands, rate);
        let (_, after_shape) = eq_cost(&ours.bands, &reference.bands, &fit, rate);
        let after = distance(&after_shape, &reference.bands);
        assert!(before > 2.0, "before {before}");
        assert!(after < before * 0.35, "before {before}, after {after}, fit {fit:?}");
        assert!(fit.low_db > 2.0 && fit.high_db < -2.0, "{fit:?}");
    }

    #[test]
    fn hits_are_found_where_they_are() {
        // a low thump every 0.5 s and a bright click every 0.5 s offset by 0.25 s
        let rate = 44_100u32;
        let n = rate as usize * 3;
        let mut a = vec![0f32; n * 2];
        let mut seed = 7u64;
        for k in 0..6 {
            let t0 = (k as f64 * 0.5 * rate as f64) as usize + 2000;
            for i in 0..4000 {
                let v = (2.0 * std::f32::consts::PI * 55.0 * i as f32 / rate as f32).sin() * (-(i as f32) / 1500.0).exp() * 0.8;
                a[2 * (t0 + i)] += v;
                a[2 * (t0 + i) + 1] += v;
            }
            let t1 = t0 + (0.25 * rate as f64) as usize;
            // a short burst of noise: broadband, so not a kick
            for i in 0..600 {
                let v = noise(&mut seed) * (-(i as f32) / 150.0).exp() * 0.3;
                a[2 * (t1 + i)] += v;
                a[2 * (t1 + i) + 1] += v;
            }
        }
        let hits = suggest_hits(&a, rate, 0.0, 3.0);
        let kicks = hits.iter().filter(|h| h.label == "kick").count();
        assert!((5..=7).contains(&kicks), "{hits:?}");
        assert!(hits.iter().any(|h| h.label != "kick"), "{hits:?}");
    }
}
