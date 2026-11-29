//! Programme loudness, per ITU-R BS.1770-4 and EBU Tech 3341/3342.
//!
//! Picture delivery is specified in these units and no others: integrated
//! loudness in LUFS, true peak in dBTP, loudness range in LU. A broadcaster
//! or platform states its spec as a band around them, which is exactly the
//! shape of a `.sgn` target -- so they have to be measurable here before
//! any delivery target can mean anything.
//!
//! The meter streams. Memory is constant in the length of the input: it
//! keeps one energy value per 100 ms segment and a short history per
//! channel for the true-peak interpolator, so an hour-long episode mix is
//! measured in a few hundred kilobytes rather than several gigabytes.
//!
//! Mono follows BS.1770 literally: one channel at weight 1.0. A mono read
//! therefore measures 3 LU below the same read placed dual-mono in a stereo
//! mix. That is the standard's convention, not an error, and it matters for
//! narration, which is usually recorded mono.

/// Samples per 100 ms segment. Blocks (400 ms) and short-term windows (3 s)
/// are whole numbers of segments, which is what lets the meter stream.
const SEGMENTS_PER_BLOCK: usize = 4;
const SEGMENTS_PER_SHORT_TERM: usize = 30;

const ABSOLUTE_GATE_LUFS: f64 = -70.0;
const RELATIVE_GATE_LU: f64 = -10.0;
const RANGE_RELATIVE_GATE_LU: f64 = -20.0;

/// Taps per polyphase branch of the true-peak interpolator, and the Kaiser
/// window's shape. 24 taps at beta 6 keeps the passband flat to about
/// 0.42 fs -- above 20 kHz at 48 kHz -- which the 12-tap filter commonly
/// used in meters does not.
const TRUE_PEAK_TAPS: usize = 24;
const KAISER_BETA: f64 = 6.0;

/// What the meter found. Levels are `None` where the programme gave the
/// meter nothing to gate: silence, or less than one block of audio.
#[derive(Debug, Clone)]
pub struct Report {
    /// Gated integrated loudness, LUFS.
    pub integrated: Option<f64>,
    /// Highest 400 ms block, LUFS.
    pub momentary_max: Option<f64>,
    /// Highest 3 s window, LUFS.
    pub short_term_max: Option<f64>,
    /// EBU Tech 3342 loudness range, LU.
    pub range: Option<f64>,
    /// The 10th-percentile short-term level the range was taken from, LUFS.
    /// The range's resolution is set at its quieter end.
    pub range_low: Option<f64>,
    /// Oversampled peak across all channels, linear full scale.
    pub true_peak: f64,
    /// The oversampling factor the true peak was measured at.
    pub oversampling: usize,
}

impl Report {
    /// Worst-case under-read of the oversampled peak, in dB.
    ///
    /// A full-scale sine at Nyquist, sampled at the least favourable phase,
    /// is read by an L-times oversampled meter at `cos(pi / 2L)` of its true
    /// amplitude: 0.688 dB at 4x, 3.01 dB at 2x, and without bound at 1x,
    /// where the samples can all fall on zero crossings. This is the true
    /// peak's resolution, and it is set by the instrument.
    pub fn true_peak_under_read_db(&self) -> f64 {
        let l = self.oversampling.max(1) as f64;
        -20.0 * (std::f64::consts::PI / (2.0 * l)).cos().log10()
    }
}

/// Direct-form I biquad in f64. The K-weighting is two of these per channel.
#[derive(Debug, Clone, Copy)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    x1: f64,
    x2: f64,
    y1: f64,
    y2: f64,
}

impl Biquad {
    fn new(b0: f64, b1: f64, b2: f64, a1: f64, a2: f64) -> Self {
        Self { b0, b1, b2, a1, a2, x1: 0.0, x2: 0.0, y1: 0.0, y2: 0.0 }
    }

    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2
            - self.a1 * self.y1
            - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

/// The BS.1770 K-weighting at any sample rate: the high shelf (stage 1)
/// and the RLB high-pass (stage 2), derived from their analog prototypes by
/// the bilinear transform. At 48 kHz these reproduce the coefficients
/// printed in the recommendation.
fn k_weighting(rate: u32) -> [Biquad; 2] {
    let fs = rate as f64;

    let (f0, gain_db, q) = (1681.974450955533, 3.999843853973347, 0.7071752369554196);
    let k = (std::f64::consts::PI * f0 / fs).tan();
    let vh = 10f64.powf(gain_db / 20.0);
    let vb = vh.powf(0.4996667741545416);
    let a0 = 1.0 + k / q + k * k;
    let shelf = Biquad::new(
        (vh + vb * k / q + k * k) / a0,
        2.0 * (k * k - vh) / a0,
        (vh - vb * k / q + k * k) / a0,
        2.0 * (k * k - 1.0) / a0,
        (1.0 - k / q + k * k) / a0,
    );

    let (f0, q) = (38.13547087602444, 0.5003270373238773);
    let k = (std::f64::consts::PI * f0 / fs).tan();
    let a0 = 1.0 + k / q + k * k;
    let highpass = Biquad::new(
        1.0,
        -2.0,
        1.0,
        2.0 * (k * k - 1.0) / a0,
        (1.0 - k / q + k * k) / a0,
    );

    [shelf, highpass]
}

/// BS.1770 channel weights by channel count. Surrounds carry 1.41 (+1.5 dB)
/// and the LFE is excluded. Layouts are assumed in SMPTE order
/// (L R C LFE Ls Rs); an unrecognised count is weighted evenly.
fn channel_weights(channels: usize) -> Vec<f64> {
    match channels {
        5 => vec![1.0, 1.0, 1.0, 1.41, 1.41],
        6 => vec![1.0, 1.0, 1.0, 0.0, 1.41, 1.41],
        n => vec![1.0; n.max(1)],
    }
}

/// Zeroth-order modified Bessel function, for the Kaiser window.
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let half = x / 2.0;
    for k in 1..64 {
        term *= half / k as f64;
        let t2 = term * term;
        sum += t2;
        if t2 < sum * 1e-16 {
            break;
        }
    }
    sum
}

/// Polyphase interpolator for the true peak (BS.1770-4 Annex 2).
struct TruePeak {
    factor: usize,
    /// One coefficient row per interpolated phase (1..factor), stored
    /// oldest-sample-first so each output is a plain dot product.
    phases: Vec<[f64; TRUE_PEAK_TAPS]>,
    /// Per channel, a doubled ring buffer: every sample is written twice,
    /// `TRUE_PEAK_TAPS` apart, so the latest window is always contiguous.
    history: Vec<[f64; 2 * TRUE_PEAK_TAPS]>,
    pos: usize,
    peak: f64,
}

impl TruePeak {
    fn new(rate: u32, channels: usize) -> Self {
        // 4x below 96 kHz, as the recommendation asks, and never less than
        // 2x: a meter that does not oversample at all has an unbounded
        // worst-case under-read, so it could state no floor.
        let factor = match rate {
            0..=95_999 => 4,
            _ => 2,
        };
        let half = (TRUE_PEAK_TAPS / 2) as f64;
        let i0_beta = bessel_i0(KAISER_BETA);
        let phases = (1..factor)
            .map(|p| {
                // The interpolated point sits p/L of a sample after the
                // sample `half` positions back. Coefficient j multiplies the
                // j-th oldest sample in the window.
                let mut row = [0.0; TRUE_PEAK_TAPS];
                for (j, c) in row.iter_mut().enumerate() {
                    let k = (TRUE_PEAK_TAPS - 1 - j) as f64; // age of the sample
                    let x = k - half + p as f64 / factor as f64;
                    let sinc = if x.abs() < 1e-12 {
                        1.0
                    } else {
                        (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
                    };
                    let r = (x / half).clamp(-1.0, 1.0);
                    let window = bessel_i0(KAISER_BETA * (1.0 - r * r).sqrt()) / i0_beta;
                    *c = sinc * window;
                }
                // unity gain at DC, so a constant is read as itself
                let sum: f64 = row.iter().sum();
                for c in row.iter_mut() {
                    *c /= sum;
                }
                row
            })
            .collect();
        Self {
            factor,
            phases,
            history: vec![[0.0; 2 * TRUE_PEAK_TAPS]; channels],
            pos: 0,
            peak: 0.0,
        }
    }

    fn push(&mut self, frame: &[f64]) {
        let pos = self.pos;
        for (ch, &x) in frame.iter().enumerate() {
            self.peak = self.peak.max(x.abs());
            let buf = &mut self.history[ch];
            buf[pos] = x;
            buf[pos + TRUE_PEAK_TAPS] = x;
            let window = &buf[pos + 1..pos + 1 + TRUE_PEAK_TAPS];
            for row in &self.phases {
                let y: f64 = row.iter().zip(window).map(|(c, s)| c * s).sum();
                self.peak = self.peak.max(y.abs());
            }
        }
        self.pos = (pos + 1) % TRUE_PEAK_TAPS;
    }

    /// Run the tail out, so the last samples are interpolated against the
    /// silence that follows the file.
    fn flush(&mut self, channels: usize) {
        let zeros = vec![0.0; channels];
        for _ in 0..TRUE_PEAK_TAPS {
            self.push(&zeros);
        }
    }
}

/// A streaming loudness meter. Push interleaved frames, then `finish`.
pub struct Meter {
    channels: usize,
    filters: Vec<[Biquad; 2]>,
    weights: Vec<f64>,
    step: usize,
    in_segment: usize,
    segment_energy: f64,
    /// Channel-weighted K-filtered energy of each complete 100 ms segment.
    segments: Vec<f64>,
    true_peak: TruePeak,
}

impl Meter {
    pub fn new(rate: u32, channels: usize) -> Self {
        let channels = channels.max(1);
        Self {
            channels,
            filters: vec![k_weighting(rate); channels],
            weights: channel_weights(channels),
            step: ((rate as f64) / 10.0).round().max(1.0) as usize,
            in_segment: 0,
            segment_energy: 0.0,
            segments: Vec::new(),
            true_peak: TruePeak::new(rate, channels),
        }
    }

    pub fn push(&mut self, frame: &[f64]) {
        let mut energy = 0.0;
        for ((x, filters), w) in frame.iter().zip(&mut self.filters).zip(&self.weights) {
            let shelved = filters[0].process(*x);
            let y = filters[1].process(shelved);
            energy += w * y * y;
        }
        self.segment_energy += energy;
        self.in_segment += 1;
        if self.in_segment == self.step {
            self.segments.push(self.segment_energy);
            self.segment_energy = 0.0;
            self.in_segment = 0;
        }
        self.true_peak.push(frame);
    }

    pub fn finish(mut self) -> Report {
        self.true_peak.flush(self.channels);

        let blocks = self.window_powers(SEGMENTS_PER_BLOCK);
        let short_term = self.window_powers(SEGMENTS_PER_SHORT_TERM);

        let (range, range_low) = match loudness_range(&short_term) {
            Some((range, low)) => (Some(range), Some(low)),
            None => (None, None),
        };

        Report {
            integrated: gated_mean(&blocks, RELATIVE_GATE_LU).map(lufs),
            momentary_max: max_level(&blocks),
            short_term_max: max_level(&short_term),
            range,
            range_low,
            true_peak: self.true_peak.peak,
            oversampling: self.true_peak.factor,
        }
    }

    /// Momentary and short-term loudness every 100 ms, in LUFS, aligned so
    /// entry `i` is the window ending at segment `i`. Entries before a full
    /// window exists, and silent windows, are `None`. Call before `finish`.
    pub fn series(&self) -> (Vec<Option<f64>>, Vec<Option<f64>>) {
        let align = |len: usize| {
            let powers = self.window_powers(len);
            let mut out = vec![None; self.segments.len()];
            for (k, p) in powers.into_iter().enumerate() {
                let l = lufs(p);
                out[k + len - 1] = l.is_finite().then_some(l);
            }
            out
        };
        (align(SEGMENTS_PER_BLOCK), align(SEGMENTS_PER_SHORT_TERM))
    }

    /// Mean-square power of every window of `len` segments, advancing one
    /// segment (100 ms) at a time: 75 % overlap for blocks, as BS.1770
    /// specifies, and a 10 Hz update for short-term, as Tech 3342 asks.
    fn window_powers(&self, len: usize) -> Vec<f64> {
        if self.segments.len() < len {
            return Vec::new();
        }
        let samples = (len * self.step) as f64;
        let mut sum: f64 = self.segments[..len].iter().sum();
        let mut out = Vec::with_capacity(self.segments.len() - len + 1);
        out.push(sum / samples);
        for i in len..self.segments.len() {
            sum += self.segments[i] - self.segments[i - len];
            out.push(sum.max(0.0) / samples);
        }
        out
    }
}

fn lufs(power: f64) -> f64 {
    if power > 0.0 {
        -0.691 + 10.0 * power.log10()
    } else {
        f64::NEG_INFINITY
    }
}

fn max_level(powers: &[f64]) -> Option<f64> {
    powers
        .iter()
        .copied()
        .fold(None, |m: Option<f64>, p| Some(m.map_or(p, |m| m.max(p))))
        .map(lufs)
        .filter(|l| l.is_finite())
}

/// The two-stage gate: drop windows below the absolute gate, then drop
/// those more than `relative` LU below the mean of what survived. Returns
/// the mean power of what remains.
fn gated_mean(powers: &[f64], relative: f64) -> Option<f64> {
    let above: Vec<f64> = powers
        .iter()
        .copied()
        .filter(|&p| lufs(p) > ABSOLUTE_GATE_LUFS)
        .collect();
    if above.is_empty() {
        return None;
    }
    let threshold = lufs(above.iter().sum::<f64>() / above.len() as f64) + relative;
    let gated: Vec<f64> = above.into_iter().filter(|&p| lufs(p) > threshold).collect();
    if gated.is_empty() {
        return None;
    }
    Some(gated.iter().sum::<f64>() / gated.len() as f64)
}

/// EBU Tech 3342: gate the short-term levels (absolute -70, relative -20),
/// then take the spread between the 10th and 95th percentiles. Returns the
/// range and the 10th-percentile level it was measured from.
fn loudness_range(short_term: &[f64]) -> Option<(f64, f64)> {
    let above: Vec<f64> = short_term
        .iter()
        .copied()
        .filter(|&p| lufs(p) > ABSOLUTE_GATE_LUFS)
        .collect();
    if above.is_empty() {
        return None;
    }
    let threshold =
        lufs(above.iter().sum::<f64>() / above.len() as f64) + RANGE_RELATIVE_GATE_LU;
    let mut levels: Vec<f64> = above
        .into_iter()
        .map(lufs)
        .filter(|&l| l > threshold)
        .collect();
    if levels.is_empty() {
        return None;
    }
    levels.sort_by(|a, b| a.total_cmp(b));
    let at = |p: f64| levels[((levels.len() - 1) as f64 * p + 0.5) as usize];
    let (low, high) = (at(0.10), at(0.95));
    Some((high - low, low))
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 48_000;

    /// Push `seconds` of a sine, identical in every channel.
    fn sine(meter: &mut Meter, channels: usize, freq: f64, dbfs: f64, seconds: f64, phase: f64) {
        let amp = 10f64.powf(dbfs / 20.0);
        let n = (seconds * RATE as f64) as usize;
        let mut frame = vec![0.0; channels];
        for i in 0..n {
            let t = i as f64 / RATE as f64;
            let s = amp * (2.0 * std::f64::consts::PI * freq * t + phase).sin();
            frame.iter_mut().for_each(|x| *x = s);
            meter.push(&frame);
        }
    }

    /// A sine with 20 ms raised-cosine fades. An abrupt start or stop is a
    /// step, and a reconstruction filter genuinely rings above full scale at
    /// a step -- the true peak of such a file really is higher. The fades
    /// keep these tests about the tone rather than about its edges.
    fn faded_sine(meter: &mut Meter, channels: usize, freq: f64, dbfs: f64, seconds: f64, phase: f64) {
        let amp = 10f64.powf(dbfs / 20.0);
        let n = (seconds * RATE as f64) as usize;
        let fade = (0.02 * RATE as f64) as usize;
        let mut frame = vec![0.0; channels];
        for i in 0..n {
            let t = i as f64 / RATE as f64;
            let edge = i.min(n - 1 - i);
            let g = if edge < fade {
                0.5 - 0.5 * (std::f64::consts::PI * edge as f64 / fade as f64).cos()
            } else {
                1.0
            };
            let s = g * amp * (2.0 * std::f64::consts::PI * freq * t + phase).sin();
            frame.iter_mut().for_each(|x| *x = s);
            meter.push(&frame);
        }
    }

    // EBU Tech 3341, case 1: stereo 1 kHz at -23 dBFS reads -23.0 LUFS.
    #[test]
    fn tech3341_sine_at_minus_23() {
        let mut m = Meter::new(RATE, 2);
        sine(&mut m, 2, 1000.0, -23.0, 20.0, 0.0);
        let r = m.finish();
        let i = r.integrated.unwrap();
        assert!((i + 23.0).abs() < 0.1, "integrated {i}");
        let st = r.short_term_max.unwrap();
        assert!((st + 23.0).abs() < 0.1, "short-term max {st}");
    }

    // Case 2: the same at -33 dBFS.
    #[test]
    fn tech3341_sine_at_minus_33() {
        let mut m = Meter::new(RATE, 2);
        sine(&mut m, 2, 1000.0, -33.0, 20.0, 0.0);
        let i = m.finish().integrated.unwrap();
        assert!((i + 33.0).abs() < 0.1, "integrated {i}");
    }

    // Case 3: -36 / -23 / -36 dBFS for 10 / 60 / 10 s. The quiet ends fall
    // under the relative gate, so the programme still reads -23.0.
    #[test]
    fn tech3341_relative_gate() {
        let mut m = Meter::new(RATE, 2);
        sine(&mut m, 2, 1000.0, -36.0, 10.0, 0.0);
        sine(&mut m, 2, 1000.0, -23.0, 60.0, 0.0);
        sine(&mut m, 2, 1000.0, -36.0, 10.0, 0.0);
        let i = m.finish().integrated.unwrap();
        assert!((i + 23.0).abs() < 0.1, "integrated {i}");
    }

    // EBU Tech 3342, case 1: 20 s at -20 dBFS then 20 s at -30 dBFS is a
    // loudness range of 10 LU.
    #[test]
    fn tech3342_range_of_ten() {
        let mut m = Meter::new(RATE, 2);
        sine(&mut m, 2, 1000.0, -20.0, 20.0, 0.0);
        sine(&mut m, 2, 1000.0, -30.0, 20.0, 0.0);
        let lra = m.finish().range.unwrap();
        assert!((lra - 10.0).abs() < 1.0, "range {lra}");
    }

    // Mono is one channel at weight 1.0, so it reads 3 LU below stereo.
    #[test]
    fn mono_reads_three_below_stereo() {
        let mut m = Meter::new(RATE, 1);
        sine(&mut m, 1, 1000.0, -23.0, 10.0, 0.0);
        let i = m.finish().integrated.unwrap();
        assert!((i + 26.01).abs() < 0.1, "integrated {i}");
    }

    // A quarter-rate sine at 45 degrees is sampled at +/-0.707 of its
    // amplitude everywhere: the sample peak is -3.01 dBFS and the true
    // peak 0 dBTP. The 4x interpolator lands exactly on the crest.
    #[test]
    fn true_peak_finds_the_inter_sample_crest() {
        let mut m = Meter::new(RATE, 2);
        faded_sine(&mut m, 2, RATE as f64 / 4.0, 0.0, 1.0, std::f64::consts::FRAC_PI_4);
        let r = m.finish();
        let tp = 20.0 * r.true_peak.log10();
        assert!(tp.abs() < 0.1, "true peak {tp} dBTP");
        assert_eq!(r.oversampling, 4);
        assert!((r.true_peak_under_read_db() - 0.688).abs() < 0.001);
    }

    // Near the top of the band the reading may fall short, but never by
    // more than the declared under-read, and never over.
    #[test]
    fn true_peak_near_nyquist_stays_within_its_floor() {
        for phase in [0.1, 0.4, 0.7, 1.0, 1.3] {
            let mut m = Meter::new(RATE, 1);
            faded_sine(&mut m, 1, 19_200.0, -6.0, 1.0, phase);
            let r = m.finish();
            let tp = 20.0 * r.true_peak.log10();
            let floor = r.true_peak_under_read_db();
            assert!(tp <= -6.0 + 0.1, "phase {phase}: over-read {tp}");
            assert!(tp >= -6.0 - floor, "phase {phase}: under-read {tp}");
        }
    }

    #[test]
    fn silence_and_short_input_draw_no_level() {
        let mut m = Meter::new(RATE, 2);
        sine(&mut m, 2, 1000.0, -200.0, 5.0, 0.0);
        let r = m.finish();
        assert!(r.integrated.is_none() && r.range.is_none());

        let mut m = Meter::new(RATE, 2);
        sine(&mut m, 2, 1000.0, -20.0, 0.3, 0.0);
        let r = m.finish();
        assert!(r.integrated.is_none(), "0.3 s is less than one block");
    }

    #[test]
    fn k_weighting_matches_the_printed_48k_coefficients() {
        let [shelf, hp] = k_weighting(48_000);
        assert!((shelf.b0 - 1.53512485958697).abs() < 1e-6);
        assert!((shelf.b1 + 2.69169618940638).abs() < 1e-6);
        assert!((shelf.b2 - 1.19839281085285).abs() < 1e-6);
        assert!((shelf.a1 + 1.69065929318241).abs() < 1e-6);
        assert!((shelf.a2 - 0.73248077421585).abs() < 1e-6);
        assert!((hp.a1 + 1.99004745483398).abs() < 1e-6);
        assert!((hp.a2 - 0.99007225036621).abs() < 1e-6);
    }
}
