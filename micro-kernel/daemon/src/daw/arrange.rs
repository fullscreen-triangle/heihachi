//! Arranging a session as its record.
//!
//! Stems exported from a DAW usually run from the song's first bar to its
//! last, silent wherever their part does not play. Arranging reads where each
//! stem sounds and cuts it into clips there, and reads the song's form from
//! which stems play together. When a reference master runs past the stems,
//! it also finds which stem bars the record repeats there and places clips
//! for them.
//!
//! Every placement past the stems is a measurement, never a guess. A record
//! bar is explained by a stem bar when a non-negative least-squares fit of the
//! record bar on that bar's stems correlates with it about as well as the
//! record correlates with the stems where they are known to belong. Bars that
//! nothing explains are left to the reference and reported as such.
//!
//! Which stems a repeat carries is three-valued. A stem is *present* when the
//! fit can detect it where the stems are known to play (its absence costs fit
//! there) and still finds it in the repeat; *absent* when it is detectable in
//! place but the repeat does without it; *undetermined* when the fit cannot
//! detect it even in place. An undetermined stem follows its bus: it is
//! copied when another stem of its bus is present in the repeat and none is
//! absent, and left out otherwise. Every undetermined stem is reported, with
//! whether it was placed.

use std::path::Path;

use serde::{Deserialize, Serialize};

use super::session::{Clip, Section, Session};

/// Decimation used for matching: a boxcar average, the same linear map for
/// the stems and the record, so the record stays a linear mix of the stems.
const D: usize = 16;
/// A bar sounds when its RMS is above this ...
const ACTIVE_DB: f32 = -60.0;
/// ... and within this many dB of the stem's loudest bar.
const ACTIVE_RANGE_DB: f32 = 50.0;
/// Silent bars that end a clip; shorter gaps stay inside it.
const GAP_BARS: usize = 2;
/// Fit lost without a stem, where the stems are known to play, above which
/// the stem counts as detectable.
const DETECTABLE: f64 = 1e-3;
/// A detectable stem is absent from a repeat when its gain there falls below
/// this fraction of its gain in place.
const PRESENT_GAIN: f64 = 0.25;
/// Continuity bonus, in fit units, for a record bar that continues the
/// previous one's source bar.
const CONTINUE: f64 = 0.05;
/// Candidate source bars kept per record bar by the raw correlation.
const CANDIDATES: usize = 10;
/// Fewest bars between two section boundaries found by novelty: a phrase.
const MIN_SECTION: usize = 8;

/// What a bar of one stem (or of the reference) measures.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct BarStats {
    pub rms_db: f32,
    pub peak_db: f32,
    /// Shares of spectral energy below 150 Hz, 150 Hz to 4 kHz, and above.
    pub low: f32,
    pub mid: f32,
    pub high: f32,
    pub centroid_hz: f32,
    /// Side energy over total: 0 is mono, 0.5 is uncorrelated stereo.
    pub width: f32,
    pub crest_db: f32,
}

/// A run of record bars that repeats a run of stem bars.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Repeat {
    pub record_bars: (u32, u32),
    pub source_bars: (u32, u32),
    /// Correlation of the record with the fitted stems over the run.
    pub fit: f64,
    pub present: Vec<String>,
    pub absent: Vec<String>,
    pub undetermined: Vec<String>,
    /// The tracks given clips in this repeat: the present ones, and the
    /// undetermined ones whose bus is present and not absent.
    #[serde(default)]
    pub placed: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Arrangement {
    pub bar_frames: f64,
    pub song_bars: u32,
    pub stem_bars: u32,
    pub sections: Vec<Section>,
    pub repeats: Vec<Repeat>,
    /// Record bars no stem bar explains: [start, end) in bars.
    pub unexplained: Vec<(u32, u32)>,
    /// The median fit of record bars on the stems at their own positions
    /// (bars that sound), and the threshold derived from it.
    pub own_fit_median: f64,
    pub explained_threshold: f64,
    pub clips: usize,
    /// Per track id, its bar statistics over the song (stems range only).
    pub stems: Vec<(String, Vec<BarStats>)>,
    pub reference: Vec<BarStats>,
    pub seconds: f64,
}

struct Analysis {
    bars: Vec<BarStats>,
    /// Mono, decimated by `D`, in song time from frame 0.
    dec: Vec<f32>,
}

/// Read one file once: per-bar statistics and the decimated mono signal.
fn analyse(path: &str, offset: u64, bar: f64, nbars: usize) -> Result<Analysis, String> {
    use rustfft::num_complex::Complex;
    let mut reader = hound::WavReader::open(path).map_err(|e| format!("{path}: {e}"))?;
    let spec = reader.spec();
    let ch = spec.channels.max(1) as usize;
    let rate = spec.sample_rate as f64;
    let scale = 1.0 / (1i64 << (spec.bits_per_sample.max(1) - 1)) as f32;
    let float = spec.sample_format == hound::SampleFormat::Float;
    let len = (nbars as f64 * bar).ceil() as usize + 1;
    let mut dec = vec![0f32; len / D + 1];
    let mut sq = vec![0f64; nbars];
    let mut side = vec![0f64; nbars];
    let mut mid = vec![0f64; nbars];
    let mut peak = vec![0f32; nbars];
    let mut count = vec![0u32; nbars];
    // four spectral windows per bar, one on each beat
    const W: usize = 4096;
    let mut wins: Vec<Vec<f32>> = vec![Vec::new(); nbars * 4];
    let mut frame = [0f32; 2];
    let mut k = 0usize;
    let mut i: u64 = 0;
    let mut push = |l: f32, r: f32, i: u64| {
        let p = offset + i;
        let b = (p as f64 / bar) as usize;
        if b >= nbars {
            return;
        }
        let m = 0.5 * (l + r);
        let s = 0.5 * (l - r);
        sq[b] += 0.5 * (l as f64 * l as f64 + r as f64 * r as f64);
        mid[b] += m as f64 * m as f64;
        side[b] += s as f64 * s as f64;
        peak[b] = peak[b].max(l.abs()).max(r.abs());
        count[b] += 1;
        dec[p as usize / D] += m / D as f32;
        let within = p as f64 - b as f64 * bar;
        let beat = (within / (bar / 4.0)) as usize;
        if beat < 4 {
            let centre = (beat as f64 + 0.5) * bar / 4.0;
            if (within - centre).abs() < (W / 2) as f64 {
                let w = &mut wins[b * 4 + beat];
                if w.len() < W {
                    w.push(m);
                }
            }
        }
    };
    if float {
        for s in reader.samples::<f32>() {
            frame[k.min(1)] = s.unwrap_or(0.0);
            if ch == 1 {
                frame[1] = frame[0];
            }
            k += 1;
            if k == ch {
                push(frame[0], frame[1], i);
                i += 1;
                k = 0;
            }
        }
    } else {
        for s in reader.samples::<i32>() {
            frame[k.min(1)] = s.unwrap_or(0) as f32 * scale;
            if ch == 1 {
                frame[1] = frame[0];
            }
            k += 1;
            if k == ch {
                push(frame[0], frame[1], i);
                i += 1;
                k = 0;
            }
        }
    }

    let mut planner = rustfft::FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(W);
    let hann: Vec<f32> = (0..W).map(|n| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * n as f32 / W as f32).cos()).collect();
    let hz = rate / W as f64;
    let mut bars = vec![BarStats { rms_db: -150.0, peak_db: -150.0, ..Default::default() }; nbars];
    let mut buf = vec![Complex::new(0f32, 0f32); W];
    for b in 0..nbars {
        if count[b] == 0 {
            continue;
        }
        let n = count[b] as f64;
        let rms = (sq[b] / n).sqrt();
        let st = &mut bars[b];
        st.rms_db = (20.0 * rms.max(1e-12).log10()) as f32;
        st.peak_db = 20.0 * peak[b].max(1e-12).log10();
        st.crest_db = st.peak_db - st.rms_db;
        st.width = (side[b] / (mid[b] + side[b]).max(1e-30)) as f32;
        if st.rms_db < -80.0 {
            continue;
        }
        let (mut lo, mut md, mut hi, mut tot, mut cen) = (0f64, 0f64, 0f64, 0f64, 0f64);
        for w in &wins[b * 4..b * 4 + 4] {
            if w.len() < W / 2 {
                continue;
            }
            for (j, c) in buf.iter_mut().enumerate() {
                *c = Complex::new(w.get(j).copied().unwrap_or(0.0) * hann[j], 0.0);
            }
            fft.process(&mut buf);
            for (j, c) in buf.iter().enumerate().take(W / 2).skip(1) {
                let e = c.norm_sqr() as f64;
                let f = j as f64 * hz;
                tot += e;
                cen += e * f;
                if f < 150.0 {
                    lo += e;
                } else if f < 4000.0 {
                    md += e;
                } else {
                    hi += e;
                }
            }
        }
        if tot > 0.0 {
            st.low = (lo / tot) as f32;
            st.mid = (md / tot) as f32;
            st.high = (hi / tot) as f32;
            st.centroid_hz = (cen / tot) as f32;
        }
    }
    Ok(Analysis { bars, dec })
}

/// Lawson-Hanson non-negative least squares on the normal equations:
/// minimise |A x - r|^2 over x >= 0 given G = A'A (k by k, row-major) and
/// c = A'r.
pub fn nnls(g: &[f64], c: &[f64], k: usize) -> Vec<f64> {
    let mut x = vec![0f64; k];
    if k == 0 {
        return x;
    }
    let scale = c.iter().fold(0f64, |m, v| m.max(v.abs())).max(1e-300);
    let tol = 1e-10 * scale;
    let mut passive = vec![false; k];
    for _ in 0..3 * k + 3 {
        let w: Vec<f64> = (0..k).map(|i| c[i] - (0..k).map(|j| g[i * k + j] * x[j]).sum::<f64>()).collect();
        let Some(t) = (0..k).filter(|&i| !passive[i] && w[i] > tol).max_by(|&a, &b| w[a].total_cmp(&w[b])) else { break };
        passive[t] = true;
        for _ in 0..3 * k + 3 {
            let p: Vec<usize> = (0..k).filter(|&i| passive[i]).collect();
            let z = solve_spd(g, c, k, &p);
            if p.iter().zip(&z).all(|(_, &v)| v > 0.0) {
                for (&i, &v) in p.iter().zip(&z) {
                    x[i] = v;
                }
                break;
            }
            let mut alpha = f64::INFINITY;
            for (&i, &v) in p.iter().zip(&z) {
                if v <= 0.0 {
                    let a = x[i] / (x[i] - v);
                    if a < alpha {
                        alpha = a;
                    }
                }
            }
            for (&i, &v) in p.iter().zip(&z) {
                x[i] += alpha * (v - x[i]);
                if x[i] <= 1e-15 {
                    x[i] = 0.0;
                    passive[i] = false;
                }
            }
        }
    }
    x
}

/// Solve G[p,p] z = c[p] by Cholesky with a small ridge for stability.
fn solve_spd(g: &[f64], c: &[f64], k: usize, p: &[usize]) -> Vec<f64> {
    let n = p.len();
    let trace: f64 = p.iter().map(|&i| g[i * k + i]).sum::<f64>() / n.max(1) as f64;
    let ridge = 1e-12 * trace.max(1e-300);
    let mut l = vec![0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = g[p[i] * k + p[j]] + if i == j { ridge } else { 0.0 };
            for q in 0..j {
                s -= l[i * n + q] * l[j * n + q];
            }
            l[i * n + j] = if i == j { s.max(1e-300).sqrt() } else { s / l[j * n + j] };
        }
    }
    let mut y = vec![0f64; n];
    for i in 0..n {
        let mut s = c[p[i]];
        for q in 0..i {
            s -= l[i * n + q] * y[q];
        }
        y[i] = s / l[i * n + i];
    }
    let mut z = vec![0f64; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for q in i + 1..n {
            s -= l[q * n + i] * z[q];
        }
        z[i] = s / l[i * n + i];
    }
    z
}

/// A fit of record segments on stem segments: the gains, the correlation
/// between record and fit, and (when asked) each stem's leave-one-out loss.
struct Fit {
    gains: Vec<f64>,
    fit: f64,
}

/// Fit the record over `pairs` of (record bar, source bar) on the stems in
/// `cols`.
fn fit_run(stems: &[Analysis], rec: &Analysis, cols: &[usize], pairs: &[(usize, usize)], bar: f64) -> (Vec<f64>, Vec<f64>, f64) {
    let k = cols.len();
    let lb = (bar / D as f64) as usize;
    let mut g = vec![0f64; k * k];
    let mut c = vec![0f64; k];
    let mut rr = 0f64;
    for &(j, i) in pairs {
        let ja = (j as f64 * bar / D as f64).round() as usize;
        let ia = (i as f64 * bar / D as f64).round() as usize;
        let r = seg(&rec.dec, ja, lb);
        rr += r.iter().map(|v| *v as f64 * *v as f64).sum::<f64>();
        let segs: Vec<&[f32]> = cols.iter().map(|&s| seg(&stems[s].dec, ia, lb)).collect();
        for a in 0..k {
            c[a] += dot(segs[a], r);
            for b in 0..=a {
                let v = dot(segs[a], segs[b]);
                g[a * k + b] += v;
                if a != b {
                    g[b * k + a] += v;
                }
            }
        }
    }
    (g, c, rr)
}

fn seg(v: &[f32], a: usize, n: usize) -> &[f32] {
    let a = a.min(v.len());
    &v[a..(a + n).min(v.len())]
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum()
}

fn solve(g: &[f64], c: &[f64], rr: f64, k: usize) -> Fit {
    let gains = nnls(g, c, k);
    let num: f64 = gains.iter().zip(c).map(|(x, y)| x * y).sum();
    let mut den = 0f64;
    for a in 0..k {
        for b in 0..k {
            den += gains[a] * g[a * k + b] * gains[b];
        }
    }
    let fit = if den > 0.0 && rr > 0.0 { num / (den.sqrt() * rr.sqrt()) } else { 0.0 };
    Fit { gains, fit }
}

/// Fit without column `drop`.
fn without(g: &[f64], c: &[f64], rr: f64, k: usize, drop: usize) -> f64 {
    let keep: Vec<usize> = (0..k).filter(|&i| i != drop).collect();
    let m = keep.len();
    let g2: Vec<f64> = keep.iter().flat_map(|&a| keep.iter().map(move |&b| g[a * k + b])).collect();
    let c2: Vec<f64> = keep.iter().map(|&a| c[a]).collect();
    solve(&g2, &c2, rr, m).fit
}

fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Arrange `session` in place. `progress` gets a fraction and a phrase.
pub fn arrange(session: &mut Session, mut progress: impl FnMut(f64, &str)) -> Result<Arrangement, String> {
    let started = std::time::Instant::now();
    let bar = session.bar_frames();
    let stem_end = session.tracks.iter().map(|t| t.offset + t.frames).max().unwrap_or(0);
    let stem_bars = (stem_end as f64 / bar).ceil() as usize;
    let ref_frames = session.reference.as_ref().map(|r| r.offset + r.frames).unwrap_or(0);
    let song_bars = stem_bars.max((ref_frames as f64 / bar).floor() as usize);
    if stem_bars == 0 {
        return Err("the session has no tracks".into());
    }

    // read every stem once, in parallel
    progress(0.0, "reading the stems");
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 12);
    let jobs: Vec<(usize, String, u64)> = session.tracks.iter().enumerate().map(|(i, t)| (i, t.file.clone(), t.offset)).collect();
    let mut stems: Vec<Option<Result<Analysis, String>>> = (0..jobs.len()).map(|_| None).collect();
    let done = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        let chunks: Vec<Vec<(usize, String, u64)>> = (0..threads).map(|t| jobs.iter().filter(|j| j.0 % threads == t).cloned().collect()).collect();
        let handles: Vec<_> = chunks
            .into_iter()
            .map(|chunk| {
                let done = &done;
                s.spawn(move || {
                    chunk
                        .into_iter()
                        .map(|(i, f, o)| {
                            let r = analyse(&f, o, bar, stem_bars);
                            done.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            (i, r)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        for h in handles {
            for (i, r) in h.join().unwrap_or_default() {
                stems[i] = Some(r);
            }
        }
    });
    let mut stems_ok = Vec::new();
    for (i, s) in stems.into_iter().enumerate() {
        match s {
            Some(Ok(a)) => stems_ok.push(a),
            Some(Err(e)) => return Err(format!("track {}: {e}", session.tracks[i].name)),
            None => return Err(format!("track {}: not read", session.tracks[i].name)),
        }
    }
    let stems = stems_ok;
    progress(0.4, "reading the reference");
    let rec = match &session.reference {
        Some(r) => Some(analyse(&r.file, r.offset, bar, song_bars)?),
        None => None,
    };

    // where each stem sounds
    let active: Vec<Vec<bool>> = stems
        .iter()
        .map(|a| {
            let loudest = a.bars.iter().map(|b| b.rms_db).fold(-150f32, f32::max);
            a.bars.iter().map(|b| b.rms_db > ACTIVE_DB && b.rms_db > loudest - ACTIVE_RANGE_DB).collect()
        })
        .collect();

    // clips where the stems sound, in place
    let mut clips: Vec<Vec<Clip>> = Vec::new();
    for (t, act) in session.tracks.iter().zip(&active) {
        let mut out = Vec::new();
        let mut b = 0;
        while b < stem_bars {
            if !act[b] {
                b += 1;
                continue;
            }
            let a = b;
            let mut last = b;
            let mut q = b + 1;
            while q < stem_bars && q <= last + GAP_BARS {
                if act[q] {
                    last = q;
                }
                q += 1;
            }
            let start = ((a as f64 * bar).round() as u64).max(t.offset);
            let end = (((last + 1) as f64 * bar).round() as u64).min(t.offset + t.frames);
            if end > start {
                out.push(Clip { start, source: start - t.offset, length: end - start });
            }
            b = last + 1;
        }
        clips.push(out);
    }

    let mut report = Arrangement {
        bar_frames: bar,
        song_bars: song_bars as u32,
        stem_bars: stem_bars as u32,
        ..Default::default()
    };

    // past the stems: which stem bars the record repeats
    let mut per_bar_sets: Vec<Vec<usize>> = (0..song_bars)
        .map(|b| if b < stem_bars { (0..stems.len()).filter(|&k| active[k][b]).collect() } else { Vec::new() })
        .collect();
    if let Some(rec) = &rec {
        progress(0.6, "matching the record to the stems");
        let lb = (bar / D as f64) as usize;
        let sounding = |i: usize| -> Vec<usize> { (0..stems.len()).filter(|&k| active[k][i]).collect() };
        let fit_bar = |j: usize, i: usize| -> f64 {
            let cols = sounding(i);
            let (g, c, rr) = fit_run(&stems, rec, &cols, &[(j, i)], bar);
            solve(&g, &c, rr, cols.len()).fit
        };
        // the stems' self-consistency where they belong: the floor every
        // repeat is judged against
        let own: Vec<f64> = (0..stem_bars.min(song_bars))
            .step_by(2)
            .filter(|&b| rec.bars.get(b).is_some_and(|s| s.rms_db > -40.0) && !sounding(b).is_empty())
            .map(|b| fit_bar(b, b))
            .collect();
        report.own_fit_median = median(own);
        report.explained_threshold = 0.5 * report.own_fit_median;

        // raw correlation of each record bar with each stem-sum bar
        let sum: Vec<f32> = {
            let n = stems.iter().map(|s| s.dec.len()).max().unwrap_or(0);
            let mut v = vec![0f32; n];
            for s in &stems {
                for (a, b) in v.iter_mut().zip(&s.dec) {
                    *a += b;
                }
            }
            v
        };
        let first = stem_bars - 1; // the bar the stems end in may be partly empty
        let region: Vec<usize> = (first..song_bars).collect();
        let norm = |v: &[f32]| v.iter().map(|x| *x as f64 * *x as f64).sum::<f64>().sqrt();
        let mut cands: Vec<Vec<(usize, f64)>> = Vec::new();
        for (n, &j) in region.iter().enumerate() {
            let r = seg(&rec.dec, (j as f64 * bar / D as f64).round() as usize, lb);
            let nr = norm(r);
            let mut raw: Vec<(usize, f64)> = (0..stem_bars - 1)
                .map(|i| {
                    let s = seg(&sum, (i as f64 * bar / D as f64).round() as usize, lb);
                    (i, dot(r, s) / (nr * norm(s) + 1e-12))
                })
                .collect();
            raw.sort_by(|a, b| b.1.total_cmp(&a.1));
            let mut set: Vec<usize> = raw.iter().take(CANDIDATES).map(|x| x.0).collect();
            if n > 0 {
                for &(i, _) in &cands[n - 1] {
                    if i + 1 < stem_bars - 1 && !set.contains(&(i + 1)) {
                        set.push(i + 1);
                    }
                }
            }
            cands.push(set.into_iter().map(|i| (i, fit_bar(j, i))).collect());
            progress(0.6 + 0.3 * n as f64 / region.len() as f64, "matching the record to the stems");
        }
        // Viterbi: each record bar picks a source bar or "unexplained"; a
        // bar that continues the previous source bar earns a bonus
        let tau = report.explained_threshold;
        let mut score: Vec<Vec<f64>> = Vec::new();
        let mut back: Vec<Vec<usize>> = Vec::new();
        for n in 0..region.len() {
            let opts = &cands[n];
            let mut sc = Vec::new();
            let mut bk = Vec::new();
            // state opts.len() is "unexplained"
            for s in 0..=opts.len() {
                let own = if s < opts.len() { opts[s].1 } else { tau };
                if n == 0 {
                    sc.push(own);
                    bk.push(0);
                    continue;
                }
                let prev = &cands[n - 1];
                let mut best = (f64::NEG_INFINITY, 0usize);
                for p in 0..=prev.len() {
                    let bonus = if s < opts.len() && p < prev.len() && prev[p].0 + 1 == opts[s].0 { CONTINUE } else { 0.0 };
                    let v = score[n - 1][p] + bonus;
                    if v > best.0 {
                        best = (v, p);
                    }
                }
                sc.push(best.0 + own);
                bk.push(best.1);
            }
            score.push(sc);
            back.push(bk);
        }
        let mut path = vec![usize::MAX; region.len()];
        if !region.is_empty() {
            let last = region.len() - 1;
            let mut s = (0..score[last].len()).max_by(|&a, &b| score[last][a].total_cmp(&score[last][b])).unwrap_or(0);
            for n in (0..region.len()).rev() {
                path[n] = if s < cands[n].len() { cands[n][s].0 } else { usize::MAX };
                s = back[n][s];
            }
        }
        // the first bar of the region is the stems' own last bar: only bars
        // past the stems get clips
        let mut n = 1;
        while n < region.len() {
            if path[n] == usize::MAX {
                let a = n;
                while n < region.len() && path[n] == usize::MAX {
                    n += 1;
                }
                report.unexplained.push((region[a] as u32, region[n - 1] as u32 + 1));
                continue;
            }
            let a = n;
            while n + 1 < region.len() && path[n + 1] != usize::MAX && path[n + 1] == path[n] + 1 {
                n += 1;
            }
            let (j0, j1, i0) = (region[a], region[n], path[a]);
            n += 1;
            let len = j1 - j0 + 1;
            let pairs: Vec<(usize, usize)> = (0..len).map(|q| (j0 + q, i0 + q)).collect();
            let inplace: Vec<(usize, usize)> = (0..len).map(|q| (i0 + q, i0 + q)).collect();
            let cols: Vec<usize> = (0..stems.len()).filter(|&k| (i0..i0 + len).any(|i| active[k][i])).collect();
            let k = cols.len();
            let (gr, cr, rrr) = fit_run(&stems, rec, &cols, &pairs, bar);
            let rep_fit = solve(&gr, &cr, rrr, k);
            let (gi, ci, rri) = fit_run(&stems, rec, &cols, &inplace, bar);
            let in_fit = solve(&gi, &ci, rri, k);
            let mut rep = Repeat {
                record_bars: (j0 as u32, j1 as u32 + 1),
                source_bars: (i0 as u32, (i0 + len) as u32),
                fit: rep_fit.fit,
                present: Vec::new(),
                absent: Vec::new(),
                undetermined: Vec::new(),
                placed: Vec::new(),
            };
            let mut keep = Vec::new();
            let mut unsure = Vec::new();
            let mut bus_present: Vec<&str> = Vec::new();
            let mut bus_absent: Vec<&str> = Vec::new();
            for (q, &s) in cols.iter().enumerate() {
                let id = session.tracks[s].id.clone();
                let bus = session.tracks[s].bus.as_str();
                let detect = in_fit.fit - without(&gi, &ci, rri, k, q);
                if detect >= DETECTABLE && in_fit.gains[q] > 0.0 {
                    if rep_fit.gains[q] >= PRESENT_GAIN * in_fit.gains[q] {
                        rep.present.push(id);
                        keep.push(s);
                        bus_present.push(bus);
                    } else {
                        rep.absent.push(id);
                        bus_absent.push(bus);
                    }
                } else {
                    rep.undetermined.push(id);
                    unsure.push(s);
                }
            }
            for s in unsure {
                let bus = session.tracks[s].bus.as_str();
                if bus_present.contains(&bus) && !bus_absent.contains(&bus) {
                    keep.push(s);
                }
            }
            rep.placed = keep.iter().map(|&s| session.tracks[s].id.clone()).collect();
            for &s in &keep {
                let t = &session.tracks[s];
                // the stem's own sounding runs inside the source bars, moved:
                // one clip per run, so bar lengths never round apart
                let mut q = 0;
                while q < len {
                    if !active[s][i0 + q] {
                        q += 1;
                        continue;
                    }
                    let q0 = q;
                    while q < len && active[s][i0 + q] {
                        q += 1;
                    }
                    let src = ((i0 + q0) as f64 * bar).round() as u64;
                    let src_end = ((i0 + q) as f64 * bar).round() as u64;
                    let a = src.max(t.offset);
                    let b = src_end.min(t.offset + t.frames);
                    if b <= a {
                        continue;
                    }
                    let start = ((j0 + q0) as f64 * bar).round() as u64 + (a - src);
                    let clip = Clip { start, source: a - t.offset, length: b - a };
                    // a run that continues the clip before it (to within a
                    // sample of rounding) extends it
                    match clips[s].last_mut() {
                        Some(c) if c.end().abs_diff(clip.start) <= 2 && (c.source + c.length).abs_diff(clip.source) <= 2 => {
                            c.length = clip.end().saturating_sub(c.start);
                        }
                        _ => clips[s].push(clip),
                    }
                }
                per_bar_sets_extend(&mut per_bar_sets, s, j0, &active[s][i0..i0 + len]);
            }
            report.repeats.push(rep);
        }
    }

    // repeats that loop the same source bars, one after another, are one
    let mut merged: Vec<Repeat> = Vec::new();
    for r in std::mem::take(&mut report.repeats) {
        match merged.last_mut() {
            Some(m) if m.record_bars.1 == r.record_bars.0 && m.source_bars == r.source_bars => {
                let n0 = (m.record_bars.1 - m.record_bars.0) as f64;
                let n1 = (r.record_bars.1 - r.record_bars.0) as f64;
                m.fit = (m.fit * n0 + r.fit * n1) / (n0 + n1);
                m.record_bars.1 = r.record_bars.1;
                for id in r.present {
                    if !m.present.contains(&id) {
                        m.present.push(id);
                    }
                }
                m.absent.retain(|id| r.absent.contains(id));
                for id in r.undetermined.into_iter().chain(r.placed.iter().cloned()) {
                    if !m.undetermined.contains(&id) && !m.present.contains(&id) && !m.absent.contains(&id) {
                        m.undetermined.push(id);
                    }
                }
                for id in r.placed {
                    if !m.placed.contains(&id) {
                        m.placed.push(id);
                    }
                }
                m.undetermined.retain(|id| !m.present.contains(id));
            }
            _ => merged.push(r),
        }
    }
    report.repeats = merged;

    // the song's form, from which stems play together
    progress(0.95, "reading the form");
    let level: Vec<f32> = (0..song_bars)
        .map(|b| match &rec {
            Some(r) => r.bars.get(b).map_or(-150.0, |s| s.rms_db),
            None => {
                let e: f64 = stems.iter().map(|s| s.bars.get(b).map_or(0.0, |x| 10f64.powf(x.rms_db as f64 / 10.0))).sum();
                (10.0 * e.max(1e-15).log10()) as f32
            }
        })
        .collect();
    let mut bounds: Vec<usize> = vec![0];
    for &(a, b) in &report.unexplained {
        bounds.push(a as usize);
        bounds.push(b as usize);
    }
    bounds.push(stem_bars.min(song_bars));
    let union = |a: usize, b: usize| -> Vec<bool> {
        let mut u = vec![false; stems.len()];
        for set in &per_bar_sets[a.min(song_bars)..b.min(song_bars)] {
            for &k in set {
                u[k] = true;
            }
        }
        u
    };
    let mut novelty: Vec<(f64, usize)> = Vec::new();
    for b in 4..song_bars.saturating_sub(3) {
        let (x, y) = (union(b - 4, b), union(b, b + 4));
        let inter = x.iter().zip(&y).filter(|(p, q)| **p && **q).count();
        let uni = x.iter().zip(&y).filter(|(p, q)| **p || **q).count();
        let d = if uni == 0 { 0.0 } else { 1.0 - inter as f64 / uni as f64 };
        let lv = (level[b..b + 4].iter().sum::<f32>() - level[b - 4..b].iter().sum::<f32>()) / 4.0;
        novelty.push((d + (lv.abs() as f64 / 12.0).min(0.5), b));
    }
    novelty.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (d, b) in novelty {
        if d < 0.5 {
            break;
        }
        if bounds.iter().all(|&x| x.abs_diff(b) >= MIN_SECTION) {
            bounds.push(b);
        }
    }
    bounds.push(song_bars);
    bounds.sort_unstable();
    bounds.dedup();
    let bus_of = |k: usize| session.tracks[k].bus.as_str();
    let loud_cut = {
        let mut v: Vec<f64> = level.iter().filter(|l| **l > -60.0).map(|l| *l as f64).collect();
        v.sort_by(f64::total_cmp);
        v.get(v.len() * 3 / 4).copied().unwrap_or(0.0) - 3.0
    };
    struct Raw {
        a: usize,
        b: usize,
        kind: &'static str,
        source: &'static str,
    }
    let mut raw: Vec<Raw> = Vec::new();
    for w in bounds.windows(2) {
        let (a, b) = (w[0], w[1]);
        if b <= a {
            continue;
        }
        let u = union(a, b);
        let drums = (0..stems.len()).any(|k| u[k] && bus_of(k) == "drums");
        let bass = (0..stems.len()).any(|k| u[k] && bus_of(k) == "bass");
        let lv = level[a..b].iter().map(|x| *x as f64).sum::<f64>() / (b - a) as f64;
        let unexplained = report.unexplained.iter().any(|&(x, y)| a >= x as usize && b <= y as usize);
        let repeat = report.repeats.iter().any(|r| a >= r.record_bars.0 as usize && a < r.record_bars.1 as usize);
        let kind = if lv < -60.0 {
            "end"
        } else if bass && lv >= loud_cut {
            "drop"
        } else if !drums && !bass {
            "break"
        } else {
            "groove"
        };
        let source = if unexplained {
            "reference"
        } else if repeat {
            "repeat"
        } else {
            "stems"
        };
        raw.push(Raw { a, b, kind, source });
    }
    // grooves before the first drop are the intro (or the build into it);
    // anything after the last drop that is not a drop is the outro
    let first_drop = raw.iter().position(|r| r.kind == "drop");
    let last_drop = raw.iter().rposition(|r| r.kind == "drop");
    let n = raw.len();
    for idx in 0..n {
        let next_is_drop = raw.get(idx + 1).is_some_and(|r| r.kind == "drop");
        let r = &mut raw[idx];
        if first_drop.is_some_and(|f| idx < f) && r.kind != "drop" {
            r.kind = if next_is_drop && idx > 0 { "build" } else { "intro" };
        } else if last_drop.is_some_and(|l| idx > l) && r.kind != "drop" && r.kind != "end" {
            r.kind = "outro";
        } else if r.kind == "groove" {
            r.kind = if next_is_drop { "build" } else { "break" };
        }
    }
    // names: consecutive sections of one kind form a group (drop 1), and the
    // parts of a group are lettered (drop 1a, drop 1b)
    let mut count: std::collections::HashMap<&str, usize> = Default::default();
    let mut idx = 0;
    while idx < raw.len() {
        let kind = raw[idx].kind;
        let mut end = idx;
        while end + 1 < raw.len() && raw[end + 1].kind == kind {
            end += 1;
        }
        let num = {
            let c = count.entry(kind).or_insert(0);
            *c += 1;
            *c
        };
        let numbered = !matches!(kind, "intro" | "outro" | "end");
        for (part, r) in raw[idx..=end].iter().enumerate() {
            let mut name = kind.to_string();
            if numbered {
                name.push_str(&format!(" {num}"));
            }
            if end > idx {
                name.push((b'a' + part.min(25) as u8) as char);
                if !numbered {
                    name = format!("{kind} {}", part + 1);
                }
            }
            report.sections.push(Section {
                id: super::session::slug(&name),
                name,
                kind: kind.into(),
                start_bar: r.a as u32,
                end_bar: r.b as u32,
                source: r.source.into(),
            });
        }
        idx = end + 1;
    }

    // write the arrangement into the session
    let mut placed = 0;
    for (t, c) in session.tracks.iter_mut().zip(clips) {
        placed += c.len();
        t.clips = c;
    }
    session.sections = report.sections.clone();
    // tracks in song order within each bus: who comes in first
    let order = ["drums", "bass", "synth", "pad", "voice", "fx", "send", "other"];
    session.tracks.sort_by(|a, b| {
        let ba = order.iter().position(|r| *r == a.bus).unwrap_or(99);
        let bb = order.iter().position(|r| *r == b.bus).unwrap_or(99);
        let fa = a.placed().first().map_or(u64::MAX, |c| c.start);
        let fb = b.placed().first().map_or(u64::MAX, |c| c.start);
        (ba, fa, a.name.to_lowercase()).cmp(&(bb, fb, b.name.to_lowercase()))
    });
    report.clips = placed;
    report.stems = session
        .tracks
        .iter()
        .filter_map(|t| {
            let i = jobs.iter().position(|j| j.1 == t.file && j.2 == t.offset)?;
            Some((t.id.clone(), stems[i].bars.clone()))
        })
        .collect();
    report.reference = rec.map(|r| r.bars).unwrap_or_default();
    report.seconds = started.elapsed().as_secs_f64();
    progress(1.0, "arranged");
    Ok(report)
}

fn per_bar_sets_extend(sets: &mut [Vec<usize>], stem: usize, j0: usize, active: &[bool]) {
    for (q, a) in active.iter().enumerate() {
        if *a {
            if let Some(s) = sets.get_mut(j0 + q) {
                if !s.contains(&stem) {
                    s.push(stem);
                }
            }
        }
    }
}

/// Write the arrangement next to the project's cache.
pub fn save(dir: &Path, a: &Arrangement) -> Result<(), String> {
    let p = dir.join(".cache").join("arrangement.json");
    std::fs::create_dir_all(p.parent().unwrap()).map_err(|e| e.to_string())?;
    std::fs::write(&p, serde_json::to_vec(a).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
}

pub fn load(dir: &Path) -> Option<Arrangement> {
    serde_json::from_slice(&std::fs::read(dir.join(".cache").join("arrangement.json")).ok()?).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nnls_recovers_non_negative_gains() {
        // r = 2 a + 0.5 c, b is a distractor that would take a negative gain
        let a: Vec<f64> = (0..64).map(|i| (i as f64 * 0.3).sin()).collect();
        let b: Vec<f64> = (0..64).map(|i| (i as f64 * 0.3).sin() - (i as f64 * 0.71).cos()).collect();
        let c: Vec<f64> = (0..64).map(|i| (i as f64 * 1.7).cos()).collect();
        let r: Vec<f64> = (0..64).map(|i| 2.0 * a[i] + 0.5 * c[i]).collect();
        let cols = [&a, &b, &c];
        let mut g = vec![0.0; 9];
        let mut cv = vec![0.0; 3];
        for x in 0..3 {
            cv[x] = cols[x].iter().zip(&r).map(|(p, q)| p * q).sum();
            for y in 0..3 {
                g[x * 3 + y] = cols[x].iter().zip(cols[y]).map(|(p, q)| p * q).sum();
            }
        }
        let x = nnls(&g, &cv, 3);
        assert!(x.iter().all(|v| *v >= 0.0));
        assert!((x[0] - 2.0).abs() < 1e-6 && x[1].abs() < 1e-6 && (x[2] - 0.5).abs() < 1e-6, "{x:?}");
    }
}
