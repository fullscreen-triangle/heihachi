//! Offline rendering: session in, bounces out.
//!
//! Tracks are read from their stems a block at a time, run through their
//! inserts, panned and summed into their buses; buses run through theirs and
//! sum into the master. Blocks are long (16 384 frames) and tracks are split
//! across threads within each block, so a fifty-stem session renders in
//! seconds. Every file written is then measured by the same instrument as
//! any other render (`integrations::analysis`), so a bounce and an external
//! export are comparable value for value.

use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use super::dsp::{self, db_to_gain, pan_gains, Processor};
use super::session::{Automation, Clip, Effect, Session, Strip, Timed};
use crate::integrations::analysis::{self, Measurement};
use crate::integrations::loudness;

const BLOCK: usize = 16_384;
const CENTROID_WINDOW: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Keep {
    /// Write the master only; buses are measured, then deleted.
    Master,
    /// Keep bus bounces too.
    Buses,
    /// Keep every track's post-fader bounce as well.
    All,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Bounce {
    /// "master", "bus" or "track".
    pub kind: String,
    pub id: String,
    pub name: String,
    /// File name inside the revision folder; empty when not kept.
    pub file: String,
    pub measurements: Vec<Measurement>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RenderReport {
    pub revision: String,
    pub session: String,
    pub created_unix: u64,
    pub elapsed_ms: u64,
    pub sample_rate: u32,
    pub frames: u64,
    pub bounces: Vec<Bounce>,
    #[serde(default)]
    pub margins: Vec<super::targets::Margin>,
    #[serde(default)]
    pub notes: Vec<String>,
}

/// Reads one stem a block at a time as stereo f32.
struct StemReader {
    reader: hound::WavReader<BufReader<File>>,
    channels: usize,
    float: bool,
    scale: f32,
    /// The next frame `read` returns.
    pos: u64,
}

impl StemReader {
    fn open(path: &str) -> Result<Self, String> {
        let reader = hound::WavReader::open(path).map_err(|e| format!("{path}: {e}"))?;
        let spec = reader.spec();
        Ok(Self {
            channels: spec.channels as usize,
            float: spec.sample_format == hound::SampleFormat::Float,
            scale: 1.0 / (1i64 << (spec.bits_per_sample.max(1) - 1)) as f32,
            reader,
            pos: 0,
        })
    }

    /// Move to `frame`, unless the reader is already there.
    fn seek(&mut self, frame: u64) {
        if frame != self.pos {
            let to = frame.min(self.reader.duration() as u64);
            if self.reader.seek(to as u32).is_ok() {
                self.pos = to;
            }
        }
    }

    /// Fill `l[..n]`, `r[..n]` with the next `n` frames; zeros past the end.
    fn read(&mut self, l: &mut [f32], r: &mut [f32], n: usize) {
        let want = n * self.channels;
        let mut buf = Vec::with_capacity(want);
        if self.float {
            buf.extend(self.reader.samples::<f32>().take(want).map(|s| s.unwrap_or(0.0)));
        } else {
            let scale = self.scale;
            buf.extend(self.reader.samples::<i32>().take(want).map(|s| s.unwrap_or(0) as f32 * scale));
        }
        self.pos += (buf.len() / self.channels.max(1)) as u64;
        buf.resize(want, 0.0);
        if self.channels == 1 {
            for i in 0..n {
                l[i] = buf[i];
                r[i] = buf[i];
            }
        } else {
            for i in 0..n {
                l[i] = buf[i * self.channels];
                r[i] = buf[i * self.channels + 1];
            }
        }
    }
}

/// What a keyed compressor can listen to in one block: each audible
/// track's post-fader output and each bus's input, by id.
#[derive(Default)]
struct Keys<'a> {
    signals: std::collections::HashMap<&'a str, (&'a [f32], &'a [f32])>,
}

/// The sidechain ids of a strip's inserts, one list per unbypassed insert.
fn sidechains(strip: &Strip) -> Vec<Vec<String>> {
    strip
        .inserts
        .iter()
        .filter(|i| !i.bypass)
        .map(|i| match &i.effect {
            Effect::Compressor(c) => c.sidechain.clone(),
            _ => Vec::new(),
        })
        .collect()
}

struct Chain {
    inserts: Vec<Box<dyn Processor>>,
    /// For each built insert, the ids its detector listens to (empty: its
    /// own input).
    keys: Vec<Vec<String>>,
    key: (Vec<f32>, Vec<f32>),
    /// For each built insert, the windows it is heard in (empty: always).
    windows: Vec<Vec<(u64, u64)>>,
    /// Gain changes and mutes over windows: (from, to, gain).
    envelope: Vec<(u64, u64, f32)>,
    ramp: u64,
    dry: (Vec<f32>, Vec<f32>),
    gl: f32,
    gr: f32,
    audible: bool,
}

/// How far into a window `t` is, 0..1, with a ramp at both edges.
fn window_weight(t: u64, from: u64, to: u64, ramp: u64) -> f32 {
    if t + ramp <= from || t >= to + ramp {
        return 0.0;
    }
    let up = if t >= from { 1.0 } else { 1.0 - (from - t) as f32 / ramp as f32 };
    let down = if t < to { 1.0 } else { 1.0 - (t - to) as f32 / ramp as f32 };
    up.min(down).clamp(0.0, 1.0)
}

impl Chain {
    fn new(strip: &Strip, rate: u32, tempo: f64, audible: bool) -> Self {
        Self::with_keys(strip, rate, tempo, audible, true)
    }

    /// `keyed`: whether keyed compressors can be heard on this strip (a bus
    /// or the master). On a track they are left out.
    fn with_keys(strip: &Strip, rate: u32, tempo: f64, audible: bool, keyed: bool) -> Self {
        let g = db_to_gain(strip.gain_db);
        let (pl, pr) = pan_gains(strip.pan);
        let windows_of = |index: usize| -> Vec<(u64, u64)> {
            strip
                .automation
                .iter()
                .filter(|a| a.change == Timed::Insert { index })
                .map(|a: &Automation| (a.from, a.to))
                .collect()
        };
        let mut inserts = Vec::new();
        let mut windows = Vec::new();
        let mut keys = Vec::new();
        for (index, i) in strip.inserts.iter().enumerate() {
            if i.bypass {
                continue;
            }
            let key = match &i.effect {
                Effect::Compressor(c) => c.sidechain.clone(),
                _ => Vec::new(),
            };
            if !key.is_empty() && !keyed {
                continue;
            }
            inserts.push(dsp::build(&i.effect, rate, tempo));
            windows.push(windows_of(index));
            keys.push(key);
        }
        let envelope = strip
            .automation
            .iter()
            .filter_map(|a| match a.change {
                Timed::Gain { db } => Some((a.from, a.to, db_to_gain(db) as f32)),
                Timed::Mute => Some((a.from, a.to, 0.0)),
                Timed::Insert { .. } => None,
            })
            .collect();
        Self {
            inserts,
            keys,
            key: (Vec::new(), Vec::new()),
            windows,
            envelope,
            ramp: (rate as u64 / 100).max(1),
            dry: (Vec::new(), Vec::new()),
            gl: (g * pl) as f32,
            gr: (g * pr) as f32,
            audible,
        }
    }

    fn keyed(&self) -> bool {
        self.keys.iter().any(|k| !k.is_empty())
    }

    /// Process a block that starts at frame `pos` of the song.
    fn run(&mut self, l: &mut [f32], r: &mut [f32], pos: u64) {
        self.run_keyed(l, r, pos, None);
    }

    /// As `run`, with the signals keyed compressors listen to. Without them
    /// (or for an id that is silent in this block) the key is silence.
    fn run_keyed(&mut self, l: &mut [f32], r: &mut [f32], pos: u64, keys: Option<&Keys>) {
        let n = l.len();
        for ((p, win), ids) in self.inserts.iter_mut().zip(&self.windows).zip(&self.keys) {
            let keyed = !ids.is_empty();
            if keyed {
                self.key.0.clear();
                self.key.0.resize(n, 0.0);
                self.key.1.clear();
                self.key.1.resize(n, 0.0);
                if let Some(k) = keys {
                    for id in ids {
                        if let Some((kl, kr)) = k.signals.get(id.as_str()) {
                            for i in 0..n.min(kl.len()) {
                                self.key.0[i] += kl[i];
                                self.key.1[i] += kr[i];
                            }
                        }
                    }
                }
            }
            if win.is_empty() {
                if keyed {
                    p.process_keyed(l, r, &self.key.0, &self.key.1);
                } else {
                    p.process(l, r);
                }
                continue;
            }
            // runs throughout; heard only inside its windows
            self.dry.0.clear();
            self.dry.0.extend_from_slice(l);
            self.dry.1.clear();
            self.dry.1.extend_from_slice(r);
            if keyed {
                p.process_keyed(l, r, &self.key.0, &self.key.1);
            } else {
                p.process(l, r);
            }
            for k in 0..n {
                let t = pos + k as u64;
                let w = win.iter().map(|&(a, b)| window_weight(t, a, b, self.ramp)).fold(0f32, f32::max);
                l[k] = self.dry.0[k] + w * (l[k] - self.dry.0[k]);
                r[k] = self.dry.1[k] + w * (r[k] - self.dry.1[k]);
            }
        }
        if self.envelope.is_empty() {
            for x in l.iter_mut() {
                *x *= self.gl;
            }
            for x in r.iter_mut() {
                *x *= self.gr;
            }
            return;
        }
        for k in 0..n {
            let t = pos + k as u64;
            let mut g = 1f32;
            for &(a, b, to) in &self.envelope {
                let w = window_weight(t, a, b, self.ramp);
                g *= 1.0 + w * (to - 1.0);
            }
            l[k] *= self.gl * g;
            r[k] *= self.gr * g;
        }
    }
}

struct TrackJob {
    index: usize,
    reader: Option<StemReader>,
    chain: Chain,
    bus: usize,
    /// Where the stem plays, in song order, each with whether its start and
    /// end are hard cuts that need a short fade.
    clips: Vec<(Clip, bool, bool)>,
    fade: u64,
    start: u64,
    end: u64,
    /// After `end`, keep running the inserts this long so tails ring out.
    tail_end: u64,
    l: Vec<f32>,
    r: Vec<f32>,
}

impl TrackJob {
    /// Render this block into the job's own buffers. Returns false when the
    /// track contributes nothing to the block.
    fn block(&mut self, pos: u64, n: usize) -> bool {
        let block_end = pos + n as u64;
        if !self.chain.audible || block_end <= self.start || pos >= self.tail_end {
            return false;
        }
        let (l, r) = (&mut self.l[..n], &mut self.r[..n]);
        l.fill(0.0);
        r.fill(0.0);
        let mut sounding = false;
        if let Some(reader) = &mut self.reader {
            for &(clip, cut_in, cut_out) in &self.clips {
                let a = clip.start.max(pos);
                let b = clip.end().min(block_end);
                if b <= a {
                    continue;
                }
                sounding = true;
                let (i, j) = ((a - pos) as usize, (b - pos) as usize);
                reader.seek(clip.source + (a - clip.start));
                reader.read(&mut l[i..j], &mut r[i..j], j - i);
                // a few milliseconds of fade where a clip cuts into sound
                let f = self.fade.min(clip.length / 2).max(1);
                for k in i..j {
                    let t = pos + k as u64;
                    let mut g = 1.0f32;
                    if cut_in && t < clip.start + f {
                        g = g.min((t - clip.start) as f32 / f as f32);
                    }
                    if cut_out && t + f > clip.end() {
                        g = g.min((clip.end() - t) as f32 / f as f32);
                    }
                    if g < 1.0 {
                        l[k] *= g;
                        r[k] *= g;
                    }
                }
            }
        }
        if !sounding && self.chain.inserts.is_empty() {
            return false;
        }
        self.chain.run(l, r, pos);
        true
    }
}

/// Accumulates the per-100 ms frame table the charts read.
struct Frames {
    step: usize,
    filled: usize,
    rate: u32,
    tempo: f64,
    sq: [f64; 2],
    cross: f64,
    peak: f64,
    bus_sq: Vec<f64>,
    ring: Vec<f64>,
    ring_pos: usize,
    fft: std::sync::Arc<dyn rustfft::Fft<f64>>,
    cols: FrameColumns,
}

#[derive(Default, Serialize, Deserialize)]
pub struct FrameColumns {
    pub t: Vec<f64>,
    pub bar: Vec<f64>,
    pub rms_db: Vec<f64>,
    pub peak_db: Vec<f64>,
    pub correlation: Vec<f64>,
    pub centroid: Vec<f64>,
    pub momentary: Vec<f64>,
    pub short_term: Vec<f64>,
    pub dominant: Vec<String>,
    pub buses: Vec<(String, Vec<f64>)>,
}

const SILENT_DB: f64 = -120.0;
const GATE_LUFS: f64 = -70.0;

fn to_db(power: f64) -> f64 {
    if power > 1e-12 {
        10.0 * power.log10()
    } else {
        SILENT_DB
    }
}

impl Frames {
    fn new(rate: u32, tempo: f64, buses: &[String]) -> Self {
        let mut cols = FrameColumns::default();
        cols.buses = buses.iter().map(|b| (b.clone(), Vec::new())).collect();
        Self {
            step: ((rate as f64) / 10.0).round() as usize,
            filled: 0,
            rate,
            tempo,
            sq: [0.0; 2],
            cross: 0.0,
            peak: 0.0,
            bus_sq: vec![0.0; buses.len()],
            ring: vec![0.0; CENTROID_WINDOW],
            ring_pos: 0,
            fft: rustfft::FftPlanner::new().plan_fft_forward(CENTROID_WINDOW),
            cols,
        }
    }

    fn push(&mut self, l: f32, r: f32, bus: &[(f32, f32)]) {
        let (l, r) = (l as f64, r as f64);
        self.sq[0] += l * l;
        self.sq[1] += r * r;
        self.cross += l * r;
        self.peak = self.peak.max(l.abs()).max(r.abs());
        for (acc, (a, b)) in self.bus_sq.iter_mut().zip(bus) {
            *acc += (*a as f64).powi(2) + (*b as f64).powi(2);
        }
        self.ring[self.ring_pos] = (l + r) * 0.5;
        self.ring_pos = (self.ring_pos + 1) % CENTROID_WINDOW;
        self.filled += 1;
        if self.filled == self.step {
            self.close();
        }
    }

    fn close(&mut self) {
        let n = self.step as f64;
        let k = self.cols.t.len();
        let t = (k + 1) as f64 * n / self.rate as f64;
        self.cols.t.push(t);
        self.cols.bar.push((t * self.tempo / 60.0 / 4.0).floor() + 1.0);
        self.cols.rms_db.push(to_db((self.sq[0] + self.sq[1]) / (2.0 * n)));
        self.cols.peak_db.push(if self.peak > 0.0 { 20.0 * self.peak.log10() } else { SILENT_DB });
        let den = (self.sq[0] * self.sq[1]).sqrt();
        self.cols.correlation.push(if den > 1e-12 { (self.cross / den).clamp(-1.0, 1.0) } else { 1.0 });
        self.cols.centroid.push(self.centroid());
        let mut best = (SILENT_DB, String::from("silence"));
        for ((name, col), sq) in self.cols.buses.iter_mut().zip(&self.bus_sq) {
            let db = to_db(sq / (2.0 * n));
            col.push(db);
            if db > best.0 {
                best = (db, name.clone());
            }
        }
        self.cols.dominant.push(best.1);
        self.sq = [0.0; 2];
        self.cross = 0.0;
        self.peak = 0.0;
        self.bus_sq.iter_mut().for_each(|x| *x = 0.0);
        self.filled = 0;
    }

    fn centroid(&self) -> f64 {
        use rustfft::num_complex::Complex;
        let mut buf: Vec<Complex<f64>> = (0..CENTROID_WINDOW)
            .map(|i| {
                let s = self.ring[(self.ring_pos + i) % CENTROID_WINDOW];
                let w = (std::f64::consts::PI * i as f64 / (CENTROID_WINDOW - 1) as f64).sin().powi(2);
                Complex::new(s * w, 0.0)
            })
            .collect();
        self.fft.process(&mut buf);
        let bin = self.rate as f64 / CENTROID_WINDOW as f64;
        let (mut num, mut den) = (0.0, 0.0);
        for (i, c) in buf.iter().take(CENTROID_WINDOW / 2).enumerate() {
            let m = c.norm();
            num += i as f64 * bin * m;
            den += m;
        }
        if den > 1e-9 {
            num / den
        } else {
            0.0
        }
    }
}

fn writer(path: &Path, rate: u32) -> Result<hound::WavWriter<std::io::BufWriter<File>>, String> {
    hound::WavWriter::create(
        path,
        hound::WavSpec { channels: 2, sample_rate: rate, bits_per_sample: 32, sample_format: hound::SampleFormat::Float },
    )
    .map_err(|e| format!("{}: {e}", path.display()))
}

fn write_block(
    w: &mut hound::WavWriter<std::io::BufWriter<File>>,
    l: &[f32],
    r: &[f32],
) -> Result<(), String> {
    for (a, b) in l.iter().zip(r) {
        w.write_sample(*a).map_err(|e| e.to_string())?;
        w.write_sample(*b).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// The next revision folder name under `bounces`.
pub fn next_revision(bounces: &Path) -> String {
    let n = std::fs::read_dir(bounces)
        .map(|d| {
            d.flatten()
                .filter_map(|e| e.file_name().to_str().and_then(|s| s.strip_prefix('r')).and_then(|s| s.parse::<u32>().ok()))
                .max()
                .unwrap_or(0)
        })
        .unwrap_or(0);
    format!("r{:04}", n + 1)
}

/// Render the session into `out` (a new revision folder). `progress` is
/// called with the fraction done, a few times a second.
/// Each clip with whether its start and end cut into the stem (and so need a
/// fade): a clip edge at the stem's own start or end, or one that continues
/// the clip before it, is not a cut.
fn with_cuts(clips: &[Clip], frames: u64) -> Vec<(Clip, bool, bool)> {
    clips
        .iter()
        .enumerate()
        .map(|(k, c)| {
            let joined_before = k > 0 && {
                let p = clips[k - 1];
                p.end() == c.start && p.source + p.length == c.source
            };
            let joined_after = clips.get(k + 1).is_some_and(|n| c.end() == n.start && c.source + c.length == n.source);
            (*c, c.source > 0 && !joined_before, c.source + c.length < frames && !joined_after)
        })
        .collect()
}

/// Notes for sidechain ids that name no track or bus.
fn check_keys(session: &Session, notes: &mut Vec<String>) {
    let strips = session.buses.iter().map(|b| (b.name.as_str(), &b.strip)).chain(std::iter::once(("master", &session.master)));
    for (name, strip) in strips {
        for id in sidechains(strip).into_iter().flatten() {
            if !session.tracks.iter().any(|t| t.id == id) && !session.buses.iter().any(|b| b.id == id) {
                notes.push(format!("{name}: sidechain {id:?} names no track or bus; that key is silent"));
            }
        }
    }
}

/// One job per track: its reader, chain, bus and clips.
fn track_jobs(session: &Session, notes: &mut Vec<String>) -> Vec<TrackJob> {
    let rate = session.sample_rate;
    let any_solo = session.any_solo();
    let bus_ids: Vec<String> = session.buses.iter().map(|b| b.id.clone()).collect();
    let tail = (session.tail_seconds.max(0.0) * rate as f64) as u64;
    let mut jobs: Vec<TrackJob> = Vec::new();
    for (index, t) in session.tracks.iter().enumerate() {
        let bus = bus_ids.iter().position(|b| *b == t.bus).unwrap_or(usize::MAX);
        let bus_strip = session.buses.get(bus);
        let soloed = t.strip.solo || bus_strip.is_some_and(|b| b.strip.solo);
        let audible = !t.strip.mute && (!any_solo || soloed);
        let reader = if audible {
            match StemReader::open(&t.file) {
                Ok(r) => Some(r),
                Err(e) => {
                    notes.push(format!("track {}: {e}", t.name));
                    None
                }
            }
        } else {
            None
        };
        if bus == usize::MAX {
            notes.push(format!("track {} feeds unknown bus {:?}; sent to master", t.name, t.bus));
        }
        if sidechains(&t.strip).iter().any(|k| !k.is_empty()) {
            notes.push(format!("track {}: a sidechained compressor is heard only on a bus or the master; it is skipped here", t.name));
        }
        jobs.push(TrackJob {
            index,
            reader,
            chain: Chain::with_keys(&t.strip, rate, session.tempo, audible, false),
            bus,
            clips: with_cuts(&t.placed(), t.frames),
            fade: (rate as u64 * 3 / 1000).max(1),
            start: t.placed().first().map_or(0, |c| c.start),
            end: t.end(),
            tail_end: t.end() + tail,
            l: vec![0.0; BLOCK],
            r: vec![0.0; BLOCK],
        });
    }
    jobs
}

/// Render the master from `from` to `to` (frames from the session origin)
/// and nothing else, starting `preroll` frames earlier so delays, reverbs
/// and compressors are already running when the range begins. Returns the
/// range as interleaved stereo.
pub fn render_range(session: &Session, from: u64, to: u64, preroll: u64) -> Result<(Vec<f32>, Vec<String>), String> {
    let rate = session.sample_rate;
    let mut notes = Vec::new();
    let mut jobs = track_jobs(session, &mut notes);
    check_keys(session, &mut notes);
    let nb = session.buses.len();
    let mut bus_chains: Vec<Chain> = session.buses.iter().map(|b| Chain::new(&b.strip, rate, session.tempo, !b.strip.mute)).collect();
    let mut master = Chain::new(&session.master, rate, session.tempo, !session.master.mute);
    let keyed = bus_chains.iter().any(Chain::keyed) || master.keyed();
    let mut bus_in: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
    let mut out = Vec::with_capacity(((to.saturating_sub(from)) * 2) as usize);
    let mut bus_l = vec![vec![0f32; BLOCK]; nb + 1];
    let mut bus_r = vec![vec![0f32; BLOCK]; nb + 1];
    let mut ml = vec![0f32; BLOCK];
    let mut mr = vec![0f32; BLOCK];
    let mut pos = from.saturating_sub(preroll);
    // a reader that starts mid-song must not be read from its first frame:
    // each block seeks its clips, so nothing more is needed here
    while pos < to {
        let n = ((to - pos) as usize).min(BLOCK);
        for v in bus_l.iter_mut().chain(bus_r.iter_mut()) {
            v[..n].fill(0.0);
        }
        let mut on = vec![false; jobs.len()];
        for (k, job) in jobs.iter_mut().enumerate() {
            if job.block(pos, n) {
                on[k] = true;
                let b = job.bus.min(nb);
                for i in 0..n {
                    bus_l[b][i] += job.l[i];
                    bus_r[b][i] += job.r[i];
                }
            }
        }
        if keyed {
            bus_in = (0..nb).map(|b| (bus_l[b][..n].to_vec(), bus_r[b][..n].to_vec())).collect();
        }
        let mut keys = Keys::default();
        if keyed {
            for (k, job) in jobs.iter().enumerate() {
                if on[k] {
                    keys.signals.insert(session.tracks[job.index].id.as_str(), (&job.l[..n], &job.r[..n]));
                }
            }
            for (b, bus) in session.buses.iter().enumerate() {
                keys.signals.insert(bus.id.as_str(), (&bus_in[b].0[..], &bus_in[b].1[..]));
            }
        }
        ml[..n].fill(0.0);
        mr[..n].fill(0.0);
        for b in 0..nb {
            let chain = &mut bus_chains[b];
            if chain.audible {
                chain.run_keyed(&mut bus_l[b][..n], &mut bus_r[b][..n], pos, Some(&keys));
                for i in 0..n {
                    ml[i] += bus_l[b][i];
                    mr[i] += bus_r[b][i];
                }
            }
        }
        for i in 0..n {
            ml[i] += bus_l[nb][i];
            mr[i] += bus_r[nb][i];
        }
        if master.audible {
            master.run_keyed(&mut ml[..n], &mut mr[..n], pos, Some(&keys));
        } else {
            ml[..n].fill(0.0);
            mr[..n].fill(0.0);
        }
        drop(keys);
        for i in 0..n {
            if pos + i as u64 >= from {
                out.push(ml[i]);
                out.push(mr[i]);
            }
        }
        pos += n as u64;
    }
    Ok((out, notes))
}

/// Where a range is listened to: the master, a bus after its inserts and
/// fader, or a track after its own.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Tap {
    Master,
    Bus(String),
    Track(String),
}

impl Tap {
    /// `master`, `bus:<id>` or `track:<id>`.
    pub fn parse(target: &str) -> Result<Self, String> {
        if target == "master" {
            Ok(Tap::Master)
        } else if let Some(id) = target.strip_prefix("bus:") {
            Ok(Tap::Bus(id.to_string()))
        } else if let Some(id) = target.strip_prefix("track:") {
            Ok(Tap::Track(id.to_string()))
        } else {
            Err(format!("{target}: a target is track:<id>, bus:<id> or master"))
        }
    }
}

/// Render what one strip puts out from `from` to `to`, as interleaved
/// stereo. The master is the mix as it is heard now (mutes and solos as the
/// session has them). A bus is what feeds it, through its inserts and fader;
/// a track is its clips through its own. For a bus or a track the mutes and
/// solos of other strips are left out: the strip itself is what is asked for,
/// and a muted track still has a shape.
pub fn render_tap(session: &Session, tap: &Tap, from: u64, to: u64, preroll: u64) -> Result<Vec<f32>, String> {
    let rate = session.sample_rate;
    let mut s = session.clone();
    let mut notes = Vec::new();
    match tap {
        Tap::Master => render_range(session, from, to, preroll).map(|x| x.0),
        Tap::Track(id) => {
            let t = s.tracks.iter().find(|t| t.id == *id).cloned().ok_or(format!("no track {id}"))?;
            s.tracks = vec![t];
            s.tracks[0].strip.mute = false;
            s.tracks[0].strip.solo = false;
            for b in &mut s.buses {
                b.strip.solo = false;
            }
            let mut jobs = track_jobs(&s, &mut notes);
            let job = &mut jobs[0];
            if job.reader.is_none() {
                return Err(notes.first().cloned().unwrap_or_else(|| format!("track {id}: its file could not be read")));
            }
            let mut out = Vec::with_capacity((to.saturating_sub(from) * 2) as usize);
            let mut pos = from.saturating_sub(preroll);
            while pos < to {
                let n = ((to - pos) as usize).min(BLOCK);
                let on = job.block(pos, n);
                for i in 0..n {
                    if pos + i as u64 >= from {
                        out.push(if on { job.l[i] } else { 0.0 });
                        out.push(if on { job.r[i] } else { 0.0 });
                    }
                }
                pos += n as u64;
            }
            Ok(out)
        }
        Tap::Bus(id) => {
            let b = s.buses.iter().position(|x| x.id == *id).ok_or(format!("no bus {id}"))?;
            for t in &mut s.tracks {
                t.strip.solo = false;
            }
            for x in &mut s.buses {
                x.strip.solo = false;
            }
            let mut chain = Chain::new(&s.buses[b].strip, rate, s.tempo, true);
            let keyed = chain.keyed();
            if !keyed {
                // nothing else is listened to: the other buses' tracks need not be read
                for t in &mut s.tracks {
                    if t.bus != *id {
                        t.strip.mute = true;
                    }
                }
            }
            let mut jobs = track_jobs(&s, &mut notes);
            let nb = s.buses.len();
            let mut bus_l = vec![vec![0f32; BLOCK]; nb + 1];
            let mut bus_r = vec![vec![0f32; BLOCK]; nb + 1];
            let mut out = Vec::with_capacity((to.saturating_sub(from) * 2) as usize);
            let mut pos = from.saturating_sub(preroll);
            while pos < to {
                let n = ((to - pos) as usize).min(BLOCK);
                for v in bus_l.iter_mut().chain(bus_r.iter_mut()) {
                    v[..n].fill(0.0);
                }
                let mut on = vec![false; jobs.len()];
                for (k, job) in jobs.iter_mut().enumerate() {
                    if job.block(pos, n) {
                        on[k] = true;
                        let x = job.bus.min(nb);
                        for i in 0..n {
                            bus_l[x][i] += job.l[i];
                            bus_r[x][i] += job.r[i];
                        }
                    }
                }
                let (mut l, mut r) = (bus_l[b][..n].to_vec(), bus_r[b][..n].to_vec());
                if keyed {
                    let mut keys = Keys::default();
                    for (k, job) in jobs.iter().enumerate() {
                        if on[k] {
                            keys.signals.insert(s.tracks[job.index].id.as_str(), (&job.l[..n], &job.r[..n]));
                        }
                    }
                    for (x, bus) in s.buses.iter().enumerate() {
                        keys.signals.insert(bus.id.as_str(), (&bus_l[x][..n], &bus_r[x][..n]));
                    }
                    chain.run_keyed(&mut l, &mut r, pos, Some(&keys));
                } else {
                    chain.run(&mut l, &mut r, pos);
                }
                for i in 0..n {
                    if pos + i as u64 >= from {
                        out.push(l[i]);
                        out.push(r[i]);
                    }
                }
                pos += n as u64;
            }
            Ok(out)
        }
    }
}

/// Write interleaved stereo as a 32-bit float WAV.
pub fn write_wav(path: &Path, rate: u32, samples: &[f32]) -> Result<(), String> {
    let mut w = writer(path, rate)?;
    for c in samples.chunks(2) {
        w.write_sample(c[0]).map_err(|e| e.to_string())?;
        w.write_sample(*c.get(1).unwrap_or(&c[0])).map_err(|e| e.to_string())?;
    }
    w.finalize().map_err(|e| e.to_string())
}

/// Interleaved stereo as the bytes of a WAV file (32-bit float), in memory.
pub fn wav_bytes(rate: u32, samples: &[f32]) -> Result<Vec<u8>, String> {
    let mut bytes = std::io::Cursor::new(Vec::with_capacity(samples.len() * 4 + 128));
    {
        let spec = hound::WavSpec { channels: 2, sample_rate: rate, bits_per_sample: 32, sample_format: hound::SampleFormat::Float };
        let mut w = hound::WavWriter::new(&mut bytes, spec).map_err(|e| e.to_string())?;
        for c in samples.chunks(2) {
            w.write_sample(c[0]).map_err(|e| e.to_string())?;
            w.write_sample(*c.get(1).unwrap_or(&c[0])).map_err(|e| e.to_string())?;
        }
        w.finalize().map_err(|e| e.to_string())?;
    }
    Ok(bytes.into_inner())
}

pub fn render(
    session: &Session,
    out: &Path,
    keep: Keep,
    mut progress: impl FnMut(f64),
) -> Result<RenderReport, String> {
    let started = Instant::now();
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let rate = session.sample_rate;
    let total = session.length();
    if total == 0 {
        return Err("the session has no tracks".into());
    }
    let mut notes = Vec::new();
    let mut jobs = track_jobs(session, &mut notes);
    check_keys(session, &mut notes);

    let mut bus_chains: Vec<Chain> = session
        .buses
        .iter()
        .map(|b| Chain::new(&b.strip, rate, session.tempo, !b.strip.mute))
        .collect();
    let mut master = Chain::new(&session.master, rate, session.tempo, !session.master.mute);
    let keyed = bus_chains.iter().any(Chain::keyed) || master.keyed();
    let mut bus_in: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();

    let master_path = out.join("master.wav");
    let mut master_w = writer(&master_path, rate)?;
    let mut bus_w = Vec::new();
    for b in &session.buses {
        bus_w.push(writer(&out.join(format!("bus-{}.wav", b.id)), rate)?);
    }
    let mut track_w = Vec::new();
    if keep == Keep::All {
        for t in &session.tracks {
            track_w.push(writer(&out.join(format!("track-{}.wav", t.id)), rate)?);
        }
    }

    let mut meter = loudness::Meter::new(rate, 2);
    let bus_ids: Vec<String> = session.buses.iter().map(|b| b.id.clone()).collect();
    let mut frames = Frames::new(rate, session.tempo, &bus_ids);

    // split the tracks into one group per thread, longest first, round robin
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 16);
    jobs.sort_by_key(|j| std::cmp::Reverse(j.end - j.start));
    let mut groups: Vec<Vec<TrackJob>> = (0..threads).map(|_| Vec::new()).collect();
    for (i, j) in jobs.into_iter().enumerate() {
        groups[i % threads].push(j);
    }

    let nb = session.buses.len();
    let mut bus_l = vec![vec![0f32; BLOCK]; nb + 1];
    let mut bus_r = vec![vec![0f32; BLOCK]; nb + 1];
    let mut ml = vec![0f32; BLOCK];
    let mut mr = vec![0f32; BLOCK];
    let mut frame_buf = vec![0f64; 2];
    let mut pos = 0u64;
    let mut last_report = Instant::now();

    while pos < total {
        let n = ((total - pos) as usize).min(BLOCK);
        for v in bus_l.iter_mut().chain(bus_r.iter_mut()) {
            v[..n].fill(0.0);
        }

        // tracks, in parallel: each group renders its tracks and sums them
        // into group-local bus buffers, which are then summed here
        let partials: Vec<(Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<(usize, bool)>)> = std::thread::scope(|s| {
            let handles: Vec<_> = groups
                .iter_mut()
                .map(|group| {
                    s.spawn(move || {
                        let mut gl = vec![vec![0f32; n]; nb + 1];
                        let mut gr = vec![vec![0f32; n]; nb + 1];
                        let mut active = Vec::new();
                        for job in group.iter_mut() {
                            let on = job.block(pos, n);
                            active.push((job.index, on));
                            if on {
                                let b = job.bus.min(nb);
                                for i in 0..n {
                                    gl[b][i] += job.l[i];
                                    gr[b][i] += job.r[i];
                                }
                            }
                        }
                        (gl, gr, active)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("render thread panicked")).collect()
        });
        for (gl, gr, _) in &partials {
            for b in 0..=nb {
                for i in 0..n {
                    bus_l[b][i] += gl[b][i];
                    bus_r[b][i] += gr[b][i];
                }
            }
        }
        if keep == Keep::All {
            for group in &groups {
                for job in group {
                    let w = &mut track_w[job.index];
                    let on = partials.iter().any(|(_, _, a)| a.iter().any(|&(i, on)| i == job.index && on));
                    if on {
                        write_block(w, &job.l[..n], &job.r[..n])?;
                    } else {
                        write_block(w, &vec![0.0; n], &vec![0.0; n])?;
                    }
                }
            }
        }

        // what keyed compressors listen to: tracks post-fader, buses' inputs
        if keyed {
            bus_in = (0..nb).map(|b| (bus_l[b][..n].to_vec(), bus_r[b][..n].to_vec())).collect();
        }
        let mut keys = Keys::default();
        if keyed {
            for (group, (_, _, active)) in groups.iter().zip(&partials) {
                for (job, &(_, on)) in group.iter().zip(active) {
                    if on {
                        keys.signals.insert(session.tracks[job.index].id.as_str(), (&job.l[..n], &job.r[..n]));
                    }
                }
            }
            for (b, bus) in session.buses.iter().enumerate() {
                keys.signals.insert(bus.id.as_str(), (&bus_in[b].0[..], &bus_in[b].1[..]));
            }
        }

        // buses into the master
        ml[..n].fill(0.0);
        mr[..n].fill(0.0);
        for b in 0..nb {
            let chain = &mut bus_chains[b];
            if chain.audible {
                chain.run_keyed(&mut bus_l[b][..n], &mut bus_r[b][..n], pos, Some(&keys));
            } else {
                bus_l[b][..n].fill(0.0);
                bus_r[b][..n].fill(0.0);
            }
            write_block(&mut bus_w[b], &bus_l[b][..n], &bus_r[b][..n])?;
            for i in 0..n {
                ml[i] += bus_l[b][i];
                mr[i] += bus_r[b][i];
            }
        }
        for i in 0..n {
            ml[i] += bus_l[nb][i];
            mr[i] += bus_r[nb][i];
        }
        if master.audible {
            master.run_keyed(&mut ml[..n], &mut mr[..n], pos, Some(&keys));
        } else {
            ml[..n].fill(0.0);
            mr[..n].fill(0.0);
        }
        drop(keys);
        write_block(&mut master_w, &ml[..n], &mr[..n])?;

        let mut bus_frame = vec![(0f32, 0f32); nb];
        for i in 0..n {
            frame_buf[0] = ml[i] as f64;
            frame_buf[1] = mr[i] as f64;
            meter.push(&frame_buf);
            for b in 0..nb {
                bus_frame[b] = (bus_l[b][i], bus_r[b][i]);
            }
            frames.push(ml[i], mr[i], &bus_frame);
        }

        pos += n as u64;
        if last_report.elapsed().as_millis() > 250 {
            progress(pos as f64 / total as f64 * 0.8);
            last_report = Instant::now();
        }
    }

    master_w.finalize().map_err(|e| e.to_string())?;
    for w in bus_w {
        w.finalize().map_err(|e| e.to_string())?;
    }
    for w in track_w {
        w.finalize().map_err(|e| e.to_string())?;
    }

    // the frame table, with the loudness series aligned to its rows
    let (momentary, short_term) = meter.series();
    let rows = frames.cols.t.len();
    let align = |s: &Vec<Option<f64>>| -> Vec<f64> {
        (0..rows).map(|i| s.get(i).copied().flatten().unwrap_or(GATE_LUFS).max(GATE_LUFS)).collect()
    };
    frames.cols.momentary = align(&momentary);
    frames.cols.short_term = align(&short_term);
    let table = serde_json::to_vec(&frames.cols).map_err(|e| e.to_string())?;
    std::fs::write(out.join("frames.json"), table).map_err(|e| e.to_string())?;
    progress(0.85);

    // measure every file written, in parallel
    let mut targets: Vec<(String, String, String, PathBuf, bool)> =
        vec![("master".into(), "master".into(), "master".into(), master_path.clone(), true)];
    for b in &session.buses {
        targets.push(("bus".into(), b.id.clone(), b.name.clone(), out.join(format!("bus-{}.wav", b.id)), keep != Keep::Master));
    }
    if keep == Keep::All {
        for t in &session.tracks {
            targets.push(("track".into(), t.id.clone(), t.name.clone(), out.join(format!("track-{}.wav", t.id)), true));
        }
    }
    let measured: Vec<Bounce> = std::thread::scope(|s| {
        let handles: Vec<_> = targets
            .iter()
            .map(|(kind, id, name, path, kept)| {
                s.spawn(move || {
                    let summary = analysis::analyse(path);
                    if !kept {
                        let _ = std::fs::remove_file(path);
                    }
                    Bounce {
                        kind: kind.clone(),
                        id: id.clone(),
                        name: name.clone(),
                        file: if *kept { path.file_name().unwrap().to_string_lossy().into_owned() } else { String::new() },
                        measurements: summary.measurements,
                    }
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("measurement thread panicked")).collect()
    });
    progress(1.0);

    Ok(RenderReport {
        revision: out.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        session: session.name.clone(),
        created_unix: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
        elapsed_ms: started.elapsed().as_millis() as u64,
        sample_rate: rate,
        frames: total,
        bounces: measured,
        margins: Vec::new(),
        notes,
    })
}

/// The frame table of an existing file (the reference), in the same shape
/// a render writes, so the two can be charted side by side. No bus columns.
pub fn frame_table(path: &Path, tempo: f64) -> Result<FrameColumns, String> {
    let mut r = StemReader::open(&path.to_string_lossy())?;
    let rate = r.reader.spec().sample_rate;
    let total = r.reader.duration() as usize;
    let mut meter = loudness::Meter::new(rate, 2);
    let mut frames = Frames::new(rate, tempo, &[]);
    let (mut l, mut rr) = (vec![0f32; BLOCK], vec![0f32; BLOCK]);
    let mut buf = vec![0f64; 2];
    let mut done = 0;
    while done < total {
        let n = BLOCK.min(total - done);
        r.read(&mut l, &mut rr, n);
        for i in 0..n {
            buf[0] = l[i] as f64;
            buf[1] = rr[i] as f64;
            meter.push(&buf);
            frames.push(l[i], rr[i], &[]);
        }
        done += n;
    }
    let (momentary, short_term) = meter.series();
    let rows = frames.cols.t.len();
    let align = |s: &Vec<Option<f64>>| -> Vec<f64> {
        (0..rows).map(|i| s.get(i).copied().flatten().unwrap_or(GATE_LUFS).max(GATE_LUFS)).collect()
    };
    frames.cols.momentary = align(&momentary);
    frames.cols.short_term = align(&short_term);
    Ok(frames.cols)
}

/// Waveform overview: (min, max) per bucket of `per` frames, mono.
pub fn peaks(path: &Path, per: usize) -> Result<Vec<[f32; 2]>, String> {
    let mut r = StemReader::open(&path.to_string_lossy())?;
    let total = r.reader.duration() as usize;
    let mut out = Vec::with_capacity(total / per + 1);
    let mut l = vec![0f32; per];
    let mut rr = vec![0f32; per];
    let mut done = 0;
    while done < total {
        let n = per.min(total - done);
        r.read(&mut l, &mut rr, n);
        let (mut lo, mut hi) = (0f32, 0f32);
        for i in 0..n {
            let m = (l[i] + rr[i]) * 0.5;
            lo = lo.min(m);
            hi = hi.max(m);
        }
        out.push([(lo * 1000.0).round() / 1000.0, (hi * 1000.0).round() / 1000.0]);
        done += n;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::daw::session::{Automation, Bus, Timed, Track};

    fn tone(path: &Path, freq: f64, secs: f64, amp: f64, rate: u32) {
        let mut w = hound::WavWriter::create(
            path,
            hound::WavSpec { channels: 1, sample_rate: rate, bits_per_sample: 24, sample_format: hound::SampleFormat::Int },
        )
        .unwrap();
        for i in 0..(secs * rate as f64) as usize {
            let s = amp * (2.0 * std::f64::consts::PI * freq * i as f64 / rate as f64).sin();
            w.write_sample((s * 8_388_607.0) as i32).unwrap();
        }
        w.finalize().unwrap();
    }

    fn session(dir: &Path) -> Session {
        let a = dir.join("a.wav");
        let b = dir.join("b.wav");
        tone(&a, 1000.0, 2.0, 0.25, 48_000);
        tone(&b, 220.0, 1.0, 0.25, 48_000);
        let track = |id: &str, file: &Path, offset: u64, frames: u64| Track {
            id: id.into(),
            name: id.into(),
            file: file.display().to_string(),
            role: "synth".into(),
            colour: "#fff".into(),
            offset,
            frames,
            channels: 1,
            bus: "synth".into(),
            clips: Vec::new(),
            strip: Strip::default(),
        };
        Session {
            name: "test".into(),
            sample_rate: 48_000,
            tempo: 120.0,
            tracks: vec![track("a", &a, 0, 96_000), track("b", &b, 48_000, 48_000)],
            buses: vec![Bus { id: "synth".into(), name: "synth".into(), colour: "#fff".into(), strip: Strip::default() }],
            master: Strip::default(),
            tail_seconds: 0.5,
            reference: None,
            sections: Vec::new(),
            key: None,
            loop_bars: None,
        }
    }

    #[test]
    fn a_range_renders_with_automation() {
        let dir = std::env::temp_dir().join("hk_render_range_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut s = session(&dir);
        s.tracks.truncate(1);
        // mute the tone from 1.25 s to 1.5 s, inside a range of 1.0 .. 1.75 s
        s.tracks[0].strip.automation = vec![Automation { from: 60_000, to: 72_000, change: Timed::Mute }];
        let (x, _) = render_range(&s, 48_000, 84_000, 24_000).unwrap();
        assert_eq!(x.len(), 36_000 * 2);
        let peak = |a: usize, b: usize| x[a * 2..b * 2].iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(peak(0, 11_000) > 0.24, "before the mute");
        assert!(peak(12_600, 23_400) < 1e-6, "inside the mute");
        assert!(peak(25_000, 36_000) > 0.24, "after the mute");
        // the ramp is 10 ms (480 frames): half way down at its middle
        let mid = x[(12_000 + 240) * 2].abs();
        assert!(mid < 0.2, "ramped {mid}");
    }

    #[test]
    fn clips_place_parts_of_a_stem_anywhere() {
        let dir = std::env::temp_dir().join("hk_render_clip_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut s = session(&dir);
        s.tracks.truncate(1);
        // the stem's second half plays first, then its first half twice
        s.tracks[0].clips = vec![
            Clip { start: 0, source: 48_000, length: 48_000 },
            Clip { start: 48_000, source: 0, length: 48_000 },
            Clip { start: 144_000, source: 12_000, length: 24_000 },
        ];
        let rep = render(&s, &dir.join("r0001"), Keep::Master, |_| {}).unwrap();
        assert_eq!(rep.frames, 168_000 + 24_000);
        let mut r = hound::WavReader::open(dir.join("r0001/master.wav")).unwrap();
        let x: Vec<f32> = r.samples::<f32>().map(|s| s.unwrap()).collect();
        let peak = |a: usize, b: usize| x[a * 2..b * 2].iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(peak(1_000, 47_000) > 0.24 && peak(49_000, 95_000) > 0.24);
        // the gap between the second and third clip is silent
        assert!(peak(97_000, 143_000) < 1e-6);
        assert!(peak(145_000, 167_000) > 0.24);
        // a hard cut fades in: the first frames of the third clip are quiet
        assert!(peak(144_000, 144_010) < 0.05);
    }

    #[test]
    fn a_render_places_stems_at_their_offsets_and_measures_the_master() {
        let dir = std::env::temp_dir().join("hk_render_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let s = session(&dir);
        let rep = render(&s, &dir.join("r0001"), Keep::Master, |_| {}).unwrap();
        assert_eq!(rep.frames, 96_000 + 24_000);

        let mut r = hound::WavReader::open(dir.join("r0001/master.wav")).unwrap();
        let x: Vec<f32> = r.samples::<f32>().map(|s| s.unwrap()).collect();
        assert_eq!(x.len(), 120_000 * 2);
        // first second: tone a alone, centre-panned mono at unity in both channels
        let peak1 = x[..96_000].iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!((peak1 - 0.25).abs() < 0.002, "peak {peak1}");
        // second second: both tones
        let peak2 = x[96_000..192_000].iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(peak2 > 0.4, "peak {peak2}");
        // the tail is silent
        assert!(x[192_000..].iter().all(|v| v.abs() < 1e-6));

        let master = rep.bounces.iter().find(|b| b.kind == "master").unwrap();
        assert!(master.measurements.iter().any(|m| m.channel == "loudness.integrated"));
        // buses measured but not kept
        let bus = rep.bounces.iter().find(|b| b.kind == "bus").unwrap();
        assert!(bus.file.is_empty() && !bus.measurements.is_empty());
        assert!(!dir.join("r0001/bus-synth.wav").exists());

        let frames: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("r0001/frames.json")).unwrap()).unwrap();
        assert_eq!(frames["t"].as_array().unwrap().len(), 25);
        assert_eq!(next_revision(&dir), "r0002");
    }

    #[test]
    fn a_sidechained_bus_ducks_under_its_key() {
        use crate::daw::session::{CompressorParams, Effect, Insert};
        let dir = std::env::temp_dir().join("hk_render_sidechain_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut s = session(&dir);
        // b (a 220 Hz tone from 1 s to 2 s) is the key; a plays on the synth bus
        s.buses.push(Bus { id: "key".into(), name: "key".into(), colour: "#fff".into(), strip: Strip::default() });
        s.tracks[1].bus = "key".into();
        s.buses[0].strip.inserts.push(Insert {
            effect: Effect::Compressor(CompressorParams {
                threshold_db: -30.0,
                ratio: 10.0,
                attack_ms: 1.0,
                release_ms: 30.0,
                knee_db: 0.0,
                sidechain: vec!["b".into()],
                ..Default::default()
            }),
            bypass: false,
        });
        render(&s, &dir.join("r0001"), Keep::Buses, |_| {}).unwrap();
        let mut r = hound::WavReader::open(dir.join("r0001/bus-synth.wav")).unwrap();
        let x: Vec<f32> = r.samples::<f32>().map(|s| s.unwrap()).collect();
        let peak = |a: usize, b: usize| x[a * 2..b * 2].iter().fold(0f32, |m, v| m.max(v.abs()));
        // before the key, a plays at full level; under it, it ducks by ~16 dB
        assert!(peak(10_000, 40_000) > 0.24, "before the key {}", peak(10_000, 40_000));
        assert!(peak(60_000, 90_000) < 0.05, "under the key {}", peak(60_000, 90_000));
        // the key bus itself is untouched
        let mut r = hound::WavReader::open(dir.join("r0001/bus-key.wav")).unwrap();
        let k: Vec<f32> = r.samples::<f32>().map(|s| s.unwrap()).collect();
        assert!(k[120_000..180_000].iter().fold(0f32, |m, v| m.max(v.abs())) > 0.24);
    }

    #[test]
    fn a_tap_hears_one_strip_whatever_else_is_muted_or_soloed() {
        let dir = std::env::temp_dir().join("hk_render_tap_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut s = session(&dir);
        // b is soloed and a is muted: a's own shape is still its tone, 6 dB down at its fader
        s.tracks[1].strip.solo = true;
        s.tracks[0].strip.mute = true;
        s.tracks[0].strip.gain_db = -6.0;
        let peak = |x: &[f32]| x.iter().fold(0f32, |m, v| m.max(v.abs()));
        let a = render_tap(&s, &Tap::Track("a".into()), 0, 48_000, 0).unwrap();
        assert_eq!(a.len(), 96_000);
        assert!((peak(&a) - 0.25 * 0.5012).abs() < 0.002, "track a {}", peak(&a));
        // the bus hears what feeds it: a is muted, so only b from 1 s
        let bus = render_tap(&s, &Tap::Bus("synth".into()), 0, 96_000, 0).unwrap();
        assert!(peak(&bus[..96_000]) < 1e-6 && peak(&bus[96_000..]) > 0.2);
        // the master is the mix as heard
        let m = render_tap(&s, &Tap::Master, 48_000, 96_000, 0).unwrap();
        assert!(peak(&m) > 0.2);
        assert!(render_tap(&s, &Tap::Track("nope".into()), 0, 10, 0).is_err());
        assert_eq!(Tap::parse("bus:synth").unwrap(), Tap::Bus("synth".into()));
        assert!(Tap::parse("synth").is_err());
    }

    #[test]
    fn mute_and_solo_decide_what_is_heard() {
        let dir = std::env::temp_dir().join("hk_render_solo_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut s = session(&dir);
        s.tracks[1].strip.solo = true;
        render(&s, &dir.join("r0001"), Keep::Master, |_| {}).unwrap();
        let mut r = hound::WavReader::open(dir.join("r0001/master.wav")).unwrap();
        let x: Vec<f32> = r.samples::<f32>().map(|s| s.unwrap()).collect();
        // track a is not soloed, so the first second is silent
        assert!(x[..96_000].iter().all(|v| v.abs() < 1e-6));
        assert!(x[96_000..192_000].iter().any(|v| v.abs() > 0.2));
    }
}
