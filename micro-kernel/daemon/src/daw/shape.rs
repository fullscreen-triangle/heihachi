//! The shape of a sound, and a chain worked on it.
//!
//! Anything the studio can play has a shape: a track, a bus, the master, or
//! a sample that is not in the song yet. The shape is three measurements of
//! one stretch of it, on axes that share one level scale (dBFS):
//!
//! - the surface: time by frequency, each cell the peak of one band in one
//!   slice of time. A band is read through a band-pass with unity gain at its
//!   centre, so a tone at -6 dBFS stands 6 dB under full scale on the surface;
//! - the envelope: time by level, the sample peak (and the RMS) of each slice;
//! - the spectrum: frequency by level, each band's highest level.
//!
//! Inserts are cuts on that solid. A clipper or a limiter is a level plane the
//! envelope cannot pass; a compressor's threshold is a plane it is pushed
//! back towards; an EQ's high-pass and low-pass are walls across frequency and
//! its bands are pulls on the spectrum; a sample's start and end are walls
//! across time. So the chain can be worked on as geometry.
//!
//! The page moves the cuts; this module answers with two things. The lines of
//! an edit script that turn the strip's chain into the one wanted
//! ([`chain_lines`]), and the shape *measured* through that chain: the lines
//! are run on a copy of the session, the strip is rendered by the same
//! renderer as a bounce, and the result is read again. What is drawn after a
//! cut is therefore what the kernel will play, never a picture of the
//! gesture. Nothing is written: the lines change the session only when they
//! are run as an edit script or filled as a plan of the profile.

use std::path::Path;

use serde::{Deserialize, Serialize};

use super::dsp::Biquad;
use super::edit;
use super::plan;
use super::render::{self, Tap};
use super::session::{Insert, Session, Strip};

/// Bands per octave, from `LOW_HZ` up.
pub const PER_OCTAVE: usize = 6;
pub const LOW_HZ: f64 = 25.0;
pub const HIGH_HZ: f64 = 16_000.0;
/// What silence reads as.
pub const FLOOR_DB: f32 = -96.0;
/// The most slices of time a shape has.
pub const MAX_COLS: usize = 128;
/// The longest stretch a shape reads.
pub const MAX_SECONDS: f64 = 32.0;
/// How far under its highest peak a sound still counts as sounding.
const DECAY_DB: f32 = 20.0;

#[derive(Debug, Clone, Serialize)]
pub struct Shape {
    pub seconds: f64,
    pub rate: u32,
    /// Slices of time.
    pub cols: usize,
    /// The centre of each band in Hz, low to high.
    pub bands: Vec<f64>,
    /// The surface, slice after slice: `grid[col * bands.len() + band]`, dBFS.
    pub grid: Vec<f32>,
    /// The envelope: each slice's sample peak, dBFS.
    pub peak: Vec<f32>,
    /// Each slice's RMS, dBFS.
    pub rms: Vec<f32>,
    /// The spectrum: each band's highest level over the stretch, dBFS.
    pub spectrum: Vec<f32>,
    pub peak_db: f64,
    /// RMS where it sounds (slices within 60 dB of the loudest).
    pub rms_db: f64,
    pub crest_db: f64,
    /// Seconds from the first slice within 1 dB of the highest peak to the
    /// last slice within 20 dB of it: for a single hit, how long it lasts.
    pub decay_s: f64,
}

fn db(x: f64) -> f32 {
    if x > 1.6e-5 {
        (20.0 * x.log10()) as f32
    } else {
        FLOOR_DB
    }
}

fn tenth(x: f32) -> f32 {
    (x * 10.0).round() / 10.0
}

/// The band centres for a sample rate.
pub fn bands(rate: u32) -> Vec<f64> {
    let top = HIGH_HZ.min(rate as f64 * 0.45);
    (0..)
        .map(|k| LOW_HZ * 2f64.powf(k as f64 / PER_OCTAVE as f64))
        .take_while(|f| *f <= top * 1.0001)
        .collect()
}

/// Read the shape of interleaved stereo.
pub fn analyse(audio: &[f32], rate: u32) -> Shape {
    analyse_after(audio, rate, 0)
}

/// Read the shape of interleaved stereo that begins `lead` frames before the
/// stretch. The lead is heard by the band filters and not drawn: a stretch
/// that starts in the middle of a sound would otherwise begin with a click
/// in every band, which is the filters starting and not the sound.
pub fn analyse_after(audio: &[f32], rate: u32, lead: usize) -> Shape {
    let lead = lead.min(audio.len() / 2);
    let (warm, audio) = audio.split_at(lead * 2);
    let frames = audio.len() / 2;
    let centres = bands(rate);
    let nb = centres.len();
    let cols = if frames == 0 { 0 } else { (frames / 96).clamp(16, MAX_COLS).min(frames) };
    let col_of = |i: usize| (i * cols / frames.max(1)).min(cols.saturating_sub(1));
    let mut peak = vec![0f64; cols];
    let mut sq = vec![0f64; cols];
    let mut count = vec![0usize; cols];
    for i in 0..frames {
        let (l, r) = (audio[2 * i] as f64, audio[2 * i + 1] as f64);
        let c = col_of(i);
        peak[c] = peak[c].max(l.abs()).max(r.abs());
        sq[c] += 0.5 * (l * l + r * r);
        count[c] += 1;
    }
    // each band: a quarter-octave band-pass, twice, on each channel
    let fs = rate as f64;
    let q = 0.644 / (2f64.powf(0.125) - 2f64.powf(-0.125));
    let one = |f: f64| -> Vec<f32> {
        let mut filters = [Biquad::bandpass(f, q, fs); 4];
        for x in warm.chunks_exact(2) {
            let l = filters[0].tick(x[0] as f64);
            filters[1].tick(l);
            let r = filters[2].tick(x[1] as f64);
            filters[3].tick(r);
        }
        let mut top = vec![0f64; cols];
        for i in 0..frames {
            let l = filters[0].tick(audio[2 * i] as f64);
            let l = filters[1].tick(l);
            let r = filters[2].tick(audio[2 * i + 1] as f64);
            let r = filters[3].tick(r);
            let c = col_of(i);
            top[c] = top[c].max(l.abs()).max(r.abs());
        }
        top.into_iter().map(db).collect()
    };
    let threads = std::thread::available_parallelism().map_or(2, |n| n.get()).clamp(1, 8);
    let per = nb.div_ceil(threads).max(1);
    let by_band: Vec<Vec<f32>> = std::thread::scope(|scope| {
        let handles: Vec<_> = centres.chunks(per).map(|chunk| scope.spawn(|| chunk.iter().map(|f| one(*f)).collect::<Vec<_>>())).collect();
        handles.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
    });
    let mut grid = vec![FLOOR_DB; cols * nb];
    let mut spectrum = vec![FLOOR_DB; nb];
    for (b, levels) in by_band.iter().enumerate() {
        for (c, v) in levels.iter().enumerate() {
            grid[c * nb + b] = tenth(*v);
            spectrum[b] = spectrum[b].max(tenth(*v));
        }
    }
    let top = peak.iter().cloned().fold(0f64, f64::max);
    let mean: Vec<f64> = sq.iter().zip(&count).map(|(s, n)| s / (*n).max(1) as f64).collect();
    let loudest = mean.iter().cloned().fold(0f64, f64::max);
    let sounding: Vec<f64> = mean.iter().cloned().filter(|m| *m > loudest * 1e-6).collect();
    let rms = (sounding.iter().sum::<f64>() / sounding.len().max(1) as f64).sqrt();
    // the attack: the first slice within 1 dB of the highest peak
    let peak_col = peak.iter().position(|p| db(*p) >= db(top) - 1.0).unwrap_or(0);
    let last = peak.iter().rposition(|p| db(*p) >= db(top) - DECAY_DB).unwrap_or(peak_col);
    let seconds = frames as f64 / fs;
    let (peak_db, rms_db) = (db(top) as f64, db(rms) as f64);
    Shape {
        seconds,
        rate,
        cols,
        bands: centres.iter().map(|f| (f * 10.0).round() / 10.0).collect(),
        grid,
        peak: peak.iter().map(|p| tenth(db(*p))).collect(),
        rms: mean.iter().map(|m| tenth(db(m.sqrt()))).collect(),
        spectrum,
        peak_db: (peak_db * 100.0).round() / 100.0,
        rms_db: (rms_db * 100.0).round() / 100.0,
        crest_db: ((peak_db - rms_db) * 100.0).round() / 100.0,
        decay_s: if cols == 0 { 0.0 } else { (last + 1).saturating_sub(peak_col) as f64 * seconds / cols as f64 },
    }
}

/// The spectrum by octave: the highest band of each, for words and the
/// assistant.
pub fn octaves(shape: &Shape) -> Vec<(f64, f32)> {
    shape
        .bands
        .chunks(PER_OCTAVE)
        .zip(shape.spectrum.chunks(PER_OCTAVE))
        .map(|(f, v)| (f[0], v.iter().cloned().fold(FLOOR_DB, f32::max)))
        .collect()
}

// ── the chain as lines ─────────────────────────────────────────────────

/// An insert of the chain wanted: the insert, and which insert of the
/// strip's chain it was (`was`, counted from 0) when it is not new.
#[derive(Debug, Clone)]
pub struct Wanted {
    pub insert: Insert,
    pub was: Option<usize>,
}

impl Wanted {
    /// From the page: an insert as JSON, with `was` beside its parameters.
    pub fn from_value(v: &serde_json::Value) -> Result<Self, String> {
        let mut o = v.as_object().cloned().ok_or("an insert is an object with a type")?;
        let was = match o.remove("was") {
            None | Some(serde_json::Value::Null) => None,
            Some(w) => Some(w.as_u64().ok_or("was: the insert's number in the strip's chain, from 0")? as usize),
        };
        let insert = serde_json::from_value::<Insert>(serde_json::Value::Object(o)).map_err(|e| format!("insert: {e}"))?;
        Ok(Self { insert, was })
    }
}

/// How an edit script names a strip.
pub fn head(tap: &Tap) -> String {
    match tap {
        Tap::Master => "master".into(),
        Tap::Bus(id) => format!("bus {id}"),
        Tap::Track(id) => format!("track {id}"),
    }
}

fn word(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::Bool(b) => if *b { "on" } else { "off" }.into(),
        serde_json::Value::Number(n) => n.as_f64().map(|x| format!("{x}")).unwrap_or_else(|| n.to_string()),
        serde_json::Value::Array(a) => format!("[{}]", a.iter().map(word).collect::<Vec<_>>().join(", ")),
        serde_json::Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// The edit-script lines that turn the chain `base` into `want`, one change
/// a line: parameters of kept inserts first (`set insert`), then inserts
/// taken out (highest number first, so the numbers before them hold), then
/// new inserts in order (`insert`), then the fader. Kept inserts stay in
/// their order; new ones go after them.
pub fn chain_lines(tap: &Tap, base: &Strip, want: &[Wanted], gain_db: Option<f64>) -> Result<Vec<String>, String> {
    let head = head(tap);
    let mut lines = Vec::new();
    let mut kept: Vec<usize> = Vec::new();
    for w in want {
        let Some(i) = w.was else { continue };
        let was = base.inserts.get(i).ok_or(format!("{head} has no insert {i}"))?;
        if kept.last().is_some_and(|last| *last >= i) {
            return Err(format!("{head}: inserts that are kept stay in their order (insert {i} is out of place)"));
        }
        kept.push(i);
        let (a, b) = (serde_json::to_value(was).map_err(|e| e.to_string())?, serde_json::to_value(&w.insert).map_err(|e| e.to_string())?);
        if a["type"] != b["type"] {
            lines.push(format!("{head}: replace insert {i} with {}", edit::insert_words(&w.insert)));
            continue;
        }
        let mut changed = Vec::new();
        if let (Some(a), Some(b)) = (a.as_object(), b.as_object()) {
            // every parameter either side names; one a side leaves out is at its default
            let defaults = serde_json::from_value::<Insert>(serde_json::json!({ "type": a["type"] })).ok().and_then(|d| serde_json::to_value(d).ok()).unwrap_or_default();
            let mut keys: Vec<&String> = a.keys().chain(b.keys()).filter(|k| *k != "type").collect();
            keys.sort();
            keys.dedup();
            for k in keys {
                let now = b.get(k).or_else(|| defaults.get(k.as_str()));
                if a.get(k).or_else(|| defaults.get(k.as_str())) != now {
                    if let Some(v) = now {
                        changed.push(format!("{k} {}", word(v)));
                    }
                }
            }
        }
        if !changed.is_empty() {
            lines.push(format!("{head}: set insert {i} {}", changed.join(" ")));
        }
    }
    for i in (0..base.inserts.len()).rev() {
        if !kept.contains(&i) {
            lines.push(format!("{head}: remove insert {i}"));
        }
    }
    for w in want.iter().filter(|w| w.was.is_none()) {
        lines.push(format!("{head}: insert {}", edit::insert_words(&w.insert)));
    }
    if let Some(g) = gain_db {
        if (g - base.gain_db).abs() > 1e-9 {
            lines.push(format!("{head}: gain = {}", (g * 100.0).round() / 100.0));
        }
    }
    Ok(lines)
}

// ── a shape of something in a project ──────────────────────────────────

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Request {
    /// `track:<id>`, `bus:<id>` or `master`.
    pub target: String,
    /// Edit lines that make the target when it is not in the session yet
    /// (a sample from the library: its `sample` and `track` lines).
    #[serde(default)]
    pub make: Vec<String>,
    /// Those lines as changed (a sample cut shorter, faded); the shape after
    /// is made by these and not by `make`.
    #[serde(default)]
    pub remake: Option<Vec<String>>,
    /// The chain wanted on the target: inserts, each with `was` when it is
    /// one of the strip's own. Left out, the chain stays as it is.
    #[serde(default)]
    pub chain: Option<Vec<serde_json::Value>>,
    /// Inserts to put after the strip's own, when `chain` is left out.
    #[serde(default)]
    pub add: Vec<serde_json::Value>,
    #[serde(default)]
    pub gain_db: Option<f64>,
    /// The stretch, in seconds of the song. Left out: from where the target
    /// first sounds, four bars or to its end.
    #[serde(default)]
    pub from: Option<f64>,
    #[serde(default)]
    pub to: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Side {
    pub shape: Shape,
    /// The strip's chain and fader on this side.
    pub chain: Vec<Insert>,
    pub gain_db: f64,
    #[serde(skip)]
    pub audio: Vec<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Report {
    pub target: String,
    pub from: f64,
    pub to: f64,
    /// The stretch in bars, counted from 1 (the end is where it stops).
    pub bars: [f64; 2],
    pub tempo: f64,
    pub before: Side,
    /// With the lines run; absent when they change nothing.
    pub after: Option<Side>,
    /// The whole script of the change: the lines that make the target (as
    /// changed), then the chain's.
    pub lines: Vec<String>,
    /// The chain's lines alone.
    pub chain_lines: Vec<String>,
    /// What each line did, in words.
    pub done: Vec<String>,
    /// The stretch in frames, for whoever keeps the unchanged side.
    #[serde(skip)]
    pub frames: (u64, u64),
}

/// The side as it is, from an earlier asking with the same session, target,
/// making lines and stretch: it is not rendered or read again.
pub struct Known {
    pub side: Side,
    pub frames: (u64, u64),
}

fn strip_of<'a>(s: &'a Session, tap: &Tap) -> Result<&'a Strip, String> {
    match tap {
        Tap::Master => Ok(&s.master),
        Tap::Bus(id) => s.buses.iter().find(|b| b.id == *id).map(|b| &b.strip).ok_or(format!("no bus {id}")),
        Tap::Track(id) => s.tracks.iter().find(|t| t.id == *id).map(|t| &t.strip).ok_or(format!("no track {id}")),
    }
}

/// One side: the strip rendered over the stretch and read. The render starts
/// up to a second early so the strip's own chain is running, and the last
/// quarter second of that is given to the analysis to warm its filters.
fn hear(s: &Session, tap: &Tap, from: u64, to: u64) -> Result<Side, String> {
    let rate = s.sample_rate as u64;
    let lead = (rate / 4).min(from);
    let preroll = rate.min(from) - lead;
    let mut audio = render::render_tap(s, tap, from - lead, to, preroll)?;
    let shape = analyse_after(&audio, s.sample_rate, lead as usize);
    audio.drain(..(lead as usize * 2).min(audio.len()));
    let strip = strip_of(s, tap)?;
    Ok(Side { shape, chain: strip.inserts.clone(), gain_db: strip.gain_db, audio })
}

/// Where a target first sounds, and four bars on or its end, in frames.
fn default_range(s: &Session, tap: &Tap) -> Result<(u64, u64), String> {
    let tracks: Vec<&super::session::Track> = match tap {
        Tap::Master => s.tracks.iter().collect(),
        Tap::Bus(id) => s.tracks.iter().filter(|t| t.bus == *id).collect(),
        Tap::Track(id) => s.tracks.iter().filter(|t| t.id == *id).collect(),
    };
    let start = tracks.iter().filter_map(|t| t.placed().first().map(|c| c.start)).min().ok_or("nothing plays there yet")?;
    let end = tracks.iter().map(|t| t.end()).max().unwrap_or(start);
    Ok((start, end.min(start + (4.0 * s.bar_frames()).round() as u64)))
}

/// The shape of a target as it is, and under the change asked for.
pub fn shape(session: &Session, dir: &Path, req: &Request) -> Result<Report, String> {
    shape_from(session, dir, req, None)
}

/// As [`shape`], with the side as it is already known (a cut being dragged
/// asks many times; only the cut side changes).
pub fn shape_from(session: &Session, dir: &Path, req: &Request, known: Option<Known>) -> Result<Report, String> {
    let tap = Tap::parse(&req.target)?;
    let rate = session.sample_rate;
    let fs = rate as f64;
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    let scratch = dir.join("bounces").join("shape").join(format!("{stamp:x}"));
    let mut known = known;
    let mut run = || -> Result<Report, String> {
        let (base, from, to, kept) = match known.take() {
            Some(k) => (Strip { inserts: k.side.chain.clone(), gain_db: k.side.gain_db, ..Default::default() }, k.frames.0, k.frames.1, k.side),
            None => {
                let before = if req.make.is_empty() { session.clone() } else { plan::realise_edits(session, &req.make, dir, &scratch.join("a"))?.0 };
                let (from, to) = match (req.from, req.to) {
                    (Some(a), Some(b)) => ((a.max(0.0) * fs).round() as u64, (b.max(0.0) * fs).round() as u64),
                    _ => default_range(&before, &tap)?,
                };
                let to = to.min(from + (MAX_SECONDS * fs) as u64);
                if to <= from {
                    return Err("the stretch is empty: give bars that hold something".into());
                }
                let strip = strip_of(&before, &tap)?;
                let side = hear(&before, &tap, from, to)?;
                (strip.clone(), from, to, side)
            }
        };
        let chain_lines = match &req.chain {
            Some(c) => {
                let want = c.iter().map(Wanted::from_value).collect::<Result<Vec<_>, _>>()?;
                chain_lines(&tap, &base, &want, req.gain_db)?
            }
            None => {
                let mut want: Vec<Wanted> = base.inserts.iter().enumerate().map(|(i, x)| Wanted { insert: x.clone(), was: Some(i) }).collect();
                for v in &req.add {
                    want.push(Wanted { was: None, ..Wanted::from_value(v)? });
                }
                chain_lines(&tap, &base, &want, req.gain_db)?
            }
        };
        let made = req.remake.as_ref().unwrap_or(&req.make);
        let lines: Vec<String> = made.iter().cloned().chain(chain_lines.iter().cloned()).collect();
        let changes = !chain_lines.is_empty() || req.remake.as_ref().is_some_and(|r| *r != req.make);
        let (after, done) = if changes {
            let (s, done) = plan::realise_edits(session, &lines, dir, &scratch.join("b"))?;
            (Some(hear(&s, &tap, from, to)?), done)
        } else {
            (None, Vec::new())
        };
        let bar = session.bar_frames();
        Ok(Report {
            target: req.target.clone(),
            from: from as f64 / fs,
            to: to as f64 / fs,
            bars: [((from as f64 / bar + 1.0) * 1000.0).round() / 1000.0, ((to as f64 / bar + 1.0) * 1000.0).round() / 1000.0],
            tempo: session.tempo,
            before: kept,
            after,
            lines,
            chain_lines,
            done,
            frames: (from, to),
        })
    };
    let out = run();
    let _ = std::fs::remove_dir_all(&scratch);
    // and the folder the scratch was in, when nothing else is in it
    let _ = std::fs::remove_dir(dir.join("bounces").join("shape"));
    out
}

/// A report in a few lines of words.
pub fn describe(r: &Report) -> Vec<String> {
    let b = &r.before.shape;
    let mut out = vec![format!("{} · bars {}–{} · {:.3} s", r.target, r.bars[0], r.bars[1], b.seconds)];
    let row = |name: &str, unit: &str, before: f64, after: Option<f64>| match after {
        Some(a) => format!("{name} {before:.1} → {a:.1} {unit} ({:+.1})", a - before),
        None => format!("{name} {before:.1} {unit}"),
    };
    let a = r.after.as_ref().map(|s| &s.shape);
    out.push(row("peak", "dBFS", b.peak_db, a.map(|s| s.peak_db)));
    out.push(row("rms", "dBFS", b.rms_db, a.map(|s| s.rms_db)));
    out.push(row("crest", "dB", b.crest_db, a.map(|s| s.crest_db)));
    out.push(match a {
        Some(s) => format!("within 20 dB of the peak for {:.3} → {:.3} s", b.decay_s, s.decay_s),
        None => format!("within 20 dB of the peak for {:.3} s", b.decay_s),
    });
    let oct = |s: &Shape| octaves(s).iter().map(|(f, v)| format!("{:.0} Hz {:.0}", f, v)).collect::<Vec<_>>().join(", ");
    out.push(format!("by octave, dBFS: {}", oct(b)));
    if let Some(s) = a {
        out.push(format!("after: {}", oct(s)));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::daw::session::{Bus, ClipParams, Effect, EqParams, Track};
    use std::f64::consts::PI;

    fn tone(hz: f64, amp: f64, frames: usize, rate: u32) -> Vec<f32> {
        (0..frames).flat_map(|i| {
            let v = (amp * (2.0 * PI * hz * i as f64 / rate as f64).sin()) as f32;
            [v, v]
        }).collect()
    }

    #[test]
    fn a_tone_stands_at_its_own_level_on_every_axis() {
        // a band centre: 25 * 2^(32/6) = 1007.9 Hz, at -6 dBFS
        let rate = 48_000;
        let f = LOW_HZ * 2f64.powf(32.0 / 6.0);
        let s = analyse(&tone(f, 0.5012, 48_000, rate), rate);
        assert_eq!(s.cols, MAX_COLS);
        assert_eq!(s.grid.len(), s.cols * s.bands.len());
        assert!((s.peak_db + 6.0).abs() < 0.05, "peak {}", s.peak_db);
        assert!((s.spectrum[32] + 6.0).abs() < 0.2, "its band {}", s.spectrum[32]);
        // the surface in the middle of the stretch, the envelope there too
        let mid = 64 * s.bands.len() + 32;
        assert!((s.grid[mid] + 6.0).abs() < 0.2 && (s.peak[64] + 6.0).abs() < 0.2);
        // two octaves away the band is far under it once the tone is steady. (Its
        // onset is a click, which every band hears: the spectrum keeps that.)
        let (low, high) = (s.grid[64 * s.bands.len() + 20], s.grid[64 * s.bands.len() + 44]);
        assert!(low < -45.0 && high < -45.0, "{low} {high}");
        assert!(s.spectrum[20] < -30.0 && s.spectrum[44] < -30.0, "{} {}", s.spectrum[20], s.spectrum[44]);
        // a steady tone: crest 3 dB, sounding to the end
        assert!((s.crest_db - 3.01).abs() < 0.1, "crest {}", s.crest_db);
        assert!(s.decay_s > 0.9);
        assert_eq!(analyse(&[], rate).cols, 0);
        // a stretch cut out of the middle of the tone begins with the filters' own
        // click in every band; with the quarter second before it as a lead, it does not
        let audio = tone(f, 0.5012, 48_000, rate);
        let cold = analyse(&audio[24_001 * 2..], rate);
        let warm = analyse_after(&audio[12_001 * 2..], rate, 12_000);
        assert_eq!(cold.cols, warm.cols);
        assert!(cold.spectrum[20] > -45.0 && warm.spectrum[20] < -48.0, "two octaves under: cold {} warm {}", cold.spectrum[20], warm.spectrum[20]);
        assert!((warm.spectrum[32] + 6.0).abs() < 0.2 && (warm.seconds - cold.seconds).abs() < 1e-9);
    }

    #[test]
    fn a_hit_is_short_and_its_decay_is_read() {
        // 60 Hz, gone in a tenth of a second, then silence to one second
        let rate = 48_000;
        let audio: Vec<f32> = (0..48_000).flat_map(|i| {
            let t = i as f64 / rate as f64;
            let v = (0.9 * (-t / 0.03).exp() * (2.0 * PI * 60.0 * t).sin()) as f32;
            [v, v]
        }).collect();
        let s = analyse(&audio, rate);
        assert!(s.decay_s > 0.03 && s.decay_s < 0.12, "decay {}", s.decay_s);
        assert!(s.crest_db > 6.0);
        let low = octaves(&s);
        let top = low.iter().cloned().fold((0.0, FLOOR_DB), |m, x| if x.1 > m.1 { x } else { m });
        assert!(top.0 < 100.0, "its loudest octave starts at {} Hz", top.0);
    }

    #[test]
    fn a_chain_becomes_lines_in_an_order_that_keeps_the_numbers() {
        let ins = |e: Effect| Insert { effect: e, bypass: false };
        let base = Strip {
            inserts: vec![ins(Effect::Eq(EqParams { hp_hz: 30.0, ..Default::default() })), ins(Effect::Clip(ClipParams::default())), ins(Effect::Eq(EqParams::default()))],
            ..Default::default()
        };
        let tap = Tap::Track("kick".into());
        // the first eq moved, the clipper taken out, the last eq kept, a clipper added, the fader down
        let want = vec![
            Wanted { insert: ins(Effect::Eq(EqParams { hp_hz: 45.0, mid_db: -3.0, ..Default::default() })), was: Some(0) },
            Wanted { insert: ins(Effect::Eq(EqParams::default())), was: Some(2) },
            Wanted { insert: ins(Effect::Clip(ClipParams { ceiling_db: -6.0, knee_db: 2.0, ..Default::default() })), was: None },
        ];
        let lines = chain_lines(&tap, &base, &want, Some(-2.0)).unwrap();
        assert_eq!(
            lines,
            vec![
                "track kick: set insert 0 hp_hz 45 mid_db -3",
                "track kick: remove insert 1",
                "track kick: insert clip ceiling_db -6 knee_db 2",
                "track kick: gain = -2",
            ]
        );
        // the lines are an edit script
        assert!(edit::parse(&lines.join("\n")).1.is_empty());
        // nothing wanted differently: no lines
        let same: Vec<Wanted> = base.inserts.iter().enumerate().map(|(i, x)| Wanted { insert: x.clone(), was: Some(i) }).collect();
        assert!(chain_lines(&tap, &base, &same, Some(0.0)).unwrap().is_empty());
        // kept inserts cannot change places, and must exist
        let swapped = vec![same[2].clone(), same[0].clone()];
        assert!(chain_lines(&tap, &base, &swapped, None).is_err());
        assert!(chain_lines(&tap, &base, &[Wanted { insert: same[0].insert.clone(), was: Some(7) }], None).is_err());
        // from the page: `was` beside the parameters
        let w = Wanted::from_value(&serde_json::json!({ "type": "clip", "ceiling_db": -4, "was": 1 })).unwrap();
        assert_eq!(w.was, Some(1));
        assert_eq!(chain_lines(&Tap::Master, &base, &[same[0].clone(), w, same[2].clone()], None).unwrap(), vec!["master: set insert 1 ceiling_db -4"]);
    }

    fn project(name: &str) -> (std::path::PathBuf, Session) {
        let dir = std::env::temp_dir().join(name);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("tone.wav");
        // 100 Hz at -3 dBFS with a 5 kHz tone 20 dB under it, two seconds
        let audio: Vec<f32> = (0..96_000).flat_map(|i| {
            let t = i as f64 / 48_000.0;
            let v = (0.7079 * (2.0 * PI * 100.0 * t).sin() + 0.0708 * (2.0 * PI * 5000.0 * t).sin()) as f32;
            [v, v]
        }).collect();
        edit::write_wav(&file, &audio, 48_000).unwrap();
        let s = Session {
            name: "t".into(),
            sample_rate: 48_000,
            tempo: 120.0,
            tracks: vec![Track { id: "tone".into(), name: "tone".into(), file: file.display().to_string(), role: "x".into(), colour: "#fff".into(), offset: 0, frames: 96_000, channels: 2, bus: "b".into(), clips: Vec::new(), strip: Strip::default() }],
            buses: vec![Bus { id: "b".into(), name: "b".into(), colour: "#fff".into(), strip: Strip::default() }],
            master: Strip::default(),
            tail_seconds: 0.5,
            reference: None,
            sections: Vec::new(),
            key: None,
            loop_bars: None,
        };
        (dir, s)
    }

    #[test]
    fn a_cut_is_measured_through_the_chain_and_written_as_lines() {
        let (dir, s) = project("hk_shape_test");
        // as it is: no lines, no after
        let r = shape(&s, &dir, &Request { target: "track:tone".into(), ..Default::default() }).unwrap();
        assert!(r.after.is_none() && r.lines.is_empty());
        assert_eq!(r.bars, [1.0, 2.0]);
        assert!((r.before.shape.peak_db + 2.4).abs() < 0.7, "peak {}", r.before.shape.peak_db);
        // a ceiling plane at -9 dBFS and a low-pass wall at 1 kHz
        let chain = vec![serde_json::json!({ "type": "eq", "lp_hz": 1000 }), serde_json::json!({ "type": "clip", "ceiling_db": -9, "knee_db": 1 })];
        let r = shape(&s, &dir, &Request { target: "track:tone".into(), chain: Some(chain), from: Some(0.5), to: Some(1.5), ..Default::default() }).unwrap();
        assert_eq!(r.lines, vec!["track tone: insert eq lp_hz 1000", "track tone: insert clip ceiling_db -9 knee_db 1"]);
        let (b, a) = (&r.before.shape, &r.after.as_ref().unwrap().shape);
        assert!(a.peak_db < -8.0 && a.peak_db > -10.5, "held near the ceiling: {}", a.peak_db);
        // the clipped 100 Hz tone lost crest
        assert!(a.crest_db < b.crest_db - 0.5, "crest {} -> {}", b.crest_db, a.crest_db);
        // behind the wall alone, the 5 kHz tone is gone. (Through the clipper as
        // well, the band holds the clipped tone's harmonics instead.)
        let wall = shape(&s, &dir, &Request { target: "track:tone".into(), chain: Some(vec![serde_json::json!({ "type": "eq", "lp_hz": 1000 })]), from: Some(0.5), to: Some(1.5), ..Default::default() }).unwrap();
        let band = b.bands.iter().position(|f| *f >= 5000.0).unwrap();
        let cut = wall.after.as_ref().unwrap().shape.spectrum[band];
        assert!(cut < b.spectrum[band] - 20.0, "5 kHz {} -> {}", b.spectrum[band], cut);
        assert_eq!(r.after.as_ref().unwrap().chain.len(), 2);
        assert_eq!(r.done.len(), 2);
        // nothing was written: the session is as it was and no scratch is left
        assert!(s.tracks[0].strip.inserts.is_empty());
        assert!(!dir.join("bounces").join("shape").exists());
        // the bus and the master have shapes too; an unknown target does not
        assert!(shape(&s, &dir, &Request { target: "bus:b".into(), ..Default::default() }).unwrap().before.shape.peak_db > -4.0);
        assert!(shape(&s, &dir, &Request { target: "master".into(), gain_db: Some(-6.0), ..Default::default() }).unwrap().lines == vec!["master: gain = -6"]);
        assert!(shape(&s, &dir, &Request { target: "track:nope".into(), ..Default::default() }).is_err());
        // the side as it is, kept from an earlier asking, is not read again: the same lines and the same cut side
        let req = Request { target: "track:tone".into(), chain: Some(vec![serde_json::json!({ "type": "clip", "ceiling_db": -9 })]), ..Default::default() };
        let first = shape(&s, &dir, &req).unwrap();
        let again = shape_from(&s, &dir, &req, Some(Known { side: first.before.clone(), frames: first.frames })).unwrap();
        assert_eq!(again.lines, first.lines);
        assert_eq!(again.after.unwrap().shape.grid, first.after.unwrap().shape.grid);
        assert_eq!((again.from, again.to), (first.from, first.to));
        // inserts to add, without naming the chain
        let r = shape(&s, &dir, &Request { target: "bus:b".into(), add: vec![serde_json::json!({ "type": "limiter", "ceiling_db": -12 })], ..Default::default() }).unwrap();
        assert_eq!(r.lines, vec!["bus b: insert limiter ceiling_db -12"]);
        assert!(r.after.unwrap().shape.peak_db <= -11.9);
    }

    #[test]
    fn a_sample_not_in_the_song_has_a_shape_through_the_lines_that_would_make_it() {
        let (dir, s) = project("hk_shape_make_test");
        let file = dir.join("tone.wav").display().to_string().replace('\\', "/");
        let make = vec![format!("sample hit = file \"{file}\" 0s to 1s"), "track hit = sample hit at bar 3".to_string()];
        // cut to its first quarter second, faded out
        let remake = vec![format!("sample hit = file \"{file}\" 0s to 0.25s fade 20ms"), make[1].clone()];
        let r = shape(&s, &dir, &Request { target: "track:hit".into(), make: make.clone(), remake: Some(remake.clone()), ..Default::default() }).unwrap();
        assert_eq!(r.bars[0], 3.0);
        // both sides are read over the same stretch, so what was cut off shows as gone
        let (b, a) = (&r.before.shape, &r.after.as_ref().unwrap().shape);
        assert!((b.seconds - 1.0).abs() < 0.01 && (a.seconds - 1.0).abs() < 0.01);
        assert!(b.decay_s > 0.9 && a.decay_s < 0.3, "decay {} -> {}", b.decay_s, a.decay_s);
        assert_eq!(r.lines, remake);
        // the project holds neither the sample nor the track
        assert!(!edit::sample_path(&dir, "hit").exists() && s.tracks.len() == 1);
    }
}
