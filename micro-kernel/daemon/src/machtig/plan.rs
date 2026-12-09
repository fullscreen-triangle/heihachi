//! What a checked set program means: per deck, what it plays when, what
//! its controls do, and which effects run on it, in set frames. The checker
//! builds it; the mixer plays it; the set's arrange view draws it.

use serde::Serialize;

use sangoma_dsp::chain::{Event, StageSpec};

use super::analysis::Analysis;

/// The deck controls a program can move: four in dB, the filter in -1..1.
pub const CONTROLS: [&str; 5] = ["gain", "low", "mid", "high", "filter"];
/// The most a deck control boosts.
pub const MAX_BOOST_DB: f64 = 6.0;
/// How far a deck can be pitched to match a tempo (a DJ deck's ±8 %).
pub const MAX_PITCH: f64 = 0.08;

/// What the checker needs to know about the set's tracks.
pub struct SetView<'a> {
    pub sample_rate: u32,
    pub tracks: Vec<TrackView<'a>>,
    /// Read a `.sgn` file (relative to the set) into a chain: stages, and
    /// its `set` lines at bars counted from the construct's first bar.
    pub sangoma: &'a dyn Fn(&str) -> Result<SgnChain, String>,
}

pub struct TrackView<'a> {
    pub id: &'a str,
    pub name: &'a str,
    /// The file name, as `deck a = "..."` usually names it.
    pub file_name: &'a str,
    pub analysis: Option<&'a Analysis>,
}

#[derive(Clone)]
pub struct SgnChain {
    pub specs: Vec<StageSpec>,
    /// (bars after the construct's first bar, event)
    pub events: Vec<(f64, Event)>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Timeline {
    pub tempo: f64,
    pub sample_rate: u32,
    pub bar_frames: f64,
    /// Frames the set runs: to the last deck's end.
    pub length: f64,
    pub decks: Vec<DeckPlan>,
    /// Each block's line and the frame it acts at, in program order.
    pub blocks: Vec<(usize, f64)>,
}

impl Timeline {
    /// Set bar (from 1, fractional) of a frame.
    pub fn bar_of(&self, frame: f64) -> f64 {
        frame / self.bar_frames + 1.0
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct DeckPlan {
    pub id: String,
    /// Index into the set's tracks.
    pub track: usize,
    pub track_id: String,
    pub segments: Vec<Segment>,
    pub controls: Vec<ControlEvent>,
    pub effects: Vec<EffectSpan>,
}

/// A stretch of set time in which the deck plays its track continuously (or
/// round a loop).
#[derive(Debug, Clone, Serialize)]
pub struct Segment {
    /// Set frames, `to` exclusive.
    pub from: f64,
    pub to: f64,
    /// Track seconds at `from`.
    pub pos: f64,
    /// Track seconds per set second (tempo match, and the two sample rates
    /// are handled by the mixer).
    pub rate: f64,
    /// (start, length) in track seconds, while held.
    pub looped: Option<(f64, f64)>,
    /// Continues the previous segment without a jump (a release).
    pub seamless: bool,
}

impl Segment {
    /// Track seconds at set frame `f`.
    pub fn pos_at(&self, f: f64, sr: f64) -> f64 {
        let p = self.pos + (f - self.from) / sr * self.rate;
        match self.looped {
            Some((s, len)) if len > 0.0 => s + (p - s).rem_euclid(len),
            _ => p,
        }
    }
}

/// A control moving from `start` to `end` between frames `from` and `to`
/// (a step when they are equal). The latest-starting event in force wins;
/// among equal starts, the later in the program.
#[derive(Debug, Clone, Serialize)]
pub struct ControlEvent {
    pub control: String,
    pub from: f64,
    pub to: f64,
    pub start: f64,
    pub end: f64,
    pub order: usize,
    pub line: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct EffectSpan {
    pub from: f64,
    pub to: f64,
    /// `sangoma "pads/stab.sgn"`, `pad repeat`
    pub label: String,
    pub line: usize,
    #[serde(skip)]
    pub specs: Vec<StageSpec>,
    /// Frames relative to `from`.
    #[serde(skip)]
    pub events: Vec<Event>,
}

/// The value of a deck control at frame `f`, from its events.
pub fn control_at(events: &[ControlEvent], control: &str, f: f64) -> f64 {
    let mut best: Option<&ControlEvent> = None;
    for e in events.iter().filter(|e| e.control == control && e.from <= f) {
        if best.map_or(true, |b| (e.from, e.order) >= (b.from, b.order)) {
            best = Some(e);
        }
    }
    match best {
        None => 0.0,
        Some(e) if f >= e.to || e.to <= e.from => e.end,
        Some(e) => ramp(e.start, e.end, (f - e.from) / (e.to - e.from)),
    }
}

/// Floor used when a dB ramp starts or ends at -inf: the ramp runs in dB
/// from here, and the -inf end is exact.
pub const RAMP_FLOOR_DB: f64 = -60.0;

/// A ramp's value a fraction `t` of the way: linear in dB (or in filter
/// position), with -inf taken as [`RAMP_FLOOR_DB`] on the way.
pub fn ramp(start: f64, end: f64, t: f64) -> f64 {
    if t >= 1.0 {
        return end;
    }
    if t <= 0.0 {
        return start;
    }
    let a = if start == f64::NEG_INFINITY { RAMP_FLOOR_DB } else { start };
    let b = if end == f64::NEG_INFINITY { RAMP_FLOOR_DB } else { end };
    a + (b - a) * t
}
