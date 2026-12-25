//! The session: what plays, where, and through what.
//!
//! A session is a project's `session.json`. It is the whole mix as data:
//! tracks (one per stem, placed at a sample offset, or cut into clips that
//! place parts of the stem anywhere in the song), the song's sections, buses
//! the tracks feed, and the master. Every strip carries gain, pan, mute, solo and a chain of
//! inserts. The renderer reads nothing else, so two renders of the same
//! session and the same stems are the same bytes.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Session {
    pub name: String,
    pub sample_rate: u32,
    /// Beats per minute. Used by tempo-synced inserts and by the bar column
    /// of the frame table; it does not move audio.
    pub tempo: f64,
    pub tracks: Vec<Track>,
    pub buses: Vec<Bus>,
    pub master: Strip,
    /// Seconds rendered after the last stem ends, so delay and reverb tails
    /// are not cut off.
    #[serde(default = "default_tail")]
    pub tail_seconds: f64,
    /// The finished record the mix is measured against: played for A/B and
    /// measured, never summed into the render.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<Reference>,
    /// The song's form: named spans of bars (intro, drop 1, ...). Empty
    /// until the session has been arranged.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sections: Vec<Section>,
    /// The song's key (`F minor`), set by an edit line `key = F minor`.
    /// Samples in the library are tuned to it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
    /// The bars Play goes round (first and last, counted from 1), set by an
    /// edit line `loop = bars 1-16`. It says how the song is played while it
    /// is worked on; a render is the whole song either way.
    #[serde(rename = "loop", default, skip_serializing_if = "Option::is_none")]
    pub loop_bars: Option<(u32, u32)>,
}

/// A named span of the song, in bars from the session origin (bar 0 starts
/// at sample 0). `end_bar` is exclusive.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Section {
    pub id: String,
    pub name: String,
    /// intro, build, drop, break, outro
    pub kind: String,
    pub start_bar: u32,
    pub end_bar: u32,
    /// Where the section's material comes from: "stems" when the stems hold
    /// it at this position, "repeat" when clips repeat earlier stem bars here,
    /// "reference" when only the reference holds it.
    #[serde(default)]
    pub source: String,
}

/// Part of a stem placed in the song: `length` frames read from `source`
/// (frames into the stem file) and played from `start` (frames from the
/// session origin).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct Clip {
    pub start: u64,
    pub source: u64,
    pub length: u64,
}

impl Clip {
    pub fn end(&self) -> u64 {
        self.start + self.length
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Reference {
    pub name: String,
    pub file: String,
    /// Where the reference starts, in samples from the session origin.
    #[serde(default)]
    pub offset: u64,
    pub frames: u64,
    pub channels: u16,
    pub sample_rate: u32,
}

fn default_tail() -> f64 {
    4.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Track {
    /// Stable identity: a slug of the name, unique within the session.
    pub id: String,
    pub name: String,
    /// Absolute path of the stem.
    pub file: String,
    pub role: String,
    pub colour: String,
    /// Where the stem starts, in samples from the session origin.
    pub offset: u64,
    /// Length of the stem in samples (frames).
    pub frames: u64,
    pub channels: u16,
    /// The bus this track feeds, by bus id.
    pub bus: String,
    /// Where parts of the stem play. Empty means the whole stem plays once,
    /// from `offset`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub clips: Vec<Clip>,
    #[serde(flatten)]
    pub strip: Strip,
}

impl Track {
    /// The clips that play, in song order: the stored ones, or the whole
    /// stem at its offset.
    pub fn placed(&self) -> Vec<Clip> {
        if self.clips.is_empty() {
            vec![Clip { start: self.offset, source: 0, length: self.frames }]
        } else {
            let mut c = self.clips.clone();
            c.sort_by_key(|c| c.start);
            c
        }
    }

    /// Where the track's last sound ends, in frames from the origin.
    pub fn end(&self) -> u64 {
        self.placed().iter().map(Clip::end).max().unwrap_or(0)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Bus {
    pub id: String,
    pub name: String,
    pub colour: String,
    #[serde(flatten)]
    pub strip: Strip,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Strip {
    #[serde(default)]
    pub gain_db: f64,
    /// -1 hard left .. 0 centre .. +1 hard right.
    #[serde(default)]
    pub pan: f64,
    #[serde(default)]
    pub mute: bool,
    #[serde(default)]
    pub solo: bool,
    #[serde(default)]
    pub inserts: Vec<Insert>,
    /// Changes that hold only between two moments of the song.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub automation: Vec<Automation>,
}

/// A change to a strip that holds from `from` to `to` (frames from the
/// session origin), ramped in and out over 10 ms.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Automation {
    pub from: u64,
    pub to: u64,
    #[serde(flatten)]
    pub change: Timed,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Timed {
    /// The insert at `index` is heard only inside the window (it runs
    /// throughout, so its tail is warm; outside the window the dry signal
    /// passes).
    Insert { index: usize },
    /// The strip's gain changes by `db` inside the window.
    Gain { db: f64 },
    /// The strip is silent inside the window.
    Mute,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Insert {
    #[serde(flatten)]
    pub effect: Effect,
    #[serde(default)]
    pub bypass: bool,
}

/// The built-in processors. Each one's parameters default to a neutral or
/// conventional setting, so `{"type": "compressor"}` is a complete insert.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Effect {
    Eq(EqParams),
    Compressor(CompressorParams),
    Saturate(SaturateParams),
    Delay(DelayParams),
    Reverb(ReverbParams),
    Width(WidthParams),
    Limiter(LimiterParams),
    Clip(ClipParams),
}

impl Effect {
    pub fn kind(&self) -> &'static str {
        match self {
            Effect::Eq(_) => "eq",
            Effect::Compressor(_) => "compressor",
            Effect::Saturate(_) => "saturate",
            Effect::Delay(_) => "delay",
            Effect::Reverb(_) => "reverb",
            Effect::Width(_) => "width",
            Effect::Limiter(_) => "limiter",
            Effect::Clip(_) => "clip",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct EqParams {
    /// High-pass corner in Hz; 0 is off.
    pub hp_hz: f64,
    pub low_hz: f64,
    pub low_db: f64,
    pub mid_hz: f64,
    pub mid_db: f64,
    pub mid_q: f64,
    pub high_hz: f64,
    pub high_db: f64,
    /// Low-pass corner in Hz; 0 is off.
    pub lp_hz: f64,
}

impl Default for EqParams {
    fn default() -> Self {
        Self {
            hp_hz: 0.0,
            low_hz: 100.0,
            low_db: 0.0,
            mid_hz: 1000.0,
            mid_db: 0.0,
            mid_q: 0.7,
            high_hz: 8000.0,
            high_db: 0.0,
            lp_hz: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CompressorParams {
    pub threshold_db: f64,
    pub ratio: f64,
    pub attack_ms: f64,
    pub release_ms: f64,
    pub knee_db: f64,
    pub makeup_db: f64,
    /// Dry/wet, 0..1. Below 1 is parallel compression.
    pub mix: f64,
    /// Sidechain: the detector listens to these tracks and buses (by id)
    /// instead of the strip's own signal, so the strip ducks under them.
    /// A track is keyed post-fader, a bus by what feeds it. Heard only on a
    /// bus or the master; a keyed compressor on a track is skipped.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub sidechain: Vec<String>,
}

impl Default for CompressorParams {
    fn default() -> Self {
        Self {
            threshold_db: -18.0,
            ratio: 4.0,
            attack_ms: 10.0,
            release_ms: 120.0,
            knee_db: 6.0,
            makeup_db: 0.0,
            mix: 1.0,
            sidechain: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SaturateParams {
    pub drive_db: f64,
    pub output_db: f64,
    pub mix: f64,
}

impl Default for SaturateParams {
    fn default() -> Self {
        Self { drive_db: 6.0, output_db: 0.0, mix: 1.0 }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DelayParams {
    /// Delay in beats at the session tempo. Ignored when `time_ms` > 0.
    pub beats: f64,
    pub time_ms: f64,
    pub feedback: f64,
    /// Low-pass in the feedback path, Hz.
    pub damp_hz: f64,
    pub mix: f64,
    /// Alternate repeats between channels.
    pub ping_pong: bool,
}

impl Default for DelayParams {
    fn default() -> Self {
        Self { beats: 0.75, time_ms: 0.0, feedback: 0.35, damp_hz: 6000.0, mix: 0.2, ping_pong: true }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ReverbParams {
    /// 0..1, the room size.
    pub size: f64,
    /// 0..1, high-frequency absorption.
    pub damping: f64,
    pub predelay_ms: f64,
    pub width: f64,
    pub mix: f64,
}

impl Default for ReverbParams {
    fn default() -> Self {
        Self { size: 0.7, damping: 0.4, predelay_ms: 15.0, width: 1.0, mix: 0.2 }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WidthParams {
    /// Side gain: 0 is mono, 1 unchanged, 2 twice as wide.
    pub width: f64,
    /// Below this frequency the side signal is removed; 0 is off.
    pub mono_below_hz: f64,
}

impl Default for WidthParams {
    fn default() -> Self {
        Self { width: 1.0, mono_below_hz: 0.0 }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LimiterParams {
    /// Sample-peak ceiling in dBFS. This is a sample-peak limiter: the true
    /// peak can sit above it, and the measured `loudness.true_peak` says by
    /// how much.
    pub ceiling_db: f64,
    pub release_ms: f64,
    pub lookahead_ms: f64,
    /// Gain applied before limiting.
    pub input_db: f64,
}

impl Default for LimiterParams {
    fn default() -> Self {
        Self { ceiling_db: -1.0, release_ms: 80.0, lookahead_ms: 5.0, input_db: 0.0 }
    }
}

/// A soft clipper, oversampled 4x: the signal passes untouched up to `knee_db`
/// under the ceiling, then bends on a tanh shoulder that never reaches past it.
/// Before a limiter it takes the tips of stacked transients (kick, snare, bass
/// attacks on the same step) so the limiter only has to hold what is left.
/// Its filters delay the strip by 32 samples.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ClipParams {
    /// Gain applied before clipping.
    pub input_db: f64,
    /// The level the shoulder approaches, in dBFS.
    pub ceiling_db: f64,
    /// How far under the ceiling the bend starts; below it nothing changes.
    pub knee_db: f64,
}

impl Default for ClipParams {
    fn default() -> Self {
        Self { input_db: 0.0, ceiling_db: -1.0, knee_db: 3.0 }
    }
}

impl Session {
    /// Total samples a render covers: the last clip's end plus the tail.
    pub fn length(&self) -> u64 {
        let end = self.tracks.iter().map(Track::end).max().unwrap_or(0);
        end + (self.tail_seconds.max(0.0) * self.sample_rate as f64) as u64
    }

    /// Frames per bar (fractional): four beats at the session tempo.
    pub fn bar_frames(&self) -> f64 {
        4.0 * 60.0 / self.tempo.max(1.0) * self.sample_rate as f64
    }

    /// The first frame of bar `b`.
    pub fn bar_start(&self, b: u32) -> u64 {
        (b as f64 * self.bar_frames()).round() as u64
    }

    pub fn any_solo(&self) -> bool {
        self.tracks.iter().any(|t| t.strip.solo) || self.buses.iter().any(|b| b.strip.solo)
    }
}

/// A file-system- and URL-safe identity for a name.
pub fn slug(name: &str) -> String {
    let mut out = String::new();
    let mut dash = false;
    for c in name.chars().flat_map(|c| c.to_lowercase()) {
        let c = match c {
            'ä' => 'a',
            'ö' => 'o',
            'ü' => 'u',
            'ß' => 's',
            c => c,
        };
        if c.is_ascii_alphanumeric() {
            out.push(c);
            dash = false;
        } else if !dash && !out.is_empty() {
            out.push('-');
            dash = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    if out.is_empty() {
        "track".into()
    } else {
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_insert_needs_only_its_type() {
        let i: Insert = serde_json::from_str(r#"{"type":"compressor"}"#).unwrap();
        assert!(!i.bypass);
        match i.effect {
            Effect::Compressor(c) => assert_eq!(c.ratio, 4.0),
            _ => panic!("wrong effect"),
        }
        let i: Insert =
            serde_json::from_str(r#"{"type":"eq","hp_hz":30,"bypass":true}"#).unwrap();
        assert!(i.bypass);
        match i.effect {
            Effect::Eq(e) => {
                assert_eq!(e.hp_hz, 30.0);
                assert_eq!(e.mid_q, 0.7);
            }
            _ => panic!("wrong effect"),
        }
    }

    #[test]
    fn slugs_are_stable_and_safe() {
        assert_eq!(slug("Sub Bass FÄT HOOK"), "sub-bass-fat-hook");
        assert_eq!(slug("Kick Drum (clipped) Drums"), "kick-drum-clipped-drums");
        assert_eq!(slug("  ++ "), "track");
    }
}
