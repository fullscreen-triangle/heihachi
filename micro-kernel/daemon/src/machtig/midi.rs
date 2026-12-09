//! MIDI out: the set's values, sent as MIDI to a controller or another
//! program (a DJ program, lights, visuals).
//!
//! The messages come from the same timeline the mixer plays, so what is
//! sent is what is heard:
//!
//! - each deck on its own channel (a = 1, b = 2, …);
//! - its controls as control changes (gain, high, mid, low, filter);
//! - a note held while the deck plays, another while it holds a loop;
//! - a short note when the deck reaches a section (intro, build, drop,
//!   break, outro: one note each), so lights can follow the drops;
//! - MIDI clock at the set's tempo (24 per beat), with start, stop and the
//!   song position.
//!
//! Which numbers are used is the [`MidiMap`]; the defaults are below.

use serde::{Deserialize, Serialize};

use super::analysis::Analysis;
use super::plan::{control_at, Timeline, RAMP_FLOOR_DB};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct MidiMap {
    /// Control change numbers.
    pub gain: u8,
    pub high: u8,
    pub mid: u8,
    pub low: u8,
    pub filter: u8,
    /// Held while the deck plays.
    pub playing_note: u8,
    /// Held while the deck holds a loop.
    pub hold_note: u8,
    /// Sent when a deck reaches a section: intro, build, drop, break, outro.
    pub section_notes: [u8; 5],
    pub controls: bool,
    pub notes: bool,
    pub clock: bool,
    /// The first deck's channel (1–16); the next decks follow.
    pub first_channel: u8,
}

impl Default for MidiMap {
    fn default() -> Self {
        MidiMap {
            gain: 7,
            high: 16,
            mid: 17,
            low: 18,
            filter: 19,
            playing_note: 60,
            hold_note: 61,
            section_notes: [36, 37, 38, 39, 40],
            controls: true,
            notes: true,
            clock: true,
            first_channel: 1,
        }
    }
}

impl MidiMap {
    pub fn validate(&self) -> Result<(), String> {
        let all = [self.gain, self.high, self.mid, self.low, self.filter, self.playing_note, self.hold_note];
        if all.iter().chain(self.section_notes.iter()).any(|v| *v > 127) {
            return Err("MIDI numbers are 0–127".into());
        }
        if !(1..=16).contains(&self.first_channel) {
            return Err("a channel is 1–16".into());
        }
        Ok(())
    }

    fn cc(&self, control: &str) -> Option<u8> {
        match control {
            "gain" => Some(self.gain),
            "high" => Some(self.high),
            "mid" => Some(self.mid),
            "low" => Some(self.low),
            "filter" => Some(self.filter),
            _ => None,
        }
    }
}

/// A message at a set frame. `order` keeps messages at one frame in the
/// order they must go out (note-offs before note-ons).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Message {
    pub frame: f64,
    pub bytes: Vec<u8>,
    /// What it means, for people: `a gain 0 dB`, `b drop`, `clock`.
    pub what: String,
    #[serde(skip)]
    pub order: u8,
}

/// A control's value as a 7-bit MIDI value: dB from -60 (and -inf) at 0 to
/// +6 at 127, linear in dB (0 dB is 115); the filter from -1 at 0 through
/// 64 (open) to 1 at 127.
pub fn cc_value(control: &str, v: f64) -> u8 {
    if control == "filter" {
        return ((v.clamp(-1.0, 1.0) + 1.0) * 63.5).round().min(127.0) as u8;
    }
    if !v.is_finite() || v <= RAMP_FLOOR_DB {
        return 0;
    }
    ((v - RAMP_FLOOR_DB) / (6.0 - RAMP_FLOOR_DB) * 127.0).round().clamp(0.0, 127.0) as u8
}

const SECTIONS: [&str; 5] = ["intro", "build", "drop", "break", "outro"];

/// Control changes are looked at this often (frames at 44.1 kHz: 10 ms).
const CONTROL_STEP: f64 = 441.0;

/// Every message the set sends between set frames `from` and `to`
/// (exclusive), in time order. `analyses` are the set's tracks' (by index).
pub fn messages(tl: &Timeline, analyses: &[Option<&Analysis>], map: &MidiMap, from: f64, to: f64) -> Vec<Message> {
    let sr = tl.sample_rate as f64;
    let mut out: Vec<Message> = Vec::new();
    let to = to.min(tl.length + sr);
    if to <= from {
        return out;
    }
    for (i, d) in tl.decks.iter().enumerate() {
        let ch = (map.first_channel - 1 + i as u8) % 16;
        let on = |note: u8, vel: u8| vec![0x90 | ch, note, vel];
        let off = |note: u8| vec![0x80 | ch, note, 0];
        let push = |out: &mut Vec<Message>, frame: f64, bytes: Vec<u8>, what: String, order: u8| {
            if frame >= from && frame < to {
                out.push(Message { frame, bytes, what, order });
            }
        };
        if map.notes {
            for (k, s) in d.segments.iter().enumerate() {
                let joined_before = k > 0 && d.segments[k - 1].to >= s.from - 0.5;
                let joined_after = d.segments.get(k + 1).is_some_and(|n| n.from <= s.to + 0.5);
                if !joined_before {
                    push(&mut out, s.from, on(map.playing_note, 100), format!("{} plays", d.id), 1);
                }
                if !joined_after {
                    push(&mut out, s.to, off(map.playing_note), format!("{} stops", d.id), 0);
                }
                if s.looped.is_some() {
                    push(&mut out, s.from, on(map.hold_note, 100), format!("{} holds", d.id), 1);
                    push(&mut out, s.to, off(map.hold_note), format!("{} releases", d.id), 0);
                }
                // sections, where this segment plays their first bar
                let Some(a) = analyses.get(d.track).copied().flatten() else { continue };
                let bar_s = 240.0 / a.tempo;
                let beat_frames = tl.bar_frames / 4.0;
                for m in &a.markers {
                    let Some(kind) = SECTIONS.iter().position(|k| *k == m.kind) else { continue };
                    let ts = a.first_beat + (m.start_bar as f64 - 1.0) * bar_s;
                    let mut times: Vec<f64> = Vec::new();
                    match s.looped {
                        Some((ls, len)) if len > 0.0 => {
                            if ts >= ls && ts < ls + len {
                                let p0 = s.pos_at(s.from, sr);
                                let mut t = (ts - p0).rem_euclid(len) / s.rate;
                                while s.from + t * sr < s.to {
                                    times.push(s.from + t * sr);
                                    t += len / s.rate;
                                }
                            }
                        }
                        _ => {
                            if ts >= s.pos {
                                times.push(s.from + (ts - s.pos) / s.rate * sr);
                            }
                        }
                    }
                    for f in times.into_iter().filter(|f| *f >= s.from && *f < s.to) {
                        let note = map.section_notes[kind];
                        push(&mut out, f, on(note, 100), format!("{} {}", d.id, m.id), 1);
                        push(&mut out, f + beat_frames, off(note), String::new(), 0);
                    }
                }
            }
        }
        if map.controls {
            for c in ["gain", "high", "mid", "low", "filter"] {
                let Some(cc) = map.cc(c) else { continue };
                let mut last: Option<u8> = None;
                // the value in force at `from`, then each change
                let mut f = from;
                while f < to {
                    let v = control_at(&d.controls, c, f);
                    let q = cc_value(c, v);
                    if last != Some(q) {
                        let label = if c == "filter" { format!("{} filter {v:.2}", d.id) } else if v.is_finite() { format!("{} {c} {v:.1} dB", d.id) } else { format!("{} {c} -inf", d.id) };
                        out.push(Message { frame: f, bytes: vec![0xB0 | ch, cc, q], what: label, order: 2 });
                        last = Some(q);
                    }
                    // jump to the next event start when nothing moves until then
                    let moving = d.controls.iter().any(|e| e.control == c && e.from <= f && f < e.to);
                    let next_start = d.controls.iter().filter(|e| e.control == c && e.from > f).map(|e| e.from).fold(f64::INFINITY, f64::min);
                    f = if moving { f + CONTROL_STEP } else { next_start };
                }
            }
        }
    }
    if map.clock {
        let tick = tl.bar_frames / 96.0;
        let mut k = (from / tick - 1e-9).ceil();
        while k * tick < to - 1e-6 {
            out.push(Message { frame: k * tick, bytes: vec![0xF8], what: String::new(), order: 3 });
            k += 1.0;
        }
    }
    out.sort_by(|a, b| a.frame.total_cmp(&b.frame).then(a.order.cmp(&b.order)));
    out
}

/// Song position (in sixteenths) for set bar `bar` (from 1).
pub fn song_position(bar: f64) -> Vec<u8> {
    let p = (((bar - 1.0) * 16.0).round().max(0.0) as u32).min(0x3FFF);
    vec![0xF2, (p & 0x7F) as u8, (p >> 7) as u8]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machtig::analysis::{BarLevel, Key, Marker};
    use crate::machtig::plan::{ControlEvent, DeckPlan, Segment};

    const SR: f64 = 44_100.0;

    fn tl(decks: Vec<DeckPlan>) -> Timeline {
        let bar = 240.0 / 174.0 * SR;
        Timeline { tempo: 174.0, sample_rate: 44_100, bar_frames: bar, length: 64.0 * bar, decks, blocks: Vec::new() }
    }

    fn analysis() -> Analysis {
        let mk = |id: &str, kind: &str, a: u32, b: u32| Marker { id: id.into(), kind: kind.into(), group: id.into(), start_bar: a, end_bar: b };
        Analysis {
            version: 1,
            seconds: 200.0,
            tempo: 174.0,
            first_beat: 0.0,
            grid_strength: 0.5,
            key: Key { name: "F minor".into(), camelot: "4A".into(), confidence: 0.1 },
            markers: vec![mk("intro", "intro", 1, 17), mk("drop1", "drop", 17, 49), mk("outro", "outro", 49, 65)],
            bars: vec![BarLevel { rms_db: -10.0, low: 0.3 }; 64],
            edited: false,
        }
    }

    fn ev(c: &str, from: f64, to: f64, start: f64, end: f64) -> ControlEvent {
        ControlEvent { control: c.into(), from, to, start, end, order: 0, line: 0 }
    }

    #[test]
    fn values_map_onto_seven_bits() {
        assert_eq!(cc_value("gain", f64::NEG_INFINITY), 0);
        assert_eq!(cc_value("gain", -60.0), 0);
        assert_eq!(cc_value("gain", 6.0), 127);
        assert_eq!(cc_value("gain", 0.0), 115);
        assert_eq!(cc_value("filter", 0.0), 64);
        assert_eq!(cc_value("filter", -1.0), 0);
        assert_eq!(cc_value("filter", 1.0), 127);
    }

    #[test]
    fn a_deck_sends_its_play_its_sections_its_controls_and_the_clock() {
        let bar = 240.0 / 174.0 * SR;
        let a = analysis();
        let deck = DeckPlan {
            id: "a".into(),
            track: 0,
            track_id: "t".into(),
            segments: vec![Segment { from: 0.0, to: 48.0 * bar, pos: 0.0, rate: 1.0, looped: None, seamless: false }],
            controls: vec![ev("low", 8.0 * bar, 8.0 * bar, f64::NEG_INFINITY, f64::NEG_INFINITY), ev("gain", 40.0 * bar, 48.0 * bar, 0.0, f64::NEG_INFINITY)],
            effects: Vec::new(),
        };
        let t = tl(vec![deck]);
        let m = messages(&t, &[Some(&a)], &MidiMap::default(), 0.0, t.length);
        // plays at frame 0 on channel 1, stops at bar 49
        assert!(m.iter().any(|x| x.frame == 0.0 && x.bytes == vec![0x90, 60, 100]));
        assert!(m.iter().any(|x| (x.frame - 48.0 * bar).abs() < 1e-6 && x.bytes == vec![0x80, 60, 0]));
        // the drop's note at bar 17
        let drop = m.iter().find(|x| x.bytes == vec![0x90, 38, 100]).unwrap();
        assert!((drop.frame - 16.0 * bar).abs() < 1e-6, "{}", drop.frame / bar);
        assert_eq!(drop.what, "a drop1");
        // the low killed at bar 9: one message, 0
        let lows: Vec<&Message> = m.iter().filter(|x| x.bytes[0] == 0xB0 && x.bytes[1] == 18).collect();
        assert_eq!(lows.len(), 2, "{lows:?}");
        assert_eq!(lows[0].bytes[2], 115);
        assert!((lows[1].frame - 8.0 * bar).abs() < 1e-6 && lows[1].bytes[2] == 0);
        // the fade: falling values, every 10 ms at most, ending at 0
        let gains: Vec<&Message> = m.iter().filter(|x| x.bytes[0] == 0xB0 && x.bytes[1] == 7).collect();
        assert!(gains.len() > 50, "{}", gains.len());
        assert!(gains.windows(2).all(|w| w[1].bytes[2] < w[0].bytes[2]));
        assert_eq!(gains.last().unwrap().bytes[2], 0);
        // 24 clocks a beat
        let clocks = m.iter().filter(|x| x.bytes == vec![0xF8]).count();
        assert_eq!(clocks, 64 * 96);
        // a window sends only what falls in it, with the values in force at its start
        let w = messages(&t, &[Some(&a)], &MidiMap::default(), 10.0 * bar, 11.0 * bar);
        assert!(w.iter().any(|x| x.frame == 10.0 * bar && x.bytes == vec![0xB0, 18, 0]));
        assert_eq!(w.iter().filter(|x| x.bytes == vec![0xF8]).count(), 96);
    }

    #[test]
    fn a_held_loop_repeats_its_section_note_each_time_round() {
        let bar = 240.0 / 174.0 * SR;
        let a = analysis();
        let len = 4.0 * 240.0 / 174.0;
        let start = 16.0 * 240.0 / 174.0;
        let deck = DeckPlan {
            id: "b".into(),
            track: 0,
            track_id: "t".into(),
            segments: vec![Segment { from: 0.0, to: 16.0 * bar, pos: start, rate: 1.0, looped: Some((start, len)), seamless: false }],
            controls: Vec::new(),
            effects: Vec::new(),
        };
        let mut map = MidiMap::default();
        map.first_channel = 2;
        map.clock = false;
        map.controls = false;
        let t = tl(vec![deck]);
        let m = messages(&t, &[Some(&a)], &map, 0.0, t.length);
        let drops: Vec<f64> = m.iter().filter(|x| x.bytes == vec![0x91, 38, 100]).map(|x| x.frame / bar).collect();
        assert_eq!(drops.len(), 4, "{drops:?}");
        assert!((drops[1] - 4.0).abs() < 1e-6);
        assert!(m.iter().any(|x| x.bytes == vec![0x91, 61, 100]), "the hold note, channel 2");
    }

    #[test]
    fn song_position_counts_sixteenths() {
        assert_eq!(song_position(1.0), vec![0xF2, 0, 0]);
        assert_eq!(song_position(2.0), vec![0xF2, 16, 0]);
        assert_eq!(song_position(65.0), vec![0xF2, 0, 8]);
    }
}
