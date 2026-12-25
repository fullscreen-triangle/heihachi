//! Edit scripts (`.edit`): every change to a session, written down first.
//!
//! The session (`session.json`) changes only by running an edit script. The
//! assistant writes one; the mixer, the arrangement and the examples write
//! one line per gesture into the running "by hand" script. Each run is
//! recorded in `edits/journal.json` (which file, which lines, their hash),
//! and `edits/base.json` keeps the session as it was before the first edit,
//! so the session can be rebuilt from scratch by running the journal again
//! (`replay`) and the last run can be taken back (`undo`).
//!
//! ```text
//! -- comments start with two dashes
//! edit bass up in the second drop          a title (optional)
//!
//! track bass: gain = -2; insert eq low_hz 80 low_db 3
//! bus drums: gain +1.5; set insert 0 ratio 4
//! master: insert limiter ceiling_db -1
//!
//! clip bass at bar 33: move to bar 49
//! clip bass at bar 49: end at bar 57; copy to bar 65 times 2
//! clip drums at 1:02.5: split at bar 37; delete
//!
//! sample stab = reference bar 33 to bar 33.5 fade 4ms
//! sample kick = example drum-break hit kick 1
//! slice break = example drum-break 0:12 to 0:16 by hits
//! track stabs = sample stab bus fx at bar 41, bar 45
//! clips stabs: add at bar 49 every 1 beat until bar 51
//! ```
//!
//! Positions: `bar N` (the moment bar N starts, counted from 1; decimals
//! allowed: `bar 33.5` is the middle of bar 33, and `bar 33 to bar 34` is
//! one bar), `m:ss.s`, `<n>s`, or `frame N`. Lengths: `<n> bars`,
//! `<n> beats`, `<n>s`, `<n>ms`, `<n> frames`. A clip is named by its track
//! and any moment it plays. A clip placed over others replaces them where
//! they overlap, as in a DAW.
//!
//! Samples are cut from the project's reference (song time), an example the
//! user dropped in (`examples/`), or any audio file, and written to
//! `samples/<name>.wav` at the session's rate, so the same script always
//! writes the same bytes.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use sha2::Digest;

use super::examples;
use super::tune;
use super::session::{Bus, Clip, Insert, Session, Strip, Track};
use crate::lang::{CheckResult, Diagnostic, Severity};

// ── what a script says ─────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Pos {
    Bar(f64),
    Seconds(f64),
    Frame(u64),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Len {
    Bars(f64),
    Beats(f64),
    Seconds(f64),
    Frames(f64),
}

#[derive(Debug, Clone, PartialEq)]
pub enum StripRef {
    Master,
    Track(String),
    Bus(String),
}

#[derive(Debug, Clone)]
pub enum StripChange {
    Gain { absolute: bool, db: f64 },
    Pan { absolute: bool, v: f64 },
    Mute(bool),
    Solo(bool),
    Insert { insert: Insert, at: Option<usize> },
    Replace { index: usize, insert: Insert },
    Set { index: usize, params: Vec<(String, serde_json::Value)> },
    RemoveInsert(usize),
    Route(String),
    Remove,
}

#[derive(Debug, Clone)]
pub enum ClipOp {
    MoveTo(Pos),
    MoveBy(Len, f64),
    StartAt(Pos),
    EndAt(Pos),
    Length(Len),
    CopyTo(Pos, u32),
    Split(Pos),
    Delete,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Source {
    Reference,
    Example(String),
    File(String),
}

/// `pitch ±N`, `fit <length>` and `beats|tones|repitch` on a sample line:
/// the sample tuned after it is cut (daw/tune.rs).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Tune {
    pub pitch: f64,
    pub fit: Option<Len>,
    pub mode: Option<tune::Mode>,
}

impl Tune {
    fn is_none(&self) -> bool {
        self.pitch == 0.0 && self.fit.is_none()
    }
}

#[derive(Debug, Clone)]
pub struct Instrument {
    pub name: String,
    pub source: Source,
    pub range: Option<(Pos, Pos)>,
    pub root: u8,
    pub notes: Vec<super::sketch::Step>,
    pub length: Len,
    pub attack_ms: f64,
    pub release_ms: f64,
    pub through: Option<String>,
    pub gain_db: f64,
}

/// The words after `instrument` on a sample line.
fn instrument(name: String, w: &[String]) -> Result<Stmt, Fail> {
    const HOW: &str = "e.g. `sample stab = instrument file \"C:/x/stab.wav\" root C3 notes \"F3 . - G#3\" length 2 bars`";
    let (source, mut i) = source_of(w)?;
    let range = if pos(&w[i..]).is_some() {
        let (a, b, u) = range(&w[i..])?;
        i += u;
        Some((a, b))
    } else {
        None
    };
    let mut ins = Instrument { name, source, range, root: 0, notes: Vec::new(), length: Len::Bars(1.0), attack_ms: 2.0, release_ms: 150.0, through: None, gain_db: 0.0 };
    let (mut root, mut notes, mut length) = (false, false, false);
    while i < w.len() {
        let next = w.get(i + 1).map(String::as_str);
        match w[i].as_str() {
            "root" => {
                ins.root = next.and_then(super::sketch::note_number).ok_or(("root needs the note the sound plays at".to_string(), "e.g. `root C3` or `root F#2`".to_string()))?;
                root = true;
                i += 2;
            }
            "notes" => {
                ins.notes = super::sketch::steps_of(next.unwrap_or("")).map_err(|e| (e, "one token per 16th, in quotes: `notes \"F3 . - G#3+C4:0.6\"`".to_string()))?;
                notes = true;
                i += 2;
            }
            "length" => {
                let (l, u) = len(&w[i + 1..]).ok_or(("length needs a length".to_string(), "e.g. `length 4 bars` (the pattern loops over it)".to_string()))?;
                ins.length = l;
                length = true;
                i += 1 + u;
            }
            k @ ("attack" | "release") => {
                let v = next.and_then(ms_value).filter(|v| (0.0..=10_000.0).contains(v)).ok_or((format!("{k} needs milliseconds"), format!("e.g. `{k} 20ms`")))?;
                if k == "attack" {
                    ins.attack_ms = v;
                } else {
                    ins.release_ms = v;
                }
                i += 2;
            }
            "through" => {
                ins.through = Some(next.filter(|f| f.ends_with(".sgn")).ok_or(("through needs a Sangoma file in quotes".to_string(), "e.g. `through \"sangoma/stab.sgn\"`".to_string()))?.to_string());
                i += 2;
            }
            "gain" => {
                ins.gain_db = next.and_then(|x| num(x.trim_end_matches("dB"))).ok_or(("gain needs dB".to_string(), "e.g. `gain -3`".to_string()))?;
                i += 2;
            }
            x => return fail(format!("unexpected {x:?}"), "an instrument line takes `root`, `notes`, `length`, `attack`, `release`, `through` and `gain`"),
        }
    }
    if !(root && notes && length) {
        let missing: Vec<&str> = [("root", root), ("notes", notes), ("length", length)].iter().filter(|(_, h)| !h).map(|(n, _)| *n).collect();
        return fail(format!("an instrument needs {}", missing.join(", ")), HOW);
    }
    Ok(Stmt::Instrument(Box::new(ins)))
}

#[derive(Debug, Clone)]
pub enum SliceBy {
    Hits(Option<String>),
    Every(Len),
}

#[derive(Debug, Clone)]
pub enum Stmt {
    Title(String),
    Strip { target: StripRef, changes: Vec<StripChange> },
    Clip { track: String, at: Pos, ops: Vec<ClipOp> },
    /// `source` is where in the file the clips start reading (seconds or a frame).
    Add { track: String, source: Pos, length: Option<Len>, at: Vec<Pos>, every: Option<(Len, Pos)> },
    Sample { name: String, source: Source, from: Pos, to: Pos, fade_ms: f64, gain_db: f64, tune: Tune },
    HitSample { name: String, example: String, label: String, n: usize, length: Option<Len>, fade_ms: f64, gain_db: f64, tune: Tune },
    /// `sample n = instrument <source> [<range>] root <note> notes "<steps>"
    /// length <len> [attack <ms>] [release <ms>] [through "<x.sgn>"] [gain <dB>]`:
    /// a one-shot played on a sampler, its pattern looped (daw/sketch.rs).
    Instrument(Box<Instrument>),
    /// `key = F minor` (or `none`): the song's key.
    Key(Option<String>),
    /// `loop = bars 1-16` (or `bar 5`, or `none`): the bars Play goes round.
    Loop(Option<(u32, u32)>),
    Slice { name: String, source: Source, from: Pos, to: Pos, by: SliceBy, fade_ms: f64 },
    NewTrack { id: String, sample: String, bus: Option<String>, at: Vec<Pos> },
}

#[derive(Debug, Clone)]
pub struct Line {
    pub line: usize,
    pub stmt: Stmt,
}

// ── reading ────────────────────────────────────────────────────────────

/// Strip a `--` comment, unless inside quotes.
fn uncomment(line: &str) -> &str {
    let mut quoted = false;
    let b = line.as_bytes();
    for i in 0..b.len() {
        if b[i] == b'"' {
            quoted = !quoted;
        } else if !quoted && b[i] == b'-' && b.get(i + 1) == Some(&b'-') {
            return &line[..i];
        }
    }
    line
}

/// Split on `sep` outside quotes.
fn split_outside(text: &str, sep: char) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quoted = false;
    for c in text.chars() {
        if c == '"' {
            quoted = !quoted;
            cur.push(c);
        } else if c == sep && !quoted {
            out.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(c);
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

/// Words, with a quoted phrase as one word (quotes kept off).
fn words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quoted = false;
    let mut depth = 0usize; // inside [a, b]: one word
    for c in text.chars() {
        if c == '"' && depth == 0 {
            if quoted {
                out.push(std::mem::take(&mut cur));
            }
            quoted = !quoted;
        } else if c == '[' && !quoted {
            depth += 1;
            cur.push(c);
        } else if c == ']' && !quoted {
            depth = depth.saturating_sub(1);
            cur.push(c);
        } else if c.is_whitespace() && (quoted || depth > 0) {
            if depth == 0 {
                cur.push(c);
            }
        } else if c.is_whitespace() {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(c);
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// The head of a `<head>: <rest>` line: split at the first colon followed by
/// a space or the end (a time such as `1:02.5` has none).
fn head_rest(line: &str) -> Option<(&str, &str)> {
    let b = line.as_bytes();
    let mut quoted = false;
    for i in 0..b.len() {
        if b[i] == b'"' {
            quoted = !quoted;
        } else if !quoted && b[i] == b':' && (i + 1 == b.len() || b[i + 1] == b' ' || b[i + 1] == b'\t') {
            return Some((line[..i].trim(), line[i + 1..].trim()));
        }
    }
    None
}

fn num(w: &str) -> Option<f64> {
    w.parse::<f64>().ok().filter(|v| v.is_finite())
}

/// A moment, from the words at the front: returns it and how many words it took.
fn pos(w: &[String]) -> Option<(Pos, usize)> {
    let first = w.first()?.as_str();
    match first {
        "bar" => Some((Pos::Bar(num(w.get(1)?)?), 2)),
        "frame" => Some((Pos::Frame(w.get(1)?.parse().ok()?), 2)),
        _ => {
            if let Some((m, s)) = first.split_once(':') {
                let m: f64 = num(m)?;
                let s: f64 = num(s)?;
                return Some((Pos::Seconds(m * 60.0 + s), 1));
            }
            if let Some(n) = first.strip_suffix("ms") {
                return Some((Pos::Seconds(num(n)? / 1000.0), 1));
            }
            if let Some(n) = first.strip_suffix('s') {
                return Some((Pos::Seconds(num(n)?), 1));
            }
            None
        }
    }
}

/// A length, from the words at the front (`2 bars`, `1 beat`, `0.5s`, `20ms`, `441 frames`).
fn len(w: &[String]) -> Option<(Len, usize)> {
    let first = w.first()?.as_str();
    if let Some(n) = first.strip_suffix("ms") {
        if let Some(v) = num(n) {
            return Some((Len::Seconds(v / 1000.0), 1));
        }
    }
    if let Some(n) = first.strip_suffix('s') {
        if let Some(v) = num(n) {
            return Some((Len::Seconds(v), 1));
        }
    }
    let v = num(first)?;
    match w.get(1).map(String::as_str) {
        Some("bar" | "bars") => Some((Len::Bars(v), 2)),
        Some("beat" | "beats") => Some((Len::Beats(v), 2)),
        Some("frame" | "frames") => Some((Len::Frames(v), 2)),
        Some("s" | "sec" | "seconds") => Some((Len::Seconds(v), 2)),
        Some("ms") => Some((Len::Seconds(v / 1000.0), 2)),
        _ => None,
    }
}

fn ms_value(w: &str) -> Option<f64> {
    w.strip_suffix("ms").and_then(num).or_else(|| w.strip_suffix('s').and_then(num).map(|v| v * 1000.0)).or_else(|| num(w))
}

fn param_value(v: &str) -> Option<serde_json::Value> {
    match v {
        "true" | "on" | "yes" => return Some(serde_json::json!(true)),
        "false" | "off" | "no" => return Some(serde_json::json!(false)),
        _ => {}
    }
    if let Some(inner) = v.strip_prefix('[').and_then(|x| x.strip_suffix(']')) {
        if let Ok(j) = serde_json::from_str(v) {
            return Some(j);
        }
        // [kick, snare] or [0.5, 1]: bare words
        let items: Vec<serde_json::Value> = inner
            .split(',')
            .map(str::trim)
            .filter(|x| !x.is_empty())
            .map(|x| x.parse::<f64>().map(|n| serde_json::json!(n)).unwrap_or_else(|_| serde_json::json!(x.trim_matches('"'))))
            .collect();
        return Some(serde_json::Value::Array(items));
    }
    let n = v.trim_end_matches(|c: char| c.is_ascii_alphabetic() || c == '%');
    n.parse::<f64>().ok().map(|x| serde_json::json!(x))
}

fn safe_name(s: &str) -> bool {
    !s.is_empty() && s.len() <= 64 && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

/// An effect's parameters: those its defaults show, and the ones left out
/// when empty.
fn known_params(effect: &str) -> Option<Vec<String>> {
    let mut p = super::plan::params_of(effect)?;
    if effect == "compressor" && !p.iter().any(|x| x == "sidechain") {
        p.push("sidechain".into());
    }
    Some(p)
}

const EFFECTS: &str = "eq, compressor, saturate, delay, reverb, width, limiter, clip";

/// `<effect> <param> <value> ...` as an insert.
fn insert_of(w: &[String]) -> Result<Insert, (String, String)> {
    let effect = w.first().ok_or(("an insert needs an effect".to_string(), format!("write one of {EFFECTS}")))?;
    let known = known_params(effect).ok_or((format!("no effect {effect:?}"), format!("write one of {EFFECTS}")))?;
    let mut obj = serde_json::Map::new();
    obj.insert("type".into(), serde_json::json!(effect));
    let rest = &w[1..];
    if rest.len() % 2 != 0 {
        return Err((format!("{effect}: parameters come in pairs, name and value"), "write e.g. `eq low_hz 80 low_db 3`".into()));
    }
    for p in rest.chunks(2) {
        let (name, value) = (&p[0], &p[1]);
        if name != "bypass" && !known.contains(name) {
            return Err((format!("{effect} has no parameter {name:?}"), format!("its parameters: {}", known.join(", "))));
        }
        let v = param_value(value).ok_or((format!("{name}: {value:?} is not a value"), "write a number, on/off, or a list".into()))?;
        obj.insert(name.clone(), v);
    }
    serde_json::from_value::<Insert>(serde_json::Value::Object(obj)).map_err(|e| (format!("{effect}: {e}"), "check the parameter values".into()))
}

type Fail = (String, String);

fn fail<T>(message: impl Into<String>, remedy: impl Into<String>) -> Result<T, Fail> {
    Err((message.into(), remedy.into()))
}

fn strip_change(w: &[String], target: &StripRef) -> Result<StripChange, Fail> {
    let first = w.first().map(String::as_str).unwrap_or("");
    let signed = |w: &[String], what: &str| -> Result<(bool, f64), Fail> {
        match w.get(1).map(String::as_str) {
            Some("=") => Ok((true, w.get(2).and_then(|x| num(x.trim_end_matches("dB").trim_end_matches("db"))).ok_or((format!("{what} = needs a number"), format!("e.g. `{what} = -2`")))?)),
            Some(v) if v.starts_with('+') || v.starts_with('-') => Ok((false, num(v.trim_end_matches("dB").trim_end_matches("db")).ok_or((format!("{what} {v}: not a number"), format!("e.g. `{what} +1.5`")))?)),
            _ => fail(format!("{what} needs `= <value>` (to set it) or a signed change"), format!("e.g. `{what} = -2` or `{what} +1.5`")),
        }
    };
    match first {
        "gain" => signed(w, "gain").map(|(absolute, db)| StripChange::Gain { absolute, db }),
        "pan" => signed(w, "pan").map(|(absolute, v)| StripChange::Pan { absolute, v }),
        "mute" => Ok(StripChange::Mute(true)),
        "unmute" => Ok(StripChange::Mute(false)),
        "solo" => Ok(StripChange::Solo(true)),
        "unsolo" => Ok(StripChange::Solo(false)),
        "insert" => {
            let (body, at) = match w.iter().position(|x| x == "at") {
                Some(i) => (&w[1..i], Some(w.get(i + 1).and_then(|x| x.parse::<usize>().ok()).ok_or(("`at` needs a slot number".to_string(), "e.g. `insert eq low_db 2 at 0`".to_string()))?)),
                None => (&w[1..], None),
            };
            Ok(StripChange::Insert { insert: insert_of(body)?, at })
        }
        "replace" => {
            // replace insert <n> with <effect> ...
            let index = w.get(2).and_then(|x| x.parse::<usize>().ok()).filter(|_| w.get(1).map(String::as_str) == Some("insert")).ok_or(("write `replace insert <n> with <effect> ...`".to_string(), "slots count from 0".to_string()))?;
            if w.get(3).map(String::as_str) != Some("with") {
                return fail("write `replace insert <n> with <effect> ...`", "slots count from 0");
            }
            Ok(StripChange::Replace { index, insert: insert_of(&w[4..])? })
        }
        "set" => {
            // set insert <n> <param> <value> ...
            let index = w.get(2).and_then(|x| x.parse::<usize>().ok()).filter(|_| w.get(1).map(String::as_str) == Some("insert")).ok_or(("write `set insert <n> <param> <value> ...`".to_string(), "slots count from 0".to_string()))?;
            let rest = &w[3..];
            if rest.is_empty() || rest.len() % 2 != 0 {
                return fail("set insert: parameters come in pairs, name and value", "e.g. `set insert 0 ratio 4`");
            }
            let mut params = Vec::new();
            for p in rest.chunks(2) {
                let v = param_value(&p[1]).ok_or((format!("{}: {:?} is not a value", p[0], p[1]), "write a number or on/off".to_string()))?;
                params.push((p[0].clone(), v));
            }
            Ok(StripChange::Set { index, params })
        }
        "remove" if w.get(1).map(String::as_str) == Some("insert") => {
            let index = w.get(2).and_then(|x| x.parse::<usize>().ok()).ok_or(("write `remove insert <n>`".to_string(), "slots count from 0".to_string()))?;
            Ok(StripChange::RemoveInsert(index))
        }
        "remove" if w.len() == 1 => match target {
            StripRef::Track(_) => Ok(StripChange::Remove),
            _ => fail("only a track can be removed", "remove a track: `track <id>: remove`"),
        },
        "bus" => match target {
            StripRef::Track(_) => Ok(StripChange::Route(w.get(1).cloned().ok_or(("`bus` needs a bus id".to_string(), "e.g. `track bass: bus low`".to_string()))?)),
            _ => fail("only a track is routed to a bus", "write `track <id>: bus <bus id>`"),
        },
        "" => fail("an empty change", "write a change after the colon"),
        other => fail(
            format!("{other:?} is not a change"),
            "changes: gain = <dB> | gain +<dB>, pan = <-1..1>, mute, unmute, solo, unsolo, insert <effect> ..., replace insert <n> with ..., set insert <n> <param> <value>, remove insert <n>, bus <id>, remove",
        ),
    }
}

fn clip_op(w: &[String]) -> Result<ClipOp, Fail> {
    let first = w.first().map(String::as_str).unwrap_or("");
    let p = |at: usize, what: &str| -> Result<Pos, Fail> {
        pos(&w[at.min(w.len())..]).map(|x| x.0).ok_or((format!("{what} needs a moment"), "write `bar N`, m:ss.s, <n>s or `frame N`".to_string()))
    };
    match (first, w.get(1).map(String::as_str)) {
        ("move", Some("to")) => Ok(ClipOp::MoveTo(p(2, "move to")?)),
        ("move", Some("by")) => {
            let raw = w.get(2).cloned().unwrap_or_default();
            let sign = if raw.starts_with('-') { -1.0 } else { 1.0 };
            let mut rest: Vec<String> = w[2..].to_vec();
            if let Some(r) = rest.first_mut() {
                *r = r.trim_start_matches(['+', '-']).to_string();
            }
            let (l, _) = len(&rest).ok_or(("move by needs a length".to_string(), "e.g. `move by +2 bars` or `move by -1 beat`".to_string()))?;
            Ok(ClipOp::MoveBy(l, sign))
        }
        ("start", Some("at")) => Ok(ClipOp::StartAt(p(2, "start at")?)),
        ("end", Some("at")) => Ok(ClipOp::EndAt(p(2, "end at")?)),
        ("length", _) => Ok(ClipOp::Length(len(&w[1..]).map(|x| x.0).ok_or(("length needs a length".to_string(), "e.g. `length 8 bars`".to_string()))?)),
        ("copy", Some("to")) => {
            let (at, used) = pos(&w[2..]).ok_or(("copy to needs a moment".to_string(), "e.g. `copy to bar 65`".to_string()))?;
            let rest = &w[2 + used..];
            let times = match rest.first().map(String::as_str) {
                Some("times") => rest.get(1).and_then(|x| x.parse::<u32>().ok()).filter(|n| (1..=256).contains(n)).ok_or(("times needs a count from 1 to 256".to_string(), "e.g. `copy to bar 65 times 4`".to_string()))?,
                None => 1,
                Some(x) => return fail(format!("unexpected {x:?} after copy to"), "write `copy to <moment> [times <n>]`"),
            };
            Ok(ClipOp::CopyTo(at, times))
        }
        ("split", Some("at")) => Ok(ClipOp::Split(p(2, "split at")?)),
        ("delete", None) | ("remove", None) => Ok(ClipOp::Delete),
        _ => fail(
            format!("{:?} is not a clip change", w.join(" ")),
            "clip changes: move to <moment>, move by <±length>, start at <moment>, end at <moment>, length <length>, copy to <moment> [times n], split at <moment>, delete",
        ),
    }
}

fn source_of(w: &[String]) -> Result<(Source, usize), Fail> {
    match w.first().map(String::as_str) {
        Some("reference") => Ok((Source::Reference, 1)),
        Some("example") => {
            let slug = w.get(1).cloned().ok_or(("`example` needs the example's name".to_string(), "e.g. `example drum-break` (see examples/)".to_string()))?;
            Ok((Source::Example(slug), 2))
        }
        Some("file") => {
            let path = w.get(1).cloned().ok_or(("`file` needs a path in quotes".to_string(), "e.g. `file \"C:/audio/break.wav\"`".to_string()))?;
            Ok((Source::File(path), 2))
        }
        _ => fail("a sample comes from `reference`, `example <name>` or `file \"<path>\"`", "e.g. `sample stab = reference bar 33 to bar 33.5`"),
    }
}

/// `<from> to <to>` from the words at the front.
fn range(w: &[String]) -> Result<(Pos, Pos, usize), Fail> {
    let (a, ua) = pos(w).ok_or(("a range starts with a moment".to_string(), "e.g. `0:12 to 0:16` or `bar 33 to bar 34`".to_string()))?;
    if w.get(ua).map(String::as_str) != Some("to") {
        return fail("a range is `<moment> to <moment>`", "e.g. `0:12 to 0:16`");
    }
    let (b, ub) = pos(&w[ua + 1..]).ok_or(("the range's end is not a moment".to_string(), "e.g. `0:12 to 0:16`".to_string()))?;
    Ok((a, b, ua + 1 + ub))
}

/// Trailing `fade <ms>`, `gain <dB>`, `length <len>`, and the tuning words
/// `pitch ±N`, `fit <len>`, `beats|tones|repitch`.
fn finish(w: &[String]) -> Result<(f64, f64, Option<Len>, Tune), Fail> {
    let (mut fade, mut gain, mut length) = (2.0, 0.0, None);
    let mut tune = Tune::default();
    let mut i = 0;
    while i < w.len() {
        match w[i].as_str() {
            "fade" => {
                fade = w.get(i + 1).and_then(|x| ms_value(x)).filter(|v| *v >= 0.0 && *v <= 5000.0).ok_or(("fade needs milliseconds".to_string(), "e.g. `fade 4ms`".to_string()))?;
                i += 2;
            }
            "gain" => {
                gain = w.get(i + 1).and_then(|x| num(x.trim_end_matches("dB"))).ok_or(("gain needs dB".to_string(), "e.g. `gain -3`".to_string()))?;
                i += 2;
            }
            "length" => {
                let (l, u) = len(&w[i + 1..]).ok_or(("length needs a length".to_string(), "e.g. `length 250ms`".to_string()))?;
                length = Some(l);
                i += 1 + u;
            }
            "pitch" => {
                tune.pitch = w
                    .get(i + 1)
                    .and_then(|x| num(x.trim_end_matches("st")))
                    .filter(|v| v.abs() <= 36.0)
                    .ok_or(("pitch needs semitones (−36 to 36)".to_string(), "e.g. `pitch -5`".to_string()))?;
                i += 2;
            }
            "fit" => {
                let (l, u) = len(&w[i + 1..]).ok_or(("fit needs a length".to_string(), "e.g. `fit 2 bars` (stretched to two bars of the session's tempo)".to_string()))?;
                tune.fit = Some(l);
                i += 1 + u;
            }
            m @ ("beats" | "tones" | "repitch") => {
                tune.mode = tune::Mode::from_word(m);
                i += 1;
            }
            x => return fail(format!("unexpected {x:?}"), "a sample line may end with `fade <ms>`, `gain <dB>`, `length <length>`, `pitch ±N`, `fit <length>` and `beats`, `tones` or `repitch`"),
        }
    }
    if tune.mode == Some(tune::Mode::Repitch) && tune.fit.is_some() {
        return fail("repitch changes the length by the pitch; it cannot also fit a length", "use `tones` or `beats` with `fit`, or drop `fit`");
    }
    Ok((fade, gain, length, tune))
}

fn positions(w: &[String]) -> Result<Vec<Pos>, Fail> {
    let mut out = Vec::new();
    for part in split_outside(&w.join(" "), ',') {
        let ws = words(&part);
        let (p, used) = pos(&ws).ok_or((format!("{part:?} is not a moment"), "write `bar N`, m:ss.s, <n>s or `frame N`, separated by commas".to_string()))?;
        if used != ws.len() {
            return fail(format!("unexpected words after {part:?}"), "separate moments with commas");
        }
        out.push(p);
    }
    Ok(out)
}

/// The bars of a `loop =` line: `bars A-B`, `bar A`, or `none`. Whole bars,
/// counted from 1, at most 4096 of them.
fn loop_bars(text: &str) -> Result<Option<(u32, u32)>, String> {
    let w: Vec<&str> = text.split_whitespace().collect();
    let bar = |x: &str| x.parse::<u32>().ok().filter(|n| (1..=4096).contains(n)).ok_or(format!("{x:?} is not a bar: bars are whole and counted from 1"));
    match w.as_slice() {
        ["none"] => Ok(None),
        ["bar", a] => bar(a).map(|a| Some((a, a))),
        ["bars", ab] => {
            let (a, b) = ab.split_once(['-', '\u{2013}']).ok_or("write the bars as `bars 1-16`")?;
            let (a, b) = (bar(a)?, bar(b)?);
            if b < a {
                return Err(format!("bars {a}-{b} end before they start"));
            }
            Ok(Some((a, b)))
        }
        ["bars", a, "to", b] | ["bar", a, "to", "bar", b] => {
            let (a, b) = (bar(a)?, bar(b)?);
            if b < a {
                return Err(format!("bars {a}-{b} end before they start"));
            }
            Ok(Some((a, b)))
        }
        _ => Err(format!("{:?} does not name bars", text.trim())),
    }
}

fn statement(text: &str) -> Result<Stmt, Fail> {
    let text = text.trim();
    if let Some(t) = text.strip_prefix("edit ") {
        return Ok(Stmt::Title(t.trim().to_string()));
    }
    if let Some(k) = text.strip_prefix("key =").or_else(|| text.strip_prefix("key=")) {
        return match tune::parse_key(k) {
            Ok(key) => Ok(Stmt::Key(key.map(|k| k.word()))),
            Err(e) => fail(e, "e.g. `key = F minor`, `key = A# major`, `key = none`"),
        };
    }
    if let Some(l) = text.strip_prefix("loop =").or_else(|| text.strip_prefix("loop=")) {
        return match loop_bars(l) {
            Ok(bars) => Ok(Stmt::Loop(bars)),
            Err(e) => fail(e, "e.g. `loop = bars 1-16`, `loop = bar 5`, `loop = none`"),
        };
    }
    // sample / slice / track = sample
    if let Some((lhs, rhs)) = text.split_once(" = ").filter(|(l, _)| !l.contains(':') && l.split_whitespace().count() == 2) {
        let lw = words(lhs);
        let rw = words(rhs);
        match lw.first().map(String::as_str) {
            Some("sample") => {
                let name = lw.get(1).cloned().unwrap_or_default();
                if !safe_name(&name) || lw.len() != 2 {
                    return fail(format!("{name:?} cannot name a sample"), "letters, digits, - and _ (it becomes samples/<name>.wav)");
                }
                if rw.first().map(String::as_str) == Some("instrument") {
                    return instrument(name, &rw[1..]);
                }
                let (source, used) = source_of(&rw)?;
                if let (Source::Example(slug), Some("hit")) = (&source, rw.get(used).map(String::as_str)) {
                    let label = rw.get(used + 1).cloned().ok_or(("hit needs a label and a number".to_string(), "e.g. `hit kick 1`".to_string()))?;
                    let n = rw.get(used + 2).and_then(|x| x.parse::<usize>().ok()).filter(|n| *n >= 1).ok_or(("hit needs a number from 1".to_string(), "e.g. `hit kick 1` (the first kick)".to_string()))?;
                    let (fade_ms, gain_db, length, tune) = finish(&rw[used + 3..])?;
                    return Ok(Stmt::HitSample { name, example: slug.clone(), label, n, length, fade_ms, gain_db, tune });
                }
                let (from, to, u2) = range(&rw[used..])?;
                let (fade_ms, gain_db, length, tune) = finish(&rw[used + u2..])?;
                if length.is_some() {
                    return fail("a sample with a range takes its length from the range", "drop `length` (or `fit` it to a length)");
                }
                return Ok(Stmt::Sample { name, source, from, to, fade_ms, gain_db, tune });
            }
            Some("slice") => {
                let name = lw.get(1).cloned().unwrap_or_default();
                if !safe_name(&name) || lw.len() != 2 {
                    return fail(format!("{name:?} cannot name slices"), "letters, digits, - and _ (the slices are <name>-1, <name>-2, ...)");
                }
                let (source, used) = source_of(&rw)?;
                let (from, to, u2) = range(&rw[used..])?;
                let rest = &rw[used + u2..];
                let (by, u3) = match (rest.first().map(String::as_str), rest.get(1).map(String::as_str)) {
                    (Some("by"), Some("hits")) => {
                        let label = rest.get(2).filter(|x| !matches!(x.as_str(), "fade" | "gain")).cloned();
                        let u = if label.is_some() { 3 } else { 2 };
                        (SliceBy::Hits(label), u)
                    }
                    (Some("every"), _) => {
                        let (l, u) = len(&rest[1..]).ok_or(("every needs a length".to_string(), "e.g. `every 1 beat` or `every 250ms`".to_string()))?;
                        (SliceBy::Every(l), 1 + u)
                    }
                    _ => return fail("say how to slice: `by hits [<label>]` or `every <length>`", "e.g. `slice break = example drum-break 0:12 to 0:16 by hits`"),
                };
                let (fade_ms, _, _, tune) = finish(&rest[u3..])?;
                if !tune.is_none() {
                    return fail("slices are not tuned", "cut a `sample` with `pitch`/`fit`, or tune the slices one by one");
                }
                return Ok(Stmt::Slice { name, source, from, to, by, fade_ms });
            }
            Some("track") => {
                let id = lw.get(1).cloned().unwrap_or_default();
                if !safe_name(&id) || lw.len() != 2 {
                    return fail(format!("{id:?} cannot name a track"), "letters, digits, - and _");
                }
                if rw.first().map(String::as_str) != Some("sample") {
                    return fail("a new track plays a sample", "write `track <id> = sample <name> [bus <id>] at <moment>, ...`");
                }
                let sample = rw.get(1).cloned().ok_or(("which sample?".to_string(), "write `track <id> = sample <name> at bar N`".to_string()))?;
                let mut i = 2;
                let mut bus = None;
                if rw.get(i).map(String::as_str) == Some("bus") {
                    bus = Some(rw.get(i + 1).cloned().ok_or(("bus needs an id".to_string(), "e.g. `bus fx`".to_string()))?);
                    i += 2;
                }
                if rw.get(i).map(String::as_str) != Some("at") {
                    return fail("say where the sample plays", "end with `at bar N[, bar M ...]`");
                }
                let at = positions(&rw[i + 1..])?;
                return Ok(Stmt::NewTrack { id, sample, bus, at });
            }
            _ => {}
        }
    }
    let (head, rest) = head_rest(text).ok_or(("a line is `<what>: <changes>`".to_string(), "e.g. `track bass: gain = -2` or `clip bass at bar 33: move to bar 49`".to_string()))?;
    let hw = words(head);
    match hw.first().map(String::as_str) {
        Some("master") if hw.len() == 1 => {
            let target = StripRef::Master;
            let changes = split_outside(rest, ';').iter().map(|c| strip_change(&words(c), &target)).collect::<Result<Vec<_>, _>>()?;
            Ok(Stmt::Strip { target, changes })
        }
        Some("track") | Some("bus") if hw.len() == 2 => {
            let target = if hw[0] == "track" { StripRef::Track(hw[1].clone()) } else { StripRef::Bus(hw[1].clone()) };
            let changes = split_outside(rest, ';').iter().map(|c| strip_change(&words(c), &target)).collect::<Result<Vec<_>, _>>()?;
            if changes.is_empty() {
                return fail("no change after the colon", "e.g. `track bass: gain = -2`");
            }
            Ok(Stmt::Strip { target, changes })
        }
        Some("clip") => {
            let track = hw.get(1).cloned().ok_or(("which track's clip?".to_string(), "write `clip <track> at <moment>: <change>`".to_string()))?;
            if hw.get(2).map(String::as_str) != Some("at") {
                return fail("name a clip by a moment it plays", "write `clip <track> at bar N: <change>`");
            }
            let (at, used) = pos(&hw[3..]).ok_or(("the clip's moment is unreadable".to_string(), "write `bar N`, m:ss.s, <n>s or `frame N`".to_string()))?;
            if 3 + used != hw.len() {
                return fail("unexpected words before the colon", "write `clip <track> at <moment>: <change>`");
            }
            let ops = split_outside(rest, ';').iter().map(|c| clip_op(&words(c))).collect::<Result<Vec<_>, _>>()?;
            if ops.is_empty() {
                return fail("no change after the colon", "e.g. `move to bar 49`");
            }
            Ok(Stmt::Clip { track, at, ops })
        }
        Some("clips") if hw.len() == 2 => {
            // clips <track>: add [source <time>] [length <len>] at <moments> [every <len> until <moment>]
            let w = words(rest);
            if w.first().map(String::as_str) != Some("add") {
                return fail("`clips <track>:` adds clips", "write `clips <track>: add at bar N[, bar M]` or `... add at bar N every 1 beat until bar M`");
            }
            let mut i = 1;
            let mut source = Pos::Frame(0);
            let mut length = None;
            loop {
                match w.get(i).map(String::as_str) {
                    Some("source") => {
                        let (p, u) = pos(&w[i + 1..]).ok_or(("source needs a time in the file".to_string(), "e.g. `source 0:12.5`".to_string()))?;
                        source = match p {
                            Pos::Seconds(_) | Pos::Frame(_) => p,
                            Pos::Bar(_) => return fail("source is a time in the file, not a bar of the song", "write seconds, m:ss.s or `frame N`, e.g. `source 0:12.5`"),
                        };
                        i += 1 + u;
                    }
                    Some("length") => {
                        let (l, u) = len(&w[i + 1..]).ok_or(("length needs a length".to_string(), "e.g. `length 1 bar`".to_string()))?;
                        length = Some(l);
                        i += 1 + u;
                    }
                    _ => break,
                }
            }
            if w.get(i).map(String::as_str) != Some("at") {
                return fail("say where the clips go", "write `add at bar N[, bar M ...]`");
            }
            let every_at = w.iter().position(|x| x == "every");
            let (at_words, every) = match every_at {
                Some(e) => {
                    let (l, u) = len(&w[e + 1..]).ok_or(("every needs a length".to_string(), "e.g. `every 1 beat until bar 9`".to_string()))?;
                    if w.get(e + 1 + u).map(String::as_str) != Some("until") {
                        return fail("every needs an end", "write `every <length> until <moment>`");
                    }
                    let (until, _) = pos(&w[e + 2 + u..]).ok_or(("until needs a moment".to_string(), "e.g. `until bar 9`".to_string()))?;
                    (&w[i + 1..e], Some((l, until)))
                }
                None => (&w[i + 1..], None),
            };
            let at = positions(at_words)?;
            Ok(Stmt::Add { track: hw[1].clone(), source, length, at, every })
        }
        _ => fail(
            format!("{head:?} is not something an edit changes"),
            "lines start with `track <id>:`, `bus <id>:`, `master:`, `clip <track> at <moment>:`, `clips <track>:`, `sample <name> =`, `slice <name> =` or `track <id> = sample`",
        ),
    }
}

/// Read a script: its statements, and the lines it could not read.
pub fn parse(source: &str) -> (Vec<Line>, Vec<Diagnostic>) {
    let mut lines = Vec::new();
    let mut diags = Vec::new();
    for (i, raw) in source.lines().enumerate() {
        let text = uncomment(raw).trim();
        if text.is_empty() {
            continue;
        }
        match statement(text) {
            Ok(stmt) => lines.push(Line { line: i + 1, stmt }),
            Err((m, r)) => diags.push(Diagnostic::error("rule:edit-syntax", m, r, i + 1)),
        }
    }
    (lines, diags)
}

// ── audio for samples ──────────────────────────────────────────────────

pub(crate) type Audio = Arc<(Vec<f32>, u32)>;

/// Decoded sources, kept while scripts are checked as they are typed.
fn cache() -> &'static Mutex<Vec<(PathBuf, Option<std::time::SystemTime>, Audio)>> {
    static C: std::sync::OnceLock<Mutex<Vec<(PathBuf, Option<std::time::SystemTime>, Audio)>>> = std::sync::OnceLock::new();
    C.get_or_init(|| Mutex::new(Vec::new()))
}

pub(crate) fn load_audio(path: &Path) -> Result<Audio, String> {
    let mtime = std::fs::metadata(path).and_then(|m| m.modified()).ok();
    {
        let c = cache().lock().unwrap();
        if let Some((_, _, a)) = c.iter().find(|(p, m, _)| p == path && *m == mtime) {
            return Ok(Arc::clone(a));
        }
    }
    let is_wav = path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("wav"));
    let (audio, rate) = if is_wav {
        examples::read_stereo(path).or_else(|_| examples::decode(path).map(|(a, r, _)| (a, r)))?
    } else {
        let (a, r, _) = examples::decode(path)?;
        (a, r)
    };
    let a: Audio = Arc::new((audio, rate));
    let mut c = cache().lock().unwrap();
    c.retain(|(p, _, _)| p != path);
    c.push((path.to_path_buf(), mtime, Arc::clone(&a)));
    while c.len() > 3 {
        c.remove(0);
    }
    Ok(a)
}

/// Stereo resampling by windowed sinc (Blackman, 32 zero crossings), the
/// same output for the same input on every machine.
pub fn resample(audio: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || audio.is_empty() {
        return audio.to_vec();
    }
    let n_in = audio.len() / 2;
    let ratio = to as f64 / from as f64;
    let n_out = (n_in as f64 * ratio).round() as usize;
    let cutoff = ratio.min(1.0);
    const ZC: f64 = 32.0;
    let half = (ZC / cutoff).ceil() as isize;
    let mut out = vec![0.0f32; n_out * 2];
    for j in 0..n_out {
        let x = j as f64 / ratio;
        let c = x.floor() as isize;
        let (mut l, mut r, mut wsum) = (0.0f64, 0.0f64, 0.0f64);
        for k in (c - half + 1)..=(c + half) {
            if k < 0 || k as usize >= n_in {
                continue;
            }
            let t = x - k as f64;
            let arg = t * cutoff;
            let sinc = if arg.abs() < 1e-12 { 1.0 } else { (std::f64::consts::PI * arg).sin() / (std::f64::consts::PI * arg) };
            let u = (t / half as f64 + 1.0) / 2.0; // 0..1 across the window
            if !(0.0..=1.0).contains(&u) {
                continue;
            }
            let w = 0.42 - 0.5 * (2.0 * std::f64::consts::PI * u).cos() + 0.08 * (4.0 * std::f64::consts::PI * u).cos();
            let g = sinc * w * cutoff;
            l += audio[2 * k as usize] as f64 * g;
            r += audio[2 * k as usize + 1] as f64 * g;
            wsum += g;
        }
        let norm = if wsum.abs() > 1e-9 { cutoff / wsum * (1.0 / cutoff) } else { 1.0 };
        out[2 * j] = (l * norm) as f32;
        out[2 * j + 1] = (r * norm) as f32;
    }
    out
}

/// Cut `[a, b)` seconds of stereo audio at `rate`, resampled to `to`, with
/// linear fades in and out and a gain.
fn cut(audio: &[f32], rate: u32, a: f64, b: f64, to: u32, fade_ms: f64, gain_db: f64) -> Vec<f32> {
    let n = audio.len() / 2;
    let s = ((a * rate as f64).round().max(0.0) as usize).min(n);
    let e = ((b * rate as f64).round().max(0.0) as usize).min(n);
    let mut out = resample(&audio[2 * s..2 * e.max(s)], rate, to);
    let frames = out.len() / 2;
    let fade = ((fade_ms / 1000.0 * to as f64).round() as usize).min(frames / 2);
    let g = 10f64.powf(gain_db / 20.0) as f32;
    for i in 0..frames {
        let mut k = g;
        if fade > 0 {
            if i < fade {
                k *= i as f32 / fade as f32;
            }
            if frames - 1 - i < fade {
                k *= (frames - 1 - i) as f32 / fade as f32;
            }
        }
        out[2 * i] *= k;
        out[2 * i + 1] *= k;
    }
    out
}

pub fn samples_dir(dir: &Path) -> PathBuf {
    dir.join("samples")
}

pub fn sample_path(dir: &Path, name: &str) -> PathBuf {
    samples_dir(dir).join(format!("{name}.wav"))
}

/// Write stereo 32-bit float audio as WAV.
pub fn write_wav(path: &Path, audio: &[f32], rate: u32) -> Result<(), String> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    let spec = hound::WavSpec { channels: 2, sample_rate: rate, bits_per_sample: 32, sample_format: hound::SampleFormat::Float };
    let tmp = path.with_extension("wav.tmp");
    let mut w = hound::WavWriter::create(&tmp, spec).map_err(|e| e.to_string())?;
    for s in audio {
        w.write_sample(*s).map_err(|e| e.to_string())?;
    }
    w.finalize().map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, path).map_err(|e| e.to_string())
}

/// Whether the file at `path` already holds exactly this audio, as
/// `write_wav` writes it.
fn holds(path: &Path, audio: &[f32], rate: u32) -> bool {
    let Ok(mut r) = hound::WavReader::open(path) else { return false };
    let s = r.spec();
    if s.channels != 2 || s.sample_rate != rate || s.bits_per_sample != 32 || s.sample_format != hound::SampleFormat::Float || r.len() as usize != audio.len() {
        return false;
    }
    r.samples::<f32>().zip(audio).all(|(a, b)| a.map(|a| a.to_bits() == b.to_bits()).unwrap_or(false))
}

// ── running ────────────────────────────────────────────────────────────

/// What a run did, line by line, for the person reading it.
#[derive(Debug, Clone, Serialize)]
pub struct Outcome {
    pub session: Session,
    /// One plain sentence per statement.
    pub done: Vec<String>,
    /// Samples written (name, frames).
    pub samples: Vec<(String, u64)>,
}

struct Run<'a> {
    dir: &'a Path,
    s: Session,
    /// Samples made by this script, not yet on disk.
    pending: HashMap<String, Vec<f32>>,
    order: Vec<String>,
    done: Vec<String>,
}

impl Run<'_> {
    fn bar(&self) -> f64 {
        self.s.bar_frames()
    }
    fn frame(&self, p: Pos) -> i64 {
        match p {
            Pos::Bar(b) => ((b - 1.0) * self.bar()).round() as i64,
            Pos::Seconds(t) => (t * self.s.sample_rate as f64).round() as i64,
            Pos::Frame(f) => f as i64,
        }
    }
    fn frames(&self, l: Len) -> f64 {
        match l {
            Len::Bars(n) => n * self.bar(),
            Len::Beats(n) => n * self.bar() / 4.0,
            Len::Seconds(t) => t * self.s.sample_rate as f64,
            Len::Frames(f) => f,
        }
    }
    fn say_pos(&self, f: i64) -> String {
        let b = f as f64 / self.bar() + 1.0;
        if (b - b.round()).abs() < 1e-6 {
            format!("bar {}", b.round())
        } else {
            format!("bar {b:.2}")
        }
    }
    /// A sample's audio: made earlier in this script, or on disk.
    fn sample_audio(&self, name: &str) -> Option<Vec<f32>> {
        if let Some(a) = self.pending.get(name) {
            return Some(a.clone());
        }
        let p = sample_path(self.dir, name);
        examples::read_stereo(&p).ok().map(|(a, _)| a)
    }

    /// The audio and rate a sample comes from; times in `source` seconds.
    fn source_audio(&self, src: &Source) -> Result<(Audio, f64), Fail> {
        match src {
            Source::Reference => {
                let r = self.s.reference.as_ref().ok_or(("this project has no reference".to_string(), "set a reference first, or cut from an example or a file".to_string()))?;
                let a = load_audio(Path::new(&r.file)).map_err(|e| (format!("the reference: {e}"), "check the reference file".to_string()))?;
                Ok((a, r.offset as f64 / self.s.sample_rate as f64))
            }
            Source::Example(slug) => {
                if !examples::safe_slug(slug) {
                    return fail(format!("{slug:?} is not an example name"), "see the examples in examples/");
                }
                let p = examples::decoded(self.dir, slug);
                let a = load_audio(&p).map_err(|_| (format!("there is no example {slug:?}"), format!("examples here: {}", examples::list(self.dir).iter().map(|e| e.slug.clone()).collect::<Vec<_>>().join(", "))))?;
                Ok((a, 0.0))
            }
            Source::File(path) => {
                let a = load_audio(Path::new(path)).map_err(|e| (format!("cannot read {path:?}: {e}"), "give the full path of a WAV, MP3, FLAC, OGG or M4A file".to_string()))?;
                Ok((a, 0.0))
            }
        }
    }
    /// A moment in a source as seconds into its file.
    fn source_seconds(&self, src: &Source, p: Pos, offset: f64) -> Result<f64, Fail> {
        match (src, p) {
            (Source::Reference, _) => Ok(self.frame(p) as f64 / self.s.sample_rate as f64 - offset),
            (_, Pos::Seconds(t)) => Ok(t),
            (_, Pos::Bar(_)) => fail("bars are song time: an example or a file has none", "write seconds or m:ss.s in the file"),
            (_, Pos::Frame(f)) => Ok(f as f64 / self.s.sample_rate as f64),
        }
    }

    /// A cut sample tuned as its line says, and words for what was done.
    fn tuned(&self, audio: Vec<f32>, t: &Tune) -> (Vec<f32>, String) {
        if t.is_none() {
            return (audio, String::new());
        }
        let rate = self.s.sample_rate;
        let n = audio.len() / 2;
        let mode = t.mode.unwrap_or(if t.fit.is_some() { tune::Mode::Tones } else { tune::Mode::Repitch });
        let frames = match (t.fit, mode) {
            (Some(l), _) => self.frames(l).round().max(1.0) as usize,
            (None, tune::Mode::Repitch) => (n as f64 * 2f64.powf(-t.pitch / 12.0)).round().max(1.0) as usize,
            (None, _) => n,
        };
        let out = tune::apply(&audio, rate, mode, t.pitch, frames);
        let mut words = Vec::new();
        if t.pitch != 0.0 {
            words.push(format!("{:+} st", t.pitch));
        }
        if t.fit.is_some() {
            words.push(format!("×{:.4} in time", frames as f64 / n.max(1) as f64));
        }
        (out, format!(", tuned {} ({})", words.join(", "), mode.word()))
    }

    fn put_sample(&mut self, name: &str, audio: Vec<f32>) -> u64 {
        let frames = (audio.len() / 2) as u64;
        // a track already playing this sample follows its new length
        let file = sample_path(self.dir, name).display().to_string();
        for t in self.s.tracks.iter_mut().filter(|t| t.file == file) {
            t.frames = frames;
            for c in t.clips.iter_mut() {
                c.length = c.length.min(frames.saturating_sub(c.source));
            }
        }
        if !self.pending.contains_key(name) {
            self.order.push(name.to_string());
        }
        self.pending.insert(name.to_string(), audio);
        frames
    }

    fn strip(&mut self, target: &StripRef) -> Result<&mut Strip, Fail> {
        match target {
            StripRef::Master => Ok(&mut self.s.master),
            StripRef::Track(id) => {
                let ids: Vec<String> = self.s.tracks.iter().map(|t| t.id.clone()).collect();
                self.s.tracks.iter_mut().find(|t| &t.id == id).map(|t| &mut t.strip).ok_or((format!("no track {id:?}"), format!("tracks: {}", ids.join(", "))))
            }
            StripRef::Bus(id) => {
                let ids: Vec<String> = self.s.buses.iter().map(|b| b.id.clone()).collect();
                self.s.buses.iter_mut().find(|b| &b.id == id).map(|b| &mut b.strip).ok_or((format!("no bus {id:?}"), format!("buses: {}", ids.join(", "))))
            }
        }
    }

    fn track_index(&self, id: &str) -> Result<usize, Fail> {
        self.s.tracks.iter().position(|t| t.id == id).ok_or((format!("no track {id:?}"), format!("tracks: {}", self.s.tracks.iter().map(|t| t.id.clone()).collect::<Vec<_>>().join(", "))))
    }

    /// Clear `[a, b)` on a track for a clip placed there: other clips are
    /// cut back, split or removed where they overlap.
    fn carve(clips: &mut Vec<Clip>, a: u64, b: u64) {
        let mut out = Vec::with_capacity(clips.len() + 1);
        for c in clips.drain(..) {
            if c.end() <= a || c.start >= b {
                out.push(c);
                continue;
            }
            if c.start < a {
                out.push(Clip { start: c.start, source: c.source, length: a - c.start });
            }
            if c.end() > b {
                let cut = b - c.start;
                out.push(Clip { start: b, source: c.source + cut, length: c.end() - b });
            }
        }
        *clips = out;
    }

    fn place(clips: &mut Vec<Clip>, c: Clip) {
        Self::carve(clips, c.start, c.end());
        clips.push(c);
        clips.sort_by_key(|c| c.start);
    }

    fn statement(&mut self, stmt: &Stmt) -> Result<(), Fail> {
        match stmt {
            Stmt::Title(_) => {}
            Stmt::Strip { target, changes } => {
                let name = match target {
                    StripRef::Master => "the master".to_string(),
                    StripRef::Track(id) => id.clone(),
                    StripRef::Bus(id) => format!("bus {id}"),
                };
                for ch in changes {
                    match ch {
                        StripChange::Route(bus) => {
                            if !self.s.buses.iter().any(|b| &b.id == bus) {
                                return fail(format!("no bus {bus:?}"), format!("buses: {}", self.s.buses.iter().map(|b| b.id.clone()).collect::<Vec<_>>().join(", ")));
                            }
                            let StripRef::Track(id) = target else { unreachable!() };
                            let i = self.track_index(id)?;
                            self.s.tracks[i].bus = bus.clone();
                            self.done.push(format!("{name} feeds bus {bus}"));
                        }
                        StripChange::Remove => {
                            let StripRef::Track(id) = target else { unreachable!() };
                            let i = self.track_index(id)?;
                            self.s.tracks.remove(i);
                            self.done.push(format!("{name} removed"));
                        }
                        other => {
                            let st = self.strip(target)?;
                            let said = match other {
                                StripChange::Gain { absolute, db } => {
                                    st.gain_db = if *absolute { *db } else { st.gain_db + db }.clamp(-96.0, 24.0);
                                    format!("{name} gain {:.1} dB", st.gain_db)
                                }
                                StripChange::Pan { absolute, v } => {
                                    st.pan = if *absolute { *v } else { st.pan + v }.clamp(-1.0, 1.0);
                                    format!("{name} pan {:.2}", st.pan)
                                }
                                StripChange::Mute(m) => {
                                    st.mute = *m;
                                    format!("{name} {}", if *m { "muted" } else { "unmuted" })
                                }
                                StripChange::Solo(m) => {
                                    st.solo = *m;
                                    format!("{name} {}", if *m { "soloed" } else { "unsoloed" })
                                }
                                StripChange::Insert { insert, at } => {
                                    let i = at.unwrap_or(st.inserts.len()).min(st.inserts.len());
                                    st.inserts.insert(i, insert.clone());
                                    format!("{name}: insert {i} is a new {}", effect_name(insert))
                                }
                                StripChange::Replace { index, insert } => {
                                    let n = st.inserts.len();
                                    let slot = st.inserts.get_mut(*index).ok_or((format!("{name} has no insert {index}"), format!("it has {n} (counted from 0)")))?;
                                    *slot = insert.clone();
                                    format!("{name}: insert {index} is now a {}", effect_name(insert))
                                }
                                StripChange::Set { index, params } => {
                                    let n = st.inserts.len();
                                    let slot = st.inserts.get_mut(*index).ok_or((format!("{name} has no insert {index}"), format!("it has {n} (counted from 0)")))?;
                                    let mut v = serde_json::to_value(&*slot).map_err(|e| (e.to_string(), String::new()))?;
                                    let kind = v["type"].as_str().unwrap_or("").to_string();
                                    let known = known_params(&kind).unwrap_or_default();
                                    for (k, val) in params {
                                        if k != "bypass" && !known.contains(k) {
                                            return fail(format!("{kind} has no parameter {k:?}"), format!("its parameters: {}", known.join(", ")));
                                        }
                                        v[k] = val.clone();
                                    }
                                    *slot = serde_json::from_value(v).map_err(|e| (format!("{kind}: {e}"), "check the values".to_string()))?;
                                    format!("{name}: insert {index} ({kind}) {}", params.iter().map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join(", "))
                                }
                                StripChange::RemoveInsert(index) => {
                                    if *index >= st.inserts.len() {
                                        return fail(format!("{name} has no insert {index}"), format!("it has {} (counted from 0)", st.inserts.len()));
                                    }
                                    st.inserts.remove(*index);
                                    format!("{name}: insert {index} removed")
                                }
                                StripChange::Route(_) | StripChange::Remove => unreachable!(),
                            };
                            self.done.push(said);
                        }
                    }
                }
            }
            Stmt::Clip { track, at, ops } => {
                let ti = self.track_index(track)?;
                let at_f = self.frame(*at).max(0) as u64;
                let file_frames = self.s.tracks[ti].frames;
                let mut clips = self.s.tracks[ti].placed();
                clips.retain(|c| c.length > 0);
                let mut idx = clips.iter().position(|c| c.start <= at_f && at_f < c.end()).ok_or_else(|| {
                    let list = clips.iter().take(12).map(|c| format!("{}–{}", self.say_pos(c.start as i64), self.say_pos(c.end() as i64))).collect::<Vec<_>>().join(", ");
                    (format!("no clip of {track} plays at {}", self.say_pos(at_f as i64)), format!("its clips: {list}"))
                })?;
                for op in ops {
                    let Some(c) = clips.get(idx).copied() else {
                        return fail("the clip was deleted earlier on this line", "put changes before `delete`");
                    };
                    match op {
                        ClipOp::MoveTo(p) => {
                            let to = self.frame(*p);
                            if to < 0 {
                                return fail("a clip cannot start before the song", "move it to bar 1 or later");
                            }
                            clips.remove(idx);
                            let m = Clip { start: to as u64, ..c };
                            Self::place(&mut clips, m);
                            idx = clips.iter().position(|x| *x == m).unwrap_or(0);
                            self.done.push(format!("{track}: the clip at {} moved to {}", self.say_pos(c.start as i64), self.say_pos(to)));
                        }
                        ClipOp::MoveBy(l, sign) => {
                            let to = c.start as i64 + (sign * self.frames(*l)).round() as i64;
                            if to < 0 {
                                return fail("a clip cannot start before the song", "move it by less");
                            }
                            clips.remove(idx);
                            let m = Clip { start: to as u64, ..c };
                            Self::place(&mut clips, m);
                            idx = clips.iter().position(|x| *x == m).unwrap_or(0);
                            self.done.push(format!("{track}: the clip at {} moved to {}", self.say_pos(c.start as i64), self.say_pos(to)));
                        }
                        ClipOp::StartAt(p) => {
                            let to = self.frame(*p);
                            let delta = to - c.start as i64;
                            if to >= c.end() as i64 {
                                return fail(format!("the clip ends at {}: it cannot start there", self.say_pos(c.end() as i64)), "start it before its end");
                            }
                            if (c.source as i64 + delta) < 0 || to < 0 {
                                return fail(format!("the file starts at {}: the clip cannot reach earlier", self.say_pos(c.start as i64 - c.source as i64)), "start it later");
                            }
                            clips.remove(idx);
                            let m = Clip { start: to as u64, source: (c.source as i64 + delta) as u64, length: (c.length as i64 - delta) as u64 };
                            Self::place(&mut clips, m);
                            idx = clips.iter().position(|x| *x == m).unwrap_or(0);
                            self.done.push(format!("{track}: the clip now starts at {}", self.say_pos(to)));
                        }
                        ClipOp::EndAt(_) | ClipOp::Length(_) => {
                            let end = match op {
                                ClipOp::EndAt(p) => self.frame(*p),
                                ClipOp::Length(l) => c.start as i64 + self.frames(*l).round() as i64,
                                _ => unreachable!(),
                            };
                            if end <= c.start as i64 {
                                return fail(format!("the clip starts at {}: it must end after that", self.say_pos(c.start as i64)), "end it later");
                            }
                            let length = (end - c.start as i64) as u64;
                            if c.source + length > file_frames {
                                return fail(
                                    format!("the file runs out at {}", self.say_pos((c.start + file_frames - c.source) as i64)),
                                    "end the clip there or earlier, or copy it to repeat",
                                );
                            }
                            clips.remove(idx);
                            let m = Clip { length, ..c };
                            Self::place(&mut clips, m);
                            idx = clips.iter().position(|x| *x == m).unwrap_or(0);
                            self.done.push(format!("{track}: the clip now ends at {}", self.say_pos(end)));
                        }
                        ClipOp::CopyTo(p, times) => {
                            let to = self.frame(*p);
                            if to < 0 {
                                return fail("a clip cannot start before the song", "copy it to bar 1 or later");
                            }
                            for k in 0..*times as u64 {
                                Self::place(&mut clips, Clip { start: to as u64 + k * c.length, ..c });
                            }
                            idx = clips.iter().position(|x| *x == c).unwrap_or(usize::MAX);
                            self.done.push(format!("{track}: the clip at {} copied to {}{}", self.say_pos(c.start as i64), self.say_pos(to), if *times > 1 { format!(", {times} times") } else { String::new() }));
                        }
                        ClipOp::Split(p) => {
                            let at = self.frame(*p);
                            if at <= c.start as i64 || at >= c.end() as i64 {
                                return fail(format!("the clip plays {}–{}: split inside it", self.say_pos(c.start as i64), self.say_pos(c.end() as i64)), "split at a moment within the clip");
                            }
                            let cut = at as u64 - c.start;
                            clips[idx] = Clip { length: cut, ..c };
                            clips.insert(idx + 1, Clip { start: at as u64, source: c.source + cut, length: c.length - cut });
                            self.done.push(format!("{track}: the clip split at {}", self.say_pos(at)));
                        }
                        ClipOp::Delete => {
                            clips.remove(idx);
                            idx = usize::MAX;
                            self.done.push(format!("{track}: the clip at {} deleted", self.say_pos(c.start as i64)));
                        }
                    }
                }
                if clips.is_empty() {
                    // an empty list means "the whole file once": an empty clip plays nothing
                    clips.push(Clip { start: 0, source: 0, length: 0 });
                }
                self.s.tracks[ti].clips = clips;
            }
            Stmt::Add { track, source, length, at, every } => {
                let ti = self.track_index(track)?;
                let file_frames = self.s.tracks[ti].frames;
                let src = match source {
                    Pos::Seconds(t) => (t * self.s.sample_rate as f64).round().max(0.0) as u64,
                    Pos::Frame(f) => *f,
                    Pos::Bar(_) => unreachable!(),
                };
                if src >= file_frames {
                    return fail("the source time is past the end of the file", "start earlier in the file");
                }
                let len = match length {
                    Some(l) => (self.frames(*l).round() as u64).min(file_frames - src),
                    None => file_frames - src,
                };
                if len == 0 {
                    return fail("a clip needs a length", "give a longer length");
                }
                let mut starts: Vec<i64> = at.iter().map(|p| self.frame(*p)).collect();
                if let Some((step, until)) = every {
                    let step = self.frames(*step);
                    let until = self.frame(*until);
                    if step < 1.0 {
                        return fail("every needs a length", "e.g. `every 1 beat`");
                    }
                    let first = *starts.last().ok_or(("every needs a first moment".to_string(), "write `at bar N every ...`".to_string()))? as f64;
                    let mut k = 1.0;
                    while (first + k * step).round() < until as f64 {
                        starts.push((first + k * step).round() as i64);
                        k += 1.0;
                        if starts.len() > 4096 {
                            return fail("more than 4096 clips", "use a longer step or an earlier end");
                        }
                    }
                }
                let mut clips = self.s.tracks[ti].placed();
                clips.retain(|c| c.length > 0);
                for s0 in &starts {
                    if *s0 < 0 {
                        return fail("a clip cannot start before the song", "place it at bar 1 or later");
                    }
                    Self::place(&mut clips, Clip { start: *s0 as u64, source: src, length: len });
                }
                self.s.tracks[ti].clips = clips;
                self.done.push(format!("{track}: {} clip{} added from {}", starts.len(), if starts.len() == 1 { "" } else { "s" }, self.say_pos(starts[0])));
            }
            Stmt::Loop(bars) => {
                self.s.loop_bars = *bars;
                self.done.push(match bars {
                    Some((a, b)) if a == b => format!("loop: bar {a}"),
                    Some((a, b)) => format!("loop: bars {a}-{b}"),
                    None => "loop: none".into(),
                });
            }
            Stmt::Key(k) => {
                self.s.key = k.clone();
                self.done.push(match k {
                    Some(k) => format!("key: {k}"),
                    None => "key: none".into(),
                });
            }
            Stmt::Sample { name, source, from, to, fade_ms, gain_db, tune } => {
                let (audio, offset) = self.source_audio(source)?;
                let a = self.source_seconds(source, *from, offset)?;
                let b = self.source_seconds(source, *to, offset)?;
                let dur = audio.0.len() as f64 / 2.0 / audio.1 as f64;
                if b <= a {
                    return fail("the range ends before it starts", "write `<start> to <end>`");
                }
                if a < 0.0 || b > dur + 1e-6 {
                    return fail(format!("the source runs 0:00 to {}", super::plan::clock(dur)), "cut within it");
                }
                let out = cut(&audio.0, audio.1, a, b, self.s.sample_rate, *fade_ms, *gain_db);
                let (out, tuned) = self.tuned(out, tune);
                let frames = self.put_sample(name, out);
                self.done.push(format!("sample {name}: {:.3} s ({frames} frames){tuned}", frames as f64 / self.s.sample_rate as f64));
            }
            Stmt::Instrument(ins) => {
                let Instrument { name, source, range, root, notes, length, attack_ms, release_ms, through, gain_db } = ins.as_ref();
                let (audio, offset) = self.source_audio(source)?;
                let dur = audio.0.len() as f64 / 2.0 / audio.1 as f64;
                let (a, b) = match range {
                    Some((f, t)) => (self.source_seconds(source, *f, offset)?, self.source_seconds(source, *t, offset)?),
                    None => (0.0, dur),
                };
                if b <= a || a < 0.0 || b > dur + 1e-6 {
                    return fail(format!("the range must lie within 0:00 to {}", super::plan::clock(dur)), "write `<start> to <end>` inside the source");
                }
                let one = cut(&audio.0, audio.1, a, b, self.s.sample_rate, 0.0, 0.0);
                let stages = match through {
                    Some(f) => super::construct::file_stages(self.dir, f).map_err(|e| (e, "write the construct in the Sangoma file, or drop `through`".to_string()))?.1,
                    None => Vec::new(),
                };
                let frames = self.frames(*length).round().max(1.0) as usize;
                let n_stages = stages.len();
                let out = super::sketch::play(one, self.s.sample_rate, self.s.tempo, *root as f64, *attack_ms, *release_ms, notes, frames, stages, *gain_db).map_err(|e| (e, "drop `through`, or use operators that sound".to_string()))?;
                let starts = notes.iter().map(|st| if let super::sketch::Step::Play(c) = st { c.len() } else { 0 }).sum::<usize>();
                let frames = self.put_sample(name, out);
                let via = through.as_ref().map(|f| format!(" through {f} ({n_stages} stage{})", if n_stages == 1 { "" } else { "s" })).unwrap_or_default();
                self.done.push(format!("sample {name}: played at root {}, {starts} note{} a loop of {} steps, {:.3} s{via}", super::sketch::note_name(*root), if starts == 1 { "" } else { "s" }, notes.len(), frames as f64 / self.s.sample_rate as f64));
            }
            Stmt::HitSample { name, example, label, n, length, fade_ms, gain_db, tune } => {
                let source = Source::Example(example.clone());
                let (audio, _) = self.source_audio(&source)?;
                let ex = examples::load(self.dir, example).ok_or((format!("no notes for example {example:?}"), "mark hits on it in the Examples view".to_string()))?;
                let mut hits: Vec<&examples::Hit> = ex.notes.hits.iter().filter(|h| &h.label == label && !h.suggested).collect();
                if hits.is_empty() {
                    hits = ex.notes.hits.iter().filter(|h| &h.label == label).collect();
                }
                hits.sort_by(|a, b| a.t.total_cmp(&b.t));
                let h = hits.get(n - 1).ok_or((format!("{example} has {} {label} hit{}", hits.len(), if hits.len() == 1 { "" } else { "s" }), "pick one of them, or mark more in the Examples view".to_string()))?;
                let mut all: Vec<f64> = ex.notes.hits.iter().map(|x| x.t).filter(|t| *t > h.t + 0.01).collect();
                all.sort_by(|a, b| a.total_cmp(b));
                let dur = audio.0.len() as f64 / 2.0 / audio.1 as f64;
                let end = match length {
                    Some(l) => h.t + self.frames(*l) / self.s.sample_rate as f64,
                    None => all.first().copied().unwrap_or(dur).min(h.t + 1.0),
                }
                .min(dur);
                let out = cut(&audio.0, audio.1, h.t, end, self.s.sample_rate, *fade_ms, *gain_db);
                let (out, tuned) = self.tuned(out, tune);
                let frames = self.put_sample(name, out);
                self.done.push(format!("sample {name}: {label} hit {n} of {example} at {}, {:.3} s{tuned}", super::plan::clock(h.t), frames as f64 / self.s.sample_rate as f64));
            }
            Stmt::Slice { name, source, from, to, by, fade_ms } => {
                let (audio, offset) = self.source_audio(source)?;
                let a = self.source_seconds(source, *from, offset)?;
                let b = self.source_seconds(source, *to, offset)?;
                let dur = audio.0.len() as f64 / 2.0 / audio.1 as f64;
                if b <= a || a < 0.0 || b > dur + 1e-6 {
                    return fail(format!("the range must lie within 0:00 to {}", super::plan::clock(dur)), "write `<start> to <end>` inside the source");
                }
                let mut cuts: Vec<f64> = match by {
                    SliceBy::Every(l) => {
                        let step = self.frames(*l) / self.s.sample_rate as f64;
                        if step < 0.005 {
                            return fail("slices shorter than 5 ms", "slice every longer length");
                        }
                        let mut v = Vec::new();
                        let mut t = a;
                        while t < b - 1e-9 {
                            v.push(t);
                            t += step;
                        }
                        v
                    }
                    SliceBy::Hits(label) => {
                        let marked: Vec<f64> = match source {
                            Source::Example(slug) => examples::load(self.dir, slug)
                                .map(|e| e.notes.hits.iter().filter(|h| label.as_ref().is_none_or(|l| &h.label == l)).map(|h| h.t).filter(|t| *t >= a && *t < b).collect())
                                .unwrap_or_default(),
                            _ => Vec::new(),
                        };
                        if !marked.is_empty() {
                            marked
                        } else {
                            if label.is_some() && matches!(source, Source::Example(_)) {
                                return fail(format!("no {} hits are marked there", label.as_deref().unwrap_or("")), "mark them in the Examples view, or slice `by hits` with no label to find onsets");
                            }
                            examples::suggest_hits(&audio.0, audio.1, a, b).into_iter().map(|h| h.t).collect()
                        }
                    }
                };
                cuts.sort_by(|x, y| x.total_cmp(y));
                cuts.dedup_by(|x, y| (*x - *y).abs() < 0.01);
                if cuts.is_empty() {
                    return fail("nothing to slice at in that range", "widen it, or slice `every <length>`");
                }
                if cuts.len() > 256 {
                    return fail(format!("{} slices", cuts.len()), "slice a shorter range (at most 256 slices)");
                }
                for (i, t) in cuts.iter().enumerate() {
                    let end = cuts.get(i + 1).copied().unwrap_or(b);
                    let out = cut(&audio.0, audio.1, *t, end, self.s.sample_rate, *fade_ms, 0.0);
                    self.put_sample(&format!("{name}-{}", i + 1), out);
                }
                self.done.push(format!("slices {name}-1 … {name}-{} ({} slices)", cuts.len(), cuts.len()));
            }
            Stmt::NewTrack { id, sample, bus, at } => {
                if self.s.tracks.iter().any(|t| &t.id == id) {
                    return fail(format!("there is already a track {id:?}"), "choose another name, or add clips to it with `clips <id>: add at ...`");
                }
                let audio = self.sample_audio(sample).ok_or((format!("there is no sample {sample:?}"), "make it first with `sample <name> = ...` (samples/ holds the ones made before)".to_string()))?;
                let frames = (audio.len() / 2) as u64;
                if frames == 0 {
                    return fail(format!("the sample {sample:?} is empty"), "cut a longer range");
                }
                let bus_id = match bus {
                    Some(b) => {
                        if !self.s.buses.iter().any(|x| &x.id == b) {
                            return fail(format!("no bus {b:?}"), format!("buses: {}", self.s.buses.iter().map(|b| b.id.clone()).collect::<Vec<_>>().join(", ")));
                        }
                        b.clone()
                    }
                    None => {
                        if !self.s.buses.iter().any(|x| x.id == "samples") {
                            self.s.buses.push(Bus { id: "samples".into(), name: "Samples".into(), colour: "#c08a3e".into(), strip: Strip::default() });
                        }
                        "samples".into()
                    }
                };
                let mut clips = Vec::new();
                for p in at {
                    let s0 = self.frame(*p);
                    if s0 < 0 {
                        return fail("a clip cannot start before the song", "place it at bar 1 or later");
                    }
                    Self::place(&mut clips, Clip { start: s0 as u64, source: 0, length: frames });
                }
                self.s.tracks.push(Track {
                    id: id.clone(),
                    name: id.clone(),
                    file: sample_path(self.dir, sample).display().to_string(),
                    role: "sample".into(),
                    colour: "#c08a3e".into(),
                    offset: 0,
                    frames,
                    channels: 2,
                    bus: bus_id.clone(),
                    clips,
                    strip: Strip::default(),
                });
                self.done.push(format!("track {id} plays sample {sample} at {} (bus {bus_id})", at.iter().map(|p| self.say_pos(self.frame(*p))).collect::<Vec<_>>().join(", ")));
            }
        }
        Ok(())
    }
}

fn effect_name(i: &Insert) -> String {
    serde_json::to_value(i).ok().and_then(|v| v["type"].as_str().map(str::to_string)).unwrap_or_default()
}

/// A value as a script writes it.
fn value_words(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::Bool(b) => if *b { "on" } else { "off" }.into(),
        serde_json::Value::Number(n) => n.as_f64().map(|x| format!("{x}")).unwrap_or_else(|| n.to_string()),
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(a) => format!("[{}]", a.iter().map(value_words).collect::<Vec<_>>().join(", ")),
        other => other.to_string(),
    }
}

/// An insert as script words: `eq low_hz 80 low_db 3`, naming only the
/// parameters that differ from the effect's defaults.
pub fn insert_words(i: &Insert) -> String {
    let Ok(v) = serde_json::to_value(i) else { return String::new() };
    let kind = v["type"].as_str().unwrap_or("").to_string();
    let defaults = serde_json::from_value::<Insert>(serde_json::json!({ "type": kind })).ok().and_then(|d| serde_json::to_value(d).ok()).unwrap_or_default();
    let mut out = kind.clone();
    if let Some(obj) = v.as_object() {
        let mut keys: Vec<&String> = obj.keys().filter(|k| *k != "type").collect();
        // the effect's own order, then bypass last
        let order = known_params(&kind).unwrap_or_default();
        keys.sort_by_key(|k| order.iter().position(|o| o == *k).unwrap_or(usize::MAX));
        for k in keys {
            if obj[k] != defaults[k.as_str()] {
                out.push_str(&format!(" {k} {}", value_words(&obj[k])));
            }
        }
    }
    out
}

/// Run a script on a copy of the session. Nothing is written; the samples
/// it makes are returned with the new session.
pub fn dry_run(source: &str, session: &Session, dir: &Path) -> (Option<(Outcome, Vec<(String, Vec<f32>)>)>, CheckResult) {
    let (lines, mut diags) = parse(source);
    if lines.is_empty() && diags.is_empty() {
        diags.push(Diagnostic::warning("rule:edit-empty", "the script changes nothing", "write at least one change", 1));
    }
    let mut run = Run { dir, s: session.clone(), pending: HashMap::new(), order: Vec::new(), done: Vec::new() };
    if diags.iter().all(|d| d.severity != Severity::Error) {
        for l in &lines {
            if let Err((m, r)) = run.statement(&l.stmt) {
                diags.push(Diagnostic::error("rule:edit-apply", m, r, l.line));
                break;
            }
        }
    }
    let accepted = diags.iter().all(|d| d.severity != Severity::Error);
    let res = CheckResult { accepted, diagnostics: diags, declarations: Vec::new() };
    if !accepted {
        return (None, res);
    }
    let samples: Vec<(String, Vec<f32>)> = run.order.iter().filter_map(|n| run.pending.remove(n).map(|a| (n.clone(), a))).collect();
    let outcome = Outcome { samples: samples.iter().map(|(n, a)| (n.clone(), (a.len() / 2) as u64)).collect(), session: run.s, done: run.done };
    (Some((outcome, samples)), res)
}

/// Check a script against the session, without writing anything.
pub fn check(source: &str, session: &Session, dir: &Path) -> CheckResult {
    dry_run(source, session, dir).1
}

/// Run a script: the new session, with its samples written to disk. A
/// sample whose file already holds the same audio is left alone, so an
/// undo, a redo or a replay rewrites no file that has not changed.
pub fn apply(source: &str, session: &Session, dir: &Path) -> Result<Outcome, CheckResult> {
    let (out, res) = dry_run(source, session, dir);
    let Some((outcome, samples)) = out else { return Err(res) };
    for (name, audio) in &samples {
        let path = sample_path(dir, name);
        if holds(&path, audio, session.sample_rate) {
            continue;
        }
        if let Err(e) = write_wav(&path, audio, session.sample_rate) {
            return Err(CheckResult { accepted: false, diagnostics: vec![Diagnostic::error("rule:edit-write", format!("writing sample {name}: {e}"), "check the disk", 1)], declarations: Vec::new() });
        }
    }
    Ok(outcome)
}

// ── the journal ────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Entry {
    /// The script, relative to the project (`edits/0003-bass-up.edit`).
    pub file: String,
    /// The lines that ran, 1-based, inclusive.
    pub from: usize,
    pub to: usize,
    /// SHA-256 of those lines, so a changed script is noticed.
    pub sha: String,
    /// "you" (the studio's controls) or "assistant".
    pub by: String,
    pub at: String,
    /// SHA-256 of session.json after the run.
    pub after: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Journal {
    /// SHA-256 of `edits/base.json`.
    pub base: String,
    pub entries: Vec<Entry>,
    /// The entries `undo` took back, the latest last: what `redo` runs
    /// again. Anything new that is recorded empties it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub undone: Vec<Entry>,
}

pub fn edits_dir(dir: &Path) -> PathBuf {
    dir.join("edits")
}

fn journal_path(dir: &Path) -> PathBuf {
    edits_dir(dir).join("journal.json")
}

fn base_path(dir: &Path) -> PathBuf {
    edits_dir(dir).join("base.json")
}

pub fn load_journal(dir: &Path) -> Journal {
    std::fs::read(journal_path(dir)).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
}

fn save_journal(dir: &Path, j: &Journal) -> Result<(), String> {
    std::fs::create_dir_all(edits_dir(dir)).map_err(|e| e.to_string())?;
    std::fs::write(journal_path(dir), serde_json::to_vec_pretty(j).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
}

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", sha2::Sha256::digest(bytes))
}

/// The bytes `session.json` is written as.
pub fn session_bytes(s: &Session) -> Vec<u8> {
    serde_json::to_vec_pretty(s).unwrap_or_default()
}

fn lines_of(text: &str, from: usize, to: usize) -> String {
    text.lines().skip(from.saturating_sub(1)).take(to + 1 - from).collect::<Vec<_>>().join("\n")
}

fn slug(title: &str) -> String {
    let mut s: String = title.to_lowercase().chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '-' }).collect();
    while s.contains("--") {
        s = s.replace("--", "-");
    }
    let mut s = s.trim_matches('-').to_string();
    s.truncate(40);
    let s = s.trim_end_matches('-').to_string();
    if s.is_empty() {
        "edit".into()
    } else {
        s
    }
}

/// The next script's name: `edits/NNNN-<slug>.edit`.
pub fn next_file(dir: &Path, title: &str) -> String {
    let n = std::fs::read_dir(edits_dir(dir))
        .map(|d| d.flatten().filter_map(|e| e.file_name().to_string_lossy().split('-').next().and_then(|x| x.parse::<u32>().ok())).max().unwrap_or(0))
        .unwrap_or(0);
    format!("edits/{:04}-{}.edit", n + 1, slug(title))
}

pub(crate) fn now() -> String {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    // UTC, written plainly
    let (days, secs) = (t / 86400, t % 86400);
    let (y, m, d) = civil(days as i64);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", secs / 3600, secs / 60 % 60, secs % 60)
}

fn civil(z: i64) -> (i64, u32, u32) {
    let z = z + 719468;
    let era = z.div_euclid(146097);
    let doe = z.rem_euclid(146097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + if m <= 2 { 1 } else { 0 }, m, d)
}

/// Keep the session before the first edit, once.
fn ensure_base(dir: &Path, session: &Session, j: &mut Journal) -> Result<(), String> {
    if j.base.is_empty() || !base_path(dir).is_file() {
        let bytes = session_bytes(session);
        std::fs::create_dir_all(edits_dir(dir)).map_err(|e| e.to_string())?;
        std::fs::write(base_path(dir), &bytes).map_err(|e| e.to_string())?;
        j.base = sha(&bytes);
        j.entries.clear();
    }
    Ok(())
}

/// The session the journal ends with, by hash.
fn journal_end(j: &Journal) -> &str {
    j.entries.last().map(|e| e.after.as_str()).unwrap_or(j.base.as_str())
}

fn push_snapshot(dir: &Path, session: &Session, j: &mut Journal, title: &str, by: &str) -> Result<(), String> {
    let bytes = session_bytes(session);
    let file = next_file(dir, title).replace(".edit", ".json");
    std::fs::write(dir.join(&file), &bytes).map_err(|e| e.to_string())?;
    let h = sha(&bytes);
    j.entries.push(Entry { file, from: 0, to: 0, sha: h.clone(), by: by.to_string(), at: now(), after: h });
    j.undone.clear();
    Ok(())
}

/// Record a change the kernel made to the session as a whole (stems
/// imported, the song arranged, a take printed, a reference set). Such a
/// change is not a script, so the journal keeps the session after it
/// (`edits/NNNN-<title>.json`) and replay continues from there.
pub fn record_snapshot(dir: &Path, session: &Session, title: &str) -> Result<(), String> {
    let mut j = load_journal(dir);
    if j.base.is_empty() || !base_path(dir).is_file() {
        // nothing recorded yet: this session is where the journal starts
        return ensure_base(dir, session, &mut j).and_then(|_| save_journal(dir, &j));
    }
    if journal_end(&j) == sha(&session_bytes(session)) {
        return Ok(());
    }
    push_snapshot(dir, session, &mut j, title, "kernel")?;
    save_journal(dir, &j)
}

/// Record a session.json that changed without a script, before the next
/// script runs on it.
fn catch_up(dir: &Path, session: &Session) -> Result<(), String> {
    let mut j = load_journal(dir);
    if j.base.is_empty() || !base_path(dir).is_file() || journal_end(&j) == sha(&session_bytes(session)) {
        return Ok(());
    }
    push_snapshot(dir, session, &mut j, "changed outside the scripts", "outside")?;
    save_journal(dir, &j)
}

/// Run lines `from..=to` of the script at `file` (relative to the project)
/// and record them. The script must already be on disk.
pub fn run_recorded(dir: &Path, session: &Session, file: &str, from: usize, to: usize, by: &str) -> Result<Outcome, CheckResult> {
    record_run(dir, session, file, from, to, by, false)
}

/// `run_recorded`; a redo keeps what is still to be redone.
fn record_run(dir: &Path, session: &Session, file: &str, from: usize, to: usize, by: &str, redo: bool) -> Result<Outcome, CheckResult> {
    let text = std::fs::read_to_string(dir.join(file)).map_err(|e| one_error(format!("{file}: {e}")))?;
    // run only those lines, keeping their numbers for diagnostics
    let body: String = text.lines().enumerate().map(|(i, l)| if i + 1 >= from && i + 1 <= to { l } else { "" }).collect::<Vec<_>>().join("\n");
    let mut j = load_journal(dir);
    ensure_base(dir, session, &mut j).map_err(one_error)?;
    if journal_end(&j) != sha(&session_bytes(session)) {
        // session.json changed without a script (by hand on disk, or an
        // older studio): keep it as it is now, so replay reaches it
        push_snapshot(dir, session, &mut j, "changed outside the scripts", "outside").map_err(one_error)?;
    }
    let out = apply(&body, session, dir)?;
    if !redo {
        j.undone.clear();
    }
    j.entries.push(Entry {
        file: file.replace('\\', "/"),
        from,
        to,
        sha: sha(lines_of(&text, from, to).as_bytes()),
        by: by.to_string(),
        at: now(),
        after: sha(&session_bytes(&out.session)),
    });
    save_journal(dir, &j).map_err(one_error)?;
    Ok(out)
}

fn one_error(m: String) -> CheckResult {
    CheckResult { accepted: false, diagnostics: vec![Diagnostic::error("rule:edit-journal", m, "check the edits/ folder", 1)], declarations: Vec::new() }
}

/// The text `run_new` writes for a title and a source.
pub fn new_script(title: &str, source: &str) -> String {
    let mut text = String::new();
    if !source.trim_start().starts_with("edit ") {
        text.push_str(&format!("edit {title}\n"));
    }
    text.push_str(source.trim_end());
    text.push('\n');
    text
}

/// The hash the journal keeps for a script `run_new` wrote and ran whole:
/// with it, the lines of a plan can be recognised as having run
/// (daw/profile.rs).
pub fn new_script_sha(title: &str, source: &str) -> String {
    let text = new_script(title, source);
    sha(lines_of(&text, 1, text.lines().count()).as_bytes())
}

/// The tracks a script makes or puts clips on, in the order it names them.
pub fn tracks_named(source: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for l in parse(source).0 {
        let id = match l.stmt {
            Stmt::NewTrack { id, .. } => id,
            Stmt::Add { track, .. } | Stmt::Clip { track, .. } => track,
            _ => continue,
        };
        if !out.contains(&id) {
            out.push(id);
        }
    }
    out
}

/// The files a script reads samples from (`file "<path>"` sources).
pub fn files_named(source: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for l in parse(source).0 {
        let src = match l.stmt {
            Stmt::Sample { source, .. } | Stmt::Slice { source, .. } => source,
            Stmt::Instrument(i) => i.source,
            _ => continue,
        };
        if let Source::File(f) = src {
            if !out.contains(&f) {
                out.push(f);
            }
        }
    }
    out
}

/// The tracks a script would make new (`track <id> = sample ...`).
pub fn tracks_made(source: &str) -> Vec<String> {
    parse(source).0.into_iter().filter_map(|l| if let Stmt::NewTrack { id, .. } = l.stmt { Some(id) } else { None }).collect()
}

/// Write a new script and run it whole.
pub fn run_new(dir: &Path, session: &Session, title: &str, source: &str, by: &str) -> Result<(String, Outcome), CheckResult> {
    // check before anything is written
    let res = check(source, session, dir);
    if !res.accepted {
        return Err(res);
    }
    catch_up(dir, session).map_err(one_error)?;
    let file = next_file(dir, title);
    let text = new_script(title, source);
    std::fs::create_dir_all(edits_dir(dir)).map_err(|e| one_error(e.to_string()))?;
    std::fs::write(dir.join(&file), &text).map_err(|e| one_error(e.to_string()))?;
    let n = text.lines().count();
    let out = run_recorded(dir, session, &file, 1, n, by)?;
    Ok((file, out))
}

/// Append lines to the running "by hand" script (a new one when the last
/// run was someone else's) and run them.
pub fn run_hand(dir: &Path, session: &Session, lines: &[String]) -> Result<(String, Outcome), CheckResult> {
    let source = lines.join("\n");
    let res = check(&source, session, dir);
    if !res.accepted {
        return Err(res);
    }
    catch_up(dir, session).map_err(one_error)?;
    let j = load_journal(dir);
    let file = match j.entries.last() {
        Some(e) if e.by == "you" && e.file.ends_with("-by-hand.edit") && dir.join(&e.file).is_file() => e.file.clone(),
        _ => {
            let f = next_file(dir, "by hand");
            std::fs::create_dir_all(edits_dir(dir)).map_err(|e| one_error(e.to_string()))?;
            std::fs::write(dir.join(&f), "edit by hand: changes made with the studio's controls, one line per gesture\n").map_err(|e| one_error(e.to_string()))?;
            f
        }
    };
    let mut text = std::fs::read_to_string(dir.join(&file)).map_err(|e| one_error(e.to_string()))?;
    if !text.ends_with('\n') {
        text.push('\n');
    }
    let from = text.lines().count() + 1;
    for l in lines {
        text.push_str(l.trim());
        text.push('\n');
    }
    let to = text.lines().count();
    std::fs::write(dir.join(&file), &text).map_err(|e| one_error(e.to_string()))?;
    match run_recorded(dir, session, &file, from, to, "you") {
        Ok(out) => Ok((file, out)),
        Err(e) => {
            // take the lines back out: they did not run
            let kept = text.lines().take(from - 1).collect::<Vec<_>>().join("\n") + "\n";
            let _ = std::fs::write(dir.join(&file), kept);
            Err(e)
        }
    }
}

/// Rebuild the session from `edits/base.json` by running every recorded
/// edit again. Returns the session and, per entry, whether the result
/// matched what was recorded.
pub fn replay(dir: &Path, write_samples: bool) -> Result<(Session, Vec<bool>), String> {
    let j = load_journal(dir);
    let base = std::fs::read(base_path(dir)).map_err(|_| "no edits have been recorded yet (edits/base.json is missing)".to_string())?;
    if sha(&base) != j.base {
        return Err("edits/base.json differs from the one the journal started from".into());
    }
    let mut s: Session = serde_json::from_slice(&base).map_err(|e| format!("edits/base.json: {e}"))?;
    let mut matched = Vec::new();
    for (k, e) in j.entries.iter().enumerate() {
        if e.file.ends_with(".json") {
            let bytes = std::fs::read(dir.join(&e.file)).map_err(|err| format!("{}: {err}", e.file))?;
            if sha(&bytes) != e.sha {
                return Err(format!("{} changed after it was recorded (entry {})", e.file, k + 1));
            }
            s = serde_json::from_slice(&bytes).map_err(|err| format!("{}: {err}", e.file))?;
            matched.push(true);
            continue;
        }
        let text = std::fs::read_to_string(dir.join(&e.file)).map_err(|err| format!("{}: {err}", e.file))?;
        if sha(lines_of(&text, e.from, e.to).as_bytes()) != e.sha {
            return Err(format!("{} lines {}–{} changed after they ran (entry {})", e.file, e.from, e.to, k + 1));
        }
        let body: String = text.lines().enumerate().map(|(i, l)| if i + 1 >= e.from && i + 1 <= e.to { l } else { "" }).collect::<Vec<_>>().join("\n");
        let out = if write_samples {
            apply(&body, &s, dir)
        } else {
            dry_run(&body, &s, dir).0.map(|(o, _)| o).ok_or_else(|| check(&body, &s, dir))
        }
        .map_err(|r| format!("{} line {}: {}", e.file, r.diagnostics.first().map(|d| d.line).unwrap_or(0), r.diagnostics.first().map(|d| d.message.clone()).unwrap_or_default()))?;
        s = out.session;
        matched.push(sha(&session_bytes(&s)) == e.after);
    }
    Ok((s, matched))
}

/// Take back the last recorded edit: its lines are commented out in the
/// script, the entry leaves the journal, and the session is rebuilt. The
/// entry is kept aside for `redo`.
pub fn undo(dir: &Path) -> Result<(Session, Entry), String> {
    let mut j = load_journal(dir);
    let last = j.entries.pop().ok_or("nothing to undo")?;
    j.undone.push(last.clone());
    let path = dir.join(&last.file);
    if last.file.ends_with(".json") {
        // a kernel change: the snapshot stays on disk, out of the journal
        save_journal(dir, &j)?;
        let (s, _) = replay(dir, true)?;
        return Ok((s, last));
    }
    let text = std::fs::read_to_string(&path).map_err(|e| e.to_string())?;
    let out: Vec<String> = text
        .lines()
        .enumerate()
        .map(|(i, l)| if i + 1 >= last.from && i + 1 <= last.to && !l.trim().is_empty() && !l.trim_start().starts_with("--") { format!("{UNDONE}{l}") } else { l.to_string() })
        .collect();
    std::fs::write(&path, out.join("\n") + "\n").map_err(|e| e.to_string())?;
    save_journal(dir, &j)?;
    let (s, _) = replay(dir, true)?;
    Ok((s, last))
}

const UNDONE: &str = "-- undone: ";

/// How many edits `redo` can run again.
pub fn redoable(dir: &Path) -> usize {
    load_journal(dir).undone.len()
}

/// Run again the edit `undo` took back last: its lines are written back as
/// they ran, and they run on the session as it is. Only what was undone
/// since the last new edit can be redone, in the reverse order.
pub fn redo(dir: &Path, session: &Session) -> Result<(Session, Entry), String> {
    let mut j = load_journal(dir);
    let e = j.undone.last().cloned().ok_or("nothing to redo")?;
    if journal_end(&j) != sha(&session_bytes(session)) {
        return Err("the session changed since the undo, so there is nothing to redo".into());
    }
    let path = dir.join(&e.file);
    if e.file.ends_with(".json") {
        // a kernel change: its snapshot is the session again
        let bytes = std::fs::read(&path).map_err(|err| format!("{}: {err}", e.file))?;
        if sha(&bytes) != e.sha {
            return Err(format!("{} changed since it was undone", e.file));
        }
        let s: Session = serde_json::from_slice(&bytes).map_err(|err| format!("{}: {err}", e.file))?;
        j.undone.pop();
        j.entries.push(e.clone());
        save_journal(dir, &j)?;
        return Ok((s, e));
    }
    let text = std::fs::read_to_string(&path).map_err(|err| format!("{}: {err}", e.file))?;
    let back: Vec<&str> = text.lines().enumerate().map(|(i, l)| if i + 1 >= e.from && i + 1 <= e.to { l.strip_prefix(UNDONE).unwrap_or(l) } else { l }).collect();
    let restored = back.join("\n") + "\n";
    if sha(lines_of(&restored, e.from, e.to).as_bytes()) != e.sha {
        return Err(format!("{} lines {}–{} changed since they were undone", e.file, e.from, e.to));
    }
    std::fs::write(&path, &restored).map_err(|err| err.to_string())?;
    j.undone.pop();
    save_journal(dir, &j)?;
    match record_run(dir, session, &e.file, e.from, e.to, &e.by, true) {
        Ok(out) => {
            let entry = load_journal(dir).entries.last().cloned().unwrap_or(e);
            Ok((out.session, entry))
        }
        Err(r) => {
            // it did not run: the script and the journal stay as the undo left them
            let _ = std::fs::write(&path, &text);
            j.undone.push(e.clone());
            let _ = save_journal(dir, &j);
            let d = r.diagnostics.first();
            Err(format!("{} line {}: {}", e.file, d.map(|d| d.line).unwrap_or(0), d.map(|d| d.message.clone()).unwrap_or_default()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::daw::session::{Bus, Strip, Track};

    fn session() -> Session {
        let bus = Bus { id: "drums".into(), name: "Drums".into(), colour: "#fff".into(), strip: Strip::default() };
        let t = |id: &str, frames: u64| Track {
            id: id.into(),
            name: id.into(),
            file: format!("{id}.wav"),
            role: "stem".into(),
            colour: "#fff".into(),
            offset: 0,
            frames,
            channels: 2,
            bus: "drums".into(),
            clips: Vec::new(),
            strip: Strip::default(),
        };
        Session {
            name: "t".into(),
            sample_rate: 48000,
            tempo: 120.0, // a bar is 2 s = 96000 frames
            tracks: vec![t("bass", 96000 * 16), t("drums", 96000 * 16)],
            buses: vec![bus],
            master: Strip::default(),
            tail_seconds: 1.0,
            reference: None,
            sections: Vec::new(),
            key: None,
            loop_bars: None,
        }
    }

    fn run(src: &str, s: &Session) -> Outcome {
        let dir = std::env::temp_dir();
        match dry_run(src, s, &dir) {
            (Some((o, _)), _) => o,
            (None, r) => panic!("{:?}", r.diagnostics),
        }
    }

    fn refused(src: &str, s: &Session) -> Diagnostic {
        let dir = std::env::temp_dir();
        let r = check(src, s, &dir);
        assert!(!r.accepted, "{src} was accepted");
        r.diagnostics.into_iter().find(|d| d.severity == Severity::Error).unwrap()
    }

    #[test]
    fn strip_changes_set_and_nudge() {
        let s = session();
        let o = run("track bass: gain = -3; pan = 0.25; insert eq low_db 2\nbus drums: gain +1.5; mute\nmaster: insert limiter ceiling_db -1", &s);
        let b = &o.session.tracks[0].strip;
        assert_eq!((b.gain_db, b.pan, b.inserts.len()), (-3.0, 0.25, 1));
        let o = run("track bass: gain +1; set insert 0 low_db 4", &o.session);
        assert_eq!(o.session.tracks[0].strip.gain_db, -2.0);
        assert_eq!(serde_json::to_value(&o.session.tracks[0].strip.inserts[0]).unwrap()["low_db"], 4.0);
        assert!(o.session.buses[0].strip.mute && o.session.buses[0].strip.gain_db == 1.5);
        assert!(refused("track bass: insert eq low_dbx 2", &s).remedy.contains("low_db"));
        assert!(refused("track nope: mute", &s).remedy.contains("bass"));
    }

    #[test]
    fn clips_move_trim_copy_split_delete() {
        let s = session();
        // the whole stem is one clip from bar 1; make it bars 1–4, then work on it
        let o = run("clip bass at bar 2: end at bar 5", &s);
        assert_eq!(o.session.tracks[0].clips, vec![Clip { start: 0, source: 0, length: 4 * 96000 }]);
        let o = run("clip bass at bar 1: copy to bar 9 times 2", &o.session);
        let c = &o.session.tracks[0].clips;
        assert_eq!(c.iter().map(|c| c.start / 96000).collect::<Vec<_>>(), vec![0, 8, 12]);
        let o = run("clip bass at bar 9: move to bar 7", &o.session);
        // bars 7–11 now hold the moved clip; the one at 13 stays
        let c = &o.session.tracks[0].clips;
        assert_eq!(c.iter().map(|c| (c.start / 96000, c.length / 96000)).collect::<Vec<_>>(), vec![(0, 4), (6, 4), (12, 4)]);
        let o = run("clip bass at bar 8: split at bar 9; delete", &o.session);
        let c = &o.session.tracks[0].clips;
        assert_eq!(c.iter().map(|c| (c.start / 96000, c.length / 96000, c.source / 96000)).collect::<Vec<_>>(), vec![(0, 4, 0), (8, 2, 2), (12, 4, 0)]);
        // trimming the start moves into the file
        let o = run("clip bass at bar 13: start at bar 14", &o.session);
        assert!(o.session.tracks[0].clips.contains(&Clip { start: 13 * 96000, source: 96000, length: 3 * 96000 }));
        // a clip placed over another replaces it where they overlap
        let o = run("clip bass at bar 1: move to bar 9.5", &o.session);
        let c = &o.session.tracks[0].clips;
        assert!(c.iter().all(|x| x.start >= 8 * 96000), "{c:?}");
        assert!(c.contains(&Clip { start: 8 * 96000, source: 2 * 96000, length: 48000 }), "the old clip keeps its first half bar: {c:?}");
        assert!(refused("clip bass at bar 1: end at bar 40", &s).message.contains("runs out"));
        assert!(refused("clip bass at bar 30: delete", &s).message.contains("no clip"));
    }

    #[test]
    fn readings_and_refusals() {
        let (l, d) = parse("edit test\n-- a comment\nclip bass at 0:02.5: move by -1 beat\nclips bass: add at bar 9 every 2 beats until bar 10\nsample stab = reference bar 3 to bar 3.5 fade 4ms\nslice br = example x 0:01 to 0:02 every 250ms\ntrack hits = sample stab bus drums at bar 2, bar 4");
        assert!(d.is_empty(), "{d:?}");
        assert_eq!(l.len(), 6);
        assert!(matches!(l[1].stmt, Stmt::Clip { at: Pos::Seconds(t), .. } if (t - 2.5).abs() < 1e-9));
        let (_, d) = parse("clip bass bar 3: move to bar 5\ntrack bass: louder");
        assert_eq!(d.len(), 2);
        assert!(d[0].remedy.contains("clip <track> at"));
        assert!(d[1].remedy.contains("gain"));
        let o = run("clips bass: add length 1 beat at bar 9 every 2 beats until bar 10", &session());
        // the whole stem stays where it was (bar 1 on), then beats at 9 and 9.5 replace it there
        let c = &o.session.tracks[0].clips;
        assert!(c.contains(&Clip { start: 8 * 96000, source: 0, length: 24000 }) && c.contains(&Clip { start: 8 * 96000 + 48000, source: 0, length: 24000 }));
    }

    #[test]
    fn samples_are_cut_written_and_placed() {
        let dir = std::env::temp_dir().join(format!("heihachi-edit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // a source file: 1 s of a 441 Hz tone at 44.1 kHz
        let src: Vec<f32> = (0..44100).flat_map(|i| {
            let v = (2.0 * std::f32::consts::PI * 441.0 * i as f32 / 44100.0).sin() * 0.5;
            [v, v]
        }).collect();
        let file = dir.join("tone.wav");
        write_wav(&file, &src, 44100).unwrap();
        let s = session();
        let script = format!("sample t = file \"{}\" 0.25s to 0.75s fade 0\ntrack tones = sample t at bar 2, bar 4", file.display());
        let o = apply(&script, &s, &dir).unwrap();
        // 0.5 s at 48 kHz, resampled from 44.1 kHz
        let (a, rate) = examples::read_stereo(&sample_path(&dir, "t")).unwrap();
        assert_eq!((rate, a.len() / 2), (48000, 24000));
        let peak = a.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        assert!((peak - 0.5).abs() < 0.01, "the tone keeps its level through resampling: {peak}");
        let t = o.session.tracks.iter().find(|t| t.id == "tones").unwrap();
        assert_eq!(t.clips.iter().map(|c| c.start).collect::<Vec<_>>(), vec![96000, 3 * 96000]);
        assert_eq!(t.bus, "samples");
        // the same script gives the same bytes, and the file is not written again
        let first = std::fs::read(sample_path(&dir, "t")).unwrap();
        let written = std::fs::metadata(sample_path(&dir, "t")).unwrap().modified().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(30));
        apply(&script, &s, &dir).unwrap();
        assert_eq!(first, std::fs::read(sample_path(&dir, "t")).unwrap());
        assert_eq!(written, std::fs::metadata(sample_path(&dir, "t")).unwrap().modified().unwrap(), "an unchanged sample is left alone");
        // a different cut of the same name is written
        apply(&script.replace("0.25s to 0.75s", "0.25s to 0.5s"), &s, &dir).unwrap();
        assert_ne!(first, std::fs::read(sample_path(&dir, "t")).unwrap());
        apply(&script, &s, &dir).unwrap();
        assert_eq!(first, std::fs::read(sample_path(&dir, "t")).unwrap());
        // slices
        let o = apply(&format!("slice q = file \"{}\" 0s to 1s every 250ms", file.display()), &s, &dir).unwrap();
        assert_eq!(o.samples.len(), 4);
        assert!(refused(&format!("sample x = file \"{}\" 0.5s to 2s", file.display()), &s).message.contains("runs 0:00"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_instrument_plays_its_notes() {
        let dir = std::env::temp_dir().join(format!("heihachi-edit-inst-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("sangoma")).unwrap();
        // a one-shot at A3 (220 Hz), half a second, at 48 kHz
        let rate = 48000u32;
        let shot: Vec<f32> = (0..rate as usize / 2).flat_map(|i| [(0.5 * (2.0 * std::f64::consts::PI * 220.0 * i as f64 / rate as f64).sin()) as f32; 2]).collect();
        let wav = dir.join("shot.wav");
        write_wav(&wav, &shot, rate).unwrap();
        std::fs::write(dir.join("sangoma").join("dark.sgn"), "floor 0.01\nconstruct dark {\n  stage cut := filter(low, cutoff: 150)\n}\n").unwrap();
        let s = session(); // 120 BPM at 48 kHz
        let src = format!("sample k = instrument file \"{}\" root A3 notes \"A4 . . . A3 - - .\" length 1 bar\nsample d = instrument file \"{}\" root A3 notes \"A4 . . . A3 - - .\" length 1 bar through \"sangoma/dark.sgn\"", wav.display(), wav.display());
        let r = apply(&src, &s, &dir).unwrap();
        assert!(r.done[0].contains("2 notes a loop of 8 steps"), "{:?}", r.done);
        let k = examples::read_stereo(&sample_path(&dir, "k")).unwrap().0;
        assert_eq!(k.len() / 2, 96000, "one bar at 120 = 2 s");
        // A4 from frame 0: an octave up, 440 Hz; A3 at step 4 (0.5 s), back at 220
        let freq = |a: usize, n: usize| {
            let x: Vec<f32> = (a..a + n).map(|i| k[2 * i]).collect();
            let z = x.windows(2).filter(|w| w[0] <= 0.0 && w[1] > 0.0).count();
            z as f64 / (n as f64 / rate as f64)
        };
        assert!((freq(2000, 4800) - 440.0).abs() < 5.0, "{}", freq(2000, 4800));
        assert!((freq(26000, 4800) - 220.0).abs() < 5.0, "{}", freq(26000, 4800));
        // the release at step 1 lets go: quiet by step 2 (+150 ms)
        let quiet = (14000..23000).map(|i| k[2 * i].abs()).fold(0.0f32, f32::max);
        assert!(quiet < 1e-3, "{quiet}");
        // through a 150 Hz low-pass, the 440 Hz part is softer
        let d = examples::read_stereo(&sample_path(&dir, "d")).unwrap().0;
        let rms = |x: &[f32], a: usize, n: usize| ((a..a + n).map(|i| (x[2 * i] as f64).powi(2)).sum::<f64>() / n as f64).sqrt();
        assert!(rms(&d, 2000, 4800) < 0.7 * rms(&k, 2000, 4800));
        // what it needs
        assert!(refused(&format!("sample x = instrument file \"{}\" notes \"A3\"", wav.display()), &s).message.contains("needs root, length"));
        assert!(refused(&format!("sample x = instrument file \"{}\" root A3 notes \"A3 H2\" length 1 bar", wav.display()), &s).message.contains("not a note"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tuned_samples_fit_bars_and_move_pitch() {
        let dir = std::env::temp_dir().join(format!("heihachi-tune-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // 1 s of 441 Hz at 44.1 kHz
        let src: Vec<f32> = (0..44100).flat_map(|i| {
            let v = (2.0 * std::f32::consts::PI * 441.0 * i as f32 / 44100.0).sin() * 0.5;
            [v, v]
        }).collect();
        let file = dir.join("tone.wav");
        write_wav(&file, &src, 44100).unwrap();
        let s = session(); // 120 BPM at 48 kHz: a bar is 96000 frames
        let o = apply(&format!("key = F minor\nsample t = file \"{}\" 0s to 1s fit 1 bar pitch -2 tones", file.display()), &s, &dir).unwrap();
        assert_eq!(o.session.key.as_deref(), Some("F minor"));
        let (a, _) = examples::read_stereo(&sample_path(&dir, "t")).unwrap();
        assert_eq!(a.len() / 2, 96000, "fit 1 bar: exactly a bar at the session's tempo");
        assert!(o.done.iter().any(|d| d.contains("tuned -2 st")), "{:?}", o.done);
        // repitch alone: an octave up halves the length
        apply(&format!("sample u = file \"{}\" 0s to 1s pitch 12", file.display()), &s, &dir).unwrap();
        let (b, _) = examples::read_stereo(&sample_path(&dir, "u")).unwrap();
        assert_eq!(b.len() / 2, 24000);
        assert!(refused(&format!("sample v = file \"{}\" 0s to 1s fit 1 bar repitch", file.display()), &s).message.contains("repitch"));
        assert!(refused("key = H minor", &s).message.contains("not a key"));
        // the bars Play goes round: kept in the session, taken off again
        let l = apply("loop = bars 1-16", &s, &dir).unwrap();
        assert_eq!(l.session.loop_bars, Some((1, 16)));
        assert!(serde_json::to_string(&l.session).unwrap().contains("\"loop\":[1,16]"));
        assert_eq!(apply("loop = bar 5", &l.session, &dir).unwrap().session.loop_bars, Some((5, 5)));
        assert_eq!(apply("loop = none", &l.session, &dir).unwrap().session.loop_bars, None);
        assert!(!serde_json::to_string(&s).unwrap().contains("\"loop\""));
        assert!(refused("loop = bars 8-3", &s).message.contains("end before"));
        assert!(refused("loop = bars 0-4", &s).message.contains("not a bar"));
        assert!(refused("loop = the drop", &s).message.contains("does not name bars"));
        let o = apply("key = none", &o.session, &dir).unwrap();
        assert_eq!(o.session.key, None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_journal_replays_and_undoes() {
        let dir = std::env::temp_dir().join(format!("heihachi-journal-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let s0 = session();
        let (f1, o1) = run_new(&dir, &s0, "bass down", "track bass: gain = -4", "assistant").unwrap();
        assert_eq!(f1, "edits/0001-bass-down.edit");
        let (f2, o2) = run_hand(&dir, &o1.session, &["clip bass at bar 1: end at bar 3".into()]).unwrap();
        let (f3, o3) = run_hand(&dir, &o2.session, &["clip bass at bar 1: copy to bar 5".into()]).unwrap();
        assert_eq!(f2, f3, "hand gestures in a row share one script");
        assert_eq!(f2, "edits/0002-by-hand.edit");
        // replay rebuilds the same session, byte for byte
        let (r, matched) = replay(&dir, true).unwrap();
        assert_eq!(session_bytes(&r), session_bytes(&o3.session));
        assert_eq!(matched, vec![true, true, true]);
        // undo takes back the copy only
        let (u, last) = undo(&dir).unwrap();
        assert_eq!(last.from, 3);
        assert_eq!(session_bytes(&u), session_bytes(&o2.session));
        assert!(std::fs::read_to_string(dir.join(&f2)).unwrap().contains("-- undone: clip bass at bar 1: copy to bar 5"));
        // a later gesture appends after the undone line and still replays
        let (_, o4) = run_hand(&dir, &u, &["track bass: mute".into()]).unwrap();
        let (r, _) = replay(&dir, true).unwrap();
        assert_eq!(session_bytes(&r), session_bytes(&o4.session));
        // a refused line is not left in the script
        assert!(run_hand(&dir, &o4.session, &["clip bass at bar 30: delete".into()]).is_err());
        assert!(!std::fs::read_to_string(dir.join(&f2)).unwrap().contains("bar 30"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn redo_runs_again_what_undo_took_back() {
        let dir = std::env::temp_dir().join(format!("heihachi-redo-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let s0 = session();
        let (f1, o1) = run_new(&dir, &s0, "bass down", "track bass: gain = -4\ntrack bass: pan = -0.2", "assistant").unwrap();
        let (f2, o2) = run_hand(&dir, &o1.session, &["clip bass at bar 1: end at bar 3".into()]).unwrap();
        let (_, o3) = run_hand(&dir, &o2.session, &["clip bass at bar 1: copy to bar 5".into()]).unwrap();
        assert!(redo(&dir, &o3.session).is_err(), "nothing was undone");
        // three undos: the two gestures, then the whole script
        let (u, _) = undo(&dir).unwrap();
        assert_eq!(session_bytes(&u), session_bytes(&o2.session));
        let (u, _) = undo(&dir).unwrap();
        assert_eq!(session_bytes(&u), session_bytes(&o1.session));
        let (u, _) = undo(&dir).unwrap();
        assert_eq!(session_bytes(&u), session_bytes(&s0));
        assert_eq!(redoable(&dir), 3);
        assert!(!std::fs::read_to_string(dir.join(&f1)).unwrap().lines().any(|l| l.starts_with("track")));
        // redo brings them back in the order they ran, each as it was
        let (r, e) = redo(&dir, &u).unwrap();
        assert_eq!((e.file.as_str(), e.by.as_str()), (f1.as_str(), "assistant"));
        assert_eq!(session_bytes(&r), session_bytes(&o1.session));
        assert!(!std::fs::read_to_string(dir.join(&f1)).unwrap().contains("undone"));
        let (r, e) = redo(&dir, &r).unwrap();
        assert_eq!((e.from, e.to), (2, 2));
        assert_eq!(session_bytes(&r), session_bytes(&o2.session));
        let hand = std::fs::read_to_string(dir.join(&f2)).unwrap();
        assert!(hand.contains("\nclip bass at bar 1: end at bar 3\n") && hand.contains("-- undone: clip bass at bar 1: copy to bar 5"));
        let (r, _) = redo(&dir, &r).unwrap();
        assert_eq!(session_bytes(&r), session_bytes(&o3.session));
        assert_eq!(redo(&dir, &r).unwrap_err(), "nothing to redo");
        let (again, matched) = replay(&dir, true).unwrap();
        assert_eq!(session_bytes(&again), session_bytes(&o3.session));
        assert_eq!(matched, vec![true, true, true]);
        // a new edit after an undo: what was undone can no longer be redone
        let (u, _) = undo(&dir).unwrap();
        let (_, o4) = run_hand(&dir, &u, &["track bass: mute".into()]).unwrap();
        assert_eq!(redoable(&dir), 0);
        assert!(redo(&dir, &o4.session).is_err());
        // a kernel change is undone and redone as a snapshot
        let mut arranged = o4.session.clone();
        arranged.tempo = 128.0;
        record_snapshot(&dir, &arranged, "arranged").unwrap();
        let (u, _) = undo(&dir).unwrap();
        assert_eq!(session_bytes(&u), session_bytes(&o4.session));
        let (r, e) = redo(&dir, &u).unwrap();
        assert_eq!(e.by, "kernel");
        assert_eq!(session_bytes(&r), session_bytes(&arranged));
        let (again, _) = replay(&dir, true).unwrap();
        assert_eq!(session_bytes(&again), session_bytes(&arranged));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn kernel_changes_and_outside_changes_are_kept_as_snapshots() {
        let dir = std::env::temp_dir().join(format!("heihachi-snap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let s0 = session();
        // the first kernel change starts the journal
        record_snapshot(&dir, &s0, "stems imported").unwrap();
        let (_, o1) = run_new(&dir, &s0, "louder", "track bass: gain = 2", "assistant").unwrap();
        // the arranger changes the session as a whole
        let mut arranged = o1.session.clone();
        arranged.tracks[1].clips = vec![Clip { start: 0, source: 0, length: 96000 }];
        record_snapshot(&dir, &arranged, "arranged").unwrap();
        // session.json edited on disk, then a gesture
        let mut outside = arranged.clone();
        outside.tempo = 128.0;
        let (_, o2) = run_hand(&dir, &outside, &["track drums: mute".into()]).unwrap();
        let j = load_journal(&dir);
        assert_eq!(j.entries.iter().map(|e| e.by.as_str()).collect::<Vec<_>>(), vec!["assistant", "kernel", "outside", "you"]);
        let (r, matched) = replay(&dir, true).unwrap();
        assert_eq!(session_bytes(&r), session_bytes(&o2.session));
        assert!(matched.iter().all(|m| *m));
        // undo the gesture, then the outside change
        let (u, _) = undo(&dir).unwrap();
        assert_eq!(session_bytes(&u), session_bytes(&outside));
        let (u, last) = undo(&dir).unwrap();
        assert_eq!(last.by, "outside");
        assert_eq!(session_bytes(&u), session_bytes(&arranged));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn inserts_written_as_words_read_back_the_same() {
        let s = session();
        let o = run("track bass: insert compressor ratio 6 threshold_db -12 sidechain [drums]; insert eq low_hz 90 low_db 2.5", &s);
        for ins in &o.session.tracks[0].strip.inserts {
            let w = insert_words(ins);
            let back = run(&format!("master: insert {w}"), &s);
            assert_eq!(serde_json::to_value(&back.session.master.inserts[0]).unwrap(), serde_json::to_value(ins).unwrap(), "{w}");
        }
        assert!(insert_words(&o.session.tracks[0].strip.inserts[0]).contains("sidechain [drums]"));
    }
}
