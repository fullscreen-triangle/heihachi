//! Plans (`.plan`): hear a part of the song under changes, one pass after
//! another.
//!
//! A plan names a stretch of the song (its range) and a sequence of passes.
//! Each pass is one variation of that stretch: effects added to tracks, buses
//! or the master, tracks muted or turned up or down, for the whole pass or
//! only from one moment to another. The studio renders every pass (with a
//! pre-roll so reverbs and delays are already running) and plays them one
//! after another, each looped as many times as the pass asks.
//!
//! ```text
//! -- comments start with two dashes
//! plan hats around 0:15                 a title
//! range 0:15 to 0:20                    the loop: m:ss, seconds, or bars
//! preroll 2s                            rendered before the range (default 2 s)
//!
//! pass as it is
//!   play 2                              loop it twice
//!
//! pass hats with a delay
//!   "the hats": delay beats 0.75 feedback 0.35 mix 0.3
//!   play 4
//!
//! pass the drum loop drops out
//!   keep                                start from the previous pass's changes
//!   old-funk-drum-loop-drums: mute from 0:17
//!   play 4
//!
//! pass the djembe in a room
//!   range 1:30 to 1:35                  a pass can loop somewhere else
//!   djembe-drums: reverb size 0.7 mix 0.35
//!   play 2
//!
//! pass with the second kick under it
//!   edit sample k2 = file "C:/samples/Kick_07.wav" 0s to 0.4s
//!   edit track k2 = sample k2 bus drums at bar 9, bar 9.5625
//!   k2: gain -3                         a track the pass made can be changed
//!   play 2
//! ```
//!
//! `edit <statement>` is one line of an edit script (docs/edits.md), heard
//! in this pass only: samples are cut and placed, clips moved, on a copy of
//! the session. Nothing is written to the session or to `samples/`.
//!
//! Targets: a track id, `bus <id>`, `master`, or a quoted phrase that the tag
//! graph resolves within the pass's range ("the hats" means the hats that
//! sound there). Several targets share a line, separated by commas.
//!
//! Changes: `mute` (or `drop`), `solo`, `gain <dB>` (a change, so `gain -6`
//! is 6 dB down), `pan <-1..1>`, or an effect (`eq`, `compressor`,
//! `saturate`, `delay`, `reverb`, `width`, `limiter`, `clip`) followed by any of its
//! parameters as `name value`. Several changes share a line, separated by
//! semicolons. A change holds for the whole pass, or `from <time>` and/or
//! `to <time>` (song time, or `bar N`).

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use super::session::{Automation, Effect, Insert, Session, Timed};
use super::tags;
use crate::lang::{CheckResult, Diagnostic, Severity};

pub const KEYWORDS: &[&str] = &[
    "plan", "range", "preroll", "pass", "play", "keep", "edit", "loop", "to", "from", "bar", "bars", "bus", "master", "mute", "drop",
    "solo", "gain", "pan",
];
pub const EFFECTS: &[&str] = &["eq", "compressor", "saturate", "delay", "reverb", "width", "limiter", "clip"];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", content = "id", rename_all = "snake_case")]
pub enum Target {
    Master,
    Bus(String),
    Track(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum What {
    Mute,
    Solo,
    Gain { db: f64 },
    Pan { pan: f64 },
    Insert { insert: Insert },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Change {
    pub line: usize,
    /// The line as written, for the reader.
    pub text: String,
    pub targets: Vec<Target>,
    pub what: What,
    /// Seconds of song time; none means the whole pass.
    pub from: Option<f64>,
    pub to: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Pass {
    pub name: String,
    pub line: usize,
    /// Seconds of song time.
    pub start: f64,
    pub end: f64,
    /// Times to play it; 0 means until stopped.
    pub play: u32,
    pub changes: Vec<Change>,
    /// Edit statements heard in this pass only, in order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub edits: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Plan {
    pub name: String,
    pub preroll: f64,
    pub passes: Vec<Pass>,
}

/// Seconds per bar of the session.
fn bar_s(s: &Session) -> f64 {
    s.bar_frames() / s.sample_rate as f64
}

pub fn clock(t: f64) -> String {
    let m = (t / 60.0).floor();
    let s = t - m * 60.0;
    if (s - s.round()).abs() < 1e-6 {
        format!("{}:{:02}", m as u64, s.round() as u64)
    } else {
        format!("{}:{:04.1}", m as u64, s)
    }
}

/// A moment: `m:ss(.s)`, `<n>s`, `<n>`, or `bar N` (its start; with `end`,
/// the end of bar N).
fn time(words: &[&str], s: &Session, end: bool) -> Option<(f64, usize)> {
    let w = *words.first()?;
    if w == "bar" {
        let n: f64 = words.get(1)?.parse().ok()?;
        let b = if end { n } else { n - 1.0 };
        return Some((b.max(0.0) * bar_s(s), 2));
    }
    if let Some((m, sec)) = w.split_once(':') {
        let m: f64 = m.parse().ok()?;
        let sec: f64 = sec.parse().ok()?;
        return Some((m * 60.0 + sec, 1));
    }
    let n = w.trim_end_matches('s');
    n.parse::<f64>().ok().map(|v| (v, 1))
}

/// `<time> to <time>`, `<time> - <time>`, `bars A-B`, `bar A to bar B`.
pub(crate) fn span(words: &[&str], s: &Session) -> Result<(f64, f64), String> {
    if words.first() == Some(&"bars") {
        let (a, b) = words.get(1).and_then(|x| x.split_once(['-', '–'])).ok_or("write bars as `bars 11-14`")?;
        let a: f64 = a.parse().map_err(|_| "bars must be numbers")?;
        let b: f64 = b.parse().map_err(|_| "bars must be numbers")?;
        return Ok(((a - 1.0).max(0.0) * bar_s(s), b * bar_s(s)));
    }
    // allow `0:15-0:20` written as one word
    if words.len() == 1 {
        if let Some((a, b)) = words[0].split_once('-') {
            let (x, _) = time(&[a], s, false).ok_or("unreadable start")?;
            let (y, _) = time(&[b], s, true).ok_or("unreadable end")?;
            return Ok((x, y));
        }
    }
    let (a, used) = time(words, s, false).ok_or("unreadable start: write m:ss, seconds, or `bar N`")?;
    let rest = &words[used..];
    let rest = if matches!(rest.first(), Some(&"to") | Some(&"-") | Some(&"–")) { &rest[1..] } else { rest };
    let (b, _) = time(rest, s, true).ok_or("unreadable end: write `<start> to <end>`")?;
    Ok((a, b))
}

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

/// The parameter names an effect takes, from its defaults.
pub fn params_of(effect: &str) -> Option<Vec<String>> {
    let v = serde_json::to_value(serde_json::from_value::<Effect>(serde_json::json!({ "type": effect })).ok()?).ok()?;
    Some(v.as_object()?.keys().filter(|k| *k != "type").cloned().collect())
}

fn parse_value(v: &str) -> Option<serde_json::Value> {
    match v {
        "true" | "on" | "yes" => return Some(serde_json::json!(true)),
        "false" | "off" | "no" => return Some(serde_json::json!(false)),
        _ => {}
    }
    let num = v.trim_end_matches(|c: char| c.is_ascii_alphabetic() || c == '%');
    num.parse::<f64>().ok().map(|x| serde_json::json!(x))
}

struct Ctx<'a> {
    session: &'a Session,
    graph: Option<&'a tags::Graph>,
    diags: Vec<Diagnostic>,
    /// Tracks the pass being read makes with its `edit` lines.
    made: Vec<String>,
}

impl Ctx<'_> {
    fn err(&mut self, line: usize, rule: &str, message: impl Into<String>, remedy: impl Into<String>) {
        self.diags.push(Diagnostic::error(rule, message, remedy, line));
    }
    fn warn(&mut self, line: usize, rule: &str, message: impl Into<String>, remedy: impl Into<String>) {
        self.diags.push(Diagnostic::warning(rule, message, remedy, line));
    }

    /// Resolve one target word within a pass's range.
    fn target(&mut self, raw: &str, line: usize, start: f64, end: f64) -> Vec<Target> {
        let s = self.session;
        let raw = raw.trim();
        if raw == "master" {
            return vec![Target::Master];
        }
        if let Some(id) = raw.strip_prefix("bus ") {
            let id = id.trim();
            if s.buses.iter().any(|b| b.id == id) {
                return vec![Target::Bus(id.into())];
            }
            let ids: Vec<&str> = s.buses.iter().map(|b| b.id.as_str()).collect();
            self.err(line, "plan:unknown-bus", format!("there is no bus {id:?}"), format!("buses: {}", ids.join(", ")));
            return Vec::new();
        }
        if let Some(phrase) = raw.strip_prefix('"').and_then(|r| r.strip_suffix('"')) {
            let Some(g) = self.graph else {
                self.err(line, "plan:no-tags", format!("{raw} needs the tag graph, which this project does not have yet"), "arrange the project (Arrange as the record), or name track ids");
                return Vec::new();
            };
            let pointer = tags::Pointer { start: Some(start), end: Some(end), ..Default::default() };
            let det = tags::resolve(g, s, phrase, &pointer, &[]);
            let label = |id: &String| g.entities.iter().find(|e| &e.id == id).map_or(id.clone(), |e| e.label.clone());
            match det.state.as_str() {
                "convergent" => {
                    let mut out = Vec::new();
                    for id in &det.class {
                        let Some(e) = g.entities.iter().find(|e| &e.id == id) else { continue };
                        let t = match (e.kind.as_str(), &e.track, &e.bus) {
                            ("bus", _, Some(b)) => Target::Bus(b.clone()),
                            (_, Some(t), _) => Target::Track(t.clone()),
                            _ => continue,
                        };
                        if !out.contains(&t) {
                            out.push(t);
                        }
                    }
                    if out.is_empty() {
                        self.err(line, "plan:phrase-not-a-part", format!("{raw} resolves to sections, not to something that sounds"), "name tracks or buses: \"the hats\", \"the bass\", or track ids");
                    }
                    out
                }
                "contested" => {
                    let classes: Vec<String> = det.classes.iter().map(|c| c.iter().take(4).map(label).collect::<Vec<_>>().join(", ")).collect();
                    self.err(
                        line,
                        "plan:phrase-contested",
                        format!("{raw} means different things in {}–{}: {}", clock(start), clock(end), classes.join(" | ")),
                        "name the tracks by id, or use more of their name",
                    );
                    Vec::new()
                }
                _ => {
                    self.err(line, "plan:phrase-unknown", format!("nothing called {raw} sounds in {}–{}", clock(start), clock(end)), "check the range, or name track ids");
                    Vec::new()
                }
            }
        } else if s.tracks.iter().any(|t| t.id == raw) || self.made.iter().any(|t| t == raw) {
            vec![Target::Track(raw.into())]
        } else {
            let near: Vec<&str> = s
                .tracks
                .iter()
                .map(|t| t.id.as_str())
                .filter(|id| raw.split('-').filter(|w| w.len() > 2).any(|w| id.contains(w)))
                .take(6)
                .collect();
            self.err(
                line,
                "plan:unknown-track",
                format!("there is no track {raw:?}"),
                if near.is_empty() { "use a track id from the session, `bus <id>`, `master`, or a quoted phrase like \"the hats\"".to_string() } else { format!("did you mean: {}", near.join(", ")) },
            );
            Vec::new()
        }
    }

    /// One change: `mute`, `gain -3`, `reverb mix 0.3 from 0:17`, ...
    fn change(&mut self, text: &str, line: usize) -> Option<(What, Option<f64>, Option<f64>)> {
        let words: Vec<&str> = text.split_whitespace().collect();
        // pull out `from <time>` and `to <time>`
        let mut body: Vec<&str> = Vec::new();
        let (mut from, mut to) = (None, None);
        let mut i = 0;
        while i < words.len() {
            if words[i] == "from" || words[i] == "to" {
                match time(&words[i + 1..], self.session, words[i] == "to") {
                    Some((t, used)) => {
                        if words[i] == "from" {
                            from = Some(t);
                        } else {
                            to = Some(t);
                        }
                        i += 1 + used;
                        continue;
                    }
                    None => {
                        self.err(line, "plan:time", format!("cannot read the time after {:?}", words[i]), "write m:ss, seconds (12.5s), or `bar N`");
                        return None;
                    }
                }
            }
            body.push(words[i]);
            i += 1;
        }
        let Some(&head) = body.first() else {
            self.err(line, "plan:empty-change", "a target with no change", "write a change after the colon: mute, gain -3, reverb mix 0.3, ...");
            return None;
        };
        let what = match head {
            "mute" | "drop" | "dropout" => What::Mute,
            "solo" => What::Solo,
            "gain" | "pan" => {
                let v = body.get(1).and_then(|v| v.trim_end_matches("dB").trim_end_matches("db").parse::<f64>().ok());
                let Some(v) = v else {
                    self.err(line, "plan:number", format!("{head} needs a number"), if head == "gain" { "gain -6 (dB, a change)" } else { "pan -0.5 (−1 left .. 1 right)" });
                    return None;
                };
                if head == "gain" {
                    What::Gain { db: v }
                } else {
                    What::Pan { pan: v.clamp(-1.0, 1.0) }
                }
            }
            e if EFFECTS.contains(&e) => {
                let allowed = params_of(e).unwrap_or_default();
                let mut obj = serde_json::Map::new();
                obj.insert("type".into(), serde_json::json!(e));
                let mut k = 1;
                while k < body.len() {
                    let name = body[k];
                    let Some(val) = body.get(k + 1) else {
                        self.err(line, "plan:param-value", format!("{e} {name} has no value"), format!("write `{name} <value>`"));
                        return None;
                    };
                    if !allowed.iter().any(|a| a == name) {
                        self.err(line, "plan:unknown-param", format!("{e} has no parameter {name:?}"), format!("{e} takes: {}", allowed.join(", ")));
                        return None;
                    }
                    let Some(v) = parse_value(val) else {
                        self.err(line, "plan:param-value", format!("{e} {name}: cannot read {val:?}"), "a number, or true/false");
                        return None;
                    };
                    obj.insert(name.into(), v);
                    k += 2;
                }
                match serde_json::from_value::<Effect>(serde_json::Value::Object(obj)) {
                    Ok(effect) => What::Insert { insert: Insert { effect, bypass: false } },
                    Err(err) => {
                        self.err(line, "plan:effect", format!("{e}: {err}"), format!("{e} takes: {}", allowed.join(", ")));
                        return None;
                    }
                }
            }
            other => {
                self.err(
                    line,
                    "plan:unknown-change",
                    format!("{other:?} is not a change"),
                    format!("mute, drop, solo, gain <dB>, pan <x>, or an effect: {}", EFFECTS.join(", ")),
                );
                return None;
            }
        };
        if !matches!(what, What::Insert { .. }) && body.len() > if matches!(what, What::Gain { .. } | What::Pan { .. }) { 2 } else { 1 } {
            self.warn(line, "plan:extra-words", format!("ignored: {}", body[if matches!(what, What::Gain { .. } | What::Pan { .. }) { 2 } else { 1 }..].join(" ")), "separate changes with `;`");
        }
        Some((what, from, to))
    }
}

/// Read a plan. Errors stop it from playing; warnings do not.
pub fn parse(source: &str, session: &Session, graph: Option<&tags::Graph>) -> (Option<Plan>, CheckResult) {
    let mut cx = Ctx { session, graph, diags: Vec::new(), made: Vec::new() };
    let mut name = String::new();
    let mut preroll = 2.0;
    let mut range: Option<(f64, f64)> = None;
    struct Raw {
        name: String,
        line: usize,
        range: Option<(f64, f64)>,
        play: u32,
        keep: bool,
        lines: Vec<(usize, String)>,
        edits: Vec<String>,
    }
    let mut raws: Vec<Raw> = Vec::new();
    for (i, full) in source.lines().enumerate() {
        let line = i + 1;
        let text = uncomment(full).trim();
        if text.is_empty() {
            continue;
        }
        let words: Vec<&str> = text.split_whitespace().collect();
        let rest = text[words[0].len()..].trim();
        match words[0] {
            "plan" => name = rest.to_string(),
            "preroll" => match time(&words[1..], session, false) {
                Some((t, _)) => preroll = t.clamp(0.0, 30.0),
                None => cx.err(line, "plan:time", "cannot read the pre-roll", "preroll 2s"),
            },
            "range" => match span(&words[1..], session) {
                Ok(r) => {
                    if r.1 <= r.0 {
                        cx.err(line, "plan:range", format!("the range ends ({}) before it starts ({})", clock(r.1), clock(r.0)), "write `range <start> to <end>`");
                    } else if let Some(p) = raws.last_mut() {
                        p.range = Some(r);
                    } else {
                        range = Some(r);
                    }
                }
                Err(e) => cx.err(line, "plan:range", e, "range 0:15 to 0:20, range bars 11-14, or range bar 11 to bar 14"),
            },
            "pass" => raws.push(Raw { name: if rest.is_empty() { format!("pass {}", raws.len() + 1) } else { rest.to_string() }, line, range: None, play: 1, keep: false, lines: Vec::new(), edits: Vec::new() }),
            "edit" => {
                let Some(p) = raws.last_mut() else {
                    cx.err(line, "plan:outside-pass", "an `edit` line belongs inside a pass", "start a pass with `pass <name>`");
                    continue;
                };
                if rest.is_empty() {
                    cx.err(line, "plan:edit", "`edit` needs a statement", "edit track k2 = sample k2 at bar 9 (any line of an edit script)");
                    continue;
                }
                // the statement's grammar is checked here; the session it meets, when the pass is rendered
                let (_, diags) = super::edit::parse(rest);
                match diags.into_iter().find(|d| d.severity == Severity::Error) {
                    Some(d) => cx.err(line, "plan:edit", d.message, d.remedy),
                    None => p.edits.push(rest.to_string()),
                }
            }
            "play" | "loop" => {
                let Some(p) = raws.last_mut() else {
                    cx.err(line, "plan:outside-pass", "`play` belongs inside a pass", "start a pass with `pass <name>`");
                    continue;
                };
                p.play = match words.get(1).copied() {
                    None | Some("loop") | Some("forever") => 0,
                    Some(n) => match n.trim_end_matches('x').parse::<u32>() {
                        Ok(n) if (1..=64).contains(&n) => n,
                        _ => {
                            cx.err(line, "plan:play", format!("play {n}: a count from 1 to 64, or `loop`"), "play 4");
                            1
                        }
                    },
                };
            }
            "keep" => match (raws.len(), raws.last_mut()) {
                (n, Some(p)) if n > 1 => p.keep = true,
                (_, Some(p)) => {
                    p.keep = false;
                    cx.warn(line, "plan:keep-first", "the first pass has nothing to keep", "remove `keep`");
                }
                (_, None) => cx.err(line, "plan:outside-pass", "`keep` belongs inside a pass", "start a pass with `pass <name>`"),
            },
            _ if text.contains(':') && !text.trim_start().starts_with(|c: char| c.is_ascii_digit()) => match raws.last_mut() {
                Some(p) => p.lines.push((line, text.to_string())),
                None => cx.err(line, "plan:outside-pass", "a change before the first pass", "start a pass with `pass <name>`"),
            },
            other => cx.err(line, "plan:unknown", format!("cannot read {other:?}"), "lines are: plan, range, preroll, pass, play, keep, or `<target>: <change>`"),
        }
    }
    if raws.is_empty() && cx.diags.iter().all(|d| d.severity != Severity::Error) {
        // a plan with only a range plays it once, as it is
        if range.is_some() {
            raws.push(Raw { name: "as it is".into(), line: 1, range: None, play: 1, keep: false, lines: Vec::new(), edits: Vec::new() });
        } else {
            cx.err(1, "plan:empty", "a plan needs a range and at least one pass", "range 0:15 to 0:20, then pass <name> with its changes");
        }
    }
    let song = session.reference.as_ref().map_or(0.0, |r| (r.offset + r.frames) as f64 / session.sample_rate as f64).max(session.length() as f64 / session.sample_rate as f64);
    let mut passes: Vec<Pass> = Vec::new();
    for raw in raws {
        let Some((start, end)) = raw.range.or(range) else {
            cx.err(raw.line, "plan:no-range", format!("pass {:?} has no range", raw.name), "add `range <start> to <end>` to the plan or to the pass");
            continue;
        };
        if end > song + 0.01 {
            cx.warn(raw.line, "plan:past-the-end", format!("the range runs to {}, past the song's end ({})", clock(end), clock(song)), "shorten the range");
        }
        let mut changes: Vec<Change> = if raw.keep { passes.last().map(|p| p.changes.clone()).unwrap_or_default() } else { Vec::new() };
        let mut edits: Vec<String> = if raw.keep { passes.last().map(|p| p.edits.clone()).unwrap_or_default() } else { Vec::new() };
        edits.extend(raw.edits.iter().cloned());
        cx.made = super::edit::tracks_made(&edits.join("\n"));
        for (line, text) in &raw.lines {
            let Some((lhs, rhs)) = text.split_once(':').filter(|(l, _)| !l.contains('"') || l.matches('"').count() % 2 == 0) else {
                continue;
            };
            let mut targets = Vec::new();
            for t in split_outside(lhs, ',') {
                targets.extend(cx.target(&t, *line, start, end));
            }
            for part in split_outside(rhs, ';') {
                let Some((what, from, to)) = cx.change(&part, *line) else { continue };
                if let (Some(f), Some(t)) = (from, to) {
                    if t <= f {
                        cx.err(*line, "plan:window", format!("the change ends ({}) before it starts ({})", clock(t), clock(f)), "write `from <start> to <end>`");
                        continue;
                    }
                }
                if from.is_some_and(|f| f >= end) || to.is_some_and(|t| t <= start) {
                    cx.warn(*line, "plan:window-outside", format!("this change falls outside the pass ({}–{}) and will not be heard", clock(start), clock(end)), "move it inside the range");
                }
                if matches!(what, What::Solo) && (from.is_some() || to.is_some()) {
                    cx.warn(*line, "plan:solo-window", "solo holds for the whole pass; its from/to are ignored", "use mute on the others for part of a pass");
                }
                // a track that does not sound in the range will not be heard
                for t in &targets {
                    if let Target::Track(id) = t {
                        if let Some(tr) = session.tracks.iter().find(|x| &x.id == id) {
                            let (a, b) = ((start * session.sample_rate as f64) as u64, (end * session.sample_rate as f64) as u64);
                            if !tr.placed().iter().any(|c| c.start < b && a < c.end()) {
                                cx.warn(*line, "plan:silent-target", format!("{} does not sound between {} and {}; this change will not be heard", tr.name, clock(start), clock(end)), "check where it plays in the arrangement, or move the range");
                            }
                        }
                    }
                }
                if !targets.is_empty() {
                    changes.push(Change { line: *line, text: part.clone(), targets: targets.clone(), what, from, to });
                }
            }
        }
        passes.push(Pass { name: raw.name, line: raw.line, start, end, play: raw.play, changes, edits });
    }
    let accepted = cx.diags.iter().all(|d| d.severity != Severity::Error);
    let result = CheckResult { accepted, diagnostics: cx.diags, declarations: Vec::new() };
    let plan = accepted.then(|| Plan { name: if name.is_empty() { "plan".into() } else { name }, preroll, passes });
    (plan, result)
}

/// The session a pass plays, with its `edit` lines run first: on a copy of
/// the session, the samples they cut written under `scratch` (never into the
/// project's `samples/`) and the tracks that play them pointed there.
pub fn realise(session: &Session, pass: &Pass, dir: &std::path::Path, scratch: &std::path::Path) -> Result<Session, String> {
    if pass.edits.is_empty() {
        return Ok(apply(session, pass));
    }
    let (s, _) = realise_edits(session, &pass.edits, dir, scratch).map_err(|e| format!("pass {:?}: {e}", pass.name))?;
    Ok(apply(&s, pass))
}

/// Edit-script lines run on a copy of the session, for something that is
/// heard or measured and then thrown away (a plan's pass, a shape). The
/// samples they cut are written under `scratch`, never into the project's
/// `samples/`, and the tracks that play them are pointed there. Returns the
/// session and what each line did, in words.
pub fn realise_edits(session: &Session, lines: &[String], dir: &std::path::Path, scratch: &std::path::Path) -> Result<(Session, Vec<String>), String> {
    use super::edit;
    let (out, res) = edit::dry_run(&lines.join("\n"), session, dir);
    let Some((outcome, samples)) = out else {
        let d = res.diagnostics.iter().find(|d| d.severity == Severity::Error);
        return Err(match d {
            Some(d) => format!("`{}`: {} ({})", lines.get(d.line.saturating_sub(1)).map_or("", |l| l.as_str()), d.message, d.remedy),
            None => "its edit lines were refused".to_string(),
        });
    };
    let mut s = outcome.session;
    if !samples.is_empty() {
        std::fs::create_dir_all(scratch).map_err(|e| e.to_string())?;
    }
    for (name, audio) in &samples {
        let to = scratch.join(format!("{name}.wav"));
        edit::write_wav(&to, audio, session.sample_rate)?;
        let real = edit::sample_path(dir, name);
        for t in s.tracks.iter_mut().filter(|t| std::path::Path::new(&t.file) == real) {
            t.file = to.display().to_string();
        }
    }
    Ok((s, outcome.done))
}

/// The session a pass plays: the plan's changes applied on top.
pub fn apply(session: &Session, pass: &Pass) -> Session {
    let mut s = session.clone();
    let rate = s.sample_rate as f64;
    let mut solo = HashSet::new();
    for c in &pass.changes {
        let window = (c.from.is_some() || c.to.is_some()).then(|| {
            let a = (c.from.unwrap_or(0.0).max(0.0) * rate) as u64;
            let b = c.to.map_or(u64::MAX / 4, |t| (t * rate) as u64);
            (a, b)
        });
        for t in &c.targets {
            let strip = match t {
                Target::Master => &mut s.master,
                Target::Bus(id) => match s.buses.iter_mut().find(|b| &b.id == id) {
                    Some(b) => &mut b.strip,
                    None => continue,
                },
                Target::Track(id) => match s.tracks.iter_mut().find(|x| &x.id == id) {
                    Some(x) => &mut x.strip,
                    None => continue,
                },
            };
            match (&c.what, window) {
                (What::Solo, _) => {
                    solo.insert(format!("{t:?}"));
                    strip.solo = true;
                }
                (What::Mute, None) => strip.mute = true,
                (What::Mute, Some((a, b))) => strip.automation.push(Automation { from: a, to: b, change: Timed::Mute }),
                (What::Gain { db }, None) => strip.gain_db += db,
                (What::Gain { db }, Some((a, b))) => strip.automation.push(Automation { from: a, to: b, change: Timed::Gain { db: *db } }),
                (What::Pan { pan }, _) => strip.pan = *pan,
                (What::Insert { insert }, w) => {
                    strip.inserts.push(insert.clone());
                    if let Some((a, b)) = w {
                        let index = strip.inserts.len() - 1;
                        strip.automation.push(Automation { from: a, to: b, change: Timed::Insert { index } });
                    }
                }
            }
        }
    }
    s
}

/// One line per pass, for people.
pub fn describe(plan: &Plan, session: &Session) -> Vec<String> {
    let name_of = |t: &Target| match t {
        Target::Master => "master".to_string(),
        Target::Bus(b) => format!("bus {b}"),
        Target::Track(id) => session.tracks.iter().find(|x| &x.id == id).map_or(id.clone(), |x| x.name.clone()),
    };
    plan.passes
        .iter()
        .map(|p| {
            let ch: Vec<String> = p
                .changes
                .iter()
                .map(|c| {
                    let who: Vec<String> = c.targets.iter().map(name_of).collect();
                    let when = match (c.from, c.to) {
                        (None, None) => String::new(),
                        (Some(f), None) => format!(" from {}", clock(f)),
                        (None, Some(t)) => format!(" until {}", clock(t)),
                        (Some(f), Some(t)) => format!(" {}–{}", clock(f), clock(t)),
                    };
                    format!("{}: {}{when}", who.join(", "), c.text.split(" from ").next().unwrap_or(&c.text).split(" to ").next().unwrap_or(&c.text))
                })
                .collect();
            format!(
                "{} — {}–{}, {} — {}",
                p.name,
                clock(p.start),
                clock(p.end),
                if p.play == 0 { "looped until stopped".into() } else { format!("{}×", p.play) },
                match (ch.is_empty(), p.edits.len()) {
                    (true, 0) => "as it is".into(),
                    (true, n) => format!("{n} edit line{}", if n == 1 { "" } else { "s" }),
                    (false, 0) => ch.join("; "),
                    (false, n) => format!("{n} edit line{}; {}", if n == 1 { "" } else { "s" }, ch.join("; ")),
                }
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session() -> Session {
        serde_json::from_value(serde_json::json!({
            "name": "t", "sample_rate": 48000, "tempo": 120.0,
            "tracks": [
                {"id": "djembe-drums", "name": "Djembe", "file": "d.wav", "role": "drums", "colour": "#fff", "offset": 0, "frames": 4800000, "channels": 2, "bus": "drums"},
                {"id": "sticky-hi-hat", "name": "sticky Hi Hat", "file": "h.wav", "role": "drums", "colour": "#fff", "offset": 0, "frames": 480000, "channels": 2, "bus": "drums"}
            ],
            "buses": [{"id": "drums", "name": "drums", "colour": "#fff"}],
            "master": {}
        }))
        .unwrap()
    }

    #[test]
    fn a_plan_reads_as_passes_with_windows() {
        let s = session();
        let src = "plan test\nrange 0:15 to 0:20\n\npass one\n  play 2\n  djembe-drums: reverb size 0.7 mix 0.35\n\npass two\n  keep\n  djembe-drums: mute from 0:17\n  bus drums: gain -3; eq hp_hz 200\n  play loop\n";
        let (plan, r) = parse(src, &s, None);
        assert!(r.accepted, "{:?}", r.diagnostics);
        let plan = plan.unwrap();
        assert_eq!(plan.passes.len(), 2);
        assert_eq!(plan.passes[0].play, 2);
        assert_eq!(plan.passes[1].play, 0);
        // the second pass keeps the reverb and adds a mute from 0:17 and two bus changes
        assert_eq!(plan.passes[1].changes.len(), 4);
        let s2 = apply(&s, &plan.passes[1]);
        let d = &s2.tracks[0].strip;
        assert_eq!(d.inserts.len(), 1);
        assert_eq!(d.automation, vec![Automation { from: 17 * 48000, to: u64::MAX / 4, change: Timed::Mute }]);
        assert!((s2.buses[0].strip.gain_db + 3.0).abs() < 1e-9);
        assert_eq!(s2.buses[0].strip.inserts.len(), 1);
    }

    #[test]
    fn mistakes_are_named_with_a_way_forward() {
        let s = session();
        let src = "range 0:15 to 0:20\npass a\n  djembe: reverb sizee 0.7\n  sticky-hi-hat: wobble\n  sticky-hi-hat: gain\n";
        let (plan, r) = parse(src, &s, None);
        assert!(plan.is_none() && !r.accepted);
        let rules: Vec<&str> = r.diagnostics.iter().map(|d| d.rule.as_str()).collect();
        assert!(rules.contains(&"plan:unknown-track") && rules.contains(&"plan:unknown-change") && rules.contains(&"plan:number"), "{rules:?}");
        let near = r.diagnostics.iter().find(|d| d.rule == "plan:unknown-track").unwrap();
        assert!(near.remedy.contains("djembe-drums"), "{}", near.remedy);
    }

    #[test]
    fn a_silent_target_is_a_warning() {
        let s = session();
        // the hat stem is 10 s long, so it is silent at 0:15
        let (plan, r) = parse("range 0:15 to 0:20\npass a\n  sticky-hi-hat: mute\n", &s, None);
        assert!(plan.is_some());
        assert!(r.diagnostics.iter().any(|d| d.rule == "plan:silent-target"));
    }

    #[test]
    fn a_pass_takes_edit_lines_and_plays_them_from_a_scratch_folder() {
        let dir = std::env::temp_dir().join(format!("heihachi-plan-edit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // one second of a 220 Hz tone to cut from
        let tone: Vec<f32> = (0..48000).flat_map(|i| { let v = (i as f32 * 220.0 * std::f32::consts::TAU / 48000.0).sin() * 0.5; [v, v] }).collect();
        let src = dir.join("tone.wav");
        super::super::edit::write_wav(&src, &tone, 48000).unwrap();
        let s = session();
        let text = format!(
            "range bars 1-2\npass as it is\npass with a stab\n  edit sample stab = file \"{}\" 0s to 0.25s\n  edit track stab = sample stab at bar 1, bar 1.5\n  stab: gain -6\n  play 2\npass and louder\n  keep\n  stab: gain 3\n",
            src.display().to_string().replace('\\', "/")
        );
        let (plan, r) = parse(&text, &s, None);
        assert!(r.accepted, "{:?}", r.diagnostics);
        let plan = plan.unwrap();
        assert!(plan.passes[0].edits.is_empty());
        assert_eq!(plan.passes[1].edits.len(), 2);
        // `keep` carries the edit lines and the changes
        assert_eq!(plan.passes[2].edits.len(), 2);
        assert_eq!(plan.passes[2].changes.len(), 2);
        let scratch = dir.join("scratch");
        let v = realise(&s, &plan.passes[1], &dir, &scratch).unwrap();
        let t = v.tracks.iter().find(|t| t.id == "stab").expect("the pass made the track");
        assert_eq!(t.clips.len(), 2);
        assert!((t.strip.gain_db + 6.0).abs() < 1e-9);
        // the sample is under the scratch folder, and the project has no samples/
        assert!(std::path::Path::new(&t.file).starts_with(&scratch) && std::path::Path::new(&t.file).is_file(), "{}", t.file);
        assert!(!dir.join("samples").exists());
        // the session itself is as it was
        assert_eq!(s.tracks.len(), 2);
        // a statement the session refuses is named with its line
        let (bad, _) = parse("range bars 1-2\npass a\n  edit track x = sample nothing at bar 1\n", &s, None);
        let e = realise(&s, &bad.unwrap().passes[0], &dir, &scratch).unwrap_err();
        assert!(e.contains("nothing"), "{e}");
        // a statement that is not edit grammar is an error of the plan
        let (none, r) = parse("range bars 1-2\npass a\n  edit wobble the bass\n", &s, None);
        assert!(none.is_none() && r.diagnostics.iter().any(|d| d.rule == "plan:edit"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bars_and_times_read_the_same() {
        let s = session();
        // 120 BPM: a bar is 2 s, so bars 8-10 are 14 s .. 20 s
        let (a, _) = parse("range bars 8-10\npass a\n", &s, None);
        let (b, _) = parse("range 0:14 to 0:20\npass a\n", &s, None);
        let (pa, pb) = (&a.unwrap().passes[0], &b.unwrap().passes[0]);
        assert_eq!((pa.start, pa.end), (pb.start, pb.end));
    }
}
