//! The profile (`track.profile`): the track as slots to fill.
//!
//! A track is not cut into parts that are ticked off. It has a profile: a
//! list of slots, each something the track needs, said in words, with the
//! bars it is about when there are any. Work on the track is filling slots.
//!
//! A slot is filled by a plan: a use of samples written as lines of an edit
//! script (docs/edits.md), kept under the slot and not yet run. A sample
//! heard in Samples, off the track, becomes a plan for a place further down;
//! so does anything the assistant proposes. A plan can be heard where the
//! slot is, next to the track as it is and next to the slot's other plans
//! (the plan player renders one pass each), and it can be run, which writes
//! and runs one edit script like any other change.
//!
//! ```text
//! -- comments start with two dashes
//! profile dry drums
//!
//! slot kick
//!   where bars 41-48                    the bars it is about (optional)
//!   wants drums kick                    family and part, in the library's words (optional)
//!   note the punch at 100-160 Hz, gone in 20 ms
//!
//!   plan sub layer                      a use of samples, not yet in the session
//!     note longer tail than the first one
//!     sample k2 = file "C:/samples/Kick_07.wav" 0s to 0.4s
//!     track k2 = sample k2 bus drums at bar 41, bar 41.5625
//!
//! slot the answer to the snare
//!   note something low a sixteenth after it; not decided what
//! ```
//!
//! **Nothing in the file says a slot is filled.** That is read off the
//! project every time: a plan *ran* when the edit journal holds a script
//! with exactly its lines, and a slot is *filled* when a plan of it ran and
//! the tracks that plan names sound in the slot's bars. Undo the script and
//! the slot is planned again. A plan that ran but sounds nowhere in the
//! slot's bars leaves the slot *outside*, and the slot says so.
//!
//! A plan's own state is as far as it has been witnessed: *words* (no lines
//! yet), *written* (its lines read as an edit script), *refused* (they do
//! not, or a file they name is missing, or a track they make exists),
//! *heard* (the last audition of the slot rendered exactly these lines, and
//! its meters are kept with the plan), *ran*.
//!
//! Slots are checked when the file is read: two slots that ask the same
//! thing of the same bars are one slot under two names, and `wants` takes
//! the library's families and parts, so a slot and a sample are described in
//! the same words.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde::Serialize;

use super::edit;
use super::session::Session;
use crate::lang::{CheckResult, Diagnostic, Severity};

/// The profile's file, in the project's folder.
pub const FILE: &str = "track.profile";

pub const KEYWORDS: &[&str] = &["profile", "slot", "where", "wants", "note", "plan"];

pub fn path(dir: &Path) -> PathBuf {
    dir.join(FILE)
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct PlanDecl {
    pub name: String,
    /// 1-based line of `plan <name>`.
    pub line: usize,
    pub notes: Vec<String>,
    /// Edit statements, in order.
    pub lines: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct SlotDecl {
    pub name: String,
    pub line: usize,
    /// The last line that belongs to the slot (its own, or its last plan's).
    pub last: usize,
    /// Seconds of song time, and the words they were written in.
    pub span: Option<(f64, f64)>,
    pub span_text: Option<String>,
    pub wants: Vec<String>,
    pub notes: Vec<String>,
    pub plans: Vec<PlanDecl>,
}

#[derive(Debug, Clone, Default)]
pub struct Profile {
    pub name: String,
    pub slots: Vec<SlotDecl>,
}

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

/// A slot's or a plan's name: words, at most 60 characters, no quotes.
pub fn name_ok(name: &str) -> bool {
    let n = name.trim();
    !n.is_empty() && n.chars().count() <= 60 && !n.contains(['"', '\n', '\r', ':'])
}

/// The words `wants` takes: the library's families, parts and kinds.
pub fn vocabulary() -> Vec<&'static str> {
    let mut v: Vec<&'static str> = Vec::new();
    for w in super::library::families().into_iter().chain(super::library::parts()).chain(["loop", "one-shot"]) {
        if !v.contains(&w) {
            v.push(w);
        }
    }
    v
}

/// Read a profile. Every problem is a diagnostic; the slots that could be
/// read are returned either way.
pub fn parse(source: &str, session: &Session) -> (Profile, Vec<Diagnostic>) {
    let mut p = Profile::default();
    let mut diags: Vec<Diagnostic> = Vec::new();
    let vocab = vocabulary();
    let mut in_plan = false;
    for (i, full) in source.lines().enumerate() {
        let line = i + 1;
        let text = uncomment(full).trim();
        if text.is_empty() {
            continue;
        }
        let head = text.split_whitespace().next().unwrap_or("");
        let rest = text[head.len()..].trim();
        if head != "profile" && head != "slot" && p.slots.is_empty() {
            diags.push(Diagnostic::error("profile:outside-slot", format!("{head:?} comes before the first slot"), "start a slot with `slot <name>`", line));
            continue;
        }
        match head {
            "profile" => {
                p.name = rest.to_string();
                continue;
            }
            "slot" => {
                in_plan = false;
                if !name_ok(rest) {
                    diags.push(Diagnostic::error("profile:name", format!("{rest:?} cannot name a slot"), "a few words, at most 60 characters, without quotes or colons", line));
                    // keep reading its lines under a placeholder, so they are not blamed too
                    p.slots.push(SlotDecl { name: String::new(), line, last: line, ..Default::default() });
                    continue;
                }
                if p.slots.iter().any(|s| s.name == rest) {
                    diags.push(Diagnostic::error("profile:two-slots", format!("there are two slots named {rest:?}"), "name each slot once; a second use of it is a second plan", line));
                }
                p.slots.push(SlotDecl { name: rest.to_string(), line, last: line, ..Default::default() });
                continue;
            }
            _ => {}
        }
        let slot = p.slots.last_mut().expect("a slot is open");
        slot.last = line;
        match head {
            "plan" => {
                if !name_ok(rest) {
                    diags.push(Diagnostic::error("profile:name", format!("{rest:?} cannot name a plan"), "a few words, at most 60 characters, without quotes or colons", line));
                    in_plan = false;
                    continue;
                }
                if slot.plans.iter().any(|x| x.name == rest) {
                    diags.push(Diagnostic::error("profile:two-plans", format!("slot {:?} has two plans named {rest:?}", slot.name), "name each plan of a slot once", line));
                }
                slot.plans.push(PlanDecl { name: rest.to_string(), line, ..Default::default() });
                in_plan = true;
            }
            "note" => {
                if rest.is_empty() {
                    continue;
                }
                match (in_plan, slot.plans.last_mut()) {
                    (true, Some(pl)) => pl.notes.push(rest.to_string()),
                    _ => slot.notes.push(rest.to_string()),
                }
            }
            "where" if !in_plan => {
                let words: Vec<&str> = rest.split_whitespace().collect();
                match super::plan::span(&words, session) {
                    Ok((a, b)) if b > a => {
                        slot.span = Some((a, b));
                        slot.span_text = Some(rest.to_string());
                    }
                    Ok(_) => diags.push(Diagnostic::error("profile:where", "the bars end before they start", "where bars 41-48", line)),
                    Err(e) => diags.push(Diagnostic::error("profile:where", e, "where bars 41-48, where bar 41 to bar 48, or where 0:57 to 1:08", line)),
                }
            }
            "wants" if !in_plan => {
                for w in rest.split([' ', ',']).filter(|w| !w.is_empty()) {
                    let w = w.to_lowercase();
                    if !vocab.contains(&w.as_str()) {
                        diags.push(Diagnostic::warning(
                            "profile:wants",
                            format!("{w:?} is not a word samples are described in"),
                            format!("wants takes: {}; say anything else in a note", vocab.join(", ")),
                            line,
                        ));
                    }
                    if !slot.wants.contains(&w) {
                        slot.wants.push(w);
                    }
                }
            }
            "where" | "wants" => diags.push(Diagnostic::error("profile:in-plan", format!("`{head}` belongs to the slot, above its plans"), format!("move it up, under `slot {}`", slot.name), line)),
            _ if in_plan => {
                // one statement of an edit script
                let (_, ds) = edit::parse(text);
                if let Some(d) = ds.into_iter().find(|d| d.severity == Severity::Error) {
                    diags.push(Diagnostic::error("profile:line", d.message, d.remedy, line));
                }
                if let Some(pl) = slot.plans.last_mut() {
                    pl.lines.push(text.to_string());
                }
            }
            other => diags.push(Diagnostic::error(
                "profile:unknown",
                format!("cannot read {other:?} here"),
                "a slot holds `where`, `wants`, `note` and plans; edit lines go under `plan <name>`",
                line,
            )),
        }
    }
    p.slots.retain(|s| !s.name.is_empty());
    // identity by what is asked: the same bars and the same wants are one slot
    for (k, s) in p.slots.iter().enumerate() {
        if s.span.is_none() || s.wants.is_empty() {
            continue;
        }
        let key = |x: &SlotDecl| (x.span.map(|(a, b)| ((a * 1000.0).round() as i64, (b * 1000.0).round() as i64)), x.wants.iter().cloned().collect::<BTreeSet<_>>());
        if let Some(first) = p.slots[..k].iter().find(|x| key(x) == key(s)) {
            diags.push(Diagnostic::warning(
                "profile:one-slot",
                format!("{:?} asks what {:?} asks, of the same bars: they are one slot under two names", s.name, first.name),
                format!("put its plans under `slot {}`, or say in `where` or `wants` what tells them apart", first.name),
                s.line,
            ));
        }
    }
    (p, diags)
}

/// Check a profile's text, for the editor.
pub fn check(source: &str, session: &Session) -> (CheckResult, Vec<String>) {
    let (p, diagnostics) = parse(source, session);
    let accepted = diagnostics.iter().all(|d| d.severity != Severity::Error);
    let summary = p
        .slots
        .iter()
        .map(|s| {
            format!(
                "{}{} — {}",
                s.name,
                s.span_text.as_ref().map(|t| format!(" ({t})")).unwrap_or_default(),
                match s.plans.len() {
                    0 => "no plan yet".to_string(),
                    1 => "1 plan".to_string(),
                    n => format!("{n} plans"),
                }
            )
        })
        .collect();
    (CheckResult { accepted, diagnostics, declarations: Vec::new() }, summary)
}

// ── what the project says about it ─────────────────────────────────────

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Ran {
    pub file: String,
    pub at: String,
    pub by: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct PlanView {
    pub name: String,
    pub line: usize,
    pub notes: Vec<String>,
    pub lines: Vec<String>,
    /// words | written | refused | heard | ran
    pub state: String,
    /// Why it is refused.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub problem: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ran: Option<Ran>,
    /// The tracks its lines make or put clips on.
    pub tracks: Vec<String>,
    /// Whether those tracks sound in the slot's bars (anywhere, for a slot
    /// with none). `None` for a plan that names no track.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sounds: Option<bool>,
    /// The meters of the last audition that rendered exactly these lines.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heard: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Span {
    pub from: f64,
    pub to: f64,
    /// First and last bar, counted from 1.
    pub bars: (f64, f64),
    pub text: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct SlotView {
    pub name: String,
    pub line: usize,
    #[serde(rename = "where", skip_serializing_if = "Option::is_none")]
    pub span: Option<Span>,
    pub wants: Vec<String>,
    pub notes: Vec<String>,
    /// open | planned | filled | outside
    pub state: String,
    /// The plan that fills it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub filled_by: Option<String>,
    pub plans: Vec<PlanView>,
    /// A plan (`.plan`) that plays the slot's bars as they are, then once
    /// under each plan that has lines and has not run. `None` without `where`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audition: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct View {
    pub exists: bool,
    pub path: &'static str,
    pub name: String,
    pub slots: Vec<SlotView>,
    pub filled: usize,
    pub of: usize,
    pub diagnostics: Vec<Diagnostic>,
    pub source: String,
}

/// The title of the edit script a plan runs as.
pub fn title(slot: &str, plan: &str) -> String {
    format!("{slot}: {plan}")
}

/// The name of the audition of a slot (a `.plan`'s name).
pub fn audition_name(slot: &str) -> String {
    format!("slot {slot}")
}

fn audition(s: &SlotDecl, ready: &[&PlanDecl]) -> Option<String> {
    let text = s.span_text.as_ref()?;
    let mut out = format!("plan {}\nrange {text}\n\npass as it is\n  play 2\n", audition_name(&s.name));
    for p in ready {
        out.push_str(&format!("\npass {}\n", p.name));
        for l in &p.lines {
            out.push_str(&format!("  edit {l}\n"));
        }
        out.push_str("  play 2\n");
    }
    Some(out)
}

/// The last audition of a slot: pass name → (its edit lines, its meters).
fn heard(dir: &Path, slot: &str) -> Vec<(String, Vec<String>, serde_json::Value)> {
    let file = dir.join("bounces").join("plans").join(super::session::slug(&audition_name(slot))).join("plan.json");
    let Ok(bytes) = std::fs::read(file) else { return Vec::new() };
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes) else { return Vec::new() };
    v["passes"]
        .as_array()
        .map(|ps| {
            ps.iter()
                .map(|p| {
                    let edits = p["edits"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
                    (p["name"].as_str().unwrap_or("").to_string(), edits, p["measurements"].clone())
                })
                .collect()
        })
        .unwrap_or_default()
}

/// The profile with what the project says about each slot and plan.
pub fn view(source: Option<&str>, session: &Session, dir: &Path) -> View {
    let Some(source) = source else {
        return View { exists: false, path: FILE, name: String::new(), slots: Vec::new(), filled: 0, of: 0, diagnostics: Vec::new(), source: String::new() };
    };
    let (p, diagnostics) = parse(source, session);
    let journal = edit::load_journal(dir);
    let rate = session.sample_rate as f64;
    let mut slots = Vec::new();
    for s in &p.slots {
        let frames = s.span.map(|(a, b)| ((a * rate).round() as u64, (b * rate).round() as u64));
        let last = heard(dir, &s.name);
        let mut plans = Vec::new();
        let mut ready: Vec<&PlanDecl> = Vec::new();
        for pl in &s.plans {
            let src = pl.lines.join("\n");
            let tracks = edit::tracks_named(&src);
            let sha = edit::new_script_sha(&title(&s.name, &pl.name), &src);
            let ran = (!pl.lines.is_empty())
                .then(|| journal.entries.iter().rev().find(|e| e.from == 1 && e.sha == sha))
                .flatten()
                .map(|e| Ran { file: e.file.clone(), at: e.at.clone(), by: e.by.clone() });
            let sounds = (!tracks.is_empty()).then(|| {
                tracks.iter().any(|id| {
                    session.tracks.iter().find(|t| &t.id == id).is_some_and(|t| match frames {
                        Some((a, b)) => t.placed().iter().any(|c| c.start < b && a < c.end()),
                        None => !t.placed().is_empty(),
                    })
                })
            });
            let mut problem = None;
            let heard_now = last.iter().find(|(n, e, _)| n == &pl.name && e == &pl.lines).map(|(_, _, m)| m.clone());
            let state = if pl.lines.is_empty() {
                "words"
            } else if ran.is_some() {
                "ran"
            } else {
                let (_, ds) = edit::parse(&src);
                if let Some(d) = ds.iter().find(|d| d.severity == Severity::Error) {
                    problem = Some(format!("`{}`: {} ({})", pl.lines.get(d.line.saturating_sub(1)).map_or("", |l| l.as_str()), d.message, d.remedy));
                } else if let Some(f) = edit::files_named(&src).into_iter().find(|f| !Path::new(f).is_file()) {
                    problem = Some(format!("there is no file {f}"));
                } else if let Some(id) = edit::tracks_made(&src).into_iter().find(|id| session.tracks.iter().any(|t| &t.id == id)) {
                    problem = Some(format!("the session already has a track {id}: name the plan's track something else, or put clips on it with `clips {id}: add at ...`"));
                }
                if problem.is_some() {
                    "refused"
                } else {
                    ready.push(pl);
                    if heard_now.is_some() {
                        "heard"
                    } else {
                        "written"
                    }
                }
            };
            plans.push(PlanView {
                name: pl.name.clone(),
                line: pl.line,
                notes: pl.notes.clone(),
                lines: pl.lines.clone(),
                state: state.into(),
                problem,
                heard: if state == "ran" { None } else { heard_now },
                sounds: if ran.is_some() { sounds } else { None },
                ran,
                tracks,
            });
        }
        let ran: Vec<&PlanView> = plans.iter().filter(|x| x.ran.is_some()).collect();
        let by = ran.iter().find(|x| x.sounds != Some(false)).map(|x| x.name.clone());
        let state = if by.is_some() {
            "filled"
        } else if !ran.is_empty() {
            "outside"
        } else if plans.is_empty() {
            "open"
        } else {
            "planned"
        };
        let bar = session.bar_frames() / rate;
        slots.push(SlotView {
            name: s.name.clone(),
            line: s.line,
            span: s.span.zip(s.span_text.clone()).map(|((a, b), text)| Span { from: a, to: b, bars: ((a / bar * 1000.0).round() / 1000.0 + 1.0, (b / bar * 1000.0).round() / 1000.0), text }),
            wants: s.wants.clone(),
            notes: s.notes.clone(),
            state: state.into(),
            filled_by: by,
            audition: audition(s, &ready),
            plans,
        });
    }
    let filled = slots.iter().filter(|s| s.state == "filled").count();
    View { exists: true, path: FILE, name: p.name, of: slots.len(), filled, slots, diagnostics, source: source.to_string() }
}

// ── writing into it ────────────────────────────────────────────────────

/// What a new slot says, when the plan's slot is not in the file yet.
#[derive(Debug, Clone, Default)]
pub struct NewSlot {
    pub span: Option<String>,
    pub wants: Vec<String>,
    pub note: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct NewPlan {
    pub name: String,
    pub note: Option<String>,
    pub lines: Vec<String>,
}

fn one_line(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ").replace("--", "–")
}

/// The file with a slot added (when it has none of that name) and a plan
/// added under it. Returns the new text and the plan's name as written (a
/// name the slot already has gets a number). Nothing else in the file moves.
pub fn add(source: &str, project: &str, session: &Session, slot: &str, new: &NewSlot, plan: Option<&NewPlan>) -> Result<(String, Option<String>), String> {
    let slot = one_line(slot);
    if !name_ok(&slot) {
        return Err(format!("{slot:?} cannot name a slot: a few words, at most 60 characters, without quotes or colons"));
    }
    let (p, _) = parse(source, session);
    let mut lines: Vec<String> = source.lines().map(String::from).collect();
    while lines.last().is_some_and(|l| l.trim().is_empty()) {
        lines.pop();
    }
    if lines.is_empty() {
        lines.push("-- The track as slots to fill. A slot is filled when one of its plans has run".into());
        lines.push("-- and sounds in the slot's bars; nothing here says so, the project does.".into());
        lines.push(format!("profile {}", one_line(project)));
    }
    let existing = p.slots.iter().find(|s| s.name == slot);
    // where the plan goes: after the slot's last line
    let at = match existing {
        Some(s) => s.last.min(lines.len()),
        None => {
            if let Some(w) = &new.span {
                let words: Vec<&str> = w.split_whitespace().collect();
                match super::plan::span(&words, session) {
                    Ok((a, b)) if b > a => {}
                    Ok(_) => return Err("the bars end before they start".into()),
                    Err(e) => return Err(format!("where: {e}")),
                }
            }
            lines.push(String::new());
            lines.push(format!("slot {slot}"));
            if let Some(w) = &new.span {
                lines.push(format!("  where {}", one_line(w)));
            }
            let wants: Vec<String> = new.wants.iter().map(|w| one_line(w).to_lowercase()).filter(|w| !w.is_empty()).collect();
            if !wants.is_empty() {
                lines.push(format!("  wants {}", wants.join(" ")));
            }
            if let Some(n) = new.note.as_deref().map(one_line).filter(|n| !n.is_empty()) {
                lines.push(format!("  note {n}"));
            }
            lines.len()
        }
    };
    let mut written = None;
    if let Some(pl) = plan {
        let base = one_line(&pl.name);
        if !name_ok(&base) {
            return Err(format!("{base:?} cannot name a plan: a few words, at most 60 characters, without quotes or colons"));
        }
        let taken: Vec<&str> = existing.map(|s| s.plans.iter().map(|x| x.name.as_str()).collect()).unwrap_or_default();
        let mut name = base.clone();
        let mut n = 2;
        while taken.contains(&name.as_str()) {
            name = format!("{base} {n}");
            n += 1;
        }
        let mut block = vec![String::new(), format!("  plan {name}")];
        if let Some(note) = pl.note.as_deref().map(one_line).filter(|n| !n.is_empty()) {
            block.push(format!("    note {note}"));
        }
        for l in &pl.lines {
            let l = l.trim();
            if l.is_empty() {
                continue;
            }
            let head = l.split_whitespace().next().unwrap_or("");
            if KEYWORDS.contains(&head) {
                return Err(format!("`{l}` is not a line of an edit script"));
            }
            let (_, ds) = edit::parse(l);
            if let Some(d) = ds.into_iter().find(|d| d.severity == Severity::Error) {
                return Err(format!("`{l}`: {} ({})", d.message, d.remedy));
            }
            block.push(format!("    {l}"));
        }
        for (k, l) in block.into_iter().enumerate() {
            lines.insert(at + k, l);
        }
        written = Some(name);
    }
    Ok((lines.join("\n") + "\n", written))
}

/// A plan's lines and the title they run under.
pub fn script(source: &str, session: &Session, slot: &str, plan: &str) -> Result<(String, String), String> {
    let (p, _) = parse(source, session);
    let s = p.slots.iter().find(|s| s.name == slot).ok_or(format!("the profile has no slot {slot:?}"))?;
    let pl = s.plans.iter().find(|x| x.name == plan).ok_or(format!("slot {slot:?} has no plan {plan:?}"))?;
    if pl.lines.is_empty() {
        return Err(format!("plan {plan:?} is words so far: write its edit lines under it first"));
    }
    Ok((title(slot, plan), pl.lines.join("\n")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session() -> Session {
        serde_json::from_value(serde_json::json!({
            "name": "t", "sample_rate": 48000, "tempo": 120.0,
            "tracks": [
                {"id": "djembe-drums", "name": "Djembe", "file": "d.wav", "role": "drums", "colour": "#fff", "offset": 0, "frames": 4800000, "channels": 2, "bus": "drums"}
            ],
            "buses": [{"id": "drums", "name": "drums", "colour": "#fff"}],
            "master": {}
        }))
        .unwrap()
    }

    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("heihachi-profile-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn tone(dir: &Path) -> String {
        let a: Vec<f32> = (0..24000).flat_map(|i| { let v = (i as f32 * 110.0 * std::f32::consts::TAU / 48000.0).sin() * 0.5; [v, v] }).collect();
        let f = dir.join("tone.wav");
        edit::write_wav(&f, &a, 48000).unwrap();
        f.display().to_string().replace('\\', "/")
    }

    #[test]
    fn a_profile_reads_as_slots_with_plans() {
        let s = session();
        let src = "profile dry drums\n\nslot kick\n  where bars 3-4\n  wants drums kick\n  note the punch  -- a comment\n\n  plan sub layer\n    note longer tail\n    sample k2 = file \"C:/x/Kick.wav\" 0s to 0.4s\n    track k2 = sample k2 at bar 3\n\nslot the answer to the snare\n  note not decided\n";
        let (p, d) = parse(src, &s);
        assert!(d.is_empty(), "{d:?}");
        assert_eq!(p.name, "dry drums");
        assert_eq!(p.slots.len(), 2);
        let k = &p.slots[0];
        // 120 BPM: a bar is 2 s, so bars 3-4 are 4 s .. 8 s
        assert_eq!(k.span, Some((4.0, 8.0)));
        assert_eq!(k.wants, vec!["drums", "kick"]);
        assert_eq!(k.notes, vec!["the punch"]);
        assert_eq!(k.plans[0].name, "sub layer");
        assert_eq!(k.plans[0].notes, vec!["longer tail"]);
        assert_eq!(k.plans[0].lines.len(), 2);
        assert_eq!((k.line, k.last), (3, 11));
        assert!(p.slots[1].plans.is_empty());
    }

    #[test]
    fn mistakes_are_named_with_a_way_forward() {
        let s = session();
        let src = "note early\nslot a\n  where bars 3-4\n  wants drums kick\nslot b\n  where bar 3 to bar 4\n  wants kick drums\n  plan p\n    where bars 1-2\n    wobble the bass\nslot c\n  wants wobble\nslot a\n  gain -3\n";
        let (_, d) = parse(src, &s);
        let rules: Vec<&str> = d.iter().map(|x| x.rule.as_str()).collect();
        for r in ["profile:outside-slot", "profile:one-slot", "profile:wants", "profile:in-plan", "profile:line", "profile:two-slots", "profile:unknown"] {
            assert!(rules.contains(&r), "{r} missing from {rules:?}");
        }
        // the same bars and the same wants, in any order, are one slot
        let one = d.iter().find(|x| x.rule == "profile:one-slot").unwrap();
        assert_eq!((one.line, one.severity), (5, Severity::Warning));
    }

    #[test]
    fn a_slot_is_filled_only_by_what_the_project_holds() {
        let dir = scratch("fill");
        let file = tone(&dir);
        let s = session();
        let src = format!(
            "slot kick\n  where bars 3-4\n\n  plan here\n    sample k2 = file \"{file}\" 0s to 0.25s\n    track k2 = sample k2 at bar 3, bar 3.5\n\n  plan words only\n    note layer it under the first\n\nslot late\n  where bars 9-10\n\n  plan elsewhere\n    sample k3 = file \"{file}\" 0s to 0.25s\n    track k3 = sample k3 at bar 1\n\nslot gone\n  plan missing\n    sample k4 = file \"{file}.nothing\" 0s to 0.25s\n"
        );
        let v = view(Some(&src), &s, &dir);
        assert_eq!((v.filled, v.of), (0, 3));
        let states = |v: &View| v.slots.iter().map(|x| (x.state.clone(), x.plans.iter().map(|p| p.state.clone()).collect::<Vec<_>>())).collect::<Vec<_>>();
        assert_eq!(
            states(&v),
            vec![
                ("planned".to_string(), vec!["written".to_string(), "words".to_string()]),
                ("planned".to_string(), vec!["written".to_string()]),
                ("planned".to_string(), vec!["refused".to_string()])
            ]
        );
        assert!(v.slots[2].plans[0].problem.as_ref().unwrap().contains("no file"));
        // the audition plays the bars as they are, then under each plan with lines
        let a = v.slots[0].audition.as_ref().unwrap();
        assert!(a.contains("range bars 3-4") && a.contains("pass as it is") && a.contains("pass here\n  edit sample k2") && !a.contains("words only"), "{a}");
        let (plan, r) = super::super::plan::parse(a, &s, None);
        assert!(r.accepted && plan.unwrap().passes.len() == 2, "{:?}", r.diagnostics);
        // a slot with no bars cannot be auditioned
        assert!(v.slots[2].audition.is_none());

        // run the first plan as the studio does
        let (t, lines) = script(&src, &s, "kick", "here").unwrap();
        assert_eq!(t, "kick: here");
        let (f1, out) = edit::run_new(&dir, &s, &t, &lines, "you").unwrap();
        let v = view(Some(&src), &out.session, &dir);
        assert_eq!((v.filled, v.slots[0].state.as_str(), v.slots[0].filled_by.as_deref()), (1, "filled", Some("here")));
        assert_eq!(v.slots[0].plans[0].ran.as_ref().unwrap().file, f1);
        assert_eq!(v.slots[0].plans[0].sounds, Some(true));
        // a plan that ran is not played again in the audition
        assert!(!v.slots[0].audition.as_ref().unwrap().contains("pass here"));

        // a plan that ran but sounds outside the slot's bars does not fill it
        let (t, lines) = script(&src, &out.session, "late", "elsewhere").unwrap();
        let (_, out2) = edit::run_new(&dir, &out.session, &t, &lines, "you").unwrap();
        let v = view(Some(&src), &out2.session, &dir);
        assert_eq!((v.slots[1].state.as_str(), v.slots[1].plans[0].sounds, v.filled), ("outside", Some(false), 1));

        // undo takes the slot back to planned: nothing in the file changed
        let (s3, _) = edit::undo(&dir).unwrap();
        let (s4, _) = edit::undo(&dir).unwrap();
        let _ = s3;
        let v = view(Some(&src), &s4, &dir);
        assert_eq!((v.filled, v.slots[0].state.as_str(), v.slots[0].plans[0].state.as_str()), (0, "planned", "written"));

        // changed lines are another plan: they have not run
        let changed = src.replace("at bar 3, bar 3.5", "at bar 3");
        let (t, lines) = script(&src, &s, "kick", "here").unwrap();
        let (_, out) = edit::run_new(&dir, &s, &t, &lines, "you").unwrap();
        let v = view(Some(&changed), &out.session, &dir);
        assert_eq!(v.slots[0].plans[0].state, "refused");
        assert!(v.slots[0].plans[0].problem.as_ref().unwrap().contains("already has a track k2"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_audition_that_rendered_these_lines_is_kept_with_the_plan() {
        let dir = scratch("heard");
        let file = tone(&dir);
        let s = session();
        let src = format!("slot kick\n  where bars 3-4\n  plan here\n    sample k2 = file \"{file}\" 0s to 0.25s\n    track k2 = sample k2 at bar 3\n");
        let (p, _) = parse(&src, &s);
        let folder = dir.join("bounces").join("plans").join(super::super::session::slug(&audition_name("kick")));
        std::fs::create_dir_all(&folder).unwrap();
        let report = |edits: &[String]| serde_json::json!({ "passes": [{ "name": "as it is", "measurements": [] }, { "name": "here", "edits": edits, "measurements": [{ "channel": "level.crest", "value": 6.2 }] }] });
        std::fs::write(folder.join("plan.json"), serde_json::to_vec(&report(&p.slots[0].plans[0].lines)).unwrap()).unwrap();
        let v = view(Some(&src), &s, &dir);
        assert_eq!(v.slots[0].plans[0].state, "heard");
        assert_eq!(v.slots[0].plans[0].heard.as_ref().unwrap()[0]["value"], 6.2);
        // an audition of other lines says nothing about these
        std::fs::write(folder.join("plan.json"), serde_json::to_vec(&report(&["track k2 = sample k2 at bar 4".to_string()])).unwrap()).unwrap();
        let v = view(Some(&src), &s, &dir);
        assert_eq!((v.slots[0].plans[0].state.as_str(), v.slots[0].plans[0].heard.is_none()), ("written", true));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_plan_is_added_under_its_slot_and_nothing_else_moves() {
        let s = session();
        // into an empty file: a header, the slot, the plan
        let plan = NewPlan { name: "from Samples".into(), note: Some("heard next to  the roller -- dark".into()), lines: vec!["sample k2 = file \"C:/x/Kick.wav\" 0s to 0.4s".into(), "track k2 = sample k2 at bar 3".into()] };
        let slot = NewSlot { span: Some("bars 3-4".into()), wants: vec!["drums".into(), "kick".into()], note: None };
        let (text, name) = add("", "dry drums", &s, "kick", &slot, Some(&plan)).unwrap();
        assert_eq!(name.as_deref(), Some("from Samples"));
        let (p, d) = parse(&text, &s);
        assert!(d.is_empty(), "{d:?}\n{text}");
        assert_eq!((p.name.as_str(), p.slots.len(), p.slots[0].span, p.slots[0].plans[0].lines.len()), ("dry drums", 1, Some((4.0, 8.0)), 2));
        // a comment marker in the words cannot cut the line short
        assert_eq!(p.slots[0].plans[0].notes, vec!["heard next to the roller – dark"]);

        // a second plan of the same name gets a number, and goes under its slot, before the next
        let text = format!("{text}\nslot snare\n  note later\n");
        let (text2, name) = add(&text, "x", &s, "kick", &NewSlot::default(), Some(&plan)).unwrap();
        assert_eq!(name.as_deref(), Some("from Samples 2"));
        let (p, d) = parse(&text2, &s);
        assert!(d.is_empty(), "{d:?}\n{text2}");
        assert_eq!(p.slots[0].plans.iter().map(|x| x.name.as_str()).collect::<Vec<_>>(), vec!["from Samples", "from Samples 2"]);
        assert_eq!((p.slots[1].name.as_str(), p.slots[1].plans.len()), ("snare", 0));
        // every line that was there is still there, in order
        let mut it = text2.lines();
        for l in text.lines() {
            assert!(it.any(|x| x == l), "lost {l:?}");
        }

        // a slot alone, and what is refused
        let (text3, none) = add(&text2, "x", &s, "the stop", &NewSlot { span: Some("bar 9 to bar 10".into()), ..Default::default() }, None).unwrap();
        assert!(none.is_none() && parse(&text3, &s).0.slots.len() == 3);
        assert!(add("", "x", &s, "a: b", &NewSlot::default(), None).is_err());
        assert!(add("", "x", &s, "a", &NewSlot { span: Some("bars 4-3".into()), ..Default::default() }, None).is_err());
        let bad = NewPlan { name: "p".into(), note: None, lines: vec!["wobble the bass".into()] };
        assert!(add("", "x", &s, "a", &NewSlot::default(), Some(&bad)).is_err());
        let sneaky = NewPlan { name: "p".into(), note: None, lines: vec!["slot other".into()] };
        assert!(add("", "x", &s, "a", &NewSlot::default(), Some(&sneaky)).is_err());
    }
}
