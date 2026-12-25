//! Sketches: library samples played together, outside the arrangement.
//!
//! A sketch is a text file in the project, `sketches/<name>.sketch`. It
//! plays at the song's tempo and in its key; every part is tuned as the
//! Samples tab tunes it (daw/tune.rs).
//!
//! ```text
//! -- drums and bass for the second drop
//! bars 4
//! drums = "samples/Loops/Drum and Bass/Drum/Full Drum Loops/RW1_174_Roller.wav" gain -3
//! bass  = "samples/Loops/Bass Music/Bass/LOA_125_F_Bass.wav" pitch +12
//! hats  = "samples/Loops/Drum and Bass/Drum/Hi Hat/RW1_174_Mech_Hat.wav" mute
//! ```
//!
//! - `bars N` is the sketch's length (1–64); without it, the longest part's.
//! - A part is `<name> = "<library id>"` and any of: `gain <dB>`, `pitch ±N`
//!   (semitones on top of the tuning), `as-is` (not tuned), `mute`, `solo`.
//!   A loop comes round at its own length; a one-shot on every bar (every
//!   second bar if it is longer than one, and so on).
//! - An instrument is a sample played at any note (sangoma-dsp's sampler):
//!   `<name> = instrument "<library id>"` and any of `root <note>` (the note
//!   the sample sounds at; from its name or its audio otherwise),
//!   `attack <ms>`, `release <ms>`, `through "<file.sgn>"` (the first
//!   construct's stages after it), `gain`, `mute`, `solo`.
//! - `notes <instrument>: F3 . . Ab3 - - | C4+Eb4 . …` is what it plays, one
//!   token per 16th: a note (or a chord with `+`, a velocity with `:0.7`)
//!   starts, `.` lets go, `-` holds; `|` is only for the eye. The pattern
//!   loops at its own length.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde::Serialize;

use crate::lang::{CheckResult, Diagnostic, Severity};

/// One 16th of a pattern: `.` lets go, `-` holds, or notes start
/// (MIDI number, velocity).
#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(untagged)]
pub enum Step {
    Mark(String),
    Play(Vec<(u8, f64)>),
}

#[derive(Debug, Clone, Serialize, PartialEq, Default)]
pub struct Instrument {
    /// The note the sample sounds at, if the line says.
    pub root: Option<u8>,
    pub attack_ms: f64,
    pub release_ms: f64,
    /// A Sangoma file whose first construct's stages follow the sampler.
    pub through: Option<String>,
    pub notes: Vec<Step>,
    /// The `notes` line, if any.
    pub notes_line: Option<usize>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Part {
    pub name: String,
    /// The library id.
    pub sample: String,
    /// `None` for a loop.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instrument: Option<Instrument>,
    pub gain_db: f64,
    pub pitch: i32,
    pub tuned: bool,
    pub mute: bool,
    pub solo: bool,
    /// 1-based line in the file.
    pub line: usize,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct Sketch {
    pub bars: Option<f64>,
    pub parts: Vec<Part>,
}

pub fn dir(project: &Path) -> PathBuf {
    project.join("sketches")
}

fn diag(line: usize, message: impl Into<String>, remedy: impl Into<String>) -> Diagnostic {
    Diagnostic { severity: Severity::Error, rule: "rule:sketch".into(), message: message.into(), remedy: remedy.into(), line, column: 1 }
}

/// `F3`, `Ab3`, `C#4`, `Eb-1` as a MIDI number (C4 = 60).
pub fn note_number(w: &str) -> Option<u8> {
    super::library::note_word(w)
}

pub fn note_name(n: u8) -> String {
    format!("{}{}", super::library::NOTE_NAMES[n as usize % 12], n as i32 / 12 - 1)
}

/// A pattern's tokens as steps.
pub fn steps_of(text: &str) -> Result<Vec<Step>, String> {
    let mut out = Vec::new();
    for tok in text.split_whitespace() {
        match tok {
            "|" => continue,
            "." | "-" => out.push(Step::Mark(tok.to_string())),
            _ => {
                let mut chord = Vec::new();
                for n in tok.split('+') {
                    let (name, vel) = match n.split_once(':') {
                        Some((a, v)) => (a, v.parse::<f64>().ok().filter(|v| (0.0..=1.0).contains(v)).ok_or(format!("{n:?}: a velocity is 0 to 1, e.g. `F3:0.7`"))?),
                        None => (n, 1.0),
                    };
                    let m = note_number(name).ok_or(format!("{name:?} is not a note: write e.g. F3, Ab3, C#4, a chord F3+Ab3, `.` to let go, `-` to hold"))?;
                    chord.push((m, vel));
                }
                out.push(Step::Play(chord));
            }
        }
    }
    if out.is_empty() {
        return Err("a pattern needs at least one step".into());
    }
    if out.len() > 64 * 16 {
        return Err("a pattern is at most 64 bars of 16ths".into());
    }
    Ok(out)
}

/// The pattern as note events, looped to fill `frames`; a 16th is
/// `step_frames` long.
pub fn events(steps: &[Step], step_frames: f64, frames: u64) -> Vec<sangoma_dsp::sampler::Note> {
    use sangoma_dsp::sampler::Note;
    let mut out = Vec::new();
    let mut held: Vec<u8> = Vec::new();
    if steps.is_empty() || step_frames <= 0.0 {
        return out;
    }
    let mut i = 0u64;
    loop {
        let frame = (i as f64 * step_frames).round() as u64;
        if frame >= frames {
            break;
        }
        match &steps[(i % steps.len() as u64) as usize] {
            Step::Mark(m) if m == "-" => {}
            Step::Mark(_) => {
                for n in held.drain(..) {
                    out.push(Note { frame, note: n, vel: 0.0, on: false });
                }
            }
            Step::Play(chord) => {
                for n in held.drain(..) {
                    out.push(Note { frame, note: n, vel: 0.0, on: false });
                }
                for (n, v) in chord {
                    out.push(Note { frame, note: *n, vel: *v, on: true });
                    held.push(*n);
                }
            }
        }
        i += 1;
    }
    out
}

/// An instrument part played for `frames` frames: the sample (interleaved
/// stereo at `rate`) on a sampler at `root`, its pattern looped from the
/// first frame, a 16th being a quarter of a beat at `bpm`; then through
/// `stages`, if any. Interleaved stereo. The page's worklet runs the same
/// sampler and chain from sangoma-dsp, a 128-frame block at a time.
#[allow(clippy::too_many_arguments)]
pub fn play(sample: Vec<f32>, rate: u32, bpm: f64, root: f64, attack_ms: f64, release_ms: f64, steps: &[Step], frames: usize, stages: Vec<sangoma_dsp::chain::StageSpec>, gain_db: f64) -> Result<Vec<f32>, String> {
    use sangoma_dsp::{chain, sampler};
    let mut s = sampler::Sampler::new(rate as f64, sample, root, attack_ms / 1000.0, release_ms / 1000.0);
    s.gain = 10f64.powf(gain_db / 20.0);
    let step = 60.0 / bpm / 4.0 * rate as f64;
    let notes = events(steps, step, frames as u64);
    let [mut l, mut r] = sampler::render(&mut s, &notes, frames);
    if !stages.is_empty() {
        let grid = chain::Grid { sample_rate: rate as f64, bpm, song_frame0: 0.0 };
        [l, r] = chain::render(grid, stages, &[], [&l, &r]).map_err(|e| match e {
            chain::ChainError::Unrendered(op) => format!("{op} does not make sound yet"),
        })?;
    }
    Ok(l.iter().zip(&r).flat_map(|(a, b)| [*a, *b]).collect())
}

/// A pattern written back as tokens, 16 to a bar.
pub fn pattern_text(steps: &[Step]) -> String {
    let mut out = Vec::new();
    for (i, st) in steps.iter().enumerate() {
        if i > 0 && i % 16 == 0 {
            out.push("|".to_string());
        }
        out.push(match st {
            Step::Mark(m) => m.clone(),
            Step::Play(ch) => ch
                .iter()
                .map(|(n, v)| if *v >= 1.0 { note_name(*n) } else { format!("{}:{}", note_name(*n), (v * 100.0).round() / 100.0) })
                .collect::<Vec<_>>()
                .join("+"),
        });
    }
    out.join(" ")
}

fn safe(name: &str) -> bool {
    !name.is_empty() && name.len() <= 40 && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

/// Read a sketch. `known` says whether a library id exists (None: do not ask).
pub fn parse(source: &str, known: Option<&dyn Fn(&str) -> bool>) -> (Sketch, Vec<Diagnostic>) {
    let mut sk = Sketch::default();
    let mut diags = Vec::new();
    let mut names = BTreeSet::new();
    let mut notes: Vec<(usize, String, Vec<Step>)> = Vec::new();
    for (i, raw) in source.lines().enumerate() {
        let n = i + 1;
        let line = raw.split("--").next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("notes ") {
            let Some((who, pat)) = rest.split_once(':') else {
                diags.push(diag(n, "a notes line is `notes <instrument>: <steps>`", "e.g. `notes stab: F3 . . Ab3 - - . .`"));
                continue;
            };
            match steps_of(pat) {
                Ok(st) => notes.push((n, who.trim().to_string(), st)),
                Err(e) => diags.push(diag(n, e, "one token per 16th: F3, Ab3+C4, F3:0.6, `.` lets go, `-` holds")),
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("bars ") {
            match rest.trim().parse::<f64>() {
                Ok(b) if (0.25..=64.0).contains(&b) => sk.bars = Some(b),
                _ => diags.push(diag(n, format!("{:?} is not a length in bars", rest.trim()), "e.g. `bars 4` (1 to 64)")),
            }
            continue;
        }
        let Some((lhs, rhs)) = line.split_once('=') else {
            diags.push(diag(n, format!("unexpected {line:?}"), "a line is `bars N` or `<name> = \"<sample>\" …`"));
            continue;
        };
        let name = lhs.trim().to_string();
        if !safe(&name) {
            diags.push(diag(n, format!("{name:?} cannot name a part"), "letters, digits, - and _"));
            continue;
        }
        if !names.insert(name.clone()) {
            diags.push(diag(n, format!("there are two parts named {name}"), "name each part once"));
            continue;
        }
        let mut rhs = rhs.trim();
        let is_inst = rhs.starts_with("instrument ");
        if is_inst {
            rhs = rhs["instrument ".len()..].trim_start();
        }
        let Some(after) = rhs.strip_prefix('"') else {
            diags.push(diag(n, "the sample goes in quotes", "e.g. `drums = \"samples/Loops/…/Roller.wav\"`"));
            continue;
        };
        let Some((sample, rest)) = after.split_once('"') else {
            diags.push(diag(n, "the sample's quotes are not closed", "close the quotes"));
            continue;
        };
        if let Some(k) = known {
            if !k(sample) {
                diags.push(diag(n, format!("there is no sample {sample:?} in the library"), "pick it in Samples (A adds it), or read the folders again"));
                continue;
            }
        }
        let mut p = Part {
            name,
            sample: sample.to_string(),
            instrument: is_inst.then(|| Instrument { attack_ms: 2.0, release_ms: 150.0, ..Default::default() }),
            gain_db: 0.0,
            pitch: 0,
            tuned: true,
            mute: false,
            solo: false,
            line: n,
        };
        // `through "file.sgn"` holds a quoted path: take it out first
        let mut rest = rest.to_string();
        if let Some(i) = rest.find("through \"") {
            let tail = &rest[i + "through \"".len()..];
            match tail.split_once('"') {
                Some((file, after)) if is_inst => {
                    if !file.ends_with(".sgn") {
                        diags.push(diag(n, format!("{file:?} is not a Sangoma file"), "e.g. `through \"sangoma/stab.sgn\"`"));
                        continue;
                    }
                    p.instrument.as_mut().unwrap().through = Some(file.to_string());
                    rest = format!("{} {}", &rest[..i], after);
                }
                Some(_) => {
                    diags.push(diag(n, "only an instrument goes `through` Sangoma", "write `<name> = instrument \"…\" through \"x.sgn\"`"));
                    continue;
                }
                None => {
                    diags.push(diag(n, "the Sangoma file's quotes are not closed", "close the quotes"));
                    continue;
                }
            }
        }
        let w: Vec<&str> = rest.split_whitespace().collect();
        let mut j = 0;
        let mut bad = None;
        while j < w.len() {
            match w[j] {
                "gain" => match w.get(j + 1).and_then(|x| x.trim_end_matches("dB").parse::<f64>().ok()).filter(|g| (-60.0..=12.0).contains(g)) {
                    Some(g) => {
                        p.gain_db = g;
                        j += 2;
                    }
                    None => {
                        bad = Some(("gain needs dB (−60 to 12)", "e.g. `gain -3`"));
                        break;
                    }
                },
                "pitch" => match w.get(j + 1).and_then(|x| x.trim_end_matches("st").parse::<i32>().ok()).filter(|v| v.abs() <= 24) {
                    Some(v) => {
                        p.pitch = v;
                        j += 2;
                    }
                    None => {
                        bad = Some(("pitch needs whole semitones (−24 to 24)", "e.g. `pitch +12`"));
                        break;
                    }
                },
                "as-is" if !is_inst => {
                    p.tuned = false;
                    j += 1;
                }
                "root" if is_inst => match w.get(j + 1).and_then(|x| note_number(x)) {
                    Some(r) => {
                        p.instrument.as_mut().unwrap().root = Some(r);
                        j += 2;
                    }
                    None => {
                        bad = Some(("root needs a note", "e.g. `root F#2` (the note the sample sounds at)"));
                        break;
                    }
                },
                k @ ("attack" | "release") if is_inst => match w.get(j + 1).and_then(|x| x.trim_end_matches("ms").parse::<f64>().ok()).filter(|v| (0.0..=10_000.0).contains(v)) {
                    Some(v) => {
                        let i = p.instrument.as_mut().unwrap();
                        if k == "attack" {
                            i.attack_ms = v;
                        } else {
                            i.release_ms = v;
                        }
                        j += 2;
                    }
                    None => {
                        bad = Some(("attack and release take milliseconds (0 to 10000)", "e.g. `release 300ms`"));
                        break;
                    }
                },
                "mute" => {
                    p.mute = true;
                    j += 1;
                }
                "solo" => {
                    p.solo = true;
                    j += 1;
                }
                _ => {
                    bad = Some(if is_inst {
                        ("unexpected words", "an instrument may end with `root <note>`, `attack <ms>`, `release <ms>`, `through \"x.sgn\"`, `gain <dB>`, `mute`, `solo`")
                    } else {
                        ("unexpected words", "a part may end with `gain <dB>`, `pitch ±N`, `as-is`, `mute`, `solo`")
                    });
                    break;
                }
            }
        }
        if let Some((m, r)) = bad {
            diags.push(diag(n, format!("{m}: {:?}", w[j..].join(" ")), r));
            continue;
        }
        if is_inst && p.pitch != 0 {
            diags.push(diag(n, "an instrument is played by its notes, not shifted", "drop `pitch`; write the notes higher or lower"));
            continue;
        }
        sk.parts.push(p);
    }
    for (n, who, st) in notes {
        match sk.parts.iter_mut().find(|p| p.name == who) {
            Some(Part { instrument: Some(i), .. }) if i.notes_line.is_none() => {
                i.notes = st;
                i.notes_line = Some(n);
            }
            Some(Part { instrument: Some(_), .. }) => diags.push(diag(n, format!("{who} has two notes lines"), "keep one: a pattern loops at its own length")),
            Some(_) => diags.push(diag(n, format!("{who} is a loop, not an instrument"), format!("write `{who} = instrument \"…\"` to play it by notes"))),
            None => diags.push(diag(n, format!("there is no instrument {who}"), "name an instrument part of this sketch")),
        }
    }
    diags.sort_by_key(|d| d.line);
    (sk, diags)
}

pub fn check(source: &str, known: Option<&dyn Fn(&str) -> bool>) -> CheckResult {
    let (_, diagnostics) = parse(source, known);
    CheckResult { accepted: diagnostics.iter().all(|d| d.severity != Severity::Error), diagnostics, declarations: Vec::new() }
}

/// A part's line, as the page writes it back.
pub fn part_line(p: &Part) -> String {
    let mut s = match &p.instrument {
        Some(i) => {
            let mut s = format!("{} = instrument \"{}\"", p.name, p.sample);
            if let Some(r) = i.root {
                s.push_str(&format!(" root {}", note_name(r)));
            }
            if i.attack_ms != 2.0 {
                s.push_str(&format!(" attack {}ms", i.attack_ms));
            }
            if i.release_ms != 150.0 {
                s.push_str(&format!(" release {}ms", i.release_ms));
            }
            if let Some(t) = &i.through {
                s.push_str(&format!(" through \"{t}\""));
            }
            s
        }
        None => format!("{} = \"{}\"", p.name, p.sample),
    };
    if p.gain_db != 0.0 {
        s.push_str(&format!(" gain {}", p.gain_db));
    }
    if p.pitch != 0 {
        s.push_str(&format!(" pitch {:+}", p.pitch));
    }
    if !p.tuned {
        s.push_str(" as-is");
    }
    if p.mute {
        s.push_str(" mute");
    }
    if p.solo {
        s.push_str(" solo");
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instruments_and_their_notes() {
        let src = "stab = instrument \"lib/stab.wav\" root C3 release 300ms through \"sangoma/stab.sgn\" gain -2\nnotes stab: F3 . - Ab3+C4:0.5 | - . . .\nloop = \"lib/a.wav\"\nnotes loop: C3\nnotes ghost: C3\n";
        let known = |id: &str| id.starts_with("lib/");
        let (sk, d) = parse(src, Some(&known));
        assert_eq!(d.len(), 2, "{d:?}");
        assert!(d[0].message.contains("is a loop") && d[1].message.contains("no instrument ghost"));
        let i = sk.parts[0].instrument.as_ref().unwrap();
        assert_eq!((i.root, i.release_ms, i.through.as_deref(), sk.parts[0].gain_db), (Some(48), 300.0, Some("sangoma/stab.sgn"), -2.0));
        assert_eq!(i.notes.len(), 8);
        assert_eq!(i.notes[3], Step::Play(vec![(56, 1.0), (60, 0.5)]));
        assert_eq!(pattern_text(&i.notes), "F3 . - G#3+C4:0.5 - . . .");
        assert_eq!(part_line(&sk.parts[0]), "stab = instrument \"lib/stab.wav\" root C3 release 300ms through \"sangoma/stab.sgn\" gain -2");
        // the events: F3 on at 0, off at step 1; G#3 and C4 on at step 3, off at step 5; looped
        let ev = events(&i.notes, 100.0, 1600);
        let at = |f: u64| ev.iter().filter(|e| e.frame == f).map(|e| (e.note, e.on)).collect::<Vec<_>>();
        assert_eq!(at(0), vec![(53, true)]);
        assert_eq!(at(100), vec![(53, false)]);
        assert_eq!(at(300), vec![(56, true), (60, true)]);
        assert_eq!(at(500), vec![(56, false), (60, false)]);
        assert_eq!(at(800), vec![(53, true)], "the pattern loops at 8 steps");
        assert!(steps_of("F3 H2").is_err());
        let (_, d) = parse("x = instrument \"lib/a.wav\" pitch 3", Some(&known));
        assert!(d[0].message.contains("not shifted"));
    }

    #[test]
    fn a_sketch_reads_and_refuses() {
        let src = "-- drums and bass\nbars 4\ndrums = \"lib/a.wav\" gain -3\nbass = \"lib/b.wav\" pitch +12 mute -- an octave up\n";
        let known = |id: &str| id.starts_with("lib/");
        let (sk, d) = parse(src, Some(&known));
        assert!(d.is_empty(), "{d:?}");
        assert_eq!(sk.bars, Some(4.0));
        assert_eq!(sk.parts.len(), 2);
        assert_eq!((sk.parts[1].pitch, sk.parts[1].mute, sk.parts[1].line), (12, true, 4));
        assert_eq!(part_line(&sk.parts[1]), "bass = \"lib/b.wav\" pitch +12 mute");
        let (_, d) = parse("x = \"nope.wav\"\nx = \"lib/a.wav\"\ny = \"lib/a.wav\" gain loud\nbars 100", Some(&known));
        let msgs: Vec<_> = d.iter().map(|d| (d.line, d.message.clone())).collect();
        assert_eq!(msgs.len(), 4, "{msgs:?}");
        assert!(msgs[0].1.contains("no sample"));
        assert!(msgs[1].1.contains("two parts named x"));
        assert!(msgs[2].1.contains("gain"));
        assert!(msgs[3].1.contains("bars"));
    }
}
