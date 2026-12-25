//! Links: what one thing in a project has to do with the others.
//!
//! The studio shows a project in three columns: its files, the chat and the
//! open text, and the DAW. One thing appears in several of them under
//! different faces. A track is a lane and a mixer strip, the file it plays,
//! the edit scripts that changed it, and the plan of a slot that put it
//! there. This module reads those relations off the project so the page can
//! draw them as ribbons from whatever is selected.
//!
//! Nothing here is stored. Every link is read off the session, the edit
//! journal and its scripts, the profile, the text files and the render
//! reports each time it is asked for, and each says why it holds.
//!
//! The things linked are named the same way everywhere:
//! `track:<id>`, `bus:<id>`, `master`, `file:<path in the project>`,
//! `path:<a file outside it, lower case>`, `slot:<name>`,
//! `plan:<slot>/<plan>`, `section:<id>`.

use std::collections::BTreeSet;
use std::path::Path;

use serde::Serialize;

use super::edit::{self, Source, Stmt, StripRef};
use super::profile;
use super::render::RenderReport;
use super::session::Session;

#[derive(Debug, Clone, Serialize, PartialEq, Eq, PartialOrd, Ord)]
pub struct Link {
    pub a: String,
    pub b: String,
    /// Why the two belong together, for the person reading the ribbon.
    pub why: String,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct Graph {
    pub links: Vec<Link>,
}

impl Graph {
    /// What `ent` is linked to, with why.
    pub fn of(&self, ent: &str) -> Vec<(&str, &str)> {
        self.links
            .iter()
            .filter_map(|l| if l.a == ent { Some((l.b.as_str(), l.why.as_str())) } else if l.b == ent { Some((l.a.as_str(), l.why.as_str())) } else { None })
            .collect()
    }
}

fn slashes(p: &str) -> String {
    p.replace('\\', "/")
}

/// A file as a thing: inside the project by its path there, else by its
/// whole path in lower case (so one file has one name whoever wrote it).
pub fn file_ent(dir: &Path, path: &str) -> String {
    let p = slashes(path);
    let root = slashes(&dir.display().to_string());
    let root = root.trim_end_matches('/');
    if p.len() > root.len() + 1 && p.get(..root.len()).is_some_and(|h| h.eq_ignore_ascii_case(root)) && p.as_bytes()[root.len()] == b'/' {
        format!("file:{}", &p[root.len() + 1..])
    } else if Path::new(&p).is_absolute() || p.contains(":/") {
        format!("path:{}", p.to_lowercase())
    } else {
        format!("file:{p}")
    }
}

fn sample_ent(name: &str) -> String {
    format!("file:samples/{name}.wav")
}

/// What an edit script (or a plan's lines) names: strips, the samples it
/// writes and the files it cuts them from, each with why.
pub fn named(source: &str, dir: &Path) -> Vec<(String, &'static str)> {
    let mut out: Vec<(String, &'static str)> = Vec::new();
    let mut add = |e: String, why: &'static str| {
        if !out.iter().any(|(x, _)| *x == e) {
            out.push((e, why));
        }
    };
    for l in edit::parse(source).0 {
        match l.stmt {
            Stmt::Strip { target, .. } => match target {
                StripRef::Master => add("master".into(), "changes"),
                StripRef::Track(id) => add(format!("track:{id}"), "changes"),
                StripRef::Bus(id) => add(format!("bus:{id}"), "changes"),
            },
            Stmt::Clip { track, .. } | Stmt::Add { track, .. } => add(format!("track:{track}"), "moves clips of"),
            Stmt::NewTrack { id, sample, bus, .. } => {
                add(format!("track:{id}"), "makes");
                add(sample_ent(&sample), "places");
                if let Some(b) = bus {
                    add(format!("bus:{b}"), "routes to");
                }
            }
            Stmt::Sample { name, source, .. } | Stmt::Slice { name, source, .. } => {
                add(sample_ent(&name), "writes");
                if let Source::File(f) = source {
                    add(file_ent(dir, &f), "cuts from");
                }
            }
            Stmt::HitSample { name, .. } => add(sample_ent(&name), "writes"),
            Stmt::Instrument(i) => {
                add(sample_ent(&i.name), "writes");
                if let Source::File(f) = &i.source {
                    add(file_ent(dir, f), "plays");
                }
            }
            Stmt::Title(_) | Stmt::Key(_) | Stmt::Loop(_) => {}
        }
    }
    out
}

/// Whether `text` holds `id` as a word of its own.
fn has_word(text: &str, id: &str) -> bool {
    let part = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '-';
    let mut from = 0;
    while let Some(i) = text[from..].find(id) {
        let (a, b) = (from + i, from + i + id.len());
        let before = text[..a].chars().next_back().map_or(true, |c| !part(c));
        let after = text[b..].chars().next().map_or(true, |c| !part(c));
        if before && after {
            return true;
        }
        from = b;
    }
    false
}

/// The files named in quotes after `file` in any of the studio's texts.
fn quoted_files(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(i) = rest.find("file \"") {
        rest = &rest[i + 6..];
        if let Some(end) = rest.find('"') {
            out.push(rest[..end].to_string());
            rest = &rest[end + 1..];
        }
    }
    out
}

/// Every link of a project, read off what it holds now.
pub fn build(session: &Session, dir: &Path, renders: &[RenderReport]) -> Graph {
    let mut set: BTreeSet<Link> = BTreeSet::new();
    let mut link = |a: &str, b: &str, why: &str| {
        if a != b {
            set.insert(Link { a: a.to_string(), b: b.to_string(), why: why.to_string() });
        }
    };

    // the session: what feeds what, and what plays what
    for b in &session.buses {
        link(&format!("bus:{}", b.id), "master", "feeds");
    }
    for t in &session.tracks {
        let me = format!("track:{}", t.id);
        if session.buses.iter().any(|b| b.id == t.bus) {
            link(&me, &format!("bus:{}", t.bus), "feeds");
        } else {
            link(&me, "master", "feeds");
        }
        link(&me, &file_ent(dir, &t.file), "plays");
    }

    // edit scripts: the ones that ran, and the ones waiting in edits/
    let journal = edit::load_journal(dir);
    let ran: BTreeSet<&str> = journal.entries.iter().map(|e| e.file.as_str()).collect();
    let mut scripts: Vec<String> = ran.iter().map(|f| f.to_string()).collect();
    if let Ok(d) = std::fs::read_dir(edit::edits_dir(dir)) {
        for e in d.flatten() {
            let f = format!("edits/{}", e.file_name().to_string_lossy());
            if f.ends_with(".edit") && !scripts.contains(&f) {
                scripts.push(f);
            }
        }
    }
    for f in &scripts {
        let Ok(text) = std::fs::read_to_string(dir.join(f)) else { continue };
        let me = format!("file:{f}");
        let did = ran.contains(f.as_str());
        let mut wrote: Vec<String> = Vec::new();
        let mut cut: Vec<String> = Vec::new();
        for (e, why) in named(&text, dir) {
            match why {
                "writes" => wrote.push(e.clone()),
                "cuts from" | "plays" if e.starts_with("path:") || e.starts_with("file:") => cut.push(e.clone()),
                _ => {}
            }
            link(&me, &e, &if did { format!("{why} (ran)") } else { format!("{why} (not run)") });
        }
        // a sample and the file it was cut from, when one script holds one of each
        if let ([w], [c]) = (wrote.as_slice(), cut.as_slice()) {
            link(w, c, "cut from");
        }
    }

    // the profile: slots, their plans, and what the plans name
    if let Ok(text) = std::fs::read_to_string(profile::path(dir)) {
        let view = profile::view(Some(&text), session, dir);
        let file = format!("file:{}", profile::FILE);
        for s in &view.slots {
            let slot = format!("slot:{}", s.name);
            link(&file, &slot, "declares");
            if let Some(span) = &s.span {
                // bars count from 1; a section's from 0, its end exclusive
                let (a, b) = (span.bars.0 - 1.0, span.bars.1);
                for sec in &session.sections {
                    if (sec.start_bar as f64) < b && (sec.end_bar as f64) > a {
                        link(&slot, &format!("section:{}", sec.id), "in");
                    }
                }
            }
            for p in &s.plans {
                let plan = format!("plan:{}/{}", s.name, p.name);
                link(&slot, &plan, "plan of");
                link(&file, &plan, "declares");
                if let Some(r) = &p.ran {
                    link(&plan, &format!("file:{}", r.file), "ran as");
                    link(&slot, &format!("file:{}", r.file), "filled by");
                }
                for (e, why) in named(&p.lines.join("\n"), dir) {
                    link(&plan, &e, why);
                    if e.starts_with("track:") {
                        link(&slot, &e, if p.ran.is_some() && s.filled_by.as_deref() == Some(p.name.as_str()) { "filled by" } else { "planned" });
                    } else if e.starts_with("path:") {
                        link(&slot, &e, "planned from");
                    }
                }
            }
        }
    }

    // the other texts: which strips they speak of, which files they read
    let ids: Vec<(String, &str)> = session.tracks.iter().map(|t| (format!("track:{}", t.id), t.id.as_str())).chain(session.buses.iter().map(|b| (format!("bus:{}", b.id), b.id.as_str()))).collect();
    for (folder, ext) in [("plans", "plan"), ("sketches", "sketch"), ("sangoma", "sgn"), ("mishima", "mma")] {
        let Ok(d) = std::fs::read_dir(dir.join(folder)) else { continue };
        for e in d.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if !name.ends_with(&format!(".{ext}")) {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(e.path()) else { continue };
            let me = format!("file:{folder}/{name}");
            for (ent, id) in &ids {
                if has_word(&text, id) {
                    link(&me, ent, "names");
                }
            }
            if has_word(&text, "master") {
                link(&me, "master", "names");
            }
            for f in quoted_files(&text) {
                link(&me, &file_ent(dir, &f), "reads");
            }
        }
    }

    // renders: the two newest, each kept file and the strip it is a bounce of
    for r in renders.iter().take(2) {
        for b in r.bounces.iter().filter(|b| !b.file.is_empty()) {
            let strip = match b.kind.as_str() {
                "master" => "master".to_string(),
                k => format!("{k}:{}", b.id),
            };
            link(&format!("file:bounces/{}/{}", r.revision, b.file), &strip, "a render of");
        }
    }

    Graph { links: set.into_iter().collect() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::daw::session::{Bus, Section, Strip, Track};

    fn session(dir: &Path) -> Session {
        let track = |id: &str, file: String, bus: &str| Track { id: id.into(), name: id.into(), file, role: "x".into(), colour: "#fff".into(), offset: 0, frames: 48_000, channels: 2, bus: bus.into(), clips: Vec::new(), strip: Strip::default() };
        Session {
            name: "t".into(),
            sample_rate: 48_000,
            tempo: 120.0,
            tracks: vec![track("kick", dir.join("samples").join("kick.wav").display().to_string(), "drums"), track("pad", "D:/Stems/Pad Wide.wav".into(), "nowhere")],
            buses: vec![Bus { id: "drums".into(), name: "Drums".into(), colour: "#fff".into(), strip: Strip::default() }],
            master: Strip::default(),
            tail_seconds: 0.5,
            reference: None,
            sections: vec![Section { id: "drop-1".into(), name: "drop 1".into(), kind: "drop".into(), start_bar: 0, end_bar: 8, source: String::new() }],
            key: None,
            loop_bars: None,
        }
    }

    #[test]
    fn a_file_has_one_name_inside_the_project_and_one_outside() {
        let dir = Path::new("C:/Home/proj");
        assert_eq!(file_ent(dir, "C:\\Home\\proj\\samples\\kick.wav"), "file:samples/kick.wav");
        assert_eq!(file_ent(dir, "c:/home/PROJ/edits/0001-a.edit"), "file:edits/0001-a.edit");
        assert_eq!(file_ent(dir, "D:/Lib/Kick 01.wav"), "path:d:/lib/kick 01.wav");
        assert_eq!(file_ent(dir, "C:/Home/project2/x.wav"), "path:c:/home/project2/x.wav");
    }

    #[test]
    fn words_are_whole_and_quoted_files_are_found() {
        assert!(has_word("  kick: reverb mix 0.3", "kick"));
        assert!(!has_word("kick-2: mute", "kick") && !has_word("sidekick", "kick"));
        assert!(has_word("a kick-2, kick.", "kick"));
        assert_eq!(quoted_files("part a = file \"D:/x y.wav\" fit 1 bar\nfile \"b.wav\""), vec!["D:/x y.wav", "b.wav"]);
    }

    #[test]
    fn links_are_read_off_the_session_the_scripts_and_the_profile() {
        let dir = std::env::temp_dir().join("hk_links_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("edits")).unwrap();
        std::fs::create_dir_all(dir.join("plans")).unwrap();
        let s = session(&dir);
        // a script waiting in edits/, a plan file, and a profile with one planned slot
        std::fs::write(dir.join("edits/draft-louder.edit"), "edit louder\ntrack kick: gain +2; insert clip ceiling_db -3\nbus drums: gain +1\n").unwrap();
        std::fs::write(dir.join("plans/loop.plan"), "plan loop\nrange bars 1-4\npass a\n  kick: reverb mix 0.2\n  play 2\n").unwrap();
        std::fs::write(
            dir.join("track.profile"),
            "profile t\n\nslot the low end\n  where bars 1-4\n\n  plan sub layer\n    sample sub = file \"D:/Lib/Sub 01.wav\" 0s to 0.4s\n    track sub = sample sub bus drums at bar 1\n",
        )
        .unwrap();
        let g = build(&s, &dir, &[]);
        let has = |a: &str, b: &str, why: &str| g.links.iter().any(|l| ((l.a == a && l.b == b) || (l.a == b && l.b == a)) && l.why == why);
        assert!(has("track:kick", "bus:drums", "feeds") && has("bus:drums", "master", "feeds"));
        // a track on a bus that does not exist goes to the master, as the renderer sends it
        assert!(has("track:pad", "master", "feeds"));
        assert!(has("track:kick", "file:samples/kick.wav", "plays") && has("track:pad", "path:d:/stems/pad wide.wav", "plays"));
        assert!(has("file:edits/draft-louder.edit", "track:kick", "changes (not run)") && has("file:edits/draft-louder.edit", "bus:drums", "changes (not run)"));
        assert!(has("file:plans/loop.plan", "track:kick", "names") && !has("file:plans/loop.plan", "track:pad", "names"));
        assert!(has("file:track.profile", "slot:the low end", "declares") && has("slot:the low end", "plan:the low end/sub layer", "plan of"));
        assert!(has("slot:the low end", "section:drop-1", "in"));
        assert!(has("plan:the low end/sub layer", "track:sub", "makes") && has("slot:the low end", "track:sub", "planned"));
        assert!(has("plan:the low end/sub layer", "path:d:/lib/sub 01.wav", "cuts from") && has("slot:the low end", "path:d:/lib/sub 01.wav", "planned from"));
        assert!(has("plan:the low end/sub layer", "bus:drums", "routes to"));
        // asked from one side
        let of: Vec<&str> = g.of("bus:drums").into_iter().map(|x| x.0).collect();
        assert!(of.contains(&"track:kick") && of.contains(&"master") && of.contains(&"file:edits/draft-louder.edit"));
    }
}
