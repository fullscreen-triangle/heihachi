//! Tags: the parts of the DAW as a knowledge graph, and how a pointer and a
//! few words resolve to one of them.
//!
//! **The knowledge graph.** Every part of the session is an entity: each
//! bus, each track, each clip, each section. Each is written as a short
//! document, its observations: its name and kind (the head), the sections it
//! plays in (the headings), and words read off its measurements, its place
//! in the song and the words the user has given it (the body). `okgg`
//! individuates these documents, coarse distinctions first, and commits only
//! values a word in the document witnesses. Its output is the knowledge graph
//! (witnessed triples: entity carries value, witnessed by cue) and the
//! concepts the distinctions induce, ordered by subsumption: the concept
//! graph.
//!
//! **Joining a model to it** follows the directional pair: the graph is the
//! catalogue at rest, and a question is a determination under process. When
//! the user points at something and says a few words, several probes of
//! distinct kind run over the graph: what the pointer covers, what the words
//! name, where in the song the words place it, and, when given, which parts
//! the language model proposes. Each probe reaches a set of entities. The
//! determination is convergent when one class of entities is reached by every
//! probe that reached anything, and declines with the classes it found when
//! the probes disagree; it never picks between them. A convergent
//! determination deposits the user's new words onto what it resolved to,
//! advancing an append-only record, so the next question finds them.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::arrange::{Arrangement, BarStats};
use super::session::Session;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Entity {
    /// `bus:<id>`, `track:<id>`, `clip:<track>@<bar>`, `section:<id>`
    pub id: String,
    pub kind: String,
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub track: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bus: Option<String>,
    pub start_bar: u32,
    pub end_bar: u32,
    /// Words read off the entity: its name, kind, place and measurements.
    pub words: Vec<String>,
    /// Committed values (okgg value ids) the entity carries.
    #[serde(default)]
    pub values: Vec<String>,
    /// Words the user (or a resolution) deposited.
    #[serde(default)]
    pub deposits: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Value {
    pub vid: String,
    pub facet: String,
    pub name: String,
    pub cues: Vec<String>,
    pub carriers: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Concept {
    pub id: String,
    pub names: Vec<String>,
    /// Entity ids.
    pub extension: Vec<String>,
    pub broader: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Stats {
    pub entities: usize,
    pub pairs: usize,
    /// Fraction of entity pairs witnessed to differ.
    pub value: f64,
    pub certified: usize,
    pub open: usize,
    pub indiscernible: usize,
    pub cells: usize,
    pub facets: usize,
    pub triples: usize,
    pub generator: String,
    pub seconds: f64,
    pub record: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Graph {
    pub entities: Vec<Entity>,
    pub values: Vec<Value>,
    pub concepts: Vec<Concept>,
    /// Groups of entities nothing read could separate.
    pub cells: Vec<Vec<String>>,
    pub stats: Stats,
    /// Set when okgg could not be run; the entities and their words still
    /// stand, without witnessed values or concepts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Deposit {
    pub record: u64,
    pub entity: String,
    pub words: Vec<String>,
    /// "user", "resolution", or "retract" (a compensating deposit)
    pub source: String,
    pub at: u64,
}

pub fn dir(project: &Path) -> PathBuf {
    project.join(".heihachi").join("tags")
}

// ── words ─────────────────────────────────────────────────────────────

const STOP: &[&str] = &[
    "a", "an", "the", "this", "that", "these", "those", "it", "its", "of", "in", "on", "at", "to", "for", "with", "and", "or",
    "me", "my", "i", "you", "your", "we", "our", "is", "are", "was", "be", "can", "could", "please", "what", "where", "which",
    "how", "make", "bit", "part", "thing", "one", "here", "there", "now", "just", "some", "all", "about", "up", "down", "so",
    "do", "does", "did", "should", "would", "will", "from", "into", "out", "than", "then", "too", "very", "more", "less",
    "sound", "sounds", "track", "song", "stem", "stems", "dry", "wav", "all",
];

/// Lowercase alphanumeric tokens, without stopwords, plural `s` folded.
pub fn tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in text.split(|c: char| !c.is_alphanumeric()) {
        let t = raw.to_lowercase();
        if t.is_empty() || STOP.contains(&t.as_str()) {
            continue;
        }
        out.push(fold(&t));
    }
    out
}

/// The words of a name, without the bar numbers a clip's label carries.
fn name_tokens(label: &str) -> Vec<String> {
    tokens(label.split(" · ").next().unwrap_or(label)).into_iter().filter(|w| !w.chars().all(|c| c.is_ascii_digit())).collect()
}

fn fold(t: &str) -> String {
    if t.len() > 3 && t.ends_with('s') && !t.ends_with("ss") {
        t[..t.len() - 1].to_string()
    } else {
        t.to_string()
    }
}

/// Words a set of bars measures as, relative to the loudest stem.
fn describe(bars: &[BarStats], loudest_db: f32) -> Vec<&'static str> {
    let sounding: Vec<&BarStats> = bars.iter().filter(|b| b.rms_db > -60.0).collect();
    if sounding.is_empty() {
        return vec!["silent"];
    }
    let w: Vec<f64> = sounding.iter().map(|b| 10f64.powf(b.rms_db as f64 / 10.0)).collect();
    let tot: f64 = w.iter().sum::<f64>().max(1e-30);
    let avg = |f: &dyn Fn(&BarStats) -> f32| sounding.iter().zip(&w).map(|(b, w)| f(b) as f64 * w).sum::<f64>() / tot;
    let (low, mid, high) = (avg(&|b| b.low), avg(&|b| b.mid), avg(&|b| b.high));
    let centroid = avg(&|b| b.centroid_hz);
    let width = avg(&|b| b.width);
    let crest = sounding.iter().map(|b| b.crest_db as f64).sum::<f64>() / sounding.len() as f64;
    let level = 10.0 * (tot / sounding.len() as f64).log10();
    let mut out = Vec::new();
    if low >= 0.6 && centroid < 200.0 {
        out.push("sub");
    }
    if low >= 0.35 {
        out.push("low");
    }
    if mid >= 0.6 {
        out.push("midrange");
    }
    if high >= 0.3 || centroid > 3500.0 {
        out.push("bright");
    } else if centroid < 400.0 && low < 0.35 {
        out.push("dark");
    }
    if crest >= 18.0 {
        out.push("percussive");
    } else if crest >= 12.0 {
        out.push("punchy");
    } else if crest < 9.0 {
        out.push("sustained");
    }
    if width >= 0.3 {
        out.push("wide");
    } else if width >= 0.08 {
        out.push("stereo");
    } else if width < 0.03 {
        out.push("mono");
    }
    let rel = level - loudest_db as f64;
    if rel > -6.0 {
        out.push("loud");
    } else if rel < -24.0 {
        out.push("quiet");
    }
    out
}

fn bars_of(stats: &[BarStats], a: u32, b: u32) -> Vec<BarStats> {
    stats.get(a as usize..(b as usize).min(stats.len())).map(<[BarStats]>::to_vec).unwrap_or_default()
}

/// The session's parts as entities, with the words each is observed by.
pub fn entities(session: &Session, arr: &Arrangement) -> Vec<Entity> {
    let bar = session.bar_frames();
    // a start a sample before a bar line belongs to that bar
    let to_bar = |f: u64| (f as f64 / bar + 1e-3).floor() as u32;
    let to_bar_end = |f: u64| (f as f64 / bar).ceil() as u32;
    let stats: HashMap<&str, &Vec<BarStats>> = arr.stems.iter().map(|(id, s)| (id.as_str(), s)).collect();
    let loudest = arr.stems.iter().flat_map(|(_, s)| s.iter().map(|b| b.rms_db)).fold(-150f32, f32::max);
    let ref_loudest = arr.reference.iter().map(|b| b.rms_db).fold(-150f32, f32::max);
    let sections_over = |a: u32, b: u32| -> Vec<&super::session::Section> {
        session.sections.iter().filter(|s| s.start_bar < b && a < s.end_bar).collect()
    };
    let repeat_at = |b: u32| arr.repeats.iter().find(|r| b >= r.record_bars.0 && b < r.record_bars.1);
    let song_bars = arr.song_bars.max(1);
    let mut out = Vec::new();
    let mut seen_clip: HashMap<(String, u32), u32> = HashMap::new();

    for b in &session.buses {
        let members: Vec<&str> = session.tracks.iter().filter(|t| t.bus == b.id).map(|t| t.name.as_str()).collect();
        let mut words = vec!["bus".to_string(), b.id.clone(), "group".into()];
        words.extend(members.iter().flat_map(|m| tokens(m)));
        out.push(Entity {
            id: format!("bus:{}", b.id),
            kind: "bus".into(),
            label: format!("{} bus", b.name),
            track: None,
            bus: Some(b.id.clone()),
            start_bar: 0,
            end_bar: song_bars,
            words,
            values: Vec::new(),
            deposits: Vec::new(),
        });
    }

    for s in &session.sections {
        let mut words = vec!["section".to_string(), s.kind.clone(), s.source.clone()];
        words.extend(tokens(&s.name));
        let playing: Vec<&super::session::Track> = session
            .tracks
            .iter()
            .filter(|t| t.placed().iter().any(|c| to_bar(c.start) < s.end_bar && s.start_bar < to_bar_end(c.end())))
            .collect();
        let buses: BTreeSet<&str> = playing.iter().map(|t| t.bus.as_str()).collect();
        words.extend(buses.iter().map(|b| b.to_string()));
        if !buses.contains("drums") {
            words.push("drumless".into());
        }
        if !buses.contains("bass") {
            words.push("bassless".into());
        }
        let ord = session.sections.iter().filter(|x| x.kind == s.kind && x.start_bar < s.start_bar).count();
        words.push(["first", "second", "third", "fourth", "fifth"].get(ord).unwrap_or(&"later").to_string());
        if session.sections.iter().filter(|x| x.kind == s.kind).all(|x| x.start_bar <= s.start_bar) {
            words.push("last".into());
        }
        let rbars = bars_of(&arr.reference, s.start_bar, s.end_bar);
        if !rbars.is_empty() {
            words.extend(describe(&rbars, ref_loudest).iter().map(|w| w.to_string()));
        }
        if let Some(r) = repeat_at(s.start_bar) {
            words.push("repeat".into());
            words.push(format!("bars{}", r.source_bars.0));
        }
        out.push(Entity {
            id: format!("section:{}", s.id),
            kind: "section".into(),
            label: s.name.clone(),
            track: None,
            bus: None,
            start_bar: s.start_bar,
            end_bar: s.end_bar,
            words,
            values: Vec::new(),
            deposits: Vec::new(),
        });
    }

    for t in &session.tracks {
        let placed = t.placed();
        let st = stats.get(t.id.as_str()).copied();
        let active: u32 = placed.iter().map(|c| to_bar_end(c.end()) - to_bar(c.start)).sum();
        let mut words = vec!["track".to_string(), t.bus.clone(), t.role.clone()];
        words.extend(tokens(&t.name));
        if let Some(st) = st {
            words.extend(describe(st, loudest).iter().map(|w| w.to_string()));
        }
        let share = active as f64 / song_bars as f64;
        if share >= 0.6 {
            words.push("constant".into());
        } else if share <= 0.1 {
            words.push("sparse".into());
        }
        if placed.len() == 1 && active <= 2 {
            words.push("oneshot".into());
        }
        let a = placed.first().map_or(0, |c| to_bar(c.start));
        let b = placed.iter().map(|c| to_bar_end(c.end())).max().unwrap_or(0);
        let mut secs: Vec<String> = Vec::new();
        for c in &placed {
            for s in sections_over(to_bar(c.start), to_bar_end(c.end())) {
                if !secs.contains(&s.name) {
                    secs.push(s.name.clone());
                }
            }
        }
        out.push(Entity {
            id: format!("track:{}", t.id),
            kind: "track".into(),
            label: t.name.clone(),
            track: Some(t.id.clone()),
            bus: Some(t.bus.clone()),
            start_bar: a,
            end_bar: b,
            words: words.into_iter().chain(secs.iter().flat_map(|s| tokens(s))).collect(),
            values: Vec::new(),
            deposits: Vec::new(),
        });
        if t.clips.is_empty() {
            continue;
        }
        let n = placed.len();
        for (k, c) in placed.iter().enumerate() {
            let (ca, cb) = (to_bar(c.start), to_bar_end(c.end()).max(to_bar(c.start) + 1));
            let mut words = vec!["clip".to_string(), t.bus.clone(), t.role.clone()];
            words.extend(tokens(&t.name));
            if let Some(st) = st {
                // a repeat plays the source bars' sound
                let src_bar = to_bar(c.source + t.offset);
                words.extend(describe(&bars_of(st, src_bar, src_bar + (cb - ca)), loudest).iter().map(|w| w.to_string()));
            }
            for s in sections_over(ca, cb) {
                words.push(s.kind.clone());
                words.extend(tokens(&s.name));
            }
            if k == 0 {
                words.push("first".into());
            }
            if k + 1 == n && n > 1 {
                words.push("last".into());
            }
            if cb - ca <= 1 {
                words.push("hit".into());
            }
            if let Some(r) = repeat_at(ca) {
                words.push("repeat".into());
                if r.undetermined.contains(&t.id) {
                    words.push("unconfirmed".into());
                }
            }
            let n = seen_clip.entry((t.id.clone(), ca)).or_insert(0);
            *n += 1;
            let id = if *n == 1 { format!("clip:{}@{}", t.id, ca) } else { format!("clip:{}@{}.{}", t.id, ca, n) };
            out.push(Entity {
                id,
                kind: "clip".into(),
                label: if cb <= ca + 1 { format!("{} · bar {}", t.name, ca + 1) } else { format!("{} · bars {}–{}", t.name, ca + 1, cb) },
                track: Some(t.id.clone()),
                bus: Some(t.bus.clone()),
                start_bar: ca,
                end_bar: cb,
                words,
                values: Vec::new(),
                deposits: Vec::new(),
            });
        }
    }
    for e in &mut out {
        let mut seen = BTreeSet::new();
        e.words.retain(|w| !w.is_empty() && seen.insert(w.clone()));
    }
    out
}

// ── deposits: the append-only record ──────────────────────────────────

pub fn deposits(project: &Path) -> Vec<Deposit> {
    std::fs::read_to_string(dir(project).join("deposits.jsonl"))
        .map(|t| t.lines().filter_map(|l| serde_json::from_str(l).ok()).collect())
        .unwrap_or_default()
}

/// Append a deposit. The record only advances: a retraction is another
/// deposit with source "retract".
pub fn deposit(project: &Path, entity: &str, words: &[String], source: &str) -> Result<Deposit, String> {
    let d = dir(project);
    std::fs::create_dir_all(&d).map_err(|e| e.to_string())?;
    let record = deposits(project).iter().map(|x| x.record).max().unwrap_or(0) + 1;
    let at = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let dep = Deposit { record, entity: entity.to_string(), words: words.to_vec(), source: source.into(), at };
    let mut line = serde_json::to_string(&dep).map_err(|e| e.to_string())?;
    line.push('\n');
    use std::io::Write;
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(d.join("deposits.jsonl"))
        .and_then(|mut f| f.write_all(line.as_bytes()))
        .map_err(|e| e.to_string())?;
    Ok(dep)
}

/// The words standing on each entity after every deposit and retraction.
fn standing(deps: &[Deposit]) -> HashMap<String, Vec<String>> {
    let mut out: HashMap<String, Vec<String>> = HashMap::new();
    for d in deps {
        let ws = out.entry(d.entity.clone()).or_default();
        for w in &d.words {
            let w = fold(&w.to_lowercase());
            if d.source == "retract" {
                ws.retain(|x| *x != w);
            } else if !ws.contains(&w) {
                ws.push(w);
            }
        }
    }
    out
}

// ── building the graph ────────────────────────────────────────────────

fn file_of(id: &str) -> String {
    let (kind, rest) = id.split_once(':').unwrap_or(("other", id));
    format!("{kind}/{}.md", rest.replace(['/', '\\', ':'], "_"))
}

fn document(e: &Entity, session: &Session) -> String {
    let kind_line = match e.kind.as_str() {
        "bus" => "A bus: a group the tracks feed.".to_string(),
        "section" => format!("A section of the song, a {}.", e.words.get(1).cloned().unwrap_or_default()),
        "track" => format!("A track on the {} bus.", e.bus.clone().unwrap_or_default()),
        _ => format!("A clip of a track on the {} bus.", e.bus.clone().unwrap_or_default()),
    };
    // positions are identifiers, not observations: the title is the name
    let name = e.label.split(" · ").next().unwrap_or(&e.label);
    let mut doc = format!("# {name}\n\n{kind_line}\n\n");
    // the sections it plays in, as headings
    for s in session.sections.iter().filter(|s| s.start_bar < e.end_bar && e.start_bar < s.end_bar) {
        if e.kind != "section" && e.kind != "bus" {
            doc.push_str(&format!("## {}\n\n", s.name));
        }
    }
    doc.push_str("## words\n\n");
    doc.push_str(&e.words.join(" "));
    doc.push('\n');
    if !e.deposits.is_empty() {
        doc.push_str("\n## called\n\n");
        doc.push_str(&e.deposits.join(" "));
        doc.push('\n');
    }
    doc
}

/// Where the okgg binary is: on PATH, in Cargo's bin folder, or beside us.
pub fn okgg_binary() -> Option<PathBuf> {
    let exe = if cfg!(windows) { "okgg.exe" } else { "okgg" };
    let mut dirs: Vec<PathBuf> = std::env::var_os("PATH").map(|p| std::env::split_paths(&p).collect()).unwrap_or_default();
    if let Some(h) = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")) {
        dirs.push(PathBuf::from(h).join(".cargo").join("bin"));
    }
    if let Ok(me) = std::env::current_exe() {
        if let Some(d) = me.parent() {
            dirs.push(d.to_path_buf());
        }
    }
    dirs.into_iter().map(|d| d.join(exe)).find(|p| p.is_file())
}

/// Build the knowledge graph and its concepts for a project.
pub fn build(project: &Path, session: &Session, arr: &Arrangement) -> Graph {
    let started = std::time::Instant::now();
    let deps = deposits(project);
    let words = standing(&deps);
    let mut ents = entities(session, arr);
    for e in &mut ents {
        if let Some(w) = words.get(&e.id) {
            e.deposits = w.clone();
        }
    }
    let root = dir(project);
    let corpus = root.join("corpus");
    let _ = std::fs::remove_dir_all(&corpus);
    let mut by_file: HashMap<String, usize> = HashMap::new();
    for (i, e) in ents.iter().enumerate() {
        let f = file_of(&e.id);
        let p = corpus.join(&f);
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = std::fs::write(&p, document(e, session));
        by_file.insert(f, i);
    }
    let mut g = Graph { entities: ents, ..Default::default() };
    g.stats.entities = g.entities.len();
    g.stats.record = deps.iter().map(|d| d.record).max().unwrap_or(0);
    let Some(bin) = okgg_binary() else {
        g.note = Some("okgg was not found (on PATH, in ~/.cargo/bin, or beside the studio), so the graph has the entities and their words but no witnessed values or concepts".into());
        g.stats.seconds = started.elapsed().as_secs_f64();
        return g;
    };
    let out = root.join("okgg");
    let mut cmd = std::process::Command::new(&bin);
    cmd.arg("run")
        .arg(&corpus)
        .args(["--generator", "lexical", "--ext", "md", "--budget", "400", "--max-entities", "5000"])
        .arg("--out")
        .arg(&out)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // no console window
    }
    match cmd.output() {
        Ok(o) if o.status.success() => {}
        Ok(o) => {
            g.note = Some(format!("okgg failed: {}", String::from_utf8_lossy(&o.stderr).lines().last().unwrap_or("")));
            return g;
        }
        Err(e) => {
            g.note = Some(format!("okgg could not be started: {e}"));
            return g;
        }
    }
    let report: serde_json::Value = match std::fs::read(out.join("report.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()) {
        Some(r) => r,
        None => {
            g.note = Some("okgg ran but its report.json could not be read".into());
            return g;
        }
    };
    let id_by_file: Vec<(String, String)> = by_file.iter().map(|(f, &i)| (f.clone(), g.entities[i].id.clone())).collect();
    let key_to_id = |key: &str| -> Option<String> {
        let k = key.replace('\\', "/");
        id_by_file.iter().find(|(f, _)| k.ends_with(f.as_str())).map(|(_, id)| id.clone())
    };
    let num = |k: &str| report[k].as_f64().unwrap_or(0.0);
    g.stats.pairs = num("pairs") as usize;
    g.stats.value = num("value");
    g.stats.certified = num("certified") as usize;
    g.stats.open = num("open") as usize;
    g.stats.indiscernible = num("indiscernible") as usize;
    g.stats.generator = report["generator"].as_str().unwrap_or("lexical").into();
    let mut vid_of: HashMap<String, String> = HashMap::new();
    for f in report["facets"].as_array().into_iter().flatten() {
        let facet = f["property"].as_str().unwrap_or("").to_string();
        for v in f["values"].as_array().into_iter().flatten() {
            let vid = v["vid"].as_str().or(v["id"].as_str()).unwrap_or("").to_string();
            vid_of.insert(v["id"].as_str().unwrap_or("").to_string(), vid.clone());
            g.values.push(Value {
                vid,
                facet: facet.clone(),
                name: v["name"].as_str().unwrap_or("").into(),
                cues: v["cues"].as_array().into_iter().flatten().filter_map(|c| c.as_str().map(str::to_string)).collect(),
                carriers: v["carriers"].as_u64().unwrap_or(0) as usize,
            });
        }
    }
    g.stats.facets = report["facets"].as_array().map_or(0, Vec::len);
    let mut carries: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for t in report["triples"].as_array().into_iter().flatten() {
        let Some(id) = t["entity"].as_str().and_then(key_to_id) else { continue };
        let vid = t["vid"].as_str().filter(|v| !v.is_empty()).map(str::to_string).or_else(|| vid_of.get(t["value_id"].as_str().unwrap_or("")).cloned());
        if let Some(v) = vid {
            carries.entry(id).or_default().insert(v);
        }
        g.stats.triples += 1;
    }
    for e in &mut g.entities {
        if let Some(v) = carries.remove(&e.id) {
            e.values = v.into_iter().collect();
        }
    }
    for c in report["concepts"].as_array().into_iter().flatten() {
        g.concepts.push(Concept {
            id: c["id"].as_str().unwrap_or("").into(),
            names: c["names"].as_array().into_iter().flatten().filter_map(|n| n.as_str().map(str::to_string)).collect(),
            extension: c["extension"].as_array().into_iter().flatten().filter_map(|k| k.as_str().and_then(key_to_id)).collect(),
            broader: c["broader"].as_array().into_iter().flatten().filter_map(|n| n.as_str().map(str::to_string)).collect(),
        });
    }
    g.cells = report["cells"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|c| c.as_array().into_iter().flatten().filter_map(|k| k.as_str().and_then(key_to_id)).collect::<Vec<_>>())
        .filter(|c| c.len() > 1)
        .collect();
    g.stats.cells = g.cells.len();
    g.stats.seconds = started.elapsed().as_secs_f64();
    g
}

pub fn save(project: &Path, g: &Graph) -> Result<(), String> {
    let d = dir(project);
    std::fs::create_dir_all(&d).map_err(|e| e.to_string())?;
    std::fs::write(d.join("graph.json"), serde_json::to_vec(g).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
}

pub fn load(project: &Path) -> Option<Graph> {
    serde_json::from_slice(&std::fs::read(dir(project).join("graph.json")).ok()?).ok()
}

// ── resolution: the directional determination ─────────────────────────

/// What the user is pointing at in the DAW.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Pointer {
    /// Seconds from the session origin.
    #[serde(default)]
    pub start: Option<f64>,
    #[serde(default)]
    pub end: Option<f64>,
    /// Track ids whose lanes are selected.
    #[serde(default)]
    pub tracks: Vec<String>,
    /// Entity ids clicked directly.
    #[serde(default)]
    pub entities: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Probe {
    pub name: String,
    pub invoked: bool,
    /// Entity ids the probe reached, best first.
    pub reached: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Determination {
    /// "convergent": one class reached by every probe that reached anything;
    /// "contested": the probes reach classes that do not meet (decline);
    /// "empty": no probe reached anything.
    pub state: String,
    /// The class, most specific first (convergent only).
    pub class: Vec<String>,
    /// The classes found, one per probe that reached anything (contested).
    pub classes: Vec<Vec<String>>,
    pub probes: Vec<Probe>,
    /// Words deposited onto the class, and the record after it.
    pub deposited: Vec<String>,
    pub record: u64,
}

/// Drop every reached entity that contains another reached one: a track
/// whose clips were reached, a bus whose tracks or clips were.
fn innermost(ids: Vec<String>, by_id: &HashMap<&str, &Entity>) -> Vec<String> {
    let ents: Vec<&Entity> = ids.iter().filter_map(|id| by_id.get(id.as_str()).copied()).collect();
    ids.into_iter()
        .filter(|id| {
            let Some(x) = by_id.get(id.as_str()) else { return false };
            !ents.iter().any(|y| y.id != x.id && specificity(&y.kind) < specificity(&x.kind) && meets(y, x))
        })
        .collect()
}

fn specificity(kind: &str) -> u8 {
    match kind {
        "clip" => 0,
        "track" => 1,
        "section" => 2,
        _ => 3,
    }
}

/// Does `e` lie within, or cover, the region of `x`? Regions are a track (or
/// any track, for sections and buses) by a span of bars.
fn meets(e: &Entity, x: &Entity) -> bool {
    if e.id == x.id {
        return true;
    }
    let time = e.start_bar < x.end_bar && x.start_bar < e.end_bar;
    let lane = match (&e.track, &x.track) {
        (Some(a), Some(b)) => a == b,
        _ => true,
    };
    let bus = match (&e.bus, &x.bus, x.kind.as_str()) {
        (Some(a), Some(b), "bus") => a == b,
        _ => true,
    };
    time && lane && bus
}

/// Bars a phrase names: "bar 66", "bars 66-80", "at 1:30", "90 s".
fn temporal(text: &str, bar_seconds: f64) -> Option<(u32, u32)> {
    let t = text.to_lowercase();
    let words: Vec<&str> = t.split(|c: char| c.is_whitespace() || c == ',').filter(|w| !w.is_empty()).collect();
    for (i, w) in words.iter().enumerate() {
        if *w == "bar" || *w == "bars" {
            if let Some(n) = words.get(i + 1) {
                let parts: Vec<&str> = n.split(['-', '–']).collect();
                let a: Option<u32> = parts.first().and_then(|p| p.parse().ok());
                let b: Option<u32> = parts.get(1).and_then(|p| p.parse().ok()).or_else(|| {
                    (words.get(i + 2) == Some(&"to")).then(|| words.get(i + 3).and_then(|p| p.parse().ok())).flatten()
                });
                if let Some(a) = a {
                    // bars are counted from 1 by people, from 0 here
                    let a0 = a.saturating_sub(1);
                    return Some((a0, b.map_or(a0 + 1, |b| b.max(a))));
                }
            }
        }
        if let Some((m, s)) = w.split_once(':') {
            if let (Ok(m), Ok(s)) = (m.parse::<f64>(), s.trim_end_matches(|c: char| !c.is_ascii_digit()).parse::<f64>()) {
                let b = ((m * 60.0 + s) / bar_seconds).floor() as u32;
                return Some((b, b + 1));
            }
        }
    }
    None
}

/// Resolve words (and a pointer) to the entities they mean. `guess` is what
/// a language model proposed, as a probe like any other.
pub fn resolve(g: &Graph, session: &Session, words: &str, pointer: &Pointer, guess: &[String]) -> Determination {
    let bar_seconds = session.bar_frames() / session.sample_rate as f64;
    let by_id: HashMap<&str, &Entity> = g.entities.iter().map(|e| (e.id.as_str(), e)).collect();
    let value_words: HashMap<&str, Vec<String>> = g
        .values
        .iter()
        .map(|v| (v.vid.as_str(), tokens(&v.name).into_iter().chain(v.cues.iter().map(|c| fold(&c.to_lowercase()))).collect()))
        .collect();
    let q: Vec<String> = tokens(words);
    let ordinal = ["first", "second", "third", "fourth", "fifth", "last"];
    let lexical_q: Vec<&String> = q.iter().filter(|w| !w.chars().all(|c| c.is_ascii_digit()) && *w != "bar").collect();
    let mut probes = Vec::new();

    // what the pointer covers
    let mut point = Probe { name: "pointer".into(), invoked: false, reached: Vec::new() };
    if !pointer.entities.is_empty() || pointer.start.is_some() || !pointer.tracks.is_empty() {
        point.invoked = true;
        for id in &pointer.entities {
            if by_id.contains_key(id.as_str()) {
                point.reached.push(id.clone());
            }
        }
        if point.reached.is_empty() {
            let span = pointer.start.map(|s| {
                let e = pointer.end.unwrap_or(s).max(s);
                ((s / bar_seconds).floor() as u32, ((e / bar_seconds).floor() as u32 + 1))
            });
            for e in &g.entities {
                let lane_ok = pointer.tracks.is_empty() || e.track.as_ref().is_some_and(|t| pointer.tracks.contains(t));
                let time_ok = span.map_or(true, |(a, b)| e.start_bar < b && a < e.end_bar);
                let kind_ok = if pointer.tracks.is_empty() { e.kind == "section" || e.kind == "clip" } else { e.kind == "clip" || (e.kind == "track" && span.is_none()) };
                if lane_ok && time_ok && kind_ok {
                    point.reached.push(e.id.clone());
                }
            }
        }
    }
    probes.push(point);

    // what the words name
    const KINDS: [&str; 5] = ["intro", "build", "drop", "break", "outro"];
    let mut lex = Probe { name: "words".into(), invoked: !lexical_q.is_empty(), reached: Vec::new() };
    if lex.invoked {
        // (points, how much of its name the words cover, entity)
        let mut scored: Vec<(f64, f64, &Entity)> = Vec::new();
        for e in &g.entities {
            let label = name_tokens(&e.label);
            let vals: Vec<&String> = e.values.iter().flat_map(|v| value_words.get(v.as_str()).into_iter().flatten()).collect();
            let covered = if label.is_empty() { 0.0 } else { label.iter().filter(|x| q.contains(x)).count() as f64 / label.len() as f64 };
            let mut s = 0.0;
            for w in &lexical_q {
                if ordinal.contains(&w.as_str()) {
                    continue;
                }
                let hit = |x: &String| *x == **w || (w.len() >= 4 && x.starts_with(w.as_str())) || (x.len() >= 4 && w.starts_with(x.as_str()));
                if e.deposits.iter().any(hit) || label.iter().any(hit) {
                    s += 3.0;
                } else if vals.iter().any(|x| hit(x)) {
                    s += 2.0;
                } else if e.words.iter().any(hit) {
                    s += 1.0;
                }
            }
            if s > 0.0 {
                scored.push((s, covered, e));
            }
        }
        let top = scored.iter().map(|x| x.0).fold(0.0, f64::max);
        scored.retain(|x| x.0 >= top && top > 0.0);
        // a name the words cover completely beats one they only touch:
        // "sub bass" is Sub Bass before it is Sub Bass FAT HOOK
        if scored.iter().any(|x| x.1 >= 1.0) {
            scored.retain(|x| x.1 >= 1.0);
        }
        scored.sort_by_key(|x| specificity(&x.2.kind));
        lex.reached = scored.into_iter().map(|x| x.2.id.clone()).collect();
        // a section kind restricts the words to its bars; with an ordinal,
        // to one group of them ("the second drop": drop 2a, 2b, ...)
        if let Some(kind) = lexical_q.iter().find(|w| KINDS.contains(&w.as_str())) {
            let mut secs: Vec<&super::session::Section> = session.sections.iter().filter(|s| &s.kind == *kind).collect();
            secs.sort_by_key(|s| s.start_bar);
            let mut groups: Vec<Vec<&super::session::Section>> = Vec::new();
            for s in &secs {
                let base = s.name.trim_end_matches(|c: char| c.is_ascii_lowercase()).to_string();
                match groups.last_mut() {
                    Some(gr) if gr[0].name.trim_end_matches(|c: char| c.is_ascii_lowercase()) == base => gr.push(s),
                    _ => groups.push(vec![s]),
                }
            }
            let picked: Vec<&super::session::Section> = match lexical_q.iter().find_map(|w| ordinal.iter().position(|x| *x == w.as_str())) {
                Some(5) => groups.last().cloned().unwrap_or_default(),
                Some(o) => groups.get(o).cloned().unwrap_or_default(),
                None => secs.clone(),
            };
            if !picked.is_empty() {
                let ids: Vec<String> = picked.iter().map(|s| format!("section:{}", s.id)).collect();
                // the clips the words reach, directly or through their
                // track, inside the picked sections
                let tracks: Vec<String> = lex
                    .reached
                    .iter()
                    .filter_map(|id| by_id.get(id.as_str()).filter(|e| e.kind == "track").and_then(|e| e.track.clone()))
                    .collect();
                let within: Vec<String> = g
                    .entities
                    .iter()
                    .filter(|e| {
                        e.kind == "clip"
                            && (lex.reached.contains(&e.id) || e.track.as_ref().is_some_and(|t| tracks.contains(t)))
                            && ids.iter().any(|s| by_id.get(s.as_str()).is_some_and(|x| meets(e, x)))
                    })
                    .map(|e| e.id.clone())
                    .collect();
                lex.reached = if within.is_empty() { ids } else { within };
            }
        }
        lex.reached = innermost(lex.reached, &by_id);
    }
    probes.push(lex);

    // where in the song the words place it
    let mut when = Probe { name: "time".into(), invoked: false, reached: Vec::new() };
    if let Some((a, b)) = temporal(words, bar_seconds) {
        when.invoked = true;
        // the sections and the clips sounding at those bars
        when.reached = g
            .entities
            .iter()
            .filter(|e| (e.kind == "section" || e.kind == "clip") && e.start_bar < b && a < e.end_bar)
            .map(|e| e.id.clone())
            .collect();
    }
    probes.push(when);

    // what the model proposed
    let mut model = Probe { name: "model".into(), invoked: !guess.is_empty(), reached: Vec::new() };
    model.reached = guess.iter().filter(|id| by_id.contains_key(id.as_str())).cloned().collect();
    probes.push(model);

    let reached: Vec<&Probe> = probes.iter().filter(|p| !p.reached.is_empty()).collect();
    let mut det = Determination {
        state: "empty".into(),
        class: Vec::new(),
        classes: Vec::new(),
        probes: probes.clone(),
        deposited: Vec::new(),
        record: g.stats.record,
    };
    if reached.is_empty() {
        return det;
    }
    // the class: entities that meet what every reaching probe reached;
    // candidates come from the most specific probe outputs
    let mut cands: Vec<&Entity> = reached.iter().flat_map(|p| p.reached.iter()).filter_map(|id| by_id.get(id.as_str()).copied()).collect();
    // a clip under a reached track (or under a reached section, when some
    // probe reached a lane) is a candidate too; words that name only
    // sections resolve to the sections
    let lanes = reached.iter().any(|p| p.reached.iter().any(|id| by_id.get(id.as_str()).is_some_and(|e| e.kind == "clip" || e.kind == "track")));
    if lanes {
        let extra: Vec<&Entity> = g
            .entities
            .iter()
            .filter(|e| e.kind == "clip" && reached.iter().all(|p| p.reached.iter().any(|id| by_id.get(id.as_str()).is_some_and(|x| meets(e, x)))))
            .collect();
        cands.extend(extra);
    }
    let mut seen = BTreeSet::new();
    cands.retain(|e| seen.insert(e.id.clone()));
    let mut class: Vec<&Entity> = cands
        .into_iter()
        .filter(|e| reached.iter().all(|p| p.reached.iter().any(|id| by_id.get(id.as_str()).is_some_and(|x| meets(e, x)))))
        .collect();
    if class.is_empty() {
        det.state = "contested".into();
        det.classes = reached.iter().map(|p| p.reached.iter().take(8).cloned().collect()).collect();
        return det;
    }
    // keep the most specific kind reached
    let best = class.iter().map(|e| specificity(&e.kind)).min().unwrap_or(3);
    class.retain(|e| specificity(&e.kind) == best);
    class.sort_by_key(|e| (e.start_bar, e.label.clone()));
    det.state = "convergent".into();
    det.class = class.iter().map(|e| e.id.clone()).collect();
    det
}

/// Deposit the words of a convergent determination onto its class: the
/// words it does not already carry. Returns the deposited words.
pub fn deposit_resolution(project: &Path, g: &Graph, det: &mut Determination, words: &str) {
    if det.state != "convergent" || det.class.is_empty() || det.class.len() > 3 {
        return;
    }
    let q: Vec<String> = tokens(words).into_iter().filter(|w| !w.chars().all(|c| c.is_ascii_digit()) && w.len() > 2).collect();
    for id in &det.class {
        let Some(e) = g.entities.iter().find(|e| &e.id == id) else { continue };
        let new: Vec<String> = q.iter().filter(|w| !e.words.contains(w) && !e.deposits.contains(w) && !tokens(&e.label).contains(w)).cloned().collect();
        if new.is_empty() {
            continue;
        }
        if let Ok(d) = deposit(project, id, &new, "resolution") {
            det.record = d.record;
            for w in new {
                if !det.deposited.contains(&w) {
                    det.deposited.push(w);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ent(id: &str, kind: &str, track: Option<&str>, a: u32, b: u32, words: &[&str]) -> Entity {
        Entity {
            id: id.into(),
            kind: kind.into(),
            label: id.split([':', '@']).nth(1).unwrap_or(id).replace('-', " "),
            track: track.map(str::to_string),
            bus: None,
            start_bar: a,
            end_bar: b,
            words: words.iter().map(|w| w.to_string()).collect(),
            values: Vec::new(),
            deposits: Vec::new(),
        }
    }

    fn graph() -> (Graph, Session) {
        let g = Graph {
            entities: vec![
                ent("section:drop-1", "section", None, 50, 66, &["drop", "first"]),
                ent("section:break-1", "section", None, 66, 80, &["break"]),
                ent("section:drop-2", "section", None, 80, 96, &["drop", "second"]),
                ent("track:sub-bass", "track", Some("sub-bass"), 50, 96, &["bass", "sub", "low"]),
                ent("clip:sub-bass@50", "clip", Some("sub-bass"), 50, 66, &["bass", "sub", "drop"]),
                ent("clip:sub-bass@80", "clip", Some("sub-bass"), 80, 96, &["bass", "sub", "drop"]),
                ent("track:djembe", "track", Some("djembe"), 66, 80, &["drums", "percussive"]),
                ent("clip:djembe@66", "clip", Some("djembe"), 66, 80, &["drums", "percussive"]),
            ],
            ..Default::default()
        };
        let s: Session = serde_json::from_value(serde_json::json!({
            "name": "t", "sample_rate": 48000, "tempo": 120.0, "tracks": [], "buses": [],
            "master": {}, "sections": [
                {"id": "drop-1", "name": "drop 1", "kind": "drop", "start_bar": 50, "end_bar": 66},
                {"id": "break-1", "name": "break 1", "kind": "break", "start_bar": 66, "end_bar": 80},
                {"id": "drop-2", "name": "drop 2", "kind": "drop", "start_bar": 80, "end_bar": 96}
            ]
        }))
        .unwrap();
        (g, s)
    }

    #[test]
    fn words_and_an_ordinal_converge_on_one_clip() {
        let (g, s) = graph();
        let d = resolve(&g, &s, "the sub bass in the second drop", &Pointer::default(), &[]);
        assert_eq!(d.state, "convergent", "{d:?}");
        assert_eq!(d.class, vec!["clip:sub-bass@80"]);
    }

    #[test]
    fn a_pointer_and_words_that_disagree_decline() {
        let (g, s) = graph();
        // pointing at the djembe while naming the sub bass
        let p = Pointer { entities: vec!["clip:djembe@66".into()], ..Default::default() };
        let d = resolve(&g, &s, "the sub bass", &p, &[]);
        assert_eq!(d.state, "contested", "{d:?}");
        assert_eq!(d.classes.len(), 2);
        assert!(d.class.is_empty());
    }

    #[test]
    fn a_pointer_alone_resolves_and_bars_place_words() {
        let (g, s) = graph();
        // 2 s bars at 120 BPM: 100 s is bar 50
        let p = Pointer { start: Some(101.0), end: Some(103.0), tracks: vec!["sub-bass".into()], ..Default::default() };
        let d = resolve(&g, &s, "this", &p, &[]);
        assert_eq!(d.class, vec!["clip:sub-bass@50"], "{d:?}");
        let d = resolve(&g, &s, "the bass at bar 85", &Pointer::default(), &[]);
        assert_eq!(d.class, vec!["clip:sub-bass@80"], "{d:?}");
    }

    #[test]
    fn deposits_only_advance() {
        let dir = std::env::temp_dir().join("hk_tags_test");
        let _ = std::fs::remove_dir_all(&dir);
        let a = deposit(&dir, "clip:sub-bass@80", &["wobble".into()], "user").unwrap();
        let b = deposit(&dir, "clip:sub-bass@80", &["wobble".into()], "retract").unwrap();
        assert!(b.record > a.record);
        assert!(standing(&deposits(&dir)).get("clip:sub-bass@80").unwrap().is_empty());
    }
}
