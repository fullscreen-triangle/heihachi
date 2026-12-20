//! The sample library: folders of loops and one-shots the user listens
//! through quickly, tags, and hands to the assistant.
//!
//! It lives in the studio's home, not in a project: one library for every
//! project.
//!
//! ```text
//! <home>/library/
//!   library.json   the folders (roots) and the nine quick tags
//!   index.json     one item per audio file: what its name and folders say
//!   tags.jsonl     tag deposits, append-only: {at, id, tag, on, by}
//!   .cache/        audio the page cannot decode itself (AIFF), as WAV
//! ```
//!
//! An item's tempo and key come from its name first (`LOA_125_F_Bass.wav`,
//! `VINTAGE_BASS_06_A#0.wav`): the least that suffices. The audio is read
//! only when the name says nothing (see `tune.rs`). Its family (drums, bass,
//! synth…) and part (kick, snare, lead…) come from its folders, then from
//! the words of its name.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

pub const AUDIO: &[&str] = &["wav", "aif", "aiff", "flac", "mp3", "ogg", "m4a"];

/// The quick tags keys 1–9 toggle, until the user renames them.
pub const QUICK: [&str; 9] = ["keep", "punchy", "dark", "bright", "rolling", "intro", "drop", "break", "no"];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Settings {
    pub roots: Vec<String>,
    pub quick: Vec<String>,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { roots: Vec::new(), quick: QUICK.iter().map(|s| s.to_string()).collect() }
    }
}

/// A key as a name gives it: a root, and the mode if the name says.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct KeyName {
    /// Pitch class, C = 0.
    pub root: u8,
    /// `Some(true)` minor, `Some(false)` major, `None` the name does not say.
    pub minor: Option<bool>,
}

pub const NOTE_NAMES: [&str; 12] = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

impl KeyName {
    pub fn word(&self) -> String {
        let r = NOTE_NAMES[self.root as usize % 12];
        match self.minor {
            Some(true) => format!("{r} minor"),
            Some(false) => format!("{r} major"),
            None => r.to_string(),
        }
    }
}

/// What a file's name says about it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Named {
    pub tempo: Option<f64>,
    pub key: Option<KeyName>,
    /// A one-shot's note with its octave (MIDI number), e.g. `A#0` = 22.
    pub note: Option<u8>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Item {
    /// `<root name>/<path in the root>`, with `/`.
    pub id: String,
    pub root: usize,
    /// The file's name without its folders.
    pub name: String,
    /// Folders inside the root, with `/` (empty at the root).
    pub folder: String,
    /// `loop` or `one-shot`.
    pub kind: String,
    /// drums, bass, synth, keys, guitar, vocal, fx, other.
    pub family: String,
    /// kick, snare, hat, clap, top, full, perc, cymbal, lead, pad, chord… or empty.
    pub part: String,
    pub tempo: Option<f64>,
    /// Whole bars at that tempo, when the length agrees with it (within 4 %).
    pub bars: Option<f64>,
    pub key: Option<KeyName>,
    pub note: Option<u8>,
    pub seconds: f64,
    pub rate: u32,
    pub channels: u16,
    pub bytes: u64,
    pub modified: u64,
}

/// Raised when names or folders are read differently: the next scan reads
/// every file again instead of keeping its item.
pub const READING: u32 = 2;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Index {
    #[serde(default)]
    pub reading: u32,
    pub items: Vec<Item>,
    /// Files that could not be read, with why.
    #[serde(default)]
    pub unreadable: Vec<(String, String)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Deposit {
    pub at: String,
    pub id: String,
    pub tag: String,
    pub on: bool,
    pub by: String,
}

pub fn dir(home: &Path) -> PathBuf {
    home.join("library")
}

pub fn load_settings(home: &Path) -> Settings {
    std::fs::read(dir(home).join("library.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
}

pub fn save_settings(home: &Path, s: &Settings) -> Result<(), String> {
    std::fs::create_dir_all(dir(home)).map_err(|e| e.to_string())?;
    write_atomic(&dir(home).join("library.json"), &serde_json::to_vec_pretty(s).map_err(|e| e.to_string())?)
}

pub fn load_index(home: &Path) -> Option<Index> {
    std::fs::read(dir(home).join("index.json")).ok().and_then(|b| serde_json::from_slice(&b).ok())
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, bytes).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, path).map_err(|e| e.to_string())
}

/// The names the roots go by in ids: the folder's own name, made unique.
pub fn root_names(roots: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for r in roots {
        let base = Path::new(r).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "library".into());
        let mut name = base.clone();
        let mut n = 2;
        while out.contains(&name) {
            name = format!("{base}~{n}");
            n += 1;
        }
        out.push(name);
    }
    out
}

/// The file an id names, if it lies inside one of the roots.
pub fn path_of(settings: &Settings, id: &str) -> Option<PathBuf> {
    let names = root_names(&settings.roots);
    let (root, rel) = id.split_once('/')?;
    let i = names.iter().position(|n| n == root)?;
    if rel.split('/').any(|c| c == ".." || c.is_empty()) {
        return None;
    }
    let p = Path::new(&settings.roots[i]).join(rel);
    p.is_file().then_some(p)
}

// ── names ──────────────────────────────────────────────────────────────

fn pitch_class(letter: char, accidental: &str) -> Option<u8> {
    let base: i32 = match letter {
        'C' => 0,
        'D' => 2,
        'E' => 4,
        'F' => 5,
        'G' => 7,
        'A' => 9,
        'B' => 11,
        _ => return None,
    };
    let d = match accidental {
        "" => 0,
        "#" | "s" => 1,
        "b" => -1,
        _ => return None,
    };
    Some(((base + d).rem_euclid(12)) as u8)
}

/// `F`, `Gm`, `Amaj`, `Ebmin`, `C#m`, `F#minor`: a key word.
pub fn key_word(w: &str) -> Option<KeyName> {
    let mut chars = w.chars();
    let letter = chars.next()?;
    let rest: String = chars.collect();
    let (acc, mode) = if let Some(r) = rest.strip_prefix('#') {
        ("#", r)
    } else if let Some(r) = rest.strip_prefix('b') {
        ("b", r)
    } else {
        ("", rest.as_str())
    };
    let minor = match mode {
        "" => None,
        "m" | "min" | "minor" | "Min" | "Minor" => Some(true),
        "maj" | "major" | "Maj" | "Major" => Some(false),
        _ => return None,
    };
    Some(KeyName { root: pitch_class(letter, acc)?, minor })
}

/// `A#0`, `C2`, `F#2`, `Eb-1`: a note with its octave, as a MIDI number
/// (C4 = 60).
pub fn note_word(w: &str) -> Option<u8> {
    let mut chars = w.chars();
    let letter = chars.next()?;
    let rest: String = chars.collect();
    let (acc, oct) = if let Some(r) = rest.strip_prefix('#') {
        ("#", r)
    } else if let Some(r) = rest.strip_prefix('b') {
        ("b", r)
    } else {
        ("", rest.as_str())
    };
    if oct.is_empty() || oct.len() > 2 {
        return None;
    }
    let octave: i32 = oct.parse().ok()?;
    if !(-1..=8).contains(&octave) {
        return None;
    }
    let pc = pitch_class(letter, acc)? as i32;
    let m = (octave + 1) * 12 + pc;
    (0..=127).contains(&m).then_some(m as u8)
}

fn tempo_word(w: &str) -> Option<f64> {
    let lw = w.to_ascii_lowercase();
    let digits = lw.strip_suffix("bpm").or_else(|| lw.strip_prefix("bpm")).unwrap_or(&lw);
    if !(2..=6).contains(&digits.len()) || !digits.chars().all(|c| c.is_ascii_digit() || c == '.') {
        return None;
    }
    let t: f64 = digits.parse().ok()?;
    (60.0..=200.0).contains(&t).then_some(t)
}

/// What a file name (without extension) says: tempo, key, note.
pub fn read_name(stem: &str) -> Named {
    let words: Vec<&str> = stem.split(['_', '-', ' ', '.', '(', ')', '[', ']']).filter(|w| !w.is_empty()).collect();
    let mut named = Named::default();
    let mut after_tempo = None;
    for (i, w) in words.iter().enumerate() {
        if named.tempo.is_none() {
            if let Some(t) = tempo_word(w) {
                named.tempo = Some(t);
                after_tempo = Some(i + 1);
                continue;
            }
        }
    }
    // the key word right after the tempo is the surest; otherwise the first one
    let first_upper = |w: &&&str| w.chars().next().is_some_and(|c| c.is_ascii_uppercase());
    // `A_min`, `F_Major`: the mode as a word of its own after the key
    let mode_after = |i: usize| match words.get(i + 1).map(|w| w.to_ascii_lowercase()).as_deref() {
        Some("min" | "minor" | "m") => Some(true),
        Some("maj" | "major") => Some(false),
        _ => None,
    };
    let with_mode = |k: KeyName, i: usize| KeyName { minor: k.minor.or(mode_after(i)), ..k };
    if let Some(i) = after_tempo {
        if let Some(k) = words.get(i).filter(first_upper).and_then(|w| key_word(w)) {
            named.key = Some(with_mode(k, i));
        }
    }
    for (i, w) in words.iter().enumerate() {
        if !first_upper(&w) {
            continue;
        }
        if named.note.is_none() {
            if let Some(n) = note_word(w) {
                named.note = Some(n);
                if named.key.is_none() {
                    named.key = Some(KeyName { root: n % 12, minor: None });
                }
                continue;
            }
        }
        if named.key.is_none() {
            if let Some(k) = key_word(w) {
                named.key = Some(with_mode(k, i));
            }
        }
    }
    named
}

// ── folders ────────────────────────────────────────────────────────────

const PARTS: &[(&[&str], &str, &str)] = &[
    (&["kick", "kicks", "bd", "bassdrum"], "drums", "kick"),
    (&["snare", "snares", "sd", "rim", "rimshot"], "drums", "snare"),
    (&["hi hat", "hihat", "hi-hat", "hat", "hats", "hh", "open hat", "closed hat"], "drums", "hat"),
    (&["clap", "claps"], "drums", "clap"),
    (&["top", "tops", "top loop", "top loops"], "drums", "top"),
    (&["full drum loops", "full drums", "drum loop", "drum loops", "break", "breaks", "breakbeat", "breakbeats"], "drums", "full"),
    (&["percussion", "perc", "percs", "conga", "congas", "bongo", "shaker", "tom", "toms", "djembe"], "drums", "perc"),
    (&["cymbal", "cymbals", "crash", "ride"], "drums", "cymbal"),
    (&["drum", "drums"], "drums", ""),
    (&["808", "sub", "subs", "reese"], "bass", ""),
    (&["bass", "basses", "bassline"], "bass", ""),
    (&["lead", "leads"], "synth", "lead"),
    (&["pad", "pads"], "synth", "pad"),
    (&["chord", "chords", "stab", "stabs"], "synth", "chord"),
    (&["arp", "arps", "pluck", "plucks"], "synth", "pluck"),
    (&["synth", "synths"], "synth", ""),
    (&["keyboard", "keyboards", "keys", "rhodes", "organ", "piano", "pianos", "epiano"], "keys", ""),
    (&["guitar", "guitars", "gtr"], "guitar", ""),
    (&["vocal", "vocals", "vox", "voice", "chant", "acapella"], "vocal", ""),
    (&["effects", "effect", "fx", "sfx", "riser", "risers", "impact", "impacts", "sweep", "noise", "foley", "texture"], "fx", ""),
];

/// The families a sample can belong to, in the order the table names them.
pub fn families() -> Vec<&'static str> {
    let mut out: Vec<&'static str> = Vec::new();
    for (_, fam, _) in PARTS {
        if !out.contains(fam) {
            out.push(fam);
        }
    }
    out
}

/// The parts a sample can be, in the order the table names them.
pub fn parts() -> Vec<&'static str> {
    let mut out: Vec<&'static str> = Vec::new();
    for (_, _, part) in PARTS {
        if !part.is_empty() && !out.contains(part) {
            out.push(part);
        }
    }
    out
}

/// Family and part from the folders (deepest first), then the name's words.
pub fn classify(folders: &[String], stem: &str) -> (String, String) {
    let mut family = String::new();
    let mut part = String::new();
    let lower: Vec<String> = folders.iter().rev().map(|f| f.to_lowercase()).collect();
    let words: Vec<String> = stem.split(['_', '-', ' ', '.']).map(|w| w.to_lowercase()).collect();
    for group in [lower, words] {
        for w in &group {
            for (names, fam, p) in PARTS {
                if names.contains(&w.as_str()) {
                    if family.is_empty() {
                        family = fam.to_string();
                    }
                    if part.is_empty() && !p.is_empty() && *fam == family {
                        part = p.to_string();
                    }
                }
            }
        }
        if !family.is_empty() && !part.is_empty() {
            break;
        }
    }
    if family.is_empty() {
        family = "other".into();
    }
    (family, part)
}

fn kind_of(folders: &[String], seconds: f64, tempo: Option<f64>) -> String {
    for f in folders {
        let f = f.to_lowercase();
        if f == "loops" || f == "loop" || f.ends_with(" loops") {
            return "loop".into();
        }
        if ["one shots", "one-shots", "oneshots", "one shot", "one-shot", "hits", "shots"].contains(&f.as_str()) {
            return "one-shot".into();
        }
    }
    if tempo.is_some() && seconds >= 1.0 {
        "loop".into()
    } else {
        "one-shot".into()
    }
}

/// Whole bars at `tempo` that the length agrees with.
pub fn bars_of(seconds: f64, tempo: f64) -> Option<f64> {
    let b = seconds * tempo / 240.0;
    [0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 64.0]
        .into_iter()
        .find(|c| ((b - c) / c).abs() < 0.04)
}

// ── scanning ───────────────────────────────────────────────────────────

fn header(path: &Path) -> Result<(f64, u32, u16), String> {
    let is_wav = path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("wav"));
    if is_wav {
        if let Ok(r) = hound::WavReader::open(path) {
            let s = r.spec();
            return Ok((r.duration() as f64 / s.sample_rate.max(1) as f64, s.sample_rate, s.channels));
        }
    }
    use symphonia::core::codecs::CODEC_TYPE_NULL;
    use symphonia::core::formats::FormatOptions;
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;
    use symphonia::core::probe::Hint;
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let probed = symphonia::default::get_probe()
        .format(&hint, mss, &FormatOptions::default(), &MetadataOptions::default())
        .map_err(|e| format!("not a readable audio file: {e}"))?;
    let t = probed.format.tracks().iter().find(|t| t.codec_params.codec != CODEC_TYPE_NULL).ok_or("no audio track")?;
    let rate = t.codec_params.sample_rate.unwrap_or(44_100);
    let frames = t.codec_params.n_frames.unwrap_or(0);
    let ch = t.codec_params.channels.map_or(2, |c| c.count() as u16);
    Ok((frames as f64 / rate as f64, rate, ch))
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut entries: Vec<_> = rd.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        let p = e.path();
        let name = e.file_name();
        if name.to_string_lossy().starts_with('.') {
            continue;
        }
        if p.is_dir() {
            walk(&p, out);
        } else if p.extension().and_then(|x| x.to_str()).is_some_and(|x| AUDIO.iter().any(|a| x.eq_ignore_ascii_case(a))) {
            out.push(p);
        }
    }
}

fn item_of(root: usize, root_name: &str, root_dir: &Path, path: &Path, bytes: u64, modified: u64) -> Result<Item, String> {
    let rel = path.strip_prefix(root_dir).map_err(|e| e.to_string())?;
    let comps: Vec<String> = rel.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
    let (name, folders) = comps.split_last().ok_or("empty path")?;
    let stem = Path::new(name).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let (seconds, rate, channels) = header(path)?;
    let named = read_name(&stem);
    let (family, part) = classify(folders, &stem);
    let kind = kind_of(folders, seconds, named.tempo);
    let tempo = if kind == "loop" { named.tempo } else { None };
    let bars = tempo.and_then(|t| bars_of(seconds, t));
    Ok(Item {
        id: format!("{root_name}/{}", comps.join("/")),
        root,
        name: name.clone(),
        folder: folders.join("/"),
        kind,
        family,
        part,
        tempo,
        bars,
        key: named.key,
        note: named.note,
        seconds,
        rate,
        channels,
        bytes,
        modified,
    })
}

/// Walk every root and read each file's header and name. Files whose size
/// and modification time are as before keep their item without being read.
pub fn scan(home: &Path) -> Result<Index, String> {
    let settings = load_settings(home);
    let names = root_names(&settings.roots);
    let before: HashMap<String, Item> = load_index(home)
        .filter(|i| i.reading == READING)
        .map(|i| i.items.into_iter().map(|it| (it.id.clone(), it)).collect())
        .unwrap_or_default();
    let mut index = Index { reading: READING, ..Default::default() };
    for (ri, root) in settings.roots.iter().enumerate() {
        let root_dir = Path::new(root);
        let mut files = Vec::new();
        walk(root_dir, &mut files);
        for f in files {
            let meta = std::fs::metadata(&f).ok();
            let bytes = meta.as_ref().map_or(0, |m| m.len());
            let modified = meta
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_secs());
            let rel = f.strip_prefix(root_dir).map(|r| r.to_string_lossy().replace('\\', "/")).unwrap_or_default();
            let id = format!("{}/{rel}", names[ri]);
            if let Some(old) = before.get(&id).filter(|o| o.bytes == bytes && o.modified == modified && o.root == ri) {
                index.items.push(old.clone());
                continue;
            }
            match item_of(ri, &names[ri], root_dir, &f, bytes, modified) {
                Ok(it) => index.items.push(it),
                Err(e) => index.unreadable.push((id, e)),
            }
        }
    }
    std::fs::create_dir_all(dir(home)).map_err(|e| e.to_string())?;
    write_atomic(&dir(home).join("index.json"), &serde_json::to_vec(&index).map_err(|e| e.to_string())?)?;
    Ok(index)
}

// ── tags ───────────────────────────────────────────────────────────────

fn tags_path(home: &Path) -> PathBuf {
    dir(home).join("tags.jsonl")
}

pub fn deposits(home: &Path) -> Vec<Deposit> {
    std::fs::read_to_string(tags_path(home))
        .map(|t| t.lines().filter_map(|l| serde_json::from_str(l).ok()).collect())
        .unwrap_or_default()
}

/// Each item's tags now: the deposits folded in order.
pub fn tags(home: &Path) -> BTreeMap<String, BTreeSet<String>> {
    let mut out: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for d in deposits(home) {
        let set = out.entry(d.id).or_default();
        if d.on {
            set.insert(d.tag);
        } else {
            set.remove(&d.tag);
        }
    }
    out.retain(|_, s| !s.is_empty());
    out
}

/// A tag word: lower case, letters, digits and `-`.
pub fn tag_word(t: &str) -> Option<String> {
    let w: String = t.trim().to_lowercase().split_whitespace().collect::<Vec<_>>().join("-");
    (!w.is_empty() && w.len() <= 40 && w.chars().all(|c| c.is_alphanumeric() || c == '-')).then_some(w)
}

/// Append deposits. Each is `(id, tag, on)`.
pub fn deposit(home: &Path, changes: &[(String, String, bool)], by: &str) -> Result<(), String> {
    use std::io::Write;
    std::fs::create_dir_all(dir(home)).map_err(|e| e.to_string())?;
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(tags_path(home)).map_err(|e| e.to_string())?;
    let at = crate::daw::edit::now();
    for (id, tag, on) in changes {
        let d = Deposit { at: at.clone(), id: id.clone(), tag: tag.clone(), on: *on, by: by.to_string() };
        writeln!(f, "{}", serde_json::to_string(&d).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    }
    Ok(())
}

// ── finding ────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Query {
    /// Words matched against the name, folders, family and part (all must match).
    #[serde(default)]
    pub words: String,
    /// Every one of these tags.
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub family: Option<String>,
    #[serde(default)]
    pub part: Option<String>,
    #[serde(default)]
    pub kind: Option<String>,
    /// Near this tempo (±8 %, or half/double).
    #[serde(default)]
    pub tempo: Option<f64>,
    #[serde(default)]
    pub limit: Option<usize>,
}

pub fn find<'a>(index: &'a Index, tags: &BTreeMap<String, BTreeSet<String>>, q: &Query) -> Vec<&'a Item> {
    let words: Vec<String> = q.words.split_whitespace().map(|w| w.to_lowercase()).collect();
    let mut out: Vec<&Item> = index
        .items
        .iter()
        .filter(|it| {
            let hay = format!("{} {} {} {}", it.id, it.family, it.part, it.key.map(|k| k.word()).unwrap_or_default()).to_lowercase();
            let t = tags.get(&it.id);
            words.iter().all(|w| hay.contains(w.as_str()) || t.is_some_and(|t| t.contains(w)))
                && q.tags.iter().all(|w| t.is_some_and(|t| t.contains(w)))
                && q.family.as_deref().is_none_or(|f| it.family == f)
                && q.part.as_deref().is_none_or(|p| it.part == p)
                && q.kind.as_deref().is_none_or(|k| it.kind == k)
                && q.tempo.is_none_or(|want| {
                    it.tempo.is_some_and(|t| [t, t * 2.0, t / 2.0].iter().any(|x| (x / want - 1.0).abs() <= 0.08))
                })
        })
        .collect();
    // tagged items first, then by id
    out.sort_by_key(|it| (tags.get(&it.id).is_none(), it.id.clone()));
    out.truncate(q.limit.unwrap_or(40));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(root: &str, minor: Option<bool>) -> Option<KeyName> {
        Some(KeyName { root: NOTE_NAMES.iter().position(|n| *n == root).unwrap() as u8, minor })
    }

    #[test]
    fn names_say_tempo_key_and_note() {
        let n = read_name("LOA_125_F_Bass_Hatchet2");
        assert_eq!((n.tempo, n.key, n.note), (Some(125.0), key("F", None), None));
        let n = read_name("L46_75_Gm_Mellow_Vibes");
        assert_eq!((n.tempo, n.key), (Some(75.0), key("G", Some(true))));
        let n = read_name("LAN_75_Amaj_Loco_Syn_Bass");
        assert_eq!(n.key, key("A", Some(false)));
        let n = read_name("SFD_113_Fm_Delay_Moog_03");
        assert_eq!((n.tempo, n.key), (Some(113.0), key("F", Some(true))));
        let n = read_name("RW1_168_Bb_WolverineKicks");
        assert_eq!((n.tempo, n.key), (Some(168.0), key("A#", None)));
        let n = read_name("VINTAGE_BASS_TR_06_A#0");
        assert_eq!((n.tempo, n.note, n.key), (None, Some(22), key("A#", None)));
        let n = read_name("WMS_C2_CaveLead_Syn");
        assert_eq!(n.note, Some(36));
        let n = read_name("SFD_C#_Guitar_Wahs_Bass");
        assert_eq!(n.key, key("C#", None));
        let n = read_name("DWB_Clap_04");
        assert_eq!(n, Named::default(), "a two-digit index is not a tempo");
        let n = read_name("RW1_174_Mech_Hat");
        assert_eq!((n.tempo, n.key), (Some(174.0), None));
        let n = read_name("FUB_145_Fmaj_Keys1");
        assert_eq!(n.key, key("F", Some(false)));
        let n = read_name("SMO_140_F_Rhodes_23");
        assert_eq!(n.key, key("F", None));
        let n = read_name("ZA2_110_A_min_Hang_Bass_Drum_1");
        assert_eq!(n.key, key("A", Some(true)));
        assert_eq!(read_name("BM_Hat_08").key, None, "capitals are a label, not B major");
        assert_eq!(read_name("NL_SF_Remix_FM8 Flute Pad_dry").key, None);
        let n = read_name("Break 172bpm Ebm");
        assert_eq!((n.tempo, n.key), (Some(172.0), key("D#", Some(true))));
    }

    #[test]
    fn folders_say_family_and_part() {
        let f = |p: &str| p.split('/').map(str::to_string).collect::<Vec<_>>();
        assert_eq!(classify(&f("Loops/Drum and Bass/Drum/Hi Hat"), "RW1_174_Mech_Hat"), ("drums".into(), "hat".into()));
        assert_eq!(classify(&f("Loops/Disco and Funk/Drum/Full Drum Loops"), "x"), ("drums".into(), "full".into()));
        assert_eq!(classify(&f("One Shots/Trap/Synth/Lead"), "WMS_C2_CaveLead_Syn"), ("synth".into(), "lead".into()));
        assert_eq!(classify(&f("Loops/Bass Music/Keyboard"), "SMO_140_F_Rhodes_23"), ("keys".into(), "".into()));
        assert_eq!(classify(&f("Loops/Disco and Funk/Percussion"), "FOR_119_Conga"), ("drums".into(), "perc".into()));
        assert_eq!(classify(&[], "my_kick_03"), ("drums".into(), "kick".into()));
        assert_eq!(classify(&[], "thing"), ("other".into(), "".into()));
    }

    #[test]
    fn bars_agree_with_the_length_or_not_at_all() {
        assert_eq!(bars_of(240.0 / 174.0 * 4.0, 174.0), Some(4.0));
        assert_eq!(bars_of(240.0 / 125.0 * 2.0 * 1.02, 125.0), Some(2.0));
        assert_eq!(bars_of(240.0 / 125.0 * 2.6, 125.0), None);
    }

    #[test]
    fn a_scan_reads_names_and_tags_fold_in_order() {
        let home = std::env::temp_dir().join(format!("heihachi-lib-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&home);
        let root = home.join("Samples");
        let d = root.join("Loops/DnB/Drum/Full Drum Loops");
        std::fs::create_dir_all(&d).unwrap();
        let spec = hound::WavSpec { channels: 2, sample_rate: 44_100, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
        let frames = (44_100.0 * 240.0 / 174.0 * 2.0) as usize;
        let mut w = hound::WavWriter::create(d.join("RW1_174_Fm_Roller.wav"), spec).unwrap();
        for _ in 0..frames * 2 {
            w.write_sample(0i16).unwrap();
        }
        w.finalize().unwrap();
        std::fs::write(d.join("RW1_174_Fm_Roller.asd"), b"x").unwrap();
        save_settings(&home, &Settings { roots: vec![root.display().to_string()], ..Default::default() }).unwrap();
        let index = scan(&home).unwrap();
        assert_eq!(index.items.len(), 1, "only audio files are items");
        let it = &index.items[0];
        assert_eq!(it.id, "Samples/Loops/DnB/Drum/Full Drum Loops/RW1_174_Fm_Roller.wav");
        assert_eq!((it.kind.as_str(), it.family.as_str(), it.part.as_str()), ("loop", "drums", "full"));
        assert_eq!((it.tempo, it.bars), (Some(174.0), Some(2.0)));
        assert_eq!(it.key.map(|k| k.word()), Some("F minor".into()));
        assert!(path_of(&load_settings(&home), &it.id).is_some());
        assert!(path_of(&load_settings(&home), "Samples/../x.wav").is_none());

        deposit(&home, &[(it.id.clone(), "keep".into(), true), (it.id.clone(), "dark".into(), true)], "you").unwrap();
        deposit(&home, &[(it.id.clone(), "dark".into(), false)], "you").unwrap();
        let t = tags(&home);
        assert_eq!(t[&it.id].iter().cloned().collect::<Vec<_>>(), vec!["keep".to_string()]);
        assert_eq!(deposits(&home).len(), 3, "deposits are never rewritten");
        let q = Query { tags: vec!["keep".into()], family: Some("drums".into()), tempo: Some(87.0), ..Default::default() };
        assert_eq!(find(&index, &t, &q).len(), 1, "half tempo counts");
        let q = Query { words: "roller fm".into(), ..Default::default() };
        assert_eq!(find(&index, &t, &q).len(), 1);
        let _ = std::fs::remove_dir_all(&home);
    }
}
