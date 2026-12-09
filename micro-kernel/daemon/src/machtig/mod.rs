//! machtig: live mixes of whole tracks.
//!
//! A set is a folder under the studio home:
//!
//! ```text
//! <home>/sets/<name>/
//!   set.json     its tracks: path, content hash, format, and the analysis
//!                (tempo and grid, key, markers; editable by hand)
//!   set.mix      the set itself, in the mix language (lang/mix.rs)
//!   bounces/     renders: rNNNN.wav and rNNNN.json
//! ```
//!
//! Tracks are referenced by path and never copied; each carries the
//! SHA-256 of its file, which is how other machines will name it when sets
//! are shared. The set renders at 44.1 kHz; a track at another rate is
//! converted as its deck reads it.

pub mod analysis;
pub mod live;
pub mod midi;
pub mod mixer;
pub mod plan;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use analysis::Analysis;
use plan::{SetView, SgnChain, Timeline, TrackView};

use crate::lang::{mix, CheckResult};

pub const SAMPLE_RATE: u32 = 44_100;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SetFile {
    pub name: String,
    pub sample_rate: u32,
    pub tracks: Vec<SetTrack>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SetTrack {
    /// A slug of the file name, unique in the set.
    pub id: String,
    /// The file name without its extension.
    pub name: String,
    /// Absolute path.
    pub file: String,
    /// SHA-256 of the file, hex.
    pub hash: String,
    pub frames: u64,
    pub sample_rate: u32,
    pub channels: u16,
    pub analysis: Option<Analysis>,
}

impl SetTrack {
    pub fn file_name(&self) -> String {
        Path::new(&self.file).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
    }
}

/// Decoded tracks, by hash: interleaved stereo and its rate.
pub type Decoded = Arc<(Vec<f32>, u32)>;

pub struct SetProject {
    pub name: String,
    pub dir: PathBuf,
    pub set: SetFile,
    cache: Mutex<HashMap<String, Decoded>>,
}

pub const STARTER: &str = "-- the set, in the mix language: decks play whole tracks
-- add tracks to the set, then: deck a = \"Track.wav\"
";

pub fn list_sets(root: &Path) -> Vec<String> {
    let mut out: Vec<String> = std::fs::read_dir(root)
        .map(|d| d.flatten().filter(|e| e.path().join("set.json").is_file()).filter_map(|e| e.file_name().to_str().map(str::to_string)).collect())
        .unwrap_or_default();
    out.sort();
    out
}

/// A set's name as a folder name: letters, digits, `-` and `_`.
pub fn valid_name(name: &str) -> bool {
    !name.is_empty() && name.len() <= 64 && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

impl SetProject {
    pub fn create(root: &Path, name: &str) -> Result<Self, String> {
        if !valid_name(name) {
            return Err(format!("{name:?}: a set's name is letters, digits, - and _"));
        }
        let dir = root.join(name);
        if dir.join("set.json").exists() {
            return Err(format!("there is already a set {name:?}"));
        }
        std::fs::create_dir_all(dir.join("bounces")).map_err(|e| e.to_string())?;
        let p = SetProject { name: name.into(), dir: dir.clone(), set: SetFile { name: name.into(), sample_rate: SAMPLE_RATE, tracks: Vec::new() }, cache: Default::default() };
        p.save()?;
        std::fs::write(p.mix_path(), format!("set \"{name}\"\n{STARTER}")).map_err(|e| e.to_string())?;
        Ok(p)
    }

    pub fn open(dir: &Path) -> Result<Self, String> {
        let path = dir.join("set.json");
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let set: SetFile = serde_json::from_str(&text).map_err(|e| format!("set.json: {e}"))?;
        Ok(SetProject { name: set.name.clone(), dir: dir.to_path_buf(), set, cache: Default::default() })
    }

    pub fn save(&self) -> Result<(), String> {
        let path = self.dir.join("set.json");
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec_pretty(&self.set).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        std::fs::rename(&tmp, &path).map_err(|e| e.to_string())
    }

    pub fn mix_path(&self) -> PathBuf {
        self.dir.join("set.mix")
    }

    pub fn source(&self) -> String {
        std::fs::read_to_string(self.mix_path()).unwrap_or_default()
    }

    /// The track's audio, decoded once per open set.
    pub fn decoded(&self, t: &SetTrack) -> Result<Decoded, String> {
        if let Some(d) = self.cache.lock().unwrap().get(&t.hash) {
            return Ok(Arc::clone(d));
        }
        let (audio, rate, _) = crate::daw::examples::decode(Path::new(&t.file))?;
        let d: Decoded = Arc::new((audio, rate));
        self.cache.lock().unwrap().insert(t.hash.clone(), Arc::clone(&d));
        Ok(d)
    }

    /// Check a program against this set.
    pub fn check(&self, source: &str) -> (CheckResult, Option<Timeline>) {
        let names: Vec<String> = self.set.tracks.iter().map(SetTrack::file_name).collect();
        let dir = self.dir.clone();
        let sangoma = move |file: &str| load_sgn(&dir, file);
        let view = SetView {
            sample_rate: self.set.sample_rate,
            tracks: self
                .set
                .tracks
                .iter()
                .zip(&names)
                .map(|(t, f)| TrackView { id: &t.id, name: &t.name, file_name: f, analysis: t.analysis.as_ref() })
                .collect(),
            sangoma: &sangoma,
        };
        mix::check(source, &view)
    }
}

/// Read a track's file for the set: its hash, format and analysis. Slow
/// (decoding and analysing a whole track takes a few seconds).
pub fn read_track(path: &Path, taken: &[String]) -> Result<(SetTrack, Decoded), String> {
    use sha2::Digest;
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let hash = format!("{:x}", sha2::Sha256::digest(&bytes));
    drop(bytes);
    let (audio, rate, channels) = crate::daw::examples::decode(path)?;
    let a = analysis::analyse(&audio, rate);
    let name = path.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "track".into());
    let base = crate::daw::session::slug(&name);
    let mut id = base.clone();
    let mut k = 2;
    while taken.contains(&id) {
        id = format!("{base}-{k}");
        k += 1;
    }
    let t = SetTrack {
        id,
        name,
        file: path.display().to_string(),
        hash,
        frames: (audio.len() / 2) as u64,
        sample_rate: rate,
        channels,
        analysis: Some(a),
    };
    Ok((t, Arc::new((audio, rate))))
}

impl SetProject {
    /// Add a track that [`read_track`] has read.
    pub fn add(&mut self, t: SetTrack, d: Decoded) -> Result<(), String> {
        if let Some(same) = self.set.tracks.iter().find(|x| x.hash == t.hash) {
            return Err(format!("the set already has this file, as {:?}", same.name));
        }
        self.cache.lock().unwrap().insert(t.hash.clone(), d);
        self.set.tracks.push(t);
        self.save()
    }
}

/// A `.sgn` file's first construct with operator stages, as a deck runs it:
/// its stages, and its `set` lines at bars after the construct's first bar
/// (its `bars A to B`, or bar 1).
pub fn load_sgn(dir: &Path, file: &str) -> Result<SgnChain, String> {
    let rel = Path::new(file);
    if rel.is_absolute() || rel.components().any(|c| matches!(c, std::path::Component::ParentDir)) {
        return Err("name a file inside the set's folder".into());
    }
    let path = dir.join(rel);
    let text = std::fs::read_to_string(&path).map_err(|_| "there is no such file in the set's folder".to_string())?;
    let prog = crate::lang::sangoma::parse(&text).map_err(|d| format!("line {}: {}", d.line, d.message))?;
    let c = prog
        .constructs
        .iter()
        .find(|c| c.stages.iter().any(|s| s.op.is_some()))
        .ok_or("it has no construct with an operator stage")?;
    let (specs, lines) = crate::daw::construct::stages_of(c)?;
    let first = c.bars.map_or(1.0, |b| b.0);
    Ok(SgnChain { specs, events: lines.into_iter().map(|(bar, e)| (bar - first, e)).collect() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_set_is_created_saved_and_opened() {
        let root = std::env::temp_dir().join(format!("heihachi-sets-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        assert!(SetProject::create(&root, "bad name").is_err());
        let p = SetProject::create(&root, "friday").unwrap();
        assert!(p.source().starts_with("set \"friday\""));
        assert!(SetProject::create(&root, "friday").is_err());
        assert_eq!(list_sets(&root), vec!["friday".to_string()]);
        let q = SetProject::open(&root.join("friday")).unwrap();
        assert_eq!(q.set.sample_rate, SAMPLE_RATE);
        let (r, _) = q.check(&q.source());
        assert!(r.accepted, "{:?}", r.diagnostics);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn sgn_files_stay_inside_the_set() {
        let dir = std::env::temp_dir();
        assert!(load_sgn(&dir, "../x.sgn").is_err());
        assert!(load_sgn(&dir, "C:/x.sgn").is_err() || cfg!(not(windows)));
    }
}
