//! The studio's own DAW: sessions built from stems, rendered offline.
//!
//! A project is a folder:
//!
//! ```text
//! <project>/
//!   session.json        the mix, as data (session.rs)
//!   sangoma/            targets; constructs bind to master, buses, tracks
//!   mishima/            searches over the record
//!   bounces/rNNNN/      one folder per render: master.wav, frames.json, render.json
//!   .cache/             waveform overviews
//! ```
//!
//! Stems are referenced by path and never copied.

pub mod arrange;
pub mod construct;
pub mod dsp;
pub mod edit;
pub mod examples;
pub mod import;
pub mod library;
pub mod links;
pub mod pad;
pub mod plan;
pub mod profile;
pub mod render;
pub mod session;
pub mod shape;
pub mod sketch;
pub mod tags;
pub mod targets;
pub mod tune;

use std::path::{Path, PathBuf};

pub use session::Session;

pub struct Project {
    pub name: String,
    pub dir: PathBuf,
    pub session: Session,
}

impl Project {
    pub fn session_path(dir: &Path) -> PathBuf {
        dir.join("session.json")
    }

    pub fn open(dir: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(Self::session_path(dir))
            .map_err(|e| format!("{}: {e}", Self::session_path(dir).display()))?;
        let session: Session =
            serde_json::from_str(&text).map_err(|e| format!("session.json: {e}"))?;
        Ok(Self {
            name: dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
            dir: dir.to_path_buf(),
            session,
        })
    }

    /// Write `session.json` atomically.
    pub fn save(&self) -> Result<(), String> {
        let path = Self::session_path(&self.dir);
        let tmp = path.with_extension("json.tmp");
        let body = serde_json::to_vec_pretty(&self.session).map_err(|e| e.to_string())?;
        std::fs::write(&tmp, body).map_err(|e| e.to_string())?;
        std::fs::rename(&tmp, &path).map_err(|e| e.to_string())
    }

    pub fn create(dir: &Path, session: Session) -> Result<Self, String> {
        for sub in ["sangoma", "mishima", "bounces"] {
            std::fs::create_dir_all(dir.join(sub)).map_err(|e| e.to_string())?;
        }
        let p = Self {
            name: dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
            dir: dir.to_path_buf(),
            session,
        };
        p.save()?;
        Ok(p)
    }

    pub fn bounces(&self) -> PathBuf {
        self.dir.join("bounces")
    }

    /// Render reports, newest first.
    pub fn renders(&self) -> Vec<render::RenderReport> {
        let mut out: Vec<render::RenderReport> = std::fs::read_dir(self.bounces())
            .map(|d| {
                d.flatten()
                    .filter_map(|e| std::fs::read(e.path().join("render.json")).ok())
                    .filter_map(|b| serde_json::from_slice(&b).ok())
                    .collect()
            })
            .unwrap_or_default();
        out.sort_by(|a: &render::RenderReport, b| b.revision.cmp(&a.revision));
        out
    }

    /// Delete the audio of all but the newest `keep` revisions, and the bus
    /// and track files of all but the newest `keep_parts`: each of those is a
    /// full-length WAV, so a render that kept its buses is eight masters' worth
    /// of disk. Reports and frame tables are kept: the record of a revision
    /// outlives its audio.
    pub fn prune(&self, keep: usize, keep_parts: usize) {
        prune_bounces(&self.bounces(), keep, keep_parts);
    }
}

/// See [`Project::prune`]: `bounces` holds one folder per revision (`r0001`, …);
/// other folders there (audition pairs and the like) are left alone.
pub fn prune_bounces(bounces: &Path, keep: usize, keep_parts: usize) {
    let is_rev = |p: &Path| {
        p.is_dir()
            && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                n.len() > 1 && n.starts_with('r') && n[1..].bytes().all(|b| b.is_ascii_digit())
            })
    };
    let mut revs: Vec<PathBuf> = std::fs::read_dir(bounces)
        .map(|d| d.flatten().map(|e| e.path()).filter(|p| is_rev(p)).collect())
        .unwrap_or_default();
    revs.sort();
    let n = revs.len();
    for (i, dir) in revs.into_iter().enumerate() {
        let age = n - 1 - i; // 0 = newest
        if age < keep_parts {
            continue;
        }
        let all = age >= keep;
        if let Ok(d) = std::fs::read_dir(&dir) {
            for f in d.flatten() {
                let path = f.path();
                let wav = path.extension().and_then(|e| e.to_str()) == Some("wav");
                let master = path.file_name().and_then(|n| n.to_str()) == Some("master.wav");
                if wav && (all || !master) {
                    let _ = std::fs::remove_file(path);
                }
            }
        }
    }
}

/// Project folders under `root`: every directory holding a session.json.
pub fn list_projects(root: &Path) -> Vec<String> {
    let mut out: Vec<String> = std::fs::read_dir(root)
        .map(|d| {
            d.flatten()
                .filter(|e| Project::session_path(&e.path()).is_file())
                .filter_map(|e| e.file_name().to_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    out.sort();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pruning_keeps_the_newest_parts_then_masters_then_only_reports() {
        let dir = std::env::temp_dir().join(format!("heihachi-prune-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for r in 1..=5 {
            let rev = dir.join(format!("r{r:04}"));
            std::fs::create_dir_all(&rev).unwrap();
            for f in ["master.wav", "bus-drums.wav", "render.json"] {
                std::fs::write(rev.join(f), b"x").unwrap();
            }
        }
        let other = dir.join("swing-preacher");
        std::fs::create_dir_all(&other).unwrap();
        std::fs::write(other.join("a.wav"), b"x").unwrap();
        prune_bounces(&dir, 3, 1);
        assert!(other.join("a.wav").exists(), "a folder that is not a revision is left alone");
        let has = |r: u32, f: &str| dir.join(format!("r{r:04}")).join(f).exists();
        // r0005 is the newest: everything; r0003-r0004 keep the master; r0001-r0002 keep only the report
        assert!(has(5, "master.wav") && has(5, "bus-drums.wav"));
        for r in [3, 4] {
            assert!(has(r, "master.wav") && !has(r, "bus-drums.wav"), "r{r}");
        }
        for r in [1, 2] {
            assert!(!has(r, "master.wav") && !has(r, "bus-drums.wav"), "r{r}");
        }
        assert!((1..=5).all(|r| has(r, "render.json")));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
