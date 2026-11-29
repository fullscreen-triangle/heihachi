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
pub mod dsp;
pub mod examples;
pub mod import;
pub mod pad;
pub mod plan;
pub mod render;
pub mod session;
pub mod tags;
pub mod targets;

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

    /// Delete the audio of all but the newest `keep` revisions. Reports and
    /// frame tables are kept: the record of a revision outlives its audio.
    pub fn prune(&self, keep: usize) {
        let mut revs: Vec<PathBuf> = std::fs::read_dir(self.bounces())
            .map(|d| d.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect())
            .unwrap_or_default();
        revs.sort();
        let n = revs.len();
        for dir in revs.into_iter().take(n.saturating_sub(keep)) {
            if let Ok(d) = std::fs::read_dir(&dir) {
                for f in d.flatten() {
                    if f.path().extension().and_then(|e| e.to_str()) == Some("wav") {
                        let _ = std::fs::remove_file(f.path());
                    }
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
