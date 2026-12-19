//! The sample library's endpoints (`daw/library.rs` holds the rules).
//!
//! The library belongs to the studio's home, so it works with no project
//! open. Audio is served from the user's own folders, by id, and only from
//! inside a root.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::extract::{Query, Request, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::json;

use super::{denied, err, ok, serve_file, App};
use crate::daw::library::{self as lib, Index, Settings};

pub fn routes() -> Router<Arc<App>> {
    Router::new()
        .route("/api/app/library", get(library_get))
        .route("/api/app/library/roots", post(library_roots))
        .route("/api/app/library/scan", post(library_scan))
        .route("/api/app/library/quick", post(library_quick))
        .route("/api/app/library/tag", post(library_tag))
        .route("/api/app/library/find", post(library_find))
        .route("/media/library", get(media_library))
}

macro_rules! guard {
    ($app:expr, $headers:expr) => {
        if !ok(&$app, &$headers, None) {
            return denied();
        }
    };
}

/// One scan at a time.
static SCANNING: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn scan_now(home: &Path) -> Result<Index, String> {
    let _g = SCANNING.lock().unwrap_or_else(|e| e.into_inner());
    lib::scan(home)
}

fn view(home: &Path, index: &Index) -> serde_json::Value {
    let settings = lib::load_settings(home);
    let tags: BTreeMap<String, BTreeSet<String>> = lib::tags(home);
    json!({
        "roots": settings.roots,
        "root_names": lib::root_names(&settings.roots),
        "quick": settings.quick,
        "items": index.items,
        "unreadable": index.unreadable,
        "tags": tags,
    })
}

async fn current(app: &App) -> Result<serde_json::Value, String> {
    let home = app.home.clone();
    tokio::task::spawn_blocking(move || {
        let settings = lib::load_settings(&home);
        let index = match lib::load_index(&home) {
            Some(i) => i,
            None if settings.roots.is_empty() => Index::default(),
            None => scan_now(&home)?,
        };
        Ok(view(&home, &index))
    })
    .await
    .map_err(|e| e.to_string())?
}

async fn library_get(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    guard!(app, headers);
    match current(&app).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn rescan(app: &App) -> Response {
    let home = app.home.clone();
    match tokio::task::spawn_blocking(move || scan_now(&home).map(|i| view(&home, &i))).await {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => err(StatusCode::INTERNAL_SERVER_ERROR, e),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct RootsBody {
    #[serde(default)]
    add: Option<String>,
    #[serde(default)]
    remove: Option<String>,
}

async fn library_roots(State(app): State<Arc<App>>, headers: HeaderMap, Json(b): Json<RootsBody>) -> Response {
    guard!(app, headers);
    let mut s: Settings = lib::load_settings(&app.home);
    if let Some(add) = b.add.as_deref().map(str::trim).filter(|a| !a.is_empty()) {
        let p = PathBuf::from(add);
        if !p.is_dir() {
            return err(StatusCode::UNPROCESSABLE_ENTITY, format!("{add} is not a folder here"));
        }
        let canon = p.canonicalize().map(|c| c.display().to_string().trim_start_matches(r"\\?\").to_string()).unwrap_or_else(|_| add.to_string());
        if s.roots.iter().any(|r| Path::new(r) == Path::new(&canon)) {
            return err(StatusCode::UNPROCESSABLE_ENTITY, format!("{canon} is already in the library"));
        }
        s.roots.push(canon);
    }
    if let Some(rm) = b.remove.as_deref() {
        s.roots.retain(|r| r != rm);
    }
    if let Err(e) = lib::save_settings(&app.home, &s) {
        return err(StatusCode::INTERNAL_SERVER_ERROR, e);
    }
    rescan(&app).await
}

async fn library_scan(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    guard!(app, headers);
    rescan(&app).await
}

#[derive(Deserialize)]
struct QuickBody {
    quick: Vec<String>,
}

async fn library_quick(State(app): State<Arc<App>>, headers: HeaderMap, Json(b): Json<QuickBody>) -> Response {
    guard!(app, headers);
    if b.quick.len() != 9 {
        return err(StatusCode::UNPROCESSABLE_ENTITY, "nine quick tags, one per key 1–9");
    }
    let mut quick = Vec::new();
    for q in &b.quick {
        match lib::tag_word(q) {
            Some(w) => quick.push(w),
            None => return err(StatusCode::UNPROCESSABLE_ENTITY, format!("{q:?} is not a tag: letters, digits and -")),
        }
    }
    let mut s = lib::load_settings(&app.home);
    s.quick = quick;
    match lib::save_settings(&app.home, &s) {
        Ok(()) => Json(json!({ "quick": s.quick })).into_response(),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

#[derive(Deserialize)]
struct TagChange {
    id: String,
    tag: String,
    on: bool,
}

#[derive(Deserialize)]
struct TagBody {
    changes: Vec<TagChange>,
    #[serde(default)]
    by: Option<String>,
}

async fn library_tag(State(app): State<Arc<App>>, headers: HeaderMap, Json(b): Json<TagBody>) -> Response {
    guard!(app, headers);
    let index = lib::load_index(&app.home).unwrap_or_default();
    let mut changes = Vec::new();
    for c in &b.changes {
        if !index.items.iter().any(|it| it.id == c.id) {
            return err(StatusCode::NOT_FOUND, format!("no sample {:?} in the library", c.id));
        }
        let Some(tag) = lib::tag_word(&c.tag) else {
            return err(StatusCode::UNPROCESSABLE_ENTITY, format!("{:?} is not a tag: letters, digits and -", c.tag));
        };
        changes.push((c.id.clone(), tag, c.on));
    }
    let by = match b.by.as_deref() {
        Some("assistant") => "assistant",
        _ => "you",
    };
    if let Err(e) = lib::deposit(&app.home, &changes, by) {
        return err(StatusCode::INTERNAL_SERVER_ERROR, e);
    }
    let tags = lib::tags(&app.home);
    let out: BTreeMap<&str, Vec<&String>> =
        b.changes.iter().map(|c| (c.id.as_str(), tags.get(&c.id).map(|t| t.iter().collect()).unwrap_or_default())).collect();
    Json(json!({ "tags": out })).into_response()
}

/// For the assistant: items matching a query, with the file's full path
/// (for `sample n = file "..."` lines) and their tags.
async fn library_find(State(app): State<Arc<App>>, headers: HeaderMap, Json(q): Json<lib::Query>) -> Response {
    guard!(app, headers);
    let home = app.home.clone();
    let r = tokio::task::spawn_blocking(move || {
        let settings = lib::load_settings(&home);
        let index = lib::load_index(&home).unwrap_or_default();
        let tags = lib::tags(&home);
        let found: Vec<serde_json::Value> = lib::find(&index, &tags, &q)
            .into_iter()
            .map(|it| {
                json!({
                    "id": it.id,
                    "file": lib::path_of(&settings, &it.id).map(|p| p.display().to_string()),
                    "kind": it.kind, "family": it.family, "part": it.part,
                    "tempo": it.tempo, "bars": it.bars,
                    "key": it.key.map(|k| k.word()),
                    "note": it.note.map(|n| format!("{}{}", lib::NOTE_NAMES[n as usize % 12], n as i32 / 12 - 1)),
                    "seconds": (it.seconds * 1000.0).round() / 1000.0,
                    "tags": tags.get(&it.id).map(|t| t.iter().cloned().collect::<Vec<_>>()).unwrap_or_default(),
                })
            })
            .collect();
        json!({
            "items": found,
            "library": index.items.len(),
            "tagged": tags.len(),
            "roots": settings.roots.len(),
        })
    })
    .await;
    match r {
        Ok(v) => Json(v).into_response(),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct MediaQuery {
    id: String,
    t: Option<String>,
}

/// A library file as the page can decode it: the file itself, or for AIFF
/// a WAV made once into `.cache/`.
async fn media_library(State(app): State<Arc<App>>, Query(q): Query<MediaQuery>, req: Request) -> Response {
    if !ok(&app, req.headers(), q.t.as_deref()) {
        return denied();
    }
    let settings = lib::load_settings(&app.home);
    let Some(path) = lib::path_of(&settings, &q.id) else { return err(StatusCode::NOT_FOUND, "no such sample in the library") };
    let aiff = path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("aif") || e.eq_ignore_ascii_case("aiff"));
    if !aiff {
        return serve_file(path, req).await;
    }
    let home = app.home.clone();
    let id = q.id.clone();
    let made = tokio::task::spawn_blocking(move || -> Result<PathBuf, String> {
        use sha2::Digest;
        let h = sha2::Sha256::digest(id.as_bytes());
        let name: String = h.iter().take(12).map(|b| format!("{b:02x}")).collect();
        let out = lib::dir(&home).join(".cache").join(format!("{name}.wav"));
        let newer = |a: &Path, b: &Path| -> bool {
            let m = |p: &Path| std::fs::metadata(p).and_then(|m| m.modified()).ok();
            matches!((m(a), m(b)), (Some(x), Some(y)) if x >= y)
        };
        if out.is_file() && newer(&out, &path) {
            return Ok(out);
        }
        let (audio, rate, _) = crate::daw::examples::decode(&path)?;
        std::fs::create_dir_all(out.parent().unwrap()).map_err(|e| e.to_string())?;
        crate::daw::edit::write_wav(&out, &audio, rate)?;
        Ok(out)
    })
    .await;
    match made {
        Ok(Ok(p)) => serve_file(p, req).await,
        Ok(Err(e)) => err(StatusCode::UNPROCESSABLE_ENTITY, e),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}
