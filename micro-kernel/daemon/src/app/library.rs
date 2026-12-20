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
use crate::daw::library::{self as lib, Index, Item, KeyName, Settings};
use crate::daw::tune::{self, Plan, Target};

pub fn routes() -> Router<Arc<App>> {
    Router::new()
        .route("/api/app/library", get(library_get))
        .route("/api/app/library/roots", post(library_roots))
        .route("/api/app/library/scan", post(library_scan))
        .route("/api/app/library/quick", post(library_quick))
        .route("/api/app/library/tag", post(library_tag))
        .route("/api/app/library/find", post(library_find))
        .route("/api/app/library/target", get(library_target))
        .route("/api/app/library/plan", get(library_plan))
        .route("/media/library", get(media_library))
        .route("/media/library/tuned", get(media_tuned))
        .route("/api/app/sketches", get(sketches_list))
        .route("/api/app/sketch/check", post(sketch_check))
        .route("/api/app/library/root", get(library_root))
        .route("/api/app/sangoma/stages", get(sangoma_stages))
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
/// (which browsers do not read) a WAV made once into `.cache/`.
fn playable(home: &Path, id: &str, path: PathBuf) -> Result<PathBuf, String> {
    let aiff = path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("aif") || e.eq_ignore_ascii_case("aiff"));
    if !aiff {
        return Ok(path);
    }
    use sha2::Digest;
    let h = sha2::Sha256::digest(id.as_bytes());
    let name: String = h.iter().take(12).map(|b| format!("{b:02x}")).collect();
    let out = lib::dir(home).join(".cache").join(format!("{name}.wav"));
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
}

async fn media_library(State(app): State<Arc<App>>, Query(q): Query<MediaQuery>, req: Request) -> Response {
    if !ok(&app, req.headers(), q.t.as_deref()) {
        return denied();
    }
    let settings = lib::load_settings(&app.home);
    let Some(path) = lib::path_of(&settings, &q.id) else { return err(StatusCode::NOT_FOUND, "no such sample in the library") };
    let home = app.home.clone();
    match tokio::task::spawn_blocking(move || playable(&home, &q.id, path)).await {
        Ok(Ok(p)) => serve_file(p, req).await,
        Ok(Err(e)) => err(StatusCode::UNPROCESSABLE_ENTITY, e),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

// ── tuning ─────────────────────────────────────────────────────────────

/// Bumped when the tuning's sound changes: older tuned files are not reused.
const TUNE_VERSION: u32 = 1;

/// Bumped when hearing a key changes: keys heard before are heard again.
/// 2: a mode is named only when its third is heard.
const HEAR_VERSION: u32 = 2;

/// What samples are tuned to: the open project's tempo and key, and the key
/// heard in its reference when the project names none.
async fn library_target(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    guard!(app, headers);
    let (tempo, key, reference, project) = {
        let p = app.project.read().await;
        match p.as_ref() {
            Some(p) => (p.session.tempo, p.session.key.clone(), p.session.reference.as_ref().map(|r| r.file.clone()), Some(p.dir.clone())),
            None => (120.0, None, None, None),
        }
    };
    let suggested = match (&key, reference, project) {
        (None, Some(file), Some(dir)) => tokio::task::spawn_blocking(move || reference_key(&dir, Path::new(&file))).await.ok().flatten(),
        _ => None,
    };
    Json(json!({ "tempo": tempo, "key": key, "suggested": suggested.map(|k| k.word()) })).into_response()
}

/// The key the reference holds, heard once and kept in the project's `.cache`.
fn reference_key(dir: &Path, file: &Path) -> Option<KeyName> {
    let modified = std::fs::metadata(file).and_then(|m| m.modified()).ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_secs();
    let cache = dir.join(".cache").join("reference-key.json");
    let stamp = format!("{HEAR_VERSION}|{}@{modified}", file.display());
    if let Some(v) = std::fs::read(&cache).ok().and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok()) {
        if v["stamp"] == stamp.as_str() {
            return serde_json::from_value(v["key"].clone()).ok().flatten();
        }
    }
    let a = crate::daw::edit::load_audio(file).ok()?;
    let k = tune::hear_key(&a.0, a.1, None);
    let _ = std::fs::create_dir_all(dir.join(".cache"));
    let _ = std::fs::write(&cache, serde_json::to_vec(&json!({ "stamp": stamp, "key": k })).unwrap_or_default());
    k
}

#[derive(Deserialize)]
struct TuneQuery {
    id: String,
    tempo: f64,
    #[serde(default)]
    key: Option<String>,
    /// Semitones on top of the tuning (a sketch part's `pitch`).
    #[serde(default)]
    pitch: i32,
    /// Not tuned: the file as it is (re-pitched by `pitch` if any).
    #[serde(default)]
    asis: bool,
    t: Option<String>,
}

fn target_of(q: &TuneQuery) -> Result<Target, String> {
    if !(40.0..=300.0).contains(&q.tempo) {
        return Err("tempo must be 40–300 BPM".into());
    }
    Ok(Target { tempo: q.tempo, key: tune::parse_key(q.key.as_deref().unwrap_or(""))? })
}

/// The key a sample's audio holds, asked only when the plan needs it: a
/// tonal sample with no key in its name, or a named root with no mode.
/// Kept per item in `library/heard.json`.
fn heard(home: &Path, it: &Item, path: &Path) -> Option<KeyName> {
    let needs = match it.key {
        Some(k) => k.minor.is_none() && it.kind == "loop",
        None => !matches!(it.family.as_str(), "drums" | "fx"),
    };
    if !needs {
        return None;
    }
    let file = lib::dir(home).join("heard.json");
    let mut all: BTreeMap<String, serde_json::Value> = std::fs::read(&file).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    let stamp = format!("{HEAR_VERSION}|{}:{}", it.modified, it.bytes);
    if let Some(v) = all.get(&it.id).filter(|v| v["stamp"] == stamp.as_str()) {
        return serde_json::from_value(v["key"].clone()).ok().flatten();
    }
    let a = crate::daw::edit::load_audio(path).ok()?;
    let k = tune::hear_key(&a.0, a.1, it.key.map(|k| k.root));
    all.insert(it.id.clone(), json!({ "stamp": stamp, "key": k }));
    let _ = std::fs::write(&file, serde_json::to_vec(&all).unwrap_or_default());
    k
}

fn plan_for(home: &Path, q: &TuneQuery) -> Result<(Item, PathBuf, Plan, Target), (StatusCode, String)> {
    let target = target_of(q).map_err(|e| (StatusCode::UNPROCESSABLE_ENTITY, e))?;
    let settings = lib::load_settings(home);
    let path = lib::path_of(&settings, &q.id).ok_or((StatusCode::NOT_FOUND, "no such sample in the library".to_string()))?;
    let index = lib::load_index(home).unwrap_or_default();
    let it = index.items.into_iter().find(|i| i.id == q.id).ok_or((StatusCode::NOT_FOUND, "the sample is not in the index: read the folders again".to_string()))?;
    if q.pitch.abs() > 24 {
        return Err((StatusCode::UNPROCESSABLE_ENTITY, "pitch is at most 24 semitones either way".into()));
    }
    let mut plan = if q.asis {
        Plan {
            mode: tune::Mode::Repitch,
            semitones: 0,
            stretch: 1.0,
            tempo: it.tempo,
            tempo_from: None,
            key: it.key,
            key_from: None,
            bars: None,
            feel: 1.0,
            why: "as it is".into(),
        }
    } else {
        tune::plan(&it, heard(home, &it, &path), &target)
    };
    if q.pitch != 0 {
        plan.semitones += q.pitch;
        plan.why = format!("{}, {:+} st more", plan.why, q.pitch);
    }
    Ok((it, path, plan, target))
}

fn plan_json(it: &Item, plan: &Plan, target: &Target) -> serde_json::Value {
    let frames = tune::out_frames(plan, (it.seconds * it.rate as f64).round() as usize, it.rate, target.tempo);
    json!({
        "plan": plan,
        "key": plan.key.map(|k| k.word()),
        "seconds": frames as f64 / it.rate.max(1) as f64,
        "identity": plan.is_identity(),
    })
}

async fn library_plan(State(app): State<Arc<App>>, headers: HeaderMap, Query(q): Query<TuneQuery>) -> Response {
    guard!(app, headers);
    let home = app.home.clone();
    match tokio::task::spawn_blocking(move || plan_for(&home, &q).map(|(it, _, p, t)| plan_json(&it, &p, &t))).await {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err((c, e))) => err(c, e),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

/// The sample tuned to the target, as a float WAV at the sample's rate,
/// made once into `.cache/tuned/` (the newest 300 are kept). The plan is in
/// the `x-heihachi-plan` header.
async fn media_tuned(State(app): State<Arc<App>>, Query(q): Query<TuneQuery>, req: Request) -> Response {
    if !ok(&app, req.headers(), q.t.as_deref()) {
        return denied();
    }
    let home = app.home.clone();
    let made = tokio::task::spawn_blocking(move || -> Result<(PathBuf, serde_json::Value), (StatusCode, String)> {
        let (it, path, plan, target) = plan_for(&home, &q)?;
        let info = plan_json(&it, &plan, &target);
        if plan.is_identity() {
            return Ok((playable(&home, &it.id, path).map_err(|e| (StatusCode::UNPROCESSABLE_ENTITY, e))?, info));
        }
        use sha2::Digest;
        let stamp = format!("{TUNE_VERSION}|{}|{}|{}|{:?}|{}|{:.9}|{:?}|{}", it.id, it.modified, it.bytes, plan.mode, plan.semitones, plan.stretch, plan.bars, target.tempo);
        let h = sha2::Sha256::digest(stamp.as_bytes());
        let name: String = h.iter().take(16).map(|b| format!("{b:02x}")).collect();
        let dir = lib::dir(&home).join(".cache").join("tuned");
        let out = dir.join(format!("{name}.wav"));
        if !out.is_file() {
            let a = crate::daw::edit::load_audio(&path).map_err(|e| (StatusCode::UNPROCESSABLE_ENTITY, e))?;
            let (audio, rate) = (&a.0, a.1);
            let frames = tune::out_frames(&plan, audio.len() / 2, rate, target.tempo);
            let tuned = tune::apply(audio, rate, plan.mode, plan.semitones as f64, frames);
            std::fs::create_dir_all(&dir).map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            crate::daw::edit::write_wav(&out, &tuned, rate).map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?;
            prune(&dir, 300);
        }
        Ok((out, info))
    })
    .await;
    match made {
        Ok(Ok((p, info))) => {
            let mut res = serve_file(p, req).await;
            // a header is read as Latin-1: the JSON's other characters go as \u escapes
            let ascii: String = info.to_string().encode_utf16().map(|u| if u < 0x80 { char::from(u as u8).to_string() } else { format!("\\u{u:04x}") }).collect();
            if let Ok(v) = axum::http::HeaderValue::from_str(&ascii) {
                res.headers_mut().insert("x-heihachi-plan", v);
            }
            res
        }
        Ok(Err((c, e))) => err(c, e),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

/// Keep the newest `keep` files of a cache folder.
fn prune(dir: &Path, keep: usize) {
    let mut files: Vec<(std::time::SystemTime, PathBuf)> = std::fs::read_dir(dir)
        .map(|d| d.flatten().filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path()))).collect())
        .unwrap_or_default();
    if files.len() <= keep {
        return;
    }
    files.sort_by(|a, b| b.0.cmp(&a.0));
    for (_, p) in files.into_iter().skip(keep) {
        let _ = std::fs::remove_file(p);
    }
}

// ── sketches ───────────────────────────────────────────────────────────

async fn sketches_list(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    guard!(app, headers);
    let dir = {
        let p = app.project.read().await;
        match p.as_ref() {
            Some(p) => crate::daw::sketch::dir(&p.dir),
            None => return err(StatusCode::CONFLICT, "no project open"),
        }
    };
    let mut files: Vec<String> = std::fs::read_dir(&dir)
        .map(|d| {
            d.flatten()
                .filter_map(|e| e.file_name().to_str().map(str::to_string))
                .filter(|n| n.ends_with(".sketch"))
                .map(|n| format!("sketches/{n}"))
                .collect()
        })
        .unwrap_or_default();
    files.sort();
    Json(json!({ "files": files })).into_response()
}

#[derive(Deserialize)]
struct SketchBody {
    source: String,
}

/// Read a sketch against the library: its parts, or what is wrong.
async fn sketch_check(State(app): State<Arc<App>>, headers: HeaderMap, Json(b): Json<SketchBody>) -> Response {
    guard!(app, headers);
    let index = lib::load_index(&app.home).unwrap_or_default();
    let ids: std::collections::HashSet<String> = index.items.into_iter().map(|i| i.id).collect();
    let known = |id: &str| ids.contains(id);
    let (sketch, diagnostics) = crate::daw::sketch::parse(&b.source, Some(&known));
    let accepted = diagnostics.iter().all(|d| d.severity != crate::lang::Severity::Error);
    Json(json!({ "accepted": accepted, "sketch": sketch, "diagnostics": diagnostics })).into_response()
}

#[derive(Deserialize)]
struct IdQuery {
    id: String,
}

/// The note a one-shot sounds at, for playing it as an instrument: from its
/// name, else heard (daw/tune.rs `hear_pitch`); `null` when it has none.
async fn library_root(State(app): State<Arc<App>>, headers: HeaderMap, Query(q): Query<IdQuery>) -> Response {
    guard!(app, headers);
    let home = app.home.clone();
    let r = tokio::task::spawn_blocking(move || -> Result<serde_json::Value, (StatusCode, String)> {
        let settings = lib::load_settings(&home);
        let path = lib::path_of(&settings, &q.id).ok_or((StatusCode::NOT_FOUND, "no such sample in the library".to_string()))?;
        let index = lib::load_index(&home).unwrap_or_default();
        let it = index.items.into_iter().find(|i| i.id == q.id).ok_or((StatusCode::NOT_FOUND, "the sample is not in the index: read the folders again".to_string()))?;
        if let Some(n) = it.note {
            return Ok(json!({ "root": n, "word": tune::note_text(n), "cents": 0, "from": "name" }));
        }
        let a = crate::daw::edit::load_audio(&path).map_err(|e| (StatusCode::UNPROCESSABLE_ENTITY, e))?;
        Ok(match tune::hear_pitch(&a.0, a.1) {
            Some(p) if (0.0..=127.0).contains(&p) => {
                let n = p.round() as u8;
                json!({ "root": n, "word": tune::note_text(n), "cents": ((p - p.round()) * 100.0).round(), "from": "audio" })
            }
            _ => json!({ "root": null, "word": null, "cents": null, "from": null }),
        })
    })
    .await;
    match r {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err((c, e))) => err(c, e),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct FileQuery {
    file: String,
}

/// A Sangoma file's first construct as the page's worklet takes it
/// (sangoma-dsp `sg_chain_new`): per stage its operator's place in the
/// catalogue, its mode (0 low, 1 high, 2 band), the number of values and
/// the values.
async fn sangoma_stages(State(app): State<Arc<App>>, headers: HeaderMap, Query(q): Query<FileQuery>) -> Response {
    guard!(app, headers);
    let Some(dir) = app.project.read().await.as_ref().map(|p| p.dir.clone()) else {
        return err(StatusCode::CONFLICT, "open a project first");
    };
    match crate::daw::construct::file_stages(&dir, &q.file) {
        Ok((name, specs)) => {
            let mut flat: Vec<f64> = Vec::new();
            let mut names = Vec::new();
            for s in &specs {
                let i = sangoma_dsp::catalogue::OPERATORS.iter().position(|o| o.name == s.op.name).unwrap_or(0);
                let mode = match s.mode {
                    sangoma_dsp::ops::Mode::Low => 0.0,
                    sangoma_dsp::ops::Mode::High => 1.0,
                    sangoma_dsp::ops::Mode::Band => 2.0,
                };
                flat.extend([i as f64, mode, s.values.len() as f64]);
                flat.extend(&s.values);
                names.push(s.op.name);
            }
            Json(json!({ "construct": name, "stages": specs.len(), "ops": names, "specs": flat })).into_response()
        }
        Err(e) => err(StatusCode::UNPROCESSABLE_ENTITY, e),
    }
}
