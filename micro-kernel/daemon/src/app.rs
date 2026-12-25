//! Heihachi Studio: the one-click application.
//!
//! `heihachi` with no arguments (or `heihachi studio`) runs everything: it
//! finds or creates the studio home, opens the last project (importing the
//! bundled stems on first run), restores the runtime graph, reads the
//! assistant keys, binds loopback, and opens the browser on the embedded
//! IDE with the pairing token already in hand. A second launch finds the
//! running instance and just opens the browser on it.
//!
//! Everything below `/api/app` and `/api/assist` is the studio; the kernel's
//! own routes (`/api/check`, `/api/run`, `/api/graph`, `/ws`, ...) are
//! merged in unchanged, so the IDE is one origin with one token.

use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Query, Request, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode, Uri};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use tokio::sync::{broadcast, mpsc, Mutex, RwLock};

use crate::lang::sangoma;
use crate::assist::{self, Assist, Message};
use crate::daw::render::{self, Keep, RenderReport};
use crate::daw::session::{Insert, Session, Strip};
use crate::daw::{import, list_projects, targets, Project};
use crate::graph::{Kind, Runtime, Value};
use crate::integrations::ollama::{parse_term_map, PROMPT as DISTINCTIONS_PROMPT};
use crate::server::{self, AppState, ServerMessage};
use crate::studio::Studio;
use crate::machtig::{self, SetProject};

mod library;
mod live;
mod midi;
mod p2p;
mod profile;
mod shape;

#[derive(rust_embed::RustEmbed)]
#[folder = "../web/dist"]
struct Assets;

pub struct App {
    pub core: Arc<AppState>,
    pub home: PathBuf,
    pub projects_root: PathBuf,
    pub project: RwLock<Option<Project>>,
    pub assist: Assist,
    pub rendering: AtomicBool,
    pub last_progress: Mutex<Option<serde_json::Value>>,
    pub arranging: AtomicBool,
    /// A tags rebuild is scheduled (deposits are batched into one rebuild).
    pub tags_pending: AtomicBool,
    /// The open set (machtig), if any.
    pub set: RwLock<Option<SetProject>>,
    /// A track is being read into the set, or the set is rendering.
    pub set_busy: AtomicBool,
    /// The live set this studio hosts or follows (machtig, step 6).
    pub live: RwLock<Option<live::LiveState>>,
    /// The live record's length, for followers waiting on it.
    pub live_seq: tokio::sync::watch::Sender<u64>,
    /// MIDI out: the port, the map, and the thread that sends.
    pub midi: midi::MidiHandle,
    /// The studio's internet endpoint (live sets between homes).
    pub p2p: p2p::P2p,
}

// ── launch ─────────────────────────────────────────────────────────────

pub struct LaunchOptions {
    pub home: Option<PathBuf>,
    pub port: u16,
    pub open_browser: bool,
    pub token: String,
    /// Started with no window (the installed app): what would go to the
    /// console goes to `.heihachi/studio.log` in the home instead.
    pub windowless: bool,
}

/// Send this process's stdout and stderr to `.heihachi/studio.log` (the
/// previous run's log is kept as `studio.prev.log`). For the windowless app,
/// where there is no console to print to.
pub fn log_to_file(home: &Path) {
    let dir = home.join(".heihachi");
    let _ = std::fs::create_dir_all(&dir);
    let log = dir.join("studio.log");
    let _ = std::fs::rename(&log, dir.join("studio.prev.log"));
    let Ok(file) = std::fs::File::create(&log) else { return };
    #[cfg(windows)]
    {
        use std::os::windows::io::IntoRawHandle;
        extern "system" {
            fn SetStdHandle(which: u32, handle: *mut std::ffi::c_void) -> i32;
        }
        const STD_OUTPUT_HANDLE: u32 = -11i32 as u32;
        const STD_ERROR_HANDLE: u32 = -12i32 as u32;
        if let Ok(second) = file.try_clone() {
            // the handles live as long as the process; std looks them up on every write
            unsafe {
                SetStdHandle(STD_OUTPUT_HANDLE, file.into_raw_handle() as _);
                SetStdHandle(STD_ERROR_HANDLE, second.into_raw_handle() as _);
            }
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::io::IntoRawFd;
        extern "C" {
            fn dup2(from: i32, to: i32) -> i32;
        }
        let fd = file.into_raw_fd();
        unsafe {
            dup2(fd, 1);
            dup2(fd, 2);
        }
    }
}

/// Tell someone who started the windowless app why it stopped: a dialog,
/// since there is no console to read.
pub fn alert(message: &str) {
    #[cfg(windows)]
    {
        extern "system" {
            fn MessageBoxW(hwnd: *mut std::ffi::c_void, text: *const u16, caption: *const u16, kind: u32) -> i32;
        }
        let wide = |s: &str| s.encode_utf16().chain(std::iter::once(0)).collect::<Vec<u16>>();
        let (text, caption) = (wide(message), wide("Heihachi Studio"));
        // MB_OK | MB_ICONERROR
        unsafe {
            MessageBoxW(std::ptr::null_mut(), text.as_ptr(), caption.as_ptr(), 0x10);
        }
    }
    #[cfg(target_os = "macos")]
    {
        let quoted = message.replace('\\', "\\\\").replace('"', "\\\"");
        let _ = std::process::Command::new("osascript")
            .args(["-e", &format!("display alert \"Heihachi Studio\" message \"{quoted}\" as critical")])
            .status();
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    eprintln!("{message}");
}

pub fn default_home() -> PathBuf {
    if let Ok(h) = std::env::var("HEIHACHI_HOME") {
        return PathBuf::from(h);
    }
    directories::UserDirs::new()
        .and_then(|u| u.document_dir().map(|d| d.join("Heihachi Studio")))
        .unwrap_or_else(|| PathBuf::from("Heihachi Studio"))
}

#[derive(Serialize, Deserialize)]
struct Instance {
    port: u16,
    token: String,
    pid: u32,
}

fn instance_file(home: &Path) -> PathBuf {
    home.join(".heihachi").join("studio.json")
}

fn url_for(port: u16, token: &str) -> String {
    format!("http://127.0.0.1:{port}/#t={token}")
}

pub fn open_browser(url: &str) {
    #[cfg(windows)]
    let r = std::process::Command::new("rundll32").args(["url.dll,FileProtocolHandler", url]).spawn();
    #[cfg(target_os = "macos")]
    let r = std::process::Command::new("open").arg(url).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let r = std::process::Command::new("xdg-open").arg(url).spawn();
    if let Err(e) = r {
        eprintln!("  could not open a browser ({e}); open the address above by hand");
    }
}

/// A running instance for this home, if one answers with its token.
async fn running_instance(home: &Path) -> Option<Instance> {
    let text = std::fs::read_to_string(instance_file(home)).ok()?;
    let inst: Instance = serde_json::from_str(&text).ok()?;
    let ok = reqwest::Client::new()
        .get(format!("http://127.0.0.1:{}/api/app/info", inst.port))
        .bearer_auth(&inst.token)
        .timeout(std::time::Duration::from_secs(2))
        .send()
        .await
        .map(|r| r.status().is_success())
        .unwrap_or(false);
    ok.then_some(inst)
}

/// The development checkout this binary was built from, if it is still
/// there: its stems seed the first project.
fn checkout() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

/// First run: a project from the bundled Sprech Funk stems, with the
/// targets and searches written for them; or an empty project.
fn seed(projects_root: &Path) -> Result<String, String> {
    let stems = checkout().join("samples").join("NEONLIGHT-SPRECH FUNK_Remix Stems");
    // the installable app (--features gui) never reaches into the checkout it
    // was built from: those stems are not ours to hand out
    if !cfg!(feature = "gui") && stems.is_dir() {
        let (session, report) =
            import::import_folder(&stems, "sprechfunk-remix", 174.0, &[], Some("DSCOPE004"))?;
        let dir = projects_root.join("sprechfunk-remix");
        Project::create(&dir, session)?;
        let src = checkout().join("projects").join("sprechfunk-remix").join("workspace");
        for sub in ["sangoma", "mishima"] {
            if let Ok(rd) = std::fs::read_dir(src.join(sub)) {
                for f in rd.flatten() {
                    let _ = std::fs::copy(f.path(), dir.join(sub).join(f.file_name()));
                }
            }
        }
        println!(
            "  seeded      sprechfunk-remix ({} stems, {} placed by their BWF time reference, reference: the 2020 remaster)",
            report.imported, report.positioned_by_bext
        );
        return Ok("sprechfunk-remix".into());
    }
    let session = Session {
        name: "untitled".into(),
        sample_rate: 48_000,
        tempo: 120.0,
        tracks: Vec::new(),
        buses: Vec::new(),
        master: Strip::default(),
        tail_seconds: 4.0,
        reference: None,
        sections: Vec::new(),
        key: None,
        loop_bars: None,
    };
    Project::create(&projects_root.join("untitled"), session)?;
    Ok("untitled".into())
}

fn last_project_file(home: &Path) -> PathBuf {
    home.join(".heihachi").join("last_project")
}

pub async fn launch(opts: LaunchOptions) -> anyhow::Result<()> {
    let home = opts.home.unwrap_or_else(default_home);
    let projects_root = home.join("projects");
    std::fs::create_dir_all(&projects_root)?;
    std::fs::create_dir_all(home.join(".heihachi"))?;

    if let Some(inst) = running_instance(&home).await {
        // a second click on the app: show the studio that is already running
        // (its log is left alone)
        println!("  Heihachi Studio is already running on port {}; opening it.", inst.port);
        if opts.open_browser {
            open_browser(&url_for(inst.port, &inst.token));
        }
        return Ok(());
    }
    if opts.windowless {
        log_to_file(&home);
    }

    if list_projects(&projects_root).is_empty() {
        if let Err(e) = seed(&projects_root) {
            eprintln!("  could not seed a first project: {e}");
        }
    }
    let wanted = std::fs::read_to_string(last_project_file(&home)).unwrap_or_default();
    let names = list_projects(&projects_root);
    let name = if names.contains(&wanted.trim().to_string()) {
        wanted.trim().to_string()
    } else {
        names.first().cloned().unwrap_or_default()
    };
    let project = if name.is_empty() {
        None
    } else {
        match Project::open(&projects_root.join(&name)) {
            Ok(p) => Some(p),
            Err(e) => {
                eprintln!("  could not open project {name}: {e}");
                None
            }
        }
    };

    let (runtime, restored) = match crate::persist::load(&home) {
        Some(snap) => {
            let rt = Runtime::restore(snap);
            let n = rt.node_count();
            (rt, n)
        }
        None => (Runtime::new(), 0),
    };
    let (tx, _rx) = broadcast::channel(512);
    let core = Arc::new(AppState {
        token: opts.token.clone(),
        runtime: Mutex::new(runtime),
        studio: Mutex::new(Studio::new()),
        ollama: crate::integrations::ollama::Ollama::new(
            crate::integrations::ollama::DEFAULT_ENDPOINT,
            "llama3.2",
        ),
        workspace: home.clone(),
        tx,
        backend_resolution: 1e-9,
        fl_link: crate::integrations::fl_control::FlLink::disconnected(),
        plugin_dirs: crate::integrations::clap_host::standard_dirs(),
    });
    let assist = Assist::load(&assist::key_files(&home));
    let app = Arc::new(App {
        core,
        home: home.clone(),
        projects_root,
        project: RwLock::new(project),
        assist,
        rendering: AtomicBool::new(false),
        last_progress: Mutex::new(None),
        arranging: AtomicBool::new(false),
        tags_pending: AtomicBool::new(false),
        set: RwLock::new(None),
        set_busy: AtomicBool::new(false),
        live: RwLock::new(None),
        live_seq: tokio::sync::watch::channel(0).0,
        midi: midi::MidiHandle::new(&home),
        p2p: p2p::P2p::default(),
    });

    let listener = match tokio::net::TcpListener::bind(("127.0.0.1", opts.port)).await {
        Ok(l) => l,
        Err(_) => tokio::net::TcpListener::bind(("127.0.0.1", 0)).await?,
    };
    let port = listener.local_addr()?.port();
    let inst = Instance { port, token: opts.token.clone(), pid: std::process::id() };
    std::fs::write(instance_file(&home), serde_json::to_vec(&inst)?)?;

    let url = url_for(port, &opts.token);
    println!();
    println!("  Heihachi Studio");
    println!("  ───────────────────────────────────────────────");
    println!("  open        http://127.0.0.1:{port}/");
    println!("  home        {}", home.display());
    println!("  project     {}", if name.is_empty() { "(none)" } else { &name });
    println!("  record      {restored} nodes restored");
    for p in app.assist.providers() {
        println!(
            "  {:<11} {}",
            p.id,
            if p.available { format!("key found ({})", p.key_source.unwrap_or_default()) } else { "no key".into() }
        );
    }
    println!("  ───────────────────────────────────────────────");
    println!("  Quit from the studio's title bar (or close this window) to stop it.");
    println!();
    if opts.open_browser {
        open_browser(&url);
    }

    {
        let app = Arc::clone(&app);
        tokio::spawn(async move {
            if let Some((r, _)) = reference_measurements(&app).await {
                println!("  reference   {} measured", r.name);
            }
        });
    }
    tokio::spawn(live::resume(Arc::clone(&app)));
    tokio::spawn(midi::follow(Arc::clone(&app)));
    prepare_project(Arc::clone(&app)).await;
    let router = Router::new().merge(server::router(Arc::clone(&app.core))).merge(router(app));
    axum::serve(listener, router).await?;
    Ok(())
}

// ── routing ────────────────────────────────────────────────────────────

pub fn router(app: Arc<App>) -> Router {
    Router::new()
        .route("/api/app/info", get(info))
        .route("/api/app/projects", get(projects))
        .route("/api/app/projects/open", post(open_project))
        .route("/api/app/projects/import", post(import_project))
        .route("/api/app/tree", get(tree))
        .route("/api/app/file", get(read_file).put(write_file))
        .route("/api/app/session", get(get_session))
        .route("/api/app/session/patch", post(patch_session))
        .route("/api/app/edits", get(edits_list))
        .route("/api/app/edits/run", post(edits_run))
        .route("/api/app/edits/hand", post(edits_hand))
        .route("/api/app/edits/check", post(edits_check))
        .route("/api/app/edits/undo", post(edits_undo))
        .route("/api/app/edits/redo", post(edits_redo))
        .route("/api/app/edits/replay", post(edits_replay))
        .route("/api/app/render", post(start_render))
        .route("/api/app/render/status", get(render_status))
        .route("/api/app/renders", get(renders))
        .route("/api/app/frames", get(frames))
        .route("/api/app/margins", get(current_margins))
        .route("/api/app/peaks", get(peaks))
        .route("/api/app/pad/source", get(pad_source))
        .route("/api/app/pad/bed", get(pad_bed))
        .route("/api/app/pad/print", post(pad_print).layer(axum::extract::DefaultBodyLimit::max(256 << 20)))
        .route("/api/app/pad/undo", post(pad_undo))
        .route("/api/app/pad/history", get(pad_history))
        .route("/api/app/touchpad", get(touchpad_stream))
        .route("/api/app/touchpad/info", get(touchpad_info))
        .route("/api/app/sets", get(sets_list).post(sets_create))
        .route("/api/app/set", get(set_get))
        .route("/api/app/set/open", post(set_open))
        .route("/api/app/set/source", axum::routing::put(set_source))
        .route("/api/app/set/check", post(set_check))
        .route("/api/app/set/tracks", post(set_add_track))
        .route("/api/app/set/tracks/:id", axum::routing::put(set_edit_track))
        .route("/api/app/set/tracks/:id/remove", post(set_remove_track))
        .route("/api/app/set/peaks", get(set_peaks))
        .route("/api/app/set/render", post(set_render))
        .route("/api/app/set/chunk", post(set_chunk))
        .route("/api/app/set/bounce", get(set_bounce))
        .route("/api/app/set/prompt", post(set_prompt))
        .route("/api/app/pad/take", post(pad_take).layer(axum::extract::DefaultBodyLimit::max(32 << 20)))
        .route("/api/app/sangoma/print", post(sangoma_print))
        .route("/api/app/browse", get(browse))
        .route("/media/stem/:id", get(media_stem))
        .route("/media/bounce/:rev/:file", get(media_bounce))
        .route("/media/reference", get(media_reference))
        .route("/api/app/reference", get(get_reference).post(set_reference))
        .route("/api/app/reference/frames", get(reference_frames))
        .route("/api/app/examples", get(list_examples).post(add_example).layer(axum::extract::DefaultBodyLimit::max(1 << 30)))
        .route("/api/app/examples/:slug/notes", axum::routing::put(save_example_notes))
        .route("/api/app/examples/:slug/delete", post(delete_example))
        .route("/api/app/examples/:slug/peaks", get(example_peaks))
        .route("/api/app/examples/:slug/hits", post(example_hits))
        .route("/api/app/examples/:slug/profile", post(example_profile))
        .route("/api/app/match", post(match_example))
        .route("/media/example/:slug", get(media_example))
        .route("/api/app/plan/check", post(check_plan))
        .route("/api/app/plan/render", post(render_plan))
        .route("/api/app/play/bars", post(play_bars))
        .route("/media/plan/:slug/:file", get(media_plan))
        .route("/api/app/arrange", post(start_arrange))
        .route("/api/app/arrangement", get(get_arrangement))
        .route("/api/app/tags", get(get_tags))
        .route("/api/app/tags/build", post(build_tags))
        .route("/api/app/tags/resolve", post(resolve_tags))
        .route("/api/app/tags/deposit", post(deposit_tags))
        .route("/api/assist/providers", get(providers))
        .route("/api/app/keys", post(set_key))
        .route("/api/app/quit", post(quit))
        .route("/api/assist/models", get(models))
        .route("/api/assist/chat", post(chat))
        .fallback(assets)
        .merge(live::routes())
        .merge(library::routes())
        .merge(midi::routes())
        .merge(profile::routes())
        .merge(shape::routes())
        .with_state(app)
}

#[derive(Deserialize, Default)]
struct TokenQuery {
    t: Option<String>,
}

fn ok(app: &App, headers: &HeaderMap, q: Option<&str>) -> bool {
    let header = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "));
    match header.or(q) {
        Some(t) => server::constant_time_eq(t.trim(), &app.core.token),
        None => false,
    }
}

fn err(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(serde_json::json!({ "error": msg.into() }))).into_response()
}

fn denied() -> Response {
    err(StatusCode::UNAUTHORIZED, "token missing or rejected; open the studio from its own window")
}

macro_rules! guard {
    ($app:expr, $headers:expr) => {
        if !ok(&$app, &$headers, None) {
            return denied();
        }
    };
}

// ── static assets ──────────────────────────────────────────────────────

async fn assets(uri: Uri) -> Response {
    let path = uri.path().trim_start_matches('/');
    let (file, path) = match Assets::get(path) {
        Some(f) if !path.is_empty() => (f, path),
        _ => match Assets::get("index.html") {
            Some(f) => (f, "index.html"),
            None => return err(StatusCode::NOT_FOUND, "the web app is not built into this binary"),
        },
    };
    let mime = mime_guess::from_path(path).first_or_octet_stream();
    let cache = if path == "index.html" { "no-cache" } else { "public, max-age=31536000, immutable" };
    Response::builder()
        .header(header::CONTENT_TYPE, mime.as_ref())
        .header(header::CACHE_CONTROL, cache)
        .body(Body::from(file.data.into_owned()))
        .unwrap()
}

// ── info and projects ──────────────────────────────────────────────────

async fn info(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    guard!(app, headers);
    let project = app.project.read().await;
    Json(serde_json::json!({
        "version": env!("CARGO_PKG_VERSION"),
        "home": app.home.display().to_string(),
        "project": project.as_ref().map(|p| p.name.clone()),
        "projects": list_projects(&app.projects_root),
        "providers": app.assist.providers(),
        "rendering": app.rendering.load(Ordering::SeqCst),
    }))
    .into_response()
}

async fn projects(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    guard!(app, headers);
    Json(list_projects(&app.projects_root)).into_response()
}

#[derive(Deserialize)]
struct OpenRequest {
    name: String,
}

async fn open_project(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<OpenRequest>) -> Response {
    guard!(app, headers);
    if !list_projects(&app.projects_root).contains(&body.name) {
        return err(StatusCode::NOT_FOUND, format!("no project {:?}", body.name));
    }
    match Project::open(&app.projects_root.join(&body.name)) {
        Ok(p) => {
            let _ = std::fs::write(last_project_file(&app.home), &body.name);
            *app.project.write().await = Some(p);
            broadcast(&app, serde_json::json!({ "kind": "project", "name": body.name }));
            prepare_project(Arc::clone(&app)).await;
            Json(serde_json::json!({ "ok": true })).into_response()
        }
        Err(e) => err(StatusCode::UNPROCESSABLE_ENTITY, e),
    }
}

#[derive(Deserialize)]
struct ImportRequest {
    folder: String,
    name: String,
    #[serde(default = "default_tempo")]
    tempo: f64,
    #[serde(default)]
    exclude: Vec<String>,
    /// A file name fragment: that file becomes the reference master.
    #[serde(default)]
    reference: Option<String>,
}

fn yes() -> bool {
    true
}

fn default_tempo() -> f64 {
    120.0
}

async fn import_project(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<ImportRequest>) -> Response {
    guard!(app, headers);
    let name = crate::daw::session::slug(&body.name);
    let dir = app.projects_root.join(&name);
    if dir.exists() {
        return err(StatusCode::CONFLICT, format!("a project named {name} already exists"));
    }
    let folder = PathBuf::from(body.folder.trim().trim_matches('"'));
    let result = tokio::task::spawn_blocking(move || {
        let (session, report) = import::import_folder(&folder, &name, body.tempo, &body.exclude, body.reference.as_deref())?;
        let p = Project::create(&dir, session)?;
        journal_kernel_change(&p, "stems imported");
        Ok::<_, String>((p, report))
    })
    .await
    .unwrap_or_else(|e| Err(e.to_string()));
    match result {
        Ok((p, report)) => {
            let _ = std::fs::write(last_project_file(&app.home), &p.name);
            let name = p.name.clone();
            *app.project.write().await = Some(p);
            broadcast(&app, serde_json::json!({ "kind": "project", "name": name }));
            Json(serde_json::json!({ "name": name, "report": report })).into_response()
        }
        Err(e) => err(StatusCode::UNPROCESSABLE_ENTITY, e),
    }
}

#[derive(Deserialize)]
struct BrowseQuery {
    #[serde(default)]
    path: String,
}

/// A folder listing for the import dialog: subfolders, and how many WAV
/// files the folder holds. Read-only.
async fn browse(State(app): State<Arc<App>>, headers: HeaderMap, Query(q): Query<BrowseQuery>) -> Response {
    guard!(app, headers);
    let path = if q.path.trim().is_empty() {
        directories::UserDirs::new().map(|u| u.home_dir().to_path_buf()).unwrap_or_else(|| PathBuf::from("/"))
    } else {
        PathBuf::from(q.path.trim())
    };
    let Ok(rd) = std::fs::read_dir(&path) else {
        return err(StatusCode::NOT_FOUND, format!("cannot read {}", path.display()));
    };
    let mut dirs = Vec::new();
    let mut wavs = 0;
    let mut audio = Vec::new();
    for e in rd.flatten() {
        let p = e.path();
        let n = e.file_name().to_string_lossy().into_owned();
        if n.starts_with('.') {
            continue;
        }
        if p.is_dir() {
            dirs.push(n);
        } else if let Some(x) = p.extension().and_then(|x| x.to_str()) {
            if x.eq_ignore_ascii_case("wav") {
                wavs += 1;
            }
            if ["wav", "mp3", "flac", "ogg", "m4a", "aif", "aiff"].iter().any(|k| x.eq_ignore_ascii_case(k)) {
                audio.push(n);
            }
        }
    }
    dirs.sort_by_key(|d| d.to_lowercase());
    Json(serde_json::json!({
        "path": path.display().to_string(),
        "parent": path.parent().map(|p| p.display().to_string()),
        "dirs": dirs,
        "wavs": wavs,
        "audio": audio,
    }))
    .into_response()
}

// ── files ──────────────────────────────────────────────────────────────

const TEXT: &[&str] = &["sgn", "mma", "plan", "edit", "sketch", "profile", "json", "md", "txt", "toml"];

/// A path inside the project, refusing escapes, dot-entries and non-text.
fn project_path(dir: &Path, rel: &str) -> Option<PathBuf> {
    let mut out = dir.to_path_buf();
    let mut n = 0;
    for c in Path::new(rel).components() {
        match c {
            Component::Normal(s) => {
                let s = s.to_str()?;
                if s.starts_with('.') {
                    return None;
                }
                out.push(s);
                n += 1;
            }
            _ => return None,
        }
    }
    let ext = out.extension().and_then(|e| e.to_str())?.to_ascii_lowercase();
    (n > 0 && TEXT.contains(&ext.as_str())).then_some(out)
}

#[derive(Serialize)]
struct Node {
    name: String,
    path: String,
    dir: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    children: Vec<Node>,
}

fn walk(root: &Path, dir: &Path) -> Vec<Node> {
    let Ok(rd) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut out: Vec<Node> = rd
        .flatten()
        .filter(|e| !e.file_name().to_string_lossy().starts_with('.'))
        .map(|e| {
            let p = e.path();
            let rel = p.strip_prefix(root).unwrap_or(&p).to_string_lossy().replace('\\', "/");
            let is_dir = p.is_dir();
            Node {
                name: e.file_name().to_string_lossy().into_owned(),
                path: rel,
                dir: is_dir,
                children: if is_dir { walk(root, &p) } else { Vec::new() },
            }
        })
        .collect();
    out.sort_by(|a, b| b.dir.cmp(&a.dir).then(a.name.to_lowercase().cmp(&b.name.to_lowercase())));
    out
}

async fn tree(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    guard!(app, headers);
    let project = app.project.read().await;
    let Some(p) = project.as_ref() else { return Json(Vec::<Node>::new()).into_response() };
    Json(walk(&p.dir, &p.dir)).into_response()
}

#[derive(Deserialize)]
struct PathQuery {
    path: String,
}

async fn read_file(State(app): State<Arc<App>>, headers: HeaderMap, Query(q): Query<PathQuery>) -> Response {
    guard!(app, headers);
    let project = app.project.read().await;
    let Some(p) = project.as_ref() else { return err(StatusCode::CONFLICT, "no project open") };
    let Some(path) = project_path(&p.dir, &q.path) else { return err(StatusCode::BAD_REQUEST, "not a text file in this project") };
    match std::fs::read_to_string(&path) {
        Ok(source) => Json(serde_json::json!({ "path": q.path, "source": source })).into_response(),
        Err(e) => err(StatusCode::NOT_FOUND, e.to_string()),
    }
}

#[derive(Deserialize)]
struct WriteRequest {
    path: String,
    source: String,
}

async fn write_file(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<WriteRequest>) -> Response {
    guard!(app, headers);
    let mut project = app.project.write().await;
    let Some(p) = project.as_mut() else { return err(StatusCode::CONFLICT, "no project open") };
    let Some(path) = project_path(&p.dir, &body.path) else { return err(StatusCode::BAD_REQUEST, "not a text file in this project") };
    if body.path == "session.json" {
        return err(StatusCode::FORBIDDEN, "the session changes only through edit scripts: write edits/<name>.edit and run it");
    }
    let rel = body.path.replace('\\', "/");
    if rel.starts_with("edits/") {
        let j = crate::daw::edit::load_journal(&p.dir);
        if !rel.ends_with(".edit") || j.entries.iter().any(|e| e.file == rel) {
            return err(StatusCode::FORBIDDEN, format!("{rel} is part of the edit journal and stays as it ran; write a new script to change more"));
        }
    }
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Err(e) = std::fs::write(&path, &body.source) {
        return err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
    }
    broadcast(&app, serde_json::json!({ "kind": "file", "path": body.path }));
    Json(serde_json::json!({ "ok": true })).into_response()
}

// ── session ────────────────────────────────────────────────────────────

async fn get_session(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    guard!(app, headers);
    let project = app.project.read().await;
    match project.as_ref() {
        Some(p) => Json(&p.session).into_response(),
        None => err(StatusCode::CONFLICT, "no project open"),
    }
}

/// One change to the session, as the mixer and older pages send it. It is
/// not applied as it is: it becomes a line of an edit script, which runs.
#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum PatchOp {
    Set { target: String, field: String, value: serde_json::Value },
    Insert { target: String, effect: serde_json::Value, index: Option<usize> },
    UpdateInsert { target: String, index: usize, effect: serde_json::Value },
    RemoveInsert { target: String, index: usize },
}

fn strip_head(target: &str) -> Result<String, String> {
    if target == "master" {
        return Ok("master".into());
    }
    if let Some(id) = target.strip_prefix("track:") {
        return Ok(format!("track {id}"));
    }
    if let Some(id) = target.strip_prefix("bus:") {
        return Ok(format!("bus {id}"));
    }
    Err(format!("target {target:?}: write master, track:<id> or bus:<id>"))
}

fn insert_from(v: &serde_json::Value) -> Result<Insert, String> {
    serde_json::from_value::<Insert>(v.clone()).map_err(|e| format!("effect: {e}"))
}

/// Patch operations as edit-script lines, one per operation.
pub fn ops_to_lines(ops: &[PatchOp]) -> Result<Vec<String>, String> {
    use crate::daw::edit::insert_words;
    let mut out = Vec::new();
    for op in ops {
        let line = match op {
            PatchOp::Set { target, field, value } => {
                let change = match field.as_str() {
                    "gain_db" => format!("gain = {}", value.as_f64().ok_or("gain_db needs a number")?),
                    "pan" => format!("pan = {}", value.as_f64().ok_or("pan needs a number")?),
                    "mute" => if value.as_bool().ok_or("mute needs true or false")? { "mute" } else { "unmute" }.to_string(),
                    "solo" => if value.as_bool().ok_or("solo needs true or false")? { "solo" } else { "unsolo" }.to_string(),
                    f => return Err(format!("field {f:?}: one of gain_db, pan, mute, solo")),
                };
                format!("{}: {change}", strip_head(target)?)
            }
            PatchOp::Insert { target, effect, index } => {
                let at = index.map(|i| format!(" at {i}")).unwrap_or_default();
                format!("{}: insert {}{at}", strip_head(target)?, insert_words(&insert_from(effect)?))
            }
            PatchOp::UpdateInsert { target, index, effect } => format!("{}: replace insert {index} with {}", strip_head(target)?, insert_words(&insert_from(effect)?)),
            PatchOp::RemoveInsert { target, index } => format!("{}: remove insert {index}", strip_head(target)?),
        };
        out.push(line);
    }
    Ok(out)
}

#[derive(Deserialize)]
struct PatchRequest {
    ops: Vec<PatchOp>,
    /// With a title the changes become a script of their own
    /// (`edits/NNNN-<title>.edit`); without, they join the "by hand" one.
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    by: Option<String>,
}

/// What a script run sends back to the page.
fn edit_refused(r: &crate::lang::CheckResult) -> Response {
    let first = r.diagnostics.iter().find(|d| d.severity == crate::lang::Severity::Error);
    let msg = first.map(|d| format!("line {}: {} ({})", d.line, d.message, d.remedy)).unwrap_or_else(|| "the script was refused".into());
    (StatusCode::UNPROCESSABLE_ENTITY, Json(serde_json::json!({ "error": msg, "diagnostics": r.diagnostics }))).into_response()
}

enum EditRun {
    New { title: String, source: String, by: String },
    Hand(Vec<String>),
    File(String),
}

/// Run an edit script against the open project and keep the result.
async fn run_edit(app: &Arc<App>, what: EditRun) -> Response {
    let mut project = app.project.write().await;
    let Some(p) = project.as_mut() else { return err(StatusCode::CONFLICT, "no project open") };
    let (dir, session) = (p.dir.clone(), p.session.clone());
    let ran = tokio::task::spawn_blocking(move || -> Result<(String, crate::daw::edit::Outcome), crate::lang::CheckResult> {
        use crate::daw::edit;
        match what {
            EditRun::New { title, source, by } => edit::run_new(&dir, &session, &title, &source, &by),
            EditRun::Hand(lines) => edit::run_hand(&dir, &session, &lines),
            EditRun::File(file) => {
                let j = edit::load_journal(&dir);
                if j.entries.iter().any(|e| e.file == file) {
                    return Err(edit_error(format!("{file} has already run; write a new script to change more")));
                }
                let text = std::fs::read_to_string(dir.join(&file)).map_err(|e| edit_error(format!("{file}: {e}")))?;
                let n = text.lines().count().max(1);
                edit::run_recorded(&dir, &session, &file, 1, n, "you").map(|o| (file, o))
            }
        }
    })
    .await;
    let (file, out) = match ran {
        Ok(Ok(x)) => x,
        Ok(Err(r)) => return edit_refused(&r),
        Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    p.session = out.session.clone();
    if let Err(e) = p.save() {
        return err(StatusCode::INTERNAL_SERVER_ERROR, e);
    }
    broadcast(app, serde_json::json!({ "kind": "session" }));
    broadcast(app, serde_json::json!({ "kind": "edits", "file": file }));
    broadcast(app, serde_json::json!({ "kind": "file", "path": file }));
    Json(serde_json::json!({ "file": file, "done": out.done, "samples": out.samples, "session": out.session })).into_response()
}

fn edit_error(m: String) -> crate::lang::CheckResult {
    crate::lang::CheckResult { accepted: false, diagnostics: vec![crate::lang::Diagnostic::error("rule:edit-run", m, "write a new script", 1)], declarations: Vec::new() }
}

async fn patch_session(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<PatchRequest>) -> Response {
    guard!(app, headers);
    let lines = match ops_to_lines(&body.ops) {
        Ok(l) => l,
        Err(e) => return err(StatusCode::UNPROCESSABLE_ENTITY, e),
    };
    let what = match body.title {
        Some(title) => EditRun::New { title, source: lines.join("\n"), by: body.by.unwrap_or_else(|| "assistant".into()) },
        None => EditRun::Hand(lines),
    };
    let r = run_edit(&app, what).await;
    // older callers read the session itself
    if r.status() != StatusCode::OK {
        return r;
    }
    match app.project.read().await.as_ref() {
        Some(p) => Json(&p.session).into_response(),
        None => err(StatusCode::CONFLICT, "no project open"),
    }
}

#[derive(Deserialize)]
struct EditRunRequest {
    #[serde(default)]
    source: Option<String>,
    #[serde(default)]
    title: Option<String>,
    /// Run a script already in edits/ (written in the editor).
    #[serde(default)]
    file: Option<String>,
    #[serde(default)]
    by: Option<String>,
}

async fn edits_run(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<EditRunRequest>) -> Response {
    guard!(app, headers);
    if let Some(file) = body.file {
        let file = file.replace('\\', "/");
        if !file.starts_with("edits/") || !file.ends_with(".edit") || file.contains("..") {
            return err(StatusCode::BAD_REQUEST, "run a script in edits/ (edits/<name>.edit)");
        }
        return run_edit(&app, EditRun::File(file)).await;
    }
    let Some(source) = body.source else { return err(StatusCode::BAD_REQUEST, "give the script's source or its file") };
    let title = body.title.filter(|t| !t.trim().is_empty()).unwrap_or_else(|| "edit".into());
    let by = match body.by.as_deref() {
        Some("assistant") => "assistant",
        _ => "you",
    };
    run_edit(&app, EditRun::New { title, source, by: by.into() }).await
}

#[derive(Deserialize)]
struct EditHandRequest {
    lines: Vec<String>,
}

async fn edits_hand(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<EditHandRequest>) -> Response {
    guard!(app, headers);
    if body.lines.is_empty() {
        return err(StatusCode::BAD_REQUEST, "no lines");
    }
    run_edit(&app, EditRun::Hand(body.lines)).await
}

async fn edits_check(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<PlanRequest>) -> Response {
    guard!(app, headers);
    let (session, dir) = match app.project.read().await.as_ref() {
        Some(p) => (p.session.clone(), p.dir.clone()),
        None => return err(StatusCode::CONFLICT, "no project open"),
    };
    let r = tokio::task::spawn_blocking(move || {
        let (out, res) = crate::daw::edit::dry_run(&body.source, &session, &dir);
        let done = out.map(|(o, _)| (o.done, o.samples)).unwrap_or_default();
        serde_json::json!({ "accepted": res.accepted, "diagnostics": res.diagnostics, "declarations": [], "summary": done.0, "samples": done.1 })
    })
    .await;
    match r {
        Ok(v) => Json(v).into_response(),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn edits_list(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    guard!(app, headers);
    let project = app.project.read().await;
    let Some(p) = project.as_ref() else { return err(StatusCode::CONFLICT, "no project open") };
    let j = crate::daw::edit::load_journal(&p.dir);
    let mut files: Vec<String> = std::fs::read_dir(crate::daw::edit::edits_dir(&p.dir))
        .map(|d| d.flatten().map(|e| format!("edits/{}", e.file_name().to_string_lossy())).filter(|f| f.ends_with(".edit")).collect())
        .unwrap_or_default();
    files.sort();
    let ran: std::collections::HashSet<&str> = j.entries.iter().map(|e| e.file.as_str()).collect();
    let unrun: Vec<&String> = files.iter().filter(|f| !ran.contains(f.as_str())).collect();
    Json(serde_json::json!({ "entries": j.entries, "files": files, "not_run": unrun, "redoable": j.undone.len() })).into_response()
}

async fn edits_undo(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    guard!(app, headers);
    let mut project = app.project.write().await;
    let Some(p) = project.as_mut() else { return err(StatusCode::CONFLICT, "no project open") };
    let dir = p.dir.clone();
    let r = tokio::task::spawn_blocking(move || crate::daw::edit::undo(&dir)).await;
    let (session, entry) = match r {
        Ok(Ok(x)) => x,
        Ok(Err(e)) => return err(StatusCode::CONFLICT, e),
        Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    p.session = session;
    if let Err(e) = p.save() {
        return err(StatusCode::INTERNAL_SERVER_ERROR, e);
    }
    broadcast(&app, serde_json::json!({ "kind": "session" }));
    broadcast(&app, serde_json::json!({ "kind": "edits", "file": entry.file }));
    broadcast(&app, serde_json::json!({ "kind": "file", "path": entry.file }));
    Json(serde_json::json!({ "undone": entry, "session": p.session, "redoable": crate::daw::edit::redoable(&p.dir) })).into_response()
}

/// Run again the edit the last undo took back.
async fn edits_redo(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    guard!(app, headers);
    let mut project = app.project.write().await;
    let Some(p) = project.as_mut() else { return err(StatusCode::CONFLICT, "no project open") };
    let (dir, session) = (p.dir.clone(), p.session.clone());
    let r = tokio::task::spawn_blocking(move || crate::daw::edit::redo(&dir, &session)).await;
    let (session, entry) = match r {
        Ok(Ok(x)) => x,
        Ok(Err(e)) => return err(StatusCode::CONFLICT, e),
        Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    p.session = session;
    if let Err(e) = p.save() {
        return err(StatusCode::INTERNAL_SERVER_ERROR, e);
    }
    broadcast(&app, serde_json::json!({ "kind": "session" }));
    broadcast(&app, serde_json::json!({ "kind": "edits", "file": entry.file }));
    broadcast(&app, serde_json::json!({ "kind": "file", "path": entry.file }));
    Json(serde_json::json!({ "redone": entry, "session": p.session, "redoable": crate::daw::edit::redoable(&p.dir) })).into_response()
}

/// Rebuild the session from the journal and compare it with the one open.
async fn edits_replay(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    guard!(app, headers);
    let (session, dir) = match app.project.read().await.as_ref() {
        Some(p) => (p.session.clone(), p.dir.clone()),
        None => return err(StatusCode::CONFLICT, "no project open"),
    };
    let r = tokio::task::spawn_blocking(move || {
        use crate::daw::edit::{replay, session_bytes};
        replay(&dir, false).map(|(s, matched)| (session_bytes(&s) == session_bytes(&session), matched))
    })
    .await;
    match r {
        Ok(Ok((same, matched))) => Json(serde_json::json!({
            "reproduced": same,
            "entries": matched.len(),
            "differs_at": matched.iter().position(|m| !m).map(|i| i + 1),
        }))
        .into_response(),
        Ok(Err(e)) => Json(serde_json::json!({ "reproduced": false, "error": e })).into_response(),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

/// Keep a whole-session change the kernel made in the journal.
fn journal_kernel_change(p: &Project, title: &str) {
    if let Err(e) = crate::daw::edit::record_snapshot(&p.dir, &p.session, title) {
        eprintln!("edits: could not record {title}: {e}");
    }
}

// ── arrangement and tags ───────────────────────────────────────────────

/// A project that has never been arranged is arranged (when it has a
/// reference, or stems that were exported whole); one without tags gets them;
/// one without a plans/ folder gets one, with an example.
async fn prepare_project(app: Arc<App>) {
    if let Some(p) = app.project.read().await.as_ref() {
        write_example_plan(&p.dir, &p.session);
    }
    let (needs_arrange, needs_tags) = {
        let project = app.project.read().await;
        let Some(p) = project.as_ref() else { return };
        let arranged = !p.session.sections.is_empty() || p.session.tracks.iter().any(|t| !t.clips.is_empty());
        (!arranged && !p.session.tracks.is_empty(), crate::daw::tags::load(&p.dir).is_none())
    };
    if needs_arrange {
        spawn_arrange(app);
    } else if needs_tags {
        tokio::spawn(async move {
            rebuild_tags(&app).await;
        });
    }
}

/// Arrange the open project in the background, then rebuild its tags.
/// Returns false when an arrangement is already running.
fn spawn_arrange(app: Arc<App>) -> bool {
    if app.arranging.swap(true, Ordering::SeqCst) {
        return false;
    }
    tokio::spawn(async move {
        let snapshot = app.project.read().await.as_ref().map(|p| (p.session.clone(), p.dir.clone()));
        let Some((mut session, dir)) = snapshot else {
            app.arranging.store(false, Ordering::SeqCst);
            return;
        };
        broadcast(&app, serde_json::json!({ "kind": "arrange", "state": "started" }));
        let progress_app = Arc::clone(&app);
        let result = tokio::task::spawn_blocking(move || {
            let mut last = std::time::Instant::now();
            crate::daw::arrange::arrange(&mut session, |f, what| {
                if last.elapsed().as_millis() > 200 || f >= 1.0 {
                    last = std::time::Instant::now();
                    broadcast(&progress_app, serde_json::json!({ "kind": "arrange", "state": "progress", "fraction": f, "what": what }));
                }
            })
            .map(|a| (session, a))
        })
        .await
        .unwrap_or_else(|e| Err(format!("arranging panicked: {e}")));
        match result {
            Ok((arranged, a)) => {
                {
                    let mut project = app.project.write().await;
                    if let Some(p) = project.as_mut().filter(|p| p.dir == dir) {
                        let backup = dir.join("session.before-arrange.json");
                        if !backup.exists() {
                            let _ = std::fs::copy(Project::session_path(&dir), &backup);
                        }
                        // take the clips, sections and order; keep any mix
                        // change made while the stems were being read
                        let mut tracks = Vec::new();
                        for t in &arranged.tracks {
                            if let Some(mut cur) = p.session.tracks.iter().find(|x| x.id == t.id).cloned() {
                                cur.clips = t.clips.clone();
                                tracks.push(cur);
                            }
                        }
                        for t in &p.session.tracks {
                            if !tracks.iter().any(|x| x.id == t.id) {
                                tracks.push(t.clone());
                            }
                        }
                        p.session.tracks = tracks;
                        p.session.sections = arranged.sections.clone();
                        if let Err(e) = p.save().map(|_| journal_kernel_change(p, "arranged")) {
                            broadcast(&app, serde_json::json!({ "kind": "arrange", "state": "failed", "error": e }));
                        }
                    }
                }
                let _ = crate::daw::arrange::save(&dir, &a);
                broadcast(&app, serde_json::json!({ "kind": "session" }));
                broadcast(&app, serde_json::json!({ "kind": "arrange", "state": "done", "summary": arrangement_summary(&a) }));
                rebuild_tags(&app).await;
            }
            Err(e) => broadcast(&app, serde_json::json!({ "kind": "arrange", "state": "failed", "error": e })),
        }
        app.arranging.store(false, Ordering::SeqCst);
    });
    true
}

/// The arrangement without its per-bar statistics.
fn arrangement_summary(a: &crate::daw::arrange::Arrangement) -> serde_json::Value {
    serde_json::json!({
        "bar_frames": a.bar_frames,
        "song_bars": a.song_bars,
        "stem_bars": a.stem_bars,
        "sections": a.sections,
        "repeats": a.repeats,
        "unexplained": a.unexplained,
        "own_fit_median": a.own_fit_median,
        "explained_threshold": a.explained_threshold,
        "clips": a.clips,
        "seconds": a.seconds,
    })
}

async fn rebuild_tags(app: &Arc<App>) -> Option<crate::daw::tags::Graph> {
    let (session, dir) = app.project.read().await.as_ref().map(|p| (p.session.clone(), p.dir.clone()))?;
    broadcast(app, serde_json::json!({ "kind": "tags", "state": "building" }));
    let g = tokio::task::spawn_blocking(move || {
        let arr = crate::daw::arrange::load(&dir).unwrap_or_default();
        let g = crate::daw::tags::build(&dir, &session, &arr);
        let _ = crate::daw::tags::save(&dir, &g);
        g
    })
    .await
    .ok()?;
    broadcast(app, serde_json::json!({ "kind": "tags", "state": "built", "stats": g.stats, "note": g.note }));
    Some(g)
}

/// Rebuild the tags a moment after the last deposit, once.
fn schedule_tags(app: &Arc<App>) {
    if app.tags_pending.swap(true, Ordering::SeqCst) {
        return;
    }
    let app = Arc::clone(app);
    tokio::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_secs(2)).await;
        app.tags_pending.store(false, Ordering::SeqCst);
        rebuild_tags(&app).await;
    });
}

async fn start_arrange(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    guard!(app, headers);
    match app.project.read().await.as_ref() {
        None => return err(StatusCode::CONFLICT, "no project open"),
        Some(p) => {
            // arranging reads every stem as a song-aligned file; derived files
            // (a swing, a pad print) are laid out by their clips instead
            let derived = crate::daw::pad::laid_out_by_clips(&p.session);
            if !derived.is_empty() {
                return err(
                    StatusCode::CONFLICT,
                    format!(
                        "{} track(s) play derived files laid out by their clips ({}{}), and they are already arranged. Arranging reads stems as song-aligned files and would misplace them; to re-arrange the original stems, restore a session saved before they were derived.",
                        derived.len(),
                        derived.iter().take(3).cloned().collect::<Vec<_>>().join(", "),
                        if derived.len() > 3 { ", ..." } else { "" }
                    ),
                );
            }
        }
    }
    if !spawn_arrange(Arc::clone(&app)) {
        return err(StatusCode::CONFLICT, "an arrangement is already running");
    }
    Json(serde_json::json!({ "started": true })).into_response()
}

async fn get_arrangement(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    guard!(app, headers);
    let dir = match app.project.read().await.as_ref() {
        Some(p) => p.dir.clone(),
        None => return err(StatusCode::CONFLICT, "no project open"),
    };
    match crate::daw::arrange::load(&dir) {
        Some(a) => Json(arrangement_summary(&a)).into_response(),
        None => Json(serde_json::json!({ "arranging": app.arranging.load(Ordering::SeqCst), "sections": [] })).into_response(),
    }
}

async fn get_tags(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    guard!(app, headers);
    let dir = match app.project.read().await.as_ref() {
        Some(p) => p.dir.clone(),
        None => return err(StatusCode::CONFLICT, "no project open"),
    };
    match crate::daw::tags::load(&dir) {
        Some(g) => Json(g).into_response(),
        None => err(StatusCode::NOT_FOUND, "no tags yet"),
    }
}

async fn build_tags(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    guard!(app, headers);
    match rebuild_tags(&app).await {
        Some(g) => Json(serde_json::json!({ "stats": g.stats, "note": g.note })).into_response(),
        None => err(StatusCode::CONFLICT, "no project open"),
    }
}

#[derive(Deserialize)]
struct ResolveRequest {
    words: String,
    #[serde(default)]
    pointer: crate::daw::tags::Pointer,
    #[serde(default)]
    guess: Vec<String>,
    /// Deposit the new words of a convergent determination (default yes).
    #[serde(default = "yes")]
    deposit: bool,
}

async fn resolve_tags(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<ResolveRequest>) -> Response {
    guard!(app, headers);
    let (session, dir) = match app.project.read().await.as_ref() {
        Some(p) => (p.session.clone(), p.dir.clone()),
        None => return err(StatusCode::CONFLICT, "no project open"),
    };
    let Some(g) = crate::daw::tags::load(&dir) else { return err(StatusCode::NOT_FOUND, "no tags yet: arrange the project or build its tags") };
    let mut det = crate::daw::tags::resolve(&g, &session, &body.words, &body.pointer, &body.guess);
    if body.deposit {
        crate::daw::tags::deposit_resolution(&dir, &g, &mut det, &body.words);
        if !det.deposited.is_empty() {
            schedule_tags(&app);
        }
    }
    // the entities themselves, so a caller need not fetch the graph
    let detail = |ids: &[String]| -> Vec<serde_json::Value> {
        ids.iter()
            .filter_map(|id| g.entities.iter().find(|e| &e.id == id))
            .map(|e| serde_json::json!({ "id": e.id, "kind": e.kind, "label": e.label, "bars": [e.start_bar + 1, e.end_bar], "words": e.words, "called": e.deposits }))
            .collect()
    };
    let class = detail(&det.class);
    let classes: Vec<Vec<serde_json::Value>> = det.classes.iter().map(|c| detail(c)).collect();
    Json(serde_json::json!({ "determination": det, "class": class, "classes": classes })).into_response()
}

#[derive(Deserialize)]
struct DepositRequest {
    entity: String,
    words: String,
    #[serde(default)]
    retract: bool,
}

async fn deposit_tags(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<DepositRequest>) -> Response {
    guard!(app, headers);
    let dir = match app.project.read().await.as_ref() {
        Some(p) => p.dir.clone(),
        None => return err(StatusCode::CONFLICT, "no project open"),
    };
    let words = crate::daw::tags::tokens(&body.words);
    if words.is_empty() {
        return err(StatusCode::UNPROCESSABLE_ENTITY, "no words to deposit");
    }
    if let Some(g) = crate::daw::tags::load(&dir) {
        if !g.entities.iter().any(|e| e.id == body.entity) {
            return err(StatusCode::NOT_FOUND, format!("no entity {}", body.entity));
        }
    }
    match crate::daw::tags::deposit(&dir, &body.entity, &words, if body.retract { "retract" } else { "user" }) {
        Ok(d) => {
            schedule_tags(&app);
            Json(d).into_response()
        }
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

// ── examples: reference audio, annotated ───────────────────────────────

async fn project_dir(app: &App) -> Option<(Session, PathBuf)> {
    app.project.read().await.as_ref().map(|p| (p.session.clone(), p.dir.clone()))
}

async fn list_examples(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    guard!(app, headers);
    let Some((_, dir)) = project_dir(&app).await else { return err(StatusCode::CONFLICT, "no project open") };
    Json(crate::daw::examples::list(&dir)).into_response()
}

#[derive(Deserialize)]
struct AddExample {
    name: String,
}

async fn add_example(State(app): State<Arc<App>>, headers: HeaderMap, Query(q): Query<AddExample>, body: axum::body::Bytes) -> Response {
    guard!(app, headers);
    let Some((_, dir)) = project_dir(&app).await else { return err(StatusCode::CONFLICT, "no project open") };
    let name = q.name.clone();
    match tokio::task::spawn_blocking(move || crate::daw::examples::import(&dir, &name, &body)).await {
        Ok(Ok(ex)) => {
            broadcast(&app, serde_json::json!({ "kind": "examples" }));
            broadcast(&app, serde_json::json!({ "kind": "file" }));
            Json(ex).into_response()
        }
        Ok(Err(e)) => err(StatusCode::UNPROCESSABLE_ENTITY, format!("{}: {e}", q.name)),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct NotesBody {
    regions: Vec<crate::daw::examples::Region>,
    hits: Vec<crate::daw::examples::Hit>,
}

async fn save_example_notes(
    State(app): State<Arc<App>>,
    headers: HeaderMap,
    axum::extract::Path(slug): axum::extract::Path<String>,
    Json(body): Json<NotesBody>,
) -> Response {
    guard!(app, headers);
    if !crate::daw::examples::safe_slug(&slug) {
        return err(StatusCode::BAD_REQUEST, "bad name");
    }
    let Some((_, dir)) = project_dir(&app).await else { return err(StatusCode::CONFLICT, "no project open") };
    let Some(mut ex) = crate::daw::examples::load(&dir, &slug) else { return err(StatusCode::NOT_FOUND, "no such example") };
    ex.notes.regions = body.regions;
    ex.notes.hits = body.hits;
    ex.notes.hits.sort_by(|a, b| a.t.total_cmp(&b.t));
    match crate::daw::examples::save_notes(&dir, &slug, &ex.notes) {
        Ok(()) => {
            broadcast(&app, serde_json::json!({ "kind": "examples", "slug": slug }));
            Json(ex).into_response()
        }
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn delete_example(State(app): State<Arc<App>>, headers: HeaderMap, axum::extract::Path(slug): axum::extract::Path<String>) -> Response {
    guard!(app, headers);
    if !crate::daw::examples::safe_slug(&slug) {
        return err(StatusCode::BAD_REQUEST, "bad name");
    }
    let Some((_, dir)) = project_dir(&app).await else { return err(StatusCode::CONFLICT, "no project open") };
    match crate::daw::examples::remove(&dir, &slug) {
        Ok(()) => {
            broadcast(&app, serde_json::json!({ "kind": "examples" }));
            broadcast(&app, serde_json::json!({ "kind": "file" }));
            Json(serde_json::json!({ "ok": true })).into_response()
        }
        Err(e) => err(StatusCode::NOT_FOUND, e),
    }
}

async fn example_peaks(State(app): State<Arc<App>>, headers: HeaderMap, axum::extract::Path(slug): axum::extract::Path<String>) -> Response {
    guard!(app, headers);
    if !crate::daw::examples::safe_slug(&slug) {
        return err(StatusCode::BAD_REQUEST, "bad name");
    }
    let Some((_, dir)) = project_dir(&app).await else { return err(StatusCode::CONFLICT, "no project open") };
    let path = crate::daw::examples::decoded(&dir, &slug);
    let r = tokio::task::spawn_blocking(move || {
        let frames = hound::WavReader::open(&path).map(|r| r.duration() as usize).map_err(|e| e.to_string())?;
        let per = (frames / 8000).max(128);
        render::peaks(&path, per).map(|p| (per, p))
    })
    .await;
    match r {
        Ok(Ok((per, peaks))) => Json(serde_json::json!({ "per": per, "peaks": peaks })).into_response(),
        Ok(Err(e)) => err(StatusCode::NOT_FOUND, e),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn media_example(
    State(app): State<Arc<App>>,
    axum::extract::Path(slug): axum::extract::Path<String>,
    Query(q): Query<TokenQuery>,
    req: Request,
) -> Response {
    if !ok(&app, req.headers(), q.t.as_deref()) {
        return denied();
    }
    if !crate::daw::examples::safe_slug(&slug) {
        return err(StatusCode::BAD_REQUEST, "bad name");
    }
    let Some((_, dir)) = project_dir(&app).await else { return err(StatusCode::CONFLICT, "no project open") };
    serve_file(crate::daw::examples::decoded(&dir, &slug), req).await
}

#[derive(Deserialize)]
struct Span {
    start: f64,
    end: f64,
}

async fn example_hits(
    State(app): State<Arc<App>>,
    headers: HeaderMap,
    axum::extract::Path(slug): axum::extract::Path<String>,
    Json(span): Json<Span>,
) -> Response {
    guard!(app, headers);
    if !crate::daw::examples::safe_slug(&slug) {
        return err(StatusCode::BAD_REQUEST, "bad name");
    }
    let Some((_, dir)) = project_dir(&app).await else { return err(StatusCode::CONFLICT, "no project open") };
    let path = crate::daw::examples::decoded(&dir, &slug);
    let r = tokio::task::spawn_blocking(move || {
        crate::daw::examples::read_stereo(&path).map(|(a, rate)| crate::daw::examples::suggest_hits(&a, rate, span.start, span.end))
    })
    .await;
    match r {
        Ok(Ok(h)) => Json(h).into_response(),
        Ok(Err(e)) => err(StatusCode::NOT_FOUND, e),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

/// What part of an example a profile reads: a region, the hits of one
/// label (within the region, if one is named), or a span.
#[derive(Deserialize, Default, Clone)]
struct Pick {
    #[serde(default)]
    region: Option<String>,
    #[serde(default)]
    hits: Option<String>,
    #[serde(default)]
    start: Option<f64>,
    #[serde(default)]
    end: Option<f64>,
}

fn reference_windows(ex: &crate::daw::examples::Example, pick: &Pick) -> Result<(Vec<(f64, f64)>, String, (f64, f64)), String> {
    let region = match &pick.region {
        Some(id) => Some(ex.notes.regions.iter().find(|r| &r.id == id || r.label == *id).ok_or(format!("no region {id} in {}", ex.slug))?),
        None => None,
    };
    let span = region.map(|r| (r.start, r.end)).or(pick.start.zip(pick.end));
    if let Some(label) = &pick.hits {
        let w = crate::daw::examples::hit_windows(&ex.notes.hits, label, span);
        if w.is_empty() {
            return Err(format!("no {label} hits marked{} in {}", region.map_or(String::new(), |r| format!(" in {:?}", r.label)), ex.slug));
        }
        let a = w.first().map_or(0.0, |x| x.0);
        let b = w.last().map_or(0.0, |x| x.1);
        return Ok((w, format!("the {label} hits{}", region.map_or(String::new(), |r| format!(" in {:?}", r.label))), span.unwrap_or((a, b))));
    }
    match span {
        Some((a, b)) if b > a => Ok((vec![(a, b)], region.map_or(format!("{a:.1}–{b:.1} s"), |r| format!("{:?}{}", r.label, if r.alone { " (alone)" } else { "" })), (a, b))),
        _ => Err("name a region, hits, or a start and end".into()),
    }
}

async fn example_profile(
    State(app): State<Arc<App>>,
    headers: HeaderMap,
    axum::extract::Path(slug): axum::extract::Path<String>,
    Json(pick): Json<Pick>,
) -> Response {
    guard!(app, headers);
    if !crate::daw::examples::safe_slug(&slug) {
        return err(StatusCode::BAD_REQUEST, "bad name");
    }
    let Some((_, dir)) = project_dir(&app).await else { return err(StatusCode::CONFLICT, "no project open") };
    let Some(ex) = crate::daw::examples::load(&dir, &slug) else { return err(StatusCode::NOT_FOUND, "no such example") };
    let r = tokio::task::spawn_blocking(move || -> Result<serde_json::Value, String> {
        let (windows, what, _) = reference_windows(&ex, &pick)?;
        let (a, rate) = crate::daw::examples::read_stereo(&crate::daw::examples::decoded(&dir, &slug))?;
        Ok(serde_json::json!({ "what": what, "bands": crate::daw::examples::BANDS, "profile": crate::daw::examples::profile(&a, rate, &windows) }))
    })
    .await;
    match r {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => err(StatusCode::UNPROCESSABLE_ENTITY, e),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct MatchRequest {
    example: String,
    #[serde(flatten)]
    pick: Pick,
    /// track:<id>, bus:<id> or master
    target: String,
    /// The part of the song to match, in seconds.
    from: f64,
    to: f64,
}

/// Match part of the session to an annotated example: profile both, propose
/// inserts, render with them, and measure again. Nothing is applied.
async fn match_example(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<MatchRequest>) -> Response {
    guard!(app, headers);
    if !crate::daw::examples::safe_slug(&body.example) {
        return err(StatusCode::BAD_REQUEST, "bad name");
    }
    let Some((session, dir)) = project_dir(&app).await else { return err(StatusCode::CONFLICT, "no project open") };
    let Some(ex) = crate::daw::examples::load(&dir, &body.example) else { return err(StatusCode::NOT_FOUND, "no such example") };
    if body.to <= body.from {
        return err(StatusCode::UNPROCESSABLE_ENTITY, "the range ends before it starts");
    }
    let started = std::time::Instant::now();
    let r = tokio::task::spawn_blocking(move || -> Result<serde_json::Value, String> {
        use crate::daw::examples as exm;
        let (windows, what, span) = reference_windows(&ex, &body.pick)?;
        let (ref_audio, ref_rate) = exm::read_stereo(&exm::decoded(&dir, &ex.slug))?;
        let reference = exm::profile(&ref_audio, ref_rate, &windows);
        let rate = session.sample_rate;
        let len = body.to - body.from;
        let solo = exm::alone(&session, &body.target)?;
        let before_audio = exm::render_part(&solo, body.from, body.to)?;
        let mut notes = Vec::new();
        // our windows: the same kind of hits in our part, or all of it
        let our_windows = match &body.pick.hits {
            Some(label) => {
                let found: Vec<exm::Hit> = exm::suggest_hits(&before_audio, rate, 0.0, len).into_iter().filter(|h| &h.label == label).collect();
                if found.is_empty() {
                    notes.push(format!("no {label} hits were found in your part, so all of it was compared"));
                    vec![(0.0, len)]
                } else {
                    notes.push(format!("{} {label} hits found in your part", found.len()));
                    exm::hit_windows(&found, label, None)
                }
            }
            None => vec![(0.0, len)],
        };
        let before = exm::profile(&before_audio, rate, &our_windows);
        if before.rms_db < -80.0 {
            return Err(format!("{} is silent between {} and {}: choose where it plays", body.target, crate::daw::plan::clock(body.from), crate::daw::plan::clock(body.to)));
        }
        let alone = body.pick.region.as_ref().and_then(|id| ex.notes.regions.iter().find(|r| &r.id == id || &r.label == id)).is_some_and(|r| r.alone || r.label.contains("alone"));
        if !alone && body.pick.hits.is_none() {
            notes.push("the reference region is a full mix, so its shape is the whole mix's, not one part's; a region where the part plays alone, or its hits, compare more closely".into());
        }
        let proposal = exm::propose(&body.target, &before, &reference, rate);
        notes.extend(proposal.notes.clone());
        let after_session = exm::with_inserts(&solo, &body.target, &proposal.inserts);
        let after_audio = exm::render_part(&after_session, body.from, body.to)?;
        let after = exm::profile(&after_audio, rate, &our_windows);
        let mix_after = exm::render_part(&exm::with_inserts(&session, &body.target, &proposal.inserts), body.from, body.to)?;

        // what to hear: the reference, yours before and after, and the mix after
        let slug = format!("match-{}", ex.slug);
        let folder = dir.join("bounces").join("plans").join(&slug);
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(&folder).map_err(|e| e.to_string())?;
        let (ra, rb) = ((span.0 * ref_rate as f64) as usize, ((span.1 * ref_rate as f64) as usize).min(ref_audio.len() / 2));
        render::write_wav(&folder.join("1-reference.wav"), ref_rate, &ref_audio[2 * ra.min(rb)..2 * rb])?;
        render::write_wav(&folder.join("2-before.wav"), rate, &before_audio)?;
        render::write_wav(&folder.join("3-after.wav"), rate, &after_audio)?;
        render::write_wav(&folder.join("4-mix-after.wav"), rate, &mix_after)?;
        let pass = |i: usize, name: &str, file: &str| {
            serde_json::json!({ "index": i, "name": name, "start": body.from, "end": body.to, "play": 2, "changes": [], "url": format!("/media/plan/{slug}/{file}"), "measurements": [] })
        };
        let d0 = exm::distance(&before.bands, &reference.bands);
        let d1 = exm::distance(&after.bands, &reference.bands);
        Ok(serde_json::json!({
            "example": ex.slug,
            "what": what,
            "target": body.target,
            "from": body.from,
            "to": body.to,
            "bands": exm::BANDS,
            "reference": reference,
            "before": before,
            "after": after,
            "distance_before": d0,
            "distance_after": d1,
            "ops": proposal.ops,
            "edit": serde_json::from_value::<Vec<PatchOp>>(serde_json::Value::Array(proposal.ops.clone())).ok().and_then(|o| ops_to_lines(&o).ok()).unwrap_or_default(),
            "notes": notes,
            "audition": {
                "name": format!("{} against {}", body.target, what),
                "slug": slug,
                "notes": [],
                "seconds": 0,
                "passes": [
                    pass(0, &format!("the reference: {what}"), "1-reference.wav"),
                    pass(1, "yours as it is", "2-before.wav"),
                    pass(2, "yours with the proposal", "3-after.wav"),
                    pass(3, "the whole mix with the proposal", "4-mix-after.wav"),
                ],
            },
        }))
    })
    .await;
    match r {
        Ok(Ok(mut v)) => {
            v["seconds"] = serde_json::json!(started.elapsed().as_secs_f64());
            Json(v).into_response()
        }
        Ok(Err(e)) => err(StatusCode::UNPROCESSABLE_ENTITY, e),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

// ── plans ──────────────────────────────────────────────────────────────

/// A first plan, written once into a project's plans/ folder.
fn write_example_plan(dir: &Path, s: &Session) {
    let plans = dir.join("plans");
    if plans.exists() {
        return;
    }
    let _ = std::fs::create_dir_all(&plans);
    let has = |id: &str| s.tracks.iter().any(|t| t.id == id);
    let body = if has("djembe-drums") && has("old-funk-drum-loop-drums") {
        r#"-- A plan: hear part of the song under changes, one pass after another.
-- Press Play plan (or ask the chat to play it). Each pass is rendered with
-- its changes and played as many times as it says, one after another.
--
-- Between 0:15 and 0:20 the hats, the funk drum loop and the radio voice
-- play. The djembe does not play there: it plays from 1:29.7 to 1:49 and
-- again from 2:57.9, so its pass loops at 1:30 instead.

plan hats, drums and the djembe
range 0:15 to 0:20          -- the loop (m:ss, seconds, or bars: range bars 12-15)
preroll 2s                  -- rendered first, so reverbs and delays are running

pass as it is
  play 2

pass a delay on the hats
  "the hats": delay beats 0.75 feedback 0.35 mix 0.3
  play 4

pass the drum loop drops out
  keep                                   -- start from the previous pass
  old-funk-drum-loop-drums: mute from 0:17
  play 4

pass a room on the drum loop instead
  old-funk-drum-loop-drums: reverb size 0.75 damping 0.4 mix 0.35
  master: limiter ceiling_db -1 input_db 3
  play 4

pass the djembe, dry then in a room
  range 1:30 to 1:35
  djembe-drums: reverb size 0.7 mix 0.4 from 1:32.5
  play 4
"#
        .to_string()
    } else {
        r#"-- A plan: hear part of the song under changes, one pass after another.
-- range <start> to <end>     the loop (m:ss, seconds, or `bars 12-15`)
-- pass <name>                one variation; `play 4` loops it four times
--   <track id | bus <id> | master | "the hats">: <change> [from <time>] [to <time>]
--   changes: mute, solo, gain -6, pan -0.5, or an effect with parameters:
--            eq, compressor, saturate, delay, reverb, width, limiter, clip
--   keep                     start from the previous pass's changes

range 0:00 to 0:08

pass as it is
  play 2
"#
        .to_string()
    };
    let _ = std::fs::write(plans.join("example.plan"), body);
}

#[derive(Deserialize)]
struct PlanRequest {
    source: String,
}

async fn check_plan(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<PlanRequest>) -> Response {
    guard!(app, headers);
    let (session, dir) = match app.project.read().await.as_ref() {
        Some(p) => (p.session.clone(), p.dir.clone()),
        None => return err(StatusCode::CONFLICT, "no project open"),
    };
    let graph = crate::daw::tags::load(&dir);
    let (plan, result) = crate::daw::plan::parse(&body.source, &session, graph.as_ref());
    let summary = plan.as_ref().map(|p| crate::daw::plan::describe(p, &session)).unwrap_or_default();
    let seconds: f64 = plan.as_ref().map_or(0.0, |p| p.passes.iter().map(|x| (x.end - x.start) * x.play.max(1) as f64).sum());
    Json(serde_json::json!({ "accepted": result.accepted, "diagnostics": result.diagnostics, "declarations": [], "summary": summary, "seconds": seconds })).into_response()
}

/// Render every pass of a plan and measure it. The page plays them.
async fn render_plan(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<PlanRequest>) -> Response {
    guard!(app, headers);
    let (session, dir) = match app.project.read().await.as_ref() {
        Some(p) => (p.session.clone(), p.dir.clone()),
        None => return err(StatusCode::CONFLICT, "no project open"),
    };
    let graph = crate::daw::tags::load(&dir);
    let (plan, result) = crate::daw::plan::parse(&body.source, &session, graph.as_ref());
    let Some(plan) = plan else {
        return (StatusCode::UNPROCESSABLE_ENTITY, Json(serde_json::json!({ "error": "the plan has errors", "diagnostics": result.diagnostics }))).into_response();
    };
    let started = std::time::Instant::now();
    let app2 = Arc::clone(&app);
    let out = tokio::task::spawn_blocking(move || -> Result<serde_json::Value, String> {
        let slug = crate::daw::session::slug(&plan.name);
        let folder = dir.join("bounces").join("plans").join(&slug);
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(&folder).map_err(|e| e.to_string())?;
        let rate = session.sample_rate as f64;
        let lines = crate::daw::plan::describe(&plan, &session);
        let mut passes = Vec::new();
        let mut notes = Vec::new();
        for (k, pass) in plan.passes.iter().enumerate() {
            broadcast(&app2, serde_json::json!({ "kind": "plan", "state": "rendering", "pass": k, "of": plan.passes.len(), "name": pass.name }));
            let variant = crate::daw::plan::realise(&session, pass, &dir, &folder.join("samples"))?;
            let (a, b) = ((pass.start * rate) as u64, (pass.end * rate) as u64);
            let (audio, n) = crate::daw::render::render_range(&variant, a, b, (plan.preroll * rate) as u64)?;
            notes.extend(n);
            let file = format!("pass-{}.wav", k + 1);
            let path = folder.join(&file);
            crate::daw::render::write_wav(&path, session.sample_rate, &audio)?;
            let summary = crate::integrations::analysis::analyse(&path);
            let keep = ["loudness.integrated", "loudness.short_term_max", "loudness.true_peak", "level.peak", "level.crest", "spectrum.centroid", "spectrum.low_ratio", "stereo.correlation"];
            let ms: Vec<_> = summary.measurements.into_iter().filter(|m| keep.contains(&m.channel.as_str())).collect();
            passes.push(serde_json::json!({
                "index": k,
                "name": pass.name,
                "start": pass.start,
                "end": pass.end,
                "play": pass.play,
                "changes": pass.changes.iter().map(|c| c.text.clone()).collect::<Vec<_>>(),
                "edits": pass.edits,
                "summary": lines.get(k),
                "url": format!("/media/plan/{slug}/{file}"),
                "measurements": ms,
            }));
        }
        // the passes are rendered: the samples their edit lines cut are not kept
        let _ = std::fs::remove_dir_all(folder.join("samples"));
        let report = serde_json::json!({ "name": plan.name, "slug": slug, "passes": passes, "notes": notes, "diagnostics": result.diagnostics });
        let _ = std::fs::write(folder.join("plan.json"), serde_json::to_vec_pretty(&report).unwrap_or_default());
        Ok(report)
    })
    .await
    .unwrap_or_else(|e| Err(format!("plan render panicked: {e}")));
    match out {
        Ok(mut report) => {
            report["seconds"] = serde_json::json!(started.elapsed().as_secs_f64());
            broadcast(&app, serde_json::json!({ "kind": "plan", "state": "rendered", "name": report["name"] }));
            // a slot's audition: its plans are now heard
            broadcast(&app, serde_json::json!({ "kind": "profile" }));
            Json(report).into_response()
        }
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

#[derive(Deserialize)]
struct PlayBars {
    /// Bars of the song, 1-based, inclusive.
    from: u32,
    to: u32,
    /// Seconds computed before the first bar, so that reverbs, delays and
    /// compressors are already running when it begins.
    #[serde(default)]
    preroll: Option<f64>,
}

/// The bars the transport is about to play, from the session as it is.
/// They are computed in memory and sent as they are: nothing is written to
/// the project, because the session and its edit scripts are the state and
/// this audio is only what they sound like now.
async fn play_bars(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<PlayBars>) -> Response {
    guard!(app, headers);
    let session = match app.project.read().await.as_ref() {
        Some(p) => p.session.clone(),
        None => return err(StatusCode::CONFLICT, "no project open"),
    };
    if body.from < 1 || body.to < body.from {
        return err(StatusCode::BAD_REQUEST, "bars count from 1, and the last is not before the first");
    }
    let preroll = body.preroll.unwrap_or(2.0).clamp(0.0, 30.0);
    let out = tokio::task::spawn_blocking(move || -> Result<(Vec<u8>, u64), String> {
        let rate = session.sample_rate as f64;
        // the frames a plan's `range bars A-B` covers, so both cut the same
        let (start, end) = crate::daw::plan::span(&["bars", &format!("{}-{}", body.from, body.to)], &session)?;
        let (a, b) = ((start * rate) as u64, (end * rate) as u64);
        let (audio, _) = render::render_range(&session, a, b, (preroll * rate) as u64)?;
        Ok((render::wav_bytes(session.sample_rate, &audio)?, a))
    })
    .await
    .unwrap_or_else(|e| Err(format!("playback panicked: {e}")));
    match out {
        Ok((bytes, start)) => (
            [
                (header::CONTENT_TYPE, HeaderValue::from_static("audio/wav")),
                (header::CACHE_CONTROL, HeaderValue::from_static("no-store")),
                (header::HeaderName::from_static("x-start-frame"), HeaderValue::from(start)),
            ],
            bytes,
        )
            .into_response(),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn media_plan(
    State(app): State<Arc<App>>,
    axum::extract::Path((slug, file)): axum::extract::Path<(String, String)>,
    Query(q): Query<TokenQuery>,
    req: Request,
) -> Response {
    if !ok(&app, req.headers(), q.t.as_deref()) {
        return denied();
    }
    if !safe_name(&slug) || !safe_name(&file) || !file.ends_with(".wav") {
        return err(StatusCode::BAD_REQUEST, "bad name");
    }
    let path = {
        let project = app.project.read().await;
        let Some(p) = project.as_ref() else { return err(StatusCode::CONFLICT, "no project open") };
        p.bounces().join("plans").join(&slug).join(&file)
    };
    let mut res = serve_file(path, req).await;
    res.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    res
}

// ── rendering ──────────────────────────────────────────────────────────

fn broadcast(app: &App, event: serde_json::Value) {
    let _ = app.core.tx.send(ServerMessage::App { event });
}

#[derive(Deserialize)]
struct RenderRequest {
    #[serde(default = "default_keep")]
    keep: Keep,
}

fn default_keep() -> Keep {
    Keep::Master
}

/// How many revisions keep their audio. Reports are kept for every one.
const KEEP_AUDIO: usize = 8;
/// How many of those keep their bus and track files too; older ones keep the master.
const KEEP_PARTS: usize = 2;

async fn start_render(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<RenderRequest>) -> Response {
    guard!(app, headers);
    let (session, dir, name) = {
        let project = app.project.read().await;
        let Some(p) = project.as_ref() else { return err(StatusCode::CONFLICT, "no project open") };
        (p.session.clone(), p.dir.clone(), p.name.clone())
    };
    if app.rendering.swap(true, Ordering::SeqCst) {
        return err(StatusCode::CONFLICT, "a render is already running");
    }
    let rev = render::next_revision(&dir.join("bounces"));
    let out = dir.join("bounces").join(&rev);
    let app2 = Arc::clone(&app);
    let rev2 = rev.clone();
    tokio::spawn(async move {
        broadcast(&app2, serde_json::json!({ "kind": "render", "state": "started", "revision": rev2 }));
        let progress_app = Arc::clone(&app2);
        let progress_rev = rev2.clone();
        let rt = tokio::runtime::Handle::current();
        let result = tokio::task::spawn_blocking(move || {
            render::render(&session, &out, body.keep, |f| {
                let ev = serde_json::json!({ "kind": "render", "state": "progress", "revision": progress_rev, "fraction": f });
                broadcast(&progress_app, ev.clone());
                let a = Arc::clone(&progress_app);
                rt.spawn(async move { *a.last_progress.lock().await = Some(ev) });
            })
            .map(|mut report| {
                report.margins = targets::margins(&dir.join("sangoma"), &report.bounces);
                let _ = std::fs::write(out.join("render.json"), serde_json::to_vec_pretty(&report).unwrap_or_default());
                // the mix this render heard, so the page can say what changed since
                let _ = std::fs::write(out.join("session.json"), serde_json::to_vec(&session).unwrap_or_default());
                report
            })
        })
        .await
        .unwrap_or_else(|e| Err(format!("render panicked: {e}")));
        match result {
            Ok(report) => {
                if let Some(p) = app2.project.read().await.as_ref() {
                    p.prune(KEEP_AUDIO, KEEP_PARTS);
                }
                commit_render(&app2, &name, &report).await;
                broadcast(&app2, serde_json::json!({ "kind": "render", "state": "done", "revision": rev2, "report": report }));
                spawn_distinctions(Arc::clone(&app2), name.clone(), report);
            }
            Err(e) => broadcast(&app2, serde_json::json!({ "kind": "render", "state": "failed", "revision": rev2, "error": e })),
        }
        *app2.last_progress.lock().await = None;
        app2.rendering.store(false, Ordering::SeqCst);
    });
    Json(serde_json::json!({ "revision": rev })).into_response()
}

async fn render_status(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    guard!(app, headers);
    Json(serde_json::json!({
        "rendering": app.rendering.load(Ordering::SeqCst),
        "progress": *app.last_progress.lock().await,
    }))
    .into_response()
}

/// One node per bounce, its measurements and margins as values; every
/// revision of a project's master accrues on the same node.
async fn commit_render(app: &App, project: &str, report: &RenderReport) {
    let deltas = {
        let mut rt = app.core.runtime.lock().await;
        for b in &report.bounces {
            let tau = format!("{project}.{}.{}", b.kind, b.id);
            rt.attach_chunk(&tau, "render");
            for m in &b.measurements {
                if let Ok(v) = Value::reading(m.channel.clone(), m.value, m.floor, m.unit.clone(), "render") {
                    rt.emit(&tau, v, Some(&tau));
                }
            }
            if let Ok(v) = Value::new(format!("{tau}.revision"), serde_json::json!(report.revision), 1.0, "", Kind::Finding, "render") {
                rt.emit(&tau, v, Some(&tau));
            }
        }
        for m in &report.margins {
            let Some((kind, id)) = m.bound_to.split_once(':') else { continue };
            let tau = format!("{project}.{kind}.{id}");
            rt.attach_chunk(&tau, "targets");
            let channel = format!("margin.{}.{}", m.construct, m.target);
            let value = match m.margin {
                Some(x) => Value::reading(channel, x, m.floor, "", "targets"),
                None => Value::new(channel, serde_json::json!(m.state), m.floor, "", Kind::Finding, "targets"),
            };
            if let Ok(v) = value {
                rt.emit(&tau, v, Some(&tau));
            }
        }
        for note in &report.notes {
            let tau = format!("{project}.master.master");
            if let Ok(v) = Value::new(format!("{tau}.note"), serde_json::json!(note), f64::MIN_POSITIVE, "", Kind::Anomaly, "render") {
                rt.emit(&tau, v, Some(&tau));
            }
        }
        let deltas = rt.drain_deltas();
        if let Err(e) = crate::persist::save(&app.core.workspace, &rt.snapshot()) {
            tracing::warn!("could not persist runtime: {e}");
        }
        deltas
    };
    if !deltas.is_empty() {
        let _ = app.core.tx.send(ServerMessage::Delta { deltas });
    }
}

/// Ask an assistant for the distinctions the master draws: the constructor
/// rung, now on a hosted model. Quality words are filtered at the boundary.
fn spawn_distinctions(app: Arc<App>, project: String, report: RenderReport) {
    let Some(provider) = app.assist.any() else { return };
    let Some(master) = report.bounces.iter().find(|b| b.kind == "master").cloned() else { return };
    tokio::spawn(async move {
        let Ok(model) = app.assist.default_model(provider).await else { return };
        let described: String = master
            .measurements
            .iter()
            .map(|m| format!("{} = {:.3} {} (resolved to {:.4})\n", m.channel, m.value, m.unit, m.floor))
            .collect();
        let messages = vec![Message { role: "user".into(), content: format!("{DISTINCTIONS_PROMPT}{described}") }];
        let tau = format!("{project}.master.master");
        let value = match app.assist.complete(provider, &model, &messages).await {
            Ok(reply) => {
                let tm = parse_term_map(&reply);
                if tm.distinctions.is_empty() {
                    return;
                }
                broadcast(&app, serde_json::json!({ "kind": "distinctions", "revision": report.revision, "distinctions": tm.distinctions, "model": model }));
                Value::new(format!("{tau}.distinctions"), serde_json::json!(tm.distinctions), 1.0, "", Kind::Finding, format!("model:{model}"))
            }
            Err(e) => Value::new(format!("{tau}.note"), serde_json::json!(format!("model rung: {e}")), f64::MIN_POSITIVE, "", Kind::Anomaly, "model"),
        };
        let deltas = {
            let mut rt = app.core.runtime.lock().await;
            rt.attach_chunk(&tau, "model");
            if let Ok(v) = value {
                rt.emit(&tau, v, Some(&tau));
            }
            let d = rt.drain_deltas();
            let _ = crate::persist::save(&app.core.workspace, &rt.snapshot());
            d
        };
        if !deltas.is_empty() {
            let _ = app.core.tx.send(ServerMessage::Delta { deltas });
        }
    });
}

async fn renders(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    guard!(app, headers);
    let project = app.project.read().await;
    match project.as_ref() {
        Some(p) => Json(p.renders()).into_response(),
        None => Json(Vec::<RenderReport>::new()).into_response(),
    }
}

#[derive(Deserialize)]
struct RevQuery {
    rev: Option<String>,
}

fn safe_name(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')) && !s.starts_with('.')
}

async fn frames(State(app): State<Arc<App>>, headers: HeaderMap, Query(q): Query<RevQuery>) -> Response {
    guard!(app, headers);
    let project = app.project.read().await;
    let Some(p) = project.as_ref() else { return err(StatusCode::CONFLICT, "no project open") };
    let rev = match q.rev {
        Some(r) if safe_name(&r) => r,
        Some(_) => return err(StatusCode::BAD_REQUEST, "bad revision"),
        None => match p.renders().first() {
            Some(r) => r.revision.clone(),
            None => return err(StatusCode::NOT_FOUND, "nothing rendered yet"),
        },
    };
    match std::fs::read(p.bounces().join(&rev).join("frames.json")) {
        Ok(b) => ([(header::CONTENT_TYPE, "application/json")], b).into_response(),
        Err(e) => err(StatusCode::NOT_FOUND, e.to_string()),
    }
}

/// Margins of the latest render against the targets as they are now, so
/// editing a `.sgn` shows its effect without rendering again.
async fn current_margins(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    guard!(app, headers);
    let project = app.project.read().await;
    let Some(p) = project.as_ref() else { return err(StatusCode::CONFLICT, "no project open") };
    let Some(latest) = p.renders().into_iter().next() else { return Json(Vec::<targets::Margin>::new()).into_response() };
    Json(serde_json::json!({
        "revision": latest.revision,
        "margins": targets::margins(&p.dir.join("sangoma"), &latest.bounces),
    }))
    .into_response()
}

#[derive(Deserialize)]
struct PeaksQuery {
    #[serde(default)]
    reference: bool,
    track: Option<String>,
    rev: Option<String>,
    file: Option<String>,
}

/// Waveform overview of a stem or a bounce, cached beside the project.
async fn peaks(State(app): State<Arc<App>>, headers: HeaderMap, Query(q): Query<PeaksQuery>) -> Response {
    guard!(app, headers);
    let (path, cache) = {
        let project = app.project.read().await;
        let Some(p) = project.as_ref() else { return err(StatusCode::CONFLICT, "no project open") };
        let cache_dir = p.dir.join(".cache").join("peaks");
        if q.reference {
            let Some(r) = &p.session.reference else { return err(StatusCode::NOT_FOUND, "no reference") };
            (PathBuf::from(&r.file), cache_dir.join("reference.json"))
        } else if let Some(id) = &q.track {
            let Some(t) = p.session.tracks.iter().find(|t| &t.id == id) else { return err(StatusCode::NOT_FOUND, "no such track") };
            {
                // keyed by the file too: a track whose file changed (a swing, a print) needs new peaks
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                t.file.hash(&mut h);
                (PathBuf::from(&t.file), cache_dir.join(format!("track-{}-{:016x}.json", t.id, h.finish())))
            }
        } else {
            match (&q.rev, &q.file) {
                (Some(r), Some(f)) if safe_name(r) && safe_name(f) => {
                    (p.bounces().join(r).join(f), cache_dir.join(format!("{r}-{f}.json")))
                }
                _ => return err(StatusCode::BAD_REQUEST, "give track, or rev and file"),
            }
        }
    };
    if let (Ok(c), Ok(src)) = (std::fs::metadata(&cache), std::fs::metadata(&path)) {
        if c.modified().ok() >= src.modified().ok() {
            if let Ok(b) = std::fs::read(&cache) {
                return ([(header::CONTENT_TYPE, "application/json")], b).into_response();
            }
        }
    }
    let result = tokio::task::spawn_blocking(move || {
        let p = render::peaks(&path, 1024)?;
        let body = serde_json::to_vec(&serde_json::json!({ "per": 1024, "peaks": p })).map_err(|e| e.to_string())?;
        if let Some(d) = cache.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        let _ = std::fs::write(&cache, &body);
        Ok::<_, String>(body)
    })
    .await
    .unwrap_or_else(|e| Err(e.to_string()));
    match result {
        Ok(b) => ([(header::CONTENT_TYPE, "application/json")], b).into_response(),
        Err(e) => err(StatusCode::NOT_FOUND, e),
    }
}

// ── media: audio for the browser's player, with range requests ─────────

async fn serve_file(path: PathBuf, req: Request) -> Response {
    use tower::ServiceExt;
    match tower_http::services::ServeFile::new(path).oneshot(req).await {
        Ok(r) => r.map(Body::new),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn media_stem(
    State(app): State<Arc<App>>,
    axum::extract::Path(id): axum::extract::Path<String>,
    Query(q): Query<TokenQuery>,
    req: Request,
) -> Response {
    if !ok(&app, req.headers(), q.t.as_deref()) {
        return denied();
    }
    let path = {
        let project = app.project.read().await;
        let Some(p) = project.as_ref() else { return err(StatusCode::CONFLICT, "no project open") };
        match p.session.tracks.iter().find(|t| t.id == id) {
            Some(t) => PathBuf::from(&t.file),
            None => return err(StatusCode::NOT_FOUND, "no such track"),
        }
    };
    serve_file(path, req).await
}

async fn media_bounce(
    State(app): State<Arc<App>>,
    axum::extract::Path((rev, file)): axum::extract::Path<(String, String)>,
    Query(q): Query<TokenQuery>,
    req: Request,
) -> Response {
    if !ok(&app, req.headers(), q.t.as_deref()) {
        return denied();
    }
    if !safe_name(&rev) || !safe_name(&file) || !(file.ends_with(".wav") || file == "session.json") {
        return err(StatusCode::BAD_REQUEST, "bad name");
    }
    let path = {
        let project = app.project.read().await;
        let Some(p) = project.as_ref() else { return err(StatusCode::CONFLICT, "no project open") };
        p.bounces().join(&rev).join(&file)
    };
    let mut res = serve_file(path, req).await;
    res.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    res
}

// ── the reference master ───────────────────────────────────────────────

#[derive(Serialize, Deserialize)]
struct ReferenceCache {
    file: String,
    bytes: u64,
    measurements: Vec<crate::integrations::analysis::Measurement>,
}

/// Measure the reference and build its frame table, once per file; both are
/// cached in the project's `.cache/`. Blocking: call from spawn_blocking.
fn reference_cache(dir: &Path, r: &crate::daw::session::Reference, tempo: f64) -> Result<ReferenceCache, String> {
    let cache = dir.join(".cache").join("reference-measurements.json");
    let frames = dir.join(".cache").join("reference-frames.json");
    let bytes = std::fs::metadata(&r.file).map(|m| m.len()).map_err(|e| format!("{}: {e}", r.file))?;
    if let Ok(b) = std::fs::read(&cache) {
        if let Ok(c) = serde_json::from_slice::<ReferenceCache>(&b) {
            if c.file == r.file && c.bytes == bytes && frames.is_file() {
                return Ok(c);
            }
        }
    }
    let summary = crate::integrations::analysis::analyse(Path::new(&r.file));
    if let Some(note) = summary.note {
        return Err(note);
    }
    let table = render::frame_table(Path::new(&r.file), tempo)?;
    let _ = std::fs::create_dir_all(dir.join(".cache"));
    std::fs::write(&frames, serde_json::to_vec(&table).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let c = ReferenceCache { file: r.file.clone(), bytes, measurements: summary.measurements };
    let _ = std::fs::write(&cache, serde_json::to_vec_pretty(&c).unwrap_or_default());
    Ok(c)
}

/// The open project's reference and its measurements (computed on first use).
pub async fn reference_measurements(app: &App) -> Option<(crate::daw::session::Reference, Vec<crate::integrations::analysis::Measurement>)> {
    let (dir, r, tempo) = {
        let project = app.project.read().await;
        let p = project.as_ref()?;
        (p.dir.clone(), p.session.reference.clone()?, p.session.tempo)
    };
    let r2 = r.clone();
    let c = tokio::task::spawn_blocking(move || reference_cache(&dir, &r2, tempo)).await.ok()?.ok()?;
    Some((r, c.measurements))
}

async fn get_reference(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    guard!(app, headers);
    match reference_measurements(&app).await {
        Some((r, m)) => Json(serde_json::json!({ "reference": r, "measurements": m })).into_response(),
        None => Json(serde_json::json!({ "reference": null, "measurements": [] })).into_response(),
    }
}

async fn reference_frames(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    guard!(app, headers);
    if reference_measurements(&app).await.is_none() {
        return err(StatusCode::NOT_FOUND, "no reference");
    }
    let project = app.project.read().await;
    let Some(p) = project.as_ref() else { return err(StatusCode::CONFLICT, "no project open") };
    match std::fs::read(p.dir.join(".cache").join("reference-frames.json")) {
        Ok(b) => ([(header::CONTENT_TYPE, "application/json")], b).into_response(),
        Err(e) => err(StatusCode::NOT_FOUND, e.to_string()),
    }
}

#[derive(Deserialize)]
struct SetReference {
    /// A WAV file; empty clears the reference.
    file: String,
    #[serde(default)]
    offset_seconds: f64,
}

async fn set_reference(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<SetReference>) -> Response {
    guard!(app, headers);
    let mut project = app.project.write().await;
    let Some(p) = project.as_mut() else { return err(StatusCode::CONFLICT, "no project open") };
    if body.file.trim().is_empty() {
        p.session.reference = None;
    } else {
        let path = PathBuf::from(body.file.trim().trim_matches('"'));
        let info = match import::wav_info(&path) {
            Ok(i) => i,
            Err(e) => return err(StatusCode::UNPROCESSABLE_ENTITY, format!("{}: {e}", path.display())),
        };
        p.session.reference = Some(crate::daw::session::Reference {
            name: path.file_stem().and_then(|s| s.to_str()).unwrap_or("reference").to_string(),
            file: path.display().to_string(),
            offset: (body.offset_seconds.max(0.0) * p.session.sample_rate as f64) as u64,
            frames: info.frames,
            channels: info.channels,
            sample_rate: info.sample_rate,
        });
    }
    if let Err(e) = p.save() {
        return err(StatusCode::INTERNAL_SERVER_ERROR, e);
    }
    journal_kernel_change(p, "reference set");
    broadcast(&app, serde_json::json!({ "kind": "session" }));
    Json(serde_json::json!({ "ok": true })).into_response()
}

async fn media_reference(State(app): State<Arc<App>>, Query(q): Query<TokenQuery>, req: Request) -> Response {
    if !ok(&app, req.headers(), q.t.as_deref()) {
        return denied();
    }
    let path = {
        let project = app.project.read().await;
        match project.as_ref().and_then(|p| p.session.reference.as_ref()) {
            Some(r) => PathBuf::from(&r.file),
            None => return err(StatusCode::NOT_FOUND, "no reference"),
        }
    };
    serve_file(path, req).await
}

// ── assistants ─────────────────────────────────────────────────────────

async fn providers(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    guard!(app, headers);
    Json(app.assist.providers()).into_response()
}

#[derive(Deserialize)]
struct KeyRequest {
    provider: String,
    /// The key; empty or missing removes it.
    key: Option<String>,
}

/// Set a provider's key from the page. It is written to keys.env in the
/// studio home and then tried against the provider's model list, so a
/// mistyped key is reported at once. The key never comes back.
async fn set_key(State(app): State<Arc<App>>, headers: HeaderMap, Json(req): Json<KeyRequest>) -> Response {
    guard!(app, headers);
    let file = app.home.join("keys.env");
    if let Err(e) = app.assist.set_key(&file, &req.provider, req.key.as_deref()).await {
        return err(StatusCode::BAD_REQUEST, e);
    }
    let removed = req.key.as_deref().map(str::trim).unwrap_or("").is_empty();
    let check = if removed {
        None
    } else {
        Some(match app.assist.models(&req.provider).await {
            Ok(m) => serde_json::json!({ "ok": true, "models": m.len() }),
            Err(e) => serde_json::json!({ "ok": false, "error": e }),
        })
    };
    Json(serde_json::json!({ "providers": app.assist.providers(), "check": check })).into_response()
}

/// Stop the studio (the page's Quit). The answer goes out first.
async fn quit(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    guard!(app, headers);
    if app.rendering.load(Ordering::SeqCst) {
        return err(StatusCode::CONFLICT, "a render is running; quit when it has finished");
    }
    let file = instance_file(&app.home);
    tokio::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        let _ = std::fs::remove_file(file);
        println!("  quit from the page");
        std::process::exit(0);
    });
    Json(serde_json::json!({ "ok": true })).into_response()
}

#[derive(Deserialize)]
struct ModelsQuery {
    provider: String,
}

async fn models(State(app): State<Arc<App>>, headers: HeaderMap, Query(q): Query<ModelsQuery>) -> Response {
    guard!(app, headers);
    match app.assist.models(&q.provider).await {
        Ok(models) => {
            let default = assist::pick_default(&q.provider, &models);
            Json(serde_json::json!({ "models": models, "default": default })).into_response()
        }
        Err(e) => err(StatusCode::BAD_GATEWAY, e),
    }
}

#[derive(Deserialize)]
struct ChatRequest {
    provider: String,
    model: Option<String>,
    /// The conversation as the provider sees it: user, assistant (with any
    /// tool_calls) and tool messages, passed through unchanged.
    messages: Vec<serde_json::Value>,
    /// Offer the studio's tools (default true).
    #[serde(default = "yes")]
    tools: bool,
    /// What the page can see: the open file, its diagnostics, a selection.
    #[serde(default)]
    context: serde_json::Value,
}

/// What the studio tells the assistant, on top of the page's own context.
async fn studio_context(app: &App) -> String {
    let project = app.project.read().await;
    let Some(p) = project.as_ref() else { return "No project is open.".into() };
    let s = &p.session;
    let mut out = format!(
        "Project {} — {} Hz, {} BPM, {} tracks, length {:.1} s.\n\nBuses:\n",
        p.name,
        s.sample_rate,
        s.tempo,
        s.tracks.len(),
        s.length() as f64 / s.sample_rate.max(1) as f64
    );
    let fx = |st: &Strip| -> String {
        let v: Vec<String> = st
            .inserts
            .iter()
            .enumerate()
            .map(|(i, x)| format!("{i}:{}{}", x.effect.kind(), if x.bypass { "(bypassed)" } else { "" }))
            .collect();
        format!("gain {:+.1} dB, pan {:+.2}{}{}, inserts [{}]", st.gain_db, st.pan, if st.mute { ", muted" } else { "" }, if st.solo { ", solo" } else { "" }, v.join(", "))
    };
    for b in &s.buses {
        out.push_str(&format!("- bus:{} — {}\n", b.id, fx(&b.strip)));
    }
    out.push_str(&format!("- master — {}\n\nTracks (id, bus, where it plays in bars, strip):\n", fx(&s.master)));
    let bar = s.bar_frames();
    for t in &s.tracks {
        let spans: Vec<String> = t
            .placed()
            .iter()
            .map(|c| format!("{}–{}", (c.start as f64 / bar).floor() as u64 + 1, (c.end() as f64 / bar).ceil() as u64))
            .collect();
        out.push_str(&format!("- track:{} → {} bars [{}] — {}\n", t.id, t.bus, spans.join(", "), fx(&t.strip)));
    }
    if !s.sections.is_empty() {
        let secs = bar / s.sample_rate as f64;
        out.push_str("\nThe song's form (bars counted from 1; a section ends before its end bar):\n");
        for x in &s.sections {
            let src = match x.source.as_str() {
                "repeat" => " — clips repeat earlier stem bars here",
                "reference" => " — only the reference holds this; no stem plays it",
                _ => "",
            };
            out.push_str(&format!(
                "- section:{} \"{}\" ({}) bars {}–{} ({:.1}–{:.1} s){src}\n",
                x.id,
                x.name,
                x.kind,
                x.start_bar + 1,
                x.end_bar,
                x.start_bar as f64 * secs,
                x.end_bar as f64 * secs
            ));
        }
    }
    if let Some(g) = crate::daw::tags::load(&p.dir) {
        out.push_str(&format!(
            "\nTags: {} entities (buses, tracks, clips, sections) in a knowledge graph with {} witnessed values and {} concepts; {:.0}% of entity pairs told apart; deposit record {}. Use the resolve tool to find what the user means.\n",
            g.stats.entities,
            g.values.len(),
            g.concepts.len(),
            g.stats.value * 100.0,
            g.stats.record
        ));
    }
    if let Some(r) = p.renders().into_iter().next() {
        out.push_str(&format!("\nLatest render {} (measurements, value ± floor):\n", r.revision));
        for b in &r.bounces {
            let ms: Vec<String> = b
                .measurements
                .iter()
                .filter(|m| m.channel.starts_with("loudness") || ["level.peak", "level.crest", "spectrum.centroid", "spectrum.low_ratio", "stereo.correlation"].contains(&m.channel.as_str()))
                .map(|m| format!("{}={:.3}±{:.4}", m.channel.trim_start_matches("loudness.").trim_start_matches("level.").trim_start_matches("spectrum.").trim_start_matches("stereo."), m.value, m.floor))
                .collect();
            out.push_str(&format!("- {}:{} {}\n", b.kind, b.id, ms.join(" ")));
        }
        let margins = targets::margins(&p.dir.join("sangoma"), &r.bounces);
        if !margins.is_empty() {
            out.push_str("\nMargins against the targets as written now (positive = inside):\n");
            for m in margins {
                match m.margin {
                    Some(x) => out.push_str(&format!("- {}:{} {} {} {} → value {:.3}, margin {:+.3} ± {:.4}, {}\n", m.file, m.construct, m.target, m.relation, m.bound, m.value.unwrap_or(f64::NAN), x, m.floor, m.state)),
                    None => out.push_str(&format!("- {}:{} {} {} {} → {}\n", m.file, m.construct, m.target, m.relation, m.bound, m.state)),
                }
            }
        }
    } else {
        out.push_str("\nNothing has been rendered yet.\n");
    }
    drop(project);
    if let Some((r, ms)) = reference_measurements(app).await {
        let rate = r.sample_rate.max(1) as f64;
        let line: Vec<String> = ms
            .iter()
            .filter(|m| m.channel.starts_with("loudness") || ["level.peak", "level.crest", "spectrum.centroid", "spectrum.low_ratio", "stereo.correlation"].contains(&m.channel.as_str()))
            .map(|m| format!("{}={:.3}±{:.4}", m.channel, m.value, m.floor))
            .collect();
        out.push_str(&format!(
            "\nReference (the released master, \"{}\"): starts at {:.2} s, {:.1} s long. Measured: {}\n",
            r.name,
            r.offset as f64 / rate,
            r.frames as f64 / rate,
            line.join(" ")
        ));
    } else {
        out.push_str("\nNo reference master is set.\n");
    }
    out
}

async fn chat(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<ChatRequest>) -> Response {
    guard!(app, headers);
    let model = match body.model.filter(|m| !m.is_empty()) {
        Some(m) => m,
        None => match app.assist.default_model(&body.provider).await {
            Ok(m) => m,
            Err(e) => return err(StatusCode::BAD_GATEWAY, e),
        },
    };
    let system = format!(
        "{}\n{}\nThe studio now:\n{}\n\nWhat the user's editor shows:\n{}",
        assist::SYSTEM,
        crate::lang::sangoma::operator_reference(),
        studio_context(&app).await,
        serde_json::to_string_pretty(&body.context).unwrap_or_default()
    );
    let mut messages = vec![serde_json::json!({ "role": "system", "content": system })];
    messages.extend(
        body.messages
            .into_iter()
            .filter(|m| matches!(m["role"].as_str(), Some("user" | "assistant" | "tool"))),
    );
    let tools = body.tools.then(assist::tools);

    let (tx, rx) = mpsc::channel(64);
    let app2 = Arc::clone(&app);
    let provider = body.provider.clone();
    let model2 = model.clone();
    tokio::spawn(async move { app2.assist.stream(&provider, &model2, messages, tools, tx).await });

    let head = futures_util::stream::once(async move {
        Ok::<_, std::convert::Infallible>(Event::default().event("model").data(model))
    });
    let rest = futures_util::stream::unfold(rx, |mut rx| async move {
        let ev = rx.recv().await?;
        let data = serde_json::to_string(&ev).unwrap_or_default();
        Some((Ok::<_, std::convert::Infallible>(Event::default().data(data)), rx))
    });
    use futures_util::StreamExt;
    Sse::new(head.chain(rest)).keep_alive(KeepAlive::default()).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::daw::session::{Bus, Effect, Track};

    fn session() -> Session {
        Session {
            name: "t".into(),
            sample_rate: 48_000,
            tempo: 120.0,
            tracks: vec![Track {
                id: "kick".into(),
                name: "Kick".into(),
                file: "k.wav".into(),
                role: "drums".into(),
                colour: "#fff".into(),
                offset: 0,
                frames: 10,
                channels: 1,
                bus: "drums".into(),
                clips: Vec::new(),
                strip: Strip::default(),
            }],
            buses: vec![Bus { id: "drums".into(), name: "drums".into(), colour: "#fff".into(), strip: Strip::default() }],
            master: Strip::default(),
            tail_seconds: 1.0,
            reference: None,
            sections: Vec::new(),
            key: None,
            loop_bars: None,
        }
    }

    #[test]
    fn a_patch_becomes_edit_lines_that_run_whole_or_not_at_all() {
        let s = session();
        let ops: Vec<PatchOp> = serde_json::from_str(
            r#"[{"op":"set","target":"track:kick","field":"gain_db","value":-3},
                {"op":"insert","target":"bus:drums","effect":{"type":"compressor","ratio":2}},
                {"op":"insert","target":"master","effect":{"type":"limiter"}},
                {"op":"set","target":"track:kick","field":"mute","value":true}]"#,
        )
        .unwrap();
        let lines = ops_to_lines(&ops).unwrap();
        assert_eq!(lines, vec!["track kick: gain = -3", "bus drums: insert compressor ratio 2", "master: insert limiter", "track kick: mute"]);
        let (out, res) = crate::daw::edit::dry_run(&lines.join("\n"), &s, &std::env::temp_dir());
        assert!(res.accepted, "{:?}", res.diagnostics);
        let n = out.unwrap().0.session;
        assert_eq!(n.tracks[0].strip.gain_db, -3.0);
        assert_eq!(n.buses[0].strip.inserts.len(), 1);
        assert!(matches!(n.master.inserts[0].effect, Effect::Limiter(_)));

        let bad: Vec<PatchOp> =
            serde_json::from_str(r#"[{"op":"set","target":"track:nobody","field":"gain_db","value":1}]"#).unwrap();
        let lines = ops_to_lines(&bad).unwrap();
        assert!(!crate::daw::edit::check(&lines.join("\n"), &s, &std::env::temp_dir()).accepted);
    }

    #[test]
    fn project_paths_stay_inside_and_are_text() {
        let d = PathBuf::from("/p");
        assert!(project_path(&d, "sangoma/master.sgn").is_some());
        assert!(project_path(&d, "session.json").is_some());
        assert!(project_path(&d, "../x.sgn").is_none());
        assert!(project_path(&d, ".cache/peaks/a.json").is_none());
        assert!(project_path(&d, "bounces/r0001/master.wav").is_none());
        assert!(project_path(&d, "C:/Windows/x.txt").is_none());
    }
}

// ── the effect pad ─────────────────────────────────────────────────────

#[derive(Deserialize)]
struct PadQuery {
    track: String,
    from: u64,
    to: u64,
    t: Option<String>,
}

fn wav_response(bytes: Vec<u8>) -> Response {
    ([(header::CONTENT_TYPE, "audio/wav"), (header::CACHE_CONTROL, "no-store")], bytes).into_response()
}

/// A track's own clips over a span, as they sit in the song (before its
/// inserts and fader): what the pad plays, what a print replaces, and what
/// Alt+click in the arrangement plays.
async fn pad_source(State(app): State<Arc<App>>, headers: HeaderMap, Query(q): Query<PadQuery>) -> Response {
    if !ok(&app, &headers, q.t.as_deref()) {
        return denied();
    }
    let Some((session, _)) = project_dir(&app).await else { return err(StatusCode::CONFLICT, "no project open") };
    if let Err(e) = crate::daw::pad::check_span(&session, q.from, q.to) {
        return err(StatusCode::BAD_REQUEST, e);
    }
    let Some(t) = session.tracks.iter().find(|t| t.id == q.track).cloned() else { return err(StatusCode::NOT_FOUND, "no such track") };
    let rate = session.sample_rate;
    let out = tokio::task::spawn_blocking(move || {
        let data = crate::daw::pad::track_span(&t, q.from, q.to)?;
        crate::daw::pad::wav_bytes(t.channels.max(1) as usize, rate, &data)
    })
    .await
    .unwrap_or_else(|e| Err(e.to_string()));
    match out {
        Ok(b) => wav_response(b),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

/// The song over a span without one track, so the pad plays in context.
async fn pad_bed(State(app): State<Arc<App>>, headers: HeaderMap, Query(q): Query<PadQuery>) -> Response {
    if !ok(&app, &headers, q.t.as_deref()) {
        return denied();
    }
    let Some((session, _)) = project_dir(&app).await else { return err(StatusCode::CONFLICT, "no project open") };
    if let Err(e) = crate::daw::pad::check_span(&session, q.from, q.to) {
        return err(StatusCode::BAD_REQUEST, e);
    }
    let rate = session.sample_rate;
    let out = tokio::task::spawn_blocking(move || {
        let data = crate::daw::pad::bed(&session, &q.track, q.from, q.to)?;
        crate::daw::pad::wav_bytes(2, rate, &data)
    })
    .await
    .unwrap_or_else(|e| Err(e.to_string()));
    match out {
        Ok(b) => wav_response(b),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

#[derive(Deserialize)]
struct PrintQuery {
    track: String,
    start: u64,
    #[serde(default)]
    note: String,
}

/// The pad's output (a WAV body) becomes the track's audio from `start`.
async fn pad_print(State(app): State<Arc<App>>, headers: HeaderMap, Query(q): Query<PrintQuery>, body: axum::body::Bytes) -> Response {
    guard!(app, headers);
    let (channels, rate, audio) = match crate::daw::pad::read_bytes(&body) {
        Ok(x) => x,
        Err(e) => return err(StatusCode::BAD_REQUEST, e),
    };
    let mut project = app.project.write().await;
    let Some(p) = project.as_mut() else { return err(StatusCode::CONFLICT, "no project open") };
    if rate != p.session.sample_rate {
        return err(StatusCode::UNPROCESSABLE_ENTITY, format!("the print is {rate} Hz; the session is {} Hz", p.session.sample_rate));
    }
    let dir = p.dir.clone();
    let mut next = p.session.clone();
    let report = match tokio::task::block_in_place(|| crate::daw::pad::print(&dir, &mut next, &q.track, q.start, channels, &audio, &q.note)) {
        Ok(r) => r,
        Err(e) => return err(StatusCode::UNPROCESSABLE_ENTITY, e),
    };
    p.session = next;
    if let Err(e) = p.save() {
        return err(StatusCode::INTERNAL_SERVER_ERROR, e);
    }
    journal_kernel_change(p, "pad take printed");
    broadcast(&app, serde_json::json!({ "kind": "session" }));
    broadcast(&app, serde_json::json!({ "kind": "file" }));
    Json(serde_json::json!({ "print": report, "session": p.session })).into_response()
}

/// Put back the track the last print changed.
async fn pad_undo(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    guard!(app, headers);
    let mut project = app.project.write().await;
    let Some(p) = project.as_mut() else { return err(StatusCode::CONFLICT, "no project open") };
    let dir = p.dir.clone();
    let mut next = p.session.clone();
    let entry = match crate::daw::pad::undo(&dir, &mut next) {
        Ok(e) => e,
        Err(e) => return err(StatusCode::CONFLICT, e),
    };
    p.session = next;
    if let Err(e) = p.save() {
        return err(StatusCode::INTERNAL_SERVER_ERROR, e);
    }
    journal_kernel_change(p, "pad take undone");
    broadcast(&app, serde_json::json!({ "kind": "session" }));
    Json(serde_json::json!({ "undone": entry, "session": p.session })).into_response()
}

async fn pad_history(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    guard!(app, headers);
    let Some((_, dir)) = project_dir(&app).await else { return err(StatusCode::CONFLICT, "no project open") };
    Json(crate::daw::pad::history(&dir)).into_response()
}

/// Which touchpad the kernel can read, without reading it.
async fn touchpad_info(State(app): State<Arc<App>>, headers: HeaderMap, Query(q): Query<TokenQuery>) -> Response {
    if !ok(&app, &headers, q.t.as_deref()) {
        return denied();
    }
    Json(tokio::task::block_in_place(crate::touchpad::info)).into_response()
}

/// The fingers on the touchpad while the pad listens: an `info` event, then
/// one `frame` event per touchpad frame. Reading stops a second after the
/// last listener goes. The token may ride in the query (EventSource sends
/// no headers).
async fn touchpad_stream(State(app): State<Arc<App>>, headers: HeaderMap, Query(q): Query<TokenQuery>) -> Response {
    if !ok(&app, &headers, q.t.as_deref()) {
        return denied();
    }
    let sub = match tokio::task::block_in_place(crate::touchpad::subscribe) {
        Ok(s) => s,
        Err(e) => return err(StatusCode::SERVICE_UNAVAILABLE, e),
    };
    let info = serde_json::to_string(&sub.info).unwrap_or_default();
    let head = futures_util::stream::once(async move { Ok::<_, std::convert::Infallible>(Event::default().event("info").data(info)) });
    let rest = futures_util::stream::unfold(sub.frames, |mut rx| async move {
        loop {
            match rx.recv().await {
                Ok(f) => {
                    let data = serde_json::to_string(&f).unwrap_or_default();
                    return Some((Ok::<_, std::convert::Infallible>(Event::default().event("frame").data(data)), rx));
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                Err(_) => return None,
            }
        }
    });
    use futures_util::StreamExt;
    Sse::new(head.chain(rest)).keep_alive(KeepAlive::default()).into_response()
}

#[derive(Deserialize)]
struct TakeMove {
    /// Frames from the start of the span.
    p: f64,
    x: f64,
    y: f64,
    touch: f64,
    program: i32,
}

#[derive(Deserialize)]
struct TakeRequest {
    track: String,
    from_bar: u32,
    to_bar: u32,
    moves: Vec<TakeMove>,
}

/// The errors of a check, one per line, for a refusal.
fn refusals(res: &crate::lang::CheckResult) -> String {
    res.diagnostics
        .iter()
        .filter(|d| d.severity == crate::lang::Severity::Error)
        .map(|d| format!("line {}: {} ({})", d.line, d.message, d.remedy))
        .collect::<Vec<_>>()
        .join("; ")
}

/// A pad take becomes code: written to sangoma/takes/<track>-<n>.sgn as a
/// construct, checked, and printed into the track by rendering that file.
async fn pad_take(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<TakeRequest>) -> Response {
    guard!(app, headers);
    let mut project = app.project.write().await;
    let Some(p) = project.as_mut() else { return err(StatusCode::CONFLICT, "no project open") };
    let Some(track) = p.session.tracks.iter().find(|t| t.id == body.track).cloned() else { return err(StatusCode::NOT_FOUND, "no such track") };
    if body.from_bar < 1 || body.to_bar < body.from_bar {
        return err(StatusCode::BAD_REQUEST, "bars count from 1, and the last is not before the first");
    }
    let moves: Vec<sangoma_dsp::take::Move> =
        body.moves.iter().map(|m| sangoma_dsp::take::Move { frame: m.p, x: m.x, y: m.y, touch: m.touch, program: m.program }).collect();
    let dir = p.dir.clone();
    let (path, n) = crate::daw::construct::next_take_path(&dir, &track.id);
    let source = match crate::daw::construct::take_source(&p.session, &track, (body.from_bar, body.to_bar), &moves, n) {
        Ok(s) => s,
        Err(e) => return err(StatusCode::UNPROCESSABLE_ENTITY, e),
    };
    let prog = match sangoma::parse(&source) {
        Ok(prog) => prog,
        Err(d) => return err(StatusCode::INTERNAL_SERVER_ERROR, format!("the take did not parse: {}", d.message)),
    };
    let res = sangoma::check(&prog, 0.8, 0.001);
    if !res.accepted {
        return err(StatusCode::INTERNAL_SERVER_ERROR, format!("the take did not check: {}", refusals(&res)));
    }
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Err(e) = std::fs::write(&path, &source) {
        return err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
    }
    let mut next = p.session.clone();
    let report = match tokio::task::block_in_place(|| crate::daw::construct::print(&dir, &mut next, &prog.constructs[0])) {
        Ok(r) => r,
        Err(e) => {
            let _ = std::fs::remove_file(&path);
            return err(StatusCode::UNPROCESSABLE_ENTITY, e);
        }
    };
    p.session = next;
    if let Err(e) = p.save() {
        return err(StatusCode::INTERNAL_SERVER_ERROR, e);
    }
    journal_kernel_change(p, "take printed");
    let rel = path.strip_prefix(&dir).unwrap_or(&path).to_string_lossy().replace('\\', "/");
    broadcast(&app, serde_json::json!({ "kind": "session" }));
    broadcast(&app, serde_json::json!({ "kind": "file", "path": rel }));
    Json(serde_json::json!({ "print": report, "session": p.session, "file": rel, "source": source })).into_response()
}

#[derive(Deserialize)]
struct SangomaPrintRequest {
    /// A .sgn file in the project.
    path: String,
    /// Which construct, when the file has more than one that renders.
    #[serde(default)]
    construct: Option<String>,
}

/// Render a construct of a .sgn file and print it where it says.
async fn sangoma_print(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<SangomaPrintRequest>) -> Response {
    guard!(app, headers);
    let mut project = app.project.write().await;
    let Some(p) = project.as_mut() else { return err(StatusCode::CONFLICT, "no project open") };
    let Some(path) = project_path(&p.dir, &body.path) else { return err(StatusCode::BAD_REQUEST, "not a text file in this project") };
    let source = match std::fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) => return err(StatusCode::NOT_FOUND, e.to_string()),
    };
    let prog = match sangoma::parse(&source) {
        Ok(prog) => prog,
        Err(d) => return err(StatusCode::UNPROCESSABLE_ENTITY, format!("line {}: {} ({})", d.line, d.message, d.remedy)),
    };
    let res = sangoma::check(&prog, 0.8, 0.001);
    if !res.accepted {
        return err(StatusCode::UNPROCESSABLE_ENTITY, refusals(&res));
    }
    let renders: Vec<_> = prog.constructs.iter().filter(|c| c.input.is_some()).collect();
    let c = match &body.construct {
        Some(name) => prog.constructs.iter().find(|c| &c.name == name),
        None if renders.len() == 1 => Some(renders[0]),
        None if renders.is_empty() => return err(StatusCode::UNPROCESSABLE_ENTITY, "no construct here takes its input from a track"),
        None => return err(StatusCode::UNPROCESSABLE_ENTITY, format!("name the construct to print: {}", renders.iter().map(|c| c.name.as_str()).collect::<Vec<_>>().join(", "))),
    };
    let Some(c) = c.cloned() else { return err(StatusCode::NOT_FOUND, "no such construct") };
    let dir = p.dir.clone();
    let mut next = p.session.clone();
    let report = match tokio::task::block_in_place(|| crate::daw::construct::print(&dir, &mut next, &c)) {
        Ok(r) => r,
        Err(e) => return err(StatusCode::UNPROCESSABLE_ENTITY, e),
    };
    p.session = next;
    if let Err(e) = p.save() {
        return err(StatusCode::INTERNAL_SERVER_ERROR, e);
    }
    journal_kernel_change(p, "sangoma printed");
    broadcast(&app, serde_json::json!({ "kind": "session" }));
    Json(serde_json::json!({ "print": report, "session": p.session, "construct": c.name })).into_response()
}


// ── sets (machtig) ─────────────────────────────────────────────────────

fn sets_root(app: &App) -> PathBuf {
    app.home.join("sets")
}

fn last_set_file(app: &App) -> PathBuf {
    sets_root(app).join(".last")
}

/// The open set, opening the last one used if none is open.
async fn ensure_set(app: &App) {
    if app.set.read().await.is_some() {
        return;
    }
    let Ok(name) = std::fs::read_to_string(last_set_file(app)) else { return };
    let name = name.trim().to_string();
    if machtig::list_sets(&sets_root(app)).contains(&name) {
        if let Ok(p) = SetProject::open(&sets_root(app).join(&name)) {
            *app.set.write().await = Some(p);
        }
    }
}

fn bounces_of(p: &SetProject) -> Vec<serde_json::Value> {
    let mut out: Vec<serde_json::Value> = std::fs::read_dir(p.dir.join("bounces"))
        .map(|d| {
            d.flatten()
                .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("json"))
                .filter_map(|e| std::fs::read_to_string(e.path()).ok())
                .filter_map(|t| serde_json::from_str(&t).ok())
                .collect()
        })
        .unwrap_or_default();
    out.sort_by(|a, b| b["file"].as_str().cmp(&a["file"].as_str()));
    out
}

fn set_state(p: &SetProject) -> serde_json::Value {
    let source = p.source();
    let (check, timeline) = p.check(&source);
    serde_json::json!({
        "name": p.name,
        "sample_rate": p.set.sample_rate,
        "tracks": p.set.tracks,
        "source": source,
        "check": check,
        "timeline": timeline,
        "bounces": bounces_of(p),
        "reference": crate::lang::mix::reference(),
    })
}

async fn set_response(app: &App) -> Response {
    ensure_set(app).await;
    match app.set.read().await.as_ref() {
        Some(p) => Json(set_state(p)).into_response(),
        None => err(StatusCode::CONFLICT, "no set is open: create one"),
    }
}

async fn sets_list(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    guard!(app, headers);
    ensure_set(&app).await;
    let open = app.set.read().await.as_ref().map(|p| p.name.clone());
    Json(serde_json::json!({ "sets": machtig::list_sets(&sets_root(&app)), "open": open })).into_response()
}

async fn sets_create(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<OpenRequest>) -> Response {
    guard!(app, headers);
    if app.live.read().await.is_some() {
        return err(StatusCode::CONFLICT, "a live set is running: end it before opening another set");
    }
    let _ = std::fs::create_dir_all(sets_root(&app));
    match SetProject::create(&sets_root(&app), body.name.trim()) {
        Ok(p) => {
            let _ = std::fs::write(last_set_file(&app), &p.name);
            *app.set.write().await = Some(p);
            broadcast(&app, serde_json::json!({ "kind": "set" }));
            set_response(&app).await
        }
        Err(e) => err(StatusCode::UNPROCESSABLE_ENTITY, e),
    }
}

async fn set_open(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<OpenRequest>) -> Response {
    guard!(app, headers);
    if app.live.read().await.is_some() {
        return err(StatusCode::CONFLICT, "a live set is running: end it before opening another set");
    }
    if !machtig::list_sets(&sets_root(&app)).contains(&body.name) {
        return err(StatusCode::NOT_FOUND, format!("no set {:?}", body.name));
    }
    match SetProject::open(&sets_root(&app).join(&body.name)) {
        Ok(p) => {
            let _ = std::fs::write(last_set_file(&app), &p.name);
            *app.set.write().await = Some(p);
            broadcast(&app, serde_json::json!({ "kind": "set" }));
            set_response(&app).await
        }
        Err(e) => err(StatusCode::UNPROCESSABLE_ENTITY, e),
    }
}

async fn set_get(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    guard!(app, headers);
    set_response(&app).await
}

#[derive(Deserialize)]
struct SourceBody {
    source: String,
}

async fn set_source(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<SourceBody>) -> Response {
    guard!(app, headers);
    ensure_set(&app).await;
    if let Some(why) = live::edits_refused(&app).await {
        return err(StatusCode::CONFLICT, why);
    }
    {
        let set = app.set.read().await;
        let Some(p) = set.as_ref() else { return err(StatusCode::CONFLICT, "no set is open") };
        if let Err(e) = std::fs::write(p.mix_path(), &body.source) {
            return err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
        }
    }
    broadcast(&app, serde_json::json!({ "kind": "set" }));
    set_response(&app).await
}

async fn set_check(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<SourceBody>) -> Response {
    guard!(app, headers);
    ensure_set(&app).await;
    let set = app.set.read().await;
    let Some(p) = set.as_ref() else { return err(StatusCode::CONFLICT, "no set is open") };
    let (check, timeline) = p.check(&body.source);
    Json(serde_json::json!({ "check": check, "timeline": timeline })).into_response()
}

/// Clears the busy flag when dropped.
struct Busy<'a>(&'a AtomicBool);

impl Drop for Busy<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

fn take_busy(app: &App) -> Option<Busy<'_>> {
    app.set_busy.compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst).ok().map(|_| Busy(&app.set_busy))
}

#[derive(Deserialize)]
struct AddTrack {
    path: String,
}

async fn set_add_track(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<AddTrack>) -> Response {
    guard!(app, headers);
    ensure_set(&app).await;
    if app.live.read().await.as_ref().is_some_and(|l| matches!(l.role, live::Role::Guest)) {
        return err(StatusCode::CONFLICT, "this set follows its master; only the master adds tracks");
    }
    let path = PathBuf::from(body.path.trim());
    if !path.is_file() {
        return err(StatusCode::NOT_FOUND, format!("there is no file {}", path.display()));
    }
    let taken: Vec<String> = match app.set.read().await.as_ref() {
        Some(p) => p.set.tracks.iter().map(|t| t.id.clone()).collect(),
        None => return err(StatusCode::CONFLICT, "no set is open"),
    };
    let Some(_busy) = take_busy(&app) else { return err(StatusCode::CONFLICT, "the set is busy reading a track or rendering; try again when it is done") };
    broadcast(&app, serde_json::json!({ "kind": "set-progress", "message": format!("reading {}", path.display()) }));
    let read = tokio::task::spawn_blocking(move || machtig::read_track(&path, &taken)).await;
    let (t, d) = match read {
        Ok(Ok(x)) => x,
        Ok(Err(e)) => return err(StatusCode::UNPROCESSABLE_ENTITY, e),
        Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    {
        let mut set = app.set.write().await;
        let Some(p) = set.as_mut() else { return err(StatusCode::CONFLICT, "the set was closed") };
        if let Err(e) = p.add(t, d) {
            return err(StatusCode::UNPROCESSABLE_ENTITY, e);
        }
    }
    live::tracks_changed(&app).await;
    broadcast(&app, serde_json::json!({ "kind": "set" }));
    set_response(&app).await
}

#[derive(Deserialize)]
struct EditTrack {
    tempo: Option<f64>,
    first_beat: Option<f64>,
    markers: Option<Vec<machtig::analysis::Marker>>,
}

async fn set_edit_track(State(app): State<Arc<App>>, headers: HeaderMap, axum::extract::Path(id): axum::extract::Path<String>, Json(body): Json<EditTrack>) -> Response {
    guard!(app, headers);
    ensure_set(&app).await;
    if let Some(why) = live::track_edit_refused(&app).await {
        return err(StatusCode::CONFLICT, why);
    }
    {
        let mut set = app.set.write().await;
        let Some(p) = set.as_mut() else { return err(StatusCode::CONFLICT, "no set is open") };
        let Some(t) = p.set.tracks.iter_mut().find(|t| t.id == id) else { return err(StatusCode::NOT_FOUND, format!("the set has no track {id:?}")) };
        let Some(a) = t.analysis.as_mut() else { return err(StatusCode::CONFLICT, "the track has no analysis to edit") };
        if let Some(v) = body.tempo {
            if !(40.0..=300.0).contains(&v) {
                return err(StatusCode::UNPROCESSABLE_ENTITY, "a tempo is 40 to 300 BPM");
            }
            a.tempo = v;
        }
        if let Some(v) = body.first_beat {
            a.first_beat = v;
        }
        if let Some(mut ms) = body.markers {
            ms.sort_by_key(|m| m.start_bar);
            let ids: std::collections::HashSet<&str> = ms.iter().map(|m| m.id.as_str()).collect();
            if ids.len() != ms.len() {
                return err(StatusCode::UNPROCESSABLE_ENTITY, "two markers have one name");
            }
            if let Some(m) = ms.iter().find(|m| m.id.is_empty() || !m.id.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') || !m.id.starts_with(|c: char| c.is_ascii_alphabetic())) {
                return err(StatusCode::UNPROCESSABLE_ENTITY, format!("{:?}: a marker's name is a letter, then letters, digits or _", m.id));
            }
            // each marker runs to the next one's start
            let last = a.bar_count() + 1;
            for i in 0..ms.len() {
                ms[i].end_bar = ms.get(i + 1).map_or(last, |n| n.start_bar).max(ms[i].start_bar + 1);
                if ms[i].group.is_empty() {
                    ms[i].group = ms[i].id.clone();
                }
            }
            a.markers = ms;
        }
        a.edited = true;
        if let Err(e) = p.save() {
            return err(StatusCode::INTERNAL_SERVER_ERROR, e);
        }
    }
    live::tracks_changed(&app).await;
    broadcast(&app, serde_json::json!({ "kind": "set" }));
    set_response(&app).await
}

async fn set_remove_track(State(app): State<Arc<App>>, headers: HeaderMap, axum::extract::Path(id): axum::extract::Path<String>) -> Response {
    guard!(app, headers);
    ensure_set(&app).await;
    if let Some(why) = live::track_edit_refused(&app).await {
        return err(StatusCode::CONFLICT, why);
    }
    {
        let mut set = app.set.write().await;
        let Some(p) = set.as_mut() else { return err(StatusCode::CONFLICT, "no set is open") };
        let before = p.set.tracks.len();
        p.set.tracks.retain(|t| t.id != id);
        if p.set.tracks.len() == before {
            return err(StatusCode::NOT_FOUND, format!("the set has no track {id:?}"));
        }
        if let Err(e) = p.save() {
            return err(StatusCode::INTERNAL_SERVER_ERROR, e);
        }
    }
    live::tracks_changed(&app).await;
    broadcast(&app, serde_json::json!({ "kind": "set" }));
    set_response(&app).await
}

#[derive(Deserialize)]
struct SetPeaksQuery {
    track: String,
    #[serde(default = "default_peaks")]
    n: usize,
}

fn default_peaks() -> usize {
    1200
}

/// A track's waveform overview: `n` (min, max) pairs of its mono mix.
async fn set_peaks(State(app): State<Arc<App>>, headers: HeaderMap, Query(q): Query<SetPeaksQuery>) -> Response {
    guard!(app, headers);
    ensure_set(&app).await;
    let decoded = {
        let set = app.set.read().await;
        let Some(p) = set.as_ref() else { return err(StatusCode::CONFLICT, "no set is open") };
        let Some(t) = p.set.tracks.iter().find(|t| t.id == q.track) else { return err(StatusCode::NOT_FOUND, "no such track") };
        let t = t.clone();
        tokio::task::block_in_place(|| p.decoded(&t))
    };
    let d = match decoded {
        Ok(d) => d,
        Err(e) => return err(StatusCode::UNPROCESSABLE_ENTITY, e),
    };
    let n = q.n.clamp(16, 8000);
    let frames = d.0.len() / 2;
    let mut out = Vec::with_capacity(n * 2);
    for k in 0..n {
        let (a, b) = (k * frames / n, ((k + 1) * frames / n).max(k * frames / n + 1).min(frames));
        let (mut lo, mut hi) = (0f32, 0f32);
        for i in a..b {
            let v = 0.5 * (d.0[i * 2] + d.0[i * 2 + 1]);
            lo = lo.min(v);
            hi = hi.max(v);
        }
        out.push((lo * 1000.0).round() / 1000.0);
        out.push((hi * 1000.0).round() / 1000.0);
    }
    Json(serde_json::json!({ "track": q.track, "seconds": frames as f64 / d.1 as f64, "peaks": out })).into_response()
}

#[derive(Deserialize)]
struct SetRenderBody {
    /// Set bars (from 1); both or neither.
    from_bar: Option<f64>,
    to_bar: Option<f64>,
}

/// Render a set's program over set bars `from_bar`..`to_bar` (both or
/// neither: the whole set) into `sink`. Returns the timeline, the first frame
/// and the stats.
pub(crate) fn render_set(
    p: &SetProject,
    source: &str,
    from_bar: Option<f64>,
    to_bar: Option<f64>,
    sink: &mut dyn FnMut(&[f32]),
) -> Result<(machtig::plan::Timeline, f64, machtig::mixer::Stats), (StatusCode, String)> {
    let (check, timeline) = p.check(source);
    let Some(tl) = timeline else {
        let first = check.diagnostics.iter().find(|d| d.severity == crate::lang::Severity::Error).map(|d| format!("line {}: {}", d.line, d.message)).unwrap_or_default();
        return Err((StatusCode::UNPROCESSABLE_ENTITY, format!("the set does not check, so it cannot be rendered: {first}")));
    };
    if tl.decks.is_empty() {
        return Err((StatusCode::UNPROCESSABLE_ENTITY, "the set has no deck playing anything yet".into()));
    }
    let mut decoded = Vec::new();
    for t in &p.set.tracks {
        if tl.decks.iter().any(|d| d.track_id == t.id) {
            decoded.push(Some(p.decoded(t).map_err(|e| (StatusCode::UNPROCESSABLE_ENTITY, e))?));
        } else {
            decoded.push(None);
        }
    }
    let empty: Vec<f32> = Vec::new();
    let sources: Vec<machtig::mixer::Source> = decoded
        .iter()
        .map(|d| match d {
            Some(d) => machtig::mixer::Source { audio: &d.0, rate: d.1 },
            None => machtig::mixer::Source { audio: &empty, rate: p.set.sample_rate },
        })
        .collect();
    let (from, to) = match (from_bar, to_bar) {
        (Some(a), Some(b)) if b > a && a >= 1.0 => ((a - 1.0) * tl.bar_frames, (b - 1.0) * tl.bar_frames),
        (None, None) => (0.0, f64::INFINITY),
        _ => return Err((StatusCode::UNPROCESSABLE_ENTITY, "give from_bar and to_bar (to after from, from at least 1), or neither for the whole set".into())),
    };
    let stats = machtig::mixer::render(&tl, &sources, from, to, sink);
    Ok((tl, from, stats))
}

async fn set_render(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<SetRenderBody>) -> Response {
    guard!(app, headers);
    ensure_set(&app).await;
    let Some(_busy) = take_busy(&app) else { return err(StatusCode::CONFLICT, "the set is busy reading a track or rendering; try again when it is done") };
    let app2 = Arc::clone(&app);
    let result = tokio::task::spawn_blocking(move || -> Result<serde_json::Value, (StatusCode, String)> {
        let set = app2.set.blocking_read();
        let p = set.as_ref().ok_or((StatusCode::CONFLICT, "no set is open".to_string()))?;
        let source = p.source();
        let n = std::fs::read_dir(p.dir.join("bounces")).map(|d| d.flatten().filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("wav")).count()).unwrap_or(0);
        let name = format!("r{:04}", n + 1);
        let _ = std::fs::create_dir_all(p.dir.join("bounces"));
        let path = p.dir.join("bounces").join(format!("{name}.wav"));
        let spec = hound::WavSpec { channels: 2, sample_rate: p.set.sample_rate, bits_per_sample: 32, sample_format: hound::SampleFormat::Float };
        let mut w = hound::WavWriter::create(&path, spec).map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        let started = std::time::Instant::now();
        let mut failed = None;
        let rendered = render_set(p, &source, body.from_bar, body.to_bar, &mut |chunk| {
            if failed.is_none() {
                for v in chunk {
                    if let Err(e) = w.write_sample(*v) {
                        failed = Some(e.to_string());
                        break;
                    }
                }
            }
        });
        let (tl, from, stats) = match rendered {
            Ok(x) => x,
            Err(e) => {
                drop(w);
                let _ = std::fs::remove_file(&path);
                return Err(e);
            }
        };
        if let Some(e) = failed {
            return Err((StatusCode::INTERNAL_SERVER_ERROR, e));
        }
        w.finalize().map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        let info = serde_json::json!({
            "file": format!("{name}.wav"),
            "from_bar": tl.bar_of(from.min(tl.length)),
            "to_bar": tl.bar_of(from + stats.frames as f64),
            "seconds": stats.frames as f64 / tl.sample_rate as f64,
            "peak_db": 20.0 * (stats.peak.max(1e-9) as f64).log10(),
            "render_seconds": started.elapsed().as_secs_f64(),
            "tempo": tl.tempo,
        });
        let _ = std::fs::write(p.dir.join("bounces").join(format!("{name}.json")), serde_json::to_vec_pretty(&info).unwrap_or_default());
        Ok(info)
    })
    .await;
    match result {
        Ok(Ok(info)) => {
            broadcast(&app, serde_json::json!({ "kind": "set" }));
            Json(info).into_response()
        }
        Ok(Err((code, e))) => err(code, e),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

/// Set bars rendered and sent as a WAV (16-bit), not kept: what live play
/// schedules, a few bars at a time.
async fn set_chunk(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<SetRenderBody>) -> Response {
    guard!(app, headers);
    ensure_set(&app).await;
    let (Some(a), Some(b)) = (body.from_bar, body.to_bar) else { return err(StatusCode::UNPROCESSABLE_ENTITY, "give from_bar and to_bar") };
    if b - a > 64.0 {
        return err(StatusCode::UNPROCESSABLE_ENTITY, "a chunk is at most 64 bars");
    }
    let app2 = Arc::clone(&app);
    let result = tokio::task::spawn_blocking(move || -> Result<Vec<u8>, (StatusCode, String)> {
        let set = app2.set.blocking_read();
        let p = set.as_ref().ok_or((StatusCode::CONFLICT, "no set is open".to_string()))?;
        let source = p.source();
        let mut samples: Vec<f32> = Vec::new();
        render_set(p, &source, Some(a), Some(b), &mut |c| samples.extend_from_slice(c))?;
        let mut out = std::io::Cursor::new(Vec::with_capacity(samples.len() * 2 + 44));
        {
            let spec = hound::WavSpec { channels: 2, sample_rate: p.set.sample_rate, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
            let mut w = hound::WavWriter::new(&mut out, spec).map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            for v in &samples {
                let _ = w.write_sample((v.clamp(-1.0, 1.0) * 32767.0).round() as i16);
            }
            w.finalize().map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        }
        Ok(out.into_inner())
    })
    .await;
    match result {
        Ok(Ok(bytes)) => ([(header::CONTENT_TYPE, "audio/wav")], bytes).into_response(),
        Ok(Err((code, e))) => err(code, e),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct BounceQuery {
    file: String,
    t: Option<String>,
}

async fn set_bounce(State(app): State<Arc<App>>, headers: HeaderMap, Query(q): Query<BounceQuery>) -> Response {
    if !ok(&app, &headers, q.t.as_deref()) {
        return denied();
    }
    ensure_set(&app).await;
    let ok_name = q.file.len() == 9 && q.file.starts_with('r') && q.file.ends_with(".wav") && q.file[1..5].chars().all(|c| c.is_ascii_digit());
    if !ok_name {
        return err(StatusCode::BAD_REQUEST, "not a bounce of this set");
    }
    let path = match app.set.read().await.as_ref() {
        Some(p) => p.dir.join("bounces").join(&q.file),
        None => return err(StatusCode::CONFLICT, "no set is open"),
    };
    match tokio::fs::read(&path).await {
        Ok(bytes) => ([(header::CONTENT_TYPE, "audio/wav")], bytes).into_response(),
        Err(e) => err(StatusCode::NOT_FOUND, e.to_string()),
    }
}

#[derive(Deserialize)]
struct SetPrompt {
    request: String,
    /// What the person points at: `a.drop2`, `bar 33`, ...
    #[serde(default)]
    at: Option<String>,
}

/// Strip a code fence a model may wrap its answer in.
fn unfence(text: &str) -> String {
    let t = text.trim();
    if let Some(rest) = t.strip_prefix("```") {
        let rest = rest.split_once('\n').map_or("", |(_, r)| r);
        return rest.trim_end().trim_end_matches("```").trim().to_string();
    }
    t.to_string()
}

/// Prompt at a marker: the assistant answers with `.mix` lines to add; the
/// checker judges the set with them added. Nothing is written: the person
/// accepts the lines (the page appends them) or discards them.
async fn set_prompt(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<SetPrompt>) -> Response {
    guard!(app, headers);
    ensure_set(&app).await;
    let (source, context) = {
        let set = app.set.read().await;
        let Some(p) = set.as_ref() else { return err(StatusCode::CONFLICT, "no set is open") };
        let source = p.source();
        let mut context = String::new();
        for t in &p.set.tracks {
            let Some(a) = &t.analysis else { continue };
            let marks: Vec<String> = a.markers.iter().map(|m| format!("{} {}-{}", m.id, m.start_bar, m.end_bar - 1)).collect();
            context.push_str(&format!("\"{}\": {:.2} BPM, {} ({}), {} bars; markers (track bars): {}\n", t.file_name(), a.tempo, a.key.name, a.key.camelot, a.bar_count(), marks.join(", ")));
        }
        (source, context)
    };
    let Some(provider) = app.assist.any() else { return err(StatusCode::CONFLICT, "no assistant key is set: add one in Settings") };
    let model = match app.assist.default_model(provider).await {
        Ok(m) => m,
        Err(e) => return err(StatusCode::BAD_GATEWAY, e),
    };
    let at = body.at.as_deref().map(|a| format!("The person points at {a}.\n")).unwrap_or_default();
    let ask = format!(
        "{}\n\nThe set's tracks:\n{context}\nThe set as it stands:\n----\n{source}\n----\n{at}Request: {}\n\n\
         Answer with mix text only: the lines to add at the end of the set (deck lines and at-blocks). No prose and no code fences.",
        crate::lang::mix::reference(),
        body.request.trim()
    );
    let mut messages = vec![Message { role: "user".into(), content: ask }];
    let mut last = None;
    for attempt in 0..2 {
        let reply = match app.assist.complete(provider, &model, &messages).await {
            Ok(r) => r,
            Err(e) => return err(StatusCode::BAD_GATEWAY, e),
        };
        let text = unfence(&reply);
        let combined = format!("{}\n{}\n", source.trim_end(), text);
        let (check, timeline) = {
            let set = app.set.read().await;
            let Some(p) = set.as_ref() else { return err(StatusCode::CONFLICT, "the set was closed") };
            p.check(&combined)
        };
        let accepted = check.accepted;
        last = Some(serde_json::json!({ "text": text, "check": check, "timeline": timeline, "model": model, "attempts": attempt + 1 }));
        if accepted {
            break;
        }
        // once more, with the refusals
        let refusals: Vec<String> = check
            .diagnostics
            .iter()
            .filter(|d| d.severity == crate::lang::Severity::Error)
            .map(|d| format!("line {}: {} -- {}", d.line.saturating_sub(source.trim_end().lines().count()), d.message, d.remedy))
            .collect();
        messages.push(Message { role: "assistant".into(), content: reply });
        messages.push(Message { role: "user".into(), content: format!("The checker refused these lines:\n{}\nAnswer again with corrected mix text only.", refusals.join("\n")) });
    }
    Json(last.unwrap_or_default()).into_response()
}
