//! MIDI out (machtig, step 7): the set's values sent to a MIDI port as the
//! set plays, on the same clock as the audio.
//!
//! A thread owns the port and sends a planned queue of timed messages. The
//! plan is made here from the set's timeline (`machtig::midi::messages`),
//! whenever the set plays: from the live set's clock (hosted or followed),
//! or from the page playing a render. A change to the set (an accepted
//! proposal, an edit) re-plans from the present.

use std::path::PathBuf;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};

use super::{denied, err, ok, App};
use crate::machtig::live::{self as lv, Clock};
use crate::machtig::midi::{self as mm, MidiMap};
use crate::server::ServerMessage;

/// When the set plays: set bar `bar` at local time `at_ms` (ms since the
/// epoch, this machine's clock).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Transport {
    pub bar: f64,
    pub at_ms: i64,
}

enum Cmd {
    Port(Option<String>),
    /// Messages at local times; `start` is sent first at its time.
    Plan(Vec<(i64, Vec<u8>)>),
    Stop(Vec<u8>),
}

#[derive(Default)]
struct Shared {
    sent: u64,
    error: Option<String>,
    open: Option<String>,
}

pub struct MidiHandle {
    cmd: Mutex<mpsc::Sender<Cmd>>,
    shared: Arc<Mutex<Shared>>,
    settings: Mutex<Settings>,
    /// From the page playing a render (outside a live set).
    page: Mutex<Option<Transport>>,
    /// What is planned now (to know when to stop or re-plan).
    planned: Mutex<Option<Transport>>,
    file: PathBuf,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Settings {
    /// The port's name; none: MIDI out is off.
    #[serde(default)]
    pub port: Option<String>,
    #[serde(default)]
    pub map: MidiMap,
}

impl MidiHandle {
    pub fn new(home: &std::path::Path) -> Self {
        let file = home.join(".heihachi").join("midi.json");
        let settings: Settings = std::fs::read(&file).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
        let (tx, rx) = mpsc::channel();
        let shared = Arc::new(Mutex::new(Shared::default()));
        let sh = Arc::clone(&shared);
        std::thread::Builder::new().name("midi-out".into()).spawn(move || sender(rx, sh)).ok();
        let h = MidiHandle { cmd: Mutex::new(tx), shared, settings: Mutex::new(settings.clone()), page: Mutex::new(None), planned: Mutex::new(None), file };
        h.send(Cmd::Port(settings.port));
        h
    }

    fn send(&self, c: Cmd) {
        let _ = self.cmd.lock().unwrap().send(c);
    }
}

/// The names of this machine's MIDI outputs.
pub fn ports() -> Result<Vec<String>, String> {
    let out = midir::MidiOutput::new("heihachi").map_err(|e| e.to_string())?;
    Ok(out.ports().iter().filter_map(|p| out.port_name(p).ok()).collect())
}

/// The thread that owns the port: it sends each message at its time.
fn sender(rx: mpsc::Receiver<Cmd>, shared: Arc<Mutex<Shared>>) {
    let mut conn: Option<midir::MidiOutputConnection> = None;
    let mut queue: std::collections::VecDeque<(i64, Vec<u8>)> = Default::default();
    let mut last_sent = i64::MIN;
    loop {
        let now = lv::now_ms();
        while let Some((t, _)) = queue.front() {
            if *t > now {
                break;
            }
            let (t, bytes) = queue.pop_front().unwrap();
            last_sent = t;
            if let Some(c) = conn.as_mut() {
                match c.send(&bytes) {
                    Ok(()) => shared.lock().unwrap().sent += 1,
                    Err(e) => shared.lock().unwrap().error = Some(e.to_string()),
                }
            }
        }
        let wait = queue.front().map_or(50, |(t, _)| (t - lv::now_ms()).clamp(0, 50)) as u64;
        match rx.recv_timeout(Duration::from_millis(wait.max(1))) {
            Ok(Cmd::Port(name)) => {
                if let Some(c) = conn.take() {
                    c.close();
                }
                let mut s = shared.lock().unwrap();
                s.open = None;
                s.error = None;
                if let Some(name) = name {
                    match open(&name) {
                        Ok(c) => {
                            conn = Some(c);
                            s.open = Some(name);
                        }
                        Err(e) => s.error = Some(e),
                    }
                }
            }
            Ok(Cmd::Plan(mut msgs)) => {
                msgs.sort_by_key(|m| m.0);
                queue = msgs.into_iter().filter(|m| m.0 > last_sent).collect();
            }
            Ok(Cmd::Stop(bytes)) => {
                queue.clear();
                last_sent = i64::MIN;
                if let Some(c) = conn.as_mut() {
                    for chunk in bytes.chunks(3) {
                        let msg: &[u8] = if chunk[0] == 0xFC { &chunk[..1] } else { chunk };
                        if c.send(msg).is_ok() {
                            shared.lock().unwrap().sent += 1;
                        }
                    }
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => return,
        }
    }
}

fn open(name: &str) -> Result<midir::MidiOutputConnection, String> {
    let out = midir::MidiOutput::new("heihachi").map_err(|e| e.to_string())?;
    let port = out.ports().into_iter().find(|p| out.port_name(p).ok().as_deref() == Some(name)).ok_or_else(|| format!("there is no MIDI output {name:?} now"))?;
    out.connect(&port, "heihachi-out").map_err(|e| format!("cannot open {name:?}: {e}"))
}

/// The transport now: the live set's clock when there is one, else the page's.
async fn transport(app: &App) -> Option<Transport> {
    if let Some(st) = app.live.read().await.as_ref() {
        return match st.record.clock() {
            // master time → local time
            Clock::Playing { bar, at_ms } => Some(Transport { bar, at_ms: at_ms - st.offset_ms }),
            Clock::Stopped { .. } => None,
        };
    }
    *app.midi.page.lock().unwrap()
}

/// Make the plan again from the present (or stop), after any change.
pub async fn replan(app: &App) {
    let t = transport(app).await;
    let settings = app.midi.settings.lock().unwrap().clone();
    let was = *app.midi.planned.lock().unwrap();
    let Some(t) = t.filter(|_| settings.port.is_some()) else {
        if was.is_some() {
            *app.midi.planned.lock().unwrap() = None;
            app.midi.send(Cmd::Stop(stop_bytes(&settings.map)));
        }
        return;
    };
    let plan = {
        let guard = app.set.read().await;
        let Some(p) = guard.as_ref() else { return };
        let (_, tl) = p.check(&p.source());
        let Some(tl) = tl else { return };
        let analyses: Vec<Option<&crate::machtig::analysis::Analysis>> = p.set.tracks.iter().map(|t| t.analysis.as_ref()).collect();
        let bar_ms = lv::bar_ms(tl.tempo);
        let now = lv::now_ms();
        let fresh = was != Some(t);
        // a fresh start begins at the transport's bar, or the next beat when
        // that has passed; a re-plan goes on from the present (the sender
        // drops what it already sent)
        let now_bar = t.bar + (now - t.at_ms) as f64 / bar_ms;
        let from_bar = if now_bar <= t.bar { t.bar } else if fresh { (now_bar * 4.0).ceil() / 4.0 } else { now_bar };
        let from = (from_bar - 1.0) * tl.bar_frames;
        let local = |frame: f64| t.at_ms + ((frame / tl.bar_frames + 1.0 - t.bar) * bar_ms).round() as i64;
        let mut msgs: Vec<(i64, Vec<u8>)> = Vec::new();
        if fresh && settings.map.clock {
            // the receiver's song position, then start (or continue) on the beat
            msgs.push((local(from) - 1, mm::song_position(from_bar)));
            msgs.push((local(from) - 1, vec![if from_bar <= 1.0 { 0xFA } else { 0xFB }]));
        }
        for m in mm::messages(&tl, &analyses, &settings.map, from, f64::INFINITY) {
            msgs.push((local(m.frame), m.bytes));
        }
        if settings.map.clock {
            msgs.push((local(tl.length) + 1, vec![0xFC]));
        }
        msgs
    };
    *app.midi.planned.lock().unwrap() = Some(t);
    app.midi.send(Cmd::Plan(plan));
}

/// Stop, then all notes off on the deck channels.
fn stop_bytes(map: &MidiMap) -> Vec<u8> {
    let mut b = vec![0xFC, 0, 0];
    for i in 0..8u8 {
        let ch = (map.first_channel - 1 + i) % 16;
        b.extend_from_slice(&[0xB0 | ch, 123, 0]);
    }
    b
}

/// Follow the studio's events: a change to the set or the live record
/// re-plans what is sent.
pub async fn follow(app: Arc<App>) {
    let mut rx = app.core.tx.subscribe();
    loop {
        match rx.recv().await {
            Ok(ServerMessage::App { event }) => {
                if matches!(event["kind"].as_str(), Some("set") | Some("live")) {
                    replan(&app).await;
                }
            }
            Ok(_) => {}
            Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => replan(&app).await,
            Err(_) => return,
        }
    }
}

// ── routes ─────────────────────────────────────────────────────────────

pub fn routes() -> Router<Arc<App>> {
    Router::new()
        .route("/api/app/midi", get(midi_get).put(midi_put))
        .route("/api/app/midi/transport", post(midi_transport))
        .route("/api/app/midi/preview", get(midi_preview))
}

macro_rules! guard {
    ($app:expr, $headers:expr) => {
        if !ok(&$app, &$headers, None) {
            return denied();
        }
    };
}

async fn state(app: &App) -> serde_json::Value {
    let ports = tokio::task::spawn_blocking(ports).await.unwrap_or_else(|e| Err(e.to_string()));
    let settings = app.midi.settings.lock().unwrap().clone();
    let (sent, error, open) = {
        let s = app.midi.shared.lock().unwrap();
        (s.sent, s.error.clone(), s.open.clone())
    };
    serde_json::json!({
        "ports": ports.as_ref().cloned().unwrap_or_default(),
        "ports_error": ports.err(),
        "port": settings.port,
        "open": open,
        "map": settings.map,
        "sent": sent,
        "error": error,
        "playing": app.midi.planned.lock().unwrap().is_some(),
    })
}

async fn midi_get(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    guard!(app, headers);
    Json(state(&app).await).into_response()
}

async fn midi_put(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<Settings>) -> Response {
    guard!(app, headers);
    if let Err(e) = body.map.validate() {
        return err(StatusCode::UNPROCESSABLE_ENTITY, e);
    }
    if let Some(p) = &body.port {
        let known = tokio::task::spawn_blocking(ports).await.ok().and_then(Result::ok).unwrap_or_default();
        if !known.contains(p) {
            return err(StatusCode::UNPROCESSABLE_ENTITY, format!("there is no MIDI output {p:?}; outputs here: {}", if known.is_empty() { "none".into() } else { known.join(", ") }));
        }
    }
    let changed_port = app.midi.settings.lock().unwrap().port != body.port;
    {
        // stop what the old settings planned before changing them
        let old = app.midi.settings.lock().unwrap().clone();
        if app.midi.planned.lock().unwrap().take().is_some() {
            app.midi.send(Cmd::Stop(stop_bytes(&old.map)));
        }
    }
    *app.midi.settings.lock().unwrap() = body.clone();
    if let Some(d) = app.midi.file.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    let _ = std::fs::write(&app.midi.file, serde_json::to_vec_pretty(&body).unwrap_or_default());
    if changed_port {
        app.midi.send(Cmd::Port(body.port.clone()));
        // the thread opens it; give it a moment so the answer says how it went
        tokio::time::sleep(Duration::from_millis(150)).await;
    }
    replan(&app).await;
    Json(state(&app).await).into_response()
}

#[derive(Deserialize)]
struct TransportBody {
    playing: bool,
    #[serde(default)]
    bar: Option<f64>,
    /// Local time (ms since the epoch) the bar starts at.
    #[serde(default)]
    at_ms: Option<i64>,
}

/// The page plays a render (outside a live set): bar `bar` sounds at `at_ms`.
async fn midi_transport(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<TransportBody>) -> Response {
    guard!(app, headers);
    let t = match (body.playing, body.bar, body.at_ms) {
        (false, _, _) => None,
        (true, Some(bar), Some(at_ms)) if bar >= 1.0 => Some(Transport { bar, at_ms }),
        _ => return err(StatusCode::UNPROCESSABLE_ENTITY, "playing needs bar (from 1) and at_ms"),
    };
    *app.midi.page.lock().unwrap() = t;
    replan(&app).await;
    Json(state(&app).await).into_response()
}

#[derive(Deserialize)]
struct PreviewQuery {
    from_bar: f64,
    to_bar: f64,
    #[serde(default)]
    clock: bool,
}

/// What the set sends over set bars `from_bar`..`to_bar`, without sending.
async fn midi_preview(State(app): State<Arc<App>>, headers: HeaderMap, Query(q): Query<PreviewQuery>) -> Response {
    guard!(app, headers);
    if !(q.from_bar >= 1.0 && q.to_bar > q.from_bar) {
        return err(StatusCode::UNPROCESSABLE_ENTITY, "from_bar at least 1, to_bar after it");
    }
    let map = app.midi.settings.lock().unwrap().map.clone();
    let guard = app.set.read().await;
    let Some(p) = guard.as_ref() else { return err(StatusCode::CONFLICT, "no set is open") };
    let (check, tl) = p.check(&p.source());
    let Some(tl) = tl else { return err(StatusCode::UNPROCESSABLE_ENTITY, format!("the set does not check ({} problems)", check.diagnostics.len())) };
    let analyses: Vec<Option<&crate::machtig::analysis::Analysis>> = p.set.tracks.iter().map(|t| t.analysis.as_ref()).collect();
    let msgs = mm::messages(&tl, &analyses, &map, (q.from_bar - 1.0) * tl.bar_frames, (q.to_bar - 1.0) * tl.bar_frames);
    let clocks = msgs.iter().filter(|m| m.bytes == [0xF8]).count();
    let list: Vec<serde_json::Value> = msgs
        .iter()
        .filter(|m| q.clock || m.bytes != [0xF8])
        .map(|m| serde_json::json!({ "bar": tl.bar_of(m.frame), "bytes": m.bytes.iter().map(|b| format!("{b:02X}")).collect::<Vec<_>>().join(" "), "what": m.what }))
        .collect();
    Json(serde_json::json!({ "messages": list, "clocks": clocks, "tempo": tl.tempo })).into_response()
}
