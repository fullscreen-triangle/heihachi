//! Live sets across studios (machtig, step 6).
//!
//! The master **hosts** its open set: it starts a record from the set as it
//! stands (tracks, `.sgn` files, the program) and opens a second listener,
//! the **peer endpoint**, on its Tailscale address (or loopback, for two
//! studios on one machine). It carries only joining by invite, the record,
//! the master's clock, proposals and track files; the studio API stays on
//! loopback.
//!
//! A friend **joins** with an invite: their studio fetches the record and the
//! tracks it lacks (by hash), keeps following the record and keeps its clock
//! aligned to the master's, and writes the set into its own folder, so it
//! checks and renders the same mix locally. Changes from either side are
//! proposals; only the master accepts them, in one order.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use axum::extract::{Path as UrlPath, Query, State};
use axum::http::{header, HeaderMap, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use sha2::Digest;

use super::{broadcast, denied, err, ok, sets_root, last_set_file, p2p, App};
use crate::machtig::live::{self as lv, Act, Clock, Entry, Peer, Record, Refusal, SharedTrack};
use crate::machtig::{self, SetProject, SetTrack};

/// The peer endpoint's port when none is given.
pub const PEER_PORT: u16 = 7790;

pub enum Role {
    Host,
    Guest,
}

pub struct LiveState {
    pub role: Role,
    /// The set's folder name here.
    pub set: String,
    /// The set's name at the master.
    pub master_set: String,
    pub me: String,
    pub record: Record,
    // host
    pub peers: Vec<Peer>,
    /// What invites name: the studio's id (over the internet) or an address.
    pub addr: Option<String>,
    server: Option<tokio::task::JoinHandle<()>>,
    // guest
    pub master: Option<String>,
    token: Option<String>,
    pub offset_ms: i64,
    pub rtt_ms: i64,
    pub status: String,
    tasks: Vec<tokio::task::JoinHandle<()>>,
}

impl LiveState {
    /// Master time now, as this studio best knows it.
    pub fn master_now(&self) -> i64 {
        lv::now_ms() + self.offset_ms
    }

    fn stop_tasks(&mut self) {
        if let Some(s) = self.server.take() {
            s.abort();
        }
        for t in self.tasks.drain(..) {
            t.abort();
        }
    }
}

impl Drop for LiveState {
    fn drop(&mut self) {
        self.stop_tasks();
    }
}

fn live_dir(app: &App, set: &str) -> PathBuf {
    sets_root(app).join(set).join("live")
}

fn save_record(app: &App, st: &LiveState) {
    let dir = live_dir(app, &st.set);
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::fs::write(dir.join("record.json"), serde_json::to_vec_pretty(&st.record).unwrap_or_default());
    if matches!(st.role, Role::Host) {
        let _ = std::fs::write(dir.join("peers.json"), serde_json::to_vec_pretty(&st.peers).unwrap_or_default());
    }
}

fn shared(t: &SetTrack) -> SharedTrack {
    SharedTrack {
        id: t.id.clone(),
        name: t.name.clone(),
        file_name: t.file_name(),
        hash: t.hash.clone(),
        bytes: std::fs::metadata(&t.file).map(|m| m.len()).unwrap_or(0),
        frames: t.frames,
        sample_rate: t.sample_rate,
        channels: t.channels,
        analysis: t.analysis.clone(),
    }
}

/// Text files in the set's folder a deck may play (`.sgn`), relative names.
fn set_files(dir: &Path) -> Vec<(String, String)> {
    fn walk(base: &Path, dir: &Path, out: &mut Vec<(String, String)>) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        for e in rd.flatten() {
            let p = e.path();
            let name = e.file_name().to_string_lossy().into_owned();
            if p.is_dir() {
                if !matches!(name.as_str(), "bounces" | "live" | "tracks") {
                    walk(base, &p, out);
                }
            } else if name.ends_with(".sgn") {
                if let (Ok(rel), Ok(text)) = (p.strip_prefix(base), std::fs::read_to_string(&p)) {
                    out.push((rel.to_string_lossy().replace('\\', "/"), text));
                }
            }
        }
    }
    let mut out = Vec::new();
    walk(dir, dir, &mut out);
    out.sort();
    out
}

/// Notify page and followers that the record grew.
fn grew(app: &App, len: u64) {
    let _ = app.live_seq.send(len);
    broadcast(app, serde_json::json!({ "kind": "live" }));
    broadcast(app, serde_json::json!({ "kind": "set" }));
}

// ── the studio's own routes (loopback, token) ──────────────────────────

pub fn routes() -> Router<Arc<App>> {
    Router::new()
        .route("/api/app/live", get(live_get))
        .route("/api/app/live/host", post(live_host))
        .route("/api/app/live/end", post(live_end))
        .route("/api/app/live/invite", post(live_invite))
        .route("/api/app/live/revoke", post(live_revoke))
        .route("/api/app/live/play", post(live_play))
        .route("/api/app/live/stop", post(live_stop))
        .route("/api/app/live/propose", post(live_propose))
        .route("/api/app/live/join", post(live_join))
}

macro_rules! guard {
    ($app:expr, $headers:expr) => {
        if !ok(&$app, &$headers, None) {
            return denied();
        }
    };
}

fn summary(e: &Entry) -> serde_json::Value {
    let (kind, text) = match &e.act {
        Act::Tracks { tracks } => ("tracks", tracks.iter().map(|t| t.file_name.clone()).collect::<Vec<_>>().join(", ")),
        Act::Mix { text, .. } => ("mix", text.clone()),
        Act::File { name, .. } => ("file", name.clone()),
        Act::Play { bar, .. } => ("play", format!("from bar {bar}")),
        Act::Stop { .. } => ("stop", String::new()),
    };
    let at = match &e.act {
        Act::Mix { at, .. } => *at,
        _ => None,
    };
    serde_json::json!({ "seq": e.seq, "by": e.by, "at_ms": e.at_ms, "kind": kind, "text": text, "at_bar": at })
}

pub fn state_json(st: &LiveState) -> serde_json::Value {
    let tempo = mix_tempo(&st.record);
    let clock = st.record.clock();
    let now = st.master_now();
    serde_json::json!({
        "role": match st.role { Role::Host => "host", Role::Guest => "guest" },
        "set": st.set,
        "master_set": st.master_set,
        "me": st.me,
        "addr": st.addr.clone(),
        "master": st.master,
        "peers": st.peers.iter().map(|p| serde_json::json!({ "name": p.name, "joined": p.joined, "revoked": p.revoked })).collect::<Vec<_>>(),
        "length": st.record.len(),
        "entries": st.record.entries.iter().rev().take(60).rev().map(summary).collect::<Vec<_>>(),
        "clock": clock,
        "tempo": tempo,
        "bar_ms": lv::bar_ms(tempo),
        "master_now": now,
        "local_now": lv::now_ms(),
        "bar_now": clock.bar_at(now, lv::bar_ms(tempo)),
        "offset_ms": st.offset_ms,
        "rtt_ms": st.rtt_ms,
        "lookahead_bars": lv::LOOKAHEAD_BARS,
        "status": st.status,
    })
}

fn mix_tempo(r: &Record) -> f64 {
    crate::lang::mix::parse(&r.program()).ok().and_then(|p| p.tempo).map_or(174.0, |t| t.0)
}

async fn live_get(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    guard!(app, headers);
    match app.live.read().await.as_ref() {
        Some(st) => Json(state_json(st)).into_response(),
        None => Json(serde_json::json!({ "role": null })).into_response(),
    }
}

#[derive(Deserialize)]
struct HostBody {
    /// An address for the peer endpoint (tailnet or loopback); when absent,
    /// the set is shared over the internet by the studio's id.
    #[serde(default)]
    addr: Option<String>,
    #[serde(default)]
    name: Option<String>,
}

/// This machine's Tailscale IPv4 address, from the tailscale command.
fn tailscale_ip() -> Option<std::net::IpAddr> {
    let candidates = ["tailscale", "C:/Program Files/Tailscale/tailscale.exe", "/Applications/Tailscale.app/Contents/MacOS/Tailscale"];
    for c in candidates {
        let mut cmd = std::process::Command::new(c);
        cmd.args(["ip", "-4"]);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000); // no console window
        }
        if let Ok(out) = cmd.output() {
            if let Some(ip) = String::from_utf8_lossy(&out.stdout).lines().find_map(|l| l.trim().parse::<std::net::IpAddr>().ok()) {
                if lv::peer_address_allowed(ip) {
                    return Some(ip);
                }
            }
        }
    }
    None
}

async fn live_host(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<HostBody>) -> Response {
    guard!(app, headers);
    super::ensure_set(&app).await;
    if app.live.read().await.is_some() {
        return err(StatusCode::CONFLICT, "a live set is already running here: end it first");
    }
    let tcp: Option<SocketAddr> = match body.addr.as_deref().map(str::trim).filter(|a| !a.is_empty()) {
        Some("tailscale") => match tokio::task::spawn_blocking(tailscale_ip).await.ok().flatten() {
            Some(ip) => Some(SocketAddr::new(ip, PEER_PORT)),
            None => return err(StatusCode::CONFLICT, "Tailscale is not running here"),
        },
        Some(a) => match a.parse::<SocketAddr>().or_else(|_| a.parse::<std::net::IpAddr>().map(|ip| SocketAddr::new(ip, PEER_PORT))) {
            Ok(a) => Some(a),
            Err(_) => return err(StatusCode::UNPROCESSABLE_ENTITY, format!("{a:?} is not an address (100.x.y.z:7790)")),
        },
        None => None,
    };
    if let Some(addr) = tcp {
        if !lv::peer_address_allowed(addr.ip()) {
            return err(StatusCode::UNPROCESSABLE_ENTITY, format!("{} is not a Tailscale or loopback address: leave the address empty to share the set over the internet, never on an open port", addr.ip()));
        }
    }
    let (set, record) = {
        let guard = app.set.read().await;
        let Some(p) = guard.as_ref() else { return err(StatusCode::CONFLICT, "open a set first") };
        let source = p.source();
        let (check, _) = p.check(&source);
        if !check.accepted {
            return err(StatusCode::UNPROCESSABLE_ENTITY, "the set does not check: fix it before hosting it");
        }
        if std::fs::read_to_string(p.dir.join("live").join("guest.json")).is_ok() {
            return err(StatusCode::CONFLICT, "this set is followed from another studio; only its master hosts it");
        }
        let me = body.name.clone().filter(|n| !n.trim().is_empty()).unwrap_or_else(|| "master".into());
        let mut r = Record::new(&p.name);
        let now = lv::now_ms();
        r.push(&me, now, Act::Tracks { tracks: p.set.tracks.iter().map(shared).collect() });
        for (name, text) in set_files(&p.dir) {
            r.push(&me, now, Act::File { name, text });
        }
        r.push(&me, now, Act::Mix { text: source, at: None });
        (p.name.clone(), r)
    };
    let (addr, server, status) = match tcp {
        Some(addr) => {
            let listener = match tokio::net::TcpListener::bind(addr).await {
                Ok(l) => l,
                Err(e) => return err(StatusCode::CONFLICT, format!("cannot listen on {addr}: {e}")),
            };
            let addr = listener.local_addr().unwrap_or(addr);
            let router = peer_router(Arc::clone(&app));
            let server = tokio::spawn(async move {
                let _ = axum::serve(listener, router).await;
            });
            (addr.to_string(), Some(server), format!("hosting on {addr}"))
        }
        None => match p2p::online_id(&app, Duration::from_secs(15)).await {
            Ok(id) => (id.to_string(), None, "hosting over the internet (friends join with an invite)".to_string()),
            Err(e) => return err(StatusCode::BAD_GATEWAY, e),
        },
    };
    let peers: Vec<Peer> = std::fs::read(live_dir(&app, &set).join("peers.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    let me = record.entries[0].by.clone();
    let st = LiveState {
        role: Role::Host,
        set: set.clone(),
        master_set: set.clone(),
        me,
        record,
        peers,
        addr: Some(addr),
        server,
        master: None,
        token: None,
        offset_ms: 0,
        rtt_ms: 0,
        status,
        tasks: Vec::new(),
    };
    save_record(&app, &st);
    let len = st.record.len();
    let json = state_json(&st);
    *app.live.write().await = Some(st);
    grew(&app, len);
    Json(json).into_response()
}

async fn live_end(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    guard!(app, headers);
    let taken = app.live.write().await.take();
    if let Some(mut st) = taken {
        st.stop_tasks();
        if matches!(st.role, Role::Guest) {
            let _ = std::fs::remove_file(live_dir(&app, &st.set).join("guest.json"));
        }
    }
    broadcast(&app, serde_json::json!({ "kind": "live" }));
    Json(serde_json::json!({ "role": null })).into_response()
}

#[derive(Deserialize)]
struct NameBody {
    name: String,
}

async fn live_invite(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<NameBody>) -> Response {
    guard!(app, headers);
    let name = body.name.trim().to_string();
    if name.is_empty() || name.len() > 40 || !name.chars().all(|c| c.is_alphanumeric() || c == ' ' || c == '-' || c == '_') {
        return err(StatusCode::UNPROCESSABLE_ENTITY, "a friend's name is letters, digits, spaces, - and _ (at most 40)");
    }
    let mut guard = app.live.write().await;
    let Some(st) = guard.as_mut().filter(|s| matches!(s.role, Role::Host)) else { return err(StatusCode::CONFLICT, "host the set first") };
    if st.peers.iter().any(|p| p.name.eq_ignore_ascii_case(&name) && !p.revoked) {
        return err(StatusCode::CONFLICT, format!("{name} already has an invite: revoke it to make a new one"));
    }
    st.peers.retain(|p| !p.name.eq_ignore_ascii_case(&name));
    let code = lv::secret();
    st.peers.push(Peer { name: name.clone(), invite: lv::digest(&code), token: None, joined: false, revoked: false });
    save_record(&app, st);
    let text = lv::invite_text(st.addr.as_deref().unwrap_or_default(), &st.master_set, &code);
    broadcast(&app, serde_json::json!({ "kind": "live" }));
    Json(serde_json::json!({ "name": name, "invite": text })).into_response()
}

async fn live_revoke(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<NameBody>) -> Response {
    guard!(app, headers);
    let mut guard = app.live.write().await;
    let Some(st) = guard.as_mut().filter(|s| matches!(s.role, Role::Host)) else { return err(StatusCode::CONFLICT, "host the set first") };
    let Some(p) = st.peers.iter_mut().find(|p| p.name.eq_ignore_ascii_case(body.name.trim())) else { return err(StatusCode::NOT_FOUND, "no such friend") };
    p.revoked = true;
    p.token = None;
    save_record(&app, st);
    broadcast(&app, serde_json::json!({ "kind": "live" }));
    Json(state_json(st)).into_response()
}

#[derive(Deserialize)]
struct PlayBody {
    #[serde(default)]
    bar: Option<f64>,
}

/// Lead before the clock starts: every studio renders its first bars.
const START_LEAD_MS: i64 = 3000;

async fn live_play(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<PlayBody>) -> Response {
    guard!(app, headers);
    let len = {
        let mut guard = app.live.write().await;
        let Some(st) = guard.as_mut().filter(|s| matches!(s.role, Role::Host)) else { return err(StatusCode::CONFLICT, "only the master starts the set") };
        if st.record.clock().playing() {
            return err(StatusCode::CONFLICT, "the set is playing");
        }
        let bar = body.bar.unwrap_or(match st.record.clock() {
            Clock::Stopped { bar } => bar.floor().max(1.0),
            Clock::Playing { .. } => 1.0,
        });
        if bar < 1.0 {
            return err(StatusCode::UNPROCESSABLE_ENTITY, "the set starts at bar 1");
        }
        let now = lv::now_ms();
        let me = st.me.clone();
        st.record.push(&me, now, Act::Play { bar, at_ms: now + START_LEAD_MS });
        save_record(&app, st);
        st.record.len()
    };
    grew(&app, len);
    live_get(State(app), headers).await
}

async fn live_stop(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    guard!(app, headers);
    let len = {
        let mut guard = app.live.write().await;
        let Some(st) = guard.as_mut().filter(|s| matches!(s.role, Role::Host)) else { return err(StatusCode::CONFLICT, "only the master stops the set") };
        if !st.record.clock().playing() {
            return err(StatusCode::CONFLICT, "the set is not playing");
        }
        let now = lv::now_ms();
        let me = st.me.clone();
        st.record.push(&me, now, Act::Stop { at_ms: now });
        save_record(&app, st);
        st.record.len()
    };
    grew(&app, len);
    live_get(State(app), headers).await
}

#[derive(Deserialize, Serialize, Clone)]
pub struct Proposal {
    pub text: String,
    /// `.sgn` files the text plays, as (name in the set's folder, text).
    #[serde(default)]
    pub files: Vec<(String, String)>,
}

/// Judge a proposal against the master's record and, if it holds, append it.
/// Returns (seq of the mix entry, the bar it acts at).
async fn accept(app: &Arc<App>, by: &str, prop: &Proposal) -> Result<(u64, Option<f64>), Vec<Refusal>> {
    for (name, _) in &prop.files {
        if !lv::safe_name(name) || !name.ends_with(".sgn") {
            return Err(vec![Refusal { rule: "rule:live-file".into(), message: format!("{name:?} is not a .sgn file inside the set"), remedy: "name a .sgn file by a path inside the set's folder".into(), line: 0, next_bar: None }]);
        }
    }
    let mut guard = app.live.write().await;
    let Some(st) = guard.as_mut().filter(|s| matches!(s.role, Role::Host)) else {
        return Err(vec![Refusal { rule: "rule:live-ended".into(), message: "the master is not hosting the set".into(), remedy: "ask the master to host it again".into(), line: 0, next_bar: None }]);
    };
    let set_guard = app.set.read().await;
    let Some(p) = set_guard.as_ref().filter(|p| p.name == st.set) else {
        return Err(vec![Refusal { rule: "rule:live-ended".into(), message: "the master has another set open".into(), remedy: "ask the master to open the set".into(), line: 0, next_bar: None }]);
    };
    // the proposal's files are judged as they would be written
    let staged: Vec<(PathBuf, Option<String>)> = prop.files.iter().map(|(n, _)| (p.dir.join(n), std::fs::read_to_string(p.dir.join(n)).ok())).collect();
    for (n, text) in &prop.files {
        let path = p.dir.join(n);
        if let Some(d) = path.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        let _ = std::fs::write(&path, text);
    }
    let now = lv::now_ms();
    let check = |src: &str| p.check(src);
    let judged = lv::judge(&st.record, &prop.text, now, &check);
    match judged {
        Ok(at) => {
            for (name, text) in &prop.files {
                st.record.push(by, now, Act::File { name: name.clone(), text: text.clone() });
            }
            let playing = st.record.clock().playing();
            st.record.push(by, now, Act::Mix { text: prop.text.trim_end_matches('\n').to_string(), at: if playing { at } else { None } });
            let _ = std::fs::write(p.mix_path(), st.record.program());
            save_record(app, st);
            let len = st.record.len();
            drop(set_guard);
            drop(guard);
            grew(app, len);
            Ok((len, at))
        }
        Err(r) => {
            for (path, old) in staged {
                match old {
                    Some(t) => {
                        let _ = std::fs::write(&path, t);
                    }
                    None => {
                        let _ = std::fs::remove_file(&path);
                    }
                }
            }
            Err(r)
        }
    }
}

fn proposal_response(r: Result<(u64, Option<f64>), Vec<Refusal>>) -> Response {
    match r {
        Ok((seq, at)) => Json(serde_json::json!({ "accepted": true, "seq": seq, "at_bar": at })).into_response(),
        Err(refusals) => (StatusCode::CONFLICT, Json(serde_json::json!({ "accepted": false, "refusals": refusals }))).into_response(),
    }
}

async fn live_propose(State(app): State<Arc<App>>, headers: HeaderMap, Json(prop): Json<Proposal>) -> Response {
    guard!(app, headers);
    let (role, me, master, token, record, offset) = {
        let guard = app.live.read().await;
        let Some(st) = guard.as_ref() else { return err(StatusCode::CONFLICT, "no live set: host one or join one") };
        (matches!(st.role, Role::Host), st.me.clone(), st.master.clone(), st.token.clone(), st.record.clone(), st.offset_ms)
    };
    if role {
        return proposal_response(accept(&app, &me, &prop).await);
    }
    // a guest checks first, against its copy of the record and its view of
    // the master's clock, then sends it on
    {
        let guard = app.set.read().await;
        if let Some(p) = guard.as_ref() {
            let check = |src: &str| p.check(src);
            if let Err(r) = lv::judge(&record, &prop.text, lv::now_ms() + offset, &check) {
                return proposal_response(Err(r));
            }
        }
    }
    let (Some(master), Some(token)) = (master, token) else { return err(StatusCode::CONFLICT, "not joined") };
    let body = serde_json::to_value(&prop).unwrap_or_default();
    match p2p::request_json(&app, &master, Method::POST, "/peer/propose", Some(&token), Some(&body), Duration::from_secs(15)).await {
        Ok((status, body)) => (status, Json(body)).into_response(),
        Err(e) => err(StatusCode::BAD_GATEWAY, format!("the master did not answer: {e}")),
    }
}

// ── the peer endpoint (Tailscale or loopback; invite, then token) ──────

pub(super) fn peer_router(app: Arc<App>) -> Router {
    Router::new()
        .route("/peer/join", post(peer_join))
        .route("/peer/clock", get(peer_clock))
        .route("/peer/record", get(peer_record))
        .route("/peer/propose", post(peer_propose))
        .route("/peer/track/:hash", get(peer_track))
        .with_state(app)
}

/// The friend a peer token belongs to.
async fn peer_name(app: &App, headers: &HeaderMap) -> Option<String> {
    let token = headers.get(header::AUTHORIZATION)?.to_str().ok()?.strip_prefix("Bearer ")?.trim().to_string();
    let d = lv::digest(&token);
    let guard = app.live.read().await;
    let st = guard.as_ref().filter(|s| matches!(s.role, Role::Host))?;
    st.peers.iter().find(|p| !p.revoked && p.token.as_deref() == Some(d.as_str())).map(|p| p.name.clone())
}

#[derive(Deserialize)]
struct JoinBody {
    set: String,
    invite: String,
}

async fn peer_join(State(app): State<Arc<App>>, Json(body): Json<JoinBody>) -> Response {
    let mut guard = app.live.write().await;
    let Some(st) = guard.as_mut().filter(|s| matches!(s.role, Role::Host)) else { return err(StatusCode::NOT_FOUND, "no set is hosted here") };
    if body.set != st.master_set {
        return err(StatusCode::NOT_FOUND, "no such set is hosted here");
    }
    let d = lv::digest(body.invite.trim());
    let Some(p) = st.peers.iter_mut().find(|p| !p.revoked && p.invite == d) else {
        return err(StatusCode::FORBIDDEN, "this invite is not valid (it may have been revoked): ask the master for a new one");
    };
    // a new token each time: joining again (after a restart) replaces the old
    let token = lv::secret();
    p.token = Some(lv::digest(&token));
    p.joined = true;
    let name = p.name.clone();
    save_record(&app, st);
    let json = serde_json::json!({ "token": token, "name": name, "set": st.master_set, "length": st.record.len() });
    drop(guard);
    broadcast(&app, serde_json::json!({ "kind": "live" }));
    Json(json).into_response()
}

async fn peer_clock(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    if peer_name(&app, &headers).await.is_none() {
        return denied();
    }
    Json(serde_json::json!({ "ms": lv::now_ms() })).into_response()
}

#[derive(Deserialize)]
struct RecordQuery {
    #[serde(default)]
    since: u64,
    /// Seconds to wait for a new entry when there is none (long poll).
    #[serde(default)]
    wait: u64,
}

async fn peer_record(State(app): State<Arc<App>>, headers: HeaderMap, Query(q): Query<RecordQuery>) -> Response {
    if peer_name(&app, &headers).await.is_none() {
        return denied();
    }
    let mut rx = app.live_seq.subscribe();
    let len = app.live.read().await.as_ref().map_or(0, |s| s.record.len());
    if len <= q.since && q.wait > 0 {
        let _ = tokio::time::timeout(Duration::from_secs(q.wait.min(30)), async {
            while rx.changed().await.is_ok() {
                if *rx.borrow() > q.since {
                    break;
                }
            }
        })
        .await;
    }
    let guard = app.live.read().await;
    let Some(st) = guard.as_ref().filter(|s| matches!(s.role, Role::Host)) else { return err(StatusCode::GONE, "the master ended the set") };
    let from = (q.since as usize).min(st.record.entries.len());
    Json(serde_json::json!({ "set": st.master_set, "length": st.record.len(), "entries": &st.record.entries[from..] })).into_response()
}

async fn peer_propose(State(app): State<Arc<App>>, headers: HeaderMap, Json(prop): Json<Proposal>) -> Response {
    let Some(name) = peer_name(&app, &headers).await else { return denied() };
    proposal_response(accept(&app, &name, &prop).await)
}

async fn peer_track(State(app): State<Arc<App>>, headers: HeaderMap, UrlPath(hash): UrlPath<String>) -> Response {
    if peer_name(&app, &headers).await.is_none() {
        return denied();
    }
    // only a track of the set's record, from where the set has it
    let in_record = app.live.read().await.as_ref().is_some_and(|s| s.record.tracks().iter().any(|t| t.hash == hash));
    if !in_record {
        return err(StatusCode::NOT_FOUND, "not a track of this set");
    }
    let path = app.set.read().await.as_ref().and_then(|p| p.set.tracks.iter().find(|t| t.hash == hash).map(|t| t.file.clone()));
    let Some(path) = path else { return err(StatusCode::NOT_FOUND, "the master no longer has this track") };
    match tokio::fs::read(&path).await {
        Ok(bytes) => ([(header::CONTENT_TYPE, "application/octet-stream")], bytes).into_response(),
        Err(e) => err(StatusCode::NOT_FOUND, e.to_string()),
    }
}

// ── joining (the guest side) ───────────────────────────────────────────

#[derive(Deserialize)]
struct JoinRequest {
    invite: String,
    #[serde(default)]
    name: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct GuestFile {
    master: String,
    master_set: String,
    token: String,
    me: String,
}

fn folder_for(master_set: &str, master: &str) -> String {
    // a studio id is 64 letters: its first 8 tell studios apart
    let master = match p2p::Master::parse(master) {
        Ok(p2p::Master::P2p(id)) => id.to_string()[..8].to_string(),
        _ => master.to_string(),
    };
    let host: String = master.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '-' }).collect();
    let mut s = format!("{master_set}-from-{host}");
    s.truncate(64);
    s.trim_end_matches('-').to_string()
}

async fn live_join(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<JoinRequest>) -> Response {
    guard!(app, headers);
    if app.live.read().await.is_some() {
        return err(StatusCode::CONFLICT, "a live set is already running here: end it first");
    }
    let (master, master_set, code) = match lv::parse_invite(&body.invite) {
        Ok(x) => x,
        Err(e) => return err(StatusCode::UNPROCESSABLE_ENTITY, e),
    };
    if let Err(e) = p2p::Master::parse(&master) {
        return err(StatusCode::UNPROCESSABLE_ENTITY, format!("the invite does not name a studio: {e}"));
    }
    let ask = serde_json::json!({ "set": master_set, "invite": code });
    let (status, joined) = match p2p::request_json(&app, &master, Method::POST, "/peer/join", None, Some(&ask), Duration::from_secs(30)).await {
        Ok(r) => r,
        Err(e) => return err(StatusCode::BAD_GATEWAY, e),
    };
    if !status.is_success() {
        let msg = joined["error"].as_str().map(str::to_string).unwrap_or_else(|| "the master refused".into());
        return err(StatusCode::FORBIDDEN, msg);
    }
    let Some(token) = joined["token"].as_str().map(str::to_string) else { return err(StatusCode::BAD_GATEWAY, "the master answered without a token") };
    let me = body.name.filter(|n| !n.trim().is_empty()).or_else(|| joined["name"].as_str().map(str::to_string)).unwrap_or_else(|| "guest".into());
    let folder = folder_for(&master_set, &master);
    let dir = sets_root(&app).join(&folder);
    let _ = std::fs::create_dir_all(dir.join("live"));
    let _ = std::fs::create_dir_all(dir.join("tracks"));
    let _ = std::fs::create_dir_all(dir.join("bounces"));
    let gf = GuestFile { master: master.clone(), master_set: master_set.clone(), token: token.clone(), me: me.clone() };
    let _ = std::fs::write(dir.join("live").join("guest.json"), serde_json::to_vec_pretty(&gf).unwrap_or_default());
    if !dir.join("set.json").exists() {
        let set = machtig::SetFile { name: folder.clone(), sample_rate: machtig::SAMPLE_RATE, tracks: Vec::new() };
        let _ = std::fs::write(dir.join("set.json"), serde_json::to_vec_pretty(&set).unwrap_or_default());
    }
    let _ = std::fs::write(dir.join("set.mix"), "");
    let st = LiveState {
        role: Role::Guest,
        set: folder.clone(),
        master_set,
        me,
        record: Record::new(&folder),
        peers: Vec::new(),
        addr: None,
        server: None,
        master: Some(master.clone()),
        token: Some(token),
        offset_ms: 0,
        rtt_ms: 0,
        status: "joined; fetching the set".to_string(),
        tasks: Vec::new(),
    };
    *app.live.write().await = Some(st);
    // open the followed set
    if let Ok(p) = SetProject::open(&dir) {
        let _ = std::fs::write(last_set_file(&app), &p.name);
        *app.set.write().await = Some(p);
    }
    sync_clock(&app).await;
    let follower = tokio::spawn(follow(Arc::clone(&app)));
    let clock = tokio::spawn({
        let app = Arc::clone(&app);
        async move {
            loop {
                tokio::time::sleep(Duration::from_secs(15)).await;
                sync_clock(&app).await;
            }
        }
    });
    if let Some(st) = app.live.write().await.as_mut() {
        st.tasks.push(follower);
        st.tasks.push(clock);
    }
    broadcast(&app, serde_json::json!({ "kind": "live" }));
    broadcast(&app, serde_json::json!({ "kind": "set" }));
    live_get(State(app), headers).await
}

fn guest_link(st: &LiveState) -> Option<(String, String)> {
    Some((st.master.clone()?, st.token.clone()?))
}

/// Align this studio's view of the master's clock: five round trips, the
/// quickest one counts.
async fn sync_clock(app: &Arc<App>) {
    let Some((master, token)) = app.live.read().await.as_ref().and_then(guest_link) else { return };
    let mut samples = Vec::new();
    for _ in 0..5 {
        let sent = lv::now_ms();
        let Ok((_, v)) = p2p::request_json(app, &master, Method::GET, "/peer/clock", Some(&token), None, Duration::from_secs(5)).await else { continue };
        let got = lv::now_ms();
        if let Some(ms) = v["ms"].as_i64() {
            samples.push((sent, ms, got));
        }
    }
    if let Some((offset, rtt)) = lv::clock_offset(&samples) {
        if let Some(st) = app.live.write().await.as_mut() {
            st.offset_ms = offset;
            st.rtt_ms = rtt;
        }
    }
}

fn set_status(app: &Arc<App>, msg: String) {
    let app = Arc::clone(app);
    tokio::spawn(async move {
        if let Some(st) = app.live.write().await.as_mut() {
            st.status = msg;
        }
        broadcast(&app, serde_json::json!({ "kind": "live" }));
    });
}

/// Follow the master's record: long-poll for entries, fetch the tracks they
/// name, write the set here.
async fn follow(app: Arc<App>) {
    loop {
        let Some((master, token, since)) = app.live.read().await.as_ref().and_then(|st| guest_link(st).map(|(m, t)| (m, t, st.record.len()))) else { return };
        let resp = p2p::request_json(&app, &master, Method::GET, &format!("/peer/record?since={since}&wait=20"), Some(&token), None, Duration::from_secs(35)).await;
        let body: serde_json::Value = match resp {
            Ok((s, v)) if s.is_success() => v,
            Ok((s, _)) => {
                set_status(&app, format!("the master answered {s}: retrying"));
                tokio::time::sleep(Duration::from_secs(3)).await;
                continue;
            }
            Err(e) => {
                set_status(&app, format!("lost the master ({e}): retrying"));
                tokio::time::sleep(Duration::from_secs(3)).await;
                continue;
            }
        };
        let entries: Vec<Entry> = serde_json::from_value(body["entries"].clone()).unwrap_or_default();
        if entries.is_empty() {
            continue;
        }
        if let Err(e) = apply(&app, &master, &token, &entries).await {
            set_status(&app, e);
            tokio::time::sleep(Duration::from_secs(3)).await;
        }
    }
}

/// Take entries from the master into this studio's copy of the set.
async fn apply(app: &Arc<App>, master: &str, token: &str, entries: &[Entry]) -> Result<(), String> {
    let (folder, mut record) = {
        let guard = app.live.read().await;
        let st = guard.as_ref().ok_or("the live set ended")?;
        (st.set.clone(), st.record.clone())
    };
    let before_tracks = record.tracks();
    record.extend(entries).map_err(|e| format!("the record is out of order ({e}): leave and join again"))?;
    let dir = sets_root(app).join(&folder);
    // tracks: fetch what is missing, by hash
    let tracks = record.tracks();
    if tracks != before_tracks || !tracks.iter().all(|t| dir.join("tracks").join(&t.file_name).is_file()) {
        let total = tracks.len();
        for (i, t) in tracks.iter().enumerate() {
            if !lv::safe_name(&t.file_name) || t.file_name.contains('/') || t.file_name.contains('\\') {
                return Err(format!("the master named a track {:?}, which cannot be a file name here", t.file_name));
            }
            let path = dir.join("tracks").join(&t.file_name);
            let have = std::fs::read(&path).ok().map(|b| format!("{:x}", sha2::Sha256::digest(&b)));
            if have.as_deref() == Some(t.hash.as_str()) {
                continue;
            }
            let mb = t.bytes as f64 / 1e6;
            set_status(app, format!("fetching {} ({}/{total}, {mb:.1} MB)", t.file_name, i + 1));
            let part = path.with_extension("part");
            let started = std::time::Instant::now();
            let mut last = std::time::Instant::now();
            let name = t.file_name.clone();
            let got = p2p::download(app, master, &format!("/peer/track/{}", t.hash), token, &part, Duration::from_secs(60), |n| {
                if last.elapsed() >= Duration::from_secs(1) {
                    last = std::time::Instant::now();
                    let rate = n as f64 / started.elapsed().as_secs_f64().max(0.001) / 1e6;
                    set_status(app, format!("fetching {name} ({}/{total}): {:.1} of {mb:.1} MB, {rate:.2} MB/s", i + 1, n as f64 / 1e6));
                }
            })
            .await
            .map_err(|e| format!("fetching {}: {e}: retrying", t.file_name))?;
            if got != t.hash {
                let _ = std::fs::remove_file(&part);
                return Err(format!("{} arrived damaged (its hash differs): retrying", t.file_name));
            }
            std::fs::rename(&part, &path).map_err(|e| e.to_string())?;
        }
    }
    // files, program, tracks
    for (name, text) in record.files() {
        if !lv::safe_name(&name) {
            continue;
        }
        let path = dir.join(&name);
        if let Some(d) = path.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        let _ = std::fs::write(path, text);
    }
    let set = machtig::SetFile {
        name: folder.clone(),
        sample_rate: machtig::SAMPLE_RATE,
        tracks: tracks
            .iter()
            .map(|t| SetTrack {
                id: t.id.clone(),
                name: t.name.clone(),
                file: dir.join("tracks").join(&t.file_name).display().to_string(),
                hash: t.hash.clone(),
                frames: t.frames,
                sample_rate: t.sample_rate,
                channels: t.channels,
                analysis: t.analysis.clone(),
            })
            .collect(),
    };
    std::fs::write(dir.join("set.json"), serde_json::to_vec_pretty(&set).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("set.mix"), record.program()).map_err(|e| e.to_string())?;
    let len = record.len();
    {
        let mut guard = app.live.write().await;
        let st = guard.as_mut().ok_or("the live set ended")?;
        st.record = record;
        st.status = format!("following the master: {len} entries");
        save_record(app, st);
    }
    // the open set is the followed one, its decoded tracks kept
    {
        let mut guard = app.set.write().await;
        match guard.as_mut() {
            Some(p) if p.name == folder => p.set = set,
            _ => {
                if let Ok(p) = SetProject::open(&dir) {
                    *guard = Some(p);
                }
            }
        }
    }
    grew(app, len);
    Ok(())
}

/// Resume a live set after a restart: a guest rejoins its master with the
/// token it has (the master hands out a new token only on joining, so a
/// restarted master means joining again).
pub async fn resume(app: Arc<App>) {
    let Some(name) = std::fs::read_to_string(last_set_file(&app)).ok().map(|s| s.trim().to_string()) else { return };
    let dir = sets_root(&app).join(&name);
    let Some(gf) = std::fs::read(dir.join("live").join("guest.json")).ok().and_then(|b| serde_json::from_slice::<GuestFile>(&b).ok()) else { return };
    let record: Record = std::fs::read(dir.join("live").join("record.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_else(|| Record::new(&name));
    let st = LiveState {
        role: Role::Guest,
        set: name.clone(),
        master_set: gf.master_set,
        me: gf.me,
        record,
        peers: Vec::new(),
        addr: None,
        server: None,
        master: Some(gf.master.clone()),
        token: Some(gf.token),
        offset_ms: 0,
        rtt_ms: 0,
        status: "rejoining the master".to_string(),
        tasks: Vec::new(),
    };
    *app.live.write().await = Some(st);
    sync_clock(&app).await;
    let follower = tokio::spawn(follow(Arc::clone(&app)));
    if let Some(st) = app.live.write().await.as_mut() {
        st.tasks.push(follower);
    }
}

/// Whether the open set may be changed from this studio's own editor: not
/// while it follows a master, and only through proposals while hosted.
pub async fn edits_refused(app: &App) -> Option<&'static str> {
    let guard = app.live.read().await;
    match guard.as_ref() {
        Some(st) if matches!(st.role, Role::Guest) => Some("this set follows its master: propose changes instead"),
        Some(_) => Some("the set is live: propose changes instead (they are judged against the set as it plays)"),
        None => None,
    }
}

/// While hosting, the master's track changes go into the record. Changing a
/// track's markers or tempo would move what already played, so it waits for
/// the set to stop.
pub async fn tracks_changed(app: &Arc<App>) {
    let len = {
        let mut guard = app.live.write().await;
        let Some(st) = guard.as_mut().filter(|s| matches!(s.role, Role::Host)) else { return };
        let tracks: Vec<SharedTrack> = match app.set.read().await.as_ref() {
            Some(p) if p.name == st.set => p.set.tracks.iter().map(shared).collect(),
            _ => return,
        };
        if tracks == st.record.tracks() {
            return;
        }
        let me = st.me.clone();
        st.record.push(&me, lv::now_ms(), Act::Tracks { tracks });
        save_record(app, st);
        st.record.len()
    };
    grew(app, len);
}

/// Some(reason) when a track may not change now.
pub async fn track_edit_refused(app: &App) -> Option<&'static str> {
    let guard = app.live.read().await;
    match guard.as_ref() {
        Some(st) if matches!(st.role, Role::Guest) => Some("this set follows its master; only the master changes its tracks"),
        Some(st) if st.record.clock().playing() => Some("the set is playing: stop it before changing a track's markers or tempo"),
        _ => None,
    }
}
