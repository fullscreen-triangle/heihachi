//! The endpoints of the shape panel and of the ribbons (`daw/shape.rs` and
//! `daw/links.rs` hold the rules).
//!
//! Both only read. A shape runs its lines on a copy of the session and keeps
//! nothing but the audio of the last one asked for, in memory, so the page
//! can play the two sides it has just drawn.

use std::sync::{Arc, Mutex};

use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;

use super::{denied, err, ok, wav_response, App};
use crate::daw::{links, shape};

pub fn routes() -> Router<Arc<App>> {
    Router::new()
        .route("/api/app/shape", post(shape_post))
        .route("/api/app/shape/audio", get(shape_audio))
        .route("/api/app/links", get(links_get))
}

/// The two sides of the last shape, to be heard. The side as it is is also
/// kept whole: while a cut is dragged, only the cut side is rendered again.
struct Heard {
    id: u64,
    rate: u32,
    /// What the side as it is was read from: the session, the target, the
    /// lines that make it and the stretch asked for.
    key: String,
    before: shape::Side,
    frames: (u64, u64),
    after: Option<Vec<f32>>,
}

fn key_of(session: &crate::daw::Session, req: &shape::Request) -> String {
    use sha2::Digest;
    let what = serde_json::json!([session, req.target, req.make, req.from, req.to]);
    format!("{:x}", sha2::Sha256::digest(what.to_string().as_bytes()))
}

static LAST: Mutex<Option<Heard>> = Mutex::new(None);
static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

async fn shape_post(State(app): State<Arc<App>>, headers: HeaderMap, Json(req): Json<shape::Request>) -> Response {
    if !ok(&app, &headers, None) {
        return denied();
    }
    let (session, dir) = match app.project.read().await.as_ref() {
        Some(p) => (p.session.clone(), p.dir.clone()),
        None => return err(StatusCode::CONFLICT, "no project open"),
    };
    let rate = session.sample_rate;
    let key = key_of(&session, &req);
    let known = {
        let last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        last.as_ref().filter(|h| h.key == key).map(|h| shape::Known { side: h.before.clone(), frames: h.frames })
    };
    let reused = known.is_some();
    let out = tokio::task::spawn_blocking(move || {
        let started = std::time::Instant::now();
        shape::shape_from(&session, &dir, &req, known).map(|r| (r, started.elapsed().as_millis() as u64))
    })
    .await
    .unwrap_or_else(|e| Err(e.to_string()));
    match out {
        Ok((mut report, ms)) => {
            let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let after = report.after.as_mut().map(|a| std::mem::take(&mut a.audio));
            let mut v = serde_json::to_value(&report).unwrap_or_default();
            v["heard"] = serde_json::json!(id);
            v["elapsed_ms"] = serde_json::json!(ms);
            v["reused_before"] = serde_json::json!(reused);
            *LAST.lock().unwrap_or_else(|e| e.into_inner()) = Some(Heard { id, rate, key, before: report.before, frames: report.frames, after });
            Json(v).into_response()
        }
        Err(e) => err(StatusCode::UNPROCESSABLE_ENTITY, e),
    }
}

#[derive(Deserialize)]
struct AudioQuery {
    id: u64,
    /// `before` or `after`.
    side: String,
    t: Option<String>,
}

/// One side of the last shape as a WAV.
async fn shape_audio(State(app): State<Arc<App>>, headers: HeaderMap, Query(q): Query<AudioQuery>) -> Response {
    if !ok(&app, &headers, q.t.as_deref()) {
        return denied();
    }
    let (rate, data) = {
        let last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let Some(h) = last.as_ref().filter(|h| h.id == q.id) else { return err(StatusCode::NOT_FOUND, "that shape has been replaced by a newer one") };
        let data = match q.side.as_str() {
            "before" => Some(h.before.audio.clone()),
            "after" => h.after.clone(),
            _ => None,
        };
        match data {
            Some(d) => (h.rate, d),
            None => return err(StatusCode::NOT_FOUND, "that side was not rendered"),
        }
    };
    match crate::daw::pad::wav_bytes(2, rate, &data) {
        Ok(b) => wav_response(b),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

/// Every link of the open project.
async fn links_get(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    if !ok(&app, &headers, None) {
        return denied();
    }
    let (session, dir, renders) = match app.project.read().await.as_ref() {
        Some(p) => (p.session.clone(), p.dir.clone(), p.renders()),
        None => return Json(links::Graph::default()).into_response(),
    };
    match tokio::task::spawn_blocking(move || links::build(&session, &dir, &renders)).await {
        Ok(g) => Json(g).into_response(),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}
