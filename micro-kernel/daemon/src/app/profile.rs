//! The profile's endpoints (`daw/profile.rs` holds the rules).
//!
//! The profile is one text file in the project, `track.profile`. Reading it
//! computes each slot's and plan's state from the session and the edit
//! journal; adding a slot or a plan rewrites the file; running a plan writes
//! and runs an edit script like any other change.

use std::sync::Arc;

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;

use super::{broadcast, denied, err, ok, run_edit, App, EditRun};
use crate::daw::profile::{self, NewPlan, NewSlot};

pub fn routes() -> Router<Arc<App>> {
    Router::new()
        .route("/api/app/profile", get(profile_get))
        .route("/api/app/profile/check", post(profile_check))
        .route("/api/app/profile/plan", post(profile_plan))
        .route("/api/app/profile/fill", post(profile_fill))
}

macro_rules! guard {
    ($app:expr, $headers:expr) => {
        if !ok(&$app, &$headers, None) {
            return denied();
        }
    };
}

async fn current(app: &App) -> Result<profile::View, Response> {
    let (session, dir) = match app.project.read().await.as_ref() {
        Some(p) => (p.session.clone(), p.dir.clone()),
        None => return Err(err(StatusCode::CONFLICT, "no project open")),
    };
    let source = std::fs::read_to_string(profile::path(&dir)).ok();
    Ok(profile::view(source.as_deref(), &session, &dir))
}

async fn profile_get(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    guard!(app, headers);
    match current(&app).await {
        Ok(v) => Json(v).into_response(),
        Err(r) => r,
    }
}

#[derive(Deserialize)]
struct CheckBody {
    source: String,
}

async fn profile_check(State(app): State<Arc<App>>, headers: HeaderMap, Json(b): Json<CheckBody>) -> Response {
    guard!(app, headers);
    let session = match app.project.read().await.as_ref() {
        Some(p) => p.session.clone(),
        None => return err(StatusCode::CONFLICT, "no project open"),
    };
    let (r, summary) = profile::check(&b.source, &session);
    Json(serde_json::json!({ "accepted": r.accepted, "diagnostics": r.diagnostics, "declarations": [], "summary": summary })).into_response()
}

#[derive(Deserialize)]
struct PlanBody {
    slot: String,
    /// For a slot the file does not have yet.
    #[serde(default, rename = "where")]
    span: Option<String>,
    #[serde(default)]
    wants: Vec<String>,
    #[serde(default)]
    note: Option<String>,
    #[serde(default)]
    plan: Option<PlanPart>,
}

#[derive(Deserialize)]
struct PlanPart {
    name: String,
    #[serde(default)]
    note: Option<String>,
    #[serde(default)]
    lines: Vec<String>,
}

/// Add a slot (when the file has none of that name) and a plan under it.
async fn profile_plan(State(app): State<Arc<App>>, headers: HeaderMap, Json(b): Json<PlanBody>) -> Response {
    guard!(app, headers);
    let written = {
        // the write lock: two additions cannot read the same file and lose one
        let project = app.project.write().await;
        let Some(p) = project.as_ref() else { return err(StatusCode::CONFLICT, "no project open") };
        let file = profile::path(&p.dir);
        let source = std::fs::read_to_string(&file).unwrap_or_default();
        let slot = NewSlot { span: b.span.filter(|w| !w.trim().is_empty()), wants: b.wants, note: b.note };
        let plan = b.plan.map(|x| NewPlan { name: x.name, note: x.note, lines: x.lines });
        let (text, name) = match profile::add(&source, &p.name, &p.session, &b.slot, &slot, plan.as_ref()) {
            Ok(x) => x,
            Err(e) => return err(StatusCode::UNPROCESSABLE_ENTITY, e),
        };
        if let Err(e) = std::fs::write(&file, &text) {
            return err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
        }
        name
    };
    broadcast(&app, serde_json::json!({ "kind": "file", "path": profile::FILE }));
    broadcast(&app, serde_json::json!({ "kind": "profile" }));
    match current(&app).await {
        Ok(v) => Json(serde_json::json!({ "plan": written, "profile": v })).into_response(),
        Err(r) => r,
    }
}

#[derive(Deserialize)]
struct FillBody {
    slot: String,
    plan: String,
    #[serde(default)]
    by: Option<String>,
}

/// Run a plan's lines as one edit script. The slot is filled if the
/// session then holds what the plan names, in the slot's bars.
async fn profile_fill(State(app): State<Arc<App>>, headers: HeaderMap, Json(b): Json<FillBody>) -> Response {
    guard!(app, headers);
    let (title, source) = {
        let project = app.project.read().await;
        let Some(p) = project.as_ref() else { return err(StatusCode::CONFLICT, "no project open") };
        let Ok(text) = std::fs::read_to_string(profile::path(&p.dir)) else { return err(StatusCode::NOT_FOUND, "this project has no profile yet") };
        let view = profile::view(Some(&text), &p.session, &p.dir);
        if let Some(pl) = view.slots.iter().find(|s| s.name == b.slot).and_then(|s| s.plans.iter().find(|x| x.name == b.plan)) {
            if let Some(r) = &pl.ran {
                return err(StatusCode::CONFLICT, format!("{} already ran as {}; undo that script to take it back", profile::title(&b.slot, &b.plan), r.file));
            }
        }
        match profile::script(&text, &p.session, &b.slot, &b.plan) {
            Ok(x) => x,
            Err(e) => return err(StatusCode::UNPROCESSABLE_ENTITY, e),
        }
    };
    let by = if b.by.as_deref() == Some("assistant") { "assistant" } else { "you" };
    let r = run_edit(&app, EditRun::New { title, source, by: by.into() }).await;
    if r.status() != StatusCode::OK {
        return r;
    }
    broadcast(&app, serde_json::json!({ "kind": "profile" }));
    let file = match axum::body::to_bytes(r.into_body(), 64 << 20).await.ok().and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok()) {
        Some(v) => v["file"].clone(),
        None => serde_json::Value::Null,
    };
    match current(&app).await {
        Ok(v) => Json(serde_json::json!({ "file": file, "profile": v })).into_response(),
        Err(r) => r,
    }
}
