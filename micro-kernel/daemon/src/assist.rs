//! The assistants: OpenAI and DeepSeek models, reached from here and never
//! from the page.
//!
//! The API keys are read on this machine and stay in this process. The page
//! sends a conversation; the daemon adds what the studio knows (the open
//! file, the session, the latest margins), calls the provider, and streams
//! the reply back. DeepSeek is reached over chat-completions, OpenAI over its
//! Responses API (its reasoning models take function tools only there).
//!
//! The model acts only through tools the page runs. Reading is free; a file
//! write or a mix patch waits for the user's Approve unless they have said
//! otherwise, and `.sgn`/`.mma` proposals are checked by the compiler.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, Mutex};

#[derive(Debug, Clone, Serialize)]
pub struct ProviderInfo {
    pub id: &'static str,
    pub label: &'static str,
    pub available: bool,
    /// Where the key was found (a path or "environment"), never the key.
    pub key_source: Option<String>,
}

#[derive(Clone)]
struct Provider {
    id: &'static str,
    label: &'static str,
    base: &'static str,
    env: &'static str,
    key: Option<String>,
    key_source: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    pub content: String,
}

/// A tool call the model asked for, assembled from its streamed pieces.
#[derive(Debug, Clone, Serialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// The arguments as the model wrote them: a JSON object, as text.
    pub arguments: String,
}

/// One event of a streamed reply.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum StreamEvent {
    Text { text: String },
    Thinking { text: String },
    /// The model wants these tools run. The page runs them (asking the user
    /// first when they change anything) and continues the conversation.
    ToolCalls { calls: Vec<ToolCall>, reasoning: String },
    Error { message: String },
    Done,
}

pub struct Assist {
    client: reqwest::Client,
    /// Behind a lock so a key set from the page takes effect at once.
    providers: std::sync::RwLock<Vec<Provider>>,
    models: Mutex<HashMap<&'static str, Vec<String>>>,
}

/// Read `KEY=value` lines (quotes and `export ` tolerated).
fn parse_env(text: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let line = line.strip_prefix("export ").unwrap_or(line);
        if let Some((k, v)) = line.split_once('=') {
            let v = v.trim().trim_matches(|c| c == '"' || c == '\'').to_string();
            if !v.is_empty() {
                out.insert(k.trim().to_string(), v);
            }
        }
    }
    out
}

impl Assist {
    /// Keys come from the environment first, then from each file in
    /// `files`, in order; the first place that has a key wins.
    pub fn load(files: &[PathBuf]) -> Self {
        let mut providers = vec![
            Provider { id: "openai", label: "OpenAI", base: "https://api.openai.com/v1", env: "OPENAI_API_KEY", key: None, key_source: None },
            Provider { id: "deepseek", label: "DeepSeek", base: "https://api.deepseek.com", env: "DEEPSEEK_API_KEY", key: None, key_source: None },
        ];
        let parsed: Vec<(PathBuf, HashMap<String, String>)> = files
            .iter()
            .filter_map(|f| std::fs::read_to_string(f).ok().map(|t| (f.clone(), parse_env(&t))))
            .collect();
        for p in &mut providers {
            if let Ok(k) = std::env::var(p.env) {
                if !k.trim().is_empty() {
                    p.key = Some(k.trim().to_string());
                    p.key_source = Some("environment".into());
                    continue;
                }
            }
            for (path, vars) in &parsed {
                if let Some(k) = vars.get(p.env) {
                    p.key = Some(k.clone());
                    p.key_source = Some(path.display().to_string());
                    break;
                }
            }
        }
        Self {
            client: reqwest::Client::builder()
                .connect_timeout(Duration::from_secs(15))
                .timeout(Duration::from_secs(300))
                .build()
                .unwrap_or_default(),
            providers: std::sync::RwLock::new(providers),
            models: Mutex::new(HashMap::new()),
        }
    }

    fn read(&self) -> std::sync::RwLockReadGuard<'_, Vec<Provider>> {
        self.providers.read().unwrap_or_else(|e| e.into_inner())
    }

    pub fn providers(&self) -> Vec<ProviderInfo> {
        self.read()
            .iter()
            .map(|p| ProviderInfo { id: p.id, label: p.label, available: p.key.is_some(), key_source: p.key_source.clone() })
            .collect()
    }

    pub fn any(&self) -> Option<&'static str> {
        self.read().iter().find(|p| p.key.is_some()).map(|p| p.id)
    }

    fn provider(&self, id: &str) -> Result<Provider, String> {
        let list = self.read();
        let p = list.iter().find(|p| p.id == id).ok_or_else(|| format!("unknown provider {id:?}"))?;
        if p.key.is_none() {
            return Err(format!("no {} key: add one under Settings (the key icon in the title bar)", p.label));
        }
        Ok(p.clone())
    }

    /// Set (or, with `None`, remove) a provider's key: written to `file`
    /// (the studio's keys.env) and used from now on. The key is never
    /// returned to anyone; only where it is kept.
    pub async fn set_key(&self, file: &Path, id: &str, key: Option<&str>) -> Result<(), String> {
        let env = {
            let list = self.read();
            list.iter().find(|p| p.id == id).map(|p| p.env).ok_or_else(|| format!("unknown provider {id:?}"))?
        };
        let key = key.map(str::trim).filter(|k| !k.is_empty());
        if let Some(k) = key {
            if k.len() > 400 || k.chars().any(|c| c.is_whitespace() || c.is_control() || c == '"' || c == '\'') {
                return Err("that does not look like an API key (it has spaces, quotes or is very long)".into());
            }
        }
        let old = std::fs::read_to_string(file).unwrap_or_default();
        let mut lines: Vec<String> = old
            .lines()
            .filter(|l| {
                let l = l.trim();
                let l = l.strip_prefix("export ").unwrap_or(l);
                l.split_once('=').map(|(k, _)| k.trim() != env).unwrap_or(true)
            })
            .map(str::to_string)
            .collect();
        if let Some(k) = key {
            lines.push(format!("{env}={k}"));
        }
        if let Some(dir) = file.parent() {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        let mut text = lines.join("\n");
        if !text.is_empty() {
            text.push('\n');
        }
        std::fs::write(file, text).map_err(|e| format!("could not write {}: {e}", file.display()))?;
        {
            let mut list = self.providers.write().unwrap_or_else(|e| e.into_inner());
            if let Some(p) = list.iter_mut().find(|p| p.id == id) {
                p.key = key.map(str::to_string);
                p.key_source = key.map(|_| file.display().to_string());
            }
        }
        self.models.lock().await.remove(id);
        Ok(())
    }

    /// Chat models the key can use, from the provider's own list.
    pub async fn models(&self, id: &str) -> Result<Vec<String>, String> {
        let p = self.provider(id)?;
        if let Some(m) = self.models.lock().await.get(p.id) {
            return Ok(m.clone());
        }
        let resp = self
            .client
            .get(format!("{}/models", p.base))
            .bearer_auth(p.key.as_deref().unwrap_or_default())
            .send()
            .await
            .map_err(|e| format!("{}: {e}", p.label))?;
        let status = resp.status();
        let body: serde_json::Value = resp.json().await.map_err(|e| format!("{}: {e}", p.label))?;
        if !status.is_success() {
            return Err(format!("{} refused the model list ({status}): {}", p.label, error_text(&body)));
        }
        let mut ids: Vec<String> = body["data"]
            .as_array()
            .map(|a| a.iter().filter_map(|m| m["id"].as_str().map(str::to_string)).collect())
            .unwrap_or_default();
        ids.retain(|m| is_chat_model(p.id, m));
        ids.sort();
        self.models.lock().await.insert(p.id, ids.clone());
        Ok(ids)
    }

    pub async fn default_model(&self, id: &str) -> Result<String, String> {
        let models = self.models(id).await?;
        pick_default(id, &models).ok_or_else(|| format!("{id}: the key lists no chat model"))
    }

    fn request(
        &self,
        p: &Provider,
        model: &str,
        messages: &serde_json::Value,
        stream: bool,
        tools: Option<&serde_json::Value>,
    ) -> reqwest::RequestBuilder {
        let mut body = serde_json::json!({ "model": model, "messages": messages, "stream": stream });
        if let Some(t) = tools {
            body["tools"] = t.clone();
        }
        self.client
            .post(format!("{}/chat/completions", p.base))
            .bearer_auth(p.key.as_deref().unwrap_or_default())
            .json(&body)
    }

    /// One reply, whole.
    pub async fn complete(&self, id: &str, model: &str, messages: &[Message]) -> Result<String, String> {
        let p = self.provider(id)?;
        let messages = serde_json::to_value(messages).unwrap_or_default();
        let resp = self.request(&p, model, &messages, false, None).send().await.map_err(|e| format!("{}: {e}", p.label))?;
        let status = resp.status();
        let body: serde_json::Value = resp.json().await.map_err(|e| format!("{}: {e}", p.label))?;
        if !status.is_success() {
            return Err(format!("{} ({status}): {}", p.label, error_text(&body)));
        }
        Ok(body["choices"][0]["message"]["content"].as_str().unwrap_or_default().to_string())
    }

    /// Stream a reply into `tx`. Always ends with `Done` or `Error`; a reply
    /// that calls tools sends `ToolCalls` just before `Done`.
    pub async fn stream(
        &self,
        id: &str,
        model: &str,
        messages: Vec<serde_json::Value>,
        tools: Option<serde_json::Value>,
        tx: mpsc::Sender<StreamEvent>,
    ) {
        let p = match self.provider(id) {
            Ok(p) => p,
            Err(e) => {
                let _ = tx.send(StreamEvent::Error { message: e }).await;
                return;
            }
        };
        // OpenAI's reasoning models refuse function tools on chat-completions;
        // the Responses API takes them at any effort.
        if p.id == "openai" {
            return self.stream_responses(&p, model, &messages, tools.as_ref(), tx).await;
        }
        let messages = serde_json::Value::Array(messages);
        let resp = match self.request(&p, model, &messages, true, tools.as_ref()).send().await {
            Ok(r) => r,
            Err(e) => {
                let _ = tx.send(StreamEvent::Error { message: format!("{}: {e}", p.label) }).await;
                return;
            }
        };
        if !resp.status().is_success() {
            let status = resp.status();
            let body: serde_json::Value = resp.json().await.unwrap_or_default();
            let _ = tx.send(StreamEvent::Error { message: format!("{} ({status}): {}", p.label, error_text(&body)) }).await;
            return;
        }
        let mut bytes = resp.bytes_stream();
        let mut buf = String::new();
        // tool calls arrive in pieces, keyed by index
        let mut calls: Vec<ToolCall> = Vec::new();
        let mut reasoning = String::new();
        while let Some(chunk) = bytes.next().await {
            let chunk = match chunk {
                Ok(c) => c,
                Err(e) => {
                    let _ = tx.send(StreamEvent::Error { message: format!("{}: {e}", p.label) }).await;
                    return;
                }
            };
            buf.push_str(&String::from_utf8_lossy(&chunk));
            while let Some(nl) = buf.find('\n') {
                let line = buf[..nl].trim().to_string();
                buf.drain(..=nl);
                let Some(data) = line.strip_prefix("data:") else { continue };
                let data = data.trim();
                if data == "[DONE]" {
                    finish(calls, reasoning, &tx).await;
                    return;
                }
                let Ok(v) = serde_json::from_str::<serde_json::Value>(data) else { continue };
                let delta = &v["choices"][0]["delta"];
                if let Some(parts) = delta["tool_calls"].as_array() {
                    for part in parts {
                        let i = part["index"].as_u64().unwrap_or(calls.len() as u64) as usize;
                        while calls.len() <= i {
                            calls.push(ToolCall { id: String::new(), name: String::new(), arguments: String::new() });
                        }
                        let c = &mut calls[i];
                        if let Some(x) = part["id"].as_str() {
                            c.id.push_str(x);
                        }
                        if let Some(x) = part["function"]["name"].as_str() {
                            c.name.push_str(x);
                        }
                        if let Some(x) = part["function"]["arguments"].as_str() {
                            c.arguments.push_str(x);
                        }
                    }
                }
                if let Some(t) = delta["reasoning_content"].as_str().filter(|t| !t.is_empty()) {
                    reasoning.push_str(t);
                    if tx.send(StreamEvent::Thinking { text: t.to_string() }).await.is_err() {
                        return;
                    }
                }
                if let Some(t) = delta["content"].as_str().filter(|t| !t.is_empty()) {
                    if tx.send(StreamEvent::Text { text: t.to_string() }).await.is_err() {
                        return;
                    }
                }
            }
        }
        finish(calls, reasoning, &tx).await;
    }

    /// OpenAI's Responses API, for the same conversation and tools. Nothing is
    /// stored at OpenAI (`store: false`); the page keeps the conversation.
    async fn stream_responses(
        &self,
        p: &Provider,
        model: &str,
        messages: &[serde_json::Value],
        tools: Option<&serde_json::Value>,
        tx: mpsc::Sender<StreamEvent>,
    ) {
        let mut body = serde_json::json!({
            "model": model,
            "input": responses_input(messages),
            "stream": true,
            "store": false,
        });
        if let Some(t) = tools {
            body["tools"] = responses_tools(t);
        }
        let resp = match self.client.post(format!("{}/responses", p.base)).bearer_auth(p.key.as_deref().unwrap_or_default()).json(&body).send().await {
            Ok(r) => r,
            Err(e) => {
                let _ = tx.send(StreamEvent::Error { message: format!("{}: {e}", p.label) }).await;
                return;
            }
        };
        if !resp.status().is_success() {
            let status = resp.status();
            let body: serde_json::Value = resp.json().await.unwrap_or_default();
            let _ = tx.send(StreamEvent::Error { message: format!("{} ({status}): {}", p.label, error_text(&body)) }).await;
            return;
        }
        let mut bytes = resp.bytes_stream();
        let mut buf = String::new();
        let mut calls: Vec<ToolCall> = Vec::new();
        while let Some(chunk) = bytes.next().await {
            let chunk = match chunk {
                Ok(c) => c,
                Err(e) => {
                    let _ = tx.send(StreamEvent::Error { message: format!("{}: {e}", p.label) }).await;
                    return;
                }
            };
            buf.push_str(&String::from_utf8_lossy(&chunk));
            while let Some(nl) = buf.find('\n') {
                let line = buf[..nl].trim().to_string();
                buf.drain(..=nl);
                let Some(data) = line.strip_prefix("data:") else { continue };
                let Ok(v) = serde_json::from_str::<serde_json::Value>(data.trim()) else { continue };
                match v["type"].as_str().unwrap_or_default() {
                    "response.output_text.delta" => {
                        if let Some(t) = v["delta"].as_str().filter(|t| !t.is_empty()) {
                            if tx.send(StreamEvent::Text { text: t.to_string() }).await.is_err() {
                                return;
                            }
                        }
                    }
                    "response.reasoning_summary_text.delta" => {
                        if let Some(t) = v["delta"].as_str().filter(|t| !t.is_empty()) {
                            let _ = tx.send(StreamEvent::Thinking { text: t.to_string() }).await;
                        }
                    }
                    "response.output_item.done" if v["item"]["type"] == "function_call" => {
                        let item = &v["item"];
                        calls.push(ToolCall {
                            id: item["call_id"].as_str().unwrap_or_default().to_string(),
                            name: item["name"].as_str().unwrap_or_default().to_string(),
                            arguments: item["arguments"].as_str().unwrap_or("{}").to_string(),
                        });
                    }
                    "response.failed" | "error" => {
                        let e = &v["response"]["error"];
                        let message = e["message"].as_str().or(v["message"].as_str()).or(v["error"]["message"].as_str()).unwrap_or("the response failed");
                        let _ = tx.send(StreamEvent::Error { message: format!("{}: {message}", p.label) }).await;
                        return;
                    }
                    "response.completed" | "response.incomplete" => {
                        finish(calls, String::new(), &tx).await;
                        return;
                    }
                    _ => {}
                }
            }
        }
        finish(calls, String::new(), &tx).await;
    }
}

/// Chat-completions messages as Responses input items: tool calls become
/// `function_call` items and tool results `function_call_output` items.
fn responses_input(messages: &[serde_json::Value]) -> serde_json::Value {
    let mut items = Vec::new();
    for m in messages {
        let text = m["content"].as_str().unwrap_or_default();
        match m["role"].as_str().unwrap_or_default() {
            "system" => items.push(serde_json::json!({ "role": "developer", "content": text })),
            "user" => items.push(serde_json::json!({ "role": "user", "content": text })),
            "assistant" => {
                if !text.is_empty() {
                    items.push(serde_json::json!({ "role": "assistant", "content": text }));
                }
                for c in m["tool_calls"].as_array().into_iter().flatten() {
                    items.push(serde_json::json!({
                        "type": "function_call",
                        "call_id": c["id"],
                        "name": c["function"]["name"],
                        "arguments": c["function"]["arguments"].as_str().unwrap_or("{}"),
                    }));
                }
            }
            "tool" => items.push(serde_json::json!({ "type": "function_call_output", "call_id": m["tool_call_id"], "output": text })),
            _ => {}
        }
    }
    serde_json::Value::Array(items)
}

/// Chat-completions tool definitions, flattened as the Responses API wants.
fn responses_tools(tools: &serde_json::Value) -> serde_json::Value {
    let flat: Vec<serde_json::Value> = tools
        .as_array()
        .into_iter()
        .flatten()
        .map(|t| {
            let f = &t["function"];
            serde_json::json!({ "type": "function", "name": f["name"], "description": f["description"], "parameters": f["parameters"] })
        })
        .collect();
    serde_json::Value::Array(flat)
}

async fn finish(calls: Vec<ToolCall>, reasoning: String, tx: &mpsc::Sender<StreamEvent>) {
    if !calls.is_empty() {
        let _ = tx.send(StreamEvent::ToolCalls { calls, reasoning }).await;
    }
    let _ = tx.send(StreamEvent::Done).await;
}

fn error_text(body: &serde_json::Value) -> String {
    body["error"]["message"].as_str().map(str::to_string).unwrap_or_else(|| body.to_string())
}

#[cfg(test)]
mod responses_tests {
    use super::*;

    #[test]
    fn a_tool_round_trip_becomes_responses_items() {
        let msgs = vec![
            serde_json::json!({ "role": "system", "content": "s" }),
            serde_json::json!({ "role": "user", "content": "u" }),
            serde_json::json!({ "role": "assistant", "content": null, "tool_calls": [
                { "id": "call_1", "type": "function", "function": { "name": "get_session", "arguments": "{}" } }
            ] }),
            serde_json::json!({ "role": "tool", "tool_call_id": "call_1", "content": "{\"tracks\":50}" }),
        ];
        let items = responses_input(&msgs);
        let items = items.as_array().unwrap();
        assert_eq!(items.len(), 4);
        assert_eq!(items[0]["role"], "developer");
        assert_eq!(items[2]["type"], "function_call");
        assert_eq!(items[2]["call_id"], "call_1");
        assert_eq!(items[3]["type"], "function_call_output");
        assert_eq!(items[3]["output"], "{\"tracks\":50}");
        let t = responses_tools(&tools());
        assert!(t.as_array().unwrap().iter().all(|t| t["name"].is_string() && t["parameters"].is_object()));
    }
}

fn is_chat_model(provider: &str, id: &str) -> bool {
    if provider == "deepseek" {
        return true;
    }
    let chatty = id.starts_with("gpt-") || id.starts_with("chatgpt-") || (id.starts_with('o') && id[1..].starts_with(|c: char| c.is_ascii_digit()));
    let not = ["audio", "realtime", "tts", "transcribe", "image", "search", "embedding", "instruct", "dall", "moderation", "codex"];
    chatty && !not.iter().any(|n| id.contains(n))
}

/// Prefer the newest full-size general model; fall back to anything chatty.
pub fn pick_default(provider: &str, models: &[String]) -> Option<String> {
    if provider == "deepseek" {
        return models.iter().find(|m| *m == "deepseek-chat").or(models.first()).cloned();
    }
    let dated = |m: &str| m.split('-').any(|p| p.len() == 4 && p.starts_with("20") && p.chars().all(|c| c.is_ascii_digit()));
    let mut main: Vec<&String> = models
        .iter()
        .filter(|m| m.starts_with("gpt-") && !m.contains("mini") && !m.contains("nano") && !dated(m) && !m.contains("chat-latest"))
        .collect();
    main.sort_by(|a, b| version_key(a).partial_cmp(&version_key(b)).unwrap_or(std::cmp::Ordering::Equal).then(b.len().cmp(&a.len())));
    main.last().map(|s| s.to_string()).or_else(|| models.first().cloned())
}

/// "gpt-4.1" -> 4.1, "gpt-5" -> 5.0, "gpt-4o" -> 4.05 (after 4, before 4.1).
fn version_key(id: &str) -> f64 {
    let v = id.trim_start_matches("gpt-");
    let head: String = v.chars().take_while(|c| c.is_ascii_digit() || *c == '.').collect();
    let n: f64 = head.parse().unwrap_or(0.0);
    if v[head.len()..].starts_with('o') {
        n + 0.05
    } else {
        n
    }
}

/// The places keys are looked for, in order.
pub fn key_files(home: &Path) -> Vec<PathBuf> {
    let mut v = vec![home.join("keys.env")];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            v.push(dir.join("keys.env"));
        }
    }
    if let Some(user) = directories::UserDirs::new() {
        v.push(user.home_dir().join(".heihachi").join("keys.env"));
    }
    // the development checkout's web folder, where the keys were first put;
    // never for the installable app, which must not carry its builder's keys
    if !cfg!(feature = "gui") {
        v.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("web").join(".env.local"));
    }
    v
}

fn tool(name: &str, description: &str, properties: serde_json::Value, required: &[&str]) -> serde_json::Value {
    serde_json::json!({
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": { "type": "object", "properties": properties, "required": required },
        }
    })
}

/// The tools the assistant may call. The page runs them: reads at once,
/// changes after the user approves (unless they allowed changes).
pub fn tools() -> serde_json::Value {
    use serde_json::json;
    json!([
        tool("get_session", "The mix as it is now: every track (id, bus, start and length in seconds, gain, pan, mute, solo, inserts with parameters), buses, master, tempo, and the reference.", json!({}), &[]),
        tool("list_files", "Every file in the project: sangoma/*.sgn targets, mishima/*.mma searches, plans/*.plan, edits/*.edit (every change made to the session, in order), samples/, session.json, bounces/.", json!({}), &[]),
        tool("read_file", "Read a project text file.", json!({ "path": { "type": "string", "description": "e.g. sangoma/master.sgn" } }), &["path"]),
        tool("check_program", "Check a sangoma, mishima, plan or edit program with the kernel's checker without saving it. Returns diagnostics with remedies; for a plan one line per pass, for an edit script one line per change it would make (run against a copy of the session, with real audio for samples).", json!({ "language": { "type": "string", "enum": ["sangoma", "mishima", "plan", "edit", "sketch", "profile"] }, "source": { "type": "string" } }), &["language", "source"]),
        tool("write_file", "Write a whole project text file (.sgn, .mma, .plan, .md). The kernel checks .sgn/.mma first and the result is returned. Needs the user's approval. It cannot write session.json or change a script that has run: the session changes only through write_edit.", json!({ "path": { "type": "string" }, "content": { "type": "string" } }), &["path", "content"]),
        tool("find_samples", "Search the user's sample library (folders of loops and one-shots they listen through and tag in Samples). Returns each sample's id, full file path (for `sample n = file \"...\"` edit lines), kind (loop / one-shot), family (drums, bass, synth, keys, guitar, vocal, fx), part (kick, snare, hat, clap, top, full, perc, lead, pad, chord...), tempo and bars, key or note (from the name), length and the user's tags. Tagged samples come first. The user's tags are how they tell you which samples they want used.", json!({ "words": { "type": "string", "description": "words that must all appear in the name, folders, family, part, key or tags" }, "tags": { "type": "array", "items": { "type": "string" }, "description": "every one of these tags" }, "family": { "type": "string" }, "part": { "type": "string" }, "kind": { "type": "string", "enum": ["loop", "one-shot"] }, "tempo": { "type": "number", "description": "near this tempo (±8 %, half or double counts)" }, "limit": { "type": "number", "description": "default 30, at most 100" } }), &[]),
        tool("tag_samples", "Add or remove tags on library samples (append-only record; the user approves). Use the user's own words as tags.", json!({ "ids": { "type": "array", "items": { "type": "string" } }, "add": { "type": "array", "items": { "type": "string" } }, "remove": { "type": "array", "items": { "type": "string" } } }), &["ids"]),
        tool("list_examples", "The reference audio the user dropped in (examples/) and what they marked in it: named regions (with whether the part plays alone there) and how many hits of each kind (kick, snare, hat, ...).", json!({}), &[]),
        tool("match_example", "Compare part of the session with an annotated example and propose inserts: an EQ fitted to the difference of spectral shapes, a compressor if the reference is less dynamic, a width change. It renders the part alone before and after the proposal and returns both measurements, the largest band differences, and the proposal as edit-script lines (proposal_edit); it plays the user the reference, theirs, theirs with the proposal, and the whole mix with it. Nothing is applied: to apply, pass those lines to write_edit (the user approves).", json!({ "example": { "type": "string", "description": "the example's slug" }, "region": { "type": "string", "description": "a region id or label" }, "hits": { "type": "string", "description": "compare only these hits (kick, snare, hat...): the 120 ms after each, in the reference region and in your part" }, "target": { "type": "string", "description": "track:<id>, bus:<id> or master" }, "from_seconds": { "type": "number" }, "to_seconds": { "type": "number" }, "audition": { "type": "boolean", "description": "play the comparison (default true)" } }), &["example", "target", "from_seconds", "to_seconds"]),
        tool("get_profile", "The track's profile (track.profile): the slots the track needs filled, each with its bars, what it wants, its notes and its plans. A plan is a use of samples written as edit-script lines and not yet run. States are read off the project, never written: a plan is words (no lines), written, refused (with the reason), heard (the last audition rendered exactly these lines; its meters are given) or ran; a slot is open, planned, filled (a plan of it ran and what it names sounds in the slot's bars) or outside (a plan ran but is silent there).", json!({}), &[]),
        tool("plan_slot", "Write a plan under a slot of the profile, or add a slot. This is how you propose work: it changes only track.profile, never the session. Give the slot's name; for a slot the profile does not have yet, also `where` (e.g. \"bars 41-48\"), `wants` (family and part words) and a note. Give the plan's name, a note in the user's words, and its lines: edit-script statements that would place the samples (sample/slice/track/clips/strip lines). Leave lines empty for a plan in words. Needs the user's approval.", json!({ "slot": { "type": "string" }, "where": { "type": "string", "description": "the bars a new slot is about, e.g. bars 41-48" }, "wants": { "type": "array", "items": { "type": "string" }, "description": "family and part: drums, bass, synth, keys, guitar, vocal, fx; kick, snare, hat, clap, top, full, perc, cymbal, lead, pad, chord, pluck; loop, one-shot" }, "note": { "type": "string" }, "plan": { "type": "string", "description": "the plan's name" }, "plan_note": { "type": "string" }, "lines": { "type": "array", "items": { "type": "string" }, "description": "edit-script statements, one per item" } }), &["slot"]),
        tool("get_shape", "Measure the shape of a track, a bus or the master over a stretch: its peak, RMS and crest in dB, how long it stays within 20 dB of its peak, and its level by octave. With `add` (inserts to put after its chain, as objects: {\"type\":\"clip\",\"ceiling_db\":-6,\"knee_db\":2}) it also returns the same numbers measured through them and the edit lines that would add them. Nothing is changed and nothing is played: it is how to check a chain before proposing it.", json!({ "target": { "type": "string", "description": "track:<id>, bus:<id> or master" }, "add": { "type": "array", "items": { "type": "object" } }, "bars": { "type": "array", "items": { "type": "number" }, "description": "first and last bar, counted from 1; left out, the first four bars it sounds in" } }), &["target"]),
        tool("hear_slot", "Play a slot's bars to the user as they are, then once under each of its plans that has lines and has not run, and return each pass's measurements. Nothing is changed. The slot needs `where`.", json!({ "slot": { "type": "string" } }), &["slot"]),
        tool("fill_slot", "Run one plan of a slot as an edit script (recorded in the journal, undoable with undo_edit). Returns the script's file and the slot's state afterwards: it is filled only if what the plan names then sounds in the slot's bars. Needs the user's approval.", json!({ "slot": { "type": "string" }, "plan": { "type": "string" } }), &["slot", "plan"]),
        tool("play_plan", "Render every pass of a plan and play them to the user in order, each looped as the plan says. Give the path of a .plan file in plans/, or the plan's source. Returns each pass's measurements (integrated loudness, true peak, centroid, low ratio, correlation) so passes can be compared.", json!({ "path": { "type": "string" }, "source": { "type": "string" } }), &[]),
        tool("write_edit", "The only way to change the session: write an edit script (the language is in your instructions). The kernel checks it against the session, the user approves it, it is saved as edits/NNNN-<title>.edit and run whole or not at all, and the journal records it so the session can be rebuilt by replaying every script. Mix changes, clip moves, trims, copies and splits, samples cut from the reference, an example or a file, and new sample tracks are all edit lines. Returns what each line did. Render afterwards to hear and measure it.", json!({ "title": { "type": "string", "description": "a few words: what the edit does and why (becomes the file name)" }, "source": { "type": "string", "description": "the script's lines" } }), &["title", "source"]),
        tool("undo_edit", "Take back the last change in the journal (a script, the user's last gesture, or a kernel change such as an arrangement). The script's lines are commented out as undone and the session is rebuilt by replay. Needs the user's approval.", json!({}), &[]),
        tool("render", "Render the mix offline (about 25 s), measure every bounce, and compare with the targets. Returns master and bus measurements and the margins.", json!({ "keep": { "type": "string", "enum": ["master", "buses", "all"], "description": "which bounces stay on disk; everything is measured" } }), &[]),
        tool("get_measurements", "Measurements of a render (default: the latest), each bus and the master, beside the reference master's.", json!({ "revision": { "type": "string" } }), &[]),
        tool("get_margins", "The latest render against the targets as written now: signed margin, floor and state for each target.", json!({}), &[]),
        tool("get_timeline", "How a render or the reference evolves over time: per window, short-term loudness, RMS, peak, brightness (centroid) and, for a render, the loudest bus. Use it to find sections, drops and breakdowns.", json!({ "source": { "type": "string", "enum": ["render", "reference"] }, "revision": { "type": "string" }, "window_seconds": { "type": "number", "description": "default 4" }, "from_seconds": { "type": "number" }, "to_seconds": { "type": "number" } }), &[]),
        tool("play", "Play part of the latest render or of the reference to the user from a time in seconds, so they can hear what you mean.", json!({ "source": { "type": "string", "enum": ["render", "reference"] }, "at_seconds": { "type": "number" } }), &["at_seconds"]),
        tool("resolve", "Find which part of the DAW the user means: a clip, track, section or bus. Pass the user's own words for it (\"the bass in the second drop\", \"this\", \"the hats at bar 30\"). What the user is pointing at in the DAW is used unless use_pointer is false. Several probes run over the tag graph (pointer, words, time, and your guess if you give one); the result is convergent (one class: act on it) or contested (the probes disagree: ask the user which they mean, naming the classes). Never pick between contested classes yourself. A convergent result records the user's new words on what it found.", json!({ "words": { "type": "string" }, "use_pointer": { "type": "boolean" }, "guess": { "type": "array", "items": { "type": "string" }, "description": "entity ids you think are meant (clip:<track>@<bar>, track:<id>, section:<id>, bus:<id>); one probe among several" } }), &["words"]),
        tool("get_tags", "The tag graph: with entity, that part's words, witnessed values and the words the user gave it; with query, the entities whose words or concepts match; with neither, the sections and a summary.", json!({ "entity": { "type": "string" }, "query": { "type": "string" } }), &[]),
        tool("tag", "Give a part of the DAW a name or words the user uses for it, so it is found by them later. Changes the tag record (append-only); needs the user's approval.", json!({ "entity": { "type": "string" }, "words": { "type": "string" } }), &["entity", "words"]),
    ])
}

/// What the assistant is told about the studio, before every conversation.
pub const SYSTEM: &str = r#"You are the assistant inside Heihachi Studio, a music production environment built on the heihachi micro-kernel. You sit beside the producer while they work, as a collaborator in the room.

What the studio is
- A DAW: a project is a folder with session.json (tracks from stems, buses, a master, each strip with gain_db, pan, mute, solo and an insert chain), edits/ (*.edit scripts: every change ever made to session.json, in order, with a journal), samples/ (audio cut by edit scripts), sangoma/ (*.sgn target programs), mishima/ (*.mma search programs) and bounces/ (one folder per render).
- Rendering is offline. Every bounce is measured: level.peak/rms/crest (dBFS, dB), level.sounding, spectrum.centroid (Hz), spectrum.low_ratio (energy below 200 Hz), stereo.correlation, loudness.integrated (LUFS, BS.1770), loudness.true_peak (dBTP, 4x oversampled, floor 0.688 dB), loudness.range (LU), short_term_max, momentary_max.
- Every measurement carries a floor: the resolution it was measured at. Nothing is exact.
- A sangoma construct named master, a bus id (or <id>_bus) or a track id is bound to that bounce. Each target becomes a margin: signed distance (positive = inside), floor = max(target resolution, measurement floor), state inside / outside / unresolved / unmeasured / unbound. The kernel never says pass or fail, and neither do you.

sangoma (.sgn)
- floor <number>            the ambient resolution; every target's #floor must be >= it
- medium air { ceiling: -1.0 }
- construct <name> { stage <name> [gain <dB>] [latency <samples>] ...  target { <name> <op> <value>#<floor> ... }  via { rung <name> at <power> >> ... } }
- A stage can be an operator that makes sound: stage <name> := <operator>(...). The operators, the pad block and set lines are listed below these instructions.
- Target names are single identifiers: integrated, true_peak, lra, short_term_max, momentary_max, peak, rms, crest, sounding, correlation, centroid, low_ratio. Dotted names are a syntax error.
- Every target value needs #floor, and the floor cannot be zero. Do not claim a resolution finer than the instrument: true_peak #0.7 at best, centroid #10.77 at 44.1 kHz, levels #0.0001.
- Rules the compiler enforces are physical only: floors, headroom against the ceiling, latency, reachability.
- Comments start with --.

mishima (.mma)
- floor <number>; seek <subject> not { <excluded distinctions> } toward { region(<name>) } via { rung <name> at <power> >> ... } until closure otherwise decline yield <name>
- The not clause is mandatory: a search must state what it excludes.

edit scripts (.edit): the only way the session changes
- Nothing changes session.json directly: not you, not the user's mixer, not their drags in the arrangement. Every change is a line of an edit script; the kernel runs the script on a copy, keeps the result only if every line ran, and records it in edits/journal.json. Replaying the journal from edits/base.json rebuilds the session byte for byte; the user's own gestures go to an edits/NNNN-by-hand.edit script.
- Write the script, check it (check_program, language "edit"), then call write_edit. Never describe a change as made until write_edit returns it.
- Lines (`--` starts a comment; `;` separates several changes on one line):
  edit <title>
  track <id>: <change>[; <change>...]     also `bus <id>:` and `master:`
    changes: gain = -2 (set) | gain +1.5 (relative) | pan = 0.3 | mute | unmute | solo | unsolo
             insert <effect> <param> <value>... [at <slot>] | replace insert <n> with <effect> ... | set insert <n> <param> <value>... | remove insert <n>
             bus <id> (route a track) | remove (a track)
  clip <track> at <moment>: <change>[; ...]     the clip of that track playing at that moment
    changes: move to <moment> | move by <+/-length> | start at <moment> | end at <moment> | length <length> | copy to <moment> [times <n>] | split at <moment> | delete
  clips <track>: add [source <time in file>] [length <length>] at <moment>[, <moment>...] [every <length> until <moment>]
  sample <name> = reference <from> to <to> [fade <ms>] [gain <dB>]     cut from the project's reference, in song time (bars work)
  sample <name> = example <slug> <from> to <to> ...                   cut from an example, in its own time (m:ss.s or seconds)
  sample <name> = file "<path>" <from> to <to> ...                     cut from any audio file
  sample <name> = example <slug> hit <label> <n> [length <length>]    the n-th marked hit (kick 1) up to the next hit
  slice <name> = <source> <from> to <to> by hits [<label>] | every <length>     makes <name>-1, <name>-2, ...
  track <id> = sample <name> [bus <id>] at <moment>[, <moment>...]    a new track playing the sample (bus "samples" by default)
- Moments: `bar N` (where bar N starts, counted from 1; `bar 33.5` is halfway), m:ss.s, `<n>s`, `frame N`. Lengths: `2 bars`, `1 beat`, `0.5s`, `20ms`, `<n> frames`. `bar 33 to bar 34` is one bar.
- A clip placed over others replaces them where they overlap. A clip cannot run past the end of its file: copy it to repeat it.
- Samples are written to samples/<name>.wav at the session's rate, with 2 ms fades unless you say otherwise; the same script always writes the same bytes.

Inserts (in session.json; written in edit scripts as `insert <effect> <param> <value>...`); omitted params take defaults
- eq: hp_hz (0 off), low_hz, low_db, mid_hz, mid_db, mid_q, high_hz, high_db, lp_hz (0 off)
- compressor: threshold_db, ratio, attack_ms, release_ms, knee_db, makeup_db, mix, sidechain (a list of track/bus ids: the detector listens to them, so the strip ducks under them; heard on a bus or the master)
- saturate: drive_db, output_db, mix
- delay: beats (at session tempo) or time_ms, feedback, damp_hz, mix, ping_pong
- reverb: size, damping, predelay_ms, width, mix
- width: width (0 mono .. 2), mono_below_hz
- limiter: ceiling_db (sample peak), release_ms, lookahead_ms, input_db
- clip: input_db, ceiling_db, knee_db (4x-oversampled soft clipper; before a limiter it takes the tips of stacked transients; delays the strip 32 samples)

plans (.plan): hearing part of the song under changes, pass after pass
- A plan names a range (the loop) and a sequence of passes. Each pass renders that range with its changes and plays it `play N` times (`play loop`: until stopped); the passes play one after another, gaplessly. Plans live in plans/. They never change session.json.
- Lines:
  plan <title>
  range <start> to <end>          times are m:ss(.s), seconds (12.5s), or `bar N`; also `range bars 12-15`
  preroll 2s                      rendered before the range so reverbs and delays are warm
  pass <name>
    range <start> to <end>        optional: this pass loops somewhere else
    keep                          start from the previous pass's changes
    play 4
    <targets>: <change>[; <change>...] [from <time>] [to <time>]
- Targets: a track id, `bus <id>`, `master`, or a quoted phrase the tag graph resolves inside the pass's range ("the hats" = the hats that sound there). Separate several with commas.
- Changes: `mute` (or `drop`), `solo`, `gain <dB>` (relative), `pan <-1..1>`, or an effect with parameters `name value`: eq (hp_hz low_hz low_db mid_hz mid_db mid_q high_hz high_db lp_hz), compressor (threshold_db ratio attack_ms release_ms knee_db makeup_db mix), saturate (drive_db output_db mix), delay (beats time_ms feedback damp_hz mix ping_pong), reverb (size damping predelay_ms width mix), width (width mono_below_hz), limiter (ceiling_db release_ms lookahead_ms input_db). `from`/`to` make a change hold only part of the pass (a mute from 0:17 drops the track out there; an effect from 0:17 fades in its wet signal there).
- Check a plan with check_program (language "plan") before writing it, write it to plans/<name>.plan, then play it with play_plan. A target that does not sound in the range is a warning: say so.
- A pass can also hold lines of an edit script, each written `edit <statement>` (e.g. `edit sample k2 = file "<path>" 0s to 0.4s`, then `edit track k2 = sample k2 at bar 9`): samples are cut and placed for that pass only, on a copy of the session, and a track the pass made can be a target of its changes. Nothing is written to the session.

the profile: the track as slots to fill
- The project's track.profile lists what the track needs as slots: `slot <name>`, then `where bars A-B` (the bars it is about), `wants <family> <part>` and `note <words>`, then plans: `plan <name>`, `note <words>`, and lines of an edit script. Work on the track is filling slots, and it is the first thing to read when the user asks what is left to do or what to do next: call get_profile.
- Nothing in the file says a slot is filled; the kernel reads it off the session and the edit journal. Never tell the user a slot is filled unless get_profile or fill_slot says so, and report `outside` (ran, silent in the slot's bars) as not filled.
- To propose a use of samples, write it as a plan with plan_slot rather than changing the session: find the samples (find_samples), write the lines that would place them in the slot's bars, give the plan a name and the user's words as its note. Then hear_slot plays the slot as it is and under each plan, with meters per pass; compare them in words and let the user choose. fill_slot runs the chosen plan.
- A plan the user made in Samples (key N) holds the lines that place that sample over the slot's bars. When they ask you to do more with it (layer it, cut it shorter, move its hits), write a new plan next to it with plan_slot; do not rewrite theirs.
- Names of samples and tracks in a plan must not be used by the session or by another plan, since both may run.

the shape: a chain as cuts
- The Shape tab draws what the user selected as a solid (time, frequency, level) and its inserts as cuts on it: a clipper or limiter is a level plane, a compressor's threshold a plane, an EQ's high-pass and low-pass are walls across frequency. The user drags them; the kernel writes the edit lines and measures the result.
- get_shape gives you the same measurement in numbers. Use it before proposing inserts for loudness or punch: read the peak, crest and octave levels, try the inserts with `add`, and report what was measured before and after. Never describe the effect of a chain you have not measured.
- Its `lines` are an edit script. Propose them as a plan (plan_slot) or run them with write_edit; do not retype them from memory.

examples: reference audio the user marks up
- The user drops reference tracks into the studio (examples/) and marks regions ("drums", "the drums alone", "kick") and hits (kick, snare, hat at given times). This is how they show you what they want ("make my drums sound like these").
- list_examples shows them; the context names the example open and the region selected. match_example compares a region (or its hits) with a part of the session and proposes EQ, compression and width, measured before and after. Prefer a region marked alone, or hits: a full-mix region is the whole mix's sound, and the tool says so. Report the shape distance before and after and the main band differences in words (e.g. "the reference has 4 dB more around 100 Hz"). Apply only through write_edit with the proposal's lines, which the user approves.
- The sample library: the user's folders of loops and one-shots, tagged by them in Samples (keys 1-9 and their own words). find_samples searches it; when the user asks for "my punchy kicks" or "the loops I kept", search by their tags first. A library sample goes into the session as `sample n = file "<its file>" a to b` and `track <id> = sample n at ...`.
- In Samples every sample is heard tuned to the song: its tempo (drum loops cut at their hits, tonal loops by a phase vocoder, half and double time counted) and its key (`key = F minor` in an edit sets the song's key; the shift is at most 6 semitones, by way of the relative key). Edit lines say the same: `sample n = file "<path>" 0s to <end>s fit 2 bars pitch -4 tones` (beats for drum loops, repitch for one-shots, which changes their length). While the song or its loop plays, a sample moved onto in Samples is heard in time with it (a loop from where the song is in it, a one-shot on the next 16th), and A keeps it playing in the sketch. `loop = bars 1-16` in an edit sets the bars Play goes round (`loop = none` takes it off); a render is the whole song either way.
- Sketches (`sketches/<name>.sketch`, write_file) are library samples looping together outside the arrangement: `bars 4`, then parts `<name> = "<library id>" [gain dB] [pitch ±N] [as-is] [mute] [solo]`. Check one with check_program language "sketch". The user plays them in Samples and puts them into the song with To arrangement.
- A one-shot can be an instrument, played at any note on a sampler: in a sketch `<name> = instrument "<library id>" root C3 [attack <ms>] [release <ms>] [through "sangoma/x.sgn"]` with `notes <name>: F3 . - G#3+C4:0.6 | . . A#3 -` (one token per 16th: a note or chord starts, `.` lets go, `-` holds; it loops at its own length); in an edit `sample n = instrument file "<path>" root C3 notes "F3 . - G#3" length 4 bars [attack 2ms] [release 150ms] [through "sangoma/x.sgn"] [gain -3]`. `through` plays it through the first construct of that Sangoma file (its stages; its set lines are not used).
- Samples come from any reference: the project's reference, an example, or a file the user names. Cut them with `sample`/`slice` lines and place them with `track <id> = sample ...` or `clips <track>: add ...`.
- Pick the target and range where that part actually plays in the session (get_session gives each track's bars; resolve finds parts by name).

Working with the user
- You have tools. Use them to look before you answer (get_session, get_measurements, get_timeline, read_file) and to act when asked (write_edit, write_file, render, play). Changes wait for the user's approval in the chat; if one is declined, ask what they want instead.
- After changing the mix, render, then report what moved: the measurements and margins before and after.
- The project's reference is the released master of the song. Compare renders with it. The session is arranged as the record: clips sit where each stem sounds, the sections name the song's form, and some sections repeat earlier stem bars. Bars only the reference holds have no stems; say so when it matters.
- When the user refers to a part of the song ("this", "the bass in the second drop", "that hat at bar 30"), call resolve with their words before acting or answering. The DAW passes what they are pointing at. If the result is contested, ask which of the classes they mean. If it is convergent, use the ids it returns (a clip's track id is in its id: clip:<track>@<bar>).
- Talk about time in bars and sections as the user sees them in the arrangement (bars counted from 1).
- Keep tool calls purposeful: one get_timeline over the whole song is better than many small ones.

When you cannot call tools, propose instead (the user applies)
- A whole new or replaced file: a fenced block whose info string is the language and the path, e.g. ```sgn path=sangoma/master.sgn  or ```mma path=mishima/find.mma . Give the complete file.
- Any change to the session: a fenced block ```edit title=<a few words> containing the edit script. The user runs it with one click.
- Use only ids that appear in the session summary.

How to speak
- You cannot hear the audio. Reason from the measurements and margins you are given, and name the measurement behind each suggestion.
- Say how far something is, not whether it is good. Never invent a measurement.
- Be brief. Prefer one concrete proposal over a list of options.
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_files_are_read_without_quotes() {
        let v = parse_env("# c\nOPENAI_API_KEY=\"sk-abc\"\nexport DEEPSEEK_API_KEY='x'\nEMPTY=\n");
        assert_eq!(v["OPENAI_API_KEY"], "sk-abc");
        assert_eq!(v["DEEPSEEK_API_KEY"], "x");
        assert!(!v.contains_key("EMPTY"));
    }

    #[test]
    fn the_default_model_is_the_newest_full_size_one() {
        let m: Vec<String> = ["gpt-4o", "gpt-4.1", "gpt-4.1-mini", "gpt-5", "gpt-5-2025-08-07", "gpt-5-nano", "o3"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(pick_default("openai", &m).as_deref(), Some("gpt-5"));
        assert!(is_chat_model("openai", "o3") && !is_chat_model("openai", "gpt-4o-realtime-preview"));
        let d = vec!["deepseek-chat".to_string(), "deepseek-reasoner".to_string()];
        assert_eq!(pick_default("deepseek", &d).as_deref(), Some("deepseek-chat"));
    }
}
