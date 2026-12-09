//! Studios reach each other over the internet without accounts or open
//! ports: an iroh endpoint per studio (QUIC, end-to-end encrypted, keyed by
//! the studio's own key). Studios connect directly when their routers let
//! them (hole punching), and through n0's public relays otherwise; a relay
//! carries the encrypted stream and cannot read it.
//!
//! The live set's peer protocol is unchanged: HTTP/1.1, one request per
//! QUIC stream. An invite names the master by its endpoint id
//! (`machtig://<endpoint id>/<set>/<code>`); an address such as
//! `100.x.y.z:7790` (a tailnet) or `127.0.0.1:7791` (two studios on one
//! machine) still goes over TCP.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{Method, Request, StatusCode};
use axum::body::Bytes;
use http_body_util::BodyExt;
use hyper_util::rt::TokioIo;
use iroh::endpoint::{presets, Connection};
use iroh::{Endpoint, EndpointId, SecretKey};
use tower::ServiceExt;

use super::App;

/// The peer protocol's name in the QUIC handshake.
pub const ALPN: &[u8] = b"heihachi/machtig/1";

/// Where a master is reached.
#[derive(Debug, Clone, PartialEq)]
pub enum Master {
    /// Over TCP: a tailnet or loopback address.
    Tcp(std::net::SocketAddr),
    /// Over iroh: the master studio's endpoint id.
    P2p(EndpointId),
}

impl Master {
    pub fn parse(addr: &str) -> Result<Master, String> {
        let a = addr.trim();
        if let Ok(s) = a.parse::<std::net::SocketAddr>() {
            return if crate::machtig::live::peer_address_allowed(s.ip()) {
                Ok(Master::Tcp(s))
            } else {
                Err(format!("{s} is not a tailnet or loopback address; an internet invite names the studio, not an IP"))
            };
        }
        a.parse::<EndpointId>().map(Master::P2p).map_err(|_| format!("{a:?} is neither a studio id nor an address"))
    }
}

#[derive(Default)]
pub struct P2p {
    endpoint: tokio::sync::OnceCell<Endpoint>,
    conns: tokio::sync::Mutex<HashMap<EndpointId, Connection>>,
}

/// The studio's key: kept, so its id (and so its invites) survive restarts.
fn secret_key(app: &App) -> SecretKey {
    let file = app.home.join(".heihachi").join("p2p.key");
    if let Some(k) = std::fs::read_to_string(&file).ok().and_then(|s| s.trim().parse::<SecretKey>().ok()) {
        return k;
    }
    let k = SecretKey::generate();
    if let Some(d) = file.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    let hex: String = k.to_bytes().iter().map(|b| format!("{b:02x}")).collect();
    let _ = std::fs::write(&file, hex);
    k
}

/// The studio's endpoint, bound on first use; it serves the peer protocol
/// while this studio hosts a live set.
pub async fn endpoint(app: &Arc<App>) -> Result<Endpoint, String> {
    let ep = app
        .p2p
        .endpoint
        .get_or_try_init(|| async {
            let mut b = Endpoint::builder(presets::N0).secret_key(secret_key(app)).alpns(vec![ALPN.to_vec()]);
            // for tests: every byte through the relays, as between two homes
            // whose routers refuse each other
            if std::env::var("HEIHACHI_P2P_RELAY_ONLY").is_ok_and(|v| v == "1") {
                b = b.clear_ip_transports();
            }
            let ep = b.bind().await.map_err(|e| format!("cannot start the studio's network endpoint: {e}"))?;
            tokio::spawn(accept_loop(Arc::clone(app), ep.clone()));
            Ok::<_, String>(ep)
        })
        .await?;
    Ok(ep.clone())
}

/// This studio's id, once its endpoint can be reached (it has a home relay),
/// or an error after `wait`.
pub async fn online_id(app: &Arc<App>, wait: Duration) -> Result<EndpointId, String> {
    let ep = endpoint(app).await?;
    tokio::time::timeout(wait, ep.online()).await.map_err(|_| "this studio cannot reach the internet (no relay answered): check the connection".to_string())?;
    Ok(ep.id())
}

async fn hosting(app: &App) -> bool {
    matches!(app.live.read().await.as_ref().map(|s| &s.role), Some(super::live::Role::Host))
}

async fn accept_loop(app: Arc<App>, ep: Endpoint) {
    while let Some(incoming) = ep.accept().await {
        let app = Arc::clone(&app);
        tokio::spawn(async move {
            let Ok(conn) = incoming.await else { return };
            if !hosting(&app).await {
                conn.close(1u32.into(), b"no live set here");
                return;
            }
            let router = super::live::peer_router(Arc::clone(&app));
            while let Ok((send, recv)) = conn.accept_bi().await {
                let router = router.clone();
                tokio::spawn(async move {
                    let io = TokioIo::new(tokio::io::join(recv, send));
                    let svc = hyper::service::service_fn(move |req: Request<hyper::body::Incoming>| router.clone().oneshot(req.map(Body::new)));
                    let _ = hyper::server::conn::http1::Builder::new().serve_connection(io, svc).await;
                });
            }
        });
    }
}

async fn connection(app: &Arc<App>, id: EndpointId, wait: Duration) -> Result<Connection, String> {
    let mut conns = app.p2p.conns.lock().await;
    if let Some(c) = conns.get(&id) {
        if c.close_reason().is_none() {
            return Ok(c.clone());
        }
    }
    let ep = endpoint(app).await?;
    let c = tokio::time::timeout(wait, ep.connect(id, ALPN))
        .await
        .map_err(|_| "the master's studio did not answer (is it running and hosting?)".to_string())?
        .map_err(|e| format!("cannot reach the master's studio: {e}"))?;
    conns.insert(id, c.clone());
    Ok(c)
}

/// One request to the master's peer endpoint: (status, body).
pub async fn request(
    app: &Arc<App>,
    master: &str,
    method: Method,
    path: &str,
    token: Option<&str>,
    json: Option<&serde_json::Value>,
    timeout: Duration,
) -> Result<(StatusCode, Bytes), String> {
    match Master::parse(master)? {
        Master::Tcp(addr) => {
            let client = reqwest::Client::new();
            let m = reqwest::Method::from_bytes(method.as_str().as_bytes()).map_err(|e| e.to_string())?;
            let mut rq = client.request(m, format!("http://{addr}{path}")).timeout(timeout);
            if let Some(t) = token {
                rq = rq.bearer_auth(t);
            }
            if let Some(j) = json {
                rq = rq.json(j);
            }
            let r = rq.send().await.map_err(|e| format!("cannot reach the master at {addr}: {e}"))?;
            let status = StatusCode::from_u16(r.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
            let body = r.bytes().await.map_err(|e| e.to_string())?;
            Ok((status, body))
        }
        Master::P2p(id) => {
            let fut = async {
                let conn = connection(app, id, Duration::from_secs(20).min(timeout)).await?;
                let (send, recv) = match conn.open_bi().await {
                    Ok(s) => s,
                    Err(_) => {
                        // the connection went stale: once more on a fresh one
                        app.p2p.conns.lock().await.remove(&id);
                        connection(app, id, Duration::from_secs(20)).await?.open_bi().await.map_err(|e| format!("lost the master's studio: {e}"))?
                    }
                };
                let io = TokioIo::new(tokio::io::join(recv, send));
                let (mut sender, driver) = hyper::client::conn::http1::handshake(io).await.map_err(|e| e.to_string())?;
                tokio::spawn(driver);
                let mut rq = Request::builder().method(method).uri(path).header("host", "master");
                if let Some(t) = token {
                    rq = rq.header("authorization", format!("Bearer {t}"));
                }
                let body = match json {
                    Some(j) => {
                        rq = rq.header("content-type", "application/json");
                        http_body_util::Full::new(Bytes::from(serde_json::to_vec(j).map_err(|e| e.to_string())?))
                    }
                    None => http_body_util::Full::new(Bytes::new()),
                };
                let r = sender.send_request(rq.body(body).map_err(|e| e.to_string())?).await.map_err(|e| format!("the master's studio did not answer: {e}"))?;
                let status = r.status();
                let body = r.into_body().collect().await.map_err(|e| format!("the answer broke off: {e}"))?.to_bytes();
                Ok::<_, String>((status, body))
            };
            tokio::time::timeout(timeout, fut).await.map_err(|_| "the master's studio took too long to answer".to_string())?
        }
    }
}

/// Fetch a file from the master into `dest`, streaming: `progress` hears the
/// bytes so far; no data for `idle` ends it. Returns the SHA-256 of what came.
pub async fn download(
    app: &Arc<App>,
    master: &str,
    path: &str,
    token: &str,
    dest: &std::path::Path,
    idle: Duration,
    mut progress: impl FnMut(u64),
) -> Result<String, String> {
    use sha2::Digest;
    use tokio::io::AsyncWriteExt;
    let mut file = tokio::fs::File::create(dest).await.map_err(|e| e.to_string())?;
    let mut hash = sha2::Sha256::new();
    let mut got = 0u64;
    let mut take = |chunk: &[u8], hash: &mut sha2::Sha256| {
        hash.update(chunk);
        got += chunk.len() as u64;
        got
    };
    match Master::parse(master)? {
        Master::Tcp(addr) => {
            use futures_util::StreamExt;
            let r = reqwest::Client::new()
                .get(format!("http://{addr}{path}"))
                .bearer_auth(token)
                .send()
                .await
                .map_err(|e| format!("cannot reach the master at {addr}: {e}"))?;
            if !r.status().is_success() {
                return Err(format!("the master answered {}", r.status()));
            }
            let mut body = r.bytes_stream();
            loop {
                match tokio::time::timeout(idle, body.next()).await {
                    Err(_) => return Err("the transfer stalled".into()),
                    Ok(None) => break,
                    Ok(Some(Err(e))) => return Err(e.to_string()),
                    Ok(Some(Ok(c))) => {
                        file.write_all(&c).await.map_err(|e| e.to_string())?;
                        progress(take(&c, &mut hash));
                    }
                }
            }
        }
        Master::P2p(id) => {
            let conn = connection(app, id, Duration::from_secs(20)).await?;
            let (send, recv) = tokio::time::timeout(Duration::from_secs(20), conn.open_bi())
                .await
                .map_err(|_| "the master's studio did not answer".to_string())?
                .map_err(|e| format!("lost the master's studio: {e}"))?;
            let io = TokioIo::new(tokio::io::join(recv, send));
            let (mut sender, driver) = hyper::client::conn::http1::handshake(io).await.map_err(|e| e.to_string())?;
            tokio::spawn(driver);
            let rq = Request::builder()
                .method(Method::GET)
                .uri(path)
                .header("host", "master")
                .header("authorization", format!("Bearer {token}"))
                .body(http_body_util::Empty::<Bytes>::new())
                .map_err(|e| e.to_string())?;
            let r = tokio::time::timeout(idle, sender.send_request(rq))
                .await
                .map_err(|_| "the master's studio did not answer".to_string())?
                .map_err(|e| format!("the master's studio did not answer: {e}"))?;
            if !r.status().is_success() {
                return Err(format!("the master answered {}", r.status()));
            }
            let mut body = r.into_body();
            loop {
                match tokio::time::timeout(idle, body.frame()).await {
                    Err(_) => return Err("the transfer stalled".into()),
                    Ok(None) => break,
                    Ok(Some(Err(e))) => return Err(format!("the transfer broke off: {e}")),
                    Ok(Some(Ok(f))) => {
                        if let Ok(c) = f.into_data() {
                            file.write_all(&c).await.map_err(|e| e.to_string())?;
                            progress(take(&c, &mut hash));
                        }
                    }
                }
            }
        }
    }
    file.flush().await.map_err(|e| e.to_string())?;
    Ok(format!("{:x}", hash.finalize()))
}

/// `request` for a JSON answer.
pub async fn request_json(
    app: &Arc<App>,
    master: &str,
    method: Method,
    path: &str,
    token: Option<&str>,
    json: Option<&serde_json::Value>,
    timeout: Duration,
) -> Result<(StatusCode, serde_json::Value), String> {
    let (s, b) = request(app, master, method, path, token, json, timeout).await?;
    Ok((s, serde_json::from_slice(&b).unwrap_or_default()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masters_are_addresses_or_studio_ids() {
        assert_eq!(Master::parse("127.0.0.1:7791"), Ok(Master::Tcp("127.0.0.1:7791".parse().unwrap())));
        assert!(matches!(Master::parse("100.101.102.103:7790"), Ok(Master::Tcp(_))));
        assert!(Master::parse("192.168.1.5:7790").is_err(), "a LAN or public IP is never a peer address");
        let id = SecretKey::generate().public();
        assert_eq!(Master::parse(&id.to_string()), Ok(Master::P2p(id)));
        assert!(Master::parse("kundai").is_err());
    }
}
