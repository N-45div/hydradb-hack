//! pagefault HTTP server: compaction API + benchmark dashboard.
use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Json, Response};
use axum::routing::{get, post};
use axum::Router;
use clap::Parser;
use pagefault::adapter::ToolEvent;
use pagefault::experiment::{prepare, RepoSplit};
use pagefault::graph::{GraphStore, MemStore};
use pagefault::hydra::HydraStore;
use pagefault::model::{load_sessions, Step};
use pagefault::service::{Demo, Service};
use pagefault::sim::{compaction_points, SimCfg};
use pagefault::sqlite::SqliteStore;
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use tower_http::cors::CorsLayer;
use tower_http::services::ServeDir;

#[derive(Parser, Clone)]
#[command(version)]
struct Args {
    #[arg(long, env = "PORT", default_value_t = 8080)]
    port: u16,
    /// Address to bind. A loopback address (127.0.0.1, ::1, localhost) turns on
    /// local mode: bearer token required, SQLite by default, no dashboard, no
    /// outbound network.
    #[arg(long, env = "PAGEFAULT_HOST", default_value = "0.0.0.0")]
    host: String,
    /// hydra | sqlite | memory. Default: sqlite in local mode, hydra otherwise.
    #[arg(long, env = "PAGEFAULT_STORE")]
    store: Option<String>,
    /// SQLite file for `--store sqlite`. Default: pagefault/pagefault.db under the
    /// platform's local data folder.
    #[arg(long, env = "PAGEFAULT_DB")]
    db: Option<String>,
    #[arg(long, env = "HYDRADB_URL", default_value = "http://127.0.0.1:8443")]
    hydra_url: String,
    #[arg(long, env = "HYDRADB_TOKEN", default_value = "local-development-token-32-bytes")]
    hydra_token: String,
    #[arg(long, env = "PAGEFAULT_WEB", default_value = "web")]
    web: String,
    #[arg(long, env = "PAGEFAULT_RESULTS", default_value = "results")]
    results: String,
    #[arg(long, env = "PAGEFAULT_DEMO", default_value = "data/demo/pydantic__pydantic")]
    demo: String,
    /// Serve the dashboard, benchmark results and live demo (and load the demo
    /// graph). Default: on, except in local mode. `PAGEFAULT_DASHBOARD=0` or
    /// `--no-dashboard` turns it off.
    #[arg(long, env = "PAGEFAULT_DASHBOARD", num_args = 0..=1, default_missing_value = "true", value_parser = clap::builder::BoolishValueParser::new())]
    dashboard: Option<bool>,
    #[arg(long)]
    no_dashboard: bool,
    /// Bearer token required on /v1/sessions endpoints (on every /v1 route in
    /// local mode, where it is mandatory).
    #[arg(long, env = "PAGEFAULT_API_KEY")]
    api_key: Option<String>,
    /// Shut down gracefully when stdin reaches EOF. For an app that starts the
    /// server as a child process and keeps a pipe to its stdin open: when the
    /// app exits, the pipe closes and the server stops. Off by default.
    #[arg(long, env = "PAGEFAULT_EXIT_ON_STDIN_EOF", value_parser = clap::builder::BoolishValueParser::new())]
    exit_on_stdin_eof: bool,
    /// Shut down gracefully once the process with this PID no longer exists
    /// (checked every 2 seconds).
    #[arg(long, env = "PAGEFAULT_PARENT_PID")]
    parent_pid: Option<u32>,
}

impl Args {
    /// Local mode: bound to loopback only, for a desktop app on the same machine.
    fn local(&self) -> bool {
        is_loopback(&self.host)
    }
    fn store_kind(&self) -> String {
        self.store.clone().unwrap_or_else(|| if self.local() { "sqlite" } else { "hydra" }.to_string())
    }
    fn dashboard(&self) -> bool {
        !self.no_dashboard && self.dashboard.unwrap_or(!self.local())
    }
    fn db_path(&self) -> std::path::PathBuf {
        match &self.db {
            Some(p) => p.into(),
            None => default_db_path(),
        }
    }
}

fn is_loopback(host: &str) -> bool {
    let h = host.trim_start_matches('[').trim_end_matches(']');
    h.eq_ignore_ascii_case("localhost") || h.parse::<std::net::IpAddr>().map(|ip| ip.is_loopback()).unwrap_or(false)
}

/// `<local data folder>/pagefault/pagefault.db`: %LOCALAPPDATA% on Windows,
/// ~/Library/Application Support on macOS, $XDG_DATA_HOME or ~/.local/share elsewhere.
fn default_db_path() -> std::path::PathBuf {
    let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(std::path::PathBuf::from);
    let base = if cfg!(windows) {
        var("LOCALAPPDATA").or_else(|| var("APPDATA"))
    } else if cfg!(target_os = "macos") {
        var("HOME").map(|h| h.join("Library/Application Support"))
    } else {
        var("XDG_DATA_HOME").or_else(|| var("HOME").map(|h| h.join(".local/share")))
    };
    base.unwrap_or_else(|| ".".into()).join("pagefault").join("pagefault.db")
}

type Shared = Arc<(Mutex<Service>, Args)>;

/// Set when the background demo load gives up, so the dashboard can say so.
static DEMO_FAILED: Mutex<Option<String>> = Mutex::new(None);

struct ApiError(anyhow::Error, StatusCode);
impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.1, Json(json!({"error": self.0.to_string()}))).into_response()
    }
}
impl<E: Into<anyhow::Error>> From<E> for ApiError {
    fn from(e: E) -> Self {
        ApiError(e.into(), StatusCode::BAD_REQUEST)
    }
}
type R = Result<Json<Value>, ApiError>;

fn store(a: &Args) -> anyhow::Result<Box<dyn GraphStore>> {
    Ok(match a.store_kind().as_str() {
        "memory" => Box::new(MemStore::default()),
        "sqlite" => Box::new(SqliteStore::open(a.db_path())?),
        "hydra" => {
            if a.local() && !hydra_url_is_loopback(&a.hydra_url) {
                anyhow::bail!("local mode makes no outbound connections: HYDRADB_URL must be a loopback address, or use PAGEFAULT_STORE=sqlite");
            }
            Box::new(HydraStore::new(&a.hydra_url, &a.hydra_token)?)
        }
        s => anyhow::bail!("unknown store {s} (expected hydra, sqlite or memory)"),
    })
}

fn hydra_url_is_loopback(url: &str) -> bool {
    reqwest::Url::parse(url).ok().and_then(|u| u.host_str().map(is_loopback)).unwrap_or(false)
}

async fn blocking<T: Send + 'static>(s: Shared, f: impl FnOnce(&mut Service) -> anyhow::Result<T> + Send + 'static) -> Result<T, ApiError> {
    tokio::task::spawn_blocking(move || {
        let mut svc = s.0.lock().map_err(|_| anyhow::anyhow!("lock poisoned"))?;
        f(&mut svc)
    })
    .await
    .map_err(ApiError::from)?
    .map_err(ApiError::from)
}

/// Constant-time comparison, so response timing does not leak the token.
fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

fn authorize(s: &Shared, headers: &axum::http::HeaderMap) -> Result<(), ApiError> {
    if let Some(k) = &s.1.api_key {
        let given = headers.get("authorization").and_then(|v| v.to_str().ok()).and_then(|v| v.strip_prefix("Bearer ")).unwrap_or("");
        if !same(given.as_bytes(), k.as_bytes()) {
            return Err(ApiError(anyhow::anyhow!("missing or wrong bearer token"), StatusCode::UNAUTHORIZED));
        }
    }
    Ok(())
}

#[derive(Deserialize)]
struct NewSession {
    repo: String,
    #[serde(default)]
    harness: String,
    #[serde(default)]
    model: String,
    #[serde(default)]
    root: String,
}

async fn create_session(State(s): State<Shared>, h: axum::http::HeaderMap, Json(b): Json<NewSession>) -> R {
    authorize(&s, &h)?;
    let id = blocking(s, move |svc| Ok(svc.create_session(&b.repo, &b.harness, &b.model, &b.root))).await?;
    Ok(Json(json!({"session_id": id})))
}

/// Standard base64 (RFC 4648) decoder; avoids a new dependency.
fn b64_decode(s: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let (mut acc, mut bits) = (0u32, 0u32);
    for c in s.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b'\n' | b'\r' | b' ' => continue,
            _ => return None,
        } as u32;
        acc = (acc << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    Some(out)
}

#[derive(Deserialize)]
struct Events {
    #[serde(default)]
    events: Vec<ToolEvent>,
    /// Base64 of a JSON array of events. Tool output is source code and shell
    /// text, which edge firewalls (Render's included) can flag as injection.
    #[serde(default)]
    events_b64: Option<String>,
    #[serde(default)]
    steps: Vec<Step>,
}

async fn add_events(State(s): State<Shared>, h: axum::http::HeaderMap, Path(id): Path<String>, Json(b): Json<Events>) -> R {
    authorize(&s, &h)?;
    let mut events = b.events;
    if let Some(enc) = &b.events_b64 {
        let raw = b64_decode(enc).ok_or_else(|| ApiError::from(anyhow::anyhow!("events_b64 is not valid base64")))?;
        let more: Vec<ToolEvent> = serde_json::from_slice(&raw)?;
        events.extend(more);
    }
    let n = blocking(s, move |svc| {
        if !b.steps.is_empty() {
            svc.add_steps(&id, b.steps)?;
        }
        svc.add_events(&id, events)
    })
    .await?;
    Ok(Json(json!({"steps": n})))
}

#[derive(Deserialize)]
struct CompactReq {
    keep_recent_tokens: Option<usize>,
    budget_tokens: Option<usize>,
}

async fn compact(State(s): State<Shared>, h: axum::http::HeaderMap, Path(id): Path<String>, Json(b): Json<CompactReq>) -> R {
    authorize(&s, &h)?;
    let r = blocking(s, move |svc| svc.compact(&id, b.keep_recent_tokens, b.budget_tokens)).await?;
    Ok(Json(serde_json::to_value(r)?))
}

#[derive(Deserialize)]
struct RecallQ {
    q: String,
    k: Option<usize>,
}

async fn recall(State(s): State<Shared>, h: axum::http::HeaderMap, Path(id): Path<String>, Query(q): Query<RecallQ>) -> R {
    authorize(&s, &h)?;
    let r = blocking(s, move |svc| svc.recall(&id, &q.q, q.k.unwrap_or(3))).await?;
    Ok(Json(json!({"items": r})))
}

#[derive(Deserialize)]
struct CheckReq {
    command: String,
}

async fn check(State(s): State<Shared>, h: axum::http::HeaderMap, Path(id): Path<String>, Json(b): Json<CheckReq>) -> R {
    authorize(&s, &h)?;
    let w = blocking(s, move |svc| svc.check(&id, &b.command)).await?;
    Ok(Json(json!({"warning": w})))
}

#[derive(Deserialize)]
struct EndReq {
    #[serde(default)]
    resolved: bool,
}

async fn end(State(s): State<Shared>, h: axum::http::HeaderMap, Path(id): Path<String>, Json(b): Json<EndReq>) -> R {
    authorize(&s, &h)?;
    let st = blocking(s, move |svc| svc.end(&id, b.resolved)).await?;
    Ok(Json(json!({"learned": st})))
}

async fn memory(State(s): State<Shared>, h: axum::http::HeaderMap, Path(repo): Path<String>) -> R {
    if s.1.local() {
        authorize(&s, &h)?;
    }
    let m = blocking(s, move |svc| Ok(svc.memory(&repo))).await?;
    Ok(Json(serde_json::to_value(m)?))
}

async fn results(State(s): State<Shared>) -> R {
    let dir = s.1.results.clone();
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&dir) {
        let mut paths: Vec<_> = rd.flatten().map(|e| e.path()).filter(|p| p.extension().map(|e| e == "json").unwrap_or(false)).collect();
        paths.sort();
        for p in paths {
            if let Ok(t) = std::fs::read_to_string(&p) {
                if let Ok(v) = serde_json::from_str::<Value>(&t) {
                    out.push(json!({"file": p.file_name().unwrap().to_string_lossy(), "data": v}));
                }
            }
        }
    }
    Ok(Json(json!({ "results": out })))
}

fn load_demo(a: &Args, cfg: &SimCfg) -> anyhow::Result<Demo> {
    let train = prepare(load_sessions(std::path::Path::new(&format!("{}.train.jsonl.gz", a.demo)))?);
    let test: Vec<_> = prepare(load_sessions(std::path::Path::new(&format!("{}.test.jsonl.gz", a.demo)))?)
        .into_iter()
        .map(|p| {
            let cps = compaction_points(&p.infos, cfg);
            (p, cps)
        })
        .collect();
    // Tag the demo repo with a per-load nonce: entity ids hash the repo name, so
    // each (re)load writes fresh vertex ids instead of re-creating ids that the
    // previous load's graph (persisted on disk) used and that were just deleted.
    let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let repo = format!("{}#{nonce}", train.first().map(|p| p.session.repo.clone()).unwrap_or_default());
    Demo::new(RepoSplit { repo, train, test }, cfg.clone(), store(a)?, store(a)?)
}

async fn demo_state(State(s): State<Shared>) -> R {
    let v = blocking(s, |svc| {
        Ok(match &svc.demo {
            Some(d) => json!({"repo": d.split.repo.split('#').next().unwrap_or(""), "ingested": d.ingested, "train": d.split.train.len(), "test": d.split.test.len(), "curve": d.curve, "stats": d.learned.stats, "weights": d.learned.params.weights, "features": pagefault::policy::FEATURES, "prior": pagefault::policy::PRIOR}),
            None => match DEMO_FAILED.lock().ok().and_then(|f| f.clone()) {
                Some(e) => json!({"error": format!("live demo failed to load: {e}")}),
                None => json!({"loading": true, "error": "Loading the live HydraDB demo graph… (about a minute after a cold start)"}),
            },
        })
    })
    .await?;
    Ok(Json(v))
}

#[derive(Deserialize)]
struct LearnReq {
    n: Option<usize>,
}

async fn demo_learn(State(s): State<Shared>, Json(b): Json<LearnReq>) -> R {
    let n = b.n.unwrap_or(25).min(100);
    blocking(s.clone(), move |svc| {
        let d = svc.demo.as_mut().ok_or_else(|| anyhow::anyhow!("the live demo is still loading, try again in a moment"))?;
        d.learn(n)
    })
    .await?;
    demo_state(State(s)).await
}

async fn demo_reset(State(s): State<Shared>) -> R {
    let a = s.1.clone();
    blocking(s.clone(), move |svc| {
        let cfg = svc.cfg.clone();
        svc.demo = Some(load_demo(&a, &cfg)?);
        Ok(())
    })
    .await?;
    demo_state(State(s)).await
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let a = Args::parse();
    if a.local() && a.api_key.as_deref().map(str::is_empty).unwrap_or(true) {
        anyhow::bail!("local mode (--host {}) requires PAGEFAULT_API_KEY: every /v1 call must send `Authorization: Bearer <key>`", a.host);
    }
    let cfg = SimCfg::default();
    // Stores may block (HydraDB's HTTP client), so build and drop them off the async runtime.
    let svc = {
        let (a, cfg) = (a.clone(), cfg.clone());
        tokio::task::spawn_blocking(move || anyhow::Ok(Service::new(store(&a)?, cfg))).await??
    };
    let shared: Shared = Arc::new((Mutex::new(svc), a.clone()));
    let mut app = Router::new()
        .route("/healthz", get(|| async { "ok" }))
        .route("/v1/sessions", post(create_session))
        .route("/v1/sessions/:id/events", post(add_events))
        .route("/v1/sessions/:id/compact", post(compact))
        .route("/v1/sessions/:id/recall", get(recall))
        .route("/v1/sessions/:id/check", post(check))
        .route("/v1/sessions/:id/end", post(end))
        .route("/v1/repos/:repo/memory", get(memory));
    if a.dashboard() {
        // Open the port first and load the live demo in the background. On small
        // hosts the load takes a while, and platforms such as Render fail a deploy
        // whose port stays closed. Retries until HydraDB accepts queries.
        let bg = shared.clone();
        tokio::task::spawn_blocking(move || {
            let mut last = String::new();
            for attempt in 1..=60 {
                match load_demo(&bg.1, &cfg) {
                    Ok(d) => {
                        eprintln!("demo loaded: {} train / {} test sessions", d.split.train.len(), d.split.test.len());
                        if let Ok(mut svc) = bg.0.lock() {
                            svc.demo = Some(d);
                        }
                        return;
                    }
                    Err(e) => {
                        last = e.to_string();
                        eprintln!("demo not loaded yet (attempt {attempt}): {last}");
                        std::thread::sleep(std::time::Duration::from_secs(5));
                    }
                }
            }
            if let Ok(mut f) = DEMO_FAILED.lock() {
                *f = Some(last);
            }
        });
        app = app
            .route("/v1/results", get(results))
            .route("/v1/demo", get(demo_state))
            .route("/v1/demo/learn", post(demo_learn))
            .route("/v1/demo/reset", post(demo_reset))
            .fallback_service(ServeDir::new(&a.web));
    }
    // Browsers on other origins may call a public deployment; a local server
    // answers only the app that started it.
    if !a.local() {
        app = app.layer(CorsLayer::permissive());
    }
    let app = app.with_state(shared.clone());
    let stop = watch_parent(&a);
    let listener = tokio::net::TcpListener::bind((a.host.trim_start_matches('[').trim_end_matches(']'), a.port)).await?;
    eprintln!(
        "pagefault listening on {} (store: {}, dashboard: {}{})",
        listener.local_addr()?,
        a.store_kind(),
        if a.dashboard() { "on" } else { "off" },
        if a.local() { ", local mode" } else { "" }
    );
    axum::serve(listener, app).with_graceful_shutdown(shutdown(stop)).await?;
    // Close the store: SQLite checkpoints its WAL back into the one database file.
    tokio::task::spawn_blocking(move || {
        if let Ok(mut svc) = shared.0.lock() {
            svc.demo = None;
            svc.store = Box::new(MemStore::default());
        }
    })
    .await?;
    eprintln!("pagefault stopped");
    // Do not wait for a demo load still retrying in the background.
    std::process::exit(0)
}

/// Resolves on Ctrl-C, SIGTERM on Unix (what process managers send), or a
/// message from one of the parent watchers.
async fn shutdown(mut stop: tokio::sync::mpsc::UnboundedReceiver<String>) {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let term = async {
        if let Ok(mut s) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            s.recv().await;
        }
    };
    #[cfg(not(unix))]
    let term = std::future::pending::<()>();
    let watched = async {
        match stop.recv().await {
            Some(why) => eprintln!("{why}, shutting down"),
            // No watcher was asked for.
            None => std::future::pending::<()>().await,
        }
    };
    tokio::select! {
        _ = ctrl_c => {}
        _ = term => {}
        _ = watched => {}
    }
}

/// Start the opt-in watchers for the process that launched the server. Each one
/// sends the reason to stop; the channel closes at once if none is running.
fn watch_parent(a: &Args) -> tokio::sync::mpsc::UnboundedReceiver<String> {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    if a.exit_on_stdin_eof {
        let tx = tx.clone();
        std::thread::spawn(move || {
            use std::io::Read;
            let mut stdin = std::io::stdin().lock();
            let mut buf = [0u8; 4096];
            // Input is ignored; only the end of the stream matters.
            let why = loop {
                match stdin.read(&mut buf) {
                    Ok(0) => break "stdin closed".to_string(),
                    Ok(_) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(e) => break format!("stdin unreadable ({e})"),
                }
            };
            let _ = tx.send(why);
        });
    }
    if let Some(pid) = a.parent_pid {
        let tx = tx.clone();
        std::thread::spawn(move || loop {
            if !process_alive(pid) {
                let _ = tx.send(format!("parent process {pid} exited"));
                return;
            }
            std::thread::sleep(std::time::Duration::from_secs(2));
        });
    }
    rx
}

/// Whether a process with this PID exists. When the answer cannot be
/// determined, assume it does, so the server never stops by mistake.
#[cfg(target_os = "linux")]
fn process_alive(pid: u32) -> bool {
    match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
        // Field 3, after the parenthesised name, is the state; a zombie has exited.
        Ok(stat) => stat.rsplit_once(')').and_then(|(_, rest)| rest.trim_start().chars().next()).is_none_or(|st| st != 'Z' && st != 'X'),
        Err(e) => e.kind() != std::io::ErrorKind::NotFound,
    }
}

#[cfg(all(unix, not(target_os = "linux")))]
fn process_alive(pid: u32) -> bool {
    match std::process::Command::new("ps").args(["-o", "stat=", "-p", &pid.to_string()]).stdin(std::process::Stdio::null()).stderr(std::process::Stdio::null()).output() {
        Ok(o) => {
            let st = String::from_utf8_lossy(&o.stdout);
            let st = st.trim();
            !st.is_empty() && !st.starts_with('Z')
        }
        Err(_) => true,
    }
}

#[cfg(windows)]
fn process_alive(pid: u32) -> bool {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let out = std::process::Command::new("tasklist")
        .args(["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"])
        .creation_flags(CREATE_NO_WINDOW)
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output();
    match out {
        // CSV rows quote every field, so a live process shows up as "<pid>".
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).contains(&format!("\"{pid}\"")),
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(argv: &[&str]) -> Args {
        Args::try_parse_from(std::iter::once("server").chain(argv.iter().copied())).unwrap()
    }

    #[test]
    fn loopback_hosts_are_local() {
        for h in ["127.0.0.1", "127.0.0.2", "::1", "[::1]", "localhost", "LOCALHOST"] {
            assert!(is_loopback(h), "{h}");
        }
        for h in ["0.0.0.0", "::", "192.168.1.4", "example.com"] {
            assert!(!is_loopback(h), "{h}");
        }
        assert!(hydra_url_is_loopback("http://127.0.0.1:8443"));
        assert!(!hydra_url_is_loopback("https://hydra.example.com"));
    }

    #[test]
    fn local_mode_defaults() {
        // Explicit flags only: the test must not depend on the caller's environment.
        let a = args(&["--host", "127.0.0.1", "--store", "sqlite", "--db", "x.db"]);
        assert!(a.local() && !a.dashboard());
        assert_eq!(a.store_kind(), "sqlite");
        assert_eq!(a.db_path(), std::path::PathBuf::from("x.db"));
        assert!(args(&["--host", "127.0.0.1", "--dashboard"]).dashboard());
        assert!(!args(&["--host", "0.0.0.0", "--no-dashboard"]).dashboard());
        assert!(default_db_path().ends_with("pagefault/pagefault.db"));
    }

    #[test]
    fn version_flag() {
        for flag in ["--version", "-V"] {
            let e = Args::try_parse_from(["server", flag]).err().expect("version exits");
            assert_eq!(e.kind(), clap::error::ErrorKind::DisplayVersion);
            assert!(e.to_string().contains(env!("CARGO_PKG_VERSION")), "{e}");
        }
    }

    #[test]
    fn parent_watch_flags() {
        let a = args(&["--exit-on-stdin-eof", "--parent-pid", "4242"]);
        assert!(a.exit_on_stdin_eof);
        assert_eq!(a.parent_pid, Some(4242));
        assert!(Args::try_parse_from(["server", "--parent-pid", "abc"]).is_err());
        assert!(Args::try_parse_from(["server", "--exit-on-stdin-eof=1"]).is_err(), "a flag, not an option");
    }

    #[test]
    fn process_liveness() {
        assert!(process_alive(std::process::id()));
        let mut child = std::process::Command::new(std::env::current_exe().unwrap()).arg("--help").stdout(std::process::Stdio::null()).spawn().unwrap();
        let pid = child.id();
        child.wait().unwrap();
        assert!(!process_alive(pid));
    }

    #[test]
    fn token_comparison() {
        assert!(same(b"abc", b"abc"));
        assert!(!same(b"abc", b"abd"));
        assert!(!same(b"abc", b"abcd"));
    }
}
