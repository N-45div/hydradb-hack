//! The `server` binary as a child process: `--version`, and graceful shutdown
//! when stdin closes or the watched parent process exits.

use pagefault::graph::GraphStore;
use pagefault::sqlite::SqliteStore;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

const KEY: &str = "test-key";

/// A fresh, unique folder under the system temp dir, removed on drop.
struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let p = std::env::temp_dir().join(format!("pagefault-test-{tag}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
    fn db(&self) -> PathBuf {
        self.0.join("pagefault.db")
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The server binary with none of the caller's server settings in its environment.
fn server() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_server"));
    for (k, _) in std::env::vars_os() {
        let k = k.to_string_lossy().into_owned();
        if k.starts_with("PAGEFAULT_") || k.starts_with("HYDRADB_") || k == "PORT" {
            c.env_remove(k);
        }
    }
    c
}

/// A local-mode server on a free port with a SQLite file in `dir`. Returns the
/// child and its address once it is listening.
fn start(dir: &TempDir, configure: impl FnOnce(&mut Command)) -> (Child, String) {
    let mut c = server();
    c.args(["--host", "127.0.0.1", "--port", "0", "--store", "sqlite", "--db"])
        .arg(dir.db())
        .env("PAGEFAULT_API_KEY", KEY)
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    configure(&mut c);
    let mut child = c.spawn().unwrap();
    let (tx, rx) = mpsc::channel();
    let stderr = child.stderr.take().unwrap();
    std::thread::spawn(move || {
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            eprintln!("server: {line}");
            if let Some(rest) = line.strip_prefix("pagefault listening on ") {
                let _ = tx.send(rest.split(' ').next().unwrap_or_default().to_string());
            }
        }
    });
    match rx.recv_timeout(Duration::from_secs(30)) {
        Ok(addr) => (child, addr),
        Err(_) => {
            let _ = child.kill();
            panic!("server did not start listening");
        }
    }
}

/// Wait up to `secs` for the child to exit; kill it and fail otherwise.
fn wait_exit(child: &mut Child, secs: u64) -> std::process::ExitStatus {
    let deadline = Instant::now() + Duration::from_secs(secs);
    loop {
        if let Some(st) = child.try_wait().unwrap() {
            return st;
        }
        if Instant::now() > deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("server still running after {secs} s");
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[test]
fn version_prints_crate_version() {
    for flag in ["--version", "-V"] {
        let out = server().arg(flag).output().unwrap();
        assert!(out.status.success(), "{flag}");
        assert_eq!(String::from_utf8_lossy(&out.stdout), format!("pagefault {}\n", env!("CARGO_PKG_VERSION")));
    }
}

#[test]
fn exits_cleanly_when_stdin_closes() {
    let dir = TempDir::new("stdin-eof");
    let (mut child, addr) = start(&dir, |c| {
        c.env("PAGEFAULT_EXIT_ON_STDIN_EOF", "1").stdin(Stdio::piped());
    });

    // Learn from one session so the server writes to the SQLite file.
    {
        let http = reqwest::blocking::Client::builder().no_proxy().timeout(Duration::from_secs(30)).build().unwrap();
        let post = |path: &str, body: Value| -> Value {
            let r = http.post(format!("http://{addr}{path}")).bearer_auth(KEY).json(&body).send().unwrap();
            assert!(r.status().is_success(), "{path}: {}", r.status());
            r.json().unwrap()
        };
        let id = post("/v1/sessions", json!({"repo": "acme/api", "root": "/repo"}))["session_id"].as_str().unwrap().to_string();
        let events = json!({"events": [
            {"tool": "bash", "args": {"command": "pytest tests/test_auth.py"}, "output": "File \"/repo/src/auth.py\", line 12\nKeyError: 'bob'", "is_error": true},
            {"tool": "read", "args": {"path": "/repo/src/auth.py"}, "output": "def login(user):\n    return USERS[user]\n"},
            {"tool": "edit", "args": {"path": "/repo/src/auth.py"}, "output": "ok"},
            {"tool": "bash", "args": {"command": "pytest tests/test_auth.py"}, "output": "1 passed"}
        ]});
        post(&format!("/v1/sessions/{id}/events"), events);
        post(&format!("/v1/sessions/{id}/end"), json!({"resolved": true}));
    }

    // The parent goes away: its end of the pipe closes.
    drop(child.stdin.take());
    let st = wait_exit(&mut child, 10);
    assert!(st.success(), "exit status {st}");

    // The store was closed: the WAL is checkpointed into the one database file.
    let files: Vec<String> = std::fs::read_dir(&dir.0).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    assert_eq!(files, vec!["pagefault.db".to_string()]);
    let conn = rusqlite::Connection::open(dir.db()).unwrap();
    let check: String = conn.query_row("PRAGMA integrity_check", [], |r| r.get(0)).unwrap();
    assert_eq!(check, "ok");
    drop(conn);
    let st = SqliteStore::open(dir.db()).unwrap().load_space(0).unwrap().expect("learned state persisted");
    assert!(!st.ents.is_empty(), "entities persisted");
    assert!(st.weights.iter().any(|(repo, _)| repo == "acme/api"), "weights persisted");
}

#[test]
fn keeps_running_with_stdin_closed_when_not_asked() {
    let dir = TempDir::new("stdin-default");
    let (mut child, _) = start(&dir, |c| {
        c.stdin(Stdio::null());
    });
    std::thread::sleep(Duration::from_secs(1));
    let still_running = child.try_wait().unwrap().is_none();
    let _ = child.kill();
    let _ = child.wait();
    assert!(still_running, "server exited without PAGEFAULT_EXIT_ON_STDIN_EOF");
}

#[cfg(unix)]
#[test]
fn exits_cleanly_when_parent_pid_exits() {
    let dir = TempDir::new("parent-pid");
    let mut parent = Command::new("sleep").arg("60").spawn().unwrap();
    let pid = parent.id().to_string();
    let (mut child, _) = start(&dir, |c| {
        c.args(["--parent-pid", &pid]).stdin(Stdio::null());
    });
    std::thread::sleep(Duration::from_millis(500));
    assert!(child.try_wait().unwrap().is_none(), "server exited while the parent was alive");
    parent.kill().unwrap();
    parent.wait().unwrap();
    let st = wait_exit(&mut child, 10);
    assert!(st.success(), "exit status {st}");
    let files: Vec<String> = std::fs::read_dir(&dir.0).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    assert_eq!(files, vec!["pagefault.db".to_string()]);
}
