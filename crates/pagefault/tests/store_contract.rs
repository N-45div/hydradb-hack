//! One `GraphStore` contract, run against every local store (`MemStore`,
//! `SqliteStore`), plus SQLite round trip and persistence across reopen.

use pagefault::adapter::ToolEvent;
use pagefault::extract::{Ent, Kind};
use pagefault::graph::{entity_id, selector, Edge, EdgeKind, GraphStore, MemStore};
use pagefault::service::Service;
use pagefault::sim::SimCfg;
use pagefault::sqlite::SqliteStore;
use serde_json::json;
use std::path::PathBuf;

const REPO: &str = "acme/api";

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

fn ent(kind: Kind, key: &str) -> Ent {
    Ent::new(kind, key)
}

fn id(space: u8, e: &Ent) -> u64 {
    entity_id(space, REPO, e)
}

fn edge(space: u8, a: &Ent, b: &Ent, kind: EdgeKind, w: f64, n: u64) -> Edge {
    Edge { src: id(space, a), dst: id(space, b), kind, w, n }
}

fn sorted(mut v: Vec<Edge>) -> Vec<Edge> {
    v.sort_by(|a, b| (a.src, a.dst, a.kind).cmp(&(b.src, b.dst, b.kind)));
    v
}

/// Everything observable through the trait after a fixed sequence of
/// operations, in a canonical order. Two stores honouring the contract
/// produce equal transcripts.
#[derive(Debug, PartialEq)]
struct Transcript {
    neighbors: Vec<Edge>,
    one_hop: Vec<(Vec<(u64, Option<String>)>, Vec<Edge>)>,
    two_hop: Vec<(Vec<(u64, Option<String>)>, Vec<Edge>)>,
    co_degrees: Vec<(u64, usize)>,
    mention_degrees: Vec<(u64, usize)>,
    other_space_after_clear: Vec<Edge>,
    cleared_space: Vec<Edge>,
    cleared_degrees: usize,
}

fn run_contract(store: &mut dyn GraphStore) -> Transcript {
    let (cmd, err, file, other, sym) =
        (ent(Kind::Cmd, "pytest -x"), ent(Kind::Error, "KeyError: N"), ent(Kind::File, "src/auth.py"), ent(Kind::File, "src/db.py"), ent(Kind::Symbol, "login"));
    let all = [&cmd, &err, &file, &other, &sym];
    for space in [0u8, 3] {
        let ents: Vec<(u64, Ent)> = all.iter().map(|e| (id(space, e), (*e).clone())).collect();
        store.write_entities(REPO, &ents).unwrap();
        store
            .write_edges(&[
                edge(space, &cmd, &err, EdgeKind::Mentions, 1.0, 1),
                edge(space, &err, &file, EdgeKind::FixedBy, 0.5, 1),
                edge(space, &cmd, &file, EdgeKind::Co, 0.3, 2),
                edge(space, &cmd, &other, EdgeKind::Co, 0.2, 1),
                edge(space, &file, &other, EdgeKind::Co, 0.4, 3),
                edge(space, &sym, &file, EdgeKind::Mentions, 1.0, 1),
                edge(space, &err, &other, EdgeKind::Next, 0.1, 1),
            ])
            .unwrap();
    }
    // Upsert: the second write of an edge replaces its weight and count.
    store.write_edges(&[edge(0, &err, &other, EdgeKind::Next, 0.9, 4)]).unwrap();
    // Rewriting an entity is idempotent.
    store.write_entities(REPO, &[(id(0, &cmd), cmd.clone())]).unwrap();

    let ids0: Vec<u64> = all.iter().map(|e| id(0, e)).collect();
    let neighbors = sorted(store.neighbors(&ids0).unwrap());

    let sel = |e: &Ent| (id(0, e), selector(REPO, e));
    let sources = vec![sel(&cmd), sel(&sym)];
    let targets = vec![sel(&file), sel(&other), sel(&err)];
    let canon = |mut ps: Vec<pagefault::graph::GPath>| {
        ps.sort_by(|a, b| a.sort_key().cmp(&b.sort_key()));
        ps.into_iter().map(|p| (p.nodes, p.edges)).collect::<Vec<_>>()
    };
    let one_hop = canon(store.paths(&sources, &targets, &EdgeKind::ALL, 1, 8).unwrap());
    let two_hop = canon(store.paths(&sources, &targets, &[EdgeKind::Mentions, EdgeKind::Next, EdgeKind::FixedBy], 2, 32).unwrap());

    let degs = |store: &mut dyn GraphStore, space: u8, k: EdgeKind| {
        let mut v: Vec<(u64, usize)> = store.degrees(space, k).unwrap().iter().map(|(a, b)| (*a, *b)).collect();
        v.sort();
        v
    };
    let co_degrees = degs(store, 0, EdgeKind::Co);
    let mention_degrees = degs(store, 0, EdgeKind::Mentions);

    store.clear_space(3, &[]).unwrap();
    let other_space_after_clear = sorted(store.neighbors(&ids0).unwrap());
    let ids3: Vec<u64> = all.iter().map(|e| id(3, e)).collect();
    let cleared_space = store.neighbors(&ids3).unwrap();
    let cleared_degrees = store.degrees(3, EdgeKind::Co).unwrap().len();

    Transcript { neighbors, one_hop, two_hop, co_degrees, mention_degrees, other_space_after_clear, cleared_space, cleared_degrees }
}

#[test]
fn contract_holds_on_memory_store() {
    let t = run_contract(&mut MemStore::default());
    // Spot checks, so the parity test below compares against known-good output.
    assert_eq!(t.neighbors.len(), 7);
    assert!(t.neighbors.iter().any(|e| e.kind == EdgeKind::Next && e.w == 0.9 && e.n == 4));
    assert!(!t.one_hop.is_empty());
    // cmd -MENTIONS-> err -FIXED_BY-> file is a two-hop chain.
    assert!(t.two_hop.iter().any(|(nodes, edges)| nodes.len() == 3 && edges[1].kind == EdgeKind::FixedBy));
    assert!(t.two_hop.iter().all(|(nodes, _)| nodes.iter().all(|n| n.1.is_some())));
    assert_eq!(t.co_degrees.iter().map(|d| d.1).sum::<usize>(), 3);
    assert_eq!(t.other_space_after_clear, t.neighbors);
    assert!(t.cleared_space.is_empty());
    assert_eq!(t.cleared_degrees, 0);
}

#[test]
fn sqlite_matches_memory_store() {
    let dir = TempDir::new("parity");
    let mem = run_contract(&mut MemStore::default());
    let sql = run_contract(&mut SqliteStore::open(dir.db()).unwrap());
    assert_eq!(sql, mem);
}

#[test]
fn sqlite_round_trip() {
    let dir = TempDir::new("roundtrip");
    let mut s = SqliteStore::open(dir.db()).unwrap();
    assert_eq!(s.journal_mode().unwrap().to_lowercase(), "wal");
    let (a, b) = (ent(Kind::File, "src/it's \"quoted\".py"), ent(Kind::Search, "def login"));
    // A fault count saved before its entity is written is kept, and the row
    // only becomes an entity once its identity is known (as in HydraDB).
    s.save_learner(0, REPO, &[0.5, -1.25, 3.0], &[(id(0, &a), 2.0)]).unwrap();
    assert!(s.load_space(0).unwrap().unwrap().ents.is_empty());
    s.write_entities(REPO, &[(id(0, &a), a.clone()), (id(0, &b), b.clone())]).unwrap();
    s.write_edges(&[edge(0, &a, &b, EdgeKind::Next, 1.5, 2)]).unwrap();
    s.save_learner(0, "other/repo", &[1.0], &[]).unwrap();

    let st = s.load_space(0).unwrap().unwrap();
    let mut ents: Vec<_> = st.ents.iter().map(|(i, e, r, f)| (*i, e.clone(), r.clone(), *f)).collect();
    ents.sort_by_key(|x| x.0);
    let mut want = vec![(id(0, &a), a.clone(), REPO.to_string(), 2.0), (id(0, &b), b.clone(), REPO.to_string(), 0.0)];
    want.sort_by_key(|x| x.0);
    assert_eq!(ents, want);
    assert_eq!(st.edges, vec![edge(0, &a, &b, EdgeKind::Next, 1.5, 2)]);
    assert_eq!(st.weights, vec![("acme/api".to_string(), vec![0.5, -1.25, 3.0]), ("other/repo".to_string(), vec![1.0])]);
    // Other spaces stay empty.
    let other = s.load_space(9).unwrap().unwrap();
    assert!(other.ents.is_empty() && other.edges.is_empty() && other.weights.is_empty());
}

#[test]
fn sqlite_persists_across_reopen() {
    let dir = TempDir::new("reopen");
    let (a, b, c) = (ent(Kind::Cmd, "cargo test"), ent(Kind::Error, "E0308"), ent(Kind::File, "src/lib.rs"));
    {
        let mut s = SqliteStore::open(dir.db()).unwrap();
        s.write_entities(REPO, &[(id(0, &a), a.clone()), (id(0, &b), b.clone()), (id(0, &c), c.clone())]).unwrap();
        s.write_edges(&[edge(0, &a, &b, EdgeKind::Mentions, 1.0, 3), edge(0, &b, &c, EdgeKind::FixedBy, 0.7, 1)]).unwrap();
        s.save_learner(0, REPO, &[0.1, 0.2], &[(id(0, &c), 4.0)]).unwrap();
    }
    // The connection is closed: the store is the one database file.
    let files: Vec<String> = std::fs::read_dir(&dir.0).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    assert_eq!(files, vec!["pagefault.db".to_string()]);

    let mut s = SqliteStore::open(dir.db()).unwrap();
    let st = s.load_space(0).unwrap().unwrap();
    assert_eq!(st.ents.len(), 3);
    assert_eq!(st.ents.iter().find(|x| x.0 == id(0, &c)).unwrap().3, 4.0);
    assert_eq!(st.edges.len(), 2);
    assert_eq!(st.weights, vec![(REPO.to_string(), vec![0.1, 0.2])]);
    let n = s.neighbors(&[id(0, &a)]).unwrap();
    assert_eq!(n, vec![edge(0, &a, &b, EdgeKind::Mentions, 1.0, 3)]);
    let p = s.paths(&[(id(0, &a), selector(REPO, &a))], &[(id(0, &c), selector(REPO, &c))], &[EdgeKind::Mentions, EdgeKind::FixedBy], 2, 4).unwrap();
    assert_eq!(p.len(), 1);
    assert_eq!(p[0].nodes[2].1.as_deref(), Some("File:src/lib.rs"));
}

fn ev(tool: &str, args: serde_json::Value, output: &str, is_error: bool) -> ToolEvent {
    ToolEvent { tool: tool.into(), args, output: output.into(), is_error, ..Default::default() }
}

/// A short agent session: a failing test, reading files, an edit, a pass.
fn session_events(i: usize) -> Vec<ToolEvent> {
    let mut v = vec![
        ev("bash", json!({"command": "pytest tests/test_auth.py"}), "Traceback (most recent call last):\n  File \"/repo/src/auth.py\", line 12, in login\n    raise KeyError(user)\nKeyError: 'bob'", true),
        ev("read", json!({"path": "/repo/src/auth.py"}), &"def login(user):\n    return USERS[user]\n".repeat(40), false),
        ev("grep", json!({"pattern": "USERS"}), "src/config.py:3:USERS = {}\nsrc/auth.py:1:from config import USERS", false),
        ev("read", json!({"path": "/repo/src/config.py"}), &"USERS = {}\n".repeat(60), false),
    ];
    for j in 0..6 {
        v.push(ev("read", json!({"path": format!("/repo/src/mod{}_{j}.py", i % 2)}), &"x = 1\n".repeat(120), false));
    }
    v.push(ev("edit", json!({"path": "/repo/src/auth.py"}), "ok", false));
    v.push(ev("bash", json!({"command": "pytest tests/test_auth.py"}), "1 passed", false));
    v
}

/// Drive the service through sessions, then compact a new one.
fn drive(svc: &mut Service, sessions: usize) -> Vec<(usize, String)> {
    for i in 0..sessions {
        let id = svc.create_session(REPO, "test", "m", "/repo");
        svc.add_events(&id, session_events(i)).unwrap();
        svc.compact(&id, Some(300), Some(400)).unwrap();
        svc.recall(&id, "config.py USERS", 2).unwrap();
        svc.end(&id, true).unwrap();
    }
    let id = svc.create_session(REPO, "test", "m", "/repo");
    svc.add_events(&id, session_events(sessions)).unwrap();
    let r = svc.compact(&id, Some(300), Some(400)).unwrap();
    assert!(svc.check(&id, "pytest tests/test_auth.py").is_ok());
    assert!(r.evicted_steps > 0 && !r.kept.is_empty(), "compaction should evict and restore something");
    r.kept.into_iter().map(|k| (k.step, k.why)).collect()
}

#[test]
fn service_on_sqlite_matches_memory_and_resumes_after_restart() {
    let dir = TempDir::new("service");
    let cfg = SimCfg::default();
    let mut mem = Service::new(Box::new(MemStore::default()), cfg.clone());
    let mut sql = Service::new(Box::new(SqliteStore::open(dir.db()).unwrap()), cfg.clone());
    assert_eq!(drive(&mut sql, 3), drive(&mut mem, 3));

    let before = sql.learners.get(REPO).unwrap();
    let (weights, edges, ents) = (before.params.weights.clone(), before.mirror.edge_count(), before.mirror.ents.len());
    assert!(edges > 0 && ents > 0);
    drop(sql);

    // A new process: the learner comes back from the file.
    let resumed = Service::new(Box::new(SqliteStore::open(dir.db()).unwrap()), cfg);
    let after = resumed.learners.get(REPO).expect("learner resumed from sqlite");
    assert_eq!(after.params.weights, weights);
    assert_eq!(after.mirror.edge_count(), edges);
    assert_eq!(after.mirror.ents.len(), ents);
}
