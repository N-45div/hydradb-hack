//! SQLite store: the graph and learner state `HydraStore` persists (entities,
//! edges with weights and counts, per-repo feature weights, fault counts), in
//! one local file. No server and no network, so it is the store for local use.
//!
//! * SQLite is compiled in (`rusqlite` `bundled`): nothing to install on Linux,
//!   macOS or Windows
//! * WAL journal: readers never block the writer, and a crash loses at most the
//!   last uncommitted batch
//! * ids keep `graph::entity_id`'s layout (space in bits 56..62), so a space is
//!   an id range
//! * traversal walks out-edges with the same rules as `MemStore`

use crate::extract::{Ent, Kind};
use crate::graph::{selector, walk_paths, Edge, EdgeKind, GPath, GraphStore, SpaceState};
use anyhow::Context;
use rusqlite::{params, Connection};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const SCHEMA_VERSION: i64 = 1;

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS entities (
    id     INTEGER PRIMARY KEY,
    kind   TEXT,
    key    TEXT,
    sel    TEXT,
    repo   TEXT,
    faults REAL NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS edges (
    src  INTEGER NOT NULL,
    dst  INTEGER NOT NULL,
    kind TEXT NOT NULL,
    w    REAL NOT NULL,
    n    INTEGER NOT NULL,
    PRIMARY KEY (src, dst, kind)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS edges_kind_src ON edges (kind, src);
CREATE TABLE IF NOT EXISTS learners (
    space   INTEGER NOT NULL,
    repo    TEXT NOT NULL,
    weights TEXT NOT NULL,
    PRIMARY KEY (space, repo)
) WITHOUT ROWID;
";

pub struct SqliteStore {
    conn: Connection,
    path: PathBuf,
    degree_cache: HashMap<(u8, EdgeKind), Arc<HashMap<u64, usize>>>,
}

/// Inclusive id range of a space (`graph::entity_id` puts it in bits 56..62).
fn space_range(space: u8) -> (i64, i64) {
    let lo = ((space as u64 & 0x7f) << 56) as i64;
    (lo, lo + ((1i64 << 56) - 1))
}

fn kind_of(s: &str) -> anyhow::Result<EdgeKind> {
    EdgeKind::parse(s).ok_or_else(|| anyhow::anyhow!("unknown edge kind {s} in store"))
}

impl SqliteStore {
    /// Open (or create) the store at `path`; parent folders are created.
    pub fn open(path: impl AsRef<Path>) -> anyhow::Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        }
        let conn = Connection::open(&path).with_context(|| format!("opening {}", path.display()))?;
        conn.busy_timeout(std::time::Duration::from_secs(10))?;
        let mode: String = conn.pragma_update_and_check(None, "journal_mode", "WAL", |r| r.get(0))?;
        if !mode.eq_ignore_ascii_case("wal") {
            anyhow::bail!("{}: SQLite refused WAL mode (got {mode})", path.display());
        }
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        let version: i64 = conn.pragma_query_value(None, "user_version", |r| r.get(0))?;
        if version > SCHEMA_VERSION {
            anyhow::bail!("{}: schema version {version} is newer than this build supports ({SCHEMA_VERSION})", path.display());
        }
        conn.execute_batch(SCHEMA)?;
        conn.pragma_update(None, "user_version", SCHEMA_VERSION)?;
        Ok(SqliteStore { conn, path, degree_cache: HashMap::new() })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn journal_mode(&self) -> anyhow::Result<String> {
        Ok(self.conn.pragma_query_value(None, "journal_mode", |r| r.get(0))?)
    }

    fn out_edges(conn: &Connection, src: u64) -> anyhow::Result<Vec<Edge>> {
        let mut st = conn.prepare_cached("SELECT dst, kind, w, n FROM edges WHERE src = ?1")?;
        let rows = st.query_map(params![src as i64], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?, r.get::<_, f64>(2)?, r.get::<_, i64>(3)?)))?;
        let mut out = Vec::new();
        for row in rows {
            let (dst, kind, w, n) = row?;
            out.push(Edge { src, dst: dst as u64, kind: kind_of(&kind)?, w, n: n as u64 });
        }
        Ok(out)
    }

    fn label(conn: &Connection, id: u64) -> Option<String> {
        let mut st = conn.prepare_cached("SELECT kind, key FROM entities WHERE id = ?1 AND kind IS NOT NULL").ok()?;
        let (kind, key): (String, String) = st.query_row(params![id as i64], |r| Ok((r.get(0)?, r.get(1)?))).ok()?;
        Kind::parse(&kind).map(|k| Ent::new(k, key).label())
    }
}

impl GraphStore for SqliteStore {
    fn name(&self) -> String {
        format!("sqlite({})", self.path.display())
    }

    fn clear_space(&mut self, space: u8, _ids: &[u64]) -> anyhow::Result<()> {
        self.degree_cache.clear();
        let (lo, hi) = space_range(space);
        let tx = self.conn.transaction()?;
        tx.execute("DELETE FROM edges WHERE src BETWEEN ?1 AND ?2 OR dst BETWEEN ?1 AND ?2", params![lo, hi])?;
        tx.execute("DELETE FROM entities WHERE id BETWEEN ?1 AND ?2", params![lo, hi])?;
        tx.execute("DELETE FROM learners WHERE space = ?1", params![space as i64])?;
        tx.commit()?;
        Ok(())
    }

    fn write_entities(&mut self, repo: &str, ents: &[(u64, Ent)]) -> anyhow::Result<()> {
        let tx = self.conn.transaction()?;
        {
            // First write wins, as in `MemStore`; a row holding only a fault
            // count (saved before the entity) gets its identity filled in.
            let mut st = tx.prepare_cached(
                "INSERT INTO entities (id, kind, key, sel, repo) VALUES (?1, ?2, ?3, ?4, ?5)
                 ON CONFLICT (id) DO UPDATE SET kind = excluded.kind, key = excluded.key, sel = excluded.sel, repo = excluded.repo
                 WHERE entities.kind IS NULL",
            )?;
            for (id, e) in ents {
                st.execute(params![*id as i64, e.kind.as_str(), e.key, selector(repo, e), repo])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    fn write_edges(&mut self, edges: &[Edge]) -> anyhow::Result<()> {
        if edges.is_empty() {
            return Ok(());
        }
        self.degree_cache.clear();
        let tx = self.conn.transaction()?;
        {
            let mut st = tx.prepare_cached(
                "INSERT INTO edges (src, dst, kind, w, n) VALUES (?1, ?2, ?3, ?4, ?5)
                 ON CONFLICT (src, dst, kind) DO UPDATE SET w = excluded.w, n = excluded.n",
            )?;
            for e in edges {
                st.execute(params![e.src as i64, e.dst as i64, e.kind.rel_type(), e.w, e.n as i64])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    fn neighbors(&mut self, ids: &[u64]) -> anyhow::Result<Vec<Edge>> {
        let mut out = Vec::new();
        for id in ids {
            out.extend(Self::out_edges(&self.conn, *id)?);
        }
        Ok(out)
    }

    fn paths(&mut self, sources: &[(u64, String)], targets: &[(u64, String)], kinds: &[EdgeKind], max_len: usize, per_pair: usize) -> anyhow::Result<Vec<GPath>> {
        let conn = &self.conn;
        walk_paths(|id| Self::out_edges(conn, id), |id| Self::label(conn, id), sources, targets, kinds, max_len, per_pair)
    }

    fn degrees(&mut self, space: u8, kind: EdgeKind) -> anyhow::Result<Arc<HashMap<u64, usize>>> {
        if let Some(d) = self.degree_cache.get(&(space, kind)) {
            return Ok(d.clone());
        }
        let (lo, hi) = space_range(space);
        let mut st = self.conn.prepare_cached("SELECT src, count(*) FROM edges WHERE kind = ?1 AND src BETWEEN ?2 AND ?3 GROUP BY src")?;
        let rows = st.query_map(params![kind.rel_type(), lo, hi], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?)))?;
        let mut d = HashMap::new();
        for row in rows {
            let (id, deg) = row?;
            d.insert(id as u64, deg as usize);
        }
        drop(st);
        let d = Arc::new(d);
        self.degree_cache.insert((space, kind), d.clone());
        Ok(d)
    }

    fn save_learner(&mut self, space: u8, repo: &str, weights: &[f64], faults: &[(u64, f64)]) -> anyhow::Result<()> {
        let w = serde_json::to_string(weights)?;
        let tx = self.conn.transaction()?;
        tx.execute(
            "INSERT INTO learners (space, repo, weights) VALUES (?1, ?2, ?3) ON CONFLICT (space, repo) DO UPDATE SET weights = excluded.weights",
            params![space as i64, repo, w],
        )?;
        {
            let mut st = tx.prepare_cached("INSERT INTO entities (id, faults) VALUES (?1, ?2) ON CONFLICT (id) DO UPDATE SET faults = excluded.faults")?;
            for (id, f) in faults {
                st.execute(params![*id as i64, f])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    fn load_space(&mut self, space: u8) -> anyhow::Result<Option<SpaceState>> {
        let (lo, hi) = space_range(space);
        let mut state = SpaceState::default();
        {
            let mut st = self.conn.prepare("SELECT id, kind, key, repo, faults FROM entities WHERE id BETWEEN ?1 AND ?2 AND kind IS NOT NULL ORDER BY id")?;
            let rows = st.query_map(params![lo, hi], |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?, r.get::<_, Option<String>>(3)?, r.get::<_, f64>(4)?))
            })?;
            for row in rows {
                let (id, kind, key, repo, faults) = row?;
                let Some(kind) = Kind::parse(&kind) else { continue };
                state.ents.push((id as u64, Ent::new(kind, key), repo.unwrap_or_default(), faults));
            }
        }
        {
            let mut st = self.conn.prepare("SELECT src, dst, kind, w, n FROM edges WHERE src BETWEEN ?1 AND ?2 ORDER BY src, dst, kind")?;
            let rows = st.query_map(params![lo, hi], |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?, r.get::<_, String>(2)?, r.get::<_, f64>(3)?, r.get::<_, i64>(4)?))
            })?;
            for row in rows {
                let (src, dst, kind, w, n) = row?;
                state.edges.push(Edge { src: src as u64, dst: dst as u64, kind: kind_of(&kind)?, w, n: n as u64 });
            }
        }
        {
            let mut st = self.conn.prepare("SELECT repo, weights FROM learners WHERE space = ?1 ORDER BY repo")?;
            let rows = st.query_map(params![space as i64], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;
            for row in rows {
                let (repo, w) = row?;
                if let Ok(w) = serde_json::from_str::<Vec<f64>>(&w) {
                    state.weights.push((repo, w));
                }
            }
        }
        Ok(Some(state))
    }
}
