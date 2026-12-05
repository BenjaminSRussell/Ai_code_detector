//! SQLite history of scan runs and incremental cache (port of `store.py`). Schema is unchanged,
//! so databases written by the Python version stay readable.

use crate::aggregator::RepoScore;
use crate::util::{json_compact, sha256_hex, verdict4};
use rusqlite::{Connection, params, types::ValueRef};
use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};

pub const SCHEMA_VERSION: i64 = 2;

const SCHEMA_V1: &str = "
CREATE TABLE IF NOT EXISTS scans (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_path          TEXT NOT NULL,
    source             TEXT NOT NULL,
    started_at         TEXT NOT NULL,
    finished_at        TEXT NOT NULL,
    mode               TEXT NOT NULL,
    use_ml             INTEGER NOT NULL,
    use_explanations   INTEGER NOT NULL,
    detector_version   TEXT NOT NULL,
    config_fingerprint TEXT NOT NULL,
    ai_probability     REAL NOT NULL,
    confidence         REAL NOT NULL,
    stylometry_score   REAL NOT NULL,
    structural_score   REAL NOT NULL,
    history_score      REAL NOT NULL,
    total_files        INTEGER NOT NULL,
    total_lines        INTEGER NOT NULL,
    languages          TEXT NOT NULL,
    suppressed_count   INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_scans_repo ON scans(repo_path, id);

CREATE TABLE IF NOT EXISTS files (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    scan_id           INTEGER NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    path              TEXT NOT NULL,
    language          TEXT,
    ai_probability    REAL NOT NULL,
    stylometry_score  REAL NOT NULL,
    structural_score  REAL NOT NULL,
    parse_failed      INTEGER NOT NULL DEFAULT 0,
    phase_heuristic   INTEGER NOT NULL DEFAULT 1,
    phase_ml          INTEGER NOT NULL DEFAULT 0,
    phase_explanation INTEGER NOT NULL DEFAULT 0,
    content_sha256    TEXT,
    UNIQUE (scan_id, path)
);
CREATE INDEX IF NOT EXISTS idx_files_path ON files(path, scan_id);
CREATE INDEX IF NOT EXISTS idx_files_sha ON files(content_sha256);

CREATE TABLE IF NOT EXISTS features (
    file_id       INTEGER PRIMARY KEY REFERENCES files(id) ON DELETE CASCADE,
    features      TEXT NOT NULL,
    contributions TEXT NOT NULL,
    indicators    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS verdicts (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    scan_id        INTEGER NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    file_id        INTEGER REFERENCES files(id) ON DELETE CASCADE,
    level          TEXT NOT NULL CHECK (level IN ('repo', 'file')),
    verdict        TEXT NOT NULL,
    ai_probability REAL NOT NULL,
    threshold      REAL,
    explanation    TEXT
);
CREATE INDEX IF NOT EXISTS idx_verdicts_scan ON verdicts(scan_id);
";

const SCHEMA_V2: &str = "
CREATE TABLE IF NOT EXISTS file_cache (
    content_sha256 TEXT NOT NULL,
    analysis_key   TEXT NOT NULL,
    result         TEXT NOT NULL,
    hits           INTEGER NOT NULL DEFAULT 0,
    updated_at     TEXT NOT NULL,
    PRIMARY KEY (content_sha256, analysis_key)
);
";

pub fn default_store() -> PathBuf {
    let base = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home = std::env::var_os("HOME")
                .or_else(|| std::env::var_os("USERPROFILE"))
                .map(PathBuf::from)
                .unwrap_or_default();
            home.join(".cache")
        });
    base.join("ai_code_detector").join("scans.db")
}

pub fn detector_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

pub fn now() -> String {
    chrono::Utc::now()
        .format("%Y-%m-%dT%H:%M:%S+00:00")
        .to_string()
}

fn sorted(v: &Value) -> Value {
    match v {
        Value::Object(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            Value::Object(
                keys.into_iter()
                    .map(|k| (k.clone(), sorted(&m[k])))
                    .collect::<Map<_, _>>(),
            )
        }
        Value::Array(a) => Value::Array(a.iter().map(sorted).collect()),
        o => o.clone(),
    }
}

pub fn config_fingerprint(config: &Value) -> String {
    sha256_hex(json_compact(&sorted(config)).as_bytes())[..16].to_string()
}

pub struct ScanStore {
    pub path: PathBuf,
    conn: Connection,
}

fn row_value(row: &rusqlite::Row, names: &[String]) -> Value {
    let mut m = Map::new();
    for (i, n) in names.iter().enumerate() {
        let v = match row.get_ref(i).unwrap() {
            ValueRef::Null => Value::Null,
            ValueRef::Integer(x) => json!(x),
            ValueRef::Real(x) => json!(x),
            ValueRef::Text(t) => json!(String::from_utf8_lossy(t)),
            ValueRef::Blob(_) => Value::Null,
        };
        m.insert(n.clone(), v);
    }
    Value::Object(m)
}

impl ScanStore {
    pub fn open(path: &Path) -> Result<Self, String> {
        let path = expand_user(path);
        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
        }
        let conn = Connection::open(&path).map_err(|e| e.to_string())?;
        conn.execute_batch("PRAGMA foreign_keys = ON")
            .map_err(|e| e.to_string())?;
        let s = Self { path, conn };
        s.migrate()?;
        Ok(s)
    }

    pub fn schema_version(&self) -> i64 {
        self.conn
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap_or(0)
    }

    fn migrate(&self) -> Result<(), String> {
        let cur = self.schema_version();
        if cur > SCHEMA_VERSION {
            return Err(format!(
                "{} has schema v{cur}; this aicd only knows v{SCHEMA_VERSION}. Upgrade aicd.",
                self.path.display()
            ));
        }
        for v in cur + 1..=SCHEMA_VERSION {
            let sql = if v == 1 { SCHEMA_V1 } else { SCHEMA_V2 };
            self.conn
                .execute_batch(&format!("BEGIN; {sql} PRAGMA user_version = {v}; COMMIT;"))
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        rs: &RepoScore,
        source: &str,
        mode: &str,
        use_ml: bool,
        use_explanations: bool,
        config: &Value,
        file_threshold: f64,
        started_at: Option<&str>,
    ) -> Result<i64, String> {
        let e = |e: rusqlite::Error| e.to_string();
        let tx = self.conn.transaction().map_err(e)?;
        let sup = rs
            .suppressed
            .get("count")
            .and_then(Value::as_i64)
            .unwrap_or(0);
        let langs: Map<String, Value> = rs
            .language_distribution
            .iter()
            .map(|(k, v)| (k.clone(), json!(v)))
            .collect();
        tx.execute(
            "INSERT INTO scans (repo_path, source, started_at, finished_at, mode, use_ml, use_explanations,
                detector_version, config_fingerprint, ai_probability, confidence, stylometry_score,
                structural_score, history_score, total_files, total_lines, languages, suppressed_count)
             VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            params![
                rs.repo_path, source, started_at.map(str::to_string).unwrap_or_else(now), now(), mode,
                use_ml as i64, use_explanations as i64, detector_version(), config_fingerprint(config),
                rs.ai_probability, rs.confidence, rs.stylometry_score, rs.structural_score, rs.history_score,
                rs.total_files_analyzed as i64, rs.total_lines_analyzed as i64,
                json_compact(&Value::Object(langs)), sup
            ],
        ).map_err(e)?;
        let scan_id = tx.last_insert_rowid();
        tx.execute(
            "INSERT INTO verdicts (scan_id, file_id, level, verdict, ai_probability, threshold) VALUES (?,?,?,?,?,?)",
            params![scan_id, Option::<i64>::None, "repo", verdict4(rs.ai_probability), rs.ai_probability, Option::<f64>::None],
        ).map_err(e)?;
        for fs in &rs.file_scores {
            tx.execute(
                "INSERT INTO files (scan_id, path, language, ai_probability, stylometry_score, structural_score,
                    parse_failed, phase_heuristic, phase_ml, phase_explanation, content_sha256)
                 VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                params![scan_id, fs.file_path, fs.language, fs.ai_probability, fs.stylometry_score, fs.structural_score,
                    fs.parse_failed as i64, 1, fs.ml_used as i64, fs.explanation.is_some() as i64, fs.content_sha256],
            ).map_err(e)?;
            let file_id = tx.last_insert_rowid();
            let obj = |o: &[(String, f64)]| {
                json_compact(&Value::Object(
                    o.iter().map(|(k, v)| (k.clone(), json!(v))).collect(),
                ))
            };
            tx.execute(
                "INSERT INTO features (file_id, features, contributions, indicators) VALUES (?,?,?,?)",
                params![file_id, json_compact(&fs.features.clone().unwrap_or(json!({}))), obj(&fs.feature_contributions), obj(&fs.feature_explanations)],
            ).map_err(e)?;
            if fs.ai_probability >= file_threshold {
                tx.execute(
                    "INSERT INTO verdicts (scan_id, file_id, level, verdict, ai_probability, threshold, explanation) VALUES (?,?,?,?,?,?,?)",
                    params![scan_id, file_id, "file", verdict4(fs.ai_probability), fs.ai_probability, file_threshold, fs.explanation],
                ).map_err(e)?;
            }
        }
        tx.commit().map_err(e)?;
        Ok(scan_id)
    }

    pub fn cache_get(&self, sha: &str, key: &str) -> Option<Value> {
        let r: Option<String> = self
            .conn
            .query_row(
                "SELECT result FROM file_cache WHERE content_sha256 = ? AND analysis_key = ?",
                params![sha, key],
                |r| r.get(0),
            )
            .ok();
        let r = r?;
        let _ = self.conn.execute(
            "UPDATE file_cache SET hits = hits + 1 WHERE content_sha256 = ? AND analysis_key = ?",
            params![sha, key],
        );
        serde_json::from_str(&r).ok()
    }

    pub fn cache_put(&self, sha: &str, key: &str, result: &Value) {
        let _ = self.conn.execute(
            "INSERT INTO file_cache (content_sha256, analysis_key, result, updated_at) VALUES (?,?,?,?)
             ON CONFLICT(content_sha256, analysis_key) DO UPDATE SET result = excluded.result, updated_at = excluded.updated_at",
            params![sha, key, json_compact(result), now()],
        );
    }

    pub fn cache_count(&self) -> i64 {
        self.conn
            .query_row("SELECT COUNT(*) FROM file_cache", [], |r| r.get(0))
            .unwrap_or(0)
    }

    fn query(&self, sql: &str, args: &[&dyn rusqlite::ToSql]) -> Vec<Value> {
        let Ok(mut st) = self.conn.prepare(sql) else {
            return vec![];
        };
        let names: Vec<String> = st.column_names().map(|s| s.to_string()).collect();
        st.query_map(args, |r| Ok(row_value(r, &names)))
            .map(|it| it.flatten().collect())
            .unwrap_or_default()
    }

    fn scan_row(mut v: Value) -> Value {
        if let Some(s) = v["languages"].as_str().map(str::to_string) {
            v["languages"] = serde_json::from_str(&s).unwrap_or(json!({}));
        }
        v
    }

    pub fn list_scans(&self, repo: Option<&str>, limit: i64) -> Vec<Value> {
        let rows = match repo {
            Some(r) => self.query(
                "SELECT * FROM scans WHERE repo_path = ? OR source = ? ORDER BY id DESC LIMIT ?",
                &[&r, &r, &limit],
            ),
            None => self.query("SELECT * FROM scans ORDER BY id DESC LIMIT ?", &[&limit]),
        };
        rows.into_iter().map(Self::scan_row).collect()
    }

    pub fn get_scan(&self, id: i64) -> Option<Value> {
        self.query("SELECT * FROM scans WHERE id = ?", &[&id])
            .into_iter()
            .next()
            .map(Self::scan_row)
    }

    pub fn files(&self, id: i64) -> Vec<Value> {
        self.query(
            "SELECT f.*, x.features, x.contributions, x.indicators FROM files f
             LEFT JOIN features x ON x.file_id = f.id WHERE f.scan_id = ?
             ORDER BY f.ai_probability DESC, f.path",
            &[&id],
        )
        .into_iter()
        .map(|mut d| {
            for k in ["features", "contributions", "indicators"] {
                d[k] = d[k]
                    .as_str()
                    .and_then(|s| serde_json::from_str(s).ok())
                    .unwrap_or(json!({}));
            }
            d
        })
        .collect()
    }

    pub fn verdicts(&self, id: i64) -> Vec<Value> {
        self.query(
            "SELECT v.*, f.path FROM verdicts v LEFT JOIN files f ON f.id = v.file_id
             WHERE v.scan_id = ? ORDER BY v.level DESC, v.ai_probability DESC",
            &[&id],
        )
    }

    pub fn file_history(&self, repo: &str, path: &str) -> Vec<Value> {
        self.query(
            "SELECT s.id AS scan_id, s.finished_at, s.mode, f.ai_probability, f.content_sha256
             FROM files f JOIN scans s ON s.id = f.scan_id
             WHERE (s.repo_path = ? OR s.source = ?) AND f.path = ? ORDER BY s.id",
            &[&repo, &repo, &path],
        )
    }
}

fn expand_user(p: &Path) -> PathBuf {
    let s = p.to_string_lossy();
    if let Some(rest) = s.strip_prefix("~/").or_else(|| s.strip_prefix("~\\")) {
        let home = std::env::var_os("HOME")
            .or_else(|| std::env::var_os("USERPROFILE"))
            .map(PathBuf::from)
            .unwrap_or_default();
        return home.join(rest);
    }
    p.to_path_buf()
}
