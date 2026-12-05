//! Port of tests/test_store.py (SQLite scan history, #6).

use aicd::aggregator::{FileScore, RepoScore};
use aicd::store::{SCHEMA_VERSION, ScanStore, default_store};
use assert_cmd::Command;
use rusqlite::Connection;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

fn examples() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples")
}

fn repo(repo_path: &str, probs: &[(&str, f64)]) -> RepoScore {
    let files: Vec<FileScore> = probs
        .iter()
        .map(|(path, p)| FileScore {
            file_path: path.to_string(),
            ai_probability: *p,
            stylometry_score: *p,
            structural_score: *p,
            feature_explanations: vec![("generic_naming".into(), 0.5)],
            language: Some("python".into()),
            content_sha256: Some(format!("sha-{path}")),
            ml_used: false,
            features: Some(json!({"stylometry": {"generic_name_ratio": 0.5}, "structural": {}})),
            explanation: if *p > 0.7 {
                Some("looks templated".into())
            } else {
                None
            },
            ..Default::default()
        })
        .collect();
    RepoScore {
        repo_path: repo_path.into(),
        ai_probability: 0.5,
        confidence: 0.8,
        stylometry_score: 0.4,
        structural_score: 0.3,
        history_score: 0.1,
        total_files_analyzed: files.len(),
        total_lines_analyzed: 42,
        language_distribution: vec![("python".into(), 2)],
        file_scores: files,
        ..Default::default()
    }
}

#[test]
fn test_insert_and_list_by_repo() {
    let tmp = tempfile::tempdir().unwrap();
    let mut db = ScanStore::open(&tmp.path().join("scans.db")).unwrap();
    assert_eq!(db.schema_version(), SCHEMA_VERSION);
    let a1 = db
        .record(
            &repo("/r/a", &[("x.py", 0.9), ("y.py", 0.2)]),
            "/r/a",
            "basic",
            false,
            false,
            &json!({"w": 1}),
            0.6,
            None,
        )
        .unwrap();
    db.record(
        &repo("/r/b", &[("z.py", 0.3)]),
        "https://github.com/o/b",
        "enhanced",
        true,
        true,
        &json!({"w": 1}),
        0.6,
        None,
    )
    .unwrap();
    let a2 = db
        .record(
            &repo("/r/a", &[("x.py", 0.4), ("y.py", 0.2)]),
            "/r/a",
            "basic",
            false,
            false,
            &json!({"w": 2}),
            0.6,
            None,
        )
        .unwrap();
    let scans_a = db.list_scans(Some("/r/a"), 20);
    let ids: Vec<i64> = scans_a.iter().map(|s| s["id"].as_i64().unwrap()).collect();
    assert_eq!(ids, vec![a2, a1]); // newest first, history kept
    assert_ne!(
        scans_a[0]["config_fingerprint"],
        scans_a[1]["config_fingerprint"]
    );
    let by_source: Vec<Value> = db
        .list_scans(Some("https://github.com/o/b"), 20)
        .iter()
        .map(|s| s["repo_path"].clone())
        .collect();
    assert_eq!(by_source, vec![json!("/r/b")]);
    let files = db.files(a1);
    let got: Vec<(String, f64, i64, i64, i64)> = files
        .iter()
        .map(|f| {
            (
                f["path"].as_str().unwrap().to_string(),
                f["ai_probability"].as_f64().unwrap(),
                f["phase_heuristic"].as_i64().unwrap(),
                f["phase_ml"].as_i64().unwrap(),
                f["phase_explanation"].as_i64().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        got,
        vec![
            ("x.py".to_string(), 0.9, 1, 0, 1),
            ("y.py".to_string(), 0.2, 1, 0, 0)
        ]
    );
    assert_eq!(
        files[0]["features"]["stylometry"]["generic_name_ratio"],
        json!(0.5)
    );
    assert_eq!(files[0]["content_sha256"], json!("sha-x.py"));
    let v = db.verdicts(a1);
    let lp: Vec<(Value, Value)> = v
        .iter()
        .map(|x| (x["level"].clone(), x["path"].clone()))
        .collect();
    assert_eq!(
        lp,
        vec![(json!("repo"), Value::Null), (json!("file"), json!("x.py"))]
    );
    assert_eq!(v[1]["explanation"], json!("looks templated"));
    assert_eq!(v[1]["threshold"], json!(0.6));
    let hist: Vec<f64> = db
        .file_history("/r/a", "x.py")
        .iter()
        .map(|r| r["ai_probability"].as_f64().unwrap())
        .collect();
    assert_eq!(hist, vec![0.9, 0.4]);
}

#[test]
fn test_reopen_is_idempotent_and_newer_schema_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let db_path = tmp.path().join("scans.db");
    drop(ScanStore::open(&db_path).unwrap());
    drop(ScanStore::open(&db_path).unwrap()); // CREATE IF NOT EXISTS: no error, no duplicate objects
    let con = Connection::open(&db_path).unwrap();
    let mut st = con
        .prepare("SELECT name FROM sqlite_master WHERE type='table'")
        .unwrap();
    let tables: Vec<String> = st.query_map([], |r| r.get(0)).unwrap().flatten().collect();
    for t in ["scans", "files", "features", "verdicts"] {
        assert!(tables.iter().any(|x| x == t), "missing table {t}");
    }
    drop(st);
    con.execute_batch(&format!("PRAGMA user_version = {}", SCHEMA_VERSION + 1))
        .unwrap();
    drop(con);
    let err = ScanStore::open(&db_path)
        .err()
        .expect("newer schema must be refused");
    assert!(err.contains("Upgrade aicd"), "{err}");
}

fn all_file_rows(con: &Connection, where_: &str) -> Vec<String> {
    let sql = format!(
        "SELECT id||'|'||scan_id||'|'||path||'|'||COALESCE(language,'')||'|'||ai_probability||'|'||stylometry_score||'|'||structural_score||'|'||parse_failed||'|'||phase_heuristic||'|'||phase_ml||'|'||phase_explanation||'|'||COALESCE(content_sha256,'') FROM files {where_} ORDER BY id"
    );
    let mut st = con.prepare(&sql).unwrap();
    st.query_map([], |r| r.get::<_, String>(0))
        .unwrap()
        .flatten()
        .collect()
}

fn aicd() -> Command {
    Command::cargo_bin("aicd").unwrap()
}

#[test]
fn test_cli_scan_store_appends_runs_without_overwriting() {
    let tmp = tempfile::tempdir().unwrap();
    let db_path = tmp.path().join("scans.db");
    let run = |mode: &str| {
        aicd()
            .args(["scan"])
            .arg(examples())
            .args(["-q", "-f", "json", "-o"])
            .arg(tmp.path().join("out"))
            .arg("--store")
            .arg(&db_path)
            .args(["--mode", mode])
            .assert()
    };
    run("basic").success();
    let con = Connection::open(&db_path).unwrap();
    let first = all_file_rows(&con, "");
    let mut paths: Vec<String> = first
        .iter()
        .map(|r| r.split('|').nth(2).unwrap().to_string())
        .collect();
    paths.sort();
    assert_eq!(
        paths,
        ["demo.py", "sample_ai_code.py", "sample_human_code.py"]
    );
    run("enhanced").success();
    let n: i64 = con
        .query_row("SELECT COUNT(*) FROM scans", [], |r| r.get(0))
        .unwrap();
    assert_eq!(n, 2);
    assert_eq!(all_file_rows(&con, "WHERE scan_id = 1"), first);
    let mut st = con
        .prepare("SELECT DISTINCT scan_id, phase_ml FROM files ORDER BY scan_id")
        .unwrap();
    let phases: Vec<(i64, i64)> = st
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
        .unwrap()
        .flatten()
        .collect();
    assert_eq!(phases, vec![(1, 0), (2, 1)]);
    let mut st = con.prepare("SELECT content_sha256 FROM files").unwrap();
    assert!(
        st.query_map([], |r| r.get::<_, String>(0))
            .unwrap()
            .flatten()
            .all(|s| s.len() == 64)
    );
    let mut st = con.prepare("SELECT DISTINCT source FROM scans").unwrap();
    let src: Vec<String> = st.query_map([], |r| r.get(0)).unwrap().flatten().collect();
    assert_eq!(
        src,
        vec![aicd::git::resolve(&examples()).display().to_string()]
    );

    let h = aicd()
        .args(["history", "--store"])
        .arg(&db_path)
        .arg("--repo")
        .arg(examples())
        .arg("--json")
        .assert()
        .success();
    let scans: Value = serde_json::from_slice(&h.get_output().stdout).unwrap();
    let modes: Vec<&str> = scans
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["mode"].as_str().unwrap())
        .collect();
    assert_eq!(modes, ["enhanced", "basic"]);
    let one = aicd()
        .args(["history", "--store"])
        .arg(&db_path)
        .args(["--scan", "1"])
        .assert()
        .success();
    let out = String::from_utf8_lossy(&one.get_output().stdout).into_owned();
    assert!(
        out.contains("sample_ai_code.py") && out.contains("[H  ]"),
        "{out}"
    );
    let missing = aicd()
        .args(["history", "--store"])
        .arg(tmp.path().join("nope.db"))
        .assert()
        .code(1);
    let o = missing.get_output();
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
    assert!(text.contains("no scan store"), "{text}");
}

/// Python inspects click's option metadata (`flag_value`); the Rust equivalent is behavioural:
/// a bare `--store` writes to `default_store()` under `$XDG_CACHE_HOME`.
#[test]
fn test_bare_store_flag_defaults_to_cache_path() {
    let ds = default_store();
    assert_eq!(ds.file_name().unwrap(), "scans.db");
    assert_eq!(
        ds.parent().unwrap().file_name().unwrap(),
        "ai_code_detector"
    );

    let tmp = tempfile::tempdir().unwrap();
    let src = tmp.path().join("src");
    std::fs::create_dir(&src).unwrap();
    std::fs::copy(examples().join("demo.py"), src.join("demo.py")).unwrap();
    let cache = tmp.path().join("cache");
    let _ = aicd()
        .env("XDG_CACHE_HOME", &cache)
        .args(["scan"])
        .arg(&src)
        .args(["--mode", "basic", "-q", "-f", "json", "-o"])
        .arg(tmp.path().join("out"))
        .arg("--store")
        .assert();
    let expected: &Path = &cache.join("ai_code_detector").join("scans.db");
    assert!(
        expected.is_file(),
        "bare --store should create {}",
        expected.display()
    );
    // And without --store nothing is written there (default is None).
    let cache2 = tmp.path().join("cache2");
    let _ = aicd()
        .env("XDG_CACHE_HOME", &cache2)
        .args(["scan"])
        .arg(&src)
        .args(["--mode", "basic", "-q", "-f", "json", "-o"])
        .arg(tmp.path().join("out2"))
        .assert();
    assert!(!cache2.join("ai_code_detector").join("scans.db").exists());
}
