//! Port of tests/test_incremental.py (incremental scan cache keyed by content hash + config fingerprint, #8).

use aicd::aggregator::FileScore;
use aicd::cache::{KeyParts, analysis_key, score_from_value, score_to_value};
use assert_cmd::Command;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// Fixture `repo`: a copy of examples/*.py in a temp dir.
fn make_repo(tmp: &Path) -> PathBuf {
    let r = tmp.join("repo");
    std::fs::create_dir(&r).unwrap();
    for e in std::fs::read_dir(root().join("examples"))
        .unwrap()
        .flatten()
    {
        if e.path().extension().is_some_and(|x| x == "py") {
            std::fs::copy(e.path(), r.join(e.file_name())).unwrap();
        }
    }
    r
}

/// Returns (report json, stderr log).
fn scan(tmp: &Path, repo: &Path, extra: &[&std::ffi::OsStr]) -> (Value, String) {
    let out = tmp.join("out");
    let res = Command::cargo_bin("aicd")
        .unwrap()
        .arg("scan")
        .arg(repo)
        .args(["--mode", "basic", "-q", "-f", "json", "-o"])
        .arg(&out)
        .args(["--incremental", "--store"])
        .arg(tmp.join("cache.db"))
        .args(extra)
        .output()
        .unwrap();
    let log = String::from_utf8_lossy(&res.stderr).into_owned();
    assert_eq!(
        res.status.code(),
        Some(0),
        "{}{}",
        String::from_utf8_lossy(&res.stdout),
        log
    );
    let report = serde_json::from_str(
        &std::fs::read_to_string(out.join("ai_detection_report_enhanced.json")).unwrap(),
    )
    .unwrap();
    (report, log)
}

fn scores(report: &Value) -> Vec<(String, f64)> {
    let mut v: Vec<(String, f64)> = report["file_details"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| {
            (
                f["path"].as_str().unwrap().to_string(),
                f["ai_probability"].as_f64().unwrap(),
            )
        })
        .collect();
    v.sort_by(|a, b| a.0.cmp(&b.0));
    v
}

#[test]
fn test_unchanged_rescan_recomputes_nothing_and_matches() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = make_repo(tmp.path());
    let (first, _) = scan(tmp.path(), &repo, &[]);
    assert!(first["cache"]["recomputed"] == 3 && first["cache"]["cached"] == 0);
    let (second, log2) = scan(tmp.path(), &repo, &[]);
    assert!(second["cache"]["recomputed"] == 0 && second["cache"]["cached"] == 3);
    assert!(
        log2.contains("Incremental: 0 recomputed, 3 from cache"),
        "{log2}"
    ); // logged
    assert_eq!(scores(&second), scores(&first));
    assert_eq!(
        second["summary"]["ai_probability"],
        first["summary"]["ai_probability"]
    );
    assert_eq!(second["file_details"], first["file_details"]);
}

#[test]
fn test_touching_one_file_recomputes_only_that_path() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = make_repo(tmp.path());
    scan(tmp.path(), &repo, &[]);
    use std::io::Write;
    let mut fh = std::fs::OpenOptions::new()
        .append(true)
        .open(repo.join("demo.py"))
        .unwrap();
    fh.write_all(b"\n# edited\n").unwrap();
    drop(fh);
    let (report, _) = scan(tmp.path(), &repo, &[]);
    assert_eq!(report["cache"]["recomputed_paths"], json!(["demo.py"]));
    assert_eq!(report["cache"]["cached"], json!(2));
}

#[test]
fn test_rename_is_a_cache_hit() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = make_repo(tmp.path());
    scan(tmp.path(), &repo, &[]);
    std::fs::rename(repo.join("demo.py"), repo.join("renamed_demo.py")).unwrap();
    let (report, _) = scan(tmp.path(), &repo, &[]);
    assert_eq!(report["cache"]["recomputed"], json!(0));
    assert!(scores(&report).iter().any(|(p, _)| p == "renamed_demo.py"));
}

#[test]
fn test_config_weight_change_invalidates_cache() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = make_repo(tmp.path());
    scan(tmp.path(), &repo, &[]);
    let mut cfg: serde_yaml::Value = serde_yaml::from_str(aicd::config::PACKAGED_DEFAULT).unwrap();
    cfg["scoring"]["weights"]["stylometry"] = serde_yaml::to_value(0.9).unwrap();
    let changed = tmp.path().join("changed.yaml");
    std::fs::write(&changed, serde_yaml::to_string(&cfg).unwrap()).unwrap();
    let args: [&std::ffi::OsStr; 2] = ["--config".as_ref(), changed.as_os_str()];
    let (report, _) = scan(tmp.path(), &repo, &args);
    assert!(report["cache"]["recomputed"] == 3 && report["cache"]["cached"] == 0);
    let (again, _) = scan(tmp.path(), &repo, &args);
    assert_eq!(again["cache"]["recomputed"], json!(0)); // the new config has its own cache entries
    let (back, _) = scan(tmp.path(), &repo, &[]);
    assert_eq!(back["cache"]["recomputed"], json!(0)); // and the original config's entries are still valid
}

#[test]
fn test_force_full_recomputes_and_requires_incremental() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = make_repo(tmp.path());
    scan(tmp.path(), &repo, &[]);
    let (report, log) = scan(tmp.path(), &repo, &["--force-full".as_ref()]);
    assert_eq!(report["cache"]["recomputed"], json!(3));
    assert!(log.contains("(--force-full)"), "{log}");
    let bad = Command::cargo_bin("aicd")
        .unwrap()
        .arg("scan")
        .arg(&repo)
        .args(["-q", "--force-full", "-o"])
        .arg(tmp.path().join("o"))
        .output()
        .unwrap();
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&bad.stdout),
        String::from_utf8_lossy(&bad.stderr)
    );
    assert_eq!(bad.status.code(), Some(2));
    assert!(text.contains("--incremental"), "{text}");
}

#[test]
fn test_non_incremental_scan_has_cache_disabled() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = make_repo(tmp.path());
    let out = tmp.path().join("plain");
    Command::cargo_bin("aicd")
        .unwrap()
        .arg("scan")
        .arg(&repo)
        .args(["--mode", "basic", "-q", "-f", "json", "-o"])
        .arg(&out)
        .assert()
        .code(0);
    let r: Value = serde_json::from_str(
        &std::fs::read_to_string(out.join("ai_detection_report_enhanced.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(r["cache"], json!({"enabled": false}));
}

fn parts<'a>() -> KeyParts<'a> {
    KeyParts {
        detector_version: "0.3.0",
        config_fingerprint: "abc",
        use_ml: true,
        use_explanations: false,
        embedder: "hash",
        explainer: "template",
        feature_dim: 23,
        parsers: Value::Null,
    }
}

#[test]
fn test_analysis_key_covers_detector_config_phases_and_model() {
    let k = analysis_key(&parts());
    assert_eq!(k, analysis_key(&parts()));
    let changes: Vec<(&str, KeyParts)> = vec![
        (
            "detector_version",
            KeyParts {
                detector_version: "0.4.0",
                ..parts()
            },
        ),
        (
            "config_fingerprint",
            KeyParts {
                config_fingerprint: "abd",
                ..parts()
            },
        ),
        (
            "use_ml",
            KeyParts {
                use_ml: false,
                ..parts()
            },
        ),
        (
            "use_explanations",
            KeyParts {
                use_explanations: true,
                ..parts()
            },
        ),
        (
            "embedder",
            KeyParts {
                embedder: "mlx",
                ..parts()
            },
        ),
        (
            "feature_dim",
            KeyParts {
                feature_dim: 24,
                ..parts()
            },
        ),
    ];
    for (name, p) in &changes {
        assert_ne!(analysis_key(p), k, "{name}");
    }
    // explainer is irrelevant when explanations are off
    assert_eq!(
        analysis_key(&KeyParts {
            explainer: "qwen",
            ..parts()
        }),
        k
    );
    // grammar install changes results
    assert_ne!(
        analysis_key(&KeyParts {
            parsers: json!({"backend": "auto", "go": true}),
            ..parts()
        }),
        analysis_key(&KeyParts {
            parsers: json!({"backend": "auto", "go": false}),
            ..parts()
        })
    );
}

/// The second half of the Python test hashes the ML model file (`ml_model_path=`) into the key.
/// The Rust `KeyParts` has no such field (the key's `model` slot is always null and `aicd scan`
/// has no `--model` option), so the model-file sensitivity is not portable.
#[test]
#[ignore = "NOT ported: analysis_key has no ml_model_path input in the Rust port (key 'model' is always null)"]
fn test_analysis_key_changes_when_model_file_changes() {}

#[test]
fn test_score_round_trip_keeps_fields_and_extras() {
    let fs = FileScore {
        file_path: "a.py".into(),
        ai_probability: 0.5,
        stylometry_score: 0.4,
        structural_score: 0.3,
        feature_explanations: vec![("generic_naming".into(), 0.6)],
        parse_failed: false,
        explanation: Some("why".into()),
        language: Some("python".into()),
        features: Some(json!({"stylometry": {}})),
        ml_used: false,
        ..Default::default()
    };
    let round: Value =
        serde_json::from_str(&serde_json::to_string(&score_to_value(&fs)).unwrap()).unwrap();
    let back = score_from_value(&round, "b/a.py", "sha");
    assert!(back.file_path == "b/a.py" && back.content_sha256.as_deref() == Some("sha"));
    assert_eq!(
        (
            back.ai_probability,
            back.feature_explanations,
            back.explanation,
            back.language
        ),
        (
            0.5,
            vec![("generic_naming".to_string(), 0.6)],
            Some("why".to_string()),
            Some("python".to_string())
        )
    );
}
