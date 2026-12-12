//! Port of tests/test_regression_fixture.py (regression fixture for the v1 goal, issue #31).
//!
//! Pins the `basic` score of every file in datasets/manifest.yaml to datasets/expected_scores.json
//! and asserts every AI file scores above every human file. Never edit the expected values by hand
//! to make a failing test pass.

use aicd::eval::{load_manifest, roc_auc, score_files};
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn load_expected() -> Value {
    let data: Value = serde_json::from_str(
        &std::fs::read_to_string(root().join("datasets/expected_scores.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(data["manifest"], "datasets/manifest.yaml");
    assert!(data["manifest_version"] == 1 && data["scorer"] == "basic");
    data
}

#[test]
fn test_fixture_scores_match_recorded_baseline() {
    let data = load_expected();
    let entries = load_manifest(&root().join("datasets/manifest.yaml")).unwrap();
    let expected: std::collections::BTreeMap<String, &Value> = data["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| (f["path"].as_str().unwrap().to_string(), f))
        .collect();
    // The fixture set itself must not drift: every manifest entry recorded, no stale entries left behind.
    let want_keys: BTreeSet<&String> = expected.keys().collect();
    let have: Vec<String> = entries.iter().map(|e| e.rel.clone()).collect();
    let have_keys: BTreeSet<&String> = have.iter().collect();
    assert_eq!(
        want_keys, have_keys,
        "datasets/expected_scores.json is out of sync with datasets/manifest.yaml; re-run the eval harness and refresh it"
    );
    for e in &entries {
        let label = if e.label == 1 { "ai" } else { "human" };
        assert_eq!(expected[&e.rel]["label"], label, "{}", e.rel);
    }

    let paths: Vec<&Path> = entries.iter().map(|e| e.path.as_path()).collect();
    let scores = score_files(&paths, false, None, None).unwrap();
    let tolerance = data["tolerance"].as_f64().unwrap();
    for (e, actual) in entries.iter().zip(&scores) {
        let want = expected[&e.rel]["expected"].as_f64().unwrap();
        assert!(
            (actual - want).abs() <= tolerance,
            "{}: basic score {actual:.4} drifted from recorded {want:.4} (tolerance {tolerance}); if the scoring change was intentional, re-run the eval harness and refresh datasets/expected_scores.json",
            e.rel
        );
    }

    let ai: Vec<f64> = entries
        .iter()
        .zip(&scores)
        .filter(|(e, _)| e.label == 1)
        .map(|(_, s)| *s)
        .collect();
    let human: Vec<f64> = entries
        .iter()
        .zip(&scores)
        .filter(|(e, _)| e.label == 0)
        .map(|(_, s)| *s)
        .collect();
    let min_ai = ai.iter().cloned().fold(f64::INFINITY, f64::min);
    let max_human = human.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    assert!(
        min_ai > max_human,
        "AI/human ordering broke: lowest AI score {min_ai:.4} is not above highest human score {max_human:.4}"
    );
    let labels: Vec<i32> = entries.iter().map(|e| e.label).collect();
    assert_eq!(roc_auc(&labels, &scores), Some(1.0));
}
