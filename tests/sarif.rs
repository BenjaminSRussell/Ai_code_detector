//! Port of tests/test_sarif.py (SARIF 2.1.0 export).
use aicd::report::findings::{Finding, ScanFindings};
use aicd::report::sarif::{FILE_RULE_ID, build_findings, probability_level};
use assert_cmd::Command;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

fn validate(doc: &Value) {
    let schema: Value = serde_json::from_str(
        &std::fs::read_to_string(root().join("tests/fixtures/sarif-schema-2.1.0.json")).unwrap(),
    )
    .unwrap();
    let v = jsonschema::draft7::new(&schema).expect("compile SARIF schema");
    let errs: Vec<String> = v
        .iter_errors(doc)
        .map(|e| format!("{e} at {}", e.instance_path))
        .collect();
    assert!(errs.is_empty(), "schema errors: {errs:?}");
    assert_eq!(doc["version"], "2.1.0");
    assert!(
        doc["$schema"]
            .as_str()
            .unwrap()
            .ends_with("sarif-2.1.0.json")
    );
}

fn make_repo(tmp: &Path) -> PathBuf {
    let r = tmp.join("fixture_repo");
    std::fs::create_dir_all(r.join("pkg")).unwrap();
    std::fs::copy(
        root().join("examples/sample_ai_code.py"),
        r.join("pkg/generated.py"),
    )
    .unwrap();
    std::fs::copy(
        root().join("examples/sample_human_code.py"),
        r.join("human.py"),
    )
    .unwrap();
    std::fs::write(
        r.join("debt.py"),
        "def f(x):\n    # TODO: handle negatives\n    return x\n",
    )
    .unwrap();
    r
}

fn aicd() -> Command {
    Command::cargo_bin("aicd").unwrap()
}

fn scan_sarif(repo: &Path, out: &Path, extra: &[&str]) -> Value {
    let o = aicd()
        .args([
            "scan",
            repo.to_str().unwrap(),
            "-f",
            "sarif",
            "-q",
            "-o",
            out.to_str().unwrap(),
        ])
        .args(extra)
        .output()
        .unwrap();
    assert!(
        [Some(0), Some(1), Some(2)].contains(&o.status.code()),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    serde_json::from_str(&std::fs::read_to_string(out.join("ai_detection_report.sarif")).unwrap())
        .unwrap()
}

fn scan_is_schema_valid(mode: &str) {
    let tmp = tempfile::tempdir().unwrap();
    let repo = make_repo(tmp.path());
    let doc = scan_sarif(
        &repo,
        &tmp.path().join("o"),
        &["--mode", mode, "--sarif-min-probability", "0"],
    );
    validate(&doc);
    let run = &doc["runs"][0];
    assert_eq!(run["tool"]["driver"]["name"], "aicd");
    let ids: Vec<&str> = run["tool"]["driver"]["rules"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, vec![FILE_RULE_ID]);
    let uris: std::collections::BTreeSet<&str> = run["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            r["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
                .as_str()
                .unwrap()
        })
        .collect();
    assert_eq!(
        uris,
        ["pkg/generated.py", "human.py", "debt.py"]
            .into_iter()
            .collect()
    ); // relative, posix, every file at min=0
    for res in run["results"].as_array().unwrap() {
        let p = res["properties"]["ai_probability"].as_f64().unwrap();
        assert_eq!(res["level"].as_str(), probability_level(p, 0.0));
        assert_eq!(
            res["locations"][0]["physicalLocation"]["artifactLocation"]["uriBaseId"],
            "%SRCROOT%"
        );
        assert!(
            res["message"]["text"]
                .as_str()
                .unwrap()
                .contains("AI probability")
        );
    }
    assert_eq!(run["properties"]["files_analyzed"], 3);
}

#[test]
fn test_scan_sarif_is_schema_valid_basic() {
    scan_is_schema_valid("basic");
}

#[test]
fn test_scan_sarif_is_schema_valid_enhanced() {
    scan_is_schema_valid("enhanced");
}

#[test]
fn test_min_probability_filters_and_fingerprints_are_stable() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = make_repo(tmp.path());
    let a = scan_sarif(
        &repo,
        &tmp.path().join("a"),
        &["--mode", "basic", "--sarif-min-probability", "0"],
    );
    let b = scan_sarif(
        &repo,
        &tmp.path().join("b"),
        &["--mode", "basic", "--sarif-min-probability", "0"],
    );
    let fp = |d: &Value| -> Vec<String> {
        let mut v: Vec<String> = d["runs"][0]["results"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                r["partialFingerprints"]["aicdFile/v1"]
                    .as_str()
                    .unwrap()
                    .to_string()
            })
            .collect();
        v.sort();
        v
    };
    assert_eq!(fp(&a), fp(&b));
    assert_eq!(
        fp(&a)
            .iter()
            .collect::<std::collections::HashSet<_>>()
            .len(),
        3
    );
    let none = scan_sarif(
        &repo,
        &tmp.path().join("c"),
        &["--mode", "basic", "--sarif-min-probability", "1.0"],
    );
    let res = none["runs"][0]["results"].as_array().unwrap();
    assert!(
        res.is_empty()
            || res
                .iter()
                .all(|r| r["properties"]["ai_probability"].as_f64().unwrap() >= 1.0)
    );
    validate(&none);
}

#[test]
fn test_probability_level_mapping() {
    let cases: [(f64, Option<&str>); 7] = [
        (0.95, Some("error")),
        (0.8, Some("error")),
        (0.79, Some("warning")),
        (0.6, Some("warning")),
        (0.59, Some("note")),
        (0.4, Some("note")),
        (0.39, None),
    ];
    for (p, level) in cases {
        assert_eq!(probability_level(p, 0.4), level, "p={p}");
    }
}

#[test]
fn test_format_all_writes_every_report() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = make_repo(tmp.path());
    let out = tmp.path().join("all");
    let o = aicd()
        .args([
            "scan",
            repo.to_str().unwrap(),
            "--mode",
            "basic",
            "-f",
            "all",
            "-q",
            "-o",
            out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!([Some(0), Some(1), Some(2)].contains(&o.status.code()));
    let names: std::collections::HashSet<String> = std::fs::read_dir(&out)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    for n in [
        "ai_detection_report_enhanced.json",
        "ai_detection_report_enhanced.md",
        "ai_detection_report.sarif",
    ] {
        assert!(names.contains(n), "missing {n}: {names:?}");
    }
}

#[test]
fn test_agent_scan_sarif() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = make_repo(tmp.path());
    let out = tmp.path().join("agent");
    aicd()
        .args([
            "agent-scan",
            repo.to_str().unwrap(),
            "-o",
            out.to_str().unwrap(),
            "-q",
            "--sarif",
        ])
        .assert()
        .code(0);
    let doc: Value =
        serde_json::from_str(&std::fs::read_to_string(out.join("ai_scan_findings.sarif")).unwrap())
            .unwrap();
    validate(&doc);
    let run = &doc["runs"][0];
    let satd: Vec<&Value> = run["results"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|x| x["ruleId"] == "aicd/agent/satd")
        .collect();
    assert!(!satd.is_empty(), "{}", run["results"]);
    let loc = &satd[0]["locations"][0]["physicalLocation"];
    assert_eq!(loc["artifactLocation"]["uri"], "debt.py");
    assert_eq!(loc["region"]["startLine"], 2);
    assert_eq!(satd[0]["level"], "note");
    let rule_ids: Vec<&str> = run["tool"]["driver"]["rules"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["id"].as_str().unwrap())
        .collect();
    for x in run["results"].as_array().unwrap() {
        assert_eq!(
            rule_ids[x["ruleIndex"].as_u64().unwrap() as usize],
            x["ruleId"].as_str().unwrap()
        );
    }
    // Without --sarif nothing extra is written.
    let out2 = tmp.path().join("agent2");
    aicd()
        .args([
            "agent-scan",
            repo.to_str().unwrap(),
            "-o",
            out2.to_str().unwrap(),
            "-q",
        ])
        .output()
        .unwrap();
    assert!(!out2.join("ai_scan_findings.sarif").exists());
}

#[test]
fn test_repo_level_findings_go_to_run_properties() {
    let findings = ScanFindings {
        repo_path: "/r".into(),
        ai_probability: 0.7,
        suppressed: json!({}),
        findings: vec![
            Finding {
                kind: "ai_attribution".into(),
                file: "(commit history)".into(),
                severity: "high".into(),
                description: "Co-authored-by bot".into(),
                line: None,
                function: None,
                evidence: json!({}),
            },
            Finding {
                kind: "performance_hotspot".into(),
                file: "a/b.py".into(),
                severity: "warning".into(),
                description: "nested loops".into(),
                line: Some(10),
                function: Some("slow".into()),
                evidence: json!({"risk": 0.8}),
            },
        ],
    };
    let doc = build_findings(&findings);
    validate(&doc);
    let run = &doc["runs"][0];
    let ids: Vec<&str> = run["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["ruleId"].as_str().unwrap())
        .collect();
    assert_eq!(ids, vec!["aicd/agent/performance_hotspot"]);
    assert_eq!(run["results"][0]["level"], "warning");
    assert_eq!(
        run["results"][0]["properties"]["evidence"],
        json!({"risk": 0.8})
    );
    assert_eq!(
        run["properties"]["repositoryFindings"][0]["type"],
        "ai_attribution"
    );
}
