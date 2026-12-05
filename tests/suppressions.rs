//! Port of tests/test_suppressions.py (`.aicdignore`: parsing, glob semantics, scan wiring).
use aicd::filter::FileFilter;
use aicd::suppress::{Suppressions, parse_rules};
use assert_cmd::Command;
use serde_json::Value;
use std::path::{Path, PathBuf};

fn sup(text: &str) -> Suppressions {
    Suppressions {
        rules: parse_rules(text).unwrap(),
        source: None,
    }
}

fn examples() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("examples")
}

#[test]
fn test_parse_rationale_comments_and_negation() {
    let rules = parse_rules("# header\n\nthird_party/   # vendored, reviewed upstream\n**/*_pb2.py #protoc\n!keep/me.py\n\\#literal.py\n").unwrap();
    let got: Vec<(&str, &str, bool)> = rules
        .iter()
        .map(|r| (r.pattern.as_str(), r.rationale.as_str(), r.negate))
        .collect();
    assert_eq!(
        got,
        vec![
            ("third_party/", "vendored, reviewed upstream", false),
            ("**/*_pb2.py", "protoc", false),
            ("keep/me.py", "", true),
            ("#literal.py", "", false),
        ]
    );
    assert_eq!(rules[0].line, 3);
}

#[test]
fn test_glob_semantics() {
    let cases: &[(&str, &str, bool)] = &[
        ("third_party/", "third_party/lib/x.py", true),
        ("third_party/", "src/third_party/x.py", true), // unanchored dir name
        ("third_party/", "third_party.py", false),      // dir-only
        ("/third_party/", "src/third_party/x.py", false), // anchored
        ("vendor", "a/vendor/b.py", true),
        ("*.gen.py", "deep/er/m.gen.py", true),
        ("*.gen.py", "m.py", false),
        ("build/generated/*.rs", "build/generated/a.rs", true),
        ("build/generated/*.rs", "build/generated/sub/a.rs", false), // * stays in segment
        ("build/**/*.rs", "build/generated/sub/a.rs", true),
        ("**/*_pb2.py", "x_pb2.py", true),
        ("**/*_pb2.py", "proto/x_pb2.py", true),
        ("src/**", "src/a/b.py", true),
        ("file?.py", "file1.py", true),
        ("file[!0-9].py", "file1.py", false),
        ("file[!0-9].py", "filex.py", true),
    ];
    for (pattern, path, expected) in cases {
        assert_eq!(
            sup(pattern).match_path(path).is_some(),
            *expected,
            "pattern {pattern:?} path {path:?}"
        );
    }
}

#[test]
fn test_last_match_wins_negation() {
    let s = sup("gen/\n!gen/keep.py\n");
    assert_eq!(s.match_path("gen/a.py").unwrap().pattern, "gen/");
    assert!(s.match_path("gen/keep.py").is_none());
}

fn make_repo(tmp: &Path) -> PathBuf {
    let root = tmp.join("repo");
    std::fs::create_dir_all(root.join("third_party/lib")).unwrap();
    std::fs::copy(
        examples().join("sample_human_code.py"),
        root.join("main.py"),
    )
    .unwrap();
    std::fs::copy(
        examples().join("sample_ai_code.py"),
        root.join("third_party/lib/vendored.py"),
    )
    .unwrap();
    std::fs::copy(
        examples().join("sample_ai_code.py"),
        root.join("api_pb2.py"),
    )
    .unwrap();
    std::fs::write(
        root.join(".aicdignore"),
        "third_party/   # vendored deps\n*_pb2.py       # protoc output\n",
    )
    .unwrap();
    root
}

#[test]
fn test_file_filter_skips_and_records() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = make_repo(tmp.path());
    let mut ff = FileFilter::new(vec![".py".into()], vec![".git".into()], 1.0);
    let files = ff.scan_directory(&repo).unwrap();
    let rels: Vec<&str> = files.iter().map(|f| f.relative_path.as_str()).collect();
    assert_eq!(rels, vec!["main.py"]);
    let d = ff.last_suppressed.to_value();
    assert_eq!(d["count"], 2);
    assert_eq!(
        d["paths"],
        serde_json::json!(["api_pb2.py", "third_party/lib/vendored.py"])
    );
    let mut rules: Vec<(String, u64, String)> = d["rules"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            (
                r["pattern"].as_str().unwrap().into(),
                r["count"].as_u64().unwrap(),
                r["rationale"].as_str().unwrap().into(),
            )
        })
        .collect();
    rules.sort();
    assert_eq!(
        rules,
        vec![
            ("*_pb2.py".into(), 1, "protoc output".into()),
            ("third_party/".into(), 1, "vendored deps".into())
        ]
    );
    assert!(d["source"].as_str().unwrap().ends_with(".aicdignore"));

    ff.use_suppressions = false;
    assert_eq!(ff.scan_directory(&repo).unwrap().len(), 3);
    assert_eq!(ff.last_suppressed.to_value()["count"], 0);
}

fn scan_json(target: &Path, out: &Path, extra: &[&str]) -> (i32, Value) {
    let o = Command::cargo_bin("aicd")
        .unwrap()
        .args([
            "scan",
            target.to_str().unwrap(),
            "-f",
            "json",
            "-q",
            "-o",
            out.to_str().unwrap(),
            "--mode",
            "basic",
        ])
        .args(extra)
        .output()
        .unwrap();
    let code = o.status.code().unwrap();
    assert!(
        [0, 1, 2].contains(&code),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    let report = std::fs::read_dir(out)
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| p.extension().is_some_and(|x| x == "json"))
        .expect("json report");
    (
        code,
        serde_json::from_str(&std::fs::read_to_string(report).unwrap()).unwrap(),
    )
}

// Python parametrized over [cli.main (deprecated basic CLI), cli_enhanced.main]; only the
// unified `aicd scan --mode basic` exists in the Rust port.
#[test]
fn test_gate_equals_scan_without_suppressed_files_scan() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = make_repo(tmp.path());
    let reference = tmp.path().join("ref");
    std::fs::create_dir(&reference).unwrap();
    std::fs::copy(repo.join("main.py"), reference.join("main.py")).unwrap();
    let (code_ref, rep_ref) = scan_json(&reference, &tmp.path().join("o_ref"), &[]);
    let (code, rep) = scan_json(&repo, &tmp.path().join("o"), &[]);

    assert_eq!(code, code_ref);
    assert_eq!(
        rep["summary"]["ai_probability"],
        rep_ref["summary"]["ai_probability"]
    );
    assert_eq!(rep["statistics"]["total_files"], 1);
    assert_eq!(rep["suppressed"]["count"], 2);
    assert_eq!(rep_ref["suppressed"]["count"], 0);
    let mut listed: Vec<String> = vec![];
    if let Some(a) = rep["file_details"].as_array() {
        listed.extend(
            a.iter()
                .map(|d| d["path"].as_str().unwrap_or("").to_string()),
        );
    }
    if let Some(a) = rep["top_suspicious_files"].as_array() {
        listed.extend(a.iter().map(|d| {
            d.as_str()
                .map(str::to_string)
                .unwrap_or_else(|| d.to_string())
        }));
    }
    assert!(
        !listed
            .iter()
            .any(|p| p.contains("third_party") || p.contains("_pb2"))
    );

    let (_, rep_all) = scan_json(&repo, &tmp.path().join("o_all"), &["--no-suppressions"]);
    assert_eq!(rep_all["statistics"]["total_files"], 3);
    assert_eq!(rep_all["suppressed"]["count"], 0);
}

#[test]
#[ignore = "NOT ported: parametrization over the deprecated basic console script `cli.main` (aliases not ported)"]
fn test_gate_equals_scan_without_suppressed_files_basic_cli() {}

#[test]
fn test_explicit_suppressions_file_and_all_suppressed() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = make_repo(tmp.path());
    let rules = tmp.path().join("ci.aicdignore");
    std::fs::write(&rules, "*.py  # everything\n").unwrap();
    let (code, rep) = scan_json(
        &repo,
        &tmp.path().join("o"),
        &["--suppressions", rules.to_str().unwrap()],
    );
    assert_eq!(code, 0);
    assert_eq!(rep["suppressed"]["count"], 3);
    assert_eq!(rep["statistics"]["total_files"], 0);
}

#[test]
fn test_agent_scan_reports_suppressed() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = make_repo(tmp.path());
    let out = tmp.path().join("findings");
    Command::cargo_bin("aicd")
        .unwrap()
        .args([
            "agent-scan",
            repo.to_str().unwrap(),
            "-o",
            out.to_str().unwrap(),
            "-q",
        ])
        .assert()
        .code(0);
    let payload: Value =
        serde_json::from_str(&std::fs::read_to_string(out.join("ai_scan_findings.json")).unwrap())
            .unwrap();
    assert_eq!(payload["suppressed"]["count"], 2);
    assert!(
        !payload["findings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|f| f["file"].as_str().unwrap_or("").contains("third_party"))
    );
    assert!(
        std::fs::read_to_string(out.join("AI_SCAN_FINDINGS.md"))
            .unwrap()
            .contains("Suppressed:** 2 files")
    );
}

#[test]
fn test_missing_explicit_file_raises() {
    let tmp = tempfile::tempdir().unwrap();
    assert!(Suppressions::load(tmp.path(), Some(&tmp.path().join("nope"))).is_err());
}
