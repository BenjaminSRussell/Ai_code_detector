//! Port of tests/test_aicd_cli.py (unified `aicd` CLI).
use assert_cmd::Command;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

const SUBCOMMANDS: [&str; 7] = [
    "scan",
    "agent-scan",
    "explain",
    "train",
    "gate",
    "eval",
    "history",
];

fn aicd() -> Command {
    Command::cargo_bin("aicd").unwrap()
}

fn make_repo(tmp: &Path) -> PathBuf {
    let dst = tmp.join("repo");
    std::fs::create_dir(&dst).unwrap();
    for n in ["sample_ai_code.py", "sample_human_code.py"] {
        std::fs::copy(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("examples")
                .join(n),
            dst.join(n),
        )
        .unwrap();
    }
    dst
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

#[test]
fn test_help_lists_subcommands() {
    let o = aicd().arg("--help").output().unwrap();
    assert_eq!(o.status.code(), Some(0));
    let out = String::from_utf8_lossy(&o.stdout);
    for sub in SUBCOMMANDS {
        assert!(out.contains(sub), "{sub} missing from help");
    }
}

#[test]
#[ignore = "NOT ported: compares `aicd scan` with the deprecated `cli_enhanced` console script (aliases not ported)"]
fn test_scan_matches_cli_enhanced_basic() {}

#[test]
#[ignore = "NOT ported: compares `aicd scan` with the deprecated `cli_enhanced` console script (aliases not ported)"]
fn test_scan_matches_cli_enhanced_enhanced() {}

#[test]
fn test_agent_scan() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = make_repo(tmp.path());
    let out = tmp.path().join("findings");
    aicd()
        .args(["agent-scan", s(&repo), "-o", s(&out), "-q"])
        .assert()
        .code(0);
    assert!(out.join("ai_scan_findings.json").exists());
}

#[test]
fn test_explain_json() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = make_repo(tmp.path());
    let o = aicd()
        .args([
            "explain",
            s(&repo.join("sample_ai_code.py")),
            "--json",
            "--no-ml",
        ])
        .output()
        .unwrap();
    assert_eq!(
        o.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    let data: Value = serde_json::from_slice(&o.stdout).unwrap();
    let p = data["ai_probability"].as_f64().unwrap();
    assert!((0.0..=1.0).contains(&p));
    assert!(!data["explanation"].as_str().unwrap_or("").is_empty());
}

#[test]
fn test_train_then_explain_with_model() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = make_repo(tmp.path());
    let ds = tmp.path().join("labels.jsonl");
    std::fs::write(
        &ds,
        format!(
            "{}\n{}\n",
            json!({"path": s(&repo.join("sample_ai_code.py")), "label": 1}),
            json!({"path": s(&repo.join("sample_human_code.py")), "label": 0})
        ),
    )
    .unwrap();
    let model = tmp.path().join("model.json");
    let o = aicd()
        .args(["train", s(&ds), "-o", s(&model), "--epochs", "5"])
        .output()
        .unwrap();
    assert_eq!(
        o.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    let m: Value = serde_json::from_str(&std::fs::read_to_string(&model).unwrap()).unwrap();
    assert_eq!(m["feature_dim"], 23);
    let o = aicd()
        .args([
            "explain",
            s(&repo.join("sample_ai_code.py")),
            "--model",
            s(&model),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        o.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
}

#[test]
fn test_train_rejects_bad_dataset() {
    let tmp = tempfile::tempdir().unwrap();
    let ds = tmp.path().join("bad.jsonl");
    std::fs::write(&ds, "{\"path\": \"nope.py\", \"label\": 1}\n").unwrap();
    let o = aicd()
        .args(["train", s(&ds), "-o", s(&tmp.path().join("m.json"))])
        .output()
        .unwrap();
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
    assert!(
        o.status.code() != Some(0) && text.contains("no such file"),
        "{text}"
    );
}

#[test]
#[ignore = "NOT ported: deprecated console-script alias `ai-code-detector-agent-scan` (aicd.legacy_agent_scan) and old modules"]
fn test_legacy_entrypoints_warn_and_still_work() {}

#[test]
#[ignore = "NOT ported: `python -m ai_code_detector` dispatcher (aicd.module_main) and its deprecated legacy form"]
fn test_module_main_dispatches_subcommands_and_legacy_form() {}
