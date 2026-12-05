//! Port of tests/test_cli_agent_scan.py (`aicd agent-scan`; the old `cli_agent_scan.main`).
use assert_cmd::Command;
use std::path::Path;

fn init_repo(dir: &Path) {
    for args in [
        vec!["init", "-q"],
        vec!["config", "user.email", "test@example.com"],
        vec!["config", "user.name", "Test"],
        vec!["add", "-A"],
        vec!["commit", "-q", "-m", "initial commit"],
    ] {
        assert!(
            std::process::Command::new("git")
                .args(&args)
                .current_dir(dir)
                .status()
                .unwrap()
                .success()
        );
    }
}

fn mk_repo(tmp: &Path) -> std::path::PathBuf {
    let repo = tmp.join("repo");
    std::fs::create_dir(&repo).unwrap();
    std::fs::write(repo.join("app.py"), "def add(a, b):\n    return a + b\n").unwrap();
    init_repo(&repo);
    repo
}

fn aicd() -> Command {
    Command::cargo_bin("aicd").unwrap()
}

#[test]
fn test_cli_writes_findings_files() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = mk_repo(tmp.path());
    aicd()
        .args(["agent-scan", repo.to_str().unwrap(), "--quiet"])
        .assert()
        .code(0);
    assert!(repo.join("AI_SCAN_FINDINGS.md").exists());
    assert!(repo.join("ai_scan_findings.json").exists());
}

#[test]
fn test_cli_respects_output_directory_override() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = mk_repo(tmp.path());
    let out = tmp.path().join("scan-output");
    aicd()
        .args([
            "agent-scan",
            repo.to_str().unwrap(),
            "--output",
            out.to_str().unwrap(),
            "--quiet",
        ])
        .assert()
        .code(0);
    assert!(out.join("AI_SCAN_FINDINGS.md").exists());
    assert!(!repo.join("AI_SCAN_FINDINGS.md").exists());
}

#[test]
fn test_cli_handles_nonexistent_path_gracefully() {
    let tmp = tempfile::tempdir().unwrap();
    let missing = tmp.path().join("does_not_exist");
    let out = aicd()
        .args(["agent-scan", missing.to_str().unwrap(), "--quiet"])
        .output()
        .unwrap();
    let code = out.status.code();
    assert!(
        code.is_some() && code != Some(0),
        "expected clean non-zero exit, got {code:?}"
    );
    // 101 would mean an uncaught panic (the Rust analogue of a raw traceback).
    assert_ne!(code, Some(101));
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(text.contains("Error:"), "output: {text}");
}
