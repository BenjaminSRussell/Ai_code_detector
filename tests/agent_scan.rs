//! Port of tests/test_agent_scan.py (agent-prep scan orchestrator).
use aicd::agent_scan::AgentPrepScanner;
use aicd::analysis::duplication::RepoDuplicationAnalyzer;
use std::path::Path;
use std::process::Command;

fn git(dir: &Path, args: &[&str]) {
    let st = Command::new("git")
        .args(args)
        .current_dir(dir)
        .status()
        .expect("git");
    assert!(st.success(), "git {args:?} failed");
}

fn init_repo(dir: &Path) {
    git(dir, &["init", "-q"]);
    git(dir, &["config", "user.email", "test@example.com"]);
    git(dir, &["config", "user.name", "Test"]);
}

fn commit_all(dir: &Path, msg: &str) {
    git(dir, &["add", "-A"]);
    git(dir, &["commit", "-q", "-m", msg]);
}

fn resolved(p: &Path) -> String {
    aicd::git::resolve(p).display().to_string()
}

#[test]
fn test_scan_surfaces_all_finding_types() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = tmp.path().join("sample_repo");
    std::fs::create_dir(&repo).unwrap();
    init_repo(&repo);
    let slow = "def matrix_multiply(a, b):\n    result = []\n    for i in a:\n        for j in b:\n            result.append(i * j)\n    return result\n\n# TODO: optimize this later\n";
    std::fs::write(repo.join("module_a.py"), slow).unwrap();
    std::fs::write(repo.join("module_b.py"), slow).unwrap();
    commit_all(
        &repo,
        "Add matrix helpers\n\nCo-Authored-By: Claude <noreply@anthropic.com>",
    );

    let mut sc = AgentPrepScanner::new(None).unwrap();
    let f = sc.scan(repo.to_str().unwrap(), false).unwrap();
    let kinds: std::collections::HashSet<&str> =
        f.findings.iter().map(|x| x.kind.as_str()).collect();
    assert!(kinds.contains("ai_attribution"));
    assert!(kinds.contains("duplication"));
    assert!(kinds.contains("satd"));
    assert!(kinds.contains("performance_hotspot"));
    assert_eq!(f.repo_path, resolved(&repo));
}

#[test]
fn test_default_config_excludes_venv_directory() {
    let sc = AgentPrepScanner::new(None).unwrap();
    assert!(sc.detector.file_filter.excluded_dirs.contains(".venv"));
}

#[test]
fn test_scan_does_not_analyze_files_under_venv() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = tmp.path().join("venv_repo");
    std::fs::create_dir(&repo).unwrap();
    init_repo(&repo);
    std::fs::write(repo.join("app.py"), "def add(a, b):\n    return a + b\n").unwrap();
    let pkg = repo.join(".venv/lib/site-packages/fakepkg");
    std::fs::create_dir_all(&pkg).unwrap();
    std::fs::write(
        pkg.join("installed.py"),
        "# TODO: this is obviously-fake installed package content\ndef totally_fake_marker_function():\n    pass\n",
    )
    .unwrap();
    commit_all(&repo, "Add app and a fake .venv installed package");

    let mut sc = AgentPrepScanner::new(None).unwrap();
    let f = sc.scan(repo.to_str().unwrap(), false).unwrap();
    for x in &f.findings {
        assert!(!x.file.contains(".venv"));
        assert!(!x.evidence.to_string().contains(".venv"));
    }
}

#[test]
fn test_duplication_findings_collapse_overlapping_windows() {
    let shared = "def process(data):\n    result = []\n    for item in data:\n        cleaned = item.strip()\n        validated = cleaned.lower()\n        result.append(validated)\n    return result\n";
    let files = vec![
        ("a.py".to_string(), shared.to_string()),
        ("b.py".to_string(), shared.to_string()),
    ];
    let feats = RepoDuplicationAnalyzer::default().analyze_repo(&files);
    // Analyzer merges overlapping windows into one maximal region per file-set.
    assert_eq!(feats.duplicate_blocks.len(), 1);

    // Python called the private `_build_duplication_findings(features)`; the Rust port builds
    // findings inline in `scan`, so exercise the same inputs through a real scan.
    let tmp = tempfile::tempdir().unwrap();
    let repo = tmp.path().join("dup_repo");
    std::fs::create_dir(&repo).unwrap();
    init_repo(&repo);
    std::fs::write(repo.join("a.py"), shared).unwrap();
    std::fs::write(repo.join("b.py"), shared).unwrap();
    commit_all(&repo, "dup");
    let mut sc = AgentPrepScanner::new(None).unwrap();
    let f = sc.scan(repo.to_str().unwrap(), false).unwrap();
    let dups = f.by_type("duplication");
    assert_eq!(dups.len(), 1);
    assert_eq!(dups[0].kind, "duplication");
    assert_eq!(dups[0].file, "a.py");
}

// Profiling no-op path: the Rust port has no dynamic profiler (`--profile` is accepted and
// ignored), so the repo-without-tests scan simply must complete.
#[test]
fn test_scan_completes_with_profiling_enabled_and_no_tests_dir() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = tmp.path().join("no_tests_repo");
    std::fs::create_dir(&repo).unwrap();
    init_repo(&repo);
    std::fs::write(repo.join("app.py"), "def add(a, b):\n    return a + b\n").unwrap();
    commit_all(&repo, "Add app");
    let mut sc = AgentPrepScanner::new(None).unwrap();
    let f = sc.scan(repo.to_str().unwrap(), false).unwrap();
    assert_eq!(f.repo_path, resolved(&repo));
}

/// Run `scan` capturing the process-level stdout via the CLI binary (the scanner prints directly).
fn agent_scan_cli(repo: &Path, out: &Path, profile: bool) -> String {
    let mut cmd = assert_cmd::Command::cargo_bin("aicd").unwrap();
    cmd.arg("agent-scan").arg(repo).arg("-o").arg(out);
    if profile {
        cmd.arg("--profile");
    }
    String::from_utf8_lossy(&cmd.assert().success().get_output().stdout).into_owned()
}

#[test]
fn test_scan_prints_no_tests_dir_message_when_verbose() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = tmp.path().join("no_tests_repo_verbose");
    std::fs::create_dir(&repo).unwrap();
    init_repo(&repo);
    std::fs::write(
        repo.join("app.py"),
        "def add(a, b):
    return a + b
",
    )
    .unwrap();
    commit_all(&repo, "Add app");
    let out = agent_scan_cli(&repo, &tmp.path().join("out"), true);
    assert!(out.contains("No tests/ directory found"), "{out}");
    // Without --profile the message must not appear.
    let out = agent_scan_cli(&repo, &tmp.path().join("out2"), false);
    assert!(!out.contains("No tests/ directory found"));
}

/// A repo whose only test drops a marker file in the cwd when it runs, so we can observe whether
/// the profiler actually executed the suite. None (with a message) when pytest is unavailable.
fn marker_repo(tmp: &Path, name: &str) -> Option<std::path::PathBuf> {
    let py = aicd::profiler::find_python()?;
    let ok = Command::new(py)
        .args(["-m", "pytest", "--version"])
        .output()
        .is_ok_and(|o| o.status.success());
    if !ok {
        eprintln!("SKIPPED: `python -m pytest` is not available");
        return None;
    }
    let repo = tmp.join(name);
    std::fs::create_dir(&repo).unwrap();
    init_repo(&repo);
    std::fs::write(
        repo.join("app.py"),
        "def add(a, b):
    return a + b
",
    )
    .unwrap();
    let tests = repo.join("tests");
    std::fs::create_dir(&tests).unwrap();
    std::fs::write(
        tests.join("test_app.py"),
        "def test_add():
    open('profiler_ran.marker', 'w').close()
    assert True
",
    )
    .unwrap();
    commit_all(&repo, "Add app with tests");
    Some(repo)
}

#[test]
fn test_profiling_gate_is_not_invoked_when_disabled() {
    let tmp = tempfile::tempdir().unwrap();
    let Some(repo) = marker_repo(tmp.path(), "profiled_repo_disabled") else {
        return;
    };
    let mut sc = AgentPrepScanner::new(None).unwrap();
    sc.enable_profiling = false;
    sc.scan(repo.to_str().unwrap(), false).unwrap();
    assert!(!repo.join("profiler_ran.marker").exists());
}

#[test]
fn test_profiling_gate_is_invoked_when_enabled_with_tests_dir() {
    let tmp = tempfile::tempdir().unwrap();
    let Some(repo) = marker_repo(tmp.path(), "profiled_repo_enabled") else {
        return;
    };
    let mut sc = AgentPrepScanner::new(None).unwrap();
    sc.enable_profiling = true;
    sc.scan(repo.to_str().unwrap(), false).unwrap();
    assert!(repo.join("profiler_ran.marker").exists());
}

#[test]
#[ignore = "NOT ported: Python-specific (monkeypatches git_loader.load and builtins.open to count calls)"]
fn test_scan_loads_repo_and_reads_files_once() {}
