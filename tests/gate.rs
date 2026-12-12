//! Port of tests/test_gate.py (`aicd gate` + PR Action + pre-commit hook).
use aicd::gate::{DEFAULT_THRESHOLD, GateOptions, run_gate};
use assert_cmd::Command;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command as Std;

const FIXTURE_PATHS: [&str; 4] = [
    "generated_helper.py",
    "hand_written.py",
    "third_party/vendored.py",
    "README.md",
];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

fn fixture() -> PathBuf {
    root().join("tests/fixtures/gate_pr")
}

fn opts(threshold: f64) -> GateOptions {
    GateOptions {
        threshold,
        mode: "basic".into(),
        config: None,
        use_suppressions: true,
        suppressions_file: None,
    }
}

fn strs(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

fn gate_cmd(args: &[&str]) -> Command {
    let mut c = Command::cargo_bin("aicd").unwrap();
    c.arg("gate")
        .args(args)
        .env_remove("AICD_THRESHOLD")
        .env_remove("GITHUB_STEP_SUMMARY");
    c
}

#[test]
fn test_run_gate_on_fixture_pr() {
    let mut paths = strs(&FIXTURE_PATHS);
    paths.push("deleted.py".into());
    let r = run_gate(&paths, &fixture(), &opts(0.4)).unwrap();
    assert_eq!(
        r.flagged()
            .iter()
            .map(|f| f.path.as_str())
            .collect::<Vec<_>>(),
        vec!["generated_helper.py"]
    );
    let files: std::collections::BTreeSet<&str> = r.files.iter().map(|f| f.path.as_str()).collect();
    assert_eq!(
        files,
        ["generated_helper.py", "hand_written.py"]
            .into_iter()
            .collect()
    );
    assert_eq!(
        r.suppressed,
        vec![(
            "third_party/vendored.py".to_string(),
            "third_party/".to_string()
        )]
    );
    let skipped: std::collections::BTreeSet<&str> =
        r.skipped.iter().map(|s| s.0.as_str()).collect();
    assert_eq!(skipped, ["README.md", "deleted.py"].into_iter().collect());
    assert!(
        r.files
            .iter()
            .all(|f| (0.0..=1.0).contains(&f.ai_probability))
    );
}

#[test]
fn test_cli_exit_codes_reports_and_summary() {
    let tmp = tempfile::tempdir().unwrap();
    let summary = tmp.path().join("summary.md");
    std::fs::write(&summary, "previous step\n").unwrap();
    let (j, s) = (tmp.path().join("r.json"), tmp.path().join("r.sarif"));
    let fx = fixture();
    let mut args: Vec<&str> = vec!["--root", fx.to_str().unwrap()];
    args.extend(FIXTURE_PATHS);
    args.extend([
        "-t",
        "0.4",
        "--json",
        j.to_str().unwrap(),
        "--sarif",
        s.to_str().unwrap(),
        "--summary",
        summary.to_str().unwrap(),
    ]);
    gate_cmd(&args).assert().code(1);

    let data: Value = serde_json::from_str(&std::fs::read_to_string(&j).unwrap()).unwrap();
    assert_eq!(data["passed"], false);
    assert_eq!(data["flagged"], serde_json::json!(["generated_helper.py"]));
    assert_eq!(data["threshold"], 0.4);
    let text = std::fs::read_to_string(&summary).unwrap();
    assert!(text.starts_with("previous step\n")); // appended, not overwritten
    assert!(text.contains("🚩 | `generated_helper.py`") && text.contains("✅ | `hand_written.py`"));
    let sarif: Value = serde_json::from_str(&std::fs::read_to_string(&s).unwrap()).unwrap();
    assert_eq!(sarif["version"], "2.1.0");
    let uris: std::collections::HashSet<String> = sarif["runs"][0]["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| {
            x["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
                .as_str()
                .unwrap()
                .to_string()
        })
        .collect();
    assert!(uris.contains("generated_helper.py") && !uris.contains("third_party/vendored.py"));

    let mut ok_args: Vec<&str> = vec!["--root", fx.to_str().unwrap()];
    ok_args.extend(FIXTURE_PATHS);
    ok_args.extend(["-t", "0.9", "-q"]);
    gate_cmd(&ok_args).assert().code(0).stdout(""); // quiet + passing = silent
}

#[test]
fn test_threshold_from_env_and_default() {
    let fx = fixture();
    let fx = fx.to_str().unwrap();
    let flagged = gate_cmd(&["--root", fx, "generated_helper.py", "-q"])
        .env("AICD_THRESHOLD", "0.1")
        .output()
        .unwrap();
    assert_eq!(flagged.status.code(), Some(1));
    // quiet still prints when failing
    assert!(String::from_utf8_lossy(&flagged.stdout).contains("above 0.10"));
    // Python wrote the JSON report to /dev/stdout; use a temp file (portable to Windows).
    let tmp = tempfile::tempdir().unwrap();
    let j = tmp.path().join("d.json");
    gate_cmd(&[
        "--root",
        fx,
        "generated_helper.py",
        "--json",
        j.to_str().unwrap(),
        "-q",
    ])
    .env("AICD_THRESHOLD", "")
    .assert()
    .code(0);
    assert_eq!(DEFAULT_THRESHOLD, 0.7);
    let d: Value = serde_json::from_str(&std::fs::read_to_string(&j).unwrap()).unwrap();
    assert_eq!(d["threshold"], 0.7);
    gate_cmd(&["--root", fx, "generated_helper.py"])
        .env("AICD_THRESHOLD", "high")
        .assert()
        .code(2);
}

#[test]
fn test_paths_from_stdin_and_nothing_to_scan() {
    let fx = fixture();
    let fx = fx.to_str().unwrap();
    gate_cmd(&["--root", fx, "--paths-from", "-", "-t", "0.4", "-q"])
        .write_stdin("generated_helper.py\n\nhand_written.py\n")
        .assert()
        .code(1);
    gate_cmd(&["--root", fx, "-q"]).assert().code(0);
}

fn git(cwd: &Path, args: &[&str]) {
    let o = Std::new("git")
        .args(args)
        .current_dir(cwd)
        .env("GIT_AUTHOR_NAME", "t")
        .env("GIT_AUTHOR_EMAIL", "t@t")
        .env("GIT_COMMITTER_NAME", "t")
        .env("GIT_COMMITTER_EMAIL", "t@t")
        .output()
        .unwrap();
    assert!(
        o.status.success(),
        "git {args:?}: {}",
        String::from_utf8_lossy(&o.stderr)
    );
}

#[test]
fn test_simulated_pull_request_diff() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = tmp.path().join("repo");
    std::fs::create_dir(&repo).unwrap();
    git(&repo, &["init", "-q", "-b", "main"]);
    std::fs::copy(fixture().join("hand_written.py"), repo.join("untouched.py")).unwrap();
    git(&repo, &["add", "."]);
    git(&repo, &["commit", "-qm", "base"]);
    git(&repo, &["checkout", "-qb", "pr"]);
    for rel in FIXTURE_PATHS.iter().chain([".aicdignore"].iter()) {
        let dst = repo.join(rel);
        std::fs::create_dir_all(dst.parent().unwrap()).unwrap();
        std::fs::copy(fixture().join(rel), dst).unwrap();
    }
    git(&repo, &["add", "."]);
    git(&repo, &["commit", "-qm", "pr"]);
    let out = Std::new("git")
        .args([
            "diff",
            "--name-only",
            "--diff-filter=ACMR",
            "main...HEAD",
            "--",
            "*.py",
            "*.ts",
            "*.tsx",
            "*.js",
            "*.jsx",
            "*.go",
            "*.rs",
        ])
        .current_dir(&repo)
        .output()
        .unwrap();
    assert!(out.status.success());
    let diff: Vec<String> = String::from_utf8(out.stdout)
        .unwrap()
        .split_whitespace()
        .map(str::to_string)
        .collect();
    let mut sorted = diff.clone();
    sorted.sort();
    assert_eq!(
        sorted,
        vec![
            "generated_helper.py",
            "hand_written.py",
            "third_party/vendored.py"
        ]
    );
    let r = run_gate(&diff, &repo, &opts(0.4)).unwrap();
    assert_eq!(
        r.flagged()
            .iter()
            .map(|f| f.path.as_str())
            .collect::<Vec<_>>(),
        vec!["generated_helper.py"]
    );
    assert!(!r.files.iter().any(|f| f.path == "untouched.py"));
    assert_eq!(
        r.suppressed
            .iter()
            .map(|s| s.0.as_str())
            .collect::<Vec<_>>(),
        vec!["third_party/vendored.py"]
    );
}

fn yaml(p: &str) -> serde_yaml::Value {
    serde_yaml::from_str(&std::fs::read_to_string(root().join(p)).unwrap()).unwrap()
}

fn get<'a>(v: &'a serde_yaml::Value, k: &str) -> &'a serde_yaml::Value {
    v.get(k).unwrap_or_else(|| panic!("missing key {k}"))
}

#[test]
fn test_workflow_action_and_hook_are_wired() {
    let wf = yaml(".github/workflows/ai-scan.yml");
    // YAML 1.1 parsers turn `on` into True; serde_yaml keeps the string, accept both.
    let trig = wf
        .get("on")
        .or_else(|| wf.get(serde_yaml::Value::Bool(true)))
        .expect("workflow trigger");
    let paths: Vec<&str> = get(get(trig, "pull_request"), "paths")
        .as_sequence()
        .unwrap()
        .iter()
        .filter_map(|p| p.as_str())
        .collect();
    for ext in ["py", "ts", "js", "go", "rs"] {
        assert!(
            paths.contains(&format!("**/*.{ext}").as_str()),
            "missing {ext}"
        );
    }
    let steps = get(get(get(&wf, "jobs"), "gate"), "steps")
        .as_sequence()
        .unwrap();
    let step = steps
        .iter()
        .find(|s| s.get("uses").and_then(|u| u.as_str()) == Some("./"))
        .unwrap();
    assert_eq!(
        get(get(step, "env"), "AICD_THRESHOLD").as_str().unwrap(),
        "${{ vars.AICD_THRESHOLD }}"
    );

    let action = yaml("action.yml");
    let runs = get(&action, "runs");
    assert_eq!(get(runs, "using").as_str().unwrap(), "composite");
    let asteps = get(runs, "steps").as_sequence().unwrap();
    let run_text: Vec<&str> = asteps
        .iter()
        .map(|s| s.get("run").and_then(|r| r.as_str()).unwrap_or(""))
        .collect();
    let run_text = run_text.join("\n");
    assert!(run_text.contains("aicd gate --paths-from") && run_text.contains("set -f"));
    assert!(asteps.iter().any(|s| {
        s.get("uses")
            .and_then(|u| u.as_str())
            .unwrap_or("")
            .starts_with("actions/upload-artifact")
    }));

    let hooks = yaml(".pre-commit-hooks.yaml");
    let hook = hooks
        .as_sequence()
        .unwrap()
        .iter()
        .find(|h| h.get("id").and_then(|i| i.as_str()) == Some("aicd-gate"))
        .unwrap();
    assert!(
        get(hook, "entry")
            .as_str()
            .unwrap()
            .starts_with("aicd gate")
    );
    assert_eq!(get(hook, "pass_filenames").as_bool(), Some(true));
}
