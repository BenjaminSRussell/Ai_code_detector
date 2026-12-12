//! Parity of `agent-scan --profile` against a golden captured from the ORIGINAL Python
//! (`parity/capture_profile.py`, run against commit 07e71b0). Wall-clock numbers cannot be
//! deterministic, so the measured seconds are masked to `<T>` and separately range-checked.
//! Skips at runtime (with a message) when no Python with pytest is available.
use assert_cmd::Command;
use regex::Regex;
use serde_json::Value;
use std::path::Path;

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap().flatten() {
        let (src, dst) = (e.path(), to.join(e.file_name()));
        if src.is_dir() {
            copy_dir(&src, &dst);
        } else {
            std::fs::copy(&src, &dst).unwrap();
        }
    }
}

fn git(dir: &Path, args: &[&str]) {
    let st = std::process::Command::new("git")
        .args(["-c", "user.name=x", "-c", "user.email=x@x"])
        .args(args)
        .current_dir(dir)
        .stdout(std::process::Stdio::null())
        .status()
        .unwrap();
    assert!(st.success());
}

fn norm(v: &mut Value, root: &str, re: &Regex) {
    match v {
        Value::Object(m) => m.values_mut().for_each(|x| norm(x, root, re)),
        Value::Array(a) => a.iter_mut().for_each(|x| norm(x, root, re)),
        Value::String(s) => {
            for r in [root.to_string(), root.replace('\\', "/")] {
                if let Some(rest) = s.strip_prefix(&r) {
                    *s = format!("<REPO>{}", rest.replace('\\', "/"));
                    break;
                }
            }
            *s = re.replace_all(s, "(measured <T>s cumulative)").into_owned();
        }
        _ => {}
    }
}

#[test]
fn agent_scan_profile_matches_original_python() {
    let pytest_ok = aicd::profiler::find_python().is_some_and(|py| {
        std::process::Command::new(py)
            .args(["-m", "pytest", "--version"])
            .output()
            .is_ok_and(|o| o.status.success())
    });
    if !pytest_ok {
        eprintln!("SKIPPED: no Python interpreter with pytest available for --profile parity");
        return;
    }
    let parity = Path::new(env!("CARGO_MANIFEST_DIR")).join("parity");
    let tmp = tempfile::tempdir().unwrap();
    let repo = tmp.path().join("repo");
    copy_dir(&parity.join("fixture_profile"), &repo);
    git(&repo, &["init", "-q"]);
    git(&repo, &["add", "-A"]);
    git(&repo, &["commit", "-q", "-m", "init"]);

    let out = tmp.path().join("out");
    Command::cargo_bin("aicd")
        .unwrap()
        .args(["agent-scan", "-q", "--profile", "-o"])
        .arg(&out)
        .arg(&repo)
        .assert()
        .success();
    let mut got: Value =
        serde_json::from_slice(&std::fs::read(out.join("ai_scan_findings.json")).unwrap()).unwrap();
    let root = got["repo_path"].as_str().unwrap().to_string();

    // The measured time must be a plausible positive duration within the 30s timeout.
    let re = Regex::new(r"\(measured ([0-9.]+)s cumulative\)").unwrap();
    let desc = got["findings"][0]["description"].as_str().unwrap();
    let secs: f64 = re
        .captures(desc)
        .expect("measured time attached")
        .get(1)
        .unwrap()
        .as_str()
        .parse()
        .unwrap();
    assert!((0.0..30.0).contains(&secs), "{secs}");

    norm(&mut got, &root, &re);
    let want: Value =
        serde_json::from_slice(&std::fs::read(parity.join("golden_profile.json")).unwrap())
            .unwrap();
    assert_eq!(got, want);
}
