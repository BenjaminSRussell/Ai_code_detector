//! Regression: the root commit's files must not count in history features.
//!
//! The original only collected `files_changed` `if commit.parents:`
//! (`parity/corpus/real/ingest/git_loader.py:164`), so the root commit always
//! had an empty file list. Expected values below were computed once by running
//! the original Python (GitLoader + HistoryAnalyzer + HeuristicAggregator) on
//! the same repo layout.

use aicd::aggregator::HeuristicAggregator;
use aicd::analysis::history::HistoryAnalyzer;
use std::path::Path;

fn git(dir: &Path, ts: i64, args: &[&str]) {
    let date = format!("{ts} +0000");
    let st = std::process::Command::new("git")
        .args(["-c", "user.name=dev", "-c", "user.email=dev@x"])
        .args(["-c", "commit.gpgsign=false"])
        .args(args)
        .current_dir(dir)
        .env("GIT_AUTHOR_DATE", &date)
        .env("GIT_COMMITTER_DATE", &date)
        .status()
        .unwrap();
    assert!(st.success(), "git {args:?} failed");
}

#[test]
fn root_commit_files_excluded_like_python() {
    let tmp = tempfile::tempdir().unwrap();
    let d = tmp.path();
    git(d, 1_700_000_000, &["init", "-q"]);
    for i in 0..10 {
        std::fs::write(d.join(format!("f{i}.txt")), format!("{i}\n")).unwrap();
    }
    git(d, 1_700_000_000, &["add", "."]);
    git(d, 1_700_000_000, &["commit", "-q", "-m", "initial commit"]);
    for (j, ts) in [(10, 1_700_086_400), (11, 1_700_172_800)] {
        std::fs::write(d.join(format!("f{j}.txt")), format!("{j}\n")).unwrap();
        git(d, ts, &["add", "."]);
        git(d, ts, &["commit", "-q", "-m", &format!("add file {j}")]);
    }

    let repo = aicd::git::load(d.to_str().unwrap()).unwrap();
    let files: Vec<Vec<String>> = repo
        .commits
        .iter()
        .map(|c| c.files_changed.clone())
        .collect();
    assert_eq!(
        files,
        vec![
            vec!["f11.txt".to_string()],
            vec!["f10.txt".to_string()],
            vec![]
        ]
    );

    let f = HistoryAnalyzer::new(1000.0).analyze_repo(&repo);
    // Python: files_created_in_burst=0.5, avg_edits_per_file=1.0, score 0.2
    assert!((f.files_created_in_burst - 0.5).abs() < 1e-9);
    assert!((f.avg_edits_per_file - 1.0).abs() < 1e-9);
    let score = HeuristicAggregator::default().score_history(&f);
    assert!((score - 0.2).abs() < 1e-9, "history score {score}");
}
