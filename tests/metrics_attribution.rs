//! Port of tests/test_metrics_attribution.py.
use aicd::analysis::attribution::AttributionAnalyzer;
use aicd::git::{CommitInfo, RepoInfo};
use std::path::PathBuf;

fn make_repo_info(messages: &[&str]) -> RepoInfo {
    let commits: Vec<CommitInfo> = messages
        .iter()
        .enumerate()
        .map(|(i, m)| CommitInfo {
            sha: format!("sha{i}"),
            author: "Test Author".into(),
            email: "test@example.com".into(),
            timestamp: 1_767_225_600,
            message: m.to_string(),
            files_changed: vec![],
            lines_added: 0,
            lines_deleted: 0,
        })
        .collect();
    RepoInfo {
        path: PathBuf::from("."),
        is_git: true,
        remote_url: None,
        total_commits: commits.len(),
        commits,
        authors: vec!["Test Author".into()],
        first_commit_ts: None,
        last_commit_ts: None,
    }
}

fn default_analyzer() -> AttributionAnalyzer {
    AttributionAnalyzer::new(&[]).unwrap()
}

#[test]
fn test_no_attribution_found() {
    let f = default_analyzer().analyze_repo(&make_repo_info(&["fix bug in parser", "add tests"]));
    assert!(!f.has_ai_attribution);
    assert_eq!(f.match_ratio, 0.0);
    assert!(f.matches.is_empty());
}

#[test]
fn test_detects_claude_code_co_author_trailer() {
    let f = default_analyzer().analyze_repo(&make_repo_info(&[
        "Add login form\n\nCo-Authored-By: Claude <noreply@anthropic.com>",
        "Fix typo",
    ]));
    assert!(f.has_ai_attribution);
    assert_eq!(f.match_ratio, 0.5);
    assert_eq!(f.matches.len(), 1);
    assert_eq!(f.matches[0].commit_sha, "sha0");
}

#[test]
fn test_custom_pattern_from_config() {
    let a = AttributionAnalyzer::new(&["written by robots".to_string()]).unwrap();
    let f = a.analyze_repo(&make_repo_info(&["this file was written by robots"]));
    assert!(f.has_ai_attribution);
}

#[test]
fn test_empty_commit_history_returns_no_attribution() {
    let f = default_analyzer().analyze_repo(&make_repo_info(&[]));
    assert!(!f.has_ai_attribution);
    assert_eq!(f.match_ratio, 0.0);
}

#[test]
fn test_does_not_match_human_named_claude() {
    let f = default_analyzer().analyze_repo(&make_repo_info(&[
        "Add feature\n\nCo-Authored-By: Claude Dupont <claude.dupont@example.com>",
    ]));
    assert!(!f.has_ai_attribution);
    assert_eq!(f.match_ratio, 0.0);
    assert!(f.matches.is_empty());
}

#[test]
fn test_does_not_match_claudel_name() {
    let f = default_analyzer().analyze_repo(&make_repo_info(&[
        "Fix bug\n\nCo-Authored-By: Claudel Martin <cmartin@example.com>",
    ]));
    assert!(!f.has_ai_attribution);
}

#[test]
fn test_does_not_match_claudette_name() {
    let f = default_analyzer().analyze_repo(&make_repo_info(&[
        "Add tests\n\nCo-Authored-By: Claudette Okoye <c.okoye@example.com>",
    ]));
    assert!(!f.has_ai_attribution);
}

#[test]
fn test_still_matches_real_claude_code_trailer() {
    let f = default_analyzer().analyze_repo(&make_repo_info(&[
        "Add login form\n\nCo-Authored-By: Claude <noreply@anthropic.com>",
    ]));
    assert!(f.has_ai_attribution);
    assert_eq!(f.matches.len(), 1);
}

#[test]
fn test_matches_claude_with_model_name() {
    let f = default_analyzer().analyze_repo(&make_repo_info(&[
        "Add feature\n\nCo-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>",
    ]));
    assert!(f.has_ai_attribution);
    assert_eq!(f.matches.len(), 1);
    assert_eq!(f.matches[0].commit_sha, "sha0");
}
