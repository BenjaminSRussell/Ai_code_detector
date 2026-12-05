//! Git-history features (port of `analysis/metrics_history.py`).

use super::tokenizer::entropy;
use crate::git::{CommitInfo, RepoInfo};
use crate::util::{clen, py_split_ws, py_strip};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone)]
pub struct HistoryFeatures {
    pub commit_burst_score: f64,
    pub avg_lines_per_commit: f64,
    pub commit_gini_coefficient: f64,
    pub author_diversity: f64,
    pub commit_message_entropy: f64,
    pub avg_message_length: f64,
    pub generic_message_ratio: f64,
    pub avg_edits_per_file: f64,
    pub files_created_in_burst: f64,
    pub repo_age_days: f64,
    pub commits_per_day: f64,
}

impl HistoryFeatures {
    pub fn default_non_git() -> Self {
        Self {
            commit_burst_score: 0.0,
            avg_lines_per_commit: 0.0,
            commit_gini_coefficient: 0.0,
            author_diversity: 1.0,
            commit_message_entropy: 0.0,
            avg_message_length: 0.0,
            generic_message_ratio: 0.0,
            avg_edits_per_file: 0.0,
            files_created_in_burst: 0.0,
            repo_age_days: 0.0,
            commits_per_day: 0.0,
        }
    }
}

const GENERIC: &[&str] = &[
    "initial commit",
    "first commit",
    "update",
    "updates",
    "fix",
    "fixes",
    "bug fix",
    "minor fix",
    "changes",
    "minor changes",
    "improvements",
    "refactor",
    "cleanup",
    "wip",
    "work in progress",
    "temp",
    "test",
    "testing",
    "add files",
    "add code",
    "update files",
    "update code",
];

pub struct HistoryAnalyzer {
    pub burst_threshold: f64,
}

impl HistoryAnalyzer {
    pub fn new(burst_threshold: f64) -> Self {
        Self { burst_threshold }
    }

    pub fn analyze_repo(&self, repo: &RepoInfo) -> HistoryFeatures {
        if !repo.is_git || repo.commits.is_empty() {
            return HistoryFeatures::default_non_git();
        }
        let c = &repo.commits;
        let n = c.len() as f64;
        let burst = c
            .iter()
            .filter(|x| x.lines_added as f64 > self.burst_threshold)
            .count();
        let age = match (repo.first_commit_ts, repo.last_commit_ts) {
            (Some(f), Some(l)) => (l - f) as f64 / 86400.0,
            _ => 0.0,
        };
        HistoryFeatures {
            commit_burst_score: (burst as f64 / n).min(1.0),
            avg_lines_per_commit: c
                .iter()
                .map(|x| x.lines_added + x.lines_deleted)
                .sum::<i64>() as f64
                / n,
            commit_gini_coefficient: gini(c),
            author_diversity: repo.authors.len() as f64 / repo.total_commits.max(1) as f64,
            commit_message_entropy: message_entropy(c),
            avg_message_length: c.iter().map(|x| clen(&x.message)).sum::<usize>() as f64 / n,
            generic_message_ratio: c
                .iter()
                .filter(|x| GENERIC.contains(&py_strip(&x.message).to_lowercase().as_str()))
                .count() as f64
                / n,
            avg_edits_per_file: avg_edits(c),
            files_created_in_burst: burst_files(c),
            repo_age_days: age,
            commits_per_day: if age == 0.0 {
                0.0
            } else {
                repo.total_commits as f64 / age.max(1.0)
            },
        }
    }
}

fn gini(c: &[CommitInfo]) -> f64 {
    let mut v: Vec<i64> = c.iter().map(|x| x.lines_added + x.lines_deleted).collect();
    v.sort();
    let n = v.len() as i64;
    let sum: i64 = v.iter().sum();
    if n == 0 || sum == 0 {
        return 0.0;
    }
    let cumsum: i64 = v.iter().enumerate().map(|(i, x)| x * (n - i as i64)).sum();
    1.0 - (2 * cumsum) as f64 / (n * sum) as f64
}

fn message_entropy(c: &[CommitInfo]) -> f64 {
    let lowered: Vec<String> = c.iter().map(|x| x.message.to_lowercase()).collect();
    let words: Vec<&str> = lowered.iter().flat_map(|m| py_split_ws(m)).collect();
    entropy(&words)
}

fn avg_edits(c: &[CommitInfo]) -> f64 {
    let mut m: HashMap<&str, usize> = HashMap::new();
    for x in c {
        for f in &x.files_changed {
            *m.entry(f.as_str()).or_default() += 1;
        }
    }
    if m.is_empty() {
        0.0
    } else {
        m.values().sum::<usize>() as f64 / m.len() as f64
    }
}

fn burst_files(c: &[CommitInfo]) -> f64 {
    if c.len() < 2 {
        return 0.0;
    }
    let mut all: HashSet<&str> = HashSet::new();
    let mut max = 0;
    for x in c {
        max = max.max(x.files_changed.len());
        all.extend(x.files_changed.iter().map(String::as_str));
    }
    if all.is_empty() {
        0.0
    } else {
        max as f64 / all.len() as f64
    }
}
