//! Heuristic scoring (port of `model/aggregator.py`).

use crate::analysis::history::HistoryFeatures;
use crate::analysis::structural::StructuralFeatures;
use crate::analysis::stylometry::StylometricFeatures;
use serde_json::Value;

pub type Ordered = Vec<(String, f64)>;

#[derive(Debug, Clone, Default)]
pub struct FileScore {
    pub file_path: String,
    pub ai_probability: f64,
    pub stylometry_score: f64,
    pub structural_score: f64,
    pub feature_explanations: Ordered,
    pub parse_failed: bool,
    /// Set instead of `feature_explanations` when the legacy detector failed to parse the file.
    pub error: Option<String>,
    pub feature_contributions: Ordered,
    pub explanation: Option<String>,
    pub language: Option<String>,
    pub content_sha256: Option<String>,
    pub features: Option<Value>,
    pub ml_used: bool,
}

#[derive(Debug, Clone, Default)]
pub struct RepoScore {
    pub repo_path: String,
    pub ai_probability: f64,
    pub confidence: f64,
    pub stylometry_score: f64,
    pub structural_score: f64,
    pub history_score: f64,
    pub file_scores: Vec<FileScore>,
    pub top_suspicious_files: Vec<String>,
    pub total_files_analyzed: usize,
    pub total_lines_analyzed: usize,
    pub language_distribution: Vec<(String, usize)>,
    pub suppressed: Value,
    pub cache: Option<Value>,
}

pub struct HeuristicAggregator {
    pub stylometry_weight: f64,
    pub structural_weight: f64,
    pub history_weight: f64,
    pub file_threshold: f64,
    pub repo_threshold: f64,
}

impl Default for HeuristicAggregator {
    fn default() -> Self {
        Self {
            stylometry_weight: 0.4,
            structural_weight: 0.4,
            history_weight: 0.2,
            file_threshold: 0.6,
            repo_threshold: 0.5,
        }
    }
}

fn b(c: bool, v: f64) -> f64 {
    if c { v } else { 0.0 }
}

pub fn stylometry_terms(f: &StylometricFeatures) -> Ordered {
    vec![
        (
            "high_comment_ratio".into(),
            b(f.comment_to_code_ratio > 0.3, 0.1),
        ),
        (
            "boilerplate_comments".into(),
            0.1 * f.boilerplate_comment_score,
        ),
        ("tutorial_comments".into(), 0.1 * f.tutorial_comment_score),
        ("generic_naming".into(), 0.15 * f.generic_name_ratio),
        (
            "low_identifier_entropy".into(),
            b(f.identifier_entropy < 2.0, 0.15),
        ),
        (
            "uniform_indentation".into(),
            b(f.indentation_consistency > 0.95, 0.1),
        ),
        (
            "no_trailing_whitespace".into(),
            b(f.trailing_whitespace_ratio < 0.01, 0.1),
        ),
        ("code_duplication".into(), 0.1 * f.code_duplication_score),
        (
            "intra_file_similarity".into(),
            0.1 * f.intra_file_similarity,
        ),
    ]
}

pub fn structural_terms(f: &StructuralFeatures) -> Ordered {
    vec![
        (
            "over_explained_functions".into(),
            0.15 * f.over_explained_simple_functions,
        ),
        (
            "docstring_heavy_simple_code".into(),
            b(
                f.avg_cyclomatic_complexity < 3.0 && f.complexity_to_docstring_ratio > 50.0,
                0.15,
            ),
        ),
        (
            "generic_exceptions".into(),
            0.15 * f.generic_exception_ratio,
        ),
        ("print_on_error".into(), 0.15 * f.print_error_pattern_score),
        ("unused_functions".into(), 0.1 * f.unused_function_ratio),
        ("unused_imports".into(), 0.1 * f.unused_import_ratio),
        ("unreachable_code".into(), 0.05 * f.unreachable_code_score),
        ("missing_cleanup".into(), 0.15 * f.missing_cleanup_score),
    ]
}

fn sum(t: &Ordered) -> f64 {
    t.iter().map(|(_, v)| v).sum()
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

impl HeuristicAggregator {
    pub fn aggregate_file(&self, sty: &StylometricFeatures, st: &StructuralFeatures) -> FileScore {
        let s = sum(&stylometry_terms(sty)).min(1.0);
        let t = sum(&structural_terms(st)).min(1.0);
        let ws = self.stylometry_weight + self.structural_weight;
        let p = if ws <= 0.0 {
            0.0
        } else {
            (self.stylometry_weight * s + self.structural_weight * t) / ws
        };
        FileScore {
            ai_probability: p.clamp(0.0, 1.0),
            stylometry_score: s,
            structural_score: t,
            feature_explanations: extract_explanations(sty, st),
            feature_contributions: self.feature_contributions(sty, st),
            ..Default::default()
        }
    }

    pub fn feature_contributions(
        &self,
        sty: &StylometricFeatures,
        st: &StructuralFeatures,
    ) -> Ordered {
        let ws = self.stylometry_weight + self.structural_weight;
        if ws <= 0.0 {
            return vec![];
        }
        let mut out: Ordered = vec![];
        for (terms, weight) in [
            (stylometry_terms(sty), self.stylometry_weight),
            (structural_terms(st), self.structural_weight),
        ] {
            let total = sum(&terms);
            let cap = if total > 1.0 { 1.0 / total } else { 1.0 };
            for (name, term) in terms {
                let add = term * cap * weight / ws;
                match out.iter_mut().find(|(k, _)| *k == name) {
                    Some((_, v)) => *v += add,
                    None => out.push((name, add)),
                }
            }
        }
        out
    }

    pub fn score_history(&self, f: &HistoryFeatures) -> f64 {
        let mut s = 0.0;
        s += 0.2 * f.commit_burst_score;
        s += 0.1 * f.commit_gini_coefficient;
        if f.files_created_in_burst > 0.7 {
            s += 0.1;
        }
        if f.author_diversity < 0.3 {
            s += 0.15;
        }
        s += 0.15 * f.generic_message_ratio;
        if f.repo_age_days < 7.0 {
            s += 0.15;
        }
        if f.commits_per_day > 10.0 {
            s += 0.15;
        }
        s.min(1.0)
    }

    pub fn aggregate_repo(
        &self,
        file_scores: Vec<FileScore>,
        history: &HistoryFeatures,
        total_lines: usize,
        lang: Vec<(String, usize)>,
    ) -> RepoScore {
        if file_scores.is_empty() {
            return RepoScore {
                suppressed: Value::Null,
                ..Default::default()
            };
        }
        let mut scored: Vec<&FileScore> = file_scores.iter().filter(|f| !f.parse_failed).collect();
        if scored.is_empty() {
            scored = file_scores.iter().collect();
        }
        let probs: Vec<f64> = scored.iter().map(|f| f.ai_probability).collect();
        let mean_p = mean(&probs);
        let max_p = probs.iter().cloned().fold(f64::MIN, f64::max);
        let history_score = self.score_history(history);
        let file_level = 0.6 * mean_p + 0.4 * max_p;
        let fw = (1.0 - self.history_weight).max(0.0);
        let hw = self.history_weight.max(0.0);
        let ws = fw + hw;
        let repo_p = if ws <= 0.0 {
            file_level
        } else {
            (fw * file_level + hw * history_score) / ws
        };
        let usable: Vec<f64> = file_scores
            .iter()
            .filter(|f| !f.parse_failed)
            .map(|f| f.ai_probability)
            .collect();
        let confidence = if usable.len() >= 2 {
            let m = mean(&usable);
            let std = (usable.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / usable.len() as f64)
                .sqrt();
            (1.0 - std.min(1.0)).max(0.0)
        } else if usable.len() == 1 {
            0.5
        } else {
            0.0
        };
        let mut sorted: Vec<&FileScore> = file_scores.iter().collect();
        sorted.sort_by(|a, b| {
            b.ai_probability
                .partial_cmp(&a.ai_probability)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let top: Vec<String> = sorted
            .iter()
            .take(10)
            .map(|f| f.file_path.clone())
            .collect();
        let avg_sty = mean(
            &file_scores
                .iter()
                .map(|f| f.stylometry_score)
                .collect::<Vec<_>>(),
        );
        let avg_st = mean(
            &file_scores
                .iter()
                .map(|f| f.structural_score)
                .collect::<Vec<_>>(),
        );
        let n = file_scores.len();
        RepoScore {
            repo_path: String::new(),
            ai_probability: repo_p,
            confidence,
            stylometry_score: avg_sty,
            structural_score: avg_st,
            history_score,
            file_scores,
            top_suspicious_files: top,
            total_files_analyzed: n,
            total_lines_analyzed: total_lines,
            language_distribution: lang,
            suppressed: Value::Null,
            cache: None,
        }
    }
}

fn extract_explanations(s: &StylometricFeatures, t: &StructuralFeatures) -> Ordered {
    let mut e: Ordered = vec![];
    if s.boilerplate_comment_score > 0.5 {
        e.push(("boilerplate_comments".into(), s.boilerplate_comment_score));
    }
    if s.generic_name_ratio > 0.3 {
        e.push(("generic_naming".into(), s.generic_name_ratio));
    }
    if s.code_duplication_score > 0.4 {
        e.push(("code_duplication".into(), s.code_duplication_score));
    }
    if t.over_explained_simple_functions > 0.3 {
        e.push((
            "over_explained_functions".into(),
            t.over_explained_simple_functions,
        ));
    }
    if t.generic_exception_ratio > 0.5 {
        e.push(("generic_exceptions".into(), t.generic_exception_ratio));
    }
    if t.unused_function_ratio > 0.3 {
        e.push(("unused_functions".into(), t.unused_function_ratio));
    }
    e
}
