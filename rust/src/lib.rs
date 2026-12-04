//! Heuristic AI-probability scoring, ported from `src/ai_code_detector/model/aggregator.py`.
//!
//! This crate covers the pure scoring math: per-feature terms, the file-level
//! blend, the repository-level blend with git history, and the confidence
//! measure. Feature extraction (parsing, git walking) stays in Python for now;
//! callers hand in already-computed feature values.

use std::collections::BTreeMap;

use serde::Deserialize;

/// Stylometric features for one file (fields read by the scorer).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StylometricFeatures {
    pub comment_to_code_ratio: f64,
    pub boilerplate_comment_score: f64,
    pub tutorial_comment_score: f64,
    pub generic_name_ratio: f64,
    pub identifier_entropy: f64,
    pub indentation_consistency: f64,
    pub trailing_whitespace_ratio: f64,
    pub code_duplication_score: f64,
    pub intra_file_similarity: f64,
}

/// Structural features for one file (fields read by the scorer).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StructuralFeatures {
    pub over_explained_simple_functions: f64,
    pub avg_cyclomatic_complexity: f64,
    pub complexity_to_docstring_ratio: f64,
    pub generic_exception_ratio: f64,
    pub print_error_pattern_score: f64,
    pub unused_function_ratio: f64,
    pub unused_import_ratio: f64,
    pub unreachable_code_score: f64,
    pub missing_cleanup_score: f64,
}

/// Repository git-history features (fields read by the scorer).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct HistoryFeatures {
    pub commit_burst_score: f64,
    pub commit_gini_coefficient: f64,
    pub files_created_in_burst: f64,
    pub author_diversity: f64,
    pub generic_message_ratio: f64,
    pub repo_age_days: f64,
    pub commits_per_day: f64,
}

/// Weights as configured under `weights:` in `configs/default.yaml`.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(default)]
pub struct Weights {
    pub stylometry: f64,
    pub structural: f64,
    pub history: f64,
}

impl Default for Weights {
    fn default() -> Self {
        Self {
            stylometry: 0.4,
            structural: 0.4,
            history: 0.2,
        }
    }
}

/// Aggregator configuration. Missing keys fall back to the Python defaults.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct AggregatorConfig {
    pub weights: Weights,
}

/// Per-file score (mirrors `FileScore`, minus snippets and explanations).
#[derive(Debug, Clone, PartialEq)]
pub struct FileScore {
    pub file_path: String,
    pub ai_probability: f64,
    pub stylometry_score: f64,
    pub structural_score: f64,
    pub parse_failed: bool,
}

/// Repository score (mirrors `RepoScore`, minus the per-file list).
#[derive(Debug, Clone, PartialEq)]
pub struct RepoScore {
    pub ai_probability: f64,
    pub confidence: f64,
    pub stylometry_score: f64,
    pub structural_score: f64,
    pub history_score: f64,
    pub top_suspicious_files: Vec<String>,
    pub total_files_analyzed: usize,
    pub total_lines_analyzed: usize,
    pub language_distribution: BTreeMap<String, usize>,
}

/// Number of files reported in `top_suspicious_files`.
pub const TOP_FILES: usize = 10;

#[derive(Debug, Clone)]
pub struct HeuristicAggregator {
    weights: Weights,
}

impl HeuristicAggregator {
    pub fn new(config: &AggregatorConfig) -> Self {
        Self {
            weights: config.weights,
        }
    }

    /// Sum of the stylometry terms, capped at 1.0.
    pub fn score_stylometry(&self, f: &StylometricFeatures) -> f64 {
        sum_capped(&stylometry_terms(f))
    }

    /// Sum of the structural terms, capped at 1.0.
    pub fn score_structural(&self, f: &StructuralFeatures) -> f64 {
        sum_capped(&structural_terms(f))
    }

    /// Weighted file probability with renormalised weights, clamped to [0, 1].
    /// Zero total weight yields 0.0 rather than dividing by zero.
    pub fn combine_file(&self, stylometry_score: f64, structural_score: f64) -> f64 {
        let weight_sum = self.weights.stylometry + self.weights.structural;
        if weight_sum <= 0.0 {
            return 0.0;
        }
        let p = (self.weights.stylometry * stylometry_score
            + self.weights.structural * structural_score)
            / weight_sum;
        p.clamp(0.0, 1.0)
    }

    /// Score one file from its stylometric and structural features.
    pub fn aggregate_file(
        &self,
        file_path: impl Into<String>,
        stylometry: &StylometricFeatures,
        structural: &StructuralFeatures,
    ) -> FileScore {
        let sty = self.score_stylometry(stylometry);
        let st = self.score_structural(structural);
        FileScore {
            file_path: file_path.into(),
            ai_probability: self.combine_file(sty, st),
            stylometry_score: sty,
            structural_score: st,
            parse_failed: false,
        }
    }

    /// Score the git history on 0..=1.
    pub fn score_history(&self, h: &HistoryFeatures) -> f64 {
        let mut score = 0.0;

        // Commit patterns
        score += 0.2 * h.commit_burst_score;
        score += 0.1 * h.commit_gini_coefficient;
        if h.files_created_in_burst > 0.7 {
            score += 0.1;
        }

        // Author patterns: low diversity and generic messages suggest AI
        if h.author_diversity < 0.3 {
            score += 0.15;
        }
        score += 0.15 * h.generic_message_ratio;

        // Time patterns: very young or very dense history suggests AI
        if h.repo_age_days < 7.0 {
            score += 0.15;
        }
        if h.commits_per_day > 10.0 {
            score += 0.15;
        }

        score.min(1.0)
    }

    /// Aggregate per-file scores and history into a repository score.
    ///
    /// Parse failures are excluded from the mean/max (unless every file failed)
    /// and from the confidence spread.
    pub fn aggregate_repo(
        &self,
        file_scores: &[FileScore],
        history: &HistoryFeatures,
        total_lines: usize,
        language_distribution: BTreeMap<String, usize>,
    ) -> RepoScore {
        if file_scores.is_empty() {
            return RepoScore {
                ai_probability: 0.0,
                confidence: 0.0,
                stylometry_score: 0.0,
                structural_score: 0.0,
                history_score: 0.0,
                top_suspicious_files: Vec::new(),
                total_files_analyzed: 0,
                total_lines_analyzed: 0,
                language_distribution: BTreeMap::new(),
            };
        }

        let usable: Vec<&FileScore> = file_scores.iter().filter(|f| !f.parse_failed).collect();
        let scored: Vec<f64> = if usable.is_empty() {
            file_scores.iter().map(|f| f.ai_probability).collect()
        } else {
            usable.iter().map(|f| f.ai_probability).collect()
        };
        let mean = mean(&scored);
        let max = scored.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let file_level = 0.6 * mean + 0.4 * max;

        let history_score = self.score_history(history);

        // Blend file-level and history scores with the configured history weight.
        let file_w = (1.0 - self.weights.history).max(0.0);
        let hist_w = self.weights.history.max(0.0);
        let weight_sum = file_w + hist_w;
        let ai_probability = if weight_sum <= 0.0 {
            file_level
        } else {
            (file_w * file_level + hist_w * history_score) / weight_sum
        };

        let confidence = match usable.len() {
            0 => 0.0,
            1 => 0.5,
            _ => {
                let probs: Vec<f64> = usable.iter().map(|f| f.ai_probability).collect();
                let sd = population_std(&probs);
                (1.0 - sd.min(1.0)).max(0.0)
            }
        };

        let mut sorted: Vec<&FileScore> = file_scores.iter().collect();
        // Stable sort, descending by probability, matching Python's sorted(reverse=True).
        sorted.sort_by(|a, b| {
            b.ai_probability
                .partial_cmp(&a.ai_probability)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let top_suspicious_files = sorted
            .iter()
            .take(TOP_FILES)
            .map(|f| f.file_path.clone())
            .collect();

        let stylometry: Vec<f64> = file_scores.iter().map(|f| f.stylometry_score).collect();
        let structural: Vec<f64> = file_scores.iter().map(|f| f.structural_score).collect();

        RepoScore {
            ai_probability,
            confidence,
            stylometry_score: mean_of(&stylometry),
            structural_score: mean_of(&structural),
            history_score,
            top_suspicious_files,
            total_files_analyzed: file_scores.len(),
            total_lines_analyzed: total_lines,
            language_distribution,
        }
    }
}

/// Per-feature stylometry terms; they sum to the score before the 1.0 cap.
pub fn stylometry_terms(f: &StylometricFeatures) -> Vec<(&'static str, f64)> {
    vec![
        (
            "high_comment_ratio",
            if f.comment_to_code_ratio > 0.3 {
                0.1
            } else {
                0.0
            },
        ),
        ("boilerplate_comments", 0.1 * f.boilerplate_comment_score),
        ("tutorial_comments", 0.1 * f.tutorial_comment_score),
        ("generic_naming", 0.15 * f.generic_name_ratio),
        (
            "low_identifier_entropy",
            if f.identifier_entropy < 2.0 {
                0.15
            } else {
                0.0
            },
        ),
        (
            "uniform_indentation",
            if f.indentation_consistency > 0.95 {
                0.1
            } else {
                0.0
            },
        ),
        (
            "no_trailing_whitespace",
            if f.trailing_whitespace_ratio < 0.01 {
                0.1
            } else {
                0.0
            },
        ),
        ("code_duplication", 0.1 * f.code_duplication_score),
        ("intra_file_similarity", 0.1 * f.intra_file_similarity),
    ]
}

/// Per-feature structural terms; they sum to the score before the 1.0 cap.
pub fn structural_terms(f: &StructuralFeatures) -> Vec<(&'static str, f64)> {
    let docstring_heavy =
        f.avg_cyclomatic_complexity < 3.0 && f.complexity_to_docstring_ratio > 50.0;
    vec![
        (
            "over_explained_functions",
            0.15 * f.over_explained_simple_functions,
        ),
        (
            "docstring_heavy_simple_code",
            if docstring_heavy { 0.15 } else { 0.0 },
        ),
        ("generic_exceptions", 0.15 * f.generic_exception_ratio),
        ("print_on_error", 0.15 * f.print_error_pattern_score),
        ("unused_functions", 0.1 * f.unused_function_ratio),
        ("unused_imports", 0.1 * f.unused_import_ratio),
        ("unreachable_code", 0.05 * f.unreachable_code_score),
        ("missing_cleanup", 0.15 * f.missing_cleanup_score),
    ]
}

fn sum_capped(terms: &[(&'static str, f64)]) -> f64 {
    terms.iter().map(|(_, t)| t).sum::<f64>().min(1.0)
}

fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len() as f64
}

fn mean_of(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        0.0
    } else {
        mean(xs)
    }
}

/// Population standard deviation (ddof = 0), matching `numpy.std`.
fn population_std(xs: &[f64]) -> f64 {
    let m = mean(xs);
    (xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / xs.len() as f64).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f64 = 1e-9;

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() < EPS
    }

    fn agg(sty: f64, st: f64, hist_weight: f64) -> HeuristicAggregator {
        HeuristicAggregator::new(&AggregatorConfig {
            weights: Weights {
                stylometry: sty,
                structural: st,
                history: hist_weight,
            },
        })
    }

    /// History features that contribute exactly 0.0 to the history score.
    fn quiet_history() -> HistoryFeatures {
        HistoryFeatures {
            commit_burst_score: 0.0,
            commit_gini_coefficient: 0.0,
            files_created_in_burst: 0.0,
            author_diversity: 0.5,
            generic_message_ratio: 0.0,
            repo_age_days: 100.0,
            commits_per_day: 1.0,
        }
    }

    fn file(path: &str, p: f64) -> FileScore {
        FileScore {
            file_path: path.to_string(),
            ai_probability: p,
            stylometry_score: p,
            structural_score: p,
            parse_failed: false,
        }
    }

    #[test]
    fn maxed_file_reaches_one_with_renormalized_weights() {
        let a = agg(0.4, 0.4, 0.2);
        assert!(approx(a.combine_file(1.0, 1.0), 1.0));
    }

    #[test]
    fn zero_file_weights_do_not_divide_by_zero() {
        let a = agg(0.0, 0.0, 0.2);
        assert_eq!(a.combine_file(1.0, 1.0), 0.0);
    }

    #[test]
    fn combine_file_weights_components() {
        // 0.4 * 0.5 + 0.4 * 1.0 renormalised over 0.8 -> 0.75
        let a = agg(0.4, 0.4, 0.2);
        assert!(approx(a.combine_file(0.5, 1.0), 0.75));
    }

    #[test]
    fn history_weight_is_applied_to_repo_score() {
        let a = agg(0.4, 0.4, 0.2);
        let files = vec![file("a.py", 1.0)];
        let repo = a.aggregate_repo(&files, &quiet_history(), 10, BTreeMap::new());
        assert!(approx(repo.ai_probability, 0.8));
    }

    #[test]
    fn stylometry_terms_sum_to_expected_score() {
        let f = StylometricFeatures {
            comment_to_code_ratio: 0.5,     // 0.10
            boilerplate_comment_score: 1.0, // 0.10
            tutorial_comment_score: 0.0,    // 0.00
            generic_name_ratio: 1.0,        // 0.15
            identifier_entropy: 1.0,        // 0.15 (< 2.0)
            indentation_consistency: 0.99,  // 0.10 (> 0.95)
            trailing_whitespace_ratio: 0.0, // 0.10 (< 0.01)
            code_duplication_score: 0.0,
            intra_file_similarity: 0.0,
        };
        assert!(approx(agg(0.4, 0.4, 0.2).score_stylometry(&f), 0.7));
    }

    #[test]
    fn stylometry_score_is_capped_at_one() {
        let f = StylometricFeatures {
            comment_to_code_ratio: 1.0,
            boilerplate_comment_score: 1.0,
            tutorial_comment_score: 1.0,
            generic_name_ratio: 1.0,
            identifier_entropy: 0.0,
            indentation_consistency: 1.0,
            trailing_whitespace_ratio: 0.0,
            code_duplication_score: 1.0,
            intra_file_similarity: 1.0,
        };
        // Raw sum is 0.1+0.1+0.1+0.15+0.15+0.1+0.1+0.1+0.1 = 1.0 exactly; check the cap too.
        assert!(agg(0.4, 0.4, 0.2).score_stylometry(&f) <= 1.0 + EPS);
    }

    #[test]
    fn structural_terms_sum_to_expected_score() {
        let f = StructuralFeatures {
            over_explained_simple_functions: 1.0, // 0.15
            avg_cyclomatic_complexity: 2.0,
            complexity_to_docstring_ratio: 60.0, // 0.15
            generic_exception_ratio: 1.0,        // 0.15
            ..Default::default()
        };
        assert!(approx(agg(0.4, 0.4, 0.2).score_structural(&f), 0.45));
    }

    #[test]
    fn docstring_term_requires_both_conditions() {
        let f = StructuralFeatures {
            avg_cyclomatic_complexity: 3.0, // not < 3.0
            complexity_to_docstring_ratio: 60.0,
            ..Default::default()
        };
        assert!(approx(agg(0.4, 0.4, 0.2).score_structural(&f), 0.0));
    }

    #[test]
    fn history_score_matches_python_terms() {
        let h = HistoryFeatures {
            commit_burst_score: 1.0,      // 0.2
            commit_gini_coefficient: 1.0, // 0.1
            files_created_in_burst: 0.8,  // 0.1 (> 0.7)
            author_diversity: 0.1,        // 0.15 (< 0.3)
            generic_message_ratio: 1.0,   // 0.15
            repo_age_days: 100.0,         // no young-repo term
            commits_per_day: 1.0,         // no dense-commit term
        };
        assert!(approx(agg(0.4, 0.4, 0.2).score_history(&h), 0.7));
    }

    #[test]
    fn history_score_is_capped_and_uses_young_and_dense_terms() {
        let h = HistoryFeatures {
            commit_burst_score: 1.0,
            commit_gini_coefficient: 1.0,
            files_created_in_burst: 1.0,
            author_diversity: 0.0,
            generic_message_ratio: 1.0,
            repo_age_days: 1.0,
            commits_per_day: 50.0,
        };
        assert!(approx(agg(0.4, 0.4, 0.2).score_history(&h), 1.0));
    }

    #[test]
    fn confidence_is_one_minus_population_std() {
        // probs 0.2 and 0.8 -> population std 0.3 -> confidence 0.7
        let files = vec![file("a.py", 0.2), file("b.py", 0.8)];
        let repo = agg(0.4, 0.4, 0.2).aggregate_repo(&files, &quiet_history(), 0, BTreeMap::new());
        assert!(approx(repo.confidence, 0.7));
    }

    #[test]
    fn single_usable_file_gets_half_confidence() {
        let files = vec![file("a.py", 0.4)];
        let repo = agg(0.4, 0.4, 0.2).aggregate_repo(&files, &quiet_history(), 0, BTreeMap::new());
        assert!(approx(repo.confidence, 0.5));
    }

    #[test]
    fn parse_failures_are_excluded_from_mean_max_and_confidence() {
        let mut failed = file("broken.py", 0.0);
        failed.parse_failed = true;
        let files = vec![file("a.py", 1.0), failed];
        let repo = agg(0.4, 0.4, 0.0).aggregate_repo(&files, &quiet_history(), 0, BTreeMap::new());
        // Only a.py counts: 0.6*1 + 0.4*1 = 1.0 with history weight 0
        assert!(approx(repo.ai_probability, 1.0));
        assert!(approx(repo.confidence, 0.5));
        assert_eq!(repo.total_files_analyzed, 2);
    }

    #[test]
    fn all_parse_failures_fall_back_to_all_files() {
        let mut a = file("a.py", 0.6);
        a.parse_failed = true;
        let repo = agg(0.4, 0.4, 0.0).aggregate_repo(&[a], &quiet_history(), 0, BTreeMap::new());
        assert!(approx(repo.ai_probability, 0.6));
        assert_eq!(repo.confidence, 0.0);
    }

    #[test]
    fn top_files_sorted_descending_and_capped() {
        let files: Vec<FileScore> = (0..12)
            .map(|i| file(&format!("f{i:02}.py"), i as f64 / 11.0))
            .collect();
        let repo = agg(0.4, 0.4, 0.2).aggregate_repo(&files, &quiet_history(), 0, BTreeMap::new());
        assert_eq!(repo.top_suspicious_files.len(), TOP_FILES);
        assert_eq!(repo.top_suspicious_files[0], "f11.py");
        assert_eq!(repo.top_suspicious_files[9], "f02.py");
    }

    #[test]
    fn empty_repo_is_all_zero() {
        let repo = agg(0.4, 0.4, 0.2).aggregate_repo(&[], &quiet_history(), 0, BTreeMap::new());
        assert_eq!(repo.ai_probability, 0.0);
        assert_eq!(repo.confidence, 0.0);
        assert!(repo.top_suspicious_files.is_empty());
    }

    #[test]
    fn config_deserializes_with_defaults_for_missing_keys() {
        let cfg: AggregatorConfig =
            serde_json::from_str(r#"{"weights": {"history": 0.5}}"#).unwrap();
        assert!(approx(cfg.weights.history, 0.5));
        assert!(approx(cfg.weights.stylometry, 0.4));
        assert!(approx(cfg.weights.structural, 0.4));
    }

    #[test]
    fn aggregate_file_end_to_end() {
        let sty = StylometricFeatures {
            generic_name_ratio: 1.0,        // 0.15
            identifier_entropy: 3.0,        // no low-entropy term
            indentation_consistency: 0.5,   // no uniform-indentation term
            trailing_whitespace_ratio: 0.5, // no no-trailing-whitespace term
            ..Default::default()
        };
        let st = StructuralFeatures {
            generic_exception_ratio: 1.0, // 0.15
            ..Default::default()
        };
        let fs = agg(0.4, 0.4, 0.2).aggregate_file("x.py", &sty, &st);
        assert!(approx(fs.stylometry_score, 0.15));
        assert!(approx(fs.structural_score, 0.15));
        assert!(approx(fs.ai_probability, 0.15));
        assert_eq!(fs.file_path, "x.py");
    }
}
