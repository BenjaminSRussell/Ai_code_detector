//! Port of tests/test_aggregator_weights.py.
//! Python stubbed the private `_score_*` methods; here the same situations are built from real
//! feature values (all terms firing gives style = structural = 1.0).
use aicd::aggregator::{FileScore, HeuristicAggregator};
use aicd::analysis::history::HistoryFeatures;
use aicd::analysis::structural::StructuralFeatures;
use aicd::analysis::stylometry::StylometricFeatures;

fn maxed_sty() -> StylometricFeatures {
    StylometricFeatures {
        comment_to_code_ratio: 0.5,
        boilerplate_comment_score: 1.0,
        tutorial_comment_score: 1.0,
        generic_name_ratio: 1.0,
        identifier_entropy: 1.0,
        indentation_consistency: 1.0,
        trailing_whitespace_ratio: 0.0,
        code_duplication_score: 1.0,
        intra_file_similarity: 1.0,
        ..Default::default()
    }
}

fn maxed_struct() -> StructuralFeatures {
    StructuralFeatures {
        avg_cyclomatic_complexity: 1.0,
        complexity_to_docstring_ratio: 100.0,
        over_explained_simple_functions: 1.0,
        generic_exception_ratio: 1.0,
        print_error_pattern_score: 1.0,
        unused_function_ratio: 1.0,
        unused_import_ratio: 1.0,
        unreachable_code_score: 1.0,
        missing_cleanup_score: 1.0,
        ..Default::default()
    }
}

fn agg(s: f64, t: f64, h: f64) -> HeuristicAggregator {
    HeuristicAggregator {
        stylometry_weight: s,
        structural_weight: t,
        history_weight: h,
        ..Default::default()
    }
}

#[test]
fn test_maxed_file_reaches_one_with_renormalized_weights() {
    let a = agg(0.4, 0.4, 0.2);
    let fs = a.aggregate_file(&maxed_sty(), &maxed_struct());
    assert!(
        (fs.ai_probability - 1.0).abs() < 1e-9,
        "{}",
        fs.ai_probability
    );
}

#[test]
fn test_zero_file_weights_do_not_divide_by_zero() {
    let a = agg(0.0, 0.0, 0.2);
    let fs = a.aggregate_file(&maxed_sty(), &maxed_struct());
    assert_eq!(fs.ai_probability, 0.0);
}

#[test]
fn test_history_weight_is_applied_to_repo_score() {
    let a = agg(0.4, 0.4, 0.2);
    // history features that score exactly 0.0
    let h = HistoryFeatures {
        author_diversity: 1.0,
        repo_age_days: 100.0,
        ..HistoryFeatures::default_non_git()
    };
    assert_eq!(a.score_history(&h), 0.0);
    let files = vec![FileScore {
        file_path: "a.py".into(),
        ai_probability: 1.0,
        stylometry_score: 1.0,
        structural_score: 1.0,
        ..Default::default()
    }];
    let repo = a.aggregate_repo(files, &h, 10, vec![("python".into(), 1)]);
    assert!(
        (repo.ai_probability - 0.8).abs() < 1e-9,
        "{}",
        repo.ai_probability
    );
}
