//! Port of the root-level script test_quick.py (print-only demo parts dropped; the script had no
//! asserts, so the stated expectations below are hand-computed from the aggregator formula).
use aicd::aggregator::HeuristicAggregator;
use aicd::analysis::structural::StructuralFeatures;
use aicd::analysis::stylometry::{StylometricFeatures, StylometryAnalyzer};
use aicd::analysis::tokenizer::tokenize;

#[test]
fn test_quick_tokenizer() {
    let code = "\ndef hello():\n    # This is a comment\n    print(\"Hello, world!\")\n";
    let s = tokenize(code, "python");
    assert_eq!(s.comment_tokens.len(), 1);
    assert!(!s.identifier_tokens.is_empty());
}

#[test]
fn test_quick_stylometry() {
    let code = "\ndef process_data(data):\n    '''\n    This function processes the data.\n\n    Args:\n        data: The data to process\n\n    Returns:\n        The result\n    '''\n    result = data\n    return result\n";
    let f = StylometryAnalyzer::new(&[], &[])
        .unwrap()
        .analyze_file(code, "python", None);
    assert!(f.boilerplate_comment_score > 0.0);
    assert!(f.comment_to_code_ratio > 0.0);
    assert!(f.generic_name_ratio > 0.0);
}

#[test]
fn test_quick_aggregator() {
    let sty = StylometricFeatures {
        comment_to_code_ratio: 0.5,
        avg_comment_length: 100.0,
        boilerplate_comment_score: 0.8,
        tutorial_comment_score: 0.3,
        avg_identifier_length: 6.5,
        generic_name_ratio: 0.4,
        identifier_entropy: 2.5,
        indentation_consistency: 0.98,
        avg_line_length: 60.0,
        trailing_whitespace_ratio: 0.01,
        code_duplication_score: 0.3,
        intra_file_similarity: 0.2,
    };
    let st = StructuralFeatures {
        avg_cyclomatic_complexity: 2.5,
        complexity_to_docstring_ratio: 80.0,
        over_explained_simple_functions: 0.5,
        generic_exception_ratio: 0.6,
        print_error_pattern_score: 0.4,
        try_except_ratio: 0.7,
        unused_function_ratio: 0.3,
        unused_import_ratio: 0.2,
        unreachable_code_score: 0.1,
        rare_api_combination_score: 0.0,
        missing_cleanup_score: 0.2,
    };
    let fs = HeuristicAggregator::default().aggregate_file(&sty, &st);
    assert!(
        (fs.stylometry_score - 0.42).abs() < 1e-9,
        "{}",
        fs.stylometry_score
    );
    assert!(
        (fs.structural_score - 0.46).abs() < 1e-9,
        "{}",
        fs.structural_score
    );
    assert!(
        (fs.ai_probability - 0.44).abs() < 1e-9,
        "{}",
        fs.ai_probability
    );
}
