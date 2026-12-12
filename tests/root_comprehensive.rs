//! Port of the root-level script test_comprehensive.py (print-only demo parts dropped).
use aicd::aggregator::HeuristicAggregator;
use aicd::analysis::pyast::parse_python;
use aicd::analysis::structural::{self, StructuralFeatures};
use aicd::analysis::stylometry::{StylometricFeatures, StylometryAnalyzer};
use aicd::analysis::tokenizer::tokenize;
use aicd::filter::{FileFilter, language_distribution};
use std::path::{Path, PathBuf};

#[test]
fn test_comprehensive_file_filter() {
    let mut ff = FileFilter::new(
        vec![".py".into(), ".js".into()],
        vec!["node_modules".into(), "__pycache__".into()],
        1.0,
    );
    let tmp = tempfile::tempdir().unwrap();
    let d = tmp.path();
    std::fs::write(d.join("test.py"), "print('hello')").unwrap();
    std::fs::write(d.join("test.js"), "console.log('hello')").unwrap();
    std::fs::write(d.join("test.txt"), "ignored").unwrap();
    std::fs::create_dir(d.join("node_modules")).unwrap();
    std::fs::write(d.join("node_modules").join("lib.js"), "ignored").unwrap();
    let files = ff.scan_directory(d).unwrap();
    assert_eq!(files.len(), 2);
    assert!(
        files
            .iter()
            .all(|f| f.language == "python" || f.language == "javascript")
    );
    let dist = language_distribution(&files);
    let get = |k: &str| dist.iter().find(|(l, _)| l == k).map(|x| x.1);
    assert_eq!(get("python"), Some(1));
    assert_eq!(get("javascript"), Some(1));
}

#[test]
fn test_comprehensive_tokenizer() {
    let code = "\n# This is a comment\ndef process_data(data):\n    '''Docstring here'''\n    result = data\n    return result\n";
    let s = tokenize(code, "python");
    assert!(s.token_entropy > 0.0); // Python: total_tokens > 0 (no such field in the port)
    assert!(s.comment_tokens.len() >= 2); // line comment + docstring
    assert!(s.identifier_tokens.iter().any(|t| t == "result"));
    assert!(s.identifier_tokens.iter().any(|t| t == "data"));
}

#[test]
fn test_comprehensive_ast_parser() {
    let code = "\nclass DataProcessor:\n    '''A data processor class.'''\n\n    def __init__(self):\n        self.data = None\n\n    def process(self, data):\n        '''Process the data.'''\n        return data\n\ndef helper_function(x):\n    '''Helper function.'''\n    return x * 2\n";
    let ast = parse_python(PathBuf::from("test.py"), code).unwrap();
    // Python also asserted classes[0].name == "DataProcessor"; ClassInfo in the port has no name.
    assert_eq!(ast.classes.len(), 1);
    assert_eq!(ast.classes[0].methods.len(), 2);
    assert_eq!(ast.functions.len(), 1);
    assert_eq!(ast.functions[0].name, "helper_function");
}

#[test]
fn test_comprehensive_stylometry_analyzer() {
    let code = "\ndef process_data(data):\n    '''\n    This function processes the input data.\n\n    Args:\n        data: The data to process\n\n    Returns:\n        The processed result\n    '''\n    result = data\n    temp = result\n    return temp\n";
    let f = StylometryAnalyzer::new(&[], &[])
        .unwrap()
        .analyze_file(code, "python", None);
    assert!(
        f.boilerplate_comment_score > 0.5,
        "{}",
        f.boilerplate_comment_score
    );
    assert!(f.generic_name_ratio > 0.3, "{}", f.generic_name_ratio);
}

#[test]
fn test_comprehensive_structural_analyzer() {
    let code = "\ndef handle_request(request):\n    try:\n        result = process(request)\n        return result\n    except Exception as e:\n        print(f\"An error occurred: {e}\")\n        return None\n\ndef unused_helper():\n    pass\n";
    let ast = parse_python(PathBuf::from("test.py"), code).unwrap();
    let f = structural::analyze_file(code, Some(&ast));
    assert!(f.generic_exception_ratio > 0.0);
    assert!(f.print_error_pattern_score > 0.0);
}

#[test]
fn test_comprehensive_history_analyzer() {
    // Python script skipped this one ("verified in full pipeline"); nothing to port.
}

#[test]
fn test_comprehensive_aggregator() {
    let sty = StylometricFeatures {
        comment_to_code_ratio: 0.6,
        avg_comment_length: 120.0,
        boilerplate_comment_score: 0.9,
        tutorial_comment_score: 0.4,
        avg_identifier_length: 6.5,
        generic_name_ratio: 0.5,
        identifier_entropy: 2.0,
        indentation_consistency: 0.99,
        avg_line_length: 65.0,
        trailing_whitespace_ratio: 0.01,
        code_duplication_score: 0.4,
        intra_file_similarity: 0.3,
    };
    let st = StructuralFeatures {
        avg_cyclomatic_complexity: 2.0,
        complexity_to_docstring_ratio: 100.0,
        over_explained_simple_functions: 0.6,
        generic_exception_ratio: 0.7,
        print_error_pattern_score: 0.5,
        try_except_ratio: 0.8,
        unused_function_ratio: 0.4,
        unused_import_ratio: 0.3,
        unreachable_code_score: 0.1,
        rare_api_combination_score: 0.0,
        missing_cleanup_score: 0.2,
    };
    let fs = HeuristicAggregator::default().aggregate_file(&sty, &st);
    assert!(fs.ai_probability > 0.3);
    assert!(!fs.feature_explanations.is_empty());
}

#[test]
#[ignore = "NOT ported: legacy JSONReporter/MarkdownReporter (only the enhanced reporters exist in the Rust crate)"]
fn test_comprehensive_report_generators() {}

#[test]
fn test_comprehensive_end_to_end_on_samples() {
    let ex = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    if !ex.join("sample_ai_code.py").exists() {
        return;
    }
    let mut ff = FileFilter::new(vec![".py".into()], vec!["__pycache__".into()], 1.0);
    let files: Vec<_> = ff
        .scan_directory(&ex)
        .unwrap()
        .into_iter()
        .filter(|f| f.path.to_string_lossy().contains("sample"))
        .collect();
    assert_eq!(files.len(), 2);
    let sa = StylometryAnalyzer::new(&[], &[]).unwrap();
    let agg = HeuristicAggregator::default();
    for fi in files {
        let code = std::fs::read_to_string(&fi.path).unwrap();
        let ast = parse_python(fi.path.clone(), &code).unwrap();
        let s = sa.analyze_file(&code, &fi.language, Some(&ast));
        let t = structural::analyze_file(&code, Some(&ast));
        let fs = agg.aggregate_file(&s, &t);
        assert!(
            (0.0..=1.0).contains(&fs.ai_probability),
            "{}",
            fi.relative_path
        );
    }
}
