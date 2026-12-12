//! Port of tests/test_basic.py.
use aicd::analysis::pyast::parse_python;
use aicd::analysis::structural;
use aicd::analysis::stylometry::StylometryAnalyzer;
use aicd::analysis::tokenizer::tokenize;
use aicd::detector::{Detector, Options};
use std::path::{Path, PathBuf};

#[test]
fn test_tokenizer() {
    let code = "\ndef hello():\n    # This is a comment\n    print(\"Hello, world!\")\n    ";
    let stats = tokenize(code, "python");
    // Python asserted `total_tokens > 0`; the port's TokenStats has no total_tokens field,
    // so identifiers/entropy stand in for "tokens were produced".
    assert!(!stats.identifier_tokens.is_empty());
    assert!(stats.token_entropy > 0.0);
    assert!(!stats.comment_tokens.is_empty());
}

#[test]
fn test_ast_parser() {
    let code =
        "\ndef process_data(data):\n    '''This function processes data.'''\n    return data\n    ";
    let ast = parse_python(PathBuf::from("test.py"), code).unwrap();
    assert_eq!(ast.functions.len(), 1);
    assert_eq!(ast.functions[0].name, "process_data");
    assert!(ast.functions[0].docstring.is_some());
}

#[test]
fn test_stylometry_analyzer() {
    let analyzer = StylometryAnalyzer::new(&[], &[]).unwrap();
    let ai_code = "\ndef process_data(data):\n    '''\n    This function processes the data.\n\n    Args:\n        data: The data to process\n\n    Returns:\n        The result\n    '''\n    result = data\n    return result\n    ";
    let f = analyzer.analyze_file(ai_code, "python", None);
    assert!(f.boilerplate_comment_score > 0.0);
}

#[test]
fn test_structural_analyzer() {
    let code = "\ndef handle_request():\n    try:\n        result = do_something()\n    except Exception as e:\n        print(f\"An error occurred: {e}\")\n    ";
    let f = structural::analyze_file(code, None);
    assert!(f.generic_exception_ratio > 0.0);
}

#[test]
fn test_ai_vs_human_samples() {
    let ex = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let (ai, human) = (
        ex.join("sample_ai_code.py"),
        ex.join("sample_human_code.py"),
    );
    if !(ai.exists() && human.exists()) {
        return; // Python skipped the body when the samples were absent
    }
    let tmp = tempfile::tempdir().unwrap();
    let ai_dir = tmp.path().join("ai_repo");
    let human_dir = tmp.path().join("human_repo");
    std::fs::create_dir(&ai_dir).unwrap();
    std::fs::create_dir(&human_dir).unwrap();
    std::fs::copy(&ai, ai_dir.join("code.py")).unwrap();
    std::fs::copy(&human, human_dir.join("code.py")).unwrap();
    // legacy `AICodeDetector`
    let opts = Options {
        use_ml: false,
        use_explanations: false,
        strict_parse: true,
        ..Default::default()
    };
    let mut det = Detector::new(&opts).unwrap();
    let ai_score = det.analyze_repo(ai_dir.to_str().unwrap(), false).unwrap();
    let human_score = det
        .analyze_repo(human_dir.to_str().unwrap(), false)
        .unwrap();
    println!("AI score: {}", ai_score.ai_probability);
    println!("Human score: {}", human_score.ai_probability);
    assert!(ai_score.ai_probability > 0.3);
}
