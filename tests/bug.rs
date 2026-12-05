//! Port of tests/test_bug.py.
use aicd::detector::{Detector, Options};
use aicd::filter::FileInfo;

#[test]
fn test_syntactically_incorrect_file() {
    let opts = Options {
        use_ml: false,
        use_explanations: false,
        strict_parse: true,
        ..Default::default()
    };
    let det = Detector::new(&opts).unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("bad_code.py");
    std::fs::write(&path, "def = 1").unwrap();
    let fi = FileInfo {
        path,
        relative_path: "bad_code.py".into(),
        language: "python".into(),
        line_count: 1,
        size_bytes: 10,
    };
    let fs = det.analyze_file(&fi);
    assert_eq!(fs.ai_probability, 0.0);
    // Python: feature_explanations == {"error": "AST parsing failed"}; the port stores it in `error`.
    assert_eq!(fs.error.as_deref(), Some("AST parsing failed"));
    assert!(fs.parse_failed);
}
