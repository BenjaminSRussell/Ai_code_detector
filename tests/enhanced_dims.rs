//! Port of tests/test_enhanced_dims.py (embedding/feature dims must line up).
use aicd::detector::{Detector, Options};
use aicd::model::Classifier;
use std::path::Path;

fn opts(model: Option<std::path::PathBuf>) -> Options {
    Options {
        use_ml: true,
        use_explanations: false,
        embedder: "hash".into(),
        ml_model_path: model,
        ..Default::default()
    }
}

#[test]
fn test_enhanced_mode_scores_every_file() {
    let tmp = tempfile::tempdir().unwrap();
    let ex = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    for name in ["sample_ai_code.py", "sample_human_code.py"] {
        std::fs::copy(ex.join(name), tmp.path().join(name)).unwrap();
    }
    let mut det = Detector::new(&opts(None)).unwrap();
    let score = det
        .analyze_repo(tmp.path().to_str().unwrap(), false)
        .unwrap();
    assert_eq!(score.total_files_analyzed, 2);
    assert!(
        score
            .file_scores
            .iter()
            .all(|fs| fs.ai_probability > 0.0 && fs.ai_probability < 1.0)
    );
}

#[test]
fn test_mismatched_model_fails_loudly() {
    let tmp = tempfile::tempdir().unwrap();
    let model = tmp.path().join("m.json");
    Classifier::new_default(768, 34).save(&model).unwrap();
    let err = Detector::new(&opts(Some(model))).err().expect("must fail");
    assert!(err.contains("Retrain"), "{err}");
}
