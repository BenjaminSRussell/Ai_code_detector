//! Port of the root-level script test_enhanced.py (Phase 2+3: embedder, classifier, explainer,
//! enhanced detector, enhanced reporters). Print-only summary sections dropped.
use aicd::aggregator::{FileScore, RepoScore};
use aicd::detector::{Detector, Options};
use aicd::explainer::explain;
use aicd::model::{Classifier, HashEmbedder};
use aicd::report::{enhanced_json, enhanced_markdown};

const TEST_CODE: &str = "\ndef process_data(data):\n    result = data\n    return result\n";

#[test]
fn test_enhanced_embedder_hash_768() {
    let e = HashEmbedder { dim: 768 }.embed(TEST_CODE);
    assert_eq!(e.len(), 768);
    assert!(e.iter().all(|x| x.is_finite()));
}

#[test]
fn test_enhanced_ml_classifier_predicts_probability() {
    let e = HashEmbedder { dim: 768 }.embed(TEST_CODE);
    let c = Classifier::new_default(768, 34);
    let p = c.predict(&e, &vec![0.5; 34]);
    assert!((0.0..=1.0).contains(&p));
}

#[test]
fn test_enhanced_template_explainer() {
    let feats = vec![
        ("boilerplate_comments".to_string(), 0.9),
        ("generic_naming".to_string(), 0.6),
        ("over_explained_functions".to_string(), 0.7),
    ];
    let s = explain(0.85, &feats, 3);
    assert!(s.chars().count() > 50);
}

#[test]
fn test_enhanced_detector_initializes() {
    // Python wrapped this in try/except; with the hash embedder + template explainer it must work.
    let opts = Options {
        use_ml: true,
        use_explanations: true,
        embedder: "hash".into(),
        explainer: "template".into(),
        ..Default::default()
    };
    assert!(Detector::new(&opts).is_ok());
}

#[test]
fn test_enhanced_reporters() {
    let feats = vec![
        ("boilerplate_comments".to_string(), 0.9),
        ("generic_naming".to_string(), 0.6),
    ];
    let explanation = explain(0.85, &feats, 3);
    let fs = FileScore {
        file_path: "test.py".into(),
        ai_probability: 0.85,
        stylometry_score: 0.80,
        structural_score: 0.90,
        feature_explanations: feats,
        explanation: Some(explanation.clone()),
        ..Default::default()
    };
    let rs = RepoScore {
        repo_path: "/test/repo".into(),
        ai_probability: 0.85,
        confidence: 0.90,
        stylometry_score: 0.80,
        structural_score: 0.90,
        history_score: 0.75,
        file_scores: vec![fs],
        top_suspicious_files: vec!["test.py".into()],
        total_files_analyzed: 1,
        total_lines_analyzed: 100,
        language_distribution: vec![("python".into(), 1)],
        ..Default::default()
    };
    let j = enhanced_json(&rs);
    assert!(
        j["file_details"][0]
            .get("natural_language_explanation")
            .is_some()
    );
    assert_eq!(j["summary"]["detection_mode"], "enhanced");

    let md = enhanced_markdown(&rs);
    assert!(md.contains("Enhanced"));
    assert!(md.contains(&explanation));
    assert!(md.contains("Phase 2"));
    assert!(md.contains("Phase 3"));
}
