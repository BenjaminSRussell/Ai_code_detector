//! Per-file parity against the ORIGINAL Python implementation.
//!
//! `parity/golden_files.json` was produced by `parity/dump_python.py` run against the pre-conversion
//! commit (see parity/README.md): every feature, score, contribution and explanation for each file in
//! `parity/corpus`, in both `basic` (heuristics) and `enhanced` (ML + explanations) mode.

use aicd::config::{Config, default_value};
use aicd::detector::{Detector, Options};
use aicd::eval::file_info;
use serde_json::Value;
use std::path::PathBuf;

const TOL: f64 = 1e-9;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("parity")
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= TOL * (1.0 + b.abs())
}

fn cmp_map(path: &str, what: &str, got: &[(String, f64)], want: &Value, errs: &mut Vec<String>) {
    let want = want.as_object().unwrap();
    let got_keys: Vec<&str> = got.iter().map(|(k, _)| k.as_str()).collect();
    let mut want_keys: Vec<&str> = want.keys().map(String::as_str).collect();
    let mut gk = got_keys.clone();
    gk.sort();
    want_keys.sort();
    if gk != want_keys {
        errs.push(format!("{path} {what}: keys {got_keys:?} != {want_keys:?}"));
        return;
    }
    for (k, v) in got {
        let w = want[k].as_f64().unwrap();
        if !close(*v, w) {
            errs.push(format!("{path} {what}.{k}: rust {v} != python {w}"));
        }
    }
}

#[test]
fn per_file_scores_match_python() {
    let golden: Value =
        serde_json::from_str(&std::fs::read_to_string(root().join("golden_files.json")).unwrap())
            .unwrap();
    let golden = golden.as_object().unwrap();
    assert!(golden.len() >= 60, "golden file looks truncated");
    // These goldens were captured WITHOUT tree-sitter grammars, i.e. `ast_backend: python` (regex-only
    // features for non-Python files). The tree-sitter path is covered by tests/parity_treesitter.rs.
    let mk = |opts: Options| {
        let mut cfg = default_value();
        cfg["analysis"]["ast_backend"] = "python".into();
        Detector::with_config(Config::from_value(cfg).unwrap(), &opts).unwrap()
    };
    let basic = mk(Options {
        use_ml: false,
        use_explanations: false,
        ..Default::default()
    });
    let enhanced = mk(Options::default());
    let mut errs = vec![];
    for (rel, rec) in golden {
        let path = root().join("corpus").join(rel);
        let info = file_info(&path).unwrap();
        for (mode, det) in [("basic", &basic), ("enhanced", &enhanced)] {
            let s = det.analyze_file(&info);
            let w = &rec[mode];
            let tag = format!("{rel} [{mode}]");
            for (name, got, want) in [
                ("ai_probability", s.ai_probability, &w["ai_probability"]),
                (
                    "stylometry_score",
                    s.stylometry_score,
                    &w["stylometry_score"],
                ),
                (
                    "structural_score",
                    s.structural_score,
                    &w["structural_score"],
                ),
            ] {
                if !close(got, want.as_f64().unwrap()) {
                    errs.push(format!("{tag} {name}: rust {got} != python {want}"));
                }
            }
            cmp_map(
                &tag,
                "feature_explanations",
                &s.feature_explanations,
                &w["feature_explanations"],
                &mut errs,
            );
            cmp_map(
                &tag,
                "feature_contributions",
                &s.feature_contributions,
                &w["feature_contributions"],
                &mut errs,
            );
            if s.explanation.as_deref() != w["explanation"].as_str() {
                errs.push(format!(
                    "{tag} explanation: {:?} != {:?}",
                    s.explanation, w["explanation"]
                ));
            }
            let feats = s.features.as_ref().unwrap();
            for group in ["stylometry", "structural"] {
                for (k, wv) in w["features"][group].as_object().unwrap() {
                    let g = feats[group][k].as_f64().unwrap();
                    if !close(g, wv.as_f64().unwrap()) {
                        errs.push(format!(
                            "{tag} features.{group}.{k}: rust {g} != python {wv}"
                        ));
                    }
                }
            }
        }
    }
    assert!(
        errs.is_empty(),
        "{} mismatches vs Python:\n{}",
        errs.len(),
        errs.iter().take(60).cloned().collect::<Vec<_>>().join("\n")
    );
}
