//! `--embedder mlx` parity. The original `MLXCodeEmbedder` never runs a model (its load/encode code is
//! commented out) and always returns a deterministic 768-dim fallback embedding; this checks that
//! embedding and the resulting enhanced probability against `parity/golden_mlx.json`, captured from the
//! original (see parity/dump_python_mlx.py).

use aicd::detector::{Detector, Options};
use aicd::eval::file_info;
use aicd::util::read_text;
use serde_json::Value;
use std::path::PathBuf;

#[test]
fn mlx_embedder_matches_python() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("parity");
    let golden: Value =
        serde_json::from_str(&std::fs::read_to_string(root.join("golden_mlx.json")).unwrap())
            .unwrap();
    let golden = golden.as_object().unwrap();
    assert!(golden.len() >= 60);
    let det = Detector::new(&Options {
        embedder: "mlx".into(),
        use_explanations: false,
        ..Default::default()
    })
    .unwrap();
    assert_eq!(det.embedder.as_ref().unwrap().dim(), 768);
    let mut errs = vec![];
    for (rel, want) in golden {
        let path = root.join("corpus").join(rel);
        let code = read_text(&path).unwrap();
        let emb = det.embedder.as_ref().unwrap().embed(&code);
        let w = want["embedding"].as_array().unwrap();
        assert_eq!(emb.len(), w.len());
        for (i, (a, b)) in emb.iter().zip(w).enumerate() {
            let b = b.as_f64().unwrap();
            if (a - b).abs() > 1e-12 {
                errs.push(format!("{rel} emb[{i}]: {a} != {b}"));
                break;
            }
        }
        let s = det.analyze_file(&file_info(&path).unwrap());
        let wp = want["ai_probability"].as_f64().unwrap();
        if (s.ai_probability - wp).abs() > 1e-9 {
            errs.push(format!(
                "{rel} ai_probability: {} != {wp}",
                s.ai_probability
            ));
        }
    }
    assert!(errs.is_empty(), "{}", errs.join("\n"));
}
