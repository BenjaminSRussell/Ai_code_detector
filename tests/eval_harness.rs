//! Port of tests/test_eval_harness.py (labeled eval harness, #11).

use aicd::eval::{calibration, confusion, load_manifest, roc_auc, roc_curve};
use assert_cmd::Command;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

fn manifest_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("datasets")
        .join("manifest.yaml")
}

fn approx(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

/// Independent O(n^2) Mann-Whitney AUC, standing in for `sklearn.metrics.roc_auc_score`
/// (sklearn is Python-only).
fn reference_auc(y: &[i32], p: &[f64]) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for i in 0..y.len() {
        for j in 0..y.len() {
            if y[i] == 1 && y[j] == 0 {
                den += 1.0;
                num += if p[i] > p[j] {
                    1.0
                } else if p[i] == p[j] {
                    0.5
                } else {
                    0.0
                };
            }
        }
    }
    num / den
}

#[test]
fn test_roc_auc_matches_sklearn_and_edge_cases() {
    // Python seeds random.Random(7) and compares to sklearn; here: a deterministic LCG and an
    // independent reference implementation, same shape of data (200 pts, rounded -> many ties).
    let mut s: u64 = 7;
    let mut rnd = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 33) as f64) / (1u64 << 31) as f64
    };
    let y: Vec<i32> = (0..200).map(|_| if rnd() < 0.5 { 0 } else { 1 }).collect();
    let p: Vec<f64> = y
        .iter()
        .map(|t| ((rnd() * 0.5 + 0.4 * *t as f64) * 100.0).round() / 100.0)
        .collect();
    let got = roc_auc(&y, &p).unwrap();
    assert!(approx(got, reference_auc(&y, &p), 1e-12), "{got}");
    assert!(got > 0.5 && got < 1.0);
    assert_eq!(roc_auc(&[0, 0, 1, 1], &[0.1, 0.2, 0.8, 0.9]), Some(1.0));
    assert_eq!(roc_auc(&[0, 0, 1, 1], &[0.9, 0.8, 0.2, 0.1]), Some(0.0));
    assert_eq!(roc_auc(&[0, 1], &[0.5, 0.5]), Some(0.5));
    assert_eq!(roc_auc(&[1, 1], &[0.2, 0.3]), None);
}

#[test]
fn test_roc_curve_runs_from_origin_to_one() {
    let pts = roc_curve(&[0, 1, 0, 1], &[0.1, 0.4, 0.35, 0.8]);
    assert_eq!(
        (&pts[0]["fpr"], &pts[0]["tpr"], &pts[0]["threshold"]),
        (&json!(0.0), &json!(0.0), &Value::Null)
    );
    let last = pts.last().unwrap();
    assert_eq!((&last["fpr"], &last["tpr"]), (&json!(1.0), &json!(1.0)));
    let th: Vec<&Value> = pts[1..].iter().map(|p| &p["threshold"]).collect();
    assert_eq!(
        th,
        vec![&json!(0.8), &json!(0.4), &json!(0.35), &json!(0.1)]
    );
    assert_eq!(pts[3], json!({"threshold": 0.35, "fpr": 0.5, "tpr": 1.0}));
}

#[test]
fn test_confusion_and_calibration() {
    let y = [0, 0, 1, 1];
    let p = [0.1, 0.6, 0.7, 1.0];
    let c = confusion(&y, &p, 0.5);
    assert_eq!(
        (&c["tp"], &c["fp"], &c["tn"], &c["fn"]),
        (&json!(2), &json!(1), &json!(1), &json!(0))
    );
    assert!(
        approx(c["precision"].as_f64().unwrap(), 2.0 / 3.0, 1e-9)
            && c["recall"] == json!(1.0)
            && c["accuracy"] == json!(0.75)
    );
    let (bins, ece, brier) = calibration(&y, &p, 2);
    let (lo, hi) = (&bins[0], &bins[1]);
    assert!(lo["count"] == 1 && lo["fraction_ai"] == json!(0.0));
    assert!(hi["count"] == 3 && approx(hi["mean_predicted"].as_f64().unwrap(), 0.7667, 1e-3)); // 1.0 lands in the top bin
    assert!(
        approx(
            ece,
            0.25 * 0.1 + 0.75 * (2.3f64 / 3.0 - 2.0 / 3.0).abs(),
            1e-9
        ),
        "{ece}"
    );
    assert!(approx(
        brier.unwrap(),
        (0.01 + 0.36 + 0.09 + 0.0) / 4.0,
        1e-9
    ));
}

fn write_manifest(dir: &Path, body: &str) -> PathBuf {
    std::fs::create_dir_all(dir.join("h")).unwrap();
    std::fs::create_dir_all(dir.join("a")).unwrap();
    for i in 0..3 {
        std::fs::write(
            dir.join("h").join(format!("h{i}.py")),
            format!("x{i} = {i}\n"),
        )
        .unwrap();
        std::fs::write(
            dir.join("a").join(format!("a{i}.py")),
            format!("y{i} = {i}\n"),
        )
        .unwrap();
    }
    let m = dir.join("m.yaml");
    std::fs::write(&m, body).unwrap();
    m
}

#[test]
fn test_manifest_globs_auto_split_and_errors() {
    let tmp = tempfile::tempdir().unwrap();
    let m = write_manifest(
        tmp.path(),
        "test_fraction: 0.5\nentries:\n  - {glob: 'h/*.py', label: human}\n  - {glob: 'a/*.py', label: 1, split: test}\n",
    );
    let entries = load_manifest(&m).unwrap();
    assert_eq!(entries.len(), 6);
    assert_eq!(entries.iter().map(|e| e.label).sum::<i32>(), 3);
    assert!(
        entries
            .iter()
            .filter(|e| e.label == 1)
            .all(|e| e.split == "test")
    );
    let again: Vec<String> = load_manifest(&m)
        .unwrap()
        .into_iter()
        .map(|e| e.split)
        .collect();
    assert_eq!(
        again,
        entries.iter().map(|e| e.split.clone()).collect::<Vec<_>>()
    ); // deterministic
    let rels: Vec<&str> = entries.iter().map(|e| e.rel.as_str()).collect();
    assert!(
        rels.contains(&"h/h0.py") && rels.contains(&"a/a2.py"),
        "{rels:?}"
    );
    for (body, msg) in [
        (
            "entries:\n  - {path: h/nope.py, label: ai}\n",
            "no such file",
        ),
        (
            "entries:\n  - {path: h/h0.py, label: robot}\n",
            "label must be",
        ),
        (
            "entries:\n  - {glob: 'zzz/*.py', label: ai}\n",
            "matched nothing",
        ),
        ("entries:\n  - {label: ai}\n", "needs `path` or `glob`"),
        (
            "entries:\n  - {path: h/h0.py, label: ai, split: dev}\n",
            "split must be",
        ),
        ("name: x\n", "entries"),
    ] {
        let m = write_manifest(tmp.path(), body);
        let err = load_manifest(&m)
            .err()
            .unwrap_or_else(|| panic!("expected error for {body:?}"));
        assert!(err.contains(msg), "{body:?}: {err:?} lacks {msg:?}");
    }
}

fn aicd() -> Command {
    Command::cargo_bin("aicd").unwrap()
}

/// Python runs `scripts/eval_harness.py`; the Rust port has no separate script, only `aicd eval`
/// (which is what the script wraps), so the same assertions run through the binary.
#[test]
fn test_script_on_fixture_manifest_writes_metrics() {
    let tmp = tempfile::tempdir().unwrap();
    let out = tmp.path().join("eval");
    let t0 = std::time::Instant::now();
    aicd()
        .current_dir(tmp.path())
        .args(["eval", "--manifest"])
        .arg(manifest_path())
        .arg("--out")
        .arg(&out)
        .args(["--train", "-q"])
        .assert()
        .success();
    // Same 30s budget as the Python test.
    assert!(t0.elapsed().as_secs() < 30, "{:?}", t0.elapsed());
    let data: Value =
        serde_json::from_str(&std::fs::read_to_string(out.join("metrics.json")).unwrap()).unwrap();
    assert_eq!(
        data["dataset"],
        json!({"n": 12, "n_ai": 6, "n_human": 6, "train": 8, "test": 4})
    );
    let (basic, trained) = (&data["scorers"]["basic"], &data["scorers"]["trained"]);
    assert!(basic["evaluated_on"] == "all" && basic["n"] == 12);
    assert!(trained["evaluated_on"] == "test" && trained["n"] == 4 && trained["n_train"] == 8);
    for m in [basic, trained] {
        for k in ["roc_auc", "brier", "ece"] {
            let v = m[k].as_f64().unwrap_or_else(|| panic!("{k} not a number"));
            assert!((0.0..=1.0).contains(&v), "{k}={v}");
        }
        for k in ["tp", "fp", "tn", "fn", "precision", "recall", "f1"] {
            assert!(m["confusion"].get(k).is_some(), "confusion missing {k}");
        }
    }
    assert!(data["caveats"].as_array().is_some_and(|c| !c.is_empty()));
    for name in [
        "predictions.csv",
        "roc_basic.csv",
        "calibration_basic.csv",
        "roc_trained.csv",
        "summary.md",
        "model.json",
    ] {
        assert!(out.join(name).is_file(), "{name}");
    }
    let csv = std::fs::read_to_string(out.join("predictions.csv")).unwrap();
    let rows: Vec<&str> = csv.lines().collect();
    assert_eq!(rows[0], "path,label,split,source,basic,trained");
    assert_eq!(rows.len(), 13);
    assert!(
        std::fs::read_to_string(out.join("summary.md"))
            .unwrap()
            .contains("not proof")
    );
}

struct Remove(PathBuf);
impl Drop for Remove {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn test_cli_eval_with_saved_model_and_min_auc() {
    let tmp = tempfile::tempdir().unwrap();
    let out = tmp.path().join("eval");
    aicd()
        .args(["eval", "-m"])
        .arg(manifest_path())
        .arg("-o")
        .arg(&out)
        .args(["--train", "-q"])
        .assert()
        .success();
    let e2 = tmp.path().join("e2");
    aicd()
        .args(["eval", "-m"])
        .arg(manifest_path())
        .arg("-o")
        .arg(&e2)
        .arg("-q")
        .arg("--model")
        .arg(out.join("model.json"))
        .args(["--min-auc", "0"])
        .assert()
        .success();
    let m: Value =
        serde_json::from_str(&std::fs::read_to_string(e2.join("metrics.json")).unwrap()).unwrap();
    let mut keys: Vec<&String> = m["scorers"].as_object().unwrap().keys().collect();
    keys.sort();
    assert_eq!(keys, ["basic", "model"]);

    // Same files, labels swapped: AUC collapses and --min-auc fails the run.
    let flipped = std::fs::read_to_string(manifest_path())
        .unwrap()
        .replace("label: human", "label: TMP")
        .replace("label: ai", "label: human")
        .replace("label: TMP", "label: ai");
    let fm = manifest_path()
        .parent()
        .unwrap()
        .join("_flipped_test_manifest_rust_eval.yaml");
    let _guard = Remove(fm.clone());
    std::fs::write(&fm, flipped).unwrap();
    aicd()
        .args(["eval", "-m"])
        .arg(&fm)
        .arg("-o")
        .arg(tmp.path().join("e3"))
        .arg("-q")
        .args(["--min-auc", "0.5"])
        .assert()
        .code(1);

    let empty = write_manifest(tmp.path(), "entries: []\n");
    let bad = aicd()
        .args(["eval", "-m"])
        .arg(&empty)
        .arg("-o")
        .arg(tmp.path().join("e4"))
        .arg("-q")
        .assert()
        .code(1);
    let o = bad.get_output();
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
    assert!(text.contains("no files"), "{text}");
}
