//! Labeled evaluation harness (port of `evaluation.py`): ROC AUC, calibration, confusion matrix.

use crate::analysis::pyast;
use crate::analysis::structural;
use crate::detector::{Detector, Options, feature_vector};
use crate::filter::{FileInfo, language_for, suffix_of};
use crate::model::Classifier;
use crate::util::{json_pretty, read_text, set_quiet};
use serde_json::{Map, Value, json};
use sha1::{Digest, Sha1};
use std::path::{Path, PathBuf};

pub const CAVEATS: &[&str] = &[
    "Scores are probabilistic signals, not proof of authorship.",
    "Metrics only describe this dataset; small or synthetic sets (like datasets/manifest.yaml) say nothing about real-world accuracy.",
    "Style-based detectors are easy to evade and can flag terse or heavily commented human code.",
];

#[derive(Debug, Clone)]
pub struct Entry {
    pub path: PathBuf,
    pub rel: String,
    pub label: i32,
    pub split: String,
    pub source: String,
}

fn auto_split(rel: &str, frac: f64) -> &'static str {
    let mut h = Sha1::new();
    h.update(rel.as_bytes());
    let d: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
    let v = u64::from_str_radix(&d[..8], 16).unwrap() as f64 / 4294967295.0;
    if v < frac { "test" } else { "train" }
}

fn label_of(v: &serde_yaml::Value) -> Option<i32> {
    match v {
        serde_yaml::Value::String(s) => match s.as_str() {
            "human" | "0" => Some(0),
            "ai" | "1" => Some(1),
            _ => None,
        },
        serde_yaml::Value::Number(n) => match n.as_i64() {
            Some(0) => Some(0),
            Some(1) => Some(1),
            _ => None,
        },
        _ => None,
    }
}

pub fn load_manifest(path: &Path) -> Result<Vec<Entry>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read manifest {}: {e}", path.display()))?;
    let data: serde_yaml::Value = serde_yaml::from_str(&text)
        .map_err(|e| format!("cannot read manifest {}: {e}", path.display()))?;
    let entries = data
        .get("entries")
        .and_then(|e| e.as_sequence())
        .ok_or("manifest needs a top-level `entries:` list")?;
    let base = path.parent().map(Path::to_path_buf).unwrap_or_default();
    let base = if base.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        base
    };
    let frac = data
        .get("test_fraction")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.3);
    let base_abs = crate::git::resolve(&base);
    let mut out: Vec<Entry> = vec![];
    for (i, raw) in entries.iter().enumerate() {
        let i = i + 1;
        if !raw.is_mapping() {
            return Err(format!("entry {i}: expected a mapping"));
        }
        let label = raw.get("label").and_then(label_of).ok_or_else(|| {
            format!(
                "entry {i}: label must be human|ai (got {:?})",
                raw.get("label")
            )
        })?;
        let split = match raw.get("split") {
            None | Some(serde_yaml::Value::Null) => None,
            Some(s) => match s.as_str() {
                Some(x @ ("train" | "test")) => Some(x.to_string()),
                _ => return Err(format!("entry {i}: split must be train|test (got {s:?})")),
            },
        };
        let files: Vec<PathBuf> = if let Some(p) = raw.get("path").and_then(|v| v.as_str()) {
            let f = base.join(p);
            if !f.is_file() {
                return Err(format!("entry {i}: no such file {p}"));
            }
            vec![f]
        } else if let Some(g) = raw.get("glob").and_then(|v| v.as_str()) {
            let pat = base.join(g).to_string_lossy().into_owned();
            let mut v: Vec<PathBuf> = glob::glob(&pat)
                .map_err(|e| e.to_string())?
                .flatten()
                .filter(|p| p.is_file())
                .collect();
            v.sort();
            if v.is_empty() {
                return Err(format!("entry {i}: glob {g:?} matched nothing"));
            }
            v
        } else {
            return Err(format!("entry {i}: needs `path` or `glob`"));
        };
        for f in files {
            let f = crate::git::resolve(&f);
            let rel = relative(&f, &base_abs);
            let e = Entry {
                rel: rel.clone(),
                label,
                split: split
                    .clone()
                    .unwrap_or_else(|| auto_split(&rel, frac).to_string()),
                source: raw
                    .get("source")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                path: f,
            };
            if let Some(slot) = out.iter_mut().find(|x| x.path == e.path) {
                *slot = e;
            } else {
                out.push(e);
            }
        }
    }
    if out.is_empty() {
        return Err("manifest has no files".into());
    }
    Ok(out)
}

/// `os.path.relpath(f, base)` as POSIX.
fn relative(f: &Path, base: &Path) -> String {
    let fc: Vec<_> = f.components().collect();
    let bc: Vec<_> = base.components().collect();
    let common = fc.iter().zip(&bc).take_while(|(a, b)| a == b).count();
    let mut parts: Vec<String> = vec![];
    for _ in common..bc.len() {
        parts.push("..".into());
    }
    for c in &fc[common..] {
        parts.push(c.as_os_str().to_string_lossy().into_owned());
    }
    parts.join("/")
}

// ---- metrics -----------------------------------------------------------------

pub fn roc_auc(y: &[i32], p: &[f64]) -> Option<f64> {
    let pos: Vec<f64> = p
        .iter()
        .zip(y)
        .filter(|(_, t)| **t == 1)
        .map(|(s, _)| *s)
        .collect();
    let neg: Vec<f64> = p
        .iter()
        .zip(y)
        .filter(|(_, t)| **t == 0)
        .map(|(s, _)| *s)
        .collect();
    if pos.is_empty() || neg.is_empty() {
        return None;
    }
    let mut wins = 0.0;
    for a in &pos {
        for b in &neg {
            wins += if a > b {
                1.0
            } else if a == b {
                0.5
            } else {
                0.0
            };
        }
    }
    Some(wins / (pos.len() * neg.len()) as f64)
}

pub fn roc_curve(y: &[i32], p: &[f64]) -> Vec<Value> {
    let pp = y.iter().sum::<i32>() as f64;
    let nn = y.len() as f64 - pp;
    let mut pts = vec![json!({"threshold": null, "fpr": 0.0, "tpr": 0.0})];
    let mut th: Vec<f64> = p.to_vec();
    th.sort_by(|a, b| b.partial_cmp(a).unwrap());
    th.dedup();
    for t in th {
        let tp = p
            .iter()
            .zip(y)
            .filter(|(s, l)| **s >= t && **l == 1)
            .count() as f64;
        let fp = p
            .iter()
            .zip(y)
            .filter(|(s, l)| **s >= t && **l == 0)
            .count() as f64;
        pts.push(json!({"threshold": t, "fpr": if nn > 0.0 { fp / nn } else { 0.0 }, "tpr": if pp > 0.0 { tp / pp } else { 0.0 }}));
    }
    pts
}

pub fn confusion(y: &[i32], p: &[f64], t: f64) -> Value {
    let c = |pred: bool, lab: i32| {
        p.iter()
            .zip(y)
            .filter(|(s, l)| (**s >= t) == pred && **l == lab)
            .count()
    };
    let (tp, fp, fnn, tn) = (c(true, 1), c(true, 0), c(false, 1), c(false, 0));
    let prec = if tp + fp > 0 {
        tp as f64 / (tp + fp) as f64
    } else {
        0.0
    };
    let rec = if tp + fnn > 0 {
        tp as f64 / (tp + fnn) as f64
    } else {
        0.0
    };
    json!({"threshold": t, "tp": tp, "fp": fp, "tn": tn, "fn": fnn,
           "accuracy": if y.is_empty() { 0.0 } else { (tp + tn) as f64 / y.len() as f64 },
           "precision": prec, "recall": rec,
           "f1": if prec + rec > 0.0 { 2.0 * prec * rec / (prec + rec) } else { 0.0 }})
}

pub fn calibration(y: &[i32], p: &[f64], bins: usize) -> (Vec<Value>, f64, Option<f64>) {
    let n = y.len();
    let mut rows = vec![];
    let mut ece = 0.0;
    for b in 0..bins {
        let lo = b as f64 / bins as f64;
        let hi = (b + 1) as f64 / bins as f64;
        let idx: Vec<usize> = (0..n)
            .filter(|&i| (lo <= p[i] && p[i] < hi) || (b == bins - 1 && p[i] == 1.0))
            .collect();
        if idx.is_empty() {
            rows.push(json!({"bin_lo": lo, "bin_hi": hi, "count": 0, "mean_predicted": null, "fraction_ai": null}));
            continue;
        }
        let mp = idx.iter().map(|&i| p[i]).sum::<f64>() / idx.len() as f64;
        let fa = idx.iter().map(|&i| y[i] as f64).sum::<f64>() / idx.len() as f64;
        ece += idx.len() as f64 / n as f64 * (mp - fa).abs();
        rows.push(json!({"bin_lo": lo, "bin_hi": hi, "count": idx.len(), "mean_predicted": mp, "fraction_ai": fa}));
    }
    let brier = (n > 0).then(|| {
        p.iter()
            .zip(y)
            .map(|(s, l)| (s - *l as f64).powi(2))
            .sum::<f64>()
            / n as f64
    });
    (rows, ece, brier)
}

pub fn metrics(y: &[i32], p: &[f64], threshold: f64, bins: usize) -> Map<String, Value> {
    let (cal, ece, brier) = calibration(y, p, bins);
    let n_ai = y.iter().sum::<i32>();
    let mut m = Map::new();
    m.insert("n".into(), json!(y.len()));
    m.insert("n_ai".into(), json!(n_ai));
    m.insert("n_human".into(), json!(y.len() as i32 - n_ai));
    m.insert("roc_auc".into(), json!(roc_auc(y, p)));
    m.insert("brier".into(), json!(brier));
    m.insert("ece".into(), json!(ece));
    m.insert("confusion".into(), confusion(y, p, threshold));
    m.insert("calibration".into(), Value::Array(cal));
    m.insert("roc".into(), Value::Array(roc_curve(y, p)));
    m
}

// ---- scoring -------------------------------------------------------------------

pub fn file_info(path: &Path) -> Result<FileInfo, String> {
    let text = read_text(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    Ok(FileInfo {
        path: path.to_path_buf(),
        relative_path: name.clone(),
        language: language_for(suffix_of(&name)).to_string(),
        size_bytes: std::fs::metadata(path).map(|m| m.len()).unwrap_or(0),
        line_count: text.matches('\n').count() + 1,
    })
}

/// `(embedding, feature_vector)` exactly as `aicd train` / enhanced scoring compute them.
pub fn featurize(det: &Detector, path: &Path) -> Result<(Vec<f64>, Vec<f64>), String> {
    let info = file_info(path)?;
    let code = read_text(path).map_err(|e| e.to_string())?;
    let ast = pyast::parse_for_backend(
        &info.language,
        &det.config.ast_backend,
        path.to_path_buf(),
        &code,
    )
    .ok()
    .flatten();
    let sty = det
        .stylometry
        .analyze_file(&code, &info.language, ast.as_ref());
    let st = structural::analyze_file(&code, ast.as_ref());
    let emb = det
        .embedder
        .as_ref()
        .ok_or("embedder disabled")?
        .embed(&code);
    Ok((emb, feature_vector(&sty, &st)))
}

pub fn score_files(
    paths: &[&Path],
    use_ml: bool,
    model: Option<&Path>,
    config: Option<&Path>,
) -> Result<Vec<f64>, String> {
    let det = Detector::new(&Options {
        config: config.map(Path::to_path_buf),
        use_ml,
        use_explanations: false,
        ml_model_path: model.map(Path::to_path_buf),
        ..Default::default()
    })?;
    paths
        .iter()
        .map(|p| Ok(det.analyze_file(&file_info(p)?).ai_probability))
        .collect()
}

pub fn train_model(
    entries: &[&Entry],
    out: &Path,
    epochs: usize,
    lr: f64,
    config: Option<&Path>,
) -> Result<Map<String, Value>, String> {
    if !entries.iter().any(|e| e.label == 0) || !entries.iter().any(|e| e.label == 1) {
        return Err("train split needs at least one human and one ai file".into());
    }
    let det = Detector::new(&Options {
        config: config.map(Path::to_path_buf),
        use_ml: true,
        use_explanations: false,
        ..Default::default()
    })?;
    let mut x = vec![];
    for e in entries {
        x.push(featurize(&det, &e.path)?);
    }
    let mut clf = Classifier::new_default(x[0].0.len(), x[0].1.len());
    let (emb, feat): (Vec<_>, Vec<_>) = x.into_iter().unzip();
    let labels: Vec<i32> = entries.iter().map(|e| e.label).collect();
    let (loss, acc) = clf.train(&emb, &feat, &labels, epochs, lr);
    clf.save(out)?;
    let mut m = Map::new();
    m.insert("n_train".into(), json!(entries.len()));
    m.insert("epochs".into(), json!(epochs));
    m.insert("learning_rate".into(), json!(lr));
    m.insert("final_loss".into(), json!(loss.last()));
    m.insert("train_accuracy".into(), json!(acc.last()));
    Ok(m)
}

pub struct RunOptions<'a> {
    pub manifest: &'a Path,
    pub out: &'a Path,
    pub threshold: f64,
    pub bins: usize,
    pub train: bool,
    pub model: Option<&'a Path>,
    pub epochs: usize,
    pub config: Option<&'a Path>,
}

pub fn run(o: &RunOptions) -> Result<Value, String> {
    set_quiet(true);
    let r = run_inner(o);
    set_quiet(false);
    r
}

fn run_inner(o: &RunOptions) -> Result<Value, String> {
    let entries = load_manifest(o.manifest)?;
    std::fs::create_dir_all(o.out).map_err(|e| e.to_string())?;
    let y_all: Vec<i32> = entries.iter().map(|e| e.label).collect();
    let n_ai: i32 = y_all.iter().sum();
    let mut preds: Vec<Map<String, Value>> = entries.iter().map(|_| Map::new()).collect();
    let mut scorers = Map::new();
    let paths: Vec<&Path> = entries.iter().map(|e| e.path.as_path()).collect();
    let basic = score_files(&paths, false, None, o.config)?;
    let mut m = Map::new();
    m.insert("evaluated_on".into(), json!("all"));
    m.extend(metrics(&y_all, &basic, o.threshold, o.bins));
    scorers.insert("basic".into(), Value::Object(m));
    for (i, s) in basic.iter().enumerate() {
        preds[i].insert("basic".into(), json!(s));
    }
    let test_idx: Vec<usize> = (0..entries.len())
        .filter(|&i| entries[i].split == "test")
        .collect();
    let mut runs: Vec<(&str, PathBuf, Map<String, Value>)> = vec![];
    if o.train {
        let model_out = o.out.join("model.json");
        let train: Vec<&Entry> = entries.iter().filter(|e| e.split == "train").collect();
        let info = train_model(&train, &model_out, o.epochs, 0.05, o.config)?;
        runs.push(("trained", model_out, info));
    }
    if let Some(mp) = o.model {
        let mut i = Map::new();
        i.insert("model".into(), json!(mp.display().to_string()));
        runs.push(("model", mp.to_path_buf(), i));
    }
    for (name, mpath, info) in runs {
        if test_idx.is_empty() {
            return Err(format!(
                "{name}: manifest has no `test` split to evaluate on"
            ));
        }
        let tp: Vec<&Path> = test_idx
            .iter()
            .map(|&i| entries[i].path.as_path())
            .collect();
        let scores = score_files(&tp, true, Some(&mpath), o.config)?;
        let ty: Vec<i32> = test_idx.iter().map(|&i| entries[i].label).collect();
        let mut m = Map::new();
        m.insert("evaluated_on".into(), json!("test"));
        m.insert("model_path".into(), json!(mpath.display().to_string()));
        m.extend(info);
        m.extend(metrics(&ty, &scores, o.threshold, o.bins));
        scorers.insert(name.into(), Value::Object(m));
        for (k, &i) in test_idx.iter().enumerate() {
            preds[i].insert(name.into(), json!(scores[k]));
        }
    }
    let result = json!({
        "manifest": o.manifest.display().to_string(), "threshold": o.threshold, "bins": o.bins,
        "dataset": {"n": entries.len(), "n_ai": n_ai, "n_human": entries.len() as i32 - n_ai,
                    "train": entries.iter().filter(|e| e.split == "train").count(),
                    "test": entries.iter().filter(|e| e.split == "test").count()},
        "scorers": scorers, "caveats": CAVEATS,
    });
    write_outputs(o.out, &entries, &preds, &result)?;
    Ok(result)
}

fn pyf(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::Number(n) => match n.as_f64() {
            Some(f) if n.is_f64() => format!("{f:?}"),
            _ => n.to_string(),
        },
        other => other.to_string(),
    }
}

fn fmt(v: &Value, pct: bool) -> String {
    match v.as_f64() {
        None => "n/a".into(),
        Some(x) if pct => format!("{:.1}%", x * 100.0),
        Some(x) => format!("{x:.3}"),
    }
}

fn write_outputs(
    out: &Path,
    entries: &[Entry],
    preds: &[Map<String, Value>],
    result: &Value,
) -> Result<(), String> {
    let w = |name: String, s: String| {
        std::fs::write(out.join(&name), s).map_err(|e| format!("{name}: {e}"))
    };
    w("metrics.json".into(), format!("{}\n", json_pretty(result)))?;
    let scorers: Vec<&String> = result["scorers"].as_object().unwrap().keys().collect();
    let csv = |s: &str| -> String {
        if s.contains([',', '"', '\n', '\r']) {
            format!("\"{}\"", s.replace('"', "\"\""))
        } else {
            s.to_string()
        }
    };
    let mut p = String::from("path,label,split,source");
    for s in &scorers {
        p += &format!(",{s}");
    }
    p += "\r\n";
    for (i, e) in entries.iter().enumerate() {
        p += &format!(
            "{},{},{},{}",
            csv(&e.rel),
            if e.label == 1 { "ai" } else { "human" },
            e.split,
            csv(&e.source)
        );
        for s in &scorers {
            p += ",";
            if let Some(v) = preds[i].get(s.as_str()).and_then(Value::as_f64) {
                p += &format!("{v:.4}");
            }
        }
        p += "\r\n";
    }
    w("predictions.csv".into(), p)?;
    for (name, m) in result["scorers"].as_object().unwrap() {
        let mut roc = String::from("threshold,fpr,tpr\r\n");
        for r in m["roc"].as_array().unwrap() {
            roc += &format!(
                "{},{},{}\r\n",
                pyf(&r["threshold"]),
                pyf(&r["fpr"]),
                pyf(&r["tpr"])
            );
        }
        w(format!("roc_{name}.csv"), roc)?;
        let mut cal = String::from("bin_lo,bin_hi,count,mean_predicted,fraction_ai\r\n");
        for r in m["calibration"].as_array().unwrap() {
            cal += &format!(
                "{},{},{},{},{}\r\n",
                pyf(&r["bin_lo"]),
                pyf(&r["bin_hi"]),
                pyf(&r["count"]),
                pyf(&r["mean_predicted"]),
                pyf(&r["fraction_ai"])
            );
        }
        w(format!("calibration_{name}.csv"), cal)?;
    }
    let d = &result["dataset"];
    let mut lines: Vec<String> = vec![
        format!("# aicd evaluation: `{}`", result["manifest"].as_str().unwrap()),
        String::new(),
        format!(
            "{} files ({} ai / {} human; {} train / {} test). Confusion matrix at threshold {}.",
            d["n"], d["n_ai"], d["n_human"], d["train"], d["test"], pyf(&result["threshold"])
        ),
        String::new(),
        "| scorer | evaluated on | n | ROC AUC | Brier | ECE | accuracy | precision | recall | TP | FP | TN | FN |".into(),
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|".into(),
    ];
    for (name, m) in result["scorers"].as_object().unwrap() {
        let c = &m["confusion"];
        lines.push(format!(
            "| {name} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
            m["evaluated_on"].as_str().unwrap(),
            m["n"],
            fmt(&m["roc_auc"], false),
            fmt(&m["brier"], false),
            fmt(&m["ece"], false),
            fmt(&c["accuracy"], true),
            fmt(&c["precision"], true),
            fmt(&c["recall"], true),
            c["tp"],
            c["fp"],
            c["tn"],
            c["fn"]
        ));
    }
    lines.push(String::new());
    lines.push("**Caveats**".into());
    lines.push(String::new());
    for c in CAVEATS {
        lines.push(format!("- {c}"));
    }
    lines.push(String::new());
    w("summary.md".into(), lines.join("\n"))
}
