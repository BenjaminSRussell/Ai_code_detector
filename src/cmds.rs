//! The non-`scan` subcommands.

use crate::agent_scan::AgentPrepScanner;
use crate::cli::{AgentArgs, EvalArgs, ExplainArgs, GateArgs, HistoryArgs, TrainArgs, name_of};
use crate::detector::{Detector, Options};
use crate::report;
use crate::store::{self, ScanStore};
use crate::util::{json_pretty, py_round};
use serde_json::{Value, json};
use std::io::Read;
use std::path::{Path, PathBuf};

pub fn agent_scan(a: AgentArgs) -> i32 {
    if a.profile {
        eprintln!(
            "warning: --profile (dynamic profiling) is not supported by the Rust port; running the static pass only"
        );
    }
    let mut sc = match AgentPrepScanner::new(a.config.clone()) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("Error: {e}");
            return 1;
        }
    };
    sc.detector.file_filter.suppressions_file = a.suppressions.clone();
    sc.detector.file_filter.use_suppressions = !a.no_suppressions;
    let findings = match sc.scan(&a.source, !a.quiet) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("Error: {e}");
            return 1;
        }
    };
    let out = a
        .output
        .clone()
        .unwrap_or_else(|| PathBuf::from(&findings.repo_path));
    if let Err(e) = std::fs::create_dir_all(&out) {
        eprintln!("Error: {e}");
        return 1;
    }
    let md = out.join("AI_SCAN_FINDINGS.md");
    let js = out.join("ai_scan_findings.json");
    let sarif = out.join("ai_scan_findings.sarif");
    let r = report::findings::write_markdown(&findings, &md)
        .and_then(|_| report::findings::write_json(&findings, &js))
        .and_then(|_| {
            if a.sarif {
                report::sarif::write_findings(&findings, &sarif)
            } else {
                Ok(())
            }
        });
    if let Err(e) = r {
        eprintln!("Error: {e}");
        return 1;
    }
    if !a.quiet {
        println!("\nFindings written to:");
        println!("  {}", md.display());
        println!("  {}", js.display());
        if a.sarif {
            println!("  {}", sarif.display());
        }
        let cats: std::collections::BTreeSet<&str> =
            findings.findings.iter().map(|f| f.kind.as_str()).collect();
        println!(
            "\n{} findings across {} categories.",
            findings.findings.len(),
            cats.len()
        );
    }
    0
}

pub fn explain(a: ExplainArgs) -> i32 {
    let go = || -> Result<i32, String> {
        let det = Detector::new(&Options {
            config: a.config.clone(),
            use_ml: !a.no_ml,
            use_explanations: true,
            explainer: name_of(&a.explainer),
            ml_model_path: a.model.clone(),
            ..Default::default()
        })?;
        let abs = crate::git::resolve(&a.file);
        let info = crate::eval::file_info(&abs)?;
        let score = det.analyze_file(&info);
        // The detector only explains files above 0.5; `explain` always answers.
        let explanation = score.explanation.clone().unwrap_or_else(|| {
            crate::explainer::explain(score.ai_probability, &score.feature_explanations, 3)
        });
        let p4 = py_round(score.ai_probability, 4);
        if a.as_json {
            let v = json!({"file": a.file.display().to_string(), "ai_probability": p4, "confidence": 0.0, "explanation": explanation});
            println!("{}", json_pretty(&v));
        } else {
            println!("{}: AI probability {:.1}%", a.file.display(), p4 * 100.0);
            if !explanation.is_empty() {
                println!("{explanation}");
            }
        }
        Ok(0)
    };
    go().unwrap_or_else(|e| {
        eprintln!("Error: {e}");
        1
    })
}

pub fn train(a: TrainArgs) -> i32 {
    let go = || -> Result<i32, String> {
        let det = Detector::new(&Options {
            config: a.config.clone(),
            use_ml: true,
            use_explanations: false,
            ..Default::default()
        })?;
        let text = crate::util::read_text(&a.dataset).map_err(|e| e.to_string())?;
        let (mut emb, mut feat, mut labels) = (vec![], vec![], vec![]);
        let bad = |n: usize, m: String| format!("Invalid value for DATASET: line {n}: {m}");
        for (i, line) in text.lines().enumerate() {
            let n = i + 1;
            if line.trim().is_empty() {
                continue;
            }
            let row: Value = serde_json::from_str(line).map_err(|e| bad(n, e.to_string()))?;
            let label = row["label"]
                .as_i64()
                .ok_or_else(|| bad(n, "'label'".into()))?;
            if label != 0 && label != 1 {
                return Err(bad(n, "label must be 0 or 1".into()));
            }
            let p = PathBuf::from(
                row["path"]
                    .as_str()
                    .ok_or_else(|| bad(n, "'path'".into()))?,
            );
            let p = if p.is_absolute() {
                p
            } else {
                a.dataset.parent().unwrap_or(Path::new(".")).join(p)
            };
            if !p.is_file() {
                return Err(bad(n, format!("no such file {}", p.display())));
            }
            let (e, f) = crate::eval::featurize(&det, &p)?;
            emb.push(e);
            feat.push(f);
            labels.push(label as i32);
        }
        if !labels.contains(&0) || !labels.contains(&1) {
            return Err("dataset needs at least one example of each label (0 and 1)".into());
        }
        let mut clf = crate::model::Classifier::new_default(emb[0].len(), feat[0].len());
        let (loss, acc) = clf.train(&emb, &feat, &labels, a.epochs, a.learning_rate);
        clf.save(&a.output)?;
        println!(
            "trained on {} files: final loss {:.4}, accuracy {:.3} -> {}",
            labels.len(),
            loss.last().copied().unwrap_or(0.0),
            acc.last().copied().unwrap_or(0.0),
            a.output.display()
        );
        Ok(0)
    };
    go().unwrap_or_else(|e| {
        eprintln!("Error: {e}");
        2
    })
}

pub fn gate(a: GateArgs) -> i32 {
    let threshold = match a.threshold {
        Some(t) => t,
        None => match std::env::var("AICD_THRESHOLD").map(|s| s.trim().to_string()) {
            Ok(s) if !s.is_empty() => match s.parse() {
                Ok(v) => v,
                Err(_) => {
                    eprintln!(
                        "Error: Invalid value for AICD_THRESHOLD: AICD_THRESHOLD='{s}' is not a number"
                    );
                    return 2;
                }
            },
            _ => crate::gate::DEFAULT_THRESHOLD,
        },
    };
    let mut paths: Vec<String> = a.paths.iter().map(|p| p.display().to_string()).collect();
    if let Some(pf) = &a.paths_from {
        let mut text = String::new();
        let ok = if pf == "-" {
            std::io::stdin().read_to_string(&mut text).is_ok()
        } else {
            std::fs::read_to_string(pf).map(|t| text = t).is_ok()
        };
        if !ok {
            eprintln!("Error: Invalid value for '--paths-from': could not read {pf}");
            return 2;
        }
        paths.extend(
            text.lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(str::to_string),
        );
    }
    let opts = crate::gate::GateOptions {
        threshold,
        mode: name_of(&a.mode),
        config: a.config.clone(),
        use_suppressions: !a.no_suppressions,
        suppressions_file: a.suppressions.clone(),
    };
    let result = match crate::gate::run_gate(&paths, &a.root, &opts) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("aicd gate: error: {e}");
            return 2;
        }
    };
    if let Some(j) = &a.json_out {
        if report::write_text(j, &json_pretty(&result.to_value())).is_err() {
            return 2;
        }
    }
    if let Some(s) = &a.sarif_out {
        let rs = result.as_repo_score(&a.root);
        if report::sarif::write_scan(&rs, report::sarif::DEFAULT_MIN_PROBABILITY, s).is_err() {
            return 2;
        }
    }
    let md = result.markdown();
    if let Some(s) = a.summary_out.as_ref().filter(|s| !s.as_os_str().is_empty()) {
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(s)
        {
            let _ = writeln!(f, "{md}");
        }
    }
    if !a.quiet || !result.flagged().is_empty() {
        println!("{md}");
    }
    i32::from(!result.flagged().is_empty())
}

pub fn eval(a: EvalArgs) -> i32 {
    let o = crate::eval::RunOptions {
        manifest: &a.manifest,
        out: &a.out,
        threshold: a.threshold,
        bins: a.bins as usize,
        train: a.train,
        model: a.model.as_deref(),
        epochs: a.epochs,
        config: a.config.as_deref(),
    };
    let result = match crate::eval::run(&o) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Error: {e}");
            return 1;
        }
    };
    if !a.quiet {
        if let Ok(s) = std::fs::read_to_string(a.out.join("summary.md")) {
            println!("{s}");
        }
        println!("wrote {}/metrics.json", a.out.display());
    }
    if let Some(min) = a.min_auc {
        let low: Vec<String> = result["scorers"]
            .as_object()
            .unwrap()
            .iter()
            .filter_map(|(k, v)| {
                v["roc_auc"]
                    .as_f64()
                    .filter(|x| *x < min)
                    .map(|x| format!("'{k}': {x}"))
            })
            .collect();
        if !low.is_empty() {
            eprintln!("ROC AUC below {min}: {{{}}}", low.join(", "));
            return 1;
        }
    }
    0
}

pub fn history(a: HistoryArgs) -> i32 {
    let store_path = a.store.clone().unwrap_or_else(store::default_store);
    if !store_path.exists() {
        eprintln!(
            "Error: no scan store at {} (run `aicd scan PATH --store {}` first)",
            store_path.display(),
            store_path.display()
        );
        return 1;
    }
    let repo = a.repo.clone().map(|r| {
        if Path::new(&r).exists() {
            crate::git::resolve(Path::new(&r)).display().to_string()
        } else {
            r
        }
    });
    let db = match ScanStore::open(&store_path) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("Error: {e}");
            return 1;
        }
    };
    let data: Value = if let Some(id) = a.scan_id {
        match db.get_scan(id) {
            None => {
                eprintln!("Error: no scan #{id} in {}", store_path.display());
                return 1;
            }
            Some(s) => json!({"scan": s, "files": db.files(id), "verdicts": db.verdicts(id)}),
        }
    } else if let Some(f) = &a.file_path {
        let Some(r) = &repo else {
            eprintln!("Usage: aicd history [OPTIONS]\n\nError: --file needs --repo");
            return 2;
        };
        Value::Array(db.file_history(r, f))
    } else {
        Value::Array(db.list_scans(repo.as_deref(), a.limit))
    };
    if a.as_json {
        println!("{}", json_pretty(&data));
        return 0;
    }
    let s = |v: &Value| v.as_str().unwrap_or("").to_string();
    let pct = |v: &Value| v.as_f64().unwrap_or(0.0) * 100.0;
    if a.scan_id.is_some() {
        let sc = &data["scan"];
        println!(
            "scan #{}  {}  {}  {}  AI {:.1}%  ({} files)",
            sc["id"],
            s(&sc["finished_at"]),
            s(&sc["mode"]),
            s(&sc["repo_path"]),
            pct(&sc["ai_probability"]),
            sc["total_files"]
        );
        for f in data["files"].as_array().unwrap() {
            let flags: String = [
                ("H", "phase_heuristic"),
                ("M", "phase_ml"),
                ("E", "phase_explanation"),
            ]
            .iter()
            .filter(|(_, k)| f[*k].as_i64().unwrap_or(0) != 0)
            .map(|(c, _)| *c)
            .collect();
            println!(
                "  {:5.1}%  [{flags:<3}]  {}",
                pct(&f["ai_probability"]),
                s(&f["path"])
            );
        }
        return 0;
    }
    let rows = data.as_array().unwrap();
    if a.file_path.is_some() {
        for r in rows {
            let sha: String = r["content_sha256"]
                .as_str()
                .unwrap_or("")
                .chars()
                .take(12)
                .collect();
            println!(
                "  scan #{}  {}  {:<8}  {:5.1}%  {sha}",
                r["scan_id"],
                s(&r["finished_at"]),
                s(&r["mode"]),
                pct(&r["ai_probability"])
            );
        }
        return 0;
    }
    if rows.is_empty() {
        println!(
            "no scans stored{}",
            repo.map(|r| format!(" for {r}")).unwrap_or_default()
        );
    }
    for r in rows {
        println!(
            "#{:<5} {}  {:<8}  AI {:5.1}%  {:>5} files  {}",
            r["id"].to_string(),
            s(&r["finished_at"]),
            s(&r["mode"]),
            pct(&r["ai_probability"]),
            r["total_files"].to_string(),
            s(&r["source"])
        );
    }
    0
}
