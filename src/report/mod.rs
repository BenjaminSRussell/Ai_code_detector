//! Report writers (ports of `report/*.py`).

pub mod findings;
pub mod html;
pub mod sarif;

use crate::aggregator::RepoScore;
use crate::util::{json_pretty, py_round, thousands, title_case, verdict5};
use serde_json::{Value, json};
use std::path::Path;

const TOP_N: usize = 10;

pub fn write_text(path: &Path, text: &str) -> Result<(), String> {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p).map_err(|e| format!("{}: {e}", p.display()))?;
    }
    std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
}

fn suppressed_or_default(v: &Value) -> Value {
    match v {
        Value::Object(m) if !m.is_empty() => v.clone(),
        _ => json!({"count": 0}),
    }
}

fn obj(pairs: &[(String, f64)], nd: usize) -> Value {
    Value::Object(
        pairs
            .iter()
            .map(|(k, v)| (k.clone(), json!(py_round(*v, nd))))
            .collect(),
    )
}

pub fn enhanced_json(rs: &RepoScore) -> Value {
    let mut details = vec![];
    let mut top = vec![];
    for fs in rs.file_scores.iter().take(TOP_N) {
        let mut contrib: Vec<&(String, f64)> = fs.feature_contributions.iter().collect();
        contrib.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let top_features: Vec<Value> = contrib
            .iter()
            .take(5)
            .filter(|(_, v)| *v > 0.0)
            .map(|(k, v)| json!({"feature": k, "share": py_round(*v, 4)}))
            .collect();
        let mut d = json!({
            "path": fs.file_path,
            "ai_probability": py_round(fs.ai_probability, 3),
            "scores": {"stylometry": py_round(fs.stylometry_score, 3), "structural": py_round(fs.structural_score, 3)},
            "explanations": obj(&fs.feature_explanations, 3),
            "top_features": top_features,
        });
        if let Some(e) = fs.explanation.as_ref().filter(|e| !e.is_empty()) {
            d["natural_language_explanation"] = json!(e);
        }
        details.push(d);
        top.push(json!(fs.file_path));
    }
    let langs: serde_json::Map<String, Value> = rs
        .language_distribution
        .iter()
        .map(|(k, v)| (k.clone(), json!(v)))
        .collect();
    json!({
        "summary": {
            "repo_path": rs.repo_path,
            "ai_probability": py_round(rs.ai_probability, 3),
            "confidence": py_round(rs.confidence, 3),
            "verdict": verdict5(rs.ai_probability),
            "detection_mode": "enhanced",
        },
        "scores": {
            "stylometry": py_round(rs.stylometry_score, 3),
            "structural": py_round(rs.structural_score, 3),
            "history": py_round(rs.history_score, 3),
        },
        "statistics": {"total_files": rs.total_files_analyzed, "total_lines": rs.total_lines_analyzed, "languages": langs},
        "suppressed": suppressed_or_default(&rs.suppressed),
        "cache": rs.cache.clone().filter(|c| !c.is_null()).unwrap_or(json!({"enabled": false})),
        "top_suspicious_files": top,
        "file_details": details,
    })
}

pub fn write_enhanced_json(rs: &RepoScore, path: &Path) -> Result<(), String> {
    write_text(path, &json_pretty(&enhanced_json(rs)))
}

fn bar(p: f64, width: usize) -> String {
    let filled = ((p * width as f64) as i64).clamp(0, width as i64) as usize;
    let empty = (width as i64 - (p * width as f64) as i64).max(0) as usize;
    format!("{}{}", "█".repeat(filled), "░".repeat(empty))
}

pub fn probability_bar(p: f64) -> String {
    format!("`[{}] {:.1}%`", bar(p, 40), p * 100.0)
}

pub fn feature_name(f: &str) -> String {
    title_case(&f.replace('_', " "))
}

fn sorted_desc(v: &[(String, f64)]) -> Vec<&(String, f64)> {
    let mut x: Vec<&(String, f64)> = v.iter().collect();
    x.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    x
}

fn markdown_common(rs: &RepoScore, lines: &mut Vec<String>) {
    lines.push("## Summary".into());
    lines.push(String::new());
    lines.push(format!("**Repository:** `{}`", rs.repo_path));
    lines.push(String::new());
    lines.push(format!(
        "**AI Probability:** {:.1}%",
        rs.ai_probability * 100.0
    ));
    lines.push(format!("**Confidence:** {:.1}%", rs.confidence * 100.0));
    lines.push(format!("**Verdict:** {}", verdict5(rs.ai_probability)));
    lines.push(String::new());
    lines.push(probability_bar(rs.ai_probability));
    lines.push(String::new());
    lines.push("## Component Scores".into());
    lines.push(String::new());
    lines.push("| Component | Score | Bar |".into());
    lines.push("|-----------|-------|-----|".into());
    for (name, s) in [
        ("Stylometry", rs.stylometry_score),
        ("Structural", rs.structural_score),
        ("History", rs.history_score),
    ] {
        lines.push(format!("| {name} | {:.1}% | {} |", s * 100.0, bar(s, 20)));
    }
    lines.push(String::new());
    lines.push("## Repository Statistics".into());
    lines.push(String::new());
    lines.push(format!("- **Files Analyzed:** {}", rs.total_files_analyzed));
    if let Some(c) = rs
        .suppressed
        .get("count")
        .and_then(Value::as_i64)
        .filter(|c| *c != 0)
    {
        lines.push(format!(
            "- **Suppressed (`.aicdignore`):** {c} files (excluded from scores)"
        ));
    }
    lines.push(format!(
        "- **Lines of Code:** {}",
        thousands(rs.total_lines_analyzed)
    ));
    lines.push(String::new());
    if !rs.language_distribution.is_empty() {
        lines.push("**Languages:**".into());
        lines.push(String::new());
        let mut l = rs.language_distribution.clone();
        l.sort_by_key(|a| std::cmp::Reverse(a.1));
        for (lang, n) in l {
            lines.push(format!("- {lang}: {n} files"));
        }
        lines.push(String::new());
    }
    lines.push("## Top Suspicious Files".into());
    lines.push(String::new());
}

pub fn enhanced_markdown(rs: &RepoScore) -> String {
    let mut lines: Vec<String> = vec![
        "# AI Code Detection Report (Enhanced)".into(),
        String::new(),
        "*Generated with Phase 2 (ML Embeddings) + Phase 3 (Qwen Explanations)*".into(),
        String::new(),
    ];
    markdown_common(rs, &mut lines);
    for (i, fs) in rs.file_scores.iter().take(TOP_N).enumerate() {
        lines.push(format!(
            "### {}. `{}` ({:.1}% AI)",
            i + 1,
            fs.file_path,
            fs.ai_probability * 100.0
        ));
        lines.push(String::new());
        if let Some(e) = fs.explanation.as_ref().filter(|e| !e.is_empty()) {
            lines.push("**Analysis:**".into());
            lines.push(String::new());
            lines.push(format!("> {e}"));
            lines.push(String::new());
        }
        if !fs.feature_explanations.is_empty() {
            lines.push("**Key Indicators:**".into());
            lines.push(String::new());
            for (f, v) in sorted_desc(&fs.feature_explanations) {
                lines.push(format!("- **{}:** {:.0}%", feature_name(f), v * 100.0));
            }
            lines.push(String::new());
        }
    }
    lines.extend([
        "---".into(),
        String::new(),
        "*This enhanced report was generated by AI Code Detector (Phase 2+3)*".into(),
        String::new(),
        "**Detection Features:**".into(),
        "- Heuristic pattern analysis (Phase 1)".into(),
        "- ML-based classification with code embeddings (Phase 2)".into(),
        "- Natural language explanations (Phase 3)".into(),
        String::new(),
        "**Note:** This is probabilistic forensics. Results should be combined with code review and other verification methods.".into(),
    ]);
    lines.join("\n")
}

pub fn write_enhanced_markdown(rs: &RepoScore, path: &Path) -> Result<(), String> {
    write_text(path, &enhanced_markdown(rs))
}
