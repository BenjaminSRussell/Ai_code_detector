//! Self-contained HTML viewer (port of `report/reporter_html.py`; the page template is unchanged).

use crate::aggregator::RepoScore;
use crate::util::{json_compact_raw, py_round, verdict4};
use serde_json::{Map, Value, json};
use std::path::Path;

const TEMPLATE: &str = include_str!("viewer.html");

fn label(k: &str) -> String {
    match k {
        "high_comment_ratio" => "High comment-to-code ratio",
        "boilerplate_comments" => "Boilerplate comments",
        "tutorial_comments" => "Tutorial-style comments",
        "generic_naming" => "Generic identifier names",
        "low_identifier_entropy" => "Low identifier entropy",
        "uniform_indentation" => "Perfectly uniform indentation",
        "no_trailing_whitespace" => "No trailing whitespace",
        "code_duplication" => "Code duplication",
        "intra_file_similarity" => "Intra-file similarity",
        "over_explained_functions" => "Over-explained simple functions",
        "docstring_heavy_simple_code" => "Docstring-heavy simple code",
        "generic_exceptions" => "Generic except Exception",
        "print_on_error" => "print() on error",
        "unused_functions" => "Unused functions",
        "unused_imports" => "Unused imports",
        "unreachable_code" => "Unreachable code",
        "missing_cleanup" => "Missing resource cleanup",
        "ml_classifier" => "ML classifier (0.6 × p)",
        other => other,
    }
    .to_string()
}

pub fn build_data(rs: &RepoScore, mode: &str, threshold: f64) -> Value {
    let mut sorted: Vec<&crate::aggregator::FileScore> = rs.file_scores.iter().collect();
    sorted.sort_by(|a, b| {
        b.ai_probability
            .partial_cmp(&a.ai_probability)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let files: Vec<Value> = sorted
        .iter()
        .map(|fs| {
            let mut contrib: Vec<&(String, f64)> = fs.feature_contributions.iter().filter(|(_, v)| *v > 0.0).collect();
            contrib.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            json!({
                "path": fs.file_path,
                "ai_probability": py_round(fs.ai_probability, 4),
                "stylometry": py_round(fs.stylometry_score, 4),
                "structural": py_round(fs.structural_score, 4),
                "parse_failed": fs.parse_failed,
                "contributions": contrib.iter().map(|(k, v)| json!({"feature": k, "label": label(k), "share": py_round(*v, 4)})).collect::<Vec<_>>(),
                "indicators": Value::Object(fs.feature_explanations.iter().map(|(k, v)| (k.clone(), json!(py_round(*v, 3)))).collect::<Map<_, _>>()),
                "explanation": fs.explanation.clone().unwrap_or_default(),
            })
        })
        .collect();
    let sup = rs
        .suppressed
        .get("count")
        .and_then(Value::as_i64)
        .unwrap_or(0);
    let langs: Map<String, Value> = rs
        .language_distribution
        .iter()
        .map(|(k, v)| (k.clone(), json!(v)))
        .collect();
    json!({
        "generated_at": chrono::Utc::now().format("%Y-%m-%d %H:%M UTC").to_string(),
        "mode": mode,
        "default_threshold": threshold,
        "summary": {
            "repo_path": rs.repo_path,
            "ai_probability": py_round(rs.ai_probability, 4),
            "confidence": py_round(rs.confidence, 4),
            "verdict": if files.is_empty() { "No files scanned" } else { verdict4(rs.ai_probability) },
            "stylometry": py_round(rs.stylometry_score, 4),
            "structural": py_round(rs.structural_score, 4),
            "history": py_round(rs.history_score, 4),
            "total_files": rs.total_files_analyzed,
            "total_lines": rs.total_lines_analyzed,
            "languages": langs,
            "suppressed": sup,
        },
        "files": files,
    })
}

fn embed_json(v: &Value) -> String {
    json_compact_raw(v)
        .replace('&', "\\u0026")
        .replace('<', "\\u003c")
        .replace('>', "\\u003e")
        .replace('\u{2028}', "\\u2028")
        .replace('\u{2029}', "\\u2029")
}

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#x27;")
}

pub fn render(rs: &RepoScore, mode: &str, threshold: f64) -> String {
    let data = build_data(rs, mode, threshold);
    let repo = data["summary"]["repo_path"]
        .as_str()
        .filter(|s| !s.is_empty())
        .unwrap_or("scan");
    let title = format!("aicd report: {repo}");
    TEMPLATE
        .replace("__TITLE__", &html_escape(&title))
        .replace("__DATA__", &embed_json(&data))
}

pub fn write(rs: &RepoScore, mode: &str, threshold: f64, path: &Path) -> Result<(), String> {
    super::write_text(path, &render(rs, mode, threshold))
}
