//! Agent-facing findings model and writers (ports of `model/findings.py`, `report/reporter_findings.py`).

use crate::util::{json_pretty, verdict5};
use serde_json::{Value, json};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct Finding {
    pub kind: String,
    pub file: String,
    pub severity: String,
    pub description: String,
    pub line: Option<usize>,
    pub function: Option<String>,
    pub evidence: Value,
}

#[derive(Debug, Clone)]
pub struct ScanFindings {
    pub repo_path: String,
    pub ai_probability: f64,
    pub findings: Vec<Finding>,
    pub suppressed: Value,
}

impl ScanFindings {
    pub fn by_type(&self, t: &str) -> Vec<&Finding> {
        self.findings.iter().filter(|f| f.kind == t).collect()
    }
}

fn severity_order(s: &str) -> i32 {
    match s {
        "high" => 0,
        "warning" => 1,
        "info" => 2,
        _ => 99,
    }
}

pub fn markdown(f: &ScanFindings) -> String {
    let mut l: Vec<String> = vec![
        "# AI Scan Findings".into(),
        String::new(),
        format!("**Repository:** `{}`", f.repo_path),
        format!("**AI Probability:** {:.1}%", f.ai_probability * 100.0),
    ];
    if let Some(c) = f
        .suppressed
        .get("count")
        .and_then(Value::as_i64)
        .filter(|c| *c != 0)
    {
        let src = f
            .suppressed
            .get("source")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(".aicdignore");
        l.push(format!("**Suppressed:** {c} files via `{src}`"));
    }
    l.push(format!("**Verdict:** {}", verdict5(f.ai_probability)));
    if !f.by_type("ai_attribution").is_empty() {
        l.push(String::new());
        l.push("**Note:** The findings below include direct evidence of AI-tool attribution (explicit commit trailers), which is independent of and not included in the AI Probability score above (that score is based on heuristic code-pattern analysis only).".into());
    }
    l.push(String::new());
    if f.findings.is_empty() {
        l.push("No findings.".into());
    } else {
        let mut sorted: Vec<&Finding> = f.findings.iter().collect();
        sorted.sort_by_key(|x| severity_order(&x.severity));
        for x in sorted {
            let mut loc = x.file.clone();
            if let Some(n) = x.line {
                loc += &format!(":{n}");
            }
            l.push(format!(
                "## [{}] {} — `{loc}`",
                x.severity.to_uppercase(),
                x.kind
            ));
            l.push(String::new());
            l.push(x.description.clone());
            if let Some(func) = x.function.as_ref().filter(|s| !s.is_empty()) {
                l.push(String::new());
                l.push(format!("Function: `{func}`"));
            }
            l.push(String::new());
        }
    }
    l.join("\n")
}

pub fn json_value(f: &ScanFindings) -> Value {
    let suppressed = match &f.suppressed {
        Value::Object(m) if !m.is_empty() => f.suppressed.clone(),
        _ => json!({"count": 0}),
    };
    json!({
        "repo_path": f.repo_path,
        "ai_probability": f.ai_probability,
        "suppressed": suppressed,
        "findings": f.findings.iter().map(|x| json!({
            "type": x.kind, "file": x.file, "line": x.line, "function": x.function,
            "severity": x.severity, "description": x.description, "evidence": x.evidence,
        })).collect::<Vec<_>>(),
    })
}

pub fn write_markdown(f: &ScanFindings, path: &Path) -> Result<(), String> {
    super::write_text(path, &markdown(f))
}

pub fn write_json(f: &ScanFindings, path: &Path) -> Result<(), String> {
    super::write_text(path, &json_pretty(&json_value(f)))
}
