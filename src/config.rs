//! Detector configuration (YAML), with the same defaults as the Python detectors.

use serde_json::{Value, json};
use std::path::Path;

pub const PACKAGED_DEFAULT: &str = include_str!("default.yaml");

#[derive(Debug, Clone)]
pub struct Config {
    pub raw: Value,
    pub extensions: Vec<String>,
    pub excluded_dirs: Vec<String>,
    pub max_file_size_mb: f64,
    pub boilerplate_patterns: Vec<String>,
    pub generic_names: Vec<String>,
    pub burst_threshold: f64,
    pub w_stylometry: f64,
    pub w_structural: f64,
    pub w_history: f64,
    pub file_threshold: f64,
    pub repo_threshold: f64,
    pub ast_backend: String,
}

/// `EnhancedAICodeDetector._default_config()`.
pub fn default_value() -> Value {
    json!({
        "analysis": {"ast_backend": "auto"},
        "ingestion": {
            "supported_extensions": [".py", ".js", ".ts", ".go", ".rs"],
            "excluded_dirs": ["node_modules", "dist", "build", ".git", "__pycache__", "venv"],
            "max_file_size_mb": 1.0,
        },
        "features": {"stylometry": {}, "structural": {}, "history": {}},
        "scoring": {"weights": {"stylometry": 0.4, "structural": 0.4, "history": 0.2}},
    })
}

fn strs(v: &Value) -> Vec<String> {
    v.as_array()
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

fn num(v: &Value, default: f64) -> f64 {
    v.as_f64().unwrap_or(default)
}

impl Config {
    pub fn from_value(raw: Value) -> Result<Self, String> {
        let ing = raw.get("ingestion").ok_or("config: missing 'ingestion'")?;
        let key = |k: &str| ing.get(k).ok_or(format!("config: missing 'ingestion.{k}'"));
        // `AICD_AST_BACKEND` overrides the file (parity harness: force the regex path so goldens
        // captured without tree-sitter grammars stay valid; see parity/README.md).
        let backend = std::env::var("AICD_AST_BACKEND")
            .ok()
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| {
                raw["analysis"]["ast_backend"]
                    .as_str()
                    .unwrap_or("auto")
                    .to_string()
            });
        if !["python", "tree_sitter", "auto"].contains(&backend.as_str()) {
            return Err(format!(
                "analysis.ast_backend must be one of ('python', 'tree_sitter', 'auto'), got '{backend}'"
            ));
        }
        let w = &raw["scoring"]["weights"];
        let t = &raw["scoring"]["thresholds"];
        Ok(Self {
            extensions: strs(key("supported_extensions")?),
            excluded_dirs: strs(key("excluded_dirs")?),
            max_file_size_mb: num(key("max_file_size_mb")?, 1.0),
            boilerplate_patterns: strs(
                &raw["features"]["stylometry"]["comment_boilerplate_patterns"],
            ),
            generic_names: strs(&raw["features"]["stylometry"]["generic_names"]),
            burst_threshold: num(&raw["features"]["history"]["burst_threshold"], 1000.0),
            w_stylometry: num(&w["stylometry"], 0.4),
            w_structural: num(&w["structural"], 0.4),
            w_history: num(&w["history"], 0.2),
            file_threshold: num(&t["file_threshold"], 0.6),
            repo_threshold: num(&t["repo_threshold"], 0.5),
            ast_backend: backend,
            raw,
        })
    }

    pub fn from_yaml_str(text: &str) -> Result<Self, String> {
        let y: serde_yaml::Value = serde_yaml::from_str(text).map_err(|e| e.to_string())?;
        let v = serde_json::to_value(y).map_err(|e| e.to_string())?;
        Self::from_value(v)
    }

    pub fn load(path: Option<&Path>) -> Result<Self, String> {
        match path {
            Some(p) if p.exists() => {
                let text =
                    std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
                Self::from_yaml_str(&text)
            }
            _ => Self::from_value(default_value()),
        }
    }

    /// `configs/default.yaml` shipped with the tool (used by `aicd agent-scan`).
    pub fn packaged_default() -> Self {
        Self::from_yaml_str(PACKAGED_DEFAULT).expect("packaged default.yaml is valid")
    }
}
