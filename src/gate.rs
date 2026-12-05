//! `aicd gate` (port of `gate.py`): score only the given files and fail above a threshold.

use crate::aggregator::{FileScore, RepoScore};
use crate::detector::{Detector, Options};
use crate::filter::{FileInfo, language_for, suffix_of};
use crate::git::resolve;
use crate::suppress::Suppressions;
use crate::util::{py_round, read_text};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

pub const DEFAULT_THRESHOLD: f64 = 0.7;
const GATE_EXTENSIONS: &[&str] = &[".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".rs"];

#[derive(Debug, Clone)]
pub struct GateFile {
    pub path: String,
    pub ai_probability: f64,
    pub flagged: bool,
}

#[derive(Debug, Clone)]
pub struct GateResult {
    pub threshold: f64,
    pub mode: String,
    pub files: Vec<GateFile>,
    pub suppressed: Vec<(String, String)>,
    pub skipped: Vec<(String, String)>,
}

impl GateResult {
    pub fn flagged(&self) -> Vec<&GateFile> {
        self.files.iter().filter(|f| f.flagged).collect()
    }

    pub fn to_value(&self) -> Value {
        json!({
            "threshold": self.threshold,
            "mode": self.mode,
            "passed": self.flagged().is_empty(),
            "flagged": self.flagged().iter().map(|f| &f.path).collect::<Vec<_>>(),
            "files": self.files.iter().map(|f| json!({"path": f.path, "ai_probability": f.ai_probability, "flagged": f.flagged})).collect::<Vec<_>>(),
            "suppressed": self.suppressed.iter().map(|(p, r)| json!({"path": p, "pattern": r})).collect::<Vec<_>>(),
            "skipped": self.skipped.iter().map(|(p, r)| json!({"path": p, "reason": r})).collect::<Vec<_>>(),
        })
    }

    pub fn markdown(&self) -> String {
        let mut l: Vec<String> = vec!["## AI code gate".into(), String::new()];
        let flagged = self.flagged();
        let verdict = if flagged.is_empty() {
            format!("No changed file above {:.2}", self.threshold)
        } else {
            format!("**{} file(s) above {:.2}**", flagged.len(), self.threshold)
        };
        l.push(format!(
            "{verdict} (mode: `{}`, scanned {}, suppressed {}, skipped {}).",
            self.mode,
            self.files.len(),
            self.suppressed.len(),
            self.skipped.len()
        ));
        l.push(String::new());
        if !self.files.is_empty() {
            l.push("| | File | AI probability |".into());
            l.push("|---|---|---|".into());
            let mut fs: Vec<&GateFile> = self.files.iter().collect();
            fs.sort_by(|a, b| {
                b.ai_probability
                    .partial_cmp(&a.ai_probability)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            for f in fs {
                let mark = if f.flagged { "🚩" } else { "✅" };
                l.push(format!(
                    "| {mark} | `{}` | {:.1}% |",
                    f.path,
                    f.ai_probability * 100.0
                ));
            }
            l.push(String::new());
        }
        if !self.skipped.is_empty() {
            l.push("<details><summary>Skipped</summary>\n".into());
            for (p, r) in &self.skipped {
                l.push(format!("- `{p}`: {r}"));
            }
            l.push("\n</details>\n".into());
        }
        if !self.suppressed.is_empty() {
            l.push("<details><summary>Suppressed by .aicdignore</summary>\n".into());
            for (p, r) in &self.suppressed {
                l.push(format!("- `{p}` ({r})"));
            }
            l.push("\n</details>\n".into());
        }
        l.join("\n")
    }

    /// Minimal RepoScore used for `--sarif` output.
    pub fn as_repo_score(&self, root: &Path) -> RepoScore {
        let scores: Vec<FileScore> = self
            .files
            .iter()
            .map(|f| FileScore {
                file_path: f.path.clone(),
                ai_probability: f.ai_probability,
                ..Default::default()
            })
            .collect();
        RepoScore {
            repo_path: resolve(root).display().to_string(),
            ai_probability: self
                .files
                .iter()
                .map(|f| f.ai_probability)
                .fold(0.0, f64::max),
            top_suspicious_files: self.flagged().iter().map(|f| f.path.clone()).collect(),
            total_files_analyzed: scores.len(),
            file_scores: scores,
            suppressed: json!({"count": self.suppressed.len()}),
            ..Default::default()
        }
    }
}

pub struct GateOptions {
    pub threshold: f64,
    pub mode: String,
    pub config: Option<PathBuf>,
    pub use_suppressions: bool,
    pub suppressions_file: Option<PathBuf>,
}

pub fn run_gate(paths: &[String], root: &Path, o: &GateOptions) -> Result<GateResult, String> {
    let root = resolve(root);
    let mut result = GateResult {
        threshold: o.threshold,
        mode: o.mode.clone(),
        files: vec![],
        suppressed: vec![],
        skipped: vec![],
    };
    let sup = if o.use_suppressions {
        Suppressions::load(&root, o.suppressions_file.as_deref())?
    } else {
        Suppressions::default()
    };
    let mut det: Option<Detector> = None;
    let mut seen = std::collections::HashSet::new();
    for raw in paths {
        if !seen.insert(raw.clone()) {
            continue;
        }
        let p = Path::new(raw);
        let abs = resolve(&if p.is_absolute() {
            p.to_path_buf()
        } else {
            root.join(p)
        });
        let rel = abs
            .strip_prefix(&root)
            .map(|r| r.to_string_lossy().replace('\\', "/"))
            .unwrap_or_else(|_| raw.clone());
        if !abs.is_file() {
            result
                .skipped
                .push((rel, "missing (deleted or renamed)".into()));
            continue;
        }
        let name = abs
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let ext = suffix_of(&name);
        if !GATE_EXTENSIONS.contains(&ext) {
            result.skipped.push((
                rel,
                format!(
                    "unsupported extension {}",
                    if ext.is_empty() { "(none)" } else { ext }
                ),
            ));
            continue;
        }
        if !sup.rules.is_empty() {
            if let Some(rule) = sup.match_path(&rel) {
                result.suppressed.push((rel, rule.pattern.clone()));
                continue;
            }
        }
        if det.is_none() {
            det = Some(Detector::new(&Options {
                config: o.config.clone(),
                use_ml: o.mode == "enhanced",
                use_explanations: false,
                ..Default::default()
            })?);
        }
        let text = read_text(&abs).map_err(|e| e.to_string())?;
        let info = FileInfo {
            path: abs.clone(),
            relative_path: rel.clone(),
            language: language_for(ext).to_string(),
            size_bytes: std::fs::metadata(&abs).map(|m| m.len()).unwrap_or(0),
            line_count: text.matches('\n').count() + 1,
        };
        let score = det.as_ref().unwrap().analyze_file(&info);
        let prob = py_round(score.ai_probability, 4);
        result.files.push(GateFile {
            path: rel,
            ai_probability: prob,
            flagged: prob > o.threshold,
        });
    }
    Ok(result)
}
