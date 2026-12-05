//! Agent-prep scan pipeline (port of `agent_scan.py`).

use crate::analysis::attribution::AttributionAnalyzer;
use crate::analysis::duplication::RepoDuplicationAnalyzer;
use crate::analysis::performance;
use crate::analysis::pyast::{self, FileAst};
use crate::analysis::satd::{self, SatdMarker};
use crate::config::Config;
use crate::detector::{Detector, Options};
use crate::git;
use crate::profiler::{PerformanceProfiler, merge_profiling_results};
use crate::report::findings::{Finding, ScanFindings};
use crate::util::read_text;
use serde_json::json;
use std::collections::{BTreeSet, HashMap};
use std::path::PathBuf;

pub struct AgentPrepScanner {
    pub detector: Detector,
    duplication: RepoDuplicationAnalyzer,
    attribution: AttributionAnalyzer,
    top_n_hotspots: usize,
    /// Opt-in dynamic profiling pass (executes code from the scanned repo).
    pub enable_profiling: bool,
}

impl AgentPrepScanner {
    pub fn new(config: Option<PathBuf>) -> Result<Self, String> {
        let cfg = match config.as_deref() {
            Some(p) if p.exists() => Config::load(Some(p))?,
            _ => Config::packaged_default(),
        };
        let feat = &cfg.raw["features"];
        let dup = RepoDuplicationAnalyzer {
            ngram_size: feat["duplication"]["ngram_size"].as_u64().unwrap_or(5) as usize,
            top_n_blocks: feat["duplication"]["top_n_blocks"].as_u64().unwrap_or(20) as usize,
            min_line_chars: feat["duplication"]["min_line_chars"].as_u64().unwrap_or(8) as usize,
        };
        let custom: Vec<String> = feat["attribution"]["ai_attribution_patterns"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        let top_n = feat["performance"]["top_n_hotspots"].as_u64().unwrap_or(20) as usize;
        let detector = Detector::with_config(
            cfg,
            &Options {
                use_ml: false,
                use_explanations: false,
                strict_parse: true,
                ..Default::default()
            },
        )?;
        Ok(Self {
            detector,
            duplication: dup,
            attribution: AttributionAnalyzer::new(&custom)?,
            top_n_hotspots: top_n,
            enable_profiling: false,
        })
    }

    pub fn scan(&mut self, source: &str, verbose: bool) -> Result<ScanFindings, String> {
        if verbose {
            println!("Loading repository: {source}");
        }
        let repo = git::load(source)?;
        if verbose {
            println!("Repository path: {}", repo.path.display());
        }
        let mut files = self.detector.file_filter.scan_directory(&repo.path)?;
        let mut contents: Vec<(String, String)> = vec![];
        let mut pre: HashMap<String, (String, Option<FileAst>)> = HashMap::new();
        let mut hotspots = vec![];
        let mut markers: Vec<SatdMarker> = vec![];
        for f in files.iter_mut() {
            let Ok(code) = read_text(&f.path) else {
                continue;
            };
            contents.push((f.relative_path.clone(), code.clone()));
            f.line_count = code.matches('\n').count()
                + usize::from(!(code.ends_with('\n') || code.is_empty()));
            markers.extend(satd::analyze_file(&code, &f.relative_path).markers);
            let mut ast = None;
            if f.language == "python" {
                if let Ok(a) = pyast::parse_python(f.path.clone(), &code) {
                    hotspots.extend(performance::analyze_file(&a, self.top_n_hotspots));
                    ast = Some(a);
                }
            }
            pre.insert(f.relative_path.clone(), (code, ast));
        }
        let rs = self
            .detector
            .analyze_loaded(&repo, &files, Some(&pre), verbose)?;
        let dup = self.duplication.analyze_repo(&contents);
        let attr = self.attribution.analyze_repo(&repo);

        if self.enable_profiling {
            let profiler = PerformanceProfiler::default();
            if !profiler.available() {
                eprintln!(
                    "warning: --profile needs a Python interpreter (python3/python, or AICD_PYTHON) but none was found; running the static pass only"
                );
            } else if let Some(entry) = profiler.detect_entry_point(&repo.path) {
                let timings = profiler.profile(&repo.path, &entry);
                if timings.is_empty() && verbose {
                    println!(
                        "Profiling produced no results (timeout, error, or no matching functions were found)."
                    );
                }
                hotspots = merge_profiling_results(hotspots, &timings);
            } else if verbose {
                println!("No tests/ directory found — skipping dynamic profiling.");
            }
        }

        let mut findings = vec![];
        for m in &attr.matches {
            findings.push(Finding {
                kind: "ai_attribution".into(),
                file: "(commit history)".into(),
                severity: "high".into(),
                description: format!(
                    "Commit {} matched AI-attribution pattern '{}': {}",
                    &m.commit_sha[..8.min(m.commit_sha.len())],
                    m.pattern_matched,
                    m.message_snippet
                ),
                line: None,
                function: None,
                evidence: json!({"commit_sha": m.commit_sha, "pattern": m.pattern_matched}),
            });
        }
        for b in &dup.duplicate_blocks {
            let hit: BTreeSet<&String> = b.locations.iter().map(|l| &l.0).collect();
            if hit.len() < 2 {
                continue;
            }
            let ends: HashMap<&str, usize> =
                b.end_lines.iter().map(|(p, e)| (p.as_str(), *e)).collect();
            let ranges: Vec<_> = b
                .locations
                .iter()
                .map(|(p, s)| {
                    json!({"file": p, "start_line": s,
                           "end_line": ends.get(p.as_str()).copied().unwrap_or(s + b.lines.len().max(1) - 1)})
                })
                .collect();
            let names: Vec<&str> = hit.iter().map(|s| s.as_str()).collect();
            findings.push(Finding {
                kind: "duplication".into(),
                file: names[0].to_string(),
                severity: "warning".into(),
                description: format!(
                    "Code block duplicated across {} files: {}",
                    names.len(),
                    names.join(", ")
                ),
                line: None,
                function: None,
                evidence: json!({"locations": ranges}),
            });
        }
        for m in &markers {
            findings.push(Finding {
                kind: "satd".into(),
                file: m.file_path.clone(),
                severity: "info".into(),
                description: format!("{} marker: {}", m.marker, m.text),
                line: Some(m.line),
                function: None,
                evidence: json!({}),
            });
        }
        for h in &hotspots {
            findings.push(Finding {
                kind: "performance_hotspot".into(),
                file: h.file_path.clone(),
                severity: if h.risk_score >= 0.5 {
                    "warning"
                } else {
                    "info"
                }
                .into(),
                description: {
                    let mut d = format!("Risk score {:.2}: {}", h.risk_score, h.reasons.join("; "));
                    if let Some(t) = h.measured_time_seconds {
                        d.push_str(&format!(" (measured {t:.3}s cumulative)"));
                    }
                    d
                },
                line: Some(h.start_line),
                function: Some(h.function_name.clone()),
                evidence: json!({"risk_score": h.risk_score}),
            });
        }
        Ok(ScanFindings {
            repo_path: repo.path.display().to_string(),
            ai_probability: rs.ai_probability,
            findings,
            suppressed: self.detector.file_filter.last_suppressed.to_value(),
        })
    }
}
