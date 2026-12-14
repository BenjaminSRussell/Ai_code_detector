//! Demo showing programmatic use of the `aicd` library.
//!
//! Rust port of the original `examples/demo.py` (last Python commit `07e71b0`), step for step and
//! with the same printed text and numbers. It lives outside `examples/` (see `[[example]]` in
//! Cargo.toml) because the tests scan that folder, `demo.py` included, as input data.
//!
//! Run it from the directory to analyse:
//!
//! ```text
//! cargo run --example demo
//! ```
//!
//! Like the original, it analyses the current directory and writes `examples/output/demo_report.json`
//! and `examples/output/demo_report.md` there (the `examples/` folder must already exist).
//! `parity/demo_parity.py` checks it against the original.

use aicd::aggregator::RepoScore;
use aicd::detector::{Detector, Options};
use aicd::report;
use aicd::util::{json_pretty, py_round, thousands, verdict5};
use serde_json::{Map, Value, json};
use std::path::PathBuf;
use std::process::ExitCode;

/// `top_n_files` default of the original `JSONReporter` / `MarkdownReporter`.
const TOP_N_FILES: usize = 10;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("Error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    println!("AI Code Detector - Demo");
    println!("{}", "=".repeat(60));
    println!();

    // Initialize detector with default config.
    // The original used `AICodeDetector()`, the legacy heuristic detector: built-in default config,
    // no ML classifier, no explanations, the builtin-`ast` backend for Python, and a file whose AST
    // fails to parse marked `parse_failed`. In the Rust library that is `Detector` with ML and
    // explanations off and `strict_parse` on (the same settings `aicd agent-scan` uses).
    let mut detector = Detector::new(&Options {
        use_ml: false,
        use_explanations: false,
        strict_parse: true,
        ..Default::default()
    })?;

    // Example 1: Analyze current directory
    println!("Example 1: Analyze current repository");
    println!("{}", "-".repeat(60));

    let current_repo = std::env::current_dir().map_err(|e| e.to_string())?;
    let repo_score = detector.analyze_repo(&current_repo.display().to_string(), true)?;
    // The legacy Python `analyze_repo(verbose=True)` printed these closing lines itself; the Rust
    // `Detector` leaves them out in `strict_parse` mode (agent-scan does not want them), so print
    // them here. Python skipped them only on its "No code files found!" early return.
    if !repo_score.file_scores.is_empty() {
        println!("Computing final scores...");
        println!("\nAnalysis complete!");
        println!("AI Probability: {:.1}%", repo_score.ai_probability * 100.0);
    }

    println!();
    println!("AI Probability: {:.1}%", repo_score.ai_probability * 100.0);
    println!("Confidence: {:.1}%", repo_score.confidence * 100.0);
    println!();

    // Example 2: Generate reports
    println!("Example 2: Generate reports");
    println!("{}", "-".repeat(60));

    let output_dir = PathBuf::from("examples").join("output");
    // Python `mkdir(exist_ok=True)`: no parents, an existing folder is fine.
    if let Err(e) = std::fs::create_dir(&output_dir) {
        if e.kind() != std::io::ErrorKind::AlreadyExists {
            return Err(format!("{}: {e}", output_dir.display()));
        }
    }

    // JSON report. The library has no port of the original basic `JSONReporter` (only the enhanced
    // report, which adds `detection_mode`, `cache` and `top_features`), so build the same document
    // here from the library's helpers.
    let json_path = output_dir.join("demo_report.json");
    report::write_text(&json_path, &json_pretty(&json_report(&repo_score)))?;
    println!("JSON report saved to: {}", json_path.display());

    // Markdown report (likewise a port of the original basic `MarkdownReporter`).
    let md_path = output_dir.join("demo_report.md");
    report::write_text(&md_path, &markdown_report(&repo_score))?;
    println!("Markdown report saved to: {}", md_path.display());

    println!();

    // Example 3: Inspect top suspicious files
    println!("Example 3: Top suspicious files");
    println!("{}", "-".repeat(60));

    for (i, file_path) in repo_score.top_suspicious_files.iter().take(5).enumerate() {
        let file_score = repo_score
            .file_scores
            .iter()
            .find(|fs| &fs.file_path == file_path);

        if let Some(file_score) = file_score {
            println!("{}. {file_path}", i + 1);
            println!(
                "   AI Probability: {:.1}%",
                file_score.ai_probability * 100.0
            );

            if !file_score.feature_explanations.is_empty() {
                println!("   Key indicators:");
                for (feature, value) in file_score.feature_explanations.iter().take(3) {
                    println!("     - {feature}: {:.1}%", value * 100.0);
                }
            }

            println!();
        }
    }

    // Example 4: Programmatic decision-making
    println!("Example 4: Programmatic decision-making");
    println!("{}", "-".repeat(60));

    if repo_score.ai_probability >= 0.8 {
        println!("🔴 Action: Flag for manual review (Very high AI likelihood)");
    } else if repo_score.ai_probability >= 0.6 {
        println!("🟠 Action: Request explanation from author");
    } else if repo_score.ai_probability >= 0.4 {
        println!("🟡 Action: Note for future reference");
    } else {
        println!("✅ Action: No action needed");
    }

    println!();
    println!("{}", "=".repeat(60));
    println!("Demo complete!");
    Ok(())
}

fn rounded(pairs: &[(String, f64)], nd: usize) -> Value {
    Value::Object(
        pairs
            .iter()
            .map(|(k, v)| (k.clone(), json!(py_round(*v, nd))))
            .collect(),
    )
}

/// The original `JSONReporter.generate` document.
fn json_report(rs: &RepoScore) -> Value {
    let mut details = vec![];
    let mut top = vec![];
    for fs in rs.file_scores.iter().take(TOP_N_FILES) {
        details.push(json!({
            "path": fs.file_path,
            "ai_probability": py_round(fs.ai_probability, 3),
            "scores": {
                "stylometry": py_round(fs.stylometry_score, 3),
                "structural": py_round(fs.structural_score, 3),
            },
            "explanations": rounded(&fs.feature_explanations, 3),
        }));
        top.push(json!(fs.file_path));
    }
    let languages: Map<String, Value> = rs
        .language_distribution
        .iter()
        .map(|(k, v)| (k.clone(), json!(v)))
        .collect();
    // `getattr(repo_score, "suppressed", None) or {"count": 0}`
    let suppressed = match &rs.suppressed {
        Value::Object(m) if !m.is_empty() => rs.suppressed.clone(),
        _ => json!({"count": 0}),
    };
    json!({
        "summary": {
            "repo_path": rs.repo_path,
            "ai_probability": py_round(rs.ai_probability, 3),
            "confidence": py_round(rs.confidence, 3),
            "verdict": verdict5(rs.ai_probability),
        },
        "scores": {
            "stylometry": py_round(rs.stylometry_score, 3),
            "structural": py_round(rs.structural_score, 3),
            "history": py_round(rs.history_score, 3),
        },
        "statistics": {
            "total_files": rs.total_files_analyzed,
            "total_lines": rs.total_lines_analyzed,
            "languages": languages,
        },
        "suppressed": suppressed,
        "top_suspicious_files": top,
        "file_details": details,
    })
}

/// `MarkdownReporter._create_small_bar`: `int(score * 20)` filled cells, the rest empty.
fn small_bar(score: f64) -> String {
    let width = 20_i64;
    let filled = (score * width as f64) as i64;
    format!(
        "{}{}",
        "█".repeat(filled.clamp(0, width) as usize),
        "░".repeat((width - filled).max(0) as usize)
    )
}

/// Explanations sorted by value, highest first (stable, like Python's `sorted`).
fn sorted_desc(v: &[(String, f64)]) -> Vec<&(String, f64)> {
    let mut x: Vec<&(String, f64)> = v.iter().collect();
    x.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    x
}

/// The original `MarkdownReporter.generate` document.
fn markdown_report(rs: &RepoScore) -> String {
    let mut lines: Vec<String> = vec!["# AI Code Detection Report".into(), String::new()];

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
    lines.push(report::probability_bar(rs.ai_probability));
    lines.push(String::new());

    lines.push("## Component Scores".into());
    lines.push(String::new());
    lines.push("| Component | Score | Bar |".into());
    lines.push("|-----------|-------|-----|".into());
    for (name, score) in [
        ("Stylometry", rs.stylometry_score),
        ("Structural", rs.structural_score),
        ("History", rs.history_score),
    ] {
        lines.push(format!(
            "| {name} | {:.1}% | {} |",
            score * 100.0,
            small_bar(score)
        ));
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
        let mut langs = rs.language_distribution.clone();
        langs.sort_by_key(|l| std::cmp::Reverse(l.1));
        for (lang, count) in langs {
            lines.push(format!("- {lang}: {count} files"));
        }
        lines.push(String::new());
    }

    lines.push("## Top Suspicious Files".into());
    lines.push(String::new());

    if !rs.file_scores.is_empty() {
        lines.push("| File | AI Probability | Key Indicators |".into());
        lines.push("|------|----------------|----------------|".into());
        for fs in rs.file_scores.iter().take(TOP_N_FILES) {
            let indicators = if fs.feature_explanations.is_empty() {
                "-".to_string()
            } else {
                sorted_desc(&fs.feature_explanations)
                    .iter()
                    .take(2)
                    .map(|(f, _)| report::feature_name(f))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            lines.push(format!(
                "| `{}` | {:.1}% | {indicators} |",
                fs.file_path,
                fs.ai_probability * 100.0
            ));
        }
        lines.push(String::new());

        lines.push("## Detailed File Analysis".into());
        lines.push(String::new());
        for fs in rs.file_scores.iter().take(5) {
            lines.push(format!("### {}", fs.file_path));
            lines.push(String::new());
            lines.push(format!(
                "**AI Probability:** {:.1}%",
                fs.ai_probability * 100.0
            ));
            lines.push(String::new());
            if !fs.feature_explanations.is_empty() {
                lines.push("**Indicators:**".into());
                lines.push(String::new());
                for (f, v) in sorted_desc(&fs.feature_explanations) {
                    lines.push(format!(
                        "- **{}:** {:.1}%",
                        report::feature_name(f),
                        v * 100.0
                    ));
                }
                lines.push(String::new());
            }
        }
    }

    lines.extend([
        "---".into(),
        String::new(),
        "*This report was generated by AI Code Detector*".into(),
        String::new(),
        "**Note:** This is a probabilistic analysis and should not be used as sole evidence.".into(),
        "AI detection is most reliable when combined with code review and other verification methods.".into(),
    ]);
    lines.join("\n")
}
