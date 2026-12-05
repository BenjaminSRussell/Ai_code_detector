//! Command line (`aicd scan|agent-scan|explain|train|gate|eval|history`), mirroring the click CLI.

use crate::cache::{FileCache, KeyParts, analysis_key};
use crate::detector::{Detector, Options};
use crate::report;
use crate::store::{self, ScanStore};
use clap::{ArgAction, Parser, Subcommand, ValueEnum};
use serde_json::json;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};

fn unit_float(s: &str) -> Result<f64, String> {
    let v: f64 = s
        .parse()
        .map_err(|_| format!("'{s}' is not a valid float range value"))?;
    if (0.0..=1.0).contains(&v) {
        Ok(v)
    } else {
        Err(format!("{v} is not in the range 0.0<=x<=1.0."))
    }
}

fn existing(s: &str) -> Result<PathBuf, String> {
    let p = PathBuf::from(s);
    if p.exists() {
        Ok(p)
    } else {
        Err(format!("Path '{s}' does not exist."))
    }
}

fn existing_file(s: &str) -> Result<PathBuf, String> {
    let p = PathBuf::from(s);
    if p.is_file() {
        Ok(p)
    } else if p.exists() {
        Err(format!("File '{s}' is a directory."))
    } else {
        Err(format!("File '{s}' does not exist."))
    }
}

fn existing_dir(s: &str) -> Result<PathBuf, String> {
    let p = PathBuf::from(s);
    if p.is_dir() {
        Ok(p)
    } else {
        Err(format!("Directory '{s}' does not exist."))
    }
}

#[derive(Parser)]
#[command(
    name = "aicd",
    version,
    about = "AI code detector: one entrypoint, several subcommands.",
    disable_version_flag = true
)]
struct Cli {
    /// Show the version and exit.
    #[arg(long = "version", action = ArgAction::Version)]
    _version: Option<bool>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum Format {
    Json,
    Markdown,
    Both,
    Sarif,
    All,
}

#[derive(Clone, Copy, ValueEnum, PartialEq)]
pub enum Mode {
    Basic,
    Enhanced,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum Embedder {
    Hash,
    Mlx,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum ExplainerKind {
    Template,
    Qwen,
}

pub fn name_of<T: ValueEnum>(v: &T) -> String {
    v.to_possible_value().unwrap().get_name().to_string()
}

#[derive(Parser)]
pub struct ScanArgs {
    /// GitHub URL or local path.
    source: String,
    /// Path to config YAML file
    #[arg(short, long, value_parser = existing)]
    config: Option<PathBuf>,
    /// Output directory for reports
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Report format: json, markdown, both (json+markdown), sarif (GitHub code scanning), all
    #[arg(short, long, value_enum, ignore_case = true, default_value = "both")]
    format: Format,
    /// Lowest file AI probability that becomes a SARIF result (note level)
    #[arg(long, value_parser = unit_float, default_value = "0.4")]
    sarif_min_probability: f64,
    /// Append this run to a SQLite history (bare --store = default location)
    #[arg(long, num_args = 0..=1, default_missing_value = "__DEFAULT__")]
    store: Option<String>,
    /// Reuse results for files whose content, config and detector are unchanged (cache in the --store DB)
    #[arg(long)]
    incremental: bool,
    /// With --incremental: recompute every file and refresh the cache
    #[arg(long)]
    force_full: bool,
    /// Also write a self-contained HTML viewer
    #[arg(long = "html")]
    html_path: Option<PathBuf>,
    /// Initial threshold of the HTML viewer slider
    #[arg(long, value_parser = unit_float, default_value = "0.0")]
    html_threshold: f64,
    /// Detection mode: basic (Phase 1 only) or enhanced (Phase 1+2+3)
    #[arg(long, value_enum, ignore_case = true, default_value = "enhanced")]
    mode: Mode,
    /// Disable ML classifier (Phase 2)
    #[arg(long)]
    no_ml: bool,
    /// Disable natural language explanations (Phase 3)
    #[arg(long)]
    no_explanations: bool,
    /// Embedding backend for Phase 2
    #[arg(long, value_enum, ignore_case = true, default_value = "hash")]
    embedder: Embedder,
    /// Explanation backend for Phase 3
    #[arg(long, value_enum, ignore_case = true, default_value = "template")]
    explainer: ExplainerKind,
    /// Suppressions file (default: <repo>/.aicdignore when present)
    #[arg(long, value_parser = existing_file)]
    suppressions: Option<PathBuf>,
    /// Ignore .aicdignore and scan every file
    #[arg(long)]
    no_suppressions: bool,
    /// Suppress progress output
    #[arg(short, long)]
    quiet: bool,
}

#[derive(Parser)]
pub struct AgentArgs {
    /// GitHub URL or local path.
    pub source: String,
    #[arg(short, long, value_parser = existing)]
    pub config: Option<PathBuf>,
    /// Output directory for findings (defaults to the scanned repo root)
    #[arg(short, long)]
    pub output: Option<PathBuf>,
    /// Accepted for compatibility; dynamic profiling is not available in the Rust port
    #[arg(long)]
    pub profile: bool,
    /// Also write ai_scan_findings.sarif (SARIF 2.1.0 for GitHub code scanning)
    #[arg(long)]
    pub sarif: bool,
    #[arg(long, value_parser = existing_file)]
    pub suppressions: Option<PathBuf>,
    #[arg(long)]
    pub no_suppressions: bool,
    #[arg(short, long)]
    pub quiet: bool,
}

#[derive(Parser)]
pub struct ExplainArgs {
    #[arg(value_parser = existing_file)]
    pub file: PathBuf,
    #[arg(short, long, value_parser = existing)]
    pub config: Option<PathBuf>,
    #[arg(long, value_enum, ignore_case = true, default_value = "template")]
    pub explainer: ExplainerKind,
    /// Heuristics only (skip the Phase 2 classifier)
    #[arg(long)]
    pub no_ml: bool,
    /// Classifier weights from `aicd train`
    #[arg(long, value_parser = existing_file)]
    pub model: Option<PathBuf>,
    /// Print a JSON object instead of text
    #[arg(long = "json")]
    pub as_json: bool,
}

#[derive(Parser)]
pub struct TrainArgs {
    #[arg(value_parser = existing_file)]
    pub dataset: PathBuf,
    /// Where to write classifier weights (JSON)
    #[arg(short, long, required = true)]
    pub output: PathBuf,
    #[arg(long, default_value_t = 100)]
    pub epochs: usize,
    #[arg(long, default_value_t = 0.01)]
    pub learning_rate: f64,
    #[arg(short, long, value_parser = existing)]
    pub config: Option<PathBuf>,
}

#[derive(Parser)]
pub struct GateArgs {
    pub paths: Vec<PathBuf>,
    /// Fail when a file's AI probability is above this (default: $AICD_THRESHOLD or 0.7)
    #[arg(short, long, value_parser = unit_float)]
    pub threshold: Option<f64>,
    /// basic = heuristics only (stable, fast); enhanced adds the ML classifier
    #[arg(long, value_enum, default_value = "basic")]
    pub mode: Mode,
    /// Repository root (paths and .aicdignore are relative to it)
    #[arg(long, default_value = ".", value_parser = existing_dir)]
    pub root: PathBuf,
    /// Read newline-separated paths from a file ('-' for stdin)
    #[arg(long)]
    pub paths_from: Option<String>,
    #[arg(short, long, value_parser = existing_file)]
    pub config: Option<PathBuf>,
    /// Write a JSON report
    #[arg(long = "json")]
    pub json_out: Option<PathBuf>,
    /// Write SARIF 2.1.0
    #[arg(long = "sarif")]
    pub sarif_out: Option<PathBuf>,
    /// Append a Markdown table (default: $GITHUB_STEP_SUMMARY when set)
    #[arg(long = "summary", env = "GITHUB_STEP_SUMMARY")]
    pub summary_out: Option<PathBuf>,
    #[arg(long, value_parser = existing_file)]
    pub suppressions: Option<PathBuf>,
    #[arg(long)]
    pub no_suppressions: bool,
    #[arg(short, long)]
    pub quiet: bool,
}

#[derive(Parser)]
pub struct EvalArgs {
    #[arg(short, long, default_value = "datasets/manifest.yaml", value_parser = existing_file)]
    pub manifest: PathBuf,
    #[arg(short, long, default_value = "reports/eval")]
    pub out: PathBuf,
    /// Decision threshold for the confusion matrix
    #[arg(long, value_parser = unit_float, default_value = "0.5")]
    pub threshold: f64,
    /// Calibration bins
    #[arg(long, default_value_t = 10, value_parser = clap::value_parser!(u32).range(2..=50))]
    pub bins: u32,
    /// Fit the classifier on the train split; score the test split
    #[arg(long)]
    pub train: bool,
    #[arg(long, default_value_t = 200)]
    pub epochs: usize,
    /// Also evaluate an existing `aicd train` model on the test split
    #[arg(long, value_parser = existing_file)]
    pub model: Option<PathBuf>,
    /// Exit 1 if any scorer's ROC AUC is below this (regression guard)
    #[arg(long, value_parser = unit_float)]
    pub min_auc: Option<f64>,
    #[arg(short, long, value_parser = existing)]
    pub config: Option<PathBuf>,
    #[arg(short, long)]
    pub quiet: bool,
}

#[derive(Parser)]
pub struct HistoryArgs {
    #[arg(long)]
    pub store: Option<PathBuf>,
    /// Only scans of this repo (local path or source URL)
    #[arg(long)]
    pub repo: Option<String>,
    /// Show one scan's files and verdicts
    #[arg(long = "scan")]
    pub scan_id: Option<i64>,
    /// With --repo: this path's probability across scans
    #[arg(long = "file")]
    pub file_path: Option<String>,
    #[arg(long, default_value_t = 20)]
    pub limit: i64,
    #[arg(long = "json")]
    pub as_json: bool,
}

#[derive(Subcommand)]
enum Cmd {
    /// Analyze a GitHub repository or local directory for AI-generated code.
    Scan(Box<ScanArgs>),
    /// Scan a repository and produce agent-readable findings.
    AgentScan(AgentArgs),
    /// Score a single FILE and explain the top contributing features.
    Explain(ExplainArgs),
    /// Train the Phase 2 classifier from a labeled JSONL DATASET.
    Train(TrainArgs),
    /// Score PATHS (e.g. a PR's changed files) and exit 1 if any is above the threshold.
    Gate(GateArgs),
    /// Evaluate the detector on a labeled manifest (ROC AUC, calibration, confusion).
    Eval(EvalArgs),
    /// List stored scan runs (from `aicd scan --store`).
    History(HistoryArgs),
}

/// Entry point; returns the process exit code.
pub fn run() -> i32 {
    run_from(std::env::args_os())
}

pub fn run_from<I, T>(args: I) -> i32
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    use crate::cmds;
    let cli = match Cli::try_parse_from(args) {
        Ok(c) => c,
        Err(e) => {
            let code = e.exit_code();
            let _ = e.print();
            return code;
        }
    };
    use std::io::Write;
    let code = match cli.cmd {
        Cmd::Scan(a) => scan(*a),
        Cmd::AgentScan(a) => cmds::agent_scan(a),
        Cmd::Explain(a) => cmds::explain(a),
        Cmd::Train(a) => cmds::train(a),
        Cmd::Gate(a) => cmds::gate(a),
        Cmd::Eval(a) => cmds::eval(a),
        Cmd::History(a) => cmds::history(a),
    };
    let _ = std::io::stdout().flush();
    code
}

fn styled(text: &str, codes: &str) -> String {
    if std::io::stdout().is_terminal() {
        format!("{codes}{text}\x1b[0m")
    } else {
        text.to_string()
    }
}

fn rule() -> String {
    "=".repeat(60)
}

fn scan(a: ScanArgs) -> i32 {
    let quiet = a.quiet;
    let embedder = name_of(&a.embedder);
    let explainer = name_of(&a.explainer);
    if !quiet {
        println!("{}\nAI Code Detector (Enhanced)\n{}\n", rule(), rule());
        if a.mode == Mode::Enhanced {
            println!("Mode: Enhanced (Phase 1 + Phase 2 + Phase 3)");
            if !a.no_ml {
                println!("  ML classifier enabled\n  Embedder: {embedder}");
            }
            if !a.no_explanations {
                println!("  Explanations enabled\n  Explainer: {explainer}");
            }
        } else {
            println!("Mode: Basic (Phase 1 only)");
        }
        println!();
    }
    let use_ml = a.mode == Mode::Enhanced && !a.no_ml;
    let use_expl = a.mode == Mode::Enhanced && !a.no_explanations;
    let mut det = match Detector::new(&Options {
        config: a.config.clone(),
        use_ml,
        use_explanations: use_expl,
        embedder: embedder.clone(),
        explainer: explainer.clone(),
        ..Default::default()
    }) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("Error: {e}");
            return 1;
        }
    };
    det.file_filter.suppressions_file = a.suppressions.clone();
    if a.force_full && !a.incremental {
        eprintln!(
            "Usage: aicd scan [OPTIONS] SOURCE\n\nError: --force-full only makes sense with --incremental"
        );
        return 2;
    }
    let store_path = a.store.as_ref().map(|s| {
        if s == "__DEFAULT__" {
            store::default_store()
        } else {
            PathBuf::from(s)
        }
    });
    let mut cache_path = None;
    if a.incremental {
        let path = store_path.clone().unwrap_or_else(store::default_store);
        let db = match ScanStore::open(&path) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("Error: {e}");
                return 1;
            }
        };
        cache_path = Some(db.path.clone());
        let key = analysis_key(&KeyParts {
            detector_version: &store::detector_version(),
            config_fingerprint: &store::config_fingerprint(&det.config.raw),
            use_ml,
            use_explanations: use_expl,
            embedder: &embedder,
            explainer: &explainer,
            feature_dim: crate::model::FEATURE_DIM,
            parsers: json!({"backend": det.config.ast_backend, "python": "tree-sitter"}),
        });
        det.cache = Some(FileCache::new(db, key, a.force_full));
    }
    det.file_filter.use_suppressions = !a.no_suppressions;

    let started_at = store::now();
    let rs = match det.analyze_repo(&a.source, !quiet) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Error: {e}");
            return 1;
        }
    };
    if let (Some(c), Some(p)) = (det.cache.as_ref(), cache_path.as_ref()) {
        let s = c.stats();
        eprintln!(
            "Incremental: {} recomputed, {} from cache{} [{}]",
            s["recomputed"],
            s["cached"],
            if a.force_full { " (--force-full)" } else { "" },
            p.display()
        );
    }
    det.cache = None;

    if !quiet {
        println!("\n{}\nGenerating reports...\n{}\n", rule(), rule());
    }
    let out_dir = match &a.output {
        Some(o) => {
            if let Err(e) = std::fs::create_dir_all(o) {
                eprintln!("Error: {e}");
                return 1;
            }
            o.clone()
        }
        None => std::env::current_dir().unwrap_or_default(),
    };
    let saved = |res: Result<(), String>, label: &str, path: &Path| -> bool {
        match res {
            Ok(()) => {
                if !quiet {
                    println!("{label} saved to: {}", path.display());
                }
                true
            }
            Err(e) => {
                eprintln!("Error: {e}");
                false
            }
        }
    };
    use Format::*;
    if matches!(a.format, Json | Both | All) {
        let p = out_dir.join("ai_detection_report_enhanced.json");
        if !saved(report::write_enhanced_json(&rs, &p), "JSON report", &p) {
            return 1;
        }
    }
    if matches!(a.format, Markdown | Both | All) {
        let p = out_dir.join("ai_detection_report_enhanced.md");
        if !saved(
            report::write_enhanced_markdown(&rs, &p),
            "Markdown report",
            &p,
        ) {
            return 1;
        }
    }
    if matches!(a.format, Sarif | All) {
        let p = out_dir.join("ai_detection_report.sarif");
        if !saved(
            report::sarif::write_scan(&rs, a.sarif_min_probability, &p),
            "SARIF report",
            &p,
        ) {
            return 1;
        }
    }
    let mode_name = name_of(&a.mode);
    if let Some(h) = &a.html_path {
        if !saved(
            report::html::write(&rs, &mode_name, a.html_threshold, h),
            "HTML viewer",
            h,
        ) {
            return 1;
        }
    }
    if let Some(sp) = &store_path {
        let local = Path::new(&a.source);
        let source = if local.exists() {
            crate::git::resolve(local).display().to_string()
        } else {
            a.source.clone()
        };
        let r = ScanStore::open(sp).and_then(|mut db| {
            db.record(
                &rs,
                &source,
                &mode_name,
                use_ml,
                use_expl,
                &det.config.raw,
                det.aggregator.file_threshold,
                Some(&started_at),
            )
        });
        match r {
            Ok(id) => {
                if !quiet {
                    println!("Scan #{id} stored in: {}", sp.display());
                }
            }
            Err(e) => {
                eprintln!("Error: {e}");
                return 1;
            }
        }
    }
    if !quiet {
        println!("\n{}\nSummary\n{}\n", rule(), rule());
    }
    let pp = rs.ai_probability * 100.0;
    println!("Repository: {}", rs.repo_path);
    println!("AI Probability: {pp:.1}%");
    println!("Confidence: {:.1}%", rs.confidence * 100.0);
    println!();
    if pp >= 80.0 {
        println!(
            "{}",
            styled("Verdict: Very likely AI-generated", "\x1b[31m\x1b[1m")
        );
    } else if pp >= 60.0 {
        println!(
            "{}",
            styled("Verdict: Likely AI-generated", "\x1b[33m\x1b[1m")
        );
    } else if pp >= 40.0 {
        println!("{}", styled("Verdict: Possibly AI-assisted", "\x1b[33m"));
    } else {
        println!(
            "{}",
            styled("Verdict: Likely human-written", "\x1b[32m\x1b[1m")
        );
    }
    println!();
    if !rs.top_suspicious_files.is_empty() {
        println!("Top suspicious files:");
        for (i, path) in rs.top_suspicious_files.iter().take(5).enumerate() {
            if let Some(fs) = rs.file_scores.iter().find(|f| &f.file_path == path) {
                println!("  {}. {path} ({:.1}%)", i + 1, fs.ai_probability * 100.0);
                if let Some(e) = fs.explanation.as_ref().filter(|e| !e.is_empty()) {
                    println!("     └─ {}...", e.chars().take(100).collect::<String>());
                }
            }
        }
    }
    println!();
    if a.mode == Mode::Enhanced {
        println!(
            "{}",
            styled("Enhanced detection with ML + explanations", "\x1b[36m")
        );
    } else {
        println!(
            "{}",
            styled(
                "Basic detection (use --mode enhanced for ML + explanations)",
                "\x1b[34m"
            )
        );
    }
    println!("\nNote: This is probabilistic analysis. Use as one signal among many.");
    if pp >= 70.0 {
        2
    } else if pp >= 50.0 {
        1
    } else {
        0
    }
}
