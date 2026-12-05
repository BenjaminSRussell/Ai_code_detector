//! Detector orchestration (port of `detector.py` and `detector_enhanced.py`).

use crate::aggregator::{FileScore, HeuristicAggregator, RepoScore};
use crate::analysis::history::HistoryAnalyzer;
use crate::analysis::pyast::{self, FileAst};
use crate::analysis::structural::{self, StructuralFeatures};
use crate::analysis::stylometry::{StylometricFeatures, StylometryAnalyzer};
use crate::cache::FileCache;
use crate::config::Config;
use crate::explainer;
use crate::filter::{self, FileFilter, FileInfo};
use crate::git::{self, RepoInfo};
use crate::model::{Classifier, Embedder, FEATURE_DIM, HashEmbedder};
use crate::util::{read_text, sha256_hex};
use serde_json::json;
use std::path::{Path, PathBuf};

pub struct Options {
    pub config: Option<PathBuf>,
    pub use_ml: bool,
    pub use_explanations: bool,
    pub embedder: String,
    pub explainer: String,
    pub ml_model_path: Option<PathBuf>,
    /// `AICodeDetector` (legacy, used by agent-scan): a Python parse failure marks the file
    /// `parse_failed` instead of silently falling back to regex-only features.
    pub strict_parse: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            config: None,
            use_ml: true,
            use_explanations: true,
            embedder: "hash".into(),
            explainer: "template".into(),
            ml_model_path: None,
            strict_parse: false,
        }
    }
}

pub struct Detector {
    pub config: Config,
    pub file_filter: FileFilter,
    pub stylometry: StylometryAnalyzer,
    pub history: HistoryAnalyzer,
    pub aggregator: HeuristicAggregator,
    pub use_ml: bool,
    pub use_explanations: bool,
    pub embedder: Option<Embedder>,
    pub classifier: Option<Classifier>,
    pub cache: Option<FileCache>,
    strict_parse: bool,
}

pub fn feature_vector(s: &StylometricFeatures, t: &StructuralFeatures) -> Vec<f64> {
    vec![
        s.comment_to_code_ratio,
        s.avg_comment_length / 100.0,
        s.boilerplate_comment_score,
        s.tutorial_comment_score,
        s.avg_identifier_length / 10.0,
        s.generic_name_ratio,
        s.identifier_entropy / 5.0,
        s.indentation_consistency,
        s.avg_line_length / 100.0,
        s.trailing_whitespace_ratio,
        s.code_duplication_score,
        s.intra_file_similarity,
        t.avg_cyclomatic_complexity / 10.0,
        t.complexity_to_docstring_ratio / 100.0,
        t.over_explained_simple_functions,
        t.generic_exception_ratio,
        t.print_error_pattern_score,
        t.try_except_ratio,
        t.unused_function_ratio,
        t.unused_import_ratio,
        t.unreachable_code_score,
        t.rare_api_combination_score,
        t.missing_cleanup_score,
    ]
}

impl Detector {
    pub fn new(opts: &Options) -> Result<Self, String> {
        Self::with_config(Config::load(opts.config.as_deref())?, opts)
    }

    pub fn with_config(config: Config, opts: &Options) -> Result<Self, String> {
        let file_filter = FileFilter::new(
            config.extensions.clone(),
            config.excluded_dirs.clone(),
            config.max_file_size_mb,
        );
        let stylometry =
            StylometryAnalyzer::new(&config.boilerplate_patterns, &config.generic_names)?;
        let aggregator = HeuristicAggregator {
            stylometry_weight: config.w_stylometry,
            structural_weight: config.w_structural,
            history_weight: config.w_history,
            file_threshold: config.file_threshold,
            repo_threshold: config.repo_threshold,
        };
        let (mut embedder, mut classifier) = (None, None);
        if opts.use_ml {
            let e = match opts.embedder.as_str() {
                "hash" => Embedder::Hash(HashEmbedder { dim: 256 }),
                "mlx" => Embedder::Mlx,
                other => return Err(format!("Unknown backend: {other}")),
            };
            let c = match opts.ml_model_path.as_deref().filter(|p| p.exists()) {
                Some(p) => Classifier::load(p)?,
                None => Classifier::new_default(e.dim(), FEATURE_DIM),
            };
            if (c.embedding_dim, c.feature_dim) != (e.dim(), FEATURE_DIM) {
                return Err(format!(
                    "model {} expects embedding_dim={}, feature_dim={}; this detector produces {}/{} (embedder={}). Retrain with `aicd train` using the same embedder.",
                    opts.ml_model_path
                        .as_deref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_default(),
                    c.embedding_dim,
                    c.feature_dim,
                    e.dim(),
                    FEATURE_DIM,
                    opts.embedder
                ));
            }
            embedder = Some(e);
            classifier = Some(c);
        }
        if opts.use_explanations && !["qwen", "template"].contains(&opts.explainer.as_str()) {
            return Err(format!("Unknown backend: {}", opts.explainer));
        }
        Ok(Self {
            history: HistoryAnalyzer::new(config.burst_threshold),
            config,
            file_filter,
            stylometry,
            aggregator,
            use_ml: opts.use_ml,
            use_explanations: opts.use_explanations,
            embedder,
            classifier,
            cache: None,
            strict_parse: opts.strict_parse,
        })
    }

    pub fn analyze_repo(&mut self, source: &str, verbose: bool) -> Result<RepoScore, String> {
        if verbose {
            println!("Loading repository: {source}");
        }
        let repo = git::load(source)?;
        if verbose {
            println!("Repository path: {}", repo.path.display());
            if repo.is_git {
                println!("Git repository with {} commits", repo.total_commits);
            }
        }
        if verbose {
            println!("Scanning for code files...");
        }
        let files = self.file_filter.scan_directory(&repo.path)?;
        if files.is_empty() {
            println!("No code files found!");
            return Ok(self.empty_result(&repo.path));
        }
        if verbose {
            let dist = filter::language_distribution(&files);
            println!("Found {} code files", files.len());
            println!("Languages: {}", py_dict_repr(&dist));
        }
        self.analyze_loaded(&repo, &files, None, verbose)
    }

    /// Score an already-loaded repo; `preloaded` supplies (code, ast) per relative path.
    pub fn analyze_loaded(
        &mut self,
        repo: &RepoInfo,
        files: &[FileInfo],
        preloaded: Option<&std::collections::HashMap<String, (String, Option<FileAst>)>>,
        verbose: bool,
    ) -> Result<RepoScore, String> {
        if files.is_empty() {
            return Ok(self.empty_result(&repo.path));
        }
        let mut scores = Vec::new();
        let mut total_lines = 0;
        for f in files {
            let s = match preloaded.and_then(|m| m.get(&f.relative_path)) {
                Some((code, ast)) => self.analyze_content(f, code, ast.clone()),
                None => self.analyze_or_reuse(f),
            };
            scores.push(s);
            total_lines += f.line_count;
        }
        if verbose {
            println!("Analyzing git history...");
        }
        let hist = self.history.analyze_repo(repo);
        if verbose && !self.strict_parse {
            println!("Computing final scores...");
        }
        let lang = filter::language_distribution(files);
        let mut rs = self
            .aggregator
            .aggregate_repo(scores, &hist, total_lines, lang);
        rs.repo_path = repo.path.display().to_string();
        if verbose && !self.strict_parse {
            println!("\nAnalysis complete!");
            println!("AI Probability: {:.1}%", rs.ai_probability * 100.0);
            if self.use_ml {
                println!("  (Enhanced with ML classifier)");
            }
            if self.use_explanations {
                println!("  (Includes natural language explanations)");
            }
        }
        rs.suppressed = self.file_filter.last_suppressed.to_value();
        if let Some(c) = &self.cache {
            rs.cache = Some(c.stats());
            if verbose {
                println!(
                    "Incremental: {} from cache, {} recomputed",
                    c.cached,
                    c.recomputed.len()
                );
            }
        }
        Ok(rs)
    }

    fn empty_result(&self, repo_path: &Path) -> RepoScore {
        RepoScore {
            repo_path: repo_path.display().to_string(),
            suppressed: self.file_filter.last_suppressed.to_value(),
            ..Default::default()
        }
    }

    fn analyze_or_reuse(&mut self, f: &FileInfo) -> FileScore {
        if self.cache.is_none() {
            return self.analyze_file(f);
        }
        let Ok(code) = read_text(&f.path) else {
            return self.analyze_file(f);
        };
        let sha = sha256_hex(code.as_bytes());
        if let Some(c) = self.cache.as_mut() {
            if let Some(hit) = c.get(&sha) {
                c.cached += 1;
                return crate::cache::score_from_value(&hit, &f.relative_path, &sha);
            }
        }
        let s = self.analyze_file(f);
        if let Some(c) = self.cache.as_mut() {
            c.recomputed.push(f.relative_path.clone());
            c.put(&sha, &s);
        }
        s
    }

    /// `_analyze_file_enhanced` / legacy `_analyze_file`.
    pub fn analyze_file(&self, f: &FileInfo) -> FileScore {
        match read_text(&f.path) {
            Ok(code) => self.analyze_content(f, &code, None),
            Err(_) => FileScore {
                file_path: f.relative_path.clone(),
                parse_failed: self.strict_parse,
                ..Default::default()
            },
        }
    }

    pub fn analyze_content(&self, f: &FileInfo, code: &str, ast: Option<FileAst>) -> FileScore {
        let mut ast = ast;
        if ast.is_none() {
            // The legacy detector (agent-scan, `strict_parse`) always used the default `python`
            // backend; the enhanced detector honours `analysis.ast_backend`.
            let backend = if self.strict_parse {
                "python"
            } else {
                self.config.ast_backend.as_str()
            };
            match pyast::parse_for_backend(&f.language, backend, f.path.clone(), code) {
                Ok(a) => ast = a,
                Err(()) if self.strict_parse => {
                    return FileScore {
                        file_path: f.relative_path.clone(),
                        parse_failed: true,
                        error: Some("AST parsing failed".into()),
                        ..Default::default()
                    };
                }
                Err(()) => {}
            }
        }
        let sty = self
            .stylometry
            .analyze_file(code, &f.language, ast.as_ref());
        let st = structural::analyze_file(code, ast.as_ref());
        let mut fs = self.aggregator.aggregate_file(&sty, &st);
        let mut ml_used = false;
        if let (true, Some(e), Some(c)) = (self.use_ml, &self.embedder, &self.classifier) {
            let p = c.predict(&e.embed(code), &feature_vector(&sty, &st));
            fs.ai_probability = 0.4 * fs.ai_probability + 0.6 * p;
            for (_, v) in fs.feature_contributions.iter_mut() {
                *v *= 0.4;
            }
            fs.feature_contributions
                .push(("ml_classifier".into(), 0.6 * p));
            ml_used = true;
        }
        if self.use_explanations && fs.ai_probability > 0.5 {
            fs.explanation = Some(explainer::explain(
                fs.ai_probability,
                &fs.feature_explanations,
                3,
            ));
        }
        fs.file_path = f.relative_path.clone();
        fs.language = Some(f.language.clone());
        fs.content_sha256 = Some(sha256_hex(code.as_bytes()));
        fs.features = Some(json!({"stylometry": serde_json::to_value(&sty).unwrap(),
                                  "structural": serde_json::to_value(&st).unwrap()}));
        fs.ml_used = ml_used;
        fs
    }
}

/// Python `repr(dict)` for `{str: int}`.
pub fn py_dict_repr(d: &[(String, usize)]) -> String {
    let items: Vec<String> = d.iter().map(|(k, v)| format!("'{k}': {v}")).collect();
    format!("{{{}}}", items.join(", "))
}
