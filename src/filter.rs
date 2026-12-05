//! File discovery (port of `ingest/file_filter.py`).

use crate::suppress::{SuppressionSummary, Suppressions};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct FileInfo {
    pub path: PathBuf,
    /// Relative to the scan root, always `/`-separated.
    pub relative_path: String,
    pub language: String,
    pub size_bytes: u64,
    pub line_count: usize,
}

pub fn language_for(suffix: &str) -> &'static str {
    match suffix {
        ".py" => "python",
        ".js" | ".jsx" => "javascript",
        ".ts" | ".tsx" => "typescript",
        ".go" => "go",
        ".rs" => "rust",
        ".c" | ".h" => "c",
        ".cpp" | ".cc" | ".cxx" | ".hpp" => "cpp",
        ".java" => "java",
        ".rb" => "ruby",
        ".php" => "php",
        ".cs" => "csharp",
        ".swift" => "swift",
        ".kt" => "kotlin",
        ".scala" => "scala",
        ".r" => "r",
        ".m" => "objective-c",
        ".sh" => "bash",
        ".pl" => "perl",
        ".lua" => "lua",
        _ => "unknown",
    }
}

/// `Path.suffix`.
pub fn suffix_of(name: &str) -> &str {
    match name.rfind('.') {
        Some(i) if i > 0 && i < name.len() - 1 => &name[i..],
        _ => "",
    }
}

pub struct FileFilter {
    pub supported_extensions: HashSet<String>,
    pub excluded_dirs: HashSet<String>,
    pub max_file_size_bytes: u64,
    pub suppressions_file: Option<PathBuf>,
    pub use_suppressions: bool,
    pub last_suppressed: SuppressionSummary,
}

impl FileFilter {
    pub fn new(exts: Vec<String>, excluded: Vec<String>, max_mb: f64) -> Self {
        Self {
            supported_extensions: exts.into_iter().collect(),
            excluded_dirs: excluded.into_iter().collect(),
            max_file_size_bytes: (max_mb * 1024.0 * 1024.0) as u64,
            suppressions_file: None,
            use_suppressions: true,
            last_suppressed: SuppressionSummary::default(),
        }
    }

    pub fn scan_directory(&mut self, root: &Path) -> Result<Vec<FileInfo>, String> {
        let sup = if self.use_suppressions {
            Suppressions::load(root, self.suppressions_file.as_deref())?
        } else {
            Suppressions::default()
        };
        let mut summary = SuppressionSummary {
            source: sup.source.clone(),
            rules: sup.rules.clone(),
            ..Default::default()
        };
        let mut files = Vec::new();
        self.walk(root, root, &sup, &mut summary, &mut files);
        self.last_suppressed = summary;
        Ok(files)
    }

    fn walk(
        &self,
        root: &Path,
        dir: &Path,
        sup: &Suppressions,
        summary: &mut SuppressionSummary,
        out: &mut Vec<FileInfo>,
    ) {
        let Ok(rd) = std::fs::read_dir(dir) else {
            return;
        };
        let mut names: Vec<(String, PathBuf, bool)> = Vec::new();
        for e in rd.flatten() {
            let p = e.path();
            let name = e.file_name().to_string_lossy().into_owned();
            let Ok(ft) = e.file_type() else { continue };
            let is_dir = if ft.is_symlink() {
                p.is_dir()
            } else {
                ft.is_dir()
            };
            names.push((name, p, is_dir));
        }
        names.sort_by(|a, b| a.0.cmp(&b.0));
        for (name, path, is_dir) in &names {
            if *is_dir {
                continue;
            }
            if !self.supported_extensions.contains(suffix_of(name)) {
                continue;
            }
            let rel = path
                .strip_prefix(root)
                .unwrap_or(path)
                .to_string_lossy()
                .replace('\\', "/");
            if !sup.rules.is_empty() {
                if let Some(rule) = sup.match_path(&rel) {
                    summary.record(&rel, rule);
                    continue;
                }
            }
            let Ok(meta) = std::fs::metadata(path) else {
                continue;
            };
            if meta.len() > self.max_file_size_bytes {
                continue;
            }
            let line_count = match std::fs::read(path) {
                Ok(d) => {
                    d.iter().filter(|&&b| b == b'\n').count()
                        + usize::from(!d.is_empty() && !d.ends_with(b"\n"))
                }
                Err(_) => 0,
            };
            out.push(FileInfo {
                path: path.clone(),
                relative_path: rel,
                language: language_for(suffix_of(name)).to_string(),
                size_bytes: meta.len(),
                line_count,
            });
        }
        for (name, path, is_dir) in &names {
            if *is_dir
                && !self.excluded_dirs.contains(name)
                && !std::fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink())
            {
                self.walk(root, path, sup, summary, out);
            }
        }
    }
}

/// First-seen order, like the Python dict.
pub fn language_distribution(files: &[FileInfo]) -> Vec<(String, usize)> {
    let mut m: Vec<(String, usize)> = Vec::new();
    for f in files {
        match m.iter_mut().find(|(k, _)| *k == f.language) {
            Some((_, n)) => *n += 1,
            None => m.push((f.language.clone(), 1)),
        }
    }
    m
}
