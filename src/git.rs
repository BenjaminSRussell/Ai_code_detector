//! Repository loading and commit history (port of `ingest/git_loader.py`).
//!
//! History is read by shelling out to the `git` CLI (the Python version used GitPython,
//! which also required a `git` executable).

use sha1::{Digest, Sha1};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone)]
pub struct CommitInfo {
    pub sha: String,
    pub author: String,
    pub email: String,
    /// Unix seconds (only differences are ever used).
    pub timestamp: i64,
    pub message: String,
    pub files_changed: Vec<String>,
    /// The original always recorded 0 (GitPython raw diffs carry no patch text); kept for parity.
    pub lines_added: i64,
    pub lines_deleted: i64,
}

#[derive(Debug, Clone)]
pub struct RepoInfo {
    pub path: PathBuf,
    pub is_git: bool,
    pub remote_url: Option<String>,
    pub commits: Vec<CommitInfo>,
    pub authors: Vec<String>,
    pub total_commits: usize,
    pub first_commit_ts: Option<i64>,
    pub last_commit_ts: Option<i64>,
}

/// `Path.resolve()` without the Windows `\\?\` verbatim prefix.
pub fn resolve(p: &Path) -> PathBuf {
    let c = std::fs::canonicalize(p).unwrap_or_else(|_| {
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            std::env::current_dir().unwrap_or_default().join(p)
        }
    });
    let s = c.to_string_lossy();
    if let Some(rest) = s.strip_prefix(r"\\?\") {
        if let Some(unc) = rest.strip_prefix("UNC\\") {
            return PathBuf::from(format!(r"\\{unc}"));
        }
        return PathBuf::from(rest);
    }
    c
}

pub fn is_url(s: &str) -> bool {
    s.starts_with("http://") || s.starts_with("https://") || s.starts_with("git@")
}

pub fn load(source: &str) -> Result<RepoInfo, String> {
    let (path, remote) = if is_url(source) {
        (clone_repo(source)?, Some(source.to_string()))
    } else {
        let p = resolve(Path::new(source));
        if !p.exists() {
            return Err(format!("Path does not exist: {source}"));
        }
        (p, None)
    };
    Ok(analyze_repo(path, remote))
}

fn git(dir: &Path) -> Command {
    let mut c = Command::new("git");
    c.arg("-C").arg(dir).arg("-c").arg("core.quotepath=off");
    c
}

fn clone_repo(url: &str) -> Result<PathBuf, String> {
    let cache = std::env::temp_dir().join("ai_code_detector_cache");
    std::fs::create_dir_all(&cache).map_err(|e| e.to_string())?;
    let cleaned = url.trim_end_matches('/');
    let cleaned = cleaned.strip_suffix(".git").unwrap_or(cleaned).to_string();
    let owned = cleaned.replace(':', "/");
    let parts: Vec<&str> = owned.split('/').collect();
    let owner = if parts.len() >= 2 {
        parts[parts.len() - 2]
    } else {
        "unknown"
    };
    let repo_name = parts.last().copied().unwrap_or("repo");
    let mut h = Sha1::new();
    h.update(url.as_bytes());
    let digest: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
    let target = cache.join(format!("{owner}__{repo_name}__{}", &digest[..10]));
    if target.exists() {
        println!("Repository already cloned at {}", target.display());
        let out = git(&target)
            .args(["remote", "get-url", "origin"])
            .output()
            .map_err(|e| e.to_string())?;
        let origin = String::from_utf8_lossy(&out.stdout).trim().to_string();
        let o = origin.trim_end_matches('/');
        let o = o.strip_suffix(".git").unwrap_or(o);
        let wrapped = |m: String| {
            format!(
                "Could not update cached repo at {}: {m}. Delete the cache directory or pass a fresh cache_dir.",
                target.display()
            )
        };
        if o != cleaned {
            return Err(wrapped(format!(
                "Cache path {} belongs to {origin}, not {url}",
                target.display()
            )));
        }
        let st = git(&target)
            .arg("pull")
            .status()
            .map_err(|e| wrapped(e.to_string()))?;
        if !st.success() {
            return Err(wrapped("git pull failed".into()));
        }
        println!("Updated existing repository");
    } else {
        println!("Cloning {url} to {}", target.display());
        let st = Command::new("git")
            .arg("clone")
            .arg(url)
            .arg(&target)
            .status()
            .map_err(|e| e.to_string())?;
        if !st.success() {
            return Err(format!("git clone failed for {url}"));
        }
    }
    Ok(target)
}

fn analyze_repo(path: PathBuf, remote: Option<String>) -> RepoInfo {
    let non_git = |path: PathBuf| RepoInfo {
        path,
        is_git: false,
        remote_url: remote.clone(),
        commits: vec![],
        authors: vec![],
        total_commits: 0,
        first_commit_ts: None,
        last_commit_ts: None,
    };
    if !path.join(".git").exists() {
        return non_git(path);
    }
    // log.showRoot=false: the original only listed files `if commit.parents:`
    // (parity/corpus/real/ingest/git_loader.py:164), so the root commit has none.
    let out = git(&path)
        .args([
            "-c",
            "log.showRoot=false",
            "log",
            "-n",
            "500",
            "--diff-merges=first-parent",
            "--name-status",
            "-M",
            "-z",
        ])
        .arg("--format=%x01%H%x1f%an%x1f%ae%x1f%ct%x1f%B%x1f")
        .output();
    let mut commits = Vec::new();
    match out {
        Ok(o) if o.status.success() => {
            let text = String::from_utf8_lossy(&o.stdout).into_owned();
            for chunk in text.split('\x01').filter(|c| !c.is_empty()) {
                if let Some(c) = parse_commit(chunk) {
                    commits.push(c);
                }
            }
        }
        Ok(o) => println!(
            "Warning: Could not fully analyze git history: {}",
            String::from_utf8_lossy(&o.stderr).trim()
        ),
        Err(e) => println!("Warning: Could not fully analyze git history: {e}"),
    }
    let authors: BTreeSet<String> = commits.iter().map(|c| c.author.clone()).collect();
    RepoInfo {
        path,
        is_git: true,
        remote_url: remote,
        total_commits: commits.len(),
        first_commit_ts: commits.last().map(|c| c.timestamp),
        last_commit_ts: commits.first().map(|c| c.timestamp),
        authors: authors.into_iter().collect(),
        commits,
    }
}

fn parse_commit(chunk: &str) -> Option<CommitInfo> {
    let mut it = chunk.splitn(6, '\x1f');
    let sha = it.next()?.to_string();
    let author = it.next()?.to_string();
    let email = it.next()?.to_string();
    let ts: i64 = it.next()?.parse().ok()?;
    let message = crate::util::py_strip(it.next()?).to_string();
    let rest = it.next().unwrap_or("");
    let mut toks = rest
        .split('\0')
        .map(|t| t.trim_start_matches('\n'))
        .filter(|t| !t.is_empty());
    let mut files = Vec::new();
    while let Some(status) = toks.next() {
        let first = status.chars().next().unwrap_or('M');
        match first {
            'R' | 'C' => {
                let old = toks.next();
                let _new = toks.next();
                if let Some(o) = old {
                    files.push(o.to_string());
                }
            }
            _ => {
                if let Some(p) = toks.next() {
                    files.push(p.to_string());
                }
            }
        }
    }
    Some(CommitInfo {
        sha,
        author,
        email,
        timestamp: ts,
        message,
        files_changed: files,
        lines_added: 0,
        lines_deleted: 0,
    })
}
