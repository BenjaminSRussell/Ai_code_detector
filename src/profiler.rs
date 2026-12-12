//! Opt-in dynamic profiling (port of `PerformanceProfiler` / `merge_profiling_results` in
//! `analysis/metrics_performance.py`).
//!
//! Profiling a Python repo's test suite inherently needs a Python interpreter, so this spawns one
//! (`AICD_PYTHON`, else `python3`, else `python`) to run `python -m cProfile -o <stats> <entry>`
//! and then a tiny embedded helper that loads the stats with `pstats` and prints per-function
//! cumulative times as JSON. It executes code from the scanned repository: callers must only
//! invoke it behind an explicit opt-in flag.

use crate::analysis::performance::HotspotFunction;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Reads the cProfile stats file and prints `[[file, func_name, cumulative_seconds], ...]`.
const STATS_HELPER: &str = "import sys, json, pstats\n\
s = pstats.Stats(sys.argv[1])\n\
out = [[k[0], k[2], v[3]] for k, v in s.stats.items()]\n\
sys.stdout.write(json.dumps(out))\n";

/// Locate a usable Python interpreter (the role `sys.executable` played in the original).
pub fn find_python() -> Option<PathBuf> {
    let mut cands: Vec<String> = vec![];
    if let Ok(p) = std::env::var("AICD_PYTHON") {
        if !p.is_empty() {
            cands.push(p);
        }
    }
    cands.push("python3".into());
    cands.push("python".into());
    let runs = |c: &PathBuf, code: &str| {
        // Rejects e.g. the Windows Store launcher stubs, which exist but cannot run code.
        Command::new(c)
            .args(["-c", code])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    };
    let usable: Vec<PathBuf> = cands
        .into_iter()
        .map(PathBuf::from)
        .filter(|c| runs(c, "import cProfile, pstats"))
        .collect();
    // The entry point is pytest, so prefer an interpreter that has it installed.
    usable
        .iter()
        .find(|c| runs(c, "import pytest"))
        .or(usable.first())
        .cloned()
}

pub struct PerformanceProfiler {
    pub timeout_seconds: u64,
    python: Option<PathBuf>,
}

impl Default for PerformanceProfiler {
    fn default() -> Self {
        Self::new(30)
    }
}

impl PerformanceProfiler {
    pub fn new(timeout_seconds: u64) -> Self {
        Self {
            timeout_seconds,
            python: find_python(),
        }
    }

    /// True when a Python interpreter was found.
    pub fn available(&self) -> bool {
        self.python.is_some()
    }

    /// A pytest invocation (argv minus the interpreter) if `tests/` has a `test_*.py`.
    pub fn detect_entry_point(&self, repo_path: &Path) -> Option<Vec<String>> {
        let tests = repo_path.join("tests");
        let has_test = std::fs::read_dir(&tests).ok()?.flatten().any(|e| {
            let n = e.file_name().to_string_lossy().into_owned();
            n.starts_with("test_") && n.ends_with(".py")
        });
        has_test.then(|| {
            vec![
                "-m".into(),
                "pytest".into(),
                tests.display().to_string(),
                "-q".into(),
            ]
        })
    }

    /// Run `entry_point` under cProfile; returns `"file:function" -> cumulative seconds`.
    /// Empty on timeout, spawn failure, missing stats or any load error.
    pub fn profile(&self, repo_path: &Path, entry_point: &[String]) -> BTreeMap<String, f64> {
        let Some(py) = &self.python else {
            return BTreeMap::new();
        };
        let Some(tmp) = TempDir::new() else {
            return BTreeMap::new();
        };
        let stats = tmp.0.join("profile.stats");
        let mut cmd = Command::new(py);
        cmd.args(["-m", "cProfile", "-o"])
            .arg(&stats)
            .args(entry_point)
            .current_dir(repo_path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        let Ok(mut child) = cmd.spawn() else {
            return BTreeMap::new();
        };
        let deadline = Instant::now() + Duration::from_secs(self.timeout_seconds);
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) if Instant::now() >= deadline => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return BTreeMap::new();
                }
                Ok(None) => std::thread::sleep(Duration::from_millis(10)),
                Err(_) => return BTreeMap::new(),
            }
        }
        if !stats.exists() {
            return BTreeMap::new();
        }
        load_stats(py, &stats).unwrap_or_default()
    }
}

fn load_stats(py: &Path, stats: &Path) -> Option<BTreeMap<String, f64>> {
    let out = Command::new(py)
        .args(["-c", STATS_HELPER])
        .arg(stats)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let rows: Vec<(String, String, f64)> = serde_json::from_slice(&out.stdout).ok()?;
    // Like the original dict: a later duplicate "file:func" key overwrites an earlier one.
    Some(
        rows.into_iter()
            .map(|(f, n, t)| (format!("{f}:{n}"), t))
            .collect(),
    )
}

/// Attach the max profiled cumulative time of any `*:<function_name>` key to each hotspot.
pub fn merge_profiling_results(
    mut hotspots: Vec<HotspotFunction>,
    timings: &BTreeMap<String, f64>,
) -> Vec<HotspotFunction> {
    for h in hotspots.iter_mut() {
        let suffix = format!(":{}", h.function_name);
        let best = timings
            .iter()
            .filter(|(k, _)| k.ends_with(&suffix))
            .map(|(_, v)| *v)
            .fold(None, |m: Option<f64>, v| Some(m.map_or(v, |m| m.max(v))));
        if best.is_some() {
            h.measured_time_seconds = best;
        }
    }
    hotspots
}

/// Minimal self-cleaning temp dir (the `tempfile` crate is dev-only).
struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Option<Self> {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let p = std::env::temp_dir().join(format!("aicd_prof_{}_{nanos}", std::process::id()));
        std::fs::create_dir_all(&p).ok()?;
        Some(Self(p))
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
