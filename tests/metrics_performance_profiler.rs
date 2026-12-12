//! Port of tests/test_metrics_performance_profiler.py. The dynamic profiler spawns a Python
//! interpreter (python3/python/AICD_PYTHON) running pytest under cProfile; tests that need pytest
//! skip at runtime with a message when it is not installed.
use aicd::analysis::performance::HotspotFunction;
use aicd::profiler::{PerformanceProfiler, find_python, merge_profiling_results};
use std::collections::BTreeMap;
use std::process::Command;

/// True when an interpreter with pytest is available; otherwise prints why the test is skipped.
fn have_pytest() -> bool {
    let Some(py) = find_python() else {
        eprintln!("SKIPPED: no Python interpreter (python3/python/AICD_PYTHON) found");
        return false;
    };
    let ok = Command::new(py)
        .args(["-m", "pytest", "--version"])
        .output()
        .is_ok_and(|o| o.status.success());
    if !ok {
        eprintln!("SKIPPED: `python -m pytest` is not available");
    }
    ok
}

fn hotspot(file: &str, name: &str, reasons: &[&str]) -> HotspotFunction {
    HotspotFunction {
        file_path: file.into(),
        function_name: name.into(),
        start_line: 1,
        risk_score: 0.5,
        reasons: reasons.iter().map(|s| s.to_string()).collect(),
        measured_time_seconds: None,
    }
}

#[test]
fn test_detect_entry_point_finds_pytest_tests_dir() {
    let tmp = tempfile::tempdir().unwrap();
    let tests = tmp.path().join("tests");
    std::fs::create_dir(&tests).unwrap();
    std::fs::write(
        tests.join("test_example.py"),
        "def test_ok():\n    assert True\n",
    )
    .unwrap();
    let ep = PerformanceProfiler::default()
        .detect_entry_point(tmp.path())
        .expect("entry point");
    assert!(ep.iter().any(|a| a == "pytest"));
}

#[test]
fn test_detect_entry_point_returns_none_without_tests() {
    let tmp = tempfile::tempdir().unwrap();
    assert!(
        PerformanceProfiler::default()
            .detect_entry_point(tmp.path())
            .is_none()
    );
}

#[test]
fn test_profile_returns_timings_for_executed_functions() {
    if !have_pytest() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let tests = tmp.path().join("tests");
    std::fs::create_dir(&tests).unwrap();
    std::fs::write(
        tmp.path().join("slow_module.py"),
        "def slow_function():\n    total = 0\n    for i in range(200):\n        for j in range(200):\n            total += i * j\n    return total\n",
    )
    .unwrap();
    std::fs::write(
        tests.join("test_slow.py"),
        "import sys\nsys.path.insert(0, '.')\nfrom slow_module import slow_function\n\ndef test_runs_slow_function():\n    assert slow_function() >= 0\n",
    )
    .unwrap();
    let p = PerformanceProfiler::new(30);
    let ep = p.detect_entry_point(tmp.path()).expect("entry point");
    let timings = p.profile(tmp.path(), &ep);
    assert!(timings.keys().any(|k| k.ends_with(":slow_function")));
}

#[test]
fn test_profile_returns_empty_dict_on_timeout() {
    if !have_pytest() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let tests = tmp.path().join("tests");
    std::fs::create_dir(&tests).unwrap();
    std::fs::write(
        tests.join("test_hang.py"),
        "import time\n\ndef test_hangs():\n    time.sleep(5)\n",
    )
    .unwrap();
    let p = PerformanceProfiler::new(1);
    let ep = p.detect_entry_point(tmp.path()).expect("entry point");
    assert!(p.profile(tmp.path(), &ep).is_empty());
}

#[test]
fn test_merge_profiling_results_attaches_measured_time() {
    let h = hotspot(
        "slow_module.py",
        "slow_function",
        &["nested loops 2 levels deep"],
    );
    let timings = BTreeMap::from([("/abs/path/slow_module.py:slow_function".to_string(), 0.042)]);
    let r = merge_profiling_results(vec![h], &timings);
    assert_eq!(r[0].measured_time_seconds, Some(0.042));
}

#[test]
fn test_merge_profiling_results_leaves_unmatched_hotspots_untouched() {
    let h = hotspot("a.py", "untouched", &["nested loops"]);
    let r = merge_profiling_results(vec![h], &BTreeMap::new());
    assert_eq!(r[0].measured_time_seconds, None);
}

#[test]
fn test_merge_uses_max_of_all_matching_keys() {
    let h = hotspot("a.py", "f", &["x"]);
    let timings = BTreeMap::from([
        ("a.py:f".to_string(), 0.1),
        ("b.py:f".to_string(), 0.3),
        ("c.py:g_f".to_string(), 9.0),
    ]);
    let r = merge_profiling_results(vec![h], &timings);
    assert_eq!(r[0].measured_time_seconds, Some(0.3));
}
