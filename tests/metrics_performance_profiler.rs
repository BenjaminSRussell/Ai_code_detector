//! Port of tests/test_metrics_performance_profiler.py.
//! The opt-in dynamic profiler (`PerformanceProfiler`: detect pytest entry point, run the scanned
//! repo's test suite under cProfile, merge timings into hotspots) is deliberately NOT ported: it
//! needs a Python toolchain. `HotspotFunction` therefore has no `measured_time_seconds`.

#[test]
#[ignore = "NOT ported: dynamic profiler (PerformanceProfiler needs pytest+cProfile)"]
fn test_detect_entry_point_finds_pytest_tests_dir() {}

#[test]
#[ignore = "NOT ported: dynamic profiler (PerformanceProfiler needs pytest+cProfile)"]
fn test_detect_entry_point_returns_none_without_tests() {}

#[test]
#[ignore = "NOT ported: dynamic profiler (PerformanceProfiler needs pytest+cProfile)"]
fn test_profile_returns_timings_for_executed_functions() {}

#[test]
#[ignore = "NOT ported: dynamic profiler (PerformanceProfiler needs pytest+cProfile)"]
fn test_profile_returns_empty_dict_on_timeout() {}

#[test]
#[ignore = "NOT ported: dynamic profiler (merge_profiling_results / measured_time_seconds not in the Rust crate)"]
fn test_merge_profiling_results_attaches_measured_time() {}

#[test]
#[ignore = "NOT ported: dynamic profiler (merge_profiling_results / measured_time_seconds not in the Rust crate)"]
fn test_merge_profiling_results_leaves_unmatched_hotspots_untouched() {}
