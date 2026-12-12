//! Port of tests/test_metrics_performance.py (static pass).
use aicd::analysis::performance::{HotspotFunction, analyze_file};
use aicd::analysis::pyast::parse_python;
use std::path::PathBuf;

fn hotspots(code: &str) -> Vec<HotspotFunction> {
    let ast = parse_python(PathBuf::from("test.py"), code).unwrap();
    analyze_file(&ast, 20) // Python default top_n_hotspots = 20
}

#[test]
fn test_simple_function_has_no_hotspots() {
    assert!(hotspots("def add(a, b):\n    return a + b\n").is_empty());
}

#[test]
fn test_flags_nested_loops() {
    let h = hotspots(
        "def matrix_multiply(a, b):\n    result = []\n    for i in a:\n        for j in b:\n            result.append(i * j)\n    return result\n",
    );
    assert_eq!(h.len(), 1);
    assert_eq!(h[0].function_name, "matrix_multiply");
    assert!(h[0].risk_score > 0.0);
    assert!(h[0].reasons.iter().any(|r| r.contains("nested loops")));
}

#[test]
fn test_flags_nested_loops_inside_a_class_method() {
    let h = hotspots(
        "class Matrix:\n    def multiply(self, a, b):\n        result = []\n        for i in a:\n            for j in b:\n                result.append(i * j)\n        return result\n",
    );
    assert_eq!(h.len(), 1);
    assert_eq!(h[0].function_name, "multiply");
}

#[test]
fn test_flags_unmemoized_recursion() {
    let h = hotspots(
        "def fib(n):\n    if n <= 1:\n        return n\n    return fib(n - 1) + fib(n - 2)\n",
    );
    assert_eq!(h.len(), 1);
    assert!(h[0].reasons.iter().any(|r| r.contains("recursive")));
}

#[test]
fn test_memoized_recursion_is_not_flagged() {
    let h = hotspots(
        "from functools import lru_cache\n\n@lru_cache\ndef fib(n):\n    if n <= 1:\n        return n\n    return fib(n - 1) + fib(n - 2)\n",
    );
    assert!(h.is_empty());
}

#[test]
fn test_flags_self_recursion_in_class_method() {
    let h = hotspots(
        "class Fibonacci:\n    def fib(self, n):\n        if n <= 1:\n            return n\n        return self.fib(n - 1) + self.fib(n - 2)\n",
    );
    assert_eq!(h.len(), 1);
    assert_eq!(h[0].function_name, "fib");
    assert!(h[0].reasons.iter().any(|r| r.contains("recursive")));
}

#[test]
fn test_qualified_memoization_decorator_recognized() {
    let h = hotspots(
        "import functools\n\n@functools.lru_cache\ndef fib(n):\n    if n <= 1:\n        return n\n    return fib(n - 1) + fib(n - 2)\n",
    );
    assert!(h.is_empty());
}

#[test]
fn test_nested_function_deduplication() {
    let h = hotspots(
        "def outer(a, b):\n    def inner():\n        result = []\n        for i in a:\n            for j in b:\n                result.append(i * j)\n        return result\n    return inner()\n",
    );
    assert_eq!(h.len(), 1);
    assert_eq!(h[0].function_name, "outer");
}
