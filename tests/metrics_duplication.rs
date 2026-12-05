//! Port of tests/test_metrics_duplication.py.
use aicd::analysis::duplication::RepoDuplicationAnalyzer;
use std::collections::BTreeSet;

fn files(v: &[(&str, &str)]) -> Vec<(String, String)> {
    v.iter()
        .map(|(a, b)| (a.to_string(), b.to_string()))
        .collect()
}

#[test]
fn test_no_duplication_across_distinct_files() {
    let f = RepoDuplicationAnalyzer::default().analyze_repo(&files(&[
        ("a.py", "def add(a, b):\n    return a + b\n"),
        ("b.py", "def subtract(a, b):\n    return a - b\n"),
    ]));
    assert_eq!(f.duplication_ratio, 0.0);
    assert!(f.duplicate_blocks.is_empty());
}

#[test]
fn test_detects_block_duplicated_across_files() {
    let shared = "def process(data):\n    result = []\n    for item in data:\n        result.append(item)\n    return result\n";
    let f = RepoDuplicationAnalyzer::default()
        .analyze_repo(&files(&[("a.py", shared), ("b.py", shared)]));
    assert!(f.duplication_ratio > 0.0);
    assert!(!f.duplicate_blocks.is_empty());
    let hit: BTreeSet<&str> = f.duplicate_blocks[0]
        .locations
        .iter()
        .map(|l| l.0.as_str())
        .collect();
    assert_eq!(hit, BTreeSet::from(["a.py", "b.py"]));
}

#[test]
fn test_intra_file_repetition_is_not_counted_as_cross_file_duplication() {
    let repeated = "x = 1\ny = 2\nz = 3\n";
    let f = RepoDuplicationAnalyzer::default()
        .analyze_repo(&files(&[("a.py", &format!("{repeated}{repeated}"))]));
    assert_eq!(f.duplication_ratio, 0.0);
    assert!(f.duplicate_blocks.is_empty());
}

#[test]
fn test_line_numbers_account_for_blank_lines() {
    let file_a = "\nimport sys\n\ndef process(data):\n    result = []\n    for item in data:\n        result.append(item)\n    return result\n";
    let file_b = "def process(data):\n    result = []\n    for item in data:\n        result.append(item)\n    return result\n";
    let f = RepoDuplicationAnalyzer::default()
        .analyze_repo(&files(&[("a.py", file_a), ("b.py", file_b)]));
    assert!(!f.duplicate_blocks.is_empty());
    let by_file: std::collections::HashMap<&str, usize> = f.duplicate_blocks[0]
        .locations
        .iter()
        .map(|l| (l.0.as_str(), l.1))
        .collect();
    assert_eq!(by_file["a.py"], 4);
    assert_eq!(by_file["b.py"], 1);
}

#[test]
fn test_shared_import_header_is_not_duplication() {
    let header = "import os\nimport sys\nfrom pathlib import Path\n";
    let f = RepoDuplicationAnalyzer::default().analyze_repo(&files(&[
        ("a.py", &format!("{header}def a():\n    return 1\n")),
        ("b.py", &format!("{header}def b():\n    return 2\n")),
    ]));
    assert!(f.duplicate_blocks.is_empty());
}

#[test]
fn test_copied_function_produces_one_merged_block() {
    let shared = "def process(data):\n    result = []\n    for item in data:\n        cleaned = item.strip()\n        if cleaned:\n            result.append(cleaned.upper())\n        else:\n            result.append('EMPTY')\n    return sorted(result)\n\n";
    let f = RepoDuplicationAnalyzer::default()
        .analyze_repo(&files(&[("a.py", shared), ("b.py", shared)]));
    assert_eq!(f.duplicate_blocks.len(), 1);
    let hit: BTreeSet<&str> = f.duplicate_blocks[0]
        .locations
        .iter()
        .map(|l| l.0.as_str())
        .collect();
    assert_eq!(hit, BTreeSet::from(["a.py", "b.py"]));
}
