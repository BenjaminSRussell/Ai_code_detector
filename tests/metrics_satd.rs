//! Port of tests/test_metrics_satd.py.
use aicd::analysis::satd::analyze_file;

#[test]
fn test_no_markers_in_clean_code() {
    let f = analyze_file("def add(a, b):\n    return a + b\n", "clean.py");
    assert!(f.markers.is_empty());
    assert_eq!(f.density, 0.0);
}

#[test]
fn test_detects_todo_and_fixme_markers() {
    let code = "def process(data):\n    # TODO: handle empty input\n    result = data\n    # FIXME this is broken for negative numbers\n    return result\n";
    let f = analyze_file(code, "messy.py");
    assert_eq!(f.markers.len(), 2);
    assert_eq!(f.markers[0].marker, "TODO");
    assert_eq!(f.markers[0].line, 2);
    assert_eq!(f.markers[1].marker, "FIXME");
    assert!(f.density > 0.0);
}

#[test]
fn test_marker_matching_is_word_bounded() {
    assert!(
        analyze_file("TODOLIST = []\n", "vars.py")
            .markers
            .is_empty()
    );
}

#[test]
fn test_multiple_markers_on_single_line() {
    let f = analyze_file("    # TODO: fix this HACK\n", "multi.py");
    assert_eq!(f.markers.len(), 2);
    let found: Vec<&str> = f.markers.iter().map(|m| m.marker.as_str()).collect();
    assert!(found.contains(&"TODO"));
    assert!(found.contains(&"HACK"));
}

#[test]
fn test_satd_marker_fields() {
    let f = analyze_file(
        "def process():\n    # TODO: handle edge case\n    pass\n",
        "test_file.py",
    );
    assert_eq!(f.markers.len(), 1);
    let m = &f.markers[0];
    assert_eq!(m.file_path, "test_file.py");
    assert!(m.text.contains("TODO"));
    assert!(m.text.contains("handle edge case"));
}

#[test]
fn test_hack_and_xxx_markers_and_case_insensitive() {
    let code = "# HACK: temporary workaround\n# XXX: refactor this\n# todo: case insensitive\n# fixme: also lowercase\n";
    let f = analyze_file(code, "all_markers.py");
    assert_eq!(f.markers.len(), 4);
    let found: Vec<&str> = f.markers.iter().map(|m| m.marker.as_str()).collect();
    for k in ["HACK", "XXX", "TODO", "FIXME"] {
        assert!(found.contains(&k), "{k}");
    }
}
