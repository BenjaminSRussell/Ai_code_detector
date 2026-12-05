//! Port of tests/test_reporter_findings.py (agent-facing findings report writers).
use aicd::report::findings::{
    Finding, ScanFindings, json_value, markdown, write_json, write_markdown,
};
use serde_json::{Value, json};

fn finding(
    kind: &str,
    file: &str,
    line: Option<usize>,
    function: Option<&str>,
    sev: &str,
    desc: &str,
    ev: Value,
) -> Finding {
    Finding {
        kind: kind.into(),
        file: file.into(),
        severity: sev.into(),
        description: desc.into(),
        line,
        function: function.map(str::to_string),
        evidence: ev,
    }
}

fn slow() -> Finding {
    finding(
        "performance_hotspot",
        "src/slow.py",
        Some(42),
        Some("matrix_multiply"),
        "warning",
        "Nested loops 2 levels deep suggest O(n^2) behavior.",
        json!({}),
    )
}

fn attribution() -> Finding {
    finding(
        "ai_attribution",
        "src/app.py",
        None,
        None,
        "high",
        "Commit message contains a Claude Code attribution trailer.",
        json!({"commit_sha": "abc123"}),
    )
}

fn sample() -> ScanFindings {
    ScanFindings {
        repo_path: "/tmp/example".into(),
        ai_probability: 0.72,
        findings: vec![slow(), attribution()],
        suppressed: json!({}),
    }
}

const NOTE: &str = "independent of and not included in the AI Probability score";

#[test]
fn test_markdown_writer_includes_all_findings() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("AI_SCAN_FINDINGS.md");
    let report = markdown(&sample());
    write_markdown(&sample(), &path).unwrap();
    assert!(report.contains("ai_attribution"));
    assert!(report.contains("performance_hotspot"));
    assert!(report.contains("src/slow.py:42"));
    assert!(path.exists());
}

#[test]
fn test_markdown_writer_sorts_high_severity_first() {
    let report = markdown(&sample());
    assert!(report.find("[HIGH]").unwrap() < report.find("[WARNING]").unwrap());
}

#[test]
fn test_markdown_writer_handles_no_findings() {
    let empty = ScanFindings {
        repo_path: "/tmp/clean".into(),
        ai_probability: 0.1,
        findings: vec![],
        suppressed: json!({}),
    };
    assert!(markdown(&empty).contains("No findings."));
}

#[test]
fn test_markdown_writer_includes_verdict_for_known_probability() {
    assert!(markdown(&sample()).contains("**Verdict:** Likely AI-generated"));
}

#[test]
fn test_markdown_writer_includes_attribution_note_when_attribution_present() {
    assert!(markdown(&sample()).contains(NOTE));
}

#[test]
fn test_markdown_writer_omits_attribution_note_when_no_attribution_findings() {
    let f = ScanFindings {
        repo_path: "/tmp/example".into(),
        ai_probability: 0.72,
        findings: vec![slow()],
        suppressed: json!({}),
    };
    let report = markdown(&f);
    assert!(!report.contains(NOTE));
    assert!(report.contains("**Verdict:**"));
}

#[test]
fn test_json_writer_produces_valid_json_with_all_fields() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("ai_scan_findings.json");
    write_json(&sample(), &path).unwrap();
    assert!(path.exists());
    let payload: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    assert_eq!(payload, json_value(&sample()));
    assert_eq!(payload["repo_path"], "/tmp/example");
    assert_eq!(payload["findings"].as_array().unwrap().len(), 2);
    assert_eq!(payload["findings"][0]["line"], 42);
    assert_eq!(payload["findings"][1]["type"], "ai_attribution");
}
