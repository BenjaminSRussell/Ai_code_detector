//! Port of tests/test_html_report.py (self-contained HTML findings viewer + additive contributions, #10).

use aicd::aggregator::{FileScore, HeuristicAggregator, RepoScore, structural_terms};
use aicd::analysis::structural::StructuralFeatures;
use aicd::analysis::stylometry::StylometricFeatures;
use aicd::report::html;
use assert_cmd::Command;
use regex::Regex;
use serde_json::Value;
use std::path::{Path, PathBuf};

fn examples() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples")
}

fn data(page: &str) -> Value {
    let re =
        Regex::new(r#"(?s)<script type="application/json" id="aicd-data">(.*?)</script>"#).unwrap();
    serde_json::from_str(&re.captures(page).expect("data block")[1]).unwrap()
}

fn scan(tmp: &Path, extra: &[&str], source: &Path) -> String {
    let out = tmp.join("out").join("report.html");
    Command::cargo_bin("aicd")
        .unwrap()
        .arg("scan")
        .arg(source)
        .args(["-q", "-f", "json", "-o"])
        .arg(tmp.join("out"))
        .arg("--html")
        .arg(&out)
        .args(extra)
        .assert()
        .code(predicates::ord::le(2)); // exit code encodes the verdict (0/1/2), not failure
    std::fs::read_to_string(out).unwrap()
}

fn approx(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

fn sum_shares(f: &Value) -> f64 {
    f["contributions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["share"].as_f64().unwrap())
        .sum()
}

#[test]
fn test_scan_examples_writes_openable_self_contained_report() {
    let tmp = tempfile::tempdir().unwrap();
    let page = scan(tmp.path(), &["--mode", "basic"], &examples());
    assert!(page.starts_with("<!doctype html>"));
    // nothing loaded from anywhere
    assert!(
        !Regex::new(r"<(script|link|img)[^>]+(src|href)=")
            .unwrap()
            .is_match(&page)
    );
    assert!(!page.contains("http://") && !page.contains("https://"));
    let d = data(&page);
    assert!(
        d["mode"] == "basic"
            && d["summary"]["total_files"] == 3
            && d["summary"]["total_lines"].as_i64().unwrap() > 200
    );
    let files = d["files"].as_array().unwrap();
    let probs: Vec<f64> = files
        .iter()
        .map(|f| f["ai_probability"].as_f64().unwrap())
        .collect();
    assert!(probs.windows(2).all(|w| w[0] >= w[1]), "{probs:?}");
    assert_eq!(files[0]["path"], "sample_ai_code.py");
    let report: Value = serde_json::from_str(
        &std::fs::read_to_string(tmp.path().join("out/ai_detection_report_enhanced.json")).unwrap(),
    )
    .unwrap();
    let by_path = |p: &str| {
        report["file_details"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["path"] == p)
            .unwrap()
            .clone()
    };
    for f in files {
        // No fabricated scores: viewer numbers are the scan's numbers.
        let r = by_path(f["path"].as_str().unwrap());
        assert!(approx(
            f["ai_probability"].as_f64().unwrap(),
            r["ai_probability"].as_f64().unwrap(),
            5e-4
        ));
        assert!(approx(
            sum_shares(f),
            f["ai_probability"].as_f64().unwrap(),
            1e-3
        ));
    }
    let top: Vec<&Value> = files[0]["contributions"]
        .as_array()
        .unwrap()
        .iter()
        .take(5)
        .collect();
    assert_eq!(top.len(), 5);
    let shares: Vec<f64> = top.iter().map(|c| c["share"].as_f64().unwrap()).collect();
    assert!(shares.windows(2).all(|w| w[0] >= w[1]), "{shares:?}");
    let tf: Vec<&Value> = by_path("sample_ai_code.py")["top_features"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["feature"].clone())
        .map(Box::new)
        .map(|b| &*Box::leak(b))
        .collect();
    let want: Vec<&Value> = top.iter().map(|c| &c["feature"]).collect();
    assert_eq!(tf, want);
}

#[test]
fn test_enhanced_mode_keeps_contributions_additive() {
    let tmp = tempfile::tempdir().unwrap();
    let d = data(&scan(tmp.path(), &["--mode", "enhanced"], &examples()));
    for f in d["files"].as_array().unwrap() {
        assert!(
            f["contributions"]
                .as_array()
                .unwrap()
                .iter()
                .any(|c| c["feature"] == "ml_classifier")
        );
        assert!(approx(
            sum_shares(f),
            f["ai_probability"].as_f64().unwrap(),
            1e-3
        ));
    }
}

#[test]
fn test_empty_scan_renders_empty_state() {
    let tmp = tempfile::tempdir().unwrap();
    let empty = tmp.path().join("empty");
    std::fs::create_dir(&empty).unwrap();
    let page = scan(tmp.path(), &["--mode", "basic"], &empty);
    let d = data(&page);
    assert!(
        d["files"].as_array().unwrap().is_empty() && d["summary"]["verdict"] == "No files scanned"
    );
    assert!(page.contains("No files were scanned"));
}

fn repo(paths_and_probs: &[(&str, f64)], explanation: Option<&str>) -> RepoScore {
    let files: Vec<FileScore> = paths_and_probs
        .iter()
        .map(|(p, prob)| FileScore {
            file_path: p.to_string(),
            ai_probability: *prob,
            stylometry_score: *prob,
            structural_score: *prob,
            feature_contributions: vec![("generic_naming".into(), *prob)],
            explanation: explanation.map(str::to_string),
            ..Default::default()
        })
        .collect();
    RepoScore {
        repo_path: "r".into(),
        ai_probability: 0.5,
        confidence: 0.5,
        stylometry_score: 0.5,
        structural_score: 0.5,
        history_score: 0.0,
        total_files_analyzed: files.len(),
        total_lines_analyzed: 10,
        language_distribution: vec![("python".into(), files.len())],
        file_scores: files,
        ..Default::default()
    }
}

#[test]
fn test_hostile_paths_cannot_break_out_of_the_data_block() {
    let evil = "</script><img src=x onerror=alert(1)>.py";
    let page = html::render(
        &repo(&[(evil, 0.9)], Some("<b>x</b> & \u{2028}")),
        "enhanced",
        0.25,
    );
    assert!(!page.contains("</script><img"));
    let d = data(&page);
    assert_eq!(d["files"][0]["path"], evil);
    assert!(
        d["files"][0]["explanation"]
            .as_str()
            .unwrap()
            .starts_with("<b>")
    );
    assert_eq!(d["default_threshold"], 0.25);
}

#[test]
fn test_aggregator_contributions_sum_and_cap() {
    // Out-of-range scores (2.0 everywhere) push the raw sum past the 1.0 cap.
    let sty = StylometricFeatures {
        comment_to_code_ratio: 2.0,
        avg_comment_length: 2.0,
        boilerplate_comment_score: 2.0,
        tutorial_comment_score: 2.0,
        avg_identifier_length: 2.0,
        generic_name_ratio: 2.0,
        identifier_entropy: 0.0,
        indentation_consistency: 2.0,
        avg_line_length: 2.0,
        trailing_whitespace_ratio: 0.0,
        code_duplication_score: 2.0,
        intra_file_similarity: 2.0,
    };
    let st = StructuralFeatures {
        avg_cyclomatic_complexity: 1.0,
        complexity_to_docstring_ratio: 100.0,
        over_explained_simple_functions: 2.0,
        generic_exception_ratio: 2.0,
        print_error_pattern_score: 2.0,
        try_except_ratio: 2.0,
        unused_function_ratio: 2.0,
        unused_import_ratio: 2.0,
        unreachable_code_score: 2.0,
        rare_api_combination_score: 2.0,
        missing_cleanup_score: 2.0,
    };
    let agg = HeuristicAggregator::default();
    let raw: f64 = structural_terms(&st).iter().map(|(_, v)| v).sum();
    assert!(raw > 1.0); // structural raw terms exceed the cap
    let fs = agg.aggregate_file(&sty, &st);
    assert!(approx(fs.ai_probability, 1.0, 1e-9));
    let total: f64 = fs.feature_contributions.iter().map(|(_, v)| v).sum();
    assert!(approx(total, fs.ai_probability, 1e-9), "{total}");
    assert_eq!(fs.structural_score, 1.0); // Python: agg._score_structural(st) == 1.0
}

fn script(page: &str) -> String {
    Regex::new(r"(?s)<script>(.*?)</script>")
        .unwrap()
        .captures(page)
        .unwrap()[1]
        .to_string()
}

fn have(cmd: &str) -> bool {
    std::process::Command::new(cmd)
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

/// Skipped at runtime (passes vacuously) when node is not installed, like the Python skipif.
#[test]
fn test_viewer_javascript_parses() {
    if !have("node") {
        eprintln!("SKIP: node not installed");
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let js = tmp.path().join("viewer.js");
    std::fs::write(
        &js,
        script(&html::render(
            &repo(&[("a.py", 0.9)], None),
            "enhanced",
            0.0,
        )),
    )
    .unwrap();
    let st = std::process::Command::new("node")
        .arg("--check")
        .arg(&js)
        .status()
        .unwrap();
    assert!(st.success());
}

/// Skipped at runtime (passes vacuously) when no headless Chrome is found, like the Python skipif.
#[test]
fn test_threshold_query_param_filters_table_in_browser() {
    let Some(chrome) = ["google-chrome", "chromium", "chromium-browser"]
        .into_iter()
        .find(|c| have(c))
    else {
        eprintln!("SKIP: no headless Chrome");
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    let out = tmp.path().join("r.html");
    html::write(
        &repo(&[("high.py", 0.9), ("mid.py", 0.5), ("low.py", 0.1)], None),
        "enhanced",
        0.0,
        &out,
    )
    .unwrap();
    let uri = format!("file:///{}", out.display().to_string().replace('\\', "/"));
    let dom = |query: &str| -> Option<String> {
        let res = std::process::Command::new(chrome)
            .args([
                "--headless=new",
                "--no-sandbox",
                "--disable-gpu",
                "--dump-dom",
            ])
            .arg(format!("{uri}{query}"))
            .output()
            .ok()?;
        let s = String::from_utf8_lossy(&res.stdout).into_owned();
        (res.status.success() && (s.contains("<tbody") || s.contains("empty"))).then_some(s)
    };
    let Some(all_rows) = dom("") else {
        eprintln!("SKIP: headless Chrome unusable");
        return;
    };
    assert!(
        ["high.py", "mid.py", "low.py"]
            .iter()
            .all(|p| all_rows.contains(&format!("data-path=\"{p}\"")))
    );
    let filtered = dom("?threshold=0.6").unwrap();
    assert!(
        filtered.contains("data-path=\"high.py\"") && !filtered.contains("data-path=\"mid.py\"")
    );
    assert!(filtered.contains("1 of 3 files at or above 60.0%"));
    let detail = dom("#file=mid.py").unwrap();
    assert!(
        detail.contains("Top contributing features") && detail.contains("Generic identifier names")
    );
}
