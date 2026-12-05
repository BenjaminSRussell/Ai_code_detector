//! Port of tests/test_tree_sitter.py (tree-sitter structural backends, #7).
//!
//! The Rust port deliberately has NO tree-sitter backends for JS/TS/Go/Rust (only Python, via
//! tree-sitter-python): non-Python files always take the regex fallback, which is exactly what the
//! Python tool does when the optional grammars are not installed. Tests of that fallback path are
//! ported; tests that need the grammars are `#[ignore]` stubs. The Python `ASTParserFactory`
//! has no Rust counterpart (`aicd::analysis::pyast` is the Python parser; non-Python => no AST).

use aicd::analysis::pyast::{ClassInfo, FileAst, FunctionInfo};
use aicd::analysis::structural;
use aicd::config::{Config, default_value};
use aicd::detector::{Detector, Options};
use aicd::eval::file_info;
use serde_json::json;
use std::path::PathBuf;

fn fix(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/tree_sitter")
        .join(name)
}

fn basic_detector() -> Detector {
    Detector::new(&Options {
        use_ml: false,
        use_explanations: false,
        ..Default::default()
    })
    .unwrap()
}

// ---- always run --------------------------------------------------------------

/// Python half: `ASTParserFactory.get_parser(...)` returning None for non-Python languages
/// (regex fallback) is observable here as "no AST => the AST-derived structural metrics are 0".
/// Invalid `ast_backend` values are covered by `test_detector_validates_backend`.
#[test]
fn test_backend_selection_and_fallbacks() {
    let det = basic_detector();
    for name in ["service.ts", "server.go", "lib.rs"] {
        let path = fix(name);
        let info = file_info(&path).unwrap();
        assert_ne!(info.language, "python", "{name}");
        let fs = det.analyze_file(&info);
        let st = &fs.features.as_ref().unwrap()["structural"];
        for k in [
            "avg_cyclomatic_complexity",
            "complexity_to_docstring_ratio",
            "try_except_ratio",
            "unused_import_ratio",
            "unreachable_code_score",
        ] {
            assert_eq!(
                st[k],
                json!(0.0),
                "{name}: {k} must come from an AST, which non-Python files never get"
            );
        }
    }
}

#[test]
#[ignore = "NOT ported: ASTParserFactory / per-language parser selection (python/auto/tree_sitter backends, monkeypatched tsp.available) does not exist; only the Python parser is built in"]
fn test_backend_selection_factory_semantics() {}

#[test]
fn test_detector_validates_backend() {
    let mut cfg = default_value();
    assert_eq!(cfg["analysis"]["ast_backend"], "auto");
    cfg["analysis"]["ast_backend"] = json!("regex");
    let err = Config::from_value(cfg).expect_err("bad ast_backend must be refused");
    assert!(err.contains("ast_backend"), "{err}");
    assert_eq!(basic_detector().config.ast_backend, "auto");
}

#[test]
fn test_structural_metrics_do_not_mutate_the_ast() {
    let func = |name: &str| FunctionInfo {
        name: name.into(),
        start_line: 1,
        end_line: 2,
        params: 0,
        docstring: None,
        decorators: vec![],
        is_async: false,
        complexity: 2,
        code: format!("def {name}():\n    return 1\n"),
        unreachable: None,
    };
    let ast = FileAst {
        file_path: PathBuf::from("x.py"),
        language: "python".into(),
        functions: vec![func("a")],
        classes: vec![ClassInfo {
            methods: vec![func("m1"), func("m2")],
        }],
        imports: vec![],
    };
    // analyze_file takes `&FileAst`, so the Python bug (functions growing by 2 methods per metric)
    // cannot occur; assert it anyway.
    structural::analyze_file("def a(): pass", Some(&ast));
    let names: Vec<&str> = ast.functions.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(names, ["a"]);
    assert_eq!(ast.all_functions().len(), 3);
}

// ---- tree-sitter -------------------------------------------------------------

#[test]
#[ignore = "NOT ported: TypeScript tree-sitter backend (classes/imports/complexity/unreachable/docstrings) is deliberately not implemented"]
fn test_typescript_fixture() {}

/// Ported half: the regex baseline. Every AST-derived metric is 0 on the regex path.
#[test]
fn test_typescript_metrics_differ_from_regex_baseline_as_documented() {
    let code = std::fs::read_to_string(fix("service.ts")).unwrap();
    let regex = serde_json::to_value(structural::analyze_file(&code, None)).unwrap();
    for k in [
        "avg_cyclomatic_complexity",
        "complexity_to_docstring_ratio",
        "try_except_ratio",
        "unused_import_ratio",
        "unreachable_code_score",
    ] {
        assert_eq!(regex[k], json!(0.0), "{k}");
    }
    // The text-only metrics (identical on both Python paths) are present on the regex path.
    for k in [
        "generic_exception_ratio",
        "print_error_pattern_score",
        "missing_cleanup_score",
    ] {
        assert!(regex[k].as_f64().is_some(), "{k}");
    }
}

#[test]
#[ignore = "NOT ported: tree-side of the TypeScript metric comparison (14/5 avg complexity, try/unused-import/unreachable ratios from the tree-sitter AST)"]
fn test_typescript_tree_sitter_metrics() {}

#[test]
#[ignore = "NOT ported: Go tree-sitter backend is deliberately not implemented"]
fn test_go_fixture() {}

#[test]
#[ignore = "NOT ported: Rust tree-sitter backend is deliberately not implemented"]
fn test_rust_fixture() {}

#[test]
#[ignore = "NOT ported: Python has a single backend in Rust (tree-sitter-python); there is no builtin-ast vs tree-sitter pair to compare"]
fn test_python_tree_sitter_matches_builtin_ast_on_examples() {}

#[test]
#[ignore = "NOT ported: compares ast_backend=python vs auto structural scores on TypeScript; both are the regex path in Rust (backend 'auto' never builds a TS tree)"]
fn test_enhanced_detector_scores_typescript_structurally() {}
