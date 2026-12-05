//! Port of tests/test_tree_sitter.py (tree-sitter structural backends, #7).
//!
//! The grammars (Python, JavaScript, TypeScript/TSX, Go, Rust) are compiled in, so the Python tests'
//! `@needs(lang)` skips never apply and `auto` means "builtin parser for Python, tree-sitter for the
//! rest". The Python `ASTParserFactory` maps to `pyast::parse_for_backend(language, backend, ..)`;
//! `monkeypatch(tsp.available -> False)` (grammar missing) has no Rust counterpart.

use aicd::analysis::pyast::{self, ClassInfo, FileAst, FunctionInfo, parse_for_backend};
use aicd::analysis::structural;
use aicd::config::{Config, default_value};
use aicd::detector::{Detector, Options};
use aicd::eval::file_info;
use serde_json::json;
use std::collections::BTreeMap;
use std::path::PathBuf;

fn fix(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/tree_sitter")
        .join(name)
}

fn detector(backend: &str) -> Detector {
    let mut cfg = default_value();
    cfg["analysis"]["ast_backend"] = json!(backend);
    Detector::with_config(
        Config::from_value(cfg).unwrap(),
        &Options {
            use_ml: false,
            use_explanations: false,
            ..Default::default()
        },
    )
    .unwrap()
}

fn parse(name: &str, lang: &str, backend: &str) -> (String, FileAst) {
    let code = std::fs::read_to_string(fix(name)).unwrap();
    let ast = parse_for_backend(lang, backend, fix(name), &code)
        .unwrap()
        .expect("parser available");
    (code, ast)
}

fn by_name(a: &FileAst) -> BTreeMap<&str, &FunctionInfo> {
    a.all_functions()
        .into_iter()
        .map(|f| (f.name.as_str(), f))
        .collect()
}

fn feats(a: Option<&FileAst>, code: &str) -> serde_json::Value {
    serde_json::to_value(structural::analyze_file(code, a)).unwrap()
}

fn approx(got: f64, want: f64) {
    assert!((got - want).abs() < 1e-9, "{got} != {want}");
}

const AST_DERIVED: [&str; 5] = [
    "avg_cyclomatic_complexity",
    "complexity_to_docstring_ratio",
    "try_except_ratio",
    "unused_import_ratio",
    "unreachable_code_score",
];

// ---- always run --------------------------------------------------------------

#[test]
fn test_backend_selection_and_fallbacks() {
    let p = |lang: &str, backend: &str| {
        parse_for_backend(lang, backend, PathBuf::from("x"), "x = 1\n").unwrap()
    };
    // default `python` backend: builtin parser for Python (same AST the old default produced)
    let py = p("python", "python").expect("python parser");
    assert_eq!(py.language, "python");
    assert!(p("typescript", "python").is_none());
    assert!(p("python", "auto").is_some());
    assert!(p("typescript", "auto").is_some());
    assert!(p("go", "tree_sitter").is_some());
    assert!(p("python", "tree_sitter").is_some());
    assert!(p("java", "auto").is_none());
    assert!(p("java", "tree_sitter").is_none());
    // invalid `ast_backend` values are refused where the config is validated
    let mut cfg = default_value();
    cfg["analysis"]["ast_backend"] = json!("clang");
    assert!(Config::from_value(cfg).is_err());
}

#[test]
fn test_backend_selection_factory_semantics() {
    // `auto` keeps the builtin Python parser (a syntax error is reported), `tree_sitter` parses
    // Python with the grammar (an error tree is still a tree) -- as in the original factory.
    let bad = "def f(:\n  pass\n";
    assert!(parse_for_backend("python", "auto", PathBuf::from("x.py"), bad).is_err());
    assert!(parse_for_backend("python", "python", PathBuf::from("x.py"), bad).is_err());
    let ts = parse_for_backend("python", "tree_sitter", PathBuf::from("x.py"), bad).unwrap();
    assert!(ts.is_some());
    // non-Python: `python` -> regex fallback (None), `auto`/`tree_sitter` -> tree-sitter
    for lang in ["javascript", "typescript", "go", "rust"] {
        let f = |b| parse_for_backend(lang, b, PathBuf::from("x"), "").unwrap();
        assert!(f("python").is_none(), "{lang}");
        assert!(f("auto").is_some(), "{lang}");
        assert!(f("tree_sitter").is_some(), "{lang}");
    }
}

#[test]
fn test_detector_validates_backend() {
    let mut cfg = default_value();
    assert_eq!(cfg["analysis"]["ast_backend"], "auto");
    cfg["analysis"]["ast_backend"] = json!("regex");
    let err = Config::from_value(cfg).expect_err("bad ast_backend must be refused");
    assert!(err.contains("ast_backend"), "{err}");
    let det = Detector::new(&Options {
        use_ml: false,
        use_explanations: false,
        ..Default::default()
    })
    .unwrap();
    assert_eq!(det.config.ast_backend, "auto");
}

#[test]
fn test_structural_metrics_do_not_mutate_the_ast() {
    let func = |name: &str| FunctionInfo {
        name: name.into(),
        start_line: 1,
        end_line: 2,
        params: 0,
        param_texts: vec![],
        returns_type: None,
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
            name: "K".into(),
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
fn test_typescript_fixture() {
    let (_, a) = parse("service.ts", "typescript", "auto");
    assert_eq!(a.language, "typescript");
    assert_eq!(
        a.classes
            .iter()
            .map(|c| c.name.as_str())
            .collect::<Vec<_>>(),
        ["UserCache"]
    );
    // local (aliased) names
    assert_eq!(
        a.imports,
        ["readFile", "path", "axios", "httpGet", "unusedThing"]
    );
    let f = by_name(&a);
    let cc: BTreeMap<&str, i64> = f.iter().map(|(k, v)| (*k, v.complexity)).collect();
    assert_eq!(
        cc,
        BTreeMap::from([
            ("loadUser", 2),
            ("pick", 3),
            ("classify", 4),
            ("get", 1),
            ("refresh", 4)
        ])
    );
    assert_eq!(f["pick"].unreachable, Some(true));
    assert!(
        f.iter()
            .all(|(k, v)| *k == "pick" || v.unreachable != Some(true))
    );
    assert!(f["loadUser"].docstring.as_ref().unwrap().starts_with("/**"));
    assert!(f["get"].docstring.as_ref().is_some_and(|d| !d.is_empty()));
    assert!(f["refresh"].docstring.is_none());
    assert!(f["loadUser"].is_async);
    assert_eq!(
        f["loadUser"].returns_type.as_deref(),
        Some("Promise<string>")
    );
    assert_eq!(f["pick"].param_texts, ["xs: number[]"]);
}

#[test]
fn test_typescript_metrics_differ_from_regex_baseline_as_documented() {
    let (code, a) = parse("service.ts", "typescript", "auto");
    let regex = feats(None, &code);
    let tree = feats(Some(&a), &code);
    // The regex path can only see text patterns: every AST-derived metric is 0.
    for k in AST_DERIVED {
        assert_eq!(regex[k], json!(0.0), "{k}");
    }
    approx(
        tree["avg_cyclomatic_complexity"].as_f64().unwrap(),
        14.0 / 5.0,
    ); // 2+3+4+1+4 over 5
    approx(tree["try_except_ratio"].as_f64().unwrap(), 1.0 / 5.0); // loadUser
    approx(tree["unused_import_ratio"].as_f64().unwrap(), 1.0 / 5.0); // unusedThing
    approx(tree["unreachable_code_score"].as_f64().unwrap(), 1.0 / 5.0); // pick
    assert!(tree["complexity_to_docstring_ratio"].as_f64().unwrap() > 0.0);
    // text-only metrics are identical on both paths
    for k in [
        "generic_exception_ratio",
        "print_error_pattern_score",
        "missing_cleanup_score",
    ] {
        assert_eq!(tree[k], regex[k], "{k}");
    }
}

#[test]
fn test_typescript_tree_sitter_metrics() {
    // covered by the test above (tree side) and tests/parity_treesitter.rs (vs the original, 1e-9)
    let (code, a) = parse("service.ts", "typescript", "tree_sitter");
    approx(
        feats(Some(&a), &code)["avg_cyclomatic_complexity"]
            .as_f64()
            .unwrap(),
        14.0 / 5.0,
    );
}

#[test]
fn test_go_fixture() {
    let (code, a) = parse("server.go", "go", "auto");
    assert_eq!(a.imports, ["errors", "fmt", "str", "os"]);
    let f = by_name(&a);
    let cc: BTreeMap<&str, i64> = f.iter().map(|(k, v)| (*k, v.complexity)).collect();
    assert_eq!(
        cc,
        BTreeMap::from([("Greet", 4), ("Stop", 1), ("route", 3)])
    );
    assert_eq!(f["Stop"].unreachable, Some(true));
    assert_ne!(f["Greet"].unreachable, Some(true));
    assert_ne!(f["route"].unreachable, Some(true));
    assert_eq!(
        f["Greet"]
            .docstring
            .as_ref()
            .unwrap()
            .lines()
            .collect::<Vec<_>>(),
        [
            "// Greet returns a greeting.",
            "// It upper-cases the name."
        ]
    );
    assert!(f["Stop"].docstring.is_none());
    assert_eq!(f["Greet"].returns_type.as_deref(), Some("(string, error)"));
    let m = feats(Some(&a), &code);
    approx(m["unused_import_ratio"].as_f64().unwrap(), 1.0 / 4.0); // os
    approx(m["unreachable_code_score"].as_f64().unwrap(), 1.0 / 3.0);
}

#[test]
fn test_rust_fixture() {
    let (code, a) = parse("lib.rs", "rust", "auto");
    assert_eq!(a.imports, ["HashMap", "Set", "io"]);
    assert_eq!(
        a.classes
            .iter()
            .map(|c| c.name.as_str())
            .collect::<Vec<_>>(),
        ["Store"]
    );
    let f = by_name(&a);
    assert_eq!(f["classify"].complexity, 5);
    assert_eq!(
        f["classify"].docstring.as_deref(),
        Some("/// Classify a number.")
    );
    assert_eq!(f["get"].unreachable, Some(true));
    assert_eq!(f["classify"].unreachable, Some(false));
    let m = feats(Some(&a), &code);
    // Set, io (word match: `io` is not in `Option`)
    approx(m["unused_import_ratio"].as_f64().unwrap(), 2.0 / 3.0);
}

#[test]
fn test_python_tree_sitter_matches_builtin_ast_on_examples() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples");
    let mut n = 0;
    for e in std::fs::read_dir(dir).unwrap() {
        let path = e.unwrap().path();
        if path.extension().is_none_or(|x| x != "py") {
            continue;
        }
        n += 1;
        let code = std::fs::read_to_string(&path).unwrap();
        let sig = |a: &FileAst| {
            (
                a.functions
                    .iter()
                    .map(|f| (f.name.clone(), f.complexity, f.docstring.is_some()))
                    .collect::<Vec<_>>(),
                a.classes
                    .iter()
                    .map(|c| {
                        (
                            c.name.clone(),
                            c.methods
                                .iter()
                                .map(|m| (m.name.clone(), m.complexity))
                                .collect::<Vec<_>>(),
                        )
                    })
                    .collect::<Vec<_>>(),
            )
        };
        let builtin = pyast::parse_python(path.clone(), &code).unwrap();
        let tree = parse_for_backend("python", "tree_sitter", path.clone(), &code)
            .unwrap()
            .unwrap();
        assert_eq!(sig(&tree), sig(&builtin), "{}", path.display());
    }
    assert!(n >= 2);
}

#[test]
fn test_enhanced_detector_scores_typescript_structurally() {
    let info = file_info(&fix("service.ts")).unwrap();
    let py = detector("python").analyze_file(&info);
    let auto = detector("auto").analyze_file(&info);
    assert!(py.structural_score < auto.structural_score);
    let f = auto.features.as_ref().unwrap();
    assert!(
        f["structural"]["avg_cyclomatic_complexity"]
            .as_f64()
            .unwrap()
            > 0.0
    );
    // and `python` keeps the regex-only path: every AST-derived metric is 0
    let f = py.features.as_ref().unwrap();
    for k in AST_DERIVED {
        assert_eq!(f["structural"][k], json!(0.0), "{k}");
    }
}
