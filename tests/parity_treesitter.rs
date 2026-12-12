//! Parity of the tree-sitter backends against the ORIGINAL Python implementation run WITH the optional
//! grammars installed (`parity/dump_python_ts.py` -> `parity/golden_ts.json`, see parity/README.md).
//!
//! For every file and every `analysis.ast_backend` (python | auto | tree_sitter): the structural/stylometry
//! features and scores (basic mode) and a summary of the parsed AST (functions, classes, imports,
//! complexity, unreachable flag, doc comments) must agree at 1e-9.

use aicd::analysis::pyast::{FileAst, FunctionInfo, parse_for_backend};
use aicd::config::{Config, default_value};
use aicd::detector::{Detector, Options};
use aicd::eval::file_info;
use serde_json::{Value, json};
use std::path::PathBuf;

const TOL: f64 = 1e-9;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= TOL * (1.0 + b.abs())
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

fn cmp_fn(tag: &str, f: &FunctionInfo, w: &Value, builtin: bool, errs: &mut Vec<String>) {
    let mut chk = |what: &str, ok: bool, got: String, want: &Value| {
        if !ok {
            errs.push(format!("{tag}.{what}: rust {got} != python {want}"));
        }
    };
    chk(
        "name",
        w["name"] == json!(f.name),
        f.name.clone(),
        &w["name"],
    );
    chk(
        "start",
        w["start"] == json!(f.start_line),
        f.start_line.to_string(),
        &w["start"],
    );
    chk(
        "end",
        w["end"] == json!(f.end_line),
        f.end_line.to_string(),
        &w["end"],
    );
    chk(
        "params.len",
        w["params"].as_array().unwrap().len() == f.params,
        f.params.to_string(),
        &w["params"],
    );
    chk(
        "complexity",
        w["complexity"] == json!(f.complexity),
        f.complexity.to_string(),
        &w["complexity"],
    );
    if builtin {
        // builtin `ast.get_docstring` is cleandoc'd; Rust has no param/return text for it
        chk(
            "docstring",
            w["docstring"] == json!(f.docstring),
            format!("{:?}", f.docstring),
            &w["docstring"],
        );
        return;
    }
    let want_params: Vec<&str> = w["params"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p.as_str().unwrap())
        .collect();
    chk(
        "params",
        want_params == f.param_texts,
        format!("{:?}", f.param_texts),
        &w["params"],
    );
    chk(
        "returns_type",
        w["returns_type"] == json!(f.returns_type),
        format!("{:?}", f.returns_type),
        &w["returns_type"],
    );
    chk(
        "docstring",
        w["docstring"] == json!(f.docstring),
        format!("{:?}", f.docstring),
        &w["docstring"],
    );
    chk(
        "is_async",
        w["is_async"] == json!(f.is_async),
        f.is_async.to_string(),
        &w["is_async"],
    );
    chk(
        "unreachable",
        w["unreachable"] == json!(f.unreachable),
        format!("{:?}", f.unreachable),
        &w["unreachable"],
    );
}

fn cmp_ast(tag: &str, got: &Result<Option<FileAst>, ()>, rec: &Value, errs: &mut Vec<String>) {
    let want = &rec["ast"];
    match (got, want.is_null(), rec["ast_error"].is_string()) {
        (Err(()), true, true) => return,
        (Ok(None), true, false) => return,
        (Ok(Some(_)), false, false) => {}
        (g, ..) => {
            errs.push(format!(
                "{tag}: ast presence rust {:?} != python {} / {}",
                g.as_ref().map(|o| o.is_some()),
                want.is_null(),
                rec["ast_error"]
            ));
            return;
        }
    }
    let a = got.as_ref().unwrap().as_ref().unwrap();
    let builtin = a.language == "python" && !tag.ends_with("[tree_sitter]");
    if want["language"] != json!(a.language) {
        errs.push(format!(
            "{tag}: language {} != {}",
            a.language, want["language"]
        ));
    }
    if want["imports"] != json!(a.imports) {
        errs.push(format!(
            "{tag}: imports rust {:?} != python {}",
            a.imports, want["imports"]
        ));
    }
    let wf = want["functions"].as_array().unwrap();
    if wf.len() != a.functions.len() {
        errs.push(format!(
            "{tag}: {} functions != python {}",
            a.functions.len(),
            wf.len()
        ));
    } else {
        for (f, w) in a.functions.iter().zip(wf) {
            cmp_fn(&format!("{tag} fn {}", f.name), f, w, builtin, errs);
        }
    }
    let wc = want["classes"].as_array().unwrap();
    if wc.len() != a.classes.len() {
        errs.push(format!(
            "{tag}: {} classes != python {}",
            a.classes.len(),
            wc.len()
        ));
        return;
    }
    for (c, w) in a.classes.iter().zip(wc) {
        if w["name"] != json!(c.name) {
            errs.push(format!("{tag}: class {} != {}", c.name, w["name"]));
        }
        let wm = w["methods"].as_array().unwrap();
        if wm.len() != c.methods.len() {
            errs.push(format!("{tag}: class {} methods differ", c.name));
            continue;
        }
        for (m, w) in c.methods.iter().zip(wm) {
            cmp_fn(
                &format!("{tag} {}::{}", c.name, m.name),
                m,
                w,
                builtin,
                errs,
            );
        }
    }
}

#[test]
fn treesitter_backends_match_python() {
    let golden: Value = serde_json::from_str(
        &std::fs::read_to_string(root().join("parity/golden_ts.json")).unwrap(),
    )
    .unwrap();
    let golden = golden.as_object().unwrap();
    assert!(golden.len() >= 20, "golden file looks truncated");
    let mut errs = vec![];
    for backend in ["python", "auto", "tree_sitter"] {
        let det = detector(backend);
        for (rel, rec) in golden {
            let path = root().join(rel);
            let info = file_info(&path).unwrap();
            let rec = &rec[backend];
            let tag = format!("{rel} [{backend}]");
            let code = aicd::util::read_text(&path).unwrap();
            let ast = parse_for_backend(&info.language, backend, path.clone(), &code);
            cmp_ast(&tag, &ast, rec, &mut errs);
            let s = det.analyze_file(&info);
            for (name, got) in [
                ("ai_probability", s.ai_probability),
                ("stylometry_score", s.stylometry_score),
                ("structural_score", s.structural_score),
            ] {
                if !close(got, rec[name].as_f64().unwrap()) {
                    errs.push(format!("{tag} {name}: rust {got} != python {}", rec[name]));
                }
            }
            let feats = s.features.as_ref().unwrap();
            for group in ["stylometry", "structural"] {
                for (k, wv) in rec["features"][group].as_object().unwrap() {
                    let g = feats[group][k].as_f64().unwrap();
                    if !close(g, wv.as_f64().unwrap()) {
                        errs.push(format!(
                            "{tag} features.{group}.{k}: rust {g} != python {wv}"
                        ));
                    }
                }
            }
        }
    }
    assert!(
        errs.is_empty(),
        "{} mismatches vs Python:\n{}",
        errs.len(),
        errs.iter().take(80).cloned().collect::<Vec<_>>().join("\n")
    );
}
