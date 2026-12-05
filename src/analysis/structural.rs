//! Structural features (port of `analysis/metrics_structural.py`).

use super::pyast::FileAst;
use crate::util::{clen, py_strip};
use regex::{Regex, RegexBuilder};
use serde::Serialize;
use std::sync::LazyLock;

#[derive(Debug, Clone, Serialize, Default)]
pub struct StructuralFeatures {
    pub avg_cyclomatic_complexity: f64,
    pub complexity_to_docstring_ratio: f64,
    pub over_explained_simple_functions: f64,
    pub generic_exception_ratio: f64,
    pub print_error_pattern_score: f64,
    pub try_except_ratio: f64,
    pub unused_function_ratio: f64,
    pub unused_import_ratio: f64,
    pub unreachable_code_score: f64,
    pub rare_api_combination_score: f64,
    pub missing_cleanup_score: f64,
}

fn re(p: &str) -> Regex {
    Regex::new(p).unwrap()
}
fn rei(p: &str) -> Regex {
    RegexBuilder::new(p).case_insensitive(true).build().unwrap()
}

static EXCEPT_WORD: LazyLock<Regex> = LazyLock::new(|| re(r"\bexcept\b"));
static GENERIC_EXC: LazyLock<[Regex; 3]> = LazyLock::new(|| {
    [
        re(r"except\s+Exception"),
        re(r"except\s*:"),
        re(r"except\s+\w+\s+as\s+e\s*:"),
    ]
});
static PRINT_ERR: LazyLock<[Regex; 4]> = LazyLock::new(|| {
    [
        rei(r#"print\s*\(\s*f?["'].*error.*["']"#),
        rei(r#"print\s*\(\s*f?["'].*Error.*["']"#),
        rei(r"print\s*\(\s*.*\{e\}"),
        rei(r"console\.log\s*\(\s*.*error"),
    ]
});
static TRY_WORD: LazyLock<Regex> = LazyLock::new(|| re(r"\btry\b"));
static CLEANUP: LazyLock<Vec<(Regex, &'static [&'static str])>> = LazyLock::new(|| {
    vec![
        (re(r"\bopen\b\s*\("), &["close", "with"][..]),
        (re(r"\bconnect\b\s*\("), &["disconnect", "close"][..]),
        (re(r"\block\b\s*\("), &["unlock", "release"][..]),
        (re(r"\ballocate\b\s*\("), &["free", "deallocate"][..]),
    ]
});

pub fn analyze_file(code: &str, ast: Option<&FileAst>) -> StructuralFeatures {
    let generic_exc = generic_exception_ratio(code);
    let print_err = print_error_score(code);
    let cleanup = cleanup_score(code);
    let Some(ast) = ast else {
        return StructuralFeatures {
            generic_exception_ratio: generic_exc,
            print_error_pattern_score: print_err,
            missing_cleanup_score: cleanup,
            ..Default::default()
        };
    };
    let funcs = ast.all_functions();
    let n = funcs.len() as f64;
    let avg_cc = if funcs.is_empty() {
        0.0
    } else {
        funcs.iter().map(|f| f.complexity).sum::<i64>() as f64 / n
    };
    let ratios: Vec<f64> = funcs
        .iter()
        .filter_map(|f| {
            let l = f.docstring.as_ref().map_or(0, |d| clen(d));
            (l > 0).then(|| l as f64 / f.complexity.max(1) as f64)
        })
        .collect();
    let cd_ratio = if ratios.is_empty() {
        0.0
    } else {
        ratios.iter().sum::<f64>() / ratios.len() as f64
    };
    let over = if funcs.is_empty() {
        0.0
    } else {
        funcs
            .iter()
            .filter(|f| f.complexity <= 3 && f.docstring.as_ref().map_or(0, |d| clen(d)) > 200)
            .count() as f64
            / n
    };
    let try_ratio = if funcs.is_empty() {
        0.0
    } else {
        funcs.iter().filter(|f| TRY_WORD.is_match(&f.code)).count() as f64 / n
    };
    let unreachable = if funcs.is_empty() {
        0.0
    } else {
        funcs
            .iter()
            .filter(|f| match f.unreachable {
                Some(u) => u,
                None => text_unreachable(&f.code),
            })
            .count() as f64
            / n
    };
    StructuralFeatures {
        avg_cyclomatic_complexity: avg_cc,
        complexity_to_docstring_ratio: cd_ratio,
        over_explained_simple_functions: over,
        generic_exception_ratio: generic_exc,
        print_error_pattern_score: print_err,
        try_except_ratio: try_ratio,
        unused_function_ratio: unused_function_ratio(ast),
        unused_import_ratio: unused_import_ratio(code, ast),
        unreachable_code_score: unreachable,
        rare_api_combination_score: 0.0,
        missing_cleanup_score: cleanup,
    }
}

fn text_unreachable(code: &str) -> bool {
    let lines: Vec<&str> = code.split('\n').collect();
    for (i, line) in lines.iter().enumerate() {
        if py_strip(line).starts_with("return ") && i < lines.len() - 1 {
            let after = lines[i + 1..].iter().any(|l| {
                let s = py_strip(l);
                !s.is_empty() && !s.starts_with('#')
            });
            if after {
                return true;
            }
        }
    }
    false
}

fn generic_exception_ratio(code: &str) -> f64 {
    let all = EXCEPT_WORD.find_iter(code).count();
    if all == 0 {
        return 0.0;
    }
    let g: usize = GENERIC_EXC.iter().map(|r| r.find_iter(code).count()).sum();
    (g as f64 / all as f64).min(1.0)
}

fn print_error_score(code: &str) -> f64 {
    let m: usize = PRINT_ERR.iter().map(|r| r.find_iter(code).count()).sum();
    let lines = code.matches('\n').count() + 1;
    ((m * 100) as f64 / lines.max(1) as f64).min(1.0)
}

fn unused_function_ratio(ast: &FileAst) -> f64 {
    let f = &ast.functions;
    if f.is_empty() {
        return 0.0;
    }
    let all = f
        .iter()
        .map(|x| x.code.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    let unused = f
        .iter()
        .filter(|x| all.matches(x.name.as_str()).count() <= 2)
        .count();
    unused as f64 / f.len() as f64
}

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_' || c == '$'
}

/// `len(re.findall(rf'(?<![\w$]){re.escape(name)}(?![\w$])', code))`.
fn count_whole_word(code: &str, name: &str) -> usize {
    let mut count = 0;
    let mut pos = 0;
    while let Some(i) = code[pos..].find(name) {
        let s = pos + i;
        let e = s + name.len();
        let before_ok = !code[..s].chars().next_back().is_some_and(is_word);
        let after_ok = !code[e..].chars().next().is_some_and(is_word);
        if before_ok && after_ok {
            count += 1;
            pos = e;
        } else {
            pos = s + code[s..].chars().next().map_or(1, char::len_utf8);
        }
    }
    count
}

fn unused_import_ratio(code: &str, ast: &FileAst) -> f64 {
    if ast.imports.is_empty() {
        return 0.0;
    }
    let unused = ast
        .imports
        .iter()
        .filter(|imp| count_whole_word(code, imp.rsplit('.').next().unwrap_or("")) <= 1)
        .count();
    unused as f64 / ast.imports.len() as f64
}

fn cleanup_score(code: &str) -> f64 {
    let (mut missing, mut total) = (0usize, 0usize);
    for (re, cleanups) in CLEANUP.iter() {
        let n = re.find_iter(code).count();
        total += n;
        if n > 0 && !cleanups.iter().any(|c| code.contains(c)) {
            missing += n;
        }
    }
    if total == 0 {
        0.0
    } else {
        (missing as f64 / total as f64).min(1.0)
    }
}
