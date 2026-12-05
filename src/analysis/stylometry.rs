//! Stylometric features (port of `analysis/metrics_stylometry.py`).

use super::pyast::{FileAst, FunctionInfo};
use super::tokenizer;
use crate::util::{clen, py_lstrip, py_strip};
use regex::{Regex, RegexBuilder};
use serde::Serialize;
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Serialize, Default)]
pub struct StylometricFeatures {
    pub comment_to_code_ratio: f64,
    pub avg_comment_length: f64,
    pub boilerplate_comment_score: f64,
    pub tutorial_comment_score: f64,
    pub avg_identifier_length: f64,
    pub generic_name_ratio: f64,
    pub identifier_entropy: f64,
    pub indentation_consistency: f64,
    pub avg_line_length: f64,
    pub trailing_whitespace_ratio: f64,
    pub code_duplication_score: f64,
    pub intra_file_similarity: f64,
}

const BOILERPLATE: &[&str] = &[
    "This function",
    "This method",
    "This class",
    "In this function",
    "Returns:",
    "Args:",
    "Parameters:",
    "Example:",
    "Note:",
];
const TUTORIAL: &[&str] = &[
    "First,? we",
    "Then,? we",
    "Next,? we",
    "Finally,? we",
    "Let's",
    "Now we",
    "Here we",
];
const GENERIC: &[&str] = &[
    "result",
    "data",
    "temp",
    "tmp",
    "value",
    "values",
    "item",
    "items",
    "obj",
    "object",
    "element",
    "elements",
    "helper",
    "utils",
    "util",
    "process",
    "handle",
    "handler",
    "manager",
    "service",
    "controller",
    "model",
    "view",
    "foo",
    "bar",
    "baz",
    "test",
    "example",
];

fn ci(p: &str) -> Result<Regex, String> {
    RegexBuilder::new(p)
        .case_insensitive(true)
        .build()
        .map_err(|e| format!("invalid pattern {p:?}: {e}"))
}

pub struct StylometryAnalyzer {
    boilerplate: Vec<Regex>,
    tutorial: Vec<Regex>,
    generic: HashSet<String>,
}

impl StylometryAnalyzer {
    pub fn new(custom_boilerplate: &[String], custom_generic: &[String]) -> Result<Self, String> {
        let mut bp = Vec::new();
        for p in BOILERPLATE
            .iter()
            .map(|s| s.to_string())
            .chain(custom_boilerplate.iter().cloned())
        {
            bp.push(ci(&p)?);
        }
        let tut = TUTORIAL.iter().map(|p| ci(p)).collect::<Result<_, _>>()?;
        let generic = GENERIC
            .iter()
            .map(|s| s.to_string())
            .chain(custom_generic.iter().cloned())
            .collect();
        Ok(Self {
            boilerplate: bp,
            tutorial: tut,
            generic,
        })
    }

    pub fn analyze_file(
        &self,
        code: &str,
        language: &str,
        ast: Option<&FileAst>,
    ) -> StylometricFeatures {
        let lines: Vec<&str> = code.split('\n').collect();
        let ts = tokenizer::tokenize(code, language);
        let comments = &ts.comment_tokens;
        let ids = &ts.identifier_tokens;

        let code_lines = lines.iter().filter(|l| !py_strip(l).is_empty()).count();
        let comment_ratio = if code_lines == 0 {
            0.0
        } else {
            let n: usize = comments.iter().map(|c| c.matches('\n').count() + 1).sum();
            n as f64 / code_lines as f64
        };
        let avg_comment_len = if comments.is_empty() {
            0.0
        } else {
            comments.iter().map(|c| clen(c)).sum::<usize>() as f64 / comments.len() as f64
        };
        let (boiler, tutor) = if comments.is_empty() {
            (0.0, 0.0)
        } else {
            let combined = comments.join(" ");
            let count = |res: &[Regex]| -> f64 {
                let m: usize = res.iter().map(|r| r.find_iter(&combined).count()).sum();
                (m as f64 / comments.len() as f64).min(1.0)
            };
            (count(&self.boilerplate), count(&self.tutorial))
        };
        let avg_id_len = if ids.is_empty() {
            0.0
        } else {
            ids.iter().map(|i| clen(i)).sum::<usize>() as f64 / ids.len() as f64
        };
        let generic_ratio = if ids.is_empty() {
            0.0
        } else {
            ids.iter()
                .filter(|i| self.generic.contains(&i.to_lowercase()))
                .count() as f64
                / ids.len() as f64
        };
        StylometricFeatures {
            comment_to_code_ratio: comment_ratio,
            avg_comment_length: avg_comment_len,
            boilerplate_comment_score: boiler,
            tutorial_comment_score: tutor,
            avg_identifier_length: avg_id_len,
            generic_name_ratio: generic_ratio,
            identifier_entropy: ts.token_entropy,
            indentation_consistency: indentation_consistency(&lines),
            avg_line_length: if lines.is_empty() {
                0.0
            } else {
                lines.iter().map(|l| clen(l)).sum::<usize>() as f64 / lines.len() as f64
            },
            trailing_whitespace_ratio: if lines.is_empty() {
                0.0
            } else {
                lines.iter().filter(|l| l.ends_with([' ', '\t'])).count() as f64
                    / lines.len() as f64
            },
            code_duplication_score: duplication_score(code),
            intra_file_similarity: ast.map(intra_file_similarity).unwrap_or(0.0),
        }
    }
}

fn indentation_consistency(lines: &[&str]) -> f64 {
    let (mut tab, mut space) = (0usize, 0usize);
    for line in lines {
        if py_strip(line).is_empty() {
            continue;
        }
        let leading = clen(line) - clen(py_lstrip(line));
        if leading > 0 {
            match line.chars().next() {
                Some('\t') => tab += 1,
                Some(' ') => space += 1,
                _ => {}
            }
        }
    }
    let total = tab + space;
    if total == 0 {
        return 1.0;
    }
    tab.max(space) as f64 / total as f64
}

fn duplication_score(code: &str) -> f64 {
    let lines: Vec<&str> = code
        .split('\n')
        .map(py_strip)
        .filter(|l| !l.is_empty())
        .collect();
    if lines.len() < 4 {
        return 0.0;
    }
    let n = 3;
    let total = lines.len() - n + 1;
    let mut counts: HashMap<&[&str], usize> = HashMap::new();
    for w in lines.windows(n) {
        *counts.entry(w).or_default() += 1;
    }
    let dups: usize = counts.values().filter(|&&c| c > 1).map(|c| c - 1).sum();
    (dups as f64 / total as f64).min(1.0)
}

fn intra_file_similarity(ast: &FileAst) -> f64 {
    let f = &ast.functions;
    if f.len() < 2 {
        return 0.0;
    }
    let mut sims = Vec::new();
    for i in 0..f.len() {
        for j in i + 1..f.len() {
            sims.push(compare(&f[i], &f[j]));
        }
    }
    sims.iter().sum::<f64>() / sims.len() as f64
}

fn compare(a: &FunctionInfo, b: &FunctionInfo) -> f64 {
    let mut score = 0.0;
    if (a.params as i64 - b.params as i64).abs() <= 1 {
        score += 0.3;
    }
    if (a.complexity - b.complexity).abs() <= 2 {
        score += 0.3;
    }
    let l1 = a.code.split('\n').count() as f64;
    let l2 = b.code.split('\n').count() as f64;
    if (l1 - l2).abs() / l1.max(l2).max(1.0) < 0.3 {
        score += 0.4;
    }
    score / 3.0
}
