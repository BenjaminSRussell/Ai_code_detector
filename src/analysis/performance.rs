//! Static performance-hotspot heuristics (port of `analysis/metrics_performance.py`).
//! The opt-in dynamic profiler lives in `crate::profiler`; it fills `measured_time_seconds`.

use super::pyast::{self, FileAst, FunctionInfo, dedent};
use tree_sitter::Node;

#[derive(Debug, Clone)]
pub struct HotspotFunction {
    pub file_path: String,
    pub function_name: String,
    pub start_line: usize,
    pub risk_score: f64,
    pub reasons: Vec<String>,
    pub measured_time_seconds: Option<f64>,
}

const NESTED_LOOP_THRESHOLD: usize = 2;
const LOOP_CALL_THRESHOLD: usize = 5;
const MEMO: &[&str] = &["lru_cache", "cache", "cached_property"];

pub fn analyze_file(ast: &FileAst, top_n: usize) -> Vec<HotspotFunction> {
    let all: Vec<&FunctionInfo> = ast.all_functions();
    let keep: Vec<&FunctionInfo> = all
        .iter()
        .copied()
        .filter(|f| {
            !all.iter().any(|o| {
                !std::ptr::eq(*o, *f) && o.start_line <= f.start_line && f.end_line <= o.end_line
            })
        })
        .collect();
    let path = ast.file_path.display().to_string();
    let mut hs: Vec<HotspotFunction> = keep
        .iter()
        .filter_map(|f| analyze_function(f, &path))
        .collect();
    hs.sort_by(|a, b| {
        b.risk_score
            .partial_cmp(&a.risk_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    hs.truncate(top_n);
    hs
}

fn is_loop(n: Node) -> bool {
    match n.kind() {
        "while_statement" => true,
        "for_statement" => !n.child(0).is_some_and(|c| c.kind() == "async"),
        _ => false,
    }
}

fn find_function(n: Node) -> Option<Node> {
    if n.kind() == "function_definition" {
        return Some(n);
    }
    let mut cur = n.walk();
    for c in n.children(&mut cur) {
        if let Some(f) = find_function(c) {
            return Some(f);
        }
    }
    None
}

fn max_depth(n: Node, depth: usize, max: &mut usize) {
    let mut cur = n.walk();
    for c in n.children(&mut cur) {
        if is_loop(c) {
            *max = (*max).max(depth + 1);
            max_depth(c, depth + 1, max);
        } else {
            max_depth(c, depth, max);
        }
    }
}

fn recursive(n: Node, name: &str, src: &str) -> bool {
    if n.kind() == "call" {
        if let Some(f) = n.child_by_field_name("function") {
            match f.kind() {
                "identifier" if &src[f.byte_range()] == name => return true,
                "attribute" => {
                    let attr = f
                        .child_by_field_name("attribute")
                        .map(|a| &src[a.byte_range()]);
                    let obj = f
                        .child_by_field_name("object")
                        .filter(|o| o.kind() == "identifier")
                        .map(|o| &src[o.byte_range()]);
                    if attr == Some(name) && obj == Some("self") {
                        return true;
                    }
                }
                _ => {}
            }
        }
    }
    let mut cur = n.walk();
    n.children(&mut cur).any(|c| recursive(c, name, src))
}

fn calls_in_loops(n: Node, inside: bool, count: &mut usize) {
    let mut cur = n.walk();
    for c in n.children(&mut cur) {
        if c.kind() == "call" && inside {
            *count += 1;
        }
        calls_in_loops(c, inside || is_loop(c), count);
    }
}

fn analyze_function(f: &FunctionInfo, file_path: &str) -> Option<HotspotFunction> {
    let src = dedent(&f.code);
    let tree = pyast::parse_tree(&src)?;
    let node = find_function(tree.root_node())?;
    let mut nesting = 0;
    max_depth(node, 0, &mut nesting);
    let memoized = f.decorators.iter().any(|d| {
        let name = d
            .split('(')
            .next()
            .unwrap_or("")
            .rsplit('.')
            .next()
            .unwrap_or("");
        MEMO.contains(&name)
    });
    let is_rec = recursive(node, &f.name, &src) && !memoized;
    let mut loop_calls = 0;
    calls_in_loops(node, false, &mut loop_calls);
    let mut risk: f64 = 0.0;
    let mut reasons = vec![];
    if nesting >= NESTED_LOOP_THRESHOLD {
        risk += 0.5;
        reasons.push(format!(
            "nested loops {nesting} levels deep (possible O(n^{nesting}) behavior)"
        ));
    }
    if is_rec {
        risk += 0.3;
        reasons.push("self-recursive without caching/memoization".to_string());
    }
    if loop_calls > LOOP_CALL_THRESHOLD {
        risk += 0.2;
        reasons.push(format!("{loop_calls} function calls inside loop bodies"));
    }
    if risk == 0.0 {
        return None;
    }
    Some(HotspotFunction {
        file_path: file_path.to_string(),
        function_name: f.name.clone(),
        start_line: f.start_line,
        risk_score: risk.min(1.0),
        reasons,
        measured_time_seconds: None,
    })
}
