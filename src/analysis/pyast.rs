//! Python structure extraction (port of `analysis/ast_parser.py`).
//!
//! CPython's `ast` module is replaced by a tree-sitter syntax tree; the walk below
//! reproduces the original `ast.walk`-based semantics (see `parity/` for the evidence).

use std::path::PathBuf;
use tree_sitter::{Node, Parser, Tree};

#[derive(Debug, Clone)]
pub struct FunctionInfo {
    pub name: String,
    pub start_line: usize,
    pub end_line: usize,
    /// `len(node.args.args)`: positional-or-keyword parameters only.
    pub params: usize,
    /// Parameter source texts (tree-sitter backends only; empty for the builtin Python parser).
    pub param_texts: Vec<String>,
    /// Return type text (tree-sitter backends only).
    pub returns_type: Option<String>,
    pub docstring: Option<String>,
    pub decorators: Vec<String>,
    pub is_async: bool,
    pub complexity: i64,
    pub code: String,
    pub unreachable: Option<bool>,
}

#[derive(Debug, Clone)]
pub struct ClassInfo {
    pub name: String,
    pub methods: Vec<FunctionInfo>,
}

#[derive(Debug, Clone)]
pub struct FileAst {
    pub file_path: PathBuf,
    pub language: String,
    pub functions: Vec<FunctionInfo>,
    pub classes: Vec<ClassInfo>,
    pub imports: Vec<String>,
}

impl FileAst {
    /// Top-level functions plus every class's methods (`StructuralAnalyzer._all_functions`).
    pub fn all_functions(&self) -> Vec<&FunctionInfo> {
        self.functions
            .iter()
            .chain(self.classes.iter().flat_map(|c| c.methods.iter()))
            .collect()
    }
}

/// `ASTParserFactory.get_parser(language, backend).parse_file(..)`.
///
/// `Ok(None)` = no parser for this language/backend (regex-only features); `Err(())` = the builtin
/// Python parser hit a `SyntaxError`. Grammars are compiled in, so `auto` is "builtin `ast` for
/// Python, tree-sitter for JS/TS/Go/Rust" (the original's behaviour when the grammars are installed);
/// `python` never builds a tree for non-Python; `tree_sitter` also parses Python with tree-sitter.
#[allow(clippy::result_unit_err)]
pub fn parse_for_backend(
    language: &str,
    backend: &str,
    path: PathBuf,
    code: &str,
) -> Result<Option<FileAst>, ()> {
    use super::tsast::{self, Lang};
    let Some(lang) = Lang::from_name(language) else {
        return Ok(None);
    };
    match (lang, backend) {
        (Lang::Python, "python" | "auto") => parse_python(path, code).map(Some),
        (_, "python") => Ok(None),
        _ => Ok(tsast::parse_file(lang, &path, code)),
    }
}

pub fn parse_tree(code: &str) -> Option<Tree> {
    let mut p = Parser::new();
    p.set_language(&tree_sitter_python::LANGUAGE.into()).ok()?;
    let t = p.parse(code, None)?;
    if t.root_node().has_error() {
        None
    } else {
        Some(t)
    }
}

/// `Err(())` mirrors a `SyntaxError` from `ast.parse`.
#[allow(clippy::result_unit_err)]
pub fn parse_python(path: PathBuf, code: &str) -> Result<FileAst, ()> {
    let tree = parse_tree(code).ok_or(())?;
    let lines: Vec<&str> = code.split('\n').collect();
    let mut cx = Cx {
        code,
        lines: &lines,
        functions: vec![],
        classes: vec![],
        imports: vec![],
    };
    cx.walk(tree.root_node(), false);
    Ok(FileAst {
        file_path: path,
        language: "python".into(),
        functions: cx.functions,
        classes: cx.classes,
        imports: cx.imports,
    })
}

struct Cx<'a> {
    code: &'a str,
    lines: &'a [&'a str],
    functions: Vec<FunctionInfo>,
    classes: Vec<ClassInfo>,
    imports: Vec<String>,
}

fn text<'a>(n: Node, code: &'a str) -> &'a str {
    &code[n.byte_range()]
}

impl<'a> Cx<'a> {
    fn walk(&mut self, node: Node, in_class: bool) {
        let mut in_class = in_class;
        match node.kind() {
            "function_definition" => {
                let is_async = node.child(0).is_some_and(|c| c.kind() == "async");
                if !is_async && !in_class {
                    let f = self.function(node);
                    self.functions.push(f);
                }
            }
            "class_definition" => {
                let c = self.class(node);
                self.classes.push(c);
                in_class = true;
            }
            "import_statement" => self.import(node, None),
            "import_from_statement" => {
                let m = node
                    .child_by_field_name("module_name")
                    .map(|m| text(m, self.code).trim_start_matches('.').to_string());
                self.import(node, Some(m.unwrap_or_default()))
            }
            "future_import_statement" => self.import(node, Some("__future__".into())),
            _ => {}
        }
        let mut cur = node.walk();
        for ch in node.children(&mut cur) {
            self.walk(ch, in_class);
        }
    }

    fn import(&mut self, node: Node, module: Option<String>) {
        let mut cur = node.walk();
        let mut names = Vec::new();
        for n in node.children_by_field_name("name", &mut cur) {
            let target = if n.kind() == "aliased_import" {
                n.child_by_field_name("name").unwrap_or(n)
            } else {
                n
            };
            names.push(text(target, self.code).to_string());
        }
        let mut c2 = node.walk();
        if node
            .children(&mut c2)
            .any(|c| c.kind() == "wildcard_import")
        {
            names.push("*".into());
        }
        for n in names {
            match &module {
                Some(m) if !m.is_empty() => self.imports.push(format!("{m}.{n}")),
                _ => self.imports.push(n),
            }
        }
    }

    fn class(&mut self, node: Node) -> ClassInfo {
        let mut methods = Vec::new();
        if let Some(body) = node.child_by_field_name("body") {
            let mut cur = body.walk();
            for item in body.named_children(&mut cur) {
                let def = match item.kind() {
                    "function_definition" => Some(item),
                    "decorated_definition" => item
                        .child_by_field_name("definition")
                        .filter(|d| d.kind() == "function_definition"),
                    _ => None,
                };
                if let Some(d) = def {
                    methods.push(self.function(d));
                }
            }
        }
        let name = node
            .child_by_field_name("name")
            .map(|n| text(n, self.code))
            .unwrap_or("")
            .to_string();
        ClassInfo { name, methods }
    }

    fn function(&self, node: Node) -> FunctionInfo {
        let name = node
            .child_by_field_name("name")
            .map(|n| text(n, self.code))
            .unwrap_or("")
            .to_string();
        let is_async = node.child(0).is_some_and(|c| c.kind() == "async");
        let start_line = node.start_position().row + 1;
        let end_line = node.end_position().row + 1;
        let (wrapper, decorators) = match node.parent() {
            Some(p) if p.kind() == "decorated_definition" => {
                let mut cur = p.walk();
                let decs = p
                    .children(&mut cur)
                    .filter(|c| c.kind() == "decorator")
                    .map(|d| {
                        let t = text(d, self.code).trim_start_matches('@');
                        crate::util::py_strip(t).to_string()
                    })
                    .collect();
                (p, decs)
            }
            _ => (node, vec![]),
        };
        let hi = end_line.min(self.lines.len());
        let code = self.lines[start_line - 1..hi].join("\n");
        FunctionInfo {
            name,
            start_line,
            end_line,
            params: count_params(node, self.code),
            param_texts: vec![],
            returns_type: None,
            docstring: docstring(node, self.code),
            decorators: decorators
                .iter()
                .map(|d: &String| decorator_name(d))
                .collect(),
            is_async,
            complexity: complexity(wrapper),
            code,
            unreachable: None,
        }
    }
}

/// `_get_decorator_name`: bare names and `name(...)` calls reduce to the name, anything
/// else keeps its source text (the original used `ast.unparse`; only the final dotted
/// segment before `(` is ever inspected).
fn decorator_name(src: &str) -> String {
    let is_ident = |s: &str| !s.is_empty() && s.chars().all(|c| c.is_alphanumeric() || c == '_');
    if is_ident(src) {
        return src.to_string();
    }
    if let Some(i) = src.find('(') {
        if is_ident(src[..i].trim()) && src.ends_with(')') {
            return src[..i].trim().to_string();
        }
    }
    src.to_string()
}

fn count_params(func: Node, _code: &str) -> usize {
    let Some(params) = func.child_by_field_name("parameters") else {
        return 0;
    };
    let mut n = 0;
    let mut cur = params.walk();
    let kids: Vec<Node> = params.named_children(&mut cur).collect();
    // everything before `/` is positional-only and not in `args.args`
    let start = kids
        .iter()
        .position(|k| k.kind() == "positional_separator")
        .map_or(0, |i| i + 1);
    for k in &kids[start..] {
        match k.kind() {
            "identifier" | "default_parameter" | "typed_default_parameter" => n += 1,
            "typed_parameter" => {
                // `*args: T` / `**kw: T` are typed_parameters wrapping a splat pattern
                let mut c = k.walk();
                let splat = k
                    .named_children(&mut c)
                    .any(|x| matches!(x.kind(), "list_splat_pattern" | "dictionary_splat_pattern"));
                if splat {
                    break;
                }
                n += 1;
            }
            "list_splat_pattern" | "keyword_separator" | "dictionary_splat_pattern" => break,
            _ => {}
        }
    }
    n
}

/// Cyclomatic complexity exactly as `PythonASTParser._calculate_complexity`.
fn complexity(node: Node) -> i64 {
    let mut total = 1;
    let mut stack = vec![node];
    while let Some(n) = stack.pop() {
        match n.kind() {
            "if_statement"
            | "elif_clause"
            | "while_statement"
            | "except_clause"
            | "except_group_clause" => total += 1,
            "for_statement" => {
                if !n.child(0).is_some_and(|c| c.kind() == "async") {
                    total += 1
                }
            }
            "boolean_operator" => total += 1,
            _ => {}
        }
        let mut cur = n.walk();
        stack.extend(n.children(&mut cur));
    }
    total
}

fn docstring(func: Node, code: &str) -> Option<String> {
    let body = func.child_by_field_name("body")?;
    let mut cur = body.walk();
    let first = body
        .named_children(&mut cur)
        .find(|c| c.kind() != "comment")?;
    if first.kind() != "expression_statement" {
        return None;
    }
    let mut c2 = first.walk();
    let lit = first.named_children(&mut c2).next()?;
    let raw = match lit.kind() {
        "string" => literal(text(lit, code))?,
        "concatenated_string" => {
            let mut c3 = lit.walk();
            let mut s = String::new();
            for part in lit.named_children(&mut c3) {
                if part.kind() != "string" {
                    return None;
                }
                s.push_str(&literal(text(part, code))?);
            }
            s
        }
        _ => return None,
    };
    Some(cleandoc(&raw))
}

/// Evaluate a plain (non-f, non-bytes) string literal.
fn literal(src: &str) -> Option<String> {
    let q = src.find(['"', '\''])?;
    let prefix = src[..q].to_ascii_lowercase();
    if prefix.contains('f') || prefix.contains('b') {
        return None;
    }
    let rest = &src[q..];
    let ch = &rest[..1];
    let triple = rest.starts_with(&ch.repeat(3)) && rest.len() >= 6;
    let n = if triple { 3 } else { 1 };
    let body = &rest[n..rest.len().saturating_sub(n)];
    if prefix.contains('r') {
        return Some(body.to_string());
    }
    let cs: Vec<char> = body.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < cs.len() {
        let c = cs[i];
        if c != '\\' || i + 1 >= cs.len() {
            out.push(c);
            i += 1;
            continue;
        }
        let e = cs[i + 1];
        i += 2;
        match e {
            '\n' => {}
            '\\' | '\'' | '"' => out.push(e),
            'a' => out.push('\x07'),
            'b' => out.push('\x08'),
            'f' => out.push('\x0c'),
            'n' => out.push('\n'),
            'r' => out.push('\r'),
            't' => out.push('\t'),
            'v' => out.push('\x0b'),
            '0'..='7' => {
                let mut v = e.to_digit(8).unwrap();
                let mut k = 0;
                while k < 2 && i < cs.len() && cs[i].is_digit(8) {
                    v = v * 8 + cs[i].to_digit(8).unwrap();
                    i += 1;
                    k += 1;
                }
                out.push(char::from_u32(v).unwrap_or('?'));
            }
            'x' | 'u' | 'U' => {
                let w = match e {
                    'x' => 2,
                    'u' => 4,
                    _ => 8,
                };
                let hex: String = cs[i..(i + w).min(cs.len())].iter().collect();
                match (hex.len() == w)
                    .then(|| u32::from_str_radix(&hex, 16).ok())
                    .flatten()
                {
                    Some(v) => {
                        out.push(char::from_u32(v).unwrap_or('\u{fffd}'));
                        i += w;
                    }
                    None => {
                        out.push('\\');
                        out.push(e);
                    }
                }
            }
            'N' if i < cs.len() && cs[i] == '{' => {
                if let Some(j) = cs[i..].iter().position(|&c| c == '}') {
                    out.push('?');
                    i += j + 1;
                } else {
                    out.push_str("\\N");
                }
            }
            other => {
                out.push('\\');
                out.push(other);
            }
        }
    }
    Some(out)
}

pub fn expandtabs(s: &str) -> String {
    let mut out = String::new();
    let mut col = 0;
    for c in s.chars() {
        match c {
            '\t' => {
                let n = 8 - col % 8;
                out.extend(std::iter::repeat_n(' ', n));
                col += n;
            }
            '\n' | '\r' => {
                out.push(c);
                col = 0;
            }
            _ => {
                out.push(c);
                col += 1;
            }
        }
    }
    out
}

/// `inspect.cleandoc`.
pub fn cleandoc(doc: &str) -> String {
    use crate::util::{clen, py_lstrip};
    let expanded = expandtabs(doc);
    let mut lines: Vec<String> = expanded.split('\n').map(str::to_string).collect();
    let mut margin = usize::MAX;
    for l in &lines[1..] {
        let content = clen(py_lstrip(l));
        if content > 0 {
            margin = margin.min(clen(l) - content);
        }
    }
    lines[0] = py_lstrip(&lines[0]).to_string();
    if margin < usize::MAX {
        for l in lines.iter_mut().skip(1) {
            *l = l.chars().skip(margin).collect();
        }
    }
    while lines.last().is_some_and(|l| l.is_empty()) {
        lines.pop();
    }
    while lines.first().is_some_and(|l| l.is_empty()) {
        lines.remove(0);
    }
    lines.join("\n")
}

/// `textwrap.dedent`.
pub fn dedent(s: &str) -> String {
    let lines: Vec<&str> = s.split('\n').collect();
    let mut margin: Option<String> = None;
    for l in &lines {
        let t = l.trim_start_matches([' ', '\t']);
        if t.is_empty() {
            continue;
        }
        let ind = &l[..l.len() - t.len()];
        margin = Some(match margin {
            None => ind.to_string(),
            Some(m) => ind
                .chars()
                .zip(m.chars())
                .take_while(|(a, b)| a == b)
                .map(|(a, _)| a)
                .collect(),
        });
    }
    let m = margin.unwrap_or_default();
    lines
        .iter()
        .map(|l| {
            if l.trim_matches([' ', '\t']).is_empty() {
                ""
            } else {
                &l[m.len()..]
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}
