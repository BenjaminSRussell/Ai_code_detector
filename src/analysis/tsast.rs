//! Tree-sitter structure extraction for JS / TS / TSX / Go / Rust (and, for
//! `analysis.ast_backend: tree_sitter`, Python).
//!
//! Port of `analysis/tree_sitter_parser.py` from the Python tool. One language-agnostic walker
//! turns a syntax tree into the same [`FileAst`] the builtin Python parser produces, using a
//! per-language [`Spec`] of node kinds. Quirks of the original (e.g. nested-function skipping by
//! spec kind only, JSDoc/`///`-only doc comments, `switch_case` handling) are kept on purpose.

use super::pyast::{ClassInfo, FileAst, FunctionInfo};
use std::path::{Path, PathBuf};
use tree_sitter::{Language, Node, Parser};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lang {
    Python,
    JavaScript,
    TypeScript,
    Go,
    Rust,
}

impl Lang {
    /// `FileFilter.LANGUAGE_MAP` language name -> grammar (None: no grammar, regex path).
    pub fn from_name(name: &str) -> Option<Lang> {
        Some(match name {
            "python" => Lang::Python,
            "javascript" => Lang::JavaScript,
            "typescript" => Lang::TypeScript,
            "go" => Lang::Go,
            "rust" => Lang::Rust,
            _ => return None,
        })
    }

    fn name(self) -> &'static str {
        match self {
            Lang::Python => "python",
            Lang::JavaScript => "javascript",
            Lang::TypeScript => "typescript",
            Lang::Go => "go",
            Lang::Rust => "rust",
        }
    }

    fn grammar(self, suffix: &str) -> Language {
        match self {
            Lang::Python => tree_sitter_python::LANGUAGE.into(),
            Lang::JavaScript => tree_sitter_javascript::LANGUAGE.into(),
            Lang::TypeScript if suffix == ".tsx" => tree_sitter_typescript::LANGUAGE_TSX.into(),
            Lang::TypeScript => tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into(),
            Lang::Go => tree_sitter_go::LANGUAGE.into(),
            Lang::Rust => tree_sitter_rust::LANGUAGE.into(),
        }
    }

    fn is_js(self) -> bool {
        matches!(self, Lang::JavaScript | Lang::TypeScript)
    }
}

/// Languages the `tree_sitter` backend knows (`tree_sitter_parser.SPECS`), for the cache fingerprint.
pub const SPEC_LANGUAGES: [&str; 5] = ["go", "javascript", "python", "rust", "typescript"];

struct Spec {
    function: &'static [&'static str],
    class: &'static [&'static str],
    decision: &'static [&'static str],
    terminal: &'static [&'static str],
    block: &'static [&'static str],
}

const PY: Spec = Spec {
    function: &["function_definition"],
    class: &["class_definition"],
    decision: &[
        "if_statement",
        "elif_clause",
        "for_statement",
        "while_statement",
        "except_clause",
        "boolean_operator",
    ],
    terminal: &[
        "return_statement",
        "raise_statement",
        "break_statement",
        "continue_statement",
    ],
    block: &["block"],
};
const JS: Spec = Spec {
    function: &[
        "function_declaration",
        "generator_function_declaration",
        "method_definition",
    ],
    class: &["class_declaration", "class"],
    decision: &[
        "if_statement",
        "for_statement",
        "for_in_statement",
        "while_statement",
        "do_statement",
        "catch_clause",
        "ternary_expression",
        "switch_case",
    ],
    terminal: &[
        "return_statement",
        "throw_statement",
        "break_statement",
        "continue_statement",
    ],
    block: &["statement_block", "switch_case"],
};
const TS: Spec = Spec {
    class: &["class_declaration", "class", "abstract_class_declaration"],
    ..JS
};
const GO: Spec = Spec {
    function: &["function_declaration", "method_declaration"],
    class: &[],
    decision: &[
        "if_statement",
        "for_statement",
        "expression_case",
        "type_case",
        "communication_case",
    ],
    terminal: &[
        "return_statement",
        "break_statement",
        "continue_statement",
        "goto_statement",
    ],
    block: &["block", "statement_list"],
};
const RS: Spec = Spec {
    function: &["function_item"],
    class: &["impl_item", "trait_item"],
    decision: &[
        "if_expression",
        "for_expression",
        "while_expression",
        "loop_expression",
        "match_arm",
    ],
    terminal: &[
        "return_expression",
        "break_expression",
        "continue_expression",
    ],
    block: &["block"],
};

fn spec(l: Lang) -> &'static Spec {
    match l {
        Lang::Python => &PY,
        Lang::JavaScript => &JS,
        Lang::TypeScript => &TS,
        Lang::Go => &GO,
        Lang::Rust => &RS,
    }
}

fn is_comment(kind: &str) -> bool {
    matches!(kind, "comment" | "line_comment" | "block_comment")
}

/// `TreeSitterParser.parse_file`. `None` only if the grammar cannot be loaded or parsing is
/// cancelled (never for ordinary syntax errors: like the original, error trees are still used).
pub fn parse_file(lang: Lang, path: &Path, code: &str) -> Option<FileAst> {
    let suffix = path
        .extension()
        .map(|e| format!(".{}", e.to_string_lossy()))
        .unwrap_or_default();
    let mut parser = Parser::new();
    parser.set_language(&lang.grammar(&suffix)).ok()?;
    let tree = parser.parse(code, None)?;
    let cx = Cx {
        lang,
        spec: spec(lang),
        src: code,
    };
    let mut functions = vec![];
    let mut classes = vec![];
    cx.collect(tree.root_node(), &mut functions, &mut classes);
    Some(FileAst {
        file_path: PathBuf::from(path),
        language: lang.name().into(),
        functions,
        classes,
        imports: cx.imports(tree.root_node()),
    })
}

struct Cx<'a> {
    lang: Lang,
    spec: &'static Spec,
    src: &'a str,
}

fn named(n: Node) -> Vec<Node> {
    let mut c = n.walk();
    n.named_children(&mut c).collect()
}

fn field<'t>(n: Node<'t>, f: &str) -> Option<Node<'t>> {
    n.child_by_field_name(f)
}

fn rstrip(s: &str) -> &str {
    s.trim_end_matches(crate::util::is_py_space)
}

impl<'a> Cx<'a> {
    fn text(&self, n: Option<Node>) -> &'a str {
        n.map_or("", |n| &self.src[n.byte_range()])
    }

    fn collect<'t>(
        &self,
        node: Node<'t>,
        functions: &mut Vec<FunctionInfo>,
        classes: &mut Vec<ClassInfo>,
    ) {
        for child in named(node) {
            let t = child.kind();
            if self.spec.class.contains(&t) {
                classes.push(self.class(child));
            } else if self.spec.function.contains(&t) || self.is_named_arrow(child) {
                // nested functions are not top-level (matches PythonASTParser)
                functions.push(self.function(child));
            } else {
                self.collect(child, functions, classes);
            }
        }
    }

    /// `const f = (x) => ...` / `const f = function () {...}`
    fn is_named_arrow(&self, n: Node) -> bool {
        if !self.lang.is_js() || n.kind() != "variable_declarator" {
            return false;
        }
        field(n, "value").is_some_and(|v| {
            matches!(
                v.kind(),
                "arrow_function" | "function_expression" | "function"
            )
        })
    }

    fn class(&self, node: Node) -> ClassInfo {
        let name = field(node, "name").or_else(|| field(node, "type"));
        let mut methods = vec![];
        self.class_walk(node, &mut methods);
        ClassInfo {
            name: self.text(name).to_string(),
            methods,
        }
    }

    fn class_walk(&self, n: Node, methods: &mut Vec<FunctionInfo>) {
        for c in named(n) {
            if self.spec.function.contains(&c.kind()) {
                methods.push(self.function(c));
            } else if !self.spec.class.contains(&c.kind()) {
                self.class_walk(c, methods);
            }
        }
    }

    fn function(&self, node: Node) -> FunctionInfo {
        let fn_node = if node.kind() == "variable_declarator" {
            field(node, "value").unwrap_or(node)
        } else {
            node
        };
        let name = self.text(field(node, "name")).to_string();
        let params_node = field(fn_node, "parameters").or_else(|| field(fn_node, "parameter"));
        let param_texts: Vec<String> = params_node
            .map(named)
            .unwrap_or_default()
            .into_iter()
            .filter(|p| !is_comment(p.kind()))
            .map(|p| self.text(Some(p)).to_string())
            .collect();
        let ret = field(fn_node, "return_type").or_else(|| field(fn_node, "result"));
        let ret_text = crate::util::py_strip(self.text(ret).trim_start_matches(':')).to_string();
        let body = field(fn_node, "body");
        let doc_anchor = if node.kind() == "variable_declarator" {
            node.parent().unwrap_or(node)
        } else {
            node
        };
        FunctionInfo {
            name,
            start_line: node.start_position().row + 1,
            end_line: node.end_position().row + 1,
            params: param_texts.len(),
            param_texts,
            returns_type: (!ret_text.is_empty()).then_some(ret_text),
            docstring: self.doc(doc_anchor, body),
            decorators: vec![],
            is_async: crate::util::py_lstrip(self.text(Some(fn_node))).starts_with("async"),
            complexity: self.complexity(fn_node),
            code: self.text(Some(node)).to_string(),
            unreachable: Some(body.is_some_and(|b| self.unreachable(b))),
        }
    }

    fn complexity(&self, fn_node: Node) -> i64 {
        let mut count = 1;
        let mut stack = named(fn_node);
        while let Some(n) = stack.pop() {
            let t = n.kind();
            if self.spec.decision.contains(&t) {
                count += 1;
            } else if t == "binary_expression" || t == "boolean_operator" {
                let op = field(n, "operator");
                if t == "boolean_operator"
                    || op.is_some_and(|o| matches!(self.text(Some(o)), "&&" | "||" | "??"))
                {
                    count += 1;
                }
            }
            if self.spec.function.contains(&t) {
                continue; // nested functions have their own complexity
            }
            stack.extend(named(n));
        }
        count
    }

    fn unreachable(&self, body: Node) -> bool {
        let mut stack = vec![body];
        while let Some(n) = stack.pop() {
            if self.spec.block.contains(&n.kind()) {
                let stmts: Vec<Node> = named(n)
                    .into_iter()
                    .filter(|c| !is_comment(c.kind()))
                    .collect();
                let is_case = n.kind() == "switch_case";
                if stmts.len() > 1 {
                    for (i, s) in stmts[..stmts.len() - 1].iter().enumerate() {
                        if self.is_terminal(*s) && (!is_case || i > 0) {
                            return true;
                        }
                    }
                }
            }
            stack.extend(
                named(n)
                    .into_iter()
                    .filter(|c| !self.spec.function.contains(&c.kind())),
            );
        }
        false
    }

    fn is_terminal(&self, stmt: Node) -> bool {
        if self.spec.terminal.contains(&stmt.kind()) {
            return true;
        }
        // rust: `return x;` is an expression_statement wrapping return_expression
        stmt.kind() == "expression_statement"
            && named(stmt)
                .first()
                .is_some_and(|c| self.spec.terminal.contains(&c.kind()))
    }

    fn doc(&self, node: Node, body: Option<Node>) -> Option<String> {
        if self.lang == Lang::Python {
            if let Some(body) = body {
                let kids = named(body);
                if let Some(first) = kids.first() {
                    if first.kind() == "expression_statement" {
                        if let Some(s) = named(*first).first().filter(|s| s.kind() == "string") {
                            return Some(
                                self.text(Some(*s))
                                    .trim_matches(['"', '\'', ' ', '\n'])
                                    .to_string(),
                            );
                        }
                    }
                    return None;
                }
            }
        }
        // brace languages: contiguous comments directly above the declaration
        let mut anchor = node;
        if let Some(p) = anchor.parent() {
            if matches!(p.kind(), "export_statement" | "decorated_definition") {
                anchor = p;
            }
        }
        let mut lines: Vec<&str> = vec![];
        let mut prev = anchor.prev_sibling();
        let mut expected_row = anchor.start_position().row as i64;
        while let Some(p) = prev {
            if !(is_comment(p.kind()) && p.end_position().row as i64 >= expected_row - 1) {
                break;
            }
            lines.insert(0, rstrip(self.text(Some(p))));
            expected_row = p.start_position().row as i64;
            prev = p.prev_sibling();
        }
        if lines.is_empty() {
            return None;
        }
        let text = lines.join("\n");
        let lead = crate::util::py_lstrip(&text);
        if self.lang.is_js() && !lead.starts_with("/**") {
            return None; // only JSDoc counts as documentation
        }
        if self.lang == Lang::Rust && !lead.starts_with("///") {
            return None;
        }
        Some(text)
    }

    fn imports(&self, root: Node) -> Vec<String> {
        let mut names: Vec<String> = vec![];
        let mut stack = vec![root];
        while let Some(n) = stack.pop() {
            let t = n.kind();
            if self.lang == Lang::Python
                && matches!(t, "import_statement" | "import_from_statement")
            {
                let module = field(n, "module_name");
                for c in named(n) {
                    if c.kind() == "aliased_import" {
                        names.push(self.text(field(c, "alias")).to_string());
                    } else if c.kind() == "dotted_name" && Some(c) != module {
                        names.push(self.text(Some(c)).to_string());
                    }
                }
                continue;
            }
            if self.lang.is_js() && t == "import_clause" {
                for c in named(n) {
                    match c.kind() {
                        "identifier" => names.push(self.text(Some(c)).to_string()),
                        "namespace_import" => names.extend(
                            named(c)
                                .into_iter()
                                .filter(|x| x.kind() == "identifier")
                                .map(|x| self.text(Some(x)).to_string()),
                        ),
                        "named_imports" => {
                            for sp in named(c) {
                                if sp.kind() == "import_specifier" {
                                    let alias = field(sp, "alias").or_else(|| field(sp, "name"));
                                    names.push(self.text(alias).to_string());
                                }
                            }
                        }
                        _ => {}
                    }
                }
                continue;
            }
            if self.lang == Lang::Go && t == "import_spec" {
                let alias = field(n, "name");
                let path = self
                    .text(field(n, "path"))
                    .trim_matches(['"', '`'])
                    .to_string();
                names.push(match alias {
                    Some(a) => self.text(Some(a)).to_string(),
                    None => path.rsplit('/').next().unwrap_or("").to_string(),
                });
                continue;
            }
            if self.lang == Lang::Rust && t == "use_declaration" {
                names.extend(self.rust_use_names(field(n, "argument")));
                continue;
            }
            let mut kids = named(n);
            kids.reverse();
            stack.extend(kids);
        }
        names.retain(|x| !x.is_empty() && !matches!(x.as_str(), "_" | "." | "*" | "self"));
        names
    }

    fn rust_use_names(&self, n: Option<Node>) -> Vec<String> {
        let Some(n) = n else { return vec![] };
        match n.kind() {
            "use_as_clause" => vec![self.text(field(n, "alias")).to_string()],
            "scoped_identifier" => vec![self.text(field(n, "name")).to_string()],
            "identifier" => vec![self.text(Some(n)).to_string()],
            "use_list" | "scoped_use_list" => {
                let lst = if n.kind() == "scoped_use_list" {
                    field(n, "list")
                } else {
                    Some(n)
                };
                lst.map(named)
                    .unwrap_or_default()
                    .into_iter()
                    .flat_map(|c| self.rust_use_names(Some(c)))
                    .collect()
            }
            _ => vec![],
        }
    }
}

/// `cache.parser_fingerprint`: the configured backend plus which grammars are usable (all of them,
/// they are compiled in) so cached results are invalidated when the backend changes.
pub fn parser_fingerprint(backend: &str) -> serde_json::Value {
    let mut m = serde_json::Map::new();
    m.insert("backend".into(), backend.into());
    if backend != "python" {
        for l in SPEC_LANGUAGES {
            m.insert(l.into(), true.into());
        }
    }
    m.into()
}
