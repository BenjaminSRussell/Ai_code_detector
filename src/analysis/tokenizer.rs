//! Regex tokenizer (port of `analysis/tokenizer.py`).

use crate::util::py_split_ws;
use regex::Regex;
use std::collections::HashMap;
use std::sync::LazyLock;

pub struct TokenStats {
    pub token_entropy: f64,
    pub identifier_tokens: Vec<String>,
    pub comment_tokens: Vec<String>,
}

fn re(p: &str) -> Regex {
    Regex::new(p).unwrap()
}

static HASH_COMMENT: LazyLock<Regex> = LazyLock::new(|| re(r"(?ms)#.*?$"));
static DQ3: LazyLock<Regex> = LazyLock::new(|| re(r#"(?ms)""".*?""""#));
static SQ3: LazyLock<Regex> = LazyLock::new(|| re(r"(?ms)'''.*?'''"));
static SLASH_LINE: LazyLock<Regex> = LazyLock::new(|| re(r"(?ms)//.*?$"));
static SLASH_BLOCK: LazyLock<Regex> = LazyLock::new(|| re(r"(?ms)/\*.*?\*/"));
static STRINGS: LazyLock<[Regex; 3]> = LazyLock::new(|| {
    [
        re(r#""(?:[^"\\]|\\.)*""#),
        re(r"'(?:[^'\\]|\\.)*'"),
        re(r"`(?:[^`\\]|\\.)*`"),
    ]
});
static IDENT: LazyLock<Regex> = LazyLock::new(|| re(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b"));

const KEYWORDS: &[&str] = &[
    "if", "else", "for", "while", "return", "def", "class", "import", "from", "as", "in", "is",
    "and", "or", "not", "try", "except", "finally", "with", "var", "let", "const", "function",
    "async", "await", "new", "this", "super",
];

pub fn extract_comments(code: &str, language: &str) -> Vec<String> {
    let pats: Vec<&Regex> = match language {
        "python" => vec![&*HASH_COMMENT, &*DQ3, &*SQ3],
        "javascript" | "typescript" | "go" | "rust" | "c" | "cpp" | "java" => {
            vec![&*SLASH_LINE, &*SLASH_BLOCK]
        }
        "ruby" => vec![&*HASH_COMMENT],
        _ => vec![],
    };
    let mut out = Vec::new();
    for p in pats {
        out.extend(p.find_iter(code).map(|m| m.as_str().to_string()));
    }
    out
}

pub fn extract_strings(code: &str) -> Vec<String> {
    let mut out = Vec::new();
    for p in STRINGS.iter() {
        out.extend(p.find_iter(code).map(|m| m.as_str().to_string()));
    }
    out
}

pub fn extract_identifiers(code: &str) -> Vec<String> {
    IDENT
        .find_iter(code)
        .map(|m| m.as_str())
        .filter(|m| !KEYWORDS.contains(m))
        .map(str::to_string)
        .collect()
}

/// Shannon entropy; probabilities are summed in first-seen order like `collections.Counter`.
pub fn entropy<S: AsRef<str>>(tokens: &[S]) -> f64 {
    if tokens.is_empty() {
        return 0.0;
    }
    let mut idx: HashMap<&str, usize> = HashMap::new();
    let mut counts: Vec<usize> = Vec::new();
    for t in tokens {
        let t = t.as_ref();
        match idx.get(t) {
            Some(&i) => counts[i] += 1,
            None => {
                idx.insert(t, counts.len());
                counts.push(1);
            }
        }
    }
    let total = tokens.len() as f64;
    let mut e = 0.0;
    for c in counts {
        let p = c as f64 / total;
        if p > 0.0 {
            e -= p * p.log2();
        }
    }
    e
}

pub fn tokenize(code: &str, language: &str) -> TokenStats {
    let comments = extract_comments(code, language);
    let strings = extract_strings(code);
    let identifiers = extract_identifiers(code);
    let mut clean = code.to_string();
    for c in &comments {
        clean = clean.replace(c.as_str(), " ");
    }
    for s in &strings {
        clean = clean.replace(s.as_str(), " ");
    }
    let tokens = py_split_ws(&clean);
    TokenStats {
        token_entropy: entropy(&tokens),
        identifier_tokens: identifiers,
        comment_tokens: comments,
    }
}
