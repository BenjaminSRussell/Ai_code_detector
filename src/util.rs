//! Small helpers that reproduce Python semantics the original tool relied on.

use serde_json::Value;
use std::path::Path;

/// Python's `str.isspace` set (differs from `char::is_whitespace` on U+001C..U+001F).
pub fn is_py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

pub fn py_strip(s: &str) -> &str {
    s.trim_matches(is_py_space)
}

pub fn py_lstrip(s: &str) -> &str {
    s.trim_start_matches(is_py_space)
}

/// `str.split()` with no argument.
pub fn py_split_ws(s: &str) -> Vec<&str> {
    s.split(is_py_space).filter(|t| !t.is_empty()).collect()
}

pub fn clen(s: &str) -> usize {
    s.chars().count()
}

/// Python `round(x, nd)` (correctly rounded decimal, ties-to-even on the exact binary value).
pub fn py_round(x: f64, nd: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{x:.nd$}").parse().unwrap_or(x)
}

/// Decode like Python `open(..., encoding="utf-8", errors="ignore")` in text mode:
/// invalid bytes are dropped and newlines are normalised (`\r\n`, `\r` -> `\n`).
pub fn decode_text(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len());
    for chunk in bytes.utf8_chunks() {
        out.push_str(chunk.valid());
    }
    if out.contains('\r') {
        out = out.replace("\r\n", "\n").replace('\r', "\n");
    }
    out
}

pub fn read_text(path: &Path) -> std::io::Result<String> {
    Ok(decode_text(&std::fs::read(path)?))
}

/// `json.dumps(value, indent=2)` (ensure_ascii=True, insertion-ordered keys).
pub fn json_pretty(v: &Value) -> String {
    ascii_escape(&serde_json::to_string_pretty(v).expect("json"))
}

/// `json.dumps(value)` default separators (`", "` and `": "`), ensure_ascii=True.
pub fn json_compact(v: &Value) -> String {
    ascii_escape(&json_compact_raw(v))
}

/// Same with `ensure_ascii=False`.
pub fn json_compact_raw(v: &Value) -> String {
    fn go(v: &Value, out: &mut String) {
        match v {
            Value::Array(a) => {
                out.push('[');
                for (i, x) in a.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    go(x, out);
                }
                out.push(']');
            }
            Value::Object(m) => {
                out.push('{');
                for (i, (k, x)) in m.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(&serde_json::to_string(k).unwrap());
                    out.push_str(": ");
                    go(x, out);
                }
                out.push('}');
            }
            other => out.push_str(&serde_json::to_string(other).unwrap()),
        }
    }
    let mut s = String::new();
    go(v, &mut s);
    s
}

fn ascii_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if c.is_ascii() {
            out.push(c);
        } else {
            let mut buf = [0u16; 2];
            for u in c.encode_utf16(&mut buf) {
                out.push_str(&format!("\\u{:04x}", u));
            }
        }
    }
    out
}

/// Python `str.title()` for the snake_case feature names we format.
pub fn title_case(s: &str) -> String {
    let mut out = String::new();
    let mut prev_alpha = false;
    for c in s.chars() {
        if c.is_alphabetic() {
            if prev_alpha {
                out.extend(c.to_lowercase());
            } else {
                out.extend(c.to_uppercase());
            }
            prev_alpha = true;
        } else {
            out.push(c);
            prev_alpha = false;
        }
    }
    out
}

pub fn verdict5(p: f64) -> &'static str {
    if p >= 0.8 {
        "Very likely AI-generated"
    } else if p >= 0.6 {
        "Likely AI-generated"
    } else if p >= 0.4 {
        "Possibly AI-assisted"
    } else if p >= 0.2 {
        "Possibly human-written"
    } else {
        "Likely human-written"
    }
}

/// Four-level verdict used by the store, HTML viewer and CLI summary.
pub fn verdict4(p: f64) -> &'static str {
    if p >= 0.8 {
        "Very likely AI-generated"
    } else if p >= 0.6 {
        "Likely AI-generated"
    } else if p >= 0.4 {
        "Possibly AI-assisted"
    } else {
        "Likely human-written"
    }
}

/// Python `f"{n:,}"`.
pub fn thousands(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

pub fn sha256_hex(data: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(data);
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

static QUIET: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Mirrors `contextlib.redirect_stdout` in the evaluation harness.
pub fn set_quiet(q: bool) {
    QUIET.store(q, std::sync::atomic::Ordering::Relaxed);
}

pub fn is_quiet() -> bool {
    QUIET.load(std::sync::atomic::Ordering::Relaxed)
}

#[macro_export]
macro_rules! qprintln {
    ($($arg:tt)*) => { if !$crate::util::is_quiet() { println!($($arg)*); } };
}
