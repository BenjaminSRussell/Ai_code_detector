//! `.aicdignore` suppressions (port of `ingest/suppressions.py`).

use regex::Regex;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;

pub const DEFAULT_FILENAME: &str = ".aicdignore";
const MAX_LISTED_PATHS: usize = 200;

fn glob_to_regex(glob: &str) -> Result<Regex, String> {
    let cs: Vec<char> = glob.chars().collect();
    let starts = |i: usize, p: &str| cs[i..].iter().collect::<String>().starts_with(p);
    let mut out = String::new();
    let (mut i, n) = (0, cs.len());
    while i < n {
        let c = cs[i];
        if starts(i, "**/") {
            out.push_str("(?:.*/)?");
            i += 3;
        } else if starts(i, "/**") && i + 3 == n {
            out.push_str("/.*");
            i += 3;
        } else if starts(i, "**") {
            out.push_str(".*");
            i += 2;
        } else if c == '*' {
            out.push_str("[^/]*");
            i += 1;
        } else if c == '?' {
            out.push_str("[^/]");
            i += 1;
        } else if c == '[' {
            match cs[i + 1..].iter().position(|&x| x == ']') {
                None => {
                    out.push_str(&regex::escape("["));
                    i += 1;
                }
                Some(off) => {
                    let j = i + 1 + off;
                    let mut body: String = cs[i + 1..j].iter().collect();
                    if let Some(rest) = body.strip_prefix('!') {
                        body = format!("^{rest}");
                    }
                    out.push('[');
                    out.push_str(&body.replace('\\', "\\\\"));
                    out.push(']');
                    i = j + 1;
                }
            }
        } else {
            out.push_str(&regex::escape(&c.to_string()));
            i += 1;
        }
    }
    Regex::new(&format!(r"\A(?:{out})\z"))
        .map_err(|e| format!("bad suppression pattern {glob:?}: {e}"))
}

#[derive(Debug, Clone)]
pub struct SuppressionRule {
    pub pattern: String,
    pub rationale: String,
    pub negate: bool,
    pub line: usize,
    regex: Regex,
    anchored: bool,
    dir_only: bool,
}

impl SuppressionRule {
    pub fn new(pattern: &str, rationale: &str, negate: bool, line: usize) -> Result<Self, String> {
        let dir_only = pattern.ends_with('/');
        let body = pattern.trim_end_matches('/');
        let anchored = body.contains('/');
        let body = body.trim_start_matches('/');
        Ok(Self {
            pattern: pattern.to_string(),
            rationale: rationale.to_string(),
            negate,
            line,
            regex: glob_to_regex(body)?,
            anchored,
            dir_only,
        })
    }

    pub fn matches(&self, rel: &str) -> bool {
        let parts: Vec<&str> = rel
            .split('/')
            .filter(|p| !p.is_empty() && *p != ".")
            .collect();
        (1..=parts.len()).any(|k| {
            let is_dir = k < parts.len();
            if self.dir_only && !is_dir {
                return false;
            }
            let cand = if self.anchored {
                parts[..k].join("/")
            } else {
                parts[k - 1].to_string()
            };
            self.regex.is_match(&cand)
        })
    }
}

pub fn parse_rules(text: &str) -> Result<Vec<SuppressionRule>, String> {
    let split = Regex::new(r"\s+#\s?").unwrap();
    let mut rules = Vec::new();
    for (idx, raw) in text.lines().enumerate() {
        let mut line = crate::util::py_strip(raw).to_string();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut rationale = String::new();
        if let Some(m) = split.find(&line) {
            rationale = crate::util::py_strip(&line[m.end()..]).to_string();
            line = crate::util::py_strip(&line[..m.start()]).to_string();
        }
        let negate = line.starts_with('!');
        if negate {
            line = crate::util::py_strip(&line[1..]).to_string();
        }
        if let Some(rest) = line.strip_prefix('\\') {
            line = rest.to_string();
        }
        if line.is_empty() {
            continue;
        }
        rules.push(SuppressionRule::new(&line, &rationale, negate, idx + 1)?);
    }
    Ok(rules)
}

#[derive(Debug, Clone, Default)]
pub struct Suppressions {
    pub rules: Vec<SuppressionRule>,
    pub source: Option<String>,
}

impl Suppressions {
    pub fn load(root: &Path, explicit: Option<&Path>) -> Result<Self, String> {
        let path = match explicit {
            Some(p) => {
                if !p.is_file() {
                    return Err(format!("suppressions file not found: {}", p.display()));
                }
                p.to_path_buf()
            }
            None => {
                let p = root.join(DEFAULT_FILENAME);
                if !p.is_file() {
                    return Ok(Self::default());
                }
                p
            }
        };
        let text = crate::util::read_text(&path).map_err(|e| e.to_string())?;
        Ok(Self {
            rules: parse_rules(&text)?,
            source: Some(path.display().to_string()),
        })
    }

    /// The rule that suppresses `rel` (last matching rule wins; negations re-include).
    pub fn match_path(&self, rel: &str) -> Option<&SuppressionRule> {
        let mut hit = None;
        for r in &self.rules {
            if r.matches(rel) {
                hit = if r.negate { None } else { Some(r) };
            }
        }
        hit
    }
}

#[derive(Debug, Clone, Default)]
pub struct SuppressionSummary {
    pub source: Option<String>,
    pub paths: BTreeMap<String, String>,
    pub rules: Vec<SuppressionRule>,
}

impl SuppressionSummary {
    pub fn record(&mut self, rel: &str, rule: &SuppressionRule) {
        self.paths.insert(rel.to_string(), rule.pattern.clone());
    }

    pub fn count(&self) -> usize {
        self.paths.len()
    }

    pub fn to_value(&self) -> Value {
        let mut per_rule: BTreeMap<&str, usize> = BTreeMap::new();
        for p in self.paths.values() {
            *per_rule.entry(p.as_str()).or_default() += 1;
        }
        let listed: Vec<&String> = self.paths.keys().collect();
        json!({
            "count": self.count(),
            "source": self.source,
            "rules": self.rules.iter().filter(|r| !r.negate).map(|r| json!({
                "pattern": r.pattern, "rationale": r.rationale,
                "count": per_rule.get(r.pattern.as_str()).copied().unwrap_or(0)})).collect::<Vec<_>>(),
            "paths": listed.iter().take(MAX_LISTED_PATHS).collect::<Vec<_>>(),
            "paths_truncated": listed.len() > MAX_LISTED_PATHS,
        })
    }
}
