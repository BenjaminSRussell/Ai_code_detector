//! Cross-file duplication (port of `analysis/metrics_duplication.py`).

type Block = (Vec<String>, Vec<(String, usize)>);
use crate::util::{clen, py_strip};
use regex::Regex;
use std::collections::{BTreeSet, HashMap};
use std::sync::LazyLock;

static IMPORT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"^(?:from\s+\S+\s+import\s+.+|import\s+\S+|using\s+\S+|\#include\s*[<"].*[>"])$"#)
        .unwrap()
});
static TRIVIAL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"^(?:else\s*:?|elif\s+.*:|else\s*\{?|try\s*:?|finally\s*:?|pass|return(?:\s+None)?|break|continue|[\{\}\(\)\[\];,]+|\)\s*;?)$",
    )
    .unwrap()
});

#[derive(Debug, Clone)]
pub struct DuplicateBlock {
    pub lines: Vec<String>,
    pub locations: Vec<(String, usize)>,
    pub end_lines: Vec<(String, usize)>,
}

pub struct RepoDuplicationFeatures {
    pub duplication_ratio: f64,
    pub duplicate_blocks: Vec<DuplicateBlock>,
}

fn meaningful(line: &str, min_chars: usize) -> bool {
    let s = py_strip(line);
    clen(s) >= min_chars && !IMPORT_RE.is_match(s) && !TRIVIAL_RE.is_match(s)
}

pub struct RepoDuplicationAnalyzer {
    pub ngram_size: usize,
    pub top_n_blocks: usize,
    pub min_line_chars: usize,
}

impl Default for RepoDuplicationAnalyzer {
    fn default() -> Self {
        Self {
            ngram_size: 5,
            top_n_blocks: 20,
            min_line_chars: 8,
        }
    }
}

impl RepoDuplicationAnalyzer {
    /// `files` in scan order: (relative path, code).
    pub fn analyze_repo(&self, files: &[(String, String)]) -> RepoDuplicationFeatures {
        let n = self.ngram_size;
        let mut order: Vec<Vec<String>> = vec![];
        let mut idx: HashMap<Vec<String>, usize> = HashMap::new();
        let mut locs: Vec<Vec<(String, usize)>> = vec![];
        let mut total = 0usize;
        for (path, code) in files {
            let numbered: Vec<(usize, String)> = code
                .split('\n')
                .enumerate()
                .filter(|(_, l)| meaningful(l, self.min_line_chars))
                .map(|(i, l)| (i + 1, py_strip(l).to_string()))
                .collect();
            if numbered.len() < n {
                continue;
            }
            for i in 0..=numbered.len() - n {
                let key: Vec<String> = numbered[i..i + n].iter().map(|x| x.1.clone()).collect();
                let k = *idx.entry(key.clone()).or_insert_with(|| {
                    order.push(key);
                    locs.push(vec![]);
                    order.len() - 1
                });
                locs[k].push((path.clone(), numbered[i].0));
                total += 1;
            }
        }
        let mut raw = Vec::new();
        let mut cross = 0usize;
        for (k, l) in locs.iter().enumerate() {
            let distinct: BTreeSet<&String> = l.iter().map(|x| &x.0).collect();
            if distinct.len() >= 2 {
                cross += l.len();
                raw.push((order[k].clone(), l.clone()));
            }
        }
        let mut merged = self.merge(raw);
        merged.sort_by(|a, b| {
            let ka = (a.lines.len() * a.locations.len(), a.locations.len());
            let kb = (b.lines.len() * b.locations.len(), b.locations.len());
            kb.cmp(&ka)
        });
        merged.truncate(self.top_n_blocks);
        RepoDuplicationFeatures {
            duplication_ratio: if total > 0 {
                (cross as f64 / total as f64).min(1.0)
            } else {
                0.0
            },
            duplicate_blocks: merged,
        }
    }

    fn merge(&self, blocks: Vec<Block>) -> Vec<DuplicateBlock> {
        let mut keys: Vec<BTreeSet<String>> = vec![];
        let mut groups: Vec<Vec<Block>> = vec![];
        for b in blocks {
            let files: BTreeSet<String> = b.1.iter().map(|l| l.0.clone()).collect();
            match keys.iter().position(|k| *k == files) {
                Some(i) => groups[i].push(b),
                None => {
                    keys.push(files);
                    groups.push(vec![b]);
                }
            }
        }
        let mut out = Vec::new();
        for (files, group) in keys.iter().zip(&groups) {
            let mut starts: HashMap<&str, Vec<usize>> = HashMap::new();
            for (_, l) in group {
                for (p, s) in l {
                    starts.entry(p.as_str()).or_default().push(*s);
                }
            }
            // every n-gram has length `ngram_size`, so `max(..., key=len)` is the first one
            let first_max = &group[0].0;
            let region_len = first_max.len() + group.len().saturating_sub(1);
            let (mut locations, mut end_lines) = (vec![], vec![]);
            for path in files {
                let mut s: Vec<usize> = starts.get(path.as_str()).cloned().unwrap_or_default();
                s.sort();
                s.dedup();
                if s.is_empty() {
                    continue;
                }
                let (mut run_start, mut prev) = (s[0], s[0]);
                for &x in &s[1..] {
                    if x <= prev + self.ngram_size {
                        prev = x;
                    } else {
                        locations.push((path.clone(), run_start));
                        end_lines.push((path.clone(), prev + self.ngram_size - 1));
                        run_start = x;
                        prev = x;
                    }
                }
                locations.push((path.clone(), run_start));
                end_lines.push((path.clone(), prev + self.ngram_size - 1));
            }
            let mut padded = first_max.clone();
            padded.resize(region_len.max(first_max.len()), String::new());
            padded.truncate(region_len);
            let lines = if padded.is_empty() {
                first_max.clone()
            } else {
                padded
            };
            out.push(DuplicateBlock {
                lines,
                locations,
                end_lines,
            });
        }
        out
    }
}
