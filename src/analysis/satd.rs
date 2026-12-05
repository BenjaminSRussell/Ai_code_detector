//! Self-admitted technical debt markers (port of `analysis/metrics_satd.py`).

use crate::util::py_strip;
use regex::{Regex, RegexBuilder};
use std::sync::LazyLock;

static MARKER: LazyLock<Regex> = LazyLock::new(|| {
    RegexBuilder::new(r"\b(TODO|FIXME|HACK|XXX)\b")
        .case_insensitive(true)
        .build()
        .unwrap()
});

#[derive(Debug, Clone)]
pub struct SatdMarker {
    pub file_path: String,
    pub line: usize,
    pub marker: String,
    pub text: String,
}

pub struct SatdFeatures {
    pub markers: Vec<SatdMarker>,
    pub density: f64,
}

pub fn analyze_file(code: &str, file_path: &str) -> SatdFeatures {
    let lines: Vec<&str> = code.split('\n').collect();
    let mut markers = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        for m in MARKER.captures_iter(line) {
            markers.push(SatdMarker {
                file_path: file_path.to_string(),
                line: i + 1,
                marker: m[1].to_uppercase(),
                text: py_strip(line).chars().take(200).collect(),
            });
        }
    }
    let non_empty = lines.iter().filter(|l| !py_strip(l).is_empty()).count();
    let density = if non_empty > 0 {
        markers.len() as f64 / non_empty as f64 * 100.0
    } else {
        0.0
    };
    SatdFeatures { markers, density }
}
