//! Incremental scan cache (port of `cache.py`).

use crate::aggregator::FileScore;
use crate::store::ScanStore;
use crate::util::{json_compact, sha256_hex};
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub struct FileCache {
    pub store: ScanStore,
    pub key: String,
    pub force_full: bool,
    pub recomputed: Vec<String>,
    pub cached: usize,
}

impl FileCache {
    pub fn new(store: ScanStore, key: String, force_full: bool) -> Self {
        Self {
            store,
            key,
            force_full,
            recomputed: vec![],
            cached: 0,
        }
    }

    pub fn get(&mut self, sha: &str) -> Option<Value> {
        if self.force_full {
            None
        } else {
            self.store.cache_get(sha, &self.key)
        }
    }

    pub fn put(&mut self, sha: &str, fs: &FileScore) {
        self.store.cache_put(sha, &self.key, &score_to_value(fs));
    }

    pub fn stats(&self) -> Value {
        json!({"enabled": true, "force_full": self.force_full, "analysis_key": self.key,
               "recomputed": self.recomputed.len(), "cached": self.cached,
               "recomputed_paths": self.recomputed.iter().take(200).collect::<Vec<_>>()})
    }
}

pub struct KeyParts<'a> {
    pub detector_version: &'a str,
    pub config_fingerprint: &'a str,
    pub use_ml: bool,
    pub use_explanations: bool,
    pub embedder: &'a str,
    pub explainer: &'a str,
    pub feature_dim: usize,
    pub parsers: Value,
}

pub fn analysis_key(p: &KeyParts) -> String {
    let mut m: BTreeMap<&str, Value> = BTreeMap::new();
    m.insert("detector_version", json!(p.detector_version));
    m.insert("config", json!(p.config_fingerprint));
    m.insert("use_ml", json!(p.use_ml));
    m.insert("use_explanations", json!(p.use_explanations));
    m.insert(
        "embedder",
        if p.use_ml {
            json!(p.embedder)
        } else {
            Value::Null
        },
    );
    m.insert(
        "explainer",
        if p.use_explanations {
            json!(p.explainer)
        } else {
            Value::Null
        },
    );
    m.insert("model", Value::Null);
    m.insert("feature_dim", json!(p.feature_dim));
    m.insert("parsers", p.parsers.clone());
    let v = serde_json::to_value(&m).unwrap();
    sha256_hex(json_compact(&v).as_bytes())[..24].to_string()
}

fn pairs(o: &[(String, f64)]) -> Value {
    Value::Object(o.iter().map(|(k, v)| (k.clone(), json!(v))).collect())
}

fn unpairs(v: &Value) -> Vec<(String, f64)> {
    v.as_object()
        .map(|m| {
            m.iter()
                .filter_map(|(k, v)| v.as_f64().map(|f| (k.clone(), f)))
                .collect()
        })
        .unwrap_or_default()
}

pub fn score_to_value(fs: &FileScore) -> Value {
    json!({
        "ai_probability": fs.ai_probability, "stylometry_score": fs.stylometry_score,
        "structural_score": fs.structural_score, "feature_explanations": pairs(&fs.feature_explanations),
        "suspicious_snippets": [], "parse_failed": fs.parse_failed,
        "feature_contributions": pairs(&fs.feature_contributions), "explanation": fs.explanation,
        "language": fs.language, "features": fs.features, "ml_used": fs.ml_used,
    })
}

pub fn score_from_value(d: &Value, path: &str, sha: &str) -> FileScore {
    FileScore {
        file_path: path.to_string(),
        ai_probability: d["ai_probability"].as_f64().unwrap_or(0.0),
        stylometry_score: d["stylometry_score"].as_f64().unwrap_or(0.0),
        structural_score: d["structural_score"].as_f64().unwrap_or(0.0),
        feature_explanations: unpairs(&d["feature_explanations"]),
        parse_failed: d["parse_failed"].as_bool().unwrap_or(false),
        error: None,
        feature_contributions: unpairs(&d["feature_contributions"]),
        explanation: d["explanation"].as_str().map(str::to_string),
        language: d["language"].as_str().map(str::to_string),
        content_sha256: Some(sha.to_string()),
        features: d.get("features").filter(|f| !f.is_null()).cloned(),
        ml_used: d["ml_used"].as_bool().unwrap_or(false),
    }
}
