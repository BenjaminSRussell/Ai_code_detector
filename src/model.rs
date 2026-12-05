//! Phase 2: hash embedder and linear classifier (port of `model/embedder_mlx.py`, `model/classifier.py`).

use crate::util::{clen, json_compact};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::path::Path;

pub const FEATURE_DIM: usize = 23;

/// `SimpleHashEmbedder`.
pub struct HashEmbedder {
    pub dim: usize,
}

impl HashEmbedder {
    pub fn embed(&self, code: &str) -> Vec<f64> {
        let mut e = vec![0.0; self.dim];
        for seed in 0..10 {
            let digest = Sha256::digest(format!("{seed}:{code}").as_bytes());
            // `(int(sha256_hex, 16) >> i) & 0xFF` over the full 256-bit digest
            let bits = |i: usize| -> u32 {
                let (j, s) = (i / 8, i % 8);
                let lo = if j < 32 { digest[31 - j] as u32 } else { 0 };
                let hi = if j + 1 < 32 { digest[30 - j] as u32 } else { 0 };
                ((lo >> s) | (hi << (8 - s))) & 0xFF
            };
            for i in 0..self.dim / 10 {
                let idx = (i * 10 + seed) % self.dim;
                e[idx] = bits(i) as f64 / 255.0;
            }
        }
        let nl = code.matches('\n').count();
        e[0] = clen(code) as f64 / 10000.0;
        e[1] = nl as f64 / 1000.0;
        e[2] = if code.is_empty() {
            0.0
        } else {
            code.matches(' ').count() as f64 / clen(code) as f64
        };
        e[3] = code.matches("def ").count() as f64 / nl.max(1) as f64;
        e
    }
}

/// Either embedder backend (`get_embedder`).
pub enum Embedder {
    Hash(HashEmbedder),
    /// `MLXCodeEmbedder`: in the original the model load/encode paths are commented out, so it ALWAYS
    /// returns its deterministic 768-dim fallback embedding. No MLX runtime is needed to reproduce it.
    Mlx,
}

impl Embedder {
    pub fn dim(&self) -> usize {
        match self {
            Embedder::Hash(h) => h.dim,
            Embedder::Mlx => 768,
        }
    }
    pub fn embed(&self, code: &str) -> Vec<f64> {
        match self {
            Embedder::Hash(h) => h.embed(code),
            Embedder::Mlx => mlx_fallback_embedding(code),
        }
    }
}

/// `MLXCodeEmbedder._fallback_embedding`.
pub fn mlx_fallback_embedding(code: &str) -> Vec<f64> {
    use crate::util::py_split_ws;
    let mut e = vec![0.0f64; 768];
    let n = clen(code);
    let mut counts: std::collections::BTreeMap<char, usize> = Default::default();
    for c in code.chars().take(1000) {
        *counts.entry(c).or_insert(0) += 1;
    }
    for (i, (_, v)) in counts.iter().take(256).enumerate() {
        e[i] = *v as f64 / n as f64;
    }
    let tokens: Vec<&str> = py_split_ws(code).into_iter().take(100).collect();
    let mut buckets = [0usize; 256];
    for tok in &tokens {
        buckets[md5::compute(tok.as_bytes()).0[15] as usize] += 1;
    }
    let tl = tokens.len().max(1) as f64;
    for i in 0..256 {
        e[256 + i] = buckets[i] as f64 / tl;
    }
    let lines = code.split('\n').count();
    let lf = lines.max(1) as f64;
    let cf = n.max(1) as f64;
    e[512] = lines as f64 / 1000.0;
    e[513] = n as f64 / 10000.0;
    e[514] = code.matches("def ").count() as f64 / lf;
    e[515] = code.matches("class ").count() as f64 / lf;
    e[516] = code.matches("import ").count() as f64 / lf;
    e[517] = code.matches('#').count() as f64 / lf;
    e[518] = code.matches('(').count() as f64 / cf;
    e[519] = code.matches('{').count() as f64 / cf;
    for (i, v) in e.iter_mut().enumerate().skip(520) {
        *v = ((i - 520) as f64 / 10000.0).sin();
    }
    let norm = e.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm > 0.0 {
        for v in e.iter_mut() {
            *v /= norm;
        }
    }
    e
}

/// MT19937 + numpy's legacy Gaussian, so `np.random.seed(42); np.random.randn(n)` is reproduced exactly.
pub struct LegacyRng {
    mt: [u32; 624],
    pos: usize,
    gauss: Option<f64>,
}

impl LegacyRng {
    pub fn seed(seed: u32) -> Self {
        let mut mt = [0u32; 624];
        let mut s = seed;
        for (pos, slot) in mt.iter_mut().enumerate() {
            *slot = s;
            s = 1812433253u32
                .wrapping_mul(s ^ (s >> 30))
                .wrapping_add(pos as u32 + 1);
        }
        Self {
            mt,
            pos: 624,
            gauss: None,
        }
    }

    fn next_u32(&mut self) -> u32 {
        if self.pos >= 624 {
            for k in 0..624 {
                let y = (self.mt[k] & 0x8000_0000) | (self.mt[(k + 1) % 624] & 0x7fff_ffff);
                let mut v = self.mt[(k + 397) % 624] ^ (y >> 1);
                if y & 1 != 0 {
                    v ^= 0x9908_b0df;
                }
                self.mt[k] = v;
            }
            self.pos = 0;
        }
        let mut y = self.mt[self.pos];
        self.pos += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    fn double(&mut self) -> f64 {
        let a = (self.next_u32() >> 5) as f64;
        let b = (self.next_u32() >> 6) as f64;
        (a * 67108864.0 + b) / 9007199254740992.0
    }

    pub fn randn(&mut self) -> f64 {
        if let Some(g) = self.gauss.take() {
            return g;
        }
        loop {
            let x1 = 2.0 * self.double() - 1.0;
            let x2 = 2.0 * self.double() - 1.0;
            let r2 = x1 * x1 + x2 * x2;
            if r2 < 1.0 && r2 != 0.0 {
                let f = (-2.0 * r2.ln() / r2).sqrt();
                self.gauss = Some(f * x1);
                return f * x2;
            }
        }
    }
}

pub struct Classifier {
    pub embedding_dim: usize,
    pub feature_dim: usize,
    pub w_emb: Vec<f64>,
    pub w_feat: Vec<f64>,
    pub bias: f64,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl Classifier {
    /// Default (untrained) model: `np.random.seed(42)` then scaled normals.
    pub fn new_default(embedding_dim: usize, feature_dim: usize) -> Self {
        let mut rng = LegacyRng::seed(42);
        let w_emb = (0..embedding_dim).map(|_| rng.randn() * 0.01).collect();
        let w_feat = (0..feature_dim).map(|_| rng.randn() * 0.1).collect();
        Self {
            embedding_dim,
            feature_dim,
            w_emb,
            w_feat,
            bias: 0.0,
        }
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let v: Value =
            serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let arr = |k: &str| -> Result<Vec<f64>, String> {
            v["weights"][k]
                .as_array()
                .ok_or(format!("{}: missing weights.{k}", path.display()))?
                .iter()
                .map(|x| x.as_f64().ok_or("non-numeric weight".to_string()))
                .collect()
        };
        crate::qprintln!("Model loaded from {}", path.display());
        Ok(Self {
            embedding_dim: v["embedding_dim"].as_u64().ok_or("missing embedding_dim")? as usize,
            feature_dim: v["feature_dim"].as_u64().ok_or("missing feature_dim")? as usize,
            w_emb: arr("embedding")?,
            w_feat: arr("features")?,
            bias: v["weights"]["bias"].as_f64().unwrap_or(0.0),
        })
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
        }
        let v = json!({"weights": {"embedding": self.w_emb, "features": self.w_feat, "bias": self.bias},
                       "embedding_dim": self.embedding_dim, "feature_dim": self.feature_dim});
        std::fs::write(path, json_compact(&v)).map_err(|e| e.to_string())?;
        crate::qprintln!("Model saved to {}", path.display());
        Ok(())
    }

    pub fn predict(&self, emb: &[f64], feat: &[f64]) -> f64 {
        let score = dot(emb, &self.w_emb) + dot(feat, &self.w_feat) + self.bias;
        1.0 / (1.0 + (-score).exp())
    }

    /// Full-batch gradient descent, identical to `MLClassifier.train`.
    pub fn train(
        &mut self,
        emb: &[Vec<f64>],
        feat: &[Vec<f64>],
        labels: &[i32],
        epochs: usize,
        lr: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let n = labels.len() as f64;
        let (mut loss_h, mut acc_h) = (vec![], vec![]);
        for epoch in 0..epochs {
            let probs: Vec<f64> = (0..labels.len())
                .map(|i| {
                    let s = (dot(&emb[i], &self.w_emb) + dot(&feat[i], &self.w_feat) + self.bias)
                        .clamp(-10.0, 10.0);
                    1.0 / (1.0 + (-s).exp())
                })
                .collect();
            let loss = -probs
                .iter()
                .zip(labels)
                .map(|(&p, &y)| {
                    let y = y as f64;
                    y * (p + 1e-8).ln() + (1.0 - y) * (1.0 - p + 1e-8).ln()
                })
                .sum::<f64>()
                / n;
            let acc = probs
                .iter()
                .zip(labels)
                .filter(|&(&p, &y)| i32::from(p > 0.5) == y)
                .count() as f64
                / n;
            let grad: Vec<f64> = probs
                .iter()
                .zip(labels)
                .map(|(&p, &y)| p - y as f64)
                .collect();
            let mut g_emb = vec![0.0; self.w_emb.len()];
            let mut g_feat = vec![0.0; self.w_feat.len()];
            for (i, g) in grad.iter().enumerate() {
                for (k, x) in emb[i].iter().enumerate() {
                    g_emb[k] += x * g;
                }
                for (k, x) in feat[i].iter().enumerate() {
                    g_feat[k] += x * g;
                }
            }
            for (w, g) in self.w_emb.iter_mut().zip(&g_emb) {
                *w -= lr * (g / n);
            }
            for (w, g) in self.w_feat.iter_mut().zip(&g_feat) {
                *w -= lr * (g / n);
            }
            self.bias -= lr * (grad.iter().sum::<f64>() / n);
            loss_h.push(loss);
            acc_h.push(acc);
            if epoch % 10 == 0 {
                crate::qprintln!("Epoch {epoch}: loss={loss:.4}, acc={acc:.4}");
            }
        }
        (loss_h, acc_h)
    }
}
