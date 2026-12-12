//! `aicd` — probabilistic AI-generated-code detector (Rust port of the Python `aicd` CLI).

pub mod agent_scan;
pub mod aggregator;
pub mod analysis;
pub mod cache;
pub mod cli;
pub mod cmds;
pub mod config;
pub mod detector;
pub mod eval;
pub mod explainer;
pub mod filter;
pub mod gate;
pub mod git;
pub mod model;
pub mod profiler;
pub mod report;
pub mod store;
pub mod suppress;
pub mod util;
