# Rust migration plan

## Current stack

The project is a Python 3 package (`src/ai_code_detector`, about 7.9k lines in `src/`, about 12k Python lines including tests and fixtures) that ships a console script, `aicd`.

- CLI: `click`, with `aicd scan`, `aicd agent-scan`, `aicd explain`, `aicd train`.
- Git access: `GitPython` and `pygit2`.
- Parsing: builtin `ast` for Python, optional `tree-sitter` grammars for JS, TS, Go and Rust, with a regex fallback.
- Analysis: stylometry, structural and history metrics, duplication, SATD, attribution and performance profiling.
- Scoring: `model/aggregator.py` (heuristic weights), `model/classifier.py` (Phase 2 learned classifier on `numpy`, `scipy`, `scikit-learn`, `pandas`), `model/embedder_mlx.py` (MLX embeddings).
- Explanations: `model/explainer.py` (Qwen via `mlx-lm`, with template fallback).
- Reports: `jinja2`, `markdown`, JSON, SARIF, HTML.
- Integration: a GitHub Action (`action.yml`), a pre-commit hook, and CI workflows under `.github/`.

## What converts to Rust, and why

Rust fits the pure, CPU-bound, data-shaped parts well: the feature-to-score arithmetic, the per-file and per-repo aggregation, and eventually the token and metric loops that run over every line of every file.

Phase 1 (this branch) ports `model/aggregator.py` to the `rust/` crate, `ai_code_detector_core`. It covers:

- the per-feature stylometry and structural terms, each capped at 1.0;
- the file-level blend with renormalised weights;
- the git-history score;
- the repository blend (0.6 * mean + 0.4 * max, mixed with history);
- the confidence measure (1 minus the population standard deviation of file scores);
- parse-failure exclusion and the top-10 suspicious files.

The Rust scoring matches the Python arithmetic on the same inputs. The unit tests mirror `tests/test_aggregator_weights.py` and add coverage for each term, the caps, and the edge cases.

## What stays in Python for now, and why

- The Python feature extractors and the `tree-sitter` bindings. They depend on the Python `ast` module and the Python grammars, and they are not yet exposed to Rust.
- Git-history extraction through `GitPython` and `pygit2`. Porting needs a Rust git library such as `gix`, plus parity tests on real repositories.
- The MLX embedder and the Qwen explainer. MLX is Python-only in this project, so these stay until there is a Rust-side inference path.
- The scikit-learn classifier and the `scipy` and `pandas` code. Rust has no drop-in equivalent for these.
- The `click` CLI and the `jinja2` HTML reports. These are I/O-bound and cheap, so porting them gains little right now.
- The GitHub Action and the pre-commit hook. They call the CLI, so they keep working unchanged.

## Crate choices

- `serde` (with `derive`) for the config and typed structures. The config mirrors `configs/default.yaml`, and missing keys fall back to the Python defaults.
- `serde_json` as a dev-dependency, to test config deserialisation.
- No other runtime dependencies. The math uses the standard library.

Later phases are likely to add `clap` for a Rust CLI, `gix` for git history, `tree-sitter` (Rust bindings) for parsing, `rayon` for parallel file scoring, and `serde_json` or `sarif` output for reports.

## Phased plan

- **Phase 1 (this branch):** the `ai_code_detector_core` crate, which ports `model/aggregator.py` and its tests. The Python package is unchanged.
- **Phase 2:** port the stylometry and structural feature extractors, using `tree-sitter` in Rust. Check parity against `datasets/expected_scores.json` and the regression fixture.
- **Phase 3:** port the git-history analyser to `gix`, and then the `aicd` CLI to `clap`, so the Rust build can run end to end.
- **Phase 4:** decide on the classifier and embedder. Either keep them in Python behind a subprocess boundary, or export the trained weights and run inference in Rust.

## How to build and test

```bash
cd rust
cargo build
cargo test
cargo fmt --check
cargo clippy --all-targets
```

The Python test suite is unchanged. Run it with `pytest` from the repo root, as before.

## Risks

- **Numerical parity.** Python uses `numpy` for the mean, max and standard deviation. The Rust code uses plain `f64` arithmetic. Results should agree to about 1e-9, but this is not yet checked against Python output on real files. Phase 2 should add a golden-file test.
- **Feature drift.** The Rust structs carry only the fields the scorer reads. If a Python feature is renamed or redefined, the Rust side will not notice. Keep the field names aligned with `analysis/*.py`.
- **Partial port.** While the extractors stay in Python, the Rust crate cannot score a repository by itself. Callers must compute features in Python and pass them across.
- **Config drift.** The default weights are duplicated in Python and Rust. Changing one without the other will change scores.
- **Dual maintenance.** Until the CLI moves, two implementations of the same scoring exist. Treat the Python code as the reference and the Rust code as the port.
