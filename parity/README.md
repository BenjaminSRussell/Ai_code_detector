# Parity with the original Python implementation

Base (last Python commit): `07e71b0`. Nothing here is hand-written expected output: every golden was produced by
running the ORIGINAL Python `aicd` (Python 3.11, no optional tree-sitter grammars, deterministic `os.walk` order).

| Layer | Golden | Driver | Tolerance |
|---|---|---|---|
| Per-file features/scores/contributions/explanations, `basic` + `enhanced`, 64 real files (`corpus/`) | `golden_files.json` (from `dump_python.py`) | `cargo test --test parity_files` | 1e-9 |
| CLI scenarios (`scenarios.json`: scan in all formats/modes, agent-scan, gate, explain, train, eval, store/incremental/history, error exit codes) over a fixture git repo built from `recipe.json` | `golden_cli/*.json` | `python parity/run.py --cmd target/release/aicd` | stdout/files normalised (paths, timestamps, SHAs); JSON floats 1e-6, CSV 1e-12 |
| Live re-capture | CI `parity-live` checks out `07e71b0`, re-runs the capture and compares again | `.github/workflows/ci.yml` | same |
| Tree-sitter backends (JS/TS/TSX/Go/Rust, plus `python`/`auto`/`tree_sitter` for Python): per-file features/scores and a FileAST summary (functions, classes, imports, complexity, unreachable, doc comments) for `ast_backend` in python/auto/tree_sitter, 22 files incl. `ts_corpus/` | `golden_ts.json` (from `dump_python_ts.py`, original run WITH grammars) | `cargo test --test parity_treesitter` | 1e-9 |

**Grammars vs. the older goldens.** `golden_files.json` and `golden_cli/` were captured by the original in an environment WITHOUT the optional grammars, where `ast_backend: auto` behaves like `python` (regex-only for non-Python files). The Rust port always has the grammars, so the harness forces the same behaviour: `parity_files.rs` builds its detectors with `analysis.ast_backend: python`, and `run.py` sets `AICD_AST_BACKEND=python` for the CLI under test (the original ignores it). Keep re-captures of those goldens in an environment without the grammars (as CI does). `golden_ts.json` covers the tree-sitter path.

Regenerate `golden_ts.json` (needs `pip install tree-sitter>=0.23 tree-sitter-python tree-sitter-javascript tree-sitter-typescript tree-sitter-go tree-sitter-rust` plus the original's deps): `PYTHONPATH=<old>/src python parity/dump_python_ts.py . parity/golden_ts.json`.

Regenerate goldens (only against the original): `PYTHONPATH=<old>/src python parity/run.py --capture --datasets <old>/datasets --cmd python parity/py_entry.py`.

Known, deliberate normalisations: (1) the original embeds *absolute* paths in some SARIF performance findings, so their
machine-specific fingerprints are masked; (2) `analysis_key` (hash of Python package version + parser fingerprint) is masked;
(3) only the first stderr line of error scenarios is compared (Python prints a traceback).
