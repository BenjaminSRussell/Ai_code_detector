# Parity with the original Python implementation

Base (last Python commit): `07e71b0`. Nothing here is hand-written expected output: every golden was produced by
running the ORIGINAL Python `aicd` (Python 3.11, no optional tree-sitter grammars, deterministic `os.walk` order).

| Layer | Golden | Driver | Tolerance |
|---|---|---|---|
| Per-file features/scores/contributions/explanations, `basic` + `enhanced`, 64 real files (`corpus/`) | `golden_files.json` (from `dump_python.py`) | `cargo test --test parity_files` | 1e-9 |
| CLI scenarios (`scenarios.json`: scan in all formats/modes, agent-scan, gate, explain, train, eval, store/incremental/history, error exit codes) over a fixture git repo built from `recipe.json` | `golden_cli/*.json` | `python parity/run.py --cmd target/release/aicd` | stdout/files normalised (paths, timestamps, SHAs); JSON floats 1e-6, CSV 1e-12 |
| Live re-capture | CI `parity-live` checks out `07e71b0`, re-runs the capture and compares again | `.github/workflows/ci.yml` | same |

Regenerate goldens (only against the original): `PYTHONPATH=<old>/src python parity/run.py --capture --datasets <old>/datasets --cmd python parity/py_entry.py`.

Known, deliberate normalisations: (1) the original embeds *absolute* paths in some SARIF performance findings, so their
machine-specific fingerprints are masked; (2) `analysis_key` (hash of Python package version + parser fingerprint) is masked;
(3) only the first stderr line of error scenarios is compared (Python prints a traceback).
