#!/usr/bin/env python3
"""Parity check for the Rust demo (`parity/demo/demo.rs`, `cargo run --example demo`) against the ORIGINAL `examples/demo.py` at 07e71b0.

Both demos analyse the current directory and write `examples/output/demo_report.{json,md}`, so each
runs inside its own copy of the same fixtures:
  * repo    the fixture git repo `run.py` builds from `recipe.json` (history, polyglot files,
            `.aicdignore`, a file with a syntax error)
  * corpus  a copy of `parity/corpus` (no git history)
Python files with syntax errors are removed from both first (see `drop_unparseable`).
Stdout and the written files are compared after `run.py`'s normalisation (paths, timestamps,
SHAs, CRLF); JSON numbers with `run.py`'s float tolerance.

  PYTHONPATH=<old>/src python parity/demo_parity.py --rust <path to the built demo example>

<old> is a checkout of 07e71b0 (see parity/README.md). The original `demo.py` imports
`src.detector` / `src.report.*`, paths that were already stale at 07e71b0 (the package had moved to
`src/ai_code_detector/`), so it cannot run as-is anywhere. The harness registers those old module
names as aliases of `ai_code_detector.*` and then runs the original file unchanged. Its `os.walk` is
sorted the way `py_entry.py` does for the goldens. No mlx stub is needed: the legacy detector the demo
uses never imports mlx.
"""
import argparse, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import build_repo, compare_text, norm_text  # noqa: E402

SHIM = r"""
import os, runpy, sys
_walk = os.walk
def walk(top, *a, **k):
    for root, dirs, files in _walk(top, *a, **k):
        dirs.sort(); files.sort()
        yield root, dirs, files
os.walk = walk
import importlib, types
for old, new in [("src.detector", "ai_code_detector.detector"),
                 ("src.report.reporter_json", "ai_code_detector.report.reporter_json"),
                 ("src.report.reporter_markdown", "ai_code_detector.report.reporter_markdown")]:
    sys.modules[old] = importlib.import_module(new)
sys.modules.setdefault("src", types.ModuleType("src"))
sys.modules.setdefault("src.report", types.ModuleType("src.report"))
sys.argv = [sys.argv[1]]
runpy.run_path(sys.argv[0], run_name="__main__")
"""

REPORTS = ("demo_report.json", "demo_report.md")


def drop_unparseable(root):
    """Delete Python files the builtin `ast` rejects. The original marks such a file with
    `feature_explanations={"error": "AST parsing failed"}`, and its `JSONReporter` then crashes on
    `round(str, 3)` (TypeError), so the original demo cannot finish on a tree containing one. The Rust
    library keeps that message in a separate `error` field, so the Rust demo would not crash."""
    import ast
    for f in sorted(root.rglob("*.py")):
        try:
            ast.parse(f.read_text(encoding="utf-8", errors="ignore"))
        except (SyntaxError, ValueError):
            f.unlink()


def seps(s):
    """On Windows the original prints relative paths (`examples\\output\\demo_report.json`,
    `fixtures\\ai\\x.py`) with backslashes, the Rust port uses `/` for repo-relative paths (as the
    original does on macOS/Linux, where the goldens come from). Treat both separators alike."""
    if os.name != "nt":
        return s
    return re.sub(r"(?<=[\w.])\\{1,2}(?=[\w.])", "/", s)


def run(cmd, cwd, env, roots):
    p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True)
    out = seps(norm_text(p.stdout.decode("utf-8", "replace"), roots))
    files = {}
    for name in REPORTS:
        f = cwd / "examples" / "output" / name
        if f.is_file():
            files[name] = seps(norm_text(f.read_text(encoding="utf-8", errors="replace"), roots))
    return p.returncode, out, files, p.stderr.decode("utf-8", "replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rust", nargs="+", required=True, help="command that runs the Rust demo")
    ap.add_argument("--old", help="07e71b0 checkout (default: parent of the first PYTHONPATH entry)")
    a = ap.parse_args()
    old = Path(a.old or Path(os.environ["PYTHONPATH"].split(os.pathsep)[0]).parent).resolve()
    demo_py = old / "examples" / "demo.py"
    rust = [str(Path(a.rust[0]).resolve()) if Path(a.rust[0]).exists() else a.rust[0]] + a.rust[1:]
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1", NO_COLOR="1",
               AICD_AST_BACKEND="python")  # see parity/README.md (the original ignores it)
    failures = 0
    with tempfile.TemporaryDirectory() as td:
        td = Path(td).resolve()
        for fixture in ("repo", "corpus"):
            results = {}
            for side in ("python", "rust"):
                d = td / side / fixture
                if fixture == "repo":
                    build_repo(d)
                else:
                    shutil.copytree(HERE / "corpus", d)
                drop_unparseable(d)
                (d / "examples").mkdir(exist_ok=True)  # the demo writes examples/output (no parents)
                cmd = [sys.executable, "-c", SHIM, str(demo_py)] if side == "python" else rust
                results[side] = run(cmd, d, env, {"ROOT": d, "WORK": td})
            (pe, po, pf, perr), (re_, ro, rf, rerr) = results["python"], results["rust"]
            errs = []
            if pe != re_:
                errs.append(f"exit {re_} != {pe}")
            compare_text(ro, po, "stdout", errs)
            if set(rf) != set(pf):
                errs.append(f"files differ: {sorted(set(rf) ^ set(pf))}")
            for k in pf:
                if k in rf:
                    compare_text(rf[k], pf[k], f"file {k}", errs)
            if pe != 0:
                errs.append("original demo failed: " + perr.strip().splitlines()[-1] if perr.strip() else "?")
            print(f"{'PASS' if not errs else 'FAIL'} {fixture} ({len(po.splitlines())} stdout lines, {len(pf)} files)")
            for e in errs[:8]:
                print("   ", e)
            if errs and rerr.strip():
                print("    rust stderr:", rerr.strip()[:300])
            failures += bool(errs)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
