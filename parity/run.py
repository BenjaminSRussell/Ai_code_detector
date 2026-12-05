#!/usr/bin/env python3
"""Parity driver. Runs parity/scenarios.json against an implementation of `aicd` and either
captures normalised goldens (--capture, used once against the ORIGINAL Python) or compares to them.

  python parity/run.py --capture --cmd python parity/py_entry.py   (env PYTHONPATH=<old>/src)
  python parity/run.py --cmd target/release/aicd
"""
import argparse, json, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOL = 1e-6


def build_repo(dest: Path):
    recipe = json.loads((HERE / "recipe.json").read_text(encoding="utf-8"))
    dest.mkdir(parents=True)
    base_env = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull,
                    GIT_CONFIG_NOSYSTEM="1")

    def git(args, env=None):
        subprocess.run(["git", "-c", "core.autocrlf=false", "-c", "commit.gpgsign=false",
                        "-c", "user.name=x", "-c", "user.email=x@x"] + args, cwd=dest, check=True,
                       env=env or base_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def cenv(c):
        e = dict(base_env)
        e.update(GIT_AUTHOR_NAME=c["author"], GIT_AUTHOR_EMAIL=c["email"], GIT_AUTHOR_DATE=c["date"],
                 GIT_COMMITTER_NAME=c["author"], GIT_COMMITTER_EMAIL=c["email"], GIT_COMMITTER_DATE=c["date"])
        return e

    git(["init", "-q", "-b", recipe["branch"]])
    for step in recipe["steps"]:
        for rel, spec in (step.get("write") or {}).items():
            p = dest / rel
            if spec is None:
                p.unlink()
                continue
            p.parent.mkdir(parents=True, exist_ok=True)
            if "from" in spec:
                shutil.copyfile(HERE / "fixture_files" / spec["from"], p)
            else:
                with open(p, "ab") as f:
                    f.write(spec["text_append"].encode())
        env = cenv(step["env"]) if "env" in step else base_env
        for g in step.get("git", []):
            git(g, env)
        if "commit" in step:
            c = step["commit"]
            git(["add", "-A"])
            git(["commit", "-q", "-m", c["message"]], cenv(c))


def norm_text(s: str, roots: dict) -> str:
    # replace roots (all slash variants), longest first
    for name, root in sorted(roots.items(), key=lambda kv: -len(str(kv[1]))):
        r = str(root)
        variants = {r, r.replace("\\", "/"), r.replace("/", "\\"), r.replace("\\", "\\\\"),
                    r.replace("\\", "/").lower(), "/private" + r}
        for v in sorted(variants, key=len, reverse=True):
            s = s.replace(v, f"<{name}>")

    def fix(m):
        return m.group(1) + m.group(2).replace("\\\\", "/").replace("\\", "/")
    s = re.sub(r"(<[A-Z]+>)([A-Za-z0-9_./\\\-]*)", fix, s)
    s = re.sub(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(\.\d+)?(Z|[+-]\d\d:?\d\d)?", "<TS>", s)
    s = re.sub(r"\b[0-9a-f]{40}\b", "<SHA>", s)
    s = re.sub(r"\d{4}-\d\d-\d\d \d\d:\d\d UTC", "<TS>", s)
    s = re.sub(r"\b[0-9a-f]{12}\b", "<SHA12>", s)
    s = re.sub(r'("analysis_key": ")[0-9a-f]{24}', r"<KEY>", s)
    s = re.sub(r"\bCommit [0-9a-f]{8}\b", "Commit <SHA8>", s)  # commit ids depend on the checkout's line endings
    s = re.sub(r"\r\n", "\n", s)
    return s


def run_scenario(sc, cmd, roots, work, env):
    out = work / "out"
    out.mkdir()
    (work / "labels.jsonl").write_text(
        (HERE / "labels_template.jsonl").read_text().replace("{corpus}", str(roots["CORPUS"]).replace("\\", "/")),
        encoding="utf-8")
    sub = {"repo": str(roots["REPO"]), "out": str(out), "corpus": str(roots["CORPUS"]),
           "datasets": str(roots["DATASETS"]), "work": str(work), "parity": str(HERE)}
    rec = {"runs": []}
    for run in sc["runs"]:
        args = [a.format(**sub) if "{" in a else a for a in run]
        p = subprocess.run(cmd + args, capture_output=True, env=env, cwd=work)
        rec["runs"].append({
            "args": norm_text(" ".join(run), {}),
            "exit": p.returncode,
            "stdout": norm_text(p.stdout.decode("utf-8", "replace"), roots),
            **({"stderr": norm_text(p.stderr.decode("utf-8", "replace"), roots)} if sc.get("stderr") else {}),
        })
    files = {}
    for f in sorted(out.rglob("*")):
        if f.is_file() and f.suffix != ".db" and f.name != "model.json":
            rel = f.relative_to(out).as_posix()
            txt = f.read_text(encoding="utf-8", errors="replace")
            files[rel] = norm_text(txt, {**roots, "OUT": out})
    rec["files"] = files
    return rec


def close(a, b, path, errs):
    if isinstance(a, dict) and isinstance(b, dict):
        if list(a.keys()) != list(b.keys()) and set(a) != set(b):
            errs.append(f"{path}: keys {sorted(set(a) ^ set(b))}")
        for k in a:
            if k in b:
                close(a[k], b[k], f"{path}.{k}", errs)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            errs.append(f"{path}: len {len(a)} != {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            close(x, y, f"{path}[{i}]", errs)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if abs(a - b) > TOL * (1 + abs(b)):
            errs.append(f"{path}: {a} != {b}")
    elif a != b:
        errs.append(f"{path}: {str(a)[:120]!r} != {str(b)[:120]!r}")


def csv_close(a, b):
    ca, cb = a.split(","), b.split(",")
    if len(ca) != len(cb):
        return False
    for x, y in zip(ca, cb):
        try:
            if abs(float(x) - float(y)) > 1e-12 * (1 + abs(float(y))):
                return False
        except ValueError:
            if x != y:
                return False
    return True


def compare_text(got, want, path, errs):
    got, want = (re.sub(r"\bCommit [0-9a-f]{8}\b", "Commit <SHA8>", x) for x in (got, want))
    got, want = (re.sub(r'("detector_version": )"[^"]*"', r'\1"<V>"', x) for x in (got, want))
    try:
        g, w = json.loads(got), json.loads(want)
    except ValueError:
        if path.endswith(".csv"):
            gl, wl = got.splitlines(), want.splitlines()
            if len(gl) == len(wl) and all(csv_close(x, y) for x, y in zip(gl, wl)):
                return
        if got != want:
            gl, wl = got.splitlines(), want.splitlines()
            for i, (x, y) in enumerate(zip(gl, wl)):
                if x != y:
                    errs.append(f"{path}: line {i+1}: {x[:140]!r} != {y[:140]!r}")
                    break
            else:
                errs.append(f"{path}: line count {len(gl)} != {len(wl)}")
        return
    for d in (g, w):
        mask_abs_fingerprints(d)
    close(g, w, path, errs)


def mask_abs_fingerprints(d):
    """The original embeds ABSOLUTE paths in some SARIF findings, so their fingerprints are machine-specific."""
    if isinstance(d, dict) and "runs" in d:
        for run in d["runs"]:
            drv = run.get("tool", {}).get("driver", {})
            for k in ("version", "semanticVersion"):  # package metadata: 0.0.0 when the original runs from source
                if k in drv:
                    drv[k] = "<V>"
            for r in run.get("results", []):
                uri = r["locations"][0]["physicalLocation"]["artifactLocation"]["uri"] if r.get("locations") else ""
                if uri.startswith("<") and "partialFingerprints" in r:
                    r["partialFingerprints"] = {k: "<ABS>" for k in r["partialFingerprints"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", action="store_true")
    ap.add_argument("--golden", default=str(HERE / "golden_cli"))
    ap.add_argument("--datasets", default=str(HERE.parent / "datasets"))
    ap.add_argument("--only")
    ap.add_argument("--cmd", nargs=argparse.REMAINDER, required=True)
    a = ap.parse_args()
    golden = Path(a.golden)
    scenarios = json.loads((HERE / "scenarios.json").read_text())
    # The goldens were captured by the original WITHOUT tree-sitter grammars (ast_backend=auto then equals
# `python`). The Rust port compiles the grammars in, so force its regex path for these scenarios; the
# original ignores the variable. The tree-sitter path is covered by tests/parity_treesitter.rs.
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1", NO_COLOR="1", AICD_AST_BACKEND="python")
    failures = 0
    with tempfile.TemporaryDirectory() as td:
        td = Path(td).resolve()
        repo = td / "repo"
        build_repo(repo)
        roots = {"REPO": repo, "CORPUS": HERE / "corpus", "DATASETS": Path(a.datasets).resolve(), "WORK": td}
        for sc in scenarios:
            if a.only and sc["name"] != a.only:
                continue
            work = td / ("w_" + sc["name"])
            work.mkdir()
            rec = run_scenario(sc, a.cmd, roots, work, env)
            gp = golden / f"{sc['name']}.json"
            if a.capture:
                golden.mkdir(parents=True, exist_ok=True)
                gp.write_text(json.dumps(rec, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
                print("captured", sc["name"], [r["exit"] for r in rec["runs"]], len(rec["files"]), "files")
                continue
            want = json.loads(gp.read_text(encoding="utf-8"))
            errs = []
            for i, (g, w) in enumerate(zip(rec["runs"], want["runs"])):
                if g["exit"] != w["exit"]:
                    errs.append(f"run{i} exit {g['exit']} != {w['exit']}")
                compare_text(g["stdout"], w["stdout"], f"run{i}.stdout", errs)
                if "stderr" in w:  # only the first line: tracebacks are interpreter-specific
                    compare_text(g.get("stderr", "").split(chr(10))[0], w["stderr"].split(chr(10))[0], f"run{i}.stderr", errs)
            if set(rec["files"]) != set(want["files"]):
                errs.append(f"files differ: {sorted(set(rec['files']) ^ set(want['files']))}")
            for k in rec["files"]:
                if k in want["files"]:
                    compare_text(rec["files"][k], want["files"][k], f"file {k}", errs)
            status = "PASS" if not errs else "FAIL"
            print(f"{status} {sc['name']}")
            for e in errs[:8]:
                print("   ", e)
            failures += bool(errs)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
