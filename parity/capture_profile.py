#!/usr/bin/env python3
"""Capture/compare the `agent-scan --profile` parity golden (parity/golden_profile.json).

Builds the fixture repo from parity/fixture_profile/, runs `<cmd> agent-scan <repo> -o <out> --profile`
and normalises the findings JSON the same way tests/profile_parity.rs does (repo root -> <REPO>,
measured seconds -> <T>, since wall-clock timings cannot be deterministic).

  PYTHONPATH=<old>/src python parity/capture_profile.py python parity/py_entry.py   # writes golden
"""
import json, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build(dest: Path):
    shutil.copytree(HERE / "fixture_profile", dest)
    env = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull)
    for a in (["init", "-q"], ["add", "-A"],
              ["-c", "user.name=x", "-c", "user.email=x@x", "commit", "-q", "-m", "init"]):
        subprocess.run(["git"] + a, cwd=dest, check=True, env=env, stdout=subprocess.DEVNULL)


def norm(v, root):
    if isinstance(v, dict):
        return {k: norm(x, root) for k, x in v.items()}
    if isinstance(v, list):
        return [norm(x, root) for x in v]
    if isinstance(v, str):
        for r in sorted({root, root.replace("\\", "/")}, key=len, reverse=True):
            if v.startswith(r):
                v = "<REPO>" + v[len(r):].replace("\\", "/")
        return re.sub(r"\(measured [0-9.]+s cumulative\)", "(measured <T>s cumulative)", v)
    return v


def main():
    cmd = sys.argv[1:]
    with tempfile.TemporaryDirectory() as td:
        td = Path(td).resolve()
        repo = td / "repo"
        build(repo)
        subprocess.run(cmd + ["agent-scan", str(repo), "-o", str(td / "out"), "--profile", "-q"], check=True)
        data = json.loads((td / "out" / "ai_scan_findings.json").read_text(encoding="utf-8"))
        out = norm(data, str(repo))
        (HERE / "golden_profile.json").write_text(json.dumps(out, indent=1, sort_keys=True), encoding="utf-8")
        print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
