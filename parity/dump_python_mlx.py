"""Dump the ORIGINAL MLXCodeEmbedder path (embedding + enhanced probability) for the Python corpus files.

MLX itself is not installed on CI/Windows, so empty stand-ins for `mlx.core`/`mlx.nn` are registered: the
original's MLXCodeEmbedder never calls into MLX (its model paths are commented out), it always returns
its deterministic 768-dim fallback embedding. Usage:
    PYTHONPATH=<old>/src python parity/dump_python_mlx.py <corpus_dir> <out.json>
"""
import contextlib, io, json, sys, types
for name in ("mlx", "mlx.core", "mlx.nn"):
    sys.modules[name] = types.ModuleType(name)
sys.modules["mlx"].core = sys.modules["mlx.core"]
sys.modules["mlx"].nn = sys.modules["mlx.nn"]
from pathlib import Path
from ai_code_detector.detector_enhanced import EnhancedAICodeDetector
from ai_code_detector.ingest.file_filter import FileFilter, FileInfo

root = Path(sys.argv[1]).resolve()
with contextlib.redirect_stdout(io.StringIO()):
    det = EnhancedAICodeDetector(use_ml=True, use_explanations=False, embedder_backend="mlx")
assert type(det.embedder).__name__ == "MLXCodeEmbedder"
out = {}
for p in sorted(root.rglob("*.py")):
    text = p.read_text(encoding="utf-8", errors="ignore")
    info = FileInfo(path=p, relative_path=Path(p.name), language="python", size_bytes=p.stat().st_size,
                    line_count=text.count("\n") + 1)
    with contextlib.redirect_stdout(io.StringIO()):
        s = det._analyze_file_enhanced(info, p.parent)
    out[p.relative_to(root).as_posix()] = {"ai_probability": s.ai_probability, "embedding": det.embedder.embed(text)}
Path(sys.argv[2]).write_text(json.dumps(out, sort_keys=True))
print(f"dumped {len(out)} files, dim={len(next(iter(out.values()))['embedding'])}")
