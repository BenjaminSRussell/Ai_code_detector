"""Dump per-file features/scores from the ORIGINAL Python implementation.

Run against a checkout of the pre-conversion commit (see parity/README.md):
    PYTHONPATH=<old>/src python parity/dump_python.py <corpus_dir> <out.json>
The Rust test-suite compares its own output to this (tests/parity.rs, CI job `parity-live`).
"""
import contextlib, dataclasses, io, json, sys
from pathlib import Path
from ai_code_detector.detector_enhanced import EnhancedAICodeDetector
from ai_code_detector.ingest.file_filter import FileFilter, FileInfo

root = Path(sys.argv[1]).resolve()
out = {}
EXT = {".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".c", ".cpp", ".java", ".rb"}
paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in EXT and "target" not in p.parts)
with contextlib.redirect_stdout(io.StringIO()):
    dets = {
        "basic": EnhancedAICodeDetector(use_ml=False, use_explanations=False),
        "enhanced": EnhancedAICodeDetector(use_ml=True, use_explanations=True),
    }
for p in paths:
    text = p.read_text(encoding="utf-8", errors="ignore")
    info = FileInfo(path=p, relative_path=Path(p.name), language=FileFilter.LANGUAGE_MAP.get(p.suffix, "unknown"),
                    size_bytes=p.stat().st_size, line_count=text.count("\n") + 1)
    rec = {}
    for mode, det in dets.items():
        with contextlib.redirect_stdout(io.StringIO()):
            s = det._analyze_file_enhanced(info, p.parent)
        rec[mode] = {
            "ai_probability": s.ai_probability, "stylometry_score": s.stylometry_score,
            "structural_score": s.structural_score, "feature_explanations": s.feature_explanations,
            "feature_contributions": s.feature_contributions, "explanation": s.explanation,
            "features": s.features,
        }
    out[p.relative_to(root).as_posix()] = rec
Path(sys.argv[2]).write_text(json.dumps(out, indent=1, sort_keys=True))
print(f"dumped {len(out)} files")
