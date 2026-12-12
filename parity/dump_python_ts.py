"""Dump per-file results of the ORIGINAL Python implementation WITH tree-sitter grammars installed.

    PYTHONPATH=<old>/src python parity/dump_python_ts.py <aicd-rust repo root> <out.json>

Needs: tree-sitter>=0.23 tree-sitter-python tree-sitter-javascript tree-sitter-typescript tree-sitter-go
tree-sitter-rust (the original's `[treesitter]` extra). For every file and every `ast_backend`
(python | auto | tree_sitter) it records the features/scores (basic mode) plus a summary of the parsed
FileAST (functions/classes/imports/complexity/unreachable/docstring), consumed by tests/parity_treesitter.rs.
The existing goldens (golden_files.json, golden_cli) were captured WITHOUT grammars == `ast_backend: python`
for non-Python files; this file covers the tree-sitter path.
"""
import contextlib, io, json, sys
from pathlib import Path
from ai_code_detector.analysis import tree_sitter_parser as tsp
from ai_code_detector.analysis.ast_parser import ASTParserFactory
from ai_code_detector.detector_enhanced import EnhancedAICodeDetector
from ai_code_detector.ingest.file_filter import FileFilter, FileInfo

for lang in ("python", "javascript", "typescript", "go", "rust"):
    assert tsp.available(lang), f"grammar {lang} missing"

root = Path(sys.argv[1]).resolve()
SOURCES = [
    "tests/fixtures/tree_sitter",
    "parity/ts_corpus",
    "parity/corpus/other",
    "parity/fixture_files",
    "parity/corpus/human.py",
    "parity/corpus/ai_like.py",
    "parity/corpus/validator.py",
    "parity/corpus/broken.py",
    "parity/corpus/debt.py",
]
EXT = {".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs"}
paths = []
for s in SOURCES:
    p = root / s
    paths += sorted(q for q in (p.rglob("*") if p.is_dir() else [p]) if q.is_file() and q.suffix in EXT
                    and "node_modules" not in q.parts and "third_party" not in q.parts)

with contextlib.redirect_stdout(io.StringIO()):
    det = EnhancedAICodeDetector(use_ml=False, use_explanations=False)


def fn_summary(f):
    return {"name": f.name, "start": f.start_line, "end": f.end_line, "params": list(f.params),
            "returns_type": f.returns_type, "docstring": f.docstring, "is_async": f.is_async,
            "complexity": f.cyclomatic_complexity, "unreachable": f.unreachable}


def ast_summary(a):
    if a is None:
        return None
    return {"language": a.language, "imports": list(a.imports),
            "functions": [fn_summary(f) for f in a.functions],
            "classes": [{"name": c.name, "methods": [fn_summary(m) for m in c.methods]} for c in a.classes]}


out = {}
for p in paths:
    text = p.read_text(encoding="utf-8", errors="ignore")
    info = FileInfo(path=p, relative_path=Path(p.name), language=FileFilter.LANGUAGE_MAP.get(p.suffix, "unknown"),
                    size_bytes=p.stat().st_size, line_count=text.count("\n") + 1)
    rec = {}
    for backend in ("python", "auto", "tree_sitter"):
        det.ast_backend = backend
        parser = ASTParserFactory.get_parser(info.language, backend)
        try:
            tree = parser.parse_file(p, text) if parser else None
            err = None
        except SyntaxError:
            tree, err = None, "syntax"
        with contextlib.redirect_stdout(io.StringIO()):
            s = det._analyze_file_enhanced(info, p.parent)
        rec[backend] = {
            "ai_probability": s.ai_probability, "stylometry_score": s.stylometry_score,
            "structural_score": s.structural_score, "features": s.features,
            "ast": ast_summary(tree), "ast_error": err,
        }
    out[p.relative_to(root).as_posix()] = rec
Path(sys.argv[2]).write_text(json.dumps(out, indent=1, sort_keys=True))
print(f"dumped {len(out)} files")
