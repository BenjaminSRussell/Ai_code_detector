"""Entry point for the ORIGINAL Python aicd with deterministic os.walk ordering (used to capture goldens)."""
import os, sys
_walk = os.walk
def walk(top, *a, **k):
    for root, dirs, files in _walk(top, *a, **k):
        dirs.sort(); files.sort()
        yield root, dirs, files
os.walk = walk
from ai_code_detector.aicd import main
sys.argv[0] = "aicd"
main()
