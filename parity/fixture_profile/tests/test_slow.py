import sys
sys.path.insert(0, ".")
from slow_module import slow_function


def test_runs_slow_function():
    assert slow_function() >= 0
