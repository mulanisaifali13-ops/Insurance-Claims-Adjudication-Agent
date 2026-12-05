"""Deprecated: replaced by scripts/benchmark_retrieval.py (kept so old notes still work)."""
import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.argv[0] = str(Path(__file__).with_name("benchmark_retrieval.py"))
    runpy.run_path(sys.argv[0], run_name="__main__")
