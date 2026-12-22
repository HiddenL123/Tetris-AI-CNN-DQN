"""Tetris project workflow package."""
import sys

from tetris_ai import _legacy_imports as _legacy_imports
from . import diagnostics

# Preserve historical python -m tools.benchmarks.benchmark_* commands.
benchmarks = diagnostics
sys.modules[__name__ + ".benchmarks"] = benchmarks
