"""Compatibility entry point; implementation: evaluation.run_ladder_tournament."""
import importlib as _importlib
import runpy as _runpy
import sys as _sys

if __name__ == "__main__":
    _runpy.run_module("evaluation.run_ladder_tournament", run_name="__main__", alter_sys=True)
else:
    _sys.modules[__name__] = _importlib.import_module("evaluation.run_ladder_tournament")
