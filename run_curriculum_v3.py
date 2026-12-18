"""Compatibility entry point; implementation: curriculum.legacy.run_curriculum_v3."""
import importlib as _importlib
import runpy as _runpy
import sys as _sys

if __name__ == "__main__":
    _runpy.run_module("curriculum.legacy.run_curriculum_v3", run_name="__main__", alter_sys=True)
else:
    _sys.modules[__name__] = _importlib.import_module("curriculum.legacy.run_curriculum_v3")
