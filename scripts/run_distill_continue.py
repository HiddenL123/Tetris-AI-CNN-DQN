"""Compatibility entry point; implementation: curriculum.distillation.run_distill_continue."""
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import importlib as _importlib
import runpy as _runpy
import sys as _sys

if __name__ == "__main__":
    _runpy.run_module("curriculum.distillation.run_distill_continue", run_name="__main__", alter_sys=True)
else:
    _sys.modules[__name__] = _importlib.import_module("curriculum.distillation.run_distill_continue")
