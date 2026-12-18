"""Compatibility entry point; implementation: curriculum.acquisition.prepare_tactical_curriculum."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import importlib as _importlib
import runpy as _runpy
import sys as _sys

if __name__ == "__main__":
    _runpy.run_module("curriculum.acquisition.prepare_tactical_curriculum", run_name="__main__", alter_sys=True)
else:
    _sys.modules[__name__] = _importlib.import_module("curriculum.acquisition.prepare_tactical_curriculum")
