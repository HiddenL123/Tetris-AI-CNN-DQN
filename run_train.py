"""Compatibility entry point; implementation: rl.run_train."""
import importlib as _importlib
import runpy as _runpy
import sys as _sys

if __name__ == "__main__":
    _runpy.run_module("rl.run_train", run_name="__main__", alter_sys=True)
else:
    _sys.modules[__name__] = _importlib.import_module("rl.run_train")
