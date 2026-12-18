"""Compatibility entry point for older imports and commands."""
import importlib
import runpy
import sys
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
if __name__=='__main__':
    runpy.run_module('curriculum.external.run_external_curriculum',run_name='__main__',alter_sys=True)
else:
    sys.modules[__name__]=importlib.import_module('curriculum.external.run_external_curriculum')
