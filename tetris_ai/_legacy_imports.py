"""Resolve historical root module names after importing a project package.

Exact-name fallback only: normal imports take precedence. The scripts wrappers
return canonical modules, preserving class identity for trusted old pickles.
No sys.path modification or eager imports of training implementations.
"""
import importlib.abc
import importlib.util
from pathlib import Path
import sys

_NAMES = frozenset((
    'run_curriculum',
    'run_curriculum_v2',
    'run_curriculum_v3',
    'run_curriculum_v4',
    'run_curriculum_v5',
    'run_curriculum_v6',
    'run_distill_continue',
    'run_eval',
    'run_interactive',
    'run_ladder',
    'run_ladder_tournament',
    'run_mirror_probe',
    'run_natural_probe',
    'run_ppo',
    'run_spatial_probe',
    'run_train',
    'learning_rate_diagnostics',
))
_SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'


class LegacyRootFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if path is None and fullname in _NAMES:
            return importlib.util.spec_from_file_location(fullname, _SCRIPTS / (fullname + '.py'))
        return None


def install():
    if not any(isinstance(finder, LegacyRootFinder) for finder in sys.meta_path):
        sys.meta_path.append(LegacyRootFinder())


install()
