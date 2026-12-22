"""Migration contracts: old pickle globals, module identity and repository paths."""
import importlib
import pickle
from pathlib import Path
import unittest
import tetris_ai  # Register historical root aliases before imports/unpickling.


class EntrypointLayoutTests(unittest.TestCase):
    def test_legacy_modules_are_canonical_modules(self):
        pairs = {
            'run_train': 'rl.run_train',
            'scripts.run_train': 'rl.run_train',
            'scripts.run_curriculum_v6': 'curriculum.run_curriculum_v6',
            'scripts.run_app_comparison': 'curriculum.run_app_comparison',
            'learning_rate_diagnostics': 'tools.diagnostics.learning_rate_diagnostics',
            'scripts.learning_rate_diagnostics': 'tools.diagnostics.learning_rate_diagnostics',
            'run_ppo': 'rl.run_ppo',
            'run_curriculum_v4': 'curriculum.legacy.run_curriculum_v4',
            'run_curriculum_v5': 'curriculum.legacy.run_curriculum_v5',
            'run_curriculum_v6': 'curriculum.run_curriculum_v6',
            'scripts.run_opponent_pilot': 'rl.experiments.run_opponent_pilot',
            'scripts.model_archive': 'tools.models.model_archive',
            'tetris_external_curriculum.run_external_curriculum': 'curriculum.external.run_external_curriculum',
        }
        for old, new in pairs.items():
            with self.subTest(old=old):
                self.assertIs(importlib.import_module(old), importlib.import_module(new))

    def test_legacy_pickle_globals_resolve(self):
        # Hand-built protocol-zero globals exercise historical names without loading
        # any user checkpoint or dataset. These resolve classes, not instances.
        for old, new, name in [
            ('run_curriculum_v6', 'curriculum.run_curriculum_v6', 'Bank'),
            ('run_ladder', 'evaluation.run_ladder', 'Counted'),
            ('scripts.test_ensemble_play', 'evaluation.test_ensemble_play', 'Ensemble'),
            ('scripts.watch_model_match', 'evaluation.watch_model_match', 'ColoredBoard'),
        ]:
            with self.subTest(old=old):
                restored = pickle.loads(f'c{old}\n{name}\n.'.encode('ascii'))
                self.assertIs(restored, getattr(importlib.import_module(new), name))

    def test_benchmark_launchers_resolve_after_consolidation(self):
        for name in ('benchmark_context_spatial', 'benchmark_pipeline',
                     'benchmark_tensor_transfers', 'benchmark_training'):
            canonical = importlib.import_module('tools.diagnostics.' + name)
            self.assertIs(importlib.import_module('scripts.' + name), canonical)
            legacy = importlib.util.find_spec('tools.benchmarks.' + name)
            self.assertEqual(Path(legacy.origin), Path(canonical.__file__))

    def test_root_has_no_python_launchers(self):
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(list(root.glob('run_*.py')), [])
        self.assertFalse((root / 'learning_rate_diagnostics.py').exists())

    def test_experiment_roots_still_point_to_repository(self):
        root = Path(__file__).resolve().parents[1]
        for name in ['rl.experiments.run_opponent_pilot',
                     'rl.pbt.run_linear_q_pbt', 'evaluation.run_shortlist_validation',
                     'tools.models.model_archive']:
            with self.subTest(module=name):
                self.assertEqual(importlib.import_module(name).ROOT, root)


if __name__ == '__main__':
    unittest.main()
