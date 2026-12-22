import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from evaluation.weight_elo import cohort, evaluate, features, predict, train


class WeightEloTests(unittest.TestCase):
    def test_group_isolation(self):
        groups = np.array([cohort(n) for n in (
            'opens_recovery_20000', 'elite_B42-15k', 's1_round_5000', 'pilot_one')])
        self.assertEqual(groups[0], groups[1])
        arch = np.array(['a', 'a', 'b', 'c'])
        x = np.arange(8.).reshape(4, 2)
        y = np.array([1000., 1100., 1200., 1300.])
        _, original = evaluate(x, y, groups, arch)
        y[:2] += 500
        _, changed = evaluate(x, y, groups, arch)
        np.testing.assert_allclose(original[:2], changed[:2])
        np.testing.assert_allclose(original[:2, :2], 1250.)

    def test_constant_feature_roundtrip(self):
        x = np.array([[0., 2.], [1., 2.]])
        fit = train(x, np.array([900., 1100.]))
        scores = predict(json.loads(json.dumps(fit)), x)
        self.assertLess(scores[0], scores[1])
        self.assertAlmostEqual(scores.mean(), 1000.)

    def test_parameter_order_and_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.pth'
            def extract(values):
                torch.save({'state_dict': {'layer.weight': torch.tensor(values)}}, path)
                return features(path)[1]

            np.testing.assert_allclose(extract([1., -2., 3.]), extract([-2., 3., 1.]))
            with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                features(path, 'wrong')
