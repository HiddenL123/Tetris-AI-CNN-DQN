import random
import unittest
import numpy as np
import torch
from curriculum.diagnostics.acquisition_metrics import node_depths, selection_key, transitions, preserve_rng


class AcquisitionMetricsTests(unittest.TestCase):
    def test_depths_follow_certified_prefix_traversal(self):
        self.assertEqual(node_depths([['a','b','c'],['a','d','e'],['f','g','h']]),[0,1,2,2,1,2])

    def test_primary_success_then_safety_then_first_action(self):
        a={'validation':dict(success=.2,safe_success=.1,known_first=.4)}
        b={'validation':dict(success=.1,safe_success=.1,known_first=.8)}
        self.assertGreater(selection_key(a),selection_key(b))
        self.assertGreater(selection_key(b,'safe'),selection_key({'validation':dict(success=.9,safe_success=0,known_first=1)},'safe'))

    def test_transitions_only_compare_matching_puzzles(self):
        old=[dict(id='a',success=False),dict(id='b',success=True)]
        new=[dict(id='a',success=True),dict(id='b',success=False),dict(id='c',success=True)]
        self.assertEqual(transitions(old,new),dict(compared=2,gained=['a'],lost=['b']))

    def test_diagnostics_preserve_random_streams_even_on_error(self):
        random.seed(21);np.random.seed(21);torch.manual_seed(21)
        states=(random.getstate(),np.random.get_state(),torch.get_rng_state())
        with self.assertRaises(RuntimeError):
            with preserve_rng():
                random.random();np.random.rand();torch.rand(3);raise RuntimeError()
        self.assertEqual(random.getstate(),states[0])
        np.testing.assert_equal(np.random.get_state(),states[1])
        self.assertTrue(torch.equal(torch.get_rng_state(),states[2]))
