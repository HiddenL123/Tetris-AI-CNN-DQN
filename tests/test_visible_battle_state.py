import unittest
from types import SimpleNamespace

import numpy as np

from tetris_ai.battle_state import build_visible_policy_board
from tetris_ai.rules import Rules


class VisibleBattleStateTests(unittest.TestCase):
    def setUp(self):
        self.model = SimpleNamespace(recovery_weight=0., observation_version=5)
        self.snapshot = dict(board=[[0]*10 for _ in range(20)], piece=1,
                             origin=[3,2], rotation=0, hold=-1, hold_used=False,
                             queue=[0,2,3,4,5])

    def build(self, **extra):
        return build_visible_policy_board({**self.snapshot,**extra},self.model,Rules())

    def test_reject_privileged_fields(self):
        for key, value in [('pending',[{'lines':4,'due':2}]),
                           ('bag',[0,1]), ('next_lock_clock',2.),
                           ('hidden_board',[[0]*10]*2), ('opponent_plan',[])]:
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError,'privileged'):
                    self.build(**{key:value})

    def test_visible_pending_not_fabricated_into_packets(self):
        env = self.build(pending_total=4, opponent_height=10.)
        self.assertEqual(env.pending,[])
        self.assertEqual(env.garbage_queue,[])
        self.assertEqual(env.visible_pending_total,4)
        ctx = env._observation_context()
        self.assertAlmostEqual(float(ctx[2]),4/22)
        np.testing.assert_array_equal(ctx[3:6], [0,0,0])
        self.assertAlmostEqual(float(ctx[6]),10/20)
        self.assertIn('opponent_pending',env.missing_visible_fields)
        self.assertNotIn('pending_total',env.missing_visible_fields)

    def test_hidden_rows_are_not_accepted(self):
        with self.assertRaisesRegex(ValueError,'20x10'):
            self.build(board=[[0]*10 for _ in range(22)])

    def test_missing_fields_marked_and_neutral(self):
        env = self.build()
        self.assertIsNone(env.visible_pending_total)
        self.assertIn('combo',env.missing_visible_fields)
        self.assertIn('back_to_back',env.missing_visible_fields)
        np.testing.assert_array_equal(env._observation_context()[2:9],np.zeros(7))

    def test_reset_clears_observation_derived_pending(self):
        env = self.build(pending_total=4)
        env.reset()
        self.assertIsNone(env.visible_pending_total)
        self.assertIn('pending_total',env.missing_visible_fields)
        self.assertEqual(float(env._observation_context()[2]),0.)

    def test_candidate_features_keep_hidden_timing_masked(self):
        env = self.build(pending_total=4)
        candidates = env.get_next_states()
        self.assertTrue(candidates)
        for state, sequence in candidates.values():
            scalars = state[1]
            # 14 base values, then combo/B2B, visible pending, three hidden fields.
            self.assertAlmostEqual(float(scalars[16]),4/22)
            np.testing.assert_array_equal(scalars[17:20],np.zeros(3))
            # v5 projected attack features occur before final recovery potential.
            projected = scalars[-13:-1]
            np.testing.assert_array_equal(projected[6:],np.zeros(6))


if __name__ == '__main__':
    unittest.main()
