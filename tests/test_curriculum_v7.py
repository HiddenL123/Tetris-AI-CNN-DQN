import unittest
from curriculum.run_curriculum_v7 import preference

class V7PreferenceTests(unittest.TestCase):
    def test_unknown_never_negative(self):
        self.assertIsNone(preference({0:(True,4)},0,4,.05,4))
    def test_equivalent_actions_not_penalized(self):
        self.assertIsNone(preference({0:(True,4),1:(True,4)},0,4,.05,4))
    def test_observed_inferior_move(self):
        self.assertEqual(preference({0:(True,1),1:(True,4)},0,4,.05,4),(1,0,'equivalent'))
    def test_search_can_redeem_chosen_move(self):
        self.assertEqual(preference({0:(True,4),1:(True,1)},0,4,.05,4),(0,1,'equivalent'))
    def test_partial_recovery_distinguished(self):
        outcomes={0:(True,0),1:(True,2)}
        self.assertIsNone(preference(outcomes,0,4,.05,4))
        self.assertEqual(preference(outcomes,0,4,.05,4,recovery=True),(1,0,'improvement'))
    def test_safe_abandonment(self):
        self.assertEqual(preference({0:(False,4),1:(True,1)},0,None,.05,4),(1,0,'improvement'))
