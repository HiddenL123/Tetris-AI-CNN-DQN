import unittest
from curriculum.run_curriculum_v7 import preference, resume_plan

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


class V7ResumePlanTests(unittest.TestCase):
    def setUp(self):
        self.original={'version':2,'bank':'a','controls':'b','weights':'c',
                       'args':{'updates':2000,'anchor_weights':[0.,.5,1.],'rate':3e-6,'seed':75103}}

    def request(self, **changes):
        return dict(self.original,args=dict(self.original['args'],**changes))

    def test_extend_one_original_arm(self):
        request=self.request(updates=5000,anchor_weights=[0.])
        self.assertEqual(resume_plan(self.original,request),self.original)

    def test_original_resume(self):
        self.assertEqual(resume_plan(self.original,self.original),self.original)

    def test_changed_training_configuration_rejected(self):
        with self.assertRaises(ValueError):
            resume_plan(self.original,self.request(rate=1e-6))

    def test_new_arm_rejected(self):
        with self.assertRaises(ValueError):
            resume_plan(self.original,self.request(anchor_weights=[2.]))

    def test_reduced_budget_rejected(self):
        with self.assertRaises(ValueError):
            resume_plan(self.original,self.request(updates=1000))
