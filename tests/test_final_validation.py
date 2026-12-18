import copy
import unittest
from evaluation.run_final_validation import analyze,metrics


class FinalValidationTests(unittest.TestCase):
    def games(self):
        return [dict(seed=95000+i,profile='balanced',opponent='heuristic_balanced',seat='first',
                     outcome=o,pieces=100,sent=20,cancelled=5,peak_holes=10)
                for i,o in enumerate(['win','loss','capped'])]

    def test_decided_rates_and_paired_identity_interval(self):
        games=self.games();m=metrics(games)
        self.assertEqual(m['win_rate'],.5);self.assertEqual(m['outcomes']['capped'],1)
        result=analyze({'v4_source':{'games':games},'candidate':{'games':copy.deepcopy(games)}},draws=100)
        a=result['models']['candidate']
        self.assertEqual(a['win_rate_difference_vs_v4_seed_bootstrap_95'],[0.,0.])
        self.assertEqual(a['paired_outcomes_vs_v4'],{'win -> win':1,'loss -> loss':1,'capped -> capped':1})
        bad=copy.deepcopy(games);bad[0]['seed']=12
        with self.assertRaises(ValueError):analyze({'v4_source':{'games':games},'candidate':{'games':bad}},draws=100)

    def test_all_caps_are_undefined(self):
        games=self.games()
        for game in games:game['outcome']='capped'
        result=analyze({'v4_source':{'games':games}},draws=100)['models']['v4_source']
        self.assertIsNone(result['overall']['win_rate'])
        self.assertIsNone(result['win_rate_seed_bootstrap_95'])
