from unittest import TestCase
import numpy as np
from evaluation.win_probability import fit, predict, profiles, stability


class TestForecast(TestCase):
    def test_swap_and_constant_feature(self):
        weights = fit(np.array([[1.,0],[-1.,0]]), np.array([1,0]))
        model = dict(weights=dict(prior_games=weights), profiles={'a':[1,0],'b':[0,0]})
        self.assertGreater(predict(model,'a','b'),.5)
        self.assertAlmostEqual(predict(model,'a','b')+predict(model,'b','a'),1)

    def test_scouting_isolation(self):
        side = dict(pieces=100,generated=30,sent=20,lines=45,peak_holes=10)
        games = [('s1_round_test','reference',seed,'capped',side,side)
                 for seed in (119000,119001,119002)]
        _,counts = profiles(games)
        self.assertEqual(counts,{'s1_round_test':1})

    def test_forecast_uses_scheduled_opponents_even_when_capped(self):
        side = dict(pieces=100,generated=30,sent=20,lines=45,peak_holes=10)
        model = dict(weights=dict(prior_games=[1,0,0,0]),profiles={'a':[.1,0,0,0],'b':[.5,0,0,0]})
        games = [('s1_round_test','a',119001,'win',side,side)]*6
        games += [('s1_round_test','a',119002,'win',side,side),
                  ('s1_round_test','b',119002,'capped',side,side)]
        self.assertAlmostEqual(stability(games,model)[6]['forecast']['rmse'],.5)
