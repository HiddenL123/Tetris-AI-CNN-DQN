import unittest
from unittest.mock import patch

import torch

from evaluation.training_panel import evaluate_panel
from rl.run_train import parser
from tetris_ai.evaluation import summarize


class TrainingPanelTests(unittest.TestCase):
    def test_swapped_outcomes_and_learner_stats(self):
        self.assertEqual(parser().parse_args([]).eval_opponent, 'panel')
        model = torch.nn.Linear(1,1)
        rng = torch.get_rng_state()
        details = {seat: dict(pieces=3, lines=1, sent=sent, peak_holes=0)
                   for seat,sent in [('first',1),('second',2)]}
        with patch('evaluation.training_panel.load_policy', side_effect=lambda *_:torch.nn.Linear(1,1)), \
             patch('evaluation.training_panel.play', return_value=('win',details)) as play:
            games = evaluate_panel(model,[dict(name='archived')],1,20000,300,1.)
        self.assertEqual(len(games),6)
        self.assertEqual(summarize(games)['win_rate'],.5)
        self.assertTrue(model.training)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        for game,call in zip(games,play.call_args_list):
            second = game['seat']=='second'
            self.assertIs(call.args[int(second)],model)
            self.assertEqual(game['outcome'],'loss' if second else 'win')
            self.assertEqual(game['sent'],2 if second else 1)
            self.assertEqual(call.kwargs['cap'],300)
