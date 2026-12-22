from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluation.run_frozen_elo import run_matches, summarize
from tetris_ai.frozen_elo import estimate


class FrozenEloTests(unittest.TestCase):
    def test_mcts_only_on_candidate_in_both_seats(self):
        import torch
        from evaluation.run_ladder import play
        from tetris_ai.model import MultiplayerCNN
        from tetris_ai.mcts_search import choose
        torch.set_num_threads(1)
        candidate,other=MultiplayerCNN().eval(),MultiplayerCNN().eval()
        planner=dict(method='mcts',depth=2,root_width=2,scenarios=1,simulations=1,batch_size=256)
        for swap in (False,True):
            with patch('tetris_ai.mcts_search.choose',wraps=choose) as search:
                result,rows=play(other if swap else candidate,candidate if swap else other,
                                 'balanced',42,cap=3,planner=planner,planner_second=swap,track_offense=True)
            self.assertEqual(result,'capped')
            self.assertEqual(search.call_count,3)
            self.assertTrue(all(c.args[2] is candidate for c in search.call_args_list))
            self.assertEqual(rows['second' if swap else 'first']['completed_mcts_rounds'],3)
            self.assertNotIn('planning_calls',rows['first' if swap else 'second'])

    def test_symmetric_and_one_sided(self):
        elo,se = estimate([(1000,10,10)])
        self.assertAlmostEqual(elo,1000)
        self.assertGreater(se,0)
        self.assertGreater(estimate([(1000,10,0)])[0],elo)
        self.assertLess(estimate([(1000,0,10)])[0],elo)

    def test_undecided_games(self):
        games = [dict(opponent='a',outcome=o,pieces=1,generated=0,sent=0,peak_holes=0)
                 for o in ['capped','draw']]
        r = summarize(games,['a'],{'a':dict(elo=1100)})
        self.assertEqual((r['caps'],r['draws']),(1,1))
        self.assertIsNone(r['elo'])
        self.assertIsNone(r['decided_win_rate'])
        self.assertIsNone(r['approx_95_interval'])

    def test_resume_and_reversed_seat(self):
        first = dict(pieces=10,generated=3,sent=2,peak_holes=2)
        detail = dict(first=first,second=dict(first,sent=1))
        with tempfile.TemporaryDirectory() as tmp, \
             patch('evaluation.run_frozen_elo.load_policy',return_value='other'), \
             patch('evaluation.run_frozen_elo.play',side_effect=[
                 ('win',detail),KeyboardInterrupt(),('win',detail)]) as play:
            args = ('own',['a'],{'a':dict(elo=1000)},['balanced'],42,1,'cpu',
                    Path(tmp)/'games.json',lambda *_:None)
            with self.assertRaises(KeyboardInterrupt):run_matches(*args)
            result = run_matches(*args)
            self.assertEqual((result['wins'],result['losses']),(1,1))
            self.assertEqual(result['sent_app'],.15)
            self.assertAlmostEqual(result['elo'],1000)
            self.assertEqual(play.call_args.args,('other','own','balanced',42))
            self.assertEqual(run_matches(*args),result)
            self.assertEqual(play.call_count,3)
            with self.assertRaises(ValueError):run_matches(*args[:4],43,*args[5:])
