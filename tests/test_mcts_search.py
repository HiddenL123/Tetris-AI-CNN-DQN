import copy
import pickle
import random
import unittest
from tetris_ai.bag_search import PublicBagTracker,choose
from tetris_ai.mcts_search import widening,priors
from tetris_ai.multiplayer import VersusBoard
import numpy as np


class Evaluator:
    observation_version=4
    def batch_predict(self,states,device):
        return [float(s[1][8]-.5*s[1][9]-.01*s[1][11]) for s in states]


class MCTSTests(unittest.TestCase):
    def test_progressive_widening(self):
        self.assertGreater(widening(25,60),widening(0,60))
        self.assertEqual(widening(10000,3),3)
        self.assertAlmostEqual(float(priors([1.,2.,3.],.15).sum()),1.)

    def test_public_search_reproducible_and_nonmutating(self):
        board=VersusBoard(seed=31,recovery_weight=1.)
        tracker=PublicBagTracker(board.current_piece,board.queue)
        entries=list(board.get_next_states().items())
        before=pickle.dumps(board)
        def plan(b):
            i,r=choose(b,entries,Evaluator(),tracker,depth=7,root_width=2,scenarios=1,method='mcts',simulations=2)
            r.pop('elapsed_ms')
            return i,r
        i,r=plan(board)
        self.assertEqual(pickle.dumps(board),before)
        self.assertIn(i,range(len(entries)))
        self.assertEqual(r['completed_rollouts'],4)
        self.assertGreaterEqual(r['expanded'],7)
        changed=copy.deepcopy(board);changed.bag=list(reversed(changed.bag));changed.piece_rng=random.Random(88)
        self.assertEqual((i,r),plan(changed))

    def test_deadline_fallback(self):
        board=VersusBoard(seed=12)
        tracker=PublicBagTracker(board.current_piece,board.queue)
        entries=list(board.get_next_states().items())
        i,r=choose(board,entries,Evaluator(),tracker,method='mcts',time_limit_ms=1e-9)
        self.assertEqual(i,r['baseline'])
        self.assertEqual(r['completed_rounds'],0)
        self.assertEqual(r['scores'],[])


if __name__=='__main__':unittest.main()
