import copy
import pickle
import random
import unittest
from tetris_ai.bag_search import PublicBagTracker,choose
from tetris_ai.mcts_search import widening,priors
from tetris_ai.multiplayer import VersusBoard
from tetris_ai import native_search
import numpy as np


class Evaluator:
    observation_version=4
    def batch_predict(self,states,device):
        return [float(s[1][8]-.5*s[1][9]-.01*s[1][11]) for s in states]


class MCTSTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(native_search.configure_full,native_search._full_mode=='1')
        native_search.configure_full(False)
        self.addCleanup(native_search.configure_packed,native_search._packed_mode=='1')
        self.addCleanup(native_search.configure_arena,native_search._arena_mode=='1')
        native_search.configure_packed(False);native_search.configure_arena(False)
        self.addCleanup(native_search.configure_v13,native_search._v13_features)
        native_search.configure_v13(())
        # Historical fixed-work report checks use the V1.1 policy.
        self.addCleanup(native_search.configure_v12,native_search._v12_features,native_search.mcts_precision())
        native_search.configure_v12((), 'fp32')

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
            for key in ('elapsed_ms','candidate_ms','inference_ms','simulation_ms','cache_ms'):r.pop(key)
            return i,r
        i,r=plan(board)
        self.assertEqual(pickle.dumps(board),before)
        self.assertIn(i,range(len(entries)))
        self.assertEqual(r['completed_rollouts'],4)
        self.assertGreaterEqual(r['expanded'],7)
        changed=copy.deepcopy(board);changed.bag=list(reversed(changed.bag));changed.piece_rng=random.Random(88)
        self.assertEqual((i,r),plan(changed))

    def test_batched_search_matches_serial(self):
        board=VersusBoard(seed=18)
        tracker=PublicBagTracker(board.current_piece,board.queue)
        entries=list(board.get_next_states().items())
        opts=dict(method='mcts',depth=3,root_width=2,scenarios=2,simulations=2)
        i,a=choose(board,entries,Evaluator(),tracker,**opts)
        j,b=choose(board,entries,Evaluator(),tracker,batch_size=512,**opts)
        self.assertEqual(i,j)
        np.testing.assert_allclose(a['scores'],b['scores'])
        self.assertEqual(a['expanded'],b['expanded'])
        self.assertLessEqual(b['predictions'],a['predictions'])

    def test_adaptive_presets(self):
        from tetris_ai.adaptive_search import settings
        board=VersusBoard(seed=5)
        self.assertEqual(settings(board)['depth'],7)
        s=settings(board,budget_ms=250)
        self.assertEqual(s['depth'],2)
        self.assertEqual(s['root_width'],2)
        self.assertEqual(s['scenarios'],1)

    def test_deadline_fallback(self):
        board=VersusBoard(seed=12)
        tracker=PublicBagTracker(board.current_piece,board.queue)
        entries=list(board.get_next_states().items())
        i,r=choose(board,entries,Evaluator(),tracker,method='mcts',time_limit_ms=1e-9)
        self.assertEqual(i,r['baseline'])
        self.assertEqual(r['completed_rounds'],0)
        self.assertEqual(r['scores'],[])


if __name__=='__main__':unittest.main()
