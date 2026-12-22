"""ABI 8: selective graph rerooting retains only compatible lookahead."""
import copy
import random
import unittest

import numpy as np
import torch

from tetris_ai import native_search as native
from tetris_ai.bag_search import PublicBagTracker, sampled_board
from tetris_ai.mcts_search import EvaluationCache, choose
from tetris_ai.multiplayer import VersusBoard, Packet
from tetris_ai.native_full_search import sampled_bags


class Evaluator(torch.nn.Module):
    observation_version=4
    def __init__(self):
        super().__init__()
        self.weight=torch.nn.Parameter(torch.tensor(1.))
        self.eval()
    def batch_predict(self,states,device):
        w=float(self.weight.detach())
        return [w*float(2*s[1][7]-.13*s[1][9]-.05*s[1][10]-.014*s[1][11]
                      +.0013*s[2][0]+.00017*s[2][1]+.00001*s[2][2]+.002*s[1][0])
                for s in states]


class RerootTests(unittest.TestCase):
    def setUp(self):
        for name in ('_mode','_engine','_movegen','_exact_kernels'):
            self.addCleanup(setattr,native,name,getattr(native,name))
        self.addCleanup(native.configure_v12,native._v12_features,native.mcts_precision())
        self.addCleanup(native.configure_v13,native._v13_features)
        self.addCleanup(native.configure_packed,native._packed_mode=='1')
        self.addCleanup(native.configure_arena,native._arena_mode=='1')
        self.addCleanup(native.configure_full,native._full_mode=='1')
        self.addCleanup(native.configure_reroot,native._reroot_mode=='1')
        self.addCleanup(native.clear_move_cache);self.addCleanup(native.clear_geometry_cache)
        try:native.set_backend('native')
        except RuntimeError as e:self.skipTest(str(e))
        native.set_engine('fast')
        native.configure_v12(native.V12_FEATURES,'fp32')
        native.configure_v13(native.V13_FEATURES)
        native.configure_packed(True);native.configure_arena(True)
        native.configure_full(True);native.configure_reroot(True)
        self.model=Evaluator()
        self.cache=EvaluationCache(128)
        self.opts=dict(depth=4,root_width=4,scenarios=2,simulations=4,batch_size=256)

    def search(self,b,tracker,cache,seed):
        entries=list(b.get_next_states().items())
        index,info=choose(b,entries,self.model,tracker,'cpu',cache=cache,seed=seed,**self.opts)
        self.assertEqual(info['completed_rollouts'],32)
        self.assertLessEqual(info['retained_nodes'],512)
        self.assertLessEqual(info['retained_bytes'],16*1024*1024)
        return entries[index],info

    def observed_successor(self):
        """Fixture: the next observed piece(s) agree with sampled scenario 0."""
        b=VersusBoard(seed=43,observation_version=4,recovery_weight=1.)
        tracker=PublicBagTracker(b.current_piece,b.queue)
        seed=19
        (a,(_,seq)),first=self.search(b,tracker,self.cache,seed)
        self.assertGreater(first['retained_nodes'],0)
        self.assertEqual(first['reroot_matches'],0)
        draws=1+int(a[2] and b.held_piece==-1)
        # Only the test fixture forces an observed continuation. Production
        # rerooting never reads the simulator's private bag or RNG.
        actual=sampled_board(b,tracker,2*(self.opts['depth']+2)+7,seed)
        actual.play_moves(a,mode='realistic',move_seq=seq)
        actual.clock+=1/actual.placement_rate
        native.search_garbage(actual,seed+90000)
        self.assertFalse(actual.game_over)
        tracker.advance(actual.queue,draws)
        return actual,tracker

    def test_matching_root_reuses_q_and_preserves_fixed_depth_search(self):
        b,tracker=self.observed_successor()
        # A different public sample seed: the unknown future is sampled
        # anew. Find a seed with matching first two draws to exercise
        # compatible descendant paths without feeding a hidden bag to choose.
        target=b.bag[:2]
        seed=next(i for i in range(5000)
                  if sampled_bags(tracker.remaining,19,i,2)[0,:2].tolist()==target)
        chosen,warm=self.search(b,tracker,self.cache,seed)
        fresh_action,fresh=self.search(b,tracker,EvaluationCache(128),seed)
        self.assertGreater(warm['reroot_matches'],0)
        self.assertGreater(warm['reroot_q_hits'],0)
        self.assertEqual(warm['reroot_visits'],0) # the fixed horizon moved
        self.assertEqual(chosen[0],fresh_action[0])
        np.testing.assert_allclose(warm['scores'],fresh['scores'],rtol=1e-10,atol=1e-10)
        self.assertLessEqual(warm['evaluated_candidates'],fresh['evaluated_candidates'])
        self.assertEqual(fresh['reroot_matches'],0)

    def test_new_garbage_invalidates_old_root(self):
        b,tracker=self.observed_successor()
        b.pending.append(Packet(2,b.clock+1.))
        _,info=self.search(b,tracker,self.cache,31)
        self.assertEqual(info['reroot_matches'],0)
        for k in ('reroot_nodes','reroot_q_hits','reroot_edges','reroot_visits'):
            self.assertEqual(info[k],0)

    def test_changed_model_invalidates_retained_graph(self):
        b,tracker=self.observed_successor()
        with torch.no_grad():self.model.weight.add_(.01)
        _,info=self.search(b,tracker,self.cache,31)
        self.assertEqual(info['reroot_matches'],0)
        self.assertEqual(info['reroot_q_hits'],0)

    def test_hidden_occupancy_disables_retention(self):
        b=VersusBoard(seed=43,observation_version=4)
        tracker=PublicBagTracker(b.current_piece,b.queue)
        b.board[0][0]=1
        _,info=self.search(b,tracker,self.cache,31)
        self.assertEqual(info['retained_nodes'],0)
        self.assertEqual(info['reroot_matches'],0)


if __name__=='__main__':unittest.main()
