"""ABI 7 integration checks: exact native observations, public bags and search."""
import copy
import pickle
import random
import unittest
import numpy as np

from tetris_ai import native_search as native
from tetris_ai.bag_search import PublicBagTracker, sampled_board
from tetris_ai.mcts_search import EvaluationCache, choose
from tetris_ai.multiplayer import VersusBoard, Packet
from tetris_ai.native_full_search import probe, sampled_bags
from tetris_ai.rules import PROFILES


class Evaluator:
    observation_version=4
    def __init__(self,version=4):self.observation_version=version
    def batch_predict(self,states,device):
        # Deterministic, independent of the batch composition, no GPU needed.
        return [float(2*s[1][7]-.13*s[1][9]-.05*s[1][10]-.014*s[1][11]
                      +.0013*s[2][0]+.00017*s[2][1]+.00001*s[2][2]+.002*s[1][0])
                for s in states]


class NativeFullTests(unittest.TestCase):
    def setUp(self):
        for name in ('_mode','_engine','_movegen','_exact_kernels'):
            self.addCleanup(setattr,native,name,getattr(native,name))
        self.addCleanup(native.configure_v12,native._v12_features,native.mcts_precision())
        self.addCleanup(native.configure_v13,native._v13_features)
        self.addCleanup(native.configure_packed,native._packed_mode=='1')
        self.addCleanup(native.configure_arena,native._arena_mode=='1')
        self.addCleanup(native.configure_full,native._full_mode=='1')
        self.addCleanup(native.configure_reroot,native._reroot_mode=='1')
        native.configure_reroot(False)
        self.addCleanup(native.clear_move_cache);self.addCleanup(native.clear_geometry_cache)
        try:native.set_backend('native')
        except RuntimeError as e:self.skipTest(str(e))
        native.set_engine('fast')
        native.configure_v12(native.V12_FEATURES,'fp32')
        native.configure_v13(native.V13_FEATURES)
        native.configure_packed(True);native.configure_arena(True);native.configure_full(False)
        native.clear_move_cache();native.clear_geometry_cache()

    def test_public_bag_seed_parity(self):
        for mask in range(128):
            remaining={p for p in range(7) if mask&(1<<p)}
            for seed in (0,42,-19,2**32-1,2**63,2**64-3):
                bags=sampled_bags(remaining,39,seed,2)
                for i,bag in enumerate(bags):
                    rng=random.Random(seed+i);left=sorted(remaining);expected=[]
                    while len(expected)<39:
                        rng.shuffle(left);expected.extend(left);left=list(range(7))
                    self.assertEqual(list(bag),expected[:39])

    def compare_candidates(self,board,soft,include_hold):
        native.configure_full(False)
        expected=board.get_next_states(include_hold=include_hold,allow_soft_drop=soft)
        before=pickle.dumps(board)
        native.configure_full(True)
        actual=board.get_next_states(include_hold=include_hold,allow_soft_drop=soft)
        self.assertEqual(pickle.dumps(board),before)
        self.assertEqual(list(actual),list(expected))
        for key in expected:
            self.assertEqual(actual[key][1],expected[key][1])
            for a,b in zip(actual[key][0],expected[key][0]):
                np.testing.assert_array_equal(a,b,err_msg=str(key))
        native.configure_full(False)
        return expected

    def test_native_root_and_internal_observation_parity(self):
        rng=random.Random(18543)
        for version in (3,4,5):
            for rules in PROFILES.values():
                b=VersusBoard(seed=43,rules=rules,observation_version=version,recovery_weight=1.)
                for turn in range(5):
                    b.opponent_height=7.;b.opponent_pending=3.;b.opponent_rate=1.3
                    b.pending=[Packet(3,b.clock-.1),Packet(5,b.clock+1.5)]
                    b.next_lock_clock=b.clock+1/b.placement_rate
                    for soft in (True,False):
                        self.compare_candidates(b,soft,False)
                        self.compare_candidates(b,soft,True)
                        sim=copy.deepcopy(b)
                        sim.bag=[rng.randrange(7) for _ in range(25)]
                        sim.opponent_height=sim.opponent_pending=sim.opponent_rate=0.
                        ref=sim.get_next_states(allow_soft_drop=soft,search_only=True)
                        packed=probe(sim,soft)
                        self.assertEqual(list(ref),[a for a,_ in packed])
                        for a,obs in packed:
                            for x,y in zip(ref[a][0],obs):np.testing.assert_array_equal(x,y)
                    legal=b.get_next_states()
                    if not legal:break
                    action=rng.choice(list(legal))
                    b.play_moves(action,mode='realistic',move_seq=legal[action][1])
                    b.clock+=1/b.placement_rate;b.resolve_garbage(rng)
                    if b.game_over:break

    def test_search_scores_and_coverage(self):
        for version in (4,5):
            for soft in (True,False):
                b=VersusBoard(seed=43,observation_version=version,recovery_weight=1.)
                b.pending=[Packet(3,2.)];b.next_lock_clock=1.
                tracker=PublicBagTracker(b.current_piece,b.queue)
                native.configure_full(False)
                entries=list(b.get_next_states(allow_soft_drop=soft).items())
                before=pickle.dumps(b)
                opts=dict(depth=4,root_width=4,scenarios=2,simulations=4,batch_size=256,
                          seed=19,allow_soft_drop=soft,measure_coverage=True)
                i,ref=choose(b,entries,Evaluator(version),tracker,'cpu',**opts)
                native.configure_full(True)
                j,got=choose(b,entries,Evaluator(version),tracker,'cpu',**opts)
                self.assertEqual(got['implementation'],'native_full')
                self.assertEqual(got['completed_rollouts'],32)
                self.assertEqual(got['roots'],ref['roots'])
                self.assertEqual(i,j)
                np.testing.assert_allclose(got['scores'],ref['scores'],atol=1e-9,rtol=1e-9)
                self.assertEqual(got['unique_boards'],ref['unique_boards'])
                self.assertEqual(got['unique_sampled_states'],ref['unique_sampled_states'])
                self.assertEqual(pickle.dumps(b),before)
                self.assertTrue(entries[j][1][1])
                # Public scenarios must not depend on private simulator bag.
                altered=copy.deepcopy(b)
                altered.bag.reverse();altered.piece_rng=random.Random(12)
                k,other=choose(altered,entries,Evaluator(version),tracker,'cpu',**opts)
                self.assertEqual(j,k);np.testing.assert_allclose(other['scores'],got['scores'])

    def test_budget_and_guard(self):
        b=VersusBoard(seed=43);tracker=PublicBagTracker(b.current_piece,b.queue)
        entries=list(b.get_next_states().items())
        native.configure_full(True)
        i,r=choose(b,entries,Evaluator(),tracker,'cpu',time_limit_ms=1e-9)
        self.assertEqual(i,r['baseline']);self.assertEqual(r['completed_rollouts'],0)
        def abort():raise RuntimeError('stop fixture')
        with self.assertRaisesRegex(RuntimeError,'stop fixture'):
            choose(b,entries,Evaluator(),tracker,'cpu',guard=abort)


if __name__=='__main__':unittest.main()
