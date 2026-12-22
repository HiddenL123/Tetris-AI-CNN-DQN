"""Regression checks for the integrated native profile, including its new RNG."""
import copy
import pickle
import random
import unittest

import numpy as np

from tetris_ai import native_search
from tetris_ai.multiplayer import VersusBoard, Packet
from tetris_ai.rules import PROFILES
from tetris_ai.bag_search import PublicBagTracker
from tetris_ai.mcts_search import choose
from tetris_ai.tetris import TETROMINOS

MASK=(1<<64)-1


class SplitMix:
    """Independent scalar implementation of the new branch RNG."""
    def __init__(self,state):
        self.state=state
    def next(self):
        self.state=(self.state+0x9e3779b97f4a7c15)&MASK
        z=self.state
        z=((z^(z>>30))*0xbf58476d1ce4e5b9)&MASK
        z=((z^(z>>27))*0x94d049bb133111eb)&MASK
        return z^(z>>31)
    def randrange(self,n):
        assert n==10
        x=self.next()
        while x<6:x=self.next()
        return x%10
    def random(self):
        return (self.next()>>11)/2**53


class Evaluator:
    observation_version=4
    def batch_predict(self,states,device):
        return [float(s[1][7]*.2-s[1][9]*.3-s[1][11]*.01) for s in states]


class FastEngineTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(native_search.configure_full,native_search._full_mode=='1')
        native_search.configure_full(False)
        self.addCleanup(native_search.configure_packed,native_search._packed_mode=='1')
        self.addCleanup(native_search.configure_arena,native_search._arena_mode=='1')
        native_search.configure_packed(False);native_search.configure_arena(False)
        self.addCleanup(native_search.configure_v13,native_search._v13_features)
        native_search.configure_v13(())
        for name in ('_mode','_engine','_movegen','_exact_kernels'):
            self.addCleanup(setattr,native_search,name,getattr(native_search,name))
        try:native_search.set_backend('native')
        except RuntimeError as e:self.skipTest(str(e))
        native_search.set_engine('fast')
        self.addCleanup(native_search.configure_v12,native_search._v12_features,native_search.mcts_precision())
        native_search.configure_v12((), 'fp32')

    def test_observation_and_realistic_lock_match_reference(self):
        rng=random.Random(76851)
        for version in (4,5):
            for rules in PROFILES.values():
                b=VersusBoard(seed=43,rules=rules,recovery_weight=1.,observation_version=version)
                for turn in range(10):
                    native_search.set_engine('reference')
                    old=b.get_next_states()
                    native_search.set_engine('fast')
                    before=pickle.dumps(b)
                    new=b.get_next_states()
                    self.assertEqual(before,pickle.dumps(b))
                    self.assertTrue(set(old)<=set(new),set(old)-set(new))
                    for action in old:
                        for x,y in zip(old[action][0],new[action][0]):
                            np.testing.assert_array_equal(x,y)
                    if not old:break
                    for action in rng.sample(list(old),min(4,len(old))):
                        # Test both engines on the same exact movement sequence.
                        seq=old[action][1]
                        a,c=copy.deepcopy(b),copy.deepcopy(b)
                        native_search.set_engine('reference')
                        ra=a.play_moves(action,mode='realistic',move_seq=seq)
                        native_search.set_engine('fast')
                        rc=c.play_moves(action,mode='realistic',move_seq=seq)
                        self.assertEqual(ra,rc)
                        self.assertEqual(pickle.dumps(a),pickle.dumps(c))
                    action=rng.choice(list(new))
                    b.play_moves(action,mode='realistic',move_seq=new[action][1])
                    b.clock+=1/b.placement_rate
                    if turn%3==0:b.enqueue(3)
                    b.resolve_garbage(rng)
                    if b.game_over:break

    def test_native_garbage_matches_independent_rng_and_rules(self):
        for rules in PROFILES.values():
            for attack in (0,2,6,16):
                for lines in (0,1,4):
                    for seed in (0,1,2,999999):
                        a=VersusBoard(seed=43,rules=rules)
                        a.clock=3.;a.last_attack=attack;a.last_lines=lines
                        a.pending=[Packet(4,0.),Packet(9,5.),Packet(7,1.)]
                        a.board[0][0]=1
                        b=copy.deepcopy(a)
                        rng=SplitMix(seed)
                        a.resolve_garbage(rng)
                        actual=native_search.search_garbage(b,seed)
                        self.assertEqual(actual,rng.state)
                        self.assertEqual(pickle.dumps(a),pickle.dumps(b))

    def test_hard_drop_restriction_and_cache_isolation(self):
        for piece in range(7):
            b=VersusBoard(seed=43)
            b.current_piece=piece;b.current_pos=[3,2]
            native_search.set_engine('reference')
            old=b.get_next_states(allow_soft_drop=False)
            native_search.set_engine('fast')
            new=b.get_next_states(allow_soft_drop=False)
            self.assertTrue(set(old)<=set(new))
            for action,(obs,seq) in new.items():
                self.assertNotIn('s',seq)
                replay=copy.deepcopy(b)
                replay.play_moves(action,mode='realistic',move_seq=seq)
                np.testing.assert_array_equal(obs[0],replay.board[2:])
            a=native_search.enumerate_placements(b)
            snapshot=copy.deepcopy(a)
            a[0][3].append('a')
            self.assertEqual(native_search.enumerate_placements(b),snapshot)

    def test_fast_mcts_is_reproducible_and_does_not_mutate_live_state(self):
        b=VersusBoard(seed=43)
        b.pending=[Packet(4,2.)]
        tracker=PublicBagTracker(b.current_piece,b.queue)
        entries=list(b.get_next_states().items())
        before=pickle.dumps(b)
        results=[]
        for _ in range(2):
            index,report=choose(b,entries,Evaluator(),tracker,depth=4,root_width=3,
                                  scenarios=2,simulations=2,batch_size=256,seed=77)
            for key in ('elapsed_ms','candidate_ms','inference_ms','simulation_ms','cache_ms'):
                report.pop(key)
            results.append((index,report))
        self.assertEqual(*results)
        self.assertEqual(before,pickle.dumps(b))
        self.assertEqual(results[0][1]['completed_rollouts'],12)


if __name__=='__main__':unittest.main()
