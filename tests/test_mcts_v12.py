"""V1.2 search-only legality, transition, cache and precision checks."""
import copy
import pickle
import random
import unittest
from unittest.mock import patch

import numpy as np

from tetris_ai import native_search as native
from tetris_ai.bag_search import PublicBagTracker
from tetris_ai.mcts_search import Node, Search, choose, distinct_roots
from tetris_ai.multiplayer import VersusBoard, Packet
from tetris_ai.rules import PROFILES


class Evaluator:
    observation_version=4
    def batch_predict(self,states,device):
        return [float(s[1][7]*.2-s[1][9]*.3-s[1][11]*.01) for s in states]


def group(board,action):
    pos,rot,hold,last=action
    piece=(board.held_piece if board.held_piece!=-1 else board.queue[0]) if hold else board.current_piece
    return hold,piece,native.landing_key(piece,pos,rot,last)


class V12Tests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(native.configure_full,native._full_mode=='1')
        native.configure_full(False)
        self.addCleanup(native.configure_packed,native._packed_mode=='1')
        self.addCleanup(native.configure_arena,native._arena_mode=='1')
        native.configure_packed(False);native.configure_arena(False)
        self.addCleanup(native.configure_v13,native._v13_features)
        native.configure_v13(())
        for name in ('_mode','_engine','_movegen','_exact_kernels'):
            self.addCleanup(setattr,native,name,getattr(native,name))
        self.addCleanup(native.configure_v12,native._v12_features,native.mcts_precision())
        self.addCleanup(native.clear_geometry_cache)
        self.addCleanup(native.clear_move_cache)
        try:native.set_backend('native')
        except RuntimeError as e:self.skipTest(str(e))
        native.set_engine('fast')
        native.configure_v12(native.V12_FEATURES,'fp32')
        native.clear_geometry_cache()
        native.clear_move_cache()

    def test_pathless_matches_legal_landing_metadata(self):
        for piece in range(7):
            for layout in range(3):
                b=VersusBoard(seed=8)
                b.current_piece=piece
                if layout:
                    for y in range(13 if layout==2 else 17,22):
                        b.board[y]=[int(x not in (3,4,5) and (x+y)%5!=0) for x in range(10)]
                    b.board[19][4]=1
                for depth in (0,2,20):
                    b.MAX_DEPTH=depth
                    for fn in (native.enumerate_placements,native.enumerate_restricted):
                        full=fn(b)
                        bare=fn(b,with_paths=False)
                        self.assertIsNotNone(full)
                        self.assertEqual([p[:3] for p in full],[p[:3] for p in bare])
                        self.assertTrue(all(p[3] is None for p in bare))
                        self.assertTrue(all(p[3] and p[3][-1]==' ' for p in full))

    def test_dedup_preserves_geometry_hold_spin_and_candidate_features(self):
        rng=random.Random(76861)
        for version in (4,5):
            b=VersusBoard(seed=43,observation_version=version,recovery_weight=1.)
            for turn in range(10):
                for restricted in (False,True):
                    old=b.get_next_states(allow_soft_drop=not restricted)
                    new=b.get_next_states(allow_soft_drop=not restricted,search_only=True)
                    self.assertTrue(set(new)<=set(old))
                    self.assertEqual({group(b,a) for a in old},{group(b,a) for a in new})
                    self.assertEqual(len(new),len({group(b,a) for a in new}))
                    self.assertTrue(all(seq is None for _,seq in new.values()))
                    for a,(obs,_) in new.items():
                        for x,y in zip(obs,old[a][0]):np.testing.assert_array_equal(x,y)
                    self.assertTrue(all(seq for _,seq in old.values()))
                if not old:break
                action=rng.choice(list(old))
                b.play_moves(action,mode='realistic',move_seq=old[action][1])
                b.clock+=1/b.placement_rate
                if turn%3==0:b.enqueue(3)
                b.resolve_garbage(rng)
                if b.game_over:break

    def test_pathless_child_matches_witness_replay(self):
        rng=random.Random(76862)
        for version in (4,5):
            for rules in PROFILES.values():
                b=VersusBoard(seed=43,rules=rules,observation_version=version)
                b.pending=[Packet(4,0.),Packet(2,5.)]
                for turn in range(4):
                    full=b.get_next_states()
                    bare=b.get_next_states(search_only=True)
                    if not bare:break
                    items=list(bare.items())
                    selected=rng.sample(range(len(items)),min(6,len(items)))
                    engine=Search(Evaluator(),'cpu',.15,.8,2.,.5,None,256)
                    for i in selected:
                        a=items[i][0]
                        # Root/reference route replays the full path; internal
                        # route takes the same grounded landing directly.
                        expected=engine.child(Node(copy.deepcopy(b),17),i,(a,full[a]))
                        actual=engine.child(Node(copy.deepcopy(b),17,entries=items),i)
                        self.assertIsNotNone(expected.node)
                        self.assertIsNotNone(actual.node)
                        self.assertEqual(actual.reward,expected.reward)
                        self.assertEqual(actual.node.rng_state,expected.node.rng_state)
                        self.assertEqual(pickle.dumps(actual.node.board),pickle.dumps(expected.node.board))
                    action=rng.choice(list(full))
                    b.play_moves(action,mode='realistic',move_seq=full[action][1])
                    b.clock+=1/b.placement_rate;b.resolve_garbage(rng)
                    if b.game_over:break

    def test_cache_independent_of_queue_and_order_and_context(self):
        a=VersusBoard(seed=4,observation_version=5,recovery_weight=1.)
        b=copy.deepcopy(a)
        b.queue=list(reversed(a.queue));b.combo=4;b.pending=[Packet(7,0.)]
        placements=native.enumerate_placements(a)
        native.clear_geometry_cache()
        x=native.candidate_geometry(a,placements)
        y=native.candidate_geometry(b,list(reversed(placements)))
        self.assertEqual(native.geometry_cache_info().hits,1)
        for left,right in zip(x,y):np.testing.assert_array_equal(left,right[::-1])
        # Context must still be recomputed for the differing queue and garbage.
        aa=a.get_next_states(include_hold=False);bb=b.get_next_states(include_hold=False)
        key=next(iter(aa))
        self.assertFalse(np.array_equal(aa[key][0][1],bb[key][0][1]))
        # Exposed candidate tensors cannot modify the cached geometry.
        before=aa[key][0][0].copy()
        aa[key][0][0][:]=1
        np.testing.assert_array_equal(a.get_next_states(include_hold=False)[key][0][0],before)

    def test_distinct_roots_keep_best_q_and_budget(self):
        b=VersusBoard(seed=43)
        entries=list(b.get_next_states().items())
        q=np.arange(len(entries),dtype=float)
        roots,_=distinct_roots(b,entries,q,4)
        keys=[group(b,entries[i][0]) for i in roots]
        self.assertEqual(len(roots),4)
        self.assertEqual(len(set(keys)),4)
        for i,key in zip(roots,keys):
            self.assertEqual(q[i],max(q[j] for j,(a,_) in enumerate(entries) if group(b,a)==key))
        tracker=PublicBagTracker(b.current_piece,b.queue)
        before=pickle.dumps(b)
        index,report=choose(b,entries,Evaluator(),tracker,depth=3,root_width=4,
                            scenarios=2,simulations=4,batch_size=256,seed=19)
        self.assertEqual(report['completed_rollouts'],32)
        self.assertGreater(report['pathless_candidates'],0)
        self.assertEqual(pickle.dumps(b),before)
        self.assertTrue(entries[index][1][1])

    def test_fp16_requires_cuda(self):
        native.configure_v12(precision='fp16')
        with self.assertRaisesRegex(ValueError,'CUDA'):
            Search(Evaluator(),'cpu',.15,.8,2.,.5,None,256)


if __name__=='__main__':unittest.main()
