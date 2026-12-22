"""Packed search state and C++ statistics arena parity tests."""
import copy
import pickle
import random
import unittest

import numpy as np

from tetris_ai import native_search as native
from tetris_ai.bag_search import PublicBagTracker, sampled_board
from tetris_ai.learning import recoverability_potential
from tetris_ai.mcts_search import Edge, Node, Search, choose
from tetris_ai.multiplayer import VersusBoard, Packet
from tetris_ai.packed_board import PackedBoard
from tetris_ai.rules import PROFILES


class Evaluator:
    observation_version=4
    def batch_predict(self,states,device):
        return [float(s[1][7]*.2-s[1][9]*.3-s[1][11]*.01) for s in states]


class PackedBoardTests(unittest.TestCase):
    def test_roundtrip_immutable_rows(self):
        rng=np.random.default_rng(43)
        for height in (4,22,60):
            board=rng.integers(0,2,(height,10),dtype=np.uint8)
            packed=PackedBoard.from_dense(board)
            self.assertEqual(len(packed.data),height*2)
            np.testing.assert_array_equal(board,np.asarray(packed))
            self.assertIs(copy.deepcopy(packed),packed)
            self.assertIs(copy.copy(packed),packed)
            np.testing.assert_array_equal(np.asarray(pickle.loads(pickle.dumps(packed))),board)
            with self.assertRaises(ValueError):packed.rows[0]=0
            with self.assertRaises(ValueError):packed.rows.flags.writeable=True
            with self.assertRaises(ValueError):PackedBoard.from_rows(np.full(height,1024))
            np.testing.assert_array_equal(packed[2:],board[2:])
            row=packed[0];row[0]^=1
            np.testing.assert_array_equal(np.asarray(packed),board)


class NativeStateTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(native.configure_full,native._full_mode=='1')
        native.configure_full(False)
        for name in ('_mode','_engine','_movegen','_exact_kernels'):
            self.addCleanup(setattr,native,name,getattr(native,name))
        self.addCleanup(native.configure_v12,native._v12_features,native.mcts_precision())
        self.addCleanup(native.configure_v13,native._v13_features)
        self.addCleanup(native.configure_packed,native._packed_mode=='1')
        self.addCleanup(native.configure_arena,native._arena_mode=='1')
        self.addCleanup(native.clear_geometry_cache);self.addCleanup(native.clear_move_cache)
        try:native.set_backend('native')
        except RuntimeError as e:self.skipTest(str(e))
        native.set_engine('fast')
        native.configure_v12(native.V12_FEATURES,'fp32')
        native.configure_v13(native.V13_FEATURES)
        native.configure_packed(True);native.configure_arena(True)
        native.clear_geometry_cache();native.clear_move_cache()

    def test_candidate_and_transition_parity(self):
        rng=random.Random(76881)
        for version in (4,5):
            for rules in PROFILES.values():
                live=VersusBoard(seed=43,rules=rules,observation_version=version,recovery_weight=1.)
                for turn in range(8):
                    a=copy.deepcopy(live)
                    b=copy.deepcopy(live);b.board=PackedBoard.from_dense(b.board)
                    before=b.board
                    self.assertIs(b.clone_for_search().board,b.board)
                    self.assertEqual(native.packed_potential(b.board,b.hidden_rows),
                                     recoverability_potential(a.board[a.hidden_rows:]))
                    for allow in (True,False):
                        for pathless in (False,True):
                            aa=a.get_next_states(allow_soft_drop=allow,search_only=pathless)
                            bb=b.get_next_states(allow_soft_drop=allow,search_only=pathless)
                            self.assertEqual(list(aa),list(bb))
                            for key in aa:
                                self.assertEqual(aa[key][1],bb[key][1])
                                for x,y in zip(aa[key][0],bb[key][0]):
                                    np.testing.assert_array_equal(x,y)
                    self.assertIs(b.board,before)
                    full=a.get_next_states()
                    if not full:break
                    for action in rng.sample(list(full),min(5,len(full))):
                        x,y=copy.deepcopy(a),copy.deepcopy(b)
                        seq=full[action][1]
                        self.assertEqual(x.play_moves(action,mode='realistic',move_seq=seq),
                                         y.play_moves(action,mode='realistic',move_seq=seq))
                        self.assertIsInstance(y.board,PackedBoard)
                        x.clock+=1/x.placement_rate;y.clock+=1/y.placement_rate
                        # Exercise cancellation, blocking, random insertion and topout.
                        for t in (x,y):t.pending=[Packet(4,0.),Packet(3,10.)]
                        self.assertEqual(native.search_garbage(x,91),native.search_garbage(y,91))
                        self.assertIsInstance(y.board,PackedBoard)
                        y.board=np.asarray(y.board).tolist()
                        self.assertEqual(pickle.dumps(x),pickle.dumps(y))
                    action=rng.choice(list(full))
                    live.play_moves(action,mode='realistic',move_seq=full[action][1])
                    live.clock+=1/live.placement_rate
                    if turn%3==0:live.enqueue(3)
                    live.resolve_garbage(rng)
                    if live.game_over:break

    def test_native_arena_selection_and_backup(self):
        arena=native.NativeArena(1)
        self.addCleanup(arena.close)
        parent,child=arena.node(),arena.node()
        a=arena.edge(parent,1,.25);b=arena.edge(child,0,-.1)
        order=np.array([1,0,2],np.int32)
        q=np.array([.3,.5,.1],np.float64);prior=np.array([.3,.6,.1],np.float64)
        self.assertEqual(arena.select(parent,order,q,prior,0.,.8,2.,.5),1)
        value=arena.backup([a,b],.7,.99)
        expected_b=-.1+.99*.7;expected_a=.25+.99*expected_b
        self.assertAlmostEqual(value,expected_a)
        self.assertEqual(arena.edge_stats(a)[0],1)
        self.assertAlmostEqual(arena.edge_stats(a)[1],expected_a)
        self.assertEqual(arena.edge_stats(b)[0],1)
        self.assertAlmostEqual(arena.edge_stats(b)[1],expected_b)
        # Arena growth cannot invalidate previous IDs.
        for _ in range(100):arena.node()
        self.assertAlmostEqual(arena.edge_stats(a)[1],expected_a)

    def test_full_search_parity_and_coverage(self):
        b=VersusBoard(seed=43)
        b.pending=[Packet(3,2.)]
        tracker=PublicBagTracker(b.current_piece,b.queue)
        entries=list(b.get_next_states().items())
        before=pickle.dumps(b)
        opts=dict(depth=4,root_width=4,scenarios=2,simulations=4,batch_size=256,seed=19,measure_coverage=True)
        results=[]
        for packed,arena in ((False,False),(True,False),(False,True),(True,True)):
            native.configure_packed(packed);native.configure_arena(arena)
            native.clear_geometry_cache();native.clear_move_cache()
            index,info=choose(b,entries,Evaluator(),tracker,'cpu',**opts)
            self.assertEqual(info['completed_rollouts'],32)
            self.assertGreater(info['unique_boards'],0)
            self.assertLessEqual(info['unique_boards'],info['unique_public_states'])
            self.assertLessEqual(info['unique_public_states'],info['unique_sampled_states'])
            self.assertEqual(pickle.dumps(b),before)
            self.assertTrue(entries[index][1][1])
            results.append((index,info))
        for index,report in results[1:]:
            self.assertEqual(index,results[0][0])
            np.testing.assert_allclose(report['scores'],results[0][1]['scores'],rtol=1e-12,atol=1e-12)
            self.assertEqual(report['unique_sampled_states'],results[0][1]['unique_sampled_states'])

    def test_sampled_state_only(self):
        b=VersusBoard(seed=43)
        tracker=PublicBagTracker(b.current_piece,b.queue)
        s=sampled_board(b,tracker,25,10,packed=True)
        self.assertIsInstance(s.board,PackedBoard)
        self.assertIsInstance(b.board,list)
        np.testing.assert_array_equal(np.asarray(s.board),np.asarray(b.board))


if __name__=='__main__':unittest.main()
