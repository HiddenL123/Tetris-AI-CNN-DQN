"""Fixed-work equivalence of C++ kernels against original Python geometry/replay."""
import copy
import pickle
import random
import unittest
from unittest.mock import patch
import numpy as np
from tetris_ai import native_search
from tetris_ai.multiplayer import VersusBoard,Packet
from tetris_ai.rules import PROFILES
from tetris_ai.bag_search import PublicBagTracker
from tetris_ai.mcts_search import choose


def compare_entries(test,a,b):
    test.assertEqual(list(a),list(b))
    for key,(state,path) in a.items():
        other,other_path=b[key]
        test.assertEqual(path,other_path)
        for x,y in zip(state,other):
            test.assertEqual(x.dtype,y.dtype)
            np.testing.assert_array_equal(x,y)


class Evaluator:
    observation_version=4
    def batch_predict(self,states,device):
        return [float(s[1][7]*.2-s[1][9]*.3-s[1][11]*.01) for s in states]


class NativeExactTests(unittest.TestCase):
    def setUp(self):
        for key in ('_engine','_movegen','_exact_kernels'):
            self.addCleanup(setattr,native_search,key,getattr(native_search,key))
        native_search.set_engine('reference')
        mode=native_search._mode
        exact=native_search._exact_kernels
        self.addCleanup(native_search.set_backend,mode)
        self.addCleanup(setattr,native_search,'_exact_kernels',exact)
        try:native_search.set_backend('native')
        except RuntimeError as error:self.skipTest(str(error))
        native_search.set_exact_kernels(False)

    def check_board(self,board,rng):
        native_search.set_exact_kernels(False)
        before=pickle.dumps(board)
        reference=board.get_next_states()
        native_search.set_exact_kernels(True)
        placements=native_search.enumerate_placements(board)
        self.assertIsNotNone(placements)
        self.assertIsNotNone(native_search.candidate_geometry(board,placements))
        with patch.object(native_search,'candidate_geometry',wraps=native_search.candidate_geometry) as call:
            actual=board.get_next_states()
            self.assertGreater(call.call_count,0)
        compare_entries(self,reference,actual)
        self.assertEqual(pickle.dumps(board),before)
        if not actual:return
        # Include hold, rotations, long tucks, and otherwise varied legal paths.
        keys=list(actual)
        selected=list(dict.fromkeys([keys[0],keys[-1],max(keys,key=lambda k:len(actual[k][1])),
                                     *rng.sample(keys,min(5,len(keys)))]))
        for key in selected:
            a,b=copy.deepcopy(board),copy.deepcopy(board)
            seq=actual[key][1]
            native_search.set_exact_kernels(False)
            result_a=a.play_moves(key,mode='realistic',move_seq=seq)
            ra=random.Random(42);a.clock+=1/a.placement_rate;a.resolve_garbage(ra)
            native_search.set_exact_kernels(True)
            result_b=b.play_moves(key,mode='realistic',move_seq=seq)
            rb=random.Random(42);b.clock+=1/b.placement_rate;b.resolve_garbage(rb)
            self.assertEqual(result_a,result_b)
            self.assertEqual(ra.getstate(),rb.getstate())
            self.assertEqual(pickle.dumps(a),pickle.dumps(b))

    def test_reachable_boards_all_profiles_versions(self):
        rng=random.Random(76421)
        for version in (4,5):
            for rule in PROFILES.values():
                b=VersusBoard(seed=31,rules=rule,recovery_weight=1.,observation_version=version)
                for turn in range(8):
                    self.check_board(b,rng)
                    entries=b.get_next_states()
                    if not entries:break
                    key=rng.choice(list(entries))
                    b.play_moves(key,mode='realistic',move_seq=entries[key][1])
                    b.clock+=1/b.placement_rate
                    if turn in (1,4):b.pending.append(Packet(3,b.clock))
                    b.resolve_garbage(rng)
                    if b.game_over:break

    def test_spin_and_line_clear_geometry(self):
        rng=random.Random(61)
        for version in (4,5):
            for piece in range(7):
                b=VersusBoard(seed=123,recovery_weight=1.,observation_version=version)
                for y in range(16,22):b.board[y]=[int(x not in (3,4)) for x in range(10)]
                b.current_piece=piece;b.held_piece=1;b.combo=3;b.back_to_back=2
                b.pending=[Packet(4,1.),Packet(7,3.)]
                self.check_board(b,rng)

    def test_fixed_rollout_parity(self):
        b=VersusBoard(seed=31,recovery_weight=1.)
        tracker=PublicBagTracker(b.current_piece,b.queue)
        results=[]
        for enabled in (False,True):
            native_search.set_exact_kernels(enabled)
            entries=list(b.get_next_states().items())
            chosen,report=choose(b,entries,Evaluator(),tracker,depth=7,root_width=4,scenarios=2,
                                 simulations=4,batch_size=256,seed=42)
            for k in ('elapsed_ms','candidate_ms','inference_ms','simulation_ms','cache_ms'):report.pop(k)
            results.append((chosen,report))
        self.assertEqual(*results)


if __name__=='__main__':unittest.main()
