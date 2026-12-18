import copy
import unittest
from unittest.mock import patch

import numpy as np

from tetris_ai.multiplayer import VersusBoard


class RestrictedPlacementTests(unittest.TestCase):
    def test_all_rotations_and_realistic_replay_without_soft_drop(self):
        for piece in range(7):
            board=VersusBoard(seed=123,observation_version=4)
            board.current_piece=piece
            board.current_pos=[3,2]
            candidates=board.get_next_states(include_hold=False,allow_soft_drop=False)
            self.assertTrue(candidates)
            self.assertEqual({a[1] for a in candidates},
                             {0} if piece==6 else {0,90,180,270})
            for action,(state,sequence) in candidates.items():
                self.assertNotIn('s',sequence)
                self.assertEqual(sequence[-1],' ')
                replay=copy.deepcopy(board)
                replay.play_moves(action,mode='realistic',move_seq=sequence)
                np.testing.assert_array_equal(state[0],replay.board[2:])

    def test_hold_search_and_native_backend_bypass(self):
        board=VersusBoard(seed=17)
        board.current_piece=6
        board.held_piece=1
        with patch('tetris_ai.env.native_search.enumerate_placements') as native:
            candidates=board.get_next_states(allow_soft_drop=False)
        native.assert_not_called()
        self.assertEqual({a[1] for a in candidates if a[2]}, {0,90,180,270})
        self.assertTrue(all('s' not in v[1] for v in candidates.values()))

    def test_explicit_default_matches_implicit_default(self):
        board=VersusBoard(seed=9)
        before=board.get_next_states()
        after=board.get_next_states(allow_soft_drop=True)
        self.assertEqual(list(before),list(after))
        for action,(state,sequence) in before.items():
            self.assertEqual(sequence,after[action][1])
            for a,b in zip(state,after[action][0]):
                np.testing.assert_array_equal(a,b)


if __name__=='__main__':
    unittest.main()
