import copy
import unittest
from unittest.mock import patch

import numpy as np

from tetris_ai import native_search
from tetris_ai.multiplayer import Packet, VersusBoard


class NativeSearchTests(unittest.TestCase):
    def setUp(self):
        for key in ('_engine','_movegen','_exact_kernels'):
            self.addCleanup(setattr,native_search,key,getattr(native_search,key))
        native_search.set_engine('reference')
        self.previous = native_search._mode
        self.addCleanup(native_search.set_backend, self.previous)

    def require_native(self):
        try:
            native_search.set_backend('native')
        except RuntimeError as error:
            self.skipTest(str(error))

    def compare(self, board):
        before = copy.deepcopy(board.__dict__)
        native_search.set_backend('python')
        expected = board.get_next_states()
        native_search.set_backend('native')
        # Ensure this fixture actually takes the native path, not the fallback.
        self.assertIsNotNone(native_search.enumerate_placements(board))
        actual = board.get_next_states()
        self.assertEqual(list(expected), list(actual))
        for action, (state, sequence) in actual.items():
            self.assertEqual(sequence, expected[action][1], action)
            for a, b in zip(state, expected[action][0]):
                np.testing.assert_array_equal(a, b)
        self.assertEqual(board.board, before['board'])
        self.assertEqual(board.queue, before['queue'])
        self.assertEqual(board.piece_rng.getstate(), before['piece_rng'].getstate())
        return len(actual)

    def test_all_pieces_rotations_and_occupied_hold(self):
        self.require_native()
        checked = 0
        for version in (4, 5):
            for layout in range(2):
                board = VersusBoard(seed=123, observation_version=version, recovery_weight=1.)
                if layout:
                    for y in range(16, 22):
                        board.board[y] = [int(x not in (3, 4)) for x in range(10)]
                    board.held_piece = 1
                    board.combo, board.back_to_back = 3, 2
                    board.pending = [Packet(4, 1.), Packet(7, 3.)]
                for piece in range(7):
                    for rotation in (0, 90, 180, 270):
                        board.current_piece, board.current_rotation = piece, rotation
                        checked += self.compare(board)
        self.assertGreater(checked, 1000)

    def test_wall_origins_and_depth_limits(self):
        self.require_native()
        board = VersusBoard(seed=7, observation_version=5)
        board.hold_used = True
        board.current_piece, board.current_rotation = 0, 90
        # Vertical I origin can be negative while its occupied cells are in bounds.
        board.current_pos = [-2, 0]
        for limit in (0, 1, 3, 20, 64):
            board.MAX_DEPTH = limit
            self.compare(board)

    def test_missing_library_fallback_and_explicit_error(self):
        with patch.object(native_search, '_loaded', True), \
                patch.object(native_search, '_library', None), \
                patch.object(native_search, '_load_error', 'test: unavailable'):
            native_search.set_backend('auto')
            self.assertEqual(native_search.backend(), 'python')
            with self.assertRaisesRegex(RuntimeError, 'unavailable'):
                native_search.set_backend('native')
        with self.assertRaises(ValueError):
            native_search.set_backend('invalid')


if __name__ == '__main__':
    unittest.main()
