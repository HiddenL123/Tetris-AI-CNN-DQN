import copy
import random
import unittest
from unittest.mock import patch

import numpy as np

from reference_search import reference_search
from tetris_ai.env import intEnv
from tetris_ai import native_search
from tetris_ai.multiplayer import BattleMatch, VersusBoard, heuristic_choice
from tetris_ai.tetris import TETROMINOS


class SearchOptimizationTests(unittest.TestCase):
    def setUp(self):
        for key in ('_engine','_movegen','_exact_kernels'):
            self.addCleanup(setattr,native_search,key,getattr(native_search,key))
        native_search.set_engine('reference')

    def test_collision_tables_match_engine(self):
        board = VersusBoard(seed=17)
        rng = random.Random(19)
        for layout in range(3):
            if layout:
                board.board = [[int(rng.random() < .18) for _ in range(10)] for _ in range(22)]
            for piece_id, rotations in TETROMINOS.items():
                valid = board._valid_origins(piece_id)
                for rotation, piece in rotations.items():
                    for y in range(-4, 25):
                        for x in range(-4, 13):
                            self.assertEqual((x, y) in valid[rotation],
                                             board.is_valid_position(piece, (x, y)),
                                             (layout, piece_id, rotation, x, y))

    def assert_same_candidates(self, board):
        before = copy.deepcopy(board.__dict__)
        global_rng = random.getstate()
        actual = board.get_next_states()
        with patch.object(intEnv, 'get_next_states', reference_search):
            expected = board.get_next_states()
        self.assertEqual(list(actual), list(expected))
        for action in actual:
            state, sequence = actual[action]
            expected_state, expected_sequence = expected[action]
            self.assertEqual(sequence, expected_sequence, action)
            for left, right in zip(state, expected_state):
                np.testing.assert_array_equal(left, right)
        self.assertEqual(board.board, before['board'])
        self.assertEqual(board.queue, before['queue'])
        self.assertEqual(board.piece_rng.getstate(), before['piece_rng'].getstate())
        self.assertEqual(random.getstate(), global_rng)
        self.assertNotIn('_candidate_context', board.__dict__)
        return actual

    def test_order_features_and_paths_match_legacy_search(self):
        rng = random.Random(23)
        for version in (4, 5):
            env = BattleMatch(seed=42, vary=True, recovery_probability=.5,
                              recovery_weight=1., observation_version=version, max_pieces=40)
            for turn in range(32):
                # Exercise empty hold, occupied hold, bag refill and garbage.
                candidates = self.assert_same_candidates(env.player)
                action, (_, seq) = (heuristic_choice(candidates) if turn % 3
                                    else rng.choice(list(candidates.items())))
                _, done = env.step(action, seq)
                if done:
                    env.reset()

    def test_spin_paths_and_depth_boundary_match(self):
        board = VersusBoard(seed=17, observation_version=5)
        board.current_piece = 1
        board.board[-1] = [1] * 10
        board.board[-1][4] = 0
        board.board[19][3] = 1
        for depth in (0, 1, 3, 20):
            board.MAX_DEPTH = depth
            self.assert_same_candidates(board)


if __name__ == '__main__':
    unittest.main()
