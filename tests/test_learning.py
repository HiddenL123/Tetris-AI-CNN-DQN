import copy
import unittest
import numpy as np
from tetris_ai.learning import board_health, recoverability_potential, potential_reward, UpdateMetrics
from tetris_ai.multiplayer import BattleMatch, heuristic_choice

class LearningTests(unittest.TestCase):
    def test_visible_height_matches_column_scan(self):
        from tetris_ai.packed_board import PackedBoard
        board = BattleMatch(seed=14).player
        for y in (None, 0, 1, 2, 12, 21):
            rows = [[0] * 10 for _ in range(22)]
            if y is not None:
                rows[y][7] = 1
            expected = board._height(rows[board.hidden_rows:])[1]
            for layout in (rows, PackedBoard.from_dense(rows)):
                board.board = layout
                self.assertEqual(board.visible_height(), expected)

    def test_holes_penalized_without_flat_board_requirement(self):
        clean=np.zeros((20,10),dtype=np.uint8)
        clean[-8:,:3]=1
        self.assertEqual(recoverability_potential(clean),0.)
        buried=clean.copy();buried[-2,1]=0
        self.assertLess(recoverability_potential(buried),0.)
        self.assertEqual(board_health(buried)["holes"],1)
        self.assertLess(potential_reward(0.,recoverability_potential(buried)),0.)
        self.assertGreater(potential_reward(recoverability_potential(buried),0.),0.)

    def test_terminal_correction_preserves_discounted_return(self):
        # Both paths start at the same state and terminate after three actions.
        # An excursion into a worse board cannot farm extra discounted reward.
        for potentials in ([0.,-1.,-2.,-3.], [0.,-2.,-.5,0.]):
            rewards=[potential_reward(potentials[i],potentials[i+1],.99,i==2) for i in range(3)]
            self.assertAlmostEqual(sum(.99**i*r for i,r in enumerate(rewards)),0.)
        self.assertEqual(potential_reward(-2.,-4.,terminal=True),2.)
        self.assertLess(-10.+potential_reward(-4.,-4.,terminal=True),0.)

    def test_metrics_do_not_fabricate_zero_updates(self):
        metrics=UpdateMetrics()
        self.assertEqual(metrics.drain(),{"updates":0})
        metrics.add(q=2.,td_error=3.,loss=4.)
        # Simulate several non-optimizer steps: no add call.
        metrics.add(q=4.,td_error=1.,loss=2.)
        self.assertEqual(metrics.drain(),{"updates":2,"q":3.,"td_error":2.,"loss":3.})
        self.assertEqual(metrics.drain(),{"updates":0})
        with self.assertRaises(FloatingPointError):metrics.add(loss=float('nan'))

    def test_recovery_start_is_seeded_reachable_and_observable(self):
        a=BattleMatch(seed=123,recovery_probability=1.,recovery_weight=1.)
        b=BattleMatch(seed=123,recovery_probability=1.,recovery_weight=1.)
        self.assertTrue(a.recovery_start)
        self.assertIn(a.initial_garbage,[2,3,4])
        self.assertEqual(a.player.board,b.player.board)
        self.assertEqual(a.player.queue,b.player.queue)
        self.assertEqual(a.player.received,0) # Initial condition, not match damage.
        self.assertFalse(a.player.game_over)
        states=a.get_next_states()
        phi=recoverability_potential(a.player.board[2:])
        self.assertTrue(all(abs(v[0][1][-1]-phi)<1e-6 for v in states.values()))
        normal=BattleMatch(seed=123)
        self.assertFalse(normal.recovery_start)
        self.assertFalse(any(any(row) for row in normal.player.board))

    def test_shaping_changes_reward_not_game_dynamics(self):
        a=BattleMatch(seed=2,max_pieces=2,recovery_weight=1.)
        b=copy.deepcopy(a);b.recovery_weight=0.;b.player.recovery_weight=0.
        while not a.outcome:
            entries=list(a.get_next_states().items())
            action,(_,seq)=max(entries,key=lambda e:e[1][0][1][9])
            before=recoverability_potential(a.player.board[2:])
            shaped,done=a.step(action,seq)
            plain,_=b.step(action,seq)
            self.assertEqual(a.player.board,b.player.board)
            self.assertEqual(a.enemy.board,b.enemy.board)
            self.assertEqual(a.outcome,b.outcome)
            after=recoverability_potential(a.player.board[2:])
            self.assertAlmostEqual(shaped-plain,potential_reward(before,after,terminal=done))

    def test_guided_recovery_produces_clear_experience(self):
        match=BattleMatch(profile="balanced",opponent="defensive",seed=123,
                          recovery_probability=1.,recovery_weight=1.,max_pieces=32)
        while not match.outcome:
            action,(_,seq)=heuristic_choice(match.get_next_states(),"defensive")
            match.step(action,seq)
        self.assertGreater(match.player.lines_cleared,0)
        self.assertGreater(match.player.generated,0)

if __name__=="__main__":unittest.main()
