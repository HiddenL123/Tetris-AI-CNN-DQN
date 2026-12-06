import unittest

import numpy as np
import torch

from tetris_ai.linear_policy import LinearPolicy, PRESETS
from tetris_ai.linear_q import (
    LinearQAgent,
    LinearQModel,
    parameters_from_heuristic,
    placement_features,
)
from tetris_ai.multiplayer import BattleMatch


class LinearQTests(unittest.TestCase):
    def test_preset_parameters_reproduce_existing_heuristic_scores(self):
        env = BattleMatch("balanced", "balanced", seed=29, max_pieces=3)
        candidates = env.get_next_states()
        states = [value[0] for value in candidates.values()]
        for weights in PRESETS.values():
            expected = LinearPolicy(weights).batch_predict(states)
            actual = LinearQModel(parameters_from_heuristic(weights)).batch_predict(states)
            np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)

    def test_projection_ignores_opponent_only_summaries(self):
        env = BattleMatch("balanced", "balanced", seed=31, max_pieces=3)
        state = next(iter(env.get_next_states().values()))[0]
        changed_scalars = state[1].copy()
        changed_scalars[20:23] += 1000
        changed_state = (state[0], changed_scalars, state[2])
        np.testing.assert_array_equal(
            placement_features([state]), placement_features([changed_state]))

    def test_double_q_target_and_terminal_mask(self):
        agent = LinearQAgent(PRESETS["balanced"], 1e-4, replay_capacity=4,
                             warmup=1, batch_size=1, discount=.5)
        with torch.no_grad():
            agent.model.weight.copy_(torch.tensor([1., 0., 0., 0., 0.]))
            agent.target_model.weight.copy_(torch.tensor([3., 0., 0., 0., 0.]))
        batch = [
            (np.array([.5, 0, 0, 0, 0], np.float32),
             np.array([[2, 0, 0, 0, 0], [1, 0, 0, 0, 0]], np.float32),
             1., False, 1),
            (np.array([.5, 0, 0, 0, 0], np.float32),
             np.array([[2, 0, 0, 0, 0]], np.float32),
             -10., True, 1),
        ]
        targets = agent.replay_targets(batch).flatten().cpu().numpy()
        np.testing.assert_allclose(targets, [4., -10.])

    def test_updates_are_finite_and_target_syncs_on_interval(self):
        agent = LinearQAgent(PRESETS["balanced"], 1e-4, replay_capacity=8,
                             warmup=1, batch_size=2, target_update_every=2, seed=7)
        env = BattleMatch("balanced", "balanced", seed=37, max_pieces=4)
        candidates = env.get_next_states()
        entries = list(candidates.values())
        agent.remember(entries[0][0], [], 1., True)
        agent.remember(entries[1][0], [], -1., True)
        agent.train()
        self.assertTrue(torch.isfinite(agent.model.weight).all())
        self.assertEqual(agent.update_count, 1)
        agent.increment_step()
        self.assertFalse(torch.equal(agent.model.weight, agent.target_model.weight))
        agent.increment_step()
        torch.testing.assert_close(agent.model.weight, agent.target_model.weight)


if __name__ == "__main__":
    unittest.main()
