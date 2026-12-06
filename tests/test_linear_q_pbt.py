import unittest

import numpy as np
import torch

from tetris_ai.linear_policy import PRESETS
from tetris_ai.linear_q import LinearQAgent
from tetris_ai.linear_q_pbt import INITIAL_RATE, RATES, allocation


class LinearQPBTTests(unittest.TestCase):
    def test_allocation_gives_three_two_one_descendants_and_mutates_rates(self):
        champions = [
            {"name": name, "rate": INITIAL_RATE}
            for name in ("first", "second", "third")
        ]
        branches = allocation(champions)
        self.assertEqual([sum(item["rank"] == rank for item in branches)
                          for rank in (1, 2, 3)], [3, 2, 1])
        self.assertEqual([item["rate"] for item in branches],
                         [INITIAL_RATE, RATES[0], RATES[2],
                          INITIAL_RATE, RATES[0], INITIAL_RATE])
        next_round = allocation(champions, generation=1)
        self.assertEqual(next_round[1]["rate"], RATES[2])

    def test_copy_transfers_learner_state_but_retains_recipient_rng(self):
        donor = LinearQAgent(PRESETS["balanced"], 1e-4, replay_capacity=8,
                             warmup=1, batch_size=1, target_update_every=2, seed=10)
        recipient = LinearQAgent(PRESETS["aggressive"], 3e-4, replay_capacity=8,
                                 warmup=1, batch_size=1, target_update_every=2, seed=20)
        candidate = (None, np.zeros(23, dtype=np.float32), None)
        donor.remember(candidate, [], 1., True)
        donor.train()
        donor_state = donor.learner_state()
        recipient_rng = recipient.rng.bit_generator.state.copy()
        recipient.copy_learning_state_from(donor, 1e-3)

        torch.testing.assert_close(recipient.model.weight, donor.model.weight)
        torch.testing.assert_close(recipient.target_model.weight, donor.target_model.weight)
        self.assertEqual(len(recipient.memory), 1)
        self.assertEqual(recipient.optimizer.param_groups[0]["lr"], 1e-3)
        self.assertEqual(recipient.rng.bit_generator.state, recipient_rng)
        self.assertEqual(donor.learner_state()["step"], donor_state["step"])
        donor_optimizer = donor.optimizer.state_dict()["state"]
        recipient_optimizer = recipient.optimizer.state_dict()["state"]
        self.assertEqual(donor_optimizer.keys(), recipient_optimizer.keys())
        for key in donor_optimizer:
            for name in ("exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(
                    donor_optimizer[key][name], recipient_optimizer[key][name])

    def test_copy_rejects_misaligned_target_sync_phase(self):
        donor = LinearQAgent(PRESETS["balanced"], 1e-4, replay_capacity=8,
                             warmup=1, batch_size=1, target_update_every=4)
        recipient = LinearQAgent(PRESETS["aggressive"], 1e-4, replay_capacity=8,
                                 warmup=1, batch_size=1, target_update_every=4)
        recipient.step = 1
        with self.assertRaises(ValueError):
            recipient.copy_learning_state_from(donor, 3e-4)


if __name__ == "__main__":
    unittest.main()
