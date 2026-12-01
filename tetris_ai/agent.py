"""Shared one-step replay and exploration schedule for the CNN learner."""
import torch

from .memory_buffer import PrioritizedReplayBuffer
from .model import DuelingDQNModel


class DQNAgent:
    """Common state for DDQNAgent; candidate targets are implemented there."""

    def __init__(self, mem_size=100000, discount=.95,
                 epsilon_val=((0, 1), (500000, .2), (2500000, .05), (5000000, .02)),
                 model=None, replay_start_size=None, device=None, memory_n_step=1):
        if memory_n_step != 1:
            raise ValueError("Candidate Double DQN uses one-step replay")
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.memory = PrioritizedReplayBuffer(capacity=mem_size)
        self.discount = discount
        self.epsilon_val = epsilon_val
        self.replay_start_size = replay_start_size or mem_size / 2
        self.model = (DuelingDQNModel() if model is None else model).to(self.device)
        self.step = 0
        self._step_epsilon()

    def add_to_memory(self, state, next_state, reward, done):
        # Keep the historical five-field transition format for checkpoint replay.
        self.memory.add((state, next_state, 0.0 + reward, done, 1),
                        priority=self.memory.max_priority)

    def increment_step(self):
        self.step += 1
        self._step_epsilon()

    def _step_epsilon(self):
        self.epsilon = self.epsilon_val[-1][1]
        for (start, value), (end, next_value) in zip(self.epsilon_val, self.epsilon_val[1:]):
            if self.step < end:
                fraction = max(0, (self.step - start) / (end - start))
                self.epsilon = value + fraction * (next_value - value)
                break
