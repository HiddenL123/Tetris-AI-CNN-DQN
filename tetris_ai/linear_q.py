"""Experimental one-step linear Double DQN over placement features."""
import copy

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .linear_policy import PRESETS
from .memory_buffer import PrioritizedReplayBuffer


FEATURE_SCALES = np.asarray([8., 100., 100., 200., 4.], dtype=np.float32)


def placement_features(states):
    """Project candidates to attack, board-health and clear features only."""
    if not states:
        return np.empty((0, 5), dtype=np.float32)
    scalars = np.asarray([state[1] for state in states], dtype=np.float32)
    if scalars.ndim != 2 or scalars.shape[1] < 12:
        raise ValueError("Candidate states must include the five placement features")
    if not np.isfinite(scalars[:, 7:12]).all():
        raise ValueError("Placement features must be finite")
    return np.column_stack((
        scalars[:, 7] / FEATURE_SCALES[0],
        -scalars[:, 9] / FEATURE_SCALES[1],
        -scalars[:, 10] / FEATURE_SCALES[2],
        -scalars[:, 11] / FEATURE_SCALES[3],
        scalars[:, 8] / FEATURE_SCALES[4],
    )).astype(np.float32, copy=False)


def parameters_from_heuristic(weights):
    """Convert positive heuristic coefficients to normalized linear-Q weights."""
    values = np.asarray(weights, dtype=np.float32)
    if values.shape != (5,) or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Five finite positive heuristic weights are required")
    return values * FEATURE_SCALES


class LinearQModel(nn.Module):
    observation_version = 4
    recovery_weight = 0.
    prediction_kind = "linear_q"

    def __init__(self, parameters):
        super().__init__()
        values = np.asarray(parameters, dtype=np.float32)
        if values.shape != (5,) or not np.isfinite(values).all():
            raise ValueError("Five finite linear-Q parameters are required")
        self.weight = nn.Parameter(torch.as_tensor(values.copy()))

    def forward(self, features):
        if features.ndim != 2 or features.shape[1] != 5:
            raise ValueError("Linear-Q input must have shape (batch, 5)")
        return features @ self.weight

    @torch.no_grad()
    def batch_predict(self, states, device=None):
        features = placement_features(states)
        if not len(features):
            return np.empty(0, dtype=np.float32)
        tensor = torch.as_tensor(features, device=self.weight.device)
        values = self(tensor)
        if not torch.isfinite(values).all():
            raise FloatingPointError("Linear-Q candidate scores are not finite")
        return values.cpu().numpy()

    def raw_coefficients(self):
        values = self.weight.detach().cpu().numpy() / FEATURE_SCALES
        return values.tolist()


class LinearQAgent:
    """Small prioritized-replay learner with the project's one-step DDQN target."""

    def __init__(self, initial_weights, learning_rate, *, device="cpu",
                 replay_capacity=512, warmup=16, batch_size=16,
                 target_update_every=32, discount=.99, epsilon=.15, seed=0):
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Learning rate must be finite and positive")
        if replay_capacity <= 0 or warmup <= 0 or batch_size <= 0:
            raise ValueError("Replay capacity, warmup and batch size must be positive")
        if target_update_every <= 0 or not 0 < discount <= 1 or not 0 <= epsilon <= 1:
            raise ValueError("Invalid target, discount or exploration setting")

        self.device = torch.device(device)
        self.model = LinearQModel(parameters_from_heuristic(initial_weights)).to(self.device)
        self.target_model = copy.deepcopy(self.model).to(self.device).eval()
        self.target_model.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.memory = PrioritizedReplayBuffer(replay_capacity)
        self.replay_capacity = replay_capacity
        self.replay_warmup = warmup
        self.batch_size = batch_size
        self.target_update_every = target_update_every
        self.discount = discount
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        self.step = 0
        self.update_count = 0
        self.last_loss = None
        self.last_td_error = None

    def learner_state(self):
        return {
            "format_version": 1,
            "model": copy.deepcopy(self.model.state_dict()),
            "target_model": copy.deepcopy(self.target_model.state_dict()),
            "optimizer": copy.deepcopy(self.optimizer.state_dict()),
            "replay": copy.deepcopy(self.memory.state_dict()),
            "step": self.step,
            "update_count": self.update_count,
            "rng": copy.deepcopy(self.rng.bit_generator.state),
            "config": {
                "replay_capacity": self.replay_capacity,
                "replay_warmup": self.replay_warmup,
                "batch_size": self.batch_size,
                "target_update_every": self.target_update_every,
                "discount": self.discount,
                "epsilon": self.epsilon,
            },
        }

    def load_learner_state(self, state, *, learning_rate=None, preserve_rng=False):
        if state.get("format_version") != 1:
            raise ValueError("Unsupported linear-Q learner state")
        config = state.get("config", {})
        expected = {
            "replay_capacity": self.replay_capacity,
            "replay_warmup": self.replay_warmup,
            "batch_size": self.batch_size,
            "target_update_every": self.target_update_every,
            "discount": self.discount,
            "epsilon": self.epsilon,
        }
        if config != expected or state["replay"]["capacity"] != self.replay_capacity:
            raise ValueError("Linear-Q learner controls must match when copying state")
        destination_step = self.step
        rng_state = copy.deepcopy(self.rng.bit_generator.state)
        source_step = int(state["step"])
        if preserve_rng and destination_step % self.target_update_every != source_step % self.target_update_every:
            raise ValueError("PBT copy must preserve target synchronization phase")

        self.model.load_state_dict(state["model"])
        self.target_model.load_state_dict(state["target_model"])
        self.optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
        self.memory.load_state_dict(copy.deepcopy(state["replay"]))
        self.step = destination_step if preserve_rng else source_step
        self.update_count = int(state["update_count"])
        if preserve_rng:
            self.rng.bit_generator.state = rng_state
        else:
            self.rng.bit_generator.state = copy.deepcopy(state["rng"])
        if learning_rate is not None:
            if not np.isfinite(learning_rate) or learning_rate <= 0:
                raise ValueError("Learning rate must be finite and positive")
            for group in self.optimizer.param_groups:
                group["lr"] = float(learning_rate)
        self.last_loss = self.last_td_error = None

    def copy_learning_state_from(self, donor, learning_rate):
        if self.discount != donor.discount or self.target_update_every != donor.target_update_every:
            raise ValueError("PBT learners must share discount and target interval")
        self.load_learner_state(donor.learner_state(), learning_rate=learning_rate,
                                preserve_rng=True)

    def select_index(self, candidates, explore=True):
        entries = list(candidates.values())
        if not entries:
            raise ValueError("Cannot select from an empty candidate set")
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(len(entries)))
        features = torch.as_tensor(
            placement_features([entry[0] for entry in entries]), device=self.device)
        with torch.no_grad():
            values = self.model(features)
        if not torch.isfinite(values).all():
            raise FloatingPointError("Linear-Q candidate scores are not finite")
        return int(values.argmax().item())

    def remember(self, state, next_states, reward, done):
        if not np.isfinite(reward):
            raise ValueError("Transition reward must be finite")
        current = placement_features([state])[0]
        following = placement_features(next_states)
        self.memory.add((current, following, float(reward), bool(done), 1),
                        priority=self.memory.max_priority)

    @torch.no_grad()
    def replay_targets(self, batch):
        if not batch:
            raise ValueError("Cannot build targets for an empty batch")
        if any(len(transition) != 5 or transition[4] != 1 for transition in batch):
            raise ValueError("Linear candidate replay requires one-step transitions")

        targets = torch.tensor(
            [transition[2] for transition in batch], dtype=torch.float32, device=self.device)
        rows, groups, following = [], [], []
        for row, (_, candidates, _, done, _) in enumerate(batch):
            if not done and len(candidates):
                rows.append(row)
                groups.append((len(following), len(candidates)))
                following.extend(candidates)
        if following:
            online_values = self.model(torch.as_tensor(
                np.asarray(following, dtype=np.float32), device=self.device))
            selected = []
            for start, count in groups:
                selected.append(following[int(online_values[start:start + count].argmax().item()) + start])
            bootstrap = self.target_model(torch.as_tensor(
                np.asarray(selected, dtype=np.float32), device=self.device))
            targets[torch.as_tensor(rows, device=self.device)] += self.discount * bootstrap
        return targets.unsqueeze(1)

    def train(self, batch_size=None):
        size = self.batch_size if batch_size is None else batch_size
        if size <= 0:
            raise ValueError("Batch size must be positive")
        if len(self.memory) < max(self.replay_warmup, size):
            self.last_loss = self.last_td_error = None
            return 0., 0.

        batch, indices, importance = self.memory.sample(size)
        targets = self.replay_targets(batch)
        features = torch.as_tensor(
            np.asarray([transition[0] for transition in batch], dtype=np.float32),
            device=self.device)
        predictions = self.model(features).unsqueeze(1)
        errors = (predictions - targets).detach().abs().flatten()
        loss = (importance.to(self.device) * F.smooth_l1_loss(
            predictions, targets, reduction="none")).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Linear-Q loss is not finite")
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.)
        self.optimizer.step()
        self.memory.update_priorities(indices, errors.cpu().numpy())

        self.last_loss = float(loss.item())
        self.last_td_error = float(errors.mean().item())
        self.update_count += 1
        return float(predictions.mean().item()), self.last_td_error

    def increment_step(self):
        self.step += 1
        if self.step % self.target_update_every == 0:
            self.target_model.load_state_dict(self.model.state_dict())
