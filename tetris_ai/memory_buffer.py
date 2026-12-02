import numpy as np
from collections import deque
import torch

class PrioritizedReplayBuffer:
    def __init__(self, capacity, alpha=0.6):
        self.capacity = capacity
        self.alpha = alpha
        self.buffer = []
        self.priorities = deque(maxlen=capacity)
        self.pos = 0
        self.max_priority = 1.0
        self.retained = None

    def enable_retention(self, fraction):
        """Keep source transitions; future additions replace only the rolling pool.

        Transitions are immutable after insertion, so a separate list preserves
        them without copying their large candidate arrays. Priorities stay
        independent and continue to track this learner's current TD errors.
        """
        if not np.isfinite(fraction) or not 0 < fraction < 1:
            raise ValueError('Retention fraction must be between zero and one')
        if self.retained is not None or not self.buffer:
            raise ValueError('Retention needs a nonempty source without an existing retained pool')
        self.retained = dict(fraction=float(fraction), buffer=list(self.buffer),
                             priorities=list(self.priorities), source_draws=0, rolling_draws=0)

    def retention_summary(self):
        if self.retained is None:
            return None
        return {key:self.retained[key] for key in ('fraction', 'source_draws', 'rolling_draws')} | {
            'source_size':len(self.retained['buffer']), 'rolling_size':len(self.buffer)}

    def _sample_retained(self, batch_size, beta):
        # The desired distribution is fraction * uniform(source) plus
        # (1-fraction) * uniform(rolling). PER acts within each pool. The pool
        # mixture cancels in q/p, leaving (N_pool * P_within_pool)^(-beta).
        # Normalize once across the whole batch, as in ordinary PER.
        source = np.random.random(batch_size) < self.retained['fraction']
        batch = [None] * batch_size
        indices = np.empty(batch_size, dtype=np.int64)
        weights = np.empty(batch_size, dtype=np.float32)
        for is_source in (False, True):
            positions = np.flatnonzero(source == is_source)
            if not len(positions):
                continue
            buffer = self.retained['buffer'] if is_source else self.buffer
            priorities = self.retained['priorities'] if is_source else self.priorities
            probs = np.asarray(priorities, dtype=np.float32) ** self.alpha
            probs /= probs.sum()
            selected = np.random.choice(len(buffer), len(positions), p=probs, replace=True)
            for position, index in zip(positions, selected):
                batch[position] = buffer[index]
            indices[positions] = -selected-1 if is_source else selected
            weights[positions] = (len(buffer)*probs[selected]) ** (-beta)
        weights /= weights.max()+1e-8
        self.retained['source_draws'] += int(source.sum())
        self.retained['rolling_draws'] += int((~source).sum())
        return batch, indices, torch.from_numpy(weights).unsqueeze(1)

    def add(self, transition, priority=1.0):
        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
            self.priorities.append(priority)
        else:
            self.buffer[self.pos] = transition
            self.priorities[self.pos] = priority
            self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size, beta=0.4):
        if not self.buffer:
            raise ValueError("Cannot sample an empty replay buffer")
        if self.retained is not None:
            return self._sample_retained(batch_size, beta)
        priorities = np.array(self.priorities, dtype=np.float32)
        probs = priorities ** self.alpha
        probs /= probs.sum()

        # Sample with replacement using probabilities.
        indices = np.random.choice(len(self.buffer), batch_size, p=probs, replace=True)
        samples = [self.buffer[i] for i in indices]

        # Importance sampling weights (recommended)
        weights = (len(self.buffer) * probs[indices]) ** (-beta)
        # avoid division by zero
        max_w = weights.max() if weights.max() > 0 else 1.0
        weights = weights / (max_w + 1e-8)

        # return weights as column vector to match (batch, 1) losses
        return samples, indices, torch.tensor(weights, dtype=torch.float32).unsqueeze(1)

    def update_priorities(self, indices, priorities):
        # Ensure indices are integers and priorities are floats
        for idx, prio in zip(map(int, indices), priorities):
            prio = float(prio)
            # clamp priority to a small positive value to avoid zeros
            prio = max(prio, 1e-6)
            if idx < 0 and self.retained is not None:
                self.retained['priorities'][-idx-1] = prio
            else:
                self.priorities[idx] = prio
            self.max_priority = max(self.max_priority, prio)

    def __len__(self):
        return len(self.buffer)
    
    def state_dict(self):
        state = {
            "buffer": self.buffer,
            "priorities": list(self.priorities),
            "pos": self.pos,
            "capacity": self.capacity,
            "alpha": self.alpha,
            "max_priority": self.max_priority,
        }
        if self.retained is not None:
            state['retained'] = self.retained
        return state

    def load_state_dict(self, state):
        self.buffer = state["buffer"]
        self.priorities = deque(state["priorities"], maxlen=state["capacity"])
        self.pos = state["pos"]
        self.capacity = state["capacity"]
        self.alpha = state["alpha"]
        self.max_priority = state.get("max_priority", max(self.priorities, default=1.))
        self.retained = state.get('retained')
