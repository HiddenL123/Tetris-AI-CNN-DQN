"""Recoverability shaping and optimizer-only metric aggregation."""
from dataclasses import dataclass, field
import math
import numpy as np


def board_health(visible_board):
    filled = np.asarray(visible_board, dtype=bool)
    heights = np.where(filled.any(axis=0), filled.shape[0]-filled.argmax(axis=0), 0)
    covering_blocks = np.cumsum(filled, axis=0)
    holes = (covering_blocks > 0) & ~filled
    return {"holes": int(holes.sum()), "buried_depth": int(covering_blocks[holes].sum()),
            "height": int(heights.max())}


def recoverability_potential(visible_board):
    """Bounded [-4, 0]; emphasize covered holes, only penalize high stacks mildly."""
    return potential_from_health(board_health(visible_board))


def potential_from_health(h):
    """Use an existing health measurement when the caller also needs its metrics."""
    cost = .04*h["holes"] + .005*h["buried_depth"] + .015*max(0, h["height"]-12)**2
    return -min(4., cost)


def potential_reward(before, after, gamma=.99, terminal=False):
    # Terminal potential MUST be zero, including explicit capped matches.
    return gamma*(0. if terminal else after)-before


@dataclass
class UpdateMetrics:
    """Accumulate actual optimizer updates, never synthetic zero placeholders."""
    count: int = 0
    totals: dict = field(default_factory=dict)

    def add(self, **metrics):
        if not all(math.isfinite(value) for value in metrics.values()):
            raise FloatingPointError("Non-finite optimizer metric")
        self.count += 1
        for key,value in metrics.items():
            self.totals[key] = self.totals.get(key,0.) + value

    def drain(self):
        result = {"updates": self.count}
        if self.count:
            result.update({key:value/self.count for key,value in self.totals.items()})
        self.count=0; self.totals.clear()
        return result
