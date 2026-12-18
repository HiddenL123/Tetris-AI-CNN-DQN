"""Human-visible policy inputs for offline simulator evaluation.

The host owns authoritative state. This module accepts only visible or
observation-derived information and never receives the host's hidden board,
randomizer, packet deadlines, or intended future moves.
"""
import math
import numpy as np

from tetris_ai.multiplayer import VersusBoard
from tetris_ai.rules import Rules

REQUIRED = {'board','piece','origin','rotation','hold','queue','hold_used'}
OPTIONAL = {'combo','back_to_back','pending_total','opponent_height',
            'opponent_pending','opponent_rate','elapsed_seconds','placement_rate'}


def integer(value, lo, hi, name):
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError('Invalid '+name)
    return value


def number(value, name, positive=False):
    if type(value) not in (int,float) or not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError('Invalid '+name)
    return float(value)


def optional_number(snapshot, name, default, positive=False):
    value = snapshot.get(name)
    return default if value is None else number(value,name,positive)


class VisiblePolicyBoard(VersusBoard):
    """Legacy CNN feature compatibility, not an authoritative game simulator.

    Unknown inputs use explicit neutral placeholders in the legacy feature
    vector, whose architecture has no missingness indicator. A visible
    pending total is not converted into fabricated timed packets.
    """
    def reset(self):
        # Tetris.__init__ calls reset(), which encodes the initial board
        # through the overridden context and projected-feature methods.
        # Initialize subclass fields before that dynamic dispatch, and
        # never retain stale observation-derived garbage across resets.
        self.visible_pending_total = None
        self.missing_visible_fields = frozenset(OPTIONAL)
        return super().reset()

    def _observation_context(self):
        context = super()._observation_context().copy()
        context[2] = self.visible_pending_total/22 if self.visible_pending_total is not None else 0.
        context[3:6] = 0.  # unknown due lines, earliest arrival, packet count
        return context

    def _projected_features(self, board, action, last_move, scalars):
        projected = super()._projected_features(board,action,last_move,scalars)
        # Projected attack/cancellation conditional on the currently visible
        # total, not a prediction of hidden packet arrivals at future locks.
        projected[4:] = 0.
        if self.visible_pending_total is not None:
            attack = int(scalars[7])
            cancelled = min(attack,self.visible_pending_total)
            projected[4] = cancelled/22
            projected[5] = (attack-cancelled)/22
        return projected


def build_visible_policy_board(snapshot, model, public_rules):
    """Offline candidate evaluation from a complete visible-state observation.

    board is a 20x10 visible LOCKED occupancy grid (active/ghost removed by
    the observer). origin uses the engine's coordinate convention with two
    hidden rows, but must be a visible or observation-derived pose. The caller
    supplies public game rules, never the host's concealed settings.
    Missing optional values must be omitted or None. The legacy encoder uses
    neutral placeholders; hidden rows are zero-filled as an explicit
    approximation. Do not use this as an authoritative transition engine.
    """
    if set(snapshot)-REQUIRED-OPTIONAL:
        raise ValueError('Snapshot includes unsupported or privileged fields')
    if REQUIRED-set(snapshot):
        raise ValueError('Incomplete visible snapshot')
    if not isinstance(public_rules,Rules):
        raise ValueError('Explicit public rules required')
    board = snapshot['board']
    if len(board)!=20 or any(len(row)!=10 for row in board):
        raise ValueError('Expected visible 20x10 locked board only')
    board = [[integer(cell,0,1,'board cell') for cell in row] for row in board]
    queue = snapshot['queue']
    if len(queue)!=5:
        raise ValueError('Exactly five visible previews required')
    if type(snapshot['hold_used']) is not bool:
        raise ValueError('Hold availability must be observed or tracked')
    env = VisiblePolicyBoard(rules=public_rules,seed=0,
                             recovery_weight=model.recovery_weight,
                             observation_version=model.observation_version)
    env.board = [[0]*10 for _ in range(2)]+board
    env.current_piece = integer(snapshot['piece'],0,6,'piece')
    if len(snapshot['origin']) != 2:
        raise ValueError('Invalid observed pose')
    env.current_pos = [integer(snapshot['origin'][0],-3,9,'origin x'),
                       integer(snapshot['origin'][1],-3,21,'origin y')]
    env.current_rotation = integer(snapshot['rotation'],0,270,'rotation')
    if env.current_rotation not in (0,90,180,270):
        raise ValueError('Invalid observed rotation')
    env.held_piece = integer(snapshot['hold'],-1,6,'hold')
    env.hold_used = snapshot['hold_used']
    env.queue = [integer(piece,0,6,'preview piece') for piece in queue]
    combo = snapshot.get('combo')
    b2b = snapshot.get('back_to_back')
    env.combo = -1 if combo is None else integer(combo,-1,1_000_000,'combo')
    env.back_to_back = 0 if b2b is None else integer(b2b,0,1_000_000,'back_to_back')
    pending = snapshot.get('pending_total')
    env.visible_pending_total = None if pending is None else integer(pending,0,1_000_000,'visible garbage')
    env.pending = []
    env.garbage_queue = []
    env.clock = optional_number(snapshot,'elapsed_seconds',0.)
    env.placement_rate = optional_number(snapshot,'placement_rate',1.,positive=True)
    env.opponent_height = optional_number(snapshot,'opponent_height',0.)
    env.opponent_pending = optional_number(snapshot,'opponent_pending',0.)
    env.opponent_rate = optional_number(snapshot,'opponent_rate',0.)
    env.missing_visible_fields = frozenset(k for k in OPTIONAL if snapshot.get(k) is None)
    if not env.is_valid_position(env._get_rotated_piece(env.current_rotation),env.current_pos):
        raise ValueError('Observed pose collides with visible board or boundary')
    return env
