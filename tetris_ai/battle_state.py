"""Versioned snapshots for local simulator experiments or an authorized bot host.

No network, screen capture, keyboard input or external game connection.
The host, not this module, owns authoritative battle state and timing.
"""
from dataclasses import asdict
import math

from tetris_ai.multiplayer import Packet, VersusBoard
from tetris_ai.rules import Rules

VERSION = 1


def export_state(env):
    """Snapshot the exact policy inputs; no hidden future bag is exported."""
    return {
        'version': VERSION, 'board': [list(row) for row in env.board],
        'piece': env.current_piece, 'origin': list(env.current_pos),
        'rotation': env.current_rotation, 'hold': env.held_piece,
        'hold_used': env.hold_used, 'queue': list(env.queue),
        'combo': env.combo, 'back_to_back': env.back_to_back,
        'clock': env.clock, 'placement_rate': env.placement_rate,
        'next_lock_clock': getattr(env, 'next_lock_clock', None),
        'pending': [asdict(packet) for packet in env.pending],
        'opponent_height': env.opponent_height,
        'opponent_pending': env.opponent_pending,
        'opponent_rate': env.opponent_rate,
        'rules': asdict(env.rules), 'game_over': env.game_over,
        'last_move': env.last_move,
    }


def integer(value, lo, hi, name):
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError('Invalid '+name)
    return value


def number(value, name, positive=False):
    if type(value) not in (int,float) or not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError('Invalid '+name)
    return float(value)


def boolean(value, name):
    if type(value) is not bool:
        raise ValueError('Invalid '+name)
    return value


def restore_state(snapshot, model):
    """Construct a fresh policy environment from complete host-provided data.

    Reject missing values instead of guessing garbage, opponent or rule state.
    The resulting environment is for candidate evaluation, not simulation of
    the host's future random bag or garbage RNG.
    """
    if snapshot['version'] != VERSION:
        raise ValueError('Unsupported snapshot version')
    board = snapshot['board']
    if len(board)!=22 or any(len(row)!=10 for row in board):
        raise ValueError('Expected 22x10 locked board, including hidden rows')
    board = [[integer(cell,0,1,'board cell') for cell in row] for row in board]
    queue = snapshot['queue']
    if len(queue)!=5:
        raise ValueError('Exactly five known preview pieces required')
    queue = [integer(piece,0,6,'preview piece') for piece in queue]
    fields = dict(snapshot['rules'])
    if fields.keys() != asdict(Rules()).keys():
        raise ValueError('Incomplete or unsupported rule schema')
    for name in ('regular','full_spin','mini_spin','combo'):
        fields[name] = tuple(integer(v,0,1000,name) for v in fields[name])
    for name in ('b2b_bonus','perfect_clear','receive_cap'):
        fields[name] = integer(fields[name],0,1000,name)
    for name in ('delay','messiness'):
        fields[name] = number(fields[name],name)
    fields['block_on_clear'] = boolean(fields['block_on_clear'],'block_on_clear')
    rules = Rules(**fields)
    env = VersusBoard(rules=rules,seed=0,recovery_weight=model.recovery_weight,
                      observation_version=model.observation_version)
    env.board = board
    env.current_piece = integer(snapshot['piece'],0,6,'piece')
    if len(snapshot['origin']) != 2:
        raise ValueError('Invalid piece origin')
    env.current_pos = [integer(snapshot['origin'][0],-3,9,'origin x'),
                       integer(snapshot['origin'][1],-3,21,'origin y')]
    env.current_rotation = integer(snapshot['rotation'],0,270,'rotation')
    if env.current_rotation not in (0,90,180,270):
        raise ValueError('Invalid rotation')
    env.held_piece = integer(snapshot['hold'],-1,6,'hold')
    env.hold_used = boolean(snapshot['hold_used'],'hold_used')
    env.queue = queue
    env.combo = integer(snapshot['combo'],-1,1_000_000,'combo')
    env.back_to_back = integer(snapshot['back_to_back'],0,1_000_000,'back_to_back')
    env.clock = number(snapshot['clock'],'clock')
    env.placement_rate = number(snapshot['placement_rate'],'placement_rate',positive=True)
    lock_clock = snapshot['next_lock_clock']
    if lock_clock is not None:
        env.next_lock_clock = number(lock_clock,'next_lock_clock')
        if env.next_lock_clock < env.clock:
            raise ValueError('Next lock precedes clock')
    env.pending = [Packet(integer(p['lines'],1,1_000_000,'pending lines'),
                          number(p['due'],'packet due')) for p in snapshot['pending']]
    env.opponent_height = number(snapshot['opponent_height'],'opponent_height')
    env.opponent_pending = number(snapshot['opponent_pending'],'opponent_pending')
    env.opponent_rate = number(snapshot['opponent_rate'],'opponent_rate')
    env.game_over = boolean(snapshot['game_over'],'game_over')
    env.last_move = snapshot['last_move']
    if not env.game_over and not env.is_valid_position(
            env._get_rotated_piece(env.current_rotation),env.current_pos):
        raise ValueError('Active pose collides with locked board or boundary')
    return env
