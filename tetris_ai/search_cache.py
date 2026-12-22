"""V1.3 bounded neural/expansion caches and exact sampled-state graph keys.

Only the public observation is used in expansion keys. A graph node also
includes its sampled continuation, simulation RNG and remaining horizon.
No live private bag or RNG is consulted by these functions.
"""
from collections import OrderedDict
import numpy as np
from .packed_board import PackedBoard


class BoundedCache:
    def __init__(self,capacity):
        if capacity<1:raise ValueError('Positive cache capacity required')
        self.capacity=capacity
        self.data=OrderedDict()

    def get(self,key):
        value=self.data.get(key)
        if value is not None:self.data.move_to_end(key)
        return value

    def put(self,key,value):
        self.data[key]=value
        self.data.move_to_end(key)
        while len(self.data)>self.capacity:self.data.popitem(last=False)

    def clear(self):
        self.data.clear()


def compact_board(board):
    """Exact packed occupancy for standard binary boards, including hidden rows."""
    if isinstance(board,PackedBoard):
        return ('rows',len(board),board.data)
    a=np.asarray(board,dtype=np.uint8)
    return a.shape,np.packbits(a,axis=None,bitorder='little').tobytes()


def candidate_key(state):
    board,scalars,action=state
    # Model transport converts all three arrays to FP32. Binary board arrays
    # use their original lossless bytes; other dtypes use exact FP32 bytes.
    a=np.asarray(board)
    if a.dtype==np.uint8:
        b=('uint8',a.shape,a.tobytes())
    else:
        b=('float',a.shape,np.asarray(a,dtype=np.float32).tobytes())
    s=np.asarray(scalars,dtype=np.float32)
    t=np.asarray(action,dtype=np.float32)
    return b,s.shape,s.tobytes(),t.shape,t.tobytes()


def expansion_key(board,allow_soft_drop):
    """All public fields affecting native VersusBoard candidate construction.

    The hypothetical hold draw is outside the known preview and masked in
    the emitted afterstate; the key deliberately excludes private bag order.
    """
    return (compact_board(board.board),board.hidden_rows,board.BOARD_HEIGHT,
            board.current_piece,tuple(board.current_pos),board.current_rotation,
            board.last_move,board.held_piece,board.hold_used,tuple(board.queue),
            tuple(board.garbage_queue),board.game_over,board.MAX_DEPTH,
            board.combo,board.back_to_back,tuple((p.lines,p.due) for p in board.pending),
            board.clock,getattr(board,'next_lock_clock',None),board.placement_rate,
            board.opponent_height,board.opponent_pending,board.opponent_rate,
            board.rules,board.observation_version,board.recovery_weight,
            bool(allow_soft_drop))


def graph_key(board,rng,remaining,allow_soft_drop):
    # Call ONLY on sampled branches. The bag is long enough that no refill
    # occurs within the horizon; otherwise refuse to merge.
    if remaining is None or len(board.bag)<2*remaining+2:return None
    return (remaining,expansion_key(board,allow_soft_drop),tuple(board.bag),rng,
            board.last_lines,board.last_attack,board.last_spin,
            board.last_sent,board.last_cancelled,board.last_received,
            board.generated,board.sent,board.cancelled,board.received,
            board.score,board.damage_score,board.round_score,board.round_damage_score,
            board.lines_cleared,board.game_step)


def model_stamp(model,device,precision,config):
    """Detect normal in-place parameter/buffer updates and replacement.

    Inference tensors without version counters cannot guarantee cross-call
    validity; return None in that case, forcing a fresh session cache.
    """
    try:
        tensors=list(model.parameters())+list(model.buffers())
        return (id(model),str(device),precision,config,bool(model.training),
                tuple((id(t),t._version,str(t.dtype),str(t.device)) for t in tensors))
    except (AttributeError,RuntimeError):
        return None
