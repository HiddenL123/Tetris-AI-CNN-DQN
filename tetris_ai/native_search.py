"""Optional C++ path enumeration with the unchanged Python search as fallback."""
import ctypes
import hashlib
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from .tetris import TETROMINOS, TSPIN_CHECK

SOURCE = Path(__file__).with_name('native') / 'search.cpp'
# Use the verified local module when available; fresh checkouts work in Python.
_mode = os.environ.get('TETRIS_SEARCH_BACKEND', 'auto')
_library = None
_loaded = False
_load_error = None
_engine = os.environ.get('TETRIS_ENGINE', 'fast')
if _engine not in ('fast','reference'):
    raise ValueError('TETRIS_ENGINE must be fast or reference')
_exact_kernels = os.environ.get('TETRIS_EXACT_NATIVE', '1' if _engine=='fast' else '0') == '1'
_movegen = os.environ.get('TETRIS_MOVEGEN', 'bitparallel' if _engine=='fast' else 'bfs')


def library_path():
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:16]
    suffix = '.dll' if sys.platform == 'win32' else ('.dylib' if sys.platform == 'darwin' else '.so')
    return SOURCE.with_name('search_' + digest + suffix)


def _load():
    global _loaded, _library, _load_error
    if not _loaded:
        _loaded = True
        try:
            lib = ctypes.CDLL(str(library_path()))
            lib.tetris_search_abi.argtypes = []
            lib.tetris_search_abi.restype = ctypes.c_int
            if lib.tetris_search_abi() != 4:
                raise OSError('Native search ABI mismatch; rebuild the module')
            byte_array = np.ctypeslib.ndpointer(dtype=np.uint8, flags='C_CONTIGUOUS')
            int_array = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
            integer = ctypes.c_int
            lib.tetris_enumerate.argtypes = [byte_array, integer, integer, int_array, int_array,
                                           int_array, *([integer] * 5), int_array, integer,
                                           byte_array, integer]
            lib.tetris_enumerate.restype = integer
            lib.tetris_enumerate_bitparallel.argtypes = lib.tetris_enumerate.argtypes[:11]+[integer,integer]+lib.tetris_enumerate.argtypes[11:]
            lib.tetris_enumerate_bitparallel.restype = integer
            lib.tetris_candidate_geometry.argtypes = [byte_array, integer, integer, int_array,
                                                       int_array, integer, byte_array, byte_array, int_array]
            lib.tetris_candidate_geometry.restype = integer
            lib.tetris_replay_landing.argtypes = [byte_array, integer, integer, int_array, int_array,
                                                  int_array, *([integer]*4), byte_array, integer, int_array]
            lib.tetris_replay_landing.restype = integer
            lib.tetris_lock_geometry.argtypes=[byte_array,integer,int_array,integer,integer,
                                              integer,integer,int_array,byte_array,int_array]
            lib.tetris_lock_geometry.restype=integer
            double_array=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
            lib.tetris_search_garbage.argtypes=[byte_array,integer,int_array,double_array,
                integer,integer,integer,integer,integer,ctypes.c_double,ctypes.c_double,
                ctypes.POINTER(ctypes.c_uint64),int_array]
            lib.tetris_search_garbage.restype=integer
            _library = lib
        except (OSError, AttributeError) as error:
            _load_error = str(error)
    return _library


def set_backend(mode):
    global _mode
    if mode not in ('auto', 'python', 'native'):
        raise ValueError('Search backend must be auto, python or native')
    if mode == 'native' and _load() is None:
        raise RuntimeError('Native search unavailable: ' + str(_load_error))
    _mode = mode


def backend():
    if _mode not in ('auto', 'python', 'native'):
        raise ValueError('Invalid TETRIS_SEARCH_BACKEND: ' + _mode)
    if _mode == 'python':
        return 'python'
    if _load() is not None:
        return 'native'
    if _mode == 'native':
        raise RuntimeError('Native search unavailable: ' + str(_load_error))
    return 'python'


def set_engine(mode):
    """Select the full fast or historical native/Python profile."""
    global _engine,_movegen,_exact_kernels
    if mode not in ('fast','reference'):
        raise ValueError('Engine must be fast or reference')
    _engine=mode
    _movegen='bitparallel' if mode=='fast' else 'bfs'
    _exact_kernels=mode=='fast'


def fast_engine():
    return _engine=='fast' and backend()=='native'


def engine_config():
    actual=backend()
    return dict(engine=_engine,backend=actual,movegen=movegen() if actual=='native' else 'python',
                exact_kernels=bool(actual=='native' and _exact_kernels),
                search_rng='splitmix64' if fast_engine() else 'python-mt19937',
                abi=4 if actual=='native' else None,
                native_library=library_path().name if actual=='native' else None)


def set_movegen(mode):
    global _movegen
    if mode not in ('bfs','bitparallel'):
        raise ValueError('Movegen must be bfs or bitparallel')
    if mode == 'bitparallel' and backend() != 'native':
        raise RuntimeError('Bit-parallel movegen requires native backend')
    _movegen = mode


def movegen():
    if _movegen not in ('bfs','bitparallel'):
        raise ValueError('Invalid TETRIS_MOVEGEN: ' + _movegen)
    return _movegen


@lru_cache(maxsize=32)
def _shape_array(shapes):
    result=np.asarray(shapes,dtype=np.int32)
    result.flags.writeable=False
    return result


def _shape_key(piece):
    return tuple(tuple(tuple(p) for p in TETROMINOS[piece][r]) for r in (0,90,180,270))


def _shapes(piece):
    return _shape_array(_shape_key(piece))


@lru_cache(maxsize=64)
def _kick_arrays(offsets):
    kicks=np.zeros((4,2,5,2),dtype=np.int32)
    counts=np.empty((4,2),dtype=np.int32)
    for i,pairs in enumerate(offsets):
        r,d=divmod(i,2)
        counts[r,d]=len(pairs);kicks[r,d,:len(pairs)]=pairs
    kicks.flags.writeable=False;counts.flags.writeable=False
    return kicks,counts


def _kick_key(env):
    table=env.KICKS.get(env.current_piece,env.KICKS['default'])
    offsets=tuple(tuple(tuple(p) for p in table.get((r*90,((r+d)%4)*90),[(0,0)]))
                  for r in range(4) for d in (1,-1))
    if any(not 1<=len(pairs)<=5 or any(abs(v)>4 for p in pairs for v in p) for pairs in offsets):
        return None
    return offsets


def _enumerate_impl(data,height,width,shape_key,kick_key,x,y,r,rotate,depth,bits,soft,initial_rotate):
    board=np.frombuffer(data,dtype=np.uint8).reshape(height,width)
    shapes=_shape_array(shape_key);kicks,counts=_kick_arrays(kick_key)
    capacity=(height+8)*(width+8)*4*3
    metadata=np.empty((capacity,6),dtype=np.int32)
    paths=np.empty(capacity*(height+16+depth*5),dtype=np.uint8)
    params=(board,height,width,shapes,kicks,counts,x,y,r,rotate,depth)
    if bits:
        count=_library.tetris_enumerate_bitparallel(*params,int(soft),int(initial_rotate),metadata,capacity,paths,len(paths))
    else:
        count=_library.tetris_enumerate(*params,metadata,capacity,paths,len(paths))
    if count<0:raise RuntimeError(f'Native placement search failed with status {count}')
    return tuple(((x,y),rotation*90,('', 'other','rotate')[last],
                  paths[offset:offset+length].tobytes().decode('ascii'))
                 for x,y,rotation,last,offset,length in metadata[:count].tolist())


_cached_enumerate=lru_cache(maxsize=512)(_enumerate_impl)


def clear_move_cache():
    _cached_enumerate.cache_clear()


def _enumerate(env,soft):
    if backend()=='python':return None
    if not 0<=env.MAX_DEPTH<=64 or not env.is_valid_position(
        TETROMINOS[env.current_piece][env.current_rotation],env.current_pos):return None
    board=np.ascontiguousarray(np.asarray(env.board)==env.MAP_BLOCK,dtype=np.uint8)
    height,width=board.shape
    if not (4<=height<=128 and 4<=width<=128):return None
    bits=movegen()=='bitparallel' and width==10 and height<=60
    if not soft and not bits:return None
    shape_key=_shape_key(env.current_piece)
    shapes=_shape_array(shape_key)
    if shapes.shape!=(4,4,2) or np.any(shapes<0) or np.any(shapes>3):return None
    kicks=_kick_key(env)
    if kicks is None:return None
    params=(board.tobytes(),height,width,shape_key,kicks,*map(int,env.current_pos),
            env.current_rotation//90,int(env.current_piece!=6),env.MAX_DEPTH,bits,soft,
            bool(not soft and env.last_move=='rotate'))
    fn=_cached_enumerate if fast_engine() else _enumerate_impl
    return [(p,r,last,list(seq)) for p,r,last,seq in fn(*params)]


def enumerate_placements(env):
    return _enumerate(env,True)


def enumerate_restricted(env):
    return _enumerate(env,False) if fast_engine() and movegen()=='bitparallel' else None


def set_exact_kernels(enabled):
    """Opt-in: keep legacy candidate encoding and replay as the reference."""
    global _exact_kernels
    if enabled and backend() != 'native':
        raise RuntimeError('Exact native kernels require a rebuilt native backend')
    _exact_kernels = bool(enabled)


def exact_kernels():
    return _exact_kernels and backend() == 'native'


def candidate_geometry(env, placements):
    if not exact_kernels() or not placements:
        return None
    board = np.asarray(env.board)
    if board.ndim != 2 or board.shape[1] != 10 or np.any((board != 0) & (board != 1)):
        return None
    board = np.ascontiguousarray(board, dtype=np.uint8)
    height, width = board.shape
    if not 4 <= height <= 128 or not 0 <= env.hidden_rows < height:
        return None
    shapes = _shapes(env.current_piece)
    poses = np.asarray([(p[0],p[1],r//90) for p,r,_,_ in placements],dtype=np.int32)
    count = len(poses)
    placed = np.empty((count,height,width),dtype=np.uint8)
    cleared = np.empty_like(placed)
    stats = np.empty((count,4),dtype=np.int32)
    status = _library.tetris_candidate_geometry(board,height,env.hidden_rows,shapes,poses,count,placed,cleared,stats)
    if status != 0:
        raise RuntimeError(f'Native candidate geometry failed with status {status}')
    return placed,cleared,stats


def replay_landing(env, sequence):
    if not exact_kernels() or not sequence or any(k not in ('a','d','s','q','e',' ') for k in sequence):
        return None
    board = np.asarray(env.board)
    if board.ndim != 2 or board.shape[1] != 10:
        return None
    board = np.ascontiguousarray(board == env.MAP_BLOCK,dtype=np.uint8)
    height,width = board.shape
    if env.current_rotation not in (0,90,180,270):
        return None
    shapes=_shapes(env.current_piece)
    key=_kick_key(env)
    if key is None:return None
    kicks,counts=_kick_arrays(key)
    seq=np.frombuffer(''.join(sequence).encode('ascii'),dtype=np.uint8)
    result=np.empty(4,dtype=np.int32)
    status=_library.tetris_replay_landing(board,height,width,shapes,kicks,counts,
        *map(int,env.current_pos),env.current_rotation//90,int(env.current_piece!=6),seq,len(seq),result)
    if status==-1:
        return None
    if status!=0:
        # Fall back to the original replay so invalid paths fail at exactly the
        # same intermediate state with the same exception.
        return None
    x,y,r,last=map(int,result)
    return [x,y],r*90,last


def lock_geometry(env):
    """Native grounded lock; returns cleared board, lines, spin and perfect flag."""
    if not fast_engine():return None
    board=np.asarray(env.board)
    if board.ndim!=2 or board.shape[1]!=10 or not 4<=len(board)<=60 or np.any((board!=0)&(board!=1)):
        return None
    board=np.ascontiguousarray(board,dtype=np.uint8)
    out=np.empty_like(board);stats=np.empty(3,dtype=np.int32)
    shape=_shapes(env.current_piece)[env.current_rotation//90]
    corners=np.asarray(TSPIN_CHECK[env.current_rotation],dtype=np.int32)
    status=_library.tetris_lock_geometry(board,len(board),shape,*map(int,env.current_pos),
                  int(env.current_piece==1),int(env.last_move=='rotate'),corners,out,stats)
    if status!=0:return None
    lines,spin,perfect=map(int,stats)
    return out.tolist(),lines,('No','T Mini','T Full')[spin],bool(perfect)


def search_garbage(env,state):
    """Resolve a sampled branch with a compact native RNG; no actual-game draws."""
    if not fast_engine() or hasattr(env,'garbage_origin'):
        return None
    if not env.pending:
        env.last_sent=env.last_attack;env.last_cancelled=env.last_received=0
        env.sent+=env.last_sent
        if not env.is_valid_position(env._get_rotated_piece(env.current_rotation),env.current_pos):env.game_over=True
        return state
    board=np.asarray(env.board)
    if board.ndim!=2 or board.shape[1]!=10 or not 4<=len(board)<=60 or np.any((board!=0)&(board!=1)):
        return None
    board=np.array(board,dtype=np.uint8,order='C',copy=True)
    pending=np.asarray([p.lines for p in env.pending],dtype=np.int32)
    due=np.asarray([p.due for p in env.pending],dtype=np.float64)
    rng=ctypes.c_uint64(state);stats=np.empty(4,dtype=np.int32)
    status=_library.tetris_search_garbage(board,len(board),pending,due,len(pending),
            int(env.last_attack),env.last_lines,int(env.rules.block_on_clear),env.rules.receive_cap,
            env.clock,env.rules.messiness,ctypes.byref(rng),stats)
    if status!=0:return None
    sent,cancelled,received,overflow=map(int,stats)
    env.pending=[type(p)(int(n),p.due) for p,n in zip(env.pending,pending) if n]
    env.board=board.tolist()
    env.last_sent=sent;env.last_cancelled=cancelled;env.last_received=received
    env.sent+=sent;env.cancelled+=cancelled;env.received+=received
    env.game_over=env.game_over or bool(overflow) or not env.is_valid_position(
        env._get_rotated_piece(env.current_rotation),env.current_pos)
    return rng.value
