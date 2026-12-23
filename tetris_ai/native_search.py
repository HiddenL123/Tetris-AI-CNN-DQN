"""Optional C++ path enumeration with the unchanged Python search as fallback."""
import ctypes
import hashlib
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from .tetris import TETROMINOS, TSPIN_CHECK
from .packed_board import PackedBoard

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
V12_FEATURES=frozenset(('paths','dedup','geometry'))
_raw_v12=os.environ.get('TETRIS_MCTS_V12','all')
_v12_features=(V12_FEATURES if _raw_v12=='all' else
               frozenset() if _raw_v12 in ('0','off','none') else frozenset(_raw_v12.split(',')))
_mcts_precision=os.environ.get('TETRIS_MCTS_PRECISION','fp32')
if not _v12_features<=V12_FEATURES or _mcts_precision not in ('fp32','fp16'):
    raise ValueError('Invalid V1.2 feature list or MCTS precision')


def configure_v12(features=None,precision=None):
    """Process-wide immutable-at-decision-boundary configuration."""
    global _v12_features,_mcts_precision
    if features is not None:
        selected=frozenset(features)
        if not selected<=V12_FEATURES:raise ValueError('Unknown V1.2 feature')
        _v12_features=selected
    if precision is not None:
        if precision not in ('fp32','fp16'):raise ValueError('Precision must be fp32 or fp16')
        _mcts_precision=precision


def v12_enabled(feature):
    return feature in _v12_features and fast_engine()


def mcts_precision():
    return _mcts_precision


V13_FEATURES=frozenset(('qcache','graph','persistent'))
_raw_v13=os.environ.get('TETRIS_MCTS_V13','all')
_v13_features=(V13_FEATURES if _raw_v13=='all' else
               frozenset() if _raw_v13 in ('0','off','none') else frozenset(_raw_v13.split(',')))
if not _v13_features<=V13_FEATURES:
    raise ValueError('Invalid V1.3 feature list')


def configure_v13(features):
    global _v13_features
    selected=frozenset(features)
    if not selected<=V13_FEATURES:raise ValueError('Unknown V1.3 feature')
    _v13_features=selected


def v13_enabled(feature):
    return feature in _v13_features and fast_engine()


_packed_mode=os.environ.get('TETRIS_PACKED_SEARCH','1')
if _packed_mode not in ('0','1'):raise ValueError('TETRIS_PACKED_SEARCH must be 0 or 1')


def configure_packed(enabled):
    global _packed_mode
    _packed_mode='1' if enabled else '0'


def packed_enabled():
    return _packed_mode=='1' and fast_engine() and exact_kernels() and movegen()=='bitparallel'


_arena_mode=os.environ.get('TETRIS_NATIVE_ARENA','1')
if _arena_mode not in ('0','1'):raise ValueError('TETRIS_NATIVE_ARENA must be 0 or 1')


def configure_arena(enabled):
    global _arena_mode
    _arena_mode='1' if enabled else '0'


def arena_enabled():
    return _arena_mode=='1' and fast_engine()


_full_mode=os.environ.get('TETRIS_FULL_NATIVE','0')
if _full_mode not in ('0','1'):raise ValueError('TETRIS_FULL_NATIVE must be 0 or 1')


def configure_full(enabled):
    global _full_mode
    _full_mode='1' if enabled else '0'


def full_enabled():
    return _full_mode=='1' and fast_engine()


_reroot_mode=os.environ.get('TETRIS_REROOT','0')
if _reroot_mode not in ('0','1'):raise ValueError('TETRIS_REROOT must be 0 or 1')


def configure_reroot(enabled):
    global _reroot_mode
    _reroot_mode='1' if enabled else '0'


def reroot_enabled():
    return _reroot_mode=='1' and full_enabled() and v13_enabled('graph')


def library_path():
    digest = hashlib.sha256(SOURCE.read_bytes()+SOURCE.with_name('full_search.hpp').read_bytes()+SOURCE.with_name('public_bag.hpp').read_bytes()+SOURCE.with_name('az_search.hpp').read_bytes()).hexdigest()[:16]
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
            if lib.tetris_search_abi() != 9:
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
            row_array=np.ctypeslib.ndpointer(dtype=np.uint16,flags='C_CONTIGUOUS')
            lib.tetris_enumerate_rows.argtypes=[row_array,*lib.tetris_enumerate_bitparallel.argtypes[1:]]
            lib.tetris_candidate_rows.argtypes=[row_array,*lib.tetris_candidate_geometry.argtypes[1:]]
            lib.tetris_lock_rows.argtypes=[row_array,*lib.tetris_lock_geometry.argtypes[1:8],row_array,int_array]
            lib.tetris_garbage_rows.argtypes=[row_array,*lib.tetris_search_garbage.argtypes[1:]]
            lib.tetris_rows_health.argtypes=[row_array,integer,integer,int_array]
            lib.tetris_replay_rows.argtypes=[row_array,*lib.tetris_replay_landing.argtypes[1:]]
            lib.tetris_replay_rows.restype=integer
            for name in ('tetris_enumerate_rows','tetris_candidate_rows','tetris_lock_rows','tetris_garbage_rows','tetris_rows_health'):
                getattr(lib,name).restype=integer
            pointer=ctypes.c_void_p
            double_ptr=ctypes.POINTER(ctypes.c_double)
            lib.tetris_arena_create.argtypes=[integer];lib.tetris_arena_create.restype=pointer
            lib.tetris_arena_destroy.argtypes=[pointer];lib.tetris_arena_destroy.restype=None
            lib.tetris_arena_node.argtypes=[pointer];lib.tetris_arena_node.restype=integer
            lib.tetris_arena_edge.argtypes=[pointer,integer,integer,ctypes.c_double];lib.tetris_arena_edge.restype=integer
            lib.tetris_arena_select.argtypes=[pointer,integer,int_array,double_array,double_array,integer,*([ctypes.c_double]*4)]
            lib.tetris_arena_select.restype=integer
            lib.tetris_arena_backup.argtypes=[pointer,int_array,integer,ctypes.c_double,ctypes.c_double,double_ptr]
            lib.tetris_arena_backup.restype=integer
            lib.tetris_arena_edge_stats.argtypes=[pointer,integer,ctypes.POINTER(integer),double_ptr]
            lib.tetris_arena_edge_stats.restype=integer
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
                abi=9 if actual=='native' else None,
                full_native=full_enabled(),reroot=reroot_enabled(),
                packed_search=packed_enabled(),native_arena=arena_enabled(),
                v12_features=sorted(_v12_features) if fast_engine() else [],
                mcts_precision=_mcts_precision,
                v13_features=sorted(_v13_features) if fast_engine() else [],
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


def _enumerate_impl(data,height,width,shape_key,kick_key,x,y,r,rotate,depth,bits,soft,initial_rotate,with_paths):
    packed=width==10 and len(data)==height*2
    board=np.frombuffer(data,dtype=np.uint16 if packed else np.uint8)
    if not packed:board=board.reshape(height,width)
    shapes=_shape_array(shape_key);kicks,counts=_kick_arrays(kick_key)
    capacity=(height+8)*(width+8)*4*3
    metadata=np.empty((capacity,6),dtype=np.int32)
    path_capacity=capacity*(height+16+depth*5) if with_paths else 0
    paths=np.empty(max(1,path_capacity),dtype=np.uint8)
    params=(board,height,width,shapes,kicks,counts,x,y,r,rotate,depth)
    if bits:
        fn=_library.tetris_enumerate_rows if packed else _library.tetris_enumerate_bitparallel
        count=fn(*params,int(soft),int(initial_rotate),metadata,capacity,paths,path_capacity)
    else:
        count=_library.tetris_enumerate(*params,metadata,capacity,paths,len(paths))
    if count<0:raise RuntimeError(f'Native placement search failed with status {count}')
    return tuple(((x,y),rotation*90,('', 'other','rotate')[last],
                  paths[offset:offset+length].tobytes().decode('ascii') if with_paths else None)
                 for x,y,rotation,last,offset,length in metadata[:count].tolist())


_cached_enumerate=lru_cache(maxsize=512)(_enumerate_impl)


def clear_move_cache():
    _cached_enumerate.cache_clear()


def _enumerate(env,soft,with_paths=True):
    if backend()=='python':return None
    if not 0<=env.MAX_DEPTH<=64 or not env.is_valid_position(
        TETROMINOS[env.current_piece][env.current_rotation],env.current_pos):return None
    if isinstance(env.board,PackedBoard) and movegen()=='bitparallel':
        height,width=len(env.board),10
        data=env.board.data
    else:
        board=np.ascontiguousarray(np.asarray(env.board)==env.MAP_BLOCK,dtype=np.uint8)
        height,width=board.shape
        data=board.tobytes()
    if not (4<=height<=128 and 4<=width<=128):return None
    bits=movegen()=='bitparallel' and width==10 and height<=60
    if not soft and not bits:return None
    # The legacy enumerator always produces complete paths.
    with_paths=bool(with_paths or not bits)
    shape_key=_shape_key(env.current_piece)
    shapes=_shape_array(shape_key)
    if shapes.shape!=(4,4,2) or np.any(shapes<0) or np.any(shapes>3):return None
    kicks=_kick_key(env)
    if kicks is None:return None
    params=(data,height,width,shape_key,kicks,*map(int,env.current_pos),
            env.current_rotation//90,int(env.current_piece!=6),env.MAX_DEPTH,bits,soft,
            bool(not soft and env.last_move=='rotate'),with_paths)
    fn=_cached_enumerate if fast_engine() else _enumerate_impl
    return [(p,r,last,list(seq) if seq is not None else None) for p,r,last,seq in fn(*params)]


def enumerate_placements(env,*,with_paths=True):
    return _enumerate(env,True,with_paths)


def enumerate_restricted(env,*,with_paths=True):
    return _enumerate(env,False,with_paths) if fast_engine() and movegen()=='bitparallel' else None


def landing_key(piece,pos,rotation,last):
    """Rule-equivalent geometry on one board; conservatively keep T spin classes."""
    cells=tuple(sorted((pos[0]+dx,pos[1]+dy) for dx,dy in TETROMINOS[piece][rotation]))
    return cells, bool(piece==1 and last=='rotate')


def deduplicate_landings(env,placements):
    # Called separately for current and hold; never merge those branches.
    # Different action encodings can have different CNN scores. First witness
    # wins here, a deliberate approximation to the old policy ranking.
    unique={}
    for p,r,last,seq in placements:
        key=landing_key(env.current_piece,p,r,last)
        if key not in unique:unique[key]=(p,r,last,seq)
    return list(unique.values())


def set_exact_kernels(enabled):
    """Opt-in: keep legacy candidate encoding and replay as the reference."""
    global _exact_kernels
    if enabled and backend() != 'native':
        raise RuntimeError('Exact native kernels require a rebuilt native backend')
    _exact_kernels = bool(enabled)


def exact_kernels():
    return _exact_kernels and backend() == 'native'


def _geometry_impl(data,height,hidden,shape_key,poses):
    packed=len(data)==height*2
    board=np.frombuffer(data,dtype=np.uint16 if packed else np.uint8)
    if not packed:board=board.reshape(height,10)
    shapes=_shape_array(shape_key)
    count=len(poses)
    placed=np.empty((count,height,10),dtype=np.uint8)
    cleared=np.empty_like(placed)
    stats=np.empty((count,4),dtype=np.int32)
    fn=_library.tetris_candidate_rows if packed else _library.tetris_candidate_geometry
    status=fn(board,height,hidden,shapes,
                np.asarray(poses,dtype=np.int32),count,placed,cleared,stats)
    if status!=0:raise RuntimeError(f'Native candidate geometry failed with status {status}')
    return placed,cleared,stats


@lru_cache(maxsize=256)
def _cached_geometry(data,height,hidden,shape_key,poses):
    result=_geometry_impl(data,height,hidden,shape_key,poses)
    for array in result:array.flags.writeable=False
    return result


def clear_geometry_cache():
    _cached_geometry.cache_clear()


def geometry_cache_info():
    return _cached_geometry.cache_info()


def candidate_geometry(env, placements):
    if not exact_kernels() or not placements:return None
    if isinstance(env.board,PackedBoard):
        height=len(env.board);data=env.board.data
    else:
        board=np.asarray(env.board)
        if board.ndim!=2 or board.shape[1]!=10 or np.any((board!=0)&(board!=1)):return None
        board=np.ascontiguousarray(board,dtype=np.uint8)
        height=len(board);data=board.tobytes()
    if not 4<=height<=128 or not 0<=env.hidden_rows<height:return None
    poses=tuple((p[0],p[1],r//90) for p,r,_,_ in placements)
    args=(data,height,env.hidden_rows,_shape_key(env.current_piece))
    if not v12_enabled('geometry') or height!=22 or len(poses)>512:
        return _geometry_impl(*args,poses)
    # Geometry is independent of queue, hold history, rules, and RNG.
    # Sort unique poses so different orders and duplicate counts share exact work.
    unique=tuple(sorted(set(poses)))
    geometry=_cached_geometry(*args,unique)
    if poses==unique:return geometry
    by_pose={pose:i for i,pose in enumerate(unique)}
    indices=[by_pose[pose] for pose in poses]
    return tuple(array[indices] for array in geometry)

def replay_landing(env, sequence):
    if not exact_kernels() or not sequence or any(k not in ('a','d','s','q','e',' ') for k in sequence):
        return None
    packed=isinstance(env.board,PackedBoard)
    if packed:
        board=env.board.rows;height,width=len(board),10
    else:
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
    fn=_library.tetris_replay_rows if packed else _library.tetris_replay_landing
    status=fn(board,height,width,shapes,kicks,counts,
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
    packed=isinstance(env.board,PackedBoard)
    if packed:board=env.board.rows
    else:
        board=np.asarray(env.board)
        if board.ndim!=2 or board.shape[1]!=10 or not 4<=len(board)<=60 or np.any((board!=0)&(board!=1)):
            return None
        board=np.ascontiguousarray(board,dtype=np.uint8)
    out=np.empty_like(board);stats=np.empty(3,dtype=np.int32)
    shape=_shapes(env.current_piece)[env.current_rotation//90]
    corners=np.asarray(TSPIN_CHECK[env.current_rotation],dtype=np.int32)
    fn=_library.tetris_lock_rows if packed else _library.tetris_lock_geometry
    status=fn(board,len(board),shape,*map(int,env.current_pos),
                  int(env.current_piece==1),int(env.last_move=='rotate'),corners,out,stats)
    if status!=0:return None
    lines,spin,perfect=map(int,stats)
    return (PackedBoard.from_rows(out) if packed else out.tolist()),lines,('No','T Mini','T Full')[spin],bool(perfect)


def search_garbage(env,state):
    """Resolve a sampled branch with a compact native RNG; no actual-game draws."""
    if not fast_engine() or hasattr(env,'garbage_origin'):
        return None
    if not env.pending:
        env.last_sent=env.last_attack;env.last_cancelled=env.last_received=0
        env.sent+=env.last_sent
        if not env.is_valid_position(env._get_rotated_piece(env.current_rotation),env.current_pos):env.game_over=True
        return state
    packed=isinstance(env.board,PackedBoard)
    if packed:board=env.board.rows.copy()
    else:
        board=np.asarray(env.board)
        if board.ndim!=2 or board.shape[1]!=10 or not 4<=len(board)<=60 or np.any((board!=0)&(board!=1)):
            return None
        board=np.array(board,dtype=np.uint8,order='C',copy=True)
    pending=np.asarray([p.lines for p in env.pending],dtype=np.int32)
    due=np.asarray([p.due for p in env.pending],dtype=np.float64)
    rng=ctypes.c_uint64(state);stats=np.empty(4,dtype=np.int32)
    fn=_library.tetris_garbage_rows if packed else _library.tetris_search_garbage
    status=fn(board,len(board),pending,due,len(pending),
            int(env.last_attack),env.last_lines,int(env.rules.block_on_clear),env.rules.receive_cap,
            env.clock,env.rules.messiness,ctypes.byref(rng),stats)
    if status!=0:return None
    sent,cancelled,received,overflow=map(int,stats)
    env.pending=[type(p)(int(n),p.due) for p,n in zip(env.pending,pending) if n]
    env.board=PackedBoard.from_rows(board) if packed else board.tolist()
    env.last_sent=sent;env.last_cancelled=cancelled;env.last_received=received
    env.sent+=sent;env.cancelled+=cancelled;env.received+=received
    env.game_over=env.game_over or bool(overflow) or not env.is_valid_position(
        env._get_rotated_piece(env.current_rotation),env.current_pos)
    return rng.value

def packed_potential(board,hidden):
    """Same recovery potential as learning.py without unpacking the board."""
    stats=np.empty(3,dtype=np.int32)
    if _library.tetris_rows_health(board.rows,len(board),hidden,stats)!=0:
        raise RuntimeError('Invalid packed board health input')
    holes,buried,height=map(int,stats)
    return -min(4.,.04*holes+.005*buried+.015*max(0,height-12)**2)

class NativeArena:
    """Own native contiguous node/edge statistics for one MCTS decision."""
    __slots__=('_handle','_lib')
    def __init__(self,capacity=512):
        self._lib=_library
        self._handle=self._lib.tetris_arena_create(capacity)
        if not self._handle:raise MemoryError('Cannot allocate native MCTS arena')
    def close(self):
        if self._handle:
            self._lib.tetris_arena_destroy(self._handle);self._handle=None
    def __del__(self):
        if getattr(self,'_handle',None):self.close()
    def node(self):
        n=self._lib.tetris_arena_node(self._handle)
        if n<0:raise MemoryError('Cannot allocate MCTS node')
        return n
    def edge(self,node,action,reward):
        e=self._lib.tetris_arena_edge(self._handle,node,action,reward)
        if e<0:raise RuntimeError('Cannot allocate MCTS edge')
        return e
    def select(self,node,order,q,prior,potential,exploration,k,alpha):
        result=self._lib.tetris_arena_select(self._handle,node,order,q,prior,len(order),
                                             potential,exploration,k,alpha)
        if result<0:raise RuntimeError('Native PUCT failed')
        return result
    def backup(self,path,value,gamma):
        ids=np.asarray(path,dtype=np.int32)
        result=ctypes.c_double()
        if self._lib.tetris_arena_backup(self._handle,ids,len(ids),value,gamma,ctypes.byref(result))!=0:
            raise RuntimeError('Native backup failed')
        return result.value
    def edge_stats(self,edge):
        n=ctypes.c_int();total=ctypes.c_double()
        if self._lib.tetris_arena_edge_stats(self._handle,edge,ctypes.byref(n),ctypes.byref(total))!=0:
            raise RuntimeError('Invalid native edge')
        return n.value,total.value
