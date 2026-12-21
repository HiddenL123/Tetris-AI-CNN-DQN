"""Optional C++ path enumeration with the unchanged Python search as fallback."""
import ctypes
import hashlib
import os
import sys
from pathlib import Path

import numpy as np

from .tetris import TETROMINOS

SOURCE = Path(__file__).with_name('native') / 'search.cpp'
# Use the verified local module when available; fresh checkouts work in Python.
_mode = os.environ.get('TETRIS_SEARCH_BACKEND', 'auto')
_library = None
_loaded = False
_load_error = None
_exact_kernels = os.environ.get('TETRIS_EXACT_NATIVE', '0') == '1'
_movegen = os.environ.get('TETRIS_MOVEGEN', 'bfs')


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
            if lib.tetris_search_abi() != 3:
                raise OSError('Native search ABI mismatch; rebuild the module')
            byte_array = np.ctypeslib.ndpointer(dtype=np.uint8, flags='C_CONTIGUOUS')
            int_array = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
            integer = ctypes.c_int
            lib.tetris_enumerate.argtypes = [byte_array, integer, integer, int_array, int_array,
                                           int_array, *([integer] * 5), int_array, integer,
                                           byte_array, integer]
            lib.tetris_enumerate.restype = integer
            lib.tetris_enumerate_bitparallel.argtypes = lib.tetris_enumerate.argtypes
            lib.tetris_enumerate_bitparallel.restype = integer
            lib.tetris_candidate_geometry.argtypes = [byte_array, integer, integer, int_array,
                                                       int_array, integer, byte_array, byte_array, int_array]
            lib.tetris_candidate_geometry.restype = integer
            lib.tetris_replay_landing.argtypes = [byte_array, integer, integer, int_array, int_array,
                                                  int_array, *([integer]*4), byte_array, integer, int_array]
            lib.tetris_replay_landing.restype = integer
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


def enumerate_placements(env):
    """Return ordered (position, rotation, last-move, sequence), or None for Python."""
    if backend() == 'python':
        if movegen() == 'bitparallel':
            raise RuntimeError('Bit-parallel movegen requires native backend')
        return None
    # Restrict the native ABI to its verified tetromino/board bounds.
    if not 0 <= env.MAX_DEPTH <= 64 or not env.is_valid_position(
            TETROMINOS[env.current_piece][env.current_rotation], env.current_pos):
        return None
    board = np.ascontiguousarray(np.asarray(env.board) == env.MAP_BLOCK, dtype=np.uint8)
    height, width = board.shape
    if not (4 <= height <= 128 and 4 <= width <= 128):
        return None
    shapes = np.asarray([TETROMINOS[env.current_piece][r] for r in (0, 90, 180, 270)], dtype=np.int32)
    if shapes.shape != (4, 4, 2) or np.any(shapes < 0) or np.any(shapes > 3):
        return None
    table = env.KICKS.get(env.current_piece, env.KICKS['default'])
    kicks = np.zeros((4, 2, 5, 2), dtype=np.int32)
    counts = np.empty((4, 2), dtype=np.int32)
    for r in range(4):
        for direction, delta in enumerate((1, -1)):
            offsets = table.get((r * 90, ((r + delta) % 4) * 90), [(0, 0)])
            if not 1 <= len(offsets) <= 5 or any(abs(v) > 4 for pair in offsets for v in pair):
                return None
            counts[r, direction] = len(offsets)
            kicks[r, direction, :len(offsets)] = offsets
    capacity = (height + 8) * (width + 8) * 4 * 3
    metadata = np.empty((capacity, 6), dtype=np.int32)
    paths = np.empty(capacity * (height + 16 + env.MAX_DEPTH * 5), dtype=np.uint8)
    use_bits = movegen() == 'bitparallel' and width == 10 and height <= 60
    enumerate_fn = _library.tetris_enumerate_bitparallel if use_bits else _library.tetris_enumerate
    count = enumerate_fn(
        board, height, width, shapes, kicks, counts, *map(int, env.current_pos),
        env.current_rotation // 90, int(env.current_piece != 6), env.MAX_DEPTH,
        metadata, capacity, paths, len(paths))
    if count < 0:
        raise RuntimeError(f'Native placement search failed with status {count}')
    result = []
    for x, y, rotation, last, offset, length in metadata[:count].tolist():
        sequence = list(paths[offset:offset + length].tobytes().decode('ascii'))
        result.append(((x, y), rotation * 90, ('', 'other', 'rotate')[last], sequence))
    return result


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
    shapes = np.asarray([TETROMINOS[env.current_piece][r] for r in (0,90,180,270)],dtype=np.int32)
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
    shapes=np.asarray([TETROMINOS[env.current_piece][r] for r in (0,90,180,270)],dtype=np.int32)
    table=env.KICKS.get(env.current_piece,env.KICKS['default'])
    kicks=np.zeros((4,2,5,2),dtype=np.int32)
    counts=np.empty((4,2),dtype=np.int32)
    for r in range(4):
        for direction,delta in enumerate((1,-1)):
            offsets=table.get((r*90,((r+delta)%4)*90),[(0,0)])
            if not 1<=len(offsets)<=5 or any(abs(v)>4 for pair in offsets for v in pair):
                return None
            counts[r,direction]=len(offsets);kicks[r,direction,:len(offsets)]=offsets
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
