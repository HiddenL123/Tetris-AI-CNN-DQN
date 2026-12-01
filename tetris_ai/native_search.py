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
            if lib.tetris_search_abi() != 1:
                raise OSError('Native search ABI mismatch; rebuild the module')
            byte_array = np.ctypeslib.ndpointer(dtype=np.uint8, flags='C_CONTIGUOUS')
            int_array = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
            integer = ctypes.c_int
            lib.tetris_enumerate.argtypes = [byte_array, integer, integer, int_array, int_array,
                                           int_array, *([integer] * 5), int_array, integer,
                                           byte_array, integer]
            lib.tetris_enumerate.restype = integer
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


def enumerate_placements(env):
    """Return ordered (position, rotation, last-move, sequence), or None for Python."""
    if backend() == 'python':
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
    count = _library.tetris_enumerate(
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
