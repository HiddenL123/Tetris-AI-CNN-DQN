"""Single-writer guards for resumable dataset jobs (released on process exit)."""
from contextlib import contextmanager
from pathlib import Path
import os


@contextmanager
def writer_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        if stream.tell() == 0:
            stream.write(b'0'); stream.flush()
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f'Another writer holds {path}') from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def board_key(board):
    """Visible binary geometry, independent of queue and battle context."""
    return tuple(tuple(int(bool(x)) for x in row) for row in board.board[board.hidden_rows:])


def next_shard_index(folder):
    """Never overwrite an uncommitted shard left by a killed process."""
    indices=[int(p.stem[5:]) for p in Path(folder).glob('game_*')
             if p.suffix in ('.pt','.json') and p.stem[5:].isdigit()]
    return max(indices,default=-1)+1
