"""Offline Jstris board reconciliation. No screen capture or keyboard input.

Inputs are already-classified locked boards (not boards with active pieces).
Only accept exact, uniquely determined upward shifts with newly inserted rows.
This deliberately does not infer pending garbage, spin history or lock timing.
"""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class GarbageShift:
    rows: int
    holes: tuple[int, ...]


def classify_cell(rgb, palette, garbage_rgb, empty_rgb, tolerance=25., margin=8.):
    """Classify an RGB cell sample against *calibrated* colors; -2=unknown.

    IDs 0..6 are piece colors, 7 is garbage, -1 is empty. RGB references
    must be sampled from the same client skin. Never treat all gray as garbage.
    """
    refs = np.asarray([empty_rgb, *palette, garbage_rgb], dtype=float)
    if refs.shape != (9, 3):
        raise ValueError('Expected seven piece colors, empty and garbage RGB')
    sample = np.asarray(rgb, dtype=float)
    if sample.shape != (3,) or not np.isfinite(sample).all() or not np.isfinite(refs).all():
        raise ValueError('Expected finite RGB triples')
    distances = np.linalg.norm(refs - sample, axis=1)
    order = np.argsort(distances)
    a, b = order[:2]
    if distances[a] > tolerance or distances[b] - distances[a] < margin:
        return -2
    return int(a) - 1


def infer_garbage_shift(before, after, max_rows=12):
    """Return the unique shift, or None if ambiguous/unexplained.

    Both arrays use -1=empty, 0..6=pieces, 7=garbage. Preserve colors in
    the surviving stack, require one hole in each new garbage row, reject
    hidden occupancy (top rows must be empty before the shift). No lock or
    clear may occur between these snapshots.
    """
    before, after = np.asarray(before), np.asarray(after)
    if before.shape != (20, 10) or after.shape != (20, 10):
        raise ValueError('Expected 20x10 locked boards')
    if not np.isin(before, range(-1, 8)).all() or not np.isin(after, range(-1, 8)).all():
        raise ValueError('Unknown cell label')
    if not 0 <= max_rows < 20:
        raise ValueError('Invalid maximum shift')
    matches = []
    if np.array_equal(before, after):
        matches.append(GarbageShift(0, ()))
    for n in range(1, max_rows + 1):
        if np.any(before[:n] != -1) or not np.array_equal(before[n:], after[:-n]):
            continue
        holes = []
        for row in after[-n:]:
            empty = np.flatnonzero(row == -1)
            if len(empty) != 1 or np.count_nonzero(row == 7) != 9:
                break
            holes.append(int(empty[0]))
        else:
            matches.append(GarbageShift(n, tuple(holes)))
    return matches[0] if len(matches) == 1 else None


def reconcile_observed_lock(before, placed_cells, piece, after, max_rows=12):
    """Offline diagnostic for an already-observed lock, clears, then insertion.

    Inputs are two separated locked boards in the existing -1/0..6/7
    convention and four independently observed landing cells (row,column).
    Does not infer a landing, send input, or recover a live session.
    Return None if the observed transition is not uniquely explained.
    """
    before, after = np.asarray(before), np.asarray(after)
    if before.shape!=(20,10) or after.shape!=(20,10):
        raise ValueError('Expected 20x10 locked boards')
    if not np.isin(before,range(-1,8)).all() or not np.isin(after,range(-1,8)).all():
        raise ValueError('Unknown cell label')
    if type(piece) is not int or not 0<=piece<=6:
        raise ValueError('Expected observed piece identity')
    cells = list(placed_cells)
    if len(cells)!=4 or len(set(map(tuple,cells)))!=4:
        raise ValueError('Expected four observed landing cells')
    placed = before.copy()
    for r,c in cells:
        if not 0<=r<20 or not 0<=c<10 or placed[r,c]!=-1:
            return None
        placed[r,c]=piece
    full=np.all(placed!=-1,axis=1)
    lines=int(full.sum())
    if lines>4:return None
    cleared=np.vstack((np.full((lines,10),-1,dtype=placed.dtype),placed[~full]))
    shift=infer_garbage_shift(cleared,after,max_rows)
    return None if shift is None else {'cleared_lines':lines,'inserted_rows':shift.rows,
                                       'holes':shift.holes}
