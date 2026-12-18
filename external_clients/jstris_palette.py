"""Measured Jstris palette for passive observations and verified solo diagnostics."""
import numpy as np

SOLID = np.array([[15,155,215],[175,41,138],[227,91,2],[33,65,198],
                  [215,15,55],[89,177,1],[227,159,2]], dtype=np.int16)
GHOST = SOLID // 2
GARBAGE_RGB = np.array([153,153,153], dtype=np.int16)
PALETTE = np.concatenate([SOLID, GHOST, GARBAGE_RGB[None,:]])
EMPTY, UNKNOWN, GARBAGE = -1, -2, 14


def pixel_ids(rgb):
    """Return -2 unknown, -1 black background, 0..6 solid, 7..13 ghost, 14 garbage."""
    pixels = np.asarray(rgb, dtype=np.int16)
    distances = np.max(np.abs(pixels[..., None, :] - PALETTE), axis=-1)
    labels = distances.argmin(axis=-1).astype(np.int8)
    labels = np.where(distances.min(axis=-1) > 12, UNKNOWN, labels)
    return np.where(pixels.max(axis=-1) <= 8, EMPTY, labels).astype(np.int8)


def classify_board(patch):
    """Vote within central 40% of each cell; mixed cells remain unknown."""
    h, w = patch.shape[:2]
    cells = np.full((20, 10), UNKNOWN, dtype=np.int8)
    for r in range(20):
        for c in range(10):
            sample = patch[int((r+.3)*h/20):int((r+.7)*h/20),
                           int((c+.3)*w/10):int((c+.7)*w/10)]
            if not sample.size:
                continue
            labels = pixel_ids(sample)
            votes = np.bincount(labels.ravel()+2, minlength=17)
            best = int(votes.argmax())
            if votes[best] >= .8*labels.size:
                cells[r,c] = best-2
    return cells


def classify_slot(patch, empty_allowed=False):
    """Slot identities use solid colors only; mixtures are not guessed."""
    labels = pixel_ids(patch).ravel()
    valid = labels[(labels >= 0) & (labels < 7)]
    if valid.size < max(8, labels.size*.015):
        return EMPTY if empty_allowed and np.mean(labels == EMPTY) > .9 else None
    counts = np.bincount(valid, minlength=7)
    best = int(counts.argmax())
    return best if counts[best] >= .9*valid.size else None


def frame_status(cells, hold, queue):
    """Display-only status, not a certification of game mode or playable state."""
    if np.any(cells == UNKNOWN):
        return 'Overlay or uncertain board'
    if np.any(cells == GARBAGE):
        return 'Gray garbage visible (unverified)'
    if hold is None or any(piece is None for piece in queue):
        return 'Waiting for readable hold and previews'
    if not np.any((cells >= 0) & (cells < 7)):
        return 'Empty board / waiting for visible piece'
    return 'Readable board (unverified)'
