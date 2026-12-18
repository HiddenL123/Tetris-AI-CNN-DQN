"""Measured Jstris palette for passive observations and verified solo diagnostics."""
from functools import lru_cache
import numpy as np

SOLID = np.array([[15,155,215],[175,41,138],[227,91,2],[33,65,198],
                  [215,15,55],[89,177,1],[227,159,2]], dtype=np.int16)
GHOST = SOLID // 2
GARBAGE_RGB = np.array([153,153,153], dtype=np.int16)
PALETTE = np.concatenate([SOLID, GHOST, GARBAGE_RGB[None,:]])
EMPTY, UNKNOWN, GARBAGE = -1, -2, 14


def _reference_pixel_ids(rgb):
    """Original distance calculation; preserve behavior for non-uint8 input."""
    pixels = np.asarray(rgb, dtype=np.int16)
    distances = np.max(np.abs(pixels[..., None, :] - PALETTE), axis=-1)
    labels = distances.argmin(axis=-1).astype(np.int8)
    labels = np.where(distances.min(axis=-1) > 12, UNKNOWN, labels)
    return np.where(pixels.max(axis=-1) <= 8, EMPTY, labels).astype(np.int8)


@lru_cache(maxsize=1)
def _rgb_lookup():
    """Exact uint8 classification table, including tie order and black override."""
    table = np.full((256, 256, 256), UNKNOWN, dtype=np.int8)
    best = np.full(table.shape, 13, dtype=np.uint8)
    for label, reference in enumerate(PALETTE):
        ranges = [np.arange(max(0, int(v)-12), min(255, int(v)+12)+1,
                            dtype=np.int16) for v in reference]
        region = tuple(slice(int(a[0]), int(a[-1])+1) for a in ranges)
        dr, dg, db = [np.abs(a-v) for a,v in zip(ranges, reference)]
        distance = np.maximum(np.maximum(dr[:,None,None], dg[None,:,None]), db[None,None,:])
        previous = best[region]
        improved = distance < previous
        table[region][improved] = label
        previous[improved] = distance[improved]
    table[:9,:9,:9] = EMPTY
    table.flags.writeable = False
    return table


def pixel_ids(rgb):
    """Return -2 unknown, -1 black, 0..6 solid, 7..13 ghost, 14 garbage."""
    pixels = np.asarray(rgb)
    if pixels.dtype != np.uint8:
        return _reference_pixel_ids(pixels)
    if pixels.ndim < 1 or pixels.shape[-1] != 3:
        raise ValueError('Expected RGB triples')
    return _rgb_lookup()[pixels[...,0], pixels[...,1], pixels[...,2]]


@lru_cache(maxsize=16)
def _sample_layout(h, w):
    def axis(size, n):
        spans = [np.arange(int((i+.3)*size/n), int((i+.7)*size/n),
                           dtype=np.intp) for i in range(n)]
        return np.concatenate(spans), np.repeat(np.arange(n,dtype=np.intp),
                                                [len(s) for s in spans])
    ys, rows = axis(h,20)
    xs, cols = axis(w,10)
    return ys, xs, 10*rows[:,None]+cols


def classify_board(patch):
    """Identical central 40% sampling and 80% voting, using compiled NumPy."""
    h,w = patch.shape[:2]
    ys,xs,ids = _sample_layout(h,w)
    labels = pixel_ids(patch[np.ix_(ys,xs)])
    votes = np.bincount((17*ids+labels+2).ravel(),minlength=3400).reshape(200,17)
    sizes = votes.sum(axis=1)
    best = votes.argmax(axis=1)
    return np.where((sizes>0)&(votes.max(axis=1)>=.8*sizes),
                    best-2,UNKNOWN).astype(np.int8).reshape(20,10)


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


def possible_round_end(patch):
    """Conservative signature of the dimmed Jstris placement overlay.

    The recorded end screen contains broad RGB106 gray, a dark center
    band, and orange/white text. This is only a reason to stop: it does
    not certify a result, infer rank, or interpret the overlay as blocks.
    Unrecognized overlays still fail the normal palette checks.
    """
    rgb=np.asarray(patch,dtype=np.int16)
    if rgb.ndim!=3 or rgb.shape[2]!=3 or min(rgb.shape[:2])<40:
        return False
    h,w=rgb.shape[:2]
    dim=np.max(np.abs(rgb-106),axis=2)<=5
    if float(dim.mean())<.35:
        return False
    middle=rgb[h*3//8:h*5//8,w//8:w*7//8]
    r,g,b=np.moveaxis(middle,-1,0)
    dark=(np.max(np.abs(middle-35),axis=2)<=8)
    orange=(r>160)&(g>80)&(g<200)&(b<70)
    white=np.min(middle,axis=2)>190
    return bool(dark.mean()>.20 and orange.mean()>.002 and white.mean()>.002)
