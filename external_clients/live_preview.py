"""Passive calibrated board preview. Never reconstructs a playable state or sends keys."""
from dataclasses import dataclass

import numpy as np
import cv2

from .visual_client import DetectionError, HUES, crop, piece_in_box
from . import jstris_palette


@dataclass(frozen=True)
class PreviewFrame:
    cells: np.ndarray  # -1 empty, -2 unknown, 0..6 solid, 7..13 ghost, 14 garbage
    hold: int | None
    queue: tuple
    first_unknown_rgb: tuple | None = None
    status: str = 'Raw board (unverified)'
    meter_fraction: float | None = None
    opponent_cells: np.ndarray | None = None

    @property
    def garbage_count(self):
        return int(np.count_nonzero(self.cells == jstris_palette.GARBAGE))

    @property
    def unknown_count(self):
        return int(np.count_nonzero(self.cells == -2))


def preview_color_ids(rgb):
    """Conservative display-only palette; unknown colors stay unknown."""
    hsv = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2HSV)
    delta = np.abs(hsv[..., 0, None].astype(float) - HUES)
    delta = np.minimum(delta, 180 - delta)
    labels = delta.argmin(-1).astype(np.int8)
    labels[(hsv[..., 1] < 110) | (hsv[..., 2] < 100) | (delta.min(-1) > 9)] = -2
    labels[hsv[..., 2] < 55] = -1
    return labels


def preview_cells(image, rect):
    """Vote on each cell independently; retain readable cells on a bad frame."""
    patch = crop(image, rect)
    height, width = patch.shape[:2]
    labels = preview_color_ids(patch)
    cells = np.full((20, 10), -2, dtype=np.int8)
    for r in range(20):
        y0, y1 = int((r + .3) * height / 20), int((r + .7) * height / 20)
        for c in range(10):
            x0, x1 = int((c + .3) * width / 10), int((c + .7) * width / 10)
            sample = labels[y0:y1, x0:x1].ravel()
            if not sample.size:
                continue
            votes = np.bincount(sample.astype(int) + 2, minlength=9)
            best = int(votes.argmax())
            if votes[best] >= .8 * sample.size:
                cells[r, c] = best - 2
    return cells


def _piece(image, rect, empty_allowed=False, client=None):
    try:
        return piece_in_box(image, rect, empty_allowed=empty_allowed, client=client)
    except DetectionError:
        return None


def preview_frame(image, config):
    """Allow partial board/hold/preview recognition; do not guess active pose."""
    if len(config['queue']) != 5:
        raise DetectionError('Exactly five preview rectangles must be calibrated')
    client = config.get('client')
    cells = (jstris_palette.classify_board(crop(image, config['board']))
             if client == 'jstris' else preview_cells(image, config['board']))
    # Report the median RGB at the first uncertain cell, rather than silently
    # treating a ghost, shadow, animation or off-palette pixel as empty.
    unknown = np.argwhere(cells == -2)
    first_rgb = None
    if len(unknown):
        r, c = map(int, unknown[0])
        patch = crop(image, config['board'])
        h, w = patch.shape[:2]
        sample = patch[int((r+.3)*h/20):int((r+.7)*h/20),
                       int((c+.3)*w/10):int((c+.7)*w/10)]
        if sample.size:
            first_rgb = tuple(map(int, np.median(sample.reshape(-1, 3), axis=0)))
    hold = _piece(image, config['hold'], empty_allowed=True, client=client)
    queue = tuple(_piece(image, box, client=client) for box in config['queue'])
    status = jstris_palette.frame_status(cells, hold, queue)
    meter_fraction = None
    opponent_cells = None
    if 'garbage_meter' in config and 'garbage_meter_reference' in config:
        from .calibration_regions import meter_change
        try:
            meter_fraction = meter_change(image,config['garbage_meter'],config['garbage_meter_reference'])
        except ValueError:
            pass
    if 'opponent_board' in config:
        opponent_cells = (jstris_palette.classify_board(crop(image,config['opponent_board']))
                          if client == 'jstris' else preview_cells(image,config['opponent_board']))
    return PreviewFrame(cells, hold, queue, first_rgb, status, meter_fraction, opponent_cells)


def capture_preview(config, client):
    """Read the calibrated regions of the desktop regardless of foreground focus.

    No window activation or keyboard calls. If obscured, results are only raw
    pixels, not a verified game state. Absolute regions require recalibration
    after movement or resizing.
    """
    from .jstris_visual import screenshot

    if config.get('client', 'jstris') != client:
        raise DetectionError('Wrong calibration profile; recalibrate this client')
    image = screenshot()
    if list(image.shape[:2]) != config['screen_size']:
        raise DetectionError('Screen geometry changed; recalibrate')
    return preview_frame(image, {**config, 'client': client})
