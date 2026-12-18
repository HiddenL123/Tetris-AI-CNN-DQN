"""Passive calibrated board preview. Never reconstructs a playable state or sends keys."""
from dataclasses import dataclass

import numpy as np

from .visual_client import DetectionError, color_ids, crop, piece_in_box


@dataclass(frozen=True)
class PreviewFrame:
    cells: np.ndarray  # -1 empty, -2 unknown, 0..6 recognized piece colors
    hold: int | None
    queue: tuple

    @property
    def unknown_count(self):
        return int(np.count_nonzero(self.cells == -2))


def preview_cells(image, rect):
    """Vote on each cell independently; retain readable cells on a bad frame."""
    patch = crop(image, rect)
    height, width = patch.shape[:2]
    labels = color_ids(patch)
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


def _piece(image, rect, empty_allowed=False):
    try:
        return piece_in_box(image, rect, empty_allowed=empty_allowed)
    except DetectionError:
        return None


def preview_frame(image, config):
    """Allow partial board/hold/preview recognition; do not guess active pose."""
    if len(config['queue']) != 5:
        raise DetectionError('Exactly five preview rectangles must be calibrated')
    return PreviewFrame(
        preview_cells(image, config['board']),
        _piece(image, config['hold'], empty_allowed=True),
        tuple(_piece(image, box) for box in config['queue']),
    )


def capture_preview(config, client):
    """Capture only the calibrated, focused window; no keyboard API is invoked."""
    from .jstris_visual import windows, title, geometry, screenshot, check_client

    if config.get('client', 'jstris') != client:
        raise DetectionError('Wrong calibration profile; recalibrate this client')
    user = windows()
    hwnd = user.GetForegroundWindow()
    check_client(title(user, hwnd), client)
    if geometry(user, hwnd) != config['window_rect']:
        raise DetectionError('Window moved or resized; recalibrate')
    image = screenshot()
    if list(image.shape[:2]) != config['screen_size']:
        raise DetectionError('Screen geometry changed; recalibrate')
    # Discard a screenshot if focus or geometry changed during capture.
    if user.GetForegroundWindow() != hwnd:
        raise DetectionError('Focus changed during capture; waiting for next frame')
    check_client(title(user, hwnd), client)
    if geometry(user, hwnd) != config['window_rect']:
        raise DetectionError('Window moved during capture; recalibrate')
    return preview_frame(image, config)
