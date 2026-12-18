"""Fail-closed redaction for external-client diagnostic screenshots."""
import numpy as np

MASK_GRAY = 128


def mask_screenshot(image, config):
    """Keep exact selected pixels in place; replace everything else with gray.

    Validate every rectangle before copying any pixels. Never return an
    unmasked image on malformed or stale calibration.
    """
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError('Expected an RGB uint8 screenshot')
    if list(image.shape[:2]) != config['screen_size']:
        raise ValueError('Screen geometry changed; screenshot withheld')
    if len(config['queue']) != 5:
        raise ValueError('Expected five calibrated preview regions')
    h, w = image.shape[:2]
    regions = [config['board'], config['hold'], *config['queue']]
    regions.extend(config[k] for k in ('garbage_meter','opponent_board') if k in config)
    boxes = []
    for rect in regions:
        if len(rect) != 4 or any(type(v) is not int for v in rect):
            raise ValueError('Invalid calibration rectangle')
        x, y, rw, rh = rect
        if min(x,y) < 0 or min(rw,rh) < 2 or x+rw > w or y+rh > h:
            raise ValueError('Calibration outside screen; screenshot withheld')
        boxes.append((x,y,rw,rh))
    masked = np.full(image.shape, MASK_GRAY, dtype=np.uint8)
    for x,y,rw,rh in boxes:
        masked[y:y+rh,x:x+rw] = image[y:y+rh,x:x+rw]
    return masked
