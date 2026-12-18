"""Optional Windows capture backends, with unchanged absolute RGB coordinates."""
from contextlib import contextmanager
from contextvars import ContextVar
import ctypes
import sys

import numpy as np
from PIL import ImageGrab

_active_capture = ContextVar('active_capture', default=None)
BACKENDS = ('pillow', 'mss', 'mss-region')


def region_bounds(config):
    height,width = config['screen_size']
    regions = [config['board'],config['hold'],*config['queue']]
    regions.extend(config[k] for k in ('garbage_meter','opponent_board') if k in config)
    if len(config['queue']) != 5:
        raise ValueError('Five queue rectangles required')
    for rect in regions:
        if len(rect)!=4 or any(type(v) is not int for v in rect):
            raise ValueError('Invalid calibration rectangle')
        x,y,w,h=rect
        if min(x,y)<0 or min(w,h)<2 or x+w>width or y+h>height:
            raise ValueError('Calibration outside primary screen')
    x=min(r[0] for r in regions)
    y=min(r[1] for r in regions)
    right=max(r[0]+r[2] for r in regions)
    bottom=max(r[1]+r[3] for r in regions)
    return dict(left=x,top=y,width=right-x,height=bottom-y)


def mss_rgb(shot, region):
    pixels=np.asarray(shot)
    if pixels.dtype!=np.uint8 or pixels.shape!=(region['height'],region['width'],4):
        raise ValueError('Unexpected MSS screenshot dimensions or format')
    return np.ascontiguousarray(pixels[...,2::-1])


def _primary_size():
    if sys.platform!='win32':
        raise RuntimeError('MSS adapter requires Windows')
    user=ctypes.windll.user32
    return (int(user.GetSystemMetrics(1)),int(user.GetSystemMetrics(0)))


@contextmanager
def capture_scope(backend='pillow', config=None):
    """A fresh, synchronous capture per call. Never reuse stale frames."""
    if backend not in BACKENDS:
        raise ValueError('Unknown capture backend')
    if backend=='pillow':
        token=_active_capture.set(None)
        try:
            yield
        finally:
            _active_capture.reset(token)
        return
    try:
        import mss
    except ImportError as error:
        raise RuntimeError('Install the optional MSS backend: python -m pip install mss') from error
    if not config:
        raise ValueError('MSS requires a saved calibration')
    expected=tuple(config['screen_size'])
    bounds=region_bounds(config)
    with mss.mss() as source:
        if _primary_size()!=expected:
            raise ValueError('Primary screen geometry changed; recalibrate')
        primary=dict(left=0,top=0,width=expected[1],height=expected[0])
        if not any(all(m.get(k)==v for k,v in primary.items()) for m in source.monitors[1:]):
            raise ValueError('MSS primary monitor coordinates differ from calibration')
        region=bounds if backend=='mss-region' else primary
        def capture():
            if _primary_size()!=expected:
                raise ValueError('Primary screen geometry changed; recalibrate')
            rgb=mss_rgb(source.grab(region),region)
            if backend=='mss':
                return rgb
            # Preserve absolute coordinates used by calibration and redaction.
            # Pixels outside the captured bounding rectangle are synthetic gray.
            result=np.full((*expected,3),128,dtype=np.uint8)
            x,y=region['left'],region['top']
            result[y:y+region['height'],x:x+region['width']]=rgb
            return result
        token=_active_capture.set(capture)
        try:
            yield
        finally:
            _active_capture.reset(token)


def grab_rgb():
    capture=_active_capture.get()
    if capture is None:
        return np.asarray(ImageGrab.grab()).copy()
    return capture()
