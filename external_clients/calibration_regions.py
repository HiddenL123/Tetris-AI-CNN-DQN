"""Helpers for partial recalibration and optional passive observation regions."""
import numpy as np

REQUIRED = ('board','hold',*(f'queue{i}' for i in range(5)))
OPTIONAL = ('garbage_meter','opponent_board')


def valid_rect(rect, screen_size):
    if not isinstance(rect,(list,tuple)) or len(rect)!=4 or any(type(v) is not int for v in rect):
        return False
    x,y,w,h = rect
    height,width = screen_size
    return min(x,y)>=0 and min(w,h)>=2 and x+w<=width and y+h<=height


def reusable_regions(previous, current):
    """Only preserve coordinates when client, screen and window geometry agree."""
    if not previous or any(previous.get(k)!=current.get(k)
                           for k in ('client','screen_size','window_rect')):
        return {}
    queue = previous.get('queue',[])
    candidates = {k:previous.get(k) for k in ('board','hold',*OPTIONAL)}
    if len(queue)==5:
        candidates.update({f'queue{i}':box for i,box in enumerate(queue)})
    return {k:list(v) for k,v in candidates.items() if valid_rect(v,current['screen_size'])}


def meter_samples(image, rect):
    """Twenty RGB row medians; no inferred packet sizes or timestamps."""
    x,y,w,h = rect
    if h<20 or not valid_rect(rect,list(image.shape[:2])):
        raise ValueError('Meter needs a valid region at least 20 pixels tall')
    strip = image[y:y+h,x:x+w,:3]
    return np.asarray([np.median(row.reshape(-1,3),axis=0)
                       for row in np.array_split(strip,20,axis=0)],dtype=np.int16)


def meter_change(image, rect, empty_reference):
    """Fraction of row bands changed from the user-selected empty reference.

    This is visible evidence of a meter change, not a calibrated line count.
    """
    reference = np.asarray(empty_reference,dtype=np.int16)
    if reference.shape != (20,3):
        raise ValueError('Missing valid empty-meter reference')
    samples = meter_samples(image,rect)
    changed = np.max(np.abs(samples-reference),axis=1)>30
    return float(np.mean(changed))
