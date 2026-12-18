"""Replay a local cropped recording without any live client or keyboard API."""
import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import zipfile
import tempfile
import time
import cv2

import numpy as np
from PIL import Image

from .jstris_palette import classify_board, classify_slot, frame_status, GARBAGE


def recorded_frames(archive, manifest):
    """Read cropped recordings or masked debug archives; never access a live client."""
    if 'frames' in manifest:
        for frame in manifest['frames']:
            with Image.open(BytesIO(archive.read(frame['file']))) as source:
                yield np.asarray(source.convert('RGB'))
        return
    if 'video.avi' in archive.namelist():
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'video.avi'
            with archive.open('video.avi') as src, path.open('wb') as dst:
                import shutil
                shutil.copyfileobj(src,dst)
            cap = cv2.VideoCapture(str(path))
            try:
                if not cap.isOpened():
                    raise ValueError('Cannot decode archived video')
                while True:
                    ok, image = cap.read()
                    if not ok:
                        break
                    yield cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
            finally:
                cap.release()
        return
    for name in sorted(n for n in archive.namelist() if n.startswith('frames/') and n.endswith('.png')):
        with Image.open(BytesIO(archive.read(name))) as source:
            yield np.asarray(source.convert('RGB'))


def replay(path):
    counts = Counter()
    ghost_frames = garbage_frames = max_garbage_cells = max_full_garbage_rows = 0
    timings = []
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read('manifest.json'))
        config = manifest.get('calibration', manifest.get('regions'))
        if manifest['client'] != 'jstris':
            raise ValueError('This measured palette is specific to Jstris')
        expected = manifest.get('frame_count')
        for image in recorded_frames(archive,manifest):
            def crop(rect):
                x,y,w,h = rect
                if min(x,y)<0 or min(w,h)<2 or x+w>image.shape[1] or y+h>image.shape[0]:
                    raise ValueError('Recorded rectangle outside image')
                return image[y:y+h,x:x+w]
            start = time.perf_counter()
            cells = classify_board(crop(config['board']))
            hold = classify_slot(crop(config['hold']), empty_allowed=True)
            queue = tuple(classify_slot(crop(box)) for box in config['queue'])
            timings.append((time.perf_counter()-start)*1000)
            counts[frame_status(cells, hold, queue)] += 1
            ghost_frames += int(np.any((cells >= 7) & (cells < 14)))
            gray = int(np.count_nonzero(cells == GARBAGE))
            garbage_frames += int(gray>0)
            max_garbage_cells = max(max_garbage_cells,gray)
            max_full_garbage_rows = max(max_full_garbage_rows,int(np.sum(
                (np.sum(cells==GARBAGE,axis=1)==9)&(np.sum(cells==-1,axis=1)==1))))
    return dict(frame_count=sum(counts.values()), expected_frames=expected,
                ghost_frames=ghost_frames, garbage_frames=garbage_frames,
                max_visible_gray_cells=max_garbage_cells,
                max_visible_nine_gray_one_empty_rows=max_full_garbage_rows,
                classifier_median_ms=float(np.median(timings)) if timings else None,
                classifier_p95_ms=float(np.percentile(timings,95)) if timings else None,
                frame_status_counts=dict(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.recording), indent=2))


if __name__ == '__main__':
    main()
