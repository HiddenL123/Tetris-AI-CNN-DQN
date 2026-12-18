"""Replay a local cropped recording without any live client or keyboard API."""
import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image

from .jstris_palette import classify_board, classify_slot, frame_status


def replay(path):
    counts = Counter()
    ghost_frames = 0
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read('manifest.json'))
        config = manifest['calibration']
        if manifest['client'] != 'jstris':
            raise ValueError('This measured palette is specific to Jstris')
        for frame in manifest['frames']:
            with Image.open(BytesIO(archive.read(frame['file']))) as source:
                image = np.asarray(source.convert('RGB'))
            def crop(rect):
                x,y,w,h = rect
                return image[y:y+h,x:x+w]
            cells = classify_board(crop(config['board']))
            hold = classify_slot(crop(config['hold']), empty_allowed=True)
            queue = tuple(classify_slot(crop(box)) for box in config['queue'])
            counts[frame_status(cells, hold, queue)] += 1
            ghost_frames += int(np.any(cells >= 7))
    return dict(frame_count=sum(counts.values()), ghost_frames=ghost_frames,
                frame_status_counts=dict(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.recording), indent=2))


if __name__ == '__main__':
    main()
