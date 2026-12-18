"""Read-only, bounded recording of calibrated game regions for offline diagnostics."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import time
import zipfile

import numpy as np
from PIL import Image


def pack_regions(image, config):
    """Copy only board, hold and five previews; preserve exact source pixels."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('Expected RGB screenshot')
    if len(config['queue']) != 5:
        raise ValueError('Exactly five calibrated previews are required')
    optional = [k for k in ('garbage_meter','opponent_board') if k in config]
    regions = [config['board'], config['hold'], *config['queue'], *(config[k] for k in optional)]
    crops = []
    for rect in regions:
        x, y, w, h = map(int, rect)
        if min(x, y) < 0 or min(w, h) < 2 or x+w > image.shape[1] or y+h > image.shape[0]:
            raise ValueError('Calibration rectangle outside screen')
        crops.append(image[y:y+h, x:x+w])
    board, *side = crops
    bw = board.shape[1]
    width = bw + max(p.shape[1] for p in side)
    height = max(board.shape[0], sum(p.shape[0] for p in side))
    packed = np.zeros((height, width, 3), dtype=np.uint8)
    packed[:board.shape[0], :bw] = board
    boxes = []
    y = 0
    for patch in side:
        h, w = patch.shape[:2]
        packed[y:y+h, bw:bw+w] = patch
        boxes.append([bw, y, w, h])
        y += h
    layout = dict(board=[0, 0, bw, board.shape[0]], hold=boxes[0], queue=boxes[1:6])
    layout.update(zip(optional,boxes[6:]))
    if 'garbage_meter' in optional and 'garbage_meter_reference' in config:
        layout['garbage_meter_reference'] = config['garbage_meter_reference']
    return packed, layout


def record(config, output, seconds=20., fps=20., countdown=5):
    """Save cropped lossless PNGs and timestamp metadata; never send input."""
    from .jstris_visual import windows, title, geometry, screenshot, check_client
    from .visual_client import DetectionError
    if not 1 <= seconds <= 60 or not 1 <= fps <= 30:
        raise ValueError('Duration must be 1..60 seconds and FPS 1..30')
    if not 0 <= countdown <= 15:
        raise ValueError('Countdown must be 0..15 seconds')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output/'frames').mkdir()
    user = windows()
    client = config.get('client', 'jstris')
    print(f'Focus the calibrated {client} solo game. Recording begins in {countdown}s.', flush=True)
    print('Only explicitly calibrated regions will be saved. Play manually.', flush=True)
    time.sleep(countdown)
    start = time.monotonic()
    next_capture = start
    frames = []
    skipped = 0
    packed_config = None
    last_error = None
    try:
        while time.monotonic()-start < seconds:
            now = time.monotonic()
            if now < next_capture:
                time.sleep(min(.02, next_capture-now))
                continue
            next_capture = now + 1/fps
            hwnd = user.GetForegroundWindow()
            try:
                check_client(title(user, hwnd), client)
                if geometry(user, hwnd) != config['window_rect']:
                    raise DetectionError('Window moved/resized; recalibrate')
                image = screenshot()
                if list(image.shape[:2]) != config['screen_size']:
                    raise DetectionError('Screen geometry changed; recalibrate')
                if user.GetForegroundWindow() != hwnd:
                    raise DetectionError('Focus changed during capture')
                check_client(title(user, hwnd), client)
                if geometry(user, hwnd) != config['window_rect']:
                    raise DetectionError('Window moved during capture')
                packed, packed_config = pack_regions(image, config)
                del image
            except (DetectionError, ValueError, OSError) as error:
                skipped += 1
                if str(error) != last_error:
                    print('Skipping frame:', error, flush=True)
                    last_error = str(error)
                continue
            last_error = None
            name = f'frames/{len(frames):05d}.png'
            Image.fromarray(packed).save(output/name, compress_level=1)
            frames.append(dict(file=name, elapsed_seconds=round(now-start, 6)))
    except KeyboardInterrupt:
        print('Recording stopped manually.', flush=True)
    finally:
        manifest = dict(format_version=1, client=client, requested_fps=fps,
                        duration_seconds=round(time.monotonic()-start, 3),
                        skipped_frames=skipped, frame_count=len(frames),
                        calibration=packed_config, frames=frames,
                        scope='Cropped board, hold and five previews only; unverified pixels.')
        (output/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    archive = output.with_suffix('.zip')
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_STORED) as z:
        z.write(output/'manifest.json', 'manifest.json')
        for frame in frames:
            z.write(output/frame['file'], frame['file'])
    print(f'Saved {len(frames)} frames; skipped {skipped}.', flush=True)
    print('Review the cropped images before sharing:', archive.resolve(), flush=True)
    if not frames:
        print('No frames recorded. Check focus and calibration before retrying.', flush=True)
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    from .client_paths import calibration_path, recordings_path
    parser.add_argument('--config', type=Path, default=calibration_path('jstris'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--seconds', type=float, default=20.)
    parser.add_argument('--fps', type=float, default=20.)
    parser.add_argument('--countdown', type=int, default=5)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8'))
    output = args.output or recordings_path(config.get('client','jstris'))/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    record(config, output, args.seconds, args.fps, args.countdown)


if __name__ == '__main__':
    main()
