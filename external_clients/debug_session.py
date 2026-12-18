"""Opt-in local, privacy-masked debug archive. No input or client control."""
from datetime import datetime
import json
from pathlib import Path
from threading import Event, Lock, Thread
import time
import zipfile

import cv2
import numpy as np
from PIL import Image

from .screenshot_privacy import MASK_GRAY, mask_screenshot
from .client_paths import ROOT
from .observation_timing import timing_session,timed_call

FPS = 10
MAX_VIDEO_BYTES = 512 * 1024 * 1024


class DebugSession:
    def __init__(self, config, client, settings=None, root=ROOT, capture=None, record_video=True, capture_backend='pillow'):
        self.config = config
        self.client = client
        self.started = time.monotonic()
        self.folder = Path(root)/(client+'-visual-debug-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
        self.folder.mkdir(parents=True, exist_ok=False)
        self.journal = (self.folder/'events.jsonl').open('x', encoding='utf-8')
        self.lock = Lock()
        self.stop = Event()
        self.error = None
        self.frame_count = 0
        self.video_format = None
        self.thread = None
        self.capture = capture
        self.record_video=bool(record_video)
        self.capture_backend=capture_backend
        self.event('armed', settings=settings or {}, fps=FPS, video_limit_bytes=MAX_VIDEO_BYTES, record_video=self.record_video, capture_backend=capture_backend)

    def event(self, kind, **data):
        """Logging failures never change the existing input/session decisions."""
        with self.lock:
            try:
                self.journal.write(json.dumps(dict(t=round(time.monotonic()-self.started,6),
                                                   event=kind, **data), default=str)+'\n')
                self.journal.flush()
            except Exception as error:
                self.error = 'Event journal failed: '+str(error)

    def observation(self, seen):
        self.event('observation', piece=int(seen.piece), origin=list(map(int,seen.origin)),
                   rotation=int(seen.rotation), hold=int(seen.hold),
                   queue=list(map(int,seen.queue)), board=seen.board.tolist())

    def start(self):
        if not self.record_video:
            self.video_format='events only'
            return
        self.thread = Thread(target=self._record, name='debug-video', daemon=True)
        self.thread.start()

    def _record(self):
        with timing_session(self.event,stream='debug_video'):
            try:
                from .capture_backend import capture_scope
                if self.capture is None and self.capture_backend!='pillow':
                    from .jstris_visual import windows
                    windows()
                with capture_scope(self.capture_backend if self.capture is None else 'pillow',self.config):
                    self._record_impl()
            except Exception as error:
                self.error='Video capture initialization failed: '+str(error)
                self.event('video_error',message=self.error)

    def _record_impl(self):
        writer = None
        try:
            h,w = self.config['screen_size']
            if not (2 <= h <= 8640 and 2 <= w <= 15360 and h*w <= 34_000_000):
                raise ValueError('Invalid recording dimensions')
            # AVI codecs commonly require even dimensions. Any extra pixel is gray.
            ph,pw = h+h%2,w+w%2
            gray = np.full((ph,pw,3), MASK_GRAY, np.uint8)
            # Prefer lossless FFV1; fall back to PNGs rather than silently degrading
            # the exact RGB samples needed by the visual recognition regression.
            video = self.folder/'video.avi'
            writer = cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'FFV1'),FPS,(pw,ph))
            if writer.isOpened():
                self.video_format = 'FFV1 AVI'
            else:
                writer.release()
                writer = None
                video.unlink(missing_ok=True)
                (self.folder/'frames').mkdir()
                self.video_format = 'PNG sequence'
                self.event('video_fallback', reason='FFV1 encoder unavailable')
            if self.capture is None:
                from .jstris_visual import windows, diagnostic_screenshot
                user = windows()
                def capture():
                    hwnd = user.GetForegroundWindow()
                    return diagnostic_screenshot(self.config,user,hwnd)
            else:
                capture = self.capture
            png_bytes = 0
            next_frame = time.monotonic()
            while not self.stop.is_set():
                if self.stop.wait(max(0.,next_frame-time.monotonic())):
                    break
                stamp = round(time.monotonic()-self.started,6)
                next_frame = time.monotonic()+1/FPS
                frame = gray.copy()
                status = 'captured'
                try:
                    # Re-mask even injected captures, so this writer has no raw
                    # image fallback and can be tested without Windows.
                    frame[:h,:w] = timed_call('redact_frame',mask_screenshot,timed_call('video_capture',capture),self.config)
                except Exception:
                    status = 'withheld'
                index = self.frame_count
                if writer is not None:
                    timed_call('video_encode',writer.write,cv2.cvtColor(frame,cv2.COLOR_RGB2BGR))
                    size = video.stat().st_size if video.exists() else 0
                else:
                    path = self.folder/'frames'/f'{index:06d}.png'
                    timed_call('png_encode',Image.fromarray(frame).save,path,compress_level=1)
                    png_bytes += path.stat().st_size
                    size = png_bytes
                self.frame_count += 1
                self.event('video_frame', index=index, capture_t=stamp, status=status)
                if size >= MAX_VIDEO_BYTES:
                    self.event('video_limit', reason='512 MiB recording limit reached')
                    break
        except Exception as error:
            self.error = 'Video recording failed: '+str(error)
            self.event('video_error', message=self.error)
        finally:
            if writer is not None:
                writer.release()

    def finish(self, outcome='session ended'):
        self.stop.set()
        if self.thread is not None:
            self.thread.join()
        self.event('session_end', outcome=outcome, frame_count=self.frame_count)
        with self.lock:
            self.journal.close()
        # Keep an ordinary JSON array as well as the crash-tolerant JSONL journal.
        with (self.folder/'events.json').open('x',encoding='utf-8') as dst, \
             (self.folder/'events.jsonl').open(encoding='utf-8') as src:
            dst.write('[\n')
            first = True
            for line in src:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not first:
                    dst.write(',\n')
                json.dump(item,dst)
                first = False
            dst.write('\n]\n')
        summary = dict(format_version=1, client=self.client, fps=FPS,
                       duration_seconds=round(time.monotonic()-self.started,3),
                       frame_count=self.frame_count, video_format=self.video_format,
                       outcome=outcome, recorder_error=self.error,
                       regions={k:self.config[k] for k in ('screen_size','board','hold','queue','garbage_meter','garbage_meter_reference','opponent_board') if k in self.config},
                       note='All unselected pixels replaced with gray; withheld frames are fully gray. Frame timestamps are in events.json.')
        (self.folder/'manifest.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        archive = self.folder.with_suffix('.zip')
        with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for path in sorted(self.folder.rglob('*')):
                if path.is_file():
                    z.write(path,path.relative_to(self.folder).as_posix())
        return archive
