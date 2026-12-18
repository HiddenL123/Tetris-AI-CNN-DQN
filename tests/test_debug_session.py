import json
from io import BytesIO
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch
import zipfile

import numpy as np
from PIL import Image

from external_clients.debug_session import DebugSession


class DebugSessionTests(unittest.TestCase):
    def test_masked_fallback_archive_and_event_timestamps(self):
        config = dict(screen_size=[40,60],board=[2,2,20,32],hold=[25,2,5,5],
                      queue=[[32,2+6*i,5,5] for i in range(5)])
        image = np.full((40,60,3), [230,1,190], np.uint8)
        selected = np.zeros(image.shape[:2],bool)
        for x,y,w,h in [config['board'],config['hold'],*config['queue']]:
            selected[y:y+h,x:x+w] = True
        image[selected] = [1,2,3]
        unavailable = Mock()
        unavailable.isOpened.return_value = False
        with tempfile.TemporaryDirectory() as tmp, \
             patch('external_clients.debug_session.cv2.VideoWriter', return_value=unavailable):
            debug = DebugSession(config,'jstris',root=Path(tmp),capture=lambda:image)
            debug.event('placement_plan', sequence=['a',' '])
            debug.start()
            deadline = time.monotonic()+3
            while debug.frame_count == 0 and time.monotonic() < deadline:
                time.sleep(.01)
            archive = debug.finish('test stop')
            with zipfile.ZipFile(archive) as z:
                manifest = json.loads(z.read('manifest.json'))
                events = json.loads(z.read('events.json'))
                self.assertEqual(manifest['video_format'],'PNG sequence')
                self.assertGreater(manifest['frame_count'],0)
                self.assertEqual(events[0]['event'],'armed')
                self.assertEqual(events[-1]['event'],'session_end')
                self.assertTrue(any(e['event']=='placement_plan' for e in events))
                self.assertEqual(sorted(e['t'] for e in events),[e['t'] for e in events])
                with Image.open(BytesIO(z.read('frames/000000.png'))) as frame:
                    saved = np.asarray(frame)
                np.testing.assert_array_equal(saved[selected],image[selected])
                self.assertTrue(np.all(saved[~selected] == 128))

    def test_capture_failure_is_gray(self):
        config = dict(screen_size=[40,60],board=[2,2,20,32],hold=[25,2,5,5],
                      queue=[[32,2+6*i,5,5] for i in range(5)])
        def withheld():
            raise ValueError('Focus changed')
        unavailable = Mock()
        unavailable.isOpened.return_value = False
        with tempfile.TemporaryDirectory() as tmp, \
             patch('external_clients.debug_session.cv2.VideoWriter', return_value=unavailable):
            debug = DebugSession(config,'jstris',root=Path(tmp),capture=withheld)
            debug.start()
            deadline = time.monotonic()+3
            while debug.frame_count == 0 and time.monotonic() < deadline:
                time.sleep(.01)
            archive = debug.finish()
            with zipfile.ZipFile(archive) as z:
                events = json.loads(z.read('events.json'))
                self.assertTrue(any(e['event']=='video_frame' and e['status']=='withheld' for e in events))
                with Image.open(BytesIO(z.read('frames/000000.png'))) as frame:
                    self.assertTrue(np.all(np.asarray(frame) == 128))


if __name__ == '__main__':
    unittest.main()
