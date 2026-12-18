import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock,patch
import zipfile

import numpy as np

from external_clients.capture_backend import region_bounds,mss_rgb,capture_scope,grab_rgb
from external_clients.model_readiness import PreparedModel,fingerprint,session_model
from external_clients.debug_session import DebugSession


def config():
    return dict(screen_size=[80,100],board=[10,5,20,40],hold=[34,5,8,8],
                queue=[[44,5+i*12,8,8] for i in range(5)],
                garbage_meter=[6,5,3,40],opponent_board=[65,5,20,40])


class CaptureRuntimeTests(unittest.TestCase):
    def test_region_includes_all_selected_boxes(self):
        self.assertEqual(region_bounds(config()),dict(left=6,top=5,width=79,height=56))
        bad=config()
        bad['opponent_board']=[99,5,20,40]
        with self.assertRaises(ValueError):region_bounds(bad)

    def test_bgra_to_rgb(self):
        frame=np.array([[[10,20,30,255],[40,50,60,0]]],dtype=np.uint8)
        result=mss_rgb(frame,dict(height=1,width=2))
        np.testing.assert_array_equal(result,[[[30,20,10],[60,50,40]]])
        self.assertTrue(result.flags.c_contiguous)

    def test_region_capture_restores_coordinates_and_rejects_changed_geometry(self):
        cfg=config()
        region=region_bounds(cfg)
        source=Mock()
        source.monitors=[{},dict(left=0,top=0,width=100,height=80)]
        source.grab.return_value=np.full((region['height'],region['width'],4),[10,20,30,255],np.uint8)
        manager=Mock()
        manager.__enter__=Mock(return_value=source)
        manager.__exit__=Mock(return_value=False)
        fake_mss=SimpleNamespace(mss=Mock(return_value=manager))
        with patch.dict('sys.modules',{'mss':fake_mss}), \
             patch('external_clients.capture_backend._primary_size',return_value=(80,100)) as size:
            with capture_scope('mss-region',cfg):
                frame=grab_rgb()
                self.assertEqual(frame.shape,(80,100,3))
                np.testing.assert_array_equal(frame[5,6],[30,20,10])
                np.testing.assert_array_equal(frame[0,0],[128,128,128])
                source.grab.assert_called_once_with(region)
                size.return_value=(81,100)
                with self.assertRaises(ValueError):grab_rgb()
            manager.__exit__.assert_called_once()

    def test_prepared_runtime_mismatch_requires_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'weights.pth'
            path.write_bytes(b'test')
            prepared=PreparedModel(object(),fingerprint(path),{},device='cpu',threads=2)
            args=SimpleNamespace(model=path,prepared_model=prepared,inference_device='cuda',inference_threads=2)
            with self.assertRaisesRegex(ValueError,'runtime changed'):
                session_model(args)

    def test_events_only_keeps_journal_without_capturing(self):
        with tempfile.TemporaryDirectory() as tmp:
            capture=Mock()
            session=DebugSession(config(),'jstris',root=Path(tmp),capture=capture,record_video=False)
            session.start()
            session.event('example',value=1)
            with zipfile.ZipFile(session.finish()) as archive:
                manifest=json.loads(archive.read('manifest.json'))
                events=json.loads(archive.read('events.json'))
                self.assertEqual(manifest['video_format'],'events only')
                self.assertEqual(manifest['frame_count'],0)
                self.assertTrue(any(e['event']=='example' for e in events))
                self.assertNotIn('video.avi',archive.namelist())
            capture.assert_not_called()


if __name__=='__main__':
    unittest.main()
