import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile

import numpy as np
from PIL import Image

from external_clients.record_preview import pack_regions, record


def sample():
    image = np.full((100, 100, 3), [255, 1, 255], dtype=np.uint8)
    config = dict(board=[2, 2, 20, 40], hold=[30, 2, 8, 8],
                  queue=[[30, 12+i*10, 8, 8] for i in range(5)],
                  client='jstris', window_rect=[0, 0, 100, 100], screen_size=[100, 100])
    for i, (x, y, w, h) in enumerate([config['board'], config['hold'], *config['queue']]):
        image[y:y+h, x:x+w] = [i, 20+i, 40+i]
    return image, config


class RecorderTests(unittest.TestCase):
    def test_exact_pixels_and_no_outside_regions(self):
        image, config = sample()
        packed, layout = pack_regions(image, config)
        for old, new in zip([config['board'], config['hold'], *config['queue']],
                            [layout['board'], layout['hold'], *layout['queue']]):
            x, y, w, h = old
            a, b, c, d = new
            np.testing.assert_array_equal(image[y:y+h, x:x+w], packed[b:b+d, a:a+c])
        self.assertFalse(np.any(np.all(packed == [255, 1, 255], axis=-1)))

    def test_invalid_calibration_rejected(self):
        image, config = sample()
        config['board'] = [90, 0, 20, 40]
        with self.assertRaises(ValueError):
            pack_regions(image, config)

    def test_record_archive_has_only_cropped_frames_and_manifest(self):
        image, config = sample()
        user = Mock()
        user.GetForegroundWindow.return_value = 42
        with tempfile.TemporaryDirectory() as tmp, \
             patch('external_clients.jstris_visual.windows', return_value=user), \
             patch('external_clients.jstris_visual.title', return_value='Jstris'), \
             patch('external_clients.jstris_visual.geometry', return_value=config['window_rect']), \
             patch('external_clients.jstris_visual.screenshot', return_value=image):
            archive = record(config, Path(tmp)/'session', seconds=1., fps=2., countdown=0)
            with zipfile.ZipFile(archive) as z:
                manifest = json.loads(z.read('manifest.json'))
                self.assertGreater(manifest['frame_count'], 0)
                self.assertEqual(set(z.namelist()), {'manifest.json', *(f['file'] for f in manifest['frames'])})
                self.assertNotIn('window_rect', manifest['calibration'])
                self.assertNotIn('screen_size', manifest['calibration'])
                with z.open(manifest['frames'][0]['file']) as f:
                    pixels = np.asarray(Image.open(f))
                expected, _ = pack_regions(image, config)
                np.testing.assert_array_equal(pixels, expected)
        user.SendInput.assert_not_called()


if __name__ == '__main__':
    unittest.main()
