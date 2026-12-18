import unittest
from unittest.mock import Mock, patch
import cv2
import numpy as np

from external_clients.live_preview import preview_frame, capture_preview
from external_clients.visual_client import HUES, DetectionError


def frame():
    image = np.zeros((250, 230, 3), np.uint8)
    config = dict(board=[0, 0, 120, 240], hold=[140, 0, 30, 30],
                  queue=[[180, 40*i, 30, 30] for i in range(5)])
    colors = [cv2.cvtColor(np.array([[[h, 255, 240]]], np.uint8), cv2.COLOR_HSV2RGB)[0, 0] for h in HUES]
    for i, (x, y, w, h) in enumerate(config['queue']):
        image[y+5:y+h-5, x+5:x+w-5] = colors[i]
    return image, config, colors


class LivePreviewTests(unittest.TestCase):
    def test_empty_board(self):
        image, config, _ = frame()
        seen = preview_frame(image, config)
        self.assertTrue(np.all(seen.cells == -1))
        self.assertEqual(seen.hold, -1)
        self.assertEqual(seen.queue, (0, 1, 2, 3, 4))

    def test_partial_or_ambiguous_pose_is_still_visible(self):
        image, config, colors = frame()
        image[:12, 36:48] = colors[1]
        image[228:240, :12] = colors[3]
        seen = preview_frame(image, config)
        self.assertEqual(seen.cells[0, 3], 1)
        self.assertEqual(seen.cells[19, 0], 3)

    def test_bad_cell_and_unreadable_queue_do_not_discard_board(self):
        image, config, colors = frame()
        image[228:240, :12] = 160
        image[216:228, 12:24] = colors[3]
        image[80:110, 180:210] = 0
        seen = preview_frame(image, config)
        self.assertEqual(seen.cells[19, 0], -2)
        self.assertEqual(seen.cells[18, 1], 3)
        self.assertEqual(seen.unknown_count, 1)
        self.assertEqual(seen.first_unknown_rgb, (160,160,160))
        self.assertEqual(seen.queue, (0, 1, None, 3, 4))
        image[228:240, :12] = colors[1]
        self.assertEqual(preview_frame(image, config).unknown_count, 0)

    def test_preview_does_not_depend_on_foreground(self):
        image, config, _ = frame()
        config.update(screen_size=list(image.shape[:2]), client='jstris')
        with patch('external_clients.jstris_visual.windows', side_effect=AssertionError('No window API expected')), \
             patch('external_clients.jstris_visual.screenshot', return_value=image):
            seen = capture_preview(config, 'jstris')
        self.assertTrue(np.all(seen.cells == -1))

    def test_preview_rejects_dim_or_off_palette_cells(self):
        image, config, colors = frame()
        image[228:240, :12] = cv2.cvtColor(np.array([[[90, 255, 80]]], np.uint8), cv2.COLOR_HSV2RGB)[0,0]
        image[216:228, :12] = cv2.cvtColor(np.array([[[102, 255, 240]]], np.uint8), cv2.COLOR_HSV2RGB)[0,0]
        self.assertEqual(preview_frame(image, config).cells[19,0], -2)
        self.assertEqual(preview_frame(image, config).cells[18,0], -2)
        image[228:240, :12] = colors[0]
        self.assertEqual(preview_frame(image, config).cells[19,0], 0)

    def test_preview_clears_after_new_empty_frame(self):
        image, config, colors = frame()
        image[228:240, :12] = colors[0]
        self.assertEqual(preview_frame(image, config).cells[19,0], 0)
        image[228:240, :12] = 0
        self.assertEqual(preview_frame(image, config).cells[19,0], -1)


if __name__ == '__main__':
    unittest.main()
