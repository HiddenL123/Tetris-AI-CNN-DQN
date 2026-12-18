import unittest
from unittest.mock import Mock, patch

import numpy as np

from external_clients.screenshot_privacy import MASK_GRAY, mask_screenshot


def example():
    image = np.arange(100*100*3, dtype=np.uint16).reshape(100,100,3).astype(np.uint8)
    config = dict(screen_size=[100,100], board=[4,5,20,40], hold=[30,5,8,8],
                  queue=[[60,5+i*12,8,8] for i in range(5)],
                  window_rect=[0,0,100,100], client='jstris')
    return image, config


class ScreenshotPrivacyTests(unittest.TestCase):
    def test_every_unselected_pixel_is_gray(self):
        image, config = example()
        original = image.copy()
        masked = mask_screenshot(image,config)
        selected = np.zeros(image.shape[:2], dtype=bool)
        for x,y,w,h in [config['board'],config['hold'],*config['queue']]:
            selected[y:y+h,x:x+w] = True
        np.testing.assert_array_equal(masked[selected],original[selected])
        self.assertTrue(np.all(masked[~selected] == MASK_GRAY))
        np.testing.assert_array_equal(image,original)
        self.assertEqual(masked.shape,image.shape)

    def test_changed_screen_size_is_rejected(self):
        image, config = example()
        config['screen_size'] = [101,100]
        with self.assertRaises(ValueError):
            mask_screenshot(image,config)

    def test_invalid_region_is_rejected(self):
        image, config = example()
        config['queue'][-1] = [98,98,8,8]
        with self.assertRaises(ValueError):
            mask_screenshot(image,config)

    def test_diagnostic_does_not_capture_unfocused_window(self):
        from external_clients.jstris_visual import diagnostic_screenshot, DetectionError
        _, config = example()
        user = Mock()
        user.GetForegroundWindow.return_value = 99
        with patch('external_clients.jstris_visual.screenshot') as screenshot:
            with self.assertRaises(DetectionError):
                diagnostic_screenshot(config,user,42)
            screenshot.assert_not_called()

    def test_focus_loss_during_capture_rejects_frame(self):
        from external_clients.jstris_visual import diagnostic_screenshot, DetectionError
        image, config = example()
        user = Mock()
        user.GetForegroundWindow.side_effect = [42,99]
        with patch('external_clients.jstris_visual.title', return_value='Jstris'), \
             patch('external_clients.jstris_visual.geometry', return_value=config['window_rect']), \
             patch('external_clients.jstris_visual.screenshot', return_value=image):
            with self.assertRaises(DetectionError):
                diagnostic_screenshot(config,user,42)


if __name__ == '__main__':
    unittest.main()
