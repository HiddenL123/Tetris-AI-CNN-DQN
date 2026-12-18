import unittest
import numpy as np

from external_clients.jstris_palette import (
    SOLID, GHOST, GARBAGE, GARBAGE_RGB, pixel_ids, classify_board, classify_slot, frame_status,
)


class JstrisPaletteTests(unittest.TestCase):
    def test_all_measured_colors_and_ghosts(self):
        colors = np.concatenate([SOLID, GHOST]).astype(np.uint8)
        np.testing.assert_array_equal(pixel_ids(colors), np.arange(14))
        self.assertEqual(int(pixel_ids(np.array([0,0,0]))), -1)
        self.assertEqual(int(pixel_ids(np.array([106,106,106]))), -2)
        self.assertEqual(int(pixel_ids(np.array([28,28,28]))), -2)

    def test_ghosts_distinct_from_solid_and_overlay(self):
        image = np.zeros((240,120,3), np.uint8)
        image[:12,36:48] = SOLID[1]
        image[-12:,36:48] = GHOST[1]
        cells = classify_board(image)
        self.assertEqual(cells[0,3], 1)
        self.assertEqual(cells[19,3], 8)
        self.assertEqual(frame_status(cells,-1,(0,1,2,3,4)), 'Readable board (unverified)')
        image[108:132] = [28,28,28]
        self.assertEqual(frame_status(classify_board(image),-1,(0,1,2,3,4)),
                         'Overlay or uncertain board')

    def test_measured_garbage_is_not_ghost_or_gray_mask(self):
        self.assertEqual(int(pixel_ids(GARBAGE_RGB)), GARBAGE)
        self.assertEqual(int(pixel_ids(np.array([128,128,128]))), -2)
        self.assertEqual(int(pixel_ids(np.array([106,106,106]))), -2)
        board = np.zeros((240,120,3),np.uint8)
        board[-48:] = GARBAGE_RGB
        board[-48:,96:108] = 0
        cells = classify_board(board)
        self.assertEqual(int(np.count_nonzero(cells == GARBAGE)),36)
        self.assertEqual(frame_status(cells,-1,(0,1,2,3,4)),
                         'Gray garbage visible (unverified)')
        self.assertIsNone(classify_slot(np.full((20,20,3),153,np.uint8)))

    def test_preview_requires_solid_color(self):
        image = np.zeros((32,32,3), np.uint8)
        image[8:24,8:24] = SOLID[6]
        self.assertEqual(classify_slot(image), 6)
        image[8:24,8:24] = GHOST[6]
        self.assertIsNone(classify_slot(image))
        image[:]=0
        self.assertEqual(classify_slot(image,empty_allowed=True), -1)

    def test_mixed_cell_remains_unknown(self):
        image = np.zeros((240,120,3), np.uint8)
        image[:12,:6] = SOLID[1]
        image[:12,6:12] = SOLID[2]
        self.assertEqual(classify_board(image)[0,0], -2)


if __name__ == '__main__':
    unittest.main()
