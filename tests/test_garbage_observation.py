import unittest
import numpy as np
from external_clients.garbage_observation import classify_cell, infer_garbage_shift, GarbageShift

class Tests(unittest.TestCase):
    def setUp(self):
        self.board = np.full((20,10), -1, dtype=int)
        self.board[-1, :4] = 2

    def test_two_rows(self):
        g = np.full((2,10), 7); g[0,3] = g[1,8] = -1
        after = np.vstack((self.board[2:], g))
        self.assertEqual(infer_garbage_shift(self.board, after), GarbageShift(2,(3,8)))

    def test_unchanged(self):
        self.assertEqual(infer_garbage_shift(self.board, self.board), GarbageShift(0,()))

    def test_unexpected_change(self):
        after = self.board.copy(); after[-1,5] = 3
        self.assertIsNone(infer_garbage_shift(self.board, after))

    def test_hidden(self):
        self.board[0,0] = 2
        g = np.full((1,10),7); g[0,2] = -1
        self.assertIsNone(infer_garbage_shift(self.board,np.vstack((self.board[1:],g))))

    def test_ambiguous_color(self):
        p = [(255,0,0),(0,255,0),(0,0,255),(255,255,0),(255,0,255),(0,255,255),(255,128,0)]
        self.assertEqual(classify_cell((128,128,128),p,(128,128,128),(0,0,0)),7)
        self.assertEqual(classify_cell((64,64,64),p,(128,128,128),(0,0,0)),-2)
        self.assertEqual(classify_cell((0,0,0),p,(128,128,128),(0,0,0)),-1)

if __name__ == '__main__': unittest.main()
