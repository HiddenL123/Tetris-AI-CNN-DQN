import unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch

import numpy as np

from external_clients.jstris_palette import possible_round_end
from external_clients.decision_audit import compare_after_garbage
from external_clients.visual_client import RoundEnded,check_round_end
from external_clients.jstris_visual import wait_for_advance


def result_screen():
    patch=np.full((480,244,3),106,np.uint8)
    patch[180:300]=35
    patch[200:219,100:150]=[227,159,2]
    patch[250:260,55:190]=255
    return patch


class RoundEndAuditTests(unittest.TestCase):
    def test_dimmed_result_overlay_is_stop_only(self):
        board=result_screen()
        self.assertTrue(possible_round_end(board))
        config={'client':'jstris','board':[0,0,244,480]}
        with self.assertRaises(RoundEnded):
            check_round_end(board,config)

    def test_normal_garbage_and_gray_privacy_mask_not_round_end(self):
        board=np.zeros((480,244,3),np.uint8)
        board[200:]=153
        self.assertFalse(possible_round_end(board))
        self.assertFalse(possible_round_end(np.full_like(board,128)))
        self.assertFalse(possible_round_end(np.full_like(board,106)))

    def test_round_end_even_when_queue_is_unreadable(self):
        image=result_screen()
        config={'client':'jstris','board':[0,0,244,480],
                'screen_size':[480,244]}
        previous=SimpleNamespace(queue=[0,1,2,3,4])
        keyboard=Mock()
        with patch('external_clients.jstris_visual.screenshot',return_value=image), \
             patch('external_clients.jstris_visual.read_queue') as read:
            with self.assertRaises(RoundEnded):
                wait_for_advance(config,previous,None,keyboard)
            read.assert_not_called()
        keyboard.tap.assert_not_called()

    def test_garbage_adjusted_comparison(self):
        predicted=np.zeros((20,10),dtype=np.uint8)
        predicted[-1,:4]=1
        rows=np.ones((4,10),dtype=np.uint8)
        rows[:,8]=0
        observed=np.vstack((predicted[4:],rows))
        result=compare_after_garbage(predicted,observed,[8]*4)
        self.assertTrue(result['equal'])
        self.assertEqual(result['different_cells'],0)
        observed[-5,2]=0
        self.assertFalse(compare_after_garbage(predicted,observed,[8]*4)['equal'])
        predicted[0,0]=1
        self.assertFalse(compare_after_garbage(predicted,observed,[8]*4)['comparable'])


if __name__=='__main__':
    unittest.main()
