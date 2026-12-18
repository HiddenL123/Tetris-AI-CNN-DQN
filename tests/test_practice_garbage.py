import copy
import unittest

import numpy as np

from tetris_ai.multiplayer import VersusBoard
from tetris_ai.tetris import TETROMINOS
from external_clients.jstris_palette import SOLID, GARBAGE_RGB, GARBAGE
from external_clients.visual_client import (
    DetectionError, observe, reconcile_advance, board_cells,
)
from external_clients.garbage_observation import visible_insertions


def fixture(rows=4, hole=5):
    previous=VersusBoard(seed=17)
    previous.current_piece=2
    previous.current_pos=[3,2]
    previous.held_piece=-1
    previous.queue=[0,1,2,3,4]
    predicted=copy.deepcopy(previous)
    predicted.play_moves(None,mode='realistic',move_seq=[' '])
    locked=np.array(predicted.board[2:],dtype=np.uint8)
    labels=np.where(locked,2,-1).astype(np.int8)
    if rows:
        garbage=np.full((rows,10),GARBAGE,dtype=np.int8)
        garbage[:,hole]=-1
        labels=np.vstack((labels[rows:],garbage))
    locked=(labels>=0).astype(np.uint8)
    for dx,dy in TETROMINOS[0][0]:
        labels[dy,3+dx]=0
    config=dict(client='jstris',practice_garbage=True,
                board=[0,0,120,240],hold=[140,0,30,30],
                queue=[[180,40*i,30,30] for i in range(5)])
    image=np.zeros((250,230,3),np.uint8)
    for r,c in np.argwhere(labels>=0):
        label=int(labels[r,c])
        image[r*12:(r+1)*12,c*12:(c+1)*12]=(
            GARBAGE_RGB if label==GARBAGE else SOLID[label])
    queue=(1,2,3,4,5)
    for box,piece in zip(config['queue'],queue):
        x,y,w,h=box
        image[y+5:y+h-5,x+5:x+w-5]=SOLID[piece]
    return previous,predicted,image,config,locked


class PracticeGarbageTests(unittest.TestCase):
    def test_four_rows_verified_and_known_garbage_remains_occupied(self):
        previous,predicted,image,config,locked=fixture()
        seen,combo,b2b,changed=reconcile_advance(image,config,previous,predicted)
        np.testing.assert_array_equal(seen.board,locked)
        self.assertEqual(seen.garbage_rows_received,4)
        self.assertEqual(seen.garbage_holes,(5,)*4)
        self.assertEqual((combo,b2b),(predicted.combo,predicted.back_to_back))
        self.assertFalse(changed)
        ongoing=observe(image,config,seen.board,seen.piece)
        np.testing.assert_array_equal(ongoing.board,locked)
        self.assertEqual(ongoing.origin,(3,2))

    def test_gray_is_not_accepted_without_explicit_practice_option(self):
        previous,predicted,image,config,_=fixture()
        config['practice_garbage']=False
        with self.assertRaises(DetectionError):
            reconcile_advance(image,config,previous,predicted)

    def test_unknown_gray_is_not_a_free_cell_or_initial_active_piece(self):
        previous,predicted,image,config,_=fixture()
        with self.assertRaises(DetectionError):
            observe(image,config,np.zeros((20,10),np.uint8),0)
        image[120:132,0:12]=[106,106,106]
        with self.assertRaises(DetectionError):
            board_cells(image,config['board'],client='jstris',allow_garbage=True)

    def test_missing_gray_cell_or_hidden_loss_rejected(self):
        before=np.zeros((20,10),np.uint8)
        before[-1,:4]=1
        cells=np.full((20,10),-1,np.int8)
        cells[-5,:4]=2
        cells[-4:]=GARBAGE
        cells[-4:,5]=-1
        self.assertTrue(any(shift.rows==4 for _,shift in visible_insertions(before,cells)))
        bad=cells.copy()
        bad[-1,0]=-1
        self.assertFalse(any(shift.rows==4 for _,shift in visible_insertions(before,bad)))
        before[0,0]=1
        self.assertFalse(any(shift.rows==4 for _,shift in visible_insertions(before,cells)))

    def test_no_garbage_still_verifies(self):
        previous,predicted,image,config,locked=fixture(0)
        seen,combo,b2b,changed=reconcile_advance(image,config,previous,predicted)
        np.testing.assert_array_equal(seen.board,locked)
        self.assertEqual(seen.garbage_rows_received,0)
        self.assertFalse(changed)


if __name__=='__main__':
    unittest.main()
