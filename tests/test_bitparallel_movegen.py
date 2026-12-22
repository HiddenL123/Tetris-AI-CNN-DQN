"""Reachability, not FIFO order, is the contract of the experimental backend."""
import copy
import heapq
import random
import unittest

import numpy as np
from tetris_ai import native_search
from tetris_ai.multiplayer import VersusBoard
from tetris_ai.tetris import TETROMINOS


def oracle(board):
    """Independent scalar Dijkstra on the legacy pose graph, with 0-cost down."""
    valid=board._valid_origins(board.current_piece)
    start=(tuple(board.current_pos),board.current_rotation,'')
    if start[0] not in valid[start[1]]:return set()
    limit=board.MAX_DEPTH
    costs={start:0}
    queue=[(0,start)]
    result=set()
    kicks=board.KICKS.get(board.current_piece,board.KICKS['default'])
    def push(cost,pos,r,last):
        key=(pos,r,last)
        if cost<=limit and pos in valid[r] and cost<costs.get(key,float('inf')):
            costs[key]=cost;heapq.heappush(queue,(cost,key))
    while queue:
        cost,key=heapq.heappop(queue)
        if costs[key]!=cost:continue
        (x,y),r,last=key
        if (x,y+1) in valid[r]:push(cost,(x,y+1),r,last or 'other')
        else:result.add(key)
        push(cost+1,(x-1,y),r,'other')
        push(cost+1,(x+1,y),r,'other')
        if board.current_piece!=6:
            for nr in ((r+90)%360,(r-90)%360):
                for dx,dy in kicks.get((r,nr),[(0,0)]):
                    p=(x+dx,y-dy)
                    if p in valid[nr]:
                        push(cost+1,p,nr,'rotate')
                        break
    pos,r,_=start
    while (pos[0],pos[1]+1) in valid[r]:pos=(pos[0],pos[1]+1)
    result.add((pos,r,'other'))
    return result


def keys(placements):
    return {(p,r,last) for p,r,last,_ in placements}


def check_witness(test,board,p,r,last,seq):
    # Replay on a separate Python state, without invoking the optimized replay.
    test.assertTrue(seq and seq[-1]==' ')
    test.assertNotIn(' ',seq[:-1])
    b=copy.copy(board)
    b.current_pos=list(board.current_pos)
    moves={'a':([-1,0],0),'d':([1,0],0),'s':([0,1],0),
           'q':([0,0],-90),'e':([0,0],90)}
    test.assertLessEqual(sum(k!='s' for k in seq[:-1]),board.MAX_DEPTH)
    for k in seq[:-1]:test.assertTrue(b.move(*moves[k]),(p,r,last,seq,k))
    piece=TETROMINOS[b.current_piece][b.current_rotation]
    while b.is_valid_position(piece,[b.current_pos[0],b.current_pos[1]+1]):b.current_pos[1]+=1
    test.assertEqual((tuple(b.current_pos),b.current_rotation),(p,r))
    # A trailing soft drop does not change last_move in this simulator.
    test.assertEqual(b.last_move=='rotate',last=='rotate',(p,r,last,seq))


class BitParallelTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr,native_search,'_mode',native_search._mode)
        self.addCleanup(setattr,native_search,'_engine',native_search._engine)
        native_search._engine='reference'
        self.addCleanup(setattr,native_search,'_movegen',native_search._movegen)
        self.addCleanup(setattr,native_search,'_exact_kernels',native_search._exact_kernels)
        try:native_search.set_backend('native')
        except RuntimeError as error:self.skipTest(str(error))
        native_search.set_exact_kernels(False)

    def check_board(self,b):
        native_search.set_movegen('bfs')
        old=native_search.enumerate_placements(b)
        native_search.set_movegen('bitparallel')
        new=native_search.enumerate_placements(b)
        self.assertIsNotNone(new)
        self.assertEqual(new,native_search.enumerate_placements(b))
        self.assertEqual(len(new),len(keys(new)))
        self.assertTrue(keys(old)<=keys(new),keys(old)-keys(new))
        self.assertEqual(keys(new),oracle(b))
        for p,r,last,seq in new:check_witness(self,b,p,r,last,seq)

    def test_empty_and_tuck_layouts_all_pieces(self):
        for layout in range(3):
            for piece in range(7):
                b=VersusBoard(seed=21)
                b.current_piece=piece
                if layout==1:
                    for y in range(16,22):b.board[y]=[int(x not in (3,4)) for x in range(10)]
                elif layout==2:
                    for y in range(12,22):
                        b.board[y]=[int(x not in (3,4,5) and (y+x)%5!=0) for x in range(10)]
                    b.board[17][3]=1;b.board[18][5]=1
                for depth in (0,2,5,20):
                    b.MAX_DEPTH=depth
                    self.check_board(b)

    def test_wall_origins_and_high_stack(self):
        b=VersusBoard(seed=7)
        b.current_piece=0;b.current_rotation=90;b.current_pos=[-2,0]
        for y in range(4,22):b.board[y][4]=1
        for y in range(15,22):b.board[y][8]=1
        for depth in (0,1,4,20,64):
            b.MAX_DEPTH=depth;self.check_board(b)

    def test_reachable_hold_candidates_and_observations(self):
        rng=random.Random(76425)
        for version in (4,5):
            b=VersusBoard(seed=43,observation_version=version,recovery_weight=1.)
            for turn in range(12):
                native_search.set_movegen('bfs')
                old=b.get_next_states()
                native_search.set_movegen('bitparallel')
                new=b.get_next_states()
                self.assertTrue(set(old)<=set(new),set(old)-set(new))
                for action in old:
                    for x,y in zip(old[action][0],new[action][0]):
                        np.testing.assert_array_equal(x,y)
                for (p,r,hold,last),(_,seq) in new.items():
                    held=copy.deepcopy(b) if hold else b
                    if hold:held.hold_piece()
                    check_witness(self,held,p,r,last,seq)
                if not old:break
                action=rng.choice(list(old))
                b.play_moves(action,mode='realistic',move_seq=old[action][1])
                b.clock+=1/b.placement_rate
                if turn%4==2:b.enqueue(3)
                b.resolve_garbage(rng)
                if b.game_over:break


if __name__=='__main__':unittest.main()
