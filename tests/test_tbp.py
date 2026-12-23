import sys
import tempfile
from pathlib import Path
import unittest
import numpy as np
from curriculum.distillation.run_dynamic_policy import engine
from evaluation.tbp_server import Game
from tetris_ai.dynamic_policy import legal_moves
from tetris_ai.multiplayer import VersusBoard
from tetris_ai.rules import Rules
from tetris_ai.tbp import (PIECES,ORIENTATIONS,Process,Client,encode_move,resolve_move,
    cells_for_move,representable,start_message,after_geometry,possible_bags)
from tetris_ai.tetris import TETROMINOS

class FakeProcess:
    def __init__(self):self.messages=[];self.moves=[]
    def send(self,msg):self.messages.append(msg)
    def receive(self,kind):return dict(type=kind,moves=self.moves)

class TBPTests(unittest.TestCase):
    def test_known_centers(self):
        b=VersusBoard(seed=1)
        for p in range(7):
            b.current_piece=p
            for r in (0,90,180,270):
                action=((3,15),r,False,'other')
                move=encode_move(b,action)
                piece,cells=cells_for_move(move)
                self.assertEqual(piece,p)
                self.assertEqual(cells,{(3+x,21-15-y) for x,y in TETROMINOS[p][r]})
        for r,(x,y) in enumerate(((4,5),(4,6),(5,6),(5,5))):
            p,cells=cells_for_move(dict(location=dict(type='O',orientation=ORIENTATIONS[r],x=x,y=y),spin='none'))
            self.assertEqual(cells,{(4,5),(5,5),(4,6),(5,6)})

    def test_board_and_bag(self):
        b=VersusBoard(seed=2);b.board[-1][0]=1
        msg=start_message(b)
        self.assertEqual(msg['board'][0][0],'G')
        self.assertEqual(len(msg['board']),40)
        self.assertEqual(msg['combo'],0)
        self.assertEqual(len(msg['queue']),6)
        self.assertIn(frozenset(),possible_bags(list(range(7))))
        with self.assertRaises(ValueError):possible_bags([0,0,0])

    def test_process_handshake(self):
        code="""import json,sys
def emit(x): print(json.dumps(x),flush=True)
emit(dict(type='info',name='fake',version='1',author='test',features=[]))
for line in sys.stdin:
 m=json.loads(line)
 if m['type']=='rules':emit(dict(type='ready'))
 elif m['type']=='suggest':emit(dict(type='suggestion',moves=[]))
 elif m['type']=='quit':break
"""
        with tempfile.TemporaryDirectory() as d:
            with Process([sys.executable,'-u','-c',code],Path(d)/'stderr.log',5) as p:
                self.assertEqual(p.info['name'],'fake')
                p.send(dict(type='suggest'))
                self.assertEqual(p.receive('suggestion')['moves'],[])

    def test_native_roundtrip_and_resync(self):
        engine()
        b=VersusBoard(seed=31);moves=legal_moves(b)
        self.assertTrue(moves)
        for action,seq in moves:
            if not representable(b,action):continue
            _,result,_=resolve_move(b,[encode_move(b,action)],moves)
            self.assertIsNotNone(result)
        action,seq=next((k,s) for k,s in moves if not k[2])
        msg=encode_move(b,action);g=Game(Rules());g.start(start_message(b))
        g.play(msg)
        fake=FakeProcess();fake.moves=[msg];client=Client(fake)
        self.assertIsNotNone(client.pick(b,moves))
        b.play_moves(action,move_seq=seq,mode='realistic')
        g.queue.append(b.queue[-1]);g.stream.append(b.queue[-1])
        observed,_=g.board()
        np.testing.assert_array_equal(observed.board,b.board)
        self.assertEqual(observed.current_piece,b.current_piece)
        self.assertEqual(observed.queue,b.queue)
        moves=legal_moves(b);fake.moves=[encode_move(b,k) for k,s in moves if representable(b,k)]
        client.pick(b,moves)
        self.assertEqual(client.resets,0)
        self.assertIn('new_piece',[m['type'] for m in fake.messages])
        b.board[-1][0]=1-b.board[-1][0]
        fake.moves=[]
        client.pick(b,[])
        self.assertEqual(client.resets,1)
        self.assertEqual(client.forfeits,1)

if __name__=='__main__':unittest.main()
