import random
import unittest
from types import SimpleNamespace
import numpy as np
import curriculum.legacy.run_curriculum_v5 as v

class Board:
    hidden_rows=0
    def __init__(self):
        self.board=[[0]*10 for _ in range(20)]
        self.game_over=False; self.last_lines=0; self.last_spin='No'

class Env:
    def __init__(self, immediate=False, unsafe=False):
        self.player=Board(); self.outcome=None; self.pos='root'; self.immediate=immediate; self.unsafe=unsafe
    def get_next_states(self):
        if self.pos=='root': acts=[('bad',0,1.),('setup',2 if self.immediate else 0,0.)]
        elif self.pos=='setup': acts=[('finish',2,0.),('bad',0,1.)]
        else: acts=[('bad',0,1.)]
        result={}
        for action,lines,q in acts:
            s=np.zeros(12,dtype=np.float32); s[8]=lines; s[0]=q
            result[action]=((np.zeros((20,10)),s,np.zeros(5)),[])
        return result
    def step(self,action,seq,mode):
        assert mode=='realistic'
        self.player.last_lines=0; self.player.last_spin='No'
        if action=='finish' or (action=='setup' and self.immediate):
            self.player.last_lines=2; self.player.last_spin='T Full'
            if self.unsafe: self.player.board[0][0]=1
        self.pos=action

class Model:
    def batch_predict(self,states,device): return [float(s[1][0]) for s in states]

class TestV5(unittest.TestCase):
    def test_health(self):
        b=Board(); b.board[-3][0]=1; b.board[-1][0]=1
        self.assertEqual(v.health(b),(1,3))
    def test_certified_two_move_path(self):
        e=Env(); paths,reason=v.search(e,Model(),'cpu',2,3,3,random.Random(1))
        self.assertEqual(reason,'found'); self.assertIn(['setup','finish'],paths)
        nodes=v.replay_nodes(e,paths); self.assertEqual(nodes[0]['valid'],[1]); self.assertEqual(nodes[1]['valid'],[0]); self.assertEqual(e.pos,'root')
    def test_immediate_excluded(self):
        self.assertEqual(v.search(Env(immediate=True),Model(),'cpu',2,3,3,random.Random(1)),([], 'immediate'))
    def test_unsafe_rejected(self):
        self.assertEqual(v.search(Env(unsafe=True),Model(),'cpu',2,3,3,random.Random(1)),([], 'not_found'))
    def test_teacher_failure(self):
        self.assertFalse(v.greedy(Env(),Model(),'cpu',2)[0])
    def test_branch_budget(self):
        e=Env(); es=v.items(e); self.assertEqual(len(v.branches(es,[1,0],1,random.Random(1))),1)
    def test_slot(self):
        b=np.zeros((20,10)); b[-1,:]=1; b[-1,4]=0; b[-2,0:3]=1
        self.assertGreater(v.slot_score((b,None,None)),0)

if __name__=='__main__': unittest.main()
