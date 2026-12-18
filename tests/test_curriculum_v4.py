import unittest
import random
import torch
import numpy as np
from curriculum.legacy.run_curriculum_v4 import ranking_loss,node_metrics,select_node,score_bank,update,fingerprint,certify

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__();self.linear=torch.nn.Linear(2,1,bias=False);self.linear.weight.data.zero_()
    def forward(self,b,s,a):return self.linear(s)
    def batch_predict(self,states,device):
        with torch.no_grad():return self.linear(torch.tensor(np.asarray([x[1] for x in states]),dtype=torch.float32)).flatten().tolist()

def node(valid):
    return dict(states=[(np.zeros((20,10)),[1.,0.],[0]),(np.zeros((20,10)),[0.,1.],[0])],valid=valid,children={})

class Tests(unittest.TestCase):
    def test_multiple_valid(self):
        q=torch.tensor([2.,1.,0.],requires_grad=True)
        self.assertEqual(ranking_loss(q,[0,1]).item(),0.)
        self.assertEqual(node_metrics([0.,2.,1.],[0,1]),(1,1.))
    def test_all_valid(self):
        q=torch.tensor([1.,2.],requires_grad=True);loss=ranking_loss(q,[0,1]);loss.backward()
        self.assertEqual(loss.item(),0);self.assertEqual(node_metrics([1.,2.],[0,1]),(1,None))
    def test_learning(self):
        m=Model();n=node([1]);opt=torch.optim.SGD(m.parameters(),lr=.2)
        for _ in range(10):update(m,opt,[n],'cpu',.25)
        self.assertEqual(score_bank(m,{'tsd_L1':[n]},'cpu')['tsd_L1']['success'],1.)
    def test_sequence(self):
        m=Model();n=node([0]);n['children'][0]=node([1]);r=score_bank(m,{'tsd_L2':[n]},'cpu')['tsd_L2']
        self.assertEqual(r['first_action'],1.);self.assertEqual(r['continuation_accuracy'],0.);self.assertEqual(r['success'],0.)
        self.assertTrue(any(select_node(n,random.Random(i)) is n['children'][0] for i in range(10)))
    def test_fingerprint(self):
        self.assertEqual(fingerprint(node([0])),fingerprint(node([1])))
        n=node([0]);n['states'][0][0][0,0]=1;self.assertNotEqual(fingerprint(node([0])),fingerprint(n))
    def test_certification(self):
        class Board:
            def __init__(self,stage=0):self.stage=stage;self.game_over=False;self.last_lines=0;self.last_spin='No'
            def get_next_states(self):
                if self.stage==2:return {}
                return {i:((np.zeros((20,10)),[0]*8+[2 if self.stage==1 and i==1 else 0],[0]),None) for i in (0,1)}
            def play_moves(self,action,**kwargs):
                if self.stage==0:self.stage=1 if action==0 else 2
                else:self.last_lines=2 if action==1 else 0;self.last_spin='T Full' if action==1 else 'No';self.stage=2
        root=certify(Board(),'tsd',2);self.assertEqual(root['valid'],[0]);self.assertEqual(root['children'][0]['valid'],[1])

if __name__=='__main__':unittest.main()
