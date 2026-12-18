import random
import unittest
from curriculum.legacy.run_curriculum_v3 import (choose_category, choose_tactic, protected_add, eligible,
                               capability, store_transition, should_truncate, auxiliary_update, MIX)

class Tests(unittest.TestCase):
    def test_budget(self):
        for branch,(off,defense) in MIX.items():
            p={};rng=random.Random(19)
            while sum(p.values())<20000:
                k=choose_category(branch,p)
                f,l=choose_tactic(p,{}) if k=='offensive' else (k,0)
                n=min(20000-sum(p.values()),rng.randint(1,1000) if k=='ordinary' else 15 if k=='downstack' else 5 if l==1 else 8)
                key=f'{f}_L{l}';p[key]=p.get(key,0)+n
            self.assertLessEqual(abs(sum(v for k,v in p.items() if k.startswith(('tetris','tsd')))-20000*off),1000)
            self.assertLessEqual(abs(p.get('downstack_L0',0)-20000*defense),1000)
    def test_construction_priority(self):
        p={}
        for _ in range(1000):
            f,l=choose_tactic(p,{});k=f'{f}_L{l}';p[k]=p.get(k,0)+1
        self.assertEqual(p,{'tsd_L2':450,'tetris_L2':300,'tsd_L1':150,'tetris_L1':100})
    def test_guard(self):
        b=dict(tetris_L1=1.,tsd_L1=.9,tetris_L2=.4,tsd_L2=0.)
        good=dict(b,tsd_L2=.5)
        self.assertTrue(eligible({'frozen_elo':1320},good,1350,b,40))
        self.assertFalse(eligible({'frozen_elo':1309},good,1350,b,40))
        self.assertFalse(eligible({'frozen_elo':1400},dict(good,tsd_L1=.5),1350,b,40))
        self.assertFalse(eligible({'frozen_elo':1400},dict(good,tetris_L2=.1),1350,b,40))
        self.assertFalse(eligible({'frozen_elo':1400},{},1350,b,40))
        self.assertGreater(capability(good),capability(b))
    def test_protected(self):
        b=[]
        for n in range(10):protected_add(b,n,3)
        self.assertEqual(b,[7,8,9])
    def test_truncation(self):
        class Env:
            def get_next_states(self):return {1:('next','seq')}
        class Agent:
            def add_to_memory(self,*args):self.args=args
        a=Agent();self.assertTrue(should_truncate('tsd',2,8,False))
        store_transition(a,Env(),'obs',.2,False)
        self.assertEqual(a.args,('obs',['next'],.2,False))
    def test_auxiliary(self):
        import torch
        class Agent:
            def __init__(self):
                self.model=torch.nn.Linear(2,1,bias=False)
                self.model.weight.data.zero_()
                self.model.optimizer=torch.optim.SGD(self.model.parameters(),lr=.1)
            def tensors(self,states):return (torch.tensor(states,dtype=torch.float32),)
        a=Agent(); states=[[1,0],[0,1]]
        for _ in range(10):auxiliary_update(a,[(states,0)],[],random.Random(1),1.,0.)
        q=a.model(*a.tensors(states)).flatten();self.assertGreater(q[0].item(),q[1].item())
        before=(q[0]-q[1]).item()
        for _ in range(20):auxiliary_update(a,[],[(states,[0.,0.])],random.Random(1),0.,1.)
        q=a.model(*a.tensors(states)).flatten();self.assertLess(abs((q[0]-q[1]).item()),abs(before))
if __name__=='__main__':unittest.main()
