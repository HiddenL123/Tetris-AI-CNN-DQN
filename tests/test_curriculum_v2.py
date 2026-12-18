import unittest
import random
from curriculum.legacy.run_curriculum_v2 import (choose_category, choose_tactic, horizon, should_truncate,
                               store_transition, update_mastery, MIX)

class CurriculumTests(unittest.TestCase):
    def test_budget(self):
        for branch,(off,defense) in MIX.items():
            for seed in range(20):
                rng=random.Random(seed); p={}; n=0
                while n<20000:
                    k=choose_category(branch,p)
                    if k=='offensive':
                        family,level=choose_tactic(p,{'tetris':True,'tsd':True})
                    else: family,level=k,0
                    length=rng.randint(1,1000) if k=='ordinary' else horizon(family,level)
                    length=min(length,20000-n); key=f'{family}_L{level}'
                    p[key]=p.get(key,0)+length;n+=length
                o=sum(v for k,v in p.items() if k.startswith(('tetris','tsd')))
                d=p.get('downstack_L0',0)
                self.assertLessEqual(abs(o-20000*off),1000)
                self.assertLessEqual(abs(d-20000*defense),1000)
                if not off:self.assertEqual(o,0)
                if not defense:self.assertEqual(d,0)
    def test_mastery(self):
        s={'unlocked':{'tetris':False,'tsd':False}}
        update_mastery(s,{'tetris_L1':8/9,'tsd_L1':7/9})
        self.assertEqual(s['unlocked'],{'tetris':True,'tsd':False})
        self.assertEqual(choose_tactic({'tsd_L1':100,'tetris_L1':10},s['unlocked']),('tetris',2))
        update_mastery(s,{'tetris_L1':0,'tsd_L1':1})
        self.assertTrue(all(s['unlocked'].values()))
    def test_truncation(self):
        for f,l,n in [('tetris',1,5),('tsd',2,8),('downstack',0,15)]:
            self.assertFalse(should_truncate(f,l,n-1,False))
            self.assertTrue(should_truncate(f,l,n,False))
            self.assertFalse(should_truncate(f,l,n,True))
        self.assertFalse(should_truncate('ordinary',0,1000,False))
    def test_replay_successor(self):
        class Env:
            def get_next_states(self):return {1:('real_next','sequence')}
        class Agent:
            def add_to_memory(self,*args):self.args=args
        a=Agent();e=Env()
        self.assertTrue(should_truncate('tsd',1,5,False))
        store_transition(a,e,'current',0.4,False)
        self.assertEqual(a.args,('current',['real_next'],0.4,False))
        store_transition(a,e,'current',-10,True)
        self.assertEqual(a.args,('current',[],-10,True))

if __name__=='__main__':unittest.main()
