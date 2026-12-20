import random
import unittest
from curriculum.run_curriculum_v71 import adaptive_weights, priority, remember, select_replay, resume_plan

class V71Tests(unittest.TestCase):
    def test_adaptive_floor(self):
        fs=['opening','raised','natural','triple']
        w=adaptive_weights(fs,{'opening':0.,'raised':1.,'triple':1.})
        self.assertAlmostEqual(sum(w.values()),1.)
        self.assertGreater(w['opening'],w['raised'])
        self.assertTrue(all(v>0 for v in w.values()))
    def test_priority(self):
        self.assertGreater(priority(.3,1),priority(.1,1))
        self.assertGreater(priority(0,0),0)
    def test_remember_safe_then_attack(self):
        r={}
        remember(r,0,(False,9,True,('a',)))
        remember(r,0,(True,4,False,('b',)))
        remember(r,0,(True,3,True,('c',)))
        self.assertEqual(r[0][3],('b',))
        remember(r,0,(True,4,True,('d',)))
        self.assertEqual(r[0][3],('d',))
    def test_replay_distinct(self):
        pool=[dict(family='opening',priority=i+1) for i in range(4)]
        rows=select_replay(pool,random.Random(3),4,{'opening':1})
        self.assertEqual(len({id(x) for x in rows}),4)
    def test_resume(self):
        original=dict(version=1,args=dict(updates=1000,rates=[3e-6,1e-5,3e-5],seed=1))
        request=dict(original,args=dict(original['args'],updates=2000,rates=[1e-5]))
        self.assertEqual(resume_plan(original,request),original)
        with self.assertRaises(ValueError):
            resume_plan(original,dict(request,args=dict(request['args'],seed=2)))
