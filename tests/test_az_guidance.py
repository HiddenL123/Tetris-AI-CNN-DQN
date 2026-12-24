"""Unit and native integration checks for frozen expert root guidance."""
import copy
import random
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from tetris_ai.az_guidance import mix_prior,ChampionGuide
from tetris_ai.az_search import Session,choose
from tetris_ai.az_population import match
from tetris_ai.dynamic_policy import legal_moves
from tetris_ai.bag_search import PublicBagTracker
from tetris_ai.multiplayer import VersusBoard
from curriculum.distillation.run_dynamic_policy import engine
from test_az_v21 import TinyPolicy

class FakeDQN(torch.nn.Module):
    observation_version=4
    recovery_weight=1.
    def __init__(self):
        super().__init__()
        self.w=torch.nn.Parameter(torch.tensor(1.))
    def batch_predict(self,states,device):
        return np.array([s[1][7]-.2*s[1][9] for s in states])

class GuidanceTests(unittest.TestCase):
    def test_mixture(self):
        p=np.array([.8,.2]);q=np.array([.1,.9])
        np.testing.assert_allclose(mix_prior(p,q,.25),[.625,.375])
        np.testing.assert_allclose(mix_prior(p,q,0),p)
        with self.assertRaises(ValueError):mix_prior(p,q,1.5)
        with self.assertRaises(ValueError):mix_prior(p,np.array([1.]),.25)

    def test_root_guidance_native(self):
        try:engine()
        except RuntimeError as e:self.skipTest(str(e))
        b=VersusBoard(seed=31,recovery_weight=1.,observation_version=4)
        t=PublicBagTracker(b.current_piece,b.queue);m=TinyPolicy().eval()
        moves=legal_moves(b)
        guide=ChampionGuide.__new__(ChampionGuide)
        guide.model=FakeDQN().eval();guide.temperature=.15
        expert=guide.prior(b,moves)
        altered=copy.deepcopy(b);altered.bag=[6]*20;altered.piece_rng=random.Random(999)
        np.testing.assert_allclose(expert,guide.prior(altered,moves))
        with Session() as s:
            i,_,visits,r=choose(b,t,m,s,moves=moves,seed=17,depth=2,simulations=8,batch=2,
                guide=guide,guide_weight=.25,fresh_root=True)
            self.assertEqual(int(visits.sum()),8)
            self.assertEqual(r['guide_weight'],.25)
            self.assertEqual(r['expert_prior_best'],int(expert.argmax()))
            self.assertIsNotNone(r['az_prior_best'])
            j,_,other,rr=choose(altered,t,m,s,moves=moves,seed=17,depth=2,simulations=8,batch=2,
                guide=guide,guide_weight=.25,fresh_root=True)
            self.assertEqual(i,j);np.testing.assert_array_equal(visits,other)
            self.assertEqual(rr['reroot_match'],0)

    def test_guided_collection_independent_greedy_selection(self):
        engine()
        torch.set_num_threads(1)
        m=TinyPolicy().eval()
        guide=ChampionGuide.__new__(ChampionGuide)
        guide.model=FakeDQN().eval().requires_grad_(False);guide.temperature=.15
        args=SimpleNamespace(cap=4,depth=2,simulations=4,batch_leaves=2,cpuct=4.,
            widen_k=6.,widen_alpha=.5,noise=0.,noise_alpha=.15,temperature=0.,
            explore_pieces=0,value_mode='network',value_scale=1.,value_bias=0.,
            guide=guide,guide_weight=.5)
        rows,games=match(args,m,'balanced',31,'balanced',search_seats=(0,),record_seats=(0,),explore=True)
        self.assertTrue(rows)
        self.assertTrue(all(int(r['visits'].sum())==4 for r in rows))
        self.assertIsNotNone(games[0]['guide_disagreement'])
        _,guided=match(args,m,'balanced',31,'balanced')
        args.guide=None;args.guide_weight=0.
        _,plain=match(args,m,'balanced',31,'balanced')
        for k in ('outcome','pieces','generated','sent','tsd','tetris','peak_holes'):
            self.assertEqual(guided[0][k],plain[0][k])
        self.assertIsNone(guided[0]['guide_disagreement'])
        self.assertIsNone(plain[0]['guide_disagreement'])

if __name__=='__main__':unittest.main()
