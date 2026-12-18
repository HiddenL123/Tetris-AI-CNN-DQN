import random
from collections import Counter
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import torch
from torch.nn import functional as F

from curriculum.guided import Guided, guided_loss, pack_demo, hardest_demo, pack_trajectories
from curriculum.legacy.run_curriculum_v4 import ranking_loss


class Linear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(.5))

    def forward(self,board,scalars,actions):
        return self.scale*scalars


class GuidedTests(TestCase):
    def test_separate_rankings_and_relative_anchor_scores(self):
        def sample(values,labels):
            x = np.array(values,dtype=np.float32)
            return (x,x,x),np.array(labels)
        model = Linear()
        demos = [sample([1,2,3],[True,False,True]),sample([0,4],[True,False])]
        anchors = [sample([0,2],[4.,6.]),sample([1,0,4],[2.,2.,2.])]
        loss,rank,anchor = guided_loss(model,demos,anchors,'cpu',.12,5.)
        expected_rank = torch.stack([ranking_loss(model(*map(torch.tensor,x)),np.flatnonzero(y).tolist(),.12)
                                     for x,y in demos]).mean()
        expected_anchor = []
        for x,y in anchors:
            q = model(*map(torch.tensor,x))
            expected_anchor.append(F.smooth_l1_loss(q-q.mean(),torch.tensor(y-y.mean())))
        expected = expected_rank + 5*torch.stack(expected_anchor).mean()
        self.assertAlmostEqual(loss.item(),expected.item(),places=6)
        self.assertAlmostEqual(torch.autograd.grad(loss,model.scale)[0].item(),
                               torch.autograd.grad(expected,model.scale)[0].item(),places=6)

    def test_sampling_and_rng_restore(self):
        states = [([[0]],[i],[0]) for i in range(2)]
        group = pack_demo(dict(paths=[[1,2,3]],depth=3,
                               nodes=[dict(states=states,valid=[0]) for _ in range(3)]))
        cache = Guided.__new__(Guided)
        cache.groups = {name:[group] for name in ('triple','original','raised','donation')}
        cache.anchors = [(group['root'][0][0],np.array([1.,2.]))]*4
        cache.draws, cache.losses = Counter(), []
        args = SimpleNamespace(device='cpu',margin=.12,anchor_weight=5.)
        rng = random.Random(168)
        state = rng.getstate()
        cache.update(Linear(),rng,args)
        first = cache.metrics()
        self.assertEqual(sum(first['draws'].values()),8)
        self.assertEqual(sum(n for k,n in first['draws'].items() if k.endswith('_finish')),2)
        self.assertGreaterEqual(first['draws']['triple_finish'],1)
        rng.setstate(state)
        cache.update(Linear(),rng,args)
        self.assertEqual(cache.metrics(),first)


    def test_hard_root_selection_and_mode(self):
        def sample(values,labels):
            x = np.array(values,dtype=np.float32)
            return (x,x,x),np.array(labels,dtype=bool)
        easy = sample([3,1],[True,False])
        hard = sample([1,4],[True,False])
        all_valid = sample([0,4],[True,True])
        model = Linear().train()
        selected,gap = hardest_demo(model,[easy,all_valid,hard],'cpu',.12)
        self.assertIs(selected,hard)
        self.assertAlmostEqual(gap,1.62,places=5)
        self.assertTrue(model.training)
        self.assertIsNone(model.scale.grad)
        model.eval()
        selected,_ = hardest_demo(model,[easy,easy],'cpu',.12)
        self.assertIs(selected,easy)
        self.assertFalse(model.training)

    def test_hard_sampling_preserves_finish_ratio_and_rng(self):
        states = [([[0]],[i],[0]) for i in range(2)]
        group = pack_demo(dict(paths=[[1,2,3]],depth=3,
                               nodes=[dict(states=states,valid=[0]) for _ in range(3)]))
        cache = Guided.__new__(Guided)
        cache.groups = {name:[group] for name in ('triple','original','raised','donation','opening')}
        cache.anchors = [(group['root'][0][0],np.array([1.,2.]))]*4
        cache.draws,cache.losses = Counter(),[]
        args = SimpleNamespace(device='cpu',margin=.12,anchor_weight=5.,
                               hard_demo_pool=3,hard_demo_slots=2)
        rng = random.Random(168)
        state = rng.getstate()
        cache.update(Linear(),rng,args)
        first = cache.metrics()
        self.assertEqual(first['draws']['hard_root_slots'],2)
        self.assertEqual(sum(n for k,n in first['draws'].items() if k.endswith('_finish')),2)
        self.assertEqual(sum(n for k,n in first['draws'].items() if not k.startswith('hard_')),8)
        self.assertGreaterEqual(first['draws']['triple_finish'],1)
        rng.setstate(state)
        cache.update(Linear(),rng,args)
        self.assertEqual(cache.metrics(),first)


    def test_trajectory_preserves_branch_order_and_all_prefixes(self):
        states = [([[0]],[i],[0]) for i in range(2)]
        row = dict(paths=[[1,2,3],[1,4,5]],depth=3,
                   nodes=[dict(states=states,valid=[i]) for i in (0,1,0,1)])
        paths = pack_trajectories(row)
        self.assertEqual([len(p) for p in paths],[3,3])
        self.assertIs(paths[0][0],paths[1][0])
        self.assertIs(paths[0][1],paths[1][1])
        self.assertEqual(paths[0][2][1].tolist(),[True,False])
        self.assertEqual(paths[1][2][1].tolist(),[False,True])

    def test_full_trajectory_update(self):
        states = [([[0]],[i],[0]) for i in range(2)]
        row = dict(paths=[[1,2,3,4,5]],depth=5,
                   nodes=[dict(states=states,valid=[0]) for _ in range(5)])
        paths = pack_trajectories(row)
        cache = Guided.__new__(Guided)
        cache.trajectory_mode = True
        cache.groups = {'custom_family':[paths]}
        cache.anchors = [(paths[0][0][0],np.array([1.,2.],dtype=np.float32))]*4
        cache.draws,cache.losses = Counter(),[]
        args = SimpleNamespace(device='cpu',margin=.12,anchor_weight=5.,hard_demo_pool=3)
        model = Linear()
        loss = cache.update(model,random.Random(42),args)
        self.assertTrue(np.isfinite(loss))
        draws = cache.metrics()['draws']
        self.assertEqual(draws['trajectory_positions'],5)
        self.assertEqual(draws['teacher_forced_corrections'],5)
        for i in range(5):
            self.assertEqual(draws[f'custom_family_depth_{i}_attempts'],1)
        self.assertIsNotNone(model.scale.grad)
