import random
from collections import Counter
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import torch
from torch.nn import functional as F

from curriculum.guided import Guided, guided_loss, pack_demo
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
