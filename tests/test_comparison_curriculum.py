import unittest
import torch
from curriculum.comparison import ranking, anchor_loss, suffix_weights


class ComparisonTests(unittest.TestCase):
    def test_satisfied_ranking_has_no_gradient(self):
        q=torch.tensor([2.,1.,0.],requires_grad=True)
        ranking(q,torch.tensor([True,False,False]),.12).backward()
        self.assertEqual(q.grad.tolist(),[0.,0.,0.])

    def test_best_positive_only(self):
        q=torch.tensor([0.,1.,2.],requires_grad=True)
        ranking(q,torch.tensor([True,True,False]),.12).backward()
        self.assertEqual(q.grad.tolist(),[0.,-1.,1.])

    def test_all_valid(self):
        q=torch.tensor([0.,1.],requires_grad=True)
        ranking(q,torch.ones(2,dtype=torch.bool),.12).backward()
        self.assertEqual(q.grad.tolist(),[0.,0.])

    def test_anchor_no_drift_no_gradient(self):
        q=torch.tensor([0.,.01,.02],requires_grad=True)
        loss=anchor_loss(q,q.detach())
        self.assertAlmostEqual(loss.item(),0.)
        loss.backward()
        self.assertEqual(q.grad.tolist(),[0.,0.,0.])

    def test_anchor_penalizes_changed_choice(self):
        q=torch.tensor([.1,0.],requires_grad=True)
        self.assertGreater(anchor_loss(q,torch.tensor([0.,.1])).item(),0.)

    def test_suffix_weights(self):
        self.assertEqual(suffix_weights(1),[1.])
        self.assertEqual(suffix_weights(4),[2.,1.,1.,1.])
