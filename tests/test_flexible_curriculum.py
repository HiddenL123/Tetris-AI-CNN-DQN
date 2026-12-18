import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from curriculum.flexible import app_equivalent, depth_weights, positive_loss, accepted


class FlexibleTests(unittest.TestCase):
    def test_app_equivalence_same_horizon(self):
        self.assertTrue(app_equivalent(4,4,6,.05))
        self.assertTrue(app_equivalent(4,5,6,.05))
        self.assertFalse(app_equivalent(4,3,6,.05))
        self.assertTrue(app_equivalent(20,19,20,.05))

    def test_safety_and_completion(self):
        def env(attack):
            return SimpleNamespace(player=SimpleNamespace(generated=attack))
        root,demo,end=env(7),env(11),env(11)
        with patch('curriculum.flexible.engine.safe',return_value=True):
            self.assertTrue(accepted(root,demo,end,6,6,.05))
            self.assertFalse(accepted(root,demo,end,5,6,.05))
            self.assertFalse(accepted(root,demo,env(10),6,6,.05))
        with patch('curriculum.flexible.engine.safe',return_value=False):
            self.assertFalse(accepted(root,demo,end,6,6,.05))

    def test_unknown_not_directly_suppressed(self):
        q=torch.tensor([0.,1.,2.],requires_grad=True)
        frozen=q.detach().clone()
        mask=torch.tensor([True,False,False])
        promotion,preserve=positive_loss(q,frozen,mask,.12)
        self.assertAlmostEqual(preserve.item(),0.)
        promotion.backward()
        self.assertLess(q.grad[0].item(),0.)
        self.assertEqual(q.grad[1:].tolist(),[0.,0.])

    def test_all_valid_and_early_weights(self):
        q=torch.tensor([0.,1.],requires_grad=True)
        p,u=positive_loss(q,q.detach(),torch.ones(2,dtype=torch.bool),.12)
        (p+u).backward()
        self.assertEqual(q.grad.tolist(),[0.,0.])
        self.assertEqual(depth_weights(4),[3.,2.,2.,.25])
        self.assertEqual(depth_weights(1),[1.])


if __name__=='__main__':
    unittest.main()
