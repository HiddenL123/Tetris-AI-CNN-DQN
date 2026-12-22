"""Small offline checks for the frozen MCTS teacher bank and loss."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from curriculum.distillation.run_mcts_distill import (
    confident_pairs, loss_terms, summarize_predictions, tensors, write_game, read_game)


def fixture():
    # Searched roots are a strict subset of four legal actions.
    return dict(board=np.zeros((22,10),np.uint8),after=np.zeros((4,20,10),np.uint8),
        scalars=np.ones((4,52),np.float32),features=np.zeros((4,5),np.float32),
        actions=np.zeros((4,5),np.int32),q=np.array([.9,.8,.7,.1],np.float32),
        roots=np.array([0,2,1],np.int32),scores=np.array([.4,.9,.7],np.float32),
        scenario_scores=np.array([[.4,.4],[1.,.8],[.5,.9]],np.float32),
        meta=dict(baseline=0,teacher=2,played=2))


class MCTSDistillTests(unittest.TestCase):
    def test_scenario_agreement(self):
        i,j,d=confident_pairs(fixture(),.05)
        # Root 2 (local index 1) beats baseline in both scenarios, but
        # is not a confident preference over local index 2.
        self.assertEqual(set(zip(i.tolist(),j.tolist())),{(1,0),(2,0)})
        self.assertTrue(np.all(d>=.05))

    def test_loss_corrects_bad_ranking(self):
        r=fixture()
        p=torch.tensor([.9,.7,.8],requires_grad=True)
        loss=loss_terms(p,r,.05,.05,.15)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(p.grad[0].item(),0.)
        self.assertLess(p.grad[1].item(),0.)
        self.assertLess(p.grad[2].item(),0.)

    def test_no_confident_pair(self):
        r=fixture();r['scenario_scores'][:]=0.
        self.assertIsNone(loss_terms(torch.tensor([.9,.7,.8]),r,.05,.05,.15))

    def test_unsearched_action_is_not_scored(self):
        r=fixture()
        m=summarize_predictions([r],lambda _:np.array([.1,.2,.3,1.]),.05)
        self.assertEqual(m['searched_top_agreement'],1.)
        self.assertEqual(m['global_choice_searched_fraction'],0.)
        self.assertIsNone(m['global_mean_regret_when_searched'])

    def test_npz_roundtrip_and_mask(self):
        r=fixture()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'game_000000.npz'
            write_game(p,[r,r],dict(split='train',episode=0,seed=7))
            rows,g=read_game(p)
            self.assertEqual(len(rows),2);self.assertEqual(g['seed'],7)
            for k in ('board','after','scalars','features','actions','q','roots','scores','scenario_scores'):
                np.testing.assert_array_equal(rows[0][k],r[k])
            self.assertEqual(rows[0]['meta'],r['meta'])
            b,s,a=tensors(rows[0],'cpu',rows[0]['roots'])
            self.assertEqual(tuple(b.shape),(3,1,20,10))
            self.assertTrue((s[:,20:23]==0).all())
            self.assertTrue((rows[0]['scalars']==1).all())
            with self.assertRaises(FileExistsError):write_game(p,[r],g)


if __name__=='__main__':unittest.main()
