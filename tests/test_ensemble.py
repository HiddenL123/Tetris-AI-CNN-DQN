import unittest
import numpy as np
import torch
from evaluation.test_ensemble_play import Ensemble, rank_scores


class Scores(torch.nn.Module):
    def __init__(self,values):
        super().__init__()
        self.values=values
        self.observation_version=4
        self.recovery_weight=1.

    def batch_predict(self,states,device):
        return self.values


class EnsembleTests(unittest.TestCase):
    def test_midrank_ties_and_affine_invariance(self):
        np.testing.assert_array_equal(rank_scores([3,1,1,5]),[2/3,1/6,1/6,1])
        np.testing.assert_array_equal(rank_scores([31,11,11,51]),rank_scores([3,1,1,5]))
        np.testing.assert_array_equal(rank_scores([1,1]),[.5,.5])
        np.testing.assert_array_equal(rank_scores([8]),[0])

    def test_average_and_disagreement_counts(self):
        members=[Scores([3,2,0]),Scores([0,2,3])]
        for mode in ('mean_q','mean_rank'):
            model=Ensemble(members,mode)
            values=model.batch_predict([None]*3)
            if mode=='mean_q':
                np.testing.assert_array_equal(values,[1.5,2,1.5])
                self.assertEqual(model.metrics['chose_third_action'],1)
            self.assertEqual(model.metrics['member_disagreements'],1)
            self.assertEqual(model.batch_predict([]),[])
        members[1].observation_version=5
        with self.assertRaises(ValueError):Ensemble(members,'mean_q')


if __name__=='__main__':unittest.main()
