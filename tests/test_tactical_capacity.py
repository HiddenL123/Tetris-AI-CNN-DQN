import unittest
from types import SimpleNamespace
import torch
from curriculum.diagnostics.tactical_capacity import Expanded, split_roots
from tetris_ai.model import build_model
from tetris_ai.multiplayer import scalar_features

class TacticalCapacityTests(unittest.TestCase):
    def test_expansion_preserves_initial_scores(self):
        parent=build_model(4,'classic')
        parent.recovery_weight=1.
        model=Expanded(parent,width=16).eval()
        board=torch.zeros(2,1,20,10)
        scalars=torch.zeros(2,scalar_features(4))
        action=torch.zeros(2,5)
        with torch.no_grad():
            torch.testing.assert_close(model(board,scalars,action),parent(board,scalars,action),rtol=0,atol=0)

    def test_matched_split(self):
        refs=[('a',i,False) for i in range(8)]+[('b',i,False) for i in range(8)]
        data=SimpleNamespace(refs={'train':refs},meta=[{'file':'a','category':'one'},{'file':'b','category':'two'}])
        train,held=split_roots(data,5,3,2)
        self.assertEqual(len(train),6)
        self.assertEqual(len(held),4)
        self.assertFalse(set(train)&set(held))
        self.assertEqual((train,held),split_roots(data,5,3,2))
