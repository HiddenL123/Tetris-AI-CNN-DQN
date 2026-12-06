import unittest
import torch
from tetris_ai.model import MultiplayerCNN
from tetris_ai.piece_encoding import PieceEncoder,piece_tokens


class PieceEncodingTests(unittest.TestCase):
    def test_masks_and_sentinels(self):
        encoder=PieceEncoder('mask')
        self.assertEqual(encoder.masks[:7].sum().item(),28)
        self.assertEqual(encoder.masks[7:].sum().item(),0)
        self.assertTrue(torch.equal(encoder.flags[7],torch.tensor([1.,0.])))
        self.assertTrue(torch.equal(encoder.flags[8],torch.tensor([0.,1.])))
        scalars=torch.zeros(1,52);scalars[0,1]=-1;scalars[0,6]=-1
        action=torch.zeros(1,5)
        tokens=piece_tokens(scalars,action)
        self.assertEqual(tokens[0,1],7);self.assertEqual(tokens[0,6],8)

    def test_blind_invariance_and_shared_initialization(self):
        torch.set_num_threads(1)
        nets=[]
        for kind in ('blind_onehot','blind_piece_mask'):
            torch.manual_seed(42)
            nets.append(MultiplayerCNN(architecture=kind))
        for key,value in nets[0].state_dict().items():
            if '.encoder.' not in key:
                self.assertTrue(torch.equal(value,nets[1].state_dict()[key]),key)
        board=torch.zeros(2,1,20,10);scalars=torch.zeros(2,52);action=torch.zeros(2,5)
        for net in nets:
            initial=net(board,scalars,action)
            changed=scalars.clone();changed[:,20:23]=torch.tensor([2.,4.,6.])
            self.assertTrue(torch.equal(initial,net(board,changed,action)))
            changed.requires_grad_();net(board,changed,action).sum().backward()
            self.assertTrue(torch.equal(changed.grad[:,20:23],torch.zeros(2,3)))


if __name__=='__main__':unittest.main()
