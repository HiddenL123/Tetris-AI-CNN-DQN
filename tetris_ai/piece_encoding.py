"""Opponent-blind piece representations; raw v4/5 transport stays compatible.

Architecture tags, not raw tensor width, distinguish these training semantics.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .tetris import TETROMINOS


class PieceEncoder(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        if kind=='onehot':
            self.projection=nn.Linear(9,16)
        elif kind=='mask':
            masks=torch.zeros(9,1,4,4)
            for piece,rotations in TETROMINOS.items():
                for x,y in rotations[0]:masks[piece,0,y,x]=1
            self.register_buffer('masks',masks,persistent=False)
            flags=torch.zeros(9,2);flags[7,0]=1;flags[8,1]=1
            self.register_buffer('flags',flags,persistent=False)
            self.conv=nn.Conv2d(1,8,2)
            self.projection=nn.Linear(8*3*3+2,16)
        else:raise ValueError('Unknown piece encoding')

    def forward(self,tokens):
        shape=tokens.shape
        flat=tokens.reshape(-1)
        if self.kind=='onehot':
            x=F.one_hot(flat,num_classes=9).float()
        else:
            x=F.relu(self.conv(self.masks[flat])).flatten(1)
            x=torch.cat((x,self.flags[flat]),dim=1)
        return F.relu(self.projection(x)).reshape(*shape,16)


def tokenize_pieces(raw):
    """Token 7 means empty hold. Token 8 means any other unknown piece."""
    ids = raw.long()
    tokens = torch.where(ids < 0, 8, ids)
    hold = torch.where(ids[:, 1:2] < 0, 7, ids[:, 1:2])
    return torch.cat((tokens[:, :1], hold, tokens[:, 2:]), dim=1)


def piece_tokens(scalars, action):
    return tokenize_pieces(torch.cat((scalars[:, :7], action[:, 3:4]), dim=1))
