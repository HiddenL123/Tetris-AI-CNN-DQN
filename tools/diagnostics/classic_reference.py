"""Independent classic one-hot parity oracle for the ContextSpatial verifier."""
import torch
from torch import nn
import torch.nn.functional as F


def encode(s, a, ss, aa):
    ids = torch.cat((s[:, :7], a[:, 3:4]), 1).long()
    unknown = torch.where(ids < 0, 8, ids)
    ids = torch.cat((unknown[:, :1],
                     torch.where(ids[:, 1:2] < 0, 7, ids[:, 1:2]),
                     unknown[:, 2:]), 1)
    pieces = F.one_hot(ids, 9).to(s.dtype)
    context = torch.cat((s[:, 7:] / ss[7:], pieces[:, :7].flatten(1)), 1)
    a = a / aa
    action = torch.cat((a[:, :3], a[:, 4:], pieces[:, 7]), 1)
    return context, action


class ClassicOnehot(nn.Module):
    """Exact original classic_onehot inference, for checkpoint transplantation."""
    architecture = "classic_onehot"
    def __init__(self, scalar_feature_dim=52, observation_version=4, recovery_weight=1.):
        super().__init__()
        self.scalar_feature_dim = scalar_feature_dim
        self.observation_version = observation_version
        self.recovery_weight = recovery_weight
        self.register_buffer("scalar_scale",torch.tensor(
            [6,6,6,6,6,6,6,8,4,100,100,200,20,20]+[1]*(scalar_feature_dim-14),
            dtype=torch.float32),persistent=False)
        self.register_buffer("action_scale",torch.tensor([10,22,270,6,20],dtype=torch.float32),persistent=False)
        self.conv1 = nn.Conv2d(1,32,3,padding=1)
        self.conv2 = nn.Conv2d(32,64,3,padding=1)
        self.conv3 = nn.Conv2d(64,64,3,padding=1)
        self.norm1 = nn.LayerNorm([32,20,10])
        self.norm2 = nn.LayerNorm([64,20,10])
        self.norm3 = nn.LayerNorm([64,20,10])
        self.fc_conv = nn.Linear(12800,256)
        n = 256+scalar_feature_dim+56
        self.fc_V = nn.Sequential(nn.Linear(n,128),nn.ReLU(),nn.Linear(128,1))
        self.fc_A = nn.Sequential(nn.Linear(n+13,128),nn.ReLU(),nn.Linear(128,1))

    def forward(self,board,scalars,action):
        x = F.relu(self.norm1(self.conv1(board)))
        x = F.relu(self.norm2(self.conv2(x)))
        x = F.relu(self.norm3(self.conv3(x))).flatten(1)
        x = F.relu(self.fc_conv(x))
        c,a = encode(scalars,action,self.scalar_scale,self.action_scale)
        h = torch.cat((x,c),1)
        return self.fc_V(h)+self.fc_A(torch.cat((h,a),1))
