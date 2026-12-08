"""Candidate-placement CNN v4/v5. Standalone PyTorch module.

Inputs: visible candidate board [B,1,20,10], raw scalars [B,S],
action [B,5]. Output [B,1]. No change to observation or reward semantics.
"""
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


class ConditionedBlock(nn.Module):
    def __init__(self, width, context_dim, dilation):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, width)
        self.norm2 = nn.GroupNorm(8, width)
        self.film = nn.Linear(context_dim, 2 * width)
        self.conv1 = nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x, c):
        scale, shift = self.film(c).chunk(2, 1)
        h = self.norm1(x) * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv1(F.silu(h))
        return x + self.conv2(F.silu(self.norm2(h)))


class ContextSpatialCNN(nn.Module):
    architecture = "context_spatial"
    def __init__(self, scalar_feature_dim=52, observation_version=4,
                 recovery_weight=1.0, width=64):
        super().__init__()
        self.scalar_feature_dim = scalar_feature_dim
        self.observation_version = observation_version
        self.recovery_weight = recovery_weight
        if width <= 0 or width % 8:
            raise ValueError("width must be a positive multiple of 8")
        self.width = width
        self.register_buffer("scalar_scale", torch.tensor(
            [6,6,6,6,6,6,6,8,4,100,100,200,20,20] +
            [1]*(scalar_feature_dim-14), dtype=torch.float32), persistent=False)
        self.register_buffer("action_scale", torch.tensor(
            [10,22,270,6,20], dtype=torch.float32), persistent=False)
        y, x = torch.meshgrid(torch.linspace(-1,1,20),
                              torch.linspace(-1,1,10), indexing="ij")
        self.register_buffer("coordinates", torch.stack((x,y))[None], persistent=False)
        self.context = nn.Sequential(nn.Linear(scalar_feature_dim+56+13,96),
                                     nn.SiLU(), nn.Linear(96,96), nn.SiLU())
        self.stem = nn.Conv2d(3,width,3,padding=1)
        self.blocks = nn.ModuleList(ConditionedBlock(width,96,d) for d in (1,2,4))
        self.compress = nn.Sequential(nn.GroupNorm(8,width), nn.SiLU(),
                                      nn.Conv2d(width,8,1), nn.SiLU())
        # Axis-aware summaries: preserve each row and each column separately.
        self.column = nn.Conv2d(width,16,(20,1))
        self.row = nn.Conv2d(width,16,(1,10))
        self.head = nn.Sequential(nn.Linear(1600+160+320+96,256),
                                  nn.LayerNorm(256), nn.SiLU(),
                                  nn.Linear(256,128), nn.SiLU(), nn.Linear(128,1))
        self.optimizer = torch.optim.Adam(self.parameters(), lr=1e-4)

    def forward(self, board, scalars, action):
        c,a = encode(scalars,action,self.scalar_scale,self.action_scale)
        c = self.context(torch.cat((c,a),1))
        x = self.stem(torch.cat((board,self.coordinates.expand(board.shape[0],-1,-1,-1)),1))
        for block in self.blocks:
            x = block(x,c)
        h = torch.cat((self.compress(x).flatten(1),
                       F.silu(self.column(x)).flatten(1),
                       F.silu(self.row(x)).flatten(1),c),1)
        return self.head(h)

    def batch_predict(self, states_action, device="cpu"):
        if not states_action:
            return []
        import numpy as np
        with torch.no_grad():
            b,s,a = [torch.as_tensor(np.asarray([v[i] for v in states_action]),
                                     dtype=torch.float32,device=device) for i in range(3)]
            if b.ndim == 3:
                b = b.unsqueeze(1)
            return self(b,s,a).squeeze(-1).cpu().tolist()


class ClassicOnehot(ContextSpatialCNN):
    """Exact original classic_onehot inference, for checkpoint transplantation."""
    architecture = "classic_onehot"
    def __init__(self, scalar_feature_dim=52, observation_version=4, recovery_weight=1.):
        nn.Module.__init__(self)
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


class ChampionResidual(ContextSpatialCNN):
    """Exact-function initialization: frozen champion + trainable correction."""
    architecture = "champion_residual"
    def __init__(self, scalar_feature_dim=52, observation_version=4, recovery_weight=1., width=64):
        nn.Module.__init__(self)
        self.scalar_feature_dim = scalar_feature_dim
        self.observation_version = observation_version
        self.recovery_weight = recovery_weight
        self.width = width
        self.base = ClassicOnehot(scalar_feature_dim,observation_version,recovery_weight)
        self.delta = ContextSpatialCNN(scalar_feature_dim,observation_version,recovery_weight,width=width)
        del self.delta.optimizer
        self.base.requires_grad_(False)
        nn.init.zeros_(self.delta.head[-1].weight)
        nn.init.zeros_(self.delta.head[-1].bias)
        self.optimizer = torch.optim.Adam(self.delta.parameters(),lr=1e-5)

    def forward(self,board,scalars,action):
        return self.base(board,scalars,action)+self.delta(board,scalars,action)

    @classmethod
    def from_checkpoint(cls,path,width=64):
        ck = torch.load(path,map_location="cpu",weights_only=True)
        if ck["architecture"] != "classic_onehot":
            raise ValueError("Expected classic_onehot")
        sd = ck["state_dict"]
        raw = sd["fc_V.0.weight"].shape[1]-256-56
        model = cls(raw,ck["format_version"],ck["recovery_weight"],width=width)
        model.base.load_state_dict(sd,strict=True)
        return model


def load_weights(path):
    ck = torch.load(path,map_location="cpu",weights_only=True)
    cls = {"context_spatial":ContextSpatialCNN,
           "champion_residual":ChampionResidual}[ck["architecture"]]
    model = cls(ck["scalar_feature_dim"],ck["format_version"],ck["recovery_weight"],width=ck["width"])
    model.load_state_dict(ck["state_dict"],strict=True)
    return model.eval()


def save_weights(model,path):
    torch.save(dict(state_dict=model.state_dict(),architecture=model.architecture,
                    format_version=model.observation_version,
                    scalar_feature_dim=model.scalar_feature_dim,width=model.width,
                    recovery_weight=model.recovery_weight),path)
