import torch
from torch import nn
import torch.nn.functional as F
import numpy as np


class DuelingDQNModel(nn.Module):
    """Candidate-placement CNN (historical class name retained).

    The value and action-conditioned branches are summed, not dueling-centered.

    Expects:
    - `board` tensor shape (B, C, H, W) e.g. (B, 1, 20, 10)
    - `scalars` tensor shape (B, scalar_feature_dim)
    - `action_features` tensor shape (B, action_feature_dim) (represented in x,y,rotation,placed_piece, added_garbage)

    The conv stack processes the board, then the flattened conv features are
    projected and concatenated with the scalar features before final FC layers
    that produce `n_outputs` values.
    """
    def __init__(self, in_channels=1, board_dim=(10, 20), scalar_feature_dim=14, action_feature_dim = 5 ,n_outputs=1, hidden_conv_fc=256):
        super().__init__()

        # board_dim is (width, height) in the repo; we need (H, W) for shapes
        board_w, board_h = board_dim

        self.board_h = board_h
        self.board_w = board_w
        self.scalar_feature_dim = scalar_feature_dim
        self._action_feature_dim = action_feature_dim
        self.n_outputs = n_outputs

        self.hidden_conv_fc = hidden_conv_fc
        # Non-persistent buffers preserve existing checkpoint keys while avoiding
        # allocation and host-to-device copies on every forward pass.
        self.register_buffer("scalar_scale", torch.tensor(
            [6, 6, 6, 6, 6, 6, 6, 8, 4, 100, 100, 200, 20, 20]
            + [1] * (scalar_feature_dim - 14), dtype=torch.float32), persistent=False)
        self.register_buffer("action_scale", torch.tensor(
            [10, 22, 270, 6, 20], dtype=torch.float32), persistent=False)
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)

        # LayerNorm takes normalized_shape (C, H, W)
        self.norm1 = nn.LayerNorm([32, board_h, board_w])
        self.norm2 = nn.LayerNorm([64, board_h, board_w])
        self.norm3 = nn.LayerNorm([64, board_h, board_w])

        conv_flat_dim = 64 * board_h * board_w
        self.fc_conv = nn.Linear(conv_flat_dim, self.hidden_conv_fc)

        # After conv features are projected, concatenate scalar features
        combined_dim = self.hidden_conv_fc + scalar_feature_dim

        self.fc_V = nn.Sequential(
            nn.Linear(combined_dim, 128),
            nn.ReLU(),
            nn.Linear(128, self.n_outputs)
        )

        self.fc_A = nn.Sequential(
            nn.Linear(combined_dim + self._action_feature_dim, 128),
            nn.ReLU(),
            nn.Linear(128, self.n_outputs)
        )

        self.optimizer = torch.optim.Adam(self.parameters(), lr=0.0001)

    def forward(self, board, scalars, action):
        # board: (B, C, H, W)
        x = F.relu(self.norm1(self.conv1(board)))
        x = F.relu(self.norm2(self.conv2(x)))
        x = F.relu(self.norm3(self.conv3(x)))

        x = x.view(x.size(0), -1)
        x = F.relu(self.fc_conv(x))

        # scalars: (B, scalar_feature_dim)
        scalars = scalars / self.scalar_scale
        action = action / self.action_scale
        v_input= torch.cat([x, scalars], dim=1)
        a_input = torch.cat([x, scalars, action], dim=1)

        v = self.fc_V(v_input)
        a = self.fc_A(a_input)
        return v + a  # Scalar candidate Q: no single-element advantage centering.


    def batch_predict(self, states_action, device="cpu"):
        """Batch prediction for multiple states at once.

        Expects states as (board, scalars, action) tuples.
        Returns list of scalar values (no gradient).
        """
        if not states_action:
            return []

        with torch.no_grad():
            # Add batch and channel dimensions
            boards = torch.as_tensor(np.asarray([s[0] for s in states_action]), dtype=torch.float32, device=device)
            scalars = torch.as_tensor(np.asarray([s[1] for s in states_action]), dtype=torch.float32, device=device)
            actions = torch.as_tensor(np.asarray([s[2] for s in states_action]), dtype=torch.float32, device=device)

            # Ensure boards have correct shape [batch, 1, 20, 10]
            if boards.dim() == 3:
                boards = boards.unsqueeze(1)

            output = self.forward(boards, scalars, actions)
            return output.squeeze(-1).cpu().tolist()

FORMAT_VERSION = 4
CONFIGURABLE_ARCHITECTURES=('context_spatial_v2','champion_residual_v2','combined_pruned_v1')


def canonical_model_config(architecture,config=None):
    if architecture not in CONFIGURABLE_ARCHITECTURES:
        if config:raise ValueError('This architecture does not accept model_config')
        return {}
    defaults=dict(width=64,compression=16,encoding='mask',cross_attention=True,
                  self_attention=False,heads=4,film_bound=.1,auxiliary=False)
    if architecture=='combined_pruned_v1':
        defaults.update(base_projection=256,base_value_hidden=128,base_action_hidden=128,
                        delta_hidden=128,row_channels=16,column_channels=16)
    if config is not None and not isinstance(config,dict):raise ValueError('model_config must be a JSON object')
    if config and set(config)-set(defaults):raise ValueError('Unknown model_config keys')
    return defaults | (config or {})


def checkpoint_model_config(checkpoint):
    architecture=checkpoint.get('architecture','classic')
    if architecture in CONFIGURABLE_ARCHITECTURES and not isinstance(checkpoint.get('model_config'),dict):
        raise ValueError('Configurable architecture checkpoint is missing model_config')
    return canonical_model_config(architecture,checkpoint.get('model_config'))


def build_model(observation_version=4,architecture='classic',model_config=None):
    config=canonical_model_config(architecture,model_config)
    if architecture in CONFIGURABLE_ARCHITECTURES:
        from .context_spatial import ContextSpatialV2,ChampionResidualV2
        from .multiplayer import scalar_features
        if architecture=='combined_pruned_v1':
            from .pruned_combined import PrunedCombinedCNN
            cls=PrunedCombinedCNN
        else:cls=ContextSpatialV2 if architecture=='context_spatial_v2' else ChampionResidualV2
        return cls(scalar_features(observation_version),observation_version,**config)
    return MultiplayerCNN(observation_version,architecture)

class PieceEncodedCNN(DuelingDQNModel):
    def __init__(self,version,kind):
        from .multiplayer import scalar_features
        from .piece_encoding import PieceEncoder
        raw=scalar_features(version)
        # Keep board trunk and both Q heads; replace only piece representation.
        super().__init__(scalar_feature_dim=raw-10+7*16,action_feature_dim=4+16)
        self.scalar_feature_dim=raw
        self.scalar_scale=torch.tensor([6,6,6,6,6,6,6,8,4,100,100,200,20,20]+[1]*(raw-14),dtype=torch.float32)
        self.encoder=PieceEncoder(kind)
        del self.optimizer

    def forward(self,board,scalars,action):
        from .piece_encoding import piece_tokens
        pieces=self.encoder(piece_tokens(scalars,action))
        x=F.relu(self.norm1(self.conv1(board)))
        x=F.relu(self.norm2(self.conv2(x)))
        x=F.relu(self.norm3(self.conv3(x))).flatten(1)
        x=F.relu(self.fc_conv(x))
        normalized=scalars/self.scalar_scale
        # Drop piece IDs and all three opponent-derived summaries entirely.
        context=torch.cat((normalized[:,7:20],normalized[:,23:],pieces[:,:7].flatten(1)),dim=1)
        act=action/self.action_scale
        act=torch.cat((act[:,:3],act[:,4:],pieces[:,7]),dim=1)
        common=torch.cat((x,context),dim=1)
        return self.fc_V(common)+self.fc_A(torch.cat((common,act),dim=1))

class ResidualBlock(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.layers=nn.Sequential(nn.GroupNorm(8,channels),nn.SiLU(),
            nn.Conv2d(channels,channels,3,padding=dilation,dilation=dilation),
            nn.GroupNorm(8,channels),nn.SiLU(),nn.Conv2d(channels,channels,3,padding=1))

    def forward(self,x):
        return x+self.layers(x)

class MultiplayerCNN(DuelingDQNModel):
    """Visible-board CNN conditioned on battle context and explicit rule parameters."""
    def __init__(self, observation_version=4, architecture='classic'):
        from .multiplayer import scalar_features
        if observation_version not in (4, 5):
            raise ValueError("Trainable CNN observation version must be 4 or 5")
        if architecture not in ('classic','classic_small','classic_onehot','residual_context','blind_onehot','blind_piece_mask'):
            raise ValueError('Unknown CNN architecture')
        if architecture in ('classic','classic_small','classic_onehot'):
            raw=scalar_features(observation_version)
            super().__init__(scalar_feature_dim=raw+(56 if architecture=='classic_onehot' else 0),
                             action_feature_dim=13 if architecture=='classic_onehot' else 5,
                             hidden_conv_fc=128 if architecture=='classic_small' else 256)
            if architecture=='classic_onehot':
                self.scalar_feature_dim=raw
                self.scalar_scale=self.scalar_scale[:raw].clone()
        elif architecture in ('blind_onehot','blind_piece_mask'):
            nn.Module.__init__(self)
            self.piece_model=PieceEncodedCNN(observation_version,'onehot' if architecture=='blind_onehot' else 'mask')
            self.scalar_feature_dim=scalar_features(observation_version)
            self.optimizer=torch.optim.Adam(self.parameters(),lr=.0001)
        else:
            nn.Module.__init__(self)
            self.scalar_feature_dim=scalar_features(observation_version)
            self.register_buffer('scalar_scale',torch.tensor([6,6,6,6,6,6,6,8,4,100,100,200,20,20]+[1]*(self.scalar_feature_dim-14),dtype=torch.float32),persistent=False)
            self.register_buffer('action_scale',torch.tensor([10,22,270,6,20],dtype=torch.float32),persistent=False)
            y,x=torch.meshgrid(torch.linspace(-1,1,20),torch.linspace(-1,1,10),indexing='ij')
            self.register_buffer('coordinates',torch.stack((x,y)).unsqueeze(0),persistent=False)
            self.context=nn.Sequential(nn.Linear(self.scalar_feature_dim+5,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU())
            self.modulation=nn.Linear(96,96)
            self.stem=nn.Conv2d(3,48,3,padding=1)
            self.blocks=nn.Sequential(*(ResidualBlock(48,d) for d in (1,2,4)))
            self.spatial=nn.Sequential(nn.GroupNorm(8,48),nn.SiLU(),nn.Conv2d(48,8,1),nn.SiLU())
            self.head=nn.Sequential(nn.Linear(1600+96,256),nn.SiLU(),nn.Linear(256,128),nn.SiLU(),nn.Linear(128,1))
            self.optimizer=torch.optim.Adam(self.parameters(),lr=.0001)
        self.architecture=architecture
        self.recovery_weight = 1.
        self.observation_version = observation_version

    def forward(self,board,scalars,action):
        if self.architecture=='classic_onehot':
            from .piece_encoding import piece_tokens
            pieces=F.one_hot(piece_tokens(scalars,action),num_classes=9).to(scalars.dtype)
            x=F.relu(self.norm1(self.conv1(board)))
            x=F.relu(self.norm2(self.conv2(x)))
            x=F.relu(self.norm3(self.conv3(x))).flatten(1)
            x=F.relu(self.fc_conv(x))
            normalized=scalars/self.scalar_scale
            common=torch.cat((x,normalized[:,7:],pieces[:,:7].flatten(1)),dim=1)
            act=action/self.action_scale
            act=torch.cat((act[:,:3],act[:,4:],pieces[:,7]),dim=1)
            return self.fc_V(common)+self.fc_A(torch.cat((common,act),dim=1))
        if self.architecture in ('blind_onehot','blind_piece_mask'):
            return self.piece_model(board,scalars,action)
        if self.architecture in ('classic','classic_small'):return super().forward(board,scalars,action)
        context=self.context(torch.cat((scalars/self.scalar_scale,action/self.action_scale),dim=1))
        scale,shift=self.modulation(context).chunk(2,dim=1)
        x=self.stem(torch.cat((board,self.coordinates.expand(board.shape[0],-1,-1,-1)),dim=1))
        x=x*(1+.1*torch.tanh(scale[:,:,None,None]))+.1*shift[:,:,None,None]
        x=self.spatial(self.blocks(x)).flatten(1)
        return self.head(torch.cat((x,context),dim=1))


def load_multiplayer_weights(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get('algorithm')=='ppo':
        if checkpoint.get('architecture')!='ppo_classic' or checkpoint.get('observation_mode')!='opponent_blind':
            raise ValueError('Unsupported PPO checkpoint semantics')
        from .ppo import PPOModel
        model=PPOModel().to(device)
        model.load_state_dict(checkpoint['state_dict'])
        model.recovery_weight=checkpoint['recovery_weight']
        return model.eval()
    version=checkpoint.get("format_version")
    if version == 3:
        # Keep the diagnosed baseline evaluable without interpreting its Q values
        # as values trained with recoverability shaping.
        from .multiplayer import SCALAR_FEATURES
        model=DuelingDQNModel(scalar_feature_dim=SCALAR_FEATURES-1).to(device)
        model.recovery_weight=0.
        model.observation_version=3
    elif version in (4, 5):
        model=build_model(version,checkpoint.get('architecture','classic'),checkpoint_model_config(checkpoint)).to(device)
        model.recovery_weight=checkpoint["recovery_weight"]
    else:
        raise ValueError("Expected version-3, version-4 or version-5 multiplayer CNN weights")
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()
