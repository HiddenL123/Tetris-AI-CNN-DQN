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
    def __init__(self, in_channels=1, board_dim=(10, 20), scalar_feature_dim=14, action_feature_dim = 5 ,n_outputs=1):
        super().__init__()

        # board_dim is (width, height) in the repo; we need (H, W) for shapes
        board_w, board_h = board_dim

        self.board_h = board_h
        self.board_w = board_w
        self.scalar_feature_dim = scalar_feature_dim
        self._action_feature_dim = action_feature_dim
        self.n_outputs = n_outputs

        self.hidden_conv_fc = 256        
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

class MultiplayerCNN(DuelingDQNModel):
    """Visible-board CNN conditioned on battle context and explicit rule parameters."""
    def __init__(self, observation_version=4):
        from .multiplayer import scalar_features
        if observation_version not in (4, 5):
            raise ValueError("Trainable CNN observation version must be 4 or 5")
        super().__init__(scalar_feature_dim=scalar_features(observation_version))
        self.recovery_weight = 1.
        self.observation_version = observation_version


def load_multiplayer_weights(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    version=checkpoint.get("format_version")
    if version == 3:
        # Keep the diagnosed baseline evaluable without interpreting its Q values
        # as values trained with recoverability shaping.
        from .multiplayer import SCALAR_FEATURES
        model=DuelingDQNModel(scalar_feature_dim=SCALAR_FEATURES-1).to(device)
        model.recovery_weight=0.
        model.observation_version=3
    elif version in (4, 5):
        model=MultiplayerCNN(observation_version=version).to(device)
        model.recovery_weight=checkpoint["recovery_weight"]
    else:
        raise ValueError("Expected version-3, version-4 or version-5 multiplayer CNN weights")
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()
