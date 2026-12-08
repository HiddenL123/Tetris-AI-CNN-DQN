"""Physically compact classic-plus-context CNN; both trained branches retained.

Only projection/head dimensions change. Normalized trunks and their statistics
remain intact. Config describes tensor shapes; source indices live in provenance.
"""
import torch
from torch import nn
from .context_spatial import ContextSpatialV2
from .model import MultiplayerCNN


PRUNE_DEFAULTS=dict(base_projection=256,base_value_hidden=128,base_action_hidden=128,
                    delta_hidden=128,row_channels=16,column_channels=16)


class PrunedCombinedCNN(ContextSpatialV2):
    architecture='combined_pruned_v1'

    def __init__(self,scalar_feature_dim=52,observation_version=4,recovery_weight=1.,
                 base_projection=256,base_value_hidden=128,base_action_hidden=128,
                 delta_hidden=128,row_channels=16,column_channels=16,**context_config):
        nn.Module.__init__(self)
        shapes=dict(base_projection=base_projection,base_value_hidden=base_value_hidden,
            base_action_hidden=base_action_hidden,delta_hidden=delta_hidden,row_channels=row_channels,column_channels=column_channels)
        if any(type(v) is not int or not 1<=v<=PRUNE_DEFAULTS[k] for k,v in shapes.items()):
            raise ValueError('Pruned widths must be positive integers no larger than the original widths')
        self.scalar_feature_dim=scalar_feature_dim;self.observation_version=observation_version;self.recovery_weight=recovery_weight
        self.base=MultiplayerCNN(observation_version,'classic_onehot')
        del self.base.optimizer
        self.base.recovery_weight=recovery_weight
        scalar_width=scalar_feature_dim+56
        self.base.hidden_conv_fc=base_projection
        self.base.fc_conv=nn.Linear(64*20*10,base_projection)
        self.base.fc_V=nn.Sequential(nn.Linear(base_projection+scalar_width,base_value_hidden),nn.ReLU(),nn.Linear(base_value_hidden,1))
        self.base.fc_A=nn.Sequential(nn.Linear(base_projection+scalar_width+13,base_action_hidden),nn.ReLU(),nn.Linear(base_action_hidden,1))
        self.delta=ContextSpatialV2(scalar_feature_dim,observation_version,recovery_weight,**context_config)
        del self.delta.optimizer
        self.delta.column=nn.Conv2d(self.delta.width,column_channels,(20,1))
        self.delta.row=nn.Conv2d(self.delta.width,row_channels,(1,10))
        self.delta.shared[0]=nn.Linear(self.delta.config['compression']*200+column_channels*10+row_channels*20+96,256)
        self.delta.shared[3]=nn.Linear(256,delta_hidden)
        self.delta.q=nn.Linear(delta_hidden,1)
        if self.delta.aux is not None:self.delta.aux=nn.Linear(delta_hidden,self.delta.aux.out_features)
        self.model_config=self.delta.config|shapes;self.config=self.model_config.copy()
        self.optimizer=torch.optim.Adam(self.parameters(),lr=3e-6)

    def forward(self,board,scalars,action):
        return self.base(board,scalars,action)+self.delta(board,scalars,action)

    def forward_aux(self,board,scalars,action):
        q,aux=self.delta.forward_aux(board,scalars,action)
        return self.base(board,scalars,action)+q,aux

    def forward_geometry(self,*args):
        raise RuntimeError('Classic branch still requires standard piece IDs')
