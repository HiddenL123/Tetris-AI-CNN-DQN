"""Opt-in candidate DQN architecture. Existing raw v4/v5 transport unchanged.
Standard-piece lookup is an adapter; external geometry is accepted by the student.
"""
import torch
import math
from torch import nn
import torch.nn.functional as F
from .model import MultiplayerCNN, candidate_tensors
from .piece_encoding import tokenize_pieces

# Canonical geometry comes from the engine, not a second hand-maintained table.
AUX_NAMES = ('attack_5','attack_15','max_combo_10','topout_20','height_10','cavity_resolution_10')

def standard_masks():
    from .tetris import TETROMINOS
    m = torch.zeros(9,5,5)
    for i, rotations in TETROMINOS.items():
        cells=rotations[0]
        for x,y in cells: m[i,y,x] = 1
    return m

def piece_tokens(s,a):
    raw = torch.cat((s[:,:7],a[:,3:4]),1)
    if not ((raw>=-1)&(raw<=6)&(raw==raw.round())).all():
        raise ValueError('Piece IDs must be integral -1 (unknown/empty) or0..6')
    return tokenize_pieces(raw)

class Block(nn.Module):
    def __init__(self,w,d,bound):
        super().__init__(); self.bound=bound
        self.n1=nn.GroupNorm(8,w); self.n2=nn.GroupNorm(8,w)
        self.film=nn.Linear(96,2*w)
        self.c1=nn.Conv2d(w,w,3,padding=d,dilation=d); self.c2=nn.Conv2d(w,w,3,padding=1)
        nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)
    def forward(self,x,c):
        a,b=self.film(c).chunk(2,1)
        a,b=self.bound*a.tanh(),self.bound*b.tanh()
        h=self.n1(x)*(1+a[:,:,None,None])+b[:,:,None,None]
        return x+self.c2(F.silu(self.n2(self.c1(F.silu(h)))))

class SpatialAttention(nn.Module):
    """Board queries, piece or board keys. Zero-output residual insertion."""
    def __init__(self,w,heads):
        super().__init__(); self.qnorm=nn.LayerNorm(w); self.knorm=nn.LayerNorm(w)
        self.attn=nn.MultiheadAttention(w,heads,batch_first=True,dropout=0.)
        nn.init.zeros_(self.attn.out_proj.weight); nn.init.zeros_(self.attn.out_proj.bias)
    def forward(self,x,p=None):
        t=x.flatten(2).transpose(1,2); k=self.knorm(t if p is None else p)
        u,_=self.attn(self.qnorm(t),k,k,need_weights=False)
        return (t+u).transpose(1,2).reshape_as(x)

class ContextSpatialV2(nn.Module):
    architecture='context_spatial_v2'
    def __init__(self,scalar_feature_dim=52,observation_version=4,recovery_weight=1.,
                 width=64,compression=16,encoding='mask',cross_attention=True,
                 self_attention=False,heads=4,film_bound=.1,auxiliary=False):
        super().__init__()
        from .multiplayer import scalar_features
        if any(type(v) is not int for v in (width,compression,heads)):
            raise ValueError('Width, compression and heads must be integers')
        if any(type(v) is not bool for v in (cross_attention,self_attention,auxiliary)):
            raise ValueError('Attention and auxiliary flags must be booleans')
        if width<=0 or width%8 or heads<=0 or width%heads or compression<=0 or not math.isfinite(film_bound) or film_bound<0:
            raise ValueError('Invalid width, compression, heads or FiLM bound')
        if encoding not in ('onehot','flat','mask','hybrid'): raise ValueError('Invalid encoding')
        if observation_version not in (4,5) or scalar_feature_dim!=scalar_features(observation_version): raise ValueError('Expected exact v4/v5 scalar layout')
        self.scalar_feature_dim=scalar_feature_dim; self.observation_version=observation_version
        self.recovery_weight=recovery_weight
        self.config=dict(width=width,compression=compression,encoding=encoding,cross_attention=cross_attention,
                         self_attention=self_attention,heads=heads,film_bound=film_bound,auxiliary=auxiliary)
        self.model_config=self.config.copy()
        self.width=width; self.encoding=encoding
        self.register_buffer('scalar_scale',torch.tensor([6,6,6,6,6,6,6,8,4,100,100,200,20,20]+[1]*(scalar_feature_dim-14),dtype=torch.float32),persistent=False)
        self.register_buffer('action_scale',torch.tensor([10,22,270,6,20],dtype=torch.float32),persistent=False)
        self.register_buffer('masks',standard_masks(),persistent=False)
        y,x=torch.meshgrid(torch.linspace(-1,1,20),torch.linspace(-1,1,10),indexing='ij')
        self.register_buffer('coords',torch.stack((x,y))[None],persistent=False)
        # Flags distinguish unknown preview and empty hold. Queue position is explicit.
        if encoding in ('mask','hybrid'):
            self.geometry=nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,32,3,padding=1),nn.SiLU(),nn.Flatten(),nn.Linear(800,32),nn.SiLU())
        pd={'onehot':9,'flat':27,'mask':34,'hybrid':43}[encoding]
        self.piece_project=nn.Linear(pd,width)
        self.position=nn.Parameter(torch.zeros(1,8,width)); nn.init.normal_(self.position,std=.02)
        self.context=nn.Sequential(nn.Linear(scalar_feature_dim-7+4+8*width,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU())
        self.stem=nn.Conv2d(3,width,3,padding=1)
        self.blocks=nn.ModuleList(Block(width,d,film_bound) for d in (1,2,4))
        self.cross=SpatialAttention(width,heads) if cross_attention else None
        self.self_attn=SpatialAttention(width,heads) if self_attention else None
        self.compress=nn.Sequential(nn.GroupNorm(8,width),nn.SiLU(),nn.Conv2d(width,compression,1),nn.SiLU())
        self.column=nn.Conv2d(width,16,(20,1)); self.row=nn.Conv2d(width,16,(1,10))
        self.shared=nn.Sequential(nn.Linear(compression*200+480+96,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,128),nn.SiLU())
        self.q=nn.Linear(128,1)
        self.aux=nn.Linear(128,len(AUX_NAMES)) if auxiliary else None
        self.optimizer=torch.optim.Adam(self.parameters(),lr=1e-4)

    def reset_optimizer(self,lr=None):
        if lr is None:lr=self.optimizer.param_groups[0]['lr']
        self.optimizer=torch.optim.Adam((p for p in self.parameters() if p.requires_grad),lr=lr)

    def piece_features(self,s,a,geometry=None,status=None):
        # External geometry: [B,8,5,5], status [B,8,2] (empty, unknown).
        # Only mask/flat modes support external geometry without standard IDs.
        if geometry is None:
            t=piece_tokens(s,a); hot=F.one_hot(t,9).to(s.dtype)
            if self.encoding == 'onehot':
                return self.piece_project(hot) + self.position
            geometry=self.masks[t]; status=hot[:,:,7:9]
        else:
            if self.encoding not in ('mask','flat') or status is None:
                raise ValueError('External geometry requires mask/flat encoding and status flags')
            if geometry.shape!=(s.shape[0],8,5,5) or status.shape!=(s.shape[0],8,2):
                raise ValueError('Expected geometry[B,8,5,5] and status[B,8,2]')
            if not (((geometry==0)|(geometry==1)).all() and ((status==0)|(status==1)).all() and (status.sum(-1)<=1).all()):
                raise ValueError('Geometry and exclusive status flags must be binary')
            hot=None
        if self.encoding=='flat': f=torch.cat((geometry.flatten(2),status),2)
        else:
            z=self.geometry(geometry.reshape(-1,1,5,5)).reshape(s.shape[0],8,32)
            f=torch.cat((z,status),2)
            if self.encoding=='hybrid': f=torch.cat((f,hot),2)
        return self.piece_project(f)+self.position

    def features(self,board,s,a,geometry=None,status=None):
        if board.shape[1:]!=(1,20,10) or s.shape!=(board.shape[0],self.scalar_feature_dim) or a.shape!=(board.shape[0],5):
            raise ValueError('Expected visible board[B,1,20,10], raw scalars and action[B,5]')
        p=self.piece_features(s,a,geometry,status)
        a=a/self.action_scale
        c=self.context(torch.cat((s[:,7:]/self.scalar_scale[7:],a[:,:3],a[:,4:],p.flatten(1)),1))
        return self.visible_readout(self.spatial_features(board, self.coords, c, p), c)

    def spatial_features(self, board, coords, context, pieces):
        """Apply the inherited three blocks at the caller's board height."""
        x = self.stem(torch.cat((board, coords.expand(len(board), -1, -1, -1)), 1))
        x = self.blocks[0](x, context)
        if self.cross is not None:
            x = self.cross(x, pieces)
        x = self.blocks[1](x, context)
        if self.self_attn is not None:
            x = self.self_attn(x)
        return self.blocks[2](x, context)

    def visible_readout(self, x, context):
        return self.shared(torch.cat((
            self.compress(x).flatten(1),
            F.silu(self.column(x)).flatten(1),
            F.silu(self.row(x)).flatten(1),
            context,
        ), 1))

    def forward(self,board,scalars,action): return self.q(self.features(board,scalars,action))
    def forward_geometry(self,board,scalars,action,geometry,status):
        return self.q(self.features(board,scalars,action,geometry,status))
    def forward_aux(self,board,scalars,action):
        if self.aux is None: raise RuntimeError('Auxiliary heads disabled')
        h=self.features(board,scalars,action); return self.q(h),self.aux(h)
    def batch_predict(self,states_action,device='cpu'):
        if not states_action: return []
        with torch.no_grad():
            return self(*candidate_tensors(states_action, device)).squeeze(-1).cpu().tolist()

class ChampionResidualV2(ContextSpatialV2):
    architecture='champion_residual_v2'
    def __init__(self,scalar_feature_dim=52,observation_version=4,recovery_weight=1.,**config):
        nn.Module.__init__(self)
        self.scalar_feature_dim=scalar_feature_dim; self.observation_version=observation_version; self.recovery_weight=recovery_weight
        self.base=MultiplayerCNN(observation_version,'classic_onehot')
        self.base.recovery_weight=recovery_weight
        del self.base.optimizer
        self.delta=ContextSpatialV2(scalar_feature_dim,observation_version,recovery_weight,**config)
        self.config=self.delta.config.copy(); self.model_config=self.config.copy(); self.width=self.delta.width
        del self.delta.optimizer
        self.base.requires_grad_(False); self.base.eval()
        nn.init.zeros_(self.delta.q.weight); nn.init.zeros_(self.delta.q.bias)
        self.optimizer=torch.optim.Adam(self.delta.parameters(),lr=1e-5)
    def train(self,mode=True):
        super().train(mode); self.base.eval(); return self
    def forward(self,board,scalars,action): return self.base(board,scalars,action)+self.delta(board,scalars,action)
    def forward_aux(self,board,scalars,action):
        q,aux=self.delta.forward_aux(board,scalars,action); return self.base(board,scalars,action)+q,aux
    def forward_geometry(self,*args): raise RuntimeError('Classic champion requires standard piece IDs')
    @classmethod
    def from_checkpoint(cls,path,**config):
        ck=torch.load(path,map_location='cpu',weights_only=True)
        if ck.get('architecture')!='classic_onehot' or ck.get('format_version') not in (4,5): raise ValueError('Expected classic_onehot v4/v5')
        from .multiplayer import scalar_features
        sd=ck['state_dict']; raw=scalar_features(ck['format_version'])
        m=cls(raw,ck['format_version'],ck['recovery_weight'],**config); m.base.load_state_dict(sd,strict=True); return m

def save_weights(model,path):
    # Exclusive create prevents overwriting protected artifacts.
    with open(path,'xb') as f:
        torch.save(dict(architecture=model.architecture,format_version=model.observation_version,
                        scalar_feature_dim=model.scalar_feature_dim,recovery_weight=model.recovery_weight,
                        model_config=model.config,state_dict=model.state_dict()),f)

def load_weights(path):
    from .model import load_multiplayer_weights
    return load_multiplayer_weights(path)
