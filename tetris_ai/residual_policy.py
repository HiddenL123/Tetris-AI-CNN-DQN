"""V2 single context-conditioned residual policy/value network.

Preserves the dynamic policy ABI, but removes the classic CNN entirely.
Shape embeddings are calculated from 28 static orientations per forward,
not by evaluating each candidate's board.
"""
import copy
import torch
from torch import nn
import torch.nn.functional as F

from .context_spatial import Block
from .dynamic_policy import DynamicPolicyValue, SCALARS, EXTRA, ACTION_FEATURES
from .tetris import TETROMINOS

RESIDUAL_ARCH='dynamic_residual_policy_value_v2'


class ResidualPolicyValue(DynamicPolicyValue):
    architecture=RESIDUAL_ARCH

    def __init__(self,source,canonicalize=True):
        nn.Module.__init__(self)
        if source.architecture!='combined_pruned_v1' or source.observation_version!=4 or source.delta.encoding!='onehot':
            raise ValueError('Expected v4 combined onehot source')
        self.canonicalize=bool(canonicalize)
        self.source_config=dict(source.model_config)
        self.recovery_weight=float(source.recovery_weight)
        self.delta=copy.deepcopy(source.delta)
        del self.delta.q;del self.delta.aux
        d=self.delta;w=d.width
        # Preserve the trained three-block trunk and its global readout.
        # New blocks start as exact identity residuals.
        self.extension=nn.ModuleList(Block(w,di,d.config['film_bound']) for di in (1,2))
        for block in self.extension:
            nn.init.zeros_(block.c2.weight);nn.init.zeros_(block.c2.bias)
        self.extra_context=nn.Linear(EXTRA,96)
        nn.init.zeros_(self.extra_context.weight);nn.init.zeros_(self.extra_context.bias)
        # Full 22 rows; maintain the original visible coordinate convention.
        yy,xx=torch.meshgrid(torch.arange(-2,20,dtype=torch.float32)*2/19-1,
                              torch.linspace(-1,1,10),indexing='ij')
        self.register_buffer('full_coords',torch.stack((xx,yy))[None],persistent=False)
        masks=torch.zeros(28,1,4,4)
        for piece in range(7):
            for rotation in range(4):
                for x,y in TETROMINOS[piece][rotation*90]:
                    masks[piece*4+rotation,0,y,x]=1
        self.register_buffer('shape_masks',masks,persistent=False)
        self.shape_encoder=nn.Sequential(nn.Conv2d(1,8,2),nn.SiLU(),nn.Flatten(),
                                         nn.Linear(8*3*3,16),nn.SiLU())
        self.mask_adapter=nn.Linear(16,w,bias=False)
        nn.init.zeros_(self.mask_adapter.weight)
        self.preview_norm=nn.LayerNorm(w)
        self.preview_attention=nn.MultiheadAttention(w,d.config['heads'],dropout=0.,batch_first=True)
        nn.init.zeros_(self.preview_attention.out_proj.weight)
        nn.init.zeros_(self.preview_attention.out_proj.bias)
        self.global_fuse=nn.Sequential(nn.Linear(self.source_config['delta_hidden']+2*w+EXTRA+96,128),
                                      nn.LayerNorm(128),nn.SiLU())
        self.local=nn.Sequential(nn.Conv2d(w,32,1),nn.SiLU())
        self.policy=nn.Sequential(nn.Linear(128+4*32+ACTION_FEATURES+16+4,96),
                                  nn.SiLU(),nn.Linear(96,1))
        self.value=nn.Sequential(nn.Linear(128,64),nn.SiLU(),nn.Linear(64,1))

    def backbone_parameters(self):
        return list(self.delta.parameters())

    @staticmethod
    def geometry_features(board,cells,owner):
        """Immediate lines, row fill and contacts, without afterstate boards.

        Contacts count original blocks and walls, not the piece's own cells.
        Occupied cells arrive sorted in row-major order.
        """
        y=cells//10;x=cells%10;b=board[:,0]
        batch=owner[:,None]
        placed_per_row=(y[:,:,None]==y[:,None,:]).sum(-1)
        row_fill=b.sum(-1)[batch,y]+placed_per_row
        first=torch.cat((torch.ones_like(y[:,:1],dtype=torch.bool),y[:,1:]!=y[:,:-1]),1)
        lines=((row_fill==10)&first).sum(-1).float()/4
        below=(y==21)|(b[batch,(y+1).clamp_max(21),x]>0)
        left=(x==0)|(b[batch,y,(x-1).clamp_min(0)]>0)
        right=(x==9)|(b[batch,y,(x+1).clamp_max(9)]>0)
        return torch.stack((lines,row_fill.mean(-1)/10,
                            below.float().mean(-1),(left.float()+right.float()).mean(-1)/2),1)

    def forward(self,board,s,extra,actions,cells,owner):
        if board.ndim!=4 or board.shape[1:]!=(1,22,10) or s.shape!=(len(board),SCALARS) or extra.shape!=(len(board),EXTRA):
            raise ValueError('Expected batched pre-move tensors')
        if actions.shape!=(len(owner),ACTION_FEATURES) or cells.shape!=(len(owner),4):
            raise ValueError('Expected ragged action tensors')
        d=self.delta
        # Context retains the inherited piece-ID path, enriched by actual
        # geometry. Empty hold and unknown remain distinct status tokens.
        ids=torch.cat((s[:,:7].long(),torch.full_like(s[:,:1].long(),-1)),1)
        ids=torch.where(ids<0,8,ids)
        ids=torch.cat((ids[:,:1],torch.where(ids[:,1:2]==8,7,ids[:,1:2]),ids[:,2:]),1)
        hot=F.one_hot(ids,9).to(s.dtype)
        shapes=self.shape_encoder(self.shape_masks)
        canonical=torch.cat((shapes[::4],shapes.new_zeros((2,16))),0)
        p=d.piece_project(hot)+d.position+self.mask_adapter(canonical[ids])
        norm=self.preview_norm(p)
        p=p+self.preview_attention(norm,norm,norm,need_weights=False)[0]
        neutral=s.new_zeros((len(board),4))
        ctx=d.context(torch.cat((s[:,7:]/d.scalar_scale[7:],neutral,p.flatten(1)),1))+self.extra_context(extra)
        x=d.stem(torch.cat((board,self.full_coords.expand(len(board),-1,-1,-1)),1))
        x=d.blocks[0](x,ctx)
        if d.cross is not None:x=d.cross(x,p)
        x=d.blocks[1](x,ctx)
        if d.self_attn is not None:x=d.self_attn(x)
        x=d.blocks[2](x,ctx)
        for block in self.extension:x=block(x,ctx)
        vis=x[:,:,2:]
        z=d.shared(torch.cat((d.compress(vis).flatten(1),F.silu(d.column(vis)).flatten(1),
                               F.silu(d.row(vis)).flatten(1),ctx),1))
        g=self.global_fuse(torch.cat((z,x.mean((2,3)),x.amax((2,3)),extra,ctx),1))
        spatial=self.local(x).permute(0,2,3,1).reshape(len(board),220,32)
        selected=spatial[owner[:,None],cells].reshape(len(owner),128)
        piece=actions[:,10:17].argmax(1);rotation=actions[:,2:6].argmax(1)
        geometry=self.geometry_features(board,cells,owner)
        logits=self.policy(torch.cat((g[owner],selected,actions,shapes[piece*4+rotation],geometry),1)).flatten()
        return logits,self.value(g).flatten()
