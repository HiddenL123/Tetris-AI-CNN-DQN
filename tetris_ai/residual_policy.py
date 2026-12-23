"""V2 single context-conditioned residual policy/value network.

Preserves the dynamic policy ABI, but removes the classic CNN entirely.
Shape embeddings are calculated from 28 static orientations per forward,
not by evaluating each candidate's board.
"""
import torch
from torch import nn

from .context_spatial import Block
from .dynamic_policy import DynamicPolicyValue, EXTRA
from .tetris import TETROMINOS

RESIDUAL_ARCH='dynamic_residual_policy_value_v2'


class ResidualPolicyValue(DynamicPolicyValue):
    architecture=RESIDUAL_ARCH

    def __init__(self,source,canonicalize=True):
        nn.Module.__init__(self)
        self._init_source(source, canonicalize, include_base=False)
        d=self.delta;w=d.width
        # Preserve the trained three-block trunk and its global readout.
        # New blocks start as exact identity residuals.
        self.extension=nn.ModuleList(Block(w,di,d.config['film_bound']) for di in (1,2))
        for block in self.extension:
            nn.init.zeros_(block.c2.weight);nn.init.zeros_(block.c2.bias)
        self._init_context()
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
        self._init_heads(extra_features=16 + 4)  # shape embedding and contacts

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

    def _encode_board(self, board, s, extra, actions, cells, owner, ids, hot):
        d = self.delta
        shapes=self.shape_encoder(self.shape_masks)
        canonical=torch.cat((shapes[::4],shapes.new_zeros((2,16))),0)
        p=d.piece_project(hot)+d.position+self.mask_adapter(canonical[ids])
        norm=self.preview_norm(p)
        p=p+self.preview_attention(norm,norm,norm,need_weights=False)[0]
        ctx = self._context(s, extra, p)
        x = d.spatial_features(board, self.full_coords, ctx, p)
        for block in self.extension:
            x = block(x, ctx)
        z = d.visible_readout(x[:, :, 2:], ctx)
        g=self.global_fuse(torch.cat((z,x.mean((2,3)),x.amax((2,3)),extra,ctx),1))
        spatial = self.local(x)
        piece=actions[:,10:17].argmax(1);rotation=actions[:,2:6].argmax(1)
        geometry=self.geometry_features(board,cells,owner)
        return g, spatial, (shapes[piece * 4 + rotation], geometry)
