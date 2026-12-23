"""V2 dynamic policy/value model: native legal moves, one CNN per state.

Distinct checkpoint/API from DQN. Standard 22x10 tetromino game, v4
source; no candidate-afterstate inference, fixed action vocabulary or
global position cache. Reflection is a feature transform, never a
reflection of the simulator's legal move generator or execution path.
"""
import copy
import math
import random

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from . import native_search as native
from .learning import recoverability_potential
from .rules import Rules
from .tetris import TETROMINOS

ARCH='dynamic_policy_value_v2'
SCALARS=52
EXTRA=49
ACTION_FEATURES=17
MIRROR=(0,1,3,2,5,4,6)


def last_class(last):
    if last in (None,'','Default'):return 0
    if last in ('move','other'):return 1
    if last=='rotate':return 2
    raise ValueError(f'Unknown movement class: {last!r}')


def placed_piece(state,hold):
    return (state['hold'] if state['hold']!=-1 else state['queue'][0]) if hold else state['current']


def mirror_piece(piece):
    return -1 if piece==-1 else MIRROR[piece]


def _mirror_pose_geometry(piece,pos,rotation):
    """Exact reflection of occupied cells, including negative SRS origins."""
    new_piece=MIRROR[piece];new_rotation=(-rotation)%360
    x,y=pos
    reflected={(9-x-dx,y+dy) for dx,dy in TETROMINOS[piece][rotation]}
    offsets=TETROMINOS[new_piece][new_rotation]
    nx=min(i for i,j in reflected)-min(i for i,j in offsets)
    ny=min(j for i,j in reflected)-min(j for i,j in offsets)
    if {(nx+i,ny+j) for i,j in offsets}!=reflected:
        raise ValueError('Piece reflection does not match geometry')
    return (nx,ny),new_rotation


# Static shape/offset tables, never a position cache.
MIRROR_POSES={(p,r):_mirror_pose_geometry(p,(0,0),r)
              for p in range(7) for r in (0,90,180,270)}
CELL_OFFSETS=np.asarray([[TETROMINOS[p][r] for r in (0,90,180,270)]
                         for p in range(7)],dtype=np.int64)

def mirror_pose(piece,pos,rotation):
    (dx,dy),r=MIRROR_POSES[piece,rotation]
    return (dx-pos[0],dy+pos[1]),r

def mirror_position(board,state,actions):
    b=np.ascontiguousarray(np.asarray(board)[:,::-1])
    s=dict(state)
    pos,r=mirror_pose(state['current'],state['pose'],state['rotation'])
    s.update(current=mirror_piece(state['current']),hold=mirror_piece(state['hold']),
             queue=[mirror_piece(p) for p in state['queue']],
             bag_remaining=sorted(mirror_piece(p) for p in state['bag_remaining']),
             pose=list(pos),rotation=r)
    reflected=[]
    for p,r,h,last in actions:
        p,r=mirror_pose(placed_piece(state,h),p,r)
        reflected.append((p,r,h,last))
    return b,s,reflected


def canonical_position(board,state,actions,enabled=True):
    """Canonicalize representation only. Keep action order and real witnesses.

    Lexicographically compare geometry first, then public piece/pose context.
    On an exact symmetry tie retain orientation. Never infer a mirrored
    legal set from a real one, because spawn and kick reachability can differ.
    """
    b=np.ascontiguousarray(board)
    if not enabled:return b,state,list(actions),False
    def key(b,s):
        return (b.tobytes(),s['current'],s['hold'],tuple(s['queue']),
                tuple(sorted(s['bag_remaining'])),tuple(s['pose']),s['rotation'])
    mb,ms,_=mirror_position(b,state,[])
    if key(mb,ms)<key(b,state):
        ma=[(*mirror_pose(placed_piece(state,h),p,r),h,last) for p,r,h,last in actions]
        return mb,ms,ma,True
    return b,state,list(actions),False


def public_state(board,tracker):
    from dataclasses import asdict
    if tracker.queue!=list(board.queue):raise ValueError('Stale public preview')
    return dict(current=int(board.current_piece),hold=int(board.held_piece),queue=list(board.queue),
        bag_remaining=sorted(tracker.remaining),pose=list(board.current_pos),rotation=int(board.current_rotation),
        last_move=board.last_move,hold_used=bool(board.hold_used),combo=int(board.combo),
        b2b=int(board.back_to_back),pending=[[int(p.lines),float(p.due)] for p in board.pending],
        clock=float(board.clock),rate=float(board.placement_rate),rules=asdict(board.rules),
        garbage_queue=list(board.garbage_queue),last_lines=int(board.last_lines),
        last_spin=board.last_spin,last_attack=int(board.last_attack),
        recovery_weight=float(board.recovery_weight),observation_version=int(board.observation_version))


def encode_state(board,state):
    """Pre-move scalars with the shape of the V1 input, not its semantics."""
    b=np.asarray(board)
    if b.shape!=(22,10) or not np.all((b==0)|(b==1)):
        raise ValueError('Expected binary standard 22x10 board')
    b=b.astype(np.float32,copy=True)
    if state['observation_version']!=4:raise ValueError('V2 bootstrap supports v4 source only')
    p,h=int(state['current']),int(state['hold'])
    q=list(state['queue']);remaining=set(state['bag_remaining'])
    if p not in range(7) or h not in range(-1,7) or len(q)!=5 or any(v not in range(7) for v in q) or not remaining<=set(range(7)):
        raise ValueError('Invalid public piece state')
    clock=float(state['clock']);rate=float(state['rate'])
    if not math.isfinite(clock) or not math.isfinite(rate) or rate<=0:raise ValueError('Invalid clock/rate')
    pending=state['pending'];g=state['garbage_queue']
    vis=b[2:].astype(bool);heights=np.where(vis.any(axis=0),20-vis.argmax(axis=0),0)
    holes=(np.maximum.accumulate(vis,axis=0)&~vis).sum()
    rules=Rules(**state['rules'])
    phi=float(state['recovery_weight'])*recoverability_potential(b[2:])
    s=[p,h,*q,state['last_attack'],state['last_lines'],int(holes),
       int(np.abs(np.diff(heights)).sum()),int(heights.sum()),g[0] if g else 0,sum(g[1:])]
    s += [state['combo']/10,state['b2b']/10,sum(n for n,d in pending)/22,
          sum(n for n,d in pending if d<=clock)/22,
          min((max(0.,d-clock) for n,d in pending),default=0.)/5,len(pending)/10,
          0.,0.,0.,clock/300,rate/2]
    s += rules.vector()+[phi]
    due=np.zeros(9,np.float32)
    for n,d in pending:due[min(8,max(0,math.ceil((d-clock)*rate-1e-9)))]+=n/22
    rotation=int(state['rotation'])
    if rotation not in (0,90,180,270):raise ValueError('Invalid rotation')
    spin={'No':0,'T Mini':1,'T Full':2}[state['last_spin']]
    x,y=state['pose']
    extra=[float(i in remaining) for i in range(7)]+[float(state['hold_used']),x/10,y/22]
    extra += [float(i==rotation//90) for i in range(4)]
    extra += [float(i==last_class(state['last_move'])) for i in range(3)]
    extra += [float(i==spin) for i in range(3)]+due.tolist()+b[:2].flatten().tolist()
    s=np.asarray(s,np.float32);extra=np.asarray(extra,np.float32)
    if s.shape!=(SCALARS,) or extra.shape!=(EXTRA,) or not np.isfinite(s).all() or not np.isfinite(extra).all():
        raise ValueError('Invalid state encoding')
    return b,s,extra


def encode_actions(board,state,actions):
    """17 features and four cell indices per exact engine action."""
    if not actions:return np.empty((0,ACTION_FEATURES),np.float32),np.empty((0,4),np.int64)
    raw=np.asarray([(int(pos[0]),int(pos[1]),int(r),int(bool(h)),last_class(last))
                    for pos,r,h,last in actions],np.int64)
    if len(set(map(tuple,raw)))!=len(raw):raise ValueError('Duplicate encoded engine action')
    if not np.isin(raw[:,2],(0,90,180,270)).all():raise ValueError('Invalid action rotation')
    hold=raw[:,3].astype(bool)
    if state['hold_used'] and hold.any():raise ValueError('Illegal hold in action list')
    piece=np.where(hold,placed_piece(state,True),state['current'])
    r=raw[:,2]//90
    occupied=CELL_OFFSETS[piece,r]+raw[:,None,:2]
    x=occupied[:,:,0];y=occupied[:,:,1]
    if not ((0<=x)&(x<10)&(0<=y)&(y<22)).all() or np.asarray(board)[y,x].any():
        raise ValueError('Action cells out of bounds or occupied')
    cells=np.sort(y*10+x,axis=1)
    features=np.concatenate((raw[:,:2]/np.array([10.,22.]),np.eye(4)[r],raw[:,3:4],
                             np.eye(3)[raw[:,4]],np.eye(7)[piece]),axis=1).astype(np.float32)
    return features,cells


def encode_position(board,state,actions,canonicalize=True):
    b,s,actions,_=canonical_position(board,state,actions,canonicalize)
    b,sc,e=encode_state(b,s)
    a,c=encode_actions(b,s,actions)
    return b,sc,e,a,c


def legal_moves(board,*,with_paths=True):
    """Native move-only generation, no candidate afterstates or private draws."""
    if not native.fast_engine() or native.movegen()!='bitparallel':
        raise RuntimeError('Dynamic policy requires fast native bitparallel movegen')
    if board.game_over:return []
    result=[]
    for h in (False,True):
        if h and board.hold_used:break
        b=board
        if h:
            b=copy.copy(board);b.queue=list(board.queue);b.bag=[0,0]
            b.piece_rng=random.Random(0);b.current_pos=list(board.current_pos)
            b.hold_piece()
        if b.game_over or not b.is_valid_position(b._get_rotated_piece(b.current_rotation),b.current_pos):continue
        moves=native.enumerate_placements(b,with_paths=with_paths)
        if moves is None:raise RuntimeError('Native move enumeration rejected state')
        result.extend(((tuple(pos),int(rot),h,last),seq) for pos,rot,last,seq in moves)
    return result


def encode_board(board,tracker,moves,canonicalize=True):
    return encode_position(board.board,public_state(board,tracker),[k for k,_ in moves],canonicalize)


def encode_bank_row(row,canonicalize=True):
    state=row['meta']['public'];lasts=row['meta']['last_moves']
    if len(lasts)!=len(row['actions']):raise ValueError('Missing movement classes')
    actions=[]
    for (x,y,r,h,t),last in zip(row['actions'],lasts):
        if bool(t)!=(last_class(last)==2):raise ValueError('Inconsistent spin eligibility')
        actions.append(((int(x),int(y)),int(r),bool(h),last))
    return encode_position(row['board'],state,actions,canonicalize)


def pack_batch(rows,device):
    """Ragged candidates: contiguous concatenation + owning-state index."""
    if not rows:raise ValueError('Empty state batch')
    b,s,e,a,c=zip(*rows)
    lengths=[len(x) for x in a]
    owner=np.repeat(np.arange(len(rows),dtype=np.int64),lengths)
    return (torch.as_tensor(np.stack(b),dtype=torch.float32,device=device).unsqueeze(1),
            torch.as_tensor(np.stack(s),dtype=torch.float32,device=device),
            torch.as_tensor(np.stack(e),dtype=torch.float32,device=device),
            torch.as_tensor(np.concatenate(a),dtype=torch.float32,device=device),
            torch.as_tensor(np.concatenate(c),dtype=torch.long,device=device),
            torch.as_tensor(owner,dtype=torch.long,device=device)),lengths


class DynamicPolicyValue(nn.Module):
    architecture=ARCH
    algorithm='dynamic_policy_value'
    observation_version=4

    def __init__(self,source,canonicalize=True):
        super().__init__()
        if source.architecture!='combined_pruned_v1' or source.observation_version!=4 or source.delta.encoding!='onehot':
            raise ValueError('Expected combined_pruned_v1 v4 onehot source')
        self.canonicalize=bool(canonicalize)
        self.source_config=dict(source.model_config)
        self.recovery_weight=float(source.recovery_weight)
        self.base=copy.deepcopy(source.base);self.delta=copy.deepcopy(source.delta)
        # The old V branch is NOT a calibrated state value; preserve only
        # its first learned representation, not its final Q prediction.
        self.base.fc_V=nn.Sequential(self.base.fc_V[0],self.base.fc_V[1])
        del self.base.fc_A
        del self.delta.q;del self.delta.aux
        self.extra_context=nn.Linear(EXTRA,96)
        nn.init.zeros_(self.extra_context.weight);nn.init.zeros_(self.extra_context.bias)
        self.global_fuse=nn.Sequential(nn.Linear(self.source_config['base_projection']+
            self.source_config['base_value_hidden']+self.source_config['delta_hidden']+EXTRA,128),
            nn.LayerNorm(128),nn.SiLU())
        self.local=nn.Conv2d(64+self.delta.width,32,1)
        self.raw_local=nn.Conv2d(1,32,3,padding=1)
        self.policy=nn.Sequential(nn.Linear(128+4*32+ACTION_FEATURES,96),nn.SiLU(),nn.Linear(96,1))
        self.value=nn.Sequential(nn.Linear(128,64),nn.SiLU(),nn.Linear(64,1))

    def backbone_parameters(self):
        return list(self.base.parameters())+list(self.delta.parameters())

    def forward(self,board,s,extra,actions,cells,owner):
        """Return flat legal logits[N], and base-return values[B]."""
        if board.ndim!=4 or board.shape[1:]!=(1,22,10) or s.shape!=(len(board),SCALARS) or extra.shape!=(len(board),EXTRA):
            raise ValueError('Expected batched pre-move tensors')
        if actions.shape!=(len(owner),ACTION_FEATURES) or cells.shape!=(len(owner),4):
            raise ValueError('Expected ragged action tensors')
        b=board[:,:,2:];base=self.base;d=self.delta
        ids=torch.cat((s[:,:7].long(),torch.full_like(s[:,:1].long(),-1)),1)
        ids=torch.where(ids<0,8,ids)
        ids=torch.cat((ids[:,:1],torch.where(ids[:,1:2]==8,7,ids[:,1:2]),ids[:,2:]),1)
        hot=F.one_hot(ids,9).to(s.dtype)
        # Classic and context-spatial trunks each run once per STATE.
        x=F.relu(base.norm1(base.conv1(b)))
        x=F.relu(base.norm2(base.conv2(x)))
        x=F.relu(base.norm3(base.conv3(x)))
        z=F.relu(base.fc_conv(x.flatten(1)))
        cv=base.fc_V(torch.cat((z,(s/base.scalar_scale)[:,7:],hot[:,:7].flatten(1)),1))
        p=d.piece_project(hot)+d.position
        neutral=torch.zeros((len(board),4),device=s.device,dtype=s.dtype)
        ctx=d.context(torch.cat((s[:,7:]/d.scalar_scale[7:],neutral,p.flatten(1)),1))+self.extra_context(extra)
        y=d.stem(torch.cat((b,d.coords.expand(len(board),-1,-1,-1)),1))
        y=d.blocks[0](y,ctx)
        if d.cross is not None:y=d.cross(y,p)
        y=d.blocks[1](y,ctx)
        if d.self_attn is not None:y=d.self_attn(y)
        y=d.blocks[2](y,ctx)
        dz=d.shared(torch.cat((d.compress(y).flatten(1),F.silu(d.column(y)).flatten(1),
                               F.silu(d.row(y)).flatten(1),ctx),1))
        global_features=self.global_fuse(torch.cat((z,cv,dz,extra),1))
        spatial=F.silu(F.pad(self.local(torch.cat((x,y),1)),(0,0,2,0))+self.raw_local(board))
        spatial=spatial.permute(0,2,3,1).reshape(len(board),220,32)
        selected=spatial[owner[:,None],cells].reshape(len(owner),128)
        logits=self.policy(torch.cat((global_features[owner],selected,actions),1)).flatten()
        return logits,self.value(global_features).flatten()

    @torch.inference_mode()
    def evaluate(self,board,tracker,moves=None):
        if moves is None:moves=legal_moves(board)
        if not moves:raise ValueError('No legal moves in live position')
        device=next(self.parameters()).device
        inputs,_=pack_batch([encode_board(board,tracker,moves,self.canonicalize)],device)
        logits,v=self(*inputs)
        return logits.softmax(0).cpu().numpy(),float(v[0])


def save_model(path,model,provenance):
    # Separate artifact, never overwrite source/archived weights.
    with open(path,'xb') as f:
        torch.save(dict(architecture=model.architecture,format_version=1,source_config=model.source_config,
                        recovery_weight=model.recovery_weight,canonicalize=model.canonicalize,
                        provenance=provenance,state_dict=model.state_dict()),f)


def load_model(path,device='cpu'):
    from .model import build_model
    ck=torch.load(path,map_location='cpu',weights_only=True)
    from .residual_policy import RESIDUAL_ARCH, ResidualPolicyValue
    classes={ARCH:DynamicPolicyValue,RESIDUAL_ARCH:ResidualPolicyValue}
    if ck.get('architecture') not in classes or ck.get('format_version')!=1:raise ValueError('Expected V2 policy/value weights')
    source=build_model(4,'combined_pruned_v1',ck['source_config'])
    source.recovery_weight=ck['recovery_weight']
    model=classes[ck['architecture']](source,ck['canonicalize'])
    model.load_state_dict(ck['state_dict'],strict=True)
    model.value_target_mode=ck.get('provenance',{}).get('value_target_mode','base')
    from .az_value import MODES
    if model.value_target_mode not in MODES:raise ValueError('Unknown V2 value target mode')
    return model.to(device).eval()
