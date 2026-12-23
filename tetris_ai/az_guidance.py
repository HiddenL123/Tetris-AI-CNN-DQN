"""Root-only DQN guidance; never invoke a second search tree."""
import copy
import numpy as np
import torch
from .dynamic_policy import last_class
from .native_full_search import probe,supports
from .model import load_multiplayer_weights

def action_key(action):
    pos,r,h,last=action
    return (tuple(pos),int(r),bool(h),last_class(last))

def mix_prior(policy,expert,weight):
    if not np.isfinite(weight) or not 0<=weight<=1:raise ValueError('Invalid guidance weight')
    p=np.asarray(policy,dtype=np.float64);q=np.asarray(expert,dtype=np.float64)
    if p.shape!=q.shape or p.ndim!=1 or not len(p) or not np.isfinite(p).all() or not np.isfinite(q).all() or min(p.min(),q.min())<0 or min(p.sum(),q.sum())<=0:
        raise ValueError('Invalid aligned priors')
    return (1-weight)*p/p.sum()+weight*q/q.sum()

class ChampionGuide:
    def __init__(self,path,device,temperature=.15):
        self.model=load_multiplayer_weights(path,device).eval().requires_grad_(False)
        if getattr(self.model,'algorithm',None)=='ppo':raise ValueError('DQN checkpoint required')
        if not np.isfinite(temperature) or temperature<=0:raise ValueError('Positive finite DQN temperature required')
        self.temperature=temperature

    @torch.inference_mode()
    def prior(self,board,moves):
        # Shallow copy: native probe is read-only and root_paths=True
        # explicitly replaces private continuation with a public placeholder.
        b=copy.copy(board)
        b.observation_version=self.model.observation_version
        b.recovery_weight=self.model.recovery_weight
        if not supports(b):raise ValueError('Unsupported DQN guide board')
        candidates=probe(b,root_paths=True)
        by={action_key(k):v[0] for k,v in candidates.items()}
        if len(by)!=len(candidates):raise ValueError('Duplicate DQN action identity')
        keys=[action_key(k) for k,_ in moves]
        if len(set(keys))!=len(keys) or any(k not in by for k in keys):
            raise ValueError('DQN/AZ legal action mismatch; refusing silent alignment')
        q=np.asarray(self.model.batch_predict([by[k] for k in keys],next(self.model.parameters()).device),dtype=np.float64).reshape(-1)
        if len(q)!=len(keys) or not np.isfinite(q).all():raise ValueError('Invalid DQN Q values')
        p=np.exp((q-q.max())/self.temperature)
        return p/p.sum()
