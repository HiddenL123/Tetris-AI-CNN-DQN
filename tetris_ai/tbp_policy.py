"""Local frozen policies with the same TBP-visible information as external bots."""
import copy
import random
import numpy as np
import torch
from .az_search import choose as az_choose,Session
from .az_guidance import ChampionGuide,action_key
from .dynamic_policy import load_model,legal_moves
from .model import load_multiplayer_weights
from .native_full_search import probe
from .bag_search import blind_states,choose as dqn_choose
from .tbp import representable

def policy_args(p):
    p.add_argument('--model',required=True)
    p.add_argument('--policy',choices=('dqn-greedy','dqn-mcts','az-greedy','az-mcts','az-hybrid'),required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--depth',type=int,default=7)
    p.add_argument('--simulations',type=int,default=64)
    p.add_argument('--batch-leaves',type=int,default=8)
    p.add_argument('--dqn-rounds',type=int,default=4)
    p.add_argument('--root-width',type=int,default=4)
    p.add_argument('--scenarios',type=int,default=2)
    p.add_argument('--dqn-time-ms',type=float)
    p.add_argument('--champion')
    p.add_argument('--guide-weight',type=float,default=.25)
    p.add_argument('--guide-temperature',type=float,default=.15)
    p.add_argument('--threads',type=int,default=1)

class LocalPolicy:
    def __init__(self,a):
        self.a=a
        self.az=a.policy.startswith('az')
        self.model=(load_model if self.az else load_multiplayer_weights)(a.model,a.device).eval().requires_grad_(False)
        self.guide=None
        if a.policy=='az-hybrid':
            if not a.champion:raise ValueError('Hybrid needs --champion')
            self.guide=ChampionGuide(a.champion,a.device,a.guide_temperature)
        self.session=Session() if self.az else None

    def close(self):
        if self.session:self.session.close()

    @torch.inference_mode()
    def pick(self,board,tracker,seed):
        a=self.a;b=copy.copy(board)
        # Standard TBP cannot transmit pending garbage, opponent state,
        # B2B chain length, or last move statistics. Mask on both sides.
        b.pending=[];b.garbage_queue=[];b.opponent_height=b.opponent_pending=b.opponent_rate=0.
        b.clock=0.;b.placement_rate=1.;b.next_lock_clock=1.
        b.back_to_back=int(bool(b.back_to_back));b.last_lines=b.last_attack=0;b.last_spin='No'
        b.observation_version=self.model.observation_version;b.recovery_weight=self.model.recovery_weight
        b.bag=[0,0];b.piece_rng=random.Random(0)
        moves=[(k,s) for k,s in legal_moves(b) if representable(b,k)]
        if not moves:return None
        if self.az:
            if a.policy=='az-greedy':p,_=self.model.evaluate(b,tracker,moves);i=int(p.argmax())
            else:i,_,_,_=az_choose(b,tracker,self.model,self.session,moves=moves,seed=seed,
                depth=a.depth,simulations=a.simulations,batch=a.batch_leaves,
                guide=self.guide,guide_weight=a.guide_weight if self.guide else 0.)
        else:
            by={action_key(k):v for k,v in probe(b,root_paths=True).items()}
            entries=[(k,by[action_key(k)]) for k,_ in moves]
            if a.policy=='dqn-greedy':
                i=int(np.argmax(self.model.batch_predict(blind_states([v[0] for _,v in entries]),a.device)))
            else:
                i,_=dqn_choose(b,entries,self.model,tracker,a.device,depth=a.depth,root_width=a.root_width,
                    scenarios=a.scenarios,seed=seed,method='mcts',simulations=a.dqn_rounds,time_limit_ms=a.dqn_time_ms)
        return moves[i]
