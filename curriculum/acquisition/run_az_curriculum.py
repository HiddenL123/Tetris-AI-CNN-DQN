"""V2.1 tactical acquisition from trusted local V6 banks.

Only public root data is used; hidden saved piece tails and demonstration
actions are not used. Unknown bag phase is sampled conditional on the visible
six-piece sequence. Synthetic roots incompatible with any seven-bag phase are
skipped explicitly. Policy-only targets avoid mixing solo and battle returns.
"""
import argparse
import copy
import random
from pathlib import Path
import numpy as np
import torch
from curriculum.run_curriculum_v6 import Bank,atomic_json
from curriculum.distillation.run_dynamic_policy import engine
from evaluation.evaluate_az_panel import search_args
from tetris_ai.az_search import Session,choose
from tetris_ai.bag_search import PublicBagTracker
from tetris_ai.dynamic_policy import legal_moves,encode_board,load_model
from tetris_ai.learning import board_health
from tetris_ai.rating import digest

def public_bag(current,queue,rng):
    visible=[current,*queue]
    valid=[]
    for phase in range(7):
        remaining=set(range(7))
        prefix=rng.sample(sorted(remaining-set(visible[:7-phase])),phase) if len(remaining-set(visible[:7-phase]))>=phase else None
        if prefix is None:continue
        t=PublicBagTracker.__new__(PublicBagTracker)
        t.remaining=remaining;t.queue=list(queue)
        try:
            for p in prefix+visible:t._observe(p)
        except ValueError:continue
        valid.append(t)
    if not valid:raise ValueError('No compatible public bag phase')
    return rng.choice(valid)

def health(b):
    return board_health(b.board[b.hidden_rows:])

def rollout(a,model,root,seed,*,search=True):
    b=copy.deepcopy(root['env'].player)
    rng=random.Random(seed)
    try:t=public_bag(b.current_piece,b.queue,rng)
    except ValueError:return [],dict(eligible=False,reason='incompatible_public_bag')
    if b.game_over or b.garbage_queue or b.observation_version!=4 or b.recovery_weight!=model.recovery_weight:
        return [],dict(eligible=False,reason='incompatible_root')
    b.bag=sorted(t.remaining);rng.shuffle(b.bag)
    b.piece_rng=random.Random(seed+1)
    initial=health(b);generated=0;named=False;rows=[];played=0
    goal=int(root.get('goal_lines',2));horizon=min(a.tactical_depth,max(1,int(root['depth'])+a.tactical_slack))
    # No invented future attacks; existing pending packets remain real.
    with Session() as session,torch.inference_mode():
        for _ in range(horizon):
            if b.game_over:break
            moves=legal_moves(b)
            if not moves:break
            if search:
                k,moves,visits,_=choose(b,t,model,session,moves=moves,seed=rng.getrandbits(64),
                    depth=a.depth,simulations=a.simulations,batch=a.batch_leaves,cpuct=a.cpuct,
                    widen_k=a.widen_k,widen_alpha=a.widen_alpha,noise=0.,
                    value_mode=a.value_mode,value_scale=a.value_scale,value_bias=a.value_bias)
                rows.append((encode_board(b,t,moves,model.canonicalize),visits.astype(np.float32)/visits.sum()))
            else:
                p,_=model.evaluate(b,t,moves);k=int(p.argmax())
            action,seq=moves[k];draws=1+int(action[2] and b.held_piece==-1)
            b.play_moves(action,move_seq=seq,mode='realistic')
            b.clock+=1/b.placement_rate;b.resolve_garbage(rng)
            played+=1;generated+=int(b.last_attack)
            named|=b.last_spin=='T Full' and b.last_lines==goal
            if b.game_over:break
            t.advance(b.queue,draws)
    end=health(b)
    safe=played>0 and not b.game_over and end['holes']<=initial['holes']+2 and end['height']<=max(initial['height']+3,10)
    # Alternative solutions judged by attack efficiency, not named move identity.
    target=(4 if goal==2 else 6)/max(1,int(root['depth']))
    app=generated/max(1,played)
    success=bool(safe and (named or app>=target))
    return rows if success else [],dict(eligible=True,success=success,safe=bool(safe),named=bool(named),
        generated_app=app,target_app=target,played=played,holes_delta=end['holes']-initial['holes'])

def collect(a,model,bank,split,seed,n,*,search=True):
    refs=list(bank.refs[split]);random.Random(seed).shuffle(refs)
    data=[];reports=[]
    for i,ref in enumerate(refs[:n]):
        rows,report=rollout(a,model,bank.get(ref),seed+i,search=search)
        data.extend(rows);reports.append(report|{'ref':list(ref)})
    return data,reports

def tactical_args(p):
    p.add_argument('--tactical-depth',type=int,default=7)
    p.add_argument('--tactical-slack',type=int,default=2)
    p.add_argument('--tactical-roots',type=int,default=64)
    p.add_argument('--tactical-validation-roots',type=int,default=32)

def main():
    p=argparse.ArgumentParser(description=__doc__);search_args(p);tactical_args(p)
    p.add_argument('--bank',type=Path,required=True,help='Trusted local V6 pickle bank')
    p.add_argument('--model',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--split',choices=('train','validation','test'),default='validation')
    p.add_argument('--seed',type=int,default=12200000);p.add_argument('--greedy',action='store_true')
    a=p.parse_args();torch.set_num_threads(a.threads);engine()
    bank=Bank(a.bank);model=load_model(a.model,a.device)
    a.output.mkdir(parents=True,exist_ok=False)
    _,reports=collect(a,model,bank,a.split,a.seed,a.tactical_roots,search=not a.greedy)
    eligible=[r for r in reports if r['eligible']]
    atomic_json(a.output/'results.json',dict(bank=bank.signature(),model=digest(a.model),
        split=a.split,search=not a.greedy,attempted=len(reports),eligible=len(eligible),
        success=sum(r['success'] for r in eligible)/max(1,len(eligible)),reports=reports))

if __name__=='__main__':main()
