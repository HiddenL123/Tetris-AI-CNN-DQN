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
from collections import defaultdict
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

def public_bag(current,queue,rng,phase_hint=None):
    visible=[current,*queue]
    valid=[]
    for phase in range(7) if phase_hint is None else (phase_hint,):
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

def play_lock(b,t,action,seq,rng):
    draws=1+int(action[2] and b.held_piece==-1)
    b.play_moves(action,move_seq=seq,mode='realistic')
    b.clock+=1/b.placement_rate;b.resolve_garbage(rng)
    if not b.game_over:t.advance(b.queue,draws)

def reference_attack(b,t,path,seed):
    # Replay certified actions ONLY as a scalar reference on the same sampled
    # public continuation, never as policy labels or model inputs.
    b=copy.deepcopy(b);t=copy.deepcopy(t);rng=random.Random(seed)
    generated=0
    for action in path:
        if b.game_over:return None
        options=dict(legal_moves(b))
        if action not in options:return None
        play_lock(b,t,action,options[action],rng)
        generated+=int(b.last_attack)
    if b.game_over:return None
    return generated,health(b)

def rollout(a,model,root,seed,*,search=True):
    b=copy.deepcopy(root['env'].player)
    from tetris_ai.native_full_search import supports
    if not supports(b) or b.hold_used:return [],dict(eligible=False,reason='unsupported_or_midhold_root')
    rng=random.Random(seed)
    try:t=public_bag(b.current_piece,b.queue,rng,root.get('public_phase'))
    except ValueError:return [],dict(eligible=False,reason='incompatible_public_bag')
    if b.game_over or b.garbage_queue or b.observation_version!=4 or b.recovery_weight!=model.recovery_weight:
        return [],dict(eligible=False,reason='incompatible_root')
    b.bag=sorted(t.remaining);rng.shuffle(b.bag)
    b.piece_rng=random.Random(seed+1)
    initial=health(b);generated=0;named=False;rows=[];played=0
    goal=int(root.get('goal_lines',2));path=root['paths'][0]
    if not path or len(path)>a.tactical_depth:
        return [],dict(eligible=False,reason='reference_horizon_exceeds_budget')
    reference=reference_attack(b,t,path,seed+2)
    if reference is None or reference[0]<=0:
        return [],dict(eligible=False,reason='reference_not_reachable_on_public_sample')
    expected,ref_health=reference
    target=expected/len(path)
    horizon=min(a.tactical_depth,len(path)+a.tactical_slack)
    rng=random.Random(seed+2)
    search_rng=random.Random(seed+3)
    def safe_now(h):
        return (not b.game_over and h['holes']<=min(initial['holes']+2,ref_health['holes']+1)
            and h['height']<=min(max(initial['height']+3,10),ref_health['height']+2))
    # No invented future attacks; existing pending packets remain real.
    with Session() as session,torch.inference_mode():
        for _ in range(horizon):
            if b.game_over:break
            moves=legal_moves(b)
            if not moves:break
            if search:
                k,moves,visits,_=choose(b,t,model,session,moves=moves,seed=search_rng.getrandbits(64),
                    depth=a.depth,simulations=a.simulations,batch=a.batch_leaves,cpuct=a.cpuct,
                    widen_k=a.widen_k,widen_alpha=a.widen_alpha,noise=0.,
                    value_mode=a.value_mode,value_scale=a.value_scale,value_bias=a.value_bias,
                    guide=getattr(a,'guide',None),guide_weight=getattr(a,'guide_weight',0.))
                rows.append((encode_board(b,t,moves,model.canonicalize),visits.astype(np.float32)/visits.sum()))
            else:
                p,_=model.evaluate(b,t,moves);k=int(p.argmax())
            action,seq=moves[k]
            play_lock(b,t,action,seq,rng)
            played+=1;generated+=int(b.last_attack)
            named|=(b.last_lines==goal and (goal==4 or b.last_spin=='T Full'))
            if b.game_over:break
            # Allow earlier or later alternatives, but require the reference
            # attack volume as well as comparable APP and safe board health.
            if generated>=expected and generated/played+a.app_tolerance>=target and safe_now(health(b)):
                break
    end=health(b)
    safe=played>0 and safe_now(end)
    app=generated/max(1,played)
    success=bool(safe and generated>=expected and app+a.app_tolerance>=target)
    return rows if success else [],dict(eligible=True,success=success,safe=bool(safe),named=bool(named),
        generated_app=app,target_app=target,generated=generated,expected=expected,played=played,holes_delta=end['holes']-initial['holes'])

def family_refs(bank,split):
    meta={m['file']:m for m in bank.meta}
    groups=defaultdict(list)
    for ref in bank.refs[split]:
        m=meta[ref[0]]
        # Prefer broad certified categories, not thousands of unique puzzle IDs.
        groups[m.get('category') or m.get('external_source') or 'natural'].append(ref)
    return groups

def collect(a,model,bank,split,seed,n,*,search=True,weights=None):
    rng=random.Random(seed);groups=family_refs(bank,split)
    for refs in groups.values():rng.shuffle(refs)
    data=[];reports=[]
    for i in range(n):
        families=[k for k,v in sorted(groups.items()) if v]
        if not families:break
        family=rng.choices(families,weights=[(weights or {}).get(k,1.) for k in families])[0]
        ref=groups[family].pop();root=bank.get(ref)
        if root.get('augmentation',{}).get('category')=='opening':root=dict(root,public_phase=0)
        rows,report=rollout(a,model,root,seed+i,search=search)
        data.extend(rows);reports.append(report|{'ref':list(ref),'family':family})
    return data,reports

def tetris_root(model,seed,level):
    from tetris_ai.multiplayer import BattleMatch
    from curriculum.legacy.run_curriculum_v3 import prepared,demonstration
    rng=random.Random(seed)
    env=BattleMatch('balanced','balanced',seed,300,recovery_weight=model.recovery_weight,observation_version=4)
    if not prepared(env,rng,'tetris',level):return None
    b=copy.deepcopy(env.player);path=[]
    for remaining in range(level,0,-1):
        action=demonstration(b,'tetris',remaining)
        if action is None:return None
        options=b.get_next_states()
        if action not in options:return None
        b.play_moves(action,move_seq=options[action][1],mode='realistic')
        path.append(action)
    if b.game_over or b.last_lines!=4:return None
    return dict(env=env,paths=[path],depth=level,goal_lines=4,public_phase=0)

def collect_tetris(a,model,seed,n,*,search=True):
    data=[];reports=[]
    for i in range(n):
        level=1 if i%4==0 else 2
        root=tetris_root(model,seed+i,level)
        if root is None:
            reports.append(dict(eligible=False,reason='generation_failed',family=f'tetris_L{level}'))
            continue
        rows,report=rollout(a,model,root,seed+i,search=search)
        data.extend(rows);reports.append(report|{'family':f'tetris_L{level}'})
    return data,reports

def family_weights(reports):
    # Train-only discovery performance informs future sampling.
    groups=defaultdict(list)
    for r in reports:
        if r['eligible']:groups[r['family']].append(r['success'])
    return {k:.25+1.-sum(v)/len(v) for k,v in groups.items()}

def tactical_args(p):
    p.add_argument('--tactical-depth',type=int,default=7)
    p.add_argument('--tactical-slack',type=int,default=2)
    p.add_argument('--tactical-roots',type=int,default=64)
    p.add_argument('--tactical-validation-roots',type=int,default=32)
    p.add_argument('--tetris-roots',type=int,default=16)
    p.add_argument('--app-tolerance',type=float,default=.05)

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
    _,extra=collect_tetris(a,model,a.seed+500000,a.tetris_roots,search=not a.greedy)
    reports+=extra
    eligible=[r for r in reports if r['eligible']]
    atomic_json(a.output/'results.json',dict(bank=bank.signature(),model=digest(a.model),
        split=a.split,search=not a.greedy,attempted=len(reports),eligible=len(eligible),
        success=sum(r['success'] for r in eligible)/max(1,len(eligible)),reports=reports))

if __name__=='__main__':main()
