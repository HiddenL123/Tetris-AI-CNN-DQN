"""V2.1 mixed-policy simulator adapter; no changes to DQN or V2 trainer."""
import random
import time
import numpy as np
import torch
from .az_search import Session, choose
from .bag_search import PublicBagTracker, blind_states
from .dynamic_policy import legal_moves, public_state
from .learning import board_health
from .multiplayer import BattleMatch, heuristic_choice
from .model import load_multiplayer_weights
from .dynamic_policy import load_model
from .rating import digest
from .pbt import score

RATES=(3e-7,1e-6,3e-6)

def load_entry(entry,device):
    if entry['kind']=='heuristic':return entry['name']
    if digest(entry['path'])!=entry['sha256']:raise ValueError('Opponent hash mismatch')
    if entry['kind']=='az':return load_model(entry['path'],device)
    if entry['kind']=='cnn':return load_multiplayer_weights(entry['path'],device).eval()
    raise ValueError('Unknown opponent type')

def is_az(model):
    return not isinstance(model,str) and hasattr(model,'canonicalize')

def match(a,first,second,seed,profile,*,search_seats=(),record_seats=(),explore=False,recovery=0.):
    """True seat swaps, equal speed, independent public trackers and search sessions.
    Only V2 seats can produce visit labels. Rewards retain the V2 base-return convention.
    """
    policies=(first,second)
    if not any(is_az(x) for x in policies):raise ValueError('At least one V2 seat required')
    if not set(record_seats)<=set(search_seats):raise ValueError('Record only searched seats')
    az=next(x for x in policies if is_az(x))
    env=BattleMatch(profile,'balanced',seed,a.cap,player_pps=1.,
        recovery_weight=az.recovery_weight,observation_version=4,recovery_probability=recovery)
    env.enemy_pps=env.player_pps
    boards=(env.player,env.enemy)
    for b,m in zip(boards,policies):
        if not isinstance(m,str):
            b.observation_version=m.observation_version;b.recovery_weight=m.recovery_weight
            m.eval()
    env._context()
    trackers=[PublicBagTracker(b.current_piece,b.queue) if is_az(m) else None for b,m in zip(boards,policies)]
    rng=random.Random(seed+481723)
    rows=[[],[]]; turns=[0,0]; peaks=[0,0]; tsd=[0,0]; tetris=[0,0]; times=[[],[]]; reports=[[],[]]
    with Session() as s0,Session() as s1,torch.inference_mode():
        sessions=(s0,s1)
        def pick(i):
            b,m=boards[i],policies[i]
            tick=time.perf_counter()
            if is_az(m):
                moves=legal_moves(b)
                if not moves:return None
                if i in search_seats:
                    k,moves,v,info=choose(b,trackers[i],m,sessions[i],moves=moves,seed=rng.getrandbits(64),
                        depth=a.depth,simulations=a.simulations,batch=a.batch_leaves,cpuct=a.cpuct,
                        widen_k=a.widen_k,widen_alpha=a.widen_alpha,
                        noise=a.noise if explore else 0.,noise_alpha=a.noise_alpha,
                        temperature=a.temperature if explore and turns[i]<a.explore_pieces else 0.,
                        value_mode=a.value_mode,value_scale=a.value_scale,value_bias=a.value_bias,
                        guide=getattr(a,'guide',None),guide_weight=getattr(a,'guide_weight',0.),
                        fresh_root=getattr(a,'fresh_root',False))
                    reports[i].append(info)
                else:
                    p,_=m.evaluate(b,trackers[i],moves);k=int(p.argmax())
                action,seq=moves[k]
                if i in record_seats:
                    rows[i].append(dict(board=np.asarray(b.board,np.uint8).copy(),state=public_state(b,trackers[i]),
                        actions=[x for x,_ in moves],visits=v.copy(),chosen=k,reward=0.))
            else:
                candidates=b.get_next_states()
                if not candidates:return None
                if isinstance(m,str):action,(_,seq)=heuristic_choice(candidates,m)
                else:
                    entries=list(candidates.items())
                    states=[v[0] for _,v in entries]
                    if getattr(a,'blind_cnn',False):states=blind_states(states)
                    q=m.batch_predict(states,next(m.parameters()).device)
                    action,(_,seq)=entries[int(np.argmax(q))]
            times[i].append(1000*(time.perf_counter()-tick))
            return action,seq,1+int(action[2] and b.held_piece==-1)
        while not env.outcome:
            picked=[pick(0),None]
            if picked[0] is None:
                env.player.game_over=True;env.outcome='loss';break
            def provider(_):
                picked[1]=pick(1)
                return None if picked[1] is None else picked[1][:2]
            env.step(*picked[0][:2],mode='realistic',opponent_move_provider=provider)
            for i,b in enumerate(boards):
                if picked[i] is None:continue
                turns[i]+=1
                tsd[i]+=int(b.last_spin=='T Full' and b.last_lines==2)
                tetris[i]+=int(b.last_lines==4)
                peaks[i]=max(peaks[i],board_health(b.board[b.hidden_rows:])['holes'])
                if i in record_seats:
                    rows[i][-1].update(reward=min(1.,.05*b.last_sent+.025*b.last_cancelled),
                        attack_event=bool(b.last_lines==4 or (b.last_spin=='T Full' and b.last_lines>=2)),
                        generated=int(b.last_attack))
                if not env.outcome and trackers[i] is not None:trackers[i].advance(b.queue,picked[i][2])
    bonus={'win':10.,'loss':-10.}.get(env.outcome,0.)
    details=[]
    for i,b in enumerate(boards):
        outcome=env.outcome if i==0 else {'win':'loss','loss':'win'}.get(env.outcome,env.outcome)
        if rows[i]:
            rows[i][-1]['reward']+=bonus if i==0 else -bonus
            z=0.
            for r in reversed(rows[i]):
                z=r['reward']+.99*z;r['return']=z;r['seat']=i
        r=reports[i]
        details.append(dict(seed=seed,profile=profile,seat='first' if i==0 else 'second',outcome=outcome,
            pieces=turns[i],generated=int(b.generated),sent=int(b.sent),cancelled=int(b.cancelled),
            peak_holes=peaks[i],tsd=tsd[i],tetris=tetris[i],decisions=turns[i],
            mean_elapsed_ms=float(np.mean(times[i])) if times[i] else 0.,
            mean_root_value=float(np.mean([x['root_value'] for x in r])) if r else None,
            search_changed_fraction=float(np.mean([x['selected']!=x['baseline'] for x in r])) if r else None,
            mean_visited_actions=float(np.mean([x['visited_actions'] for x in r])) if r else None,
            guide_disagreement=float(np.mean([x['az_prior_best']!=x['expert_prior_best'] for x in r if x.get('az_prior_best') is not None])) if any(x.get('az_prior_best') is not None for x in r) else None,
            guide_overrides_both=float(np.mean([x['overrides_both'] for x in r if x.get('overrides_both') is not None])) if any(x.get('overrides_both') is not None for x in r) else None))
    return rows[0]+rows[1],details

def offense_groups(rows,recovery=False,threshold=.25,window=7):
    # Preserve true returns of the full episode; only the sampling stratum changes.
    if recovery:return {'recovery':rows}
    offensive=set()
    if rows and sum(r.get('generated',0) for r in rows)/len(rows)>=threshold:
        for i,r in enumerate(rows):
            if r.get('attack_event'):
                offensive.update(range(max(0,i-window+1),i+1))
    return {k:v for k,v in (
        ('normal',[r for i,r in enumerate(rows) if i not in offensive]),
        ('offense',[r for i,r in enumerate(rows) if i in offensive])) if v}

def rank_key(games):
    return score(games)

def choose_donors(ranked):
    """Top two continue; middle two continue; bottom two inherit top two."""
    if len(ranked)!=6 or len(set(ranked))!=6:raise ValueError('Six distinct slots required')
    return {ranked[-1]:ranked[0],ranked[-2]:ranked[1]}

def replay_mix(batch,anchor,tactical):
    if batch<1 or min(anchor,tactical)<0 or anchor+tactical>=1:raise ValueError('Invalid replay mix')
    na=min(batch-1,round(batch*anchor))
    nt=min(batch-1-na,round(batch*tactical))
    return batch-na-nt,na,nt
