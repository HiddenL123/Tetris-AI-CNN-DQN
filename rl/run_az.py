"""V2 AlphaZero-style policy improvement: native stochastic PUCT -> real games -> training.

Opt-in, separate from DQN. A frozen policy generates complete games each
iteration. Visit targets and observed discounted base returns train the
dynamic policy/value model. No automatic archive promotion.
"""
import argparse
import json
import math
from pathlib import Path
import random
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

from curriculum.run_curriculum_v6 import atomic_json, atomic_torch
from curriculum.distillation.run_dynamic_policy import engine
from tetris_ai.az_search import Session, choose
from tetris_ai.bag_search import PublicBagTracker, blind_states
from tetris_ai.collection_io import writer_lock
from tetris_ai.dynamic_policy import (legal_moves, public_state, encode_position, pack_batch,
                                      load_model, save_model, last_class)
from tetris_ai.model import load_multiplayer_weights
from tetris_ai.multiplayer import BattleMatch
from tetris_ai.rating import digest
from tetris_ai.rules import PROFILES

SOURCE=Path('logs/v2-residual-scratch/model_update2000.pth')
PROFILES_LIST=list(PROFILES)


def stage_schedule(a):
    base=dict(iteration=1,recovery_fraction=a.recovery_fraction,
              heuristic_fraction=a.heuristic_fraction,profile='mixed')
    extra=[] if a.curriculum is None else json.loads(a.curriculum.read_text())
    if not isinstance(extra,list):raise ValueError('Curriculum must be a list of stage objects')
    stages=[base]
    for item in extra:
        if not isinstance(item,dict) or set(item)-set(base) or 'iteration' not in item:
            raise ValueError('Unknown curriculum fields')
        if type(item['iteration']) is not int or item['iteration']<1:
            raise ValueError('Invalid stage iteration')
        stage=stages[-1]|item
        if stage['iteration']<stages[-1]['iteration'] or (len(stages)>1 and stage['iteration']==stages[-1]['iteration']):
            raise ValueError('Stages must be sorted, without duplicate iterations')
        stages.append(stage)
    for s in stages:
        if s['profile'] not in ('mixed',*PROFILES_LIST) or not all(
            isinstance(s[k],(float,int)) and 0<=s[k]<=1 for k in ('recovery_fraction','heuristic_fraction')):
            raise ValueError('Invalid curriculum stage')
    return stages


def stage_at(stages,i):
    return [s for s in stages if s['iteration']<=i][-1]


def game(a,model,seed,profile,*,selfplay=False,recovery=0.,explore=False,search=True,
         opponent_model=None,opponent_style='balanced',record=None):
    """Two seats, with a separate public bag tracker and native session per seat.

    Equal-speed self-play uses BattleMatch's existing alternating scheduling.
    Record real base reward, not hypothetical search reward, for each lock.
    """
    if record is None:record=explore
    rr=random.Random(seed+481723)
    env=BattleMatch(profile,opponent_style,seed=seed,max_pieces=a.cap,player_pps=1.,
                    recovery_weight=model.recovery_weight,recovery_probability=recovery,
                    observation_version=4)
    if selfplay:
        env.enemy_pps=env.player_pps;env._context()
    elif opponent_model is not None:env.set_opponent_model(opponent_model)
    boards=(env.player,env.enemy)
    trackers=[PublicBagTracker(b.current_piece,b.queue) for b in boards]
    trajectories=[[],[]];turns=[0,0];reports=[];offense=[dict(tsd=0,tetris=0),dict(tsd=0,tetris=0)]
    def pick(seat,session):
        b=boards[seat];tracker=trackers[seat]
        moves=legal_moves(b)
        if not moves:raise RuntimeError('No legal placement in nonterminal state')
        if search:
            index,moves,visits,info=choose(b,tracker,model,session,moves=moves,seed=rr.getrandbits(64),
                depth=a.depth,simulations=a.simulations,batch=a.batch_leaves,cpuct=a.cpuct,
                widen_k=a.widen_k,widen_alpha=a.widen_alpha,
                noise=a.noise if explore else 0.,noise_alpha=a.noise_alpha,
                temperature=a.temperature if explore and turns[seat]<a.explore_pieces else 0.)
            reports.append(info)
        else:
            tick=time.perf_counter();p,v=model.evaluate(b,tracker,moves)
            index=int(p.argmax());visits=np.zeros(len(moves),np.int32);visits[index]=1
            reports.append(dict(elapsed_ms=1000*(time.perf_counter()-tick),expanded=1,
                                batches=1,legal=len(moves),visited_actions=1,baseline=index,selected=index))
        action,seq=moves[index]
        if record:
            trajectories[seat].append(dict(board=np.asarray(b.board,np.uint8).copy(),
                state=public_state(b,tracker),actions=[k for k,_ in moves],visits=visits.copy(),
                chosen=index,reward=0.))
        turns[seat]+=1
        return action,seq,1+int(action[2] and b.held_piece==-1)

    with Session() as player_session, Session() as enemy_session, torch.inference_mode():
        while not env.outcome:
            enemy_draws=[]
            def provider(_):
                action,seq,draws=pick(1,enemy_session)
                enemy_draws.append(draws);return action,seq
            action,seq,draws=pick(0,player_session)
            # Mask DQN opponent summaries for a matched blind comparison.
            provider_arg=provider if selfplay else None
            if opponent_model is not None:
                def dqn_choose(board,candidates):
                    entries=list(candidates.items())
                    q=opponent_model.batch_predict(blind_states([v[0] for _,v in entries]),
                                                   next(opponent_model.parameters()).device)
                    return entries[int(np.argmax(q))][0]
                env.step(action,seq,mode='realistic',opponent_chooser=dqn_choose)
            else:
                env.step(action,seq,mode='realistic',opponent_move_provider=provider_arg)
            if len(enemy_draws)>1:raise RuntimeError('Expected one enemy placement per equal-speed turn')
            for seat,played in enumerate((True,bool(enemy_draws))):
                if not played:continue
                b=boards[seat]
                offense[seat]['tsd']+=int(b.last_spin=='T Full' and b.last_lines==2)
                offense[seat]['tetris']+=int(b.last_lines==4)
                if record:trajectories[seat][-1]['reward']=min(1.,.05*b.last_sent+.025*b.last_cancelled)
            if not env.outcome:
                trackers[0].advance(env.player.queue,draws)
                if selfplay and enemy_draws:trackers[1].advance(env.enemy.queue,enemy_draws[0])
    if record:
        bonus={'win':10.,'loss':-10.}.get(env.outcome,0.)
        for seat,rows in enumerate(trajectories):
            if not rows:continue
            rows[-1]['reward']+=bonus if seat==0 else -bonus
            z=0.
            for row in reversed(rows):
                z=row['reward']+.99*z;row['return']=z;row['seat']=seat
    stats=dict(seed=seed,selfplay=selfplay,**env.metrics(),**offense[0])
    stats.update(enemy_tsd=offense[1]['tsd'],enemy_tetris=offense[1]['tetris'],
                 enemy_generated=int(env.enemy.generated),enemy_sent=int(env.enemy.sent),
                 decisions=len(reports))
    for k in ('elapsed_ms','inference_ms','expanded','batches','legal','visited_actions',
              'graph_hits','chance_samples','chance_outcomes','reroot_match','reused','retained'):
        stats['mean_'+k]=float(np.mean([r.get(k,0) for r in reports])) if reports else 0.
    stats['mean_root_value']=float(np.mean([r['root_value'] for r in reports if 'root_value' in r])) if search and reports else None
    stats['mean_chosen_prior']=float(np.mean([r['chosen_prior'] for r in reports if 'chosen_prior' in r])) if search and reports else None
    stats['search_changed_fraction']=float(np.mean([r['selected']!=r['baseline'] for r in reports])) if reports else 0.
    return trajectories[0]+trajectories[1],stats


def write_game(path,rows,meta):
    if path.exists():raise FileExistsError(path)
    if not rows:raise ValueError('Empty training game')
    offsets=[0];actions=[];visits=[];states=[]
    for r in rows:
        acts=r['actions'];v=r['visits']
        if len(acts)!=len(v) or v.sum()<=0:raise ValueError('Invalid visit targets')
        actions.extend((p[0],p[1],rot,int(h),last_class(last)) for p,rot,h,last in acts)
        visits.extend(v.tolist());offsets.append(len(actions))
        states.append({k:r[k] for k in ('state','chosen','reward','return','seat')})
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix='.tmp',delete=False) as f:
        tmp=Path(f.name)
        np.savez_compressed(f,board=np.stack([r['board'] for r in rows]),
            offsets=np.asarray(offsets,np.int64),actions=np.asarray(actions,np.int32),
            visits=np.asarray(visits,np.int32),states=np.asarray(json.dumps(states)),
            meta=np.asarray(json.dumps(meta)))
    tmp.replace(path)


def read_game(path,canonicalize,expected=None):
    with np.load(path,allow_pickle=False) as f:
        b=f['board'];offsets=f['offsets'];acts=f['actions'];visits=f['visits']
        states=json.loads(str(f['states']));meta=json.loads(str(f['meta']))
    if expected is not None and any(meta.get(k)!=v for k,v in expected.items()):
        raise ValueError('Game provenance mismatch: '+str(path))
    if (len(b)!=len(states) or len(offsets)!=len(b)+1 or offsets[0]!=0 or
            offsets[-1]!=len(acts) or len(acts)!=len(visits) or np.any(np.diff(offsets)<=0)):
        raise ValueError('Invalid replay shard '+str(path))
    result=[]
    for i,s in enumerate(states):
        lo,hi=offsets[i:i+2];v=visits[lo:hi].astype(np.float32)
        if np.any(v<0) or v.sum()<=0 or not math.isfinite(s['return']):
            raise ValueError('Invalid replay target')
        actions=[((int(x),int(y)),int(r),bool(h),('','other','rotate')[last])
                 for x,y,r,h,last in acts[lo:hi]]
        enc=encode_position(b[i],s['state'],actions,canonicalize)
        result.append((enc,v/v.sum(),float(s['return'])))
    return result,meta


def objective(model,rows,device,value_weight):
    inputs,lengths=pack_batch([r[0] for r in rows],device)
    logits,values=model(*inputs)
    targets=[torch.as_tensor(r[1],device=device) for r in rows]
    policy=torch.stack([-(p*F.log_softmax(l,0)).sum() for p,l in zip(targets,logits.split(lengths))]).mean()
    value=F.smooth_l1_loss(values,torch.tensor([r[2] for r in rows],dtype=torch.float32,device=device))
    return policy+value_weight*value,policy,value


def export(path,model,provenance):
    if path.exists():return
    tmp=path.with_suffix('.tmp')
    if tmp.exists():tmp.unlink()
    save_model(tmp,model,provenance);tmp.replace(path)


def summary(games):
    n=sum(g['pieces'] for g in games)
    return dict(games=len(games),wins=sum(g['outcome']=='win' for g in games),
        losses=sum(g['outcome']=='loss' for g in games),caps=sum(g['outcome']=='capped' for g in games),
        draws=sum(g['outcome']=='draw' for g in games),generated_app=sum(g['generated'] for g in games)/max(1,n),
        sent_app=sum(g['sent'] for g in games)/max(1,n),
        tetris_per100=100*sum(g['tetris'] for g in games)/max(1,n),
        tsd_per100=100*sum(g['tsd'] for g in games)/max(1,n),
        mean_peak_holes=float(np.mean([g['peak_holes'] for g in games])),
        mean_decision_ms=sum(g['mean_elapsed_ms']*g['decisions'] for g in games)/max(1,sum(g['decisions'] for g in games)))


def train(a):
    engine();stages=stage_schedule(a)
    source_hash=digest(a.source);model=load_model(a.source,a.device)
    if getattr(model,'value_target_mode','base')!='base':raise ValueError('Use V2.1 PBT to train a DQN-shaped value checkpoint')
    ident={k:getattr(a,k) for k in ('seed','device','threads','games','cap','depth','simulations','batch_leaves',
        'cpuct','widen_k','widen_alpha','noise','noise_alpha','temperature','explore_pieces',
        'updates','train_batch','lr','value_weight','replay_iterations','eval_games')}
    ident.update(source_sha256=source_hash,architecture=model.architecture,canonicalize=model.canonicalize,
                 stages=stages,engine=native_config(),reward='discounted actual base return, gamma .99',
                 gate_games=a.gate_games,gate_tolerance=a.gate_tolerance,anchor_fraction=a.anchor_fraction)
    if a.anchor_fraction:ident['anchor_manifest_sha256']=digest(a.anchor_bank/'manifest.json')
    optimizer=torch.optim.Adam(model.parameters(),lr=a.lr)
    champion=0
    rng=random.Random(a.seed+345);history=[];completed=0
    if not a.resume:a.output.mkdir(parents=True,exist_ok=False)
    with writer_lock(a.output/'writer.lock'):
        path=a.output/'protocol.json';state=a.output/'training_state.pt'
        if a.resume:
            if json.loads(path.read_text())!=ident:raise ValueError('Resume protocol changed')
            ck=torch.load(state,map_location='cpu',weights_only=True)
            if ck['identity']!=ident:raise ValueError('Checkpoint identity mismatch')
            completed=ck['iteration'];history=ck['history'];champion=ck['champion']
            model.load_state_dict(ck['model']);optimizer.load_state_dict(ck['optimizer'])
            rng.setstate(ck['rng']);torch.set_rng_state(ck['torch_rng'])
            if a.device=='cuda':torch.cuda.set_rng_state_all(ck['cuda_rng'])
        else:
            atomic_json(path,ident)
        def checkpoint(i):
            atomic_torch(state,dict(identity=ident,iteration=i,champion=champion,history=history,model=model.state_dict(),
                optimizer=optimizer.state_dict(),rng=rng.getstate(),torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if a.device=='cuda' else None))
            atomic_json(a.output/'history.json',history)
            export(a.output/f'model_iter{i:04d}.pth',model,ident|{'iteration':i})
        if not a.resume:checkpoint(0)
        else:
            export(a.output/f'model_iter{completed:04d}.pth',model,ident|{'iteration':completed})
        if completed>a.iterations:raise ValueError('Requested total iterations below saved iteration')
        baseline_path=a.output/'baseline_validation.json'
        if completed==0 and a.eval_games and not baseline_path.exists():
            model.eval();baseline=[]
            for j in range(a.eval_games):
                _,g=game(a,model,a.seed+10000000+j,PROFILES_LIST[j%3],search=False)
                baseline.append(g)
            atomic_json(baseline_path,dict(games=baseline,summary=summary(baseline)))
        for i in range(completed+1,a.iterations+1):
            model.eval()
            stage=stage_at(stages,i);folder=a.output/f'iteration_{i:04d}';folder.mkdir(exist_ok=True)
            policy_hash=digest(a.output/f'model_iter{champion:04d}.pth')
            round_id=dict(iteration=i,teacher_sha256=policy_hash,stage=stage)
            protocol=folder/'protocol.json'
            if protocol.exists():
                if json.loads(protocol.read_text())!=round_id:raise ValueError('Iteration protocol changed')
            else:atomic_json(protocol,round_id)
            manifest=[];collected=[]
            manifest_path=folder/'manifest.json'
            previous_manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else None
            previous_hashes={x['file']:x['sha256'] for x in previous_manifest} if previous_manifest is not None else {}
            for episode in range(a.games):
                seed=a.seed+i*10000+episode;rr=random.Random(seed)
                selfplay=rr.random()>=stage['heuristic_fraction']
                profile=PROFILES_LIST[episode%3] if stage['profile']=='mixed' else stage['profile']
                style='balanced' if selfplay else ('balanced','aggressive','defensive')[episode%3]
                expected=dict(iteration=i,episode=episode,seed=seed,teacher_sha256=policy_hash,
                              selfplay=selfplay,profile=profile)
                shard=folder/f'game_{episode:05d}.npz'
                if previous_manifest is not None and (not shard.exists() or previous_hashes.get(shard.name)!=digest(shard)):
                    raise ValueError('Completed collection shard changed')
                if not shard.exists():
                    rows,g=game(a,model,seed,profile,selfplay=selfplay,recovery=stage['recovery_fraction'],
                                explore=bool(a.noise or a.temperature),record=True,search=True,opponent_style=style)
                    write_game(shard,rows,expected|g);del rows
                examples,g=read_game(shard,model.canonicalize,expected)
                collected.append(g);manifest.append(dict(file=shard.name,sha256=digest(shard),positions=len(examples)))
                del examples
                print('COLLECT',i,episode+1,'/',a.games,json.dumps(g),flush=True)
            if previous_manifest is not None and previous_manifest!=manifest:raise ValueError('Completed collection manifest changed')
            atomic_json(manifest_path,manifest)
            replay=[]
            for old in range(max(1,i-a.replay_iterations+1),i+1):
                other=a.output/f'iteration_{old:04d}'
                for item in json.loads((other/'manifest.json').read_text()):
                    shard=other/item['file']
                    if digest(shard)!=item['sha256']:raise ValueError('Replay shard changed')
                    rows,_=read_game(shard,model.canonicalize,{'iteration':old})
                    if len(rows)!=item['positions']:raise ValueError('Replay count changed')
                    replay.extend(rows)
            if not replay:raise ValueError('Empty replay')
            anchors=[]
            if a.anchor_fraction:
                from curriculum.distillation.run_mcts_distill import load_bank
                from curriculum.distillation.run_dynamic_policy import prepare
                _,bank=load_bank(a.anchor_bank)
                cfg=argparse.Namespace(q_temperature=.15,search_temperature=.15,search_weight=.75)
                anchors=[(e[0],e[1]) for e in prepare(bank['train'],model,cfg)]
                del bank
                if not anchors:raise ValueError('Empty anchor bank')
            import copy
            old_model=copy.deepcopy(model.state_dict())
            old_optimizer=copy.deepcopy(optimizer.state_dict())
            model.train();losses=np.zeros(3)
            for update in range(1,a.updates+1):
                optimizer.zero_grad(set_to_none=True)
                n_anchor=min(a.train_batch-1,round(a.train_batch*a.anchor_fraction))
                loss,pol,val=objective(model,rng.choices(replay,k=a.train_batch-n_anchor),a.device,a.value_weight)
                if n_anchor:
                    batch=rng.choices(anchors,k=n_anchor)
                    inputs,lengths=pack_batch([r[0] for r in batch],a.device)
                    logits,_=model(*inputs)
                    anchor=torch.stack([-(torch.as_tensor(r[1],device=a.device)*F.log_softmax(l,0)).sum()
                        for r,l in zip(batch,logits.split(lengths))]).mean()
                    w=n_anchor/a.train_batch
                    pol=(1-w)*pol+w*anchor
                    loss=pol+(1-w)*a.value_weight*val
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite V2 loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step();losses+=np.asarray([float(x.detach()) for x in (loss,pol,val)])
                if update%50==0 or update==a.updates:
                    print('TRAIN',i,update,'/',a.updates,'mean losses', (losses/update).tolist(),flush=True)
            del replay
            model.eval();evaluation=[]
            # Development greedy panel, separate seed stream and no root noise.
            for j in range(a.eval_games):
                _,g=game(a,model,a.seed+10000000+j,PROFILES_LIST[j%3],search=False)
                evaluation.append(g)
            rec=dict(iteration=i,stage=stage,collection=summary(collected),
                losses=dict(zip(('total','policy','value'),(losses/a.updates).tolist())),
                greedy_validation=summary(evaluation) if evaluation else None)
            atomic_json(folder/'collection.json',collected);atomic_json(folder/'validation.json',evaluation)
            if a.gate_games:
                candidate=[];reference=[]
                baseline=load_model(a.output/f'model_iter{champion:04d}.pth',a.device)
                for j in range(a.gate_games):
                    seed=a.seed+20000000+j
                    profile=PROFILES_LIST[j%3]
                    style=('balanced','aggressive','defensive')[(j//3)%3]
                    _,g=game(a,baseline,seed,profile,search=False,opponent_style=style)
                    reference.append(g)
                    _,g=game(a,model,seed,profile,search=False,opponent_style=style)
                    candidate.append(g)
                ref,cand=summary(reference),summary(candidate)
                score=lambda x:(x['wins']-x['losses'])/x['games']
                passed=(score(cand)>=score(ref) and
                    cand['generated_app']>=ref['generated_app']*(1-a.gate_tolerance) and
                    cand['mean_peak_holes']<=ref['mean_peak_holes']*(1+a.gate_tolerance)+1 and
                    (score(cand)>score(ref) or cand['generated_app']>ref['generated_app']))
                candidate_path=folder/'candidate.pth'
                if candidate_path.exists():candidate_path.unlink()
                export(candidate_path,model,ident|{'iteration':i,'gate_passed':passed})
                atomic_json(folder/'gate.json',dict(passed=passed,reference=reference,candidate=candidate))
                rec['gate']=dict(passed=passed,reference=ref,candidate=cand)
                del baseline
                if passed:champion=i
                else:
                    model.load_state_dict(old_model);optimizer.load_state_dict(old_optimizer)
            else:champion=i
            rec['champion_iteration']=champion
            history.append(rec);checkpoint(i)
            print('ITERATION',json.dumps(rec),flush=True)


def native_config():
    from tetris_ai import native_search
    return native_search.engine_config()


def evaluate(a):
    engine();model=load_model(a.model,a.device)
    other=None if a.opponent_model is None else load_multiplayer_weights(a.opponent_model,a.device).eval()
    a.output.mkdir(parents=True,exist_ok=False)
    games=[]
    for j in range(a.games):
        profile=PROFILES_LIST[j%3] if a.profile=='mixed' else a.profile
        _,g=game(a,model,a.seed+j,profile,search=a.mode!='greedy',explore=a.mode=='explore',record=False,opponent_model=other,
                 opponent_style=a.opponent)
        games.append(g);atomic_json(a.output/'games.json',games)
        print('EVAL',json.dumps(g),flush=True)
    result=summary(games)
    atomic_json(a.output/'summary.json',result)
    atomic_json(a.output/'protocol.json',dict(model_sha256=digest(a.model),mode=a.mode,seed=a.seed,
        games=a.games,cap=a.cap,profile=a.profile,opponent=a.opponent,
        opponent_sha256=None if a.opponent_model is None else digest(a.opponent_model),
        depth=a.depth,simulations=a.simulations,batch_leaves=a.batch_leaves,cpuct=a.cpuct,
        widen_k=a.widen_k,widen_alpha=a.widen_alpha,noise=a.noise if a.mode=='explore' else 0.,
        noise_alpha=a.noise_alpha,temperature=a.temperature if a.mode=='explore' else 0.,
        explore_pieces=a.explore_pieces if a.mode=='explore' else 0,engine=native_config()))
    print('SUMMARY',json.dumps(result),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    t=sub.add_parser('train');t.add_argument('--source',type=Path,default=SOURCE)
    t.add_argument('--iterations',type=int,default=3);t.add_argument('--updates',type=int,default=50)
    t.add_argument('--train-batch',type=int,default=32);t.add_argument('--lr',type=float,default=1e-6)
    t.add_argument('--value-weight',type=float,default=.5);t.add_argument('--replay-iterations',type=int,default=3)
    t.add_argument('--eval-games',type=int,default=3);t.add_argument('--noise',type=float,default=.25)
    t.add_argument('--noise-alpha',type=float,default=.15);t.add_argument('--temperature',type=float,default=1.)
    t.add_argument('--explore-pieces',type=int,default=25);t.add_argument('--recovery-fraction',type=float,default=0.)
    t.add_argument('--heuristic-fraction',type=float,default=0.);t.add_argument('--curriculum',type=Path)
    t.add_argument('--resume',action='store_true')
    t.add_argument('--gate-games',type=int,default=12)
    t.add_argument('--gate-tolerance',type=float,default=.1)
    t.add_argument('--anchor-fraction',type=float,default=0.)
    t.add_argument('--anchor-bank',type=Path,default=Path('logs/mcts-distill-v14-bank'))
    e=sub.add_parser('evaluate');e.add_argument('--model',type=Path,required=True)
    e.add_argument('--mode',choices=('greedy','search','explore'),default='search')
    e.add_argument('--opponent-model',type=Path);e.add_argument('--opponent',choices=('balanced','aggressive','defensive'),default='balanced')
    e.add_argument('--profile',choices=('mixed',*PROFILES_LIST),default='mixed')
    e.add_argument('--noise',type=float,default=.25);e.add_argument('--noise-alpha',type=float,default=.15)
    e.add_argument('--temperature',type=float,default=1.);e.add_argument('--explore-pieces',type=int,default=25)
    for q in (t,e):
        q.add_argument('--output',type=Path,required=True);q.add_argument('--device',choices=('cpu','cuda'),default='cuda')
        q.add_argument('--threads',type=int,default=1);q.add_argument('--seed',type=int,default=9862200 if q is t else 9962200)
        q.add_argument('--games',type=int,default=6);q.add_argument('--cap',type=int,default=200)
        q.add_argument('--depth',type=int,default=7);q.add_argument('--simulations',type=int,default=64)
        q.add_argument('--batch-leaves',type=int,default=8);q.add_argument('--cpuct',type=float,default=4.)
        q.add_argument('--widen-k',type=float,default=6.);q.add_argument('--widen-alpha',type=float,default=.5)
    a=p.parse_args()
    if (min(a.threads,a.games,a.cap,a.depth,a.simulations,a.batch_leaves)<1 or a.games>=10000 or a.depth>14
        or a.simulations>2048 or a.batch_leaves>128 or not math.isfinite(a.cpuct) or a.cpuct<0
        or not math.isfinite(a.widen_k) or a.widen_k<1 or not 0<=a.widen_alpha<=1):
        p.error('Invalid search budget')
    if not 0<=a.noise<=1 or not math.isfinite(a.noise_alpha) or a.noise_alpha<=0 or not math.isfinite(a.temperature) or a.temperature<0 or a.explore_pieces<0:p.error('Invalid exploration configuration')
    if a.command=='train' and (min(a.iterations,a.updates,a.train_batch,a.replay_iterations)<1
            or a.eval_games<0 or a.gate_games<0 or not 0<=a.gate_tolerance<1 or not 0<=a.anchor_fraction<1 or not 0<a.lr<=1e-3 or not math.isfinite(a.value_weight) or a.value_weight<=0
            or not 0<=a.noise<=1 or not math.isfinite(a.noise_alpha) or a.noise_alpha<=0
            or not math.isfinite(a.temperature) or a.temperature<0 or a.explore_pieces<0):
        p.error('Invalid training configuration')
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed);random.seed(a.seed);np.random.seed(a.seed%2**32)
    {'train':train,'evaluate':evaluate}[a.command](a)


if __name__=='__main__':main()
