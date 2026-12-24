"""Ranked V2.1 population learning. Sequential GPU slots, protected teacher archive.

Run from repository root. Resume at an atomic completed round; interrupted
attempts are retained and a new attempt directory is used. No archive writes
outside the new output directory. Local execution only.
"""
import argparse
import copy
import json
import random
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from curriculum.run_curriculum_v6 import atomic_json,atomic_torch,Bank
from curriculum.distillation.run_dynamic_policy import engine,prepare
from curriculum.distillation.run_mcts_distill import load_bank
from curriculum.acquisition.run_az_curriculum import collect,collect_tetris,family_weights,tactical_args
from evaluation.evaluate_az_panel import panel,roster,search_args
from rl.run_az import write_game,read_game,summary,objective
from tetris_ai.az_population import RATES,load_entry,match,rank_key,choose_donors,replay_mix,offense_groups
from tetris_ai.az_replay import write_policy,load_policy_replay
from tetris_ai.az_value import MODES,shaped_target
from tetris_ai.az_guidance import ChampionGuide
from tetris_ai.collection_io import writer_lock
from tetris_ai.dynamic_policy import save_model,pack_batch
from tetris_ai.rating import digest
from tetris_ai.rules import PROFILES
from tetris_ai.portable_paths import normalize_paths
from tetris_ai.replay_cache import ReplayCache

HEURISTICS=[dict(name=n,kind='heuristic') for n in ('balanced','aggressive','defensive')]

def entry(path,name):
    return dict(name=name,kind='az',path=str(path),sha256=digest(path))

def policy_loss(model,rows,device):
    x,lengths=pack_batch([e[0] for e in rows],device)
    logits,_=model(*x)
    return torch.stack([-(torch.as_tensor(e[1],device=device)*F.log_softmax(l,0)).sum()
                        for e,l in zip(rows,logits.split(lengths))]).mean()

def sample_battle(rng,pools,n,offense,recovery):
    no, nr=round(n*offense),round(n*recovery)
    no=min(n,no);nr=min(n-no,nr)
    plan={'normal':n-no-nr,'offense':no,'recovery':nr}
    if not any(pools.values()):raise ValueError('No battle replay')
    all_rows=None
    result=[];fallback=0
    for category,count in plan.items():
        pool=pools[category]
        if not count:continue
        if not pool:
            fallback+=count
            if all_rows is None:all_rows=[r for v in pools.values() for r in v]
            pool=all_rows
        result.extend(rng.choices(pool,k=count))
    return result,fallback

def read_replay(records,canonicalize,recovery_weight=0.,value_target_mode='base',cache=None):
    pools={k:[] for k in ('normal','offense','recovery')}
    for item in records:
        path=Path(item['path'])
        if digest(path)!=item['sha256']:raise ValueError('Changed replay shard '+str(path))
        key=(item['sha256'],canonicalize,recovery_weight,value_target_mode)
        decoded=(cache.get(key,lambda:read_game(path,canonicalize)) if cache is not None else read_game(path,canonicalize))
        rows,_=decoded
        if len(rows)!=item['positions']:raise ValueError('Replay length mismatch')
        if value_target_mode!='base':rows=[(enc,p,shaped_target(z,enc[0],recovery_weight,value_target_mode)) for enc,p,z in rows]
        pools[item['category']].extend(rows)
    return pools

def training_opponent(rng,cnn,population,history,teacher):
    pools=(cnn,population,history,HEURISTICS,[teacher])
    category=rng.choices(range(5),weights=(30,25,20,15,10))[0]
    pool=pools[category]
    if not pool:return rng.choice(HEURISTICS),'fallback_heuristic'
    return rng.choice(pool),('cnn','population','historical_az','heuristic','selfplay')[category]

def attempt_directory(root,round_no):
    n=1
    while True:
        p=root/f'round_{round_no:03d}_attempt{n:02d}'
        if not p.exists():p.mkdir();return p
        n+=1

def train_slot(a,slot,old,teacher_entry,tactical_teacher_entry,population,history,cnn,anchors,tactical,folder,round_no,phase):
    folder.mkdir()
    model=load_entry(old['entry'],a.device)
    opt=torch.optim.Adam(model.parameters(),lr=old['rate'])
    if old['state']:
        if digest(old['state'])!=old['state_sha256']:raise ValueError('Changed optimizer checkpoint')
        ck=torch.load(old['state'],map_location='cpu',weights_only=True)
        if ck['weight_sha256']!=old['entry']['sha256']:raise ValueError('Optimizer/weight mismatch')
        opt.load_state_dict(ck['optimizer'])
        for g in opt.param_groups:g['lr']=old['rate']
        del ck
    teacher=load_entry(teacher_entry,a.device)
    rng=random.Random(a.seed+round_no*1000000+slot*10000)
    torch.manual_seed(a.seed+round_no*1000000+slot*10000)
    replay=list(old['replay'])
    logs=[];updates=0;fallback=0
    tactical_records=list(old.get('tactical_replay',[]))
    weights=old.get('family_weights',{})
    tactical_reports=[]
    fraction=(a.recovery_tactical_fraction if phase=='recovery' else a.tactical_fraction)
    if tactical is not None and fraction and (phase!='recovery' or a.recovery_refresh):
        tm=teacher if tactical_teacher_entry['sha256']==teacher_entry['sha256'] else load_entry(tactical_teacher_entry,a.device)
        root_seed=a.seed+100000000+round_no*1000000+slot*10000
        new,tactical_reports=collect(a,tm,tactical,'train',root_seed,a.tactical_roots,weights=weights)
        extra,reports=collect_tetris(a,tm,root_seed+5000,a.tetris_roots)
        new.extend(extra);tactical_reports.extend(reports)
        weights=weights|family_weights(tactical_reports)
        if new:tactical_records.append(write_policy(folder/'tactical_replay.pt',new))
        del new,extra,tm
        atomic_json(folder/'tactical_collection.json',tactical_reports)
    tactical_records=tactical_records[-a.tactical_replay_rounds:]
    tactical_rows=load_policy_replay(tactical_records) if fraction else []
    if fraction and not tactical_rows:
        print('TACTICAL_EMPTY',slot,round_no,'falling back to battle replay',flush=True)
    replay_reports=[];optimizer_metrics=[]
    cache=ReplayCache(int(os.environ.get('TETRIS_REPLAY_CACHE_MB','0')))
    for iteration in range(a.collections):
        collection_started=time.perf_counter()
        batch_records=[]
        for episode in range(a.games):
            seed=a.seed+round_no*1000000+slot*10000+iteration*100+episode
            opponent,category=training_opponent(rng,cnn,population,history,teacher_entry)
            selfplay=category=='selfplay'
            other=teacher if selfplay else load_entry(opponent,a.device)
            seat=episode%2
            policies=(teacher,other) if seat==0 else (other,teacher)
            active=(0,1) if selfplay else (seat,)
            recovery=float(rng.random()<a.recovery_probability)
            rows,details=match(a,*policies,seed,list(PROFILES)[episode%3],
                search_seats=active,record_seats=active,explore=True,recovery=recovery)
            for s in active:
                subset=[r for r in rows if r['seat']==s]
                if not subset:continue
                g=details[s]
                meta=dict(seed=seed,slot=slot,round=round_no,iteration=iteration,teacher_sha256=teacher_entry['sha256'],
                    opponent=opponent['name'],opponent_category=category,
                    guide_sha256=a.guide_sha256,guide_weight=a.guide_weight,guide_temperature=a.guide_temperature,
                    **{k:v for k,v in g.items() if k!='seed'})
                for kind,group in offense_groups(subset,bool(recovery),a.offense_threshold,a.offense_window).items():
                    path=folder/f'game_{iteration:03d}_{episode:03d}_{s}_{kind}.npz'
                    write_game(path,group,meta|{'replay_category':kind})
                    batch_records.append(dict(path=str(path),sha256=digest(path),positions=len(group),category=kind))
                logs.append(meta)
            g=details[seat]
            print('COLLECT',round_no,slot,iteration+1,episode+1,'/',a.games,
                  category,g['outcome'],'pieces',g['pieces'],
                  'generated_app',round(g['generated']/max(1,g['pieces']),4),flush=True)
            del rows
            if not selfplay:del other
        replay.append(batch_records)
        replay=replay[-a.replay_iterations:]
        collection_seconds=time.perf_counter()-collection_started
        replay_started=time.perf_counter()
        pools=read_replay([r for chunk in replay for r in chunk],model.canonicalize,model.recovery_weight,a.value_target_mode,cache=cache)
        replay_seconds=time.perf_counter()-replay_started
        nb,na,nt=replay_mix(a.train_batch,a.anchor_fraction,fraction if tactical_rows else 0.)
        returns=np.asarray([r[2] for v in pools.values() for r in v],dtype=np.float64)
        if not len(returns):raise RuntimeError('No positions in battle replay')
        replay_reports.append(dict(iteration=iteration,positions={k:len(v) for k,v in pools.items()},
            batch_mix=dict(battle=nb,anchor=na,tactical=nt),value_mean=float(returns.mean()),
            value_std=float(returns.std()),value_p05=float(np.quantile(returns,.05)),value_p95=float(np.quantile(returns,.95))))
        model.train()
        totals=np.zeros(3)
        update_started=time.perf_counter()
        for _ in range(a.updates):
            rows,missing=sample_battle(rng,pools,nb,a.offense_fraction,a.recovery_fraction)
            fallback+=missing
            opt.zero_grad(set_to_none=True)
            loss,pol,val=objective(model,rows,a.device,a.value_weight)
            loss=loss*nb/a.train_batch
            if na:loss=loss+na/a.train_batch*policy_loss(model,rng.choices(anchors,k=na),a.device)
            if nt:loss=loss+nt/a.train_batch*policy_loss(model,rng.choices(tactical_rows,k=nt),a.device)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite V2.1 objective')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step();updates+=1;totals+=np.asarray([float(x.detach()) for x in (loss,pol,val)])
        optimizer_metrics.append(dict(iteration=iteration,loss=float(totals[0]/a.updates),
            policy_loss=float(totals[1]/a.updates),value_loss=float(totals[2]/a.updates),
            collection_seconds=collection_seconds,replay_seconds=replay_seconds,
            update_seconds=time.perf_counter()-update_started,actual_updates=a.updates))
        atomic_json(folder/'progress.json',dict(iteration=iteration,updates=updates,
            teacher_summary=summary(logs),optimizer_metrics=[optimizer_metrics[-1]]))
        print('TRAIN',round_no,slot,iteration+1,'/',a.collections,'loss', (totals/a.updates).tolist(),flush=True)
        del pools
    model.eval()
    path=folder/'model.pth'
    model.value_target_mode=a.value_target_mode
    save_model(path,model,dict(round=round_no,slot=slot,rate=old['rate'],parent=old['entry']['sha256'],value_target_mode=a.value_target_mode,
        teacher=teacher_entry['sha256'],lineage_updates=old['lineage_updates']+updates,
        guide_sha256=a.guide_sha256,guide_weight=a.guide_weight,guide_temperature=a.guide_temperature))
    e=entry(path,f'round{round_no:03d}_slot{slot}')
    state=folder/'optimizer.pt'
    atomic_torch(state,dict(optimizer=opt.state_dict(),weight_sha256=e['sha256']))
    result=dict(entry=e,state=str(state),state_sha256=digest(state),rate=old['rate'],
        lineage_updates=old['lineage_updates']+updates,replay=replay,tactical_replay=tactical_records,family_weights=weights)
    atomic_json(folder/'training.json',dict(games=logs,updates=updates,fallback_draws=fallback,
        tactical_positions=len(tactical_rows),tactical_attempts=len(tactical_reports),replay=result['replay'],
        phase=phase,tactical_fraction=fraction,tactical_replay=tactical_records,family_weights=weights,replay_reports=replay_reports,
        guide_sha256=a.guide_sha256,guide_weight=a.guide_weight,guide_temperature=a.guide_temperature,
        teacher_summary=summary(logs),optimizer_metrics=optimizer_metrics))
    del teacher,opt
    return model,result

def evaluate_member(a,model,item,entries,folder,*,confirmation=False):
    args=copy.copy(a)
    args.cap=a.confirm_cap if confirmation else a.eval_cap
    games=panel(args,model,entries,a.confirm_seed if confirmation else a.eval_seed,
        a.confirm_episodes if confirmation else a.eval_episodes)
    atomic_json(folder,dict(games=games,summary=summary(games),score=list(rank_key(games))))
    return item|dict(score=list(rank_key(games)),summary=summary(games))

def distinct_archive(items,tactical=False):
    if tactical:items=[x for x in items if x.get('tactical_success') is not None]
    ranked=sorted(items,key=lambda x:((x['tactical_success'],) if tactical else ())+tuple(x['score']),reverse=True)
    result=[];seen=set()
    for x in ranked:
        h=x['entry']['sha256']
        if h in seen:continue
        seen.add(h);result.append(x)
        if len(result)==3:break
    return result

def tactical_validation(a,model,bank,folder,seed,split='validation'):
    _,reports=collect(a,model,bank,split,seed,a.tactical_validation_roots,search=False)
    bank_attempted=len(reports);bank_eligible=sum(x['eligible'] for x in reports)
    _,extra=collect_tetris(a,model,seed+500000,a.tetris_roots,search=False)
    reports+=extra
    eligible=[x for x in reports if x['eligible']]
    families={}
    for k in sorted({x['family'] for x in reports}):
        group=[x for x in reports if x['family']==k]
        usable=[x for x in group if x['eligible']]
        families[k]=dict(attempted=len(group),eligible=len(usable),
            success=sum(x['success'] for x in usable)/len(usable) if usable else None)
    valid=[x['success'] for x in families.values() if x['success'] is not None]
    result=dict(split=split,attempted=len(reports),eligible=len(eligible),bank_attempted=bank_attempted,bank_eligible=bank_eligible,generated_tetris_attempted=len(extra),
        macro_success=sum(valid)/len(valid) if valid else None,families=families,reports=reports)
    atomic_json(folder,result)
    return result['macro_success']

def run(a, *, on_round=None):
    engine()
    source=entry(a.source,'source')
    guide_hash=digest(a.guide_champion) if a.guide_champion else None
    guide=ChampionGuide(a.guide_champion,a.device,a.guide_temperature) if a.guide_champion else None
    # Runtime model object must never enter the JSON resume protocol.
    # The original namespace is used for independent, unguided evaluation.
    train_args=copy.copy(a)
    train_args.guide=guide
    train_args.guide_sha256=guide_hash
    cnn=[] if a.heuristics_only else roster()
    history=[entry(p,f'historical_{i}') for i,p in enumerate(a.historical_az)]
    fixed=HEURISTICS+cnn+history
    confirmation_extra=[dict(name=f'confirm_cnn_{i}',kind='cnn',path=str(p),sha256=digest(p)) for i,p in enumerate(a.confirm_cnn)]
    confirmation_extra += [entry(p,f'confirm_az_{i}') for i,p in enumerate(a.confirm_az)]
    used={x['sha256'] for x in cnn+history+[source]}
    if any(x['sha256'] in used for x in confirmation_extra) or len({x['sha256'] for x in confirmation_extra})!=len(confirmation_extra):raise ValueError('Confirmation-only opponents overlap training roster')
    confirmation_fixed=fixed+confirmation_extra
    anchors=[]
    anchor_hash=None
    if a.anchor_fraction:
        anchor_hash=digest(a.anchor_bank/'manifest.json')
        _,bank=load_bank(a.anchor_bank)
        m=load_entry(source,'cpu')
        cfg=argparse.Namespace(q_temperature=.15,search_temperature=.15,search_weight=.75)
        anchors=[(e[0],e[1]) for e in prepare(bank['train'],m,cfg)]
        del bank,m
        if not anchors:raise ValueError('Empty historical replay')
    tactical=Bank(a.tactical_bank) if a.tactical_bank else None
    holdout=Bank(a.tactical_confirm_bank) if a.tactical_confirm_bank else tactical
    if a.tactical_confirm_bank:
        if tactical is None:raise ValueError('Confirmation bank requires training bank')
        train_keys={k for m in tactical.meta if m['split'] in ('train','validation') for k in m['keys']}
        confirm_keys={k for m in holdout.meta if m['split']==a.tactical_confirm_split for k in m['keys']}
        if train_keys & confirm_keys:raise ValueError('Tactical confirmation roots overlap training/selection')
        if not confirm_keys:raise ValueError('Empty independent tactical confirmation split')
    identity={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()
        if k not in ('resume','rounds','historical_az','confirm_cnn','confirm_az')}
    identity.update(source=source,cnn=cnn,historical=history,anchor_manifest=anchor_hash,
        guide_sha256=guide_hash,guide_scope='collection_root_only' if guide else 'none',
        tactical_signature=tactical.signature() if tactical else None,
        tactical_confirm_signature=holdout.signature() if holdout else None,confirmation_extra=confirmation_extra)
    if not a.resume:a.output.mkdir(parents=True,exist_ok=False)
    with writer_lock(a.output/'writer.lock'):
        state_path=a.output/'population.json'
        if a.resume:
            state=normalize_paths(json.loads(state_path.read_text()))
            if state['identity']!=normalize_paths(identity):raise ValueError('Resume protocol changed')
        else:
            model=load_entry(source,a.device)
            base=dict(entry=source,state=None,state_sha256=None,rate=1e-6,lineage_updates=0,replay=[])
            base=evaluate_member(a,model,base,fixed,a.output/'baseline.json')
            if tactical and a.tactical_validation_roots:
                base['tactical_success']=tactical_validation(a,model,tactical,a.output/'baseline_tactical.json',a.eval_seed)
            del model
            members=[dict(base,rate=RATES[i//2]) for i in range(6)]
            state=dict(identity=identity,completed=0,members=members,archive=[base],
                tactical_archive=distinct_archive([base],tactical=True),last_population=[])
            atomic_json(state_path,state)
        if state['completed']>a.rounds:raise ValueError('Cannot shorten completed population run')
        for r in range(state['completed']+1,a.rounds+1):
            folder=attempt_directory(a.output,r)
            teacher=state['archive'][0]['entry']
            phase='acquisition' if (a.selection=='tactical' or r<=a.acquisition_rounds) else ('recovery' if a.acquisition_rounds else 'competitive')
            tactical_teacher=(state['tactical_archive'][0]['entry'] if state['tactical_archive'] else teacher)
            pop=[x['entry'] for x in state['last_population']]
            historical=history+[source]+[x['entry'] for x in state['archive']]
            members=[]
            for slot,old in enumerate(state['members'],1):
                model,item=train_slot(train_args,slot,old,teacher,tactical_teacher,pop,historical,cnn,anchors,tactical,folder/f'slot{slot}',r,phase)
                item=evaluate_member(a,model,item,fixed,folder/f'slot{slot}'/'selection.json')
                if tactical and a.tactical_validation_roots:
                    item['tactical_success']=tactical_validation(a,model,tactical,folder/f'slot{slot}'/'tactical_validation.json',a.eval_seed)
                del model
                print('SELECT',r,slot,'rate',item['rate'],'score',item['score'],'summary',json.dumps(item['summary']),flush=True)
                members.append(item)
            # Competition ranks exactly as DQN PBT. Acquisition mode permits lower competitive strength.
            def key(i):
                item=members[i]
                return (((item.get('tactical_success') if item.get('tactical_success') is not None else -1.),) if phase=='acquisition' else ())+tuple(item['score'])
            ranked=sorted(range(6),key=key,reverse=True)
            archive=distinct_archive(state['archive']+members)
            tactical_archive=distinct_archive(state['tactical_archive']+members,tactical=True)
            if phase=='acquisition' and not tactical_archive:raise RuntimeError('No eligible tactical validation roots')
            donors=choose_donors(ranked)
            next_members=[dict(x) for x in members]
            copies=[]
            if r>=a.screen_rounds and a.allocation=='ranked321':
                parents=tactical_archive if phase=='acquisition' else archive
                if len(parents)==3:
                    next_members=[]
                    for parent,count in zip(parents,(3,2,1)):
                        rates=[parent['rate']]+[v for v in RATES if v!=parent['rate']]
                        for rate in rates[:count]:
                            next_members.append(dict(parent,rate=rate))
                            copies.append(dict(recipient=len(next_members),donor=parent['entry']['name'],donor_weight=parent['entry']['sha256'],optimizer=parent['state_sha256'],rate=rate,replay_exact=True,lineage_updates=parent['lineage_updates']))
            elif r>=a.screen_rounds:
                for recipient,donor in donors.items():
                    next_members[recipient]=dict(members[donor],rate=members[recipient]['rate'])
                    copies.append(dict(recipient=recipient+1,donor=donor+1,donor_weight=members[donor]['entry']['sha256'],
                        optimizer=members[donor]['state_sha256'],rate=members[recipient]['rate'],
                        replay_exact=True,lineage_updates=members[donor]['lineage_updates']))
            atomic_json(folder/'round.json',dict(phase=phase,teacher=teacher,tactical_teacher=tactical_teacher,ranked=[i+1 for i in ranked],copies=copies,members=members,archive=archive,tactical_archive=tactical_archive))
            state=dict(identity=identity,completed=r,members=next_members,archive=archive,tactical_archive=tactical_archive,last_population=members)
            atomic_json(state_path,state)
            print('ROUND_COMMITTED',r,'ranked',[i+1 for i in ranked],'archive',[(x['entry']['name'],x['score']) for x in archive],flush=True)
            # Optional synchronous durable checkpoint hook. False pauses before the next round.
            # It is operational only: no changes to the saved training identity or ranking.
            if on_round is not None and on_round(state) is False and r < a.rounds:
                return
        # Independent confirmation seed stream, no training/selection from these results.
        result=[]
        for item in [dict(entry=source)]+state['archive']+state['tactical_archive']:
            if any(x['entry']['sha256']==item['entry']['sha256'] for x in result):continue
            model=load_entry(item['entry'],a.device)
            result.append(evaluate_member(a,model,item,confirmation_fixed,a.output/f"confirmation_{item['entry']['name']}.json",confirmation=True))
            if holdout and a.tactical_validation_roots:
                result[-1]['heldout_tactical_success']=tactical_validation(a,model,holdout,a.output/f"confirmation_tactical_{item['entry']['name']}.json",a.confirm_seed,a.tactical_confirm_split)
            del model
        atomic_json(a.output/'confirmation.json',result)

def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    search_args(p);tactical_args(p)
    p.add_argument('--source',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--guide-champion',type=Path,help='Frozen DQN checkpoint for collection root priors only')
    p.add_argument('--guide-weight',type=float,default=.5)
    p.add_argument('--guide-temperature',type=float,default=.15)
    p.add_argument('--rounds',type=int,default=8);p.add_argument('--screen-rounds',type=int,default=1)
    p.add_argument('--collections',type=int,default=5);p.add_argument('--games',type=int,default=6)
    p.add_argument('--updates',type=int,default=50);p.add_argument('--train-batch',type=int,default=32)
    p.add_argument('--replay-iterations',type=int,default=10);p.add_argument('--value-weight',type=float,default=.5)
    p.add_argument('--value-target-mode',choices=MODES,default='base')
    p.add_argument('--anchor-fraction',type=float,default=.25)
    p.add_argument('--anchor-bank',type=Path,default=Path('logs/mcts-distill-v14-bank'))
    p.add_argument('--tactical-bank',type=Path);p.add_argument('--tactical-fraction',type=float,default=0.)
    p.add_argument('--offense-window',type=int,default=7)
    p.add_argument('--offense-fraction',type=float,default=.2);p.add_argument('--offense-threshold',type=float,default=.25)
    p.add_argument('--recovery-fraction',type=float,default=.15);p.add_argument('--recovery-probability',type=float,default=.1)
    p.add_argument('--historical-az',type=Path,nargs='*',default=[])
    p.add_argument('--confirm-cnn',type=Path,nargs='*',default=[])
    p.add_argument('--confirm-az',type=Path,nargs='*',default=[])
    p.add_argument('--tactical-confirm-bank',type=Path)
    p.add_argument('--tactical-confirm-split',choices=('train','validation','test'),default='test')
    p.add_argument('--selection',choices=('competitive','tactical'),default='competitive')
    p.add_argument('--allocation',choices=('bottom2','ranked321'),default='bottom2')
    p.add_argument('--acquisition-rounds',type=int,default=0)
    p.add_argument('--recovery-tactical-fraction',type=float,default=.1)
    p.add_argument('--recovery-refresh',action='store_true')
    p.add_argument('--tactical-replay-rounds',type=int,default=10)
    p.add_argument('--eval-episodes',type=int,default=1);p.add_argument('--eval-cap',type=int,default=300)
    p.add_argument('--confirm-episodes',type=int,default=2);p.add_argument('--confirm-cap',type=int,default=500)
    p.add_argument('--seed',type=int,default=11300000);p.add_argument('--eval-seed',type=int,default=12300000)
    p.add_argument('--confirm-seed',type=int,default=12400000)
    p.add_argument('--heuristics-only',action='store_true');p.add_argument('--resume',action='store_true')
    a=p.parse_args(argv)
    if not np.isfinite([a.guide_weight,a.guide_temperature]).all() or not 0<=a.guide_weight<=1 or a.guide_temperature<=0:p.error('Invalid DQN guide settings')
    if a.guide_champion and not a.guide_weight:p.error('Guide champion requires positive guide weight')
    if not a.guide_champion:a.guide_weight=0.
    if min(a.offense_window,a.rounds,a.screen_rounds,a.collections,a.games,a.updates,a.train_batch,a.replay_iterations,
        a.eval_episodes,a.confirm_episodes,a.cap,a.eval_cap,a.confirm_cap,a.threads)<1:p.error('Positive budgets required')
    if a.collections>=100 or a.games>=100:p.error('Collection budgets exceed unique seed allocation')
    if not (0<=a.offense_fraction<=1 and 0<=a.recovery_fraction<=1 and a.offense_fraction+a.recovery_fraction<=1
        and 0<=a.recovery_probability<=1 and 0<=a.anchor_fraction and 0<=a.tactical_fraction
        and a.anchor_fraction+a.tactical_fraction<1):p.error('Invalid replay fractions')
    if (a.tactical_fraction or a.selection=='tactical' or a.acquisition_rounds) and not a.tactical_bank:p.error('Tactical bank required')
    if not (0<=a.acquisition_rounds<=a.rounds and 0<=a.recovery_tactical_fraction and a.anchor_fraction+a.recovery_tactical_fraction<1 and a.tactical_replay_rounds>=1 and a.tactical_roots>=0 and a.tetris_roots>=0 and a.tactical_depth>=1 and a.tactical_slack>=0 and a.app_tolerance>=0):p.error('Invalid tactical schedule')
    if a.acquisition_rounds and not a.tactical_fraction:p.error('Acquisition phase requires tactical replay')
    if a.acquisition_rounds and a.selection=='tactical':p.error('Use scheduled acquisition or all-tactical selection, not both')
    if a.acquisition_rounds and a.tactical_validation_roots<1:p.error('Tactical validation required')
    if a.selection=='tactical' and a.tactical_validation_roots<1:p.error('Tactical validation required')
    if abs(a.eval_seed-a.confirm_seed)<max(a.eval_episodes,a.confirm_episodes):p.error('Distinct selection/confirmation seed ranges required')
    if not a.tactical_confirm_bank and a.tactical_confirm_split!='test':p.error('Use test split unless a separate confirmation bank is supplied')
    if max(a.tactical_roots,a.tetris_roots)>=5000:p.error('Tactical seed allocation requires fewer than 5000 roots per family')
    if a.tactical_validation_roots<0:p.error('Invalid tactical validation budget')
    return a

def main():
    a=parse_args()
    torch.set_num_threads(a.threads);run(a)

if __name__=='__main__':main()
