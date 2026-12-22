"""Bootstrap the reflection-canonical V2 dynamic policy/value network.

Reuses the hash-verified V1.4 bank. The new policy has no fixed move
vocabulary. This is teacher initialization, NOT yet AlphaZero self-play.
"""
import argparse
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from curriculum.distillation.run_mcts_distill import load_bank
from curriculum.run_curriculum_v6 import atomic_json, atomic_torch
from tetris_ai import native_search as native
from tetris_ai.bag_search import PublicBagTracker, blind_states
from tetris_ai.collection_io import writer_lock
from tetris_ai.dynamic_policy import (DynamicPolicyValue, encode_bank_row, encode_board,
    legal_moves, pack_batch, save_model, load_model)
from tetris_ai.model import load_multiplayer_weights, build_model
from tetris_ai.residual_policy import ResidualPolicyValue
from tetris_ai.multiplayer import BattleMatch
from tetris_ai.rating import digest


def targets(row,q_temperature,search_temperature,search_weight):
    """Correct teacher probabilities ONLY among searched candidates.

    Preserve their total probability mass; an unsearched move is not a
    negative MCTS label. Equal root allocation is NOT a visit policy.
    """
    q=np.asarray(row['q'],np.float64);roots=np.asarray(row['roots'],np.int64)
    scores=np.asarray(row['scores'],np.float64)
    def softmax(x,t):
        p=np.exp((x-x.max())/t);return p/p.sum()
    p=softmax(q,q_temperature)
    p[roots]=(1-search_weight)*p[roots]+search_weight*p[roots].sum()*softmax(scores,search_temperature)
    return p.astype(np.float32),float(scores.max())


def prepare(rows,model,a):
    examples=[]
    for row in rows:
        x=encode_bank_row(row,model.canonicalize)
        p,v=targets(row,a.q_temperature,a.search_temperature,a.search_weight)
        if len(x[3])!=len(p):raise ValueError('Action/teacher target mismatch')
        examples.append((x,p,v,row['roots'],row['scores'],row['meta']['teacher']))
    return examples


def objective(model,examples,device,value_weight):
    x,lengths=pack_batch([e[0] for e in examples],device)
    logits,values=model(*x)
    pi=[torch.as_tensor(e[1],dtype=torch.float32,device=device) for e in examples]
    policy=torch.stack([-(p*F.log_softmax(l,0)).sum()
                        for p,l in zip(pi,logits.split(lengths))]).mean()
    target=torch.tensor([e[2] for e in examples],dtype=torch.float32,device=device)
    value=F.smooth_l1_loss(values,target)
    return policy+value_weight*value,policy,value


@torch.inference_mode()
def metrics(model,examples,device,batch):
    model.eval();n=len(examples);ce=mae=agreement=regret=covered=conditional=0.
    for start in range(0,n,batch):
        es=examples[start:start+batch]
        x,lengths=pack_batch([e[0] for e in es],device)
        logits,values=model(*x)
        vs=values.cpu().numpy()
        ls=np.split(logits.cpu().numpy(),np.cumsum(lengths)[:-1])
        for logit,v,e in zip(ls,vs,es):
            _,p,target,roots,scores,teacher=e
            centered=logit-logit.max();lp=centered-np.log(np.exp(centered).sum())
            ce-=float(np.dot(p,lp));mae+=abs(float(v)-target)
            choice=int(lp.argmax());agreement+=choice==teacher
            regret+=float(scores.max()-scores[lp[roots].argmax()])
            hit=np.flatnonzero(roots==choice)
            if len(hit):covered+=1;conditional+=float(scores.max()-scores[hit[0]])
    return dict(positions=n,policy_ce=ce/n,value_mae=mae/n,
                teacher_action_agreement=agreement/n,searched_mean_regret=regret/n,
                global_choice_searched_fraction=covered/n,
                conditional_global_regret=conditional/covered if covered else None)


def train(a):
    protocol,bank=load_bank(a.bank)
    teacher_path=a.teacher or Path(protocol['teacher'])
    source_hash=digest(teacher_path)
    if source_hash!=protocol['teacher_sha256']:raise ValueError('Teacher does not match bank')
    source=load_multiplayer_weights(teacher_path,'cpu')
    if a.variant=='combined':
        model=DynamicPolicyValue(source,canonicalize=not a.no_reflection).to(a.device)
    else:
        # Consume the same random initialization stream for both residual
        # variants, so newly added heads have identical initial weights.
        fresh=build_model(4,'combined_pruned_v1',source.model_config)
        fresh.recovery_weight=source.recovery_weight
        if a.variant=='residual-transfer':fresh.load_state_dict(source.state_dict(),strict=True)
        model=ResidualPolicyValue(fresh,canonicalize=not a.no_reflection).to(a.device)
        del fresh
    del source
    warmup=0 if a.variant=='residual-scratch' else a.warmup
    back=[] if a.variant=='residual-scratch' else model.backbone_parameters()
    parameters=sum(p.numel() for p in model.parameters())
    inherited=sum(p.numel() for p in back)
    print('MODEL',json.dumps(dict(architecture=model.architecture,variant=a.variant,
        parameters=parameters,inherited_parameters=inherited,warmup=warmup)),flush=True)
    ident=dict(bank_manifest_sha256=digest(a.bank/'manifest.json'),teacher_sha256=source_hash,
               source_config=model.source_config,canonicalize=model.canonicalize,seed=a.seed,
               device=a.device,threads=a.threads,updates=a.updates,batch=a.batch,warmup=warmup,
               report_every=a.report_every,backbone_rate=a.backbone_rate,head_rate=a.head_rate,
               q_temperature=a.q_temperature,search_temperature=a.search_temperature,
               search_weight=a.search_weight,value_weight=a.value_weight,
               objective='partial search policy correction + approximate base-return value Huber')
    if a.variant!='combined':ident.update(variant=a.variant,architecture=model.architecture,parameters=parameters,inherited_parameters=inherited)
    if not a.resume:a.output.mkdir(parents=True,exist_ok=False)
    with writer_lock(a.output/'writer.lock'):
        path=a.output/'protocol.json'
        if a.resume:
            if json.loads(path.read_text())!=ident:raise ValueError('Resume configuration changed')
        else:atomic_json(path,ident)
        data={k:prepare(v,model,a) for k,v in bank.items()}
        del bank
        ids={id(p) for p in back}
        heads=[p for p in model.parameters() if id(p) not in ids]
        groups=([{'params':back,'lr':a.backbone_rate}] if back else [])+[{'params':heads,'lr':a.head_rate}]
        optimizer=torch.optim.Adam(groups)
        rng=random.Random(a.seed);history=[];start=0
        state_path=a.output/'training_state.pt'
        if a.resume:
            ck=torch.load(state_path,map_location='cpu',weights_only=True)
            if ck['identity']!=ident:raise ValueError('Resume identity mismatch')
            model.load_state_dict(ck['model']);optimizer.load_state_dict(ck['optimizer'])
            rng.setstate(ck['rng']);torch.set_rng_state(ck['torch_rng'])
            if a.device=='cuda':torch.cuda.set_rng_state_all(ck['cuda_rng'])
            start=ck['step'];history=ck['history']
            if start>=a.updates:
                if not (a.output/'model_final.pth').exists():save_model(a.output/'model_final.pth',model,ident)
                if not (a.output/'test.json').exists():atomic_json(a.output/'test.json',metrics(model,data['test'],a.device,a.batch))
                print('Already completed',start,flush=True);return
        def report(step,losses):
            rec=dict(update=step,losses=losses,validation=metrics(model,data['validation'],a.device,a.batch))
            history.append(rec)
            # Commit exact optimizer and RNG state before exporting snapshots.
            atomic_torch(state_path,dict(identity=ident,step=step,model=model.state_dict(),
                optimizer=optimizer.state_dict(),rng=rng.getstate(),torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if a.device=='cuda' else None,history=history))
            atomic_json(a.output/'history.json',history)
            p=a.output/f'model_update{step}.pth'
            if not p.exists():save_model(p,model,ident)
            print('V2',json.dumps(rec),flush=True)
        if not a.resume:report(0,None)
        totals=np.zeros(3,np.float64);count=0
        for step in range(start+1,a.updates+1):
            model.train()
            for p in back:p.requires_grad_(step>warmup)
            examples=rng.choices(data['train'],k=a.batch)
            optimizer.zero_grad(set_to_none=True)
            loss,policy,value=objective(model,examples,a.device,a.value_weight)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite V2 loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            totals+=np.array([float(x.detach()) for x in (loss,policy,value)]);count+=1
            if step%a.report_every==0 or step==a.updates:
                report(step,dict(zip(('total','policy','value'),(totals/count).tolist())))
                totals[:]=0;count=0
        save_model(a.output/'model_final.pth',model.eval(),ident)
        test=metrics(model,data['test'],a.device,a.batch)
        atomic_json(a.output/'test.json',test);print('TEST',json.dumps(test),flush=True)


def engine():
    native.set_backend('native');native.set_engine('fast')
    native.configure_v12(native.V12_FEATURES,'fp32')
    native.configure_v13(native.V13_FEATURES)
    native.configure_packed(True);native.configure_arena(True)
    native.configure_full(True);native.configure_reroot(True)


def pilot(a):
    """Greedy actual simulator smoke, fixed first seat vs heuristics."""
    engine();model=load_model(a.model,a.device)
    a.output.mkdir(parents=True,exist_ok=False)
    games=[]
    for episode in range(a.episodes):
        env=BattleMatch(a.profile,a.opponent,seed=a.seed+episode,max_pieces=a.cap,
                        recovery_weight=model.recovery_weight,observation_version=4)
        b=env.player;tracker=PublicBagTracker(b.current_piece,b.queue)
        times=[];actions=[];tsd=tetris=0
        while not env.outcome:
            if a.device=='cuda':torch.cuda.synchronize()
            tick=time.perf_counter();moves=legal_moves(b)
            p,v=model.evaluate(b,tracker,moves)
            if a.device=='cuda':torch.cuda.synchronize()
            times.append(1000*(time.perf_counter()-tick));actions.append(len(moves))
            action,seq=moves[int(p.argmax())]
            draws=1+int(action[2] and b.held_piece==-1)
            _,done=env.step(action,seq,mode='realistic')
            tsd+=int(b.last_spin=='T Full' and b.last_lines==2);tetris+=int(b.last_lines==4)
            if not done:tracker.advance(b.queue,draws)
        result=dict(seed=a.seed+episode,**env.metrics(),tsd=tsd,tetris=tetris,
                    mean_decision_ms=float(np.mean(times)),mean_legal_actions=float(np.mean(actions)))
        games.append(result);atomic_json(a.output/'games.json',games)
        print('PILOT',json.dumps(result),flush=True)
    atomic_json(a.output/'protocol.json',dict(model_sha256=digest(a.model),engine=native.engine_config(),
        canonicalize=model.canonicalize,seed=a.seed,episodes=a.episodes,cap=a.cap,profile=a.profile,opponent=a.opponent))


def benchmark(a):
    """Matched public states. Compare greedy V1 vs V2, not MCTS vs greedy."""
    engine()
    model=load_model(a.model,a.device)
    teacher=load_multiplayer_weights(a.teacher,a.device).eval().requires_grad_(False)
    if teacher.observation_version!=4 or teacher.recovery_weight!=model.recovery_weight:
        raise ValueError('Incompatible teacher for benchmark')
    env=BattleMatch('balanced','balanced',seed=a.seed,max_pieces=a.positions+1,
                    observation_version=4,recovery_weight=model.recovery_weight)
    b=env.player;tracker=PublicBagTracker(b.current_piece,b.queue)
    a.output.mkdir(parents=True,exist_ok=False)
    def sync():
        if a.device=='cuda':torch.cuda.synchronize()
    def v1():
        entries=list(env.get_next_states().items())
        q=teacher.batch_predict(blind_states([v[0] for _,v in entries]),a.device)
        i=int(np.argmax(q));return entries,i
    def v2():
        moves=legal_moves(b);p,_=model.evaluate(b,tracker,moves);return moves,int(p.argmax())
    rows=[]
    with torch.inference_mode():
        v1();v2();sync()
        for i in range(a.positions):
            if env.outcome:break
            times={};results={}
            for name,fn in (('v1',v1),('v2',v2)) if i%2==0 else (('v2',v2),('v1',v1)):
                native.clear_move_cache()
                sync();tick=time.perf_counter();results[name]=fn();sync()
                times[name]=1000*(time.perf_counter()-tick)
            entries,idx=results['v1'];moves,j=results['v2']
            if set(k for k,_ in entries)!=set(k for k,_ in moves):
                raise RuntimeError('V2 native move set differs from V1 public root')
            action,(_,seq)=entries[idx]
            rows.append(dict(position=i,legal=len(entries),v1_ms=times['v1'],v2_ms=times['v2'],
                             same_action=action==moves[j][0]))
            print('BENCH',json.dumps(rows[-1]),flush=True)
            draws=1+int(action[2] and b.held_piece==-1)
            _,done=env.step(action,seq,mode='realistic')
            if not done:tracker.advance(b.queue,draws)
    if not rows:raise RuntimeError('Empty benchmark')
    mean1=float(np.mean([r['v1_ms'] for r in rows]));mean2=float(np.mean([r['v2_ms'] for r in rows]))
    result=dict(architecture=model.architecture,model_sha256=digest(a.model),positions=len(rows),mean_v1_ms=mean1,mean_v2_ms=mean2,speedup=mean1/mean2,
        action_agreement=float(np.mean([r['same_action'] for r in rows])),rows=rows,
        note='greedy full decision, GPU synchronized; same native legal set')
    atomic_json(a.output/'benchmark.json',result);print('BENCHMARK',json.dumps({k:v for k,v in result.items() if k!='rows'}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    t=sub.add_parser('train');t.add_argument('--bank',type=Path,default=Path('logs/mcts-distill-v14-bank'))
    t.add_argument('--variant',choices=('combined','residual-transfer','residual-scratch'),default='combined')
    t.add_argument('--teacher',type=Path);t.add_argument('--updates',type=int,default=2000)
    t.add_argument('--batch',type=int,default=32);t.add_argument('--warmup',type=int,default=500)
    t.add_argument('--backbone-rate',type=float,default=1e-6);t.add_argument('--head-rate',type=float,default=1e-4)
    t.add_argument('--q-temperature',type=float,default=.15);t.add_argument('--search-temperature',type=float,default=.15)
    t.add_argument('--search-weight',type=float,default=.75);t.add_argument('--value-weight',type=float,default=.5)
    t.add_argument('--report-every',type=int,default=250);t.add_argument('--no-reflection',action='store_true')
    t.add_argument('--resume',action='store_true')
    e=sub.add_parser('pilot');e.add_argument('--model',required=True,type=Path)
    e.add_argument('--episodes',type=int,default=3);e.add_argument('--cap',type=int,default=200)
    e.add_argument('--profile',choices=('balanced','combo','pressure'),default='balanced')
    e.add_argument('--opponent',choices=('balanced','aggressive','defensive'),default='balanced')
    b=sub.add_parser('benchmark');b.add_argument('--model',required=True,type=Path)
    b.add_argument('--teacher',type=Path,default=Path('best_models/opens_recovery_20000/model.pth'))
    b.add_argument('--positions',type=int,default=30)
    for q in (t,e,b):
        q.add_argument('--output',type=Path,required=True);q.add_argument('--device',choices=('cpu','cuda'),default='cuda')
        q.add_argument('--threads',type=int,default=1);q.add_argument('--seed',type=int,default=9762200)
    a=p.parse_args()
    if a.threads<1:p.error('Positive threads required')
    if a.command=='train':
        if (min(a.updates,a.batch,a.report_every)<1 or not (a.variant=='residual-scratch' or 0<=a.warmup<=a.updates)
            or not 0<a.backbone_rate<=3e-6 or not 0<a.head_rate<=1e-3
            or not all(math.isfinite(x) and x>0 for x in (a.q_temperature,a.search_temperature,a.value_weight))
            or not 0<=a.search_weight<=1):p.error('Invalid training configuration')
    elif a.command=='pilot' and min(a.episodes,a.cap)<1:p.error('Positive pilot budget required')
    elif a.command=='benchmark' and a.positions<1:p.error('Positive benchmark budget required')
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed);random.seed(a.seed);np.random.seed(a.seed%2**32)
    {'train':train,'pilot':pilot,'benchmark':benchmark}[a.command](a)


if __name__=='__main__':main()
