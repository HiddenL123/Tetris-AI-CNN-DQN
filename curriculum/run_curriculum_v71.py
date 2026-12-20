"""V7.1: autonomous trajectory preferences, prioritized replay, acquisition LR sweep."""
import argparse
import copy
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from curriculum import run_curriculum_v7 as v7
from curriculum import run_curriculum_v6 as bank
from curriculum.flexible import accepted, greedy_trace, replay
from curriculum.guided import compact
from curriculum.diagnostics.acquisition_metrics import preserve_rng
from curriculum.legacy import run_curriculum_v5 as engine
from tetris_ai.collection_io import writer_lock
from tetris_ai.model import load_multiplayer_weights

RATES=(3e-6,1e-5,3e-5)
# Explicit acquisition-only exception. V7 and RL rates are unchanged.
BASE={'opening':45.,'natural':25.,'raised':20.,'original':5.,'donation':2.5,'triple':2.5}
INITIAL_HORIZONS={'opening':4,'original':4,'donation':4,'raised':3,'triple':3}


def adaptive_weights(families, proficiency):
    # Maintain a nonzero maintenance floor, and concentrate on failed preparation.
    weights={f:BASE.get(f,5.)*(1. if f=='natural' else .25+1.-proficiency.get(f,0.5))
             for f in families}
    total=sum(weights.values())
    return {f:w/total for f,w in weights.items()}


def priority(loss,gain):
    return (.02+max(0.,float(loss)))*(1.+.5*min(2.,max(0.,float(gain))))


def route_outcome(root,end,reference,keys,horizon,goal,named):
    outcome=v7.endpoint(root,end,reference,len(keys),horizon)
    if outcome is None:return None
    return (outcome[0],outcome[1],bool(named),tuple(keys))


def remember(results,index,value):
    # Safe, high attack first. Named spin breaks ties but does not penalize
    # an APP-equivalent alternative in the pair loss.
    if value is not None and (index not in results or value[:3]>results[index][:3]):
        results[index]=value


@torch.no_grad()
def search_routes(root,entries,model,a,horizon,reference,chosen,rng,goal):
    """V7 bounded beam, now retaining exact legal action paths and named hits."""
    q=np.asarray(engine.scores(model,entries,a.device))
    if not np.isfinite(q).all():raise FloatingPointError('Nonfinite search scores')
    def indices(es,qs,first=None):
        # Include a full-spin line candidate if present, a strong attack,
        # geometry-guided candidates, and the actual first move.
        named=[i for i,e in enumerate(es) if int(e[1][0][1][8])==goal]
        attack=max(range(len(es)),key=lambda i:es[i][1][0][1][7])
        extra=sorted(named,key=lambda i:qs[i],reverse=True)[:1]
        prefix=[] if first is None else [first]
        return list(dict.fromkeys(prefix+extra+[attack]+engine.branches(es,qs,a.width,rng)))[:a.width+3]
    def merit(env,e,score,named):
        holes,height=engine.health(env.player)
        return (.25*v7.attack(root,env)+float(score)+.06*engine.slot_score(e[1][0])
                -.025*holes-.01*height+.15*int(named))
    def prune(rows):
        rows.sort(key=lambda x:x[0],reverse=True)
        keep=[]; seen=set()
        for row in rows:
            if row[1] not in seen:
                keep.append(row);seen.add(row[1])
                if len(keep)==a.beam:return keep
        for row in rows:
            if not any(row is x for x in keep):keep.append(row)
            if len(keep)==a.beam:break
        return keep
    results={}; frontier=[(0.,None,root,(),False)]
    for d in range(horizon):
        nxt=[]
        for _,first,env,keys,named in frontier:
            es=entries if d==0 else engine.items(env)
            if not es:continue
            qs=q if d==0 else np.asarray(engine.scores(model,es,a.device))
            if not np.isfinite(qs).all():raise FloatingPointError('Nonfinite search scores')
            for i in indices(es,qs,chosen if d==0 else None):
                end=engine.advance(copy.deepcopy(env),es[i])
                path=keys+(es[i][0],); hit=named or engine.hit(end,goal)
                origin=i if d==0 else first
                if len(path)==horizon or end.outcome:
                    remember(results,origin,route_outcome(root,end,reference,path,horizon,goal,hit))
                else:nxt.append((merit(end,es[i],qs[i],hit),origin,end,path,hit))
        frontier=prune(nxt)
        if not frontier:break
    return results


def make_pair(entries,outcomes,chosen,target,left,a,family,preparation,recovery):
    result=v7.preference({i:v[:2] for i,v in outcomes.items()},chosen,target,
                         a.app_tolerance,left,recovery=recovery)
    if result is None:return None
    good,bad,kind=result
    gain=max(0,outcomes[good][1]-outcomes[bad][1])/left
    margin=a.margin*max(.25,min(1.,gain/.5))
    return dict(parts=compact([entries[good][1][0],entries[bad][1][0]]),
                margin=margin,gain=gain,family=family,
                weight=2. if preparation else .5,priority=priority(margin,gain),
                kind=kind,corrected=bad==chosen,named=outcomes[good][2])


def select_replay(pool,rng,count,weights):
    """Family-aware priority sampling without replacement; uniform exploration."""
    available=list(range(len(pool))); result=[]
    for _ in range(min(count,len(available))):
        families=sorted({pool[i]['family'] for i in available})
        family=rng.choices(families,[weights.get(f,.01) for f in families],k=1)[0]
        ids=[i for i in available if pool[i]['family']==family]
        i=(rng.choice(ids) if rng.random()<.2 else
           rng.choices(ids,[pool[j]['priority'] for j in ids],k=1)[0])
        result.append(pool[i]);available.remove(i)
    return result


class TrajectoryTrainer(v7.Trainer):
    def __init__(self,a,data,controls,parent):
        super().__init__(a,data,controls,parent)
        self.horizons={f:min(self.maxima[f],INITIAL_HORIZONS.get(f,3)) for f in self.train}
        self.proficiency={}
        self.sampling=adaptive_weights(sorted(list(self.train)+['natural']),self.proficiency)

    def state(self):
        return dict(super().state(),proficiency=self.proficiency,sampling=self.sampling)

    def restore(self,state):
        super().restore(state)
        self.proficiency=state['proficiency'];self.sampling=state['sampling']

    @torch.no_grad()
    def example(self,model):
        a=self.a;model.eval()
        families=sorted(self.sampling)
        family=self.rng.choices(families,[self.sampling[f] for f in families],k=1)[0]
        self.counts[family+'_draws']+=1
        goal=2; demo=None; keys=None
        if family=='natural':
            root=self.controls.get(self.rng.choice(self.natural))['env']
            roll=self.route.randrange(a.rollin+1)
            if roll:_,root,_=greedy_trace(root,model,a.device,roll)
            horizon=a.natural_horizon
            if root.outcome:return []
        else:
            row=self.data.get(self.rng.choice(self.train[family]))
            root=row['env'];keys=tuple(self.route.choice(row['paths']))
            goal=row.get('goal_lines',2)
            teacher,demo=replay(root,keys)
            # Focus on the currently unmastered suffix, while still practicing
            # complete construction and allowing autonomous deviations.
            full=.35 if family=='opening' else .25
            horizon=len(keys) if self.route.random()<full else min(self.horizons[family],len(keys))
            root=teacher[len(keys)-horizon][0];keys=keys[-horizon:]
        trace,end,named=greedy_trace(root,model,a.device,horizon,goal=goal)
        self.counts[family+'_rollout_positions']+=len(trace)
        self.counts[family+'_generated']+=v7.attack(root,end)
        self.counts[family+'_named']+=int(named)
        if not trace:return []
        if demo is not None:
            self.counts[family+'_autonomous_success']+=int(accepted(root,demo,end,len(trace),horizon,a.app_tolerance))
        # Root initiation or an actual deviation / later encountered state.
        depth=0
        if len(trace)>1 and self.route.random()<.5:
            departures=[i for i,(_,es,j) in enumerate(trace) if keys is not None and es[j][0]!=keys[i]]
            depth=(departures[0] if departures and self.route.random()<.5
                   else self.route.randrange(1,len(trace)))
        state,es,chosen=trace[depth];left=horizon-depth
        reference=demo if demo is not None else end
        offpath=keys is None or any(trace[i][1][trace[i][2]][0]!=keys[i] for i in range(depth))
        self.counts['off_path_states']+=int(offpath)
        target=None if demo is None else max(0,v7.attack(state,demo))
        actual_keys=tuple(entries[i][0] for _,entries,i in trace[depth:])
        # Recompute named status for the selected suffix, not the earlier prefix.
        actual_trace,actual_end=replay(state,actual_keys)
        actual_named=any(engine.hit(s,goal) for s,_,_ in actual_trace[1:]) or engine.hit(actual_end,goal)
        actual=route_outcome(state,actual_end,reference,actual_keys,left,goal,actual_named)
        if actual is None:
            self.counts['truncated_neutral_rollouts']+=1
            return []
        outcomes={chosen:actual}
        if keys is not None and not offpath:
            tkeys=keys[depth:]
            i=next((i for i,e in enumerate(es) if e[0]==tkeys[0]),None)
            if i is not None:
                tt,te=replay(state,tkeys)
                hit=any(engine.hit(s,goal) for s,_,_ in tt[1:]) or engine.hit(te,goal)
                remember(outcomes,i,route_outcome(state,te,reference,tkeys,left,goal,hit))
        found=search_routes(state,es,model,a,left,reference,chosen,self.search_rng,goal)
        self.counts['searched_actions']+=len(found)
        for i,v in found.items():remember(outcomes,i,v)
        safe=[i for i,v in outcomes.items() if v[0]]
        if not safe:return []
        best=max(safe,key=lambda i:(outcomes[i][:3],i==chosen,-i))
        chosen_route=outcomes[best]
        if target is not None and chosen_route[1]+left*a.app_tolerance+1e-9<target and not offpath:
            return []
        self.counts['certified_trajectories']+=1
        self.counts[family+'_certified_named']+=int(chosen_route[2])
        pairs=[]
        root_pair=make_pair(es,outcomes,chosen,target,left,a,family,left>1,offpath)
        if root_pair is not None:pairs.append(root_pair)
        path=chosen_route[3]
        # Every prefix of the discovered full route is a legal training state.
        # Compare the known safe suffix to an actual competing greedy rollout.
        # Do not create a negative label for an untested action.
        route,route_end=replay(state,path)
        for d,(s,entries,index) in enumerate(route[1:],1):
            remaining=len(path)-d
            qs=np.asarray(engine.scores(model,entries,a.device))
            if not np.isfinite(qs).all():raise FloatingPointError('Nonfinite prefix scores')
            if len(entries)<2:continue
            greedy=int(qs.argmax())
            alternate=greedy if greedy!=index else max((i for i in range(len(entries)) if i!=index),key=qs.__getitem__)
            rival,other,hit=greedy_trace(s,model,a.device,remaining,first_key=entries[alternate][0],goal=goal)
            rival_keys=tuple(opts[i][0] for _,opts,i in rival)
            route_named=any(engine.hit(t,goal) for t,_,_ in route[d+1:]) or engine.hit(route_end,goal)
            v=route_outcome(s,route_end,reference,path[d:],remaining,goal,route_named)
            u=route_outcome(s,other,reference,rival_keys,remaining,goal,hit)
            if v is None or u is None:continue
            pair=make_pair(entries,{index:v,alternate:u},greedy,max(0,v7.attack(s,route_end)),
                           remaining,a,family,remaining>1,True)
            if pair is not None:pairs.append(pair)
        self.counts['trajectories_with_pairs']+=int(bool(pairs))
        self.counts['pairs']+=len(pairs)
        self.counts[family+'_pairs']+=len(pairs)
        self.counts['preparation_pairs']+=sum(p['weight']>1 for p in pairs)
        self.counts['named_positive_pairs']+=sum(p['named'] for p in pairs)
        self.counts['chosen_corrected']+=sum(p['corrected'] for p in pairs)
        self.counts['equivalent_pairs']+=sum(p['kind']=='equivalent' for p in pairs)
        self.counts['improvement_pairs']+=sum(p['kind']=='improvement' for p in pairs)
        return pairs

    def add(self,pair):
        if len(self.pairs)>=self.a.replay_size:
            # Sample a bounded eviction tournament instead of scanning the pool.
            candidates=self.replay_rng.sample(range(len(self.pairs)),min(16,len(self.pairs)))
            victim=min(candidates,key=lambda i:self.pairs[i]['priority'])
            self.pairs[victim]=pair
        else:self.pairs.append(pair)

    def batch_loss(self,model,pairs):
        arrays=[torch.as_tensor(np.concatenate(v),device=self.a.device)
                for v in zip(*(p['parts'] for p in pairs))]
        q=model(*arrays).reshape(len(pairs),2)
        margins=torch.as_tensor([p['margin'] for p in pairs],device=self.a.device,dtype=q.dtype)
        weights=torch.as_tensor([p['weight'] for p in pairs],device=self.a.device,dtype=q.dtype)
        losses=F.relu(margins+q[:,1]-q[:,0])
        for p,l in zip(pairs,losses.detach().cpu().tolist()):
            p['priority']=priority(l,p['gain'])
        return (losses*weights).sum()/weights.sum()

    def update(self,model,opt,weight=0.):
        if weight:raise ValueError('V7.1 has no retention anchors')
        with preserve_rng():fresh=self.example(model)
        old=select_replay(self.pairs,self.replay_rng,self.a.replay_batch,self.sampling)
        model.train();opt.zero_grad(set_to_none=True)
        if fresh or old:
            terms=[]
            if fresh:terms.append((1.-self.a.replay_fraction if old else 1.,self.batch_loss(model,fresh)))
            if old:terms.append((self.a.replay_fraction if fresh else 1.,self.batch_loss(model,old)))
            loss=sum(w*l for w,l in terms)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite trajectory loss')
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            self.losses.append(float(loss.detach()))
            self.counts['optimizer_steps']+=1
            self.counts['replayed_pairs']+=len(old)
            self.counts['gradient_norm_sum']+=float(grad)
            self.counts['clipped_steps']+=int(float(grad)>5.)
        for pair in fresh:self.add(pair)

    def report(self,model,step):
        result=super().report(model,step)
        result['sampling_used']=self.sampling.copy()
        self.proficiency={f:v['success'] for f,v in result['suffix'].items()}
        self.sampling=adaptive_weights(sorted(self.sampling),self.proficiency)
        result['next_sampling']=self.sampling.copy()
        result['control_agreement_reference']='V7 5000 starting policy'
        return result


def resume_plan(original,requested):
    def identity(plan):
        return dict(plan,args={k:v for k,v in plan['args'].items() if k not in ('updates','rates')})
    if identity(original)!=identity(requested):raise ValueError('Resume inputs changed')
    if not set(requested['args']['rates']).issubset(original['args']['rates']):raise ValueError('Unknown rate arm')
    if requested['args']['updates']<original['args']['updates']:raise ValueError('Cannot reduce initial budget')
    return original


def run_arm(a,data,controls,rate,settings,trainer_factory=TrajectoryTrainer):
    bank.seed_all(a)
    model=load_multiplayer_weights(a.weights,a.device).eval()
    for path in (a.bank,a.controls):
        if bank.read_json(path/'collection_config.json')['semantics']!=[model.observation_version,model.recovery_weight]:
            raise ValueError('Observation semantics mismatch')
    trainer=trainer_factory(a,data,controls,model)
    opt=torch.optim.Adam(model.parameters(),lr=rate)
    folder=a.output/f'lr_{rate:.0e}';folder.mkdir(exist_ok=True)
    state=folder/'training_state.pt';settings=dict(settings,rate=rate)
    start=0;history=[];best=None
    if state.exists():
        if not a.resume:raise FileExistsError(state)
        ck=torch.load(state,map_location='cpu',weights_only=False)
        if ck['settings']!=settings:raise ValueError('Resume configuration changed')
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
        if any(g['lr']!=rate for g in opt.param_groups):raise ValueError('Restored rate mismatch')
        trainer.restore(ck['trainer']);history=ck['history'];start=ck['step'];best=ck['best']
        torch.set_rng_state(ck['torch_rng'])
        if a.device=='cuda':torch.cuda.set_rng_state_all(ck['cuda_rng'])
    elif any(folder.iterdir()):raise FileExistsError('Incomplete arm')
    if a.updates<start:raise ValueError('Target below saved step')
    print('V71_START',rate,dict(step=start,target=a.updates),flush=True)
    def report(step):
        nonlocal best
        r=trainer.report(model,step);history.append(r);key=v7.selection(r)
        bank.weight_save(folder/f'model_update{step}.pth',model)
        if best is None or key>tuple(best):
            best=key;bank.weight_save(folder/'model_best.pth',model)
            bank.atomic_json(folder/'selected.json',dict(step=step,key=key))
        bank.atomic_torch(state,dict(settings=settings,step=step,model=model.state_dict(),
            optimizer=opt.state_dict(),trainer=trainer.state(),history=history,best=best,
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if a.device=='cuda' else []))
        bank.atomic_json(folder/'history.json',history)
        print('RESULT',rate,r,flush=True)
    if not history:report(0)
    for step in range(start+1,a.updates+1):
        trainer.update(model,opt)
        if step%a.report_every==0 or step==a.updates:report(step)
    bank.weight_save(folder/'model_final.pth',model)
    return history


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank',type=Path,default=Path('datasets/opens-20261217'))
    p.add_argument('--controls',type=Path,default=Path('datasets/natural-v6'))
    p.add_argument('--weights',type=Path,default=Path('logs/opens20k-autonomous-v7/anchor_0p0/model_update5000.pth'))
    p.add_argument('--output',type=Path,default=Path('logs/v71-trajectory-rate'))
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--backend',choices=['native','auto','python'],default='native')
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--seed',type=int,default=75103)
    p.add_argument('--updates',type=int,default=1000)
    p.add_argument('--report-every',type=int,default=250)
    p.add_argument('--rates',type=float,nargs='+',choices=RATES,default=list(RATES))
    p.add_argument('--margin',type=float,default=.12)
    p.add_argument('--anchor-count',type=int,default=256,help='Reserve original V7 control split; never used for gradient updates')
    p.add_argument('--calibration',type=int,default=20)
    p.add_argument('--eval-n',type=int,default=100)
    p.add_argument('--threshold',type=float,default=.8)
    p.add_argument('--app-tolerance',type=float,default=.05)
    p.add_argument('--natural-horizon',type=int,default=4)
    p.add_argument('--rollin',type=int,default=3)
    p.add_argument('--beam',type=int,default=3)
    p.add_argument('--width',type=int,default=4)
    p.add_argument('--replay-size',type=int,default=2048)
    p.add_argument('--replay-batch',type=int,default=4)
    p.add_argument('--replay-fraction',type=float,default=.25)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if min(a.updates,a.report_every,a.threads,a.anchor_count,a.calibration,a.eval_n,a.beam,a.width,a.natural_horizon,a.replay_size,a.replay_batch)<1:p.error('Counts must be positive')
    if not 0<a.threshold<=1 or not 0<=a.app_tolerance or not a.margin>0 or a.rollin<0 or a.natural_horizon>6 or not 0<a.replay_fraction<1:p.error('Invalid settings')
    if len(set(a.rates))!=len(a.rates):p.error('Duplicate rates')
    data=bank.Bank(a.bank,8);controls=bank.Bank(a.controls,8)
    if bank.read_json(a.bank/'complete.json')['signature']!=data.signature():raise ValueError('Incomplete or changed tactical bank')
    settings=dict(version=1,args={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items() if k not in ('execute','resume')},
                  bank=data.signature(),controls=controls.signature(),weights=bank.digest(a.weights))
    print('V71_PLAN',settings,flush=True)
    if not a.execute:return
    with writer_lock(a.output.with_name(a.output.name+'.writer.lock')):
        a.output.mkdir(parents=True,exist_ok=True);plan=a.output/'plan.json'
        if plan.exists():
            if not a.resume:raise FileExistsError(plan)
            settings=resume_plan(bank.read_json(plan),settings)
        else:
            if a.resume or any(a.output.iterdir()):raise ValueError('No matching run to resume')
            bank.atomic_json(plan,settings)
        comparison=a.output/'comparison.json'
        result=bank.read_json(comparison) if comparison.exists() else {}
        for rate in a.rates:
            if bank.digest(a.weights)!=settings['weights'] or bank.Bank(a.bank,1).signature()!=settings['bank'] or bank.Bank(a.controls,1).signature()!=settings['controls']:raise ValueError('Inputs changed')
            result[str(rate)]=run_arm(a,data,controls,rate,settings)
            bank.atomic_json(comparison,result)
            if a.device=='cuda':torch.cuda.empty_cache()
        print('V71_COMPLETE',comparison,flush=True)


if __name__=='__main__':
    main()
