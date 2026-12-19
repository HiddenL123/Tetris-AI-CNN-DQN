"""V7 autonomous tactical acquisition: matched, bounded offline simulator experiments."""
import argparse
import copy
import math
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from curriculum import run_curriculum_v6 as bank
from curriculum.comparison import anchor_loss
from curriculum.flexible import accepted, replay, greedy_trace, family_of
from curriculum.guided import compact, forward
from curriculum.legacy import run_curriculum_v5 as engine
from curriculum.legacy.run_curriculum_v4 import tensors
from curriculum.diagnostics.acquisition_metrics import preserve_rng
from tetris_ai.collection_io import writer_lock
from tetris_ai.model import load_multiplayer_weights

WEIGHTS={'opening':35.,'natural':30.,'raised':20.,'donation':5.,'triple':5.,'original':5.}


def split(data, seed, count):
    groups=defaultdict(list)
    meta={m['file']:m for m in data.meta}
    for ref in sorted(data.refs['train']):
        family=meta[ref[0]].get('category')
        if family is None: family=family_of(data.get(ref))
        groups[family].append(ref)
    train={}; dev={}
    for family,refs in sorted(groups.items()):
        random.Random(f'{seed}:{family}:v7').shuffle(refs)
        if len(refs)<=count: raise ValueError('Insufficient roots for '+family)
        train[family]=refs[count:]
        dev[family]=refs[:count]
    if 'opening' not in train: raise ValueError('V7 needs opening roots')
    return train,dev


def attack(start,end):
    return int(end.player.generated-start.player.generated)


def endpoint(start,end,reference,n,horizon):
    if n!=horizon and end.outcome!='loss':
        # A truncated win, cap or draw is not a comparable fixed-horizon failure.
        return None
    return (n==horizon and engine.safe(end,reference,start),attack(start,end))


def preference(outcomes, chosen, target, tolerance, horizon, recovery=False):
    """Compare only replayed outcomes, maximizing known safe attack per first action.

    outcomes: index -> (full safe continuation, generated attack).
    No negative label for an unexplored first action. An inferior observed
    continuation is evidence, not proof that the action has no better future.
    """
    if horizon<1 or not outcomes: return None
    safe=[i for i,(ok,g) in outcomes.items() if ok]
    if not safe: return None
    best=max(safe,key=lambda i:(outcomes[i][1],i==chosen,-i))
    value=outcomes[best][1]
    equivalent=target is None or value+horizon*tolerance+1e-9>=target
    if not equivalent and not recovery: return None
    def inferior(i):
        ok,g=outcomes[i]
        return i!=best and (not ok or g+horizon*tolerance+1e-9<value)
    if chosen in outcomes and inferior(chosen):
        bad=chosen
    else:
        others=[i for i in outcomes if inferior(i)]
        if not others:return None
        bad=min(others,key=lambda i:(outcomes[i][0],outcomes[i][1],i))
    # Do not reward a sub-target action merely for beating an unsafe alternative
    # on a recovery example unless attack improves or safety is actually restored.
    return best,bad,'equivalent' if equivalent and target is not None else 'improvement'


@torch.no_grad()
def search_outcomes(root,entries,model,a,horizon,reference,chosen,rng):
    """Bounded multi-first-action beam. Every returned outcome is a real rollout."""
    q=np.asarray(engine.scores(model,entries,a.device))
    if not np.isfinite(q).all(): raise FloatingPointError('Nonfinite search scores')
    indices=engine.branches(entries,q,a.width,rng)
    # Include actual first move and at least one high immediate attack candidate.
    immediate=max(range(len(entries)),key=lambda i:entries[i][1][0][1][7])
    indices=list(dict.fromkeys([chosen,immediate]+indices))[:a.width+2]
    results={}
    frontier=[]
    def save(first,end,n):
        result=endpoint(root,end,reference,n,horizon)
        if result is not None and (first not in results or result>results[first]): results[first]=result
    def merit(env,e,score):
        h,z=engine.health(env.player)
        return .25*attack(root,env)+float(score)+.06*engine.slot_score(e[1][0])-.025*h-.01*z
    for i in indices:
        end=engine.advance(copy.deepcopy(root),entries[i])
        if horizon==1 or end.outcome: save(i,end,1)
        else: frontier.append((merit(end,entries[i],q[i]),i,end))
    # Keep one continuation per distinct first action first, capped by beam.
    def prune(rows):
        rows.sort(key=lambda x:x[0],reverse=True)
        selected=[]; used=set()
        for x in rows:
            if x[1] not in used:
                selected.append(x); used.add(x[1])
                if len(selected)>=a.beam: return selected
        for x in rows:
            if not any(x is y for y in selected):
                selected.append(x)
                if len(selected)>=a.beam: break
        return selected
    frontier=prune(frontier)
    for depth in range(2,horizon+1):
        nxt=[]
        for _,first,env in frontier:
            es=engine.items(env)
            if not es: continue
            qs=np.asarray(engine.scores(model,es,a.device))
            if not np.isfinite(qs).all():raise FloatingPointError('Nonfinite search scores')
            ix=engine.branches(es,qs,a.width,rng)
            ix=list(dict.fromkeys([max(range(len(es)),key=lambda i:es[i][1][0][1][7])]+ix))[:a.width+1]
            for i in ix:
                end=engine.advance(copy.deepcopy(env),es[i])
                if depth==horizon or end.outcome:save(first,end,depth)
                else:nxt.append((merit(end,es[i],qs[i]),first,end))
        frontier=prune(nxt)
        if not frontier:break
    return results


class Trainer:
    def __init__(self,a,data,controls,champion):
        self.a=a; self.data=data; self.controls=controls
        self.train,self.dev=split(data,a.seed,a.calibration)
        self.horizons={f: min(3,max(data.get(r)['depth'] for r in refs)) for f,refs in self.dev.items()}
        self.maxima={f:max(data.get(r)['depth'] for r in refs) for f,refs in self.dev.items()}
        self.val=bank.choose(data.refs['validation'],a.eval_n,a.seed+1)
        self.anchors=[]; self.audit=[]
        protected={k for m in data.meta if m['split']!='train' for k in m['keys']}
        protected.update(data.get(r)['key'] for rs in self.dev.values() for r in rs)
        refs=list(controls.controls['train'])
        random.Random(a.seed+71).shuffle(refs)
        selected=[]
        for r in refs:
            row=controls.get(r)
            if row['key'] not in protected: selected.append(r)
            if len(selected)>=a.anchor_count+32:break
        if len(selected)<a.anchor_count+32:raise ValueError('Not enough disjoint control roots')
        with torch.no_grad():
            for i,r in enumerate(selected):
                row=controls.get(r); parts=compact(row['states'])
                q=champion(*(torch.as_tensor(x,device=a.device) for x in parts)).flatten().cpu().numpy()
                if not np.isfinite(q).all():raise FloatingPointError('Nonfinite anchor')
                (self.anchors if i<a.anchor_count else self.audit).append((parts,q))
        selected=set(selected)
        # No new dataset collection. Use ordinary train snapshots only, never eval.
        # Conservatively exclude entire overlapping shards, avoiding loading every
        # natural control shard merely to choose a starting reference.
        safe_shards={m['file'] for m in controls.meta if not protected.intersection(m['keys'])}
        self.natural=[r for r in refs if r not in selected and r[0] in safe_shards]
        if not self.natural:raise ValueError('No natural roll-in roots')
        self.rng=random.Random(a.seed+500)
        self.route=random.Random(a.seed+501)
        self.search_rng=random.Random(a.seed+502)
        self.anchor_rng=random.Random(a.seed+503)
        self.replay_rng=random.Random(a.seed+504)
        self.pairs=[]
        self.counts=Counter()
        self.losses=[]

    def state(self):
        return dict(horizons=self.horizons,rng=self.rng.getstate(),route=self.route.getstate(),
                    search_rng=self.search_rng.getstate(),anchor_rng=self.anchor_rng.getstate(),
                    replay_rng=self.replay_rng.getstate(),pairs=self.pairs)

    def restore(self,s):
        self.horizons=s['horizons']
        for k in ('rng','route','search_rng','anchor_rng','replay_rng'):getattr(self,k).setstate(s[k])
        self.pairs=s['pairs']

    @torch.no_grad()
    def example(self,model):
        a=self.a
        families=sorted(list(self.train)+['natural'])
        family=self.rng.choices(families,[WEIGHTS.get(f,5.) for f in families],k=1)[0]
        self.counts[family+'_draws']+=1
        model.eval()
        goal=2; demo=None; teacher_keys=None
        if family=='natural':
            row=self.controls.get(self.rng.choice(self.natural))
            root=row['env']
            # Short on-policy roll-in from a pre-existing ordinary position.
            roll=self.route.randrange(a.rollin+1)
            if roll:
                _,root,_=greedy_trace(root,model,a.device,roll)
            horizon=a.natural_horizon
            if root.outcome:return None
        else:
            row=self.data.get(self.rng.choice(self.train[family]))
            root=row['env']; teacher_keys=tuple(self.route.choice(row['paths']))
            goal=row.get('goal_lines',2)
            teacher,demo=replay(root,teacher_keys)
            # Openings are usually entirely autonomous from the empty board.
            full_probability=.7 if family=='opening' else .25
            horizon=len(teacher_keys) if self.route.random()<full_probability else min(self.horizons[family],len(teacher_keys))
            if horizon<len(teacher_keys):
                root=teacher[len(teacher_keys)-horizon][0]
                teacher_keys=teacher_keys[-horizon:]
        trace,end,named=greedy_trace(root,model,a.device,horizon,goal=goal)
        self.counts[family+'_rollout_positions']+=len(trace)
        self.counts[family+'_generated']+=attack(root,end)
        self.counts[family+'_named']+=int(named)
        if not trace:return None
        if demo is not None:
            ok=accepted(root,demo,end,len(trace),horizon,a.app_tolerance)
            self.counts[family+'_autonomous_success']+=int(ok)
        # Half the time train initiation, otherwise sample actual later states,
        # favoring the first departure from a known path when one exists.
        depth=0
        if len(trace)>1 and self.route.random()>=.5:
            departures=[i for i,(_,es,j) in enumerate(trace) if teacher_keys is not None and es[j][0]!=teacher_keys[i]]
            depth=departures[0] if departures and self.route.random()<.5 else self.route.randrange(1,len(trace))
        state,es,chosen=trace[depth]
        left=horizon-depth
        reference=demo if demo is not None else end
        target=max(0,attack(state,demo)) if demo is not None else None
        offpath=teacher_keys is None or any(trace[i][1][trace[i][2]][0]!=teacher_keys[i] for i in range(depth))
        self.counts['off_path_states']+=int(offpath)
        actual=endpoint(state,end,reference,len(trace)-depth,left)
        if actual is None:
            self.counts['truncated_neutral_rollouts']+=1
            return None
        outcomes={chosen:actual}
        if teacher_keys is not None and not offpath:
            teacher_index=next((i for i,e in enumerate(es) if e[0]==teacher_keys[depth]),None)
            if teacher_index is not None:
                # Exact same prefix; cached teacher continuation is legal here.
                v=endpoint(state,demo,reference,left,left)
                if teacher_index not in outcomes or v>outcomes[teacher_index]:outcomes[teacher_index]=v
        search=search_outcomes(state,es,model,a,left,reference,chosen,self.search_rng)
        for i,v in search.items():
            if i not in outcomes or v>outcomes[i]:outcomes[i]=v
        self.counts['searched_actions']+=len(search)
        result=preference(outcomes,chosen,target,a.app_tolerance,left,recovery=offpath)
        if result is None:return None
        good,bad,kind=result
        self.counts['pairs']+=1; self.counts[family+'_pairs']+=1
        self.counts[kind+'_pairs']+=1
        self.counts['chosen_corrected']+=int(bad==chosen)
        self.counts['pair_attack_gain']+=outcomes[good][1]-outcomes[bad][1]
        # Pair only; other candidate Q-values are not explicitly suppressed.
        gap=max(0,outcomes[good][1]-outcomes[bad][1])/left
        margin=a.margin*max(.25,min(1.,gap/.5))
        return compact([es[good][1][0],es[bad][1][0]]),margin

    def update(self,model,opt,weight):
        with preserve_rng():example=self.example(model)
        if example is not None:
            self.pairs.append(example)
            if len(self.pairs)>self.a.replay_size:self.pairs.pop(0)
        # One paired training decision per attempt; occasionally replay a
        # verified prior comparison, including when search finds no new pair.
        if self.pairs and (example is None or self.replay_rng.random()<.2):
            example=self.replay_rng.choice(self.pairs)
            self.counts['replayed_pairs']+=1
        model.train(); opt.zero_grad(set_to_none=True)
        loss=0.
        if example is not None:
            parts,margin=example
            q=model(*(torch.as_tensor(x,device=self.a.device) for x in parts)).flatten()
            rank=F.relu(margin+q[1]-q[0])
            rank.backward();loss+=float(rank.detach())
        chosen=self.anchor_rng.sample(self.anchors,min(4,len(self.anchors)))
        if weight:
            preserve=torch.stack([anchor_loss(q,torch.as_tensor(s[1],device=self.a.device))
                for q,s in zip(forward(model,chosen,self.a.device),chosen)]).mean()*weight
            preserve.backward();loss+=float(preserve.detach())
        if example is not None or weight:
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            opt.step();self.counts['optimizer_steps']+=1
        self.losses.append(loss)

    @torch.no_grad()
    def evaluate(self,model,refs,horizon=None):
        c=Counter()
        for ref in refs:
            row=self.data.get(ref); keys=row['paths'][0]
            trace,demo=replay(row['env'],keys)
            n=len(keys) if horizon is None else min(horizon,len(keys))
            root=trace[len(keys)-n][0]
            actual,end,named=greedy_trace(root,model,self.a.device,n,goal=row.get('goal_lines',2))
            c['success']+=int(accepted(root,demo,end,len(actual),n,self.a.app_tolerance))
            c['named']+=int(named)
            c['generated']+=attack(root,end);c['sent']+=end.player.sent-root.player.sent
            c['planned']+=n;c['placed']+=len(actual)
        return dict(n=len(refs),success=c['success']/len(refs),named=c['named']/len(refs),
                    generated_app=c['generated']/c['planned'],sent_app=c['sent']/c['planned'],
                    placements=c['placed'],planned_placements=c['planned'])

    @torch.no_grad()
    def report(self,model,step):
        model.eval()
        with preserve_rng():
            families={f:self.evaluate(model,rs) for f,rs in self.dev.items()}
            suffix={f:self.evaluate(model,rs,self.horizons[f]) for f,rs in self.dev.items()}
            validation=self.evaluate(model,self.val)
            agreement=sum(int(q.argmax())==int(np.argmax(s[1]))
                for s in self.audit for q in forward(model,[s],self.a.device))/len(self.audit)
        evaluated=self.horizons.copy()
        for f,r in suffix.items():
            if r['success']>=self.a.threshold:self.horizons[f]=min(self.horizons[f]+1,self.maxima[f])
        result=dict(step=step,loss=sum(self.losses)/len(self.losses) if self.losses else None,
            families=families,suffix=suffix,validation=validation,control_agreement=agreement,
            horizons_evaluated=evaluated,next_horizons=self.horizons.copy(),draws=dict(self.counts),cached_pairs=len(self.pairs))
        self.counts.clear();self.losses.clear()
        return result


def selection(r):
    # Opening autonomy and natural tactical transfer are equally weighted.
    return ((r['families']['opening']['success']+r['validation']['success'])/2,
            r['validation']['generated_app'],r['families']['opening']['generated_app'])


def resume_plan(original,requested):
    """The original experiment identity is immutable; only budget and arm subset may change."""
    def identity(plan):
        return dict(plan,args={k:v for k,v in plan['args'].items()
                               if k not in ('updates','anchor_weights')})
    if identity(original)!=identity(requested):
        raise ValueError('Resume configuration changed (only --updates and an original arm subset may change)')
    if not set(requested['args']['anchor_weights']).issubset(original['args']['anchor_weights']):
        raise ValueError('Resume may only select arms from the original plan')
    if requested['args']['updates']<original['args']['updates']:
        raise ValueError('Cannot reduce the original update budget')
    return original


def run_arm(a,data,controls,weight,settings):
    bank.seed_all(a)
    champion=load_multiplayer_weights(a.weights,a.device).eval()
    semantics=[champion.observation_version,champion.recovery_weight]
    for path in (a.bank,a.controls):
        if bank.read_json(path/'collection_config.json')['semantics']!=semantics:raise ValueError('Observation semantics differ')
    trainer=Trainer(a,data,controls,champion)
    model=champion;opt=torch.optim.Adam(model.parameters(),lr=a.rate)
    folder=a.output/('anchor_'+str(weight).replace('.','p'));folder.mkdir(exist_ok=True)
    state=folder/'training_state.pt'
    settings=dict(settings,anchor_weight=weight)
    start=0;history=[];best=None
    if state.exists():
        if not a.resume:raise FileExistsError(state)
        ck=torch.load(state,map_location='cpu',weights_only=False)
        if ck['settings']!=settings:raise ValueError('Resume configuration changed')
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
        trainer.restore(ck['trainer']);history=ck['history'];start=ck['step'];best=ck['best']
        torch.set_rng_state(ck['torch_rng'])
        if a.device=='cuda':torch.cuda.set_rng_state_all(ck['cuda_rng'])
    elif any(folder.iterdir()):raise FileExistsError('Incomplete arm without resume state')
    if a.updates<start:
        raise ValueError(f'Target {a.updates} is below the saved step {start}')
    if state.exists() and a.updates>start and start>=settings['args']['updates']:
        # Preserve the complete state at the continuation boundary. The original
        # milestone weights already exist; this also retains optimizer and replay.
        archive=folder/f'training_state_update{start}.pt'
        if not archive.exists():
            temporary=archive.with_suffix('.pt.tmp')
            shutil.copy2(state,temporary)
            temporary.replace(archive)
    print('V7_TRAIN_START',weight,dict(step=start,target=a.updates,resume=a.resume),flush=True)
    def report(step):
        nonlocal best
        r=trainer.report(model,step);history.append(r);key=selection(r)
        bank.weight_save(folder/f'model_update{step}.pth',model)
        if best is None or key>tuple(best):
            best=key;bank.weight_save(folder/'model_best.pth',model)
            bank.atomic_json(folder/'selected.json',dict(step=step,key=key))
        bank.atomic_torch(state,dict(settings=settings,step=step,model=model.state_dict(),
            optimizer=opt.state_dict(),trainer=trainer.state(),history=history,best=best,
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if a.device=='cuda' else []))
        bank.atomic_json(folder/'history.json',history)
        print('RESULT',weight,r,flush=True)
    if start==0 and not history:report(0)
    for step in range(start+1,a.updates+1):
        trainer.update(model,opt,weight)
        if step%a.report_every==0 or step==a.updates:report(step)
    bank.weight_save(folder/'model_final.pth',model)
    return history


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank',type=Path,default=Path('datasets/opens-20261217'))
    p.add_argument('--controls',type=Path,default=Path('datasets/natural-v6'))
    p.add_argument('--weights',type=Path,default=Path('best_models/opens_recovery_20000/model.pth'))
    p.add_argument('--output',type=Path,default=Path('logs/opens20k-autonomous-v7'))
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--backend',choices=['native','auto','python'],default='native')
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--seed',type=int,default=75103)
    p.add_argument('--updates',type=int,default=2000,help='Total attempted updates per selected arm; may extend on resume')
    p.add_argument('--report-every',type=int,default=250)
    p.add_argument('--rate',type=float,default=3e-6)
    p.add_argument('--margin',type=float,default=.12)
    p.add_argument('--anchor-weights',type=float,nargs='+',default=[0.,.5,1.],help='Original experiment arms, or a subset on resume')
    p.add_argument('--anchor-count',type=int,default=256)
    p.add_argument('--calibration',type=int,default=20)
    p.add_argument('--eval-n',type=int,default=100)
    p.add_argument('--threshold',type=float,default=.8)
    p.add_argument('--app-tolerance',type=float,default=.05)
    p.add_argument('--natural-horizon',type=int,default=4)
    p.add_argument('--rollin',type=int,default=3)
    p.add_argument('--beam',type=int,default=3)
    p.add_argument('--width',type=int,default=4)
    p.add_argument('--replay-size',type=int,default=256)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if min(a.updates,a.report_every,a.threads,a.anchor_count,a.calibration,a.eval_n,a.beam,a.width,a.natural_horizon,a.replay_size)<1:p.error('Counts must be positive')
    if not 0<a.rate<=3e-6 or not 0<a.threshold<=1 or not 0<=a.app_tolerance or not a.margin>0 or a.rollin<0 or a.natural_horizon>6:p.error('Invalid settings')
    if not all(math.isfinite(w) and w>=0 for w in a.anchor_weights) or len(set(a.anchor_weights))!=len(a.anchor_weights):p.error('Invalid anchor weights')
    data=bank.Bank(a.bank,8);controls=bank.Bank(a.controls,8)
    if bank.read_json(a.bank/'complete.json')['signature']!=data.signature():raise ValueError('Incomplete or changed tactical bank')
    settings=dict(version=2,args={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items() if k not in ('execute','resume')},
        bank=data.signature(),controls=controls.signature(),weights=bank.digest(a.weights))
    print('V7_PLAN',settings,flush=True)
    if not a.execute:return
    with writer_lock(a.output.with_name(a.output.name+'.writer.lock')):
        a.output.mkdir(parents=True,exist_ok=True); plan=a.output/'plan.json'
        if plan.exists():
            if not a.resume:raise ValueError('Use --resume or a new output')
            settings=resume_plan(bank.read_json(plan),settings)
        else:
            if a.resume or any(a.output.iterdir()):raise ValueError('No matching run to resume')
            bank.atomic_json(plan,settings)
        comparison=a.output/'comparison.json'
        result=bank.read_json(comparison) if comparison.exists() else {}
        for weight in a.anchor_weights:
            if bank.digest(a.weights)!=settings['weights'] or bank.Bank(a.bank,1).signature()!=settings['bank'] or bank.Bank(a.controls,1).signature()!=settings['controls']:raise ValueError('Inputs changed')
            result[str(weight)]=run_arm(a,data,controls,weight,settings)
            bank.atomic_json(a.output/'comparison.json',result)
            if a.device=='cuda':torch.cuda.empty_cache()
        print('V7_COMPLETE',a.output/'comparison.json',flush=True)


if __name__=='__main__':
    main()
