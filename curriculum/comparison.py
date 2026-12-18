"""Matched A/B/C tactical comparison: stable ranking, APP alternatives, suffix progression."""
from collections import Counter
import random

import numpy as np
import torch
import torch.nn.functional as F

from curriculum.flexible import Flexible, accepted, replay, greedy_trace
from curriculum.guided import forward
from curriculum.legacy.run_curriculum_v4 import tensors
from curriculum.diagnostics.acquisition_metrics import preserve_rng


def ranking(q, mask, margin):
    if not mask.any():
        raise ValueError('Empty positive set')
    if mask.all():
        return q.sum()*0
    return F.relu(margin+q[~mask].max()-q[mask].max())


def anchor_loss(q, target):
    # Do not invent a margin larger than the champion actually had.
    best=int(target.argmax())
    mask=torch.ones_like(q,dtype=torch.bool)
    mask[best]=False
    center=F.smooth_l1_loss(q-q.mean(),target-target.mean())
    if not mask.any():
        return center
    gap=(target[best]-target[mask].max()).clamp(0,.03)
    return center+.2*F.relu(gap+q[mask].max()-q[best])


def suffix_weights(n):
    if n<1: raise ValueError('Empty suffix')
    return [1.] if n==1 else [2.]+[1.]*(n-1)


class Comparison(Flexible):
    """Same split, evaluation, anchors and base objective in all three arms."""
    def __init__(self,a,dataset,refs,model):
        super().__init__(a,dataset,refs,model)
        self.arm=a.comparison_arm
        self.horizon=1
        self.alternatives={}
        self.settings.update(mode='app_comparison',arm=self.arm,version=2,
            suffix_threshold=a.suffix_threshold, suffix_family_floor=a.suffix_family_floor,
            alternative_limit=4, preference_weight=.2, prep_weight=2.)
        self.max_horizon=max(dataset.get(ref)['depth'] for group in self.groups.values() for ref in group)
        self.settings['max_horizon']=self.max_horizon

    def adapt(self,report):
        # No adaptive family weighting: isolate certification and progression.
        self.weights={k:1. for k in self.groups}

    def restore_report(self,history):
        self.adapt({})

    def extra_state(self):
        return dict(horizon=self.horizon,alternatives=self.alternatives)

    def restore_state(self,state):
        self.horizon=state['horizon']
        self.alternatives=state['alternatives']

    @torch.no_grad()
    def suffix_report(self,model,a):
        from curriculum.legacy import run_curriculum_v5 as engine
        result={}
        for family,refs in self.calibration.items():
            wins=0
            for ref in refs:
                row=self.dataset.get(ref)
                keys=row['paths'][0]
                trace,demo=replay(row['env'],keys)
                n=min(self.horizon,len(keys))
                root=trace[len(keys)-n][0]
                actual,end,_=greedy_trace(root,model,a.device,n,goal=row.get('goal_lines',2))
                wins+=int(accepted(root,demo,end,len(actual),n,a.app_tolerance))
            result[family]=wins/len(refs)
        return result

    def report(self,model,a,controls,validation):
        result=super().report(model,a,controls,validation)
        result['arm']=self.arm
        result['cached_alternatives']=sum(map(len,self.alternatives.values()))
        if self.arm=='C':
            old=model.training
            model.eval()
            try:
                with preserve_rng():
                    rates=self.suffix_report(model,a)
            finally:
                model.train(old)
            result['suffix_horizon_evaluated']=self.horizon
            result['suffix_family_success']=rates
            mean=sum(rates.values())/len(rates)
            if (mean>=a.suffix_threshold and min(rates.values())>=a.suffix_family_floor
                    and self.horizon<self.max_horizon):
                self.horizon+=1
            result['next_suffix_horizon']=self.horizon
        return result

    def update(self,model,rng,a):
        family=rng.choice(sorted(self.groups))
        ref=rng.choice(self.groups[family])
        row=self.dataset.get(ref)
        root=row['env']
        original=tuple(row['paths'][0])
        horizon=len(original)
        cache=self.alternatives.get(ref,[])
        # Separate route RNG so the common family/root/anchor stream stays matched.
        route_rng=random.Random(rng.getrandbits(64))
        with preserve_rng(),torch.no_grad():
            original_trace,demo=replay(root,original)
            keys=tuple(route_rng.choice([original]+cache))
            trace=original_trace if keys==original else replay(root,keys)[0]
        n=horizon
        if self.arm=='C':
            n=min(self.horizon,horizon)
            # Keep a quarter of updates on a shorter suffix after progression.
            if n>1 and route_rng.random()<.25: n=route_rng.randint(1,n-1)
            # A shortened task starts on the original certified prefix.
            if n<horizon:
                keys=original
                trace=original_trace
        start=horizon-n
        weights=suffix_weights(n)
        probes=0
        rank_sum=0.
        self.draws['trajectories']+=1
        self.draws['trajectory_positions']+=n
        self.draws[family+'_trajectories']+=1
        self.draws['suffix_'+str(n)]+=1
        for depth in range(start,horizon):
            env,entries,index=trace[depth]
            q=model(*tensors([e[1][0] for e in entries],a.device)).flatten()
            if not torch.isfinite(q).all(): raise FloatingPointError('Nonfinite scores')
            mask=torch.zeros(len(entries),dtype=torch.bool,device=a.device)
            mask[index]=True
            # Previously verified paths are positive alternatives at shared prefixes.
            choices={e[0]:i for i,e in enumerate(entries)}
            routes={}
            for candidate in [original]+cache:
                if candidate[:depth]==keys[:depth] and candidate[depth] in choices:
                    i=choices[candidate[depth]]
                    mask[i]=True
                    routes[i]=candidate
            best=int(q.detach().argmax())
            if best!=index and best in routes:
                keys=routes[best]
                with preserve_rng(),torch.no_grad(): trace,_=replay(root,keys)
            elif best!=index and self.arm!='A' and probes<a.flex_probes:
                probes+=1
                self.draws['alternative_probes']+=1
                old=model.training
                model.eval()
                try:
                    with preserve_rng(),torch.no_grad():
                        alternative,end,_=greedy_trace(env,model,a.device,horizon-depth,
                            entries[best][0],row.get('goal_lines',2))
                    # Same original full horizon/reference even after a route switch.
                    valid=accepted(root,demo,end,depth+len(alternative),horizon,a.app_tolerance)
                    if valid:
                        mask[best]=True
                        keys=keys[:depth]+tuple(es[i][0] for _,es,i in alternative)
                        trace=trace[:depth]+alternative
                        if keys!=original and keys not in cache:
                            cache=(cache+[keys])[-4:]
                            self.alternatives[ref]=cache
                        self.draws['alternative_accepted']+=1
                    else:
                        self.draws['alternative_not_certified']+=1
                finally:
                    model.train(old)
            prefix=family+'_depth_'+str(depth)
            self.draws[prefix+'_attempts']+=1
            self.draws[prefix+'_known']+=int(mask[best])
            self.draws['teacher_forced_corrections']+=int(not mask[best])
            loss=ranking(q,mask,a.margin)
            weight=weights[depth-start]/sum(weights)
            (weight*loss).backward()
            rank_sum+=weight*float(loss.detach())
        anchors=rng.sample(self.anchors,4)
        scores=forward(model,anchors,a.device)
        preserve=torch.stack([anchor_loss(q,torch.as_tensor(s[1],device=a.device))
                              for q,s in zip(scores,anchors)]).mean()
        (a.anchor_weight*preserve).backward()
        self.losses.append((rank_sum,float(preserve.detach())))
        return rank_sum+a.anchor_weight*float(preserve.detach())

    def metrics(self):
        result=dict(draws=dict(self.draws))
        if self.losses:
            result.update(zip(('ranking','anchor_loss'),np.asarray(self.losses).mean(0).tolist()))
        self.draws.clear()
        self.losses.clear()
        return result
