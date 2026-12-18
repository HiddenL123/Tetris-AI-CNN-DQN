"""APP-equivalent complete tactical trajectories. Offline simulator only."""
from collections import Counter, defaultdict
import copy
import random

import numpy as np
import torch
import torch.nn.functional as F

from curriculum.guided import compact, forward
from curriculum.legacy import run_curriculum_v5 as engine
from curriculum.legacy.run_curriculum_v4 import tensors
from curriculum.diagnostics.acquisition_metrics import preserve_rng


def family_of(row):
    return row.get('augmentation',{}).get('category',row.get('external_family','other'))


def positive_loss(q, frozen, mask, margin):
    """Promote certified moves, not directly suppress unknown alternatives."""
    if not mask.any():
        raise ValueError('No certified action')
    if mask.all():
        zero = q.sum()*0
        return zero,zero
    unknown = ~mask
    base = q[unknown].mean()
    fbase = frozen[unknown].mean()
    target = torch.maximum(frozen[mask],frozen[unknown].max()+margin)-fbase
    promotion = F.relu(target-(q[mask]-base.detach())).mean()
    preserve = F.smooth_l1_loss(q[unknown]-base,frozen[unknown]-fbase)
    return promotion,preserve


def depth_weights(n):
    if n<1:
        raise ValueError('Empty trajectory')
    return [1.] if n==1 else [3.]+[2.]*(n-2)+[.25]


def app_equivalent(expected, actual, horizon, tolerance):
    if horizon<1 or tolerance<0:
        raise ValueError('Invalid APP comparison')
    return actual + horizon*tolerance + 1e-9 >= expected


def replay(root, keys):
    """Replay every certified lock; never substitute a different action."""
    env = copy.deepcopy(root)
    trace = []
    for key in keys:
        if env.outcome:
            raise ValueError('Certified path ended before its horizon')
        entries = engine.items(env)
        index = next((i for i,e in enumerate(entries) if e[0]==key),None)
        if index is None:
            raise ValueError('Certified action missing during replay')
        trace.append((copy.deepcopy(env),entries,index))
        engine.advance(env,entries[index])
    return trace,env


@torch.no_grad()
def greedy_trace(root, model, device, horizon, first_key=None, goal=2):
    """One bounded legal continuation; failure is not a negative action label."""
    env = copy.deepcopy(root)
    trace = []
    named = False
    for depth in range(horizon):
        if env.outcome: break
        entries = engine.items(env)
        if not entries: break
        if depth==0 and first_key is not None:
            index = next((i for i,e in enumerate(entries) if e[0]==first_key),None)
            if index is None: break
        else:
            q = np.asarray(engine.scores(model,entries,device))
            if not np.isfinite(q).all(): raise FloatingPointError('Nonfinite rollout')
            index = int(q.argmax())
        trace.append((copy.deepcopy(env),entries,index))
        engine.advance(env,entries[index])
        named |= bool(engine.hit(env,goal))
    return trace,env,named


def accepted(root, demo_end, end, length, horizon, tolerance):
    expected = demo_end.player.generated-root.player.generated
    actual = end.player.generated-root.player.generated
    return (length==horizon and app_equivalent(expected,actual,horizon,tolerance)
            and engine.safe(end,demo_end,root))


class Flexible:
    """Family-balanced sampling adapted using a fixed calibration subset."""
    head = None

    def __init__(self,a,dataset,refs,model):
        from curriculum.run_curriculum_v6 import Bank, choose, read_json
        if read_json(a.bank/'complete.json')['signature']!=dataset.signature():
            raise ValueError('Incomplete or changed bank')
        self.dataset = dataset
        self.frozen = copy.deepcopy(model).eval().requires_grad_(False)
        controls = Bank(a.guided_controls,2)
        if read_json(a.guided_controls/'collection_config.json')['semantics']!=[model.observation_version,model.recovery_weight]:
            raise ValueError('Control semantics mismatch')
        held = {key for m in dataset.meta if m['split']!='train' for key in m['keys']}
        self.anchors = []
        with torch.no_grad():
            for ref in choose(controls.controls['train'],a.anchor_count,a.seed+71):
                row = controls.get(ref)
                if row['key'] in held:
                    raise ValueError('Evaluation leak in anchors')
                parts = compact(row['states'])
                target = self.frozen(*(torch.as_tensor(x,device=a.device) for x in parts)).flatten().cpu().numpy()
                if not np.isfinite(target).all(): raise FloatingPointError('Nonfinite anchor')
                self.anchors.append((parts,target))
        print('FROZEN_TARGETS',len(self.anchors),flush=True)
        groups = defaultdict(list)
        # Prefer manifest family metadata to loading every shard.
        meta = {m['file']:m for m in dataset.meta}
        for ref in sorted(refs):
            family = meta[ref[0]].get('category')
            if family is None: family = family_of(dataset.get(ref))
            groups[family].append(ref)
        self.groups = {}
        self.calibration = {}
        for family,rows in sorted(groups.items()):
            random.Random(f'{a.seed}:{family}:flex').shuffle(rows)
            n = min(a.flex_calibration,max(1,len(rows)//5))
            if len(rows)<=n:
                raise ValueError('Need multiple roots in each family: '+family)
            self.calibration[family] = rows[:n]
            self.groups[family] = rows[n:]
        self.weights = {k:1. for k in self.groups}
        self.draws = Counter()
        self.losses = []
        self.settings = dict(version=1,mode='app_flexible',controls=controls.signature(),
            anchors=a.anchor_count,anchor_weight=a.anchor_weight,
            app_tolerance=a.app_tolerance,flex_probes=a.flex_probes,
            flex_calibration=a.flex_calibration,unknown_weight=a.unknown_weight,
            counts={k:len(v) for k,v in self.groups.items()},
            calibration={k:[list(x) for x in v] for k,v in self.calibration.items()})
        print('FLEX_FAMILIES',self.settings['counts'],flush=True)

    def adapt(self,report):
        self.weights = {k:.25+(1.-v['app_safe_success'])
                        for k,v in report['families'].items()}

    def restore_report(self,history):
        if history and 'flexible' in history[-1]:
            self.adapt(history[-1]['flexible'])

    @torch.no_grad()
    def evaluate_refs(self,model,a,refs):
        counts = Counter()
        for ref in refs:
            row = self.dataset.get(ref)
            root = row['env']
            path = row['paths'][0]
            _,demo = replay(root,path)
            trace,end,named = greedy_trace(root,model,a.device,len(path),goal=row.get('goal_lines',2))
            counts['app_safe_success']+=int(accepted(root,demo,end,len(trace),len(path),a.app_tolerance))
            counts['named_spin_success']+=int(named)
            counts['first_known']+=int(bool(trace) and trace[0][2] in row['nodes'][0]['valid'])
            counts['expected_attack']+=demo.player.generated-root.player.generated
            counts['actual_attack']+=end.player.generated-root.player.generated
            counts['actual_sent']+=end.player.sent-root.player.sent
            counts['horizon']+=len(path)
            counts['placements']+=len(trace)
        n=len(refs)
        return dict(n=n,app_safe_success=counts['app_safe_success']/n,
            named_spin_success=counts['named_spin_success']/n,
            first_known=counts['first_known']/n,
            expected_app=counts['expected_attack']/counts['horizon'],
            actual_app=counts['actual_attack']/counts['horizon'],
            actual_sent_app=counts['actual_sent']/max(1,counts['placements']),
            placements=counts['placements'],planned_placements=counts['horizon'])

    @torch.no_grad()
    def report(self,model,a,controls,validation):
        """Calibration guides sampling; natural validation is not sampled."""
        old = model.training
        model.eval()
        try:
            with preserve_rng():
                families = {k:self.evaluate_refs(model,a,v) for k,v in self.calibration.items()}
                independent = self.evaluate_refs(model,a,validation)
                agree=[]; mse=[]
                for ref in controls:
                    row=self.dataset.get(ref)
                    x=tensors(row['states'],a.device)
                    q=model(*x).flatten(); f=self.frozen(*x).flatten()
                    agree.append(float(q.argmax()==f.argmax()))
                    mse.append(float(((q-q.mean())-(f-f.mean())).square().mean()))
        finally:
            model.train(old)
        result=dict(families=families,validation=independent,
            champion_control_agreement=sum(agree)/len(agree) if agree else None,
            champion_control_centered_mse=sum(mse)/len(mse) if mse else None)
        self.adapt(result)
        result['next_family_weights']=dict(self.weights)
        return result

    def update(self,model,rng,a):
        family = rng.choices(list(self.weights),weights=list(self.weights.values()),k=1)[0]
        row = self.dataset.get(rng.choice(self.groups[family]))
        root = row['env']
        keys = rng.choice(row['paths'])
        horizon = len(keys)
        # The reference attack stays fixed even after accepting another route.
        with preserve_rng(), torch.no_grad():
            trace,demo_end = replay(root,keys)
        expected = demo_end.player.generated-root.player.generated
        final = demo_end
        weights = depth_weights(horizon)
        total_weight = sum(weights)
        probes = 0
        promotion_sum=unknown_sum=0.
        for depth in range(horizon):
            env,entries,index = trace[depth]
            inputs = tensors([e[1][0] for e in entries],a.device)
            q = model(*inputs).flatten()
            with torch.no_grad():
                frozen = self.frozen(*inputs).flatten()
            if not torch.isfinite(q).all() or not torch.isfinite(frozen).all():
                raise FloatingPointError('Nonfinite tactical scores')
            best = int(q.detach().argmax())
            mask = torch.zeros(len(entries),dtype=torch.bool,device=a.device)
            mask[index]=True
            prefix=family+'_depth_'+str(depth)
            self.draws[prefix+'_attempts']+=1
            if best==index:
                self.draws['active_path_choices']+=1
            elif probes<a.flex_probes:
                probes+=1
                self.draws['alternative_probes']+=1
                old=model.training
                try:
                    model.eval()
                    with preserve_rng(),torch.no_grad():
                        alternative,end,_ = greedy_trace(env,model,a.device,horizon-depth,entries[best][0],
                                                         row.get('goal_lines',2))
                    if accepted(root,demo_end,end,depth+len(alternative),horizon,a.app_tolerance):
                        mask[best]=True
                        trace=trace[:depth]+alternative
                        final=end
                        self.draws['alternative_accepted']+=1
                        self.draws[family+'_alternative_accepted']+=1
                    else:
                        self.draws['alternative_not_certified']+=1
                finally:
                    model.train(old)
            if mask[best]:
                self.draws[prefix+'_known']+=1
            else:
                self.draws['teacher_forced_corrections']+=1
            promotion,unknown=positive_loss(q,frozen,mask,a.margin)
            weight=weights[depth]/total_weight
            ((promotion+a.unknown_weight*unknown)*weight).backward()
            promotion_sum+=float(promotion.detach())*weight
            unknown_sum+=float(unknown.detach())*weight
        anchors=rng.sample(self.anchors,4)
        scores=forward(model,anchors,a.device)
        preserve=torch.stack([F.smooth_l1_loss(q-q.mean(),t-t.mean())
                      for q,s in zip(scores,anchors)
                      for t in [torch.as_tensor(s[1],device=a.device)]]).mean()
        (a.anchor_weight*preserve).backward()
        self.draws['trajectories']+=1
        self.draws['trajectory_positions']+=horizon
        self.draws[family+'_trajectories']+=1
        self.draws['expected_attack']+=int(expected)
        self.draws['accepted_path_attack']+=int(final.player.generated-root.player.generated)
        self.losses.append((promotion_sum,unknown_sum,float(preserve.detach())))
        return promotion_sum+a.unknown_weight*unknown_sum+a.anchor_weight*float(preserve.detach())

    def metrics(self):
        result=dict(draws=dict(self.draws))
        if self.losses:
            result.update(zip(('promotion','unknown_centered_loss','anchor_centered_loss'),
                              np.asarray(self.losses).mean(0).tolist()))
        self.losses.clear()
        self.draws.clear()
        return result
