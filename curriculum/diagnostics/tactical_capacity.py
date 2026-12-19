"""Small, matched offline diagnosis of tactical acquisition versus capacity."""
import argparse
import copy
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from curriculum import run_curriculum_v6 as bank
from curriculum.comparison import ranking, anchor_loss, suffix_weights
from curriculum.flexible import accepted, replay, greedy_trace, family_of
from curriculum.guided import compact, pack_trajectories, forward
from curriculum.legacy import run_curriculum_v5 as engine
from curriculum.legacy.run_curriculum_v4 import tensors
from curriculum.diagnostics.acquisition_metrics import preserve_rng
from curriculum.external.openings import reflected
from evaluation.diagnostics.tsd_height import lifted
from tetris_ai.context_spatial import ContextSpatialV2
from tetris_ai.model import load_multiplayer_weights
from rl.run_train import save_weights


class Expanded(nn.Module):
    """Extra spatial capacity, initially exactly the parent's Q function."""
    def __init__(self, parent, width=96):
        super().__init__()
        self.parent = parent
        self.extra = ContextSpatialV2(parent.scalar_feature_dim,
            parent.observation_version, parent.recovery_weight,
            width=width, compression=16, encoding='mask', cross_attention=True)
        del self.extra.optimizer
        nn.init.zeros_(self.extra.q.weight)
        nn.init.zeros_(self.extra.q.bias)
        self.observation_version = parent.observation_version
        self.recovery_weight = parent.recovery_weight

    def forward(self, *inputs):
        return self.parent(*inputs) + self.extra(*inputs)

    @torch.no_grad()
    def batch_predict(self, states_action, device='cpu'):
        return self(*tensors(states_action,device)).flatten().cpu().tolist()


def split_roots(data, seed, n, held):
    groups=defaultdict(list)
    meta={m['file']:m for m in data.meta}
    for ref in sorted(data.refs['train']):
        family=meta[ref[0]].get('category')
        groups[family if family is not None else family_of(data.get(ref))].append(ref)
    train=[]; test=[]
    for family,refs in sorted(groups.items()):
        random.Random(f'{seed}:{family}').shuffle(refs)
        if len(refs)<n+held:
            raise ValueError('Not enough roots for '+family)
        train.extend((family,r) for r in refs[:n])
        test.extend((family,r) for r in refs[n:n+held])
    return train,test


def legal_variant(root, keys, goal):
    """Certify locks and the intended terminal spin, without model filtering."""
    try:
        _,end=replay(root,keys)
    except ValueError:
        return None
    if not engine.hit(end,goal) or not engine.safe(end,end,root):
        return None
    return end


def make_case(family,row):
    root=row['env']; keys=tuple(row['paths'][0])
    _,end=replay(root,keys)
    return (family,root,keys,end,row.get('goal_lines',2))


def variant_cases(rows, champion, a):
    """Paired legal variants, never optimize on these. Reflection rebuilds context."""
    out={'mirror':[], 'lift':[]}; seen=set()
    for family,row in rows:
        root=row['env']; keys=tuple(row['paths'][0]); goal=row.get('goal_lines',2)
        seen.add(bank.geometry_key(root))
    for idx,(family,row) in enumerate(rows):
        root=row['env']; keys=tuple(row['paths'][0]); goal=row.get('goal_lines',2)
        seed=a.seed+10000+idx
        stream=row.get('external_known_stream','')
        variants=[]
        if len(out['mirror'])<a.variants and len(stream)>=len(keys) and not any(k[2] for k in keys) and root.player.held_piece==-1:
            try:
                new,path,_=reflected(root,keys,stream,champion,seed)
                variants.append(('mirror',new,path))
            except ValueError:
                pass
        if len(out['lift'])<a.variants:
            try:
                new=lifted(root,2,seed)
                if new is not None:
                    path=[((x,y-2),*rest) for (x,y),*rest in keys]
                    variants.append(('lift',new,path))
            except ValueError:
                pass
        for label,new,path in variants:
            key=bank.geometry_key(new)
            if key in seen: continue
            end=legal_variant(new,path,goal)
            if end is None: continue
            seen.add(key)
            out[label].append((family,new,tuple(path),end,goal))
        if all(len(v)>=a.variants for v in out.values()): break
    return out


@torch.no_grad()
def lookahead_action(root, model, device, depth, width):
    """Bounded beam using leaf Q, not sums of overlapping Q predictions."""
    beam=[(0.,0,None,root)]
    for _ in range(depth):
        next_beam=[]
        for _,_,first,env in beam:
            if env.outcome: continue
            es=engine.items(env)
            if not es: continue
            q=np.asarray(engine.scores(model,es,device))
            if not np.isfinite(q).all(): raise FloatingPointError('Nonfinite beam scores')
            for i in np.argsort(-q,kind='stable')[:width]:
                new=copy.deepcopy(env)
                engine.advance(new,es[int(i)])
                if new.outcome: continue
                next_beam.append((float(q[i]),new.player.generated-root.player.generated,
                                  es[int(i)][0] if first is None else first,new))
        if not next_beam: break
        beam=sorted(next_beam,key=lambda x:x[:2],reverse=True)[:width]
    return beam[0][2]


@torch.no_grad()
def beam_rollout(root,model,a,horizon,goal):
    env=copy.deepcopy(root); named=False; n=0
    for i in range(horizon):
        if env.outcome: break
        es=engine.items(env)
        if not es: break
        key=lookahead_action(env,model,a.device,min(a.lookahead,horizon-i),a.beam)
        match=next((e for e in es if e[0]==key),None)
        if match is None:
            q=engine.scores(model,es,a.device)
            match=es[max(range(len(es)),key=q.__getitem__)]
        engine.advance(env,match); n+=1
        named |= bool(engine.hit(env,goal))
    return n,env,named


@torch.no_grad()
def evaluate(model,cases,a,search=False):
    counts=defaultdict(lambda:[0,0,0,0,0,0])
    model.eval()
    with preserve_rng():
        for family,root,keys,demo,goal in cases:
            if search:
                n,end,named=beam_rollout(root,model,a,len(keys),goal)
            else:
                trace,end,named=greedy_trace(root,model,a.device,len(keys),goal=goal)
                n=len(trace)
            ok=int(accepted(root,demo,end,n,len(keys),a.app_tolerance))
            values=[1,ok,int(named),end.player.generated-root.player.generated,
                    end.player.sent-root.player.sent,len(keys)]
            for name in (family,'all'):
                for i,v in enumerate(values): counts[name][i]+=v
    return {k:dict(n=n,success=s/n,named=t/n,generated_app=g/h,sent_app=sent/h)
            for k,(n,s,t,g,sent,h) in counts.items()}


def agreement(model,anchors,a):
    if not anchors:return None
    model.eval()
    with torch.no_grad():
        return sum(int(q.argmax())==int(np.argmax(s[1]))
                   for s in anchors for q in forward(model,[s],a.device))/len(anchors)


def train_arm(name,champion,packed,sets,anchors,audit,a):
    model=copy.deepcopy(champion)
    if name=='expanded':
        torch.manual_seed(a.seed+101)
        model=Expanded(model,a.width).to(a.device)
    model.requires_grad_(True)
    opt=torch.optim.Adam(model.parameters(),lr=a.rate)
    weight=a.anchor_weight if name=='anchored' else 0.
    rng=random.Random(a.seed+55)
    arng=random.Random(a.seed+56)
    history=[]; start=time.perf_counter()
    folder=a.output/name; folder.mkdir()
    loss_sum=0.; observed=0
    def report(step):
        nonlocal loss_sum,observed
        rec=dict(step=step,loss=loss_sum/max(1,observed),elapsed_s=time.perf_counter()-start,
            params=sum(p.numel() for p in model.parameters()),
            **{k:evaluate(model,v,a) for k,v in sets.items()},
            anchor_agreement=agreement(model,audit,a))
        history.append(rec)
        bank.atomic_json(folder/'history.json',history)
        print('RESULT',name,step, {k:v.get('all') for k,v in rec.items() if isinstance(v,dict)},flush=True)
        if name=='expanded':
            bank.atomic_torch(folder/'diagnostic_state.pt',dict(state_dict=model.state_dict(),width=a.width,
                parent_sha256=bank.digest(a.weights),step=step))
        else:
            save_weights(folder/'model_latest.pth',model)
        loss_sum=0.; observed=0
    report(0)
    for step in range(1,a.updates+1):
        model.train(); opt.zero_grad(set_to_none=True)
        route=rng.choice(rng.choice(packed))
        weights=suffix_weights(len(route)); total=sum(weights)
        for sample,w in zip(route,weights):
            q=forward(model,[sample],a.device)[0]
            mask=torch.as_tensor(sample[1],device=a.device)
            loss=ranking(q,mask,a.margin)*w/total
            loss.backward(); loss_sum+=float(loss.detach())
        chosen=arng.sample(anchors,min(4,len(anchors)))
        if weight and chosen:
            loss=weight*torch.stack([anchor_loss(q,torch.as_tensor(s[1],device=a.device))
                for q,s in zip(forward(model,chosen,a.device),chosen)]).mean()
            loss.backward(); loss_sum+=float(loss.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        opt.step(); observed+=1
        if step%a.report_every==0 or step==a.updates: report(step)
    return history,model


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank',type=Path,default=Path('datasets/opens-20261217'))
    p.add_argument('--controls',type=Path,default=Path('datasets/natural-v6'))
    p.add_argument('--weights',type=Path,default=Path('best_models/opens_recovery_20000/model.pth'))
    p.add_argument('--output',type=Path,default=Path('logs/tactical-diagnostics'))
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--backend',default='native'); p.add_argument('--threads',type=int,default=1)
    p.add_argument('--seed',type=int,default=75102)
    p.add_argument('--per-family',type=int,default=20)
    p.add_argument('--held-per-family',type=int,default=10)
    p.add_argument('--variants',type=int,default=20)
    p.add_argument('--natural-count',type=int,default=40)
    p.add_argument('--anchor-count',type=int,default=256)
    p.add_argument('--anchor-weight',type=float,default=5.)
    p.add_argument('--updates',type=int,default=600)
    p.add_argument('--report-every',type=int,default=300)
    p.add_argument('--rate',type=float,default=3e-6)
    p.add_argument('--margin',type=float,default=.12)
    p.add_argument('--app-tolerance',type=float,default=.05)
    p.add_argument('--width',type=int,default=96)
    p.add_argument('--lookahead',type=int,default=3)
    p.add_argument('--beam',type=int,default=2)
    p.add_argument('--search-count',type=int,default=20)
    p.add_argument('--arms',nargs='+',choices=['anchored','free','expanded'],default=['anchored','free','expanded'])
    a=p.parse_args()
    if min(a.per_family,a.held_per_family,a.updates,a.report_every,a.anchor_count,a.lookahead,a.beam,a.threads)<1:
        p.error('Counts must be positive')
    if min(a.variants,a.natural_count,a.search_count)<0 or a.rate<=0 or a.anchor_weight<0:
        p.error('Invalid diagnostic settings')
    if len(set(a.arms))!=len(a.arms):p.error('Duplicate arms')
    bank.seed_all(a)
    data=bank.Bank(a.bank,8)
    if bank.read_json(a.bank/'complete.json')['signature']!=data.signature():
        raise ValueError('Bank is incomplete or changed')
    champion=load_multiplayer_weights(a.weights,a.device).eval()
    train,held=split_roots(data,a.seed,a.per_family,a.held_per_family)
    train_rows=[(f,data.get(r)) for f,r in train]
    sets={'seen':[make_case(f,row) for f,row in train_rows],
          'held':[make_case(f,data.get(r)) for f,r in held]}
    sets.update(variant_cases(train_rows,champion,a))
    if a.natural_count:
        refs=bank.choose(data.refs['validation'],min(a.natural_count,len(data.refs['validation'])),a.seed)
        sets['natural']=[make_case('natural',data.get(r)) for r in refs]
    packed=[pack_trajectories(row) for _,row in train_rows]
    control=bank.Bank(a.controls,2)
    if bank.read_json(a.controls/'collection_config.json')['semantics']!=[champion.observation_version,champion.recovery_weight]:
        raise ValueError('Control semantics mismatch')
    anchors=[]
    audit=[]
    refs=bank.choose(control.controls['train'],a.anchor_count+32,a.seed+71)
    held_keys={data.get(r)['key'] for _,r in train+held}
    held_keys.update(key for m in data.meta if m['split']!='train' for key in m['keys'])
    with torch.no_grad():
        for i,ref in enumerate(refs):
            row=control.get(ref)
            if row['key'] in held_keys: raise ValueError('Control overlaps tactical roots')
            parts=compact(row['states'])
            q=champion(*(torch.as_tensor(x,device=a.device) for x in parts)).flatten().cpu().numpy()
            (anchors if i<a.anchor_count else audit).append((parts,q))
    a.output.mkdir(parents=True,exist_ok=False)
    manifest=dict(args={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
        bank=data.signature(),weights_sha256=bank.digest(a.weights),train=train,held=held,
        sizes={k:len(v) for k,v in sets.items()},anchor_refs=refs[:a.anchor_count],audit_refs=refs[a.anchor_count:],
        variant_keys={k:[bank.geometry_key(c[1]) for c in v] for k,v in sets.items() if k in ('mirror','lift')})
    bank.atomic_json(a.output/'manifest.json',manifest)
    print('DIAGNOSTIC_SET',manifest['sizes'],flush=True)
    result={}
    search_pool=sets.get('natural') or sets['held']
    search_cases=random.Random(a.seed+12).sample(search_pool,min(a.search_count,len(search_pool)))
    def search_report(model):
        start=time.perf_counter()
        greedy=evaluate(model,search_cases,a)
        beam=evaluate(model,search_cases,a,search=True)
        return dict(greedy=greedy,beam=beam,elapsed_s=time.perf_counter()-start)
    result['champion_search']=search_report(champion)
    bank.atomic_json(a.output/'diagnostics.json',result)
    for name in a.arms:
        history,model=train_arm(name,champion,packed,sets,anchors,audit,a)
        result[name]=dict(history=history,search=search_report(model))
        bank.atomic_json(a.output/'diagnostics.json',result)
        del model
        if a.device=='cuda':torch.cuda.empty_cache()
    print('DIAGNOSTICS_COMPLETE',a.output,flush=True)


if __name__=='__main__':
    main()
