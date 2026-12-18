"""Natural TSD probe with engine-certified mirror augmentation of training sources only."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import argparse
import copy
import hashlib
import json
import random
from pathlib import Path

import curriculum.legacy.run_curriculum_v5 as v5


def indexed_nodes(row):
    """Reconstruct depth labels; verify saved candidate order and valid indices."""
    from curriculum.legacy.run_curriculum_v4 import fingerprint
    result=[]
    def visit(env, paths, depth):
        groups={}
        for p in paths:
            if p: groups.setdefault(p[0], []).append(p[1:])
        if not groups: return
        es=v5.items(env); by={e[0]:i for i,e in enumerate(es)}
        if not all(k in by for k in groups): raise RuntimeError('Bank path no longer legal')
        node=dict(states=[e[1][0] for e in es],valid=[by[k] for k in groups])
        saved=row['nodes'][len(result)]
        if fingerprint(node)!=fingerprint(saved) or set(node['valid'])!=set(saved['valid']):
            raise RuntimeError('Bank replay differs from saved observations or labels')
        result.append((depth,saved))
        for k,tails in groups.items():
            child=v5.advance(copy.deepcopy(env),es[by[k]])
            if any(not t for t in tails) and not v5.hit(child): raise RuntimeError('Bank terminal certification failed')
            if any(t for t in tails): visit(child,tails,depth+1)
    visit(copy.deepcopy(row['env']),row['paths'],1)
    if len(result)!=len(row['nodes']): raise RuntimeError('Bank node count mismatch')
    return result


def node_stats(model, indexed, device):
    from curriculum.legacy.run_curriculum_v4 import node_metrics
    accum={}
    for nodes in indexed:
        for depth,node in nodes:
            correct,gap=node_metrics(model.batch_predict(node['states'],device),node['valid'])
            d=accum.setdefault(depth,[0,0,[]]); d[0]+=1; d[1]+=correct
            if gap is not None: d[2].append(gap)
    return {str(k):dict(n=n,accuracy=c/n,mean_gap=sum(g)/len(g) if g else None) for k,(n,c,g) in sorted(accum.items())}


def prefix_stats(model, rows, device):
    """Follow greedy moves only while they match a discovered path; unknown is not impossible."""
    counts={}
    for row in rows:
        env=copy.deepcopy(row['env']); paths=row['paths']
        for depth in range(1,row['depth']+1):
            d=counts.setdefault(depth,[0,0]); d[0]+=1
            es=v5.items(env)
            if not es or env.outcome: break
            q=v5.scores(model,es,device); entry=es[max(range(len(es)),key=q.__getitem__)]
            paths=[p[1:] for p in paths if p and p[0]==entry[0]]
            if not paths: break
            d[1]+=1; v5.advance(env,entry)
            if v5.hit(env): break
    return {str(k):dict(reached=n,matched=c,conditional_accuracy=c/n) for k,(n,c) in sorted(counts.items())}


def run(a):
    import numpy as np
    import torch
    from tetris_ai import native_search
    from tetris_ai.model import load_multiplayer_weights
    from rl.run_train import save_weights
    from curriculum.legacy.run_curriculum_v3 import write
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.set_num_threads(a.threads)
    native_search.set_backend(a.backend)
    if a.output.exists(): raise FileExistsError(a.output)
    # Contains pickled engine instances. Never load untrusted banks.
    bank=torch.load(a.bank,map_location='cpu',weights_only=False)
    train,test=bank['train'],bank['test']
    if not train or not test: raise ValueError('Empty bank split')
    if {r['key'] for r in train}&{r['key'] for r in test}: raise ValueError('Train/test overlap')
    model=load_multiplayer_weights(a.weights,a.device)
    for r in train+test:
        b=r['env'].player
        if b.observation_version!=model.observation_version or b.recovery_weight!=model.recovery_weight:
            raise ValueError('Bank/model observation semantics differ')
    original_train=list(train)
    from curriculum.diagnostics.run_spatial_probe import mirror_root_and_paths, certified
    from curriculum.legacy.run_curriculum_v4 import fingerprint
    seen={fingerprint(r['nodes'][0]) for r in train+test}
    mirrors=[]; test_mirrors=[]; rejected={}
    for name, rows, target in [('train',train,mirrors),('test',test,test_mirrors)]:
        for row in rows:
            root,paths=mirror_root_and_paths(row)
            found=certified(root,paths,model,a.device)
            if found is None:
                rejected[name]=rejected.get(name,0)+1; continue
            fp=fingerprint(found['nodes'][0])
            if fp in seen: continue
            seen.add(fp); target.append(found)
    if not mirrors or not test_mirrors: raise RuntimeError('Empty certified mirror split')
    print('MIRROR_CERTIFIED',len(mirrors),len(test_mirrors),'rejected',rejected,flush=True)
    train=original_train+mirrors
    train_index=[indexed_nodes(r) for r in train]; test_index=[indexed_nodes(r) for r in test]
    original_index=train_index[:len(original_train)]
    mirror_index=train_index[len(original_train):]
    test_mirror_index=[indexed_nodes(r) for r in test_mirrors]
    a.output.mkdir(parents=True)
    write(a.output/'config.json',{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()} | {'bank_sha256':hashlib.sha256(a.bank.read_bytes()).hexdigest(),'train_n':len(train),'test_n':len(test),'original_train_n':len(original_train),'train_mirror_n':len(mirrors),'test_mirror_n':len(test_mirrors),'mirror_rejected':rejected})
    print('BANK_REUSED',len(train),len(test),'nodes',sum(map(len,train_index)),sum(map(len,test_index)),flush=True)
    opt=torch.optim.Adam(model.parameters(),lr=a.rate); rng=random.Random(a.seed+500)
    history=[]; window=[]; best=None
    def report(step):
        nonlocal best
        model.eval()
        rec=dict(step=step,loss=sum(window)/len(window) if window else None)
        window.clear()
        for name,rows,index in [('train',train,train_index),('heldout',test,test_index),('train_original',original_train,original_index),('train_mirror',mirrors,mirror_index),('heldout_mirror',test_mirrors,test_mirror_index)]:
            rec['natural_'+name]=v5.natural_score(model,rows,a.device)
            rec['nodes_'+name]=node_stats(model,index,a.device)
            rec['prefix_'+name]=prefix_stats(model,rows,a.device)
        if bank.get('control_test'): rec['controls']=v5.control_score(model,bank['control_test'],a.device)
        history.append(rec); write(a.output/'history.json',history); print('RESULT',json.dumps(rec),flush=True)
        save_weights(a.output/f'model_update{step}.pth',model)
        tr=rec['natural_train']; key=(tr['success'],tr['safe_success'],tr['known_first'])
        if best is None or key>best:
            best=key; save_weights(a.output/'model_best_train.pth',model); write(a.output/'selected_train.json',dict(step=step,key=key))
        model.train()
    report(0)
    for step in range(1,a.updates+1):
        opt.zero_grad(set_to_none=True); total=0.
        for _ in range(a.batch):
            nodes=rng.choice(train_index)
            # Same root-heavy sampling as V5; isolate objectives, not sampling.
            _,node=nodes[0] if rng.random()<.5 else rng.choice(nodes)
            loss=v5.loss_node(model,node,a.device,a.margin)/a.batch
            loss.backward(); total+=loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); window.append(total)
        if step%a.report_every==0 or step==a.updates: report(step)
    save_weights(a.output/'model_final.pth',model)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank',type=Path,default=Path('logs/curriculum-v5-probe500/natural_bank.pt'))
    p.add_argument('--weights',type=Path,default=Path('best_models/curriculum_v3_10000/model.pth'))
    p.add_argument('--output',type=Path,required=True)
    for name,value in [('updates',2000),('report-every',100),('batch',8),('threads',4),('seed',75101)]: p.add_argument('--'+name,type=int,default=value)
    p.add_argument('--rate',type=float,default=1e-5); p.add_argument('--margin',type=float,default=.12)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda'); p.add_argument('--backend',choices=('native','auto','python'),default='native')
    a=p.parse_args()
    if min(a.updates,a.report_every,a.batch,a.threads)<=0 or not 0<a.rate<1 or a.margin<=0: p.error('Invalid configuration')
    run(a)

if __name__=='__main__': main()
