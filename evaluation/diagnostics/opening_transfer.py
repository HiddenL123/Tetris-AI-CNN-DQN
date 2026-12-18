"""Unassisted six-lock TSDs from empty boards on held-out first bags."""
import argparse
from collections import Counter
from pathlib import Path
import random

import torch
from curriculum import run_curriculum_v6 as bank
from curriculum.external.advanced import certify, engine, make_root
from curriculum.external.openings import queue_split
from tetris_ai.model import load_multiplayer_weights


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank',type=Path,required=True)
    p.add_argument('--models',type=Path,nargs='+',required=True)
    p.add_argument('--count',type=int,default=80)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.set_defaults(seed=321719,threads=1,backend='native')
    a = p.parse_args()
    if a.output.exists() or a.count<1:
        p.error('Use a new output and positive count')
    bank.seed_all(a)
    cfg = bank.read_json(a.bank/'advanced.json')
    queues,_,test = queue_split(cfg['seed'])
    if cfg['held_out_queues']!=test:
        raise ValueError('Holdout split changed')
    used = {m['stream'] for m in bank.manifests(a.bank) if m.get('category')=='opening'}
    if not used or set(test)&used:
        raise ValueError('Missing or overlapping opening data')
    teacher = bank.read_json(a.bank/'collection_config.json')['teacher']
    if bank.digest(teacher['path'])!=teacher['sha256']:
        raise ValueError('Teacher mismatch')
    teacher = load_multiplayer_weights(teacher['path'],a.device).eval()
    models = {str(m):load_multiplayer_weights(m,a.device).eval() for m in a.models}
    rng = random.Random(a.seed)
    rng.shuffle(test)
    totals = {k:Counter() for k in models}
    result = dict(seed=a.seed,weights={str(m):bank.digest(m) for m in a.models},cases=[],totals=totals)
    for i,stream in enumerate(test):
        root = make_root(dict(board=[[0]*10],stream=stream),teacher,a.seed+i)
        row = None
        for path in queues[stream]:
            row = certify(root,path,2,teacher,a.device)
            if row is not None:
                break
        if row is None:
            continue
        case = dict(queue=stream,seed=a.seed+i,scores={})
        for name,model in models.items():
            ok,end,trace = engine.greedy(root,model,a.device,6)
            # Any successful sequence counts, even if it departs from the demo.
            scores = dict(solved=int(ok),safe=int(ok and engine.safe(end,row['reference'],root)),
                          demonstrated_first=int(trace[0]==row['paths'][0][0]))
            case['scores'][name]=scores
            totals[name].update(scores)
        result['cases'].append(case)
        if len(result['cases'])==a.count:
            break
    if len(result['cases'])!=a.count:
        raise ValueError('Insufficient certified opening holdouts')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    bank.atomic_json(a.output,result)
    print(a.count,totals)


if __name__=='__main__':
    main()
