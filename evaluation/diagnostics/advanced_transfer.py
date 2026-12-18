"""Compare autonomous completion on new variants of the pilot setup families."""
import argparse
from collections import Counter
from pathlib import Path
import random

import torch

from curriculum import run_curriculum_v6 as bank
from curriculum.external.advanced import certify, geometry, transform, triple, engine
from tetris_ai.model import load_multiplayer_weights


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot', type=Path, required=True)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--models', nargs='+', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--count', type=int, default=56, help='Cases per family')
    p.add_argument('--seed', type=int, default=983170)
    p.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    p.set_defaults(threads=1, backend='native')
    a = p.parse_args()
    if a.output.exists() or a.count < 1:
        p.error('Use a new output and positive count')
    bank.seed_all(a)
    pilot = bank.Bank(a.pilot, 1)
    source = bank.Bank(a.source, 8)
    cfg = bank.read_json(a.pilot/'collection_config.json')
    if source.signature()!=bank.read_json(a.pilot/'advanced.json')['source']:
        raise ValueError('Source mismatch')
    if bank.digest(cfg['teacher']['path'])!=cfg['teacher']['sha256']:
        raise ValueError('Certification teacher mismatch')
    teacher = load_multiplayer_weights(cfg['teacher']['path'],a.device).eval()
    models = {str(m):load_multiplayer_weights(m,a.device).eval() for m in a.models}
    for model in models.values():
        if [model.observation_version,model.recovery_weight]!=cfg['semantics']:
            raise ValueError('Model semantics mismatch')
    seen = {geometry(pilot.get(r)['env']) for r in pilot.refs['train']}
    parents = {m['parent'] for m in pilot.meta if m.get('category')=='donation'}
    donations = [source.get((m['file'],0,False)) for m in source.meta
                 if m['split']=='train' and m.get('external_id') in parents]
    if not donations:
        raise ValueError('No donation parents')
    report = dict(seed=a.seed, weights={str(m):bank.digest(m) for m in a.models},
                  pilot=pilot.signature(), cases=[], totals={})
    for family,goal in [('donation',2), ('triple',3)]:
        totals = {k:Counter() for k in models}
        n = 0
        for i in range(20*a.count):
            seed = a.seed + 100000*goal + i
            rng = random.Random(seed)
            if goal==3:
                env, path, stream = triple(teacher,rng,seed)
                parent = 'TST_L_overhang'
            else:
                r = donations[n%len(donations)]
                env,path,stream = r['env'],r['paths'][0],r['external_known_stream']
                parent = r['external_id']
            rows = (2,4,6,8)[n%4]
            hold = (n//4)%2==1
            example = transform(env,path,stream,rows,rng.choice([1,2,4]),hold,seed)
            if example is None:
                continue
            root,keys,_ = example
            board = geometry(root)
            if board in seen:
                continue
            row = certify(root,keys,goal,teacher,a.device)
            if row is None:
                continue
            seen.add(board)
            scores = {}
            for name,model in models.items():
                ok,end,trace = engine.greedy(root,model,a.device,len(keys),goal_lines=goal)
                scores[name] = dict(success=int(ok), safe=int(ok and engine.safe(end,row['reference'],root)),
                                    first=int(bool(trace) and trace[0]==row['paths'][0][0]))
                totals[name].update(scores[name])
            report['cases'].append(dict(family=family,seed=seed,parent=parent,rows=rows,
                                        hold=hold,key=row['key'],scores=scores))
            n+=1
            if n==a.count:
                break
        if n!=a.count:
            raise ValueError(f'Only certified {n} {family} cases')
        report['totals'][family]=dict(n=n,scores=totals)
        print(family,n,totals,flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    bank.atomic_json(a.output,report)


if __name__=='__main__':
    main()
