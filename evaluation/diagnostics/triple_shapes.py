"""Matched two-lock triple construction and execution probe. Evaluation only."""
import argparse
import copy
from collections import Counter
from pathlib import Path
import random

import torch
from curriculum import run_curriculum_v6 as bank
from curriculum.external.advanced import engine, geometry, make_root, triple, transform
from evaluation.diagnostics.tsd_height import choose, lifted
from tetris_ai.model import load_multiplayer_weights


def shape_root(model, x, shape, height, seed):
    # The right-facing cavity is fixed. Adjust supports to fit the overhang.
    board = [[int(i != x and not (i == x+1 and y == 1)) for i in range(10)]
             for y in range(3)]
    width = {'L':1,'S':0,'I':3,'T':0}[shape]
    board.insert(0,[int(i==x-2 if shape=='T' else x-width<=i<x) for i in range(10)])
    root = make_root(dict(board=board,stream=shape+'T'),model,seed)
    return lifted(root,height,seed)


def case(model, x, shape, height, seed):
    root = shape_root(model,x,shape,height,seed)
    pos,rot = {'L':((x-2,16),180),'S':((x-2,17),0),'I':((x-3,16),0),'T':((x-2,16),180)}[shape]
    shifted = ((pos[0],pos[1]-height),rot,False)
    pre = copy.deepcopy(root)
    entry = next((e for e in engine.items(pre) if e[0][:3]==shifted),None)
    if entry is None:
        return None
    engine.advance(pre,entry)
    if pre.outcome or not finishes(pre,engine.items(pre)):
        return None
    return root,pre


def finishes(env,entries):
    for e in entries:
        state = e[1][0]
        if int(state[2][3])==1 and int(state[1][8])==3:
            if engine.hit(engine.advance(copy.deepcopy(env),e),3):
                return True
    return False


def score(model,root,pre):
    final = engine.advance(pre,choose(pre,model)[1])
    turn = engine.advance(root,choose(root,model)[1])
    setup = solved = False
    if not turn.outcome:
        entries,best = choose(turn,model)
        setup = finishes(turn,entries)
        solved = engine.hit(engine.advance(turn,best),3)
    assert not solved or setup
    return dict(setup=int(setup),solved=int(solved),given_setup=int(engine.hit(final,3)))


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--training-bank',type=Path,required=True)
    p.add_argument('--paired-sweep',type=Path,help='Require the same column and seed pairs as an earlier sweep')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--per-column',type=int,default=8)
    p.add_argument('--heights',type=int,nargs='+',default=[2,5,8])
    p.add_argument('--shapes',default='LSI',help='Overhang pieces, e.g. LSIT to include the withheld T roof')
    p.add_argument('--device',default='cuda')
    p.set_defaults(backend='native',threads=1,seed=371719)
    a = p.parse_args()
    if not a.shapes or not set(a.shapes)<=set('LSIT') or len(set(a.shapes))!=len(a.shapes):
        p.error('Use distinct shapes from LSIT')
    if not all(1<=h<=12 for h in a.heights) or len(set(a.heights))!=len(a.heights):
        p.error('Use distinct heights from 1 to 12')
    if a.output.exists() or not 1<=a.per_column<=12:
        p.error('Use a new output and 1-12 examples per column')
    bank.seed_all(a)
    model = load_multiplayer_weights(a.model,a.device).eval()
    seen = set()
    varied = bank.read_json(a.training_bank/'advanced.json')['version']>=2
    for m in bank.manifests(a.training_bank):
        if m.get('category')!='triple':
            continue
        if varied:
            file = a.training_bank/m['file']
            if bank.digest(file)!=m['sha256']:
                raise ValueError('Training board hash mismatch')
            r = torch.load(file,map_location='cpu',weights_only=False)['rows'][0]['env']
            seen.add(geometry(r))
            continue
        seed = m['seed']
        env,path,stream = triple(model,random.Random(seed),seed)
        r,_,_ = transform(env,path,stream,m['garbage'],m['packet'],m['first_hold'],seed)
        if bank.geometry_key(r)!=m['keys'][0]:
            raise ValueError('Training board identity mismatch')
        seen.add(geometry(r))
    data = dict(model=bank.digest(a.model),heights=a.heights,pairs=[],totals={})
    schedule = bank.read_json(a.paired_sweep)['pairs'] if a.paired_sweep else None
    for x in range(3,8):
        accepted = 0
        seeds = ([pair['seed'] for pair in schedule if pair['x']==x] if schedule is not None
                 else range(a.seed+100*x,a.seed+100*x+80))
        if schedule is not None and len(seeds)!=a.per_column:
            raise ValueError('Paired sweep has a different number of trials')
        for seed in seeds:
            cases = {(s,h):case(model,x,s,h,seed) for s in a.shapes for h in a.heights}
            if any(pair is None or geometry(pair[0]) in seen for pair in cases.values()):
                continue
            seen.update(geometry(pair[0]) for pair in cases.values())
            scores = {s+str(h):score(model,*pair) for (s,h),pair in cases.items()}
            data['pairs'].append(dict(x=x,seed=seed,scores=scores))
            accepted+=1
            if accepted==a.per_column:
                break
        print('column',x,accepted,flush=True)
        if accepted!=a.per_column:
            raise ValueError('Could not form enough matched pairs')
    if not data['pairs']:
        raise ValueError('No valid paired setups')
    for k in data['pairs'][0]['scores']:
        counts=Counter()
        for pair in data['pairs']:
            counts.update(pair['scores'][k])
        data['totals'][k]=dict(counts)
    print(len(data['pairs']),data['totals'])
    a.output.parent.mkdir(exist_ok=True,parents=True)
    bank.atomic_json(a.output,data)


if __name__=='__main__':
    main()
