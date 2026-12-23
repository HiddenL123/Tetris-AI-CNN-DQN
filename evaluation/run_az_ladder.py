"""Independent V2/DQN ladder: no changes to the production rating database."""
import argparse
from contextlib import closing
from itertools import combinations
import json
from pathlib import Path
import torch

from curriculum.run_curriculum_v6 import atomic_json
from curriculum.distillation.run_dynamic_policy import engine
from evaluation.evaluate_az_panel import roster,search_args
from tetris_ai.az_population import match,load_entry,is_az
from tetris_ai import rating
from tetris_ai.rules import PROFILES

def register(db,e):
    if e['kind']=='heuristic':return f"heuristic_{e['name']}_v1"
    if rating.digest(e['path'])!=e['sha256']:raise ValueError('Changed competitor')
    ident=rating.register(db,e['path'],e['name'])
    if e['kind']=='az':
        with db:db.execute("UPDATE competitors SET kind='az' WHERE id=?",(ident,))
    return ident

def main():
    p=argparse.ArgumentParser(description=__doc__);search_args(p)
    p.set_defaults(cap=1000)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--models',type=Path,nargs='*',default=[])
    p.add_argument('--population',type=Path,help='V2.1 population.json')
    p.add_argument('--group',choices=('last_population','archive','tactical_archive'),default='archive')
    p.add_argument('--seed',type=int,default=14600000)
    p.add_argument('--episodes',type=int,default=2)
    p.add_argument('--heuristics-only',action='store_true')
    p.add_argument('--round-robin',action='store_true')
    p.add_argument('--search',action='store_true',help='Use search on all V2 seats, separate protocol')
    a=p.parse_args()
    if min(a.episodes,a.cap,a.threads)<1:p.error('Positive budgets required')
    entries=[dict(name=f'az_{i}_{x.parent.name}',kind='az',path=str(x),sha256=rating.digest(x)) for i,x in enumerate(a.models)]
    if a.population:
        state=json.loads(a.population.read_text())
        entries += [x['entry'] for x in state[a.group]]
    unique={}
    for e in entries:unique.setdefault(e['sha256'],e)
    entries=list(unique.values())
    if not entries:p.error('Supply V2 model paths or a completed population')
    opponents=[dict(name=n,kind='heuristic') for n in ('balanced','aggressive','defensive')]
    if not a.heuristics_only:opponents+=roster()
    pairs=[(x,y) for x in entries for y in opponents]
    if a.round_robin:pairs.extend(combinations(entries,2))
    a.output.mkdir(parents=True,exist_ok=False)
    atomic_json(a.output/'protocol.json',dict(models=entries,opponents=opponents,
        config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items() if k!='models'},
        note='Separate ratings for this mixed V2 policy and cap protocol; caps/draws omitted from fit.'))
    engine();torch.set_num_threads(a.threads)
    with closing(rating.connect(a.output/'ladder.sqlite3')) as db:
        for x,y in pairs:
            ids=(register(db,x),register(db,y))
            if ids[0]==ids[1]:continue
            first=load_entry(x,a.device);second=load_entry(y,a.device)
            for profile in PROFILES:
                for seed in range(a.seed,a.seed+a.episodes):
                    for swap in (False,True):
                        models=(second,first) if swap else (first,second)
                        pair=ids[::-1] if swap else ids
                        searched=tuple(i for i,m in enumerate(models) if is_az(m)) if a.search else ()
                        _,details=match(a,*models,seed,profile,search_seats=searched)
                        rating.record(db,*pair,profile,seed,details[0]['outcome'],dict(first=details[0],second=details[1]))
                        print('RATED',x['name'],y['name'],profile,seed,swap,details[0]['outcome'],flush=True)
            del first,second
        atomic_json(a.output/'leaderboard.json',rating.fit(db))

if __name__=='__main__':main()
