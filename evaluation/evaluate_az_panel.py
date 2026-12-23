"""Matched V2/legacy CNN panel, independent seeds, and frozen search ablations."""
import argparse
from pathlib import Path
import json
import torch
from curriculum.distillation.run_dynamic_policy import engine
from curriculum.run_curriculum_v6 import atomic_json
from evaluation.training_panel import training_panel
from rl.run_az import summary
from tetris_ai.az_population import load_entry,match
from tetris_ai.dynamic_policy import load_model
from tetris_ai.rating import digest
from tetris_ai.rules import PROFILES

def roster():
    return [dict(name=x['name'],kind='cnn',path=x['path'],sha256=x['id']) for x in training_panel()]

def panel(a,model,entries,seed,episodes,*,search=False,explore=False):
    games=[]
    for entry in entries:
        other=load_entry(entry,a.device)
        for profile in PROFILES:
            for j in range(episodes):
                for seat in (0,1):
                    policies=(model,other) if seat==0 else (other,model)
                    _,details=match(a,*policies,seed+j,profile,search_seats=(seat,) if search else (),explore=explore)
                    g=details[seat]|dict(opponent=entry['name'])
                    games.append(g)
                    print('PANEL',json.dumps(g),flush=True)
        del other
    return games

def search_args(p):
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--cap',type=int,default=300)
    p.add_argument('--depth',type=int,default=7)
    p.add_argument('--simulations',type=int,default=64)
    p.add_argument('--batch-leaves',type=int,default=8)
    p.add_argument('--cpuct',type=float,default=4.)
    p.add_argument('--widen-k',type=float,default=6.)
    p.add_argument('--widen-alpha',type=float,default=.5)
    p.add_argument('--noise',type=float,default=.05)
    p.add_argument('--noise-alpha',type=float,default=.15)
    p.add_argument('--temperature',type=float,default=1.)
    p.add_argument('--explore-pieces',type=int,default=10)
    p.add_argument('--blind-cnn',action='store_true',help='Mask legacy opponent summaries for diagnostic comparisons')
    p.add_argument('--value-mode',choices=('network','heuristic','zero'),default='network')
    p.add_argument('--value-scale',type=float,default=1.)
    p.add_argument('--value-bias',type=float,default=0.)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    search_args(p)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mode',choices=('greedy','search','explore'),default='greedy')
    p.add_argument('--episodes',type=int,default=2)
    p.add_argument('--seed',type=int,default=10990000)
    p.add_argument('--heuristics-only',action='store_true')
    p.add_argument('--against-az',type=Path,nargs='*',default=[])
    a=p.parse_args()
    if min(a.episodes,a.cap,a.threads)<1:p.error('Positive budgets required')
    torch.set_num_threads(a.threads);engine()
    entries=[dict(name=n,kind='heuristic') for n in ('balanced','aggressive','defensive')]
    if not a.heuristics_only:entries+=roster()
    entries += [dict(name=str(x),path=str(x),kind='az',sha256=digest(x)) for x in a.against_az]
    a.output.mkdir(parents=True,exist_ok=False)
    atomic_json(a.output/'protocol.json',dict(config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items() if k!='against_az'},model_sha256=digest(a.model),opponents=entries))
    model=load_model(a.model,a.device)
    games=panel(a,model,entries,a.seed,a.episodes,search=a.mode!='greedy',explore=a.mode=='explore')
    atomic_json(a.output/'results.json',dict(games=games,summary=summary(games)))

if __name__=='__main__':main()
