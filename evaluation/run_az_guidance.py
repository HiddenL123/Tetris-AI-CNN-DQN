"""Frozen root-only DQN guidance experiment, with matched fresh-root controls."""
import argparse
import copy
import json
from pathlib import Path
import torch
from curriculum.distillation.run_dynamic_policy import engine
from curriculum.run_curriculum_v6 import atomic_json
from evaluation.evaluate_az_panel import panel,search_args,roster
from rl.run_az import summary
from tetris_ai.az_guidance import ChampionGuide
from tetris_ai.dynamic_policy import load_model
from tetris_ai.rating import digest
from tetris_ai.collection_io import writer_lock

ARMS=(('control',0.,0.),('control-temp025',0.,.25),
      ('guide10',.10,0.),('guide25',.25,0.),
      ('guide50',.50,0.),('guide25-temp025',.25,.25))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    search_args(p)
    p.add_argument('--model',required=True,type=Path)
    p.add_argument('--champion',required=True,type=Path)
    p.add_argument('--guide-temperature',type=float,default=.15)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--episodes',type=int,default=2)
    p.add_argument('--seed',type=int,default=10990000)
    p.add_argument('--full-panel',action='store_true')
    p.add_argument('--arms',nargs='+',choices=[x[0] for x in ARMS])
    a=p.parse_args()
    if min(a.episodes,a.cap,a.threads,a.simulations,a.depth)<1:p.error('Positive budgets required')
    torch.set_num_threads(a.threads);engine()
    entries=[dict(name=n,kind='heuristic') for n in ('balanced','aggressive','defensive')]
    if a.full_panel:entries+=roster()
    a.output.mkdir(parents=True,exist_ok=True)
    config={k:str(v.resolve()) if isinstance(v,Path) else v for k,v in vars(a).items() if k not in ('arms','output','noise','temperature','explore_pieces')}
    protocol=dict(config=config,az_sha256=digest(a.model),champion_sha256=digest(a.champion),
        opponents=entries,arms=[list(x) for x in ARMS],fresh_root=True,noise=0.,explore_pieces=10,
        note='All arms disable reroot cache reuse to isolate root guidance under ABI 9; internal AZ priors and values unchanged.')
    with writer_lock(a.output/'writer.lock'):
        path=a.output/'protocol.json'
        if path.exists():
            if json.loads(path.read_text())!=protocol:raise ValueError('Benchmark protocol changed; use new output directory')
        else:atomic_json(path,protocol)
        model=load_model(a.model,a.device)
        guide=ChampionGuide(a.champion,a.device,a.guide_temperature)
        result={}
        expected=len(entries)*3*a.episodes*2
        for name,weight,temp in ARMS:
            folder=a.output/name;target=folder/'results.json'
            if target.exists():
                data=json.loads(target.read_text())
                if data.get('protocol')!=protocol or data.get('arm')!=[name,weight,temp] or len(data.get('games',[]))!=expected:
                    raise ValueError('Incomplete or incompatible results: '+str(target))
                result[name]=data['summary']
                continue
            if a.arms and name not in a.arms:continue
            folder.mkdir(exist_ok=True)
            args=copy.copy(a)
            args.guide=guide;args.guide_weight=weight;args.fresh_root=True
            args.noise=0.;args.temperature=temp;args.explore_pieces=10
            print('ARM',name,'weight',weight,'temperature',temp,flush=True)
            games=panel(args,model,entries,a.seed,a.episodes,search=True,explore=bool(temp))
            stats=summary(games)
            if weight:
                for key in ('guide_disagreement','guide_overrides_both'):
                    vals=[g[key] for g in games if g.get(key) is not None]
                    stats[key]=sum(vals)/len(vals) if vals else None
            atomic_json(target,dict(protocol=protocol,arm=[name,weight,temp],games=games,summary=stats))
            result[name]=stats
            atomic_json(a.output/'summary.json',result)
            print('RESULT',name,json.dumps(stats),flush=True)
        atomic_json(a.output/'summary.json',result)

if __name__=='__main__':main()
