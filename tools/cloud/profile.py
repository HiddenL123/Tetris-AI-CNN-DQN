"""Frozen Guide50 throughput comparison; never trains, promotes or rewrites source."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import hashlib
import json
import multiprocessing
from pathlib import Path
import time

from .common import atomic_json

_model=_guide=_args=None


def initialize(population,device,batch):
    global _model,_guide,_args
    import torch
    from curriculum.distillation.run_dynamic_policy import engine
    from rl.pbt.run_az_ranked_pbt import parse_args
    from tetris_ai.az_population import load_entry
    from tetris_ai.az_guidance import ChampionGuide
    from tetris_ai.portable_paths import normalize_paths
    from .bundle import resume_arguments
    state=normalize_paths(json.loads(Path(population).read_text()))
    _args=parse_args(resume_arguments(state))
    _args.device=device;_args.batch_leaves=batch
    torch.set_num_threads(_args.threads);engine()
    _model=load_entry(state['archive'][0]['entry'],device)
    _guide=ChampionGuide(_args.guide_champion,device,_args.guide_temperature) if _args.guide_champion else None
    _args.guide=_guide


def frozen_game(task):
    seed,cap,seat=task
    from tetris_ai.az_population import match
    a=copy.copy(_args);a.cap=cap
    policies=(_model,'balanced') if seat==0 else ('balanced',_model)
    start=time.perf_counter()
    rows,details=match(a,*policies,seed,'balanced',search_seats=(seat,),record_seats=(seat,))
    digest=hashlib.sha256()
    for row in rows:
        digest.update(row['board'].tobytes());digest.update(row['visits'].tobytes())
        digest.update(str(row['chosen']).encode())
    import torch
    return dict(seconds=time.perf_counter()-start,game=details[seat],trajectory_sha256=digest.hexdigest(),
        peak_cuda_bytes=torch.cuda.max_memory_allocated() if a.device=='cuda' else 0)


def replay_profile(population):
    from tetris_ai.portable_paths import normalize_paths
    from tetris_ai.replay_cache import ReplayCache
    from rl.pbt.run_az_ranked_pbt import read_replay
    s=normalize_paths(json.loads(Path(population).read_text()))
    records=[x for chunk in s['members'][0]['replay'] for x in chunk][:8]
    timings=[]
    for mb in (0,256):
        cache=ReplayCache(mb)
        passes=[]
        for _ in range(2):
            start=time.perf_counter()
            pools=read_replay(records,True,cache=cache)
            passes.append(time.perf_counter()-start)
        timings.append(dict(cache_mb=mb,pass_seconds=passes,positions=sum(map(len,pools.values())),cache_bytes=cache.bytes))
    return timings


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--population',type=Path,default=Path('logs/az-v21-pbt-guide50/population.json'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--workers',type=int,nargs='+',default=[1,2])
    p.add_argument('--batch-leaves',type=int,nargs='+',default=[8])
    p.add_argument('--games',type=int,default=2)
    p.add_argument('--cap',type=int,default=8)
    p.add_argument('--replay-only',action='store_true')
    a=p.parse_args()
    if min(*a.workers,*a.batch_leaves,a.games,a.cap)<1:p.error('Positive work budgets required')
    if a.output.exists():p.error('Use a new output file')
    result=dict(replay=replay_profile(a.population),collection=[],note='Frozen diagnostic; no strength or GPU scaling claim from CPU timings.')
    if not a.replay_only:
        for batch in a.batch_leaves:
            for workers in a.workers:
                start=time.perf_counter()
                tasks=[(16400000+i//2,a.cap,i%2) for i in range(a.games)]
                with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'),
                    initializer=initialize,initargs=(str(a.population),a.device,batch)) as pool:
                    games=list(pool.map(frozen_game,tasks))
                elapsed=time.perf_counter()-start
                result['collection'].append(dict(workers=workers,batch_leaves=batch,wall_seconds=elapsed,
                    games=games,pieces_per_second=sum(x['game']['pieces'] for x in games)/elapsed))
                atomic_json(a.output,result)
    atomic_json(a.output,result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
