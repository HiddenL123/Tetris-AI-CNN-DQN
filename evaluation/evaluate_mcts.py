"""Matched greedy/beam/PUCT gameplay pilot, fixed simulator placement rate."""
import argparse
import statistics
import time
from pathlib import Path
import torch
from tetris_ai import native_search
from tetris_ai.evaluation import evaluate_model,summarize
from tetris_ai.model import load_multiplayer_weights
from tetris_ai.rules import PROFILES
from curriculum.run_curriculum_v6 import atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default='logs/v71-trajectory-rate/lr_1e-05/model_update3000.pth')
    p.add_argument('--output',type=Path,default=Path('logs/mcts-seven-pilot.json'))
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--backend',choices=['native','auto','python'],default='native')
    p.add_argument('--episodes',type=int,default=2)
    p.add_argument('--max-pieces',type=int,default=50)
    p.add_argument('--seed',type=int,default=76300)
    p.add_argument('--profile',choices=['all',*PROFILES],default='balanced')
    p.add_argument('--depth',type=int,default=7)
    p.add_argument('--root-width',type=int,default=4)
    p.add_argument('--scenarios',type=int,default=2)
    p.add_argument('--simulations',type=int,default=4)
    p.add_argument('--width',type=int,default=2)
    p.add_argument('--time-limit-ms',type=float)
    p.add_argument('--batch-size',type=int,default=0,help='MCTS/beam neural batch, 0 serial baseline')
    p.add_argument('--engine',choices=['fast','reference'],help='Override the shared engine profile (default fast)')
    p.add_argument('--mcts-precision',choices=['fp32','fp16'],help='FP16 requires CUDA; default FP32')
    p.add_argument('--movegen',choices=['bfs','bitparallel'],help='Override the engine placement generator')
    p.add_argument('--exact-native',action=argparse.BooleanOptionalAction,default=None,help='Override native candidate geometry and movement replay')
    p.add_argument('--methods',nargs='+',choices=['greedy','beam','mcts'],default=['greedy','beam','mcts'])
    a=p.parse_args()
    if a.output.exists():p.error('Output exists')
    if min(a.episodes,a.max_pieces,a.root_width,a.scenarios,a.simulations,a.width)<1 or not 1<=a.depth<=14:p.error('Invalid counts')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);native_search.set_backend(a.backend)
    if a.engine is not None:native_search.set_engine(a.engine)
    if a.movegen is not None:native_search.set_movegen(a.movegen)
    if a.exact_native is not None:native_search.set_exact_kernels(a.exact_native)
    native_search.configure_v12(precision=a.mcts_precision)
    a.engine_config=native_search.engine_config()
    print('ENGINE',a.engine_config,flush=True)
    model=load_multiplayer_weights(a.model,a.device)
    result=dict(protocol={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},arms={})
    common=dict(depth=a.depth,root_width=a.root_width,scenarios=a.scenarios)
    for method in a.methods:
        options=None if method=='greedy' else dict(common,method=method)
        if method=='beam':options.update(width=a.width,batch_size=a.batch_size)
        if method=='mcts':options.update(simulations=a.simulations,time_limit_ms=a.time_limit_ms,batch_size=a.batch_size)
        started=time.perf_counter()
        games=evaluate_model(model,episodes=a.episodes,seed=a.seed,max_pieces=a.max_pieces,
            profile=a.profile,opponent='balanced',verbose=True,planner=options,opponent_blind=True,measure_search=True)
        pieces=sum(g['pieces'] for g in games)
        timings=sorted(t for g in games for t in g['decision_ms'])
        summary=dict(summarize(games),total_pieces=pieces,
            generated_app=sum(g['generated'] for g in games)/max(1,pieces),
            sent_app=sum(g['sent'] for g in games)/max(1,pieces),
            tsd=sum(g['tsd'] for g in games),tst=sum(g['tst'] for g in games),
            tetris=sum(g['tetris'] for g in games),
            mean_decision_ms=statistics.mean(timings),
            p95_decision_ms=timings[min(len(timings)-1,int(.95*len(timings)))],
            expanded=sum(g.get('planning_expanded',0) for g in games),
            completed_mcts_rounds=sum(g['completed_mcts_rounds'] for g in games))
        result['arms'][method]=dict(summary=summary,games=games,seconds=time.perf_counter()-started)
        atomic_json(a.output,result)
        print('PILOT',method,result['arms'][method]['summary'],flush=True)


if __name__=='__main__':main()
