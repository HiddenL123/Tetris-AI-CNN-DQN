"""Compare legacy and optimized kernels at identical actual game states.

Both arms use the same native placement enumerator, CNN batch grouping, public
bag, sampled seeds, root width, depth and fixed rollout count. No deadline.
Fail at the first different observation, selected action, tree result or actual
match transition. No training, no checkpoint writes.
"""
import argparse
import copy
import json
import pickle
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from tetris_ai import native_search
from tetris_ai.bag_search import PublicBagTracker
from tetris_ai.mcts_search import choose
from tetris_ai.model import load_multiplayer_weights
from tetris_ai.multiplayer import BattleMatch
from tetris_ai.rules import PROFILES


TIMING={'elapsed_ms','candidate_ms','inference_ms','simulation_ms','cache_ms'}


def compare_entries(a,b):
    if [x[0] for x in a]!=[x[0] for x in b]:raise AssertionError('Candidate order or legality differs')
    for (key,(s,seq)),(_, (other,path)) in zip(a,b):
        if seq!=path:raise AssertionError(f'Movement sequence differs: {key}')
        for i,(x,y) in enumerate(zip(s,other)):
            if x.dtype!=y.dtype or not np.array_equal(x,y):
                raise AssertionError(f'Candidate feature {i} differs: {key}')


def run(args):
    if args.output.exists():raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    native_search.set_backend('native')
    native_search.set_engine('reference')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    model=load_multiplayer_weights(args.model,args.device).eval()
    protocol=dict(vars(args));protocol['output']=str(args.output)
    result=dict(protocol=protocol,complete=False,positions=[],mismatch=None)
    def save():
        temp=args.output.with_suffix(args.output.suffix+'.tmp')
        temp.write_text(json.dumps(result,indent=2))
        temp.replace(args.output)
    try:
        for profile in args.profiles:
            for seed in range(args.seed,args.seed+args.episodes):
                match=BattleMatch(profile=profile,opponent='balanced',seed=seed,max_pieces=args.max_pieces,
                                  recovery_weight=model.recovery_weight,observation_version=model.observation_version)
                tracker=PublicBagTracker(match.player.current_piece,match.player.queue)
                for step in range(args.max_pieces):
                    result['current']=dict(profile=profile,seed=seed,step=step)
                    arms={}
                    # Alternate first arm to reduce systematic timing bias.
                    order=(False,True) if len(result['positions'])%2==0 else (True,False)
                    for native in order:
                        native_search.set_exact_kernels(native)
                        started=time.perf_counter()
                        entries=list(match.get_next_states().items())
                        index,info=choose(match.player,entries,model,tracker,args.device,depth=args.depth,
                            root_width=args.root_width,scenarios=args.scenarios,simulations=args.simulations,
                            batch_size=args.batch_size,seed=seed*1000+step)
                        elapsed=(time.perf_counter()-started)*1000.
                        arms[native]=(entries,index,info,elapsed)
                    a,i,ref,ta=arms[False];b,j,opt,tb=arms[True]
                    compare_entries(a,b)
                    if i!=j:raise AssertionError(f'Selected index differs: {i} vs {j}')
                    different=[k for k in ref if k not in TIMING and ref[k]!=opt[k]]
                    if different:raise AssertionError(f'Search result differs: {different}; scores {ref["scores"]} vs {opt["scores"]}')
                    action,(_,sequence)=a[i]
                    draws=1+int(action[2] and match.player.held_piece==-1)
                    expected,actual=copy.deepcopy(match),copy.deepcopy(match)
                    native_search.set_exact_kernels(False)
                    r=expected.step(action,sequence,mode='realistic')
                    native_search.set_exact_kernels(True)
                    s=actual.step(action,sequence,mode='realistic')
                    if r!=s or pickle.dumps(expected)!=pickle.dumps(actual):
                        raise AssertionError('Actual match transition or RNG state differs')
                    result['positions'].append(dict(profile=profile,seed=seed,step=step,
                        action=str(action),reference_ms=ta,optimized_ms=tb,expanded=ref['expanded'],
                        reference={k:ref[k] for k in TIMING},optimized={k:opt[k] for k in TIMING}))
                    print(f'{profile} {seed} piece {step+1}: identical | {ta:.1f} -> {tb:.1f} ms',flush=True)
                    save()
                    match=actual
                    if s[1]:break
                    tracker.advance(match.player.queue,draws)
        rows=result['positions']
        # First pair includes possible initial library/model warm-up.
        measured=rows[1:] or rows
        result['summary']=dict(positions=len(rows),timed_positions=len(measured),
            reference_ms=statistics.mean(r['reference_ms'] for r in measured),
            optimized_ms=statistics.mean(r['optimized_ms'] for r in measured),
            speedup=sum(r['reference_ms'] for r in measured)/sum(r['optimized_ms'] for r in measured))
        result['complete']=True
        print('EXACT_PARITY',result['summary'],flush=True)
    except Exception as error:
        result['mismatch']=str(error)
        raise
    finally:
        native_search.set_exact_kernels(False)
        save()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default='best_models/opens_recovery_20000/model.pth')
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--output',type=Path,default=Path('logs/mcts-native-parity.json'))
    p.add_argument('--profiles',nargs='+',choices=list(PROFILES),default=list(PROFILES))
    p.add_argument('--seed',type=int,default=76800)
    p.add_argument('--episodes',type=int,default=1)
    p.add_argument('--max-pieces',type=int,default=10)
    p.add_argument('--depth',type=int,default=7)
    p.add_argument('--root-width',type=int,default=4)
    p.add_argument('--scenarios',type=int,default=2)
    p.add_argument('--simulations',type=int,default=4)
    p.add_argument('--batch-size',type=int,default=256)
    a=p.parse_args()
    if min(a.episodes,a.max_pieces,a.depth,a.root_width,a.scenarios,a.simulations)<1 or a.depth>14 or a.batch_size<0:
        p.error('Invalid fixed search budget')
    run(a)


if __name__=='__main__':main()
