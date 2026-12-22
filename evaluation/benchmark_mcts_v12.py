"""Matched-state V1.2 search ablation, no training or ladder writes."""
import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from tetris_ai import native_search as native
from tetris_ai.bag_search import PublicBagTracker, blind_states
from tetris_ai.mcts_search import choose, EvaluationCache
from tetris_ai.model import load_multiplayer_weights
from tetris_ai.multiplayer import BattleMatch
from tetris_ai.rules import PROFILES
from curriculum.run_curriculum_v6 import atomic_json

ARMS={
    'v11':((), 'fp32'),
    'paths':(('paths',), 'fp32'),
    'dedup':(('dedup',), 'fp32'),
    'geometry':(('geometry',), 'fp32'),
    'v12':(native.V12_FEATURES, 'fp32'),
    'fp16':(native.V12_FEATURES, 'fp16'),
}
V13_ARMS={
    'qcache':('qcache',),
    'graph':('graph',),
    'persistent':('persistent',),
    'v13':native.V13_FEATURES,
    'v13-no-graph':('qcache','persistent'),
}
NATIVE_ARMS={
    'v13':(False,False),
    'packed':(True,False),
    'arena':(False,True),
    'native':(True,True),
}
FULL_ARMS={
    'native':(False,True),
    'full':(True,True),
    'full-no-graph':(True,False),
    'hybrid-no-graph':(False,False),
}
REROOT_ARMS=('full','reroot','decision')
REROOT_COUNTS=('reroot_matches','reroot_nodes','reroot_inputs','reroot_q_hits',
               'reroot_edges','reroot_visits','retained_nodes','retained_bytes')
TIMES=('candidate_ms','inference_ms','simulation_ms','cache_ms')
COUNTS=('evaluated_candidates','expanded','predictions','cache_hits','root_duplicates',
        'pathless_candidates','geometry_cache_hits','geometry_cache_misses','completed_rollouts',
        'sample_hits','sample_misses','frontier_duplicates','graph_hits','graph_nodes',
        'expansion_hits','expansion_misses','unique_boards','unique_public_states','unique_sampled_states')


def select_arm(name,version=12):
    native.configure_packed(False);native.configure_arena(False);native.configure_full(False);native.configure_reroot(False)
    if version==16:
        if name not in REROOT_ARMS:raise ValueError('Unknown reroot arm')
        native.configure_packed(True);native.configure_arena(True);native.configure_full(True)
        native.configure_v12(native.V12_FEATURES,'fp32');native.configure_v13(native.V13_FEATURES)
        native.configure_reroot(name=='reroot')
    elif version==15:
        full,graph=FULL_ARMS[name]
        native.configure_packed(True);native.configure_arena(True);native.configure_full(full)
        native.configure_v12(native.V12_FEATURES,'fp32')
        native.configure_v13(native.V13_FEATURES if graph else ('qcache','persistent'))
    elif version==14:
        packed,arena=NATIVE_ARMS[name]
        native.configure_packed(packed);native.configure_arena(arena)
        native.configure_v12(native.V12_FEATURES,'fp32');native.configure_v13(native.V13_FEATURES)
    elif name in V13_ARMS:
        native.configure_v12(native.V12_FEATURES,'fp32')
        native.configure_v13(V13_ARMS[name])
    else:
        features,precision=ARMS[name]
        native.configure_v12(features,precision)
        native.configure_v13(())
    native.clear_move_cache();native.clear_geometry_cache()


def equivalent(board,a,b):
    def key(action):
        pos,rot,hold,last=action
        piece=(board.held_piece if board.held_piece!=-1 else board.queue[0]) if hold else board.current_piece
        return hold,piece,native.landing_key(piece,pos,rot,last)
    return key(a)==key(b)


def report(rows,arms,baseline_name='v11',extra_counts=()):
    baseline=[r['arms'][baseline_name] for r in rows]
    base=statistics.mean(r['total_ms'] for r in baseline)
    result={}
    for arm in arms:
        records=[r['arms'][arm] for r in rows]
        lat=sorted(r['total_ms'] for r in records)
        n=len(lat)
        result[arm]=dict(positions=n,mean_ms=statistics.mean(lat),median_ms=statistics.median(lat),
            p95_ms=lat[min(n-1,int(.95*n))],speedup=base/statistics.mean(lat),
            same_action=sum(r['same_action'] for r in records)/n,
            equivalent_action=sum(r['equivalent_action'] for r in records)/n,
            mean_stages={k:statistics.mean(r[k] for r in records) for k in (*TIMES,'root_ms','other_ms')},
            mean_counts={k:statistics.mean(r[k] for r in records) for k in (*COUNTS,*extra_counts)})
    return result


def main(version=12):
    baseline_name='full' if version==16 else 'native' if version==15 else 'v13' if version==14 else 'v12' if version==13 else 'v11'
    choices=list(REROOT_ARMS) if version==16 else list(FULL_ARMS) if version==15 else list(NATIVE_ARMS) if version==14 else ['v12',*V13_ARMS] if version==13 else list(ARMS)
    defaults=list(REROOT_ARMS) if version==16 else ['native','full'] if version==15 else ['v13','packed','native'] if version==14 else ['v12','v13','v13-no-graph'] if version==13 else ['v11','v12','fp16']
    extra_counts=REROOT_COUNTS if version==16 else ()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default='best_models/opens_recovery_20000/model.pth')
    p.add_argument('--output',type=Path,default=Path(f'logs/mcts-v{version}-benchmark.json'))
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--positions',type=int,default=20)
    p.add_argument('--seed',type=int,default=76865)
    p.add_argument('--profile',choices=list(PROFILES),default='balanced')
    p.add_argument('--arms',nargs='+',choices=choices,default=defaults)
    p.add_argument('--session',action='store_true',help='Keep each persistent arm cache across observed placements; otherwise reset every position')
    p.add_argument('--depth',type=int,default=7)
    p.add_argument('--root-width',type=int,default=4)
    p.add_argument('--scenarios',type=int,default=2)
    p.add_argument('--simulations',type=int,default=4)
    p.add_argument('--batch-size',type=int,default=256)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--coverage',action='store_true',help='Measure distinct sampled states, public states and boards (adds profiling overhead)')
    if version==16:p.add_argument('--follow-arm',choices=choices,default='reroot',help='Arm whose action advances the shared trajectory')
    a=p.parse_args()
    original_full=native._full_mode=='1';original_reroot=native._reroot_mode=='1'
    follow=getattr(a,'follow_arm',baseline_name)
    if version==16 and not a.session:p.error('Reroot comparison requires --session')
    if follow not in a.arms:p.error('Follow arm must be included in --arms')
    if a.output.exists() or min(a.positions,a.depth,a.root_width,a.scenarios,a.simulations,a.threads)<1 or a.depth>14 or a.batch_size<0:
        p.error('Invalid counts or output already exists')
    if len(a.arms)!=len(set(a.arms)) or baseline_name not in a.arms:p.error(f'Unique arms including {baseline_name} required')
    if a.device!='cuda' and 'fp16' in a.arms:p.error('FP16 arm requires CUDA')
    native.set_backend('native');native.set_engine('fast')
    torch.set_num_threads(a.threads)
    model=load_multiplayer_weights(a.model,a.device).eval().requires_grad_(False)
    if getattr(model,'algorithm',None)=='ppo':p.error('Expected a DQN checkpoint')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    opts=dict(depth=a.depth,root_width=a.root_width,scenarios=a.scenarios,
              simulations=a.simulations,batch_size=a.batch_size,measure_coverage=a.coverage)
    def new_match(seed):
        env=BattleMatch(a.profile,'balanced',seed=seed,max_pieces=max(a.positions,500),
                        observation_version=model.observation_version,recovery_weight=model.recovery_weight)
        return env,PublicBagTracker(env.player.current_piece,env.player.queue)
    env,tracker=new_match(a.seed)
    session_caches={}
    def arm_cache(arm):
        if a.session and not (version==16 and arm=='decision') and (version>=14 or 'persistent' in V13_ARMS.get(arm,())):
            if arm not in session_caches:session_caches[arm]=EvaluationCache(128)
            return session_caches[arm]
        return None
    rows=[]
    result=dict(complete=False,protocol={**vars(a),'output':str(a.output),'cache_policy':'per-arm frozen session' if a.session else 'clear per arm/position; share within search','baseline':baseline_name},
                engine=native.engine_config(),positions=rows)
    # Warm each precision with a complete unmeasured search. All measured
    # arms start with empty placement/geometry caches and identical live states.
    try:
        with torch.inference_mode():
            for arm in a.arms:
                select_arm(arm,version)
                entries=list(env.get_next_states().items())
                choose(env.player,entries,model,tracker,a.device,seed=a.seed,**opts)
            for i in range(a.positions):
                if env.outcome is not None:
                    env,tracker=new_match(a.seed+i+1);session_caches.clear()
                arms={};actions={}
                # Rotate order to mitigate GPU warm-up and thermal bias.
                order=a.arms[i%len(a.arms):]+a.arms[:i%len(a.arms)]
                for arm in order:
                    select_arm(arm,version)
                    if a.device=='cuda':torch.cuda.synchronize()
                    start=time.perf_counter()
                    entries=list(env.get_next_states().items())
                    root_ms=(time.perf_counter()-start)*1000
                    index,info=choose(env.player,entries,model,tracker,a.device,seed=a.seed*100+i,cache=arm_cache(arm),**opts)
                    if a.device=='cuda':torch.cuda.synchronize()
                    total=(time.perf_counter()-start)*1000
                    action,(_,seq)=entries[index]
                    actions[arm]=(action,seq)
                    arms[arm]=dict(total_ms=total,root_ms=root_ms,
                        other_ms=max(0.,total-root_ms-sum(info[k] for k in TIMES)),
                        selected=str(action),selected_q=info['selected_q'],roots=info['roots'],scores=info['scores'],
                        root_candidates=len(entries),**{k:info[k] for k in (*TIMES,*COUNTS,*extra_counts)})
                reference,sequence=actions[baseline_name]
                for arm in a.arms:
                    action=actions[arm][0]
                    arms[arm].update(same_action=action==reference,equivalent_action=equivalent(env.player,action,reference))
                rows.append(dict(position=i,arms=arms))
                result['summary']=report(rows,a.arms,baseline_name,extra_counts)
                atomic_json(a.output,result)
                print(f"Position {i+1}/{a.positions}: "+' | '.join(f"{arm} {arms[arm]['total_ms']:.1f} ms" for arm in a.arms),flush=True)
                select_arm(follow,version)
                played,witness=actions[follow]
                draws=1+int(played[2] and env.player.held_piece==-1)
                _,done=env.step(played,witness,mode='realistic')
                if not done:tracker.advance(env.player.queue,draws)
        result['complete']=True
        print(json.dumps(result['summary'],indent=2),flush=True)
    finally:
        native.configure_v12(native.V12_FEATURES,'fp32')
        native.configure_v13(native.V13_FEATURES)
        native.configure_packed(True);native.configure_arena(True);native.configure_full(original_full);native.configure_reroot(original_reroot)
        native.clear_move_cache();native.clear_geometry_cache()
        atomic_json(a.output,result)


if __name__=='__main__':main()
