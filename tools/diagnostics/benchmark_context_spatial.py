"""Matched real replay benchmark, with warmed/interleaved inference controls."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import argparse
import gc
import json
from pathlib import Path
import statistics
import time
import numpy as np
import torch
from tools.diagnostics.verify_context_spatial import champion_sources, tensors
from rl.experiments.run_opponent_pilot import write_json
from tetris_ai.model import build_model,load_multiplayer_weights
from tetris_ai.multiplayer import BattleMatch
from tetris_ai.ddqn_agent import DDQNAgent
from tetris_ai import native_search


def main(integration):
    sources = champion_sources()
    torch.set_num_threads(2);native_search.set_backend('native')
    source=load_multiplayer_weights(sources['primary_10k']);transitions=[];states=[]
    for i,profile in enumerate(('balanced','pressure')):
        env=BattleMatch(profile,'balanced',106100+i,12,recovery_weight=1.,recovery_probability=1.)
        while env.outcome is None:
            entries=list(env.get_next_states().items());candidates=[v[0] for _,v in entries]
            index=int(np.argmax(source.batch_predict(candidates)));action,(state,seq)=entries[index]
            reward,done=env.step(action,seq,mode='realistic')
            following=[] if done else [v[0] for v in env.get_next_states().values()]
            transitions.append((state,following,reward,done,1));states.extend(candidates[:8])
    del source
    paths={'classic_onehot':sources['primary_10k'],
           **{name:integration/'primary_10k'/(name+'.pth') for name in ('residual_onehot','residual_mask','residual_mask_cross')},
           'standalone_onehot':None}
    def construct(name,device):
        return (load_multiplayer_weights(paths[name],device) if paths[name] else
                build_model(4,'context_spatial_v2',dict(encoding='onehot',cross_attention=False)).to(device))
    report=dict(threads=2,transitions=len(transitions),train_batch=32,candidate_batch=256,
                note='Inference128-candidate tensor batches,3 alternating-order passes, GPU warm-up >=0.6s per model. '
                     'Replay timing uses real transitions, fixed matched sampling and uniform priorities between measured steps; not a training experiment.',
                inference={},learning={})
    for device in ('cpu','cuda') if torch.cuda.is_available() else ('cpu',):
        def sync():
            if device=='cuda':torch.cuda.synchronize()
        x=tensors([states[i%len(states)] for i in range(128)],device)
        for repeat in range(3):
            names=list(paths) if repeat%2==0 else list(reversed(paths))
            for name in names:
                model=construct(name,device).eval()
                with torch.inference_mode():
                    deadline=time.perf_counter()+(.6 if device=='cuda' else .05)
                    while time.perf_counter()<deadline:model(*x);sync()
                    if device=='cuda':torch.cuda.reset_peak_memory_stats()
                    times=[]
                    for _ in range(7):
                        start=time.perf_counter();model(*x);sync();times.append(time.perf_counter()-start)
                report['inference'].setdefault(name+'/'+device,[]).append(dict(candidates_per_second=128/statistics.median(times),
                    median_seconds=statistics.median(times),peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else None))
                del model;gc.collect()
                if device=='cuda':torch.cuda.empty_cache()
        for name in paths:
            agent=DDQNAgent(model=construct(name,device),device=device,mem_size=32,replay_start_size=32,candidate_batch_size=256)
            for i in range(32):agent.memory.add(transitions[i%len(transitions)])
            base={k:v.clone() for k,v in agent.model.base.state_dict().items()} if hasattr(agent.model,'base') else None
            np.random.seed(123);agent.train(32);sync()
            if device=='cuda':torch.cuda.reset_peak_memory_stats()
            times=[]
            for _ in range(3):
                agent.memory.priorities.clear();agent.memory.priorities.extend([1.]*32);np.random.seed(123)
                start=time.perf_counter();agent.train(32);sync();times.append(time.perf_counter()-start)
            intact=all(torch.equal(v,base[k]) for k,v in agent.model.base.state_dict().items()) if base is not None else None
            if intact is False:raise AssertionError('Frozen base changed')
            report['learning'][name+'/'+device]=dict(updates_per_second=1/statistics.median(times),
                seconds_per_update=statistics.median(times),peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else None,
                last_loss=agent.last_loss,frozen_base_unchanged=intact)
            del agent,base;gc.collect()
            if device=='cuda':torch.cuda.empty_cache()
            write_json(integration/'matched_benchmark.json',report);print('matched benchmark',name,device,flush=True)
    write_json(integration/'matched_benchmark.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--integration',type=Path,required=True)
    main(p.parse_args().integration.resolve())
