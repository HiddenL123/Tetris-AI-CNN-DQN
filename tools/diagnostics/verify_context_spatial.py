"""Bounded real-champion parity, inference benchmark and integration smoke report."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import argparse
import copy
import contextlib
import hashlib
import io
import json
from pathlib import Path
import statistics
import time
import numpy as np
import torch
from rl.experiments.run_opponent_pilot import ROOT,write_json
from tools.models.migrate_context_spatial import migrate
from tetris_ai.model import build_model, load_multiplayer_weights, candidate_tensors as tensors
from tetris_ai.multiplayer import BattleMatch
from tetris_ai import native_search
from tools.diagnostics.classic_reference import ClassicOnehot

SOURCES = {
    'primary_10k': ROOT / 'best_models/ranked_primary10k/model.pth',
    'secondary_5k': ROOT / 'best_models/ranked_secondary5k/model.pth',
}


def champion_sources():
    """Use the archived copies of the original two pilot checkpoints."""
    manifest = json.loads((ROOT / 'best_models/manifest.json').read_text(encoding='utf-8-sig'))
    for path in SOURCES.values():
        name = path.parent.name
        entry = manifest[name]['files']['weights']
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError(f'Archive hash mismatch for {name}')
    return SOURCES.copy()


VARIANTS={
    'residual_onehot':dict(encoding='onehot',cross_attention=False),
    'residual_mask':dict(encoding='mask',cross_attention=False),
    'residual_mask_cross':dict(encoding='mask',cross_attention=True),
}


def benchmark(model,states,device):
    model=model.to(device).eval();results=[]
    for size in (1,32,128,256):
        batch=tensors([states[i%len(states)] for i in range(size)],device)
        def sync():
            if device=='cuda':torch.cuda.synchronize()
        with torch.inference_mode():
            for _ in range(2):model(*batch)
            sync()
            if device=='cuda':torch.cuda.reset_peak_memory_stats()
            times=[]
            for _ in range(5):
                start=time.perf_counter();model(*batch);sync();times.append(time.perf_counter()-start)
        results.append(dict(batch=size,median_seconds=statistics.median(times),
            candidates_per_second=size/statistics.median(times),min_seconds=min(times),max_seconds=max(times),
            peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else None))
    return results


def main(out):
    sources = champion_sources()
    out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);native_search.set_backend('native')
    report=dict(status='running',threads=2,parity={},benchmarks={},smokes={},source_hashes={},
        gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        scope='Bounded correctness/performance tests; no playing-strength conclusion. Throughput excludes process startup;12-placement smokes are noisy.')
    write_json(out/'report.json',report)
    try:
        all_states=[];migrations={}
        for label,path in sources.items():
            source_hash=hashlib.sha256(path.read_bytes()).hexdigest();report['source_hashes'][label]=dict(path=str(path),sha256=source_hash)
            original=load_multiplayer_weights(path,'cpu')
            reference=ClassicOnehot(original.scalar_feature_dim,original.observation_version,original.recovery_weight).eval()
            reference.load_state_dict(original.state_dict())
            panels=[]
            with torch.inference_mode():
                for i,profile in enumerate(('balanced','combo','pressure')):
                    env=BattleMatch(profile,'balanced',seed=106000+i,max_pieces=12,recovery_weight=1.,recovery_probability=1.)
                    for _ in range(8):
                        entries=list(env.get_next_states().items());states=[v[0] for _,v in entries];panels.append(states)
                        scores=original.batch_predict(states,'cpu');action,(_,seq)=entries[int(np.argmax(scores))]
                        _,done=env.step(action,seq,mode='realistic')
                        if done:break
            max_ref=0.
            for states in panels:
                x=tensors(states,'cpu')
                with torch.no_grad():a=original(*x);b=reference(*x)
                torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-6)
                if a.argmax()!=b.argmax():raise AssertionError('Legacy reconstruction changed action')
                max_ref=max(max_ref,(a-b).abs().max().item())
            migrations[label]={}
            for name,config in VARIANTS.items():
                destination=out/label/(name+'.pth');migrate(path,destination,config,seed=42)
                migrations[label][name]=destination
                for device in ('cpu','cuda') if torch.cuda.is_available() else ('cpu',):
                    residual=load_multiplayer_weights(destination,device);baseline=original.to(device)
                    maximum=0.;disagreements=0;count=0
                    with torch.inference_mode():
                        for states in panels:
                            x=tensors(states,device);a=baseline(*x);b=residual(*x)
                            torch.testing.assert_close(a,b,rtol=0,atol=0)
                            maximum=max(maximum,(a-b).abs().max().item());disagreements+=int(a.argmax()!=b.argmax());count+=len(states)
                    if disagreements:raise AssertionError('Residual initialization changed actions')
                    report['parity'][label+'/'+name+'/'+device]=dict(positions=len(panels),candidates=count,
                        max_abs_error=maximum,action_disagreements=disagreements,reference_max_abs_error=max_ref)
                    del residual;original=original.cpu()
                    if device=='cuda':torch.cuda.empty_cache()
            all_states.extend(panels[0]);write_json(out/'report.json',report)
        # Benchmark only one model on GPU at a time; both champions were verified above.
        weights={'classic_onehot':sources['primary_10k'],**migrations['primary_10k']}
        for device in ('cpu','cuda') if torch.cuda.is_available() else ('cpu',):
            for name,path in weights.items():
                model=load_multiplayer_weights(path,device)
                report['benchmarks'][name+'/'+device]=dict(parameters=sum(p.numel() for p in model.parameters()),
                    trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                    timings=benchmark(model,all_states,device))
                del model
                if device=='cuda':torch.cuda.empty_cache()
                write_json(out/'report.json',report);print('benchmarked',name,device,flush=True)
            model=build_model(4,'context_spatial_v2',dict(encoding='onehot',cross_attention=False)).to(device)
            report['benchmarks']['standalone_onehot/'+device]=dict(parameters=sum(p.numel() for p in model.parameters()),
                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),timings=benchmark(model,all_states,device))
            del model
            if device=='cuda':torch.cuda.empty_cache()
        from rl.run_train import train,parser
        from tetris_ai.evaluation import evaluate_model
        device='cuda' if torch.cuda.is_available() else 'cpu'
        smoke_weights={label+'_'+name:path for label,paths in migrations.items() for name,path in paths.items()}
        smoke_weights['classic_control']=sources['primary_10k']
        for name,path in smoke_weights.items():
            folder=out/'smokes'/name;folder.mkdir(parents=True)
            args=parser().parse_args(['--init-weights',str(path),'--init-epsilon','.05','--learning-rate','3e-6',
                '--output',str(folder),'--steps','12','--warmup','2','--batch-size','2','--train-every','1',
                '--memory','16','--device',device,'--threads','2','--self-play-every','0','--self-play-probability','0',
                '--eval-every','0','--save-every','0','--max-pieces','6','--teacher-probability','0','--seed','106050'])
            if device=='cuda':torch.cuda.reset_peak_memory_stats()
            started=time.perf_counter()
            with (folder/'smoke_stdout.log').open('w') as f,contextlib.redirect_stdout(f):train(args)
            elapsed=time.perf_counter()-started
            peak=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else None
            model=load_multiplayer_weights(folder/'model_final.pth',device)
            games=evaluate_model(model,episodes=2,seed=106050,max_pieces=10,profile='balanced',opponent='balanced',verbose=False)
            write_json(folder/'evaluation.json',games)
            report['smokes'][name]=dict(placements=12,seconds=elapsed,placements_per_second=12/elapsed,
                peak_gpu_mib=peak,evaluation=[g['outcome'] for g in games])
            del model
            if device=='cuda':torch.cuda.empty_cache()
            write_json(out/'report.json',report);print('smoke passed',name,flush=True)
        for label,entry in report['source_hashes'].items():
            if hashlib.sha256(Path(entry['path']).read_bytes()).hexdigest()!=entry['sha256']:raise AssertionError('Source modified')
        report['status']='complete'
    except BaseException as error:
        report.update(status='failed',error=repr(error));raise
    finally:write_json(out/'report.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path)
    main(p.parse_args().output.resolve())
