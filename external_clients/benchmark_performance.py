"""Standalone capture and model benchmarks. No keyboard input or client control."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np


def latency_stats(values):
    return dict(samples=len(values),median_ms=float(np.median(values)),
                p95_ms=float(np.percentile(values,95)),mean_ms=float(np.mean(values)))


def capture_benchmark(config, samples):
    from .jstris_visual import windows
    from .capture_backend import BACKENDS, capture_scope, grab_rgb, region_bounds
    from .screenshot_privacy import mask_screenshot
    windows()
    bounds=region_bounds(config)
    regions=dict(board=config['board'],hold=config['hold'],
                 **{f'queue_{i}':rect for i,rect in enumerate(config['queue'])})
    regions.update({k:config[k] for k in ('garbage_meter','opponent_board') if k in config})
    selected=mask_screenshot(np.ones((*config['screen_size'],3),dtype=np.uint8),config)[...,0]==1
    results={}
    def reference():
        with capture_scope('pillow',config):
            return mask_screenshot(grab_rgb(),config)
    def compare(frame,before,after,mask):
        stable=np.all(before[mask]==after[mask],axis=1)
        equal=np.all(frame[mask]==before[mask],axis=1)
        delta=np.abs(frame[mask].astype(np.int16)-before[mask].astype(np.int16))
        return dict(reference_stable_fraction=float(stable.mean()),
                    exact_fraction=float(equal.mean()),
                    stable_exact_fraction=float(equal[stable].mean()) if stable.any() else None,
                    stable_mean_abs_channel_error=float(delta[stable].mean()) if stable.any() else None,
                    stable_within_5_fraction=float((delta[stable].max(axis=1)<=5).mean()) if stable.any() else None)
    for backend in BACKENDS:
        try:
            with capture_scope(backend,config):
                for _ in range(3):grab_rgb()
                times=[]
                for _ in range(samples):
                    start=perf_counter()
                    frame=grab_rgb()
                    times.append((perf_counter()-start)*1000)
                    if frame.shape!=(*config['screen_size'],3):
                        raise ValueError('Unexpected capture size')
                # Separate correctness trials from timing; bracket each capture
                # with fresh Pillow references to identify changing pixels.
                comparisons=[]
                for _ in range(3):
                    before=reference()
                    frame=mask_screenshot(grab_rgb(),config)
                    after=reference()
                    per_region={}
                    for name,(x,y,w,h) in regions.items():
                        sl=np.s_[y:y+h,x:x+w]
                        per_region[name]=compare(frame[sl],before[sl],after[sl],np.ones((h,w),dtype=bool))
                    comparisons.append(dict(selected=compare(frame,before,after,selected),
                                            regions=per_region))
                results[backend]=dict(**latency_stats(times),comparison_trials=comparisons)
        except Exception as error:
            results[backend]={'error':str(error)}
    return dict(screen_pixels=int(np.prod(config['screen_size'])),
                region_pixels=bounds['width']*bounds['height'],
                note='Keep the calibrated scene static. Three correctness trials bracket each backend capture with Pillow references. Stable pixels agree in both references, but transient changes remain possible. Timing excludes comparisons. No images saved.',
                backends=results)


def inference_benchmark(path,samples):
    import torch
    from tetris_ai.model import load_multiplayer_weights
    from tetris_ai.multiplayer import VersusBoard
    torch.set_num_threads(2)
    baseline=load_multiplayer_weights(path,'cpu').eval()
    batches=[]
    search_ms=[]
    for seed in range(3):
        board=VersusBoard(seed=seed,observation_version=baseline.observation_version,
                          recovery_weight=baseline.recovery_weight)
        for _ in range(4):
            start=perf_counter()
            candidates=board.get_next_states(allow_soft_drop=False)
            search_ms.append((perf_counter()-start)*1000)
            if not candidates:break
            entries=list(candidates.items())
            batch=[value[0] for _,value in entries]
            batches.append(batch)
            # Deterministic ordinary heuristic fixture, not a live game.
            action,(_,sequence)=min(entries,key=lambda e: (e[1][0][1][9],e[1][0][1][11]))
            board.play_moves(action,mode='realistic',move_seq=sequence)
            if board.game_over:break
    if not batches:raise ValueError('No benchmark candidates generated')
    references=[np.asarray(baseline.batch_predict(batch,'cpu'),dtype=float) for batch in batches]
    results={}
    variants=[('cpu',1),('cpu',2),('cpu',4)]
    if torch.cuda.is_available():variants.append(('cuda',2))
    for device,threads in variants:
        label=f'{device}-{threads}threads'
        try:
            torch.set_num_threads(threads)
            model=load_multiplayer_weights(path,device).eval()
            def predict(batch):
                if device=='cuda':torch.cuda.synchronize()
                start=perf_counter()
                values=np.asarray(model.batch_predict(batch,device),dtype=float)
                if device=='cuda':torch.cuda.synchronize()
                return values,(perf_counter()-start)*1000
            for _ in range(3):predict(batches[0])
            times=[]
            matches=0
            max_error=0.
            for batch,reference in zip(batches,references):
                for i in range(samples):
                    scores,elapsed=predict(batch)
                    if scores.shape!=reference.shape or not np.isfinite(scores).all():
                        raise ValueError('Invalid model scores')
                    times.append(elapsed)
                    if i==0:
                        matches+=int(np.argmax(scores)==np.argmax(reference))
                        max_error=max(max_error,float(np.max(np.abs(scores-reference))))
            results[label]=dict(**latency_stats(times),top_choice_matches=matches,
                                batches=len(batches),max_abs_score_difference=max_error)
            del model
        except Exception as error:
            results[label]={'error':str(error)}
    return dict(cuda_available=torch.cuda.is_available(),batches=len(batches),
                candidate_counts=[len(b) for b in batches],
                search=latency_stats(search_ms),inference=results,
                note='Simulator fixtures only; end-to-end batch_predict including transfers. Not a live speed estimate.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='task',required=True)
    capture=sub.add_parser('capture')
    capture.add_argument('--config',type=Path,default=Path('client_data/jstris-calibration.json'))
    capture.add_argument('--samples',type=int,default=30)
    inference=sub.add_parser('inference')
    inference.add_argument('--model',type=Path,required=True)
    inference.add_argument('--samples',type=int,default=5,help='Repetitions per candidate batch')
    args=parser.parse_args()
    if not 1<=args.samples<=100:parser.error('samples must be between 1 and 100')
    if args.task=='capture':
        result=capture_benchmark(json.loads(args.config.read_text(encoding='utf-8')),args.samples)
    else:
        result=inference_benchmark(args.model,args.samples)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
