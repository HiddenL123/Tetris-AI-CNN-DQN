"""Wait for a completed DQN run, compare tactical retention, then estimate frozen Elo."""
import argparse
from pathlib import Path
import time

import psutil

from curriculum.run_curriculum_v6 import Bank, aggregate, atomic_json, digest, read_json
from tetris_ai.collection_io import writer_lock


def finished(run, target):
    log = run / 'training.log'
    return (log.is_file() and 'Saved CNN and resumable training state to ' in log.read_text(
        encoding='utf8', errors='replace')[-2048:] and
        all((run / name).is_file() for name in (
            'model_final.pth', 'checkpoint_latest.pt', f'model_step{target}.pth',
            f'validation/step{target}.json')))


def evaluate(args, status):
    run, out = args.run, args.output
    config = read_json(run / 'config.json')
    target = config['steps']
    if not finished(run, target):
        proc = psutil.Process(args.pid)
        cmd = proc.cmdline()
        if 'rl.run_train' not in cmd or Path(cmd[cmd.index('--output')+1]).resolve() != run.resolve():
            raise ValueError('Trainer PID does not match requested run')
        while proc.is_running():
            status('waiting_for_training', trainer=proc.pid, target=target)
            time.sleep(30)
    if not finished(run, target):
        status('trainer_stopped_without_completion', target=target)
        return
    status('checking_inputs')
    import torch
    from curriculum.legacy.run_curriculum_v3 import read_panel
    from evaluation.run_frozen_elo import run_matches
    from tetris_ai import native_search
    from tetris_ai.model import load_multiplayer_weights
    torch.set_num_threads(2)
    native_search.set_backend('native')
    manifest, entries = read_panel(args.panel)
    best = read_json(run / 'best_checkpoint.json')['step']
    steps = sorted({best, target, *args.steps})
    paths = {0: Path(config['init_weights']), **{s:run/f'model_step{s}.pth' for s in steps}}
    for step, path in paths.items():
        if not path.is_file(): raise FileNotFoundError(path)
    protocol = dict(weights={str(k):dict(path=str(v),sha256=digest(v)) for k,v in paths.items()},
                    best_step=best, panel=digest(args.panel/'manifest.json'), seeds=args.seeds,
                    seed=args.seed, natural=str(args.natural), external=str(args.external),
                    note='Step 0 is the curriculum source. External holdout uses the importer train folder for evaluation only.')
    protocol_path=out/'protocol.json'
    if protocol_path.exists() and read_json(protocol_path)!=protocol:
        raise ValueError('Evaluation inputs changed')
    atomic_json(protocol_path,protocol)
    natural, external = Bank(args.natural,2), Bank(args.external,2)
    if (len(natural.refs['validation']),len(natural.controls['validation']),len(external.refs['train']))!=(500,250,500):
        raise ValueError('Unexpected evaluation split size')
    results={}
    for step,path in paths.items():
        file=out/f'tactical_{step}.json'
        if not file.exists():
            status('tactical_validation',step=step)
            model=load_multiplayer_weights(path,'cuda').eval()
            with torch.inference_mode():
                scores=dict(natural=aggregate(natural,natural.refs['validation'],model,'cuda'),
                            controls=aggregate(natural,natural.controls['validation'],model,'cuda',True),
                            external=aggregate(external,external.refs['train'],model,'cuda'))
            del model
            if step: scores['performance']=read_json(run/f'validation/step{step}.json')['summary']
            atomic_json(file,scores)
        results[str(step)]=read_json(file)
        atomic_json(out/'comparison.json',results)
    for step in dict.fromkeys([target,best,0,*steps]):
        model=load_multiplayer_weights(paths[step],'cuda').eval()
        file=out/f'games_{step}.json'
        def progress(games,name,total):
            status('frozen_elo',step=step,completed_games=len(games),opponent=name,total_games=total)
        results[str(step)]['panel']=run_matches(model,manifest['panel'],entries,manifest['profiles'],
                                                args.seed,args.seeds,'cuda',file,progress)
        del model
        atomic_json(out/'comparison.json',results)
    status('complete')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--pid',type=int,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,nargs='+',required=True)
    p.add_argument('--natural',type=Path,required=True)
    p.add_argument('--external',type=Path,required=True)
    p.add_argument('--panel',type=Path,default=Path('benchmarks/v1'))
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--seeds',type=int,default=2)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    def status(phase,**details):
        atomic_json(args.output/'status.json',dict(phase=phase,updated=time.time(),**details))
    with writer_lock(args.output/'evaluation.lock'):
        try: evaluate(args,status)
        except Exception as exc:
            status('failed',error=repr(exc))
            raise
