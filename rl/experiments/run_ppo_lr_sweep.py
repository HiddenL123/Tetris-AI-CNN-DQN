"""Three sequential 20k PPO learning-rate branches from the same full 100k state."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import argparse
import json
import os
import sys
from pathlib import Path
from rl.experiments.run_opponent_pilot import ROOT, run_stage, write_json, panel

SOURCE=ROOT/'logs/ppo-classic-20261203/training/checkpoint_latest.pt'
ARMS=(('lr1e-4',1e-4),('lr3e-5',3e-5),('lr1e-5',1e-5))


def supervise(output):
    import torch
    output.mkdir(parents=True,exist_ok=False)
    source=torch.load(SOURCE,map_location='cpu',weights_only=False)
    if source.get('algorithm')!='ppo' or source['step']!=100000:
        raise ValueError('Expected trusted PPO full 100k checkpoint')
    del source
    write_json(output/'experiment.json',dict(source=str(SOURCE),start=100000,target=120000,
        rates=dict(ARMS),controls='Only learning rate changes; preserve Adam moments, live match, RNG, '
        'architecture, reward, opponent mix, rollout and original minibatch KL guard. '
        'Ordinary CUDA kernels retained; common RNG state does not guarantee bitwise GPU determinism.',
        validation='Original fifteen games approximately every10k plus final120k; inherited best retained.',
        confirmation='Baseline100k and three matched final120k endpoints,99 games each on87000-87002, '
        'all three heuristics and four repertoire CNN opponents with swapped CNN seats, cap500. '
        'No automatic promotion or PBT copying.'))
    status=dict(status='running',stage='starting',supervisor_pid=os.getpid(),stages={})
    write_json(output/'status.json',status)
    try:
        for name,lr in ARMS:
            folder=output/name
            run_stage(output,status,'train_'+name,[sys.executable,'-u',str(ROOT/'rl/run_ppo.py'),
                '--resume',str(SOURCE),'--output',str(folder),'--steps','120000',
                '--branch-learning-rate',str(lr),'--device','cuda','--threads','4','--search-backend','native'],folder)
        targets=[('baseline100k',SOURCE.parent/'model_final.pth')]+[
            (name,output/name/'model_final.pth') for name,_ in ARMS]
        summary={}
        for name,path in targets:
            folder=output/'evaluation'/name
            run_stage(output,status,'evaluate_'+name,[sys.executable,'-u','-m','rl.experiments.run_ppo_lr_sweep',
                '--panel',str(path),'--output',str(folder/'results.json')],folder)
            result=json.loads((folder/'results.json').read_text())
            assert result['complete'] and len(result['games'])==99
            games=result['games']
            summary[name]=dict(outcomes={o:sum(g['outcome']==o for g in games) for o in ['win','loss','capped','draw']},
                attack_per_piece=sum(g['sent'] for g in games)/sum(g['pieces'] for g in games),
                mean_peak_holes=sum(g['peak_holes'] for g in games)/len(games),groups=result['summary'])
            write_json(output/'summary.json',summary)
        status.update(status='complete',stage='complete',child_pid=None)
    except BaseException as error:
        status.update(status='failed',error=repr(error));raise
    finally:write_json(output/'status.json',status)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--panel',type=Path)
    args=parser.parse_args()
    if args.panel:
        panel(str(args.panel),args.output,seed_start=87000)
    else:supervise(args.output.resolve())
