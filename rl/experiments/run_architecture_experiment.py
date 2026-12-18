"""Fresh 100k residual-context CNN training followed by matched evaluations."""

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
from rl.experiments.run_opponent_pilot import ROOT,REPERTOIRE,run_stage,write_json


def main(output):
    output.mkdir(parents=True,exist_ok=True)
    if (output/'experiment.json').exists():raise ValueError('Experiment already exists')
    write_json(output/'experiment.json',dict(architecture='residual_context',observation_version=4,
        initialization='fresh',placements=100000,seed=42,reference='original V4 final',
        unchanged='Rewards, observation4, teacher/recovery, heuristic opponents, exploration, Double DQN, optimizer LR1e-4, batch32 and replay10k',
        validation_interval=10000,confirmation_seeds=[76000,76001,76002],
        caveat='One fresh run; an architecture candidate, not established improvement. New initialization differs from classic.'))
    status=dict(status='running',stage='starting',supervisor_pid=os.getpid(),stages={})
    try:
        folder=output/'training'
        run_stage(output,status,'train_residual',[sys.executable,'-u',str(ROOT/'rl/run_train.py'),
            '--architecture','residual_context','--observation-version','4','--steps','100000','--seed','42',
            '--profile','mixed','--opponent','mixed','--vary-rules','--self-play-every','0','--self-play-probability','0',
            '--save-every','10000','--eval-every','10000','--save-best-checkpoint','--device','cuda','--threads','4',
            '--search-backend','native','--output',str(folder)],folder)
        targets=[('original_v4',REPERTOIRE/'v4_final.pth'),('residual_final',folder/'model_final.pth')]
        best=json.loads((folder/'best_checkpoint.json').read_text())
        if best['step']!=100000:targets.append(('residual_best',folder/'model_best.pth'))
        for name,path in targets:
            dest=output/'evaluation'/name
            run_stage(output,status,'evaluate_'+name,[sys.executable,'-u','-m','rl.experiments.run_opponent_pilot',
                '--panel-model',str(path),'--panel-seed','76000','--output',str(dest/'results.json')],dest)
        status.update(status='complete',stage='complete',child_pid=None);write_json(output/'status.json',status)
    except BaseException as error:
        status.update(status='failed',error=str(error));write_json(output/'status.json',status);raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path)
    main(p.parse_args().output.resolve())
