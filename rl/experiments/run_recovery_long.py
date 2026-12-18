"""V4 100k to300k: unchanged continuation versus scheduled recovery starts."""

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
from rl.experiments.run_opponent_pilot import ROOT,SOURCE,REPERTOIRE,run_stage,write_json,verify_source


def main(output):
    output.mkdir(parents=True,exist_ok=True)
    if (output/'experiment.json').exists():raise ValueError('Output already used')
    source_check=verify_source()
    stages=[dict(step=100000,probability=.3,min_lines=2,max_lines=4),
            dict(step=150000,probability=.5,min_lines=3,max_lines=6),
            dict(step=225000,probability=.5,min_lines=4,max_lines=8)]
    write_json(output/'experiment.json',dict(source=str(SOURCE),source_check=source_check,
        starting_step=100000,final_step=300000,additional_steps_per_arm=200000,
        arms=['control','recovery'],curriculum=stages,validation_interval=10000,
        confirmation_seed=81000,changes='Only recovery-start probability and line range differ between arms. '
        'Both boards retain original symmetric recovery starts. Restored initial match unchanged. '
        'Architecture, learning rate, replay, optimizer, exploration, rewards and teachers unchanged.',
        planning='Bag-aware planner is separate, not used by either training arm.'))
    status=dict(status='running',supervisor_pid=os.getpid(),stage='starting',stages={})
    try:
        for name in ('control','recovery'):
            branch=dict(probability=0.,models=[],seed=61042,eval_every=10000,save_best_checkpoint=True)
            if name=='recovery':branch['recovery_curriculum']=stages
            config=output/(name+'_branch.json');write_json(config,branch)
            folder=output/name
            run_stage(output,status,'train_'+name,[sys.executable,'-u',str(ROOT/'rl/run_train.py'),
                '--resume',str(SOURCE),'--output',str(folder),'--steps','300000',
                '--device','cuda','--threads','4','--search-backend','native',
                '--save-every','10000','--branch-config',str(config)],folder)
        targets=[('original_v4',REPERTOIRE/'v4_final.pth')]
        for name in ('control','recovery'):
            targets.append((name+'_final',output/name/'model_final.pth'))
            best=json.loads((output/name/'best_checkpoint.json').read_text())['step']
            if best not in (100000,300000):targets.append((name+'_best',output/name/'model_best.pth'))
        for name,path in targets:
            folder=output/'evaluation'/name
            run_stage(output,status,'evaluate_'+name,[sys.executable,'-u','-m','rl.experiments.run_opponent_pilot',
                '--panel-model',str(path),'--panel-seed','81000','--output',str(folder/'results.json')],folder)
        status.update(status='complete',stage='complete',child_pid=None)
        write_json(output/'status.json',status)
    except BaseException as error:
        status.update(status='failed',error=repr(error));write_json(output/'status.json',status)
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path)
    main(p.parse_args().output.resolve())
