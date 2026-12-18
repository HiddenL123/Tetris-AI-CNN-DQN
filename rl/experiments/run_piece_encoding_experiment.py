"""Wait for recovery experiment; compare two fresh opponent-blind encoders."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import argparse
import json
import os
import sys
import time
from pathlib import Path
from rl.experiments.run_opponent_pilot import ROOT,run_stage,write_json


def main(output,dependency):
    output.mkdir(parents=True,exist_ok=True)
    if (output/'experiment.json').exists():raise ValueError('Experiment already exists')
    write_json(output/'experiment.json',dict(dependency=str(dependency),
        architectures=['blind_onehot','blind_piece_mask'],steps=100000,seed=42,
        controls='Fresh weights/replay/Adam, classic256 board projection and128-unit branches; '
                 'shared16-dimensional piece embeddings, identical common-layer initialization; '
                 'same V4 recovery/teacher/reward/exploration/rules/heuristic controls; no search/self-play.',
        inputs='Raw observation4 transport; network excludes opponent height/pending/rate and replaces all piece IDs including action piece.',
        compatibility='Architecture tags prevent cross-architecture full replay resumption. Legacy models unchanged.',
        panel_seeds=[84000,84001,84002],caveat='One training seed per arm; encoding comparison, not proven superiority.'))
    status=dict(status='waiting',stage='wait_for_recovery',supervisor_pid=os.getpid(),stages={})
    write_json(output/'status.json',status)
    try:
        started=time.monotonic()
        while True:
            state=json.loads(dependency.read_text())
            if state['status']=='complete':break
            if state['status']=='failed':raise RuntimeError('Dependency failed; encoding queue not started')
            if time.monotonic()-started>48*3600:raise TimeoutError('Dependency did not finish in48h')
            time.sleep(30)
        status['status']='running'
        for name in ('blind_onehot','blind_piece_mask'):
            folder=output/name
            run_stage(output,status,'train_'+name,[sys.executable,'-u',str(ROOT/'rl/run_train.py'),
                '--architecture',name,'--observation-version','4','--steps','100000','--seed','42',
                '--profile','mixed','--opponent','mixed','--vary-rules',
                '--self-play-every','0','--self-play-probability','0',
                '--save-every','10000','--eval-every','10000','--save-best-checkpoint',
                '--device','cuda','--threads','4','--search-backend','native','--output',str(folder)],folder)
        for name in ('blind_onehot','blind_piece_mask'):
            folder=output/name
            checkpoints=[('final',folder/'model_final.pth')]
            if json.loads((folder/'best_checkpoint.json').read_text())['step']!=100000:
                checkpoints.append(('best',folder/'model_best.pth'))
            for label,path in checkpoints:
                destination=output/'evaluation'/(name+'_'+label)
                run_stage(output,status,'evaluate_'+name+'_'+label,[sys.executable,'-u','-m','rl.experiments.run_opponent_pilot',
                    '--panel-model',str(path),'--panel-seed','84000','--output',str(destination/'results.json')],destination)
        status.update(status='complete',stage='complete',child_pid=None)
        write_json(output/'status.json',status)
    except BaseException as error:
        status.update(status='failed',error=repr(error));write_json(output/'status.json',status)
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--after',type=Path,default=ROOT/'logs/recovery-long-20261203/status.json')
    args=p.parse_args();main(args.output.resolve(),args.after.resolve())
