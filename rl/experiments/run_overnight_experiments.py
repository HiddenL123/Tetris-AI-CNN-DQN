"""Sequential stacking diagnostics, classic-small training, and confirmation."""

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
from rl.experiments.run_opponent_pilot import ROOT, REPERTOIRE, run_stage, write_json


def main(output):
    output.mkdir(parents=True,exist_ok=True)
    if (output/'experiment.json').exists():
        raise ValueError('Experiment already exists; inspect status rather than overwrite')
    write_json(output/'experiment.json',dict(
        stages=['180 stacking/pressure games with failure probes','fresh classic_small 100k','99-game panels'],
        architecture='classic_small',change='Only board projection width 256 to128; both branch widths remain128',
        observation_version=4,seed=42,diagnostic_seeds=[78000,78019],panel_seeds=[79000,79001,79002],
        training='Original V4 controls; heuristic mixture, no frozen self-play; no reward/curriculum change',
        caveat='One run per architecture cannot establish a repeatable architecture effect'))
    status=dict(status='running',stage='starting',supervisor_pid=os.getpid(),stages={})
    try:
        run_stage(output,status,'stacking_diagnostics',[sys.executable,'-u','-m',
            'evaluation.diagnostics.run_stacking_diagnostics','--output',str(output/'diagnostics')],output/'diagnostic_logs')
        folder=output/'training'
        run_stage(output,status,'train_classic_small',[sys.executable,'-u',str(ROOT/'rl/run_train.py'),
            '--architecture','classic_small','--observation-version','4','--steps','100000','--seed','42',
            '--profile','mixed','--opponent','mixed','--vary-rules','--self-play-every','0','--self-play-probability','0',
            '--save-every','10000','--eval-every','10000','--save-best-checkpoint','--device','cuda','--threads','4',
            '--search-backend','native','--output',str(folder)],folder)
        targets=[('original_v4',REPERTOIRE/'v4_final.pth'),('small_final',folder/'model_final.pth')]
        best=json.loads((folder/'best_checkpoint.json').read_text())
        if best['step']!=100000:
            targets.append(('small_best',folder/'model_best.pth'))
        for name,path in targets:
            destination=output/'evaluation'/name
            run_stage(output,status,'evaluate_'+name,[sys.executable,'-u','-m','rl.experiments.run_opponent_pilot',
                '--panel-model',str(path),'--panel-seed','79000','--output',str(destination/'results.json')],destination)
        status.update(status='complete',stage='complete',child_pid=None)
        write_json(output/'status.json',status)
    except BaseException as error:
        status.update(status='failed',error=str(error),child_pid=None)
        write_json(output/'status.json',status)
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    main(parser.parse_args().output.resolve())
