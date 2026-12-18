"""Explicit full-state continuation of the standalone architecture to150k."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
from rl.experiments.run_opponent_pilot import ROOT,run_stage,write_json


def main(out):
    source=ROOT/'logs/context-spatial-full-20261206/context_spatial_v2'
    checkpoint=source/'checkpoint_latest.pt'
    if not checkpoint.is_file():raise FileNotFoundError(checkpoint)
    if shutil.disk_usage(ROOT).free<2.2*2**30:raise OSError('Need2.2GiB free for new full state and atomic checkpoint replacement')
    out=out.resolve();out.mkdir(parents=True,exist_ok=False)
    write_json(out/'protocol.json',dict(source=str(checkpoint),starting_step=100000,final_step=150000,
        added_placements=50000,initialization='Exact full-state resume; original100k run remains untouched.',
        unchanged='Architecture, Adam moments/rate, replay, target network, RNG/live match, epsilon, rewards and validation controls.',
        validation='Inherited15 games every10k, seeds109000–109004,cap300. Not held-out confirmation.',
        scope='No additional classic run or confirmation panel automatically queued.'))
    status=dict(status='running',stage='starting',supervisor_pid=os.getpid(),stages={})
    write_json(out/'status.json',status)
    try:
        folder=out/'training'
        run_stage(out,status,'train_to150000',[sys.executable,'-u',str(ROOT/'rl/run_train.py'),
            '--resume',str(checkpoint),'--output',str(folder),'--steps','150000',
            '--save-every','10000','--device','cuda','--threads','2','--search-backend','auto',
            '--tensorboard-dir',str(ROOT/'logs/context-spatial-full-20261206/charts/context_spatial_v2')],folder)
        summaries={}
        for run in (source,folder):
            for file in (run/'validation').glob('step*.json'):
                data=json.loads(file.read_text());summaries[data['step']]=data['summary']
        write_json(out/'validation_history.json',{str(k):summaries[k] for k in sorted(summaries)})
        status.update(status='complete',stage='complete',child_pid=None)
    except BaseException as error:
        status.update(status='failed',error=repr(error));raise
    finally:write_json(out/'status.json',status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    main(p.parse_args().output)
