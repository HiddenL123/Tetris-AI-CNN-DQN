"""Sequential raw/recovered pruning comparison. Run explicitly after preparation."""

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
from rl.experiments.prepare_pruning_pilot import digest
from rl.experiments.run_opponent_pilot import run_stage,write_json


def initialize(args):
    from rl.run_train import save_checkpoint,save_weights
    from tetris_ai.ranked_pbt import warm_start
    config=json.loads((args.prepared/'training_config.json').read_text())
    pool=json.loads((args.prepared/'training_opponents.json').read_text())
    agent,env,candidates,config,opponent,state=warm_start(args.weights,config,pool,116400,3e-6)
    args.output.mkdir(parents=True,exist_ok=False)
    save_checkpoint(args.output/'checkpoint_latest.pt',agent,env,candidates,config,opponent=opponent,training_state=state)
    save_weights(args.output/'model_step0.pth',agent.model)


def run(args):
    prepared=args.prepared.resolve();out=args.output.resolve()
    report=json.loads((prepared/'report.json').read_text())
    if report['status']!='prepared':raise ValueError('Preparation is incomplete')
    for path,expected in [(report['source'],report['source_sha256']),*report['opponent_hashes'].items(),
                          *((v['path'],v['sha256']) for v in report['variants'].values())]:
        if digest(path)!=expected:raise ValueError('Artifact changed: '+str(path))
    if args.steps<=2000:raise ValueError('Recovery must exceed the 2000-placement replay warmup')
    # Reserve room for four new replay/Adam states, atomic save replacement and weights.
    required=(4 if args.recover else 1.5)*2**30
    if shutil.disk_usage(prepared).free<required:raise OSError(f'Need {required/2**30:g} GiB free before launching')
    out.mkdir(parents=True,exist_ok=False)
    status=dict(status='running',supervisor_pid=os.getpid(),stages={},stage='preflight')
    protocol=dict(prepared=str(prepared),source_sha256=report['source_sha256'],
        arms=list(report['variants']),recovery=args.recover,placements_per_arm=args.steps if args.recover else 0,
        learning_rate=3e-6,training_seed=116400,selection_seed=116200,cap=300,
        settings='Fresh Adam/replay, target=online, epsilon .05, 2000 warmup; both branches trainable in every arm. Existing rewards and opponent mix.',
        scope='Single-seed compression pilot; no PBT copies or automatic promotion. Compare unpruned recovered control as well as original.',
        confirmation_seeds_reserved=[116300,116301,116302])
    write_json(out/'protocol.json',protocol);write_json(out/'status.json',status)
    summary={}
    def stage(name,command,folder):
        if shutil.disk_usage(out).free<1.5*2**30:raise OSError('Stopped before next stage: less than 1.5 GiB free')
        run_stage(out,status,name,[sys.executable,'-u',*command],folder)
    def evaluate(name,weights):
        from evaluation.run_final_validation import metrics
        folder=out/'evaluations'/name
        stage(name,['-m','rl.experiments.run_opponent_pilot','--panel-model',str(weights),
            '--panel-opponents',str(prepared/'training_opponents.json'),'--panel-seed','116200',
            '--panel-episodes','1','--panel-max-pieces','300','--output',str(folder/'results.json')],folder)
        data=json.loads((folder/'results.json').read_text())
        if not data['complete'] or len(data['games'])!=33:raise RuntimeError('Incomplete evaluation')
        summary[name]=metrics(data['games']);write_json(out/'summary.json',summary)
    try:
        # Original and unpruned clone are output-identical, so one raw control panel suffices.
        for name,variant in report['variants'].items():evaluate(name+'_raw',variant['path'])
        if args.recover:
            for name,variant in report['variants'].items():
                folder=out/'training'/name
                stage(name+'_initialize',['-m','rl.experiments.run_pruning_pilot','--initialize',
                    '--prepared',str(prepared),'--weights',variant['path'],'--output',str(folder)],out/'stages'/(name+'_initialize'))
                stage(name+'_train',['rl/run_train.py','--resume',str(folder/'checkpoint_latest.pt'),
                    '--output',str(folder),'--steps',str(args.steps),'--save-every','1000',
                    '--device','cuda','--threads','2','--search-backend','auto',
                    '--tensorboard-dir',str(out/'charts'/name)],out/'stages'/(name+'_train'))
                evaluate(name+'_recovered',folder/f'model_step{args.steps}.pth')
        for path,expected in [(report['source'],report['source_sha256']),*report['opponent_hashes'].items()]:
            if digest(path)!=expected:raise RuntimeError('Protected artifact changed')
        status.update(status='complete',stage='complete',child_pid=None)
    except BaseException as error:
        status.update(status='failed',error=repr(error));raise
    finally:write_json(out/'status.json',status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--recover',action='store_true',help='Also run 5000 fresh placements per arm with matched unpruned control')
    p.add_argument('--steps',type=int,default=5000)
    p.add_argument('--initialize',action='store_true',help=argparse.SUPPRESS);p.add_argument('--weights',type=Path,help=argparse.SUPPRESS)
    a=p.parse_args()
    if a.initialize:initialize(a)
    else:run(a)
