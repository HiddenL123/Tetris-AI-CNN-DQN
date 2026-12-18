"""Manually launch matched 500-update A/B/C curriculum arms, one at a time."""
import argparse
import subprocess
import sys
from pathlib import Path

from curriculum.run_curriculum_v6 import atomic_json,read_json,digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('logs/opens20k-app-comparison'))
    p.add_argument('--weights',type=Path,default=Path('best_models/opens_recovery_20000/model.pth'))
    p.add_argument('--bank',type=Path,default=Path('datasets/opens-20261217'))
    p.add_argument('--controls',type=Path,default=Path('datasets/natural-v6'))
    p.add_argument('--arms',nargs='+',choices=['A','B','C'],default=['A','B','C'])
    p.add_argument('--updates',type=int,default=500)
    p.add_argument('--report-every',type=int,default=100)
    p.add_argument('--train-n',type=int,default=2744)
    p.add_argument('--eval-n',type=int,default=100)
    p.add_argument('--anchor-count',type=int,default=1024)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--backend',choices=['native','auto','python'],default='native')
    p.add_argument('--seed',type=int,default=75101)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if len(set(a.arms))!=len(a.arms) or min(a.updates,a.report_every,a.train_n,a.eval_n,a.anchor_count)<1:
        p.error('Unique arms and positive counts required')
    common=[sys.executable,'-u','-B','-m','curriculum.run_curriculum_v6','train',
            '--bank',str(a.bank),'--weights',str(a.weights),'--train-n',str(a.train_n),
            '--eval-n',str(a.eval_n),'--updates',str(a.updates),'--report-every',str(a.report_every),
            '--rate','1e-6','--device',a.device,'--backend',a.backend,'--threads','1','--cache','8',
            '--seed',str(a.seed),'--guided-controls',str(a.controls),'--anchor-count',str(a.anchor_count),
            '--anchor-weight','5','--flexible-app','--app-tolerance','.05','--flex-probes','2',
            '--flex-calibration','20']
    commands={arm:common+['--output',str(a.output/arm),'--comparison-arm',arm] for arm in a.arms}
    for arm,cmd in commands.items(): print(arm,subprocess.list2cmdline(cmd),flush=True)
    if not a.execute: return
    a.output.mkdir(parents=True,exist_ok=True)
    plan=a.output/'comparison_plan.json'
    settings=dict(commands=commands,weights_sha256=digest(a.weights))
    if plan.exists():
        if not a.resume or read_json(plan)!=settings: raise ValueError('Plan differs; use same settings and --resume or new output')
    else:
        if a.resume: raise ValueError('No plan to resume')
        if any(a.output.iterdir()): raise ValueError('Output already used')
        atomic_json(plan,settings)
    from tetris_ai.collection_io import writer_lock
    with writer_lock(a.output/'comparison.writer.lock'):
        for arm,cmd in commands.items():
            folder=a.output/arm
            if (folder/'status.json').exists():
                status=read_json(folder/'status.json')
                if status.get('phase')=='complete' and status.get('step',0)>=a.updates: continue
            if (folder/'training_state.pt').exists():
                cmd=cmd+['--resume']
            subprocess.run(cmd,check=True)
        result={}
        for arm in commands:
            rows=read_json(a.output/arm/'history.json')
            result[arm]=[dict(step=r['step'],validation=r['flexible']['validation'],
                families=r['flexible']['families'],agreement=r['flexible']['champion_control_agreement'],
                cached_alternatives=r['flexible']['cached_alternatives'],
                next_suffix_horizon=r['flexible'].get('next_suffix_horizon')) for r in rows]
        atomic_json(a.output/'comparison.json',result)
        print('COMPARISON_COMPLETE',a.output/'comparison.json',flush=True)


if __name__=='__main__':
    main()
