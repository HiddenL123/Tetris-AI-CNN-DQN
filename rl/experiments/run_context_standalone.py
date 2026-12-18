"""Full standalone Context-Spatial versus fresh classic-onehot; no frozen base."""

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
from evaluation.run_final_validation import digest,metrics


def main(args):
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    status=dict(status='running',stage='preflight',supervisor_pid=os.getpid(),stages={})
    write_json(out/'status.json',status)
    total,segment=(12,6) if args.smoke else (100000,10000)
    preset=ROOT/'docs/experiments/context_spatial_v2/mask_cross.json'
    write_json(out/'model_config.json',json.loads(preset.read_text()))
    write_json(out/'protocol.json',dict(architectures=['context_spatial_v2','classic_onehot'],
        initialization='Both fresh random weights, fresh Adam/replay; no frozen champion or weight migration.',
        steps_per_arm=total,segment=segment,seed=109100,learning_rate=1e-4,
        validation_seed=109000,confirmation_seeds=[110000,110001,110002],
        controls='Mixed heuristic opponents/rules; no CNN self-play; original rewards/teacher/recovery; '
                 'batch32, replay10k, warmup2k, train every4, target sync1000, standard exploration schedule.',
        model_config=json.loads(preset.read_text()),
        scope='Full architecture package comparison, not an isolated mask/attention effect. One training seed.',
        storage='Latest full state per arm; periodic and validation-best weights. No best full state duplication.',
        source_code_sha256={p:digest(ROOT/p) for p in ['rl/run_train.py','tetris_ai/context_spatial.py','rl/experiments/run_context_standalone.py']}))
    opponents=json.loads((ROOT/'logs/dqn-ranked-pbt-20261205/training_opponents.json').read_text())
    opponents.append(str(ROOT/'logs/repertoire/v4_v5_baseline_20261201/v5_final.pth'))
    write_json(out/'opponents.json',opponents)
    def run(name,command,folder,minimum=1.5):
        if not args.smoke and shutil.disk_usage(out).free<minimum*2**30:
            raise OSError(f'Need {minimum}GiB free before {name}; all existing checkpoints preserved')
        run_stage(out,status,name,[sys.executable,'-u',*command],folder)
    try:
        for architecture in ('context_spatial_v2','classic_onehot'):
            folder=out/architecture
            for step in range(segment,total+1,segment):
                command=['rl/run_train.py','--output',str(folder),'--steps',str(step),
                    '--device','cuda','--threads','2','--search-backend','auto',
                    '--save-every',str(segment),'--tensorboard-dir',str(out/'charts'/architecture)]
                if step==segment:
                    command+=['--architecture',architecture,'--observation-version','4','--seed','109100',
                        '--learning-rate','1e-4','--profile','mixed','--opponent','mixed','--vary-rules',
                        '--self-play-every','0','--self-play-probability','0','--eval-every',str(segment),
                        '--eval-seed','109000','--eval-episodes','1' if args.smoke else '5',
                        '--eval-max-pieces','2' if args.smoke else '300']
                    if architecture=='context_spatial_v2':command+=['--model-config',str(out/'model_config.json')]
                    if args.smoke:command+=['--warmup','2','--memory','16','--batch-size','2','--train-every','1','--max-pieces','6']
                else:command+=['--resume',str(folder/'checkpoint_latest.pt')]
                run(architecture+f'_train{step}',command,out/'stages'/(architecture+f'_train{step}'),
                    minimum=2.5 if step==segment else 1.5)
                status.update(completed_architecture=architecture,completed_placements=step)
                write_json(out/'status.json',status)
            targets=[('final',folder/'model_final.pth')]
            if digest(folder/'model_best.pth')!=digest(folder/'model_final.pth'):targets.append(('best',folder/'model_best.pth'))
            for name,path in targets:
                label=architecture+'_'+name;dest=out/'evaluation'/label
                run('evaluate_'+label,['-m','rl.experiments.run_opponent_pilot','--panel-model',str(path),
                    '--panel-opponents',str(out/'opponents.json'),'--panel-seed','111000' if args.smoke else '110000',
                    '--panel-episodes','1' if args.smoke else '3','--panel-max-pieces','2' if args.smoke else '500',
                    '--output',str(dest/'results.json')],dest,minimum=.25)
                data=json.loads((dest/'results.json').read_text());expected=39 if args.smoke else 117
                if not data['complete'] or len(data['games'])!=expected:raise RuntimeError('Incomplete panel')
                summary_path=out/'summary.json';summary=json.loads(summary_path.read_text()) if summary_path.exists() else {}
                summary[label]=metrics(data['games']);write_json(summary_path,summary)
        status.update(status='complete',stage='complete',child_pid=None)
    except BaseException as error:
        status.update(status='failed',error=repr(error));raise
    finally:write_json(out/'status.json',status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--smoke',action='store_true');main(p.parse_args())
