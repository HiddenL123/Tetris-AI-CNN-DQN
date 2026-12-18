"""Wait for a PPO rate sweep, then summarize matched outcomes and update usage."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import statistics
import time
from rl.experiments.run_opponent_pilot import write_json


def analyze(root):
    names=['baseline100k','lr1e-4','lr3e-5','lr1e-5']
    results={name:json.loads((root/'evaluation'/name/'results.json').read_text()) for name in names}
    for result in results.values():
        if not result['complete'] or len(result['games'])!=99:raise ValueError('Panel incomplete')
    def key(g):return (g['seed'],g['profile'],g['opponent'],g['seat'])
    reference={key(g):g for g in results['baseline100k']['games']}
    status=json.loads((root/'status.json').read_text())
    report=dict(protocol='Matched final120k endpoints versus source100k; seeds87000-87002,99 cases each, cap500.',
                limitations=['One training realization per learning rate; no architecture/reward changes.',
                    'Shared starting RNG state does not imply bitwise deterministic CUDA training.',
                    'Caps are separate from wins. The last32-placement partial rollout is excluded from update-utilization statistics.',
                    'Checkpoint selection and final endpoint comparison are different; inherited best may remain100k.'],arms={})
    for name,result in results.items():
        games=result['games']
        if len({key(g) for g in games})!=99 or {key(g) for g in games}!=set(reference):
            raise ValueError('Mismatched panel keys')
        summary=dict(outcomes=dict(Counter(g['outcome'] for g in games)),
            sent_per_placement=sum(g['sent'] for g in games)/sum(g['pieces'] for g in games),
            cancelled_per_placement=sum(g['cancelled'] for g in games)/sum(g['pieces'] for g in games),
            mean_peak_holes=statistics.mean(g['peak_holes'] for g in games),
            groups=result['summary'])
        if name!='baseline100k':
            summary['paired_outcomes_vs_source']=dict(Counter(reference[key(g)]['outcome']+' -> '+g['outcome'] for g in games))
            rows=[];validation=[]
            for line in (root/name/'stdout.log').read_text().splitlines():
                if ' ppo=' in line and not line.startswith('step=120000 '):
                    rows.append(ast.literal_eval(line.split(' ppo=')[1]))
                if line.startswith('validation step='):
                    step=int(line.split()[1].split('=')[1]);validation.append(dict(step=step,**ast.literal_eval(line.split(' ',2)[2])))
            summary['validation']=validation
            summary['best_checkpoint']=json.loads((root/name/'best_checkpoint.json').read_text())
            summary['training_seconds']=status['stages']['train_'+name]['elapsed_seconds']
            summary['full_rollouts']=len(rows)
            summary['early_stopped_rollouts']=sum(r['early_stop'] for r in rows)
            summary['median_optimizer_updates']=statistics.median(r['optimizer_updates'] for r in rows)
            summary['mean_optimizer_updates']=statistics.mean(r['optimizer_updates'] for r in rows)
            summary['planned_updates_per_full_rollout']=256
            summary['mean_fraction_planned_updates']=summary['mean_optimizer_updates']/256
        report['arms'][name]=summary
    baseline=report['arms']['baseline100k']['outcomes']
    report['branches_with_more_wins_and_fewer_losses_than_source']=[name for name in names[1:]
        if report['arms'][name]['outcomes'].get('win',0)>baseline.get('win',0)
        and report['arms'][name]['outcomes'].get('loss',0)<baseline.get('loss',0)]
    report['interpretation']=(
        'At least one branch improved both win and loss counts on this panel; inspect matchup tradeoffs before promotion.'
        if report['branches_with_more_wins_and_fewer_losses_than_source'] else
        'No branch improved both wins and losses versus the source. More accepted updates alone did not establish improved competency.')
    write_json(root/'analysis.json',report)
    print(json.dumps({name:{k:v for k,v in arm.items() if k in ['outcomes','sent_per_placement','mean_peak_holes','median_optimizer_updates']}
                      for name,arm in report['arms'].items()},indent=2),flush=True)
    print(report['interpretation'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--wait',action='store_true')
    args=parser.parse_args();started=time.monotonic()
    try:
        while True:
            status=json.loads((args.output/'status.json').read_text())
            if status['status']=='complete':break
            if status['status']=='failed':raise RuntimeError('Sweep failed; inspect status.json')
            if not args.wait:raise RuntimeError('Sweep still running')
            if time.monotonic()-started>14400:raise TimeoutError('Sweep did not complete within4h')
            time.sleep(15)
        analyze(args.output)
        write_json(args.output/'analysis_status.json',dict(status='complete'))
    except BaseException as error:
        write_json(args.output/'analysis_status.json',dict(status='failed',error=repr(error)));raise
