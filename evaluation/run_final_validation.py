"""Frozen lineup, fresh matched seeds, PBT-focused final validation (no training)."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
from rl.experiments.run_opponent_pilot import ROOT,run_stage,write_json


MODELS=[
    ('v4_source','logs/repertoire/v4_v5_baseline_20261201/v4_final.pth',False),
    ('dqn_pbt_champion130k','logs/dqn-pbt-20261204/champion/model.pth',False),
    ('dqn_pbt_seed1_140k','logs/dqn-pbt-20261204/lr1e-05_seed1/round_140000/training/model_final.pth',False),
    ('dqn_pbt_seed2_140k','logs/dqn-pbt-20261204/lr1e-05_seed2/round_140000/training/model_final.pth',False),
    ('ppo_pbt_champion120k','logs/ppo-pbt-20261204/champion/model.pth',True),
    ('ppo_pbt_low_lr140k','logs/ppo-pbt-20261204/lr1e-05_seed1/round_140000/training/model_final.pth',True),
    ('mixed105k','logs/opponent-diversity-20261201-pilot/mixed/model_step105000.pth',False),
    ('ppo182k','logs/ppo-classic-20261203-continue200k/model_step181920.pth',True),
]
SEEDS=list(range(95000,95010))


def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def game_key(g):return (g['seed'],g['profile'],g['opponent'],g['seat'])


def metrics(games):
    counts=Counter(g['outcome'] for g in games)
    decided=counts['win']+counts['loss']
    pieces=sum(g['pieces'] for g in games)
    return dict(games=len(games),outcomes={k:counts[k] for k in ['win','loss','capped','draw']},
        decided_games=decided,win_rate=counts['win']/decided if decided else None,
        attack_per_piece=sum(g['sent'] for g in games)/max(1,pieces),
        cancelled_per_piece=sum(g['cancelled'] for g in games)/max(1,pieces),
        mean_peak_holes=sum(g['peak_holes'] for g in games)/len(games),
        early_losses=sum(g['outcome']=='loss' and g['pieces']<=100 for g in games))


def interval(values):
    values=np.asarray(values);values=values[np.isfinite(values)]
    return np.quantile(values,[.025,.975]).tolist() if len(values) else None


def analyze(results,baseline='v4_source',draws=10000):
    reference={game_key(g):g for g in results[baseline]['games']}
    seeds=sorted({g['seed'] for g in reference.values()})
    indices=np.random.default_rng(96000).integers(0,len(seeds),size=(draws,len(seeds)))
    rates={};report={}
    for name,data in results.items():
        games=data['games']
        if len({game_key(g) for g in games})!=len(games) or {game_key(g) for g in games}!=set(reference):
            raise ValueError('Panels must contain unique matched game keys')
        per_seed=[metrics([g for g in games if g['seed']==seed]) for seed in seeds]
        wins=np.asarray([m['outcomes']['win'] for m in per_seed])
        decided=np.asarray([m['decided_games'] for m in per_seed])
        numer=wins[indices].sum(axis=1);denom=decided[indices].sum(axis=1)
        rates[name]=np.divide(numer,denom,out=np.full(draws,np.nan),where=denom>0)
        groups={}
        for g in games:
            for key in ['profile/'+g['profile'],'opponent/'+g['opponent'],
                        'matchup/'+g['opponent']+'/'+g['profile'],
                        'family/'+('heuristic' if g['opponent'].startswith('heuristic_') else 'cnn')]:
                groups.setdefault(key,[]).append(g)
        report[name]=dict(overall=metrics(games),win_rate_seed_bootstrap_95=interval(rates[name]),
            per_seed=dict(zip(map(str,seeds),per_seed)),groups={k:metrics(v) for k,v in groups.items()},
            paired_outcomes_vs_v4=dict(Counter(reference[game_key(g)]['outcome']+' -> '+g['outcome'] for g in games)))
    for name in report:
        report[name]['win_rate_difference_vs_v4_seed_bootstrap_95']=interval(rates[name]-rates[baseline])
    return dict(models=report,
        primary_comparison='dqn_pbt_champion130k versus v4_source; other comparisons exploratory',
        uncertainty='Paired seed-cluster percentile bootstrap,10000 resamples: each seed keeps its rules/opponents/seats together. '
                    'Only10 test seeds and one training population; intervals do not include training-seed uncertainty.',
        caveats=['Decided win rate excludes caps/draws; always inspect counts and matchup groups.',
                 'Legacy DQN models receive opponent summaries; PPO policies mask them. This is not a controlled algorithm comparison.',
                 'These seeds become inspected evaluation data. Do not tune on them and call them unseen again.',
                 'No automatic promotion, training, or checkpoint modification.'])


def supervise(out):
    out=out.resolve();out.mkdir(parents=True,exist_ok=False)
    status=dict(status='running',stage='preflight',supervisor_pid=os.getpid(),stages={})
    write_json(out/'status.json',status)
    try:
        manifest=[]
        for name,path,blind in MODELS:
            weight=ROOT/path
            manifest.append(dict(name=name,path=str(weight),sha256=digest(weight),opponent_blind=blind))
        write_json(out/'protocol.json',dict(models=manifest,seeds=SEEDS,games_per_model=330,total_games=330*len(manifest),
            max_pieces=500,opponents='Three heuristics plus four V4/V5 repertoire CNNs with swapped CNN seats; three rules profiles.',
            primary='DQN PBT champion130k versus original V4; other comparisons exploratory.',
            selection='PBT champions and strongest distinct final learners selected before testing; V4/mixed105k/PPO182k references.',
            training=False,automatic_promotion=False))
        results={}
        for entry in manifest:
            name=entry['name'];folder=out/name
            if digest(entry['path'])!=entry['sha256']:raise RuntimeError('Candidate changed before evaluation')
            run_stage(out,status,name,[sys.executable,'-u','-m','rl.experiments.run_opponent_pilot',
                '--panel-model',entry['path'],'--panel-episodes','10','--panel-seed','95000',
                '--panel-max-pieces','500','--output',str(folder/'results.json')],folder)
            data=json.loads((folder/'results.json').read_text())
            if not data['complete'] or len(data['games'])!=330:raise RuntimeError('Incomplete final panel')
            if digest(entry['path'])!=entry['sha256']:raise RuntimeError('Candidate changed during evaluation')
            results[name]=data
            write_json(out/'progress_summary.json',{n:metrics(x['games']) for n,x in results.items()})
        write_json(out/'analysis.json',analyze(results))
        status.update(status='complete',stage='complete',child_pid=None)
    except BaseException as error:
        status.update(status='failed',error=repr(error));raise
    finally:write_json(out/'status.json',status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    supervise(p.parse_args().output)
