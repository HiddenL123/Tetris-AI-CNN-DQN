"""Fresh matched 99-game confirmation of the selected pruning candidate."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
from rl.experiments.prepare_pruning_pilot import digest
from rl.experiments.run_opponent_pilot import ROOT,run_stage,write_json
from evaluation.run_final_validation import metrics,game_key


def run(out):
    out=out.resolve()
    prepared=ROOT/'logs/combined-pruning-prepared-20261208'
    pilot=ROOT/'logs/combined-pruning-pilot-20261208'
    source=json.loads((prepared/'report.json').read_text())
    models=dict(prune25_recovered=pilot/'training/prune25/model_step5000.pth',
                control_recovered=pilot/'training/control/model_step5000.pth',
                original_source=Path(source['source']))
    pool=json.loads((prepared/'training_opponents.json').read_text())
    hashes={str(p):digest(p) for p in [*models.values(),*pool]}
    if hashes[str(models['original_source'])]!=source['source_sha256']:raise ValueError('Source changed')
    for p in pool:
        if hashes[str(p)]!=source['opponent_hashes'][str(p)]:raise ValueError('Opponent changed')
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/'opponents.json',pool)
    write_json(out/'protocol.json',dict(models={k:str(v) for k,v in models.items()},sha256=hashes,
        seeds=[116300,116301,116302],games_per_model=99,total_games=297,max_pieces=500,
        primary='Recovered prune25 versus recovered unpruned control; original source is a secondary reference.',
        opponents='Same four CNNs and three heuristics as pilot; all three profiles; CNN seats swapped.',
        training=False,automatic_promotion=False,
        caveat='Three fresh matched seeds; limited uncertainty coverage. Caps excluded from decided win rate. Seeds become inspected.'))
    status=dict(status='running',stage='preflight',supervisor_pid=os.getpid(),stages={})
    write_json(out/'status.json',status);results={}
    try:
        for name,path in models.items():
            folder=out/name
            run_stage(out,status,name,[sys.executable,'-u','-m','rl.experiments.run_opponent_pilot',
                '--panel-model',str(path),'--panel-opponents',str(out/'opponents.json'),
                '--panel-seed','116300','--panel-episodes','3','--panel-max-pieces','500',
                '--output',str(folder/'results.json')],folder)
            data=json.loads((folder/'results.json').read_text())
            if not data['complete'] or len(data['games'])!=99:raise RuntimeError('Incomplete confirmation panel')
            results[name]=data
            write_json(out/'summary.json',{n:metrics(d['games']) for n,d in results.items()})
        reference={game_key(g):g for g in results['control_recovered']['games']}
        comparison={}
        for name,data in results.items():
            if {game_key(g) for g in data['games']}!=set(reference):raise ValueError('Unmatched panel')
            comparison[name]=dict(overall=metrics(data['games']),matchups=data['summary'],
                per_seed={str(s):metrics([g for g in data['games'] if g['seed']==s]) for s in (116300,116301,116302)},
                paired_outcomes_vs_recovered_control=dict(Counter(reference[game_key(g)]['outcome']+' -> '+g['outcome'] for g in data['games'])))
        write_json(out/'comparison.json',comparison)
        for p,h in hashes.items():
            if digest(p)!=h:raise RuntimeError('Protected weights changed')
        status.update(status='complete',stage='complete',child_pid=None)
    except BaseException as error:
        status.update(status='failed',error=repr(error));raise
    finally:write_json(out/'status.json',status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path)
    run(p.parse_args().output)
