"""Confirm ranked-pilot endpoints above a specified decided selection win rate."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse
import json
import os
from pathlib import Path
import sys
import time
from rl.experiments.run_opponent_pilot import ROOT, run_stage, write_json
from evaluation.run_final_validation import digest, game_key, metrics

PILOT=ROOT/'logs/dqn-ranked-pbt-20261205'


def main(out, minimum_rate=.6):
    if not 0 <= minimum_rate < 1:
        raise ValueError('Minimum rate must be in [0,1)')
    selected=[]
    archived={m['name'] for m in json.loads((PILOT/'top_three.json').read_text())}
    for f in sorted(PILOT.glob('round_*.json')):
        for m in json.loads(f.read_text())['members']:
            outcomes=m['selection']['outcomes']
            decided=outcomes['win']+outcomes['loss']
            if decided and outcomes['win']/decided > minimum_rate:
                selected.append(dict(name=m['name'],path=m['weight'],sha256=digest(m['weight']),
                    selection=m['selection'],already_queued=m['name'] in archived))
    if not selected:
        raise ValueError('No eligible models')
    opponents=PILOT/'confirmation_opponents.json'
    pool=[dict(path=p,sha256=digest(p)) for p in json.loads(opponents.read_text())]
    out.mkdir(parents=True,exist_ok=False)
    status=dict(status='waiting',stage='waiting_for_original_confirmation',supervisor_pid=os.getpid(),stages={})
    write_json(out/'protocol.json',dict(models=selected,opponents=pool,seeds=[99000,99001],max_pieces=500,
        games_per_model=78,additional_games=78*sum(not m['already_queued'] for m in selected),
        rule=f'Strict wins/(wins+losses)>{minimum_rate} on33-game selection; caps excluded.',
        caveat='Follow-up lineup requested after selection was inspected; confirmation seeds reused for matched comparison. No training.'))
    write_json(out/'status.json',status)
    try:
        started=time.monotonic()
        while True:
            parent=json.loads((PILOT/'status.json').read_text())
            if parent['status']=='complete':break
            if parent['status']=='failed':raise RuntimeError('Original confirmation failed')
            if time.monotonic()-started>48*3600:raise TimeoutError('Original run did not finish within48h')
            time.sleep(20)
        results={f.parent.name:json.loads(f.read_text()) for f in (PILOT/'confirmation').glob('*/results.json')}
        def summarize():
            reference={game_key(g) for g in results['seed2_140k']['games']}
            summary={}
            for name,data in results.items():
                games=data['games']
                if not data['complete'] or len(games)!=78 or len({game_key(g) for g in games})!=78 or {game_key(g) for g in games}!=reference:
                    raise ValueError('Incomplete or unmatched panel: '+name)
                groups={}
                for g in games:
                    for key in ['profile/'+g['profile'],'opponent/'+g['opponent'],
                                'matchup/'+g['opponent']+'/'+g['profile']]:
                        groups.setdefault(key,[]).append(g)
                summary[name]=dict(overall=metrics(games),groups={k:metrics(v) for k,v in groups.items()})
            write_json(out/'summary.json',summary)
        summarize()
        status['status']='running'
        for m in selected:
            if digest(m['path'])!=m['sha256']:raise RuntimeError('Candidate changed while waiting')
            if m['already_queued']:
                if m['name'] not in results:raise RuntimeError('Missing archived panel')
                continue
            if any(digest(e['path'])!=e['sha256'] for e in pool):raise RuntimeError('Opponent weights changed')
            folder=out/m['name']
            run_stage(out,status,m['name'],[sys.executable,'-u','-m','rl.experiments.run_opponent_pilot',
                '--panel-model',m['path'],'--panel-opponents',str(opponents),'--panel-seed','99000',
                '--panel-episodes','2','--panel-max-pieces','500','--output',str(folder/'results.json')],folder)
            if digest(m['path'])!=m['sha256']:raise RuntimeError('Candidate changed during evaluation')
            results[m['name']]=json.loads((folder/'results.json').read_text());summarize()
        status.update(status='complete',stage='complete',child_pid=None)
    except BaseException as error:
        status.update(status='failed',error=repr(error));raise
    finally:
        write_json(out/'status.json',status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--minimum-rate',type=float,default=.6)
    args=p.parse_args();main(args.output.resolve(),args.minimum_rate)
