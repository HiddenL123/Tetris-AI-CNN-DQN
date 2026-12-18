"""Append the user-requested DQN runner-up after an already running seven-model queue."""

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
from rl.experiments.run_opponent_pilot import ROOT,run_stage,write_json
from evaluation.run_final_validation import digest,analyze,metrics


def main(out):
    name='dqn_pbt_seed1_140k'
    path=ROOT/'logs/dqn-pbt-20261204/lr1e-05_seed1/round_140000/training/model_final.pth'
    entry=dict(name=name,path=str(path),sha256=digest(path),opponent_blind=False)
    request=dict(status='waiting',pid=os.getpid(),model=entry,
        reason='User requested top checkpoints, including same-learner130k and140k, not just distinct learners.')
    marker=out/'extension_status.json'
    if marker.exists():raise ValueError('Extension already registered')
    write_json(marker,request)
    started=time.monotonic()
    try:
        while True:
            state=json.loads((out/'status.json').read_text())
            if state['status']=='complete':break
            if state['status']=='failed':raise RuntimeError('Original validation failed')
            if time.monotonic()-started>24*3600:raise TimeoutError('Original queue did not finish within24h')
            time.sleep(20)
        if digest(path)!=entry['sha256']:raise RuntimeError('Candidate changed while waiting')
        protocol=json.loads((out/'protocol.json').read_text())
        if any(m['name']==name for m in protocol['models']):raise ValueError('Candidate already included')
        write_json(out/'protocol_initial.json',protocol)
        protocol['models'].append(entry);protocol['total_games']=330*len(protocol['models'])
        protocol['extension_reason']=request['reason'];write_json(out/'protocol.json',protocol)
        state.update(status='running',supervisor_pid=os.getpid())
        request['status']='running';write_json(marker,request)
        folder=out/name
        run_stage(out,state,name,[sys.executable,'-u','-m','rl.experiments.run_opponent_pilot','--panel-model',str(path),
            '--panel-episodes','10','--panel-seed','95000','--panel-max-pieces','500',
            '--output',str(folder/'results.json')],folder)
        results={}
        for model in protocol['models']:
            data=json.loads((out/model['name']/'results.json').read_text())
            if not data['complete'] or len(data['games'])!=330:raise RuntimeError('Incomplete panel')
            if digest(model['path'])!=model['sha256']:raise RuntimeError('Candidate weights changed')
            results[model['name']]=data
        write_json(out/'progress_summary.json',{n:metrics(d['games']) for n,d in results.items()})
        write_json(out/'analysis.json',analyze(results))
        state.update(status='complete',stage='complete',child_pid=None);write_json(out/'status.json',state)
        request['status']='complete';write_json(marker,request)
    except BaseException as error:
        request.update(status='failed',error=repr(error));write_json(marker,request)
        if request.get('status')=='failed' and 'protocol' in locals():
            state.update(status='failed',error=repr(error));write_json(out/'status.json',state)
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    main(p.parse_args().output.resolve())
