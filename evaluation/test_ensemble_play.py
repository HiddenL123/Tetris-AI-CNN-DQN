"""Sequential, evaluation-only ensemble screening; no checkpoint modifications."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rl.experiments.run_opponent_pilot import ROOT, REPERTOIRE, panel, write_json
from tetris_ai.model import load_multiplayer_weights


def rank_scores(values):
    """Normalized midranks; equal predictions receive equal scores."""
    values=np.asarray(values,dtype=np.float64)
    if len(values)<=1:
        return np.zeros(len(values))
    order=np.argsort(values,kind='stable')
    result=np.empty(len(values),dtype=np.float64)
    start=0
    while start<len(values):
        end=start+1
        while end<len(values) and values[order[end]]==values[order[start]]:
            end+=1
        result[order[start:end]]=(start+end-1)/2/(len(values)-1)
        start=end
    return result


class Ensemble(nn.Module):
    def __init__(self, models, method):
        super().__init__()
        if method not in ('mean_q','mean_rank'):
            raise ValueError('Unknown aggregation')
        if len({(m.observation_version,m.recovery_weight) for m in models})!=1:
            raise ValueError('Ensemble members need identical observation and potential semantics')
        self.members=nn.ModuleList(models)
        self.method=method
        self.observation_version=models[0].observation_version
        self.recovery_weight=models[0].recovery_weight
        self.reset_metrics()

    def reset_metrics(self):
        self.metrics=dict(decisions=0,member_disagreements=0,changed_v4=0,
                          chose_mixed_on_disagreement=0,chose_third_action=0,
                          member_score_std_sum=[0.,0.],inference_seconds=0.)

    def batch_predict(self, states, device='cpu'):
        if not states:
            return []
        started=time.perf_counter()
        q=np.asarray([m.batch_predict(states,device) for m in self.members],dtype=np.float64)
        if not np.isfinite(q).all():
            raise ValueError('Nonfinite member scores')
        scores=q.mean(axis=0) if self.method=='mean_q' else np.mean([rank_scores(v) for v in q],axis=0)
        first,second=np.argmax(q,axis=1)
        chosen=int(np.argmax(scores))
        m=self.metrics
        m['decisions']+=1
        m['member_disagreements']+=int(first!=second)
        m['changed_v4']+=int(chosen!=first)
        m['chose_mixed_on_disagreement']+=int(first!=second and chosen==second)
        m['chose_third_action']+=int(chosen not in (first,second))
        for i in range(2):m['member_score_std_sum'][i]+=float(q[i].std())
        m['inference_seconds']+=time.perf_counter()-started
        return scores.tolist()


def run(output,episodes=1,cap=500,seed=80000):
    output.mkdir(parents=True,exist_ok=True)
    if (output/'protocol.json').exists():raise ValueError('Output already used')
    paths=[REPERTOIRE/'v4_final.pth',ROOT/'logs/opponent-diversity-20261201-pilot/mixed/model_step105000.pth']
    write_json(output/'protocol.json',dict(members=[str(p) for p in paths],
        policies=['v4','mixed105','mean_q','mean_rank'],seeds=list(range(seed,seed+episodes)),
        games_per_policy=33*episodes,cap=cap,weights=[.5,.5],
        caveat='Small screening panel, no tuning or training. Rank scores are not Q estimates; ignore Q calibration fields for that arm. '
               'Decision diagnostics are on each ensemble own trajectories, not causal evidence of beneficial disagreements.'))
    status=dict(status='running',pid=os.getpid(),stage='loading')
    write_json(output/'status.json',status)
    torch.set_num_threads(4)
    try:
        models=[load_multiplayer_weights(p,'cuda').requires_grad_(False) for p in paths]
        policies=[('v4',models[0]),('mixed105',models[1]),
                  ('mean_q',Ensemble(models,'mean_q').eval()),('mean_rank',Ensemble(models,'mean_rank').eval())]
        summary={}
        for name,policy in policies:
            destination=output/name
            destination.mkdir()
            status.update(stage=name)
            write_json(output/'status.json',status)
            started=time.perf_counter()
            panel(name,destination/'results.json',episodes=episodes,max_pieces=cap,seed_start=seed,learner=policy)
            games=json.loads((destination/'results.json').read_text())['games']
            summary[name]=dict(games=len(games),**{k:sum(g['outcome']==k for g in games) for k in ('win','loss','capped','draw')},
                sent_per_piece=sum(g['sent'] for g in games)/max(1,sum(g['pieces'] for g in games)),
                mean_peak_holes=sum(g['peak_holes'] for g in games)/len(games),seconds=time.perf_counter()-started)
            if isinstance(policy,Ensemble):
                summary[name]['decisions']=policy.metrics
            write_json(output/'summary.json',summary)
            print(name,json.dumps(summary[name]),flush=True)
        status.update(status='complete',stage='complete')
        write_json(output/'status.json',status)
    except BaseException as error:
        status.update(status='failed',error=repr(error))
        write_json(output/'status.json',status)
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--episodes',type=int,default=1)
    p.add_argument('--max-pieces',type=int,default=500)
    p.add_argument('--seed',type=int,default=80000)
    args=p.parse_args()
    if args.episodes<=0 or args.max_pieces<=0:p.error('Positive count/cap required')
    run(args.output,args.episodes,args.max_pieces,args.seed)
