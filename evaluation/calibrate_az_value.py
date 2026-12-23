"""Frozen V2 value calibration: fit on complete games, audit on distinct games.

No network training, no automatic calibration application. Fit is a
diagnostic for the value scale used by PUCT, not a win-probability estimate.
"""
import argparse
from pathlib import Path
import numpy as np
import torch

from curriculum.run_curriculum_v6 import atomic_json
from curriculum.distillation.run_dynamic_policy import engine
from evaluation.evaluate_az_panel import roster,search_args
from tetris_ai.az_population import match,load_entry
from tetris_ai.dynamic_policy import load_model,encode_position,pack_batch
from tetris_ai.az_value import base_values
from tetris_ai.rating import digest
from tetris_ai.rules import PROFILES

def fit_affine(pred,target):
    x=np.asarray(pred,dtype=np.float64);y=np.asarray(target,dtype=np.float64)
    if x.shape!=y.shape or x.ndim!=1 or len(x)<2 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Invalid calibration observations')
    if x.std()<1e-8:return None
    scale,bias=np.linalg.lstsq(np.column_stack((x,np.ones(len(x)))),y,rcond=None)[0]
    if not np.isfinite([scale,bias]).all() or scale<=0:return None
    return dict(scale=float(scale),bias=float(bias))

def metrics(x,y):
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    if not len(x):raise ValueError('Empty calibration split')
    return dict(n=len(x),prediction_mean=float(x.mean()),prediction_std=float(x.std()),
        return_mean=float(y.mean()),return_std=float(y.std()),
        mae=float(np.abs(x-y).mean()),rmse=float(np.sqrt(np.square(x-y).mean())),
        correlation=float(np.corrcoef(x,y)[0,1]) if min(x.std(),y.std())>1e-8 else None)

@torch.inference_mode()
def predict(model,rows,device,batch):
    predictions=[]
    for start in range(0,len(rows),batch):
        group=rows[start:start+batch]
        inputs,_=pack_batch([encode_position(r['board'],r['state'],r['actions'],model.canonicalize) for r in group],device)
        _,values=model(*inputs)
        pred=base_values(values.detach().cpu().reshape(-1).numpy(),np.stack([r['board'] for r in group]),model.recovery_weight,getattr(model,'value_target_mode','base'))
        predictions.extend(pred.tolist())
    return predictions

def collect(a,model,opponents,seed):
    x=[];y=[];reports=[]
    for j in range(a.games):
        entry=opponents[j%len(opponents)]
        other=load_entry(entry,a.device)
        seat=j%2
        policies=(model,other) if seat==0 else (other,model)
        rows,details=match(a,*policies,seed+j,list(PROFILES)[j%3],search_seats=(seat,),record_seats=(seat,))
        pred=predict(model,rows,a.device,a.predict_batch)
        targets=[r['return'] for r in rows]
        x.extend(pred);y.extend(targets)
        reports.append(dict(opponent=entry['name'],seed=seed+j,positions=len(rows),metrics=metrics(pred,targets) if rows else None,game=details[seat]))
        print('CALIBRATION',seed+j,entry['name'],details[seat]['outcome'],len(rows),flush=True)
        del other
    return np.asarray(x),np.asarray(y),reports

def main():
    p=argparse.ArgumentParser(description=__doc__);search_args(p)
    p.add_argument('--model',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--games',type=int,default=12,help='Games per fit and audit split')
    p.add_argument('--seed',type=int,default=13500000)
    p.add_argument('--audit-seed',type=int,default=13600000)
    p.add_argument('--predict-batch',type=int,default=32)
    p.add_argument('--heuristics-only',action='store_true')
    a=p.parse_args()
    if min(a.games,a.predict_batch,a.cap,a.threads)<1 or abs(a.seed-a.audit_seed)<a.games:p.error('Positive budgets and disjoint game seed ranges required')
    torch.set_num_threads(a.threads);engine()
    model=load_model(a.model,a.device)
    opponents=[dict(name=n,kind='heuristic') for n in ('balanced','aggressive','defensive')]
    if not a.heuristics_only:opponents+=roster()
    a.output.mkdir(parents=True,exist_ok=False)
    x,y,train=collect(a,model,opponents,a.seed)
    u,v,audit=collect(a,model,opponents,a.audit_seed)
    calibration=fit_affine(x,y)
    result=dict(model_sha256=digest(a.model),opponents=opponents,
        config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
        fit=metrics(x,y),audit=metrics(u,v),calibration=calibration,
        fit_games=train,audit_games=audit)
    if calibration:
        result['fit_adjusted']=metrics(calibration['scale']*x+calibration['bias'],y)
        result['audit_adjusted']=metrics(calibration['scale']*u+calibration['bias'],v)
    atomic_json(a.output/'calibration.json',result)
    print('RESULT',result['calibration'],result.get('audit_adjusted'),flush=True)

if __name__=='__main__':main()
