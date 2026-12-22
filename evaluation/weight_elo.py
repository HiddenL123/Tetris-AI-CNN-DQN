"""Experimental weights-only Elo regression from an existing ladder export."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


def cohort(name):
    # Group named experiments, including the elite checkpoints and their recovery descendants.
    for prefixes, label in [
        (('opens_recovery_', 'elite_'), 'elite_and_recovery'),
        (('s1_round_', 's5_round_'), 'rounds'),
        (('combined_prune',), 'combined_prune'),
        (('pilot_', 'ranked_'), 'ranked_pilots'),
        (('context-ranked-pbt-200k-',), 'context_200k'),
        (('context-ranked-pbt-',), 'context_ranked'),
        (('context180k_', 'context_spatial_'), 'context_source'),
        (('dqn_seed', 'old_champion', 'onehot_'), 'earlier_dqn'),
        (('v4_', 'v5_', 'mixed'), 'legacy'),
        (('ppo',), 'ppo')]:
        if name.startswith(prefixes):
            return label
    return name


def features(path,expected=None):
    import torch
    if expected and hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError(f'Weight identity mismatch for {path}')
    obj = torch.load(path,map_location='cpu',weights_only=True)
    arch = obj.get('architecture','classic')
    layers = {}
    for name,t in sorted(obj['state_dict'].items()):
        if not name.endswith(('.weight','.bias','_weight','_bias')) or not t.is_floating_point():
            continue
        x = t.float().numpy().reshape(-1)
        if not np.isfinite(x).all():
            raise ValueError('Invalid weights')
        rms = float(np.sqrt(np.mean(x*x)))+1e-10
        abs_x = np.abs(x)
        layers[name] = [np.log(rms),np.mean(x)/rms,np.mean(abs_x)/rms,
                        np.max(abs_x)/rms,np.mean(abs_x < .1*rms),np.mean(x>0)]
    if not layers:
        raise ValueError('No supported layers')
    # All models share a fixed-length descriptor of per-tensor statistics.
    a = np.array(list(layers.values()),dtype=float)
    desc = np.concatenate([a.mean(0),a.std(0),np.median(a,axis=0)])
    return arch,desc,layers


def train(x,y):
    mu = x.mean(0)
    sd = x.std(0)
    sd[sd<1e-7] = 1.
    z = np.clip((x-mu)/sd,-4,4)
    # Fixed ridge penalty and training-fold-only standardization.
    coef = z.T @ np.linalg.solve(z@z.T+x.shape[1]*.1*np.eye(len(y)),y-y.mean())
    return dict(mean=mu.tolist(),scale=sd.tolist(),coef=coef.tolist(),offset=float(y.mean()))


def predict(fit,x):
    z = np.clip((x-fit['mean'])/fit['scale'],-4,4)
    return fit['offset']+z@fit['coef']


def evaluate(x,y,groups,arch):
    scores = np.zeros((len(y),3))
    for group in sorted(set(groups)):
        test = groups==group
        if test.all():
            raise ValueError('Need at least two different groups')
        scores[test,0] = y[~test].mean()
        for i in np.flatnonzero(test):
            peers = (~test)&(arch==arch[i])
            scores[i,1] = y[peers].mean() if peers.any() else scores[i,0]
        scores[test,2] = predict(train(x[~test],y[~test]),x[test])
    metrics = {}
    for key,v in zip(['mean','architecture_mean','weights'],scores.T):
        metrics[key]=dict(mae=float(np.mean(abs(v-y))),rmse=float(np.sqrt(np.mean((v-y)**2))))
    metrics['weights']['spearman'] = float(spearmanr(scores[:,2],y).statistic) if np.ptp(scores[:,2]) and np.ptp(y) else None
    return dict(n=len(y),groups=len(set(groups)),**metrics),scores


def run(roster,out):
    with roster.open(encoding='utf-8-sig') as f:
        rows = [r for r in csv.DictReader(f)
                if r['active'] == '1' and r['path'] and r['elo']]
    if len({r['id'] for r in rows})!=len(rows):
        raise ValueError('Duplicate identities')
    data=[features(Path(r['path']),r['id']) for r in rows]
    arch=np.array([d[0] for d in data])
    x=np.stack([d[1] for d in data])
    y=np.array([float(r['elo']) for r in rows])
    groups=np.array([cohort(r['name']) for r in rows])
    stats,scores=evaluate(x,y,groups,arch)
    report={'experiment_holdout':stats,'architecture_holdout':evaluate(x,y,arch,arch)[0]}
    model={'global':train(x,y),'training_hashes':[r['id'] for r in rows]}
    champion='combined_pruned_v1'
    mask=arch==champion
    local={}
    if len(set(groups[mask]))>=2:
        keys=sorted(set.intersection(*(set(layers) for a,_,layers in data if a==champion)))
        matrix=np.array([[v for key in keys for v in d[key]] for a,_,d in data if a==champion])
        report[champion],folds=evaluate(matrix,y[mask],groups[mask],arch[mask])
        local=dict(zip(np.flatnonzero(mask),folds[:,2]))
        model[champion]=dict(keys=keys,fit=train(matrix,y[mask]))
    out.mkdir(parents=True,exist_ok=False)
    with (out/'heldout.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['model','architecture','group','elo','elo_se','mean','architecture_mean','weights','within_pruned'])
        for i,r in enumerate(rows):
            writer.writerow([r['name'],arch[i],groups[i],y[i],r['rating_se'],*scores[i],local.get(i)])
    for name,d in [('model',model),('report',report)]:
        (out/(name+'.json')).write_text(json.dumps(d,indent=2,allow_nan=False))
    print(json.dumps(report,indent=2))


def main():
    import torch
    torch.set_num_threads(1)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--roster',type=Path,default=Path('ratings/leaderboard.csv'))
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--output',type=Path,help='Train into a new directory')
    mode.add_argument('--predict',type=Path,help='Saved model.json')
    p.add_argument('--weights',type=Path,help='Trusted policy weights for prediction')
    a=p.parse_args()
    if a.output:
        if a.output.exists() or a.weights:
            p.error('Use an unused output directory without --weights')
        run(a.roster,a.output)
    else:
        if not a.weights:
            p.error('Prediction requires --weights')
        model=json.loads(a.predict.read_text())
        arch,x,layers=features(a.weights)
        result=dict(architecture=arch,weights_elo=float(predict(model['global'],x)),
                    training_member=hashlib.sha256(a.weights.read_bytes()).hexdigest() in model['training_hashes'])
        if arch in model and 'keys' in model[arch]:
            spec=model[arch]
            z=np.array([v for k in spec['keys'] for v in layers[k]])
            result['within_pruned']=float(predict(spec['fit'],z))
        print(json.dumps(result))


if __name__=='__main__':
    main()
