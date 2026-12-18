"""Fit symmetric win probabilities using paired ladder statistics, without playing games."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sqlite3

import numpy as np

FEATURES = ['generated_app', 'sent_app', 'lines_per_piece', 'peak_holes']
HOLDOUT = ('s1_round_', 's5_round_', 'context-ranked-pbt-')


def read_games(db):
    with sqlite3.connect(db.resolve().as_uri()+'?mode=ro', uri=True) as conn:
        rows = conn.execute("""SELECT a.name,b.name,g.seed,g.outcome,g.details
            FROM games g JOIN competitors a ON a.id=g.first JOIN competitors b ON b.id=g.second
            ORDER BY g.seed,a.name,b.name,g.profile""")
        for a,b,seed,result,raw in rows:
            stats = json.loads(raw)
            if 'first' in stats and 'second' in stats:
                yield a,b,seed,result,stats['first'],stats['second']


def features(s):
    return np.array([s[k]/s['pieces'] for k in ('generated','sent','lines')] + [s['peak_holes']])


def profiles(games):
    # Each side is characterized against reference opponents only, including capped games.
    pool = defaultdict(list)
    for a,b,seed,result,x,y in games:
        if seed != 119000:
            continue
        if not b.startswith(HOLDOUT):
            pool[a].append(features(x))
        if not a.startswith(HOLDOUT):
            pool[b].append(features(y))
    return {name:np.mean(rows,axis=0) for name,rows in pool.items()}, {k:len(v) for k,v in pool.items()}


def sigmoid(z):
    return np.exp(-np.logaddexp(0.,-z))


def fit(x,y):
    # RMS scaling without centering or intercept keeps the two seats complementary.
    scale = np.sqrt(np.mean(x*x,axis=0))
    scale[scale==0] = 1.
    z = x/scale
    w = np.zeros(z.shape[1])
    for _ in range(50):
        p = sigmoid(z@w)
        h = z.T @ ((p*(1-p))[:,None]*z) + np.eye(len(w))
        delta = np.linalg.solve(h,z.T@(p-y)+w)
        w -= delta
        if np.linalg.norm(delta)<1e-9:
            return w/scale
    raise ArithmeticError('Logistic fit did not converge')


def metrics(p,y):
    q = np.clip(p,1e-12,1-1e-12)
    return dict(n=len(y),accuracy=float(np.mean(np.where(p==.5,.5,(p>.5)==y))),
                brier=float(np.mean((p-y)**2)),log_loss=float(-np.mean(y*np.log(q)+(1-y)*np.log1p(-q))),
                mean_prediction=float(p.mean()),first_win_rate=float(y.mean()))


def stability(games,model):
    """Estimate seed 119002 decided rates from small samples of disjoint held-out games."""
    samples,targets = defaultdict(list),defaultdict(list)
    refs = model['profiles']
    for a,b,seed,result,x,y in games:
        decided = result in ('win','loss')
        for i,j,s,won in [(a,b,x,result=='win'),(b,a,y,result=='loss')]:
            if not i.startswith(HOLDOUT) or j.startswith(HOLDOUT) or j not in refs:
                continue
            if seed==119001 and decided:
                samples[i].append((features(s),won))
            if seed==119002:
                targets[i].append((refs[j],won if decided else np.nan))
    rng = np.random.default_rng(42)
    w = np.asarray(model['weights']['prior_games'])
    results = {}
    for size in (6,12):
        errors = defaultdict(list)
        for name,rows in sorted(samples.items()):
            if len(rows)<size or not targets[name]:
                continue
            x,y = map(np.asarray,zip(*rows))
            opponents,outcomes = map(np.asarray,zip(*targets[name]))
            if np.isnan(outcomes).all():
                continue
            idx = np.array([rng.choice(len(rows),size,replace=False) for _ in range(500)])
            wins = y[idx].sum(axis=1)
            forecast = sigmoid((x[idx].mean(axis=1)@w)[:,None]-opponents@w).mean(axis=1)
            for method,values in [('raw',wins/size),('laplace',(wins+1)/(size+2)),
                                  ('forecast',forecast),('constant',np.full(500,.5))]:
                errors[method].append(values-np.nanmean(outcomes))
        results[size] = {k:dict(models=len(v),rmse=float(np.sqrt(np.mean(np.square(v)))),
                                mean_within_model_sd=float(np.std(v,axis=1).mean())) for k,v in errors.items()}
    return results


def run(games):
    profile,counts = profiles(games)
    groups = defaultdict(list)
    for a,b,seed,result,x,y in games:
        held = a.startswith(HOLDOUT) or b.startswith(HOLDOUT)
        if seed==119001 and not held:
            group = 'fit'
        elif seed in (119002,119003,119004) and held:
            group = 'test'
        else:
            continue
        if a in profile and b in profile:
            groups[group].append((a,b,result,profile[a]-profile[b],features(x)-features(y)))
    report = dict(paired_games=len(games),profile_games=counts,split_counts={},scores={})
    data = {}
    for group in ('fit','test'):
        rows = groups[group]
        report['split_counts'][group] = {r:sum(v[2]==r for v in rows) for r in ('win','loss','capped','draw')}
        decided = [v for v in rows if v[2] in ('win','loss')]
        a,b,r,x,z = zip(*decided)
        data[group] = (np.array(x),np.array(z),np.array(r)=='win',
                       np.array([not i.startswith('heuristic_') and not j.startswith('heuristic_') for i,j in zip(a,b)]))
    x,z,y,_ = data['fit']
    u,v,t,cnn = data['test']
    weights = {}
    for name,train,test in [('prior_games',x,u),('app_only',x[:,:1],u[:,:1]),('final_totals',z,v)]:
        w = fit(train,y)
        weights[name] = w.tolist()
        p = sigmoid(test@w)
        report['scores'][name] = dict(all=metrics(p,t),cnn_only=metrics(p[cnn],t[cnn]))
    report['scores']['coin_flip'] = dict(all=metrics(np.full(len(t),.5),t))
    model = dict(features=FEATURES,weights=weights,profiles={k:v.tolist() for k,v in profile.items()},
                 target='First side wins conditional on a decided game',holdout_prefixes=HOLDOUT,
                 profile_seed=119000,fit_seed=119001,test_seeds=[119002,119003,119004])
    report['stability'] = stability(games,model)
    return model,report


def predict(model,a,b):
    profiles = model['profiles']
    diff = np.array(profiles[a])-np.array(profiles[b])
    return float(sigmoid(diff@model['weights']['prior_games']))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db',type=Path,default=Path('ratings/ladder.sqlite3'))
    p.add_argument('--output',type=Path,help='New directory for model and scores')
    p.add_argument('--predict',type=Path,help='Saved model.json for a matchup')
    p.add_argument('--players',nargs=2,help='Two ladder names in the saved profiles')
    args = p.parse_args()
    if args.predict:
        if not args.players:
            p.error('--predict needs --players A B')
        model = json.loads(args.predict.read_text())
        a,b = args.players
        if a==b or not {a,b}.issubset(model['profiles']):
            p.error('Choose distinct names from model.json profiles')
        prob = predict(model,a,b)
        print(json.dumps({a:prob,b:1-prob}))
    else:
        if not args.output or args.players:
            p.error('Training requires --output and no --players')
        model,report = run(list(read_games(args.db)))
        args.output.mkdir(parents=True,exist_ok=False)
        for name,obj in [('model',model),('report',report)]:
            (args.output/(name+'.json')).write_text(json.dumps(obj,indent=2,allow_nan=False))
        print(json.dumps(report['split_counts']))
        print(json.dumps(report['scores']))


if __name__=='__main__':
    main()
