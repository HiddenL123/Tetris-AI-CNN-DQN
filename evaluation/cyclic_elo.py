"""Read-only mElo2 comparison on recorded, active ladder pairings."""
import argparse
import csv
import json
import sqlite3
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from tetris_ai.rating import ANCHOR, PROTOCOL, SCALE


def read_ladder(path):
    db = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
    try:
        db.execute('BEGIN')
        if db.execute("SELECT value FROM metadata WHERE key='protocol'").fetchone() != (PROTOCOL,):
            raise ValueError('Incompatible ladder protocol')
        names = dict(db.execute('SELECT id,name FROM competitors WHERE active=1 ORDER BY id'))
        ids = {key:i for i,key in enumerate(names)}
        games = []
        for a,b,seed,result in db.execute('SELECT first,second,seed,outcome FROM games'):
            if a not in ids or b not in ids:
                continue
            i,j = ids[a],ids[b]
            if i>j:
                i,j = j,i
                result = {'win':'loss','loss':'win'}.get(result,result)
            games.append((i,j,seed,result))
        return names,ids[ANCHOR],games
    finally:
        db.close()


def aggregate(games):
    return Counter((i,j) if result=='win' else (j,i)
                   for i,j,_,result in games if result in ('win','loss'))


def connected(wins,anchor):
    found = {anchor}
    while True:
        more = {v for pair in wins if found.intersection(pair) for v in pair}
        if more <= found:
            return found
        found.update(more)


def logit(params,i,j):
    r,x,y = params
    return r[i]-r[j]+x[i]*y[j]-y[i]*x[j]


def fit(n,anchor,wins,penalty=2.,starts=8):
    """Penalized Bradley-Terry and rank-two skew interaction in natural log-odds."""
    pairs = sorted(wins)
    if not pairs or penalty<=0 or not np.isfinite(penalty) or starts<1:
        raise ValueError('Need decided games, positive regularization and at least one start')
    i,j = np.array(pairs).T
    counts = np.array([wins[p] for p in pairs])
    ridge = np.array([(SCALE/600.)**2,penalty,penalty])[:,None]

    def objective(flat):
        params = flat.reshape(3,n)
        r,x,y = params
        z = logit(params,i,j)
        value = counts @ np.logaddexp(0.,-z) + .5*np.sum(ridge*params**2)
        g = -counts*expit(-z)
        def diff(u,v):
            return np.bincount(i,g*u,n)-np.bincount(j,g*v,n)
        grad = np.array([diff(1,1),diff(y[j],y[i]),diff(-x[j],-x[i])])+ridge*params
        grad[0,anchor] = 0.
        return value,grad.ravel()

    def solve(initial):
        res = minimize(objective,initial.ravel(),method='L-BFGS-B',jac=True,
                       options=dict(ftol=1e-13,gtol=1e-8,maxiter=1500))
        if not res.success or not np.isfinite(res.fun):
            raise RuntimeError(res.message)
        return res
    # Zero interaction is stationary and recovers the ordinary ladder exactly.
    baseline = solve(np.zeros((3,n)))
    bt = baseline.x.reshape(3,n)
    best = baseline
    rng = np.random.default_rng(121)
    for _ in range(starts):
        initial = bt.copy()
        initial[1:] = rng.normal(0,.2,(2,n))
        candidate = solve(initial)
        if candidate.fun < best.fun:
            best = candidate
    return bt,best.x.reshape(3,n)


def validate(n,anchor,games,penalty):
    """Hold out both seats and all profiles for a seed. Never predict a new pair."""
    scores = []
    for seed in sorted({g[2] for g in games}):
        train = aggregate(g for g in games if g[2]!=seed)
        known = connected(train,anchor)
        test = aggregate(g for g in games if g[2]==seed)
        pairs = [(i,j) for i,j in test if i in known and j in known and train[i,j]+train[j,i]]
        if not pairs:
            continue
        i,j = np.array(pairs).T
        counts = np.array([test[p] for p in pairs])
        row = dict(seed=seed,games=int(counts.sum()),pairs=len({tuple(sorted(p)) for p in pairs}))
        for key,params in zip(('bt','melo'),fit(n,anchor,train,penalty)):
            z = logit(params,i,j)
            row[key+'_logloss'] = float(np.average(np.logaddexp(0.,-z),weights=counts))
            row[key+'_brier'] = float(np.average(expit(-z)**2,weights=counts))
        scores.append(row)
    if not scores:
        return dict(games=0,folds=[])
    return dict(games=sum(r['games'] for r in scores),folds=scores,
                **{k:float(np.average([r[k] for r in scores],weights=[r['games'] for r in scores]))
                   for k in scores[0] if k.endswith(('_logloss','_brier'))})


def cycles(names,wins,edges,games):
    """Enumerate strict three-way majorities only on observed triangles."""
    triangles = 0
    rows = []
    by_seed = [aggregate(g for g in games if g[2]==seed) for seed in sorted({g[2] for g in games})]
    for a,b,c in combinations(range(len(names)),3):
        if not all((i,j) in edges for i,j in [(a,b),(b,c),(c,a)]):
            continue
        triangles += 1
        if wins[b,a]>wins[a,b]:
            b,c = c,b
        ring = [(a,b),(b,c),(c,a)]
        if not all(wins[i,j]>wins[j,i] for i,j in ring):
            continue
        shared = [w for w in by_seed if all(w[i,j]+w[j,i] for i,j in ring)]
        rows.append(dict(a=names[a],b=names[b],c=names[c],
                         records=' / '.join(f'{wins[i,j]}-{wins[j,i]}' for i,j in ring),
                         weakest_rate=min(wins[i,j]/(wins[i,j]+wins[j,i]) for i,j in ring),
                         min_decided=min(wins[i,j]+wins[j,i] for i,j in ring),
                         shared_seeds=len(shared),
                         matching_seeds=sum(all(w[i,j]>w[j,i] for i,j in ring) for w in shared),
                         fitted_cycle=all(edges[i,j]>.5 for i,j in ring)))
    return triangles,sorted(rows,key=lambda r:(-r['weakest_rate'],-r['min_decided']))


def analyze(path,penalty):
    roster,anchor,games = read_ladder(path)
    names = list(roster.values())
    wins = aggregate(games)
    known = connected(wins,anchor)
    bt,me = fit(len(names),anchor,wins,penalty)
    results = Counter((i,j,r) for i,j,_,r in games)
    counts = Counter(g[3] for g in games)
    edges,matchups = {},[]
    for i,j in sorted({(a,b) for a,b,_,_ in games}):
        if i not in known or j not in known or not wins[i,j]+wins[j,i]:
            continue
        prob = float(expit(logit(me,i,j)))
        edges[i,j],edges[j,i] = prob,1-prob
        matchups.append(dict(a=names[i],b=names[j],wins=wins[i,j],losses=wins[j,i],
                             caps=results[i,j,'capped'],draws=results[i,j,'draw'],
                             bt_p=float(expit(logit(bt,i,j))),melo_p=prob,
                             interaction_elo=float(SCALE*(me[1,i]*me[2,j]-me[2,i]*me[1,j]))))
    triangles,rings = cycles(names,wins,edges,games)
    ranking = []
    for i in sorted(known,key=lambda i:-me[0,i]):
        ranking.append(dict(name=names[i],bt=1000+SCALE*bt[0,i],melo_base=1000+SCALE*me[0,i],
                            opponents=sum(a==i for a,b in edges),
                            wins=sum(v for (a,b),v in wins.items() if a==i),
                            losses=sum(v for (a,b),v in wins.items() if b==i),
                            caps=sum(i in (a,b) and r=='capped' for a,b,_,r in games),
                            draws=sum(i in (a,b) and r=='draw' for a,b,_,r in games)))
    report = dict(active=len(names),rated=len(known),games=len(games),decided=sum(wins.values()),
                  caps=counts['capped'],draws=counts['draw'],
                  decided_pairs=len(matchups),triangles=triangles,majority_cycles=len(rings),
                  cycles_with_multiple_shared_seeds=sum(r['shared_seeds']>=2 for r in rings),
                  repeated_cycles=sum(r['matching_seeds']>=2 for r in rings),
                  majority_cycles_also_fitted=sum(r['fitted_cycle'] for r in rings),penalty=penalty,
                  validation=validate(len(names),anchor,games,penalty))
    return report,ranking,matchups,rings


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db',type=Path,default=Path('ratings/ladder.sqlite3'))
    p.add_argument('--output',type=Path,required=True,help='New report directory')
    p.add_argument('--penalty',type=float,default=2.,help='L2 precision on matchup coordinates')
    args = p.parse_args()
    if args.output.exists():
        p.error('Choose a new report directory')
    report,ranking,matchups,rings = analyze(args.db,args.penalty)
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    for name,rows in [('ratings',ranking),('matchups',matchups),('cycles',rings)]:
        with (args.output/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]) if rows else
                                    ['a','b','c','records','weakest_rate','min_decided','shared_seeds',
                                     'matching_seeds','fitted_cycle'])
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
