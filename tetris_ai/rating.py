"""Persistent, versioned competitive ladder; no dependency on experiment scripts."""
import hashlib
import json
import math
import sqlite3
from pathlib import Path

ANCHOR = 'heuristic_balanced_v1'
SCALE = 400 / math.log(10)
PROTOCOL = 'multiplayer-equal-pps-v1'
PROFILES = ('balanced', 'combo', 'pressure')
CAP = 1000


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def connect(path, protocol=PROTOCOL):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA foreign_keys=ON')
    db.executescript('''
    CREATE TABLE IF NOT EXISTS competitors(
        id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE, kind TEXT NOT NULL,
        path TEXT, active INTEGER NOT NULL DEFAULT 1);
    CREATE TABLE IF NOT EXISTS merged_models(
        id TEXT PRIMARY KEY, name TEXT NOT NULL,
        target TEXT NOT NULL REFERENCES competitors(id));
    CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS games(
        first TEXT NOT NULL REFERENCES competitors(id),
        second TEXT NOT NULL REFERENCES competitors(id),
        profile TEXT NOT NULL, seed INTEGER NOT NULL,
        outcome TEXT NOT NULL CHECK(outcome IN ('win','loss','draw','capped')),
        details TEXT NOT NULL,
        PRIMARY KEY(first,second,profile,seed), CHECK(first <> second));
    ''')
    with db:
        db.execute("INSERT OR IGNORE INTO metadata VALUES('protocol',?)", (protocol,))
        if db.execute("SELECT value FROM metadata WHERE key='protocol'").fetchone()[0] != protocol:
            raise ValueError('Incompatible ladder protocol; use a separate database')
        for style in ('balanced', 'aggressive', 'defensive'):
            name = f'heuristic_{style}_v1'
            db.execute("INSERT OR IGNORE INTO competitors(id,name,kind) VALUES(?,?,'heuristic')", (name,name))
    return db


def register(db, path, name=None):
    path = Path(path).resolve()
    ident = digest(path)
    name = name or path.parent.name
    with db:
        alias = db.execute('SELECT target FROM merged_models WHERE id=?', (ident,)).fetchone()
        if alias:
            raise ValueError(f'Model already merged into {alias[0]}; register the retained weights instead')
        old = db.execute('SELECT * FROM competitors WHERE id=?', (ident,)).fetchone()
        if old:
            db.execute('UPDATE competitors SET path=?,active=1 WHERE id=?', (str(path),ident))
        else:
            db.execute("INSERT INTO competitors(id,name,kind,path) VALUES(?,?,'cnn',?)", (ident,name,str(path)))
    return ident


def resolve(db, name):
    row = db.execute('SELECT * FROM competitors WHERE name=? OR id=?', (name,name)).fetchone()
    if row is None:
        raise ValueError(f'Unknown competitor: {name}')
    return dict(row)


def retire(db, name):
    row = resolve(db,name)
    with db:
        db.execute('UPDATE competitors SET active=0 WHERE id=?', (row['id'],))


def merge(db, source, target, *, dry_run=False, prefer_target=False):
    """Merge manually confirmed equivalent policies, preserving seat order.

    Conflicting outcomes abort unless explicitly authorized. Existing target
    records (including their metrics) take precedence over overlapping records.
    """
    db.execute('BEGIN IMMEDIATE')
    try:
        src, dst = resolve(db, source), resolve(db, target)
        a, b = src['id'], dst['id']
        if a == b or src['kind'] != 'cnn' or dst['kind'] != 'cnn':
            raise ValueError('Merge requires two distinct CNN identities')
        if not dst['active']:
            raise ValueError('Retained model must be active')
        report = dict(source=src['name'], target=dst['name'], transferred=0,
                      duplicates=0, self_matches=0, conflicts=0, dry_run=dry_run)
        games = list(db.execute('SELECT * FROM games WHERE first=? OR second=?', (a,a)))
        for g in games:
            first = b if g['first']==a else g['first']
            second = b if g['second']==a else g['second']
            if first == second:
                report['self_matches'] += 1
                continue
            key = (first,second,g['profile'],g['seed'])
            prior = db.execute('SELECT outcome FROM games WHERE first=? AND second=? AND profile=? AND seed=?',key).fetchone()
            if prior:
                report['duplicates'] += 1
                if prior['outcome'] != g['outcome']:
                    report['conflicts'] += 1
                continue
            report['transferred'] += 1
            db.execute('INSERT INTO games VALUES(?,?,?,?,?,?)', (*key,g['outcome'],g['details']))
        if dry_run:
            db.rollback()
            return report
        if report['conflicts'] and not prefer_target:
            raise ValueError(f"{report['conflicts']} conflicting outcomes; no changes made. Review with --dry-run, then use --prefer-target only if appropriate.")
        db.execute('DELETE FROM games WHERE first=? OR second=?',(a,a))
        db.execute('UPDATE merged_models SET target=? WHERE target=?',(b,a))
        db.execute('INSERT INTO merged_models VALUES(?,?,?)',(a,src['name'],b))
        db.execute('DELETE FROM competitors WHERE id=?',(a,))
        db.commit()
        return report
    except BaseException:
        db.rollback()
        raise


def record(db, first, second, profile, seed, outcome, details=None):
    if first == second or profile not in PROFILES or outcome not in ('win','loss','draw','capped'):
        raise ValueError('Invalid rated game')
    payload = json.dumps(details or {}, sort_keys=True, allow_nan=False)
    with db:
        prior = db.execute('SELECT outcome FROM games WHERE first=? AND second=? AND profile=? AND seed=?', (first,second,profile,seed)).fetchone()
        if prior:
            if prior[0] != outcome:
                raise ValueError('Conflicting result for existing match key')
            return False
        db.execute('INSERT INTO games VALUES(?,?,?,?,?,?)', (first,second,profile,seed,outcome,payload))
    return True


def fit(db, prior_sd=600., *, anchor=ANCHOR):
    """Penalized logistic likelihood; caps/draws omitted from rating.
    Hessian errors are model-based, not independent-seed confidence intervals.
    Unconnected competitors receive no rating.
    """
    import numpy as np
    if not math.isfinite(prior_sd) or prior_sd <= 0:
        raise ValueError('Positive finite prior SD required')
    competitors = [dict(r) for r in db.execute('SELECT * FROM competitors ORDER BY id')]
    games = list(db.execute('SELECT * FROM games'))
    ids = [r['id'] for r in competitors]
    edges = {i:set() for i in ids}
    counts = {i:dict(wins=0,losses=0,draws=0,caps=0) for i in ids}
    pairs = {}
    for g in games:
        a,b,o = g['first'],g['second'],g['outcome']
        if o in ('win','loss'):
            edges[a].add(b); edges[b].add(a)
            winner,loser = (a,b) if o=='win' else (b,a)
            counts[winner]['wins'] += 1; counts[loser]['losses'] += 1
            key = tuple(sorted((a,b)))
            pair = pairs.setdefault(key,[0,0])
            pair[int(winner != key[0])] += 1
        else:
            for i in (a,b): counts[i]['caps' if o=='capped' else 'draws'] += 1
    if anchor not in edges:raise ValueError('Unknown rating anchor')
    connected={anchor}; pending=[anchor]
    while pending:
        for other in edges[pending.pop()] - connected:
            connected.add(other); pending.append(other)
    free=sorted(connected-{anchor}); index={i:j for j,i in enumerate(free)}
    rows=[]; wins=[]; totals=[]
    for (a,b),(w,l) in pairs.items():
        if a not in connected: continue
        x=np.zeros(len(free))
        if a != anchor: x[index[a]]=1.
        if b != anchor: x[index[b]]=-1.
        rows.append(x); wins.append(w); totals.append(w+l)
    theta=np.zeros(len(free)); ridge=(SCALE/prior_sd)**2
    if free:
        X=np.asarray(rows); w=np.asarray(wins); n=np.asarray(totals)
        def objective(t):
            z=X@t
            # Separate wins and losses to avoid cancellation for large logits.
            return float(np.sum(w*np.logaddexp(0,-z)+(n-w)*np.logaddexp(0,z))+ridge*(t@t)/2)

        def derivatives(t):
            z=X@t
            p=np.exp(-np.logaddexp(0,-z))
            q=np.exp(-np.logaddexp(0,z))
            grad=X.T@((n-w)*p-w*q)+ridge*t
            H=X.T@((n*p*q)[:,None]*X)+ridge*np.eye(len(free))
            return grad,H

        for _ in range(200):
            grad,H=derivatives(theta)
            delta=np.linalg.solve(H,grad)
            # 1e-7 logit units are less than 0.000018 Elo.
            if np.max(np.abs(delta)) <= 1e-7:
                break
            value=objective(theta)
            decrement=float(grad@delta)
            slack=16*np.finfo(float).eps*max(1.,abs(value))
            alpha=1.
            for _ in range(50):
                candidate=theta-alpha*delta
                if objective(candidate) <= value-1e-4*alpha*decrement+slack:
                    theta=candidate
                    break
                alpha*=.5
            else:
                raise RuntimeError('Rating line search failed')
        else:
            raise RuntimeError('Rating fit did not converge')
        _,H=derivatives(theta)
        se=np.sqrt(np.diag(np.linalg.inv(H)))*SCALE
    output=[]
    for r in competitors:
        i=r['id']; c=counts[i]; j=index.get(i)
        elo=1000. if i==anchor else (1000.+SCALE*float(theta[j]) if j is not None else None)
        error=0. if i==anchor else (float(se[j]) if j is not None else None)
        output.append(dict(**r,**c,elo=elo,rating_se=error,decided=c['wins']+c['losses']))
    return sorted(output,key=lambda r:(r['elo'] is None,-(r['elo'] or 0),r['name']))
