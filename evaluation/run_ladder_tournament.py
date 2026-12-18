"""Bounded, incremental rating tournament; full round robin is opt-in."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse
import csv
import itertools
import json
from contextlib import closing
from pathlib import Path

from tetris_ai import rating
from evaluation.run_ladder import load_policy, play, missing_games, print_leaderboard


def discover(root):
    """Archive convention: <name>/model.pth; also accept loose .pth weights."""
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f'Archive directory does not exist: {root}')
    paths = set(root.rglob('model.pth')) | set(root.glob('*.pth'))
    return sorted(p for p in paths if p.is_file() and p.resolve().is_relative_to(root)
                  and not p.name.lower().startswith('checkpoint'))


def register_archive(db, root):
    root = Path(root).resolve()
    paths = discover(root)
    if not paths:
        raise ValueError(f'No archived model.pth or loose .pth weights in {root}')
    competitors = {}
    for path in paths:
        ident = rating.digest(path)
        if db.execute('SELECT 1 FROM merged_models WHERE id=?',(ident,)).fetchone():
            print(f'Skip merged duplicate: {path}',flush=True)
            continue
        if ident in competitors:
            print(f'Skip duplicate weights: {path}', flush=True)
            continue
        existing = db.execute('SELECT * FROM competitors WHERE id=?', (ident,)).fetchone()
        if existing and not existing['active']:
            print(f'Skip retired model: {existing["name"]}', flush=True)
            continue
        name = path.stem if path.parent == root else path.parent.relative_to(root).as_posix()
        if existing:
            name = existing['name']
        else:
            clash = db.execute('SELECT id FROM competitors WHERE name=?', (name,)).fetchone()
            if clash:
                name += '@' + ident[:12]
        registered = rating.register(db, path, name)
        competitors[registered] = rating.resolve(db, registered)
    if not competitors:
        raise ValueError('No active archived competitors')
    return list(competitors.values())


def plan(db, models, seed, seeds, opponents_per_model=4, max_games=1200,
         full_round_robin=False, refine_pairs=0):
    """Select seed-complete pair blocks using existing results and current Elo.

    Historical games remain in the fit. Coverage counts complete six-game seed
    blocks, including earlier seeds. Caps count for coverage but not Elo.
    The per-invocation game budget is a hard ceiling; blocks are not split.
    """
    if seeds < 1 or opponents_per_model < 1 or max_games < 1 or refine_pairs < 0:
        raise ValueError('Positive seeds, opponents and budget required; refinement must be nonnegative')
    heuristics = [dict(r) for r in db.execute("SELECT * FROM competitors WHERE kind='heuristic' AND active=1 ORDER BY id")]
    roster = {m['id']: m for m in models + heuristics}
    cnn = sorted(m['id'] for m in models)
    fitted = {r['id']: r for r in rating.fit(db)}
    if full_round_robin:
        pairs = list(itertools.combinations(sorted(roster), 2))
        pairs.sort(key=lambda p: (rating.ANCHOR not in p, p))
    else:
        pairs = list(itertools.combinations(cnn, 2))
    # A seed block must contain both seats and every profile.
    blocks = {}
    for g in db.execute('SELECT first,second,profile,seed FROM games'):
        key = tuple(sorted((g['first'],g['second'])))
        if not all(i in roster for i in key): continue
        blocks.setdefault(key, {}).setdefault(g['seed'], set()).add((g['first'],g['second'],g['profile']))
    complete = {p: {s for s, rows in groups.items() if len(rows)==6}
                for p, groups in blocks.items()}
    def pair(a,b): return tuple(sorted((a,b)))
    def pending(p, extra=False):
        done = complete.get(p,set())
        if extra:
            # Refinement uses fresh seed blocks, never replays completed games.
            ss = seed
            selected=[]
            while len(selected)<seeds:
                if ss not in done: selected.append(ss)
                ss+=1
        else:
            needed=max(0,seeds-len(done))
            selected=[]
            ss=seed
            while len(selected)<needed:
                if ss not in done: selected.append(ss)
                ss+=1
        return [g for ss in selected for g in missing_games(db,*p,ss,1)]
    schedule=[]; used=0; chosen=set()
    def add(p, extra=False, exact=False):
        nonlocal used
        if p in chosen: return False
        games=list(missing_games(db,*p,seed,seeds)) if exact else pending(p,extra)
        if not games or used+len(games)>max_games: return False
        schedule.append((roster[p[0]],roster[p[1]],games))
        used+=len(games); chosen.add(p)
        return True
    if full_round_robin:
        for p in pairs: add(p,exact=True)
        return schedule
    def elo(i):
        v=fitted[i]['elo']; return 1000. if v is None else v
    def uncertainty(i):
        v=fitted[i]['rating_se']; return 600. if v is None else v
    # Connect unrated models to the historical scale. A retired anchor is not
    # needed if another active competitor already has an anchored rating.
    connected=[i for i in roster if fitted[i]['elo'] is not None]
    for i in sorted(roster):
        if fitted[i]['elo'] is not None: continue
        refs=[j for j in connected if j!=i and pending(pair(i,j))]
        refs.sort(key=lambda j:(abs(elo(i)-elo(j)), uncertainty(j), j))
        if refs: add(pair(i,refs[0]))
        elif not connected:
            print('Warning: no active rated reference; restore a historical bridge to anchor ratings.',flush=True)
            break
    # Each CNN gets a small number of distinct CNN opponents, not just weak
    # heuristic baselines. Existing full pair blocks count toward the target.
    target=min(opponents_per_model,max(0,len(cnn)-1))
    degree={i:0 for i in cnn}
    for p in pairs:
        if len(complete.get(p,set()))>=seeds or p in chosen:
            for i in p: degree[i]+=1
    while True:
        candidates=[p for p in pairs if p not in chosen and len(complete.get(p,set()))<seeds
                    and any(degree[i]<target for i in p)]
        if not candidates: break
        # Prefer covering two under-tested models, then the least-covered
        # models, then nearby Elo and high uncertainty. Deterministic ties.
        candidates.sort(key=lambda p:(-sum(degree[i]<target for i in p),
            min(degree[i] for i in p), abs(elo(p[0])-elo(p[1])),
            -sum(uncertainty(i) for i in p),p))
        for p in candidates:
            if add(p):
                for i in p: degree[i]+=1
                break
        else: break
    # Optional extra evidence for close, uncertain matchups, using fresh blocks.
    refinements=0
    for p in sorted(pairs,key=lambda p:(abs(elo(p[0])-elo(p[1])),
                                        -sum(uncertainty(i) for i in p),p)):
        if refinements>=refine_pairs: break
        if all(fitted[i]['elo'] is not None for i in p) and add(p,extra=True):
            refinements+=1
    return schedule


def elite_plan(db, models, seed, seeds, max_games, top=6, names=None):
    """Dense round robin on a fixed seed window; retain global anchored fit."""
    if seeds < 1 or max_games < 1 or top < 2:
        raise ValueError('Elite mode requires at least two models and positive seeds/budget')
    available = {m['id']: m for m in models}
    fitted = {r['id']: r for r in rating.fit(db)}
    if names:
        roster = [rating.resolve(db, name) for name in names]
        if len(roster) < 2 or len({m['id'] for m in roster}) != len(roster):
            raise ValueError('Specify at least two distinct elite competitors')
        if any(m['id'] not in available or fitted[m['id']]['elo'] is None for m in roster):
            raise ValueError('Elite competitors must be active archived CNNs with anchored ratings')
    else:
        roster = [available[r['id']] for r in rating.fit(db)
                  if r['id'] in available and r['elo'] is not None][:top]
        if len(roster) < 2:
            raise ValueError('Run ordinary placement matches before elite evaluation')
    # Interleave seed blocks across pairs so a limited budget gives broad coverage.
    pairs = list(itertools.combinations(roster, 2))
    pending = { (a['id'], b['id']): [] for a,b in pairs }
    used = 0
    remaining = 0
    for ss in range(seed, seed+seeds):
        for a,b in pairs:
            games = list(missing_games(db,a['id'],b['id'],ss,1))
            remaining += len(games)
            if used+len(games) <= max_games:
                pending[a['id'],b['id']].extend(games)
                used += len(games)
    schedule = [(a,b,pending[a['id'],b['id']]) for a,b in pairs
                if pending[a['id'],b['id']]]
    return roster, schedule, remaining


def atomic_json(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def export(db, output):
    output.mkdir(parents=True, exist_ok=True)
    rows = rating.fit(db)
    # Aggregate APP from real placement counts, separately from the rating fit.
    stats = {r['id']: dict(pieces=0, generated=0, sent=0, cancelled=0) for r in rows}
    for game in db.execute('SELECT first,second,details FROM games'):
        details = json.loads(game['details'])
        for seat in ('first','second'):
            d = details.get(seat, {})
            if not all(k in d for k in ('pieces','generated','sent','cancelled')):
                continue
            for k in stats[game[seat]]:
                stats[game[seat]][k] += d[k]
    for row in rows:
        s = stats[row['id']]
        row.update(metric_pieces=s['pieces'],
                   generated_app=s['generated']/s['pieces'] if s['pieces'] else None,
                   sent_app=s['sent']/s['pieces'] if s['pieces'] else None)
    atomic_json(output/'leaderboard.json', rows)
    tmp = output/'leaderboard.csv.tmp'
    fields = ('name','elo','rating_se','wins','losses','caps','draws','decided','active',
              'generated_app','sent_app','metric_pieces','id','path')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)
    tmp.replace(output/'leaderboard.csv')
    return rows


def tournament(db, args):
    models = register_archive(db, args.models)
    if args.elite_top is not None or args.elite_models:
        if args.full_round_robin or args.refine_pairs:
            raise ValueError('Elite mode cannot be combined with full round robin or refinement')
        models, schedule, remaining = elite_plan(db, models, args.seed, args.seeds,
                                                 args.max_games, args.elite_top if args.elite_top is not None else 6, args.elite_models)
        print('Elite roster (global Elo; balanced heuristic remains fixed at 1000):', flush=True)
        for m in models: print('  '+m['name'], flush=True)
        print(f'Elite seed window {args.seed}..{args.seed+args.seeds-1}: {remaining} missing games before budget.',flush=True)
    else:
        schedule = plan(db, models, args.seed, args.seeds, args.opponents_per_model,
                        args.max_games, args.full_round_robin, args.refine_pairs)
    total = sum(len(games) for _, _, games in schedule)
    print(f'{len(models)} unique active archived models; {len(schedule)} pairs; '
          f'{total} missing games ({6*args.seeds} per full pair).', flush=True)
    for a,b,games in schedule:
        if games:
            print(f'  {a["name"]} vs {b["name"]}: {len(games)} games', flush=True)
    if args.plan_only:
        return
    output = args.db.resolve().parent
    export(db, output)
    status = dict(status='running', protocol=rating.PROTOCOL, seed=args.seed,
                  seeds=args.seeds, cap=rating.CAP, completed=0, scheduled=total,
                  models=[m['name'] for m in models])
    try:
        if total:
            import torch
            from tetris_ai import native_search
            torch.set_num_threads(args.threads)
            native_search.set_backend(args.search_backend)
        atomic_json(output/'tournament_status.json', status)
        for a,b,games in schedule:
            if not games:
                continue
            status['pair']=[a['name'],b['name']]
            atomic_json(output/'tournament_status.json', status)
            first_policy=load_policy(a,args.device)
            second_policy=load_policy(b,args.device)
            for first,second,profile,seed in games:
                if db.execute('SELECT 1 FROM games WHERE first=? AND second=? AND profile=? AND seed=?',
                              (first,second,profile,seed)).fetchone():
                    continue
                swap=first==b['id']
                outcome,details=play(second_policy if swap else first_policy,
                                     first_policy if swap else second_policy,profile,seed)
                rating.record(db,first,second,profile,seed,outcome,details)
                status['completed']+=1
                status['last_game']=dict(first=first,second=second,profile=profile,seed=seed,outcome=outcome)
                atomic_json(output/'tournament_status.json', status)
                print(f'{status["completed"]}/{total}: '
                      f'{b["name"] if swap else a["name"]} vs '
                      f'{a["name"] if swap else b["name"]} {profile} {seed} {outcome}',flush=True)
            del first_policy,second_policy
            export(db,output)
        status['status']='complete'
    except BaseException as exc:
        status.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=repr(exc))
        raise
    finally:
        atomic_json(output/'tournament_status.json', status)
        if status['status']=='complete':
            export(db,output)
        else:
            try: export(db,output)
            except Exception as exc: print(f'Leaderboard export failed: {exc}',flush=True)
    print_leaderboard(rating.fit(db))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',type=Path,default=Path('best_models'))
    p.add_argument('--db',type=Path,default=Path('ratings/ladder.sqlite3'))
    p.add_argument('--seed',type=int,default=119000)
    p.add_argument('--seeds',type=int,default=3)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--search-backend',choices=('auto','native','python'),default='native')
    p.add_argument('--opponents-per-model',type=int,default=4,help='Target distinct CNN opponents per model')
    p.add_argument('--max-games',type=int,default=1200,help='Hard limit on new games per invocation')
    p.add_argument('--full-round-robin',action='store_true',help='Opt into exhaustive pairings, still subject to game budget')
    p.add_argument('--refine-pairs',type=int,default=0,help='Additional close-rated pairs with fresh seed blocks')
    elite=p.add_mutually_exclusive_group()
    elite.add_argument('--elite-top',type=int,help='Round robin among the top N active rated archived CNNs')
    elite.add_argument('--elite-models',nargs='+',help='Fixed elite roster by registered name or ID')
    p.add_argument('--plan-only',action='store_true',help='Register models and show missing games without loading policies or evaluating')
    args=p.parse_args()
    with closing(rating.connect(args.db)) as db:
        tournament(db,args)

if __name__=='__main__': main()
