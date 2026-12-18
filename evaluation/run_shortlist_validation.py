"""Independent matched-panel validation of the December 8 pruned PBT shortlist.
Run from repository root: python -m evaluation.run_shortlist_validation
No training, copying of full states, or automatic model promotion.
"""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse
import hashlib
import json
import random
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ('balanced', 'combo', 'pressure')
HEURISTICS = ('heuristic_balanced', 'heuristic_aggressive', 'heuristic_defensive')


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def metrics(games):
    c = Counter(g['outcome'] for g in games)
    n, decided = len(games), c['win'] + c['loss']
    pieces = sum(g['pieces'] for g in games)
    sent = sum(g['sent'] for g in games)
    cancelled = sum(g['cancelled'] for g in games)
    return dict(games=n, wins=c['win'], losses=c['loss'], caps=c['capped'], draws=c['draw'],
                decided_win_rate=c['win']/decided if decided else None,
                win_fraction_all=c['win']/n, cap_fraction=c['capped']/n,
                generated_app=(sent+cancelled)/pieces if pieces else None,
                sent_app=sent/pieces if pieces else None,
                cancelled_app=cancelled/pieces if pieces else None,
                mean_peak_holes=sum(g['peak_holes'] for g in games)/n,
                early_losses=sum(g['outcome']=='loss' and g['pieces']<=100 for g in games))


def key(g):
    return g['seed'], g['profile'], g['opponent'], g['seat']


def validate(data, expected, model):
    games = data['games']
    keys = [key(g) for g in games]
    if not data.get('complete') or len(keys)!=len(expected) or set(keys)!=expected:
        raise ValueError(f'Incomplete, duplicate or mismatched panel: {model}')
    if Path(data['model']).resolve()!=Path(model).resolve():
        raise ValueError(f'Panel model mismatch: {model}')
    if any(g['outcome'] not in ('win','loss','capped','draw') for g in games):
        raise ValueError('Unknown outcome')
    return games


def bootstrap(games, baseline, seeds, draws=5000):
    # Matched seed blocks retain all profiles, opponents and swapped seats.
    def counts(gs):
        return [(sum(g['outcome']=='win' for g in gs if g['seed']==s),
                 sum(g['outcome'] in ('win','loss') for g in gs if g['seed']==s)) for s in seeds]
    a,b=counts(games),counts(baseline)
    rng=random.Random(118999)
    differences=[]
    for _ in range(draws):
        ids=[rng.randrange(len(seeds)) for _ in seeds]
        aw,ad=(sum(a[i][j] for i in ids) for j in (0,1))
        bw,bd=(sum(b[i][j] for i in ids) for j in (0,1))
        if ad and bd: differences.append(100*(aw/ad-bw/bd))
    differences.sort()
    if not differences: return None
    return [differences[int(.025*(len(differences)-1))],differences[int(.975*(len(differences)-1))]]


def report(out, results, seeds, names):
    summaries={}
    cnn={n:[g for g in gs if g['opponent'] in names] for n,gs in results.items()}
    for n,gs in results.items():
        item=dict(overall=metrics(gs),cnn=metrics(cnn[n]),
                  heuristic=metrics([g for g in gs if g['opponent'] in HEURISTICS]),
                  by_opponent={o:metrics([g for g in gs if g['opponent']==o]) for o in (*names,*HEURISTICS)})
        for base in ('prune25_5k','prune25_55k'):
            if base in cnn:
                item[f'cnn_win_rate_delta_pp_vs_{base}_bootstrap95']=bootstrap(cnn[n],cnn[base],seeds)
        summaries[n]=item
    # Primary rank: wins / all CNN games, so a cap never improves score by
    # removing a loss from the denominator. Decided WR is separately reported.
    ranking=sorted(summaries,key=lambda n:(summaries[n]['cnn']['win_fraction_all'],
                   -summaries[n]['cnn']['losses'],summaries[n]['cnn']['generated_app'] or 0),reverse=True)
    save(out/'summary.json',dict(ranking=ranking,models=summaries,
         ranking_rule='CNN wins/all games, then fewer losses, then generated APP; caps are not wins or genuine draws',
         uncertainty='Exploratory paired seed bootstrap; few independent seeds; no training-seed uncertainty. Selection panel, not untouched final test.'))
    lines=['# Matched shortlist validation','', '| Model | CNN W–L–Cap–Draw | Decided WR | Wins/all | Gen APP | Sent APP | Mean peak holes |','|---|---|---:|---:|---:|---:|---:|']
    for n in ranking:
        m=summaries[n]['cnn']; wr=m['decided_win_rate']; wr='n/a' if wr is None else f'{wr:.1%}'
        lines.append(f"| {n} | {m['wins']}–{m['losses']}–{m['caps']}–{m['draws']} | {wr} | {m['win_fraction_all']:.1%} | {m['generated_app']:.3f} | {m['sent_app']:.3f} | {m['mean_peak_holes']:.2f} |")
    (out/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines),flush=True)


def main(a):
    pbt=a.pbt
    if pbt is None:
        base=ROOT/'logs/pruned-ranked-pbt-20k-20261208'
        options=[p for p in (base,Path(str(base)+'`')) if (p/'protocol.json').is_file()]
        if len(options)!=1: raise ValueError('Specify --pbt with the exact completed experiment directory')
        pbt=options[0]
    pbt=pbt.resolve(); out=a.output.resolve()
    if a.seeds<1 or a.cap<1: raise ValueError('Positive seed count and cap required')
    protocol=read(pbt/'protocol.json')
    source55,source5=a.sources if a.sources else protocol['sources']
    candidates={'prune25_5k':Path(source5),'prune25_55k':Path(source55)}
    for slot,step in ((1,5000),(1,10000),(1,20000),(5,10000)):
        candidates[f'slot{slot}_{step}']=pbt/f'slot{slot}'/f'round_{step}'/'model_final.pth'
    candidates={n:p.resolve() for n,p in candidates.items()}
    pool=[Path(p).resolve() for p in read(a.opponents or pbt/'training_opponents.json')]
    if not pool or len(set(pool))!=len(pool): raise ValueError('Expected nonempty distinct opponent paths')
    for p in [*candidates.values(),*pool]:
        if not p.is_file(): raise FileNotFoundError(p)
    hashes={str(p):digest(p) for p in [*candidates.values(),*pool]}
    if len({hashes[str(p)] for p in pool})!=len(pool): raise ValueError('Duplicate opponent file contents')
    seeds=list(range(a.seed,a.seed+a.seeds))
    for start,count in [(protocol.get('selection_seed',117000),protocol.get('selection_episodes',1)),(protocol.get('confirmation_seed',117100),protocol.get('confirmation_episodes',3))]:
        if set(seeds)&set(range(start,start+count)): raise ValueError('Validation overlaps PBT seeds')
    out.mkdir(parents=True,exist_ok=False)
    (out/'opponents').mkdir()
    pinned=[]
    for i,p in enumerate(pool):
        label=p.parent.name if p.stem=='model' else p.stem
        dst=out/'opponents'/f'{i+1:02d}_{label}.pth'
        shutil.copy2(p,dst)
        if digest(dst)!=hashes[str(p)]: raise RuntimeError('Opponent changed during copy')
        pinned.append(dst)
    names=[p.stem for p in pinned]
    save(out/'opponents.json',[str(p) for p in pinned])
    expected={(s,r,o,seat) for s in seeds for r in PROFILES for o in names for seat in ('first','second')}
    expected|={(s,r,o,'first') for s in seeds for r in PROFILES for o in HEURISTICS}
    save(out/'protocol.json',dict(candidates={n:str(p) for n,p in candidates.items()},hashes=hashes,
         opponents={n:str(p) for n,p in zip(names,pool)},seeds=seeds,cap=a.cap,profiles=PROFILES,
         games_per_model=len(expected),total_games=len(expected)*len(candidates),
         cnn_speed='1 PPS each, both seats',heuristic_speed='existing style ratios 1/1.3/.8',
         caveat='Some opponents may be identical to candidates; retained for common-panel fairness. No training.'))
    results={}
    print(f'{len(candidates)} models × {len(expected)} games = {len(candidates)*len(expected)} games',flush=True)
    try:
        for n,p in candidates.items():
            folder=out/n; folder.mkdir()
            save(out/'status.json',dict(status='running',current=n,completed=list(results)))
            print(f'\nEvaluating {n}',flush=True)
            cmd=[sys.executable,'-u','-m','rl.experiments.run_opponent_pilot','--panel-model',str(p),
                 '--panel-opponents',str(out/'opponents.json'),'--panel-seed',str(a.seed),
                 '--panel-episodes',str(a.seeds),'--panel-max-pieces',str(a.cap),'--output',str(folder/'results.json')]
            with (folder/'console.log').open('w',encoding='utf-8') as log:
                with subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace') as child:
                    for line in child.stdout:
                        print(line,end='',flush=True); log.write(line); log.flush()
                    if child.wait(): raise RuntimeError(f'{n} failed: {folder}/console.log')
            data=read(folder/'results.json')
            if data['max_pieces']!=a.cap or data['seeds']!=seeds: raise ValueError('Unexpected panel controls')
            results[n]=validate(data,expected,p)
            report(out,results,seeds,names)
        if any(digest(p)!=h for p,h in hashes.items()): raise RuntimeError('Original file changed during evaluation')
        save(out/'status.json',dict(status='complete',completed=list(results)))
    except BaseException as exc:
        save(out/'status.json',dict(status='failed',completed=list(results),error=repr(exc)))
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pbt',type=Path,help='Completed PBT directory; detects normal or trailing-backtick default')
    p.add_argument('--sources',nargs=2,type=Path,metavar=('PRUNE55K','PRUNE5K'),help='Override original source paths in protocol')
    p.add_argument('--opponents',type=Path,help='Override pinned PBT training opponent JSON')
    p.add_argument('--output',type=Path,default=ROOT/'logs/pruned-shortlist-validation-20261208')
    p.add_argument('--seed',type=int,default=118000)
    p.add_argument('--seeds',type=int,default=5)
    p.add_argument('--cap',type=int,default=1000)
    main(p.parse_args())
