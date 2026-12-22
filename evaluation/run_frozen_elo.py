"""Estimate a single policy's Elo against a frozen benchmark without ladder writes."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

from curriculum.legacy.run_curriculum_v3 import read_panel
from curriculum.run_curriculum_v6 import atomic_json, read_json
from evaluation.run_ladder import frozen_mcts_options, load_policy, play
from tetris_ai.collection_io import writer_lock
from tetris_ai.frozen_elo import estimate
from tetris_ai.rating import digest


def counts(games):
    c = Counter(g['outcome'] for g in games)
    if set(c) - {'win','loss','draw','capped'}:
        raise ValueError('Unknown match outcome')
    n = c['win'] + c['loss']
    return dict(wins=c['win'], losses=c['loss'], caps=c['capped'], draws=c['draw'],
                decided_games=n, decided_win_rate=c['win']/n if n else None)


def summarize(games, names, entries):
    groups = {}
    for name in names:
        group = [g for g in games if g['opponent']==name]
        groups[name] = dict(opponent_elo=entries[name]['elo'], **counts(group))
    elo,se = estimate((r['opponent_elo'],r['wins'],r['losses']) for r in groups.values())
    pieces = sum(g['pieces'] for g in games)
    return dict(elo=elo, elo_se=se, approx_95_interval=None if se is None else
                [elo-1.96*se, elo+1.96*se], games=len(games), **counts(games),
                generated_app=sum(g['generated'] for g in games)/pieces if pieces else None,
                sent_app=sum(g['sent'] for g in games)/pieces if pieces else None,
                mean_peak_holes=sum(g['peak_holes'] for g in games)/len(games) if games else None,
                by_opponent=groups)


def run_matches(model, names, entries, profiles, seed, seeds, device, file, progress, *, offense_ids=(), planner=None):
    schedule = list(product(names, profiles, range(seed,seed+seeds), (False,True)))
    if not schedule or len(set(schedule)) != len(schedule):
        raise ValueError('Empty or duplicate match schedule')
    games = read_json(file) if file.exists() else []
    keys = [(g['opponent'],g['profile'],g['seed'],g['swap']) for g in games]
    if keys != schedule[:len(keys)]:
        raise ValueError('Saved games do not match the frozen schedule')
    counts(games)
    current = None
    for name,profile,value,swap in schedule[len(keys):]:
        if name != current:
            other = load_policy(entries[name],device)
            current = name
        progress(games,name,len(schedule))
        options = {'track_offense':True} if offense_ids and entries[name]['id'] in offense_ids else {}
        if planner:
            def heartbeat(moves,ms,changes):
                print(f'Game {len(games)+1}/{len(schedule)} {name} {profile} seed={value} '
                      f'swap={swap} moves={moves} search_ms={ms:.0f} changes={changes}',flush=True)
            options.update(planner=planner,planner_second=swap,heartbeat=heartbeat,track_offense=True)
        outcome,detail = play(other if swap else model, model if swap else other, profile,value,**options)
        if swap:
            outcome = {'win':'loss','loss':'win'}.get(outcome,outcome)
        games.append(dict(opponent=name,profile=profile,seed=value,swap=swap,
                          outcome=outcome,**detail['second' if swap else 'first']))
        atomic_json(file,games)
    return summarize(games,names,entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path,help='Trusted policy weights (.pth)')
    parser.add_argument('--panel',type=Path,default=Path('benchmarks/v1'))
    parser.add_argument('--seed',type=int,default=914520)
    parser.add_argument('--seeds',type=int,default=2,help='Matched seeds per matchup (default 2, 96 games)')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--engine',choices=['fast','reference'],default=None)
    parser.add_argument('--output',type=Path,help='Resumable directory, defaults under logs/frozen-elo')
    parser.add_argument('--plan-only',action='store_true',help='Verify hashes and print schedule without playing')
    args = parser.parse_args()
    if args.seeds<1 or args.threads<1:
        parser.error('Seeds and threads must be positive')
    manifest,entries = read_panel(args.panel)
    identity = digest(args.model)
    panel_id = digest(args.panel/'manifest.json')
    names = [n for n in manifest['panel'] if entries[n]['id']!=identity]
    total = len(names)*len(manifest['profiles'])*args.seeds*2
    protocol = dict(model_sha256=identity, panel_sha256=panel_id, opponents=names,
                    profiles=manifest['profiles'],cap=manifest['cap'],seed=args.seed,
                    seeds=args.seeds,device=args.device,threads=args.threads,games=total)
    planner = None
    if args.mcts:
        planner = frozen_mcts_options()
        protocol.update(planner=planner,planner_seed=123000,planner_seed_stride=100)
    out = args.output or Path('logs/frozen-elo')/(
        f'{identity[:12]}-{panel_id[:8]}-{args.seed}-{args.seeds}-{args.device}'+('-mcts' if planner else ''))
    print(json.dumps(protocol,indent=2),flush=True)
    print('Output',out,flush=True)
    if args.plan_only:return
    import torch
    from tetris_ai import native_search
    from tetris_ai.model import load_multiplayer_weights
    torch.set_num_threads(args.threads)
    if args.engine is not None:native_search.set_engine(args.engine)
    protocol['backend'] = native_search.backend()
    protocol['engine_config'] = native_search.engine_config()
    out.mkdir(parents=True,exist_ok=True)
    with writer_lock(out/'evaluation.lock'):
        path = out/'protocol.json'
        if path.exists():
            if read_json(path)!=protocol:raise ValueError('Evaluation inputs changed, use another output directory')
        elif (out/'games.json').exists() or (out/'summary.json').exists():
            raise ValueError('Cannot verify existing results without protocol.json')
        else:
            atomic_json(path,protocol)
        model = load_multiplayer_weights(args.model,args.device).eval()
        if digest(args.model)!=identity:raise ValueError('Model changed during loading')

        def report(result):
            if planner:
                games = read_json(out/'games.json') if result['games'] else []
                calls = sum(g['planning_calls'] for g in games)
                result.update(planning_calls=calls,planning_changes=sum(g['planning_changes'] for g in games),
                              mean_search_ms=sum(g['planning_ms'] for g in games)/calls if calls else None)
            result.update(complete=result['games']==total, planned_games=total)
            atomic_json(out/'summary.json',result)
            rating = 'unrated' if result['elo'] is None else f"{result['elo']:.1f} Elo (SE {result['elo_se']:.1f})"
            label = 'Final' if result['complete'] else 'Provisional'
            print(f"{label} {result['games']}/{total}  {rating}  "
                  f"W {result['wins']} L {result['losses']} caps {result['caps']} draws {result['draws']}",flush=True)

        def progress(games,name,planned):
            report(summarize(games,names,entries))

        result = run_matches(model,names,entries,manifest['profiles'],args.seed,args.seeds,
                             args.device,out/'games.json',progress,planner=planner)
        report(result)


if __name__=='__main__':
    main()
