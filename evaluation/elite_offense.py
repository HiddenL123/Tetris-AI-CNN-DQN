"""Read-only checkpoint diagnostics for the elite opponent factorial pilot."""
import csv
import random
from pathlib import Path
from statistics import mean

import torch
from curriculum.diagnostics.acquisition_metrics import measure
from curriculum.run_curriculum_v6 import Bank, aggregate, atomic_json, read_json
from evaluation.run_frozen_elo import read_panel, run_matches
from evaluation.training_panel import evaluate_panel
from tetris_ai.model import load_multiplayer_weights
from tetris_ai.multiplayer import VersusBoard
from tetris_ai.offense import Tracker, summarize
from tetris_ai.rating import digest
from tetris_ai.rules import PROFILES


@torch.inference_mode()
def solo(model, device, profile, seed, cap):
    board = VersusBoard(PROFILES[profile],seed=seed,recovery_weight=model.recovery_weight,
                        observation_version=model.observation_version)
    rng, tracker = random.Random(seed), Tracker()
    for _ in range(cap):
        entries = list(board.get_next_states().items())
        if not entries:
            raise RuntimeError('No legal moves on live solo board')
        values = model.batch_predict([v[0] for _,v in entries],device)
        action,(_,seq) = entries[max(range(len(entries)),key=values.__getitem__)]
        board.play_moves(action,mode='realistic',move_seq=seq)
        board.clock += 1/board.placement_rate
        board.resolve_garbage(rng)
        tracker.observe(board)
        if board.received or board.cancelled or board.pending:
            raise RuntimeError('Unexpected incoming garbage')
        if board.game_over:
            break
    return dict(profile=profile,seed=seed,prediction_kind='match',
                outcome='loss' if board.game_over else 'capped', **tracker.finish(board,tracker.moves))


def banks(config):
    # Saved experiments predating this option always included retention.
    if not config.get('curriculum_retention',True):
        return {}
    natural, external = (Bank(Path(config[k]),2) for k in ('natural','external'))
    panels = dict(natural=(natural,natural.refs['validation']),
                  external=(external,external.refs['train']),
                  controls=(natural,natural.controls['validation']))
    if [len(refs) for _,refs in panels.values()] != [500,500,250]:
        raise ValueError('Unexpected retention panel size')
    return panels


@torch.inference_mode()
def retention(panels,model,device):
    scores = {}
    for name,(bank,refs) in panels.items():
        if name=='controls':
            scores[name] = aggregate(bank,refs,model,device,True)
            continue
        data = measure(bank,refs,model,device)
        rows = data.pop('per_puzzle')
        scores[name] = dict(n=len(rows), success=mean(int(r['success']) for r in rows),
                            safe_success=mean(int(r['safe_success']) for r in rows),
                            known_first=data['continuation_by_depth']['0']['known_action_fraction'],**data)
    return scores


def shared_panel(model,cfg,entries,matches):
    """Reuse the first frozen seed for matching weights, including renamed snapshots."""
    seed = cfg['elo_seed']
    shared = {}
    for game in matches:
        if game['seed'] != seed:
            continue
        key = entries[game['opponent']]['id']
        shared.setdefault(key,[]).append(game)
    games = []
    for entry in cfg['quick']:
        rows = shared.get(entry['id'])
        if not rows:
            games.extend(evaluate_panel(model,[entry],1,seed,cfg['quick_cap'],1.,track_offense=True))
            continue
        if len(rows)!=2*len(PROFILES) or {(g['profile'],g['swap']) for g in rows} != {
                (p,s) for p in PROFILES for s in (False,True)}:
            raise ValueError('Incomplete shared panel schedule')
        for row in rows:
            game = dict(row,opponent=entry['name'],prediction_kind='match')
            game['seat'] = 'second' if game.pop('swap') else 'first'
            games.append(game)
    return games


def evaluate(path, out, plan, panels):
    cfg = plan['evaluation']
    device = plan['device']
    out.mkdir(parents=True,exist_ok=True)
    info = out/'identity.json'
    identity = dict(sha256=digest(path),evaluation=cfg)
    if info.exists() and read_json(info)!=identity:
        raise ValueError(f'Checkpoint or evaluation changed at {out}')
    atomic_json(info,identity)
    model = load_multiplayer_weights(path,device).eval()
    def section(name, function):
        f = out/(name+'.json')
        if not f.exists():
            print(out,name,flush=True)
            atomic_json(f,function())
        return read_json(f)
    shared = cfg.get('shared_panel',False)
    def quick():
        if shared:
            games = shared_panel(model,cfg,entries,read_json(out/'matches.json'))
        else:
            games = evaluate_panel(model,cfg['quick'],1,cfg['seed'],cfg['quick_cap'],1.,track_offense=True)
        return dict(games=games,summary=summarize(games))
    def unpressured():
        games = [solo(model,device,profile,cfg['seed'],cfg['solo_cap']) for profile in PROFILES]
        return dict(games=games,summary=summarize(games))
    def frozen():
        if shared and (cfg['quick_cap']!=manifest['cap'] or set(manifest['profiles'])!=set(PROFILES)):
            raise ValueError('Cannot share games across different rules or caps')
        names = [n for n in manifest['panel'] if entries[n]['id']!=identity['sha256']]
        return run_matches(model,names,entries,manifest['profiles'],cfg['elo_seed'],cfg['elo_seeds'],
                           device,out/'matches.json',lambda *_:None,
                           offense_ids={e['id'] for e in cfg['quick']} if shared else ())
    results = {}
    if cfg['elo_seeds']:
        manifest,entries = read_panel(Path(cfg['benchmark']))
    if shared:
        results['frozen'] = section('frozen',frozen)
    results['competitive'] = section('quick',quick)['summary']
    results['solo'] = section('solo',unpressured)['summary']
    if cfg.get('curriculum_retention',True):
        results['retention'] = section('retention',lambda:retention(panels,model,device))
    if cfg['elo_seeds'] and not shared:
        results['frozen'] = section('frozen',frozen)
    atomic_json(out/'summary.json',results)
    return results


def flatten(data,prefix=''):
    for key,value in data.items():
        if isinstance(value,dict):
            yield from flatten(value,prefix+key+'/')
        elif isinstance(value,(int,float)) or value is None:
            yield prefix+key,value


def pareto(rows):
    # Use a common competitive axis for all complete candidates.
    strength = ('frozen/elo' if all(r.get('frozen/elo') is not None for r in rows)
                else 'competitive/win_fraction_all')
    def dominates(a,b):
        keys = (strength,'competitive/generated_app')
        return all(a[k]>=b[k] for k in keys) and any(a[k]>b[k] for k in keys)
    for row in rows:
        row['competitive_axis'] = strength
        row['pareto'] = not any(dominates(other,row) for other in rows)
        row['app_target_met'] = row['competitive/generated_app']>=.40


def report(root):
    rows = []
    for file in sorted(root.glob('*/seed_*/evaluation/*/summary.json')):
        branch,seed,_,step,_ = file.relative_to(root).parts
        rows.append(dict(branch=branch,seed=int(seed[5:]),step=int(step),**dict(flatten(read_json(file)))))
    if not rows:return
    pareto(rows)
    def save(name,records):
        tmp = root/(name+'.tmp')
        with tmp.open('w',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in records for k in row)))
            writer.writeheader()
            writer.writerows(records)
        tmp.replace(root/(name+'.csv'))
    save('checkpoints',rows)
    means = []
    for branch,step in sorted({(r['branch'],r['step']) for r in rows}):
        group = [r for r in rows if (r['branch'],r['step'])==(branch,step)]
        keys = set.intersection(*(set(r) for r in group))-{'branch','step','seed','pareto','app_target_met'}
        values = {k:mean(r[k] for r in group) for k in sorted(keys)
                  if all(isinstance(r[k],(int,float)) for r in group)}
        means.append(dict(branch=branch,step=step,seeds=len(group),**values))
    pareto(means)
    save('branch_means',means)
    contrasts = []
    for seed,step in sorted({(r['seed'],r['step']) for r in rows}):
        arms = {r['branch']:r for r in rows if (r['seed'],r['step'])==(seed,step)}
        if set(arms)!=set('ABCD'):continue
        for metric in ('competitive/generated_app','competitive/sent_app','competitive/win_fraction_all',
                       'competitive/win_rate','frozen/elo','solo/generated_app',
                       'retention/natural/safe_success','retention/external/safe_success',
                       'competitive/mean_peak_holes','competitive/tetris_per100','competitive/full_2_per100'):
            a,b,c,d = [arms[k].get(metric) for k in 'ABCD']
            if None in (a,b,c,d):continue
            contrasts.append(dict(seed=seed,step=step,metric=metric,elite=((b-a)+(d-c))/2,
                                  offense=((c-a)+(d-b))/2,interaction=(d-c)-(b-a)))
    if contrasts:save('matched_effects',contrasts)
