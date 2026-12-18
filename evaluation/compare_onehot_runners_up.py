"""Evaluate three selection-ranked runners-up; reuse completed matched panels."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

from rl.experiments.run_opponent_pilot import ROOT, run_stage, write_json
from evaluation.run_final_validation import digest, game_key, metrics

RUN = ROOT / 'logs/dqn-onehot-pbt-20261205'


def report(results):
    reference = {game_key(g): g for g in results['seed2_140k']['games']}
    reports = {}
    for name, data in results.items():
        games = data['games']
        if not data['complete'] or len(games) != 99:
            raise ValueError('Incomplete panel: ' + name)
        if len({game_key(g) for g in games}) != 99 or {game_key(g) for g in games} != set(reference):
            raise ValueError('Unmatched panel: ' + name)
        groups = {}
        for g in games:
            for key in ['profile/' + g['profile'], 'opponent/' + g['opponent'],
                        'matchup/' + g['opponent'] + '/' + g['profile']]:
                groups.setdefault(key, []).append(g)
        reports[name] = dict(overall=metrics(games), groups={k: metrics(v) for k, v in groups.items()},
            paired_outcomes_vs_old_seed2=dict(Counter(
                reference[game_key(g)]['outcome'] + ' -> ' + g['outcome'] for g in games)))
    return dict(models=reports, caveat='Exploratory follow-up on inspected seeds97000-97002; '
                'three test seeds and one population do not establish general strength or an encoding effect.')


def main(out):
    if json.loads((RUN / 'status.json').read_text())['status'] != 'complete':
        raise RuntimeError('Original run must finish first')
    champion = json.loads((RUN / 'champion/selection.json').read_text())
    candidates = []
    for f in sorted((RUN / 'selection').glob('*/summary.json')):
        step = int(f.parent.name)
        for member, summary in json.loads(f.read_text()).items():
            if member == champion['member'] and step == champion['step']:
                continue
            path = RUN / member / f'round_{step}/training/model_final.pth'
            candidates.append(dict(name=f'{member}_{step}', path=str(path), score=summary['score']))
    candidates.sort(key=lambda c: (c['score'], c['name']), reverse=True)
    candidates = candidates[:3]
    if len(candidates) != 3:
        raise ValueError('Expected three runners-up')
    for c in candidates:
        c['sha256'] = digest(c['path'])
    results = {n: json.loads((RUN / 'confirmation' / n / 'results.json').read_text())
               for n in ['seed2_140k', 'seed1_140k', 'champion130k', 'pbt_champion']}
    report(results)  # Validate the reused panels before launching any evaluation.
    out.mkdir(parents=True, exist_ok=False)
    status = dict(status='running', stage='preflight', supervisor_pid=os.getpid(), stages={})
    write_json(out / 'protocol.json', dict(models=candidates, reused=list(results), seeds=[97000,97001,97002],
        max_pieces=500, new_games=297, total_games=693, selection='Top three remaining checkpoints by original selection score.',
        opponents='Three heuristics and four repertoire CNNs with swapped CNN seats; all three rules profiles.',
        caveat='Selected after seeing champion confirmation; exploratory reuse of inspected test seeds.', training=False))
    write_json(out / 'status.json', status)
    try:
        for c in candidates:
            folder = out / c['name']
            if digest(c['path']) != c['sha256']:
                raise RuntimeError('Candidate changed before evaluation')
            run_stage(out, status, c['name'], [sys.executable, '-u', '-m', 'rl.experiments.run_opponent_pilot',
                '--panel-model', c['path'], '--panel-seed', '97000', '--panel-episodes', '3',
                '--panel-max-pieces', '500', '--output', str(folder / 'results.json')], folder)
            if digest(c['path']) != c['sha256']:
                raise RuntimeError('Candidate changed during evaluation')
            results[c['name']] = json.loads((folder / 'results.json').read_text())
            write_json(out / 'analysis.json', report(results))
            write_json(out / 'progress_summary.json', {n: metrics(d['games']) for n,d in results.items()})
        status.update(status='complete', stage='complete', child_pid=None)
    except BaseException as error:
        status.update(status='failed', error=repr(error))
        raise
    finally:
        write_json(out / 'status.json', status)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    main(parser.parse_args().output.resolve())
