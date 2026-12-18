"""Sequential six-member PPO population-based training from the preserved 100k state."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

from rl.experiments.run_opponent_pilot import ROOT, run_stage, write_json
from tetris_ai.pbt import branch_checkpoint, clearly_better, score


SOURCE = ROOT/'logs/ppo-classic-20261203/training/checkpoint_latest.pt'
REPERTOIRE = ROOT/'logs/repertoire/v4_v5_baseline_20261201'
LEARNING_RATES = (1e-4, 3e-5, 1e-5)
ROUND_STEPS = (110000, 120000, 130000, 140000)
SELECTION_SEED = 88000
CONFIRMATION_SEED = 89000
SELECTION_EPISODES = 2
SELECTION_CAP = 300


def initial_population():
    members = []
    for rate_index, learning_rate in enumerate(LEARNING_RATES):
        for replicate in range(2):
            seed = 42700 + rate_index*10 + replicate
            members.append(dict(
                name=f'lr{learning_rate:.0e}_seed{replicate+1}',
                learning_rate=learning_rate,
                seed=seed,
            ))
    return members


def plan_exploitations(population, results, generation):
    """Replace only clearly weaker bottom-half members, preserving top-half diversity."""
    ranked = sorted(population, key=lambda member: (score(results[member['name']]), member['name']),
                    reverse=True)
    donor = ranked[0]
    choices = [rate for rate in LEARNING_RATES if rate != donor['learning_rate']]
    decisions = []
    for index, recipient in enumerate(ranked[len(ranked)//2:]):
        if clearly_better(results[donor['name']], results[recipient['name']]):
            decisions.append(dict(
                donor=donor['name'],
                recipient=recipient['name'],
                learning_rate=choices[(generation+index) % len(choices)],
            ))
    return decisions


def summarize_games(games):
    return dict(
        games=len(games),
        wins=sum(game['outcome'] == 'win' for game in games),
        losses=sum(game['outcome'] == 'loss' for game in games),
        caps=sum(game['outcome'] == 'capped' for game in games),
        draws=sum(game['outcome'] == 'draw' for game in games),
        sent=sum(game['sent'] for game in games),
        pieces=sum(game['pieces'] for game in games),
        score=score(games),
    )


def load_selection_games(path):
    games = json.loads(Path(path).read_text())
    if len(games) != 3*3*SELECTION_EPISODES:
        raise ValueError(f'Expected 18 selection games in {path}, got {len(games)}')
    for game in games:
        game['seat'] = 'first'
    keys = {(game['seed'], game['profile'], game['opponent'], game['seat']) for game in games}
    if len(keys) != len(games):
        raise ValueError(f'Selection panel keys are not unique in {path}')
    return games


def verify_source():
    import torch

    if not SOURCE.is_file():
        raise FileNotFoundError(f'Missing preserved PPO source checkpoint: {SOURCE}')
    if not (REPERTOIRE/'manifest.json').is_file():
        raise FileNotFoundError(f'Missing preserved confirmation repertoire: {REPERTOIRE}')
    checkpoint = torch.load(SOURCE, map_location='cpu', weights_only=False)
    if (checkpoint.get('algorithm') != 'ppo' or checkpoint.get('step') != 100000
            or checkpoint.get('architecture') != 'ppo_classic'):
        raise ValueError('PBT requires the preserved classic PPO full-state checkpoint at 100k')
    branch_checkpoint(checkpoint, LEARNING_RATES[0], seed=42700, cuda=True)
    source_info = dict(
        path=str(SOURCE),
        step=checkpoint['step'],
        bytes=SOURCE.stat().st_size,
        sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
    )
    del checkpoint
    return source_info


def prepare_member_checkpoints(source, members, output):
    import torch

    for member in members:
        branched = branch_checkpoint(source, member['learning_rate'], seed=member['seed'], cuda=True)
        destination = output/member['name']/'initial'/'checkpoint_latest.pt'
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(branched, destination)
        member['checkpoint'] = destination
        member['round'] = 100000
        del branched


def train_member(output, status, member, target_step):
    checkpoint = Path(member['checkpoint'])
    folder = output/member['name']/f'round_{target_step}'/'training'
    run_stage(output, status, f"train_{member['name']}_{target_step}", [
        sys.executable, '-u', str(ROOT/'rl/run_ppo.py'),
        '--resume', str(checkpoint),
        '--output', str(folder),
        '--steps', str(target_step),
        '--device', 'cuda', '--threads', '4', '--search-backend', 'native',
    ], folder)
    weight_path = folder/'model_final.pth'
    latest_path = folder/'checkpoint_latest.pt'
    if not weight_path.is_file() or not latest_path.is_file():
        raise FileNotFoundError(f'PPO training did not produce final weights and state in {folder}')
    member.update(checkpoint=latest_path, weight=weight_path, round=target_step)
def evaluate_member(output, status, member, target_step):
    folder = output/'selection'/f'round_{target_step}'/member['name']
    results_path = folder/'games.json'
    run_stage(output, status, f"select_{member['name']}_{target_step}", [
        sys.executable, '-u', str(ROOT/'evaluation/run_eval.py'), str(member['weight']),
        '--episodes', str(SELECTION_EPISODES),
        '--seed', str(SELECTION_SEED),
        '--max-pieces', str(SELECTION_CAP),
        '--profile', 'all', '--opponent', 'all',
        '--device', 'cuda', '--threads', '4', '--search-backend', 'native',
        '--output', str(results_path),
    ], folder)
    games = load_selection_games(results_path)
    return games


def exploit_member(output, recipient, donor, learning_rate, target_step):
    import torch

    recipient_checkpoint = torch.load(recipient['checkpoint'], map_location='cpu', weights_only=False)
    donor_checkpoint = torch.load(donor['checkpoint'], map_location='cpu', weights_only=False)
    branched = branch_checkpoint(
        recipient_checkpoint, learning_rate, donor=donor_checkpoint,
    )
    destination = output/recipient['name']/f'round_{target_step}'/'exploit'/'checkpoint_latest.pt'
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(branched, destination)
    recipient.update(checkpoint=destination, learning_rate=learning_rate, exploited_from=donor['name'])
    del recipient_checkpoint, donor_checkpoint, branched


def preserve_champion(output, member, target_step, member_games, best_score):
    current_score = score(member_games)
    if best_score is not None and current_score <= best_score:
        return best_score
    destination = output/'champion'
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copy2(member['weight'], destination/'model.pth')
    shutil.copy2(member['checkpoint'], destination/'checkpoint_latest.pt')
    write_json(destination/'selection.json', dict(
        member=member['name'],
        learning_rate=member['learning_rate'],
        seed=member['seed'],
        step=target_step,
        panel_score=current_score,
        panel=summarize_games(member_games),
    ))
    return current_score


def evaluate_confirmation(output, status, champion):
    import torch

    source_weights = SOURCE.parent/'model_final.pth'
    if not source_weights.is_file():
        raise FileNotFoundError(f'Missing original PPO 100k weights: {source_weights}')
    torch.cuda.empty_cache()
    summary = {}
    for name, weights in (
        ('ppo100k_source', source_weights),
        ('pbt_champion', champion/'model.pth'),
    ):
        folder = output/'confirmation'/name
        results_path = folder/'results.json'
        run_stage(output, status, f'confirm_{name}', [
            sys.executable, '-u', '-m', 'rl.experiments.run_opponent_pilot',
            '--panel-model', str(weights),
            '--panel-episodes', '3',
            '--panel-max-pieces', '500',
            '--panel-seed', str(CONFIRMATION_SEED),
            '--output', str(results_path),
        ], folder)
        result = json.loads(results_path.read_text())
        if not result.get('complete') or len(result.get('games', [])) != 99:
            raise ValueError(f'Incomplete 99-game confirmation panel for {name}')
        summary[name] = dict(
            games=len(result['games']),
            outcomes={outcome: sum(game['outcome'] == outcome for game in result['games'])
                      for outcome in ('win', 'loss', 'capped', 'draw')},
            attack_per_piece=sum(game['sent'] for game in result['games']) /
                              max(1, sum(game['pieces'] for game in result['games'])),
            mean_peak_holes=sum(game['peak_holes'] for game in result['games']) /
                             len(result['games']),
            groups=result['summary'],
        )
        write_json(output/'summary.json', summary)
    return summary


def supervise(output):
    import torch

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    status = dict(
        status='running',
        stage='preflight',
        supervisor_pid=os.getpid(),
        updated_at=datetime.now(timezone.utc).isoformat(),
        members={},
        stages={},
    )
    write_json(output/'status.json', status)
    try:
        if shutil.disk_usage(output.parent).free < 2*1024**3:
            raise OSError('PBT preflight requires at least 2 GB of free disk space')
        source_info = verify_source()
        source = torch.load(SOURCE, map_location='cpu', weights_only=False)
        members = initial_population()
        prepare_member_checkpoints(source, members, output)
        del source
        status.update(
            stage='initial_population',
            members={member['name']: dict(seed=member['seed'],
                                          learning_rate=member['learning_rate'],
                                          status='ready') for member in members},
            updated_at=datetime.now(timezone.utc).isoformat(),
        )
        protocol = dict(
            source=source_info,
            starting_step=100000,
            final_step=140000,
            additional_placements_per_member=40000,
            population=[dict(name=member['name'], seed=member['seed'],
                             initial_learning_rate=member['learning_rate']) for member in members],
            sequential_gpu_training=True,
            tuned_hyperparameter='Adam learning rate only; tested rates 1e-4, 3e-5, 1e-5',
            preserved_controls='PPO architecture, Adam moments on exploit, rollout/KL/reward/opponent '
                               'settings and training seeds/RNG streams except initial branch seeding.',
            selection_panel=dict(seeds=[SELECTION_SEED, SELECTION_SEED+1],
                                 profiles=['balanced', 'combo', 'pressure'],
                                 opponents=['balanced', 'aggressive', 'defensive'],
                                 episodes=SELECTION_EPISODES, cap=SELECTION_CAP,
                                 exploit_gate='Donor must gain at least 3 wins and at least 3 fewer losses '
                                              'on the uniquely matched 18-game panel.',
                                 replacement='Top half protected; only bottom-half members eligible.'),
            confirmation=dict(seeds=[CONFIRMATION_SEED, CONFIRMATION_SEED+1, CONFIRMATION_SEED+2],
                              games_per_model=99, cap=500,
                              candidates=['PPO 100k source', 'best PBT candidate by selection-panel score'],
                              opponents='Three heuristics and four frozen CNN repertoire opponents; '
                                        'swapped CNN seats.'),
            no_automatic_promotion=True,
        )
        write_json(output/'experiment.json', protocol)
        write_json(output/'status.json', status)
        best_panel_score = None
        champion = output/'champion'
        for generation, target_step in enumerate(ROUND_STEPS):
            round_results = {}
            for member in members:
                status['members'][member['name']].update(
                    status='training', round=target_step, learning_rate=member['learning_rate'])
                write_json(output/'status.json', status)
                train_member(output, status, member, target_step)
                status['members'][member['name']].update(
                    status='evaluating', checkpoint=str(member['checkpoint']),
                    weight=str(member['weight']))
                games = evaluate_member(output, status, member, target_step)
                round_results[member['name']] = games
                member['selection'] = summarize_games(games)
                best_panel_score = preserve_champion(
                    output, member, target_step, games, best_panel_score)
                status['members'][member['name']].update(
                    status='ready', round=target_step,
                    selection=member['selection'])
                write_json(output/'status.json', status)

            round_record = {
                name: dict(
                    score=summarize_games(games)['score'],
                    outcomes={outcome: sum(game['outcome'] == outcome for game in games)
                              for outcome in ('win', 'loss', 'capped', 'draw')},
                    attack_per_piece=sum(game['sent'] for game in games) /
                                     max(1, sum(game['pieces'] for game in games)),
                    learning_rate=next(member['learning_rate'] for member in members
                                       if member['name'] == name),
                    checkpoint=str(next(member['checkpoint'] for member in members
                                         if member['name'] == name)),
                )
                for name, games in round_results.items()
            }
            write_json(output/'selection'/f'round_{target_step}'/'summary.json', round_record)
            if target_step != ROUND_STEPS[-1]:
                decisions = plan_exploitations(members, round_results, generation)
                by_name = {member['name']: member for member in members}
                for decision in decisions:
                    exploit_member(
                        output,
                        by_name[decision['recipient']],
                        by_name[decision['donor']],
                        decision['learning_rate'],
                        target_step,
                    )
                write_json(output/'selection'/f'round_{target_step}'/'exploitation.json',
                           dict(decisions=decisions))
                for member in members:
                    status['members'][member['name']].update(
                        learning_rate=member['learning_rate'],
                        next_checkpoint=str(member['checkpoint']),
                        exploited_from=member.get('exploited_from'))
                write_json(output/'status.json', status)

        final_summary = evaluate_confirmation(output, status, champion)
        write_json(output/'summary.json', dict(
            confirmation=final_summary,
            champion=json.loads((champion/'selection.json').read_text()),
        ))
        status.update(status='complete', stage='complete', child_pid=None,
                      updated_at=datetime.now(timezone.utc).isoformat())
    except BaseException as error:
        status.update(status='failed', error=repr(error),
                      updated_at=datetime.now(timezone.utc).isoformat())
        raise
    finally:
        write_json(output/'status.json', status)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    supervise(parser.parse_args().output)
