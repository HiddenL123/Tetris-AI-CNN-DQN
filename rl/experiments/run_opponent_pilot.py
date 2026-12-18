"""Controlled 25k-step continuation experiments and fixed evaluation panels."""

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
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
REPERTOIRE = ROOT/'logs/repertoire/v4_v5_baseline_20261201'
SOURCE = ROOT/'logs/cnn-fixed-heuristics-20261201-083148/checkpoint_latest.pt'
NAMES = ('v4_75k', 'v4_final', 'v5_75k', 'v5_final')


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, indent=2))
    # Windows readers/indexers may briefly deny replacement of an open JSON.
    # Preserve atomic publication; persistent permission failures still surface.
    for attempt in range(6):
        try:
            temp.replace(path)
            break
        except PermissionError:
            if attempt==5:raise
            time.sleep(.05 * 2**attempt)


def panel(target, destination, episodes=3, max_pieces=500, seed_start=60000, learner=None, opponent_models=None):
    import torch
    from tetris_ai import native_search
    from tetris_ai.evaluation import evaluate_model
    from tetris_ai.frozen_opponents import FrozenOpponents
    from tetris_ai.learning import board_health
    from tetris_ai.model import load_multiplayer_weights
    from tetris_ai.multiplayer import BattleMatch

    torch.set_num_threads(4)
    native_search.set_backend('native')
    if learner is None:
        learner = load_multiplayer_weights(target, 'cuda').requires_grad_(False)
    paths = opponent_models if opponent_models is not None else [str(REPERTOIRE/f'{n}.pth') for n in NAMES]
    names = [Path(p).stem for p in paths]
    pool = FrozenOpponents.from_config(dict(probability=1., models=paths), 'cuda')
    profiles = ('balanced', 'combo', 'pressure')
    records = []
    total = (9 + 6*len(paths)) * episodes

    def save():
        groups = {}
        for g in records:
            key = g['opponent']+'/'+g['profile']
            groups.setdefault(key, []).append(g)
        summary = {}
        for key, games in groups.items():
            summary[key] = dict(games=len(games), **{o: sum(g['outcome']==o for g in games)
                                for o in ('win', 'loss', 'capped', 'draw')},
                early_losses=sum(g['outcome']=='loss' and g['pieces']<=100 for g in games),
                attack_per_piece=sum(g['sent'] for g in games)/max(1, sum(g['pieces'] for g in games)),
                mean_peak_holes=sum(g['peak_holes'] for g in games)/len(games))
        write_json(destination, dict(model=str(target), seeds=list(range(seed_start,seed_start+episodes)), max_pieces=max_pieces,
                                    complete=len(records)==total, games=records, summary=summary))

    # Heuristic speeds retain their usual 1.0/1.3/0.8 ratios.
    for style in ('balanced', 'aggressive', 'defensive'):
        for profile in profiles:
            games = evaluate_model(learner, episodes=episodes, seed=seed_start, max_pieces=max_pieces,
                                   profile=profile, opponent=style, verbose=False)
            for g in games:
                g['opponent'] = 'heuristic_'+style
                g['seat'] = 'first'
            records.extend(games)
            save()
            print(f'panel {len(records)}/{total} heuristic_{style} {profile}', flush=True)

    class Counted:
        def __init__(self, model):
            self.model, self.moves = model, 0
            self.observation_version = model.observation_version

        def parameters(self):
            return self.model.parameters()

        def batch_predict(self, states, device):
            self.moves += 1
            return self.model.batch_predict(states, device)

    # Each frozen matchup swaps seats with the same seat RNG seeds and equal speed.
    with torch.inference_mode():
        for name, opponent in zip(names, pool.models):
            for profile in profiles:
                for seed in range(seed_start, seed_start+episodes):
                    for seat in ('first', 'second'):
                        a, b = (learner, opponent) if seat == 'first' else (opponent, learner)
                        env = BattleMatch(profile, 'balanced', seed, max_pieces, player_pps=1.,
                                          recovery_weight=a.recovery_weight, observation_version=a.observation_version)
                        env.set_opponent_model(b)
                        counted = Counted(b)
                        own = env.player if seat == 'first' else env.enemy
                        peak_holes = 0
                        while env.outcome is None:
                            entries = list(env.get_next_states().items())
                            values = a.batch_predict([v[0] for _,v in entries], 'cuda')
                            action, (_, sequence) = entries[max(range(len(values)), key=values.__getitem__)]
                            env.step(action, sequence, mode='realistic', opponent_model=counted)
                            peak_holes = max(peak_holes, board_health(own.board[own.hidden_rows:])['holes'])
                        outcome = env.outcome
                        if seat == 'second':
                            outcome = {'win':'loss', 'loss':'win'}.get(outcome, outcome)
                        assert own.generated == own.sent + own.cancelled
                        records.append(dict(seed=seed, profile=profile, opponent=name, seat=seat,
                            outcome=outcome, pieces=env.pieces if seat=='first' else counted.moves,
                            sent=own.sent, cancelled=own.cancelled, lines=own.lines_cleared, peak_holes=peak_holes))
                        save()
                print(f'panel {len(records)}/{total} {name} {profile}', flush=True)


def verify_source():
    manifest = json.loads((REPERTOIRE/'manifest.json').read_text())
    for item in manifest['models']:
        assert hashlib.sha256((REPERTOIRE/item['file']).read_bytes()).hexdigest() == item['sha256']
    import torch
    checkpoint = torch.load(SOURCE, map_location='cpu', weights_only=False)
    reference = torch.load(REPERTOIRE/'v4_final.pth', map_location='cpu', weights_only=True)
    if checkpoint['step'] != 100000 or checkpoint['format_version'] != 4:
        raise ValueError('Expected the preserved V4 100k full training state')
    if not all(torch.equal(value, reference['state_dict'][key]) for key, value in checkpoint['online'].items()):
        raise ValueError('Source training state does not match preserved V4 final weights')
    if checkpoint['config']['self_play_every'] or checkpoint['config']['self_play_probability']:
        raise ValueError('Expected a heuristic-only source run')
    source_check = dict(step=checkpoint['step'], replay_size=len(checkpoint['replay']['buffer']),
                        epsilon_schedule=checkpoint['epsilon_val'], matches_preserved_v4_final=True,
                        best_validation_step=checkpoint['training_state'].get('best_validation_step'),
                        learning_rates=[group['lr'] for group in checkpoint['optimizer']['param_groups']],
                        source_bytes=SOURCE.stat().st_size, source_mtime_ns=SOURCE.stat().st_mtime_ns)
    del checkpoint, reference
    import gc
    gc.collect()
    return source_check


def run_stage(output, status, stage, command, folder):
    folder.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with (folder/'stdout.log').open('w') as stdout, (folder/'stderr.log').open('w') as stderr:
        child = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=stderr,
                                 creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        status.update(stage=stage, child_pid=child.pid, updated_at=datetime.now(timezone.utc).isoformat())
        status['stages'][stage] = dict(status='running', command=command)
        write_json(output/'status.json', status)
        code = child.wait()
    status['stages'][stage].update(status='complete' if code==0 else 'failed', exit_code=code,
                                  elapsed_seconds=time.monotonic()-started)
    write_json(output/'status.json', status)
    if code:
        raise RuntimeError(f'{stage} failed with exit code {code}; see {folder}/stderr.log')


def supervise(output):
    output.mkdir(parents=True, exist_ok=True)
    if (output/'experiment.json').exists():
        raise ValueError('Experiment already exists; inspect status instead of overwriting')
    source_check = verify_source()
    protocol = dict(source=str(SOURCE), starting_step=100000, final_step=125000,
        additional_steps_per_branch=25000, frozen_probability=.25,
        frozen_training_models=list(NAMES[:3]), held_out_from_training='v5_final',
        selection_seed=61042, evaluation_seeds=[60000,60001,60002], evaluation_games_per_model=99,
        evaluation_cap=500, training_speed='Preserve sampled heuristic speed when replacing its policy',
        inherited_match='Complete restored match unchanged; sample new opponents at subsequent resets',
        validation='Inherited training validation; final fixed panel evaluates final weights, not selected best',
        source_check=source_check,
        source_code_sha256={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
            ('rl/run_train.py','tetris_ai/frozen_opponents.py','tetris_ai/multiplayer.py','rl/experiments/run_opponent_pilot.py')})
    write_json(output/'experiment.json', protocol)
    status = dict(status='running', supervisor_pid=os.getpid(), stages={})

    try:
        for name, probability in [('control', 0.), ('mixed', .25)]:
            if SOURCE.stat().st_size != source_check['source_bytes'] or SOURCE.stat().st_mtime_ns != source_check['source_mtime_ns']:
                raise ValueError('Source checkpoint changed during the experiment')
            config = output/f'{name}_opponents.json'
            write_json(config, dict(probability=probability, seed=61042,
                models=[str(REPERTOIRE/f'{n}.pth') for n in NAMES[:3]] if probability else []))
            folder = output/name
            command = [sys.executable, '-u', str(ROOT/'rl/run_train.py'), '--resume', str(SOURCE),
                       '--output', str(folder), '--steps', '125000', '--device', 'cuda', '--threads', '4',
                       '--search-backend', 'native', '--save-every', '5000', '--branch-opponents', str(config)]
            run_stage(output, status, 'train_'+name, command, folder)
        for name, target in [('baseline', REPERTOIRE/'v4_final.pth'),
                             ('control', output/'control/model_final.pth'), ('mixed', output/'mixed/model_final.pth')]:
            folder = output/'evaluation'/name
            run_stage(output, status, 'evaluate_'+name, [sys.executable, '-u', '-m', 'rl.experiments.run_opponent_pilot',
                '--panel-model', str(target), '--output', str(folder/'results.json')], folder)
        status.update(status='complete', child_pid=None, stage='complete', updated_at=datetime.now(timezone.utc).isoformat())
        write_json(output/'status.json', status)
    except BaseException as error:
        status.update(status='failed', error=str(error), updated_at=datetime.now(timezone.utc).isoformat())
        write_json(output/'status.json', status)
        raise


def supervise_v6(output):
    output.mkdir(parents=True, exist_ok=True)
    if (output/'experiment.json').exists():
        raise ValueError('Experiment already exists; inspect status instead of overwriting')
    source_check = verify_source()
    if source_check['best_validation_step'] != 100000 or source_check['learning_rates'] != [1e-4]:
        raise ValueError('V6 expects the 100k source to be its validation best, with learning rate 1e-4')
    reference = ROOT/'logs/opponent-diversity-20261201-pilot/mixed'
    reference_config = json.loads((reference/'config.json').read_text())
    previous_opponents = json.loads((reference.parent/'mixed_opponents.json').read_text())
    branch = dict(previous_opponents, learning_rate=3e-5, eval_every=5000, save_best_checkpoint=True)
    if branch['probability'] != .25 or branch['seed'] != 61042:
        raise ValueError('The fixed-opponent reference configuration changed')
    if reference_config['observation_version'] != 4 or reference_config['steps'] != 125000:
        raise ValueError('The comparison run is not the expected V4 continuation')
    config = output/'branch.json'
    write_json(config, branch)
    protocol = dict(name='v6_learning_rate', source=str(SOURCE), source_check=source_check,
        starting_step=100000, final_step=125000, additional_steps=25000,
        learning_rate=3e-5, reference_learning_rate=1e-4, reference_run=str(reference),
        frozen_probability=.25, frozen_models=list(NAMES[:3]), held_out_from_training='v5_final',
        selection_seed=61042, validation_interval=5000, validation_seeds=list(range(20000,20005)),
        confirmation_seeds=[62000,62001,62002], confirmation_games_per_model=99,
        confirmation_models=['original_v4', 'reference_mixed_105k', 'v6_validation_best'],
        preserved='CNN architecture, rewards, replay, Adam moments, target network, exploration, teacher/recovery settings, initial match and RNGs',
        changes='Learning rate; more frequent read-only validation and full best-state preservation',
        source_code_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
            ('rl/run_train.py','rl/experiments/run_opponent_pilot.py','tetris_ai/frozen_opponents.py','tetris_ai/model.py')})
    write_json(output/'experiment.json', protocol)
    status=dict(status='running',supervisor_pid=os.getpid(),stages={})
    try:
        command=[sys.executable,'-u',str(ROOT/'rl/run_train.py'),'--resume',str(SOURCE),
                 '--output',str(output/'training'),'--steps','125000','--device','cuda','--threads','4',
                 '--search-backend','native','--save-every','5000','--branch-config',str(config)]
        run_stage(output,status,'train_v6',command,output/'training')
        best=json.loads((output/'training/best_checkpoint.json').read_text())
        status['best_step']=best['step']
        targets=[('original_v4',REPERTOIRE/'v4_final.pth'),
                 ('reference_mixed_105k',reference/'model_step105000.pth'),
                 ('v6_best',output/'training/model_best.pth')]
        for name,target in targets:
            folder=output/'evaluation'/name
            run_stage(output,status,'evaluate_'+name,[sys.executable,'-u','-m','rl.experiments.run_opponent_pilot',
                '--panel-model',str(target),'--panel-seed','62000','--output',str(folder/'results.json')],folder)
        status.update(status='complete',stage='complete',child_pid=None,updated_at=datetime.now(timezone.utc).isoformat())
        write_json(output/'status.json',status)
    except BaseException as error:
        status.update(status='failed',error=str(error),updated_at=datetime.now(timezone.utc).isoformat())
        write_json(output/'status.json',status)
        raise


def supervise_retention(output):
    output.mkdir(parents=True, exist_ok=True)
    if (output/'experiment.json').exists():
        raise ValueError('Experiment already exists; inspect status instead of overwriting')
    source_check = verify_source()
    if source_check['best_validation_step'] != 100000 or source_check['learning_rates'] != [1e-4]:
        raise ValueError('Retention expects the original V4 100k validation best at learning rate 1e-4')
    reference = ROOT/'logs/opponent-diversity-20261201-pilot/mixed'
    control = reference/'model_step110000.pth'
    if not control.is_file():
        raise ValueError('The matched 110k mixed-opponent control is missing')
    previous = json.loads((reference.parent/'mixed_opponents.json').read_text())
    if previous['probability'] != .25 or previous['seed'] != 61042:
        raise ValueError('The fixed-opponent reference configuration changed')
    config = output/'branch.json'
    write_json(config, dict(previous, replay_retention_fraction=.2, eval_every=5000,
                            save_best_checkpoint=True))
    write_json(output/'experiment.json', dict(name='source_replay_retention', source=str(SOURCE),
        source_check=source_check, starting_step=100000, final_step=110000, additional_steps=10000,
        learning_rate=1e-4, source_replay_fraction=.2, source_replay_size=source_check['replay_size'],
        rolling_replay_size=source_check['replay_size'],
        sampling='Independent 20% source/80% rolling choice per draw; PER within each pool; beta=.4; joint batch normalization of importance weights for the intended mixture',
        source_policy='Transitions fixed, priorities and Double DQN targets updated; not imitation or frozen target labels',
        overlap='Rolling pool initially retains original replay; all original rolling entries replaced by 110k',
        frozen_probability=.25, frozen_models=list(NAMES[:3]), selection_seed=61042,
        reference_run=str(reference), reference_weights=str(control),
        reference_sha256=hashlib.sha256(control.read_bytes()).hexdigest(),
        validation_interval=5000, validation_seeds=list(range(20000,20005)),
        confirmation_seeds=[63000,63001,63002], confirmation_games_per_model=99,
        confirmation_models=['original_v4', 'control_mixed_110k', 'retention_final_110k'],
        endpoint='Compare matched final110k weights, not a validation-selected endpoint; preserve best full state separately',
        preserved='Architecture, rewards, learning rate, Adam moments, target network, initial rolling replay, exploration, teacher/recovery settings, initial match and RNGs',
        source_code_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
            ('rl/run_train.py','rl/experiments/run_opponent_pilot.py','tetris_ai/memory_buffer.py',
             'tetris_ai/ddqn_agent.py','tetris_ai/frozen_opponents.py','tetris_ai/model.py')}))
    status = dict(status='running', supervisor_pid=os.getpid(), stages={})
    try:
        run_stage(output, status, 'train_retention', [sys.executable,'-u',str(ROOT/'rl/run_train.py'),
            '--resume',str(SOURCE),'--output',str(output/'training'),'--steps','110000',
            '--device','cuda','--threads','4','--search-backend','native','--save-every','5000',
            '--branch-config',str(config)], output/'training')
        status['best_step'] = json.loads((output/'training/best_checkpoint.json').read_text())['step']
        targets = [('original_v4', REPERTOIRE/'v4_final.pth'),
                   ('control_mixed_110k', control), ('retention_final_110k', output/'training/model_final.pth')]
        for name, target in targets:
            folder = output/'evaluation'/name
            run_stage(output, status, 'evaluate_'+name, [sys.executable,'-u','-m','rl.experiments.run_opponent_pilot',
                '--panel-model',str(target),'--panel-seed','63000','--output',str(folder/'results.json')], folder)
        status.update(status='complete', stage='complete', child_pid=None,
                      updated_at=datetime.now(timezone.utc).isoformat())
        write_json(output/'status.json',status)
    except BaseException as error:
        status.update(status='failed', error=str(error), updated_at=datetime.now(timezone.utc).isoformat())
        write_json(output/'status.json',status)
        raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--panel-model', type=Path)
    p.add_argument('--panel-episodes', type=int, default=3)
    p.add_argument('--panel-max-pieces', type=int, default=500)
    p.add_argument('--panel-seed', type=int, default=60000)
    p.add_argument('--panel-opponents', type=Path, help='JSON list of frozen CNN weights with distinct filename stems')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--v6', action='store_true', help='Run the 3e-5 continuation, using the completed 1e-4 run as reference')
    mode.add_argument('--retention', action='store_true', help='Run 10k steps with 20% retained V4 replay and compare matched 110k endpoints')
    args = p.parse_args()
    if args.panel_model:
        if args.panel_episodes < 1 or args.panel_max_pieces < 1:
            p.error('Panel episodes and cap must be positive')
        panel(args.panel_model, args.output, args.panel_episodes, args.panel_max_pieces, args.panel_seed,
              opponent_models=json.loads(args.panel_opponents.read_text()) if args.panel_opponents else None)
    elif args.v6:
        supervise_v6(args.output.resolve())
    elif args.retention:
        supervise_retention(args.output.resolve())
    else:
        supervise(args.output.resolve())
