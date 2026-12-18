import contextlib
import copy
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from rl.run_train import parser, save_weights, train
from tetris_ai.ddqn_agent import DDQNAgent
from tetris_ai.frozen_opponents import FrozenOpponents
from tetris_ai.model import MultiplayerCNN
from tetris_ai.multiplayer import BattleMatch, heuristic_choice


class FrozenOpponentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def assert_nested_equal(self, a, b):
        if torch.is_tensor(a):
            self.assertTrue(torch.equal(a, b))
        elif isinstance(a, np.ndarray):
            np.testing.assert_array_equal(a, b)
        elif isinstance(a, dict):
            self.assertEqual(a.keys(), b.keys())
            for k in a:
                self.assert_nested_equal(a[k], b[k])
        elif isinstance(a, (list, tuple)):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.assert_nested_equal(x, y)
        else:
            self.assertEqual(a, b)

    def test_versions_context_and_selection_rng_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for version in (4, 5):
                path = Path(tmp)/f'v{version}.pth'
                save_weights(path, MultiplayerCNN(version))
                paths.append(str(path))
            before = (random.getstate(), np.random.get_state(), torch.get_rng_state())
            pool = FrozenOpponents.from_config(dict(probability=1., models=paths, seed=8), 'cpu')
            self.assert_nested_equal(before, (random.getstate(), np.random.get_state(), torch.get_rng_state()))
            env = BattleMatch(seed=8, recovery_probability=1., observation_version=4)
            rng = env.rng.getstate()
            board, queue = copy.deepcopy(env.enemy.board), copy.deepcopy(env.enemy.queue)
            for model in pool.models:
                env.set_opponent_model(model)
                states = env.enemy.get_next_states()
                self.assertTrue(all(len(s[0][1]) == model.scalar_feature_dim for s in states.values()))
                self.assertEqual(env.enemy.board, board)
                self.assertEqual(env.enemy.queue, queue)
                self.assertEqual(env.rng.getstate(), rng)
                if model.observation_version == 5:
                    self.assertEqual(env.enemy.next_lock_clock, env.clock)
                self.assertTrue(all(not p.requires_grad for p in model.parameters()))
            resumed = FrozenOpponents(copy.deepcopy(pool.state), 'cpu')
            for _ in range(8):
                pool.choose(env)
                resumed.choose(env)
                self.assertEqual(pool.active_name, resumed.active_name)
            model = pool.models[1]
            env.set_opponent_model(model)
            action, (_, seq) = heuristic_choice(env.get_next_states())
            env.step(action, seq, opponent_model=model)
            self.assertEqual(env.player.observation_version, 4)
            env.reset()
            env.set_opponent_model(None)
            self.assertEqual(env.enemy.observation_version, 4)

    def test_zero_probability_branch_and_mixed_resume_are_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = root/'v5.pth'
            save_weights(weights, MultiplayerCNN(5))
            configs = {}
            for name, probability in [('zero', 0.), ('mixed', 1.), ('retained', 1.)]:
                configs[name] = root/f'{name}.json'
                config = dict(probability=probability, models=[str(weights)] if probability else [], seed=42)
                if name == 'retained':
                    config['replay_retention_fraction'] = .2
                configs[name].write_text(json.dumps(config))

            def run(name, steps, source=None, branch=None):
                args = ['--steps', str(steps), '--output', str(root/name), '--device', 'cpu',
                        '--threads', '1', '--memory', '8', '--warmup', '2', '--batch-size', '2',
                        '--train-every', '1', '--max-pieces', '1', '--self-play-every', '0',
                        '--self-play-probability', '0', '--eval-every', '0']
                if source:
                    args += ['--resume', str(root/source/'checkpoint_latest.pt')]
                if branch:
                    args += ['--branch-opponents', str(configs[branch])]
                with contextlib.redirect_stdout(io.StringIO()):
                    train(parser().parse_args(args))
                return torch.load(root/name/'checkpoint_latest.pt', map_location='cpu', weights_only=False)

            run('base', 4)
            control = run('control', 8, 'base')
            zero = run('zero', 8, 'base', 'zero')
            for key in ['online', 'target', 'optimizer', 'replay', 'python_rng', 'numpy_rng', 'torch_rng']:
                self.assert_nested_equal(control[key], zero[key])
            for variant in ('mixed', 'retained'):
                direct = run(variant+'_direct', 8, 'base', variant)
                run(variant+'_split', 6, 'base', variant)
                resumed = run(variant+'_resumed', 8, variant+'_split')
                for key in ['online', 'target', 'optimizer', 'replay', 'python_rng', 'numpy_rng', 'torch_rng']:
                    self.assert_nested_equal(direct[key], resumed[key])
                self.assertEqual(resumed['opponent_observation_version'], 5)
                for side in ['player', 'enemy']:
                    self.assertEqual(getattr(direct['env'], side).board, getattr(resumed['env'], side).board)
                a, b = direct['training_state']['frozen_opponents'], resumed['training_state']['frozen_opponents']
                self.assertEqual(a['selected'], b['selected'])
                self.assertEqual(a['rng'].getstate(), b['rng'].getstate())
                if variant == 'retained':
                    self.assertEqual(len(resumed['replay']['retained']['buffer']), 4)
                    self.assertEqual(resumed['replay']['retained']['fraction'], .2)
                    self.assertGreater(resumed['replay']['retained']['source_draws'], 0)

    def test_learning_rate_branch_retains_adam_and_best_state_resumes_exactly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            weights=root/'v5.pth';save_weights(weights,MultiplayerCNN(5))
            config=root/'branch.json'
            config.write_text(json.dumps(dict(probability=1.,models=[str(weights)],seed=42,
                learning_rate=3e-5,eval_every=2,save_best_checkpoint=True)))

            def result(outcome):
                return [dict(profile=profile,opponent='balanced',outcome=outcome,pieces=2,
                    lines=0,sent=0,peak_holes=0,opening_base_q=0,base_return=0,
                    terminal_base_q=0,terminal_base_reward=0) for profile in ['balanced','combo','pressure']]

            def run(name,steps,source=None,branch=False,outcomes=None):
                args=['--steps',str(steps),'--output',str(root/name),'--device','cpu','--threads','1',
                      '--memory','8','--warmup','2','--batch-size','2','--train-every','1',
                      '--max-pieces','1','--self-play-every','0','--self-play-probability','0','--eval-every','4',
                      '--eval-opponent','balanced']  # This fixture mocks the legacy heuristic evaluator.
                if source:args+=['--resume',str(root/source)]
                if branch:args+=['--branch-config',str(config)]
                with contextlib.redirect_stdout(io.StringIO()), patch('rl.run_train.evaluate_model',
                        side_effect=[result(o) for o in (outcomes or [])]):
                    train(parser().parse_args(args))
                return torch.load(root/name/'checkpoint_latest.pt',map_location='cpu',weights_only=False)

            source=run('source',4,outcomes=['capped'])
            start=run('start',4,'source/checkpoint_latest.pt',branch=True)
            for key in ['online','target','replay','python_rng','numpy_rng','torch_rng']:
                self.assert_nested_equal(source[key],start[key])
            self.assert_nested_equal(source['optimizer']['state'],start['optimizer']['state'])
            self.assertEqual(start['optimizer']['param_groups'][0]['lr'],3e-5)
            self.assertEqual(start['config']['eval_every'],2)
            self.assertTrue((root/'start/checkpoint_best.pt').is_file())
            direct=run('direct',8,'source/checkpoint_latest.pt',branch=True,outcomes=['win','capped'])
            best=torch.load(root/'direct/checkpoint_best.pt',map_location='cpu',weights_only=False)
            self.assertEqual(best['step'],6)
            self.assertEqual(best['training_state']['best_checkpoint_step'],6)
            best_weights=torch.load(root/'direct/model_best.pth',map_location='cpu',weights_only=True)
            self.assert_nested_equal(best['online'],best_weights['state_dict'])
            resumed=run('resumed',8,'direct/checkpoint_best.pt',outcomes=['capped'])
            for key in ['online','target','optimizer','replay','python_rng','numpy_rng','torch_rng']:
                self.assert_nested_equal(direct[key],resumed[key])
            self.assertEqual(resumed['optimizer']['param_groups'][0]['lr'],3e-5)
            self.assertEqual(resumed['config']['eval_every'],2)
            self.assertTrue(resumed['config']['save_best_checkpoint'])
            self.assertEqual(resumed['training_state']['best_checkpoint_step'],6)
            self.assertFalse(list(root.rglob('*.tmp')))

    def test_plain_resume_matches_uninterrupted_across_100k_target_sync(self):
        # A synthetic step offset exercises the real 100k epsilon/target-sync
        # boundary in eight placements; no long training run is needed.
        def near_boundary_agent(**kwargs):
            agent = DDQNAgent(**kwargs)
            agent.step = 99996
            agent._step_epsilon()
            return agent

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def run(name, steps, source=None):
                args = ['--steps', str(steps), '--output', str(root/name), '--device', 'cpu',
                        '--threads', '1', '--memory', '8', '--warmup', '2', '--batch-size', '2',
                        '--train-every', '1', '--max-pieces', '3', '--self-play-every', '0',
                        '--self-play-probability', '0', '--eval-every', '0']
                if source:
                    args += ['--resume', str(root/source/'checkpoint_latest.pt')]
                with contextlib.redirect_stdout(io.StringIO()), patch('rl.run_train.DDQNAgent', near_boundary_agent):
                    train(parser().parse_args(args))
                return torch.load(root/name/'checkpoint_latest.pt', map_location='cpu', weights_only=False)

            direct = run('continuous', 100004)
            for step in (100000, 100001):
                split = f'pause_{step}'
                paused = run(split, step)
                if step == 100000:
                    self.assert_nested_equal(paused['online'], paused['target'])
                resumed = run(f'resumed_{step}', 100004, split)
                for key in ('online', 'target', 'optimizer', 'replay', 'python_rng', 'numpy_rng',
                            'torch_rng', 'epsilon_val', 'candidates'):
                    self.assert_nested_equal(direct[key], resumed[key])
                self.assertEqual(direct['env'].rng.getstate(), resumed['env'].rng.getstate())
                self.assertEqual(direct['env'].pieces, resumed['env'].pieces)
                self.assertEqual(direct['env'].clock, resumed['env'].clock)
                for side in ('player', 'enemy'):
                    a, b = getattr(direct['env'], side), getattr(resumed['env'], side)
                    self.assertEqual(a.board, b.board)
                    self.assertEqual(a.queue, b.queue)
                    self.assertEqual(a.pending, b.pending)


if __name__ == '__main__':
    unittest.main()
