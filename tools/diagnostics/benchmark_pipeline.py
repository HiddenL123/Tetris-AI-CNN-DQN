"""Bounded live-search/learner benchmark, without loading saved models or replay.

Measures steady-state components, excluding imports, initialization, checkpoint
I/O and validation. Uses mixed heuristic/random actions to exercise both healthy
and damaged boards; this is a throughput workload, not a playing-strength test.
"""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import argparse
import cProfile
import hashlib
import json
import pstats
import random
import runpy
import time
from pathlib import Path

import numpy as np
import torch

from tetris_ai.ddqn_agent import DDQNAgent
from tetris_ai.model import MultiplayerCNN
from tetris_ai.multiplayer import BattleMatch, heuristic_choice


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--steps', type=int, default=128)
    parser.add_argument('--observation-version', type=int, choices=[4, 5], default=5)
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--search-backend', choices=['auto', 'python', 'native'], default='auto')
    parser.add_argument('--legacy-search', action='store_true',
                        help='Use the frozen test oracle for a matched before/after benchmark')
    parser.add_argument('--transfer', choices=['original', 'float32_host', 'nonblocking', 'packed'],
                        default='original', help='Diagnostic replay input transfer experiment only')
    parser.add_argument('--output')
    args = parser.parse_args()
    if args.steps < 32 or args.threads < 1:
        parser.error('Use at least 32 steps and one thread')
    from tetris_ai import native_search
    native_search.set_backend(args.search_backend)
    if args.legacy_search:
        from tetris_ai.env import intEnv
        oracle = Path(__file__).resolve().parents[2] / 'tests' / 'reference_search.py'
        intEnv.get_next_states = runpy.run_path(str(oracle))['reference_search']
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(args.threads)
    agent = DDQNAgent(model=MultiplayerCNN(args.observation_version), device=args.device,
                      mem_size=256, replay_start_size=32, discount=.99)
    if args.transfer != 'original':
        from tools.diagnostics.benchmark_tensor_transfers import transfer
        agent.tensors = lambda states: transfer(agent, states, args.transfer)
    env = BattleMatch(seed=42, profile='mixed', opponent='mixed', vary=True,
                      recovery_weight=1., recovery_probability=.3,
                      observation_version=args.observation_version)
    candidates = env.get_next_states()
    # Warm up device kernels outside the timed region.
    for _ in range(3):
        agent.model.batch_predict([v[0] for v in candidates.values()], args.device)
    times = dict(search=0., policy=0., environment=0., learner=0.)
    trajectory = []
    profiler = cProfile.Profile() if args.profile else None

    def sync():
        if args.device == 'cuda':
            torch.cuda.synchronize()

    def measured(name, fn):
        sync()
        start = time.perf_counter()
        result = fn()
        sync()
        times[name] += time.perf_counter() - start
        return result

    sync()
    start = time.perf_counter()
    if profiler:
        profiler.enable()
    for step in range(args.steps):
        # Exercise CNN inference, but use deterministic external choices so
        # small GPU rounding differences cannot change benchmark trajectories.
        measured('policy', lambda: agent.model.batch_predict(
            [v[0] for v in candidates.values()], args.device))
        action, (state, seq) = (heuristic_choice(candidates, 'defensive') if step % 4
                               else random.choice(list(candidates.items())))
        reward, done = measured('environment', lambda: env.step(action, seq))
        trajectory.append((action, seq, reward, env.metrics(), env.player.board, env.enemy.board))
        following = {} if done else measured('search', env.get_next_states)
        agent.add_to_memory(state, [v[0] for v in following.values()], reward, done)
        if (step + 1) % 4 == 0:
            measured('learner', lambda: agent.train(32))
        agent.increment_step()
        if done:
            env.reset()
            following = measured('search', env.get_next_states)
        candidates = following
    if profiler:
        profiler.disable()
    elapsed = time.perf_counter() - start
    result = dict(device=args.device, threads=args.threads, steps=args.steps,
                  observation_version=args.observation_version, profiled=args.profile,
                  legacy_search=args.legacy_search,
                  search_backend='legacy' if args.legacy_search else native_search.backend(),
                  transfer=args.transfer,
                  seconds=elapsed, steps_per_second=args.steps / elapsed,
                  component_seconds=times,
                  trajectory_sha256=hashlib.sha256(json.dumps(trajectory).encode()).hexdigest())
    print(json.dumps(result, indent=2))
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2))
        if profiler:
            profiler.dump_stats(str(path.with_suffix('.prof')))
    if profiler:
        pstats.Stats(profiler).strip_dirs().sort_stats('cumtime').print_stats(25)


if __name__ == '__main__':
    main()
