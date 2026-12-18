"""Compare replay input transfers and inference chunks without modifying training.

Uses fresh weights and a small generated batch. Timings include CPU preparation
and synchronized GPU execution; no saved model or replay files are loaded.
"""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import argparse
import json
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from tetris_ai.ddqn_agent import DDQNAgent
from tetris_ai.model import MultiplayerCNN
from tetris_ai.multiplayer import BattleMatch, heuristic_choice


def transfer(agent, states, mode):
    arrays = [np.asarray([state[i] for state in states], dtype=np.float32) for i in range(3)]
    if mode == 'packed':
        board_shape = arrays[0].shape
        board_size = int(np.prod(board_shape[1:]))
        scalar_size = arrays[1].shape[1]
        packed = np.concatenate((arrays[0].reshape(len(states), -1), arrays[1], arrays[2]), axis=1)
        tensor = torch.from_numpy(packed).to(agent.device)
        return (tensor[:, :board_size].reshape(board_shape).unsqueeze(1),
                tensor[:, board_size:board_size + scalar_size],
                tensor[:, board_size + scalar_size:])
    tensors = [torch.from_numpy(a).to(agent.device, non_blocking=mode == 'nonblocking') for a in arrays]
    return tensors[0].unsqueeze(1), tensors[1], tensors[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--repeats', type=int, default=9)
    parser.add_argument('--output')
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('Repeats must be positive')
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    agent = DDQNAgent(model=MultiplayerCNN(5), device=args.device)
    env = BattleMatch(seed=42, recovery_weight=1., observation_version=5, max_pieces=16)
    candidates = env.get_next_states()
    batch = []
    for _ in range(32):
        action, (state, sequence) = heuristic_choice(candidates)
        reward, done = env.step(action, sequence)
        following = {} if done else env.get_next_states()
        batch.append((state, [v[0] for v in following.values()], reward, done, 1))
        if done:
            env.reset()
            following = env.get_next_states()
        candidates = following
    original = agent.tensors
    reference = agent.replay_targets(batch)
    cases = [(mode, chunk) for chunk in (128, 256, 512)
             for mode in ('original', 'float32_host', 'nonblocking', 'packed')]
    timings = {case: [] for case in cases}
    differences = {}

    def sync():
        if args.device == 'cuda':
            torch.cuda.synchronize()

    def configure(mode, chunk):
        agent.candidate_batch_size = chunk
        agent.tensors = original if mode == 'original' else lambda states: transfer(agent, states, mode)

    for case in cases:
        configure(*case)
        inputs = [t[0] for t in batch]
        for actual, expected in zip(agent.tensors(inputs), original(inputs)):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        actual = agent.replay_targets(batch)
        torch.testing.assert_close(actual, reference, atol=1e-4, rtol=1e-4)
        differences[case] = (actual - reference).abs().max().item()
        for _ in range(2):
            agent.replay_targets(batch)
    # Interleave methods so GPU clock/thermal drift doesn't favor one block.
    order_rng = random.Random(5)
    for _ in range(args.repeats):
        order_rng.shuffle(cases)
        for case in cases:
            configure(*case)
            sync()
            start = time.perf_counter()
            agent.replay_targets(batch)
            sync()
            timings[case].append(time.perf_counter() - start)
    result = dict(device=args.device, repeats=args.repeats,
                  candidate_count=sum(len(t[1]) for t in batch),
                  cases=[dict(transfer=mode, chunk=chunk, median_seconds=statistics.median(values),
                              max_target_difference=differences[(mode, chunk)])
                         for (mode, chunk), values in timings.items()])
    print(json.dumps(result, indent=2))
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
