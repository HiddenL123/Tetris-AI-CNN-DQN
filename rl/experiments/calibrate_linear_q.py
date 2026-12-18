"""Short CPU stability calibration for the experimental linear-Q learner."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import argparse
import json
import random
from collections import Counter
from pathlib import Path
import time

import numpy as np
import torch

from tetris_ai import native_search
from tetris_ai.linear_policy import PRESETS
from tetris_ai.linear_q import LinearQAgent
from tetris_ai.multiplayer import BattleMatch


LEARNING_RATES = (1e-4, 3e-4, 1e-3)
SEEDS = (106000, 106001, 106002)
PLACEMENTS = 128


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_trial(learning_rate, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = BattleMatch("balanced", "balanced", seed=seed, max_pieces=PLACEMENTS,
                      player_pps=1., discount=.99, observation_version=4)
    agent = LinearQAgent(
        PRESETS["balanced"], learning_rate, device="cpu", replay_capacity=512,
        warmup=16, batch_size=16, target_update_every=32, discount=.99,
        epsilon=.15, seed=seed)
    initial = agent.model.weight.detach().numpy().copy()
    candidates = env.get_next_states()
    losses, td_errors, outcomes, rewards = [], [], [], []

    for _ in range(PLACEMENTS):
        entries = list(candidates.items())
        index = agent.select_index(candidates)
        action, (state, sequence) = entries[index]
        reward, done = env.step(action, sequence)
        following = {} if done else env.get_next_states()
        agent.remember(state, [value[0] for value in following.values()], reward, done)
        agent.train()
        if agent.last_loss is not None:
            losses.append(agent.last_loss)
            td_errors.append(agent.last_td_error)
        rewards.append(float(reward))
        agent.increment_step()
        if done:
            outcomes.append(env.metrics()["outcome"])
            env.reset()
            candidates = env.get_next_states()
        else:
            candidates = following

    final = agent.model.weight.detach().cpu().numpy()
    if not np.isfinite(final).all() or not np.isfinite(losses).all():
        raise FloatingPointError("Calibration produced non-finite parameters or losses")
    return {
        "learning_rate": learning_rate,
        "seed": seed,
        "placements": PLACEMENTS,
        "optimizer_updates": agent.update_count,
        "mean_huber_loss": float(np.mean(losses)) if losses else None,
        "max_huber_loss": float(np.max(losses)) if losses else None,
        "mean_absolute_td_error": float(np.mean(td_errors)) if td_errors else None,
        "mean_reward": float(np.mean(rewards)),
        "outcomes": dict(Counter(outcomes)),
        "initial_parameters": initial.tolist(),
        "final_parameters": final.tolist(),
        "parameter_delta": (final - initial).tolist(),
        "raw_coefficients": agent.model.raw_coefficients(),
    }


def main(output):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    native_search.set_backend("python")
    torch.set_num_threads(1)
    protocol = {
        "purpose": "Numerical learning-rate calibration only; not a playing-strength evaluation.",
        "algorithm": "One-step linear Double DQN with prioritized replay and a frozen target model.",
        "features": ["attack", "holes", "bumpiness", "sum_height", "cleared_lines"],
        "inputs": "Own candidate placement summaries only; opponent summaries are excluded.",
        "initial_policy": "Balanced heuristic weights; all three rates use matched episode seeds.",
        "profiles_and_opponents": "Balanced profile against balanced heuristic at equal 1 PPS.",
        "learning_rates": list(LEARNING_RATES),
        "seeds": list(SEEDS),
        "placements_per_trial": PLACEMENTS,
        "replay": {"capacity": 512, "warmup": 16, "batch_size": 16, "target_sync": 32},
        "discount": .99,
        "epsilon": .15,
        "device": "cpu",
        "search_backend": "python",
        "scope": "Prototype smoke only; no PBT, CNN comparisons or strength claims.",
    }
    status = {"status": "running", "completed_trials": 0, "total_trials": len(LEARNING_RATES) * len(SEEDS)}
    write_json(output / "protocol.json", protocol)
    write_json(output / "status.json", status)
    trials = []
    started = time.monotonic()
    try:
        for rate in LEARNING_RATES:
            for seed in SEEDS:
                result = run_trial(rate, seed)
                trials.append(result)
                write_json(output / "results.json", {"protocol": protocol, "trials": trials})
                status["completed_trials"] = len(trials)
                status["elapsed_seconds"] = time.monotonic() - started
                write_json(output / "status.json", status)
                print(
                    "lr={:.1g} seed={} updates={} mean_loss={} max_abs_delta={:.6g}".format(
                        rate, seed, result["optimizer_updates"], result["mean_huber_loss"],
                        max(abs(value) for value in result["parameter_delta"])),
                    flush=True)
        status.update(status="complete", elapsed_seconds=time.monotonic() - started)
        write_json(output / "status.json", status)
    except BaseException as error:
        status.update(status="failed", error=repr(error), elapsed_seconds=time.monotonic() - started)
        write_json(output / "status.json", status)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    main(parser.parse_args().output)
