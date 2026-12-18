"""Train a five-feature linear-Q population with ranked 3/2/1 branching."""

# Support direct file execution as well as python -m from the repository root.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import argparse
from collections import Counter
import hashlib
import os
import json
import random
from pathlib import Path
import shutil

import numpy as np
import torch

from evaluation.run_champion_tournament import MODELS, PROFILES, play, row
from tetris_ai import native_search
from tetris_ai.linear_policy import LinearPolicy, PRESETS
from tetris_ai.linear_q import (
    LinearQAgent,
    LinearQModel,
    parameters_from_heuristic,
)
from tetris_ai.linear_q_pbt import INITIAL_RATE, RATES, allocation
from tetris_ai.multiplayer import BattleMatch


ROOT = Path(__file__).resolve().parents[2]
TRAINING_CNN_NAMES = (
    "new_slot2_5k",
    "new_slot4_10k",
    "previous_champion150k",
    "v4_final",
)
SELECTION_SEED = 107000
FINAL_SEEDS = (108000, 108001, 108002)
TRAINING_SEED_BASE = 109000
ROUND_ENDPOINTS = (5000, 10000)
SELECTION_CAP = 300
FINAL_CAP = 500
FROZEN_MATCH_PROBABILITY = .25
DISCOUNT = .99
EPSILON = .15
TARGET_UPDATE_EVERY = 1000
REPLAY_CAPACITY = 10000
REPLAY_WARMUP = 2000
BATCH_SIZE = 32
TRAIN_EVERY = 4
MAX_MATCH_PIECES = 1000


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def policy_score(games):
    summary = row("candidate", games)
    return (summary["wins"], -summary["losses"], summary["attack_per_piece"])


def make_model(parameters, device):
    return LinearQModel(parameters).to(device).eval()


def make_agent(weights, rate, seed, smoke=False):
    if smoke:
        return LinearQAgent(
            weights, rate, device="cpu", replay_capacity=32, warmup=4,
            batch_size=4, target_update_every=4, discount=DISCOUNT,
            epsilon=EPSILON, seed=seed)
    return LinearQAgent(
        weights, rate, device="cpu", replay_capacity=REPLAY_CAPACITY,
        warmup=REPLAY_WARMUP, batch_size=BATCH_SIZE,
        target_update_every=TARGET_UPDATE_EVERY, discount=DISCOUNT,
        epsilon=EPSILON, seed=seed)


def load_cnn_models(names, device):
    from tetris_ai.model import load_multiplayer_weights

    paths = dict(MODELS)
    models, manifest = {}, []
    for name in names:
        path = paths[name]
        if not path.is_file():
            raise FileNotFoundError("Required comparison model is missing: " + str(path))
        digest = file_digest(path)
        model = load_multiplayer_weights(path, device).eval().requires_grad_(False)
        models[name] = model
        manifest.append({"name": name, "path": str(path), "sha256": digest})
    return models, manifest


def validation_opponents(cnns, include_heuristics=True):
    models = {}
    if include_heuristics:
        models.update({
            "heuristic_" + name: LinearPolicy(weights)
            for name, weights in PRESETS.items()
        })
    models.update(cnns)
    return models


def run_panel(policy, opponents, *, stage, output, status, seeds, cap,
              profiles, swap_all_seats, status_path, smoke=False):
    models = {"candidate": policy, **opponents}
    games = []
    cnn_names = set(opponents) - {
        "heuristic_" + name for name in PRESETS
    }
    for opponent_name in opponents:
        for profile in profiles:
            for seed in seeds:
                seat_pairs = [("candidate", opponent_name)]
                if swap_all_seats or opponent_name in cnn_names:
                    seat_pairs.append((opponent_name, "candidate"))
                for first, second in seat_pairs:
                    status.update(
                        stage=stage,
                        panel_match={
                            "first": first, "second": second,
                            "profile": profile, "seed": seed,
                            "completed": len(games),
                        },
                    )
                    write_json(status_path, status)
                    games.append(play(first, second, models, profile, seed, cap))
                    write_json(output / "results.json", {
                        "complete": False,
                        "games": games,
                        "summary": row("candidate", games),
                    })
                    print(
                        f"{stage}: {len(games)} games, {first} vs {second}, "
                        f"{profile}, seed={seed}: {games[-1]['winner'] or games[-1]['outcome']}",
                        flush=True,
                    )
    summary = row("candidate", games)
    score = policy_score(games)
    write_json(output / "results.json", {
        "complete": True,
        "games": games,
        "summary": summary,
        "score": list(score),
        "smoke": smoke,
    })
    return score, summary, games


def make_member(slot, name, preset_name, rate, seed, training_models, smoke=False):
    agent = make_agent(PRESETS[preset_name], rate, seed + 2, smoke)
    env = BattleMatch(
        profile="mixed", opponent="mixed", seed=seed,
        max_pieces=MAX_MATCH_PIECES, player_pps=1., vary=True,
        recovery_weight=0., recovery_probability=0.,
        discount=DISCOUNT, observation_version=4,
    )
    member = {
        "slot": slot,
        "name": name,
        "preset": preset_name,
        "ancestor": "source_" + preset_name,
        "rate": rate,
        "agent": agent,
        "env": env,
        "candidates": env.get_next_states(),
        "match_rng": random.Random(seed + 1),
        "numpy_rng": np.random.RandomState(seed + 3).get_state(),
        "training_models": training_models,
        "active_opponent_name": None,
        "active_opponent": None,
        "episodes": Counter(),
        "interval_losses": [],
        "interval_td_errors": [],
        "smoke": smoke,
        "train_every": 1 if smoke else TRAIN_EVERY,
    }
    select_match_opponent(member)
    return member


def select_match_opponent(member):
    env = member["env"]
    names = tuple(member["training_models"])
    if names and member["match_rng"].random() < FROZEN_MATCH_PROBABILITY:
        name = member["match_rng"].choice(names)
        model = member["training_models"][name]
        env.set_opponent_model(model)
        member["active_opponent_name"] = name
        member["active_opponent"] = model
    else:
        env.set_opponent_model(None)
        member["active_opponent_name"] = "heuristic_" + env.style
        member["active_opponent"] = None


def member_checkpoint(member):
    return {
        "format_version": 1,
        "algorithm": "linear_double_dqn",
        "member": {
            "name": member["name"],
            "slot": member["slot"],
            "preset": member["preset"],
            "ancestor": member["ancestor"],
            "learning_rate": member["rate"],
        },
        "agent": member["agent"].learner_state(),
        "env": member["env"],
        "candidates": member["candidates"],
        "match_rng": member["match_rng"].getstate(),
        "numpy_rng": member["numpy_rng"],
        "active_opponent_name": member["active_opponent_name"],
    }


def save_checkpoint(member, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(member_checkpoint(member), temporary)
    temporary.replace(path)


def train_member(member, endpoint, output, status):
    agent, env = member["agent"], member["env"]
    latest = output / "checkpoint_latest.pt"
    while agent.step < endpoint:
        entries = list(member["candidates"].items())
        if not entries:
            raise RuntimeError("Training reached an empty candidate set before a terminal step")
        index = agent.select_index(member["candidates"])
        action, (state, sequence) = entries[index]
        reward, done = env.step(
            action, sequence, opponent_model=member["active_opponent"])
        following = {} if done else env.get_next_states()
        agent.remember(state, [value[0] for value in following.values()], reward, done)

        global_numpy_state = np.random.get_state()
        np.random.set_state(member["numpy_rng"])
        try:
            if agent.step % member["train_every"] == 0:
                agent.train()
            member["numpy_rng"] = np.random.get_state()
        finally:
            np.random.set_state(global_numpy_state)

        if agent.last_loss is not None:
            member["interval_losses"].append(agent.last_loss)
            member["interval_td_errors"].append(agent.last_td_error)
        agent.increment_step()
        if done:
            metrics = env.metrics()
            member["episodes"][metrics["outcome"]] += 1
            member["episodes"]["pieces"] += metrics["pieces"]
            env.reset()
            select_match_opponent(member)
            member["candidates"] = env.get_next_states()
        else:
            member["candidates"] = following

        if agent.step % 1000 == 0 or agent.step == endpoint:
            status.update(
                stage="training",
                member=member["name"],
                step=agent.step,
                endpoint=endpoint,
                learning_rate=member["rate"],
                active_opponent=member["active_opponent_name"],
            )
            write_json(output.parent.parent / "status.json", status)
            save_checkpoint(member, latest)
            print(
                f"{member['name']} step={agent.step}/{endpoint} lr={member['rate']:.1g} "
                f"updates={agent.update_count} replay={len(agent.memory)}",
                flush=True,
            )

    model_path = output / "model.json"
    checkpoint_path = output / "checkpoint.pt"
    save_checkpoint(member, checkpoint_path)
    parameters = member["agent"].model.weight.detach().cpu().numpy()
    write_json(model_path, {
        "format_version": 1,
        "algorithm": "linear_double_dqn",
        "observation_version": 4,
        "features": ["attack", "holes", "bumpiness", "sum_height", "cleared_lines"],
        "normalized_parameters": parameters.tolist(),
        "raw_coefficients": member["agent"].model.raw_coefficients(),
        "learning_rate": member["rate"],
    })
    summary = {
        "optimizer_updates": member["agent"].update_count,
        "mean_huber_loss": float(np.mean(member["interval_losses"]))
        if member["interval_losses"] else None,
        "mean_absolute_td_error": float(np.mean(member["interval_td_errors"]))
        if member["interval_td_errors"] else None,
        "episodes": dict(member["episodes"]),
    }
    member["interval_losses"].clear()
    member["interval_td_errors"].clear()
    return model_path, checkpoint_path, summary


def snapshot_member(member, model_path, checkpoint_path, score, summary, games):
    parameters = member["agent"].model.weight.detach().cpu().numpy().copy()
    return {
        "name": member["name"],
        "slot": member["slot"],
        "rate": member["rate"],
        "preset": member["preset"],
        "ancestor": member["ancestor"],
        "step": member["agent"].step,
        "score": tuple(score),
        "selection": summary,
        "selection_games": games,
        "model_path": str(model_path),
        "checkpoint_path": str(checkpoint_path),
        "parameters": parameters.tolist(),
        "weight_hash": hashlib.sha256(parameters.tobytes()).hexdigest(),
        "learner_state": member["agent"].learner_state(),
    }


def snapshot_source(preset_name, score, summary, games, smoke=False):
    agent = make_agent(PRESETS[preset_name], INITIAL_RATE, 0, smoke)
    parameters = agent.model.weight.detach().cpu().numpy().copy()
    return {
        "name": "source_" + preset_name,
        "slot": None,
        "rate": INITIAL_RATE,
        "preset": preset_name,
        "ancestor": "heuristic_" + preset_name,
        "step": 0,
        "score": tuple(score),
        "selection": summary,
        "selection_games": games,
        "model_path": None,
        "checkpoint_path": None,
        "parameters": parameters.tolist(),
        "weight_hash": hashlib.sha256(parameters.tobytes()).hexdigest(),
        "learner_state": agent.learner_state(),
    }


def archive(champions, endpoint, output, status):
    ranked = sorted(champions, key=lambda item: (item["score"], item["name"]), reverse=True)
    selected, seen = [], set()
    for candidate in ranked:
        if candidate["weight_hash"] in seen:
            continue
        selected.append(candidate)
        seen.add(candidate["weight_hash"])
        if len(selected) == 3:
            break
    if len(selected) != 3:
        raise RuntimeError("Could not retain three distinct linear-Q snapshots")

    archive_path = output / "archive" / f"step_{endpoint}"
    summary = []
    for rank, candidate in enumerate(selected, 1):
        folder = archive_path / f"rank{rank}"
        folder.mkdir(parents=True, exist_ok=True)
        write_json(folder / "model.json", {
            "format_version": 1,
            "algorithm": "linear_double_dqn",
            "observation_version": 4,
            "features": ["attack", "holes", "bumpiness", "sum_height", "cleared_lines"],
            "normalized_parameters": candidate["parameters"],
            "learning_rate": candidate["rate"],
            "selection_score": list(candidate["score"]),
            "selection_summary": candidate["selection"],
        })
        torch.save({
            "format_version": 1,
            "algorithm": "linear_double_dqn",
            "member": {key: candidate[key] for key in
                       ("name", "slot", "rate", "preset", "ancestor", "step")},
            "learner_state": candidate["learner_state"],
        }, folder / "checkpoint.pt")
        item = {key: candidate[key] for key in
                ("name", "slot", "rate", "preset", "ancestor", "step",
                 "score", "selection", "model_path", "checkpoint_path", "weight_hash")}
        item["rank"] = rank
        summary.append(item)
    write_json(archive_path / "top_three.json", summary)
    status["top_three"] = summary
    write_json(output / "status.json", status)
    return selected


def evaluation_summary(games):
    opponents = sorted({name for game in games for name in
                        (game["first"], game["second"]) if name != "candidate"})
    return {
        "overall": row("candidate", games),
        "opponents": {
            name: row("candidate", [
                game for game in games
                if name in (game["first"], game["second"])
            ])
            for name in opponents
        },
        "profiles": {
            profile: row("candidate", [game for game in games if game["profile"] == profile])
            for profile in PROFILES
        },
    }


def run_smoke(output, device):
    smoke_profiles = ("balanced",)
    smoke_opponents = validation_opponents({}, include_heuristics=True)
    status = {
        "status": "running", "stage": "smoke", "pid": os.getpid(),
        "completed": 0, "total": 0, "smoke": True,
    }
    write_json(output / "status.json", status)
    sources = []
    for preset_name in PRESETS:
        policy = make_model(parameters_from_heuristic(PRESETS[preset_name]), device)
        folder = output / "selection" / ("source_" + preset_name)
        score, summary, games = run_panel(
            policy, smoke_opponents, stage="smoke_source_" + preset_name,
            output=folder, status=status, seeds=(110500,), cap=5,
            profiles=smoke_profiles, swap_all_seats=False,
            status_path=output / "status.json", smoke=True)
        sources.append(snapshot_source(preset_name, score, summary, games, smoke=True))

    champions = sorted(sources, key=lambda item: (item["score"], item["name"]), reverse=True)
    previous_members = []
    for generation, endpoint in enumerate((8, 16)):
        assignments = allocation(champions, generation)
        members = []
        live_members = []
        for assignment in assignments:
            slot = assignment["slot"]
            donor = assignment["champion"]
            if generation == 0:
                member = make_member(
                    slot, f"slot{slot}_{endpoint}", donor["preset"], assignment["rate"],
                    110000 + slot, {}, smoke=True)
            else:
                member = previous_members[slot - 1]
                member["agent"].load_learner_state(
                    donor["learner_state"], learning_rate=assignment["rate"], preserve_rng=True)
                member["name"] = f"slot{slot}_{endpoint}"
                member["rate"] = assignment["rate"]
                member["ancestor"] = donor["name"]
                member["interval_losses"].clear()
                member["interval_td_errors"].clear()
            folder = output / f"slot{slot}" / f"round_{endpoint}"
            model_path, checkpoint_path, training = train_member(member, endpoint, folder, status)
            policy = make_model(member["agent"].model.weight.detach().cpu().numpy(), device)
            selection_folder = output / "selection" / member["name"]
            score, summary, games = run_panel(
                policy, smoke_opponents, stage="smoke_" + member["name"],
                output=selection_folder, status=status, seeds=(110500,), cap=5,
                profiles=smoke_profiles, swap_all_seats=False,
                status_path=output / "status.json", smoke=True)
            candidate = snapshot_member(member, model_path, checkpoint_path, score, summary, games)
            candidate["training"] = training
            members.append(candidate)
            live_members.append(member)
        previous_members = live_members
        champions = archive(champions + members, endpoint, output, status)
    status.update(status="complete", stage="smoke_complete", completed=2)
    write_json(output / "status.json", status)


def run_final_confirmation(selected, output, device, models, manifest, status, cem_weights):
    opponents = validation_opponents(models)
    policies = {
        "linear_q_selected": make_model(selected["parameters"], device),
        "cem_selected": LinearPolicy(cem_weights),
        "balanced_heuristic": LinearPolicy(PRESETS["balanced"]),
    }
    overall = {}
    total = len(policies) * len(opponents) * len(PROFILES) * len(FINAL_SEEDS) * 2
    completed = 0
    for name, policy in policies.items():
        folder = output / "confirmation" / name
        games = []
        model_map = {"candidate": policy, **opponents}
        for opponent_name in opponents:
            for profile in PROFILES:
                for seed in FINAL_SEEDS:
                    for first, second in (
                        ("candidate", opponent_name),
                        (opponent_name, "candidate"),
                    ):
                        completed += 1
                        status.update(
                            stage="confirmation",
                            candidate=name,
                            completed=completed,
                            total=total,
                            match={
                                "first": first, "second": second,
                                "opponent": opponent_name,
                                "profile": profile, "seed": seed,
                            },
                        )
                        write_json(output / "status.json", status)
                        games.append(play(
                            first, second, model_map, profile, seed, FINAL_CAP))
                        write_json(folder / "results.json", {
                            "complete": False,
                            "candidate": name,
                            "games": games,
                            "summary": evaluation_summary(games),
                        })
                        print(
                            f"confirmation {completed}/{total}: {name} vs {opponent_name} "
                            f"{profile} seed={seed}: {games[-1]['winner'] or games[-1]['outcome']}",
                            flush=True,
                        )
        overall[name] = evaluation_summary(games)
        write_json(folder / "results.json", {
            "complete": True,
            "candidate": name,
            "games": games,
            "summary": overall[name],
        })
        write_json(output / "summary.json", {
            "complete": False,
            "confirmation": overall,
            "cnn_manifest": manifest,
        })

    write_json(output / "summary.json", {
        "complete": True,
        "selected_linear_q": selected["name"],
        "confirmation": overall,
        "cnn_manifest": manifest,
        "seeds": list(FINAL_SEEDS),
        "cap": FINAL_CAP,
        "games_per_candidate": len(opponents) * len(PROFILES) * len(FINAL_SEEDS) * 2,
    })


def main(output, *, device="auto", search_backend="auto", smoke=False):
    output = output.resolve()
    if output.exists():
        raise FileExistsError("Refusing to overwrite an existing PBT directory: " + str(output))
    output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output.parent).free < 1024 ** 3:
        raise OSError("Need at least1GiB free for compact learner checkpoints")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    output.mkdir(parents=True, exist_ok=False)
    if torch.cuda.is_available():
        torch.set_num_threads(4)
    else:
        torch.set_num_threads(1)
    native_search.set_backend(search_backend)

    status = {
        "status": "running",
        "stage": "preflight",
        "pid": os.getpid(),
        "completed": 0,
        "smoke": smoke,
    }
    write_json(output / "status.json", status)
    cnn_paths = dict(MODELS)
    training_names = () if smoke else TRAINING_CNN_NAMES
    selection_names = () if smoke else TRAINING_CNN_NAMES
    final_names = () if smoke else tuple(name for name, _ in MODELS)
    cnn_manifest = []
    try:
        if not smoke:
            if shutil.disk_usage(output).free < 1024 ** 3:
                raise OSError("Stopping before training: less than1GiB free")
            missing = [cnn_paths[name] for name in set(training_names) | set(final_names)
                       if not cnn_paths[name].is_file()]
            if missing:
                raise FileNotFoundError("Required local CNN weights are missing: " + str(missing))
            training_models, training_manifest = load_cnn_models(
                training_names, device)
            status["stage"] = "loaded_training_opponents"
            status["training_opponents"] = training_manifest
            write_json(output / "status.json", status)
        else:
            training_models, training_manifest = {}, []

        cem_path = ROOT / "logs" / "linear-policy-cem-20261205" / "best_policy.json"
        cem_data = json.loads(cem_path.read_text(encoding="utf-8")) if not smoke else None
        cem_weights = cem_data["weights"] if cem_data else list(PRESETS["balanced"])
        cem_manifest = {
            "path": str(cem_path) if cem_data else None,
            "sha256": file_digest(cem_path) if cem_data else None,
            "weights": cem_weights,
        }

        protocol = {
            "algorithm": "one-step linear Double DQN with prioritized replay",
            "feature_projection": [
                "candidate attack", "candidate holes", "candidate bumpiness",
                "candidate visible sum-height", "candidate cleared lines",
            ],
            "opponent_blind_policy_inputs": True,
            "initial_lineages": list(PRESETS),
            "initial_learning_rate": INITIAL_RATE,
            "learning_rates": list(RATES),
            "allocation": [3, 2, 1],
            "round_endpoints": [8, 16] if smoke else list(ROUND_ENDPOINTS),
            "total_new_placements": 96 if smoke else 60000,
            "training": {
                "profiles": ["balanced"] if smoke else ["mixed"],
                "opponents": "heuristics only" if smoke else "75% mixed heuristics, 25% fixed CNN matches",
                "training_cnn_pool": training_manifest,
                "player_speed_pps": 1.,
                "epsilon": EPSILON,
                "discount": DISCOUNT,
                "recovery_shaping": 0.,
                "recovery_starts": 0.,
                "teacher_actions": 0.,
                "replay_capacity": 32 if smoke else REPLAY_CAPACITY,
                "replay_warmup": 4 if smoke else REPLAY_WARMUP,
                "batch_size": 4 if smoke else BATCH_SIZE,
                "train_every": 1 if smoke else TRAIN_EVERY,
                "target_update_every": 4 if smoke else TARGET_UPDATE_EVERY,
                "search_backend": native_search.backend(),
            },
            "selection": {
                "seed": 110500 if smoke else SELECTION_SEED,
                "cap": 5 if smoke else SELECTION_CAP,
                "heuristics": list(PRESETS),
                "cnn_opponents": list(selection_names),
                "profiles": ["balanced"] if smoke else list(PROFILES),
                "games_per_candidate": 3 if smoke else 33,
                "score": ["wins", "fewer losses", "attack per piece"],
                "caps": "reported separately; not wins",
            },
            "confirmation": {
                "seeds": [] if smoke else list(FINAL_SEEDS),
                "cap": None if smoke else FINAL_CAP,
                "policies": [] if smoke else [
                    "selected PBT linear-Q", "CEM-selected five-feature policy",
                    "original balanced heuristic",
                ],
                "cnn_opponents": list(final_names),
                "games_per_policy": 0 if smoke else 180,
                "placement_speed_pps": 1.,
            },
            "cem_reference": cem_manifest,
            "scope": "smoke-only PBT pipeline check" if smoke else
                     "single bounded PBT population; comparison is not a replicated strength claim",
        }
        write_json(output / "protocol.json", protocol)

        if smoke:
            run_smoke(output, device)
            return

        status.update(status="running", stage="source_selection")
        sources = []
        source_opponents = validation_opponents(
            {name: training_models[name] for name in selection_names})
        for preset_name in PRESETS:
            source_agent = make_agent(PRESETS[preset_name], INITIAL_RATE, 0)
            policy = make_model(
                source_agent.model.weight.detach().cpu().numpy(), device)
            folder = output / "selection" / ("source_" + preset_name)
            score, summary, games = run_panel(
                policy, source_opponents, stage="source_" + preset_name,
                output=folder, status=status, seeds=(SELECTION_SEED,),
                cap=SELECTION_CAP, profiles=PROFILES, swap_all_seats=False,
                status_path=output / "status.json")
            sources.append(snapshot_source(preset_name, score, summary, games))
        champions = sorted(sources, key=lambda item: (item["score"], item["name"]), reverse=True)
        write_json(output / "initial_sources.json", [
            {key: value for key, value in source.items()
             if key not in ("learner_state", "selection_games")}
            for source in champions
        ])

        old_members = []
        for generation, endpoint in enumerate(ROUND_ENDPOINTS):
            status.update(stage=f"round_{endpoint}", round=generation + 1)
            members = []
            live_members = []
            for assignment in allocation(champions, generation):
                slot = assignment["slot"]
                donor = assignment["champion"]
                if generation == 0:
                    member = make_member(
                        slot, f"slot{slot}_{endpoint}", donor["preset"], assignment["rate"],
                        TRAINING_SEED_BASE + slot, training_models)
                else:
                    member = old_members[slot - 1]
                    destination_step = member["agent"].step
                    member["agent"].load_learner_state(
                        donor["learner_state"], learning_rate=assignment["rate"],
                        preserve_rng=True)
                    if member["agent"].step != destination_step:
                        raise AssertionError("PBT copy changed the recipient placement clock")
                    member["name"] = f"slot{slot}_{endpoint}"
                    member["rate"] = assignment["rate"]
                    member["ancestor"] = donor["name"]
                    member["interval_losses"].clear()
                    member["interval_td_errors"].clear()
                folder = output / f"slot{slot}" / f"round_{endpoint}"
                status.update(
                    stage=f"train_{member['name']}",
                    member=member["name"],
                    donor=donor["name"],
                    rate=member["rate"],
                )
                write_json(output / "status.json", status)
                model_path, checkpoint_path, training = train_member(
                    member, endpoint, folder, status)

                policy = make_model(
                    member["agent"].model.weight.detach().cpu().numpy(), device)
                selection_folder = output / "selection" / member["name"]
                score, summary, games = run_panel(
                    policy, source_opponents, stage="selection_" + member["name"],
                    output=selection_folder, status=status, seeds=(SELECTION_SEED,),
                    cap=SELECTION_CAP, profiles=PROFILES, swap_all_seats=False,
                    status_path=output / "status.json")
                candidate = snapshot_member(
                    member, model_path, checkpoint_path, score, summary, games)
                candidate["training"] = training
                members.append(candidate)
                live_members.append(member)
                status.setdefault("members", {})[member["name"]] = {
                    "rate": member["rate"],
                    "ancestor": member["ancestor"],
                    "step": member["agent"].step,
                    "selection": summary,
                    "training": training,
                }
                write_json(output / "status.json", status)

            old_members = live_members
            champions = archive(champions + members, endpoint, output, status)
            write_json(output / f"round_{endpoint}.json", {
                "members": [
                    {key: value for key, value in member.items()
                     if key not in ("learner_state", "selection_games")}
                    for member in members
                ],
                "top_three": [
                    {key: value for key, value in champion.items()
                     if key not in ("learner_state", "selection_games")}
                    for champion in champions
                ],
            })

        selected = champions[0]
        write_json(output / "selected_model.json", {
            "format_version": 1,
            "algorithm": "linear_double_dqn",
            "name": selected["name"],
            "selection_score": list(selected["score"]),
            "selection_summary": selected["selection"],
            "features": [
                "attack", "holes", "bumpiness", "sum_height", "cleared_lines",
            ],
            "normalized_parameters": selected["parameters"],
            "raw_coefficients": (
                np.asarray(selected["parameters"], dtype=np.float32)
                / np.asarray([8., 100., 100., 200., 4.], dtype=np.float32)
            ).tolist(),
            "learning_rate": selected["rate"],
            "step": selected["step"],
        })

        status.update(stage="loading_final_opponents")
        write_json(output / "status.json", status)
        final_models, final_manifest = load_cnn_models(final_names, device)
        if final_manifest:
            by_name = {item["name"]: item for item in final_manifest}
            for item in training_manifest:
                if by_name[item["name"]]["sha256"] != item["sha256"]:
                    raise RuntimeError("A training CNN source changed before confirmation")
        if file_digest(cem_path) != cem_manifest["sha256"]:
            raise RuntimeError("The CEM reference changed before confirmation")
        run_final_confirmation(
            selected, output, device, final_models, final_manifest, status, cem_weights)
        if any(file_digest(item["path"]) != item["sha256"] for item in final_manifest):
            raise RuntimeError("A CNN source changed during confirmation")
        status.update(status="complete", stage="complete", completed=540, total=540)
        write_json(output / "status.json", status)
    except BaseException as error:
        status.update(status="failed", error=repr(error))
        write_json(output / "status.json", status)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--search-backend", choices=("auto", "python", "native"), default="auto")
    parser.add_argument("--smoke", action="store_true",
                        help="Run a tiny orchestration check without CNN loading or confirmation")
    args = parser.parse_args()
    main(args.output, device=args.device, search_backend=args.search_backend, smoke=args.smoke)
